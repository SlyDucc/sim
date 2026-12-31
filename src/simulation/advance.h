#pragma once

#include "biology/ecology.h"
#include "chemistry/chemistry.h"
#include "fluids/column.h"
#include "fluids/flow.h"
#include "movement/movement.h"
#include "simulation/simulation.h"

namespace sim::detail {

void validate(const Batch& batch, const Schedule& schedule, std::span<std::byte> workspace);

inline int planes(bool fluid) { return fluid ? sim::fluid::kPressureSwapPlane + 1 : 4; }

inline size_t bytes_per_world(Grid g, bool fluid) {
  return static_cast<size_t>(g.n) * (planes(fluid) * sizeof(float) + (fluid ? 2 : 1)) +
         sizeof(Phase) * (kMaxPasses + 1);
}

struct Workspace {
  Scratch scratch;
  uint8_t* original;
  uint8_t* previous;
  Phase* phases;
};

inline Workspace layout(Grid grid, bool fluid, std::byte* data) {
  const size_t total = static_cast<size_t>(grid.worlds) * grid.n;
  Scratch scratch{data, total * sizeof(float)};
  auto* original = scratch.get<uint8_t>(planes(fluid));
  auto* previous = original + (fluid ? total : 0);
  auto* phases = reinterpret_cast<Phase*>(previous + total);
  return {scratch, original, previous, phases};
}

// The whole batch reads the same derived tables. CPU workers reuse them across independent world schedules.
template <class Exec>
Coefficients prepare(const Exec& exec, const Batch& batch, std::byte* data) {
  const auto g = batch.grid;
  const auto chem = batch.chem;
  const size_t offset = bytes_per_world(g, batch.cells.pressure_pa != nullptr) * g.worlds;
  auto* shares = reinterpret_cast<float*>(data + offset);
  const bool surfaces = batch.surface_resistance;
  auto* ranks = reinterpret_cast<uint8_t*>(shares + static_cast<size_t>(chem.kinds) * chem.kinds);
  exec.each("catalog", 1, chem.kinds * chem.kinds, [=] SIM_DEVICE(int, int i) {
    shares[i] = heat_share(chem, i / chem.kinds, i % chem.kinds, surfaces);
    if (i < chem.kinds) {
      // Gases rank below liquids. Each liquid excludes itself, so its rank fits in a byte even with 256 materials.
      int rank = 0;
      for (int j = 0; j < chem.kinds; ++j) rank += chem.state[j] == kGas || chem.density[i] > chem.density[j];
      ranks[i] = chem.state[i] == kGas ? 0 : (chem.state[i] == kSolid ? 255 : rank);
    }
  });
  return {ranks, shares};
}

SIM_HD inline void prepare_draws(Phase& phase, Operation op) {
  const Key key = phase.key;
  auto* draws = phase.draws;
  switch (op) {
    case Operation::Move:
    case Operation::Powder:
      draws[0] = split(key, 0);
      draws[1] = split(key, 1);
      break;
    case Operation::React:
      draws[0] = split(key, 0);
      break;
    case Operation::Heat:
      phase.heat_seed = bits(key, 0);
      break;
    case Operation::Life:
    case Operation::Emit:
      for (size_t i = 0; i < 3; ++i) {
        const Key slot = split(key, i);
        draws[2 * i] = split(slot, 0);
        draws[2 * i + 1] = split(slot, 1);
      }
      break;
    case Operation::Diffuse:
      for (int i = 0; i < 3; ++i) draws[3 + i] = split(key, i);
      break;
    case Operation::Flow: {
      const Key powder = split(key, 0), mix = split(key, 2);
      draws[0] = split(powder, 0);
      draws[1] = split(powder, 1);
      draws[2] = split(key, 1);
      for (size_t i = 0; i < 3; ++i) draws[3 + i] = split(mix, i);
      break;
    }
    default:
      draws[0] = key;
  }
}

inline bool skip_scheduled_pass(int residue, int step, int rate) {
  if (residue < 0) return false;
  // Worlds with the same initial residue can cross the signed clock limit on different steps.
  constexpr int64_t kPeriod = uint64_t{1} << 32U;
  const int64_t tick = static_cast<int64_t>(residue) + step;
  return tick % rate != 0 && (step == 0 || (tick - kPeriod) % rate != 0);
}

template <class Exec>
void advance(const Exec& exec, Batch batch, Schedule plan, Workspace ws, Coefficients coefficients) {
  const auto g = batch.grid;
  const auto c = batch.cells;
  const bool fluid = c.pressure_pa != nullptr;
  for (int step = 0; step < plan.ticks; ++step) {
    exec.tick(step);
    exec.each("schedule", g.worlds, plan.count + 1, [=] SIM_DEVICE(int w, int idx) {
      Phase& phase = ws.phases[idx * g.worlds + w];
      if (idx == plan.count) {
        phase.active = true;
        return;
      }
      if (plan.direct) {
        phase.active = true;
        phase.phase = batch.tick[w];
        phase.key = batch.keys[w];
        prepare_draws(phase, plan.ops[idx]);
        return;
      }
      const auto tick = static_cast<uint32_t>(batch.tick[w]) + step;
      const auto start = batch.rate_tick ? batch.rate_tick[w] : batch.tick[w];
      const int sched = static_cast<int32_t>(static_cast<uint32_t>(start) + step);
      const int rate = batch.dynamic_rates ? batch.dynamic_rates[w * plan.count + idx] : plan.rates[idx];
      phase.active = rate == 1 || (rate > 0 && sched % rate == 0);
      if (!phase.active) return;
      // A scheduled pass receives the phase of its own clock. Its random stream always follows the world tick.
      const int quotient = sched / rate - static_cast<int>(sched % rate < 0);
      phase.phase = rate == 1 ? static_cast<int>(tick & 7U) : static_cast<int>(static_cast<unsigned>(quotient) & 7U);
      phase.key = split(batch.keys[w], tick * 16U + idx);
      prepare_draws(phase, plan.ops[idx]);
    });
    if (!plan.direct && (c.dig_progress || fluid)) {
      exec.each("save material", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
        const int j = w * g.n + i;
        ws.original[j] = c.material[j];
      });
    }
    const uint8_t* previous = ws.original;
    Pass p{g, c, batch.chem, ws.scratch, ws.phases, coefficients};
    const ecology::Season season{batch.tick, step, plan.season_ticks};
    for (int idx = 0; idx < plan.count; ++idx) {
      if (!batch.dynamic_rates && skip_scheduled_pass(plan.residue, step, plan.rates[idx])) continue;
      p.phases = ws.phases + static_cast<size_t>(idx) * g.worlds;
      switch (plan.ops[idx]) {
        case Operation::Move:
          move(exec, p, false, batch.reserved, false, batch.active_blocks);
          break;
        case Operation::Powder:
          move(exec, p, true, batch.reserved, false);
          break;
        case Operation::Support:
          support(exec, p);
          break;
        case Operation::React:
          react(exec, p);
          break;
        case Operation::Heat:
          if (!batch.dynamic_rates && idx + 2 < plan.count && plan.ops[idx + 1] == Operation::Fire &&
              plan.ops[idx + 2] == Operation::Charge && plan.rates[idx] == plan.rates[idx + 1] &&
              plan.rates[idx] == plan.rates[idx + 2]) {
            heat_fire_charge(exec, p);
            idx += 2;
          } else {
            heat(exec, p);
          }
          break;
        case Operation::Fire:
          fire(exec, p);
          break;
        case Operation::Charge:
          charge(exec, p);
          break;
        case Operation::Life:
          life(exec, p, season);
          break;
        case Operation::Age:
          advance_age(exec, p, season);
          break;
        case Operation::Light:
          life_columns<false>(exec, p, season);
          break;
        case Operation::Emit:
          apply_emits<false>(exec, p);
          break;
        case Operation::Fields:
          fields(exec, p);
          break;
        case Operation::Moisture:
          moisture(exec, p);
          break;
        case Operation::Hydrate:
          hydrate(exec, p, ws.phases, batch.saturation, plan.iterations);
          break;
        case Operation::Column:
        case Operation::InitColumn:
          fluid::column(exec, p, plan.ops[idx] == Operation::InitColumn);
          break;
        case Operation::Refresh:
          fluid::refresh(exec, p, {.changed = batch.changed, .reload = batch.reload});
          break;
        case Operation::Diffuse:
          fluid::diffuse(exec, p, 2e-5f, batch.reserved, nullptr, batch.diffusivity);
          break;
        case Operation::Project:
        case Operation::Relax:
          fluid::solve(exec, p, plan.iterations, batch.projection);
          break;
        case Operation::Flow:
          flow(exec, p, plan.iterations, plan.paths, 2e-5f, batch.diffusivity, batch.reserved);
          if (plan.direct) break;
          exec.each("save flow", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
            const int j = w * g.n + i;
            // A skipped pass keeps the last active flow snapshot or the material at the start of this tick.
            ws.previous[j] = p.active(w) ? c.material[j] : previous[j];
          });
          previous = ws.previous;
          break;
      }
    }
    if (plan.direct) return;
    if (c.dig_progress) {
      exec.each("clear digs", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
        const int j = w * g.n + i;
        if (c.material[j] != ws.original[j]) c.dig_progress[j] = 0;
      });
    }
    if (fluid) {
      p.phases = ws.phases + static_cast<size_t>(plan.count) * g.worlds;
      refresh_flow(exec, p, previous);
    }
  }
}
}  // namespace sim::detail
