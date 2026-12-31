// Exchange heat between living bodies, the local medium, and a seasonal outdoor reservoir.
#pragma once

#include "agents/actions.h"
#include "agents/reset.h"
#include "chemistry/temperature.h"

namespace sim::agents::heat {

SIM_HD inline bool barrier(const ReadScene& s, int site) {
  const int m = s.chem.id(s.cells.material[site]);
  return (s.chem.state[m] == kSolid || s.chem.state[m] == kPowder) && !s.tables.edible[m];
}

SIM_HD inline bool open_sky(const ReadScene& s, int x, int y, int z) {
  for (int j = y + 1; j < s.grid.ny - 1; ++j) {
    if (barrier(s, s.grid.index(x, j, z))) return false;
  }
  return true;
}

// A wind can reach under an overhang through an open side. It cannot restart inside a large sealed room.
SIM_HD inline float shadow(const ReadScene& s, int x, int y, int z, int direction, int reach, bool outside) {
  const auto axis = static_cast<unsigned>(direction);
  const int sign = (axis & 1U) ? 1 : -1;
  for (int d = 1; !outside || d <= reach; ++d) {
    if (axis & 2U) {
      z += sign;
    } else {
      x += sign;
    }
    if (x <= 0 || x >= s.grid.nx - 1 || z <= 0 || z >= s.grid.nz - 1) return 0.f;
    if (barrier(s, s.grid.index(x, y, z))) {
      return outside ? 1.f - static_cast<float>(d - 1) / static_cast<float>(reach) : 1.f;
    }
    if (!outside) outside = open_sky(s, x, y, z);
  }
  return 0.f;
}

// The bend into the body's cell must be clear, even if the parallel path on the other side of a wall is open.
SIM_HD inline float bypass(const ReadScene& s, int x, int y, int z, int direction, int reach, bool& exposed) {
  if (x <= 0 || x >= s.grid.nx - 1 || z <= 0 || z >= s.grid.nz - 1 || y >= s.grid.ny - 1) {
    exposed = true;
    return 0.f;
  }
  if (barrier(s, s.grid.index(x, y, z))) return 1.f;
  const bool outside = open_sky(s, x, y, z);
  exposed |= outside;
  return shadow(s, x, y, z, direction, reach, outside);
}

// An open upwind channel carries the whole draft. In its wake, air can turn around the edges and mix from above.
SIM_HD inline float shelter(const ReadScene& s, const int32_t* pos, int direction, const ThermalConfig& model) {
  const int x = pos[0], y = pos[1], z = pos[2];
  bool exposed = open_sky(s, x, y, z);
  const float direct = shadow(s, x, y, z, direction, model.reach, exposed);
  if (direct == 0.f || model.airflow == Airflow::SingleRay) return direct;
  const int dx = (static_cast<unsigned>(direction) & 2U) ? 1 : 0, dz = 1 - dx;
  const float left = bypass(s, x - dx, y, z - dz, direction, model.reach, exposed);
  const float right = bypass(s, x + dx, y, z + dz, direction, model.reach, exposed);
  const float above = bypass(s, x, y + 1, z, direction, model.reach, exposed);
  const float roof = exposed ? 0.f : 1.f;
  return direct * (0.5f + 0.125f * ((left + right) + (above + roof)));
}

SIM_HD inline float local_speed(const ThermalConfig& model, float lee) { return model.wind_speed * (1.f - lee); }

// A roof interrupts vertical mixing. A draft through an opening can still replace the air underneath it.
SIM_HD inline void ventilate(const Scene& s, int column, float outdoor, int direction, const ThermalConfig& model) {
  const int width = s.grid.nz - 2;
  const int x = 1 + column / width, z = 1 + column % width;
  bool covered = false;
  for (int y = s.grid.ny - 2; y > 0; --y) {
    const int site = s.grid.index(x, y, z);
    const int material = s.cells.material[site];
    if (material != s.chem.air) {
      if (s.chem.state[s.chem.id(material)] == kLiquid) break;
      if (barrier(s.read(), site)) {
        if (model.airflow != Airflow::Ventilated || model.wind_speed == 0.f) break;
        covered = true;
      }
      continue;
    }
    float renewal = 0.75f;
    if (covered) {
      const int32_t pos[]{x, y, z};
      const float speed = local_speed(model, shelter(s.read(), pos, direction, model));
      if (speed == 0.f) continue;
      // At 9 m/s a clear through-draft renews as much air as the exposed surface.
      renewal *= fminf(speed / 9.f, 1.f);
    }
    const float local = from_bf16(s.cells.temp[site]);
    s.cells.temp[site] = to_bf16(local + renewal * (outdoor - local));
  }
}

struct Heating {
  float generated, shiver, active;
};

SIM_HD inline Heating metabolism(const BodyConfig& body, ThermalConfig model, float reserve, float core, float local,
                                 float transfer, float effort) {
  // Actions have already debited maintenance. Only the funded part of that cost can become heat.
  const float paid = effects_detail::clip(body.life_cost + fminf(reserve, 0.f), body.life_cost);
  const float rate = model.heat_per_energy;
  if (rate <= 0.f) return {};
  const float error = body.initial_temp - core;
  float request;
  if (model.loss_response) {
    // Replace a fraction of the ongoing deficit. Full compensation would erase the cost of prolonged exposure.
    const float deficit = transfer * (body.initial_temp - local) - paid * rate + 0.01f * error;
    request = fminf(model.max_shiver, 0.2f * fmaxf(deficit, 0.f) / rate);
  } else {
    request = model.max_shiver * effects_detail::clip(error * 0.1f, 1.f);
  }
  const float shiver = fminf(fmaxf(reserve, 0.f), request);
  // The voluntary command has no thermostat. It can spend only the fuel left after the reflex.
  const float demand = model.max_active * fmaxf(action_detail::control(effort), 0.f);
  const float active = fminf(fmaxf(reserve - shiver, 0.f), demand);
  return {(paid + shiver + active) * rate, shiver, active};
}

// Put insulation in series with the fluid film. The equilibrium bound prevents a hot and cold pair crossing.
SIM_HD inline float conductance(float speed, bool wet, float insulation, float ratio) {
  const float film = wet ? 0.2f : 0.02f + 0.025f * sqrtf(speed);
  const float bare = 1.f - insulation;
  const float insulated = film * bare / (bare + 50.f * insulation * film);
  return fminf(insulated, 1.f / (1.f + ratio));
}

SIM_HD inline float capacity_ratio(const Chemistry& chem, int material) {
  // Use four air cells of thermal mass per body. Relative cell capacities come from the material catalog.
  const float body = 4.f * chem.density[chem.air] * chem.heat_capacity[chem.air];
  const float cell = chem.density[material] * chem.heat_capacity[material];
  return cell > 0 ? body / cell : 0.f;
}

SIM_HD inline int location(const Scene& s, int i) {
  const auto* pos = s.bodies.pos + 3 * static_cast<size_t>(i);
  return s.grid.index(pos[0], pos[1], pos[2]);
}

// Give signed fluxes a canonical summation order even if the caller permutes three or more bodies.
SIM_HD inline bool precedes(const Scene& s, const float* effort, int i, int j) {
  const auto& b = s.bodies;
  if (!b.alive[i] || !b.alive[j]) return b.alive[i] && !b.alive[j];
  const int a = location(s, i);
  const int c = location(s, j);
  if (a != c) return a < c;
  if (float_bits(b.body_temp[i]) != float_bits(b.body_temp[j])) {
    return float_bits(b.body_temp[i]) < float_bits(b.body_temp[j]);
  }
  if (float_bits(b.energy[i]) != float_bits(b.energy[j])) return float_bits(b.energy[i]) < float_bits(b.energy[j]);
  return effort && float_bits(effort[i]) < float_bits(effort[j]);
}

// Contact resolution has consumed the action order. Keep lift and crush in their original body slots.
SIM_HD inline void order_contacts(const Scene& s, const float* effort, AgentScratch* work) {
  for (int i = 0; i < s.agents; ++i) {
    int rank = i;
    while (rank > 0 && precedes(s, effort, i, work[rank - 1].order)) {
      work[rank].order = work[rank - 1].order;
      --rank;
    }
    work[rank].order = i;
  }
}

SIM_HD inline int member(const AgentScratch* order, int rank) { return order ? order[rank].order : rank; }

struct Medium {
  float local;
  float speed;
  float ratio;
  float transfer;
};

SIM_HD inline Medium medium(const Scene& s, int site, ThermalConfig model, float lee, int count) {
  const int material = s.chem.id(s.cells.material[site]);
  const bool wet = s.chem.state[material] == kLiquid;
  const float speed = wet ? 0.f : local_speed(model, lee);
  const float local = from_bf16(s.cells.temp[site]);
  const float ratio = capacity_ratio(s.chem, material);
  // Bound exchange against the combined thermal capacity of all bodies in contact with the same fluid.
  return {local, speed, ratio, conductance(speed, wet, model.insulation, ratio * static_cast<float>(count))};
}

// Use the growth pass's incident light so every body under the same cover sees the same seasonal transmission.
SIM_HD inline float absorbed(const Scene& s, int site, float solar) {
  if (float_bits(solar) >= 0x7f800000U || solar == 0.f) return 0.f;
  const float light = from_bf16(s.cells.light[site]);
  return light > 0.f && light <= 1.f ? solar * light : 0.f;
}

SIM_HD inline float exchange(const Scene& s, int i, ThermalConfig model, Medium m, float sunlight, float effort,
                             float* cost, float* report) {
  const auto& b = s.bodies;
  const auto fuel = metabolism(s.cfg, model, b.energy[i], b.body_temp[i], m.local, m.transfer, effort);
  b.energy[i] -= fuel.shiver;
  b.energy[i] -= fuel.active;
  float warm = b.body_temp[i] + fuel.generated;
  if (sunlight > 0.f) warm += sunlight;
  const float loss = m.transfer * (warm - m.local);
  b.body_temp[i] = warm - loss;
  if (cost) *cost = fuel.active;
  if (report) {
    report[2] = m.local;
    report[3] = fuel.generated;
    report[4] = loss;
    report[5] = fuel.shiver;
    report[6] = m.speed;
  }
  return loss;
}

// Keep both layouts in the kernel checked by tests/simulation/launch_ptx.lean.
// An outlined callback copies the captured environment to a thread-local frame.
#ifdef __CUDACC__
#define SIM_HEAT_INLINE __inline_hint__
#else
#define SIM_HEAT_INLINE
#endif

template <class Exec>
void run(const Exec& exec, const Environment& env, ReadFrame before, Frame after, AgentScratch* scratch, bool capsules,
         const HeatExchange& heat) {
  const auto* outdoor = heat.outdoor.data();
  const auto* direction = heat.direction.data();
  const auto model = heat.config;
  auto* readings = heat.readings.empty() ? nullptr : heat.readings.data();
  const auto* effort = heat.effort.empty() ? nullptr : heat.effort.data();
  auto* active_cost = heat.active_cost.empty() ? nullptr : heat.active_cost.data();
  const auto* solar = heat.solar.empty() ? nullptr : heat.solar.data();
  auto* solar_gain = heat.solar_gain.empty() ? nullptr : heat.solar_gain.data();
  exec.each(
      "ventilate columns", env.grid.worlds, (env.grid.nx - 2) * (env.grid.nz - 2),
      [=] SIM_DEVICE(int w, int column) { ventilate(world(env, after, w), column, outdoor[w], direction[w], model); });
  // Each world has one writer. A pair can accumulate directly because addition is commutative.
  exec.each("exchange body heat", env.grid.worlds, 1, [=] SIM_DEVICE(int w, int) SIM_HEAT_INLINE {
    const auto s = world(env, after, w);
    const size_t start = static_cast<size_t>(w) * env.agents;
    if (!capsules) cell_contacts(s, scratch + start);
    auto* order = model.simultaneous && env.agents > 2 ? scratch + start : nullptr;
    if (order) order_contacts(s, effort ? effort + start : nullptr, order);
    int rank = 0;
    while (rank < env.agents) {
      const int i = member(order, rank);
      if (!s.bodies.alive[i]) {
        const size_t slot = start + i;
        if (active_cost) active_cost[slot] = 0.f;
        if (solar_gain) solar_gain[slot] = 0.f;
        if (readings) {
          for (int j = 0; j < kHeatWidth; ++j) readings[slot * kHeatWidth + j] = 0.f;
        }
        ++rank;
        continue;
      }
      const int site = location(s, i);
      int end = rank + 1;
      if (model.simultaneous) {
        while (end < env.agents) {
          const int next = member(order, end);
          if (!s.bodies.alive[next] || location(s, next) != site) break;
          ++end;
        }
      }
      const float lee = shelter(s.read(), s.bodies.pos + 3 * static_cast<size_t>(i), direction[w], model);
      const auto m = medium(s, site, model, lee, end - rank);
      const float sunlight = solar ? absorbed(s, site, solar[w]) : 0.f;
      float total = 0.f;
      for (; rank < end; ++rank) {
        const int body = member(order, rank);
        const size_t slot = start + body;
        float* report = readings ? readings + slot * kHeatWidth : nullptr;
        if (report) {
          const auto prior = world(env, before, w);
          report[0] = shelter(prior, prior.bodies.pos + 3 * static_cast<size_t>(body), direction[w], model);
          report[1] = lee;
        }
        if (solar_gain) solar_gain[slot] = sunlight;
        total += exchange(s, body, model, m, sunlight, effort ? effort[slot] : 0.f,
                          active_cost ? active_cost + slot : nullptr, report);
        effects_detail::apply<true>(s, body, scratch[slot]);
      }
      // Round only the combined signed flux so that opposing transfers can cancel exactly.
      if (total != 0.f) s.cells.temp[site] = stochastic_temp(m.local + m.ratio * total, site, after.keys[w].a);
    }
  });
}

#undef SIM_HEAT_INLINE

}  // namespace sim::agents::heat
