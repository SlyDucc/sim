// Exchange heat between living bodies, the local medium, and a seasonal outdoor reservoir.
#pragma once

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
  float generated, shiver;
};

SIM_HD inline Heating metabolism(const BodyConfig& body, ThermalConfig model, float reserve, float core, float local,
                                 float transfer) {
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
  const float extra = fminf(fmaxf(reserve, 0.f), request);
  return {(paid + extra) * rate, extra};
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

SIM_HD inline void exchange(const Scene& s, int i, ThermalConfig model, float lee, uint32_t seed, float* report) {
  const auto& b = s.bodies;
  const auto* pos = b.pos + 3 * static_cast<size_t>(i);
  const int site = s.grid.index(pos[0], pos[1], pos[2]);
  const int material = s.chem.id(s.cells.material[site]);
  const bool wet = s.chem.state[material] == kLiquid;
  const float speed = wet ? 0.f : local_speed(model, lee);
  const float local = from_bf16(s.cells.temp[site]);
  const float ratio = capacity_ratio(s.chem, material);
  const float transfer = conductance(speed, wet, model.insulation, ratio);
  const auto fuel = metabolism(s.cfg, model, b.energy[i], b.body_temp[i], local, transfer);
  b.energy[i] -= fuel.shiver;
  const float warm = b.body_temp[i] + fuel.generated;
  const float loss = transfer * (warm - local);
  b.body_temp[i] = warm - loss;
  // The same signed flux heats the cell. Stochastic rounding retains small transfers to high-capacity liquids in mean.
  if (loss != 0.f) s.cells.temp[site] = stochastic_temp(local + ratio * loss, site, seed);
  if (report) {
    report[2] = local;
    report[3] = fuel.generated;
    report[4] = loss;
    report[5] = fuel.shiver;
    report[6] = speed;
  }
}

template <class Exec>
void run(const Exec& exec, const Environment& env, ReadFrame before, Frame after, AgentScratch* scratch, bool capsules,
         const HeatExchange& heat) {
  const auto* outdoor = heat.outdoor.data();
  const auto* direction = heat.direction.data();
  const auto model = heat.config;
  auto* readings = heat.readings.empty() ? nullptr : heat.readings.data();
  exec.each(
      "ventilate columns", env.grid.worlds, (env.grid.nx - 2) * (env.grid.nz - 2),
      [=] SIM_DEVICE(int w, int column) { ventilate(world(env, after, w), column, outdoor[w], direction[w], model); });
  // One worker per world also orders deposits when two capsule centers occupy the same cell.
  exec.each("exchange body heat", env.grid.worlds, 1, [=] SIM_DEVICE(int w, int) {
    const auto s = world(env, after, w);
    const size_t start = static_cast<size_t>(w) * env.agents;
    if (!capsules) cell_contacts(s, scratch + start);
    for (int i = 0; i < env.agents; ++i) {
      float* report = readings ? readings + (start + i) * kHeatWidth : nullptr;
      if (!s.bodies.alive[i]) {
        if (report) {
          for (int j = 0; j < kHeatWidth; ++j) report[j] = 0.f;
        }
        continue;
      }
      const size_t pos = 3 * static_cast<size_t>(i);
      const float lee = shelter(s.read(), s.bodies.pos + pos, direction[w], model);
      if (report) {
        const auto prior = world(env, before, w);
        report[0] = shelter(prior, prior.bodies.pos + pos, direction[w], model);
        report[1] = lee;
      }
      exchange(s, i, model, lee, after.keys[w].a, report);
      effects_detail::apply<true>(s, i, scratch[start + i]);
    }
  });
}

}  // namespace sim::agents::heat
