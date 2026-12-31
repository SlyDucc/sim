#pragma once

#include "agents/scene.h"

namespace sim::agents {
namespace effects_detail {

SIM_HD inline bool passable(const ReadScene& scene, int site) {
  const auto state = scene.chem.state[scene.chem.id(scene.cells.material[site])];
  return state == kGas || state == kLiquid;
}

SIM_HD inline bool occupied(const ReadScene& scene, const int32_t* pos, int dy) {
  for (int i = 0; i < scene.agents; ++i) {
    const auto* other = scene.bodies.pos + 3 * static_cast<size_t>(i);
    if (scene.bodies.alive[i] && other[0] == pos[0] && other[1] == pos[1] + dy && other[2] == pos[2]) return true;
  }
  return false;
}

SIM_HD inline void burial(const ReadScene& scene, int agent, AgentScratch& scratch) {
  const auto* pos = scene.bodies.pos + 3 * static_cast<size_t>(agent);
  const int site = scene.grid.index(pos[0], pos[1], pos[2]);
  const bool buried = scene.bodies.alive[agent] && !passable(scene, site);
  const int above = scene.grid.neighbor(site, 1, 1);
  const bool lift =
      buried && above >= 0 && scene.grid.interior(above) && passable(scene, above) && !occupied(scene, pos, 1);
  scratch.lift = lift;
  scratch.crush = buried && !lift ? scene.cfg.crush_damage : 0.f;
}

// Keep NaNs visible through damage and clipping. Clip negative zero to positive zero.
SIM_HD inline float maximum(float a, float b) { return a != a || a > b ? a : b; }

SIM_HD inline float clip(float value, float limit) { return value <= 0.f ? 0.f : (value > limit ? limit : value); }

template <bool Exchanged = false>
SIM_HD inline void apply(const Scene& scene, int agent, const AgentScratch& scratch) {
  const auto& b = scene.bodies;
  if (!b.alive[agent]) return;

  const auto& chem = scene.chem;
  const auto& cfg = scene.cfg;
  const auto& cells = scene.cells;
  const auto* pos = b.pos + 3 * static_cast<size_t>(agent);
  const int site = scene.grid.index(pos[0], pos[1], pos[2]);
  const int material = chem.id(cells.material[site]);
  const auto faces = scene.grid.faces(site);
  float contact = scene.tables.damage[material];
  for (int other : faces.neighbors) {
    if (other >= 0) contact = maximum(contact, scene.tables.damage[chem.id(cells.material[other])]);
  }
  if (cells.burn[site]) contact += cfg.fire_damage;
  contact += scratch.crush;

  const bool submerged = scene.tables.submerges[material] && !faces.sky() &&
                         scene.tables.submerges[chem.id(cells.material[site + scene.grid.nz])];
  b.oxygen[agent] = clip(b.oxygen[agent] + (submerged ? -cfg.oxygen_use : cfg.oxygen_recovery), 1.f);

  // Round each product before adding. Fusion can change healing or survival at a threshold.
  const float temp = Exchanged ? b.body_temp[agent] : 0.85f * b.body_temp[agent] + 0.15f * from_bf16(cells.temp[site]);
  const float excess = maximum(maximum(cfg.temp_comfort_lo - temp, temp - cfg.temp_comfort_hi), 0.f);
  float harm = cfg.temp_harm_rate * excess + contact;
  if (submerged && b.oxygen[agent] <= 0.f) harm += cfg.drown_damage;
  if (b.energy[agent] <= 0.f) harm += cfg.starve_damage;
  const float heal = harm == 0.f && b.energy[agent] > 0.5f * cfg.max_energy ? cfg.heal_rate : 0.f;

  b.body_temp[agent] = temp;
  b.health[agent] = clip(b.health[agent] - harm + heal, cfg.max_health);
  b.energy[agent] = clip(b.energy[agent], cfg.max_energy);
  b.alive[agent] = b.health[agent] > 0.f;
}

}  // namespace effects_detail

SIM_HD inline bool grounded(const ReadScene& scene, int agent) {
  const auto* pos = scene.bodies.pos + 3 * static_cast<size_t>(agent);
  if (pos[1] <= 1) return true;
  const int site = scene.grid.index(pos[0], pos[1], pos[2]);
  return !effects_detail::passable(scene, site - scene.grid.nz) ||
         scene.chem.state[scene.chem.id(scene.cells.material[site])] == kLiquid ||
         effects_detail::occupied(scene, pos, -1);
}

SIM_HD inline void cell_contacts(const Scene& scene, AgentScratch* scratch) {
  const ReadScene read = scene.read();
  // All lifts see the original positions. Support sees every lift and precedes deaths.
  for (int i = 0; i < scene.agents; ++i) effects_detail::burial(read, i, scratch[i]);
  for (int i = 0; i < scene.agents; ++i) scene.bodies.pos[3 * static_cast<size_t>(i) + 1] += scratch[i].lift;
  for (int i = 0; i < scene.agents; ++i) scene.bodies.grounded[i] = grounded(read, i);
}

SIM_HD inline void settle(const Scene& scene, AgentScratch* scratch, bool contacts_ready = false) {
  if (!contacts_ready) cell_contacts(scene, scratch);
  for (int i = 0; i < scene.agents; ++i) effects_detail::apply(scene, i, scratch[i]);
}

}  // namespace sim::agents
