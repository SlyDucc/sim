// Share heat transfer coefficients and stochastic temperature rounding between the material and agent passes.
#pragma once

#include "worlds/state.h"

namespace sim {

// The accelerated heat pass can saturate the same stability cap for every wall. Put the surface film in series
// with half a wall cell. Both directions must use the same resistance before division by their own capacity.
SIM_HD inline float surface_factor(const Chemistry& chem, int a, int b, float ka, float kb) {
  if (a != chem.air && b != chem.air) return 1.f;
  const int wall = a == chem.air ? b : a;
  if (chem.state[wall] != kSolid && chem.state[wall] != kPowder) return 1.f;
  constexpr float kFilm = 8.f;  // W/(m² K), still air at a wall in the seasonal model
  const float k = a == chem.air ? kb : ka;
  return k / (k + 0.5f * *chem.cell_size_m * kFilm);
}

SIM_HD inline float heat_share(const Chemistry& chem, int a, int b, bool surfaces = false) {
  const float ca = chem.density[a] * chem.heat_capacity[a], cb = chem.density[b] * chem.heat_capacity[b];
  const float ka = chem.diffusivity[a] * ca, kb = chem.diffusivity[b] * cb;
  if (ca <= 0 || ka + kb <= 0) return 0;
  const float factor = *chem.heat_speedup * *chem.tick_s / (*chem.cell_size_m * *chem.cell_size_m);
  const float raw = 2.f * ka * kb / (ka + kb) * factor;
  float cap = .125f * (ca < cb ? ca : cb);
  if (surfaces) cap *= surface_factor(chem, a, b, ka, kb);
  return (raw < cap ? raw : cap) / ca;
}

SIM_HD inline uint16_t stochastic_temp(float t, uint32_t index, uint32_t seed) {
  const uint32_t mix = (index + seed) * 0x9e3779b1U;
  const uint32_t draw = ((mix ^ (mix >> 15U)) * 0x85ebca6bU) >> 16U;
  return static_cast<uint16_t>((float_bits(t) + draw) >> 16U);
}

}  // namespace sim
