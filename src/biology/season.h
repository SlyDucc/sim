#pragma once

#include <cstdint>

#include "worlds/state.h"

namespace sim::ecology {

// The pass-rate clock can restart without changing the season. Follow the same wrapping tick as the world.
struct Season {
  const int32_t* tick;
  int step;
  int period;

  SIM_HD float daylight(int w, int x, int nx) const {
    if (!period) return 1.f;
    const auto now = static_cast<uint32_t>(tick[w]) + static_cast<uint32_t>(step);
    const auto elapsed = now % static_cast<uint32_t>(period);
    // A 512-part year keeps every daylight value, including the growth boundary, exact in bfloat16.
    const int time = static_cast<int>((uint64_t{512} * elapsed) / period);
    const int place = static_cast<int>((int64_t{512} * x) / nx);
    const int gap = time >= place ? time - place : place - time;
    const int distance = gap <= 256 ? gap : 512 - gap;
    return distance >= 192 ? 1.f : 0.25f + static_cast<float>(distance) * (1.f / 256.f);
  }
};

// Only seasonal loss of daylight can suspend the biological clock. A canopy can block growth all year.
SIM_HD inline bool dormant(const Chemistry& chem, int m, float daylight) {
  if (daylight >= 1.f || chem.max_age[m] <= 0) return false;
  bool grows = false;
  for (int slot = 0; slot < chem.emits; ++slot) {
    const int rule = m * chem.emits + slot;
    if (chem.emit_product[rule] < 0 || chem.emit_chance[rule] <= 0.f) continue;
    if (daylight >= chem.emit_min_light[rule]) return false;
    grows = true;
  }
  return grows;
}

}  // namespace sim::ecology
