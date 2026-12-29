// Share the exposed soil level between habitat terrain and vegetation placement.
#pragma once

#include <algorithm>

#include "worlds/generation.h"

namespace sim::generation {
constexpr int habitat_floor(Grid g) { return std::min(2, g.ny - 3); }

void habitat_terrain(WorldCanvas world, bool valleys);
}  // namespace sim::generation
