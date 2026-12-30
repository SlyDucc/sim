// Partition a horizontal plane into overlapping searches with one writer per cell.
#pragma once

#include <algorithm>
#include <cstddef>

#include "worlds/state.h"

namespace sim::movement {

// Only neighboring tiles need an overlap. At the world boundary the search ends at the edge of the block.
struct PlaneTiles {
  static constexpr int kWidth = 32;
  static constexpr int kCapacity = kWidth * kWidth;

  int size_x, size_z;
  int halo_x, halo_z;
  int tiles_x, tiles_z;

  PlaneTiles(int nx, int nz, int halo) {
    const bool fits = nx <= kCapacity / nz;
    size_x = fits ? nx : std::min(nx, kWidth);
    size_z = fits ? nz : std::min(nz, kWidth);
    halo_x = nx > size_x ? halo : 0;
    halo_z = nz > size_z ? halo : 0;
    tiles_x = 1 + (nx - 1 - 2 * halo_x) / (size_x - 2 * halo_x);
    tiles_z = 1 + (nz - 1 - 2 * halo_z) / (size_z - 2 * halo_z);
  }

  size_t buffer_bytes() const { return 2 * sizeof(int) * size_x * size_z; }
  SIM_HD int count() const { return tiles_x * tiles_z; }

  struct Site {
    int x, z;
    bool owned;
  };

  SIM_HD Site site(int tile, int row, int col) const {
    if (count() == 1) return {row, col, true};
    const int tx = tile / tiles_z, tz = tile % tiles_z;
    const bool own_x = (tx == 0 || row >= halo_x) && (tx + 1 == tiles_x || row < size_x - halo_x);
    const bool own_z = (tz == 0 || col >= halo_z) && (tz + 1 == tiles_z || col < size_z - halo_z);
    return {tx * (size_x - 2 * halo_x) + row, tz * (size_z - 2 * halo_z) + col, own_x && own_z};
  }
};

}  // namespace sim::movement
