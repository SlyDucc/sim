// Lay out open soil and separated rock formations for seeded habitat worlds.
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <vector>

#include "worlds/generation/draws.h"
#include "worlds/generation/habitat.h"

namespace sim::generation {
namespace {

// A pass on both sides lets two bodies move around a ridge in either direction.
constexpr int kPass = 2;
constexpr int kInset = 1 + kPass;

bool outcrop(Grid g, int cx, int cz, bool along_x, bool valleys, Draws& draws, const FloorMask& reserved,
             std::vector<int>& columns) {
  const int reach = std::min(valleys ? 6 : 2, ((along_x ? g.nx : g.nz) - 2 * kInset - 1) / 2);
  const int back = draws.integer(std::min(valleys ? 3 : 1, reach), reach + 1);
  const int front = draws.integer(std::min(valleys ? 3 : 1, reach), reach + 1);
  const int slope = draws.integer(-1, 2);
  const int width = valleys ? draws.integer(1, 3) : 1;
  columns.clear();
  for (int i = -back; i <= front; ++i) {
    const int center = i * slope / (valleys ? 3 : 2);
    const int radius = std::min({width, i + back, front - i});
    for (int j = center - radius; j <= center + radius; ++j) {
      const int x = cx + (along_x ? i : j), z = cz + (along_x ? j : i);
      if (x < kInset || z < kInset || x >= g.nx - kInset || z >= g.nz - kInset || reserved[x * g.nz + z]) {
        return false;
      }
      columns.push_back(x * g.nz + z);
    }
  }
  return true;
}

void ridges(WorldCanvas world, bool valleys) {
  const auto g = world.grid;
  const int rows = g.nx - 2 * kInset, cols = g.nz - 2 * kInset;
  if (rows < 3 || cols < 3) return;
  Draws draws(world.seed);
  const bool axis = draws.integer(2) == 0;
  const auto rock = material_id("rock");
  FloorMask reserved(static_cast<size_t>(g.nx) * g.nz);
  std::vector<int> columns;
  int remaining = std::max(1, ((g.nx - 2) * (g.nz - 2) + 64) / 128);
  for (int site : draws.permutation(rows * cols)) {
    const int cx = kInset + site / cols, cz = kInset + site % cols;
    if (reserved[cx * g.nz + cz]) continue;
    const bool along_x = draws.integer(valleys ? 4 : 2) == 0 ? !axis : axis;
    if (!outcrop(g, cx, cz, along_x, valleys, draws, reserved, columns)) continue;
    for (int c : columns) {
      const int x = c / g.nz, z = c % g.nz;
      // End at the shell so the spawn search cannot place bodies on an isolated summit.
      for (int y = 1; y < g.ny - 1; ++y) world.set(x, y, z, rock);
      for (int a = x - kPass; a <= x + kPass; ++a) {
        for (int b = z - kPass; b <= z + kPass; ++b) reserved[a * g.nz + b] = 1;
      }
    }
    if (--remaining == 0) break;
  }
}

}  // namespace

void habitat_terrain(WorldCanvas world, bool valleys) {
  const auto g = world.grid;
  const auto soil = material_id("soil");
  for (int x = 1; x < g.nx - 1; ++x) {
    for (int z = 1; z < g.nz - 1; ++z) {
      for (int y = 1; y <= habitat_floor(g); ++y) world.set(x, y, z, soil);
    }
  }
  ridges(world, valleys);
}

}  // namespace sim::generation
