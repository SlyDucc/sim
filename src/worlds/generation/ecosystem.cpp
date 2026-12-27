// Build a seeded pond, its banks and the surrounding ecosystem in one world.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "worlds/generation/internal.h"

namespace sim::generation {
namespace {

using Columns = std::vector<int>;

struct Terrain {
  Grid grid;
  Cells cells;
  Draws rng;
  Columns land;
  std::vector<int> top;
  std::vector<int> pond_distance;
  FloorMask occupied;

  explicit Terrain(const WorldCanvas& world)
      : grid(world.grid),
        cells(world.cells),
        rng(world.seed),
        pond_distance(static_cast<size_t>(grid.nx) * grid.nz, std::max(grid.nx, grid.nz)),
        occupied(pond_distance.size()) {
    for (int x = 1; x < grid.nx - 1; ++x) {
      for (int z = 1; z < grid.nz - 1; ++z) land.push_back(x * grid.nz + z);
    }
  }

  int x(int col) const { return col / grid.nz; }
  int z(int col) const { return col % grid.nz; }
  int index(int col, int offset = 0) const { return grid.index(x(col), top[col] + offset, z(col)); }
  uint8_t& material(int col, int offset = 0) const { return cells.material[index(col, offset)]; }
  bool fits(int col, int offset) const { return top[col] + offset < grid.ny - 1; }
  std::array<int, 4> neighbors(int col) const { return {col + grid.nz, col - grid.nz, col + 1, col - 1}; }
  int distance(int a, int b) const { return std::max(std::abs(x(a) - x(b)), std::abs(z(a) - z(b))); }

  Columns bank(int limit) const {
    Columns free;
    for (int col : land) {
      if (!occupied[col] && pond_distance[col] > 0 && pond_distance[col] <= limit) free.push_back(col);
    }
    return free;
  }

  Columns pick(Columns candidates, int count) {
    rng.shuffle(candidates);
    if (static_cast<int>(candidates.size()) > count) candidates.resize(count);
    return candidates;
  }
};

// Each sweep propagates the minimum plus one step through the preceding row and column.
// Together they give the minimum over all sources plus their eight-neighbor distance.
void clamp_slopes(const Terrain& t, std::vector<int>& values) {
  const auto relax = [&](int col, int step) {
    const int row = col - step * t.grid.nz;
    const int previous = std::min({values[row - 1], values[row], values[row + 1], values[col - step]});
    values[col] = std::min(values[col], previous + 1);
  };
  for (int col : t.land) relax(col, 1);
  for (auto it = t.land.rbegin(); it != t.land.rend(); ++it) relax(*it, -1);
}

int pond_radius(Draws& rng, int size) {
  const int radius = rng.integer(std::max(1, size / 6), std::max(2, size / 4) + 1);
  return std::min(radius, std::max(1, (size - 5) / 2));
}

int pond_center(Draws& rng, int size, int radius) {
  if (size - 2 - radius <= radius + 2) return rng.integer(radius, size - radius);
  return rng.integer(radius + 2, size - 2 - radius);
}

void carve_pond(Terrain& t) {
  const Grid g = t.grid;
  const int high = std::max(1, g.ny - 4);
  const int level = std::min(3, high);
  t.top = heights(t.rng, g, level, high, 3);
  const int rx = pond_radius(t.rng, g.nx);
  const int rz = pond_radius(t.rng, g.nz);
  const int cx = pond_center(t.rng, g.nx, rx);
  const int cz = pond_center(t.rng, g.nz, rz);
  const int depth = t.rng.integer(2, 4);
  std::vector<int> shore_distance(t.top.size());
  for (int col : t.land) {
    const double dx = static_cast<double>(t.x(col) - cx) / rx;
    const double dz = static_cast<double>(t.z(col) - cz) / rz;
    if (dx * dx + dz * dz <= 1.0) {
      t.pond_distance[col] = 0;
      shore_distance[col] = depth;
    }
  }
  clamp_slopes(t, t.pond_distance);
  clamp_slopes(t, shore_distance);
  // The bedrock shell counts as shore but cannot lower the neighboring soil.
  for (int col = 0; col < g.nx * g.nz; ++col) {
    if (t.x(col) == 0 || t.x(col) == g.nx - 1 || t.z(col) == 0 || t.z(col) == g.nz - 1) t.top[col] = high;
    if (t.pond_distance[col] <= 1) t.top[col] = level;
  }
  clamp_slopes(t, t.top);

  const auto soil = material_id("soil"), rock = material_id("rock"), clay = material_id("clay");
  const auto water = material_id("water");
  for (int col : t.land) {
    for (int y = 1; y <= t.top[col]; ++y) t.cells.material[g.index(t.x(col), y, t.z(col))] = soil;
    if (t.pond_distance[col] != 0) continue;
    const int bottom = std::max(1, level - shore_distance[col] + 1);
    if (bottom > 1 && t.rng.random() < 0.5) t.material(col, bottom - 1 - level) = t.rng.random() < 0.5 ? rock : clay;
    for (int y = bottom; y <= level; ++y) t.material(col, y - level) = water;
  }
}

void place_minerals(Terrain& t) {
  const auto clay = material_id("clay"), rock = material_id("rock"), sand = material_id("sand");
  Columns outcrops;
  for (int col : t.land) {
    if (t.pond_distance[col] == 1 && t.rng.random() < 0.5) t.material(col) = clay;
    if (t.x(col) >= 2 && t.x(col) <= t.grid.nx - 3 && t.z(col) >= 2 && t.z(col) <= t.grid.nz - 3 &&
        t.pond_distance[col] > 0) {
      outcrops.push_back(col);
    }
  }
  for (int col : t.pick(outcrops, std::max(1, static_cast<int>(outcrops.size()) / 12))) t.material(col) = rock;

  std::erase_if(outcrops, [&](int col) { return t.pond_distance[col] < 2; });
  for (int col : t.pick(outcrops, 1)) {
    for (int spot : {col, col + t.grid.nz, col + 1}) {
      t.material(spot, 1) = sand;
      t.occupied[spot] = 1;
    }
    if (t.fits(col, 2)) t.material(col, 2) = sand;
  }
}

Columns place_wood(Terrain& t) {
  const int count = std::clamp(static_cast<int>(std::nearbyint(t.land.size() * 0.014)), 2, 12);
  const auto wood = material_id("wood");
  for (int limit : {2, 3, 99}) {
    auto cluster = t.pick(t.bank(limit), count);
    if (cluster.empty()) continue;
    int index = 0;
    for (int col : cluster) {
      t.material(col, 1) = wood;
      t.occupied[col] = 1;
      if (++index % 3 == 0 && t.fits(col, 2)) t.material(col, 2) = wood;
    }
    return cluster;
  }
  return {};
}

Columns fire_spots(const Terrain& t) {
  const auto wood = material_id("wood");
  Columns preferred, fallback;
  for (int col : t.land) {
    const int dist = t.pond_distance[col];
    if (!dist || t.occupied[col]) continue;
    for (int next : t.neighbors(col)) {
      if (t.occupied[next] && t.material(next, 1) == wood) {
        (dist >= 2 && dist <= 3 ? preferred : fallback).push_back(col);
        break;
      }
    }
  }
  const auto& spots = preferred.empty() ? fallback : preferred;
  Columns grounded;
  for (int col : spots) {
    for (int next : t.neighbors(col)) {
      if (t.occupied[next] && t.top[next] == t.top[col] && t.material(next, 1) == wood) {
        grounded.push_back(col);
        break;
      }
    }
  }
  return grounded.empty() ? spots : grounded;
}

void place_oil(Terrain& t, const Columns& fires) {
  const auto oil = material_id("oil");
  bool placed = false;
  for (int col : fires) {
    for (int next : t.neighbors(col)) {
      if (t.pond_distance[next] != 0) continue;
      t.material(next) = oil;
      placed = true;
      break;
    }
  }
  if (placed || fires.empty()) return;
  const int first = fires.front();
  Columns nearest;
  for (int col : t.land) {
    if (!t.pond_distance[col] && t.distance(col, first) == t.pond_distance[first]) nearest.push_back(col);
  }
  if (!nearest.empty()) t.material(nearest[t.rng.integer(0, static_cast<int>(nearest.size()))]) = oil;
}

void place_fire(Terrain& t, const Chemistry& chem, Columns& cluster) {
  const auto fire = material_id("fire"), wood = material_id("wood"), air = material_id("air");
  const auto burn = static_cast<uint8_t>(std::clamp(chem.burn_ticks[fire], 0, 255));
  const auto fires = t.pick(fire_spots(t), t.land.size() >= 200 ? 2 : 1);
  for (int col : fires) {
    t.material(col, 1) = fire;
    t.cells.burn[t.index(col, 1)] = burn;
    t.occupied[col] = 1;
    if (!t.fits(col, 2)) continue;
    t.material(col, 2) = wood;
    cluster.push_back(col);
    for (int next : t.neighbors(col)) {
      if (t.top[next] == t.top[col] && t.material(next, 1) == wood && t.material(next, 2) == air) {
        t.material(next, 2) = wood;
        break;
      }
    }
  }
  place_oil(t, fires);
}

void place_vegetation(Terrain& t, const Columns& cluster) {
  const auto plant = material_id("plant"), seed = material_id("seed"), fruit = material_id("fruit");
  const auto soil = material_id("soil");
  const auto soil_bank = [&](int limit) {
    auto spots = t.bank(limit);
    std::erase_if(spots, [&](int col) { return t.material(col) != soil; });
    return spots;
  };
  const auto near_wood = [&](int col) {
    return std::ranges::any_of(cluster, [&](int other) { return t.distance(col, other) <= 2; });
  };
  const int count = std::clamp(static_cast<int>(std::nearbyint(t.land.size() * 0.018)), 2, 16);
  Columns plants;
  for (int limit : {3, 5, 99}) {
    plants = t.pick(soil_bank(limit), count);
    if (!plants.empty()) break;
  }
  if (!cluster.empty() && !std::ranges::any_of(plants, near_wood)) {
    auto spots = soil_bank(99);
    std::erase_if(spots, [&](int col) { return !near_wood(col); });
    for (int col : t.pick(spots, 1)) plants.push_back(col);
  }
  for (int col : plants) {
    const int height = t.rng.integer(1, 4);
    for (int i = 1; i <= height && t.fits(col, i); ++i) t.material(col, i) = plant;
    t.occupied[col] = 1;
  }

  // Both permutations start with the same bank. Fruit skips any spots taken by seeds.
  const auto scatter = t.bank(5);
  for (int col : t.pick(scatter, std::max(2, count / 2))) {
    t.material(col, 1) = seed;
    t.occupied[col] = 1;
  }
  int remaining = std::max(1, count / 3);
  for (int col : t.pick(scatter, count)) {
    if (t.occupied[col]) continue;
    t.material(col, 1) = fruit;
    if (--remaining == 0) break;
  }
}
}  // namespace

void ecosystem(WorldCanvas world) {
  Terrain terrain(world);
  carve_pond(terrain);
  place_minerals(terrain);
  auto cluster = place_wood(terrain);
  place_fire(terrain, world.chem, cluster);
  place_vegetation(terrain, cluster);
  temperatures(world);
  world.hydrate(16, 0.35f);
  world.stagger_ages();
}
}  // namespace sim::generation
