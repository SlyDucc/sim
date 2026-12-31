// Place terrain, water and features in the same column order for each seeded biome.
#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "worlds/generation/internal.h"

namespace sim::generation {
namespace {

using Columns = std::vector<int>;

struct Terrain {
  const WorldCanvas& world;
  Grid grid;
  Draws rng;
  Columns columns;
  std::vector<int> top;
  FloorMask wet, taken;

  explicit Terrain(const WorldCanvas& canvas)
      : world(canvas),
        grid(world.grid),
        rng(world.seed),
        wet(static_cast<size_t>(grid.nx) * grid.nz),
        taken(wet.size()) {
    columns.reserve(static_cast<size_t>(grid.nx - 2) * (grid.nz - 2));
    for (int x = 1; x < grid.nx - 1; ++x) {
      for (int z = 1; z < grid.nz - 1; ++z) columns.push_back(x * grid.nz + z);
    }
  }

  int span() const { return std::min(grid.nx, grid.nz); }

  int count(double density, int lo, int hi) const {
    return std::clamp(static_cast<int>(std::nearbyint(columns.size() * density)), lo, hi);
  }

  uint8_t& material(int column, int y) const {
    return world.cells.material[grid.index(column / grid.nz, y, column % grid.nz)];
  }

  void ground(std::vector<int> levels, std::string_view surface = "soil", std::string_view under = "soil",
              int depth = 1) {
    top = std::move(levels);
    const auto upper = material_id(surface), lower = material_id(under);
    for (int c : columns) {
      top[c] = std::clamp(top[c], 1, grid.ny - 3);
      for (int y = 1; y <= top[c]; ++y) material(c, y) = y > top[c] - depth ? upper : lower;
    }
  }

  void pond(int radius) {
    const int rx = std::max(1, std::min(radius, (grid.nx - 4) / 2));
    const int rz = std::max(1, std::min(radius, (grid.nz - 4) / 2));
    const int cx = grid.nx - 2 > 2 * rx ? rng.integer(1 + rx, grid.nx - 1 - rx) : grid.nx / 2;
    const int cz = grid.nz - 2 > 2 * rz ? rng.integer(1 + rz, grid.nz - 1 - rz) : grid.nz / 2;
    for (int x = std::max(1, cx - rx); x <= std::min(grid.nx - 2, cx + rx); ++x) {
      const double dx = static_cast<double>(x - cx) / rx;
      for (int z = std::max(1, cz - rz); z <= std::min(grid.nz - 2, cz + rz); ++z) {
        const double dz = static_cast<double>(z - cz) / rz;
        if (dx * dx + dz * dz <= 1.) wet[x * grid.nz + z] = 1;
      }
    }
  }

  void flood(int depth, bool clay_floor) {
    const auto water = material_id("water"), clay = material_id("clay");
    for (int c : columns) {
      if (!wet[c]) continue;
      const int bottom = std::max(1, top[c] - depth + 1);
      if (clay_floor && bottom > 1) material(c, bottom - 1) = clay;
      for (int y = bottom; y <= top[c]; ++y) material(c, y) = water;
    }
  }

  bool near(int c, const FloorMask& target, int reach) const {
    const int cx = c / grid.nz, cz = c % grid.nz;
    for (int x = std::max(1, cx - reach); x <= std::min(grid.nx - 2, cx + reach); ++x) {
      for (int z = std::max(1, cz - reach); z <= std::min(grid.nz - 2, cz + reach); ++z) {
        if (target[x * grid.nz + z]) return true;
      }
    }
    return false;
  }

  Columns dry(const FloorMask& target = {}, int reach = 0) const {
    Columns free;
    for (int c : columns) {
      if (!wet[c] && !taken[c] && (target.empty() || near(c, target, reach))) free.push_back(c);
    }
    return free;
  }

  void scatter(Columns free, std::string_view name, int total, int height = 1, int max_height = 0) {
    if (total <= 0 || free.empty()) return;
    const auto id = material_id(name);
    rng.shuffle(free);
    for (int i = 0; i < std::min(total, static_cast<int>(free.size())); ++i) {
      const int c = free[i];
      if (taken[c]) continue;
      const int size = max_height ? rng.integer(height, max_height + 1) : height;
      for (int y = top[c] + 1; y <= std::min(top[c] + size, grid.ny - 2); ++y) {
        if (material(c, y) != world.chem.air) break;
        material(c, y) = id;
        taken[c] = 1;
      }
    }
  }
};

void wetland(Terrain& t) {
  t.ground(heights(t.rng, t.grid, 2, std::min(4, t.grid.ny - 4), 3));
  const int ponds = t.count(1. / 60, 2, 6);
  for (int i = 0; i < ponds; ++i) t.pond(t.rng.integer(1, std::max(2, t.span() / 8) + 1));
  t.flood(t.rng.integer(1, 3), true);
  const auto clay = material_id("clay");
  for (int c : t.dry(t.wet, 1)) {
    if (t.rng.random() < 0.4) t.material(c, t.top[c]) = clay;
  }
  t.scatter(t.dry(t.wet, 2), "plant", t.count(0.04, 3, 30), 1, 2);
  t.scatter(t.dry(t.wet, 3), "seed", t.count(0.02, 2, 16));
  t.scatter(t.dry(), "fruit", t.count(0.01, 1, 8));
}

void arid(Terrain& t) {
  t.ground(heights(t.rng, t.grid, 2, std::min(5, t.grid.ny - 4), 4), "sand", "soil", 2);
  t.pond(std::max(1, t.span() / 10));
  t.flood(2, true);
  const auto soil = material_id("soil");
  const auto banks = t.dry(t.wet, 2);
  for (int c : banks) t.material(c, t.top[c]) = soil;
  t.scatter(banks, "plant", t.count(0.015, 2, 8));
  t.scatter(t.dry(t.wet, 3), "fruit", t.count(0.008, 1, 5));
  t.scatter(t.dry(), "rock", t.count(0.04, 1, 40), 2);
  t.scatter(t.dry(), "seed", t.count(0.006, 1, 6));
}

void forest(Terrain& t) {
  t.ground(heights(t.rng, t.grid, 2, std::min(5, t.grid.ny - 4), 3));
  t.pond(std::max(1, t.span() / 12));
  t.flood(1, false);
  t.scatter(t.dry(), "wood", t.count(0.05, 3, 48), 2, 4);
  const auto trunks = t.taken;
  t.scatter(t.dry(trunks, 1), "plant", t.count(0.03, 2, 24));
  t.scatter(t.dry(trunks, 2), "fruit", t.count(0.02, 2, 16));
  t.scatter(t.dry(), "seed", t.count(0.01, 1, 8));
}

int quantile(const std::vector<int>& sorted, double q) {
  const double index = q * (sorted.size() - 1);
  const auto i = static_cast<size_t>(index);
  const double fraction = index - i;
  const int a = sorted[i], b = sorted[i + 1];
  return static_cast<int>(fraction < 0.5 ? a + (b - a) * fraction : b - (b - a) * (1. - fraction));
}

void highlands(Terrain& t) {
  t.ground(heights(t.rng, t.grid, 2, std::max(2, t.grid.ny - 4), 4), "soil", "rock");
  std::vector<int> levels;
  levels.reserve(t.columns.size());
  for (int c : t.columns) levels.push_back(t.top[c]);
  std::sort(levels.begin(), levels.end());
  const int high = quantile(levels, 0.6);
  const int level = std::max(2, quantile(levels, 0.12));
  const auto low = std::upper_bound(levels.begin(), levels.end(), level) - levels.begin();
  if (low / static_cast<double>(levels.size()) <= 0.3) {
    const auto water = material_id("water");
    for (int c : t.columns) {
      if (t.top[c] > level) continue;
      t.top[c] = std::min(t.top[c], level - 1);
      for (int y = t.top[c] + 1; y <= level; ++y) t.material(c, y) = water;
      t.wet[c] = 1;
    }
  }
  // Fruit draws include the original plant sites. Overlaps consume a pick without a replacement.
  auto upland = t.dry();
  std::erase_if(upland, [&](int c) { return t.top[c] < high; });
  t.scatter(upland, "plant", t.count(0.02, 2, 16), 2);
  t.scatter(upland, "fruit", t.count(0.015, 2, 12));
  t.scatter(t.dry(t.wet, 2), "seed", t.count(0.01, 1, 8));
}

void scatter_equal(Terrain& t, const std::array<std::string_view, 3>& names, int total) {
  for (int i = 0; i < 3; ++i) t.scatter(t.dry(), names[i], total / 3 + (i < total % 3));
}

void wind_plain(Terrain& t) {
  t.ground(std::vector<int>(t.wet.size(), 2), "soil", "rock");
  const int usable = static_cast<int>(t.columns.size()) - 1;
  const int food = std::min(t.count(0.04, 3, 48), usable);
  scatter_equal(t, {"plant", "fruit", "seed"}, food);
  // Empty parallel rows let air pass on both sides of every initial windbreak, whichever way the wind blows.
  const int row = t.rng.integer(0, 2);
  const int col = t.rng.integer(0, 2);
  auto sites = t.dry();
  std::erase_if(sites, [&](int c) { return (c / t.grid.nz) % 2 != row || (c % t.grid.nz) % 2 != col; });
  t.scatter(sites, "wood", std::min(t.count(0.10, 1, 144), usable - food));
}

void flat(Terrain& t, bool distractors) {
  t.ground(std::vector<int>(t.wet.size(), 2));
  const int usable = static_cast<int>(t.columns.size()) - 1;
  const int food = std::min(t.count(0.04, 3, 48), distractors ? std::max(1, usable / 4) : usable);
  scatter_equal(t, {"plant", "fruit", "seed"}, food);
  if (distractors) scatter_equal(t, {"sand", "rock", "wood"}, std::min(t.count(0.12, 3, 144), usable - food));
}

}  // namespace

void subsoil(WorldCanvas world, float saturation, std::optional<int> width) {
  // A separate stream keeps the surface and buried strip paired across water levels (check_plain_water).
  Draws rng(world.seed + 0x6cab);
  const auto g = world.grid;
  const bool across_x = rng.integer(0, 2) == 0;
  const int across = (across_x ? g.nx : g.nz) - 2;
  const int along = (across_x ? g.nz : g.nx) - 2;
  const int span = width.value_or(across);
  const int last = across - span + 1;
  const auto clay = material_id("clay");
  const auto capacity = world.chem.water_capacity[clay];
  if (!(capacity >= 0.f && capacity <= 1.f)) throw std::invalid_argument("invalid clay water capacity");
  const auto moisture = static_cast<uint8_t>(std::nearbyint(255.f * capacity * saturation));
  int start = rng.integer(1, last + 1);
  for (int u = 1; u <= along; ++u) {
    if (u > 1 && (u - 1) % 4 == 0) start = std::clamp(start + rng.integer(-1, 2), 1, last);
    for (int v = start; v < start + span; ++v) {
      const int x = across_x ? v : u;
      const int z = across_x ? u : v;
      world.set(x, 1, z, clay);
      world.cells.moisture[g.index(x, 1, z)] = moisture;
    }
  }
}

void biome(WorldCanvas world, std::string_view name) {
  if (world.grid.ny < 6 && (name == "wetland" || name == "arid" || name == "forest")) {
    throw std::invalid_argument("high - low < 0: biome needs at least 6 vertical cells");
  }
  Terrain terrain(world);
  int steps = 12;
  float saturation;
  if (name == "wetland") {
    wetland(terrain);
    saturation = 0.40f;
  } else if (name == "arid") {
    arid(terrain);
    saturation = 0.f;
  } else if (name == "forest") {
    forest(terrain);
    saturation = 0.32f;
  } else if (name == "highlands") {
    highlands(terrain);
    saturation = 0.38f;
  } else if (name == "wind_plain") {
    wind_plain(terrain);
    steps = 0;
    saturation = 0.45f;
  } else if (name == "flat_forage" || name == "flat_distractors") {
    flat(terrain, name == "flat_distractors");
    steps = 0;
    saturation = 0.45f;
  } else {
    throw std::invalid_argument("unknown environment");
  }
  temperatures(world);
  world.hydrate(steps, saturation);
  world.stagger_ages();
}

}  // namespace sim::generation
