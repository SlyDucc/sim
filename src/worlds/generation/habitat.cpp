// Grow mixed-age stands on the banks of separate shallow pools.
#include "worlds/generation/habitat.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

#include "worlds/generation/internal.h"

namespace sim::generation {
namespace {

struct Site {
  int index;
  int distance;
  int pool;
  bool preferred;
  double season;
  double priority;
};

std::array<int, 4> neighbors(Grid g, int site) { return {site - g.stride(0), site + g.stride(0), site - 1, site + 1}; }

// Leave a dry route along the shell when the grid has an interior lane.
bool bank(Grid g, int site) {
  const auto inside = [](int i, int n) { return n < 6 || (i > 1 && i < n - 2); };
  return inside(g.x(site), g.nx) && inside(g.z(site), g.nz);
}

// A pool can cut off dry land at a narrow pass. Keep a connected path around each added water cell.
bool connected_bank(Grid g, const uint8_t* material, int site, uint8_t soil) {
  const int x = g.stride(0);
  bool previous = material[site + x - 1] == soil;
  int stretches = 0;
  for (int offset : {x, x + 1, 1, 1 - x, -x, -x - 1, -1, x - 1}) {
    const bool dry = material[site + offset] == soil;
    if (dry && !previous) ++stretches;
    previous = dry;
  }
  return stretches <= 1;
}

std::vector<int> springs(WorldCanvas world, Draws& draws, int area) {
  const auto g = world.grid;
  const auto soil = material_id("soil");
  std::vector<int> candidates;
  const int margin = std::clamp(std::min(g.nx, g.nz) / 6, 1, 4);
  for (int x = margin; x < g.nx - margin; ++x) {
    for (int z = margin; z < g.nz - margin; ++z) {
      const int i = g.index(x, habitat_floor(g), z);
      if (world.cells.material[i] == soil && bank(g, i)) candidates.push_back(i);
    }
  }
  draws.shuffle(candidates);
  const int radius = std::clamp(std::min(g.nx, g.nz) / 3, 2, 8);
  const int target = (area + 179) / 180;
  FloorMask reserved(static_cast<size_t>(g.nx) * g.nz);
  std::vector<int> centers;
  for (int i : candidates) {
    if (reserved[g.x(i) * g.nz + g.z(i)]) continue;
    centers.push_back(i);
    if (static_cast<int>(centers.size()) == target) break;
    for (int x = std::max(1, g.x(i) - radius); x <= std::min(g.nx - 2, g.x(i) + radius); ++x) {
      for (int z = std::max(1, g.z(i) - radius); z <= std::min(g.nz - 2, g.z(i) + radius); ++z) {
        reserved[x * g.nz + z] = 1;
      }
    }
  }
  return centers;
}

std::vector<Site> pools(WorldCanvas world, Draws& draws, int area, bool valleys) {
  const auto g = world.grid;
  const auto soil = material_id("soil"), water = material_id("water");
  auto* material = world.cells.material;
  const auto centers = springs(world, draws, area);
  std::vector<Site> sites;
  for (size_t n = 0; n < centers.size(); ++n) {
    const double season = (static_cast<double>(n) + draws.random()) / centers.size();
    int remaining = std::min(std::max(1, area / 10), valleys ? draws.integer(4, 9) : draws.integer(2, 6));
    std::vector<int> edge{centers[n]};
    while (!edge.empty() && remaining > 0) {
      const auto slot = draws.integer(static_cast<uint32_t>(edge.size()));
      const int i = edge[slot];
      edge[slot] = edge.back();
      edge.pop_back();
      if (material[i] != soil || !bank(g, i) || !connected_bank(g, material, i, soil)) continue;
      // Soil sinks in water. Keep the water at the same level as the bank.
      material[i] = water;
      sites.push_back({i, 0, static_cast<int>(n), false, season, 0.0});
      --remaining;
      for (int j : neighbors(g, i)) {
        if (material[j] == soil) edge.push_back(j);
      }
    }
  }
  return sites;
}

void banks(WorldCanvas world, Draws& draws, std::vector<Site>& sites) {
  const auto g = world.grid;
  const auto soil = material_id("soil"), clay = material_id("clay");
  auto* material = world.cells.material;
  const size_t water = sites.size();
  // The nearest pool sets the local age distribution, following the ground around ridges.
  FloorMask visited(g.n);
  for (size_t n = 0; n < sites.size(); ++n) {
    const auto site = sites[n];
    for (int i : neighbors(g, site.index)) {
      if (material[i] != soil || visited[i]) continue;
      visited[i] = 1;
      const int distance = site.distance + 1;
      sites.push_back({i, distance, site.pool, false, site.season, distance + 3.5 * draws.random()});
      if (distance > 3 || (distance == 3 && draws.random() < 0.5)) material[i] = clay;
    }
  }
  sites.erase(sites.begin(), sites.begin() + static_cast<std::ptrdiff_t>(water));
}

void washes(WorldCanvas world, Draws& draws, std::vector<Site>& sites, bool oases) {
  const auto g = world.grid;
  const auto rock = material_id("rock"), sand = material_id("sand"), soil = material_id("soil");
  // A shallow bed of rock keeps water from spreading through a second layer of soil.
  if (habitat_floor(g) > 1) {
    for (int x = 1; x < g.nx - 1; ++x) {
      for (int z = 1; z < g.nz - 1; ++z) world.cells.material[g.index(x, 1, z)] = rock;
    }
  }
  if (sites.empty()) return;
  // Some catchments retain soil near water. Plants on sand can bear fruit, but seeds need soil to sprout.
  const int count = std::ranges::max(sites, {}, &Site::pool).pool + 1;
  const auto rank = draws.permutation(count);
  for (auto& site : sites) {
    const int width = std::max(0, 3 - 5 * rank[site.pool] / count);
    world.cells.material[site.index] = site.distance <= width ? soil : sand;
    // Favor whole catchments so plants can spread onto sand without filling every germination site.
    site.preferred = oases && width >= 2;
    // Give the sandy shoulder four steps inland the same base priority as the nearest wet bank.
    if (width == 0) site.priority += 1 + std::abs(site.distance - 4) - site.distance;
  }
}

// Water sits one step below the ground. A stem on the last free bank would require a two-step climb.
bool blocks_exit(WorldCanvas world, const FloorMask& taken, int site) {
  const auto g = world.grid;
  const auto water = material_id("water");
  for (int i : neighbors(g, site)) {
    if (world.cells.material[i] != water) continue;
    const auto adjacent = neighbors(g, i);
    const auto free = [&](int j) {
      return !taken[j] && world.cells.material[j] != water && world.cells.material[j + g.nz] == world.chem.air;
    };
    if (std::ranges::count_if(adjacent, free) <= 2) return true;
  }
  return false;
}

void vegetation(WorldCanvas world, Draws& draws, int area, std::vector<Site>& sites) {
  const auto g = world.grid;
  const auto soil = material_id("soil"), clay = material_id("clay");
  const auto fruit = material_id("fruit"), plant = material_id("plant"), seed = material_id("seed");
  // Match the ecosystem's plant count at its mean stem height of two cells.
  const int stems = std::max(2, static_cast<int>(std::nearbyint(area * 0.018)));
  const int seeds = std::max(2, stems / 2), fruits = std::max(1, stems / 3);
  std::erase_if(sites, [&](const Site& s) { return !bank(g, s.index); });
  std::ranges::sort(sites, {}, [](const Site& site) { return std::pair{!site.preferred, site.priority}; });
  const int budget = std::min(area / 2, 2 * stems + seeds + fruits);
  int count = 0;
  FloorMask taken(g.n);
  for (const auto& site : sites) {
    if (site.distance == 1 && blocks_exit(world, taken, site.index)) continue;
    taken[site.index] = 1;
    sites[count++] = site;
    if (count == budget) break;
  }
  sites.resize(count);
  // Adjacent plants tend to ripen together. Individual variation keeps each stand mixed.
  for (auto& site : sites) site.season = 0.6 * site.season + 0.4 * draws.random();
  std::ranges::sort(sites, {}, &Site::season);
  for (int i = 0; i < count; ++i) {
    const auto& site = sites[i];
    const auto id = i >= count - fruits ? fruit : i < seeds ? seed : plant;
    const int above = site.index + g.nz;
    if (world.cells.material[site.index] == clay) world.cells.material[site.index] = soil;
    world.cells.material[above] = id;
    const double fraction = 0.5 * site.season + 0.3 * draws.random();
    const int max_age = std::clamp(world.chem.max_age[id], 0, 255);
    world.cells.age[above] = static_cast<uint8_t>(fraction * max_age);
  }
}

}  // namespace

void habitat(WorldCanvas world, std::string_view name) {
  const bool valleys = name != "groves";
  habitat_terrain(world, valleys);
  const int area = (world.grid.nx - 2) * (world.grid.nz - 2);
  constexpr uint64_t kWatershedSalt = 0x7761746572736864ULL;
  Draws draws(world.seed ^ kWatershedSalt);
  auto sites = pools(world, draws, area, valleys);
  banks(world, draws, sites);
  const bool sandy = name == "washes" || name == "oases";
  if (sandy) washes(world, draws, sites, name == "oases");
  vegetation(world, draws, area, sites);
  temperatures(world);
  world.hydrate(1, sandy ? 0.35f : 0.04f);
}

}  // namespace sim::generation
