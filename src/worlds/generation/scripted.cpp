// Place materials, spawn sites and irrigation landmarks for the scripted tasks.
#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

#include "worlds/generation/internal.h"

namespace sim::generation {
namespace {

std::vector<Position> shuffled_sites(const WorldCanvas& world, Position spawn, int x0, int z0, int z1) {
  std::vector<Position> sites;
  for (int x = x0; x < world.grid.nx - 2; ++x) {
    for (int z = z0; z < z1; ++z) {
      const Position site{x, 3, z};
      if (site != spawn) sites.push_back(site);
    }
  }
  Draws(world.seed).shuffle(sites);
  return sites;
}

void reachable(const WorldCanvas& world, Position spawn) {
  const auto grid = world.grid;
  const int cx = spawn[0], cz = spawn[2];
  std::vector<Position> ring;
  auto add = [&](int x, int z) {
    if (x > 0 && x < grid.nx - 1 && z > 0 && z < grid.nz - 1) ring.push_back({x, 3, z});
  };
  // The two passes share sites. Keeping both entries preserves the shuffle and the last paint at each site.
  for (int dx : {-2, -1, 1, 2}) {
    for (int dz = -2; dz <= 2; ++dz) add(cx + dx, cz + dz);
  }
  for (int dx : {-1, 0, 1}) {
    for (int dz : {-2, 3}) add(cx + dx, cz + dz);
  }
  Draws(world.seed).shuffle(ring);
  constexpr std::array kKinds{"fruit", "plant", "seed",  "sand", "soil",  "clay",
                              "ash",   "seed",  "fruit", "sand", "plant", "soil"};
  for (size_t i = 0; i < ring.size(); ++i) {
    const auto [x, y, z] = ring[i];
    world.set(x, y, z, material_id(kKinds[i % kKinds.size()]));
  }
  const int wx = std::min(cx + 2, grid.nx - 3), wz = std::min(cz + 2, grid.nz - 3);
  const auto fire = material_id("fire");
  for (int x : {wx, wx + 1}) world.set(x, 3, wz, material_id("water"));
  world.set(wx, 3, wz - 1, material_id("ash"));
  world.set(wx + 1, 3, wz + 1, fire);
  world.cells.burn[grid.index(wx + 1, 3, wz + 1)] =
      static_cast<uint8_t>(std::clamp(world.chem.burn_ticks[fire], 0, 255));
  world.set(cx, 3, cz, material_id("air"));
}

WorldLayout depth(const WorldCanvas& world) {
  const auto grid = world.grid;
  const int z0 = std::max(2, grid.nz / 2 - 4), z1 = std::min(grid.nz - 3, grid.nz / 2 + 3);
  const auto rock = material_id("rock"), water = material_id("water"), clay = material_id("clay");
  for (int x = 1; x <= 6; ++x) {
    for (int z = z0 - 1; z <= z1 + 1; ++z) {
      world.set(x, 1, z, rock);
      world.set(x, 2, z, rock);
      const bool basin = x > 1 && x < 6 && z >= z0 && z <= z1;
      world.set(x, 3, z, basin ? water : rock);
      world.set(x, 4, z, basin ? water : rock);
    }
  }
  std::vector<Position> berm;
  for (int z = z0; z <= z1; ++z) {
    world.set(6, 3, z, clay);
    berm.push_back({6, 3, z});
  }
  const Position spawn{grid.nx / 2 + 2, 3, (z0 + z1) / 2};
  const auto sites = shuffled_sites(world, spawn, 8, z0, z1 + 1);
  const auto [x, y, z] = sites.front();
  world.set(x, y, z, material_id("seed"));
  WorldLayout layout;
  layout.spawn.push_back(spawn);
  layout.fields["berm"] = std::move(berm);
  layout.fields["terrace"] = std::vector<int32_t>{7, grid.nx - 1, 1, grid.nz - 1, 3};
  return layout;
}

void adaptation(const WorldCanvas& world, Position spawn) {
  const auto sites = shuffled_sites(world, spawn, 2, 2, world.grid.nz - 2);
  const size_t each = std::clamp<size_t>(sites.size() / 12, 6, 18);
  const auto fruit = material_id("fruit"), seed = material_id("seed");
  for (size_t i = 0; i < std::min(sites.size(), each * 2); ++i) {
    const auto [x, y, z] = sites[i];
    world.set(x, y, z, i < each ? fruit : seed);
  }
}

}  // namespace

WorldLayout scripted(WorldCanvas world, std::string_view name) {
  const auto grid = world.grid;
  if (name == "depth" && (grid.nx < 12 || grid.ny < 6 || grid.nz < 10)) {
    throw std::invalid_argument("depth task needs a grid of at least 12 by 6 by 10");
  }
  if (name == "reachable" && (grid.ny < 6 || grid.nz < 6)) {
    throw std::invalid_argument("reachable task needs a grid of at least 4 by 6 by 6");
  }
  if (grid.ny < 6) throw std::invalid_argument("scripted tasks need a grid height of at least 6");
  const auto soil = material_id("soil");
  for (int x = 1; x < grid.nx - 1; ++x) {
    for (int z = 1; z < grid.nz - 1; ++z) {
      world.set(x, 1, z, soil);
      world.set(x, 2, z, soil);
    }
  }
  if (name == "depth") return depth(world);
  const Position spawn{grid.nx / 2, 3, grid.nz / 2};
  if (name == "reachable") {
    reachable(world, spawn);
  } else if (name == "adaptation") {
    adaptation(world, spawn);
  } else {
    throw std::invalid_argument("unknown scripted task");
  }
  return {.spawn = {spawn}, .fields = {}};
}

}  // namespace sim::generation
