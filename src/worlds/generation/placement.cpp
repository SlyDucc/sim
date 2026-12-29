// Place extra food and select starting cells in one generated world.
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "agents/environment.h"
#include "worlds/generation.h"
#include "worlds/generation/draws.h"

namespace sim {
namespace {

void check_materials(Grid grid, std::span<const uint8_t> material, const Chemistry& chem) {
  const auto expected = make_grid(grid.nx, grid.ny, grid.nz);
  if (grid.worlds != 1 || grid.n != expected.n || material.size() != static_cast<size_t>(expected.n)) {
    throw std::invalid_argument("expected one material grid matching the world shape");
  }
  if (chem.kinds != default_catalog().kinds || !chem.state || chem.air < 0 || chem.air >= chem.kinds) {
    throw std::invalid_argument("placement requires the standard material catalog order");
  }
  if (std::any_of(material.begin(), material.end(), [&](uint8_t id) { return id >= chem.kinds; })) {
    throw std::invalid_argument("invalid material ID");
  }
}

std::vector<int> food_sites(Grid grid, std::span<const uint8_t> material, const Chemistry& chem,
                            std::span<const uint8_t> edible) {
  std::vector<int> sites;
  for (int x = 1; x < grid.nx - 1; ++x) {
    for (int z = 1; z < grid.nz - 1; ++z) {
      for (int y = grid.ny - 2; y > 0; --y) {
        const int site = grid.index(x, y, z);
        const auto ground = material[site];
        if (chem.empty[ground]) continue;
        const auto state = chem.state[ground];
        if (y < grid.ny - 2 && (state == kSolid || state == kPowder) && !edible[ground]) {
          sites.push_back(site + grid.nz);
        }
        break;
      }
    }
  }
  return sites;
}

void check_spawn_count(std::span<const Position> spots, int count) {
  if (count <= 0) throw std::invalid_argument("agent count must be positive");
  if (spots.size() < static_cast<size_t>(count)) {
    throw std::invalid_argument("only " + std::to_string(spots.size()) + " spawn cells for " + std::to_string(count) +
                                " agents on this grid and seed");
  }
  if (spots.size() > std::numeric_limits<int>::max()) throw std::invalid_argument("too many spawn cells");
}

std::vector<Position> cluster_spawns(std::span<const Position> spots, int count, uint64_t seed) {
  const Position anchor = spots[generation::Draws(seed).integer(static_cast<uint32_t>(spots.size()))];
  std::vector<std::pair<int64_t, size_t>> ranks;
  ranks.reserve(spots.size());
  for (size_t i = 0; i < spots.size(); ++i) {
    const auto dx = std::abs(static_cast<int64_t>(spots[i][0]) - anchor[0]);
    const auto dz = std::abs(static_cast<int64_t>(spots[i][2]) - anchor[2]);
    ranks.emplace_back(std::max(dx, dz), i);
  }
  // The original index breaks distance ties and sets the final agent order.
  std::partial_sort(ranks.begin(), ranks.begin() + count, ranks.end());
  ranks.resize(count);
  std::sort(ranks.begin(), ranks.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
  std::vector<Position> result;
  result.reserve(count);
  for (const auto& rank : ranks) result.push_back(spots[rank.second]);
  return result;
}

}  // namespace

void scatter_food(Grid grid, std::span<uint8_t> material, Chemistry chem, uint64_t seed, double density,
                  std::span<const uint8_t> edible, std::span<const uint8_t> foods) {
  if (!std::isfinite(density) || density < 0) {
    throw std::invalid_argument("extra_food_density must be finite and 0 or more");
  }
  check_materials(grid, material, chem);
  const auto kinds = static_cast<size_t>(chem.kinds);
  if (edible.empty()) edible = {default_body_tables().edible, kinds};
  if (!chem.empty || edible.size() != kinds) throw std::invalid_argument("invalid empty or edible table");
  if (std::any_of(foods.begin(), foods.end(), [&](uint8_t id) { return id >= chem.kinds; })) {
    throw std::invalid_argument("invalid food material ID");
  }
  if (density == 0) return;
  const std::array defaults{material_id("plant"), material_id("fruit"), material_id("seed")};
  if (foods.empty()) foods = defaults;

  auto sites = food_sites(grid, material, chem, edible);
  const double target = std::nearbyint(std::min(density, 1.0) * (grid.nx - 2) * (grid.nz - 2));
  const auto count = std::min(static_cast<size_t>(target), sites.size());
  if (!count) return;
  constexpr uint64_t kFoodSeedSalt = 7919;
  if (seed > UINT64_MAX - kFoodSeedSalt) throw std::invalid_argument("extra food seed exceeds uint64 range");
  generation::Draws(seed + kFoodSeedSalt).shuffle(sites);
  for (size_t i = 0; i < count; ++i) material[sites[i]] = foods[i % foods.size()];
}

std::vector<Position> safe_spawn_spots(Grid grid, std::span<const uint8_t> material, Chemistry chem) {
  check_materials(grid, material, chem);
  const auto fire = material_id("fire");
  const auto water = material_id("water");
  const auto passable = [&](uint8_t id) { return chem.state[id] == kLiquid || chem.state[id] == kGas; };
  std::vector<Position> spots;
  for (int x = 1; x < grid.nx - 1; ++x) {
    for (int y = 1; y < grid.ny - 1; ++y) {
      for (int z = 1; z < grid.nz - 1; ++z) {
        const int site = grid.index(x, y, z);
        const auto cell = material[site];
        const auto below = material[site - grid.nz];
        if (cell == fire || cell == water || below == fire || below == water) continue;
        if (passable(cell) && !passable(below)) spots.push_back({x, y, z});
      }
    }
  }
  return spots;
}

std::vector<Position> choose_spawns(std::span<const Position> spots, int count, bool cluster, uint64_t seed) {
  check_spawn_count(spots, count);
  if (cluster) return cluster_spawns(spots, count, seed);
  if (count == 1) return {spots[spots.size() / 2]};

  // NumPy linspace rounds the step before multiplication, which affects near-half indices.
  const double step = static_cast<double>(spots.size() - 1) / (count - 1);
  std::vector<Position> result;
  result.reserve(count);
  for (int i = 0; i < count - 1; ++i) result.push_back(spots[static_cast<size_t>(std::nearbyint(i * step))]);
  result.push_back(spots.back());
  return result;
}

std::vector<Position> sample_spawns(std::span<const Position> spots, int count, uint64_t seed) {
  check_spawn_count(spots, count);
  std::vector<Position> result(spots.begin(), spots.end());
  // Keep each ground column at the same rank when a plant raises its starting position.
  const auto column_order = [](const Position& p) { return Position{p[0], p[2], p[1]}; };
  std::ranges::sort(result, {}, column_order);
  result.erase(std::unique(result.begin(), result.end()), result.end());
  check_spawn_count(result, count);

  // Separate the partial Fisher-Yates shuffle from the terrain draws for the same seed.
  constexpr uint64_t kSpawnSalt = 0x737061776e696e67ULL;
  generation::Draws draws(seed ^ kSpawnSalt);
  for (int i = 0; i < count; ++i) {
    const int j = draws.integer(i, static_cast<int>(result.size()));
    std::swap(result[i], result[j]);
  }
  result.resize(count);
  return result;
}

}  // namespace sim
