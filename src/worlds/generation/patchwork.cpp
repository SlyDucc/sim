// Tile independently seeded biomes across one world without their side walls.
#include <algorithm>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>

#include "worlds/generation/internal.h"

namespace sim {
namespace {

std::span<const std::string_view> region_biomes(std::span<const std::string_view> names) {
  const auto choices = biome_names();
  if (names.empty()) return choices;
  if (names.size() > UINT32_MAX) throw std::invalid_argument("too many region biomes");

  std::set<std::string_view> unknown;
  for (auto name : names) {
    if (!std::ranges::binary_search(choices, name)) unknown.insert(name);
  }
  if (unknown.empty()) return names;

  std::ostringstream message;
  message << "unknown or empty region biomes [";
  for (auto name : unknown) {
    if (name != *unknown.begin()) message << ", ";
    const char quote = name.find('\'') != name.npos && name.find('"') == name.npos ? '"' : '\'';
    message << std::quoted(name, quote);
  }
  message << "]; choices: ";
  for (auto choice : choices) {
    if (choice != choices.front()) message << ", ";
    message << choice;
  }
  throw std::invalid_argument(message.str());
}

}  // namespace

std::vector<std::array<int, 2>> region_bounds(int size, int side) {
  if (side < 8) throw std::invalid_argument("region side must be 8 or more, got " + std::to_string(side));
  if (size < 4 || size % 2) throw std::invalid_argument("expected even grid axes >= 4 and int32 indices");

  // Round ties to even before dividing the interior into pairs of cells.
  const int interior = size - 2;
  int count = interior / side;
  const int64_t twice_remainder = 2LL * (interior % side);
  if (twice_remainder > side || (twice_remainder == side && count % 2)) ++count;
  count = std::max(1, count);

  const int64_t pairs = interior / 2;
  std::vector<std::array<int, 2>> spans;
  spans.reserve(count);
  int start = 1;
  for (int i = 1; i <= count; ++i) {
    const int stop = 1 + 2 * static_cast<int>(pairs * i / count);
    spans.push_back({start, stop});
    start = stop;
  }
  return spans;
}

std::vector<Region> patchwork_plan(Grid grid, uint64_t seed, const WorldOptions& options) {
  const auto names = region_biomes(options.region_biomes);
  const auto xs = region_bounds(grid.nx, options.region_side);
  const auto zs = region_bounds(grid.nz, options.region_side);
  generation::Draws rng(seed);
  std::vector<Region> plan;
  plan.reserve(xs.size() * zs.size());
  for (const auto& [x0, x1] : xs) {
    for (const auto& [z0, z1] : zs) {
      const auto biome = names[rng.integer(static_cast<uint32_t>(names.size()))];
      plan.push_back({x0, x1, z0, z1, std::string(biome), rng.integer(1U << 31U)});
    }
  }
  return plan;
}

void generation::patchwork(WorldCanvas world, const WorldOptions& options) {
  for (const auto& region : patchwork_plan(world.grid, world.seed, options)) {
    const int width = region.z1 - region.z0;
    const auto subgrid = make_grid(region.x1 - region.x0 + 2, world.grid.ny, width + 2);
    Worlds owner(subgrid);
    const auto cells = owner.cells();
    generate_world(subgrid, cells, region.seed, {.preset = region.biome}, world.chem);
    for (int x = region.x0; x < region.x1; ++x) {
      for (int y = 0; y < subgrid.ny; ++y) {
        const int src = subgrid.index(x - region.x0 + 1, y, 1);
        const int dst = world.grid.index(x, y, region.z0);
        std::copy_n(cells.material + src, width, world.cells.material + dst);
        std::copy_n(cells.temp + src, width, world.cells.temp + dst);
        std::copy_n(cells.burn + src, width, world.cells.burn + dst);
        std::copy_n(cells.moisture + src, width, world.cells.moisture + dst);
        std::copy_n(cells.age + src, width, world.cells.age + dst);
      }
    }
  }
}

}  // namespace sim
