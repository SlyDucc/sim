// Paint sandbox presets inside the bedrock shell.
#include <algorithm>
#include <optional>
#include <stdexcept>

#include "worlds/generation/internal.h"

namespace sim::generation {
namespace {

struct Paint {
  std::optional<float> temp{};
  uint8_t burn{};
  uint8_t age{};
};

void box(const WorldCanvas& world, Position lo, Position hi, std::string_view name, Paint paint = {}) {
  const auto grid = world.grid;
  for (int axis = 0; axis < 3; ++axis) {
    if (lo[axis] > hi[axis]) std::swap(lo[axis], hi[axis]);
    lo[axis] = std::max(1, lo[axis]);
    hi[axis] = std::min(grid.extent(axis) - 2, hi[axis]);
  }
  const auto id = material_id(name);
  const auto temp = to_bf16(paint.temp.value_or(world.chem.start_temp[id]));
  for (int x = lo[0]; x <= hi[0]; ++x) {
    for (int y = lo[1]; y <= hi[1]; ++y) {
      for (int z = lo[2]; z <= hi[2]; ++z) {
        world.cells.store(grid.index(x, y, z), {id, temp, 0, paint.burn, paint.age, 0});
      }
    }
  }
}

}  // namespace

void sandbox(WorldCanvas world, std::string_view name) {
  const auto grid = world.grid;
  const int x = grid.nx / 2, z = grid.nz / 2;
  box(world, {1, 1, 1}, {grid.nx - 2, 2, grid.nz - 2}, "soil");
  if (name == "empty") return;
  if (name == "water_cycle") {
    box(world, {x - 2, 3, z - 2}, {x + 2, 4, z + 2}, "water", {.temp = 130.f});
    const int top = grid.ny - 3;
    // A reversed vapor box would replace the hot pool on short grids.
    if (top >= 5) box(world, {x - 2, std::max(top - 1, 5), z - 2}, {x + 2, top, z + 2}, "vapor", {.temp = 10.f});
  } else if (name == "fire_cycle") {
    box(world, {x - 2, 3, z - 2}, {x + 2, 4, z + 2}, "wood");
    box(world, {x - 1, 3, z - 1}, {x + 1, 3, z + 1}, "wood", {.burn = 3});
    box(world, {x - 1, 4, z - 1}, {x + 1, 4, z + 1}, "fire", {.burn = 2});
    box(world, {x, 3, z}, {x, 3, z}, "fire", {.burn = 2});
  } else if (name == "plant_cycle") {
    box(world, {x - 3, 3, z - 2}, {x - 1, 3, z + 2}, "water");
    box(world, {x, 3, z - 2}, {x + 2, 3, z + 2}, "seed");
    box(world, {x, 3, z - 1}, {x + 1, 3, z + 1}, "plant");
    box(world, {x + 2, 4, z}, {x + 2, 4, z}, "plant");
    for (int dz : {-2, 2}) box(world, {x + 2, 3, z + dz}, {x + 2, 3, z + dz}, "plant", {.age = 84});
    world.hydrate(12, 0.4f);
  } else if (name == "support_collapse") {
    const int beam = std::min(grid.ny - 3, 7);
    box(world, {x - 3, 3, z}, {x - 3, beam, z}, "wood");
    box(world, {x - 3, beam, z}, {x + 3, beam, z}, "wood");
    box(world, {x + 2, beam, z - 1}, {x + 3, beam, z + 1}, "wood");
    const int platform = std::min(grid.ny - 2, beam + 2);
    box(world, {x + 1, platform, z - 1}, {x + 3, platform, z + 1}, "wood");
  } else if (name == "powder_flow") {
    const int pile = std::min(grid.ny - 3, 8);
    box(world, {x - 2, pile - 1, z - 2}, {x + 2, pile, z + 2}, "sand");
    box(world, {x - 1, pile + 1, z - 1}, {x + 1, pile + 1, z + 1}, "sand");
  } else {
    throw std::invalid_argument("unknown sandbox preset");
  }
}

}  // namespace sim::generation
