#include "movement/movement.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

#include "movement/tiles.h"
#include "simulation/advance.h"

namespace {

bool check_tile_coverage(int nx, int nz, int reach) {
  const sim::movement::PlaneTiles tiles(nx, nz, reach);
  std::vector<int> writers(static_cast<size_t>(nx) * nz);
  for (int tile = 0; tile < tiles.count(); ++tile) {
    for (int row = 0; row < tiles.size_x; ++row) {
      for (int col = 0; col < tiles.size_z; ++col) {
        const auto [x, z, owned] = tiles.site(tile, row, col);
        if (x < 0 || z < 0) return false;
        if (!owned || x >= nx || z >= nz) continue;
        if (row < std::min(x, reach) || tiles.size_x - row - 1 < std::min(nx - x - 1, reach) ||
            col < std::min(z, reach) || tiles.size_z - col - 1 < std::min(nz - z - 1, reach)) {
          return false;
        }
        ++writers[x * nz + z];
      }
    }
  }
  return std::ranges::all_of(writers, [](int n) { return n == 1; });
}

bool check_movement_tiles() {
  using sim::movement::kDropReach;
  using sim::movement::kSupportReach;
  using sim::movement::PlaneTiles;
  for (int side : {4, 16, 32, 34, 48, 54, 64, 66, 128}) {
    for (int other : {16, 32, 34, 66, 128}) {
      for (int reach : {kDropReach, kSupportReach}) {
        if (!check_tile_coverage(side, other, reach)) {
          std::cerr << "Incomplete or overlapping tile coverage at " << side << 'x' << other << ", reach " << reach
                    << '\n';
          return false;
        }
      }
    }
  }
  if (PlaneTiles(64, 64, kDropReach).count() != 9 || PlaneTiles(128, 128, kDropReach).count() != 49) {
    std::cerr << "Downhill tiles reserve space outside the world\n";
    return false;
  }
  return true;
}

struct Serial {
  template <class Fn>
  void each(const char*, int worlds, int count, const Fn& fn) const {
    for (int w = 0; w < worlds; ++w) {
      for (int i = 0; i < count; ++i) fn(w, i);
    }
  }
};

enum Material : uint8_t { kAir, kWall, kWater, kSand, kGlass, kRock };

bool check_full_catalog(sim::Pass pass) {
  constexpr int kKinds = 256;
  constexpr uint8_t kLight = 254, kHeavy = 255;
  std::array<int8_t, kKinds> state{};
  std::array<float, kKinds> density{}, spread{}, heat{};
  state.fill(sim::kSolid);
  state[kAir] = sim::kGas;
  state[kLight] = state[kHeavy] = sim::kLiquid;
  density.fill(1.f);
  density[kLight] = 2.f;
  density[kHeavy] = 3.f;
  spread[kHeavy] = 1.f;
  pass.chem.kinds = kKinds;
  pass.chem.state = state.data();
  pass.chem.density = density.data();
  pass.chem.spread_chance = spread.data();
  pass.chem.heat_capacity = density.data();
  pass.chem.diffusivity = heat.data();
  const auto g = pass.grid;
  std::vector<std::byte> work(sim::workspace_bytes(g, kKinds, false));
  pass.coefficients = sim::detail::prepare(Serial{}, {g, pass.cells, pass.chem}, work.data());
  auto* material = pass.cells.material;
  for (const uint8_t neighbor : std::array<uint8_t, 2>{kAir, kLight}) {
    std::fill_n(material, g.n, kWall);
    material[g.index(2, 2, 2)] = kHeavy;
    material[g.index(3, 2, 2)] = neighbor;
    material[g.index(3, 1, 2)] = kAir;
    sim::move(Serial{}, pass);
    if (material[g.index(3, 2, 2)] != kHeavy || material[g.index(2, 2, 2)] != neighbor) return false;
  }
  return true;
}

}  // namespace

int main() {
  if (!check_movement_tiles()) return 1;
  // Expected changes from the JAX reference, CPU JAX 0.12.1, seed 44 and phase 0.
  constexpr int kSize = 14 * 36 * 8;
  const sim::Grid grid{14, 36, 8, kSize, 1};
  const int8_t state[] = {sim::kGas, sim::kSolid, sim::kLiquid, sim::kPowder, sim::kSolid, sim::kSolid};
  const float density[] = {1, 4000, 1000, 2000, 3000, 2500};
  const int32_t span[] = {0, 1000, 0, 0, 3, 0};
  const int8_t unsupported[] = {0, 0, 0, 0, sim::kBreak, sim::kFall};
  const int32_t product[] = {-1, -1, -1, -1, kWater, -1};
  const float spread[] = {0, 0, 1, 0, 0, 0};
  uint8_t rank[] = {0, 255, 2, 3, 255, 255};
  sim::Chemistry chemistry{};
  chemistry.kinds = 6;
  chemistry.state = state;
  chemistry.density = density;
  chemistry.span = span;
  chemistry.unsupported = unsupported;
  chemistry.break_into = product;
  chemistry.spread_chance = spread;

  alignas(16) std::array<std::byte, sizeof(float) * 4 * kSize> scratch{};
  std::array<uint8_t, kSize> material{}, age{}, burn{}, moisture{};
  std::array<int8_t, kSize> charge{};
  std::array<uint16_t, kSize> temp{}, light{};
  std::array<uint16_t, kSize / 8> odor{}, sound{};
  temp.fill(sim::to_bf16(20));
  const sim::Cells cells{material.data(), temp.data(), charge.data(), burn.data(), age.data(),
                         light.data(),    odor.data(), sound.data(),  nullptr,     moisture.data()};
  const sim::Key key{0, 44};
  const sim::Phase phase{key, {sim::split(key, 0), sim::split(key, 1)}, 0, true};
  const sim::Pass pass{grid, cells, chemistry, {scratch.data(), kSize * sizeof(float)}, &phase, {rank}};
  if (!check_full_catalog(pass)) {
    std::cerr << "The densest liquid did not move toward the drop in a 256-material catalog\n";
    return 1;
  }
  for (const bool powders : {false, true}) {
    material.fill(kWall);
    for (int z : {2, 4}) {
      const int drop = z == 2 ? 10 : 11;
      material[grid.index(2, 2, z)] = kWater;
      for (int x = 3; x <= drop; ++x) material[grid.index(x, 2, z)] = kAir;
      material[grid.index(drop, 1, z)] = kAir;
    }
    for (int y : {5, 35}) {
      material[grid.index(6, y, 6)] = kSand;
      material[grid.index(6, y - 1, 6)] = kAir;
    }
    sim::move(Serial{}, pass, powders);
    if (material[grid.index(3, 2, 2)] != (powders ? kAir : kWater) || material[grid.index(2, 2, 4)] != kWater ||
        material[grid.index(6, 4, 6)] != kSand || material[grid.index(6, 34, 6)] != (powders ? kAir : kSand)) {
      std::cerr << "Drop reach or powder shell changed. Powder mode " << powders << '\n';
      return 1;
    }
  }

  std::array<uint8_t, kSize> reserved{};
  reserved[grid.index(3, 3, 2)] = 1;
  for (const bool powders : {false, true}) {
    material.fill(kWall);
    material[grid.index(2, 3, 2)] = powders ? kSand : kWater;
    material[grid.index(3, 3, 2)] = kAir;
    material[grid.index(3, 2, 2)] = kAir;
    sim::move(Serial{}, pass, powders, reserved.data());
    if (material[grid.index(3, 2, 2)] != kAir) {
      std::cerr << "A diagonal slide crossed a reserved cell. Powder mode " << powders << '\n';
      return 1;
    }
  }

  // Both the hanging support path and the falling run cross the boundary between words.
  material.fill(kAir);
  for (int i = 0; i < kSize; ++i) age[i] = grid.y(i);
  material[grid.index(9, 29, 4)] = kGlass;
  for (int y = 30; y <= 33; ++y) material[grid.index(9, y, 4)] = kRock;
  for (int x = 0; x <= 4; ++x) material[grid.index(x, 32, 2)] = kGlass;
  for (int x : {2, 3}) material[grid.index(x, 31, 2)] = kGlass;
  sim::support(Serial{}, pass);
  if (material[grid.index(2, 31, 2)] != kGlass || material[grid.index(3, 31, 2)] != kWater ||
      material[grid.index(3, 32, 2)] != kGlass || material[grid.index(4, 32, 2)] != kWater) {
    std::cerr << "Support span changed across row 32\n";
    return 1;
  }
  for (int y = 29; y <= 33; ++y) {
    const int i = grid.index(9, y, 4);
    if (material[i] != (y == 33 ? kWater : kRock) || age[i] != (y == 33 ? 0 : y + 1)) {
      std::cerr << "Break product or payload displacement changed at row " << y << '\n';
      return 1;
    }
  }
}
