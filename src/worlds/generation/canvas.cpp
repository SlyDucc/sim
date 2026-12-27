// Initialize material fields and prepare a seeded landscape before the first tick.
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "simulation/random.h"
#include "worlds/generation/internal.h"

namespace sim {

void WorldCanvas::set(int x, int y, int z, uint8_t material) const {
  if (x <= 0 || x >= grid.nx - 1 || y <= 0 || y >= grid.ny - 1 || z <= 0 || z >= grid.nz - 1) {
    throw std::invalid_argument("world generator must place materials inside the shell");
  }
  if (material >= chem.kinds) throw std::invalid_argument("invalid material ID");
  const int i = grid.index(x, y, z);
  cells.store(i, {material, to_bf16(chem.start_temp[material]), 0, 0, 0, 0});
  cells.dig_progress[i] = 0;
}

void WorldCanvas::load_materials(std::span<const uint8_t> material) const {
  if (material.size() != static_cast<size_t>(grid.n)) {
    throw std::invalid_argument("expected one complete material grid");
  }
  const uint8_t shell = material_id("bedrock");
  for (int i = 0; i < grid.n; ++i) {
    if (material[i] >= chem.kinds) throw std::invalid_argument("invalid material ID");
    if (!grid.interior(i) && material[i] != shell) throw std::invalid_argument("expected a bedrock shell");
  }
  for (int i = 0; i < grid.n; ++i) {
    const uint8_t id = material[i];
    cells.store(i, {id, to_bf16(chem.start_temp[id]), 0, 0, 0, 0});
    cells.dig_progress[i] = 0;
  }
}

void WorldCanvas::hydrate(int steps, float saturation) const {
  if (steps < 0 || !std::isfinite(saturation) || saturation < 0 || saturation > 1) {
    throw std::invalid_argument("expected nonnegative hydration steps and saturation in [0,1]");
  }
  if (steps == 0 && saturation == 0.f) return;
  const Key key{0, static_cast<uint32_t>(seed)};
  const int32_t tick = 0;
  std::vector<std::byte> work(workspace_bytes(grid, chem.kinds, false));
  const Schedule schedule{.direct = true, .iterations = steps, .count = 1, .ops = {Operation::Hydrate}};
  const Batch batch{.grid = grid, .cells = cells, .chem = chem, .keys = &key, .tick = &tick, .saturation = &saturation};
  run_ticks(batch, schedule, work);
}

void WorldCanvas::stagger_ages(float max_fraction) const {
  if (!(max_fraction >= 0.f && max_fraction <= 1.f)) throw std::invalid_argument("expected age fraction in [0,1]");
  const auto key = split({0, static_cast<uint32_t>(seed)}, 0x5a17);
  for (int i = 0; i < grid.n; ++i) {
    const int age = std::max(0, chem.max_age[chem.id(cells.material[i])]);
    const float limit = std::floor(static_cast<float>(age) * max_fraction);
    cells.age[i] = static_cast<uint8_t>(static_cast<uint32_t>(uniform(key, i) * limit));
  }
}

namespace generation {
void temperatures(WorldCanvas world) {
  for (int i = 0; i < world.grid.n; ++i) {
    world.cells.temp[i] = to_bf16(world.chem.start_temp[world.cells.material[i]]);
  }
}

std::vector<int> heights(Draws& rng, Grid grid, int lo, int hi, int coarse) {
  std::vector<double> knots(static_cast<size_t>(coarse) * coarse);
  for (auto& knot : knots) knot = lo + (hi + 1 - lo) * rng.random();
  std::vector<int> result(static_cast<size_t>(grid.nx) * grid.nz);
  const double dx = static_cast<double>(coarse - 1) / (grid.nx - 1);
  const double dz = static_cast<double>(coarse - 1) / (grid.nz - 1);
  for (int x = 0; x < grid.nx; ++x) {
    const double u = x == grid.nx - 1 ? coarse - 1 : x * dx;
    const int a = std::min(static_cast<int>(u), coarse - 2);
    const double fx = u - a;
    for (int z = 0; z < grid.nz; ++z) {
      const double v = z == grid.nz - 1 ? coarse - 1 : z * dz;
      const int b = std::min(static_cast<int>(v), coarse - 2);
      const double fz = v - b;
      const int i = a * coarse + b;
      const double blend = knots[i] * (1 - fx) * (1 - fz) + knots[i + coarse] * fx * (1 - fz) +
                           knots[i + 1] * (1 - fx) * fz + knots[i + coarse + 1] * fx * fz;
      result[x * grid.nz + z] = std::clamp(static_cast<int>(std::floor(blend)), lo, hi);
    }
  }
  return result;
}
}  // namespace generation
}  // namespace sim
