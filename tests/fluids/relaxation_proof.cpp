#include <cmath>

#include "fluids/flow.h"

extern unsigned nondet_uint();
extern float nondet_float();
extern bool nondet_bool();

struct ShellSite {
  int index;

  template <size_t Length, class Fn>
  void each(const char (&)[Length], int, int, const Fn& fn) const {
    fn(0, index);
  }
};

int main() {
  constexpr sim::Grid kGrid{4, 4, 4, 64, 1};
  constexpr int kCells = kGrid.n;
  const int i = static_cast<int>(nondet_uint() % kCells);
  __ESBMC_assume(!kGrid.interior(i));

  sim::Phase phase{};
  phase.active = true;
  float pressure[kCells]{}, scratch[13 * kCells]{};
  sim::Pass p{};
  p.grid = kGrid;
  p.phases = &phase;
  p.cells.pressure_pa = pressure;
  p.scratch = {reinterpret_cast<std::byte*>(scratch), sizeof(pressure)};
  const ShellSite shell{i};

  float weight[kCells]{}, rounding[kCells]{};
  const float initial = nondet_float();
  __ESBMC_assume(std::isfinite(initial));
  pressure[i] = initial;
  weight[i] = nondet_float();
  rounding[i] = 1.f;
  sim::fluid::solve(shell, p, 1, {nullptr, nullptr, nullptr, weight, rounding});
  __ESBMC_assert(sim::float_bits(pressure[i]) == sim::float_bits(initial), "standalone shell pressure is unchanged");
  __ESBMC_assert(rounding[i] == 1.f, "standalone shell residual is unchanged");

  uint8_t material[kCells]{}, spills[3 * kCells]{};
  uint16_t temp[kCells]{};
  float velocity[3 * kCells]{}, displacement[3 * kCells]{};
  const int8_t state = nondet_bool() ? sim::kSolid : sim::kLiquid;
  const float density = nondet_float(), tick = nondet_float(), spacing = 1.f;
  __ESBMC_assume(std::isfinite(tick) && tick > 0.f);
  p.cells.material = material;
  p.cells.temp = temp;
  p.cells.velocity_m_s = velocity;
  p.cells.displacement = displacement;
  p.chem.kinds = 1;
  p.chem.state = &state;
  p.chem.density = &density;
  p.chem.tick_s = &tick;
  p.chem.cell_size_m = &spacing;
  auto* projected = p.scratch.get<float>(10);
  projected[i] = 1.f;
  pressure[i] = 1.f;
  if (nondet_bool()) {
    sim::fluid::project<true>(shell, p, 1, nullptr, spills);
  } else {
    sim::fluid::project<false>(shell, p, 1, nullptr, nullptr);
  }
  __ESBMC_assert(projected[i] == 0.f, "projected shell weight is zero");
  __ESBMC_assert(pressure[i] == 0.f, "projected shell pressure is zero");
}
