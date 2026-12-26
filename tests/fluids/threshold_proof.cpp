#include <cmath>

#include "fluids/flow.h"

extern float nondet_float();

int main() {
  const float speed = nondet_float(), reduced = nondet_float();
  __ESBMC_assume(std::isfinite(speed) && std::isfinite(reduced));
  const float expected = copysignf(fmaxf(reduced, 0.f), speed);
  const float limited = sim::fluid::limit_speed(speed, reduced);
  __ESBMC_assert(sim::float_bits(limited) == sim::float_bits(expected), "face threshold preserves signed speeds");
}
