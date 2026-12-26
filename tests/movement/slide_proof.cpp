#include <cstdint>

#include "movement/movement.h"

extern int nondet_int();
extern unsigned nondet_uint();

int main() {
  constexpr unsigned kX = 4, kY = 2, kZ = 1;
  const unsigned i = nondet_uint(), step = nondet_uint();
  __ESBMC_assume(i < 8 && (i & kY) && (step == kX || step == kZ || step == (kX | kZ)));

  sim::movement::Corner cells[8]{};
  bool open[8];
  for (int j = 0; j < 8; ++j) {
    const int source = nondet_int();
    __ESBMC_assume(source >= -1);
    const auto state = static_cast<int8_t>(nondet_uint() % 4u);
    cells[j].index = j;
    cells[j].source = source;
    cells[j].state = state;
    open[j] = source != -1 && state != sim::kSolid;
  }

  const unsigned axes = step | kY;
  bool path = false;
  for (unsigned first = 1; first <= 4; first *= 2) {
    if (!(axes & first) || !open[i ^ first]) continue;
    for (unsigned second = 1; second <= 4; second *= 2) {
      if (first == second || !(axes & second)) continue;
      if ((first | second) == axes || open[i ^ first ^ second]) path = true;
    }
  }
  __ESBMC_assert(sim::movement::slide_path(cells, i, step) == path,
                 "a shortest face path exists exactly when the slide path accepts");
}
