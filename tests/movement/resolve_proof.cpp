#include <cstdint>

#include "movement/movement.h"

extern bool nondet_bool();
extern unsigned char nondet_uchar();
extern float nondet_float();

struct Spread {
  bool operator()(const sim::movement::Corner&, int) const { return nondet_bool(); }
};

int main() {
  constexpr sim::Grid kGrid{4, 4, 4, 64, 1};
  sim::movement::Block region(kGrid, 0, 0);
  region.ok_x = nondet_bool();
  region.ok_y = nondet_bool();
  region.ok_z = nondet_bool();
  const bool flip = nondet_bool();

  sim::movement::Corner cells[8]{};
  int initial[8];
  bool locked[8];
  for (int i = 0; i < 8; ++i) {
    const auto state = static_cast<int8_t>(nondet_uchar() % 4u);
    const bool reserved = nondet_bool();
    initial[i] = reserved ? -1 : i;
    locked[i] = reserved || state == sim::kSolid;
    cells[i] = {i, initial[i], nondet_float(), state, nondet_uchar(), 0, false};
  }

#ifdef POWDER
  region.resolve<true>(cells, flip, nullptr, Spread{});
#else
  uint8_t masks[8];
  for (auto& mask : masks) mask = nondet_uchar();
  region.resolve<false>(cells, flip, masks, Spread{});
#endif

  int source[8];
  for (int i = 0; i < 8; ++i) {
    const unsigned mirror = static_cast<unsigned>(i) ^ 5u;
    const auto& corner = cells[flip ? mirror : i];
    __ESBMC_assert(corner.index == i, "mirroring keeps each corner exactly once");
    if (locked[i]) {
      __ESBMC_assert(corner.source == initial[i], "a solid or reserved site never initiates a move");
    } else {
      __ESBMC_assert(corner.source >= 0 && corner.source < 8, "movable parcel has an in-block source");
    }
    source[i] = initial[i] == -1 ? i : corner.source;
  }
  for (int i = 0; i < 8; ++i) {
    __ESBMC_assert(source[i] == i || !locked[source[i]], "a move never takes a locked parcel");
    __ESBMC_assert(source[source[i]] == i, "every accepted swap is reciprocal");
  }
}
