#include "movement/movement.h"

#ifndef SIZE_X
#define SIZE_X 32
#define SIZE_Y 16
#define SIZE_Z 32
#endif

extern unsigned nondet_uint();

int main() {
  static_assert(SIZE_X >= 4 && SIZE_Y >= 4 && SIZE_Z >= 4);
  static_assert(SIZE_X % 2 == 0 && SIZE_Y % 2 == 0 && SIZE_Z % 2 == 0);
  constexpr int kSites = SIZE_X * SIZE_Y * SIZE_Z;
  constexpr sim::Grid kGrid{SIZE_X, SIZE_Y, SIZE_Z, kSites, 1};
  const unsigned block = nondet_uint(), corner = nondet_uint(), phase = nondet_uint();
  __ESBMC_assume(block < kSites / 8 && corner < 8 && phase < 8);
  const sim::movement::Block region(kGrid, static_cast<int>(block), phase);
  bool wall = false;
  const int site = region.index(corner, &wall);
  __ESBMC_assert(site >= 0 && site < kSites, "cell is in bounds");
  __ESBMC_assert(site == region.index(corner), "the optional shell flag does not affect the site");
  __ESBMC_assert(wall == !kGrid.interior(site), "shell matches the grid");

  const int x = (site / (SIZE_Y * SIZE_Z) + SIZE_X - static_cast<int>(phase & 1u)) % SIZE_X;
  const int y = (site / SIZE_Z % SIZE_Y + SIZE_Y - static_cast<int>((phase >> 1u) & 1u)) % SIZE_Y;
  const int z = (site % SIZE_Z + SIZE_Z - static_cast<int>((phase >> 2u) & 1u)) % SIZE_Z;
  const unsigned owner = ((x / 2) * (SIZE_Y / 2) + y / 2) * (SIZE_Z / 2) + z / 2;
  const unsigned local = (x % 2) * 4 + (y % 2) * 2 + (z % 2);
  __ESBMC_assert(owner == block && local == corner, "each site recovers its unique owner");
}
