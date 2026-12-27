// Check terrain replay against mixed calls to NumPy 2.5.5 default_rng.
#include "worlds/generation/draws.h"

#include <cstdint>
#include <exception>
#include <iostream>
#include <vector>

int main() try {
  sim::generation::Draws draw(UINT64_MAX);
  if (draw.integer(-1, 2) != 0 || draw.random() != 0x1.b0ccb3ebe6704p-1 || draw.integer(1U << 31U) != 1460346173U) {
    std::cerr << "Integer and double draws diverged\n";
    return 1;
  }
  if (draw.integer(1) != 0 || draw.permutation(11) != std::vector<int>{8, 6, 3, 2, 5, 0, 4, 7, 1, 9, 10}) {
    std::cerr << "Permutation diverged after a singleton draw\n";
    return 1;
  }
  std::vector<char> values{'a', 'b', 'c', 'd', 'e', 'f'};
  draw.shuffle(values);
  if (values != std::vector<char>{'c', 'a', 'f', 'b', 'd', 'e'} || draw.random() != 0x1.11f39c30e3fd2p-2) {
    std::cerr << "Shuffle or subsequent draw diverged\n";
    return 1;
  }

  sim::generation::Draws rejection(1);
  if (rejection.integer((1U << 30U) + 1) != 549564285U || rejection.integer(1U << 31U) != 1621709875U) {
    std::cerr << "Bounded integer rejection diverged\n";
    return 1;
  }
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
