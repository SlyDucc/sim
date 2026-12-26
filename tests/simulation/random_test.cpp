#include "simulation/random.h"

#include <array>
#include <cstdint>
#include <iostream>

int main() {
  // CPU JAX 0.12.1, seed 42, tick 8, reaction pass 2, partitionable Threefry.
  const auto key = sim::split({0, 42}, 130);
  const auto draw = sim::split(key, 0);
  if (key.a != 1543987088U || key.b != 3650548751U || draw.a != 893696643U || draw.b != 2867603657U) {
    std::cerr << "fold_in or split changed\n";
    return 1;
  }
  constexpr std::array<uint32_t, 10> kExpected = {3495768711U, 1274499558U, 2176876633U, 1343155715U, 1150240513U,
                                                  586323499U,  550643767U,  1794394760U, 3081478391U, 2083939803U};
  constexpr std::array<int, 10> kDirections = {3, 1, 1, 5, 2, 3, 4, 3, 2, 5};
  // The same key with jax.enable_x64(True) and no explicit dtype.
  constexpr std::array<uint64_t, 10> kExpected64 = {0x650bfc42b556cec5ULL, 0x83193da1c8ee6c47ULL, 0xf5580dff74988da6ULL,
                                                    0x7b5dbd752b535376ULL, 0x8995be60cd1af961ULL, 0x8db2a577af40335cULL,
                                                    0xc7dc2290e70e0aa7ULL, 0xc77b962ead8fdca6ULL, 0x7b69177bccc2b78cULL,
                                                    0x8fb57852f3831d89ULL};
  constexpr std::array<int, 10> kDirections64 = {4, 4, 4, 3, 2, 2, 5, 1, 4, 3};
  for (unsigned i = 0; i < kExpected.size(); ++i) {
    if (sim::bits(draw, i) != kExpected[i] ||
        sim::uniform(draw, i) != static_cast<float>(kExpected[i] >> 9U) * 0x1p-23f ||
        sim::randint(draw, i, 6) != kDirections[i] || sim::bits64(draw, i) != kExpected64[i] ||
        sim::uniform64(draw, i) != static_cast<double>(kExpected64[i] >> 12U) * 0x1p-52 ||
        sim::randint64(draw, i, 6) != kDirections64[i]) {
      std::cerr << "Wrong random sample at " << i << '\n';
      return 1;
    }
  }
}
