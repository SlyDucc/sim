#pragma once

#include "worlds/state.h"

namespace sim {

// The partitionable JAX generator uses the high and low halves of a logical array index.
// A split and a fold both return the two words, while a uint32 draw uses their XOR.
SIM_HD inline Key threefry(Key key, uint64_t index) {
  const uint32_t keys[] = {key.a, key.b, key.a ^ key.b ^ 0x1bd11bdaU};
  constexpr unsigned kRotations[] = {13, 15, 26, 6, 17, 29, 16, 24};
  uint32_t a = key.a + static_cast<uint32_t>(index >> 32U);
  uint32_t b = key.b + static_cast<uint32_t>(index);
#ifdef __CUDACC__
#pragma unroll
#endif
  for (unsigned group = 0; group < 5; ++group) {
#ifdef __CUDACC__
#pragma unroll
#endif
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned r = kRotations[4 * (group & 1U) + j];
      a += b;
      b = ((b << r) | (b >> (32 - r))) ^ a;
    }
    a += keys[(group + 1) % 3];
    b += keys[(group + 2) % 3] + group + 1;
  }
  return {a, b};
}

SIM_HD inline Key split(Key key, uint32_t index) { return threefry(key, index); }

SIM_HD inline uint32_t bits(Key key, uint64_t index) {
  const auto pair = threefry(key, index);
  return pair.a ^ pair.b;
}

// In x64 mode JAX concatenates the words of each draw, high word first.
SIM_HD inline uint64_t bits64(Key key, uint64_t index) {
  const auto pair = threefry(key, index);
  return (static_cast<uint64_t>(pair.a) << 32U) | pair.b;
}

SIM_HD inline float uniform(Key key, uint64_t index) { return static_cast<float>(bits(key, index) >> 9U) * 0x1p-23f; }

SIM_HD inline double uniform64(Key key, uint64_t index) {
  return static_cast<double>(bits64(key, index) >> 12U) * 0x1p-52;
}

SIM_HD inline int randint(Key key, uint64_t index, int bound) {
  const auto n = static_cast<uint32_t>(bound);
  const auto high = bits(split(key, 0), index);
  const auto low = bits(split(key, 1), index);
  const uint32_t multiplier = (uint64_t{1} << 32U) % n;
  return static_cast<int>(((high % n) * multiplier + low % n) % n);
}

SIM_HD inline int randint64(Key key, uint64_t index, int bound) {
  const auto n = static_cast<uint64_t>(bound);
  const auto high = bits64(split(key, 0), index);
  const auto low = bits64(split(key, 1), index);
  const auto two_to_32_mod_n = (uint64_t{1} << 32U) % n;
  const auto two_to_64_mod_n = (two_to_32_mod_n * two_to_32_mod_n) % n;
  return static_cast<int>(((high % n) * two_to_64_mod_n + low % n) % n);
}

}  // namespace sim
