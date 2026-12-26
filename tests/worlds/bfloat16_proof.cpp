#include <bit>
#include <cstdint>

#include "worlds/state.h"

extern uint32_t nondet_uint();

int main() {
  const uint32_t word = nondet_uint();
  const uint32_t magnitude = word & 0x7fffffffU;
  const auto stored = sim::to_bf16(std::bit_cast<float>(word));
  const uint32_t restored = sim::float_bits(sim::from_bf16(stored));
  __ESBMC_assert(restored == (static_cast<uint32_t>(stored) << 16U), "decode preserves all stored bits");
  if (magnitude > 0x7f800000U) {
    __ESBMC_assert(stored == 0x7fc0, "NaNs become the canonical quiet NaN");
  } else {
    __ESBMC_assert((restored >> 31U) == (word >> 31U), "rounding preserves the sign including negative zero");
    const uint64_t rounded = (uint64_t{magnitude} + 0x7fff + (magnitude / 65536) % 2) / 65536;
    __ESBMC_assert((stored & 0x7fffU) == rounded, "rounding agrees with the Lean magnitude formula");
  }
}
