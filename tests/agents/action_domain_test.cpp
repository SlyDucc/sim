#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>

#include "agents/actions.h"

int main() {
  static_assert(sizeof(float) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559);
  using sim::Interaction;
  constexpr Interaction kCodes[] = {Interaction::None,  Interaction::Eat, Interaction::PickUp,
                                    Interaction::Place, Interaction::Dig, Interaction::Push};
  for (int i = 0; i <= std::numeric_limits<uint8_t>::max(); ++i) {
    const auto expected = i < 6 ? kCodes[i] : Interaction::None;
    if (sim::agents::action_detail::interaction(static_cast<uint8_t>(i)) != expected) {
      std::cerr << "Incorrect interaction for code " << i << '\n';
      return 1;
    }
  }

  uint64_t errors = 0;
  // The counter is wider than a float's representation. The last bit pattern cannot wrap it back to zero.
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : errors) schedule(static)
#endif
  for (uint64_t word = 0; word < (uint64_t{1} << 32U); ++word) {
    const auto value = std::bit_cast<float>(static_cast<uint32_t>(word));
    const float expected = std::isfinite(value) ? std::clamp(value, -1.f, 1.f) : 0.f;
    const float actual = sim::agents::action_detail::control(value);
    errors += std::bit_cast<uint32_t>(actual) != std::bit_cast<uint32_t>(expected);
  }
  if (errors) std::cerr << errors << " incorrect binary32 action values\n";
  return errors != 0;
}
