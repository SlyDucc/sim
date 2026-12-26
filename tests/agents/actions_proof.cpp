#include <bit>
#include <cmath>
#include <cstdint>

#include "agents/actions.h"

extern int nondet_int();
extern unsigned char nondet_uchar();
extern float nondet_float();
extern bool nondet_bool();

int main() {
  namespace detail = sim::agents::action_detail;
  const int coordinate = nondet_int(), extent = nondet_int();
  __ESBMC_assume(extent >= 4);
  const int clipped = detail::clip(coordinate, extent);
  __ESBMC_assert(clipped >= 0 && clipped < extent, "coordinate is in bounds");
  __ESBMC_assert(coordinate < 0         ? clipped == 0
                 : coordinate >= extent ? clipped == extent - 1
                                        : clipped == coordinate,
                 "coordinate chooses the closest cell");

  using sim::Interaction;
  constexpr Interaction kCodes[] = {Interaction::None,  Interaction::Eat, Interaction::PickUp,
                                    Interaction::Place, Interaction::Dig, Interaction::Push};
  const auto code = nondet_uchar();
  const auto expected = code < 6 ? kCodes[code] : Interaction::None;
  __ESBMC_assert(detail::interaction(code) == expected, "unknown codes are idle");

  const float command = nondet_float();
  const float value = detail::control(command);
  const float bounded = command > 1.f ? 1.f : command < -1.f ? -1.f : command;
  const float target = std::isfinite(command) ? bounded : 0.f;
  __ESBMC_assert(value >= -1.f && value <= 1.f, "motion stays in range");
  __ESBMC_assert(std::bit_cast<uint32_t>(value) == std::bit_cast<uint32_t>(target),
                 "nonfinite commands become zero and finite commands saturate");

  const auto column = static_cast<sim::Motion>(nondet_uchar() % sim::kMotionWidth);
  const int channel = nondet_uchar() % 4;
  float motion[sim::kMotionWidth]{}, signal[4]{};
  motion[column] = signal[channel] = command;
  const detail::Command action{motion, expected, signal};
  __ESBMC_assert(sim::float_bits(action[column]) == sim::float_bits(target), "motion reads the sanitized column");
  const int direction = (target > 0.33f) - (target < -0.33f);
  __ESBMC_assert(detail::step(action[column]) == direction, "motion uses strict turn thresholds");

  const bool allowed = nondet_bool();
  const float heard = allowed && (target < -0.2f || target > 0.2f) ? target : 0.f;
  __ESBMC_assert(sim::float_bits(detail::vocal(action, channel, allowed)) == sim::float_bits(heard),
                 "vocal channels apply the threshold to sanitized inputs");
}
