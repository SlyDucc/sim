#include "worlds/worlds.h"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "replay.h"

#ifdef TEST_DEVICE_WORLDS
#include "worlds/device_worlds.cuh"
#endif

namespace {

template <class Fn>
bool rejects(const Fn& fn) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

bool validation() {
  sim::Worlds empty(sim::make_grid(4, 6, 8, 0));
  empty.advance();
  auto worlds = replay::fixture();
  const auto batch = worlds.batch();
  const auto size = sim::workspace_bytes(batch.grid, batch.chem.kinds, false);
  std::vector<std::byte> memory(size + 1);
  const auto space = std::span(memory);
  sim::Schedule invalid;
  invalid.rates[3] = 0;
  return rejects([] { sim::make_grid(3, 4, 4); }) && rejects([] { sim::make_grid(4, 4, 4, -1); }) &&
         rejects([] { sim::make_grid(8, 8, 8, std::numeric_limits<int>::max()); }) &&
         rejects([] { sim::material_id("unknown"); }) && rejects([&] { worlds.advance(invalid); }) &&
         rejects([&] { worlds.advance({.season_ticks = -1}); }) &&
         rejects([&] { sim::run_ticks(batch, {}, space.first(size - 1)); }) &&
         rejects([&] { sim::run_ticks(batch, {}, space.subspan(1)); });
}

bool inline_rounding() {
  auto chem = sim::default_catalog();
  const float factor = 3.f * *chem.tick_s;
  chem.contract = false;
  const float separate = chem.multiply_add(factor, -10.f, 1.f);
  chem.contract = true;
  const float fused = chem.multiply_add(factor, -10.f, 1.f);
  if (separate == -0.5f && fused == -0x1.000002p-1f) return true;
  std::cerr << "Inline charge update gave " << std::hexfloat << separate << " separate and " << fused << " fused\n";
  return false;
}

bool computed_addend() {
  // Runtime operands let the installed client expose contraction across an inlined call.
  const volatile float factor = 0.15f;
  const volatile float delta = -10.f;
  const float change = factor * delta;
  const float value = sim::Chemistry{}.multiply_add(1.f, 1.f, change);
  if (value == -0.5f) return true;
  std::cerr << "Computed charge transfer expected -0.5, got " << std::hexfloat << value << '\n';
  return false;
}

}  // namespace

int main() try {
  if (!inline_rounding() || !computed_addend()) return 1;
  replay::check_worlds([](sim::Worlds& worlds, sim::Schedule plan) { worlds.advance(plan); });
  replay::check_charge_ties(
      [](sim::Worlds& worlds, sim::Schedule plan) {
        auto batch = worlds.batch();
        batch.chem.contract = true;
        std::vector<std::byte> workspace(sim::workspace_bytes(batch.grid, batch.chem.kinds, false));
        sim::run_ticks(batch, plan, workspace);
      },
      "chargedmetal");
  replay::check_reserved_flow([](sim::Worlds& worlds, sim::Schedule plan, std::span<uint8_t> reserved) {
    auto batch = worlds.batch();
    batch.reserved = reserved.data();
    std::vector<std::byte> workspace(sim::workspace_bytes(batch.grid, batch.chem.kinds, true));
    sim::run_ticks(batch, plan, workspace);
  });
  if (!validation()) {
    std::cerr << "Invalid shape, workspace or schedule accepted\n";
    return 1;
  }
  auto worlds = replay::fixture();
  if (replay::digest(worlds, 0) != replay::kStart) return 1;
  auto split = worlds;
  auto plan = sim::pass_rates_for_ticks(4);
#ifdef TEST_DEVICE_WORLDS
  sim::DeviceWorlds device(split, nullptr);
  device.advance(plan);
  device.advance(plan);
  device.download(split);
#else
  split.advance(plan);
  split.advance(plan);
#endif
  plan.ticks = 8;
  worlds.advance(plan);
  for (int w = 0; w < 2; ++w) {
    if (worlds.ticks()[w] != 8 || replay::digest(worlds, w) != replay::kAfterEight[w] ||
        replay::digest(split, w) != replay::kAfterEight[w]) {
      std::cerr << "Replay mismatch after eight ticks in world " << w << '\n';
      return 1;
    }
  }
  auto fluid = replay::fixture();
  fluid.enable_flow();
  const int water = fluid.grid().index(4, 2, 1);
  if (fluid.cells().pressure_pa[water] <= 0) return 1;
  auto copy = fluid;
  fluid.advance();
  fluid.enable_flow();
  copy.advance();
  return replay::digest(fluid, 0) == replay::digest(copy, 0) ? 0 : 1;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
