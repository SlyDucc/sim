#include "agents/actions.h"

#include <array>
#include <iostream>
#include <limits>

namespace {

// A subset of the default catalog with consecutive material IDs.
enum Material : uint8_t { kAir, kBedrock, kSand, kSoil, kClay, kBrick, kFruit, kRot, kWater };
constexpr int8_t kState[] = {sim::kGas,   sim::kSolid, sim::kPowder, sim::kPowder, sim::kPowder,
                             sim::kSolid, sim::kSolid, sim::kPowder, sim::kLiquid};
constexpr uint8_t kEmpty[] = {1, 0, 0, 0, 0, 0, 0, 0, 0};
constexpr int32_t kBreakInto[] = {-1, -1, -1, -1, -1, kClay, -1, -1, -1};
constexpr float kMass[] = {0.02f, 78, 25, 18.8f, 21.9f, 31.3f, 14.1f, 14.1f, 15.6f};
constexpr float kHardness[] = {0, 100, 0, 0, 0, 60, 10, 0, 0};
constexpr uint8_t kSteps[] = {1, 1, 1, 2, 3, 8, 1, 1, 1};
constexpr float kCosts[] = {0.5f, 0.5f, 1, 2, 8.0f / 3, 3.125f, 0.5f, 0.5f, 0.5f};
constexpr uint8_t kEdible[] = {0, 0, 0, 0, 0, 0, 1, 1, 0};
constexpr float kEnergy[] = {0, 0, 0, 0, 0, 0, 60, 5, 0};
constexpr float kToxicity[] = {0, 0, 0, 0, 0, 0, 0, 5, 0};
constexpr uint8_t kCarryable[] = {0, 0, 1, 0, 1, 1, 1, 0, 0};

constexpr sim::Grid kGrid{12, 8, 10, 12 * 8 * 10, 1};
struct Fixture {
  static constexpr int kMaxChannels = 127;
  uint8_t material[kGrid.n]{}, burn[kGrid.n]{}, age[kGrid.n]{}, progress[kGrid.n]{}, moisture[kGrid.n]{};
  uint16_t temp[kGrid.n]{}, sound[kGrid.n / 8]{};
  int8_t charge[kGrid.n]{};
  int32_t pos[6]{3, 1, 4, 4, 1, 4}, facing[2]{0, 2};
  float energy[2]{100, 100}, health[2]{100, 100}, signal[2 * kMaxChannels]{};
  uint8_t grounded[2]{}, alive[2]{1, 1}, inv_mat[6]{}, inv_age[6]{}, inv_burn[6]{}, inv_has[6]{}, inv_moisture[6]{};
  uint16_t inv_temp[6]{};
  sim::agents::AgentScratch scratch[2]{};
  int count = 1;
  sim::BodyConfig cfg{.inventory_size = 3};
  float motion[2 * sim::kMotionWidth]{}, voice[2 * kMaxChannels]{};
  uint8_t interaction[2]{};
  sim::Cells cells{material, temp, charge, burn, age, nullptr, nullptr, sound, progress, moisture};

  float* row(size_t i) { return motion + i * sim::kMotionWidth; }

  void run(uint32_t seed = 0, sim::Chemistry chem = {}) {
    const sim::Bodies bodies{pos,     facing,   energy,  health, nullptr, grounded, inv_mat,     inv_temp,
                             inv_age, inv_burn, inv_has, alive,  signal,  nullptr,  inv_moisture};
    const sim::BodyTables tables{nullptr, kMass,   kHardness, kSteps,  kCosts,    kEdible,
                                 nullptr, kEnergy, kToxicity, nullptr, kCarryable};
    chem.kinds = std::size(kState);
    chem.state = kState;
    chem.empty = kEmpty;
    chem.break_into = kBreakInto;
    const sim::agents::Scene s{kGrid, cells, bodies, chem, tables, cfg, count};
    sim::agents::apply_actions(s, motion, interaction, voice, {0, seed}, scratch);
  }
};

bool climb_and_aim() {
  Fixture f;
  const int target = kGrid.index(3, 3, 5);
  f.material[kGrid.index(3, 1, 5)] = kSand;
  f.material[target] = kSoil;
  // Clamping makes the forward and sideways magnitudes equal. Forward wins.
  f.motion[sim::kTurn] = 0.34f;
  f.motion[sim::kForward] = 3;
  f.motion[sim::kStrafe] = -4;
  f.motion[sim::kJump] = f.motion[sim::kPitch] = 1;
  f.motion[sim::kYaw] = 0.249f;
  f.interaction[0] = static_cast<uint8_t>(sim::Interaction::Dig);
  f.voice[0] = -4;
  f.run();
  if (f.pos[0] != 3 || f.pos[1] != 2 || f.pos[2] != 5 || f.facing[0] != 1 || !f.grounded[0]) return false;
  if (f.progress[target] != 1 || f.material[target] != kSoil || f.sound[27] != 0x403a || f.energy[0] != 97.25f) {
    return false;
  }
  const int diagonal = kGrid.index(3, 3, 6);
  f.material[diagonal] = kSoil;
  f.motion[sim::kTurn] = f.motion[sim::kForward] = 0.33f;
  f.motion[sim::kStrafe] = -0.33f;
  f.motion[sim::kJump] = -1;
  f.motion[sim::kYaw] = 0.25f;
  f.voice[0] = 0.2f;
  f.run();
  return f.facing[0] == 1 && f.progress[diagonal] == 1 && f.progress[target] == 1 && f.sound[27] == 0x403a &&
         f.energy[0] == 95;
}

bool inventory_and_food() {
  Fixture f;
  const int site = kGrid.index(4, 1, 4);
  f.inv_mat[0] = kFruit;
  f.inv_mat[2] = kRot;
  f.inv_has[0] = f.inv_has[2] = true;
  f.cells.store(site, {kClay, sim::to_bf16(25), -4, 2, 3, 90});
  f.progress[site] = 2;
  f.interaction[0] = static_cast<uint8_t>(sim::Interaction::PickUp);
  f.run();
  if (!f.inv_has[1] || f.inv_mat[1] != kClay || f.inv_moisture[1] != 90 || f.material[site] != kAir ||
      f.moisture[site] || f.charge[site] || f.progress[site]) {
    return false;
  }
  f.interaction[0] = static_cast<uint8_t>(sim::Interaction::Place);
  f.run();
  if (f.material[site] != kRot || f.inv_has[2]) return false;
  f.interaction[0] = static_cast<uint8_t>(sim::Interaction::Eat);
  f.run();
  if (f.material[site] != kAir || f.health[0] != 95 || f.energy[0] != 104.15f) return false;
  f.interaction[0] = static_cast<uint8_t>(sim::Interaction::Place);
  f.run();
  if (f.material[site] != kClay || f.moisture[site] != 90 || f.inv_has[1] || f.burn[site] != 2 || f.age[site] != 3 ||
      f.temp[site] != sim::to_bf16(25)) {
    return false;
  }
  // Inedible material blocks a meal from inventory, but an invalid target allows it.
  f.interaction[0] = static_cast<uint8_t>(sim::Interaction::Eat);
  f.run();
  if (!f.inv_has[0] || f.material[site] != kClay || f.energy[0] != 103.55f) return false;
  f.pos[0] = 10;
  f.run();
  return !f.inv_has[0] && f.material[site] == kClay && f.energy[0] == 163.2f && f.health[0] == 95;
}

bool shared_dig(bool parallel) {
  Fixture f;
  f.count = 2;
  f.cfg.parallel_actions = parallel;
  f.cfg.signal_channels = 3;
  f.pos[0] = 2;
  f.pos[2] = f.pos[5] = 2;
  const int site = kGrid.index(3, 1, 2);
  f.material[site] = kBrick;
  f.charge[site] = 5;
  f.progress[site] = 6;
  f.energy[0] = f.energy[1] = 4;
  f.interaction[0] = f.interaction[1] = static_cast<uint8_t>(sim::Interaction::Dig);
  f.voice[0] = 0.737192f;
  f.voice[1] = 0.288481f;
  f.voice[2] = 0.615689f;
  f.voice[3] = 0.293027f;
  f.voice[4] = 1.3f;
  f.voice[5] = -0.4f;
  f.run(2);
  if (f.material[site] != kClay || f.charge[site] || f.progress[site] || f.sound[21] != 0x3f9a || f.signal[4] != 1 ||
      f.signal[5] != -0.4f || sim::float_bits(f.energy[0]) != 0x3eebf658U ||
      sim::float_bits(f.energy[1]) != 0x3ee95128U) {
    return false;
  }

  // One hit left. Agent 1 breaks the brick first and agent 0 starts digging the clay.
  f.material[site] = kBrick;
  f.progress[site] = 7;
  f.energy[0] = f.energy[1] = 4;
  f.cfg.allow_signal = false;
  f.run(2);
  return f.material[site] == kClay && f.progress[site] == 1 && f.energy[0] == 4.f - (0.25f + kCosts[kClay]) &&
         f.energy[1] == 0.625f && !f.signal[0] && !f.signal[4];
}

bool opposing_pushes(bool parallel) {
  Fixture f;
  f.count = 2;
  f.cfg.parallel_actions = parallel;
  f.cells.moisture = nullptr;
  f.pos[0] = 2;
  f.pos[3] = 8;
  const int left = kGrid.index(4, 1, 4);
  const int right = kGrid.index(6, 1, 4);
  const int dest = kGrid.index(5, 1, 4);
  f.material[left] = kSand;
  f.cells.store(right, {kSand, sim::to_bf16(39), 5, 2, 9, 0});
  f.row(0)[sim::kForward] = f.row(1)[sim::kForward] = 1;
  f.interaction[0] = f.interaction[1] = static_cast<uint8_t>(sim::Interaction::Push);
  f.run(2);
  return f.material[left] == kSand && f.material[right] == kAir && f.material[dest] == kSand && f.charge[dest] == 5 &&
         !f.charge[right] && f.temp[dest] == sim::to_bf16(39) && f.age[dest] == 9 && f.burn[dest] == 2 &&
         f.energy[0] == 99.4f && f.energy[1] == 98.9f;
}

bool occupancy_and_gravity() {
  Fixture f;
  f.count = 2;
  f.pos[1] = 3;
  f.row(0)[sim::kForward] = 1;
  f.run();
  if (f.pos[0] != 3 || f.pos[1] != 2 || f.grounded[0]) return false;
  f.material[kGrid.index(3, 2, 4)] = kWater;
  f.material[kGrid.index(4, 2, 4)] = kBedrock;
  f.run();
  if (f.pos[1] != 2 || !f.grounded[0]) return false;
  f.material[kGrid.index(3, 2, 4)] = kAir;
  f.run();
  f.run();
  if (f.pos[0] != 3 || f.pos[1] != 1) return false;
  f.alive[1] = false;
  f.run();
  return f.pos[0] == 4 && f.pos[1] == 1 && f.grounded[0];
}

bool rounding(bool parallel, uint32_t expected, sim::Chemistry chem = {}) {
  Fixture f;
  f.count = 2;
  f.cfg.parallel_actions = parallel;
  f.cfg.signal_channels = 1;
  // At low energy the last bit of the signal reduction survives the subtraction.
  f.energy[0] = 0.5f;
  f.voice[0] = 0.200053f;
  f.voice[1] = -0.200053f;
  f.row(1)[sim::kTurn] = 1;
  f.run(0, chem);
  const auto actual = sim::float_bits(f.energy[0]);
  if (actual == expected) return f.signal[1] == -0.200053f;
  std::cerr << "Signal energy expected 0x" << std::hex << expected << ", got 0x" << actual << '\n';
  return false;
}

bool wide_signals(int channels, float initial_energy, uint32_t expected) {
  Fixture f;
  f.count = 2;
  f.cfg.signal_channels = channels;
  f.energy[0] = initial_energy;
  for (int j = 0; j < channels; ++j) {
    f.voice[j] = 0.21f + 0.013f * ((j * 7 + 5) % 59);
  }
  f.run();
  for (int j = 0; j < channels; ++j) {
    if (f.signal[j] != f.voice[j]) return false;
  }
  return sim::float_bits(f.energy[0]) == expected;
}

bool sanitization() {
  Fixture f;
  f.count = 2;
  f.cfg.signal_channels = 3;
  f.signal[3] = 1;
  f.alive[1] = false;
  f.health[1] = -0.0f;
  f.sound[2] = sim::to_bf16(-0.0f);
  f.pos[3] = 0;
  const int site = kGrid.index(4, 1, 4);
  f.material[site] = kFruit;
  f.row(0)[sim::kTurn] = std::numeric_limits<float>::infinity();
  f.row(0)[sim::kForward] = -std::numeric_limits<float>::infinity();
  f.voice[0] = std::numeric_limits<float>::quiet_NaN();
  f.interaction[0] = 255;
  f.voice[1] = -0.2f;
  f.voice[2] = std::numeric_limits<float>::infinity();
  f.voice[3] = 1;
  f.run();
  return f.pos[0] == 3 && !f.facing[0] && f.material[site] == kFruit && f.energy[0] == 99.75f && f.energy[1] == 100 &&
         !f.sound[2] && !sim::float_bits(f.health[1]) && !f.signal[0] && !f.signal[1] && !f.signal[2] && !f.signal[3];
}

bool permutation() {
  // With 1,626 agents, JAX uses two stable sorts. Each draw addresses a rank.
  std::array<sim::agents::AgentScratch, 1626> scratch{};
  sim::agents::action_detail::draw_order(scratch.data(), scratch.size(), {0, 42});
  constexpr std::array kFirst{1292, 1395, 72, 1287, 1440, 427, 157, 759};
  for (size_t i = 0; i < kFirst.size(); ++i) {
    if (scratch[i].order != kFirst[i]) return false;
  }
  return true;
}

}  // namespace

int main() {
  if (!climb_and_aim() || !inventory_and_food() || !sanitization() || !occupancy_and_gravity()) {
    std::cerr << "Action replay mismatch\n";
    return 1;
  }
  if (!rounding(false, 0x3e6b83bcU) || !rounding(true, 0x3e6b83bcU) ||
      !rounding(true, 0x3e6b83baU, {.contract = true}) || !wide_signals(22, 2.f, 0x3f000d1cU) ||
      !wide_signals(127, 8.f, 0x3ea66660U)) {
    std::cerr << "Signal energy mismatch\n";
    return 1;
  }
  if (!permutation() || !shared_dig(false) || !shared_dig(true) || !opposing_pushes(false) || !opposing_pushes(true)) {
    std::cerr << "Conflicting action replay mismatch\n";
    return 1;
  }
}
