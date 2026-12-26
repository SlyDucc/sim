#include "agents/effects.h"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace {

constexpr sim::Grid kGrid{6, 8, 6, 6 * 8 * 6, 1};
constexpr int kAgents = 8;
enum Material : uint8_t { kAir, kRock, kSand, kWater, kOil, kSteam, kFire };
constexpr int8_t kState[] = {sim::kGas, sim::kSolid, sim::kPowder, sim::kLiquid, sim::kLiquid, sim::kGas, sim::kGas};
constexpr uint8_t kSubmerges[] = {0, 0, 0, 1, 0, 0, 0};
constexpr float kDamage[] = {0, 0, 0, 0, 0, 5, 9};

struct Fixture {
  uint8_t material[kGrid.n]{}, burn[kGrid.n]{};
  uint16_t temp[kGrid.n]{};
  int32_t pos[3 * kAgents]{};
  uint8_t grounded[kAgents]{}, alive[kAgents]{};
  float energy[kAgents]{}, health[kAgents]{}, body_temp[kAgents]{}, oxygen[kAgents]{};
  sim::agents::AgentScratch scratch[kAgents]{};
  sim::agents::Scene scene{.grid = kGrid,
                           .cells = {.material = material, .temp = temp, .burn = burn},
                           .bodies = {.pos = pos,
                                      .energy = energy,
                                      .health = health,
                                      .body_temp = body_temp,
                                      .grounded = grounded,
                                      .alive = alive,
                                      .oxygen = oxygen},
                           .chem = {.kinds = 7, .state = kState},
                           .tables = {.submerges = kSubmerges, .damage = kDamage},
                           .cfg = {},
                           .agents = 0};

  Fixture() { std::fill_n(temp, kGrid.n, sim::to_bf16(20.f)); }

  void add(int x, int y, int z, float fuel = 50.f, float hp = 100.f) {
    const size_t i = scene.agents++;
    pos[3 * i] = x;
    pos[3 * i + 1] = y;
    pos[3 * i + 2] = z;
    energy[i] = fuel;
    health[i] = hp;
    body_temp[i] = 20.f;
    oxygen[i] = 1.f;
    alive[i] = 1;
  }

  void settle() { sim::agents::settle(scene, scratch); }
};

bool burial() {
  Fixture f;
  f.add(2, 2, 2);
  f.add(2, 2, 2);
  f.add(2, 3, 2);
  f.alive[2] = 0;
  f.add(2, 4, 2);
  f.add(3, 2, 2);
  f.add(3, 3, 2);
  f.add(4, 6, 2);
  f.add(0, 7, 0);
  f.material[kGrid.index(2, 2, 2)] = kSand;
  f.material[kGrid.index(3, 2, 2)] = kRock;
  f.material[kGrid.index(4, 6, 2)] = kSand;
  f.material[kGrid.index(0, 7, 0)] = kRock;

  // Both copies can rise through a dead occupant. Together they support the body at y=4.
  if (sim::agents::grounded(f.scene.read(), 3)) return false;
  f.settle();
  if (!f.grounded[3]) return false;
  for (int i : {0, 1}) {
    if (f.pos[3 * i + 1] != 3 || !f.grounded[i] || f.health[i] != 100.f) return false;
  }
  for (int i : {4, 6, 7}) {
    if (f.scratch[i].lift || !f.alive[i] || f.health[i] != 85.f) return false;
  }
  return f.grounded[2] && !f.alive[2] && f.health[2] == 100.f && f.grounded[5];
}

bool contact() {
  const int site = kGrid.index(2, 2, 2);
  for (int other : kGrid.faces(site).neighbors) {
    Fixture f;
    f.add(2, 2, 2);
    f.material[other] = kFire;
    f.settle();
    if (!f.alive[0] || f.health[0] != 91.f) return false;
  }
  Fixture f;
  f.add(2, 2, 2, -3.f);
  f.add(0, 0, 0);
  f.material[0] = kSteam;
  f.material[site] = kSand;
  f.material[site + kGrid.nz] = kRock;
  f.material[site - 1] = kFire;
  f.material[site + 1] = kSteam;
  f.burn[site] = 2;
  // Only the largest face damage adds to burning, crushing and starvation.
  f.settle();
  return f.alive[0] && f.health[0] == 64.f && f.energy[0] == 0.f && f.grounded[1] && f.health[1] == 95.f;
}

bool breathing() {
  Fixture f;
  for (int x = 0; x < 5; ++x) {
    f.add(x, 2, 2);
    f.oxygen[x] = 1.f / 32;
    f.material[kGrid.index(x, 2, 2)] = kWater;
    f.material[kGrid.index(x, 3, 2)] = kWater;
  }
  f.oxygen[1] = 1.f / 16;
  f.material[kGrid.index(2, 2, 2)] = kAir;
  f.material[kGrid.index(3, 2, 2)] = kOil;
  f.material[kGrid.index(4, 3, 2)] = kAir;
  f.add(2, 7, 4);
  f.material[kGrid.index(2, 7, 4)] = kWater;
  f.oxygen[5] = 0.9375f;
  f.settle();
  if (!f.alive[0] || f.oxygen[0] != 0.f || f.health[0] != 95.f) return false;
  if (f.oxygen[1] != 1.f / 32 || f.health[1] != 100.f) return false;
  for (int i : {2, 3, 4}) {
    if (f.oxygen[i] != 5.f / 32 || f.health[i] != 100.f) return false;
  }
  return f.oxygen[5] == 1.f && !f.grounded[2] && f.grounded[3] && f.grounded[4];
}

bool healing_and_death() {
  Fixture f;
  f.add(1, 1, 1, 75.f, 90.f);
  f.add(2, 1, 1, 75.25f, 90.f);
  f.add(3, 1, 1, 175.f, 99.75f);
  f.settle();
  if (f.health[0] != 90.f || f.health[1] != 90.5f || f.health[2] != 100.f || f.energy[2] != 150.f || !f.grounded[0]) {
    return false;
  }

  Fixture dying;
  dying.add(2, 2, 2, -0.f, 4.f);
  dying.add(2, 3, 2, 0.f, 1.f);
  dying.settle();
  if (dying.alive[0] || dying.alive[1] || !dying.grounded[1] || dying.health[0] != 0.f || dying.health[1] != 0.f) {
    return false;
  }
  if (sim::float_bits(dying.energy[0]) != 0) return false;
  dying.material[kGrid.index(2, 2, 2)] = kWater;
  dying.material[kGrid.index(2, 3, 2)] = kWater;
  dying.temp[kGrid.index(2, 2, 2)] = sim::to_bf16(500.f);
  dying.settle();
  return !dying.alive[0] && !dying.alive[1] && dying.oxygen[0] == 1.f && dying.body_temp[0] == 20.f &&
         dying.health[0] == 0.f;
}

bool comfort_threshold() {
  Fixture f;
  f.add(1, 2, 1, 100.f, 90.f);
  f.body_temp[0] = 17.f;
  f.temp[kGrid.index(1, 2, 1)] = sim::to_bf16(-63.f);
  f.add(2, 2, 1, 100.f, 90.f);
  f.temp[kGrid.index(2, 2, 1)] = sim::to_bf16(-100.f);
  f.settle();
  if (f.body_temp[0] != 5.f || f.health[0] != 90.5f) return false;

  const float cold_health = f.health[1];
  f.temp[kGrid.index(2, 2, 1)] = sim::to_bf16(22.f);
  f.settle();
  return f.body_temp[1] == std::nextafter(5.f, 0.f) && f.health[1] == cold_health;
}

bool lethal_thermal_damage() {
  Fixture f;
  f.add(1, 2, 1, 100.f, std::nextafter(9.2f, 10.f));
  f.body_temp[0] = 66.f;
  f.temp[kGrid.index(1, 2, 1)] = sim::to_bf16(66.f);
  f.material[kGrid.index(2, 2, 1)] = kSteam;
  f.settle();
  return f.body_temp[0] == 66.f && f.health[0] == 0.f && !f.alive[0];
}

bool rounding(bool contract) {
  Fixture f;
  f.scene.chem.contract = contract;
  f.add(1, 2, 1, 78.f, 88.f);
  f.body_temp[0] = 70.f;
  f.temp[kGrid.index(1, 2, 1)] = sim::to_bf16(123.f);
  f.burn[kGrid.index(1, 2, 1)] = 1;
  f.add(1, 2, 2, 134.75f, 73.5f);
  f.body_temp[1] = -53.75f;
  f.temp[kGrid.index(1, 2, 2)] = sim::to_bf16(-145.f);
  f.burn[kGrid.index(1, 2, 2)] = 1;
  // JAX 0.12.1 CPU settle_step, with and without jit.
  f.settle();
  return f.alive[0] && f.alive[1] && sim::float_bits(f.body_temp[0]) == (contract ? 0x429be667U : 0x429be666U) &&
         sim::float_bits(f.health[0]) == (contract ? 0x4292d1ebU : 0x4292d1ecU) &&
         sim::float_bits(f.health[1]) == (contract ? 0x424c0cccU : 0x424c0ccdU);
}

}  // namespace

int main() {
  int failures = 0;
  const auto check = [&](bool passed, const char* name) {
    if (!passed) {
      std::cerr << "Body effects mismatch in " << name << '\n';
      ++failures;
    }
  };
  check(burial(), "burial");
  check(contact(), "contact");
  check(breathing(), "breathing");
  check(healing_and_death(), "healing and death");
  check(comfort_threshold(), "healing at and just below the comfort threshold");
  check(lethal_thermal_damage(), "lethal thermal and contact damage");
  check(rounding(true), "fused rounding");
  check(rounding(false), "separate rounding");
  return failures;
}
