#include "biology/ecology.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>

namespace {
struct Serial {
  template <class F>
  void each(const char*, int worlds, int count, F fn) const {
    for (int w = 0; w < worlds; ++w) {
      for (int i = 0; i < count; ++i) fn(w, i);
    }
  }
};

template <class T, size_t N>
bool check(const char* field, std::array<T, N> values, std::array<T, N> expected) {
  for (size_t i = 0; i < N; ++i) {
    if (values[i] == expected[i]) continue;
    std::cerr << field << "[" << i << "] got " << +values[i] << " expected " << +expected[i] << '\n';
    return false;
  }
  return true;
}
}  // namespace

// Expected values from the JAX reference, CPU 0.12.1, partitionable Threefry key(9).
int main() {
  sim::Grid grid{4, 4, 4, 64, 1};
  std::array<uint8_t, 64> input{}, material{}, age{}, burn{}, moisture{};
  std::array<int8_t, 64> charge{};
  std::array<uint16_t, 64> temp{}, light{};
  std::array<uint16_t, 8> odor{}, sound{};
  input[0] = input[42] = 4;
  input[17] = input[21] = input[22] = 1;
  input[26] = input[29] = 2;
  input[38] = 3;
  material = input;
  temp.fill(sim::to_bf16(20.f));
  moisture.fill(80);
  burn.fill(7);
  age[42] = 1;
  age[29] = 255;
  for (int i = 0; i < 8; ++i) {
    odor[i] = sim::to_bf16(i);
    sound[i] = sim::to_bf16(7 - i);
  }
  sim::Cells cells{material.data(), temp.data(), charge.data(), burn.data(), age.data(),
                   light.data(),    odor.data(), sound.data(),  nullptr,     moisture.data()};
  constexpr float kDt = 0.05f;
  constexpr float kTransparency[] = {1, 0.25f, 0.5f, 0.75f, 1};
  constexpr float kRates[] = {0, 0.1f, 0.2f, 0.3f, 0.4f};
  constexpr float kCapacity[] = {0, 0.5f, 0.8f, 0, 0};
  constexpr float kEvap[] = {0, 0.02f, 0.03f, 0, 0};
  constexpr uint8_t kEmpty[] = {1, 0, 0, 0, 0}, kSource[] = {0, 0, 0, 1, 0};
  constexpr int kMaxAge[] = {0, 0, 0, 0, 2}, kAgeInto[] = {-1, -1, -1, -1, 2};
  float pairs[25]{};
  pairs[6] = pairs[7] = pairs[11] = 0.05f;
  std::array<int, 15> product{}, missing{}, need{}, directions{};
  std::array<float, 15> chance{}, low{}, high{}, consume{}, zero{};
  missing.fill(-1);
  product = need = missing;
  product[3] = 3;
  product[6] = 4;
  directions[6] = 1;
  need[3] = 4;
  chance[3] = chance[6] = 1;
  low.fill(-std::numeric_limits<float>::infinity());
  high.fill(std::numeric_limits<float>::infinity());
  consume[3] = 0.1f;
  consume[6] = 0.2f;
  sim::Chemistry chem{};
  chem.kinds = 5;
  chem.emits = 3;
  chem.tick_s = &kDt;
  chem.transparency = kTransparency;
  chem.max_age = kMaxAge;
  chem.age_into = kAgeInto;
  chem.odor = kRates;
  chem.water_capacity = kCapacity;
  chem.water_source = kSource;
  chem.empty = kEmpty;
  chem.evap_rate = kEvap;
  chem.moisture_pair_g = pairs;
  chem.emit_product = product.data();
  chem.emit_dir = directions.data();
  chem.emit_chance = chance.data();
  chem.emit_need = need.data();
  chem.emit_need_below = missing.data();
  chem.emit_min_light = zero.data();
  chem.emit_need_moisture_below = zero.data();
  chem.emit_consume_moisture_below = consume.data();
  chem.emit_temp_lo = low.data();
  chem.emit_temp_hi = high.data();

  alignas(16) std::array<std::byte, sizeof(float) * 8 * 64> workspace{};
  sim::Phase phase{};
  phase.active = true;
  phase.key = {0, 9};
  phase.draws[0] = phase.key;
  const sim::Pass pass{grid, cells, chem, {workspace.data(), 64 * sizeof(float)}, &phase};
  sim::fields(Serial{}, pass);
  if (!check<uint16_t, 8>("odor", odor, {16259, 16331, 16399, 16439, 16478, 16516, 16535, 16557}) ||
      !check<uint16_t, 8>("sound", sound, {16555, 16535, 16515, 16478, 16437, 16397, 16330, 16242})) {
    return 1;
  }
  sim::moisture(Serial{}, pass);
  std::array<uint8_t, 64> wet{};
  wet[17] = 75;
  wet[21] = 76;
  wet[22] = 86;
  wet[26] = 77;
  wet[29] = 72;
  if (!check("moisture", moisture, wet)) return 1;
  moisture.fill(80);
  for (int j = 0; j < 6; ++j) phase.draws[j] = sim::split(sim::split(phase.key, j / 2), j % 2);
  sim::life(Serial{}, pass);
  auto expected = input;
  expected[25] = 3;
  expected[42] = 2;
  std::array<uint8_t, 64> ages{}, burning{};
  ages.fill(1);
  ages[25] = ages[42] = 0;
  ages[29] = 255;
  burning.fill(7);
  burning[25] = burning[42] = 0;
  wet[17] = 54;
  wet[21] = wet[22] = wet[26] = wet[29] = wet[42] = 80;
  std::array<uint16_t, 64> lights{};
  lights.fill(16256);
  lights[17] = 16000;
  lights[18] = 15872;
  lights[22] = 16128;
  lights[34] = 16192;
  return !(check("material", material, expected) && check("age", age, ages) && check("burn", burn, burning) &&
           check("light", light, lights) && check("moisture", moisture, wet));
}
