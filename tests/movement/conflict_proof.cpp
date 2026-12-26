#include "movement/movement.h"

extern bool nondet_bool();
extern unsigned nondet_uint();
extern unsigned char nondet_uchar();
extern unsigned short nondet_ushort();

int main() {
  constexpr sim::Grid kGrid{4, 4, 4, 64, 1};
  constexpr int kSites = kGrid.n;
  constexpr uint8_t kWater = 1, kSand = 2;
  const int target = kGrid.index(1, 1, 1);
  const int entry = kGrid.index(1, 2, 1);
  const int from_x = kGrid.index(2, 2, 1);
  const int from_z = kGrid.index(1, 2, 2);

  uint8_t material[kSites]{}, age[kSites]{}, burn[kSites]{}, moisture[kSites]{}, reserved[kSites]{}, masks[kSites]{};
  uint16_t temp[kSites]{};
  int8_t charge[kSites]{};
  material[target] = material[entry] = kWater;
  material[from_x] = material[from_z] = kSand;
  const bool wet = nondet_bool();
  for (int corner = 0; corner < 8; ++corner) {
    const int i = kGrid.index(1 + corner / 4, 1 + corner / 2 % 2, 1 + corner % 2);
    reserved[i] = nondet_bool();
    age[i] = static_cast<uint8_t>(i);
    temp[i] = nondet_ushort();
    burn[i] = nondet_uchar();
    charge[i] = static_cast<int8_t>(nondet_uchar());
    moisture[i] = nondet_uchar();
  }

  // For the zero key and block zero, only the 64-bit draw selects the mirror.
  const bool mirror = nondet_bool();
  sim::Phase phase{};
  phase.active = true;
  phase.phase = 7;
  const int8_t state[] = {sim::kSolid, sim::kLiquid, sim::kPowder};
  const float density[] = {5.f, 1.f, 2.f};
  sim::Pass p{};
  p.grid = kGrid;
  p.phases = &phase;
  p.chem.x64_draws = mirror;
  p.chem.kinds = 3;
  p.chem.state = state;
  p.chem.density = density;
  p.cells = {.material = material,
             .temp = temp,
             .charge = charge,
             .burn = burn,
             .age = age,
             .moisture = wet ? moisture : nullptr};

  // Both diagonal slides need the same liquid entry and destination.
  const int first = mirror ? from_x : from_z;
  const int second = mirror ? from_z : from_x;
  int winner = target;
  if (!reserved[target] && !reserved[entry]) {
    if (!reserved[first]) {
      winner = first;
    } else if (!reserved[second]) {
      winner = second;
    }
  }

  const int i = static_cast<int>(nondet_uint() % kSites);
  const int source = i == target ? winner : (i == winner ? target : i);
  const sim::Parcel expected{material[source], temp[source], charge[source],
                             burn[source],     age[source],  moisture[source]};
  if (nondet_bool()) {
    sim::movement::move_block<true>(p, 0, 0, nullptr, reserved, true);
  } else {
    sim::movement::move_block<false>(p, 0, 0, masks, reserved, false);
  }

  __ESBMC_assert(material[i] == expected.material && temp[i] == expected.temp && charge[i] == expected.charge &&
                     burn[i] == expected.burn && age[i] == expected.age && (!wet || moisture[i] == expected.moisture),
                 "the first eligible powder takes the contested site and the other keeps its parcel");
}
