#include <cstdint>

#include "movement/movement.h"

extern unsigned nondet_uint();
extern unsigned char nondet_uchar();
extern unsigned short nondet_ushort();
extern bool nondet_bool();

int main() {
  constexpr int kSites = 8;
  uint8_t material[kSites], age[kSites], burn[kSites], moisture[kSites], progress[kSites];
  int8_t charge[kSites];
  uint16_t temp[kSites], light[kSites];
  const bool wet = nondet_bool();
  sim::Cells cells{.material = material,
                   .temp = temp,
                   .charge = charge,
                   .burn = burn,
                   .age = age,
                   .light = light,
                   .dig_progress = progress,
                   .moisture = wet ? moisture : nullptr};

  sim::Parcel before[kSites];
  uint8_t digs[kSites];
  uint16_t lights[kSites];
  for (int i = 0; i < kSites; ++i) {
    before[i] = {nondet_uchar(), nondet_ushort(), static_cast<int8_t>(nondet_uchar()),
                 nondet_uchar(), nondet_uchar(),  nondet_uchar()};
    material[i] = before[i].material;
    temp[i] = before[i].temp;
    charge[i] = before[i].charge;
    age[i] = before[i].age;
    burn[i] = before[i].burn;
    moisture[i] = before[i].moisture;
    digs[i] = progress[i] = nondet_uchar();
    lights[i] = light[i] = nondet_ushort();
  }

  const int a = static_cast<int>(nondet_uint() % kSites), b = static_cast<int>(nondet_uint() % kSites);
  sim::movement::exchange(cells, a, b);
  const int i = static_cast<int>(nondet_uint() % kSites);
  const auto& expected = before[i == a ? b : (i == b ? a : i)];
  __ESBMC_assert(material[i] == expected.material && temp[i] == expected.temp && charge[i] == expected.charge &&
                     burn[i] == expected.burn && age[i] == expected.age && (!wet || moisture[i] == expected.moisture),
                 "exchange moves the whole parcel");
  __ESBMC_assert(progress[i] == digs[i] && light[i] == lights[i], "exchange keeps location fields in place");
}
