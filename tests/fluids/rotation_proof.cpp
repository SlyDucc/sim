#include "fluids/flow.h"

extern unsigned nondet_uint();
extern unsigned char nondet_uchar();
extern unsigned short nondet_ushort();
extern bool nondet_bool();

constexpr int kSites = 4;

struct RotationOnly {
  template <size_t Length, class Fn>
  void each(const char (&)[Length], int worlds, int count, const Fn& fn) const {
    static_assert(Length == sizeof("fluid targets") || Length == sizeof("fluid cycles"));
    if constexpr (Length == sizeof("fluid cycles")) {
      __ESBMC_assert(worlds == 1 && count == kSites, "one candidate per site");
      for (int i = 0; i < kSites; ++i) fn(0, i);
    }
  }
};

int main() {
  int next[kSites], target[kSites];
  uint8_t material[kSites], age[kSites], burn[kSites], moisture[kSites], reserved[kSites]{};
  uint16_t temp[kSites], light[kSites], initial_light[kSites];
  uint8_t progress[kSites], initial_progress[kSites];
  int8_t charge[kSites];
  const bool wet = nondet_bool();
  sim::Parcel before[kSites];
  for (int i = 0; i < kSites; ++i) {
    next[i] = target[i] = static_cast<int>(nondet_uint() % kSites);
    before[i] = {nondet_uchar(), nondet_ushort(), static_cast<int8_t>(nondet_uchar()),
                 nondet_uchar(), nondet_uchar(),  nondet_uchar()};
    material[i] = before[i].material;
    temp[i] = before[i].temp;
    charge[i] = before[i].charge;
    burn[i] = before[i].burn;
    age[i] = before[i].age;
    moisture[i] = before[i].moisture;
    initial_light[i] = light[i] = nondet_ushort();
    initial_progress[i] = progress[i] = nondet_uchar();
  }

  sim::Phase phase{};
  phase.active = true;
  sim::Pass p{};
  p.grid.n = kSites;
  p.grid.worlds = 1;
  p.phases = &phase;
  p.cells = {.material = material,
             .temp = temp,
             .charge = charge,
             .burn = burn,
             .age = age,
             .light = light,
             .dig_progress = progress,
             .moisture = wet ? moisture : nullptr};
  p.scratch = {reinterpret_cast<std::byte*>(target), sizeof(target)};
  sim::fluid::transport(RotationOnly{}, p, nullptr, reserved);

  const int i = static_cast<int>(nondet_uint() % kSites);
  int source = i;
  int at = i;
  for (int step = 0; step < kSites; ++step) {
    if (next[at] == i) {
      source = at;
      break;
    }
    at = next[at];
  }
  const auto& expected = before[source];
  __ESBMC_assert(material[i] == expected.material && temp[i] == expected.temp && charge[i] == expected.charge &&
                     burn[i] == expected.burn && age[i] == expected.age && (!wet || moisture[i] == expected.moisture),
                 "each cycle site receives its predecessor's parcel and other parcels stay put");
  __ESBMC_assert(reserved[i] == (source != i), "only moved parcels reserve sites");
  __ESBMC_assert(light[i] == initial_light[i] && progress[i] == initial_progress[i], "rotation keeps location fields");
}
