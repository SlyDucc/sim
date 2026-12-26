#include "agents/reset.h"

extern int nondet_int();
extern unsigned nondet_uint();
extern unsigned char nondet_uchar();
extern bool nondet_bool();

namespace sim::agents {
// Enter the shared callbacks after host validation. A reset without fluids uses no workspace.
Phase* check_reset(const Environment&, Frame, const Reset&, std::span<std::byte>) { return nullptr; }
}  // namespace sim::agents

namespace {

constexpr sim::Grid kGrid{4, 6, 8, 192, 2};
constexpr int kCells = kGrid.n * kGrid.worlds, kBins = kCells / 8;
constexpr int kAgents = 2, kRows = kAgents * kGrid.worlds, kSlots = 2 * kRows;

// The work item and the address inspected after the write vary independently.
struct ResetItem {
  int world, cell;

  template <size_t Length, class Fn>
  void each(const char (&)[Length], int worlds, int count, const Fn& fn) const {
    const bool cells = Length == sizeof("reset cells");
    __ESBMC_assert(worlds == kGrid.worlds && count == (cells ? kGrid.n : 1), "reset launch size");
    fn(world, cells ? cell : 0);
  }
};

}  // namespace

int main() {
  constexpr float kTemperatures[] = {1.f, 2.f, 3.f};
  constexpr int8_t kStates[] = {sim::kGas, sim::kSolid, sim::kGas};
  sim::Chemistry chem{};
  chem.kinds = 3;
  chem.slots = chem.emits = 1;
  chem.start_temp = kTemperatures;
  chem.state = kStates;
  sim::Environment env{.grid = kGrid, .agents = kAgents, .chem = chem, .tables = {}, .shell = 1};
  env.body.inventory_size = 2;
  env.body.signal_channels = nondet_bool() ? 4 : 0;
  env.body.initial_energy = 70.f;
  env.body.max_health = 98.f;
  env.body.initial_temp = 21.f;

  uint8_t material[kCells]{}, age[kCells]{}, burn[kCells]{}, moisture[kCells]{}, dig[kCells]{};
  int8_t charge[kCells]{};
  uint16_t temp[kCells]{}, light[kCells]{}, odor[kBins]{}, sound[kBins]{};
  int32_t pos[3 * kRows]{}, facing[kRows]{}, tick[2]{}, step[2]{};
  float energy[kRows]{}, health[kRows]{}, body_temp[kRows]{}, signal[4 * kRows]{}, oxygen[kRows]{};
  uint8_t grounded[kRows]{}, alive[kRows]{}, inv_mat[kSlots]{}, inv_age[kSlots]{}, inv_burn[kSlots]{};
  uint8_t inv_has[kSlots]{}, inv_moisture[kSlots]{};
  uint16_t inv_temp[kSlots]{};
  sim::Key keys[2]{};
  sim::Frame frame{{material, temp, charge, burn, age, light, odor, sound, dig, moisture},
                   {pos, facing, energy, health, body_temp, grounded, inv_mat, inv_temp, inv_age, inv_burn, inv_has,
                    alive, signal, oxygen, inv_moisture},
                   keys,
                   tick,
                   step};

  const int w = nondet_bool(), cell = nondet_uint() % kGrid.n;
  const int probe = nondet_bool(), local = nondet_uint() % kGrid.n, bin = nondet_uint() % (kGrid.n / 8);
  const int i = kGrid.n * probe + local, j = (kGrid.n / 8) * probe + bin;
  const int body = nondet_bool();
  const int agent = kAgents * probe + body, other = kAgents * probe + (1 - body);
  const int coordinate = 3 * agent + nondet_uint() % 3, slot = 2 * agent + nondet_bool();
  const int channel = env.body.signal_channels ? 4 * agent + nondet_uint() % 4 : agent;

  // Poison each observed field. The second gas keeps the floor and the other body as the only supports.
  constexpr int kOld = 9;
  material[i] = 2;
  charge[i] = kOld;
  temp[i] = burn[i] = age[i] = dig[i] = light[i] = moisture[i] = odor[j] = sound[j] = kOld;
  energy[agent] = health[agent] = body_temp[agent] = oxygen[agent] = signal[channel] = kOld;
  pos[coordinate] = facing[agent] = grounded[agent] = alive[agent] = kOld;
  inv_mat[slot] = inv_temp[slot] = inv_age[slot] = inv_burn[slot] = inv_has[slot] = inv_moisture[slot] = kOld;
  tick[probe] = step[probe] = kOld;
  keys[probe] = {kOld, kOld};

  int32_t spawn[3 * kRows];
  for (int a = 0; a < kRows; ++a) {
    for (int k = 0; k < 3; ++k) spawn[3 * a + k] = nondet_int();
  }
  constexpr int kLast[] = {2, 4, 6};
  bool valid = true;
  for (int k = 0; k < 3 * kAgents; ++k) {
    const int p = spawn[3 * kAgents * probe + k];
    valid = valid && p >= 1 && p <= kLast[k % 3];
  }

  const uint8_t mask[] = {nondet_uchar(), nondet_uchar()};
  constexpr sim::Key kSeeds[] = {{3, 4}, {5, 6}};
  const auto mode = static_cast<sim::ResetMode>(nondet_uint() % 3);
  const bool masked = nondet_bool(), seeded = nondet_bool();
  const sim::Reset options{.first_seed = 7,
                           .mode = mode,
                           .selected = {mask, masked ? 2u : 0u},
                           .seeds = {kSeeds, seeded ? 2u : 0u},
                           .spawn = spawn};
  sim::agents::reset_batch(ResetItem{w, cell}, env, frame, options, {});

  const bool active = w == probe && (!masked || mask[probe]);
  const bool fresh = active && mode == sim::ResetMode::Fresh;
  const bool written = fresh && local == cell;
  const int x = local / 48, y = local / 8 % 6, z = local % 8;
  const bool inner = x >= 1 && x <= 2 && y >= 1 && y <= 4 && z >= 1 && z <= 6;
  __ESBMC_assert(material[i] == (written ? (inner ? 0 : 1) : 2), "reset material");
  __ESBMC_assert(temp[i] == (written ? (inner ? 0x3f80 : 0x4000) : kOld), "reset temperature");
  const int field = written ? 0 : kOld;
  __ESBMC_assert(charge[i] == field && age[i] == field && burn[i] == field && dig[i] == field && moisture[i] == field &&
                     light[i] == field,
                 "reset cell fields");
  const int coarse = fresh && bin == cell ? 0 : kOld;
  __ESBMC_assert(odor[j] == coarse && sound[j] == coarse, "reset coarse fields");

  __ESBMC_assert(
      tick[probe] == (active && mode != sim::ResetMode::BodiesOnly ? 0 : kOld) && step[probe] == (active ? 0 : kOld),
      "reset clocks");
  const auto seed = seeded ? kSeeds[probe] : sim::Key{0, static_cast<uint32_t>(7 + probe)};
  const auto key = active ? sim::split(seed, 1) : sim::Key{kOld, kOld};
  __ESBMC_assert(keys[probe].a == key.a && keys[probe].b == key.b, "reset key");

  __ESBMC_assert(pos[coordinate] == (active ? (valid ? spawn[coordinate] : 1) : kOld) &&
                     facing[agent] == (active ? 0 : kOld) && alive[agent] == (active ? valid : kOld),
                 "reset positions");
  const int a = 3 * agent, b = 3 * other;
  const bool supported = !valid || spawn[a + 1] == 1 ||
                         (spawn[a] == spawn[b] && spawn[b + 1] == spawn[a + 1] - 1 && spawn[a + 2] == spawn[b + 2]);
  __ESBMC_assert(grounded[agent] == (active ? supported : kOld), "reset support");
  __ESBMC_assert(energy[agent] == (active ? 70.f : kOld) && health[agent] == (active ? 98.f : kOld) &&
                     body_temp[agent] == (active ? 21.f : kOld) && oxygen[agent] == (active ? 1.f : kOld),
                 "reset body");
  const int item = active ? 0 : kOld;
  __ESBMC_assert(inv_mat[slot] == item && inv_temp[slot] == item && inv_age[slot] == item && inv_burn[slot] == item &&
                     inv_has[slot] == item && inv_moisture[slot] == item,
                 "reset inventory");
  __ESBMC_assert(signal[channel] == (active ? 0.f : kOld), "reset signal");
}
