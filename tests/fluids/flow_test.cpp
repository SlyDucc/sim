#include "fluids/flow.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <vector>

#include "worlds/worlds.h"

namespace {

bool check_face_thresholds(const sim::Chemistry& chem) {
  constexpr float kOne = 1.f;
  using Limits = std::numeric_limits<float>;
  constexpr float kTiny = Limits::denorm_min();
  for (const bool immediate : {false, true}) {
    for (const float threshold : {0.f, 0.25f, Limits::infinity(), Limits::quiet_NaN(), Limits::signaling_NaN()}) {
      for (const float speed : {-1.f, -0.25f, -kTiny, -0.f, 0.f, kTiny, 0.25f, 1.f}) {
        const sim::fluid::FaceBuffers<const float> faces{&kOne, &speed, &threshold, immediate};
        const float expected = copysignf(fmaxf(fabsf(speed) - threshold, 0.f), speed);
        if (sim::float_bits(faces.correct(chem, 0, -0.f, 1.f)) != sim::float_bits(expected)) return false;
      }
    }
  }
  return true;
}

struct Host {
  template <class Fn>
  void each(const char*, int worlds, int size, const Fn& fn) const {
    for (int w = 0; w < worlds; ++w) {
      for (int i = 0; i < size; ++i) fn(w, i);
    }
  }
};

bool check_incident_faces(sim::Grid g, sim::Cells c, int site, bool reserved) {
  const bool reset = !reserved || g.interior(site);
  for (int a = 0; a < 3; ++a) {
    const int incoming = g.roll(site, a, -1);
    for (int i = 0; i < g.n; ++i) {
      const float expected = reset && (i == site || i == incoming) ? 0.f : 1.f;
      const int face = a * g.n + i;
      if (c.velocity_m_s[face] != expected || c.displacement[face] != expected) return false;
      if (a == 1 && g.y(i) + 1 < g.ny) {
        const int f = (g.x(i) * (g.ny - 1) + g.y(i)) * g.nz + g.z(i);
        if (c.exchange_m_s[f] != expected || c.exchange_displacement[f] != expected) return false;
      }
    }
  }
  return true;
}

bool check_refresh_faces() {
  const auto g = sim::make_grid(6, 8, 4);
  sim::Worlds world(g);
  world.enable_flow();
  const auto c = world.cells();
  const int vertical = g.n - g.nx * g.nz;
  std::vector<uint8_t> edited(g.n), reload(g.n);
  sim::Phase phase{.active = true};
  const sim::Pass pass{g, c, sim::default_catalog(), {}, &phase};
  for (bool reserved : {false, true}) {
    sim::fluid::Changes changes{.reserved = reserved ? edited.data() : nullptr,
                                .changed = reserved ? nullptr : edited.data(),
                                .reload = reload.data()};
    for (int site = 0; site < g.n; ++site) {
      std::fill_n(c.velocity_m_s, 3 * g.n, 1.f);
      std::fill_n(c.displacement, 3 * g.n, 1.f);
      std::fill_n(c.exchange_m_s, vertical, 1.f);
      std::fill_n(c.exchange_displacement, vertical, 1.f);
      edited[site] = 1;
      sim::fluid::refresh(Host{}, pass, changes);
      edited[site] = 0;
      if (!check_incident_faces(g, c, site, reserved)) {
        std::cerr << "Wrong face reset for " << (reserved ? "reserved" : "changed") << " site " << site << '\n';
        return false;
      }
    }
  }
  return true;
}

int run_flow(sim::Chemistry chem, uint32_t expected_pending) {
  constexpr sim::Grid kGrid{6, 6, 6, 216, 1};
  constexpr int kVolume = kGrid.n, kFaces = kGrid.n - kGrid.nx * kGrid.nz;
  constexpr int8_t kState[] = {sim::kGas, sim::kSolid, sim::kLiquid, sim::kLiquid, sim::kGas};
  constexpr float kDensity[] = {1.2f, 5000.f, 1000.f, 800.f, 0.6f};
  constexpr float kViscosity[] = {0, 0, 0.001f, 0.05f, 0};
  constexpr float kTick = 0.05f, kSpacing = 0.25f;
  chem.kinds = 5;
  chem.state = kState;
  chem.density = kDensity;
  chem.viscosity = kViscosity;
  chem.tick_s = &kTick;
  chem.cell_size_m = &kSpacing;
  if (!check_face_thresholds(chem)) {
    std::cerr << "Fluid threshold changed a velocity or the sign of zero\n";
    return 1;
  }
  uint8_t material[kVolume], age[kVolume], burn[kVolume]{}, moisture[kVolume]{}, previous[kVolume];
  uint16_t temp[kVolume], light[kVolume]{}, odor[kVolume / 8]{}, sound[kVolume / 8]{};
  int8_t charge[kVolume]{};
  float pressure[kVolume]{}, velocity[kVolume * 3]{}, displacement[kVolume * 3]{}, speed[kFaces]{}, pending[kFaces]{};
  sim::Cells cells{material, temp,     charge,   burn,     age,          light, odor,   sound,
                   nullptr,  moisture, pressure, velocity, displacement, speed, pending};
  alignas(16) std::byte storage[sizeof(float) * 32 * kVolume];
  sim::Phase phase{};
  phase.active = true;
  phase.phase = 2;
  const sim::Pass p{kGrid, cells, chem, {storage, kVolume * sizeof(float)}, &phase};
  const Host host;
  std::fill_n(material, kVolume, 1);
  std::fill_n(previous, kVolume, 255);
  std::iota(age, age + kVolume, 0);
  std::fill_n(temp, kVolume, sim::to_bf16(20.f));

  // A sealed column has air, water, oil and water, from bottom to top.
  const int bottom = kGrid.index(2, 1, 2);
  const int face = (2 * (kGrid.ny - 1) + 1) * kGrid.nz + 2;
  material[bottom] = 0;
  material[bottom + kGrid.nz] = 2;
  material[bottom + 2 * kGrid.nz] = 3;
  material[bottom + 3 * kGrid.nz] = 2;
  moisture[bottom + kGrid.nz] = 117;
  sim::refresh_flow(host, p, previous);
  if (sim::float_bits(pressure[bottom]) != 0x45d6a3c5U) {
    std::cerr << "Wrong hydrostatic pressure\n";
    return 1;
  }
  pending[face] = -1;
  for (int i = 0; i < 3; ++i) sim::flow(host, p);
  if (material[bottom] != 2 || material[bottom + kGrid.nz] != 0 || age[bottom] != bottom + kGrid.nz ||
      moisture[bottom] != 117 || sim::float_bits(pressure[bottom]) != 0x45b05d8bU ||
      sim::float_bits(pressure[bottom + 3 * kGrid.nz]) != 0x449947fcU || speed[face] != 0 || pending[face] != 0) {
    std::cerr << "Wrong parcel exchange, face reset or pressure after three ticks\n";
    return 1;
  }
  const auto actual = sim::float_bits(pending[face + kGrid.nz]);
  if (actual != expected_pending) {
    std::cerr << "Oil displacement expected 0x" << std::hex << expected_pending << ", got 0x" << actual << '\n';
    return 1;
  }

  // Saturated gas diffusion, JAX seed 73. The steam moves up one cell.
  for (int i = 0; i < kVolume; ++i) material[i] = kGrid.interior(i) ? 0 : 1;
  const int steam = kGrid.index(2, 2, 2);
  material[steam] = 4;
  charge[steam] = -7;
  for (int i = 0; i < 3; ++i) phase.draws[3 + i] = sim::split({0, 73}, i);
  sim::gas_diffusion(host, p, 1.f);
  if (material[steam] != 0 || material[steam + kGrid.nz] != 4 || charge[steam + kGrid.nz] != -7) {
    std::cerr << "Wrong diffusion face or payload\n";
    return 1;
  }

  // A branch feeds a clockwise ring. Only the ring can transport parcels.
  std::iota(age, age + kVolume, 0);
  std::fill_n(displacement, kVolume * 3, 0.f);
  const int a = kGrid.index(2, 1, 2), b = kGrid.index(3, 1, 2), feeder = kGrid.index(1, 1, 2);
  displacement[feeder] = displacement[a] = displacement[2 * kVolume + b] = 1.f;
  displacement[a + 1] = displacement[2 * kVolume + a] = -1.f;
  uint8_t spills[kVolume * 3]{}, reserved[kVolume]{};
  sim::fluid::transport(host, p, spills, reserved);
  if (age[feeder] != feeder || age[b] != a || age[b + 1] != b || age[a + 1] != b + 1 || age[a] != a + 1 ||
      std::count(reserved, reserved + kVolume, 1) != 4) {
    std::cerr << "An open branch must not overwrite a cycle\n";
    return 1;
  }

  float response[3 * kVolume]{}, predicted[3 * kVolume]{}, weight[kVolume]{}, rounding[kVolume]{};
  const int center = kGrid.index(2, 2, 2);
  const int shell = kGrid.index(2, 0, 2);
  predicted[center] = predicted[shell] = 3.f;
  weight[center] = weight[shell] = 1.f / 3.f;
  for (int sweeps : {0, 1, 2, 3}) {
    for (bool with_rounding : {false, true}) {
      pressure[center] = 1.f;
      pressure[shell] = 7.f;
      rounding[center] = 0.f;
      rounding[shell] = 0.25f;
      sim::fluid::solve(host, p, sweeps, {response, predicted, nullptr, weight, with_rounding ? rounding : nullptr});
      if (pressure[center] != 1.f - sweeps || pressure[shell] != 7.f || (with_rounding && rounding[shell] != 0.25f)) {
        std::cerr << "Wrong standalone pressure at sweep " << sweeps << ", center " << pressure[center] << ", shell "
                  << pressure[shell] << ", shell residual " << rounding[shell] << '\n';
        return 1;
      }
    }
    sim::project_velocity(host, p, sweeps);
    if (pressure[shell] != 0.f) {
      std::cerr << "Projected shell pressure at sweep " << sweeps << " is " << pressure[shell] << '\n';
      return 1;
    }
  }
  return 0;
}

}  // namespace

int main() {
  if (!check_refresh_faces()) return 1;
  // After the swap, the oil above air accumulates two ticks of downward displacement.
  if (run_flow({}, 0xbe967211U)) return 1;
  return run_flow({.contract = true}, 0xbe967210U);
}
