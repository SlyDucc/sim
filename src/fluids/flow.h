#pragma once

#include <cmath>
#include <cstdint>

#include "movement/movement.h"
#include "simulation/physics.h"
#include "simulation/random.h"

namespace sim {

inline constexpr float kGravity = 9.81f;
inline constexpr float kRestSpeed = 1e-5f;

SIM_HD inline float fluid_density(const Cells& c, const Chemistry& chem, int i) {
  const auto state = chem.state[chem.id(c.material[i])];
  return state == kGas || state == kLiquid ? chem.effective_density(c.material[i], c.temp[i]) : 0.f;
}

namespace fluid {

// Exchange faces have shape [X, Y-1, Z]. The bulk fields have a full grid for each axis.
SIM_HD inline int exchange_index(Grid g, int i) { return i - g.x(i) * g.nz; }

SIM_HD inline float bound_delta(float delta) { return fminf(1.f, fmaxf(-1.f, delta)); }

SIM_HD inline float limit_speed(float speed, float reduced) {
#ifdef __CUDA_ARCH__
  return copysignf(fmaxf(reduced, 0.f), speed);
#else
  // GCC can inline the quiet comparison. Keep the velocity sign even at zero.
  return copysignf(std::isgreater(reduced, 0.f) ? reduced : 0.f, speed);
#endif
}

struct Changes {
  const uint8_t* previous{};
  const uint16_t* temperature{};
  const uint8_t* reserved{};
  const uint8_t* changed{};
  const uint8_t* reload{};
  bool compare_density{};

  SIM_HD bool edited(const Cells& c, int base, int i) const {
    return changed ? changed[base + i] : !previous || c.material[i] != previous[base + i];
  }

  SIM_HD bool reset(const Cells& c, int base, int i, bool interior) const {
    return reserved ? interior && reserved[base + i] : edited(c, base, i);
  }

  SIM_HD bool rebuild(const Cells& c, int base, int i, const Chemistry& chem, float density) const {
    if (reload) return reload[base + i];
    if (edited(c, base, i)) return true;
    if (!temperature) return false;
    const auto before = temperature[base + i];
    if (!compare_density) return from_bf16(c.temp[i]) != from_bf16(before);
    const auto material = c.material[i];
    return before != c.temp[i] && chem.state[chem.id(material)] == kGas &&
           chem.effective_density(material, before) != density;
  }
};

// A column owns the pressure at each height and all faces pointing out of those sites.
// A change resets incident faces. A reload propagates downward until a solid breaks the column.
template <class Exec>
void refresh(const Exec& exec, Pass p, Changes changes) {
  const auto g = p.grid;
  exec.each("fluid reload", g.worlds, g.nx * g.nz, [=] SIM_DEVICE(int w, int col) {
    if (!p.active(w)) return;
    const auto c = p.cells.world(g, w);
    const int base = w * g.n;
    const int x = col / g.nz, z = col % g.nz;
    const bool inside_x = x > 0 && x + 1 < g.nx, inside_z = z > 0 && z + 1 < g.nz;
    const int dx = x + 1 == g.nx ? g.ny * g.nz - g.n : g.ny * g.nz;
    const int dz = z + 1 == g.nz ? 1 - g.nz : 1;
    // The positive vertical face wraps from the top row to the bottom row.
    bool above = changes.reset(c, base, g.index(x, 0, z), false);
    float load = 0;
    bool ceiling = true, dirty = false;
    for (int y = g.ny - 1; y >= 0; --y) {
      const int i = g.index(x, y, z);
      const bool inside_y = y > 0 && y + 1 < g.ny;
      const bool interior = inside_x && inside_y && inside_z;
      const float rho = interior ? fluid_density(c, p.chem, i) : 0.f;
      const float mass = rho * (kGravity * *p.chem.cell_size_m);
      const float head = ceiling && p.chem.state[p.chem.id(c.material[i])] == kGas ? mass * (g.ny - 2 - y) : 0.f;
      load = mass > 0 ? load + mass + head : 0.f;
      ceiling = rho == 0;
      dirty = changes.rebuild(c, base, i, p.chem, rho) || (mass > 0 && dirty);
      if (dirty) c.pressure_pa[i] = load - 0.5f * mass;
      const bool reset = changes.reset(c, base, i, interior);
      const bool neighbor[] = {changes.reset(c, base, i + dx, x < g.nx - 2 && inside_y && inside_z), above,
                               changes.reset(c, base, i + dz, inside_x && inside_y && z < g.nz - 2)};
      above = reset;
      for (int a = 0; a < 3; ++a) {
        if (!reset && !neighbor[a]) continue;
        const size_t face = static_cast<size_t>(a) * g.n + i;
        c.velocity_m_s[face] = 0;
        c.displacement[face] = 0;
        if (a == 1 && y + 1 < g.ny) {
          const int f = i - x * g.nz;
          c.exchange_m_s[f] = 0;
          c.exchange_displacement[f] = 0;
        }
      }
    }
  });
}

template <class T>
struct FaceBuffers {
  T* mobility;
  T* predicted;
  T* threshold;
  // Without a relaxation loop XLA folds the interface subtraction into one CPU operation.
  bool immediate;

  SIM_HD float correct(const Chemistry& chem, size_t face, float drop, float dt) const {
    const float speed = chem.multiply_add(mobility[face] * dt, drop, predicted[face]);
    if (!threshold) return speed;
    const float reduced = immediate ? chem.multiply_add(-mobility[face] * dt, threshold[face], fabsf(speed))
                                    : fabsf(speed) - threshold[face];
    return limit_speed(speed, reduced);
  }
};

SIM_HD inline float update_pressure(const Chemistry& chem, float pressure, float weight, float imbalance,
                                    float& rounding) {
  const float increment = chem.multiply_add(weight, imbalance, -rounding);
  const float updated = pressure + increment;
  rounding = (updated - pressure) - increment;
  return updated;
}

template <class Exec, class T>
void relax(const Exec& exec, Pass p, int iterations, FaceBuffers<T> faces, const float* step, const float* weight,
           float* rounding, float* current, float* next) {
  const auto g = p.grid;
  if constexpr (requires { exec.relax(p, iterations, faces, weight, rounding, current, next); }) {
    if (step && step == p.chem.tick_s && exec.relax(p, iterations, faces, weight, rounding, current, next)) return;
  }
  // One writer per cell. Recompute the shared face corrections to avoid an extra grid per iteration.
  for (int k = 0; k < iterations; ++k) {
    exec.each("fluid relaxation", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
      if (!p.active(w)) return;
      const int idx = w * g.n + i;
      const float pressure = current[idx];
      if ((!step && !g.interior(i)) || weight[idx] == 0) {
        next[idx] = pressure;
        return;
      }
      const float dt = step ? *step : 1.f;
      float imbalance = 0;
      for (int a = 0; a < 3; ++a) {
        const size_t f = (static_cast<size_t>(w) * 3 + a) * g.n + i;
        const int stride = g.stride(a);
        const float incoming = faces.correct(p.chem, f - stride, current[idx - stride] - pressure, dt);
        const float outgoing = faces.correct(p.chem, f, pressure - current[idx + stride], dt);
        imbalance += incoming - outgoing;
      }
      next[idx] = update_pressure(p.chem, pressure, weight[idx], imbalance, rounding[idx]);
    });
    auto tmp = current;
    current = next;
    next = tmp;
  }
}

template <class Exec>
void solve(const Exec& exec, Pass p, int iterations, Projection system) {
  const FaceBuffers<const float> faces{system.response, system.predicted, system.threshold, false};
  auto* rounding = system.rounding ? system.rounding : p.scratch.get<float>(0);
  auto* temporary = p.scratch.get<float>(1);
  auto* current = iterations % 2 ? temporary : p.cells.pressure_pa;
  auto* next = iterations % 2 ? p.cells.pressure_pa : temporary;
  const auto g = p.grid;
  exec.each("initial pressure", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
    const int j = w * g.n + i;
    if (!system.rounding) rounding[j] = 0;
    current[j] = p.cells.pressure_pa[j];
  });
  relax(exec, p, iterations, faces, nullptr, system.weight, rounding, current, next);
}

SIM_HD inline float shear_weight(const Cells& c, const Chemistry& chem, int i, float rho) {
  const float mu = chem.viscosity[chem.id(c.material[i])];
  const float dx = *chem.cell_size_m;
  return mu / (rho > 0 ? rho : 1.f) * *chem.tick_s * (1.f / (dx * dx));
}

// A face that borders a free drop exchanges both parcels when it reaches a full cell.
SIM_HD inline bool spill(Grid g, const Cells& c, const Chemistry& chem, int i, int j, size_t face, float rho,
                         float adjacent, float& speed) {
  const int m = chem.id(c.material[i]), n = chem.id(c.material[j]);
  const auto below_i = chem.state[chem.id(c.material[i - g.nz])];
  const auto below_j = chem.state[chem.id(c.material[j - g.nz])];
  const bool forward = chem.state[m] == kLiquid && below_i != kGas && chem.state[n] == kGas && below_j == kGas;
  const bool backward = chem.state[n] == kLiquid && below_j != kGas && chem.state[m] == kGas && below_i == kGas;
  if (!forward && !backward) return false;
  const float dx = *chem.cell_size_m, dt = *chem.tick_s;
  const float mass = fmaxf(fmaxf(rho, adjacent), 1e-12f);
  const float drag = (chem.viscosity[m] + chem.viscosity[n]) / mass * (1.f / (dx * dx));
  const float drive = 0.5f * kGravity * (rho - adjacent) / mass;
  speed = chem.multiply_add(dt, drive, c.velocity_m_s[face]) / chem.multiply_add(dt, drag, 1.f);
  return (forward && speed > 0) || (backward && speed < 0);
}

inline constexpr int kMobilityPlane = 1;
inline constexpr int kWeightPlane = 10;
inline constexpr int kRoundingPlane = 11;
inline constexpr int kPressureSwapPlane = 12;

template <bool Predict, class Exec>
void project(const Exec& exec, Pass p, int iterations, const float* interface_pa, uint8_t* spills,
             uint8_t* material = nullptr, uint16_t* temperature = nullptr) {
  if (iterations < 0) iterations = 0;
  const auto g = p.grid;
  auto density = p.scratch.get<float>(0);
  const FaceBuffers<float> faces{p.scratch.get<float>(kMobilityPlane), p.scratch.get<float>(4),
                                 Predict || interface_pa ? p.scratch.get<float>(7) : nullptr, iterations == 0};
  auto weight = p.scratch.get<float>(kWeightPlane);
  auto rounding = p.scratch.get<float>(kRoundingPlane);
  auto temporary = p.scratch.get<float>(kPressureSwapPlane);
  exec.each("fluid density", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
    if (!p.active(w)) return;
    const int idx = w * g.n + i;
    density[idx] = fluid_density(p.cells.world(g, w), p.chem, i);
  });
  exec.each("fluid faces", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
    if (!p.active(w)) return;
    const auto c = p.cells.world(g, w);
    const auto rho = density + static_cast<size_t>(w) * g.n;
    const float dt = *p.chem.tick_s, dx = *p.chem.cell_size_m;
    const bool fluid = g.interior(i) && rho[i] > 0;
    int walls = 0;
    if (Predict && fluid) {
      for (int a = 0; a < 3; ++a) {
        walls += (rho[i + g.stride(a)] == 0) + (rho[i - g.stride(a)] == 0);
      }
    }
    for (int a = 0; a < 3; ++a) {
      const size_t f = static_cast<size_t>(a) * g.n + i;
      const size_t index = static_cast<size_t>(w) * 3 * g.n + f;
      const int j = fluid ? i + g.stride(a) : i;
      if (!fluid || !g.interior(j) || rho[j] <= 0) {
        faces.mobility[index] = 0;
        faces.predicted[index] = 0;
        if (faces.threshold) faces.threshold[index] = 0;
        continue;
      }
      const float mobility = 1.f / (dx * (0.5f * (rho[i] + rho[j])));
      faces.mobility[index] = mobility;
      if (Predict) {
        float neighbors = 0;
        for (int axis = 0; axis < 3; ++axis) {
          neighbors += c.velocity_m_s[f + g.stride(axis)];
          neighbors += c.velocity_m_s[f - g.stride(axis)];
        }
        const float shear = 0.5f * (shear_weight(c, p.chem, i, rho[i]) + shear_weight(c, p.chem, j, rho[j]));
        const float drag = 0.25f + 0.5f * walls;
        const float smooth = p.chem.multiply_add(shear, neighbors, c.velocity_m_s[f]) /
                             p.chem.multiply_add(dt, drag, p.chem.multiply_add(6.f, shear, 1.f));
        faces.predicted[index] = a == 1 ? smooth - kGravity * dt : smooth;
        const auto first = p.chem.state[p.chem.id(c.material[i])], second = p.chem.state[p.chem.id(c.material[j])];
        const bool surface = (first == kLiquid && second == kGas) || (a != 1 && first == kGas && second == kLiquid);
        const float head = surface ? 0.5f * kGravity * dx * fabsf(rho[i] - rho[j]) : 0.f;
        faces.threshold[index] = faces.immediate ? head : (mobility * dt) * head;
      } else {
        faces.predicted[index] = c.velocity_m_s[f];
        if (interface_pa) {
          faces.threshold[index] = faces.immediate ? interface_pa[index] : (mobility * dt) * interface_pa[index];
        }
      }
    }
  });
  auto current = iterations % 2 ? temporary : p.cells.pressure_pa;
  auto next = iterations % 2 ? p.cells.pressure_pa : temporary;
  exec.each("fluid diagonal", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
    if (!p.active(w)) return;
    const int idx = w * g.n + i;
    float total = 0;
    if (g.interior(i)) {
      for (int a = 0; a < 3; ++a) {
        const size_t f = (static_cast<size_t>(w) * 3 + a) * g.n + i;
        total += faces.mobility[f] + faces.mobility[f - g.stride(a)];
      }
    }
    current[idx] = total > 0 ? p.cells.pressure_pa[idx] : 0.f;
    const float diagonal = total * *p.chem.tick_s;
    weight[idx] = diagonal > 0 ? (2.f / 3.f) / diagonal : 0.f;
    rounding[idx] = 0;
  });
  relax(exec, p, iterations, faces, p.chem.tick_s, weight, rounding, current, next);
  exec.each("fluid correction", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
    if (!p.active(w)) return;
    if (material) {
      const int idx = w * g.n + i;
      material[idx] = p.cells.material[idx];
      temperature[idx] = p.cells.temp[idx];
    }
    const auto c = p.cells.world(g, w);
    const auto rho = density + static_cast<size_t>(w) * g.n;
    const float dt = *p.chem.tick_s;
    for (int a = 0; a < 3; ++a) {
      const size_t f = static_cast<size_t>(a) * g.n + i;
      const size_t index = static_cast<size_t>(w) * 3 * g.n + f;
      const int j = g.roll(i, a, 1);
      float speed = faces.correct(p.chem, index, c.pressure_pa[i] - c.pressure_pa[j], dt);
      if (Predict) {
        if (fabsf(speed) < kRestSpeed) speed = 0;
        const bool open = g.interior(i) && g.interior(j);
        if (!open) speed = 0;
        spills[index] = open && a != 1 && spill(g, c, p.chem, i, j, f, rho[i], rho[j], speed);
        const float delta = bound_delta(speed * dt * (1.f / *p.chem.cell_size_m));
        c.displacement[f] = speed == 0 ? 0 : bound_delta(c.displacement[f] + delta);
      }
      c.velocity_m_s[f] = speed;
    }
  });
}

// One worker per column. Carry the original upper values through a swap so each
// face sees the same parcels as the reference predictor before disjoint selection.
template <class Exec>
void counterflow(const Exec& exec, Pass p, uint8_t* reserved, const uint8_t* original, const uint8_t* locked) {
  const auto g = p.grid;
  exec.each("fluid counterflow", g.worlds, g.nx * g.nz, [=] SIM_DEVICE(int w, int col) {
    if (!p.active(w)) return;
    const auto c = p.cells.world(g, w);
    const auto blocked = reserved + static_cast<size_t>(w) * g.n;
    const float dt = *p.chem.tick_s, dx = *p.chem.cell_size_m;
    int i = g.index(col / g.nz, 0, col % g.nz);
    blocked[i] = 1;
    float lower = fluid_density(c, p.chem, i);
    float mu = p.chem.viscosity[p.chem.id(c.material[i])];
    bool accepted = false;
    for (int y = 0; y < g.ny - 1; ++y, i += g.nz) {
      const int j = i + g.nz;
      const int index = w * g.n + j;
      blocked[j] = !g.interior(j) || (locked && locked[index]) || original[index] != c.material[j];
      const float upper = fluid_density(c, p.chem, j);
      const float next_mu = p.chem.viscosity[p.chem.id(c.material[j])];
      const int f = exchange_index(g, i);
      const bool available = !blocked[i] && !blocked[j];
      float speed = 0, pending = 0;
      if (available && lower > 0 && upper > lower) {
        const float drag = (mu + next_mu) / upper * (1.f / (dx * dx));
        const float acceleration = kGravity * (lower - upper) / upper;
        speed = p.chem.multiply_add(dt, acceleration, c.exchange_m_s[f]) / p.chem.multiply_add(dt, drag, 1.f);
        pending = c.exchange_displacement[f] + fmaxf(speed * dt * (1.f / dx), -1.f);
      }
      c.exchange_m_s[f] = speed;
      c.exchange_displacement[f] = fmaxf(pending, -1.f);
      const bool previous = accepted;
      accepted = !previous && pending <= -1;
      if (accepted) movement::exchange(c, i, j);
      blocked[i] |= previous || accepted;
      lower = upper;
      mu = next_mu;
    }
    blocked[i] |= accepted;
  });
}

// Only a node on a cycle can send a parcel. Its smallest index owns the whole rotation.
// A faster cursor detects a path into a different cycle, including a self edge.
SIM_HD inline bool owns_cycle(const int* target, int i) {
  int slow = target[i];
  if (slow <= i) return false;
  int fast = target[slow];
  while (slow > i) {
    if (slow == fast) return false;
    slow = target[slow];
    fast = target[target[fast]];
  }
  return slow == i;
}

template <class Exec>
void transport(const Exec& exec, Pass p, const uint8_t* spills, uint8_t* reserved) {
  const auto g = p.grid;
  auto destinations = p.scratch.get<int>(0);
  exec.each("fluid targets", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
    if (!p.active(w)) return;
    const auto c = p.cells.world(g, w);
    const auto blocked = reserved + static_cast<size_t>(w) * g.n;
    auto target = destinations + static_cast<size_t>(w) * g.n;
    target[i] = i;
    if (blocked[i] || !g.interior(i)) return;
    const auto pair = spills + static_cast<size_t>(w) * 3 * g.n;
    float best = 1.f;
    uint64_t tie = 0;
    int choice = -1;
    for (int d = 0; d < 6; ++d) {
      const int a = d / 2;
      const bool forward = d % 2 != 0;
      const int j = i + (forward ? 1 : -1) * g.stride(a);
      if (blocked[j]) continue;
      const size_t f = static_cast<size_t>(a) * g.n + (forward ? i : j);
      const float pending = c.displacement[f];
      const float score = pair[f] && fabsf(pending) >= 1 ? 2.f : (forward ? pending : -pending);
      if (score < best) continue;
      const auto index = static_cast<uint64_t>(d) * g.n + i;
      const auto key = p.draw(w, 2);
      const auto draw = p.chem.x64_draws ? bits64(key, index) >> 12U : bits(key, index) >> 9U;
      if (choice < 0 || score > best || draw > tie) {
        best = score;
        tie = draw;
        choice = j;
      }
    }
    if (choice >= 0) target[i] = choice;
  });
  exec.each("fluid cycles", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
    if (!p.active(w)) return;
    const auto target = destinations + static_cast<size_t>(w) * g.n;
    if (!owns_cycle(target, i)) return;
    const auto c = p.cells.world(g, w);
    auto parcel = c.load(i);
    int j = i;
    do {
      j = target[j];
      const auto displaced = c.load(j);
      c.store(j, parcel);
      reserved[w * g.n + j] = 1;
      parcel = displaced;
    } while (j != i);
  });
}

// The shifted block chooses its axis once and owns all four disjoint faces.
// A wrapping block touches the shell at every corner.
template <class Exec>
void diffuse(const Exec& exec, Pass p, float diffusivity, const uint8_t* reserved, uint8_t* changed,
             const float* per_world = nullptr) {
  const auto g = p.grid;
  exec.each("fluid diffusion", g.worlds, g.n / 8, [=] SIM_DEVICE(int w, int block) {
    if (!p.active(w)) return;
    const auto c = p.cells.world(g, w);
    const float dx = *p.chem.cell_size_m;
    const float rate = per_world ? per_world[w] : diffusivity;
    const float chance = 6 * rate * *p.chem.tick_s * (1.f / (dx * dx));
    if (chance <= 0) return;
    const int offset = p.choice(w, 3, 0, 8);
    const int x = 2 * (block / (g.ny / 2) / (g.nz / 2)) + offset % 2;
    const int y = 2 * ((block / (g.nz / 2)) % (g.ny / 2)) + (offset / 2) % 2;
    const int z = 2 * (block % (g.nz / 2)) + offset / 4;
    if (x + 1 >= g.nx || y + 1 >= g.ny || z + 1 >= g.nz) return;
    const int a = p.choice(w, 4, block, 3);
    const int u = g.stride((a + 1) % 3), v = g.stride((a + 2) % 3);
    for (int pair = 0; pair < 4; ++pair) {
      const int i = g.index(x, y, z) + (pair % 2) * u + (pair / 2) * v;
      const int j = i + g.stride(a);
      if (!g.interior(i) || !g.interior(j)) continue;
      if (reserved && (reserved[w * g.n + i] || reserved[w * g.n + j])) continue;
      if (c.material[i] == c.material[j]) continue;
      if (p.chem.state[p.chem.id(c.material[i])] != kGas || p.chem.state[p.chem.id(c.material[j])] != kGas) continue;
      if (p.trial(w, 5, i, chance)) {
        movement::exchange(c, i, j);
        if (changed) changed[w * g.n + i] = changed[w * g.n + j] = 1;
      }
    }
  });
}

}  // namespace fluid

template <class Exec>
void refresh_flow(const Exec& exec, Pass p, const uint8_t* previous) {
  fluid::refresh(exec, p, {.previous = previous});
}

template <class Exec>
void project_velocity(const Exec& exec, Pass p, int iterations, const float* interface_pa = nullptr) {
  fluid::project<false>(exec, p, iterations, interface_pa, nullptr);
}

template <class Exec>
void gas_diffusion(const Exec& exec, Pass p, float diffusivity, const uint8_t* reserved = nullptr) {
  fluid::diffuse(exec, p, diffusivity, reserved, nullptr);
}

template <class Exec>
void flow(const Exec& exec, Pass p, int iterations = 16, bool paths = true, float diffusivity = 2e-5f,
          const float* per_world = nullptr, const uint8_t* locked = nullptr) {
  // After the last sweep, correction can reuse the three scalar planes. Parcels stay intact until powder moves.
  auto spills = p.scratch.get<uint8_t>(fluid::kWeightPlane);
  auto material = p.scratch.get<uint8_t>(fluid::kRoundingPlane);
  auto temperature = p.scratch.get<uint16_t>(fluid::kPressureSwapPlane);
  fluid::project<true>(exec, p, iterations, nullptr, spills, material, temperature);
  move(exec, p, true, locked);
  // Correction is the last reader of face mobility.
  auto reserved = p.scratch.get<uint8_t>(fluid::kMobilityPlane);
  fluid::counterflow(exec, p, reserved, material, locked);
  if (paths) fluid::transport(exec, p, spills, reserved);
  fluid::diffuse(exec, p, diffusivity, reserved, reserved, per_world);
  fluid::refresh(exec, p, {.previous = material, .temperature = temperature, .reserved = reserved});
}

}  // namespace sim
