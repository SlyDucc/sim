#pragma once

#include "simulation/physics.h"

namespace sim {

namespace reaction {

struct Pair {
  unsigned a, b;
};

SIM_HD inline Pair paired_cells(unsigned nx, unsigned ny, unsigned nz, int phase, unsigned i) {
  const unsigned axis = (phase % 3 + 3) % 3;
  const auto offset = static_cast<unsigned>(phase);
  const unsigned block = i / 4, xy = block / (nz / 2);
  const unsigned high = (i / 2) % 2, low = i % 2;
  // The two coordinates orthogonal to the phase axis follow the JAX draw order.
  unsigned x = 2 * (xy / (ny / 2)) + (offset & 1U) + (axis == 0 ? 0 : high);
  unsigned y = 2 * (xy % (ny / 2)) + ((offset >> 1U) & 1U) + (axis == 1 ? 0 : (axis == 0 ? high : low));
  unsigned z = 2 * (block % (nz / 2)) + ((offset >> 2U) & 1U) + (axis == 2 ? 0 : low);
  if (x == nx) x = 0;
  if (y == ny) y = 0;
  if (z == nz) z = 0;
  const unsigned a = (x * ny + y) * nz + z;
  const unsigned stride = axis == 0 ? ny * nz : (axis == 1 ? nz : 1);
  const unsigned extent = axis == 0 ? nx : (axis == 1 ? ny : nz);
  const unsigned coord = axis == 0 ? x : (axis == 1 ? y : z);
  return {a, coord + 1 < extent ? a + stride : a - (extent - 1) * stride};
}

struct Rules {
  const int32_t* first;
  const int32_t* second;
  const float* chance;
  const float* low;
  const float* high;
  const int8_t* charged;
  const int8_t* burning;
  unsigned kinds, slots;
};

SIM_HD inline bool matches(int requirement, bool a, bool b) {
  return requirement == -1 || (requirement == a && requirement == b);
}

struct Products {
  int32_t a, b;
};

template <class State, class Trial>
SIM_HD inline Products products(const State& c, size_t a, size_t b, const Rules& rules, size_t pair, Trial trial,
                                bool reject_nan) {
  for (unsigned slot = 0; slot < rules.slots; ++slot) {
    const size_t k = pair * rules.slots + slot;
    const float chance = rules.chance[k];
    if (!(chance > 0)) continue;
    const float ta = from_bf16(c.temp[a]), tb = from_bf16(c.temp[b]);
    const float lo = rules.low[k], hi = rules.high[k];
    if (ta < lo || ta > hi || tb < lo || tb > hi) continue;
    if (reject_nan && (ta != ta || tb != tb || lo != lo || hi != hi)) continue;
    if (!matches(rules.charged[k], c.charge[a] != 0, c.charge[b] != 0) ||
        !matches(rules.burning[k], c.burn[a] != 0, c.burn[b] != 0)) {
      continue;
    }
    if (trial(slot, chance)) return {rules.first[k], rules.second[k]};
  }
  return {-1, -1};
}

}  // namespace reaction

template <class Exec>
void react(const Exec& exec, Pass p) {
  const auto g = p.grid;
  exec.each("react", g.worlds, g.n / 2, [=] SIM_DEVICE(int w, int i) {
    if (!p.active(w)) return;
    const auto [a, b] = reaction::paired_cells(g.nx, g.ny, g.nz, p.phase(w), i);
    if (b <= a) return;
    const Cells c = p.cells.world(g, w);
    const auto& chem = p.chem;
    const int first = c.material[a], second = c.material[b];
    const auto kinds = static_cast<unsigned>(chem.kinds), slots = static_cast<unsigned>(chem.slots);
    const reaction::Rules rules{chem.prod_a,      chem.prod_b,      chem.chance, chem.temp_lo, chem.temp_hi,
                                chem.charged_req, chem.burning_req, kinds,       slots};
    const int pair = chem.id(first) * chem.kinds + chem.id(second);
    const auto trial = [&](unsigned slot, float chance) {
      return p.trial(w, 0, static_cast<uint64_t>(i) * slots + slot, chance);
    };
    const auto result = reaction::products(c, a, b, rules, pair, trial, false);
    if (result.a >= 0 && result.a != first) c.reset(a, result.a);
    if (result.b >= 0 && result.b != second) c.reset(b, result.b);
  });
}

SIM_HD inline float heat_share(const Chemistry& chem, int a, int b) {
  const float ca = chem.density[a] * chem.heat_capacity[a], cb = chem.density[b] * chem.heat_capacity[b];
  const float ka = chem.diffusivity[a] * ca, kb = chem.diffusivity[b] * cb;
  if (ca <= 0 || ka + kb <= 0) return 0;
  const float factor = divide(*chem.heat_speedup * *chem.tick_s, *chem.cell_size_m * *chem.cell_size_m);
  const float raw = divide(2.f * ka * kb, ka + kb) * factor;
  const float cap = .125f * (ca < cb ? ca : cb);
  return divide(raw < cap ? raw : cap, ca);
}

SIM_HD inline uint16_t stochastic_temp(float t, uint32_t index, uint32_t seed) {
  const uint32_t mix = (index + seed) * 0x9e3779b1U;
  const uint32_t draw = ((mix ^ (mix >> 15U)) * 0x85ebca6bU) >> 16U;
  return static_cast<uint16_t>((float_bits(t) + draw) >> 16U);
}

namespace thermal {

// Material and burn are read by adjacent cells. Keep a snapshot until all readers finish.
struct Heated {
  uint16_t temp;
  uint8_t material, burn;
};

struct Conductor {
  uint8_t material;
  int8_t charge;
};

static_assert(sizeof(Heated) <= sizeof(float) && sizeof(Conductor) <= sizeof(float));

SIM_HD inline float heat_from_face(const Chemistry& chem, const float* row, uint8_t material, uint16_t temp,
                                   float start, float delta) {
  return chem.multiply_add(row[chem.id(material)], from_bf16(temp) - start, delta);
}

template <class Exec>
void diffuse(const Exec& exec, Pass p, Heated* next) {
  const auto g = p.grid;
  exec.each("diffuse heat", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
    if (!p.active(w)) return;
    const Cells c = p.cells.world(g, w);
    const auto& chem = p.chem;
    const float start = from_bf16(c.temp[i]);
    const auto* row = p.coefficients.heat_share + static_cast<size_t>(chem.id(c.material[i])) * chem.kinds;
    float delta = 0;
    const auto adjacent = g.faces(i);
#ifdef __CUDACC__
#pragma unroll
#endif
    for (const int j : adjacent.neighbors) {
      if (j >= 0 && c.temp[j] != c.temp[i]) {
        delta = heat_from_face(chem, row, c.material[j], c.temp[j], start, delta);
      }
    }
    const float t = adjacent.floor() ? *chem.geo_temp : (adjacent.sky() ? *chem.sky_temp : start + delta);
    const int m = chem.id(c.material[i]);
    const int product = t > chem.temp_high[m] && chem.high_into[m] >= 0
                            ? chem.high_into[m]
                            : (t < chem.temp_low[m] ? chem.low_into[m] : -1);
    Heated result{stochastic_temp(t, i, p.phases[w].heat_seed), c.material[i], c.burn[i]};
    if (product >= 0) {
      result.material = static_cast<uint8_t>(product);
      result.burn = c.age[i] = 0;
      if (c.moisture) c.moisture[i] = 0;
    }
    next[w * g.n + i] = result;
  });
}

struct Fuel {
  uint8_t material, burn;
};
static_assert(sizeof(Fuel) <= sizeof(float));

struct FireRule {
  float heat, start;
  int ticks;
  uint8_t product;
  bool active;
  float cap = 1000.f, auto_ignite = 300.f;
  int dry_step = 24;
  bool preserve_nan = false;
};

struct Burned {
  float temp;
  Fuel fuel;
  uint8_t moisture;
};

template <class Burning, class Heat, class Trial>
SIM_HD inline Burned burn_cell(Fuel fuel, float initial, uint8_t moisture, FireRule rule, Grid::Faces adjacent,
                               Burning burning, Heat heat, Trial passes) {
  float received = 0;
  bool exposed = initial >= rule.auto_ignite;
#ifdef __CUDACC__
#pragma unroll
#endif
  for (const auto j : adjacent.neighbors) {
    if (j != adjacent.kMissing && burning(j)) {
      received += heat(j);
      exposed = true;
    }
  }
  float temp = initial + received;
  if (fuel.burn && rule.active) {
    temp += rule.heat;
    if (!rule.preserve_nan || temp == temp) temp = fminf(fmaxf(temp, rule.start), fmaxf(rule.start, rule.cap));
  }
  const int next = fuel.burn ? fuel.burn - 1 : (exposed && rule.ticks > 0 && passes() ? rule.ticks : 0);
  const int loss = exposed || next > 0 ? rule.dry_step : 0;
  if (fuel.burn == 1) {
    fuel.material = rule.product;
    moisture = 0;
  } else {
    moisture = moisture > loss ? static_cast<uint8_t>(moisture - loss) : 0;
  }
  fuel.burn = static_cast<uint8_t>(next);
  return {temp, fuel, moisture};
}

template <bool Chain, class Exec>
void burn(const Exec& exec, Pass p, const Heated* snapshot, Conductor* conductors, Fuel* remaining) {
  const auto g = p.grid;
  exec.each("fire", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
    if (!p.active(w)) return;
    const Cells c = p.cells.world(g, w);
    const auto& chem = p.chem;
    const auto* heated = Chain ? snapshot + static_cast<size_t>(w) * g.n : nullptr;
    const auto material = [&](int j) { return Chain ? heated[j].material : c.material[j]; };
    const auto burning = [&](int j) { return Chain ? heated[j].burn : c.burn[j]; };
    const auto heat = [&](int j) { return chem.burn_heat[chem.id(material(j))] * *chem.tick_s; };
    const int m = chem.id(material(i));
    const float start = from_bf16(Chain ? heated[i].temp : c.temp[i]);
    const uint8_t moisture = c.moisture ? c.moisture[i] : 0;
    const auto passes = [&]() {
      const float chance = chem.flammability[m] * fmaxf(0.f, 1.f - 2.f * (moisture * (1.f / 255.f)));
      return p.trial(w, 0, i, chance);
    };
    const auto product = static_cast<uint8_t>(chem.burn_into[m] < 0 ? chem.air : chem.burn_into[m]);
    const FireRule rule{heat(i), chem.start_temp[m], chem.burn_ticks[m], product, chem.burn_heat[m] > 0};
    const auto result = burn_cell({material(i), burning(i)}, start, moisture, rule, g.faces(i), burning, heat, passes);
    c.temp[i] = to_bf16(result.temp);
    if (c.moisture) c.moisture[i] = result.moisture;
    if (Chain) {
      conductors[w * g.n + i] = {result.fuel.material, c.charge[i]};
      c.burn[i] = result.fuel.burn;
    } else {
      remaining[w * g.n + i] = result.fuel;
    }
  });
}

template <class Read>
SIM_HD inline int8_t diffuse_charge(const Chemistry& chem, float factor, int i, Grid::Faces adjacent, Read read) {
  const auto cell = read(i);
  int q{cell.charge};
  if (chem.conducts[chem.id(cell.material)]) {
    int delta = 0;
#ifdef __CUDACC__
#pragma unroll
#endif
    for (const auto j : adjacent.neighbors) {
      if (j == adjacent.kMissing) continue;
      const auto neighbor = read(j);
      if (chem.conducts[chem.id(neighbor.material)]) delta += neighbor.charge - q;
    }
    const float value = chem.multiply_add(factor, delta, q);
#ifdef __CUDA_ARCH__
    q = __float2int_rn(value);
#else
    q = static_cast<int>(nearbyintf(value));
#endif
  }
  return static_cast<int8_t>(q < -127 ? -127 : (q > 127 ? 127 : q));
}

SIM_HD inline Conductor charged_cell(uint8_t material, int8_t charge, int product) {
  if (charge && product >= 0) return {static_cast<uint8_t>(product), 0};
  return {material, charge};
}

template <bool Chain, class Exec>
void conduct(const Exec& exec, Pass p, const Conductor* snapshot, int8_t* next) {
  const auto g = p.grid;
  exec.each("charge", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
    if (!p.active(w)) return;
    const Cells c = p.cells.world(g, w);
    const auto& chem = p.chem;
    const auto* state = Chain ? snapshot + static_cast<size_t>(w) * g.n : nullptr;
    const auto read = [&](int j) { return Chain ? state[j] : Conductor{c.material[j], c.charge[j]}; };
    const float factor = fminf(3.f * *chem.tick_s, 1.f / 6.f);
    const auto q = diffuse_charge(chem, factor, i, g.faces(i), read);
    if (!Chain) {
      next[w * g.n + i] = q;
    } else {
      const auto material = state[i].material;
      const auto result = charged_cell(material, q, chem.charged_into[chem.id(material)]);
      c.material[i] = result.material;
      c.charge[i] = result.charge;
    }
  });
}

}  // namespace thermal

// Equal clocks let consecutive passes consume each other's immutable results.
template <class Exec>
void heat_fire_charge(const Exec& exec, Pass p) {
  auto* heated = p.scratch.get<thermal::Heated>(0);
  auto* conductors = p.scratch.get<thermal::Conductor>(1);
  thermal::diffuse(exec, p, heated);
  p.phases += p.grid.worlds;
  thermal::burn<true>(exec, p, heated, conductors, nullptr);
  p.phases += p.grid.worlds;
  thermal::conduct<true>(exec, p, conductors, nullptr);
}

template <class Exec>
void heat(const Exec& exec, Pass p) {
  const auto g = p.grid;
  auto* next = p.scratch.get<thermal::Heated>(0);
  thermal::diffuse(exec, p, next);
  exec.each("apply heat", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
    if (!p.active(w)) return;
    const int j = w * g.n + i;
    p.cells.material[j] = next[j].material;
    p.cells.temp[j] = next[j].temp;
    p.cells.burn[j] = next[j].burn;
  });
}

template <class Exec>
void fire(const Exec& exec, Pass p) {
  const auto g = p.grid;
  auto* next = p.scratch.get<thermal::Fuel>(0);
  thermal::burn<false>(exec, p, nullptr, nullptr, next);
  exec.each("burnout", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
    if (!p.active(w)) return;
    const int j = w * g.n + i;
    p.cells.material[j] = next[j].material;
    p.cells.burn[j] = next[j].burn;
  });
}

template <class Exec>
void charge(const Exec& exec, Pass p) {
  const auto g = p.grid;
  auto* next = p.scratch.get<int8_t>(0);
  thermal::conduct<false>(exec, p, nullptr, next);
  exec.each("apply charge", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
    if (!p.active(w)) return;
    const Cells c = p.cells.world(g, w);
    const auto material = c.material[i];
    const auto result = thermal::charged_cell(material, next[w * g.n + i], p.chem.charged_into[p.chem.id(material)]);
    c.material[i] = result.material;
    c.charge[i] = result.charge;
  });
}

}  // namespace sim
