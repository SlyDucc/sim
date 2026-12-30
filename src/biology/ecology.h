#pragma once

#include <bit>
#include <cmath>
#include <cstdint>

#include "biology/season.h"
#include "simulation/physics.h"
#include "simulation/random.h"

namespace sim {
namespace ecology {

// XLA groups cumulative products recursively in windows of 16. A column deeper than 16 windows
// keeps one partial product per level. The base-16 digits of count identify the completed windows.
SIM_HD inline float column_prefix(float* levels, unsigned count, float product) {
  unsigned level = 0;
  for (unsigned n = count;; n /= 16) {
    if (n % 16 != 1) product *= levels[level];
    levels[level++] = product;
    if (n % 16 != 0) break;
  }
  float prefix = 1.f;
  for (unsigned shift = 24;; shift -= 4) {
    if (((count >> shift) & 15u) != 0) prefix *= levels[shift / 4];
    if (shift == 0) return prefix;
  }
}

SIM_HD inline bool has_neighbor(Grid g, const uint8_t* material, int i, int need) {
  const int x = g.x(i), y = g.y(i), z = g.z(i);
  for (int a = x > 0 ? x - 1 : x; a <= x + 1 && a < g.nx; ++a) {
    for (int b = y > 0 ? y - 1 : y; b <= y + 1 && b < g.ny; ++b) {
      for (int d = z > 0 ? z - 1 : z; d <= z + 1 && d < g.nz; ++d) {
        const int j = g.index(a, b, d);
        if (j != i && material[j] == need) return true;
      }
    }
  }
  return false;
}

SIM_HD inline float water(uint8_t amount, float capacity) {
  const float fraction = static_cast<float>(amount) * (1.f / 255.f);
  return fraction < capacity ? fraction : capacity;
}

// Each source offers at most one direction per slot. Lower bits win, first by slot, then by
// direction (up, down, six random face choices, self). Three nine-bit groups fit in a word.
SIM_HD inline uint32_t offers(const Pass& p, const Cells& c, const uint8_t* snapshot, int w, int i) {
  const auto& chem = p.chem;
  const int row = chem.id(snapshot[i]) * chem.emits;
  uint32_t mask = 0;
  for (int slot = 0; slot < chem.emits; ++slot) {
    const int rule = row + slot;
    if (chem.emit_product[rule] < 0 || chem.emit_chance[rule] <= 0) continue;
    const float t = from_bf16(c.temp[i]);
    if (t < chem.emit_temp_lo[rule] || t > chem.emit_temp_hi[rule] ||
        from_bf16(c.light[i]) < chem.emit_min_light[rule]) {
      continue;
    }
    const int below = p.grid.neighbor(i, 1, -1);
    const int required = chem.emit_need_below[rule];
    if (required >= 0 && (below < 0 || snapshot[below] != required)) continue;
    if (chem.emit_need_moisture_below[rule] > 0) {
      if (!c.moisture || below < 0) continue;
      const float capacity = chem.water_capacity[chem.id(snapshot[below])];
      if (water(c.moisture[below], capacity) < chem.emit_need_moisture_below[rule]) continue;
    }
    if (!p.trial(w, 2 * slot, i, chem.emit_chance[rule])) continue;
    const int need = chem.emit_need[rule];
    if (need >= 0 && !has_neighbor(p.grid, snapshot, i, need)) continue;
    int code = chem.emit_dir[rule];
    if (code == 2) {
      code = 2 + p.choice(w, 2 * slot + 1, i, 6);
    } else if (code == 3) {
      code = 8;
    } else if (code < 0 || code > 1) {
      continue;
    }
    mask |= 1u << static_cast<unsigned>(9 * slot + code);
  }
  return mask;
}

SIM_HD inline int source(Grid g, int i, int code) {
  if (code == 8) return i;
  const int axis = code < 2 ? 1 : (code - 2) / 2;
  return g.neighbor(i, axis, code % 2 == 0 ? -1 : 1);
}

SIM_HD inline uint32_t candidates(Grid g, const uint32_t* masks, int i, bool empty) {
  constexpr uint32_t kSlots = 1u | (1u << 9u) | (1u << 18u);
  uint32_t choices = masks[i] & (kSlots << 8u);
  if (empty) {
    for (int code = 0; code < 8; ++code) {
      const int j = source(g, i, code);
      if (j >= 0) choices |= masks[j] & (kSlots << static_cast<unsigned>(code));
    }
  }
  return choices;
}

struct Drain {
  uint8_t amount[3];
};

SIM_HD inline uint8_t age_cell(const Cells& c, const Chemistry& chem, int i, int m, float daylight) {
  if (dormant(chem, m, daylight)) return c.material[i];
  if (c.age[i] < 255) ++c.age[i];
  if (chem.max_age[m] > 0 && c.age[i] >= chem.max_age[m] && chem.age_into[m] >= 0) {
    c.age[i] = c.burn[i] = 0;
    return static_cast<uint8_t>(chem.age_into[m]);
  }
  return c.material[i];
}

SIM_HD inline int edge(Grid g, int i, int face) {
  const int j = g.neighbor(i, face / 2, face % 2 == 0 ? 1 : -1);
  return j < 0 ? i : j;
}

}  // namespace ecology

template <class Exec>
void advance_age(const Exec& exec, Pass p, ecology::Season season) {
  const auto g = p.grid;
  exec.each("advance age", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
    if (!p.active(w)) return;
    const auto c = p.cells.world(g, w);
    const float daylight = season.daylight(w, g.x(i), g.nx);
    c.material[i] = ecology::age_cell(c, p.chem, i, p.chem.id(c.material[i]), daylight);
  });
}

template <bool FullLife, class Exec>
void life_columns(const Exec& exec, Pass p, ecology::Season season) {
  const auto g = p.grid;
  auto* aged = p.scratch.get<uint8_t>(0);
  exec.each("life columns", g.worlds, g.nx * g.nz, [=] SIM_DEVICE(int w, int column) {
    if (!p.active(w)) return;
    const auto c = p.cells.world(g, w);
    const auto& chem = p.chem;
    const float daylight = season.daylight(w, column / g.nz, g.nx);
    float light = 1.f, prefix = 1.f, window = 1.f;
    for (int y = g.ny - 1; y >= 0; --y) {
      const int i = g.index(column / g.nz, y, column % g.nz);
      const int m = chem.id(c.material[i]);
      c.light[i] = to_bf16(light * daylight);
      const int depth = g.ny - 1 - y;
      if (depth > 0 && y > 0) {
        window *= chem.transparency[m];
        light = prefix * window;
        if (depth % 16 == 0) {
          prefix = light;
          if (g.ny - 2 > 16 * 16) {
            auto* levels = p.scratch.get<float>(3) + static_cast<size_t>(w) * g.n + size_t{7} * column;
            prefix = ecology::column_prefix(levels, depth / 16, window);
          }
          window = 1.f;
        }
      }
      if (FullLife) aged[w * g.n + i] = ecology::age_cell(c, chem, i, m, daylight);
    }
  });
}

template <bool FullLife, class Exec>
void apply_emits(const Exec& exec, Pass p) {
  const auto g = p.grid;
  auto* aged = p.scratch.get<uint8_t>(0);
  auto* offers = p.scratch.get<uint32_t>(1);
  auto* drains = p.scratch.get<ecology::Drain>(2);
  exec.each("life offers", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
    if (!p.active(w)) return;
    const int base = w * g.n;
    const auto c = p.cells.world(g, w);
    if (!FullLife) aged[base + i] = c.material[i];
    offers[base + i] = ecology::offers(p, c, FullLife ? aged + base : c.material, w, i);
    if (p.cells.moisture) drains[base + i] = {};
  });
  exec.each("life targets", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
    if (!p.active(w)) return;
    const auto c = p.cells.world(g, w);
    const auto& chem = p.chem;
    const int base = w * g.n;
    const auto m = aged[base + i];
    const uint32_t choices = ecology::candidates(g, offers + base, i, chem.empty[chem.id(m)]);
    if (!choices) {
      c.material[i] = m;
      return;
    }
#ifdef __CUDA_ARCH__
    const int first = __ffs(static_cast<int>(choices)) - 1;
#else
    const int first = std::countr_zero(choices);
#endif
    const int j = ecology::source(g, i, first % 9);
    const int slot = first / 9;
    const int rule = chem.id(aged[base + j]) * chem.emits + slot;
    c.material[i] = static_cast<uint8_t>(chem.emit_product[rule]);
    c.age[i] = c.burn[i] = 0;
    // Only this target can accept the offer from (j, slot).
    if (c.moisture) {
      drains[base + j].amount[slot] = static_cast<uint8_t>(nearbyintf(255.f * chem.emit_consume_moisture_below[rule]));
    }
  });
  if (!p.cells.moisture) return;
  exec.each("life water", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
    if (!p.active(w)) return;
    const auto c = p.cells.world(g, w);
    int value = c.moisture[i];
    const int above = g.neighbor(i, 1, 1);
    if (above >= 0) {
      const auto drain = drains[w * g.n + above];
      value -= drain.amount[0] + drain.amount[1] + drain.amount[2];
    }
    if constexpr (FullLife) {
      const int cap = static_cast<int>(nearbyintf(255.f * p.chem.water_capacity[p.chem.id(c.material[i])]));
      if (value > cap) value = cap;
    }
    c.moisture[i] = static_cast<uint8_t>(value < 0 ? 0 : value);
  });
}

template <class Exec>
void life(const Exec& exec, Pass p, ecology::Season season = {}) {
  life_columns<true>(exec, p, season);
  apply_emits<true>(exec, p);
}

template <class Exec>
void fields(const Exec& exec, Pass p) {
  const auto g = p.grid;
  const Grid coarse{g.nx / 2, g.ny / 2, g.nz / 2, g.n / 8, g.worlds};
  auto* odor = p.scratch.get<uint16_t>(0);
  auto* sound = odor + static_cast<size_t>(coarse.n) * g.worlds;
  exec.each("fields diffuse", g.worlds, coarse.n, [=] SIM_DEVICE(int w, int i) {
    if (!p.active(w)) return;
    const auto c = p.cells.world(g, w);
    const auto& chem = p.chem;
    const float dt = *chem.tick_s;
    const float decay = exp2f(-dt / 0.3289406739480292f);
    const float coeff = fminf(3.f * dt, 1.f / 6.f);
    float odor_sum = 0.f, sound_sum = 0.f;
    for (int face = 0; face < 6; ++face) {
      const int j = ecology::edge(coarse, i, face);
      odor_sum += from_bf16(c.odor[j]);
      sound_sum += from_bf16(c.sound[j]);
    }
    const int start = g.index(2 * coarse.x(i), 2 * coarse.y(i), 2 * coarse.z(i));
    float corner[8];
    for (int k = 0; k < 8; ++k) {
      const int j = start + (k / 4) * g.stride(0) + ((k / 2) % 2) * g.nz + k % 2;
      corner[k] = chem.odor[chem.id(c.material[j])];
    }
    // Match XLA's reduction of each 2x2x2 block before adding the source to the decayed odor.
#ifdef __CUDA_ARCH__
    const float left = (corner[0] + corner[4]) + (corner[2] + corner[6]);
    const float right = (corner[1] + corner[5]) + (corner[3] + corner[7]);
    const float source = left + right;
#else
    const float source = (corner[0] + corner[1]) + (corner[2] + corner[3]) + (corner[4] + corner[5]) +
                         (corner[6] + corner[7]);
#endif
    const float a = from_bf16(c.odor[i]), b = from_bf16(c.sound[i]);
    const float diffuse = fmaxf(0.f, decay * (a + coeff * (odor_sum - 6.f * a)));
    odor[w * coarse.n + i] = to_bf16(fmaxf(0.f, diffuse + source * 0.125f));
    sound[w * coarse.n + i] = to_bf16(fmaxf(0.f, decay * chem.multiply_add(coeff, sound_sum - 6.f * b, b)));
  });
  exec.each("fields store", g.worlds, coarse.n, [=] SIM_DEVICE(int w, int i) {
    if (!p.active(w)) return;
    const int j = w * coarse.n + i;
    p.cells.odor[j] = odor[j];
    p.cells.sound[j] = sound[j];
  });
}

template <class Exec>
void moisture(const Exec& exec, Pass p) {
  if (!p.cells.moisture) return;
  const auto g = p.grid;
  auto* soaked = p.scratch.get<float>(0);
  auto* saturation = p.scratch.get<float>(1);
  auto* dry = p.scratch.get<uint8_t>(2);
  exec.each("moisture soak", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
    if (!p.active(w)) return;
    const auto c = p.cells.world(g, w);
    const auto& chem = p.chem;
    const int index = w * g.n + i;
    const float cap = chem.water_capacity[chem.id(c.material[i])];
    if (cap <= 0.f) {
      saturation[index] = 0.f;
      return;
    }
    bool source = false, above = false, exposed = false;
    for (int face = 0; face < 6; ++face) {
      const int m = chem.id(c.material[ecology::edge(g, i, face)]);
      source |= chem.water_source[m] != 0;
      exposed |= chem.empty[m] != 0;
      if (face == 2) above = chem.water_source[m];
    }
    float value = ecology::water(c.moisture[i], cap);
    if (source) value += (cap - value) * (above ? 0.5f : 0.25f);
    soaked[index] = value;
    saturation[index] = value / cap;
    dry[index] = exposed && !source;
  });
  exec.each("moisture diffuse", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
    if (!p.active(w)) return;
    const auto c = p.cells.world(g, w);
    const auto& chem = p.chem;
    const int index = w * g.n + i;
    const int m = chem.id(c.material[i]);
    const float cap = chem.water_capacity[m];
    if (cap <= 0.f) {
      c.moisture[i] = 0;
      return;
    }
    float delta = 0.f;
    for (int face = 0; face < 6; ++face) {
      // XLA CPU rounds the -x product before adding the +x contribution with a fused operation.
      const int j = ecology::edge(g, i, face < 2 ? 1 - face : face);
      const int pair = m * chem.kinds + chem.id(c.material[j]);
      delta = chem.multiply_add(chem.moisture_pair_g[pair], saturation[w * g.n + j] - saturation[index], delta);
    }
    float value = fminf(cap, fmaxf(0.f, soaked[index] + delta));
    if (dry[index]) {
      const float scale = fminf(3.f, fmaxf(0.1f, from_bf16(c.temp[i]) * (1.f / 20.f)));
      value = fmaxf(0.f, chem.multiply_add(-chem.evap_rate[m], scale, value));
    }
    const float scaled = value * 255.f;
    const float lo = floorf(scaled);
    c.moisture[i] = static_cast<uint8_t>(lo + p.trial(w, 0, i, scaled - lo));
  });
}

template <class Exec>
void hydrate(const Exec& exec, Pass p, Phase* phases, const float* saturation, int steps) {
  const auto g = p.grid;
  exec.each("seed ground", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
    const auto c = p.cells.world(g, w);
    const int m = p.chem.id(c.material[i]);
    if (saturation[w] > 0 && p.chem.state[m] == kPowder) {
      const float target = nearbyintf(p.chem.water_capacity[m] * saturation[w] * 255.f);
      if (target > c.moisture[i]) c.moisture[i] = static_cast<uint8_t>(fminf(target, 255.f));
    }
  });
  for (int step = 0; step < steps; ++step) {
    // Hydration folds the iteration directly into the seed, independently of the tick schedule.
    exec.each("hydration key", g.worlds, 1,
              [=] SIM_DEVICE(int w, int) { phases[w].draws[0] = split(phases[w].key, step); });
    moisture(exec, p);
  }
}

}  // namespace sim
