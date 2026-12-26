#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>

#include "simulation/physics.h"
#include "simulation/random.h"

namespace sim::movement {

inline constexpr int kDropReach = 8;
inline constexpr uint8_t kBlocked = 255;

SIM_HD inline int minimum(int a, int b) { return a < b ? a : b; }
SIM_HD inline int maximum(int a, int b) { return a > b ? a : b; }

// Each plane propagates the lightest barrier across paths of increasing length.
// A partner qualifies only at the first distance with a path lighter than the source.
SIM_HD inline uint8_t downhill_step(int weight, int& barrier, unsigned x, unsigned z, unsigned phase, int xp, int xm,
                                    int zp, int zm) {
  const int best = minimum(minimum(xp, xm), minimum(zp, zm));
  const bool first = barrier >= weight && best < weight;
  barrier = minimum(barrier, best);
  if (!first) return 0;
  const int partner_x = ((x ^ phase) & 1u) ? xm : xp;
  const int partner_z = ((z ^ (phase >> 2u)) & 1u) ? zm : zp;
  return (partner_x < weight ? 1u : 0u) | (partner_z < weight ? 2u : 0u);
}

template <class Exec>
void downhill_planes(const Exec& exec, Pass p, uint8_t* masks) {
  const auto g = p.grid;
  const int pitch = g.nz + 2;
  const auto plane = static_cast<size_t>(g.nx + 2) * pitch;
  exec.each("downhill", g.worlds, g.ny, [=] SIM_DEVICE(int w, int y) {
    if (!p.active(w)) return;
    const auto* material = p.cells.material + static_cast<size_t>(w) * g.n;
    const auto offset = (static_cast<size_t>(w) * g.ny + y) * plane;
    auto* previous = p.scratch.get<uint8_t>(1) + offset;
    auto* next = p.scratch.get<uint8_t>(2) + offset;
    auto* barrier = p.scratch.get<uint8_t>(3) + offset;
    const unsigned phase = p.phase(w);
    bool has_liquid = false;
    for (int z = 0; z < pitch; ++z) {
      previous[z] = next[z] = kBlocked;
      previous[plane - pitch + z] = next[plane - pitch + z] = kBlocked;
    }
    for (int x = 0; x < g.nx; ++x) {
      int j = (x + 1) * pitch;
      previous[j] = next[j] = kBlocked;
      previous[j + pitch - 1] = next[j + pitch - 1] = kBlocked;
      const int row = g.index(x, y, 0);
      for (int z = 0; z < g.nz; ++z) {
        ++j;
        const int i = row + z;
        const auto id = p.chem.id(material[i]);
        const auto weight = p.coefficients.downhill_rank[id];
        has_liquid |= p.chem.state[id] == kLiquid;
        barrier[j] = y == 0 ? kBlocked : p.coefficients.downhill_rank[p.chem.id(material[i - g.nz])];
        previous[j] = maximum(weight, barrier[j]);
        masks[w * g.n + i] = 0;
      }
    }
    if (!has_liquid) return;
    for (int step = 0; step < kDropReach; ++step) {
      bool changed = false;
      for (int x = 0; x < g.nx; ++x) {
        const int row = g.index(x, y, 0);
        int j = (x + 1) * pitch;
        for (int z = 0; z < g.nz; ++z) {
          ++j;
          const auto weight = p.coefficients.downhill_rank[p.chem.id(material[row + z])];
          int level = barrier[j];
          const auto mask = downhill_step(weight, level, x, z, phase, previous[j + pitch], previous[j - pitch],
                                          previous[j + 1], previous[j - 1]);
          if (mask) masks[w * g.n + row + z] = mask;
          barrier[j] = level;
          next[j] = maximum(weight, level);
          changed |= next[j] != previous[j];
        }
      }
      if (!changed) break;
      auto* tmp = previous;
      previous = next;
      next = tmp;
    }
  });
}

struct Corner {
  int index;
  int source;
  float density;
  int8_t state;
  uint8_t material;
  uint8_t downhill;
  bool spreads;

  SIM_HD bool free() const { return index == source && state != kSolid; }

  SIM_HD bool passable() const { return source >= 0 && state != kSolid; }

  SIM_HD void take(Corner& other) {
    source = other.index;
    other.source = index;
  }

  SIM_HD bool leaves(const Corner& other, unsigned direction, bool gases) const {
    if (!spreads) return false;
    if (gases) return state == kGas && other.state == kGas && material != other.material;
    return state == kLiquid && other.density < density && (downhill & direction);
  }
};

SIM_HD inline void vertical(Corner* corners, bool gases, bool powders_only) {
#ifdef __CUDACC__
#pragma unroll
#endif
  for (unsigned i = 0; i < 8; ++i) {
    if (!(i & 2u)) continue;
    auto& upper = corners[i];
    auto& lower = corners[i ^ 2u];
    if (!upper.free() || !lower.free() || !(lower.density < upper.density)) continue;
    if ((upper.state == kGas && lower.state == kGas) != gases) continue;
    if (upper.state == kPowder && lower.state == kPowder) continue;
    if (powders_only && upper.state != kPowder && lower.state != kPowder) continue;
    upper.take(lower);
  }
}

SIM_HD inline bool slide_path(const Corner* corners, unsigned i, unsigned step) {
  constexpr unsigned kX = 4, kY = 2, kZ = 1;
  if (step != (kX | kZ)) return corners[i ^ kY].passable() || corners[i ^ step].passable();
  const bool across = corners[i ^ kX].passable();
  const bool below = corners[i ^ kY].passable();
  const bool front = corners[i ^ kZ].passable();
  return ((across || front) && corners[i ^ kX ^ kZ].passable()) ||
         ((across || below) && corners[i ^ kX ^ kY].passable()) ||
         ((front || below) && corners[i ^ kZ ^ kY].passable());
}

SIM_HD inline void diagonal(Corner* corners, State slider, bool ok_x, bool ok_z) {
#ifdef __CUDACC__
#pragma unroll
#endif
  for (unsigned i = 0; i < 8; ++i) {
    if (!(i & 2u)) continue;
    auto& upper = corners[i];
    const auto& lower = corners[i ^ 2u];
    if (upper.state != slider || (lower.state != kSolid && lower.density < upper.density)) continue;
#ifdef __CUDACC__
#pragma unroll
#endif
    for (int attempt = 0; attempt < 3; ++attempt) {
      const unsigned step = attempt == 0 ? 4 : (attempt == 1 ? 1 : 5);
      if (((step & 4u) && !ok_x) || ((step & 1u) && !ok_z)) continue;
      auto& target = corners[i ^ 2u ^ step];
      if (upper.free() && target.free() && (target.state == kGas || target.state == kLiquid) &&
          target.density < upper.density && slide_path(corners, i, step)) {
        upper.take(target);
        // A later source can stand on the occupied target, even though neither may move again.
        target.density = upper.density;
        target.state = slider;
      }
    }
  }
}

SIM_HD inline void sideways(Corner* corners, bool gases, bool ok_x, bool ok_z) {
#ifdef __CUDACC__
#pragma unroll
#endif
  for (int axis = 0; axis < 2; ++axis) {
    if (axis == 0 ? !ok_x : !ok_z) continue;
    const unsigned step = axis == 0 ? 4 : 1;
#ifdef __CUDACC__
#pragma unroll
#endif
    for (unsigned i = 0; i < 8; ++i) {
      if (i & step) continue;
      auto& a = corners[i];
      auto& b = corners[i ^ step];
      if (a.free() && b.free() && (a.leaves(b, axis + 1, gases) || b.leaves(a, axis + 1, gases))) a.take(b);
    }
  }
}

SIM_HD inline void exchange(Cells cells, int a, int b) {
  const auto tmp = cells.load(a);
  cells.store(a, cells.load(b));
  cells.store(b, tmp);
}

struct Block {
  Grid grid;
  int local;
  int x, y, z;
  bool ok_x, ok_y, ok_z;

  SIM_HD Block(Grid g, int block, unsigned phase) : grid(g), local(block) {
    const int xy = block / (g.nz / 2);
    x = 2 * (xy / (g.ny / 2)) + (phase & 1u);
    y = 2 * (xy % (g.ny / 2)) + ((phase >> 1u) & 1u);
    z = 2 * (block % (g.nz / 2)) + ((phase >> 2u) & 1u);
    ok_x = x + 1 < g.nx;
    ok_y = y + 1 < g.ny;
    ok_z = z + 1 < g.nz;
  }

  SIM_HD int index(unsigned i, bool* wall = nullptr) const {
    const int cx = (i & 4u) ? (ok_x ? x + 1 : 0) : x;
    const int cy = (i & 2u) ? (ok_y ? y + 1 : 0) : y;
    const int cz = (i & 1u) ? (ok_z ? z + 1 : 0) : z;
    if (wall) *wall = cx == 0 || cy == 0 || cz == 0 || cx + 1 == grid.nx || cy + 1 == grid.ny || cz + 1 == grid.nz;
    return grid.index(cx, cy, cz);
  }

  template <bool PowdersOnly, class Spread>
  SIM_HD void resolve(Corner* corners, bool flip, const uint8_t* masks, Spread spread) const {
    if (flip) {
#ifdef __CUDACC__
#pragma unroll
#endif
      for (unsigned i = 0; i < 4; ++i) {
        const Corner tmp = corners[i];
        corners[i] = corners[i ^ 5u];
        corners[i ^ 5u] = tmp;
      }
    }
    if (ok_y) vertical(corners, false, PowdersOnly);
    if constexpr (!PowdersOnly) {
      if (ok_y) diagonal(corners, kLiquid, ok_x, ok_z);
#ifdef __CUDACC__
#pragma unroll
#endif
      for (unsigned i = 0; i < 8; ++i) {
        auto& a = corners[i];
        if (!a.free() || (a.state != kLiquid && a.state != kGas)) continue;
        if (a.state == kLiquid) {
          a.downhill = masks[a.index];
          if (!a.downhill) continue;
        } else {
          const auto& across = corners[i ^ 4u];
          const auto& front = corners[i ^ 1u];
          const bool can_x = ok_x && across.state == kGas && across.material != a.material;
          const bool can_z = ok_z && front.state == kGas && front.material != a.material;
          if (!can_x && !can_z) continue;
        }
        a.spreads = spread(a, i * (grid.n / 8) + local);
      }
      sideways(corners, false, ok_x, ok_z);
      if (ok_y) vertical(corners, true, false);
    }
    if (ok_y) diagonal(corners, kPowder, ok_x, ok_z);
    if constexpr (!PowdersOnly) sideways(corners, true, ok_x, ok_z);
  }
};

// A thread owns all eight corners. Every exchange is disjoint, so only one end writes the pair.
template <bool PowdersOnly>
SIM_HD inline void move_block(Pass p, int w, int block, const uint8_t* masks, const uint8_t* reserved, bool shell) {
  const auto g = p.grid;
  const auto c = p.cells.world(g, w);
  const Block region(g, block, p.phase(w));
  Corner corners[8];
  int first = -1;
  float first_density = 0;
  bool different = false;
  bool powder = false;
#ifdef __CUDACC__
#pragma unroll
#endif
  for (unsigned i = 0; i < 8; ++i) {
    bool wall = false;
    const int cell = region.index(i, PowdersOnly && shell ? &wall : nullptr);
    const auto material = c.material[cell];
    const int m = p.chem.id(material);
    const int8_t state = p.chem.state[m];
    const bool blocked = wall || (reserved && reserved[w * g.n + cell]);
    const float density = p.chem.effective_density(material, c.temp[cell]);
    corners[i] = {cell, blocked ? -1 : cell, density, state, material, 0, false};
    if (state != kSolid && !blocked) {
      powder |= state == kPowder;
      if (first < 0) {
        first = material;
        first_density = density;
      }
      different |= first != material || first_density != density;
    }
  }
  if (!different || (PowdersOnly && !powder)) return;
  // A uniform block has no contenders. Defer the mirror draw until there is a choice.
  const auto mirror = threefry(p.draw(w, 0), block);
  const bool flip = (p.chem.x64_draws ? mirror.a : mirror.a ^ mirror.b) < 0x80000000U;
  region.resolve<PowdersOnly>(
      corners, flip, masks ? masks + static_cast<size_t>(w) * g.n : nullptr,
      [&](const Corner& a, int draw) { return p.trial(w, 1, draw, p.chem.spread_chance[p.chem.id(a.material)]); });
#ifdef __CUDACC__
#pragma unroll
#endif
  for (unsigned i = 0; i < 8; ++i) {
    const auto& a = corners[i];
    if (a.index < a.source) exchange(c, a.index, a.source);
  }
}

}  // namespace sim::movement

namespace sim {

template <class Exec>
void move(const Exec& exec, Pass p, bool powders_only = false, const uint8_t* reserved = nullptr, bool shell = true,
          const uint8_t* active = nullptr) {
  const auto g = p.grid;
  if (powders_only) {
    exec.each("powder", g.worlds, g.n / 8, [=] SIM_DEVICE(int w, int block) {
      if (p.active(w)) movement::move_block<true>(p, w, block, nullptr, reserved, shell);
    });
    return;
  }
  auto* masks = p.scratch.get<uint8_t>(0);
  if constexpr (requires { exec.downhill(p, masks); }) {
    exec.downhill(p, masks);
  } else {
    movement::downhill_planes(exec, p, masks);
  }
  exec.each("move", g.worlds, g.n / 8, [=] SIM_DEVICE(int w, int block) {
    if (!p.active(w) || (active && !active[w * (g.n / 8) + block])) return;
    movement::move_block<false>(p, w, block, masks, reserved, false);
  });
}

}  // namespace sim

namespace sim::movement {

inline constexpr int kSupportReach = 3;

SIM_HD inline uint32_t flood(uint32_t seed, uint32_t solid) {
  // Double the reach at each step. The mask proves that the intervening run is solid.
#ifdef __CUDACC__
#pragma unroll
#endif
  for (unsigned shift = 1; shift < 32; shift *= 2) {
    seed |= (seed << shift) & solid;
    solid &= solid << shift;
  }
  return seed;
}

// Store up to 32 rows per word. Two bit planes select a row's maximum support distance.
struct Column {
  uint32_t solid, powder, low, high;

  SIM_HD uint32_t seed(bool wall, uint32_t carry = 1u) const {
    return flood(powder | (solid & (wall ? ~0u : carry)), solid);
  }

  SIM_HD uint32_t advance(uint32_t reached, uint32_t offer) const { return flood(reached | (solid & offer), solid); }

  SIM_HD uint32_t span(unsigned distance) const {
    return ((distance & 1u) ? low : ~low) & ((distance & 2u) ? high : ~high);
  }
};

SIM_HD inline Column pack(const Cells& cells, const Chemistry& chem, int base, int stride, int height) {
  Column col{};
  for (int row = 0; row < height; ++row) {
    const int m = chem.id(cells.material[base + row * stride]);
    const uint32_t bit = 1u << static_cast<unsigned>(row);
    if (chem.state[m] == kSolid) {
      col.solid |= bit;
      const int span = chem.span[m];
      if (span == 1 || span >= 3) col.low |= bit;
      if (span >= 2) col.high |= bit;
    }
    if (chem.state[m] == kPowder) col.powder |= bit;
  }
  return col;
}

SIM_HD inline bool can_drop(Cells c, const Chemistry& chem, int i, int below) {
  const auto state = chem.state[chem.id(c.material[below])];
  return (state == kGas || state == kLiquid) &&
         chem.effective_density(c.material[below], c.temp[below]) < chem.effective_density(c.material[i], c.temp[i]);
}

// Walk bottom to top. Each swap carries the displaced fluid up through the falling run.
// A break just below a falling solid must take effect before the density comparison.
SIM_HD inline int apply(Cells c, const Chemistry& chem, int base, int pitch, int start, int height,
                        uint32_t unsupported, int last_drop) {
  while (unsupported) {
#ifdef __CUDA_ARCH__
    const int row = __ffs(static_cast<int>(unsupported)) - 1;
#else
    const int row = std::countr_zero(unsupported);
#endif
    unsupported &= unsupported - 1;
    const int y = start + row;
    if (y == 0 || y == height - 1) continue;
    const int i = base + y * pitch;
    const int m = chem.id(c.material[i]);
    if (chem.span[m] >= 1000) continue;
    if (chem.unsupported[m] == kBreak && chem.break_into[m] >= 0) {
      c.reset(i, static_cast<uint8_t>(chem.break_into[m]));
    } else if (chem.unsupported[m] == kFall && y >= 2 && (last_drop == y - 1 || can_drop(c, chem, i, i - pitch))) {
      exchange(c, i, i - pitch);
      last_drop = y;
    }
  }
  return last_drop;
}

template <class Exec>
void support_columns(const Exec& exec, Pass p) {
  const auto g = p.grid;
  const int area = g.nx * g.nz;
  const int words = (g.ny + 31) / 32;
  auto* columns = p.scratch.get<Column>(0);
  auto* current = p.scratch.get<uint32_t>(1);
  auto* next = p.scratch.get<uint32_t>(2);
  auto* held = p.scratch.get<uint32_t>(3);
  exec.each("support seeds", g.worlds, area, [=] SIM_DEVICE(int w, int j) {
    if (!p.active(w)) return;
    const auto c = p.cells.world(g, w);
    const int x = j / g.nz;
    const int z = j % g.nz;
    const bool wall = x == 0 || x + 1 == g.nx || z == 0 || z + 1 == g.nz;
    uint32_t carry = 1;
    for (int k = 0; k < words; ++k) {
      const int index = (w * words + k) * area + j;
      const int height = g.ny - k * 32;
      const auto col = pack(c, p.chem, g.index(x, k * 32, z), g.nz, height < 32 ? height : 32);
      const auto reached = col.seed(wall, carry);
      columns[index] = col;
      current[index] = reached & col.solid;
      held[index] = reached & col.span(0);
      carry = reached >> 31u;
    }
  });
  for (int distance = 1; distance <= kSupportReach; ++distance) {
    exec.each("support spans", g.worlds, area, [=] SIM_DEVICE(int w, int j) {
      if (!p.active(w)) return;
      const int x = j / g.nz;
      const int z = j % g.nz;
      const auto c = p.cells.world(g, w);
      uint32_t carry = 0;
      int last_drop = -1;
      for (int k = 0; k < words; ++k) {
        const int index = (w * words + k) * area + j;
        const auto col = columns[index];
        const auto reached = current[index];
        uint32_t offer = carry | (reached >> 1u);
        if (k + 1 < words) offer |= current[index + area] << 31u;
        if (x > 0) offer |= current[index - g.nz];
        if (x + 1 < g.nx) offer |= current[index + g.nz];
        if (z > 0) offer |= current[index - 1];
        if (z + 1 < g.nz) offer |= current[index + 1];
        const auto advanced = col.advance(reached, offer);
        carry = advanced >> 31u;
        const auto supported = held[index] | (advanced & col.span(distance));
        if (distance < kSupportReach) {
          held[index] = supported;
          next[index] = advanced;
        } else {
          last_drop = apply(c, p.chem, g.index(x, 0, z), g.nz, k * 32, g.ny, col.solid & ~supported, last_drop);
        }
      }
    });
    auto* tmp = current;
    current = next;
    next = tmp;
  }
}

}  // namespace sim::movement

namespace sim {

template <class Exec>
void support(const Exec& exec, Pass p) {
  if constexpr (requires { exec.support(p); }) {
    if (p.grid.ny <= 32) {
      exec.support(p);
      return;
    }
  }
  movement::support_columns(exec, p);
}

}  // namespace sim
