#pragma once

#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>

#include "agents/environment.h"

namespace sim::test {

// The last pair lies below the gas density model's temperature floor.
inline constexpr float kAirBefore[] = {12, 12, -240};
inline constexpr float kAirAfter[] = {100, 12, -208};

// Push wood along +X and then +Z. The middle site holds air before and after both pushes.
inline void prepare_pushes(const Environment& env, Frame frame, std::span<float> motion, std::span<uint8_t> codes) {
  const auto g = env.grid;
  const int middle = g.index(3, 2, 2);
  constexpr int32_t kPositions[] = {1, 2, 2, 3, 2, 1, 5, 1, 4};
  for (int w = 0; w < g.worlds; ++w) {
    const size_t first = static_cast<size_t>(w) * env.agents;
    frame.keys[w] = {0, 0};
    std::copy_n(kPositions, 9, frame.bodies.pos + 3 * first);
    codes[first] = codes[first + 1] = static_cast<uint8_t>(Interaction::Push);
    motion[(first + 1) * kMotionWidth + kYaw] = 1;
    const auto c = frame.cells.world(g, w);
    c.material[g.index(1, 1, 2)] = c.material[g.index(3, 1, 1)] = material_id("rock");
    c.material[g.index(2, 2, 2)] = material_id("wood");
    c.temp[middle] = to_bf16(kAirBefore[w]);
    c.temp[middle + 1] = to_bf16(kAirAfter[w]);
    c.pressure_pa[middle] = 40;
    c.pressure_pa[middle - g.nz] = 41;
    c.pressure_pa[middle + g.nz] = 42;
    c.velocity_m_s[g.n + middle] = 3;
    c.velocity_m_s[2 * g.n + middle] = 4;
  }
}

inline void check_pushes(const Environment& env, ReadCells cells) {
  const auto g = env.grid;
  const int middle = g.index(3, 2, 2);
  for (int w = 0; w < g.worlds; ++w) {
    const auto c = cells.world(g, w);
    if (c.material[middle] != material_id("air") || c.material[middle + 1] != material_id("wood") ||
        c.temp[middle] != to_bf16(kAirAfter[w])) {
      throw std::runtime_error("expected two consecutive pushes");
    }
    if (c.velocity_m_s[g.n + middle] != 3 || c.velocity_m_s[2 * g.n + middle] != 0 ||
        c.pressure_pa[middle + g.nz] != 42) {
      throw std::runtime_error("wrong face reset or pressure above the pushes");
    }
    if (w == 0) {
      const auto load = [&](int i) {
        return env.chem.effective_density(c.material[i], c.temp[i]) * 9.81f * *env.chem.cell_size_m;
      };
      const float above = load(middle + g.nz) + load(middle + 2 * g.nz);
      const float here = above + 0.5f * load(middle);
      const float below = above + load(middle) + 0.5f * load(middle - g.nz);
      if (!(std::abs(c.pressure_pa[middle] - here) <= 1e-5f &&
            std::abs(c.pressure_pa[middle - g.nz] - below) <= 1e-5f)) {
        throw std::runtime_error("two pushes left stale pressure in the air column");
      }
    } else if (c.pressure_pa[middle] != 40 || c.pressure_pa[middle - g.nz] != 41) {
      throw std::runtime_error("equal gas density lost dynamic pressure");
    }
  }
}

}  // namespace sim::test
