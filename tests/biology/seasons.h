#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "worlds/worlds.h"

namespace replay {

template <class Run>
void check_dormancy(Run run) {
  // At x = 4 the darkest time is 128. Sample both sides of the 0.5 growth threshold and the opposite season.
  constexpr int kTicks[] = {128, 191, 192, 193, 384};
  constexpr float kLight[] = {0.25f, 0.5f - 1.f / 256.f, 0.5f, 0.5f + 1.f / 256.f, 1.f};
  const auto g = sim::make_grid(16, 8, 8, std::size(kTicks));
  sim::Worlds initial(g);
  std::copy_n(kTicks, g.worlds, initial.ticks().begin());
  const auto seed = sim::material_id("seed"), plant = sim::material_id("plant"), fruit = sim::material_id("fruit");
  const auto rot = sim::material_id("rot"), air = sim::material_id("air");
  const int stem = g.index(4, 2, 1), grain = g.index(4, 2, 2), ripe = g.index(4, 2, 3);
  const int shade = g.index(4, 2, 4), opposite = g.index(12, 2, 1);
  const auto chem = sim::default_catalog();
  for (int w = 0; w < g.worlds; ++w) {
    const auto c = initial.cells().world(g, w);
    c.material[stem] = c.material[shade] = c.material[opposite] = plant;
    c.material[grain] = seed;
    c.material[ripe] = fruit;
    c.material[g.index(4, 3, 4)] = sim::material_id("rock");
    for (const int i : {stem, grain, ripe}) c.age[i] = chem.max_age[c.material[i]] - 1;
  }
  for (const bool separate : {false, true}) {
    auto current = initial;
    sim::Schedule plan{.count = 1, .ops = {sim::Operation::Life}, .season_ticks = 512};
    if (separate) {
      plan.count = 2;
      plan.ops[0] = sim::Operation::Light;
      plan.ops[1] = sim::Operation::Age;
    }
    run(current, plan);
    for (int w = 0; w < g.worlds; ++w) {
      const auto c = current.cells().world(g, w);
      const bool winter = kLight[w] < 0.5f;
      if (sim::from_bf16(c.light[stem]) != kLight[w] || c.light[shade] != 0 || c.age[shade] != !winter ||
          c.age[opposite] != (kTicks[w] != 384)) {
        throw std::runtime_error("daylight, ordinary shade or regional timing changed");
      }
      if (c.material[stem] != (winter ? plant : rot) || c.material[grain] != (winter ? seed : air) ||
          c.material[ripe] != seed || c.age[ripe] != 0) {
        throw std::runtime_error("winter changed the wrong biological clocks");
      }
    }
  }
}

template <class Run>
void check_spring(Run run) {
  const auto g = sim::make_grid(8, 6, 6);
  sim::Worlds worlds(g);
  const int i = g.index(2, 2, 3);
  const auto plant = sim::material_id("plant");
  auto c = worlds.cells();
  c.material[i] = plant;
  c.age[i] = sim::default_catalog().max_age[plant] - 1;
  // The first tick is winter. The second tick, at exactly half light, resumes the same plant's age.
  worlds.ticks()[0] = 359;
  const sim::Schedule plan{.count = 1, .ops = {sim::Operation::Life}, .season_ticks = 960};
  auto batch = worlds;
  run(worlds, plan);
  if (worlds.cells().material[i] != plant) throw std::runtime_error("plant decayed over winter");
  run(worlds, plan);
  auto both = plan;
  both.ticks = 2;
  run(batch, both);
  for (auto* result : {&worlds, &batch}) {
    const auto after = result->cells();
    if (after.material[i] != sim::material_id("rot") || after.age[i] || sim::from_bf16(after.light[i]) != 0.5f) {
      throw std::runtime_error("growth clock did not resume across a tick or call boundary");
    }
  }
}

template <class Run>
void check_growing_regions(Run run) {
  const auto g = sim::make_grid(16, 6, 34);
  sim::Worlds worlds(g, 7);
  worlds.ticks()[0] = 32;
  const auto seed = sim::material_id("seed"), plant = sim::material_id("plant");
  const auto c = worlds.cells();
  // Both banks have moist soil and the same daylight requirement. Their local winters differ by half a year.
  for (int x : {4, 12}) {
    for (int z = 1; z < g.nz - 1; ++z) {
      c.material[g.index(x, 2, z)] = seed;
      const auto soil = g.index(x, 1, z);
      c.material[soil] = sim::material_id("soil");
      c.moisture[soil] = 150;
    }
  }
  const sim::Schedule plan{.ticks = 16, .count = 1, .ops = {sim::Operation::Life}, .season_ticks = 128};
  const auto stems = [&](int x) {
    const auto* row = worlds.cells().material + g.index(x, 2, 1);
    return std::count(row, row + g.nz - 2, plant);
  };
  run(worlds, plan);
  if (stems(4) || !stems(12)) throw std::runtime_error("the warm and cold banks did not differ");
  run(worlds, plan);
  if (!stems(4)) throw std::runtime_error("dormant seeds did not germinate in spring");
}

template <class Run>
void check_season_clock(Run run) {
  const auto grid = sim::make_grid(8, 6, 6, 2);
  sim::Worlds worlds(grid);
  constexpr int kMax = std::numeric_limits<int32_t>::max();
  worlds.ticks()[0] = kMax - 1;
  worlds.ticks()[1] = -1;
  sim::Schedule plan{.ticks = 2, .count = 1, .ops = {sim::Operation::Light}, .season_ticks = kMax};
  run(worlds, plan);
  for (int w = 0; w < grid.worlds; ++w) {
    const auto cells = worlds.cells().world(grid, w);
    if (sim::from_bf16(cells.light[grid.index(1, 2, 1)]) != 0.5f) {
      throw std::runtime_error("season clock failed to wrap");
    }
  }
  worlds.ticks()[0] = kMax / 2 + 1;
  plan.ticks = 1;
  plan.direct = true;
  run(worlds, plan);
  if (sim::from_bf16(worlds.cells().light[grid.index(4, 2, 1)]) != 0.25f) {
    throw std::runtime_error("long season lost phase precision");
  }
}
}  // namespace replay
