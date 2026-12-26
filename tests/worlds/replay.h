#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "worlds/worlds.h"

namespace replay {

// Closed transport must preserve each whole parcel in its own world, including temperature and charge.
inline auto parcels(sim::Worlds& worlds, int world) {
  const auto g = worlds.grid();
  const auto cells = worlds.cells().world(g, world);
  std::vector<std::array<int, 6>> values(g.n);
  for (int i = 0; i < g.n; ++i) {
    const auto p = cells.load(i);
    values[i] = {p.material, p.temp, p.charge, p.burn, p.age, p.moisture};
  }
  std::sort(values.begin(), values.end());
  return values;
}

template <class Run>
void check_transport(Run run) {
  const auto g = sim::make_grid(10, 8, 6, 3);
  const uint8_t materials[] = {sim::material_id("air"), sim::material_id("water"), sim::material_id("sand"),
                               sim::material_id("smoke"), sim::material_id("oil")};
  sim::Worlds before(g, 917);
  for (int w = 0; w < g.worlds; ++w) {
    const auto cells = before.cells().world(g, w);
    for (int i = 0; i < g.n; ++i) {
      if (!g.interior(i)) continue;
      const int id = w * g.n + i;
      cells.store(i, {materials[(id + g.y(i) + w) % 5], sim::to_bf16(10.f + id % 31), static_cast<int8_t>(id % 21 - 10),
                      static_cast<uint8_t>(id % 3), static_cast<uint8_t>(id), static_cast<uint8_t>(id / 256)});
    }
  }
  for (auto op : {sim::Operation::Move, sim::Operation::Flow}) {
    auto after = before;
    if (op == sim::Operation::Flow) after.enable_flow();
    sim::Schedule plan;
    plan.count = 1;
    plan.ops[0] = op;
    plan.ticks = 17;
    run(after, plan);
    for (int w = 0; w < g.worlds; ++w) {
      if (parcels(before, w) != parcels(after, w)) throw std::runtime_error("closed transport changed a parcel");
    }
    const auto count = static_cast<size_t>(g.n) * g.worlds;
    if (std::equal(before.cells().material, before.cells().material + count, after.cells().material)) {
      throw std::runtime_error("transport fixture did not move");
    }
  }
}

// The upstream JAX 0.12.1 CPU fixture at 46a40e4 uses these edits and two independent PRNG keys.
inline sim::Worlds fixture() {
  const auto grid = sim::make_grid(10, 8, 6, 2);
  sim::Worlds worlds(grid, 42);
  const auto chem = sim::default_catalog();
  for (int w = 0; w < 2; ++w) {
    const auto cells = worlds.cells().world(grid, w);
    const auto place = [&](int x, int y, int z, std::string_view name) {
      const int i = grid.index(x, y, z);
      const auto material = sim::material_id(name);
      cells.material[i] = material;
      cells.temp[i] = sim::to_bf16(chem.start_temp[material]);
      return i;
    };
    cells.dig_progress[place(3, 6, 2, "sand")] = 42;
    cells.moisture[place(4, 2, 1, "water")] = 128;
    cells.charge[place(4, 1, 1, "metal")] = 12;
    place(4, 3, 1, "wood");
    cells.burn[place(5, 3, 1, "fire")] = 3;
    place(2, 5, 4, "plant");
    place(4, 1, 3, "seed");
    place(7, 5, 2, "glass");
    place(5, 1, 4, "oil");
  }
  return worlds;
}

// FNV-1a in pytree leaf order. Include coarse signals and optional state.
inline uint64_t digest(sim::Worlds& worlds, int w) {
  const auto g = worlds.grid();
  const auto cells = worlds.cells().world(g, w);
  uint64_t hash = 14695981039346656037ULL;
  const auto add = [&](auto* data, size_t count) {
    for (const auto b : std::as_bytes(std::span(data, count))) {
      hash = (hash ^ static_cast<uint8_t>(b)) * 1099511628211ULL;
    }
  };
  add(cells.material, g.n);
  add(cells.temp, g.n);
  add(cells.charge, g.n);
  add(cells.burn, g.n);
  add(cells.age, g.n);
  add(cells.light, g.n);
  add(cells.odor, g.n / 8);
  add(cells.sound, g.n / 8);
  add(cells.dig_progress, g.n);
  add(cells.moisture, g.n);
  if (cells.pressure_pa) {
    add(cells.pressure_pa, g.n);
    add(cells.velocity_m_s, 3ULL * g.n);
    add(cells.displacement, 3ULL * g.n);
    add(cells.exchange_m_s, g.n - g.nx * g.nz);
    add(cells.exchange_displacement, g.n - g.nx * g.nz);
  }
  return hash;
}

inline constexpr uint64_t kStart = 0x3c3b6571db90bcdaULL;
inline constexpr std::array<uint64_t, 2> kAfterEight{0x4d529264b7cac4aaULL, 0x844609ee43cc234eULL};

}  // namespace replay
