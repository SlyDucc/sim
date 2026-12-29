#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../biology/seasons.h"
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
void check_gas_density(Run run) {
  const auto g = sim::make_grid(4, 4, 4);
  sim::Worlds worlds(g);
  worlds.ticks()[0] = 2;  // Put y = 1 and y = 2 in the same movement block.
  const int lower = g.index(1, 1, 1), upper = g.index(1, 2, 1);
  const auto vapor = sim::material_id("vapor");
  const auto cells = worlds.cells();
  cells.material[lower] = vapor;
  cells.temp[lower] = sim::to_bf16(-91.5f);
  cells.temp[upper] = sim::to_bf16(38.25f);
  run(worlds, sim::Schedule{.direct = true, .count = 1, .ops = {sim::Operation::Move}});
  // With the catalog's float values, division gives 1.1296724 below and 1.1296725 above. A reciprocal can tie them.
  if (worlds.cells().material[lower] != sim::material_id("air") || worlds.cells().material[upper] != vapor) {
    throw std::runtime_error("denser air did not displace vapor");
  }
}

template <class Run>
void check_clay_temperature(Run run) {
  const auto g = sim::make_grid(4, 4, 4);
  sim::Worlds worlds(g, 6406);
  const int i = g.index(1, 1, 1), j = g.index(2, 1, 1);
  const auto cells = worlds.cells();
  cells.material[i] = sim::material_id("clay");
  cells.material[j] = sim::material_id("plant");
  cells.temp[j] = sim::to_bf16(127.f);
  run(worlds, sim::Schedule{.direct = true, .count = 1, .ops = {sim::Operation::Heat}});
  // The heat transfer limit gives 20 + (127 - 20) * 100000 / 1260000 = 28.492063...
  // The low 16 bits are 61375. Adding this seed's draw of 4161 carries into the stored temperature.
  if (worlds.cells().temp[i] != sim::to_bf16(28.5f)) throw std::runtime_error("clay temperature rounded incorrectly");
}

template <class Run>
void check_clay_moisture(Run run) {
  const auto g = sim::make_grid(4, 4, 4);
  sim::Worlds worlds(g, 4225);
  const int i = g.index(1, 1, 1), j = g.index(2, 1, 1);
  const auto cells = worlds.cells();
  cells.material[i] = cells.material[j] = sim::material_id("clay");
  cells.moisture[i] = 158;
  cells.moisture[j] = 172;
  run(worlds, sim::Schedule{.direct = true, .count = 1, .ops = {sim::Operation::Moisture}});
  // Diffusion and evaporation give 158 + 0.05 * (172 - 158) / 0.85 - 0.0005 * 255 = 158.696029...
  // The draw is 0.69601643. An approximate reciprocal lowers the fraction to 0.6960144.
  if (worlds.cells().moisture[i] != 159) throw std::runtime_error("clay moisture rounded down instead of up");
}

template <class Run>
void check_fruit_decay(Run run) {
  const auto fruit = sim::material_id("fruit"), seed = sim::material_id("seed"), plant = sim::material_id("plant");
  const auto chem = sim::default_catalog();
  for (int slot = 0; slot < chem.emits; ++slot) {
    const int rule = fruit * chem.emits + slot;
    if (chem.emit_product[rule] != -1 || chem.emit_chance[rule] != 0) {
      throw std::runtime_error("fruit still has an emission rule");
    }
  }
  const auto g = sim::make_grid(6, 6, 6, 2);
  sim::Worlds worlds(g, 0);
  const int ripe = g.index(3, 2, 3), young = g.index(1, 1, 3), below = g.index(3, 1, 3), old = g.index(1, 1, 1);
  for (int w = 0; w < g.worlds; ++w) {
    const auto c = worlds.cells().world(g, w);
    c.material[ripe] = c.material[young] = fruit;
    c.age[ripe] = 79;
    c.age[young] = 78;
    c.material[below] = sim::material_id("soil");
    c.material[old] = plant;
    c.age[old] = chem.max_age[plant] - 1;
  }
  // Use the same successful germination draw in both worlds to isolate the water requirement.
  worlds.keys()[1] = worlds.keys()[0];
  worlds.cells().moisture[below] = 150;
  run(worlds, sim::Schedule{.count = 1, .ops = {sim::Operation::Life}});
  for (int w = 0; w < g.worlds; ++w) {
    const auto c = worlds.cells().world(g, w);
    if (c.material[young] != fruit || c.age[young] != 79) throw std::runtime_error("fruit decayed too soon");
    if (c.material[old] != sim::material_id("rot")) throw std::runtime_error("plant did not decay to rot");
    if (c.material[ripe] != (w == 0 ? plant : seed) || c.age[ripe] != 0) {
      throw std::runtime_error("wrong fruit decay or germination in world " + std::to_string(w));
    }
    const int expected_seeds = w == 0 ? 0 : 1;
    if (std::count(c.material, c.material + g.n, seed) != expected_seeds) throw std::runtime_error("wrong seed count");
  }
  if (worlds.cells().moisture[below] != 132) throw std::runtime_error("germination missed its water cost");
}

template <class Run>
void check_charge_ties(Run run, std::string_view expected) {
  const auto g = sim::make_grid(4, 4, 4);
  const int i = g.index(1, 1, 1), j = g.index(2, 1, 1);
  for (int sign : {-1, 1}) {
    sim::Worlds worlds(g);
    const auto cells = worlds.cells();
    cells.material[i] = sim::material_id("metal");
    cells.material[j] = sim::material_id("water");
    cells.charge[i] = sign;
    cells.charge[j] = -9 * sign;
    run(worlds, sim::Schedule{.direct = true, .count = 1, .ops = {sim::Operation::Charge}});
    if (cells.material[i] != sim::material_id(expected) || cells.charge[i] != 0 || cells.charge[j] != -8 * sign) {
      throw std::runtime_error("metal charge " + std::to_string(sign) + " expected " + std::string(expected) +
                               ", got material " + std::to_string(cells.material[i]) + " and charges " +
                               std::to_string(cells.charge[i]) + ", " + std::to_string(cells.charge[j]));
    }
  }
}

template <class Run>
void check_diagonal_slides(Run run) {
  const uint8_t sliders[] = {sim::material_id("water"), sim::material_id("oil"), sim::material_id("sand")};
  const auto air = sim::material_id("air");
  const auto g = sim::make_grid(6, 6, 6, 8 * std::size(sliders) * 3 * 2);
  sim::Worlds worlds(g);
  std::fill_n(worlds.cells().material, g.n * g.worlds, sim::material_id("bedrock"));
  std::vector<int> expected;
  for (unsigned phase = 0; phase < 8; ++phase) {
    const int x = (phase & 1u) ? 4 : 2;
    const int y = (phase & 2u) ? 4 : 3;
    const int z = (phase & 4u) ? 4 : 2;
    for (const auto material : sliders) {
      for (const auto& [tx, tz] : {std::pair{3, z}, std::pair{x, 3}, std::pair{3, 3}}) {
        for (const bool open : {false, true}) {
          const auto w = expected.size();
          worlds.ticks()[w] = static_cast<int32_t>(phase);
          const auto cells = worlds.cells().world(g, w);
          const int from = g.index(x, y, z);
          const int to = g.index(tx, y - 1, tz);
          cells.material[from] = material;
          cells.charge[from] = 17;
          cells.material[to] = air;
          const bool corner = tx != x && tz != z;
          if (open || corner) cells.material[g.index(tx, y, tz)] = air;
          if (open && corner) {
            cells.material[(phase & 2u) ? g.index(x, y, tz) : g.index(tx, y, z)] = air;
          }
          expected.push_back(open ? to : from);
        }
      }
    }
  }
  auto after = worlds;
  sim::Schedule plan;
  plan.count = 1;
  run(after, plan);
  for (int w = 0; w < g.worlds; ++w) {
    if (after.cells().world(g, w).charge[expected[w]] != 17 || parcels(worlds, w) != parcels(after, w)) {
      throw std::runtime_error("diagonal slide crossed a wall or missed an opening in world " + std::to_string(w));
    }
  }
}

template <class Run>
void check_wrapped_clock(Run run) {
  const auto grid = sim::make_grid(6, 6, 6, 2);
  const int site = grid.index(3, 2, 3);
  for (int rate : {3, 6}) {
    sim::Worlds worlds(grid, 73);
    auto cells = worlds.cells();
    cells.material[site] = cells.material[grid.n + site] = sim::material_id("fruit");
    // Both clocks start at residue one. Only the first crosses the signed limit.
    worlds.ticks()[0] = std::numeric_limits<int32_t>::max();
    worlds.ticks()[1] = 1;
    sim::Schedule plan;
    plan.count = 1;
    plan.ops[0] = sim::Operation::Age;
    plan.rates[0] = rate;
    plan.residue = 1;
    plan.ticks = rate == 3 ? 3 : 4;
    run(worlds, plan);
    if (cells.age[site] != (rate == 6) || cells.age[grid.n + site] != (rate == 3)) {
      throw std::runtime_error("A known schedule residue lost the signed clock wrap at rate " + std::to_string(rate));
    }
  }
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

template <class Run>
void check_skipped_flow(Run run) {
  constexpr int kTicks[] = {1, 2, 3, 6};
  const auto g = sim::make_grid(6, 6, 6, std::size(kTicks));
  const int low = g.index(2, 2, 1), still = g.index(3, 1, 3);
  const auto sand = sim::material_id("sand");
  const auto prepare = [&](sim::Worlds& worlds) {
    const auto grid = worlds.grid();
    for (int w = 0; w < grid.worlds; ++w) {
      const auto c = worlds.cells().world(grid, w);
      // At tick two, flow moves the sand diagonally and powder moves it again, leaving air at the landing site.
      c.material[g.index(1, 3, 1)] = sand;
      c.material[g.index(1, 2, 1)] = sim::material_id("bedrock");
      c.material[still] = sim::material_id("water");
    }
    worlds.enable_flow();
    for (int w = 0; w < grid.worlds; ++w) {
      const auto c = worlds.cells().world(grid, w);
      c.pressure_pa[still] = 7.5f;
      c.velocity_m_s[low] = 12.5f;
      c.displacement[low] = 0.25f;
    }
  };
  sim::Schedule plan;
  plan.count = 3;
  plan.ops[0] = plan.ops[2] = sim::Operation::Flow;
  plan.ops[1] = sim::Operation::Powder;
  plan.rates[0] = 2;
  plan.rates[2] = 3;
  sim::Worlds batch(g, 73);
  prepare(batch);
  std::copy_n(kTicks, g.worlds, batch.ticks().begin());
  run(batch, plan);
  const auto c = batch.cells();
  if (c.material[low] != sand || c.pressure_pa[low] != 0.f || c.velocity_m_s[low] != 0.f ||
      c.displacement[low] != 0.f) {
    throw std::runtime_error("Skipped flow hid a falling parcel from the pressure and face refresh");
  }
  // A known residue omits skipped passes. The batch must match all four combinations of the two Flow rates.
  for (int w = 0; w < g.worlds; ++w) {
    sim::Worlds alone(sim::make_grid(6, 6, 6), 73 + w);
    prepare(alone);
    alone.ticks()[0] = kTicks[w];
    plan.residue = kTicks[w];
    run(alone, plan);
    if (digest(batch, w) != digest(alone, 0)) {
      throw std::runtime_error("Flow schedule changed with batch membership in world " + std::to_string(w));
    }
  }
}

template <class Run>
void check_flow_batch(Run run) {
  const auto water = sim::material_id("water");
  sim::Worlds alone(sim::make_grid(8, 8, 8), 917);
  sim::Worlds batch(sim::make_grid(8, 8, 8, 8), 917);
  for (auto* worlds : {&alone, &batch}) {
    const auto g = worlds->grid();
    const auto cells = worlds->cells();
    for (int i = 0; i < g.n; ++i) {
      if (g.interior(i) && g.x(i) < 4 && g.y(i) < 5) cells.material[i] = water;
    }
    worlds->enable_flow();
  }
  sim::Schedule plan;
  plan.count = 1;
  plan.ops[0] = sim::Operation::Flow;
  for (int tick = 0; tick < 3; ++tick) {
    run(alone, plan);
    run(batch, plan);
    if (digest(alone, 0) != digest(batch, 0)) {
      throw std::runtime_error("Adding other worlds changed the fluid state at tick " + std::to_string(tick + 1));
    }
  }
}

template <class Run>
void check_reserved_flow(Run run) {
  const auto g = sim::make_grid(6, 6, 6, 4);
  sim::Worlds worlds(g);
  const auto water = sim::material_id("water"), air = sim::material_id("air");
  const int drop = g.index(1, 1, 1), sand = g.index(1, 1, 4), gas = g.index(4, 1, 1);
  const int ring = g.index(3, 4, 3), across = g.index(4, 4, 3);
  const int sites[] = {drop, sand, gas, ring};
  const int partners[] = {drop + g.nz, sand + g.nz, gas + 1, across};
  const auto count = static_cast<size_t>(g.n) * g.worlds;
  std::vector<uint8_t> reserved(count);
  std::fill_n(worlds.cells().material, count, sim::material_id("bedrock"));
  for (int w = 0; w < g.worlds; ++w) {
    // This key selects the gas pair for diffusion at tick four. The rate skips Flow at tick five.
    worlds.keys()[w] = {0, 53488};
    worlds.ticks()[w] = w == 3 ? 5 : 4;
    const auto c = worlds.cells().world(g, w);
    c.material[drop] = c.material[sand] = c.material[gas] = air;
    c.material[drop + g.nz] = water;
    c.material[sand + g.nz] = sim::material_id("sand");
    c.material[gas + 1] = sim::material_id("steam");
    for (int i : {ring, ring + 1, across, across + 1}) c.material[i] = water;
    for (size_t j = 0; j < std::size(sites); ++j) {
      c.charge[sites[j]] = 17;
      if (w != 0) reserved[w * g.n + (w == 1 ? sites[j] : partners[j])] = 7;
    }
  }
  worlds.enable_flow();
  const int vertical = (g.ny - 1) * g.nz + g.nz + 1;
  for (int w = 0; w < g.worlds; ++w) {
    const auto c = worlds.cells().world(g, w);
    c.exchange_displacement[vertical] = -0.99f;
    for (auto* field : {c.displacement, c.velocity_m_s}) {
      field[ring] = field[2 * g.n + across] = 1;
      field[ring + 1] = field[2 * g.n + ring] = -1;
    }
  }
  auto before = worlds;
  const auto mask = reserved;
  sim::Schedule plan{.count = 1, .ops = {sim::Operation::Flow}, .rates = {2}};
  run(worlds, plan, std::span(reserved));
  if (reserved != mask || digest(worlds, 3) != digest(before, 3)) {
    throw std::runtime_error("Flow changed the reservation mask or a skipped world");
  }
  for (int w = 0; w < 3; ++w) {
    const auto c = worlds.cells().world(g, w);
    if (parcels(worlds, w) != parcels(before, w)) throw std::runtime_error("Reserved flow lost a parcel");
    for (size_t j = 0; j < std::size(sites); ++j) {
      const int expected = w == 0 ? partners[j] : sites[j];
      if (c.charge[expected] != 17) {
        throw std::runtime_error("Flow misplaced parcel at site " + std::to_string(expected) + " in world " +
                                 std::to_string(w) + ", charge " + std::to_string(c.charge[expected]));
      }
    }
    if (c.exchange_m_s[vertical] != 0 || c.exchange_displacement[vertical] != 0 || c.velocity_m_s[ring] != 0 ||
        c.displacement[ring] != 0 || (w != 0 && c.velocity_m_s[ring + 1] >= 0)) {
      throw std::runtime_error("Flow reset the wrong faces at a reservation");
    }
  }
}

template <class Run>
void check_static_pressure(Run run) {
  const auto g = sim::make_grid(6, 6, 6, 3);
  sim::Worlds worlds(g);
  const int left = g.index(2, 2, 2), right = g.index(3, 2, 2);
  std::fill_n(worlds.cells().material, g.n * g.worlds, sim::material_id("bedrock"));
  for (int w = 0; w < g.worlds; ++w) {
    const auto c = worlds.cells().world(g, w);
    c.material[left] = c.material[right] = sim::material_id("air");
    c.temp[right] = sim::to_bf16(30.f + w);
    worlds.ticks()[w] = w;
  }
  worlds.enable_flow();
  // Two sealed sites share one horizontal face. Equal pressure gives no flow, and neither parcel needs a reload.
  for (int w = 0; w < g.worlds; ++w) {
    const auto c = worlds.cells().world(g, w);
    c.pressure_pa[left] = c.pressure_pa[right] = 7.f + w;
  }
  sim::Schedule plan;
  plan.count = 1;
  plan.ops[0] = sim::Operation::Flow;
  plan.rates[0] = 2;
  for (int sweeps : {0, 1, 2, 15, 16}) {
    plan.iterations = sweeps;
    run(worlds, plan);
    for (int w = 0; w < g.worlds; ++w) {
      const auto c = worlds.cells().world(g, w);
      if (c.pressure_pa[left] != 7.f + w || c.pressure_pa[right] != 7.f + w) {
        throw std::runtime_error("Stationary gas lost pressure in world " + std::to_string(w) + " after " +
                                 std::to_string(sweeps) + " sweeps");
      }
    }
  }
}

template <class Run>
void check_worlds(Run run) {
  check_dormancy(run);
  check_spring(run);
  check_growing_regions(run);
  check_season_clock(run);
  check_fruit_decay(run);
  check_charge_ties(run, "metal");
  check_clay_moisture(run);
  check_clay_temperature(run);
  check_gas_density(run);
  check_diagonal_slides(run);
  check_wrapped_clock(run);
  check_transport(run);
  check_skipped_flow(run);
  check_flow_batch(run);
  check_static_pressure(run);
}

inline constexpr uint64_t kStart = 0x3c3b6571db90bcdaULL;
inline constexpr std::array<uint64_t, 2> kAfterEight{0x4d529264b7cac4aaULL, 0x844609ee43cc234eULL};

}  // namespace replay
