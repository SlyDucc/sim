// Exercise generation from a standalone client of the public C++ interface.
#include "worlds/generation.h"

#include <algorithm>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace {

void check(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

void rejects(const auto& call, const char* message) {
  try {
    call();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error(message);
}

void dirty(sim::Cells c, int n) {
  std::fill_n(c.material, n, sim::material_id("metal"));
  std::fill_n(c.temp, n, sim::to_bf16(-100.f));
  std::fill_n(c.burn, n, 7);
  std::fill_n(c.charge, n, -3);
  std::fill_n(c.age, n, 14);
  std::fill_n(c.light, n, 5);
  std::fill_n(c.odor, n / 8, 6);
  std::fill_n(c.sound, n / 8, 4);
  std::fill_n(c.dig_progress, n, 8);
  std::fill_n(c.moisture, n, 99);
}

void check_replay(sim::Grid grid, sim::Cells a, sim::Cells b, std::string_view preset) {
  const auto compare = [&](auto first, auto second, int n, const char* field) {
    const auto mismatch = std::mismatch(first, first + n, second);
    if (mismatch.first == first + n) return;
    throw std::runtime_error(std::string(preset) + " replay mismatch in " + field + " at " +
                             std::to_string(mismatch.first - first));
  };
  compare(a.material, b.material, grid.n, "material");
  compare(a.temp, b.temp, grid.n, "temp");
  compare(a.burn, b.burn, grid.n, "burn");
  compare(a.charge, b.charge, grid.n, "charge");
  compare(a.age, b.age, grid.n, "age");
  compare(a.light, b.light, grid.n, "light");
  compare(a.odor, b.odor, grid.n / 8, "odor");
  compare(a.sound, b.sound, grid.n / 8, "sound");
  compare(a.dig_progress, b.dig_progress, grid.n, "dig_progress");
  compare(a.moisture, b.moisture, grid.n, "moisture");
}

void check_presets(sim::Grid grid) {
  const auto presets = sim::world_presets();
  for (auto name : sim::environment_names()) {
    check(std::ranges::find(presets, name) != presets.end(), "missing preset " + std::string(name));
  }
  sim::Worlds reused(grid);
  const auto shell = sim::material_id("bedrock");
  const auto catalog = sim::default_catalog();
  for (auto name : presets) {
    sim::Worlds fresh(grid);
    const sim::WorldOptions options{.preset = name};
    const auto expected = sim::generate_world(grid, fresh.cells(), 42, options);
    dirty(reused.cells(), grid.n);
    const auto replay = sim::generate_world(grid, reused.cells(), 42, options);
    check_replay(grid, fresh.cells(), reused.cells(), name);
    check(expected.spawn == replay.spawn && expected.fields == replay.fields, std::string(name) + " layout changed");
    const auto material = fresh.cells().material;
    for (int i = 0; i < grid.n; ++i) {
      if (material[i] >= catalog.kinds || (!grid.interior(i) && material[i] != shell)) {
        throw std::runtime_error(std::string(name) + " invalid material or boundary at " + std::to_string(i));
      }
    }
  }
}

void check_default(sim::Grid grid) {
  sim::Worlds first(grid), second(grid);
  const auto a = sim::generate_world(grid, first.cells(), 15);
  const auto b = sim::generate_world(grid, second.cells(), 15, {.preset = "ecosystem"});
  check_replay(grid, first.cells(), second.cells(), "default ecosystem");
  check(a.spawn == b.spawn && a.fields == b.fields, "default layout differs from ecosystem");
  sim::generate_world(grid, second.cells(), 16);
  const auto material = first.cells().material;
  check(!std::equal(material, material + grid.n, second.cells().material), "ecosystem ignored seed");
}

void check_patchwork(sim::Grid grid) {
  const auto empty = sim::biome_names().first(0);
  const auto defaults = sim::patchwork_plan(grid, 17);
  const auto fallback = sim::patchwork_plan(grid, 17, {.region_biomes = empty});
  check(defaults.size() == fallback.size(), "empty biome list changed the region count");
  for (size_t i = 0; i < defaults.size(); ++i) {
    check(defaults[i].biome == fallback[i].biome, "empty biome list did not use the default biomes");
  }
  const std::string_view biomes[] = {"forest"};
  const sim::WorldOptions options{.preset = "patchwork", .region_biomes = biomes};
  const auto plan = sim::patchwork_plan(grid, 17, options);
  check(plan.size() == 4, "expected two regions per axis");
  sim::Worlds world(grid);
  sim::generate_world(grid, world.cells(), 17, options);
  const auto cells = world.cells();
  std::vector<int> coverage(static_cast<size_t>(grid.nx) * grid.nz);
  for (const auto& r : plan) {
    check(r.biome == "forest", "patchwork ignored biome restriction");
    check(0 < r.x0 && r.x0 < r.x1 && r.x1 < grid.nx && 0 < r.z0 && r.z0 < r.z1 && r.z1 < grid.nz,
          "region outside interior");
    const auto sub = sim::make_grid(r.x1 - r.x0 + 2, grid.ny, r.z1 - r.z0 + 2);
    sim::Worlds region(sub);
    sim::generate_world(sub, region.cells(), r.seed, {.preset = r.biome});
    const auto source = region.cells();
    for (int x = r.x0; x < r.x1; ++x) {
      for (int z = r.z0; z < r.z1; ++z) {
        ++coverage[x * grid.nz + z];
        for (int y = 1; y < grid.ny - 1; ++y) {
          const int i = grid.index(x, y, z), j = sub.index(x - r.x0 + 1, y, z - r.z0 + 1);
          if (cells.material[i] != source.material[j] || cells.temp[i] != source.temp[j] ||
              cells.burn[i] != source.burn[j] || cells.age[i] != source.age[j] ||
              cells.moisture[i] != source.moisture[j]) {
            throw std::runtime_error("patchwork differs from planned biome at " + std::to_string(i));
          }
        }
      }
    }
  }
  for (int x = 1; x < grid.nx - 1; ++x) {
    for (int z = 1; z < grid.nz - 1; ++z) check(coverage[x * grid.nz + z] == 1, "patchwork gap or overlap");
  }
}

void check_sample_spawns() {
  const std::vector<sim::Position> unique{{1, 1, 1}, {1, 2, 2}, {2, 1, 3}, {3, 2, 2}, {3, 2, 3}};
  auto repeated = unique;
  std::ranges::reverse(repeated);
  repeated.push_back(unique[2]);
  const auto draw = sim::sample_spawns(repeated, 5, 42);
  check(draw == sim::sample_spawns(unique, 5, 42), "site order or duplicates changed the sampled starts");
  check(draw != unique && std::ranges::is_permutation(draw, unique), "expected a shuffled set of distinct starts");
  check(draw != sim::sample_spawns(unique, 5, (uint64_t{1} << 32U) + 42), "sampling ignored high seed bits");
  check(sim::sample_spawns(unique, 1, 42).front() == draw.front(), "agent count changed the first draw");
  auto raised = unique;
  raised[0][1] = 3;
  const auto high = sim::sample_spawns(raised, 5, 42);
  const auto column = [](sim::Position p) { return std::pair{p[0], p[2]}; };
  check(std::ranges::equal(draw, high, std::ranges::equal_to{}, column, column), "height changed the sampled columns");
  rejects([&] { sim::sample_spawns(repeated, 6); }, "accepted more agents than distinct sites");
  rejects([&] { sim::sample_spawns(unique, 0); }, "sampled starts for zero agents");
  rejects([&] { sim::sample_spawns({}, 1); }, "sampled from an empty list");
}

void check_spawn_and_food() {
  const auto g = sim::make_grid(4, 6, 6);
  const auto chem = sim::default_catalog();
  sim::Worlds world(g);
  sim::generate_world(g, world.cells(), 0, {.preset = "blank"});
  std::span material(world.cells().material, g.n);
  material[g.index(1, 1, 1)] = sim::material_id("water");
  material[g.index(1, 1, 2)] = sim::material_id("fire");
  material[g.index(1, 1, 3)] = sim::material_id("soil");
  material[g.index(1, 1, 4)] = sim::material_id("rock");
  const auto spots = sim::safe_spawn_spots(g, material);
  const std::vector<sim::Position> expected{{1, 2, 3}, {1, 2, 4}, {2, 1, 1}, {2, 1, 2}, {2, 1, 3}, {2, 1, 4}};
  check(spots == expected, "spawn sites must have dry footing and follow row-major order");
  check(sim::choose_spawns(spots, 2) == std::vector<sim::Position>{expected.front(), expected.back()},
        "spread missed either end of the floor");
  const auto cluster = sim::choose_spawns(std::span(spots).last(4), 2, true, 27);
  check(cluster.size() == 2 && cluster[1][2] == cluster[0][2] + 1, "cluster did not choose adjacent floor sites");
  rejects([&] { sim::choose_spawns(spots, 7); }, "accepted more agents than sites");

  const uint8_t foods[] = {sim::material_id("fruit")};
  std::vector<uint8_t> edible(chem.kinds);
  edible[foods[0]] = 1;
  auto wanted = std::vector<uint8_t>(material.begin(), material.end());
  wanted[g.index(1, 2, 3)] = wanted[g.index(1, 2, 4)] = foods[0];
  sim::scatter_food(g, material, chem, 20, 1.0, edible, foods);
  check(std::ranges::equal(material, wanted), "scatter must cover only dry soil and rock");
  sim::scatter_food(g, material, chem, 20, 1.0, edible, foods);
  check(std::ranges::equal(material, wanted), "scatter stacked food on an edible surface");
}

void check_custom() {
  const auto g = sim::make_grid(8, 6, 10);
  sim::Worlds world(g);
  const auto chem = sim::default_catalog();
  const auto ice = sim::material_id("ice"), steam = sim::material_id("steam");
  const int floor = g.index(2, 1, 4), vent = g.index(5, 2, 7);
  const auto customize = [&](sim::WorldCanvas canvas, sim::WorldLayout& layout) {
    const auto cells = canvas.cells;
    check(canvas.seed == 44 && cells.material[floor] == chem.air, "callback needs the seeded blank world");
    std::vector<uint8_t> map(cells.material, cells.material + g.n);
    map[floor] = ice;
    canvas.load_materials(map);
    canvas.set(5, 2, 7, steam);
    layout.spawn = {{2, 2, 4}};
    layout.fields["vent"] = std::vector<sim::Position>{{5, 2, 7}};
  };
  dirty(world.cells(), g.n);
  const auto layout = sim::generate_world(g, world.cells(), 44, {.preset = "blank"}, chem, customize);
  const auto cells = world.cells();
  check(cells.material[floor] == ice && cells.temp[floor] == sim::to_bf16(chem.start_temp[ice]),
        "load_materials lost ice or its initial temperature");
  check(cells.material[vent] == steam && cells.temp[vent] == sim::to_bf16(chem.start_temp[steam]),
        "set lost steam or its initial temperature");
  check(layout.spawn == std::vector<sim::Position>{{2, 2, 4}} &&
            std::get<std::vector<sim::Position>>(layout.fields.at("vent")) == std::vector<sim::Position>{{5, 2, 7}},
        "custom layout did not reach the caller");
}

const sim::FloorMask& floor_mask(const sim::WorldLayout& room, const char* name, sim::Grid g) {
  const auto& mask = std::get<sim::FloorMask>(room.fields.at(name));
  check(mask.size() == static_cast<size_t>(g.nx) * g.nz && std::ranges::count(mask, 1) > 0,
        "invalid " + std::string(name));
  return mask;
}

void check_spawns(sim::Grid g, sim::Cells cells, const sim::WorldLayout& room, size_t count) {
  check(room.spawn.size() == count, "wrong spawn count");
  const auto safe = sim::safe_spawn_spots(g, std::span(cells.material, g.n));
  for (const auto& pos : room.spawn) {
    check(std::ranges::find(safe, pos) != safe.end(), "room spawn is unsafe");
    check(std::ranges::count(room.spawn, pos) == 1, "agents share a spawn");
  }
}

void check_rooms(sim::Grid g) {
  sim::Worlds world(g);
  const auto cells = world.cells();
  std::span material(cells.material, g.n);
  const auto fruit = sim::material_id("fruit");
  const auto cues = sim::generate_world(g, cells, 3, {.preset = "stage2", .agents = 4, .per_cue = 11});
  check_spawns(g, cells, cues, 4);
  check(cues.spawn.front()[0] == 1 && cues.spawn.back()[0] == g.nx - 2, "stage2 spawns missed the interior ends");
  check(std::ranges::count(material, fruit) == 11 && std::ranges::count(material, sim::material_id("seed")) == 11,
        "stage2 cues are unbalanced");

  const auto terrace = sim::generate_world(g, cells, 3, {.preset = "stage3", .side = 2});
  check_spawns(g, cells, terrace, 1);
  const auto& berm = floor_mask(terrace, "berm_mask", g);
  const auto& dry = floor_mask(terrace, "terrace_mask", g);
  const auto spawn = terrace.spawn.front();
  check(dry[spawn[0] * g.nz + spawn[2]], "stage3 spawn outside terrace");
  const auto clay = sim::material_id("clay");
  for (int i = 0; i < g.nx * g.nz; ++i) {
    check((berm[i] != 0) == (material[g.index(i / g.nz, 3, i % g.nz)] == clay), "berm mask missed clay");
  }

  const auto dam = sim::generate_world(g, cells, 3, {.preset = "building", .side = 3, .breach_width = 1});
  check_spawns(g, cells, dam, 1);
  const auto& breach = floor_mask(dam, "breach_mask", g);
  const auto& garden = floor_mask(dam, "garden_soil_mask", g);
  const auto& pit = floor_mask(dam, "pit_mask", g);
  check(garden[dam.spawn.front()[0] * g.nz + dam.spawn.front()[2]], "dam spawn outside garden");
  check(std::ranges::count(breach, 1) == 1, "wrong breach width");
  const auto air = sim::material_id("air"), rock = sim::material_id("rock");
  for (int i = 0; i < g.nx * g.nz; ++i) {
    const int y3 = g.index(i / g.nz, 3, i % g.nz);
    if (breach[i]) check(material[y3] == air && material[y3 - g.nz] == rock, "breach must open above a sill");
    if (pit[i]) check(material[y3 - 2 * g.nz] == air, "pit mask includes solid floor");
  }

  const auto step = sim::generate_world(g, cells, 3, {.preset = "step_up", .side = 1, .ledge_height = 3});
  check_spawns(g, cells, step, 1);
  const auto& apron = floor_mask(step, "apron_mask", g);
  const auto& plateau = floor_mask(step, "plateau_mask", g);
  check(std::get<int32_t>(step.fields.at("top_y")) == 6, "wrong ledge height");
  for (int i = 0; i < g.nx * g.nz; ++i) {
    const int y3 = g.index(i / g.nz, 3, i % g.nz);
    if (apron[i]) check(material[y3] == air, "apron blocked");
    check((plateau[i] != 0) == (material[y3 + 2 * g.nz] == rock), "plateau mask missed ledge");
  }

  for (int food_side : {0, 1}) {
    const auto comm = sim::generate_world(g, cells, 3, {.preset = "comm", .side = 2, .food_side = food_side});
    check_spawns(g, cells, comm, 2);
    const auto& west = floor_mask(comm, "west_mask", g);
    const auto& east = floor_mask(comm, "east_mask", g);
    check(std::get<int32_t>(comm.fields.at("food_side")) == food_side, "wrong food side");
    check(std::ranges::count(material, fruit) > 0, "empty communication room");
    for (int i = 0; i < g.n; ++i) {
      if (material[i] != fruit) continue;
      const int col = g.x(i) * g.nz + g.z(i);
      check(west[col] == 1 - food_side && east[col] == food_side, "fruit outside selected chamber");
    }
  }
}

void check_food_temperature(sim::Grid grid) {
  sim::Worlds world(grid);
  auto chem = sim::default_catalog();
  const auto fruit = sim::material_id("fruit");
  std::vector<float> start(chem.start_temp, chem.start_temp + chem.kinds);
  start[fruit] = -8;
  chem.start_temp = start.data();
  const auto cells = world.cells();
  sim::generate_world(grid, cells, 15, {.preset = "flat_forage", .extra_food_density = 1}, chem);
  int fruit_count = 0;
  for (int i = 0; i < grid.n; ++i) {
    if (cells.material[i] != fruit) continue;
    ++fruit_count;
    check(cells.temp[i] == sim::to_bf16(start[fruit]), "extra fruit retained the previous cell temperature");
  }
  check(fruit_count > 0, "food temperature test requires fruit");
}

void check_brick_capacity() {
  const auto g = sim::make_grid(12, 10, 12);
  sim::Worlds world(g);
  for (const auto& [seed, capacity] : {std::pair{0, 31}, std::pair{3, 23}, std::pair{4, 39}}) {
    const auto room = sim::generate_world(g, world.cells(), seed, {.preset = "step_up", .n_bricks = 100});
    check_spawns(g, world.cells(), room, 1);
    const auto material = world.cells().material;
    const auto count = std::count(material, material + g.n, sim::material_id("brick"));
    check(count == capacity, "step_up brick count differs from the seeded near-floor capacity");
  }
}

void check_reachable_spawn() {
  for (int x : {4, 6, 8}) {
    for (int z : {6, 8, 10}) {
      const auto g = sim::make_grid(x, 6, z);
      sim::Worlds world(g);
      const auto room = sim::generate_world(g, world.cells(), 0, {.preset = "reachable"});
      check_spawns(g, world.cells(), room, 1);
    }
  }
}

void check_validation(sim::Grid g) {
  sim::Worlds world(g);
  const auto build = [&](sim::WorldOptions options) { sim::generate_world(g, world.cells(), 1, options); };
  rejects([&] { build({.preset = "unknown"}); }, "accepted unknown preset");
  rejects([&] { build({.preset = "patchwork", .region_side = 7}); }, "accepted small region");
  const std::string_view unknown[] = {"unknown"};
  rejects([&] { build({.preset = "patchwork", .region_biomes = unknown}); }, "accepted unknown biome");
  rejects([&] { build({.extra_food_density = -1}); }, "accepted negative density");
  rejects([&] { build({.extra_food_density = std::numeric_limits<double>::quiet_NaN()}); }, "accepted NaN density");
  rejects([&] { build({.preset = "stage2", .agents = 0}); }, "accepted zero agents");
  rejects([&] { build({.preset = "stage2", .extra_food_density = 0.08}); }, "added food to a controlled cue layout");
  rejects([&] { build({.preset = "stage2", .per_cue = g.n}); }, "accepted more cues than floor sites");
  rejects([&] { build({.preset = "comm", .food_side = 2}); }, "accepted unknown food side");
  rejects([&] { build({.preset = "step_up", .ledge_height = 4}); }, "accepted invalid ledge height");
  rejects([&] { build({.preset = "building", .breach_width = 3}); }, "accepted invalid breach width");

  const sim::WorldOptions wet{.preset = "wind_plain", .subsoil_saturation = 1.f};
  const auto shallow = sim::make_grid(8, 4, 8);
  sim::Worlds short_world(shallow);
  rejects([&] { sim::generate_world(shallow, short_world.cells(), 1, wet); }, "accepted exposed subsoil");
  rejects([&] { build({.preset = "wetland", .subsoil_saturation = 1.f}); }, "accepted clay under a pond");
  rejects([&] { build({.preset = "wind_plain", .subsoil_width = 5}); }, "accepted width without saturation");
  for (float value : {-0.1f, 1.1f, std::numeric_limits<float>::quiet_NaN()}) {
    rejects([&] { build({.preset = "wind_plain", .subsoil_saturation = value}); }, "invalid saturation");
  }
  for (int span : {-1, 0, std::min(g.nx, g.nz) - 1}) {
    rejects([&] { build({.preset = "flat_forage", .subsoil_saturation = 1.f, .subsoil_width = span}); },
            "invalid subsoil width");
  }
  const auto invalid = [](sim::WorldCanvas canvas, sim::WorldLayout&) {
    const auto cells = canvas.cells;
    std::vector<uint8_t> map(cells.material, cells.material + canvas.grid.n);
    rejects([&] { canvas.load_materials(std::span(map).first(1)); }, "accepted short map");
    map.front() = sim::material_id("air");
    rejects([&] { canvas.load_materials(map); }, "imported broken shell");
    map.front() = sim::material_id("bedrock");
    map[canvas.grid.index(1, 1, 1)] = static_cast<uint8_t>(canvas.chem.kinds);
    rejects([&] { canvas.load_materials(map); }, "imported unknown material");
    rejects([&] { canvas.set(0, 1, 1, sim::material_id("air")); }, "allowed shell write");
  };
  sim::generate_world(g, world.cells(), 1, {.preset = "blank"}, sim::default_catalog(), invalid);
}

}  // namespace

int main() try {
  const auto grid = sim::make_grid(32, 16, 32);
  check_presets(grid);
  check_default(grid);
  check_patchwork(grid);
  check_sample_spawns();
  check_spawn_and_food();
  check_food_temperature(grid);
  check_custom();
  check_rooms(grid);
  check_reachable_spawn();
  check_brick_capacity();
  check_validation(grid);
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
