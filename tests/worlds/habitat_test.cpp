// Check access to food, renewal and independent body replay in generated habitats.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../agents/batch_replay.h"
#include "agents/actions.h"
#include "worlds/generation.h"

namespace {

namespace action = sim::agents::action_detail;
constexpr std::string_view kHabitats[] = {"groves", "valleys", "washes"};
using Stock = std::array<int, 3>;

void check(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

Stock stock(std::span<const uint8_t> material) {
  const auto count = [&](std::string_view kind) {
    return static_cast<int>(std::ranges::count(material, sim::material_id(kind)));
  };
  return {count("plant"), count("seed"), count("fruit")};
}

struct Paths {
  std::vector<uint8_t> entered;
  std::vector<uint8_t> exited;
};

// Let the body's movement rule handle gravity, water and headroom. Check both
// directions because the body can drop farther than it can climb.
Paths paths(sim::Grid g, sim::Cells cells, sim::Position spawn) {
  const sim::agents::Scene scene{g, cells, {}, sim::default_catalog(), {}, {}, 0};
  Paths result{std::vector<uint8_t>(g.n), std::vector<uint8_t>(g.n)};
  std::vector<std::vector<int>> previous(g.n);
  const int base = g.index(spawn[0], spawn[1], spawn[2]);
  std::vector<int> queue{base};
  result.entered[base] = 1;
  float motion[sim::kMotionWidth]{};
  motion[sim::kForward] = 1;
  const action::Command command{motion, sim::Interaction::None, nullptr};
  for (size_t head = 0; head < queue.size(); ++head) {
    const int i = queue[head];
    const action::Point p{g.x(i), g.y(i), g.z(i)};
    for (int facing = 0; facing < 4; ++facing) {
      for (float jump : {0.f, 1.f}) {
        motion[sim::kJump] = jump;
        const int next = action::destination(scene, 0, p, command, facing).index(g);
        previous[next].push_back(i);
        if (!result.entered[next]) {
          result.entered[next] = 1;
          queue.push_back(next);
        }
      }
    }
  }
  queue = {base};
  result.exited[base] = 1;
  for (size_t head = 0; head < queue.size(); ++head) {
    for (int i : previous[queue[head]]) {
      if (!result.exited[i]) {
        result.exited[i] = 1;
        queue.push_back(i);
      }
    }
  }
  return result;
}

bool within_reach(sim::Grid g, std::span<const uint8_t> seen, int target) {
  // An agent can aim straight up or down, or pitch by one cell in a cardinal direction.
  if (seen[target + g.nz] || seen[target - g.nz]) return true;
  for (int offset : {1, -1, g.stride(0), -g.stride(0)}) {
    const int i = target + offset;
    if (seen[i] || seen[i + g.nz] || seen[i - g.nz]) return true;
  }
  return false;
}

void check_access(sim::Grid g, sim::Cells cells, uint64_t seed, bool extra_food) {
  const auto spots = sim::safe_spawn_spots(g, std::span(cells.material, g.n));
  check(spots.size() >= 4, "too few dry starts");
  const auto pair = sim::sample_spawns(spots, 2, seed);
  check(pair.size() == 2 && pair.front() != pair.back(), "invalid sampled starts");
  const auto route = paths(g, cells, pair.front());
  for (auto [x, y, z] : spots) {
    const int i = g.index(x, y, z);
    if (!route.entered[i] || !route.exited[i]) throw std::runtime_error("isolated spawn at " + std::to_string(i));
  }
  const auto water = sim::material_id("water");
  const auto tables = sim::default_body_tables();
  for (int i = 0; i < g.n; ++i) {
    // Extra scatter may cover the whole bank. Native pools should have a way out without eating.
    if (!extra_food && cells.material[i] == water && route.entered[i] && !route.exited[i]) {
      throw std::runtime_error("no path out of water at " + std::to_string(i));
    }
    if (tables.edible[cells.material[i]] && !within_reach(g, route.entered, i)) {
      throw std::runtime_error("inaccessible food at " + std::to_string(i));
    }
  }
}

void check_washes(sim::Grid g, std::span<const uint8_t> material, uint64_t seed) {
  sim::Worlds valley(g);
  sim::generate_world(g, valley.cells(), seed, {.preset = "valleys"});
  const auto reference = valley.cells().material;
  const auto water = sim::material_id("water"), rock = sim::material_id("rock");
  const auto sand = sim::material_id("sand"), soil = sim::material_id("soil");
  int sandy = 0, fertile = 0;
  for (int i = 0; i < g.n; ++i) {
    if (!g.interior(i)) continue;
    if ((material[i] == water) != (reference[i] == water)) throw std::runtime_error("washes changed pool locations");
    if (g.y(i) >= 3 && (material[i] == rock) != (reference[i] == rock)) {
      throw std::runtime_error("washes changed the valley ridges");
    }
    if (g.y(i) == 1 && material[i] != rock) throw std::runtime_error("permeable wash floor");
    sandy += material[i] == sand;
    fertile += material[i] == soil;
  }
  if (g.nx == 32 && g.ny == 16 && g.nz == 32) check(sandy && fertile, "missing mix of sand and soil in washes");
}

void check_wash_planting() {
  const auto grid = sim::make_grid(32, 16, 32);
  const auto plant = sim::material_id("plant"), soil = sim::material_id("soil"), sand = sim::material_id("sand");
  sim::Worlds world(grid);
  // An extra point of priority on the sandy shoulder previously left both maps with no crop on soil.
  for (int seed : {56092, 56419}) {
    sim::generate_world(grid, world.cells(), seed, {.preset = "washes"});
    const auto material = world.cells().material;
    bool on_soil = false, on_sand = false;
    for (int i = grid.nz; i < grid.n; ++i) {
      if (material[i] != plant) continue;
      on_soil |= material[i - grid.nz] == soil;
      on_sand |= material[i - grid.nz] == sand;
    }
    check(on_soil && on_sand, "missing wash plants on soil or sand at seed " + std::to_string(seed));
  }
}

Stock check_world(sim::Grid g, std::string_view name, uint64_t seed) {
  sim::Worlds world(g);
  const auto cells = world.cells();
  const auto layout = sim::generate_world(g, cells, seed, {.preset = name});
  check(layout.spawn.empty() && layout.fields.empty(), "unexpected prescribed layout");
  const auto material = std::span(cells.material, g.n);
  const auto shell = sim::material_id("bedrock");
  const auto chem = sim::default_catalog();
  for (int i = 0; i < g.n; ++i) {
    if (material[i] >= chem.kinds || (!g.interior(i) && material[i] != shell)) {
      throw std::runtime_error("invalid material or boundary at " + std::to_string(i));
    }
  }
  if (std::min({g.nx, g.ny, g.nz}) < 8) return {};
  const auto counts = stock(material);
  check(std::ranges::all_of(counts, [](int n) { return n > 0; }), "missing vegetation");
  check(std::ranges::count(material, sim::material_id("water")) > 0, "missing water");
  if (g.nx == 32 && g.ny == 16 && g.nz == 32) check(counts == Stock{32, 8, 5}, "standard food budget changed");
  if (name == "washes") check_washes(g, material, seed);
  check_access(g, cells, seed, false);

  sim::Worlds enriched(g);
  sim::generate_world(g, enriched.cells(), seed, {.preset = name, .extra_food_density = 0.05});
  sim::scatter_food(g, material, chem, seed, 0.05);
  check(std::ranges::equal(material, std::span(enriched.cells().material, g.n)), "extra food bypassed scatter_food");
  check(stock(material) != counts, "extra food had no effect");
  check_access(g, enriched.cells(), seed, true);
  return counts;
}

void check_grids() {
  for (auto g :
       {sim::make_grid(4, 4, 4), sim::make_grid(4, 8, 10), sim::make_grid(12, 4, 14), sim::make_grid(8, 8, 8),
        sim::make_grid(16, 8, 16), sim::make_grid(24, 8, 40), sim::make_grid(32, 16, 32), sim::make_grid(48, 16, 48)}) {
    for (uint64_t seed : {0ULL, 1ULL, 17ULL, 0x100000001ULL}) {
      Stock first{};
      for (auto name : kHabitats) {
        try {
          const auto counts = check_world(g, name, seed);
          if (name == kHabitats[0]) first = counts;
          check(counts == first, "initial food counts differ between habitats");
        } catch (const std::exception&) {
          std::cerr << name << " " << g.nx << "x" << g.ny << "x" << g.nz << " seed " << seed << ": ";
          throw;
        }
      }
    }
  }
}

void check_plain_water() {
  const auto g = sim::make_grid(32, 16, 24);
  sim::Worlds baseline(g), dry(g), wet(g);
  const auto clay = sim::material_id("clay");
  const auto capacity = sim::default_catalog().water_capacity[clay];
  for (const auto* name : {"wind_plain", "flat_forage", "flat_distractors"}) {
    for (const auto width : {std::optional<int>{}, std::optional<int>{1}, std::optional<int>{15}}) {
      sim::WorldOptions opts{.preset = name, .extra_food_density = 0.04};
      sim::generate_world(g, baseline.cells(), 463000, opts);
      opts.subsoil_width = width;
      opts.subsoil_saturation = 0.f;
      sim::generate_world(g, dry.cells(), 463000, opts);
      opts.subsoil_saturation = 0.5f;
      sim::generate_world(g, wet.cells(), 463000, opts);
      const auto a = baseline.cells(), b = dry.cells(), c = wet.cells();
      int count = 0;
      for (int i = 0; i < g.n; ++i) {
        check(b.material[i] == c.material[i] && b.age[i] == c.age[i], "clay strip moved");
        if (c.material[i] == clay) {
          check(g.interior(i) && g.y(i) == 1 && b.moisture[i] == 0, "clay exposed or wet");
          check(c.moisture[i] == std::nearbyint(255.f * capacity * 0.5f), "incorrect water reserve");
          ++count;
        } else {
          check(a.material[i] == c.material[i] && a.moisture[i] == c.moisture[i], "changed surface or shell");
          check(a.temp[i] == c.temp[i] && a.age[i] == c.age[i], "changed temperature or age");
        }
      }
      check(count == 30 * width.value_or(22), "wrong clay coverage");
    }
  }
}

void check_wind_plain() {
  const auto g = sim::make_grid(32, 16, 24);
  sim::Worlds world(g);
  const auto wood = sim::material_id("wood");
  for (int seed = 0; seed < 32; ++seed) {
    const auto cells = world.cells();
    sim::generate_world(g, cells, seed, {.preset = "wind_plain", .extra_food_density = seed % 2 ? 1. : 0.});
    std::vector<bool> rows(g.nx), cols(g.nz);
    int blocks = 0;
    for (int x = 1; x < g.nx - 1; ++x) {
      for (int z = 1; z < g.nz - 1; ++z) {
        const auto at = [&](int y) { return cells.material[g.index(x, y, z)]; };
        check(at(1) == sim::material_id("rock") && at(2) == sim::material_id("soil"), "uneven plain");
        for (int y = 4; y < g.ny - 1; ++y) check(at(y) == sim::material_id("air"), "plain exceeds one level");
        if (at(3) == wood) {
          rows[x] = cols[z] = true;
          ++blocks;
        }
      }
    }
    for (const auto& axis : {rows, cols}) {
      for (size_t i = 1; i < axis.size(); ++i) check(!axis[i] || !axis[i - 1], "wood blocked a bypass lane");
    }
    check(blocks > 3, "missing construction material");
    for (auto count : stock({cells.material, static_cast<size_t>(g.n)})) check(count > 0, "missing food");
  }
}

int check_variation(std::string_view name) {
  const auto names = sim::environment_names();
  check(std::ranges::find(names, name) != names.end(), "missing habitat environment");
  const auto g = sim::make_grid(32, 16, 32);
  sim::Worlds first(g), second(g);
  sim::generate_world(g, first.cells(), 0, {.preset = name});
  sim::generate_world(g, second.cells(), 1, {.preset = name});
  for (auto kind : {"rock", "water", "plant", "seed", "fruit"}) {
    const auto id = sim::material_id(kind);
    const auto occupied = [=](uint8_t m) { return m == id; };
    check(!std::ranges::equal(std::span(first.cells().material, g.n), std::span(second.cells().material, g.n),
                              std::ranges::equal_to{}, occupied, occupied),
          std::string(name) + " ignored seed for " + kind);
  }
  const auto first_cells = first.cells();
  const auto plant = sim::material_id("plant");
  const auto soil = sim::material_id("soil");
  int youngest = 255, oldest = 0;
  bool hydrated = false;
  for (int i = 0; i < g.n; ++i) {
    if (first_cells.material[i] != plant) continue;
    const int age = first_cells.age[i];
    youngest = std::min(youngest, age);
    oldest = std::max(oldest, age);
    if (first_cells.material[i - g.nz] == soil && first_cells.moisture[i - g.nz]) hydrated = true;
  }
  check(hydrated && youngest < oldest, "missing hydrated soil or plant age variation");
  return static_cast<int>(std::ranges::count(std::span(first_cells.material, g.n), sim::material_id("rock")));
}

replay::Trace play(sim::Environment env, std::string_view name, std::span<const int> ids) {
  const auto one = env.grid;
  env.grid.worlds = static_cast<int>(ids.size());
  replay::Host host(env);
  replay::State state(sim::state_bytes(env), static_cast<std::byte>(ids.size()));
  const auto frame = sim::bind_state(env, state);
  std::vector<int32_t> spawn;
  for (int w = 0; w < env.grid.worlds; ++w) {
    const auto seed = ids[w];
    const auto cells = frame.cells.world(env.grid, w);
    sim::generate_world(one, cells, seed, {.preset = name});
    const auto spots = sim::safe_spawn_spots(one, std::span(cells.material, one.n));
    const auto starts = seed == 2 ? sim::sample_spawns(spots, env.agents, seed)
                                  : sim::choose_spawns(spots, env.agents, seed == 1, seed);
    for (auto p : starts) spawn.insert(spawn.end(), p.begin(), p.end());
  }
  replay::Inputs initial(env, ids, 42, 0);
  sim::reset(env, frame, {.mode = sim::ResetMode::UseCells, .seeds = initial.seeds, .spawn = spawn}, host.work);
  check(std::ranges::equal(spawn, std::span(frame.bodies.pos, spawn.size())), "reset moved a spawn");
  replay::Trace trace{state};
  for (int turn = 0; turn < 6; ++turn) {
    replay::Inputs inputs(env, ids, 42, turn);
    if (!turn) {
      std::ranges::fill(inputs.motion, 0.f);
      std::ranges::fill(inputs.interaction, 0);
      std::ranges::fill(inputs.signal, 0.f);
      for (int i = 0; i < env.agents * env.grid.worlds; ++i) {
        check(frame.bodies.grounded[i] && frame.bodies.alive[i], "invalid starting body");
      }
    }
    host.step(state, inputs, 1);
    if (!turn) {
      const auto b = sim::bind_state(env, state).bodies;
      for (int i = 0; i < env.agents * env.grid.worlds; ++i) {
        check(b.alive[i] && b.health[i] == env.body.max_health && b.oxygen[i] == 1.f, "unsafe starting site");
        check(b.energy[i] == env.body.initial_energy - env.body.life_cost, "unexpected idle body cost");
      }
    }
    trace.push_back(state);
  }
  return trace;
}

void check_replay(std::string_view name) {
  sim::Environment env{sim::make_grid(12, 8, 14), 2};
  env.body.signal_channels = 1;
  auto reference = play(env, name, replay::kOriginal);
  for (auto ids : {std::initializer_list<int>{0}, {1}, {2}, {2, 0, 1, 2}}) {
    auto trial = play(env, name, ids);
    replay::match(env, reference, trial, ids, "habitat");
  }
}

void check_renewal(std::string_view name) {
  const auto g = sim::make_grid(12, 8, 12, 4);
  auto one = g;
  one.worlds = 1;
  sim::Worlds worlds(g);
  for (int w = 0; w < g.worlds; ++w) {
    sim::generate_world(one, worlds.cells().world(g, w), w, {.preset = name});
  }
  // Keep the single-tick pass rates and wait out the entire starting fruit crop.
  auto schedule = sim::pass_rates_for_ticks(1);
  const auto life = std::ranges::find(schedule.ops, sim::Operation::Life) - schedule.ops;
  check(life < schedule.count, "missing native life pass");
  const auto fruit = sim::material_id("fruit");
  const auto chem = sim::default_catalog();
  check(chem.max_age[fruit] > 0 && chem.age_into[fruit] == sim::material_id("seed"), "fruit must decay to seed");
  schedule.ticks = schedule.rates[life] * chem.max_age[fruit];
  worlds.advance(schedule);
  for (int w = 0; w < g.worlds; ++w) {
    const auto cells = worlds.cells().world(g, w);
    const auto spots = sim::safe_spawn_spots(one, std::span(cells.material, one.n));
    if (spots.empty()) continue;
    const auto route = paths(one, cells, spots.front());
    for (int i = 0; i < one.n; ++i) {
      if (cells.material[i] == fruit && within_reach(one, route.entered, i)) return;
    }
  }
  throw std::runtime_error(std::string(name) + " produced no accessible replacement fruit");
}

}  // namespace

int main() try {
  check_plain_water();
  check_wind_plain();
  check_wash_planting();
  check_grids();
  const int groves = check_variation("groves");
  const int valleys = check_variation("valleys");
  check_variation("washes");
  check(valleys > groves, "valleys missing larger rock formations");
  for (auto name : kHabitats) {
    check_replay(name);
    check_renewal(name);
  }
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
