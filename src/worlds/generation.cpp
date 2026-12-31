// Build seeded host worlds independently of the tick schedule and agent controller.
#include "worlds/generation.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "worlds/generation/internal.h"

namespace sim {
namespace {
using Name = std::string_view;
constexpr Name kBiomes[] = {"arid", "ecosystem", "forest", "highlands", "wetland"};
constexpr Name kEnvironments[] = {"ecosystem",        "wetland",   "arid",   "forest",  "highlands", "flat_forage",
                                  "flat_distractors", "patchwork", "groves", "valleys", "washes",    "wind_plain"};
constexpr Name kRooms[] = {"stage2", "stage3", "comm", "building", "step_up"};
constexpr Name kScripted[] = {"reachable", "depth", "adaptation"};
constexpr Name kScenes[] = {"empty", "water_cycle", "fire_cycle", "plant_cycle", "support_collapse", "powder_flow"};

bool contains(std::span<const Name> names, Name name) {
  return std::find(names.begin(), names.end(), name) != names.end();
}

void check_destination(Grid g, const Cells& c, const Chemistry& chem) {
  if (g.worlds != 1 || g.n != make_grid(g.nx, g.ny, g.nz).n) {
    throw std::invalid_argument("generate one world at a time");
  }
  if (!c.material || !c.temp || !c.burn || !c.charge || !c.age || !c.moisture || !c.dig_progress || !c.light ||
      !c.odor || !c.sound) {
    throw std::invalid_argument("missing generation buffer");
  }
  if (c.pressure_pa || c.velocity_m_s || c.displacement || c.exchange_m_s || c.exchange_displacement) {
    throw std::invalid_argument("enable flow after generating terrain");
  }
  if (chem.kinds != default_catalog().kinds || chem.air != material_id("air") || !chem.start_temp || !chem.burn_ticks ||
      !chem.max_age) {
    throw std::invalid_argument("generation requires the standard material order and initial values");
  }
}

void check_subsoil(Grid g, const WorldOptions& options, const Chemistry& chem) {
  if (!(options.subsoil_saturation || options.subsoil_width)) return;
  if (options.preset != "wind_plain" && options.preset != "flat_forage" && options.preset != "flat_distractors") {
    throw std::invalid_argument("clay subsoil requires a level plain");
  }
  if (g.ny < 6) throw std::invalid_argument("clay subsoil requires room for two ground layers");
  if (!chem.water_capacity) throw std::invalid_argument("clay subsoil requires water capacities");
  const auto saturation = options.subsoil_saturation;
  if (!saturation || !(*saturation >= 0.f && *saturation <= 1.f)) {
    throw std::invalid_argument("expected subsoil saturation in [0,1]");
  }
  if (options.subsoil_width && (*options.subsoil_width < 1 || *options.subsoil_width > std::min(g.nx, g.nz) - 2)) {
    throw std::invalid_argument("subsoil width must fit both interior axes");
  }
}

void initialize(const WorldCanvas& world) {
  const auto& [g, c, chem, seed] = world;
  const auto shell = material_id("bedrock");
  for (int i = 0; i < g.n; ++i) {
    const auto id = g.interior(i) ? static_cast<uint8_t>(chem.air) : shell;
    c.store(i, {id, to_bf16(chem.start_temp[id]), 0, 0, 0, 0});
  }
  std::fill_n(c.light, g.n, 0);
  std::fill_n(c.dig_progress, g.n, 0);
  std::fill_n(c.odor, g.n / 8, 0);
  std::fill_n(c.sound, g.n / 8, 0);
}

WorldLayout build(WorldCanvas world, const WorldOptions& options) {
  const auto name = options.preset;
  if (name == "blank") return {};
  if (contains(kRooms, name)) return generation::room(world, options);
  if (contains(kScripted, name)) return generation::scripted(world, name);
  if (name == "ecosystem") {
    generation::ecosystem(world);
  } else if (name == "patchwork") {
    generation::patchwork(world, options);
  } else if (name == "groves" || name == "valleys" || name == "washes") {
    generation::habitat(world, name);
  } else if (contains(kEnvironments, name)) {
    generation::biome(world, name);
  } else if (contains(kScenes, name)) {
    generation::sandbox(world, name);
  } else {
    throw std::invalid_argument("unknown world preset: " + std::string(name));
  }
  return {};
}

void check_custom_world(const WorldCanvas& world, const WorldLayout& layout) {
  const auto grid = world.grid;
  const auto shell = material_id("bedrock");
  for (int i = 0; i < grid.n; ++i) {
    const auto id = world.cells.material[i];
    if (id >= world.chem.kinds || (!grid.interior(i) && id != shell)) {
      throw std::invalid_argument("invalid custom material or missing bedrock shell");
    }
  }
  for (const auto& pos : layout.spawn) {
    for (int a = 0; a < 3; ++a) {
      if (pos[a] <= 0 || pos[a] >= grid.extent(a) - 1) throw std::invalid_argument("custom spawn outside interior");
    }
  }
}
}  // namespace

std::span<const Name> biome_names() { return kBiomes; }
std::span<const Name> environment_names() { return kEnvironments; }
std::span<const Name> world_presets() {
  static const auto names = [] {
    std::vector<Name> result{"blank"};
    for (std::span<const Name> group : {std::span<const Name>(kEnvironments), std::span<const Name>(kScenes),
                                        std::span<const Name>(kRooms), std::span<const Name>(kScripted)}) {
      result.insert(result.end(), group.begin(), group.end());
    }
    return result;
  }();
  return names;
}

WorldLayout generate_world(Grid grid, Cells cells, uint64_t seed, const WorldOptions& options, Chemistry chem,
                           const WorldGenerator& customize) {
  check_destination(grid, cells, chem);
  check_subsoil(grid, options, chem);
  if (options.extra_food_density != 0 && !contains(kEnvironments, options.preset)) {
    throw std::invalid_argument("extra food requires an environment preset");
  }
  const WorldCanvas world{grid, cells, chem, seed};
  initialize(world);
  auto layout = build(world, options);
  if (options.subsoil_saturation) generation::subsoil(world, *options.subsoil_saturation, options.subsoil_width);
  if (options.extra_food_density != 0.0) {
    // Keep even extra crops on the soil, never on top of a loose block or another crop.
    auto excluded = options.edible;
    FloorMask cover;
    if (options.preset == "wind_plain" && (excluded.empty() || excluded.size() == static_cast<size_t>(chem.kinds))) {
      cover.assign(chem.kinds, 1);
      const auto soil = material_id("soil");
      cover[soil] = excluded.empty() ? 0 : excluded[soil];
      excluded = cover;
    }
    scatter_food(grid, {cells.material, static_cast<size_t>(grid.n)}, chem, seed, options.extra_food_density, excluded);
    generation::temperatures(world);
  }
  if (customize) {
    customize(world, layout);
    check_custom_world(world, layout);
  }
  return layout;
}
}  // namespace sim
