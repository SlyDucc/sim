// Generate a single host world and its layout before loading a simulation batch.
#pragma once

#include <array>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "worlds/worlds.h"

namespace sim {
using Position = std::array<int32_t, 3>;
using FloorMask = std::vector<uint8_t>;
using LayoutValue = std::variant<int32_t, std::vector<int32_t>, std::vector<Position>, FloorMask>;

struct WorldLayout {
  std::vector<Position> spawn;
  std::map<std::string, LayoutValue> fields;
};

struct WorldOptions {
  std::string_view preset = "ecosystem";
  int region_side = 16;
  std::span<const std::string_view> region_biomes{};
  double extra_food_density = 0;
  std::span<const uint8_t> edible{};
  int agents = 1;
  std::optional<int> per_cue{};
  std::optional<int> side{};
  std::optional<int> food_side{};
  std::optional<int> n_bricks{};
  int breach_width = 2;
  int ledge_height = 2;
  std::optional<float> subsoil_saturation{};
  std::optional<int> subsoil_width{};
};

struct WorldCanvas {
  Grid grid{};
  Cells cells;
  Chemistry chem;
  uint64_t seed{};

  void set(int x, int y, int z, uint8_t material) const;
  void load_materials(std::span<const uint8_t> material) const;
  void hydrate(int steps, float saturation) const;
  void stagger_ages(float max_fraction = 0.8f) const;
};

struct Region {
  int x0, x1, z0, z1;
  std::string biome;
  uint32_t seed;
};

using WorldGenerator = std::function<void(WorldCanvas, WorldLayout&)>;
// Write the preset and optional food to caller-owned host cells, then run the callback before enabling flow.
WorldLayout generate_world(Grid grid, Cells cells, uint64_t seed = 0, const WorldOptions& options = {},
                           Chemistry chem = default_catalog(), const WorldGenerator& customize = {});
std::vector<Region> patchwork_plan(Grid grid, uint64_t seed, const WorldOptions& options = {});
std::span<const std::string_view> biome_names();
std::span<const std::string_view> environment_names();
std::span<const std::string_view> world_presets();
std::vector<std::array<int, 2>> region_bounds(int size, int side);
std::vector<Position> safe_spawn_spots(Grid grid, std::span<const uint8_t> material,
                                       Chemistry chem = default_catalog());
std::vector<Position> choose_spawns(std::span<const Position> spots, int count, bool cluster = false,
                                    uint64_t seed = 0);
// Sample distinct coordinates in agent order. Repeated entries and input order do not affect the draw.
std::vector<Position> sample_spawns(std::span<const Position> spots, int count, uint64_t seed = 0);
void scatter_food(Grid grid, std::span<uint8_t> material, Chemistry chem, uint64_t seed, double density,
                  std::span<const uint8_t> edible = {}, std::span<const uint8_t> foods = {});
}  // namespace sim
