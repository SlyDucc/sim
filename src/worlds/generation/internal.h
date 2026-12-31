#pragma once
#include "worlds/generation.h"
#include "worlds/generation/draws.h"
namespace sim::generation {
void ecosystem(WorldCanvas world);
void subsoil(WorldCanvas world, float saturation, std::optional<int> width);
void habitat(WorldCanvas world, std::string_view name);
void biome(WorldCanvas world, std::string_view name);
void patchwork(WorldCanvas world, const WorldOptions& options);
void sandbox(WorldCanvas world, std::string_view name);
WorldLayout room(WorldCanvas world, const WorldOptions& options);
WorldLayout scripted(WorldCanvas world, std::string_view name);
std::vector<int> heights(Draws& rng, Grid grid, int lo, int hi, int coarse);
void temperatures(WorldCanvas world);
}  // namespace sim::generation
