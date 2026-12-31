#pragma once

#include <span>

#include "worlds/state.h"

namespace sim {

enum class Operation : uint8_t {
  Move,
  Support,
  React,
  Heat,
  Fire,
  Charge,
  Life,
  Fields,
  Moisture,
  Flow,
  Relax,
  Diffuse,
  Column,
  Powder,
  Age,
  Light,
  Emit,
  Refresh,
  Project,
  InitColumn,
  Hydrate
};

inline constexpr int kMaxPasses = 16;

struct Schedule {
  int ticks = 1;
  int residue = -1;     // Use -1 unless every initial rate clock matches this value modulo each static rate.
  bool direct = false;  // The caller supplies a single pass's key and phase.
  int iterations = 16;
  bool paths = true;
  int count = 9;
  Operation ops[kMaxPasses] = {Operation::Move, Operation::Support, Operation::React,
                               Operation::Heat, Operation::Fire,    Operation::Charge,
                               Operation::Life, Operation::Fields,  Operation::Moisture};
  int rates[kMaxPasses] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
  int season_ticks = 0;  // Physics ticks per full daylight cycle. Zero keeps the sky constant.
};

// The caller owns contiguous buffers for the duration of the run. Each world
// supplies one key, start tick and schedule tick. A null schedule follows tick.
struct Batch {
  Grid grid{};
  Cells cells;
  Chemistry chem;
  const Key* keys{};
  const int32_t* tick{};
  const int32_t* rate_tick = nullptr;
  const int32_t* dynamic_rates = nullptr;  // [worlds, schedule.count]
  Projection projection{};
  const float* diffusivity = nullptr;      // [worlds]
  const uint8_t* reserved = nullptr;       // [worlds, X, Y, Z]
  const uint8_t* active_blocks = nullptr;  // [worlds, X/2, Y/2, Z/2]
  const uint8_t* changed = nullptr;        // [worlds, X, Y, Z], reset incident faces
  const uint8_t* reload = nullptr;         // [worlds, X, Y, Z], recompute pressure down each segment
  const float* saturation = nullptr;       // [worlds], initial fraction of water capacity
  bool surface_resistance = false;         // Include resistance between air and solid or powder surfaces.
};

Grid make_grid(int nx, int ny, int nz, int worlds = 1);
size_t workspace_bytes(Grid grid, int kinds, bool fluid);
void run_ticks(const Batch& batch, const Schedule& schedule, std::span<std::byte> workspace);

}  // namespace sim
