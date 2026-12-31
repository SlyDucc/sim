#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "agents/types.h"
#include "worlds/worlds.h"

namespace sim {

BodyTables default_body_tables();

// Configuration is shared across worlds. Both catalogs must be resident on the execution device.
struct Environment {
  Grid grid{};
  int agents{};
  BodyConfig body{};
  bool flow = false;
  bool use_pass_rates = true;
  Chemistry chem = default_catalog();
  BodyTables tables = default_body_tables();
  int shell = material_id("bedrock");
  int season_ticks = 0;  // Physics ticks per full daylight cycle. Zero keeps the sky constant.
};

template <bool ReadOnly>
struct FrameFields {
  CellFields<ReadOnly> cells;
  BodyFields<ReadOnly> bodies;
  std::conditional_t<ReadOnly, const Key*, Key*> keys{};
  std::conditional_t<ReadOnly, const int32_t*, int32_t*> tick{};
  std::conditional_t<ReadOnly, const int32_t*, int32_t*> step{};

  SIM_HD FrameFields<true> read() const { return {cells.read(), bodies.read(), keys, tick, step}; }
};

using Frame = FrameFields<false>;
using ReadFrame = FrameFields<true>;

enum class ResetMode : uint8_t { Fresh, UseCells, BodiesOnly };

struct Reset {
  uint32_t first_seed = 0;
  ResetMode mode = ResetMode::Fresh;
  std::span<const uint8_t> selected{};  // [worlds], empty selects all
  std::span<const Key> seeds{};         // [worlds], overrides first_seed
  std::span<const int32_t> spawn{};     // [worlds, agents, 3], empty selects passable floor sites
};

// Optional, caller-owned pose and digging work. Start each life with zeros and swap the two arrays after each call.
inline constexpr int kPoseWidth = 14;
inline constexpr float kBodyRadius = 0.35f;
inline constexpr float kBodyHeight = 0.9f;
struct ContinuousMotion {
  std::span<const float> before{};  // [worlds, agents, kPoseWidth]
  std::span<float> after{};
  std::span<const float> effort{};  // [worlds, agents], defaults to full digging effort
  bool legacy_cells = false;        // Replay recordings made before continuous bodies had volume.
};

struct StepOptions {
  std::span<const int32_t> rate_tick{};  // [worlds], defaults to the world tick
  int rate_residue = -1;                 // Same starting clock requirement as Schedule::residue.
  ContinuousMotion continuous{};
};

// Packed storage is optional. Frameworks can bind separately allocated fields directly.
size_t state_bytes(const Environment& env);
size_t reset_bytes(const Environment& env);
size_t environment_bytes(const Environment& env);
Frame bind_state(const Environment& env, std::span<std::byte> storage);

// Supply separate state, output and temporary buffers. The workspace can be reused after the call.
void reset(const Environment& env, Frame state, const Reset& options, std::span<std::byte> workspace);
void step(const Environment& env, ReadFrame input, Actions actions, Frame output, int substeps,
          std::span<std::byte> workspace, const StepOptions& options = {});

}  // namespace sim
