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

enum class Airflow : uint8_t { SingleRay = 1, Bypass = 2, Ventilated = 3 };

// One interval per action. Insulation is the fractional reduction of still-air conductance.
struct ThermalConfig {
  int reach = 7;
  float wind_speed = 9.f;  // m/s outdoors
  float insulation = 0.25f;
  float heat_per_energy = 1.f;  // body degrees per reserve unit
  float max_shiver = 0.25f;     // extra reserve units per action at maximum cold stress
  Airflow airflow = Airflow::Ventilated;
  bool loss_response = false;  // Account for heat transfer at the target temperature when regulating fuel use.
  bool simultaneous = false;   // Bodies sharing a cell sample it together and deposit their combined flux once.
  float max_active = 0.f;      // Additional reserve units per action at full voluntary heating effort.
};

inline constexpr int kHeatWidth = 7;
struct HeatExchange {
  std::span<const float> outdoor{};      // [worlds], degrees Celsius
  std::span<const int32_t> direction{};  // [worlds], wind travels along +x, -x, +z or -z
  std::span<float> readings{};           // optional [worlds, agents, kHeatWidth], see agent-interface.md
  ThermalConfig config{};
  std::span<const float> effort{};  // optional [worlds, agents], voluntary heating from 0 to 1
  std::span<float> active_cost{};   // optional [worlds, agents], energy spent on voluntary heating
  std::span<const float> solar{};   // optional [worlds], body degrees per action at full light
  std::span<float> solar_gain{};    // optional [worlds, agents], absorbed degrees before exchange
};

struct StepOptions {
  std::span<const int32_t> rate_tick{};  // [worlds], defaults to the world tick
  int rate_residue = -1;                 // Same starting clock requirement as Schedule::residue.
  ContinuousMotion continuous{};
  HeatExchange heat{};  // Empty spans preserve the original passive body update.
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
