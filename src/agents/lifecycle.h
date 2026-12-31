#pragma once

#include "agents/continuous.h"
#include "agents/heat.h"
#include "agents/reset.h"

namespace sim::agents {

// Keep both layouts in the entry kernel. Outlined lambdas copy the scene to the stack and emit
// a call sequence outside the instruction set checked by tests/simulation/launch_ptx.lean.
#ifdef __CUDACC__
#define SIM_AGENT_INLINE __inline_hint__
#else
#define SIM_AGENT_INLINE
#endif

SIM_HD inline void copy_body(ReadBodies src, Bodies dst, const BodyConfig& cfg, int a) {
  for (int i = 3 * a; i < 3 * (a + 1); ++i) dst.pos[i] = src.pos[i];
  dst.facing[a] = src.facing[a];
  dst.energy[a] = src.energy[a];
  dst.health[a] = src.health[a];
  dst.body_temp[a] = src.body_temp[a];
  dst.grounded[a] = src.grounded[a];
  dst.alive[a] = src.alive[a];
  dst.oxygen[a] = src.oxygen[a];
  for (int i = a * cfg.inventory_size; i < (a + 1) * cfg.inventory_size; ++i) {
    dst.inv_mat[i] = src.inv_mat[i];
    dst.inv_temp[i] = src.inv_temp[i];
    dst.inv_age[i] = src.inv_age[i];
    dst.inv_burn[i] = src.inv_burn[i];
    dst.inv_has[i] = src.inv_has[i];
    dst.inv_moisture[i] = src.inv_moisture[i];
  }
  for (int i = a * cfg.signal_width(); i < (a + 1) * cfg.signal_width(); ++i) dst.signal[i] = src.signal[i];
}

template <class Exec>
void copy_cells(const Exec& exec, Grid g, ReadCells input, Cells output) {
  exec.each("copy cells", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
    const auto src = input.world(g, w);
    const auto dst = output.world(g, w);
    dst.store(i, src.load(i));
    dst.light[i] = src.light[i];
    dst.dig_progress[i] = src.dig_progress[i];
    if (i < g.n / 8) {
      dst.odor[i] = src.odor[i];
      dst.sound[i] = src.sound[i];
    }
    if (!src.pressure_pa) return;
    dst.pressure_pa[i] = src.pressure_pa[i];
    for (int a = 0; a < 3; ++a) {
      const size_t face = static_cast<size_t>(a) * g.n + i;
      dst.velocity_m_s[face] = src.velocity_m_s[face];
      dst.displacement[face] = src.displacement[face];
    }
    if (i < g.n - g.nx * g.nz) {
      dst.exchange_m_s[i] = src.exchange_m_s[i];
      dst.exchange_displacement[i] = src.exchange_displacement[i];
    }
  });
}

template <bool Continuous, class Exec>
void resolve_batch(const Exec& exec, const Environment& env, ReadFrame input, Actions actions, Frame output,
                   int substeps, const Workspace& ws, continuous::Buffers analog = {}) {
  const auto g = env.grid;
  const auto* motion = actions.motion.data();
  const auto* interaction = actions.interaction.data();
  const auto* signal = actions.signal.data();
  auto* scratch = ws.scratch;
  auto* keys = ws.physics_keys;
  auto* phases = ws.phases;
  copy_cells(exec, g, input.cells, output.cells);
  exec.each("resolve actions", g.worlds, 1, [=] SIM_DEVICE(int w, int) SIM_AGENT_INLINE {
    const auto scene = world(env, output, w);
    const auto before = input.bodies.world(w, env.agents, env.body);
    for (int i = 0; i < env.agents; ++i) copy_body(before, scene.bodies, env.body, i);
    const auto key = input.keys[w];
    const size_t start = static_cast<size_t>(w) * env.agents;
    if (Continuous) {
      continuous::apply(scene, motion, interaction, signal, split(key, 1), scratch + start, analog, start);
    } else {
      apply_actions(scene, motion + start * kMotionWidth, interaction + start, signal + start * env.body.signal_width(),
                    split(key, 1), scratch + start);
    }
    if (phases) phases[w].active = true;
    keys[w] = split(key, 2);
    output.keys[w] = split(key, 0);
    output.tick[w] = static_cast<int32_t>(static_cast<uint32_t>(input.tick[w]) + substeps);
    output.step[w] = static_cast<int32_t>(static_cast<uint32_t>(input.step[w]) + 1);
  });
  if (env.flow) {
    // Two actions can replace air with air of a different density without closing any faces.
    fluid::refresh(exec, Pass{g, output.cells, env.chem, {}, phases},
                   {.previous = input.cells.material, .temperature = input.cells.temp, .compare_density = true});
  }
}

template <class Exec>
void act(const Exec& exec, const Environment& env, ReadFrame input, Actions actions, Frame output, int substeps,
         const Workspace& ws, continuous::Buffers analog = {}) {
  if (analog.before) {
    resolve_batch<true>(exec, env, input, actions, output, substeps, ws, analog);
  } else {
    resolve_batch<false>(exec, env, input, actions, output, substeps, ws);
  }
}

// Capsule contacts precede damage. Old cell replays correct the fractional offset after the cell lift.
template <class Exec>
void update_poses(const Exec& exec, const Environment& env, Frame output, AgentScratch* scratch, float* poses,
                  bool legacy_cells) {
  const int count = env.agents;
  exec.each("settle poses", env.grid.worlds, 1, [=] SIM_DEVICE(int w, int) SIM_AGENT_INLINE {
    const size_t start = static_cast<size_t>(w) * count;
    if (!legacy_cells) {
      capsule::contacts(world(env, output, w), scratch + start, poses + start * kPoseWidth);
      return;
    }
    for (int i = 0; i < count; ++i) {
      const size_t row = start + i;
      float& height = poses[row * kPoseWidth + continuous::Y];
      if (scratch[row].lift) height = 0;
      if (height > 0) output.bodies.grounded[row] = false;
    }
  });
}

template <class Exec>
void step_batch(const Exec& exec, const Environment& env, ReadFrame input, Actions actions, Frame output, int substeps,
                std::span<std::byte> workspace, const StepOptions& options) {
  const auto ws = check_step(env, input, actions, output, substeps, workspace, options);
  if (!env.grid.worlds) return;
  const auto& pose = options.continuous;
  const continuous::Buffers analog{pose.before.empty() ? nullptr : pose.before.data(), pose.after.data(),
                                   pose.effort.empty() ? nullptr : pose.effort.data(), pose.legacy_cells};
  act(exec, env, input, actions, output, substeps, ws, analog);
  auto schedule = env.use_pass_rates ? pass_rates_for_ticks(substeps) : Schedule{};
  schedule.ticks = substeps;
  schedule.residue = options.rate_residue;
  schedule.season_ticks = env.season_ticks;
  if (env.flow) schedule.ops[0] = Operation::Flow;
  const auto* rate_tick = options.rate_tick.empty() ? nullptr : options.rate_tick.data();
  Batch batch{env.grid, output.cells, env.chem, ws.physics_keys, input.tick, rate_tick};
  batch.surface_resistance = !options.heat.outdoor.empty();
  exec.run(batch, schedule, ws.physics);

  auto* scratch = ws.scratch;
  const bool capsules = analog.before && !analog.legacy_cells;
  if (capsules) update_poses(exec, env, output, scratch, analog.after, false);
  if (options.heat.outdoor.empty()) {
    exec.each("settle bodies", env.grid.worlds, 1, [=] SIM_DEVICE(int w, int) {
      const size_t start = static_cast<size_t>(w) * env.agents;
      settle(world(env, output, w), scratch + start, capsules);
    });
  } else {
    heat::run(exec, env, input, output, scratch, capsules, options.heat);
    if (env.flow) {
      // The new gas densities affect pressure, but a temperature change alone must not clear face velocities.
      fluid::refresh(exec, Pass{env.grid, output.cells, env.chem, {}, ws.phases},
                     {.previous = output.cells.material, .temperature = input.cells.temp, .compare_density = true});
    }
  }
  if (analog.before && analog.legacy_cells) update_poses(exec, env, output, scratch, analog.after, true);
}

#undef SIM_AGENT_INLINE

}  // namespace sim::agents
