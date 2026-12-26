#pragma once

#include "agents/buffers.h"
#include "agents/effects.h"
#include "fluids/flow.h"

namespace sim::agents {

template <bool ReadOnly>
SIM_HD WorldView<ReadOnly> world(const Environment& env, const FrameFields<ReadOnly>& frame, int w) {
  return {env.grid,
          frame.cells.world(env.grid, w),
          frame.bodies.world(w, env.agents, env.body),
          env.chem,
          env.tables,
          env.body,
          env.agents};
}

// Pick evenly spaced sites with ties rounded to the even index.
SIM_HD inline int floor_rank(int agent, int agents, int sites) {
  if (agents == 1) return sites / 2;
  const int divisor = agents - 1;
  const int64_t numerator = static_cast<int64_t>(agent) * (sites - 1);
  const int index = static_cast<int>(numerator / divisor);
  const int64_t twice = 2 * (numerator % divisor);
  return index + (twice > divisor || (twice == divisor && (index % 2)));
}

SIM_HD inline bool place_on_floor(const Scene& scene) {
  const auto& g = scene.grid;
  const ReadScene read = scene.read();
  int sites = 0;
  for (int x = 1; x < g.nx - 1; ++x) {
    for (int z = 1; z < g.nz - 1; ++z) sites += effects_detail::passable(read, g.index(x, 1, z));
  }
  if (sites < scene.agents) return false;
  int rank = 0, agent = 0;
  for (int x = 1; x < g.nx - 1; ++x) {
    for (int z = 1; z < g.nz - 1; ++z) {
      if (!effects_detail::passable(read, g.index(x, 1, z))) continue;
      if (rank++ != floor_rank(agent, scene.agents, sites)) continue;
      auto* pos = scene.bodies.pos + 3 * static_cast<size_t>(agent);
      pos[0] = x;
      pos[1] = 1;
      pos[2] = z;
      if (++agent == scene.agents) return true;
    }
  }
  return false;
}

SIM_HD inline bool place(const Scene& scene, const int32_t* spawn) {
  if (!spawn) return place_on_floor(scene);
  for (int i = 0; i < 3 * scene.agents; ++i) {
    const int p = spawn[i];
    if (p < 1 || p >= scene.grid.extent(i % 3) - 1) return false;
    scene.bodies.pos[i] = p;
  }
  return true;
}

SIM_HD inline void initialize(const Scene& scene, bool valid) {
  const auto& b = scene.bodies;
  const auto& cfg = scene.cfg;
  for (int i = 0; i < scene.agents; ++i) {
    if (!valid) {
      for (int a = 0; a < 3; ++a) b.pos[3 * i + a] = 1;
    }
    b.facing[i] = 0;
    b.energy[i] = cfg.initial_energy;
    b.health[i] = cfg.max_health;
    b.body_temp[i] = cfg.initial_temp;
    b.oxygen[i] = 1.f;
    b.alive[i] = valid;
  }
  for (int i = 0; i < scene.agents * cfg.inventory_size; ++i) {
    b.inv_mat[i] = 0;
    b.inv_age[i] = 0;
    b.inv_temp[i] = 0;
    b.inv_has[i] = 0;
    b.inv_burn[i] = 0;
    b.inv_moisture[i] = 0;
  }
  for (int i = 0; i < scene.agents * cfg.signal_width(); ++i) b.signal[i] = 0.f;
  for (int i = 0; i < scene.agents; ++i) b.grounded[i] = grounded(scene.read(), i);
}

template <class Exec>
void reset_batch(const Exec& exec, const Environment& env, Frame frame, const Reset& options,
                 std::span<std::byte> workspace) {
  auto* phases = check_reset(env, frame, options, workspace);
  const auto g = env.grid;
  const auto* mask = options.selected.empty() ? nullptr : options.selected.data();
  const auto* spawn = options.spawn.empty() ? nullptr : options.spawn.data();
  const auto* seeds = options.seeds.empty() ? nullptr : options.seeds.data();
  const auto seed = options.first_seed;
  const auto mode = options.mode;
  if (mode == ResetMode::Fresh) {
    exec.each("reset cells", g.worlds, g.n, [=] SIM_DEVICE(int w, int i) {
      if (mask && !mask[w]) return;
      const auto c = frame.cells.world(g, w);
      const auto m = static_cast<uint8_t>(g.interior(i) ? env.chem.air : env.shell);
      c.store(i, {m, to_bf16(env.chem.start_temp[m]), 0, 0, 0, 0});
      c.light[i] = 0;
      c.dig_progress[i] = 0;
      if (i < g.n / 8) {
        c.odor[i] = 0;
        c.sound[i] = 0;
      }
    });
  }
  exec.each("reset bodies", g.worlds, 1, [=] SIM_DEVICE(int w, int) {
    const bool active = !mask || mask[w];
    if (phases) phases[w].active = active;
    if (!active) return;
    const auto scene = world(env, frame, w);
    const size_t start = static_cast<size_t>(w) * env.agents;
    const bool valid = place(scene, spawn ? spawn + 3 * start : nullptr);
    initialize(scene, valid);
    if (mode != ResetMode::BodiesOnly) frame.tick[w] = 0;
    frame.step[w] = 0;
    frame.keys[w] = split(seeds ? seeds[w] : Key{0, seed + w}, 1);
  });
  if (phases) fluid::refresh(exec, Pass{g, frame.cells, env.chem, {}, phases}, {});
}

}  // namespace sim::agents
