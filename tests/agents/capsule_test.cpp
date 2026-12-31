// Exercise the continuous body through public steps, including contacts on opposite sides of a cell boundary.
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "agents/environment.h"

namespace {

void check(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}

void close(float got, float expected, const char* why) {
  if (!(std::abs(got - expected) < 2.e-6f)) throw std::runtime_error(why);
}

struct World {
  sim::Environment env{sim::make_grid(8, 8, 8), 2};
  std::vector<std::byte> input, output, scratch;
  sim::Frame in, out;
  std::array<float, size_t{2} * sim::kPoseWidth> before{}, after{};
  std::array<float, size_t{2} * sim::kMotionWidth> motion{};
  std::array<uint8_t, 2> actions{};
  std::array<float, 2> signals{};

  World()
      : input(sim::state_bytes(env)),
        output(input.size()),
        scratch(sim::environment_bytes(env)),
        in(sim::bind_state(env, input)),
        out(sim::bind_state(env, output)) {
    sim::reset(env, in, {}, scratch);
    for (int j = 0; j < env.grid.n; ++j) {
      if (env.grid.interior(j)) in.cells.material[j] = env.chem.air;
    }
    put(0, 2, 1, 2);
    in.bodies.alive[1] = false;
  }

  void put(size_t i, int x, int y, int z, float dx = 0, float dy = 0, float dz = 0) {
    in.bodies.pos[3 * i] = x;
    in.bodies.pos[3 * i + 1] = y;
    in.bodies.pos[3 * i + 2] = z;
    in.bodies.facing[i] = 0;
    in.bodies.alive[i] = true;
    before[sim::kPoseWidth * i] = dx;
    before[sim::kPoseWidth * i + 1] = dy;
    before[sim::kPoseWidth * i + 2] = dz;
  }

  void fill(int x, int y, int z) { in.cells.material[env.grid.index(x, y, z)] = env.shell; }

  void run() {
    sim::step(env, in.read(), {motion, actions, signals}, out, 0, scratch, {.continuous = {before, after}});
  }

  float at(size_t i, size_t axis) const { return out.bodies.pos[3 * i + axis] + after[sim::kPoseWidth * i + axis]; }
};

void walls_and_corners() {
  World w;
  w.fill(3, 1, 2);
  w.motion[sim::kForward] = 1;
  w.run();
  close(w.at(0, 0), 2.15f, "body entered wall");
  close(w.after[3], 0.15f, "velocity ignored contact");
  const auto& cfg = w.env.body;
  close(w.out.bodies.energy[0], cfg.initial_energy - (cfg.life_cost + cfg.move_cost * 0.15f), "wrong wall cost");
  w.motion[sim::kStrafe] = 0.5f;
  w.run();
  close(w.at(0, 0), 2.15f, "sliding through wall");
  close(w.at(0, 2), 2 + 0.5f / std::sqrt(1.25f), "lost tangential motion");
  w.fill(2, 1, 3);
  w.run();
  close(w.at(0, 0), 2.15f, "squeezed through x wall");
  close(w.at(0, 2), 2.15f, "squeezed through z wall");

  World corner;
  corner.fill(3, 1, 3);
  corner.motion[sim::kForward] = corner.motion[sim::kStrafe] = 1;
  corner.run();
  const float stop = 2.5f - sim::kBodyRadius / std::sqrt(2.f);
  close(corner.at(0, 0), stop, "wrong round corner distance");
  close(corner.at(0, 2), stop, "asymmetric corner");
  corner.put(0, 2, 1, 3, 0.1f, 0, -0.25f);
  corner.motion[sim::kStrafe] = -1;
  corner.run();
  check(corner.at(0, 0) <= 2.15f + 1.e-6f, "cut across a corner between clear endpoints");

  corner.put(0, 4, 1, 2, 0.41043f, 0, 0.080155f);
  corner.motion[sim::kForward] = -0.932947f;
  corner.motion[sim::kStrafe] = 0.338497f;
  corner.run();
  check(corner.at(0, 0) < 3.75f && corner.at(0, 2) < 2.25f, "a glancing impact stuck on the corner");
}

void neighbors() {
  World w;
  w.put(1, 3, 1, 2, -0.2f);
  w.motion[sim::kForward] = 1;
  w.run();
  close(w.at(0, 0), 2.1f, "ignored stationary neighbor's offset");
  close(w.at(1, 0) - w.at(0, 0), 2 * sim::kBodyRadius, "bodies overlap");
  w.put(1, 4, 1, 2);
  w.motion[sim::kMotionWidth + sim::kForward] = -1;
  for (int seed = 0; seed < 12; ++seed) {
    w.in.keys[0] = {0, static_cast<uint32_t>(seed)};
    w.run();
    close(w.at(1, 0) - w.at(0, 0), 2 * sim::kBodyRadius, "ignored earlier motion in seeded order");
  }
  w.in.bodies.alive[1] = false;
  w.run();
  close(w.at(0, 0), 3.f, "dead body blocks motion");
}

void landing() {
  World w;
  // The lower agent tries to cross the cell edge at the same step as its neighbor falls.
  w.put(0, 2, 1, 3, 0.112653f, 0, -0.055f);
  w.put(1, 2, 2, 3, 0.043707f, 0, -0.462312f);
  w.motion[sim::kStrafe] = -0.455379f;
  bool crossed = false, stopped = false;
  for (int seed = 0; seed < 12; ++seed) {
    w.in.keys[0] = {0, static_cast<uint32_t>(seed)};
    w.run();
    const float dx = w.at(1, 0) - w.at(0, 0), dz = w.at(1, 2) - w.at(0, 2);
    const float gap = w.at(1, 1) - w.at(0, 1) - 0.2f;
    check(dx * dx + gap * gap + dz * dz >= 0.49f - 2.e-6f, "fall entered adjacent body");
    if (w.out.bodies.pos[2] != w.out.bodies.pos[5]) {
      crossed = true;
      close(gap, std::sqrt(0.49f - dx * dx - dz * dz), "missed curved landing");
      check(w.out.bodies.grounded[1], "not supported by neighbor");
    } else {
      stopped = true;
    }
  }
  check(crossed && stopped, "did not exercise both movement orders");
  w.motion.fill(0);
  w.put(0, 2, 1, 2);
  w.put(1, 2, 2, 2);
  w.run();
  close(w.at(1, 1) - w.at(0, 1), sim::kBodyHeight, "aligned bodies should touch tip to tip");
}

void rounded_ends() {
  World w;
  w.put(0, 2, 2, 2, 0.2f);
  w.fill(3, 1, 2);
  w.run();
  const float inset = 0.35f - std::sqrt(0.35f * 0.35f - 0.3f * 0.3f);
  close(w.at(0, 1), 2.f - inset, "flat bottom at the ledge");
  check(w.out.bodies.grounded[0], "rim support not reported");
  w.put(0, 2, 2, 2, 0.2f, -inset);
  w.motion[sim::kForward] = 0.5f;
  w.run();
  close(w.at(0, 0), 2.7f, "caught on the supporting ledge");
  close(w.at(0, 1), 2.f, "did not regain level ground");
  w.put(0, 3, 2, 2, -0.3f);
  w.motion[sim::kForward] = -0.5f;
  w.run();
  close(w.at(0, 1), 2.f - inset, "walk did not follow the curved edge");
  check(w.out.bodies.grounded[0], "lost contact while moving around the rim");
  w.motion.fill(0);
  w.put(0, 2, 2, 2, 0.15f);
  w.run();
  close(w.at(0, 1), 1.f, "hung on a tangent edge");

  World ceiling;
  ceiling.put(0, 2, 1, 2, 0.2f);
  ceiling.fill(3, 2, 2);
  ceiling.motion[sim::kJump] = 1;
  ceiling.run();
  close(ceiling.at(0, 1), 2.f - sim::kBodyHeight + inset, "flat top under the ceiling edge");
}

void jumps() {
  World w;
  w.fill(3, 1, 2);
  w.motion[sim::kJump] = w.motion[sim::kForward] = 1;
  w.run();
  close(w.at(0, 0), 3.f, "failed to advance over step");
  close(w.at(0, 1), 2.f, "failed to climb");
  check(w.out.bodies.grounded[0], "climb should finish supported");
  w.fill(2, 2, 2);
  w.run();
  close(w.at(0, 1), 2 - sim::kBodyHeight, "head crossed ceiling");
  close(w.at(0, 0), 2.f, "climbed through ceiling");
  w.put(0, 1, 1, 1);
  w.motion[sim::kJump] = 0;
  w.motion[sim::kForward] = -1;
  w.run();
  close(w.at(0, 0), 0.85f, "crossed shell");
}

void construction() {
  World w;
  w.actions[0] = static_cast<uint8_t>(sim::Interaction::Place);
  w.in.bodies.inv_mat[0] = sim::material_id("clay");
  w.in.bodies.inv_has[0] = true;
  w.put(1, 4, 1, 2, -0.2f);
  w.run();
  check(w.out.bodies.inv_has[0], "placed in another body's rim");
  w.in.bodies.alive[1] = false;
  w.put(0, 2, 1, 2, 0.2f);
  w.run();
  check(w.out.bodies.inv_has[0], "placed in own rim");
  w.put(0, 2, 1, 2, 0.15f);
  w.run();
  check(!w.out.bodies.inv_has[0], "blocked valid placement at tangency");
}

}  // namespace

int main() {
  try {
    walls_and_corners();
    neighbors();
    landing();
    rounded_ends();
    jumps();
    construction();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
