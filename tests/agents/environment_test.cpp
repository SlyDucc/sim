// Check the public environment interface with discrete and continuous commands.
#include "agents/environment.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "push_pressure.h"

namespace {

void check(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}

template <class Fn>
void rejects(Fn fn) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("invalid argument accepted");
}

static_assert(!std::is_assignable_v<decltype(*sim::ReadCells{}.material), uint8_t>);
static_assert(!std::is_assignable_v<decltype(*sim::ReadBodies{}.health), float>);
static_assert(!std::is_convertible_v<sim::ReadFrame, sim::Frame>);
static_assert(sim::kTurn == 0 && sim::kForward == 1 && sim::kStrafe == 2 && sim::kJump == 3 && sim::kPitch == 4 &&
              sim::kYaw == 5 && sim::kMotionWidth == 6);

struct Fixture {
  sim::Environment env;
  std::vector<std::byte> current, next, work;
  sim::Frame in, out;
  std::vector<uint8_t> interaction;
  std::vector<float> motion, signal;

  explicit Fixture(const sim::Environment& config)
      : env(config),
        current(sim::state_bytes(env), std::byte{0xa5}),
        next(current.size(), std::byte{0x5a}),
        work(sim::environment_bytes(env)),
        in(sim::bind_state(env, current)),
        out(sim::bind_state(env, next)),
        interaction(static_cast<size_t>(env.grid.worlds) * env.agents),
        motion(interaction.size() * sim::kMotionWidth),
        signal(interaction.size() * env.body.signal_width()) {
    sim::reset(env, in, {}, work);
    sim::reset(env, out, {}, work);
    check(current == next, "reset left uninitialized bytes");
  }

  sim::Actions actions() const { return {motion, interaction, signal}; }

  void run(int substeps, const sim::StepOptions& options = {}) {
    sim::step(env, in.read(), actions(), out, substeps, work, options);
  }
};

void test_continuous() {
  Fixture f({sim::make_grid(6, 8, 6), 1});
  f.in.bodies.pos[0] = f.in.bodies.pos[2] = 1;
  std::array<float, sim::kPoseWidth> pose{}, after{};
  sim::StepOptions options{.continuous = {pose, after}};
  const auto& b = f.out.bodies;
  f.motion[sim::kForward] = 0.25f;
  f.run(0, options);
  check(b.pos[0] == 1 && after[0] == 0.25f && after[3] == 0.25f, "fractional step was rounded");
  const auto& cfg = f.env.body;
  const float expected = cfg.initial_energy - (cfg.life_cost + cfg.move_cost / 4);
  check(b.energy[0] == expected, "wrong fractional cost");
  pose = after;
  f.run(0, options);
  check(b.pos[0] == 2 && after[0] == -0.5f, "lost fractional displacement");
  f.in.cells.material[f.env.grid.index(2, 1, 1)] = f.env.shell;
  options.continuous.legacy_cells = true;
  f.run(0, options);
  check(b.pos[0] == 1 && after[3] == 0 && after[0] == pose[0], "legacy replay crossed a blocked face");
  options.continuous.legacy_cells = false;
  f.in.cells.material[f.env.grid.index(2, 1, 1)] = f.env.chem.air;
  pose.fill(0);
  f.motion[sim::kTurn] = 0.5f;
  f.motion[sim::kForward] = 0.5f;
  f.run(0, options);
  check(b.facing[0] == 1 && after[6] == -0.5f && std::abs(after[0] - 0.35355339f) < 1.e-6f &&
            std::abs(after[0] - after[2]) < 1.e-6f,
        "turn did not rotate velocity");
  f.motion[sim::kTurn] = f.motion[sim::kForward] = 0;
  f.motion[sim::kJump] = 0.25f;
  f.run(0, options);
  check(after[1] == 0.25f && !b.grounded[0], "partial jump");
  pose = after;
  f.run(0, options);
  check(after[1] == 0 && b.grounded[0], "did not land");
  rejects([&] { f.run(0, {.continuous = {pose, pose}}); });
  rejects([&] { f.run(0, {.continuous = {pose, {}}}); });
  rejects([&] { f.run(0, {.continuous = {pose, after, pose}}); });
}

void test_effort() {
  Fixture f({sim::make_grid(6, 8, 6), 1});
  f.in.bodies.pos[0] = f.in.bodies.pos[2] = 1;
  const int target = f.env.grid.index(2, 1, 1);
  const auto mat = sim::material_id("sand");
  f.in.cells.material[target] = mat;
  f.interaction[0] = static_cast<uint8_t>(sim::Interaction::Dig);
  std::array<float, sim::kPoseWidth> pose{}, after{};
  float effort = 0.5f;
  sim::StepOptions options{.continuous = {pose, after, {&effort, 1}}};
  f.run(0, options);
  check(after[9] == 0.5f && f.out.cells.dig_progress[target] == 0 && f.out.cells.material[target] == mat,
        "fractional work broke the material");
  pose = after;
  f.motion[sim::kYaw] = 1.f;
  f.run(0, options);
  check(after[9] == 0, "kept digging progress after a miss");
  f.motion[sim::kYaw] = 0.f;
  f.run(0, options);
  check(after[9] == 0 && (f.out.cells.dig_progress[target] == 1 || f.out.cells.material[target] != mat),
        "successive fractional digs did not complete a stroke");
}

void test_resets(bool flow) {
  sim::Environment env{sim::make_grid(6, 8, 6, 3), 3};
  env.flow = flow;
  env.body.inventory_size = 3;
  env.body.signal_channels = 3;
  Fixture f(env);
  const auto& frame = f.in;
  for (int w = 0; w < env.grid.worlds; ++w) {
    const auto c = frame.cells.world(env.grid, w);
    for (int i = 0; i < env.grid.n; ++i) {
      const auto m = env.grid.interior(i) ? env.chem.air : env.shell;
      check(c.material[i] == m && c.temp[i] == sim::to_bf16(env.chem.start_temp[m]), "invalid initial cell");
      if (flow) check(std::isfinite(c.pressure_pa[i]), "invalid initial pressure");
    }
    const auto b = frame.bodies.world(w, env.agents, env.body);
    check(b.pos[0] == 1 && b.pos[2] == 1 && b.pos[3] == 3 && b.pos[5] == 1 && b.pos[6] == 4 && b.pos[8] == 4,
          "unexpected default positions");
    for (int i = 0; i < env.agents; ++i) check(b.alive[i] && b.grounded[i], "invalid initial body");
  }
  const auto original = f.current;
  frame.bodies.energy[3] = 1;
  frame.bodies.inv_has[10] = 1;
  frame.bodies.signal[10] = -1;
  frame.bodies.alive[3] = 0;
  frame.tick[1] = 123;
  frame.step[1] = 456;
  const int cell = env.grid.n + env.grid.index(3, 2, 3);
  frame.cells.material[cell] = sim::material_id("water");
  if (flow) frame.cells.velocity_m_s[3 * static_cast<size_t>(env.grid.n)] = 7;
  constexpr uint8_t kMiddle[] = {0, 1, 0};
  const auto changed = f.current;
  constexpr uint8_t kOutside[] = {1, 0, 1};
  sim::reset(env, frame, {.selected = kOutside}, f.work);
  check(f.current == changed, "reset modified an unselected world");
  sim::reset(env, frame, {.mode = sim::ResetMode::BodiesOnly, .selected = kMiddle}, {});
  check(frame.tick[1] == 123 && frame.step[1] == 0 && frame.cells.material[cell] == sim::material_id("water") &&
            frame.bodies.alive[3] && frame.bodies.energy[3] == env.body.initial_energy && !frame.bodies.inv_has[10] &&
            frame.bodies.signal[10] == 0,
        "body reset changed grid, clock or retained carry");
  constexpr sim::Key kSeeds[] = {{0, 0}, {0, 1}, {0, 2}};
  std::vector<std::byte> scratch(sim::reset_bytes(env));
  sim::reset(env, frame, {.first_seed = 19, .selected = kMiddle, .seeds = kSeeds}, scratch);
  check(f.current == original, "fresh reset did not restore selected world");

  std::vector<int32_t> spawn(27, 2);
  spawn[0] = std::numeric_limits<int>::min();
  spawn[26] = env.grid.nz;
  sim::reset(env, frame, {.spawn = spawn}, f.work);
  for (int i = 0; i < 9; ++i) {
    const bool valid = i / 3 == 1;
    check(frame.bodies.alive[i] == valid, "invalid spawn left a live body");
    for (int a = 0; a < 3; ++a) check(frame.bodies.pos[3 * i + a] == (valid ? 2 : 1), "unsafe spawn position");
  }
  std::fill_n(frame.cells.material, env.grid.n, static_cast<uint8_t>(env.shell));
  sim::reset(env, frame, {.mode = sim::ResetMode::UseCells}, {});
  for (int i = 0; i < 9; ++i) check(frame.bodies.alive[i] == (i >= 3), "blocked floor accepted");
}

void test_transitions(int channels, bool flow) {
  sim::Environment env{sim::make_grid(8, 6, 8, 2), 4};
  env.body.signal_channels = channels;
  env.flow = flow;
  Fixture f(env);
  const auto g = env.grid;
  std::fill_n(f.in.bodies.alive, env.agents, 0);
  const auto sand = sim::material_id("sand");
  f.in.cells.material[g.index(3, 4, 3)] = sand;
  constexpr float kMax = std::numeric_limits<float>::max();
  constexpr float kInf = std::numeric_limits<float>::infinity();
  constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  constexpr float kValues[] = {kNaN, kMax, -kMax, kInf, -kInf, -1.1f, kInf, 0.5f, -1.f};
  for (size_t i = 0; i < f.motion.size(); ++i) f.motion[i] = kValues[i % std::size(kValues)];
  for (size_t i = 0; i < f.signal.size(); ++i) f.signal[i] = kValues[i % std::size(kValues)];
  f.interaction = {5, 4, 3, 2, 255, 6, 1, 0};
  const auto before = f.current;
  constexpr int32_t kRates[] = {3, 8};
  f.run(3, {.rate_tick = kRates});
  check(f.current == before, "step mutated input");
  check(f.out.step[1] == 1 && f.out.tick[0] == 3, "wrong clocks");
  check(std::count(f.out.cells.material, f.out.cells.material + g.n, sand) == 1, "sand not conserved");
  for (size_t i = 0; i < f.interaction.size(); ++i) {
    const auto& b = f.out.bodies;
    check(b.alive[i] == (i >= 4), "wrong body survival");
    check(b.energy[i] >= 0 && b.energy[i] <= env.body.max_energy && b.health[i] >= 0 &&
              b.health[i] <= env.body.max_health && b.oxygen[i] >= 0 && b.oxygen[i] <= 1 &&
              std::isfinite(b.body_temp[i]),
          "invalid body state");
    check(g.interior(g.index(b.pos[3 * i], b.pos[3 * i + 1], b.pos[3 * i + 2])), "body left grid");
    for (int j = 0; j < env.body.signal_width(); ++j) {
      const float value = b.signal[i * env.body.signal_width() + j];
      check(std::abs(value) <= 1 && ((channels && b.alive[i]) || value == 0), "invalid body signal");
    }
  }
  const auto result = f.next;
  for (auto values : {std::span(f.motion), std::span(f.signal)}) {
    for (auto& x : values) x = std::isfinite(x) ? std::clamp(x, -1.f, 1.f) : 0.f;
  }
  for (auto& code : f.interaction) {
    if (code > static_cast<uint8_t>(sim::Interaction::Push)) code = 0;
  }
  std::fill(f.next.begin(), f.next.end(), std::byte{0x55});
  f.run(3, {.rate_tick = kRates});
  check(f.next == result, "sanitization or complete output failed");
}

void test_zero_ticks(bool flow) {
  sim::Environment env{sim::make_grid(6, 6, 6, 2), 2};
  env.flow = flow;
  env.body.signal_channels = 2;
  Fixture f(env);
  f.in.step[0] = std::numeric_limits<int32_t>::max();
  f.in.tick[1] = 123;
  f.in.bodies.health[1] = 4;
  f.in.bodies.energy[1] = 0;
  f.in.bodies.facing[3] = 2;
  const auto fruit = env.grid.n + env.grid.index(2, 1, 1);
  const auto sand = env.grid.n + env.grid.index(3, 1, 4);
  f.in.cells.material[fruit] = sim::material_id("fruit");
  f.in.cells.material[sand] = sim::material_id("sand");
  f.motion[sim::kForward] = 1;
  f.motion[sim::kMotionWidth + sim::kTurn] = -1;
  f.interaction[2] = static_cast<uint8_t>(sim::Interaction::Eat);
  f.interaction[3] = static_cast<uint8_t>(sim::Interaction::PickUp);
  f.signal[7] = -0.75f;
  f.run(0);
  check(f.out.tick[0] == 0 && f.out.tick[1] == 123 && f.out.step[0] == std::numeric_limits<int32_t>::min() &&
            f.out.step[1] == 1,
        "zero ticks advanced physics or missed a step");
  check(f.out.keys[0].a != f.in.keys[0].a || f.out.keys[0].b != f.in.keys[0].b, "action key did not advance");
  const auto& b = f.out.bodies;
  check(b.pos[0] == 2 && b.energy[0] == 99.4f && b.facing[1] == 3 && !b.alive[1] && b.health[1] == 0,
        "movement or settlement missing");
  check(b.energy[2] == env.body.max_energy && f.out.cells.material[fruit] == env.chem.air, "meal missing");
  check(b.inv_has[3] && b.inv_mat[3] == sim::material_id("sand") && f.out.cells.material[sand] == env.chem.air &&
            b.signal[7] == -0.75f,
        "wrong inventory or signal row");
}

void test_last_bite() {
  const auto g = sim::make_grid(6, 6, 6, 2);
  Fixture f({g, 1});
  const int site = g.index(3, 1, 2);
  f.in.keys[1] = f.in.keys[0];
  for (int w = 0; w < g.worlds; ++w) {
    auto body = f.in.bodies.world(w, 1, f.env.body);
    body.pos[0] = body.pos[2] = 2;
    body.facing[0] = 0;
    const auto cells = f.in.cells.world(g, w);
    cells.material[site] = sim::material_id("fruit");
    cells.age[site] = 79;
  }
  f.interaction[1] = static_cast<uint8_t>(sim::Interaction::Eat);
  f.run(1);
  check(f.out.cells.material[site] == sim::material_id("seed"), "uneaten fruit left no seed");
  check(f.out.cells.material[site + g.n] == f.env.chem.air, "eaten fruit left material behind");
  check(f.out.bodies.energy[1] > f.out.bodies.energy[0], "agent missed the last bite");
}

void test_push_pressure() {
  sim::Environment env{sim::make_grid(8, 6, 6, 3), 3};
  env.flow = true;
  Fixture f(env);
  sim::test::prepare_pushes(env, f.in, f.motion, f.interaction);
  f.run(0);
  sim::test::check_pushes(env, f.out.cells.read());
}

void test_push(bool flow) {
  sim::Environment env{sim::make_grid(6, 6, 6, 2), 2};
  env.flow = flow;
  Fixture f(env);
  const int target = env.grid.index(2, 1, 1);
  const int beyond = env.grid.index(3, 1, 1);
  const auto wood = sim::material_id("wood");
  const auto air = sim::material_id("air");
  for (int w = 0; w < env.grid.worlds; ++w) {
    const auto c = f.in.cells.world(env.grid, w);
    c.store(target, {wood, sim::to_bf16(360), 5, 7, 21, 19});
    c.store(beyond, {air, sim::to_bf16(12), -3, 0, 47, 0});
    c.dig_progress[target] = 2;
    c.dig_progress[beyond] = 1;
    c.light[target] = sim::to_bf16(1);
    f.interaction[static_cast<size_t>(w) * env.agents] = static_cast<uint8_t>(sim::Interaction::Push);
  }
  f.in.cells.material[env.grid.n + beyond] = sim::material_id("rock");
  f.run(0);

  const auto c = f.out.cells;
  check(c.material[beyond] == wood && c.temp[beyond] == sim::to_bf16(360) && c.charge[beyond] == 5 &&
            c.burn[beyond] == 7 && c.age[beyond] == 21 && c.moisture[beyond] == 19,
        "push lost part of the wood parcel");
  check(c.material[target] == air && c.temp[target] == sim::to_bf16(12) && c.charge[target] == -3 &&
            c.burn[target] == 0 && c.age[target] == 47 && c.moisture[target] == 0,
        "push lost the displaced air parcel");
  check(!c.dig_progress[target] && !c.dig_progress[beyond] && c.light[target] == sim::to_bf16(1) && !c.light[beyond],
        "push moved a site field");
  const auto blocked = c.world(env.grid, 1);
  check(blocked.material[target] == wood && blocked.dig_progress[target] == 2 &&
            blocked.material[beyond] == sim::material_id("rock") && blocked.dig_progress[beyond] == 1,
        "blocked push changed a cell");
}

void test_rejections() {
  sim::Environment env{sim::make_grid(4, 4, 4), 1};
  Fixture f(env);
  const auto before = f.current;
  const auto after = f.next;
  rejects([&] { f.run(-1); });
  rejects([&] { sim::step(env, f.in.read(), f.actions(), f.in, 1, f.work); });
  rejects([&] { sim::step(env, f.in.read(), f.actions(), f.out, 1, {}); });
  rejects([&] { sim::bind_state(env, std::span(f.current).first(f.current.size() - 1)); });
  std::vector<std::byte> unaligned(f.current.size() + 1);
  rejects([&] { sim::bind_state(env, std::span(unaligned).subspan(1)); });
  const auto reject_actions = [&](sim::Actions actions) {
    rejects([&] { sim::step(env, f.in.read(), actions, f.out, 1, f.work); });
  };
  reject_actions({std::span(f.motion).subspan(1), f.interaction, f.signal});
  reject_actions({f.motion, {}, f.signal});
  reject_actions({f.motion, f.interaction, {}});
  reject_actions({f.motion, f.interaction, f.motion});
  reject_actions({f.motion, {f.out.bodies.alive, 1}, f.signal});
  reject_actions({f.motion, f.interaction, {f.out.bodies.energy, 1}});
  rejects([&] { f.run(1, {.rate_tick = {f.out.tick, 1}}); });
  rejects([&] { sim::reset(env, f.in, {.selected = {f.in.bodies.alive, 1}}, {}); });
  rejects([&] { sim::reset(env, f.in, {.spawn = {f.in.bodies.pos, 3}}, {}); });
  rejects([&] { sim::reset(env, f.in, {.mode = static_cast<sim::ResetMode>(3)}, {}); });
  check(f.current == before && f.next == after, "validation wrote a frame");
  env.body.initial_energy = std::numeric_limits<float>::quiet_NaN();
  rejects([&] { sim::state_bytes(env); });
}

void test_season_clock() {
  const auto grid = sim::make_grid(16, 8, 8, 2);
  Fixture f({.grid = grid, .agents = 1, .season_ticks = 512});
  f.in.tick[0] = 128;
  f.in.tick[1] = 384;
  constexpr int32_t kRates[] = {0, 0};
  f.run(1, {.rate_tick = kRates});
  const int i = grid.index(4, 2, 1);
  check(sim::from_bf16(f.out.cells.light[i]) == 0.25f && sim::from_bf16(f.out.cells.light[i + grid.n]) == 1.f,
        "the pass-rate clock replaced the world clock in the seasonal schedule");
  f.env.season_ticks = -1;
  rejects([&] { f.run(1); });
}

void test_dimensions() {
  constexpr int kLimit = std::numeric_limits<int>::max();
  sim::Environment env{sim::make_grid(4, 4, 4), 2};
  env.body.signal_channels = -1;
  rejects([&] { sim::state_bytes(env); });
  env.body.signal_channels = kLimit / 2 + 1;
  rejects([&] { sim::state_bytes(env); });
  env.body.signal_channels = kLimit / 2;
  env.body.inventory_size = kLimit / 2 + 1;
  rejects([&] { sim::state_bytes(env); });
  env.body.inventory_size = kLimit / 2;
  check(sim::state_bytes(env) > static_cast<size_t>(kLimit), "wide body fields truncated");
  env.body = {};
  env.agents = kLimit / 3 + 1;
  rejects([&] { sim::state_bytes(env); });
  env.agents = kLimit / 3;
  check(sim::state_bytes(env) > static_cast<size_t>(kLimit), "position count truncated");

  Fixture crowded({sim::make_grid(4, 4, 4), 5});
  for (int i = 0; i < 5; ++i) check(!crowded.in.bodies.alive[i], "too few floor sites");
  Fixture empty({sim::make_grid(4, 4, 4, 0), 1});
  empty.run(1);
  check(empty.current.empty() && empty.next.empty() && empty.work.empty(), "empty batch allocated storage");
}

}  // namespace

int main() {
  try {
    test_continuous();
    test_effort();
    test_last_bite();
    test_push_pressure();
    test_rejections();
    test_dimensions();
    test_season_clock();
    for (const bool flow : {false, true}) {
      test_resets(flow);
      test_zero_ticks(flow);
      test_push(flow);
      for (const int channels : {0, 1, 3}) test_transitions(channels, flow);
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
