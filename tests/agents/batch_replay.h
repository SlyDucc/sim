#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "agents/environment.h"

namespace replay {

using State = std::vector<std::byte>;
using Trace = std::vector<State>;
inline constexpr int kOriginal[] = {0, 1, 2};

inline sim::Environment environment(uint32_t seed) {
  std::mt19937 random(seed);
  const auto extent = [&]() { return 4 + 2 * static_cast<int>(random() % 4); };
  const int x = extent(), y = extent(), z = extent();
  sim::Environment env{sim::make_grid(x, y, z), 1 + static_cast<int>(random() % 4)};
  // Preserve the larger clay diffusion case at seed 0, step 44.
  if (seed == 0) env.grid = sim::make_grid(12, 10, 12);
  constexpr int kChannels[] = {0, 0, 3, 33, 1, 20, 23, 63};
  env.body.signal_channels = kChannels[(seed ^ (seed >> 4U)) % std::size(kChannels)];
  env.body.inventory_size = 1 + random() % 4;
  env.flow = (seed & 1U) != 0;
  env.use_pass_rates = (seed & 2U) != 0;
  env.body.parallel_actions = (seed & 4U) != 0;
  env.chem.x64_draws = (seed & 8U) != 0;
  env.chem.contract = false;  // CUDA rounds the product before adding.
  return env;
}

struct Inputs {
  std::vector<sim::Key> seeds;
  std::vector<uint8_t> selected, interaction;
  std::vector<float> motion, signal;
  std::vector<int32_t> rates;

  Inputs(const sim::Environment& env, std::span<const int> ids, uint32_t seed, uint32_t turn) {
    constexpr float kMax = std::numeric_limits<float>::max();
    constexpr float kInf = std::numeric_limits<float>::infinity();
    constexpr float kValues[] = {0.f,   -0.f,   1.f,   -1.f,        0.2f,
                                 0.25f, -0.33f, 0.33f, 0.33000004f, -0.33000004f,
                                 kMax,  -kMax,  kInf,  -kInf,       std::numeric_limits<float>::quiet_NaN()};
    for (const int id : ids) {
      std::mt19937 random(seed ^ (id * 0x9e3779b9U) ^ (turn * 0x85ebca6bU));
      seeds.push_back({static_cast<uint32_t>(random()), static_cast<uint32_t>(random())});
      selected.push_back(turn == 0 || (turn + id) % 3 == 0 ? 0xff : 0);
      if (seed % 3) rates.push_back(static_cast<int32_t>(random()));
      const auto value = [&]() {
        const auto x = random();
        return x % 2 ? kValues[(x / 2) % std::size(kValues)] : (static_cast<int>(x % 1025) - 512) * 0.002f;
      };
      for (int agent = 0; agent < env.agents; ++agent) {
        const auto code = random() % 8;
        interaction.push_back(code == 7 ? 255 : code);
        for (int i = 0; i < sim::kMotionWidth; ++i) motion.push_back(value());
        for (int i = 0; i < env.body.signal_width(); ++i) signal.push_back(value());
      }
    }
    // The single-world runs supply the expected effects of sanitized commands.
    if (ids.size() == 1) {
      for (auto* values : {&motion, &signal}) {
        for (auto& x : *values) x = std::isfinite(x) ? std::clamp(x, -1.f, 1.f) : 0.f;
      }
      for (auto& code : interaction) {
        if (code > static_cast<uint8_t>(sim::Interaction::Push)) code = 0;
      }
    }
  }
};

struct Host {
  sim::Environment env;
  State work, next;

  explicit Host(const sim::Environment& config)
      : env(config), work(sim::environment_bytes(env)), next(sim::state_bytes(env)) {}

  void reset(State& state, const Inputs& in, sim::ResetMode mode) {
    sim::reset(env, sim::bind_state(env, state), {.mode = mode, .selected = in.selected, .seeds = in.seeds}, work);
  }

  void step(State& state, const Inputs& in, int ticks) {
    sim::step(env, sim::bind_state(env, state).read(), {in.motion, in.interaction, in.signal},
              sim::bind_state(env, next), ticks, work, {.rate_tick = in.rates});
    state.swap(next);
  }
};

inline void populate(const sim::Environment& env, sim::Frame frame, std::span<const int> ids, uint32_t seed) {
  const auto g = env.grid;
  for (int w = 0; w < g.worlds; ++w) {
    std::mt19937 random(seed ^ (ids[w] * 0x9e3779b9U));
    const auto cells = frame.cells.world(g, w);
    for (int i = 0; i < g.n; ++i) {
      if (!g.interior(i) || g.y(i) == 1 || random() % 3) continue;
      const auto m = static_cast<uint8_t>(random() % env.chem.kinds);
      cells.material[i] = m;
      cells.temp[i] = sim::to_bf16(env.chem.start_temp[m]);
      cells.age[i] = random() % 256;
      cells.charge[i] = static_cast<int8_t>(static_cast<int>(random() % 255) - 127);
      cells.moisture[i] = static_cast<uint8_t>(env.chem.water_capacity[m] * (random() % 256));
    }
    frame.tick[w] = ids[w] == 0 ? std::numeric_limits<int32_t>::max() : static_cast<int32_t>(random());
    frame.step[w] = ids[w] == 1 ? std::numeric_limits<int32_t>::max() : static_cast<int32_t>(random());
  }
  if (env.flow) {
    // The edits above invalidate the hydrostatic pressure from fresh reset.
    State work(sim::workspace_bytes(g, env.chem.kinds, true));
    sim::run_ticks({g, frame.cells, env.chem, frame.keys, frame.tick},
                   {.direct = true, .count = 1, .ops = {sim::Operation::Refresh}}, work);
  }
}

template <class Backend>
Trace run(sim::Environment env, std::span<const int> ids, uint32_t seed, int turns) {
  env.grid.worlds = static_cast<int>(ids.size());
  Backend backend(env);
  State state(sim::state_bytes(env), static_cast<std::byte>(ids.size()));
  backend.reset(state, Inputs(env, ids, seed, 0), sim::ResetMode::Fresh);
  Trace frames{state};
  populate(env, sim::bind_state(env, state), ids, seed);
  constexpr int kTicks[] = {0, 1, 2, 4};
  constexpr sim::ResetMode kModes[] = {sim::ResetMode::BodiesOnly, sim::ResetMode::UseCells, sim::ResetMode::Fresh};
  for (int turn = 0; turn < turns; ++turn) {
    const Inputs inputs(env, ids, seed, turn + 1);
    backend.step(state, inputs, kTicks[turn % std::size(kTicks)]);
    frames.push_back(state);
    if (turn >= 1 && turn <= 3) {
      if (ids.size() > 1 || inputs.selected[0]) backend.reset(state, inputs, kModes[turn - 1]);
      frames.push_back(state);
    }
  }
  return frames;
}

inline void compare(const sim::Environment& env, sim::ReadFrame a, int wa, sim::ReadFrame b, int wb) {
  size_t bytes = 0;
  const auto check = [=, &bytes]<class T>(const char* name, const T* left, const T* right, int size) {
    bytes += size * sizeof(T);
    left += wa * size;
    right += wb * size;
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, uint16_t>) {
      const auto finite = [](T x) {
        if constexpr (std::is_same_v<T, float>) return std::isfinite(x);
        return std::isfinite(sim::from_bf16(x));
      };
      for (int i = 0; i < size; ++i) {
        if (!finite(left[i]) || !finite(right[i])) {
          std::ostringstream why;
          why << "tick " << a.tick[wa] << " " << name << "[" << i << "] is not finite";
          throw std::runtime_error(why.str());
        }
      }
    }
    if (std::memcmp(left, right, size * sizeof(T)) == 0) return;
    for (int i = 0; i < size; ++i) {
      static_assert(sizeof(T) <= sizeof(uint64_t));
      uint64_t x = 0, y = 0;
      std::memcpy(&x, left + i, sizeof(T));
      std::memcpy(&y, right + i, sizeof(T));
      if (x == y) continue;
      std::ostringstream why;
      why << "tick " << a.tick[wa] << " " << name << "[" << i << "] bits 0x" << std::hex << x << " vs 0x" << y;
      throw std::runtime_error(why.str());
    }
  };
  const int n = env.grid.n;
  const int agents = env.agents, slots = agents * env.body.inventory_size;
  check("keys", a.keys, b.keys, 1);
  check("tick", a.tick, b.tick, 1);
  check("step", a.step, b.step, 1);
  check("material", a.cells.material, b.cells.material, n);
  check("temp", a.cells.temp, b.cells.temp, n);
  check("charge", a.cells.charge, b.cells.charge, n);
  check("burn", a.cells.burn, b.cells.burn, n);
  check("age", a.cells.age, b.cells.age, n);
  check("light", a.cells.light, b.cells.light, n);
  check("odor", a.cells.odor, b.cells.odor, n / 8);
  check("sound", a.cells.sound, b.cells.sound, n / 8);
  check("dig_progress", a.cells.dig_progress, b.cells.dig_progress, n);
  check("moisture", a.cells.moisture, b.cells.moisture, n);
  check("pos", a.bodies.pos, b.bodies.pos, 3 * agents);
  check("facing", a.bodies.facing, b.bodies.facing, agents);
  check("energy", a.bodies.energy, b.bodies.energy, agents);
  check("health", a.bodies.health, b.bodies.health, agents);
  check("body_temp", a.bodies.body_temp, b.bodies.body_temp, agents);
  check("grounded", a.bodies.grounded, b.bodies.grounded, agents);
  check("alive", a.bodies.alive, b.bodies.alive, agents);
  check("signal", a.bodies.signal, b.bodies.signal, agents * env.body.signal_width());
  check("oxygen", a.bodies.oxygen, b.bodies.oxygen, agents);
  check("inv_mat", a.bodies.inv_mat, b.bodies.inv_mat, slots);
  check("inv_temp", a.bodies.inv_temp, b.bodies.inv_temp, slots);
  check("inv_age", a.bodies.inv_age, b.bodies.inv_age, slots);
  check("inv_burn", a.bodies.inv_burn, b.bodies.inv_burn, slots);
  check("inv_has", a.bodies.inv_has, b.bodies.inv_has, slots);
  check("inv_moisture", a.bodies.inv_moisture, b.bodies.inv_moisture, slots);
  if (env.flow) {
    const int vertical = n - env.grid.nx * env.grid.nz;
    check("pressure_pa", a.cells.pressure_pa, b.cells.pressure_pa, n);
    check("velocity_m_s", a.cells.velocity_m_s, b.cells.velocity_m_s, 3 * n);
    check("displacement", a.cells.displacement, b.cells.displacement, 3 * n);
    check("exchange_m_s", a.cells.exchange_m_s, b.cells.exchange_m_s, vertical);
    check("exchange_displacement", a.cells.exchange_displacement, b.cells.exchange_displacement, vertical);
  }
  if (bytes * env.grid.worlds != sim::state_bytes(env)) throw std::runtime_error("incomplete replay field list");
}

inline void match(sim::Environment env, Trace& reference, Trace& trial, std::span<const int> ids, const char* label) {
  if (reference.size() != trial.size()) throw std::runtime_error("replay length changed");
  auto batch = env;
  env.grid.worlds = std::size(kOriginal);
  batch.grid.worlds = static_cast<int>(ids.size());
  for (size_t t = 0; t < reference.size(); ++t) {
    const auto expected = sim::bind_state(env, reference[t]).read();
    const auto actual = sim::bind_state(batch, trial[t]).read();
    for (int w = 0; w < batch.grid.worlds; ++w) {
      try {
        compare(env, expected, ids[w], actual, w);
      } catch (const std::exception&) {
        std::cerr << label << " world " << ids[w] << ", row " << w << " of " << ids.size() << ", frame " << t << ", ";
        throw;
      }
    }
  }
}

template <class Backend>
void verify(uint32_t seed, int turns) {
  const auto env = environment(seed);
  auto original = run<Backend>(env, kOriginal, seed, turns);
  for (auto ids : {std::initializer_list<int>{0}, {1}, {2}, {2, 0, 1}, {2, 0, 1, 2}, {1, 0}}) {
    auto trial = run<Backend>(env, ids, seed, turns);
    match(env, original, trial, ids, "batch vs replay");
  }
  if constexpr (!std::is_same_v<Backend, Host>) {
    auto host = run<Host>(env, kOriginal, seed, turns);
    match(env, host, original, kOriginal, "CPU vs CUDA");
  }
}

template <class T>
T number(const char* value, T minimum) {
  T result{};
  const auto end = value + std::strlen(value);
  const auto [next, error] = std::from_chars(value, end, result);
  if (error != std::errc{} || next != end || result < minimum) throw std::invalid_argument("invalid replay argument");
  return result;
}

template <class Backend>
int run_tests(int argc, char** argv) {
  uint32_t seed = 0;
  try {
    const int count = argc > 1 ? number(argv[1], 1) : 4;
    seed = argc > 2 ? number(argv[2], uint32_t{0}) : 0;
    const int turns = argc > 3 ? number(argv[3], 1) : 5;
    if (argc > 4) throw std::invalid_argument("expected [count [first_seed [turns]]]");
    for (int i = 0; i < count; ++i, ++seed) verify<Backend>(seed, turns);
    std::cout << "Matched " << count << " configurations with " << turns << " steps each\n";
  } catch (const std::exception& error) {
    std::cerr << "seed " << seed << ", " << error.what() << '\n';
    return 1;
  }
  return 0;
}
}  // namespace replay
