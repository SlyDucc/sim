// Check the public thermal step for bodies that share a fluid cell, including separated capsule centers.
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "agents/environment.h"
#include "chemistry/temperature.h"

namespace {

void check(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}

template <int N>
struct Group {
  sim::Environment env{sim::make_grid(12, 8, 10), N};
  std::vector<std::byte> a, b, work;
  sim::Frame start, end;
  std::array<float, size_t{N} * sim::kMotionWidth> motion{};
  std::array<uint8_t, N> codes{};
  std::array<float, N> signal{}, effort{}, cost{};
  std::array<float, size_t{N} * sim::kPoseWidth> pose{}, result{};
  std::array<float, size_t{N} * sim::kHeatWidth> readings{};
  std::array<float, 1> air{-28.f};
  std::array<int32_t, 1> wind{};
  sim::ThermalConfig model{.reach = 3, .loss_response = true, .simultaneous = true, .max_active = .15f};

  Group()
      : a(sim::state_bytes(env)),
        b(a.size()),
        work(sim::environment_bytes(env)),
        start(sim::bind_state(env, a)),
        end(sim::bind_state(env, b)) {
    sim::reset(env, start, {}, work);
    const int32_t p[]{5, 1, 5};
    for (size_t i = 0; i < N; ++i) std::copy_n(p, 3, start.bodies.pos + 3 * i);
    std::fill_n(start.cells.temp, env.grid.n, sim::to_bf16(air[0]));
  }

  void step(bool capsules = false, bool report = true) {
    sim::StepOptions options{.heat = {air, wind, {}, model, effort}};
    if (capsules) options.continuous = {pose, result};
    if (report) {
      options.heat.readings = readings;
      options.heat.active_cost = cost;
    }
    sim::step(env, start.read(), {motion, codes, signal}, end, 0, work, options);
  }

  uint16_t cell() const { return end.cells.temp[env.grid.index(5, 1, 5)]; }
  float reading(int i, int j) const { return readings[i * sim::kHeatWidth + j]; }
};

void pair() {
  Group<2> f;
  // The centers are further apart than one diameter, yet the body positions have the same integer coordinates.
  f.pose[0] = -.4123f;
  f.pose[2] = .15f;
  f.pose[sim::kPoseWidth] = .4366f;
  f.pose[sim::kPoseWidth + 2] = -.15f;
  f.model.simultaneous = false;
  f.step(true);
  check(f.reading(1, 2) > f.reading(0, 2), "legacy exchange did not retain its slot order");
  f.model.simultaneous = true;
  f.step(true);
  check(f.reading(0, 2) == f.air[0] && f.reading(1, 2) == f.air[0], "bodies sampled different temperatures");
  check(f.end.bodies.body_temp[0] == f.end.bodies.body_temp[1], "identical cores acquired a slot advantage");
  f.effort[0] = 1.f;
  f.start.bodies.body_temp[1] = 9.f;
  f.step(true);
  const auto deposited = f.cell();
  const int site = f.env.grid.index(5, 1, 5);
  const float total = f.reading(0, 4) + f.reading(1, 4);
  check(deposited == sim::stochastic_temp(f.air[0] + 4.f * total, site, f.end.keys[0].a), "repeated rounding");
  check(f.cost[0] == f.model.max_active && f.cost[1] == 0.f, "heating cost crossed between bodies");
  const auto states = f.b;
  f.step(true, false);
  check(states == f.b, "optional readings changed the exchange");
  const auto previous = f.readings;
  std::swap(f.effort[0], f.effort[1]);
  std::swap(f.start.bodies.body_temp[0], f.start.bodies.body_temp[1]);
  f.step(true);
  check(f.cell() == deposited, "slot order changed the deposit");
  for (int j = 0; j < sim::kHeatWidth; ++j) {
    check(f.reading(0, j) == previous[sim::kHeatWidth + j] && f.reading(1, j) == previous[j], "slot bias");
  }
  std::swap(f.start, f.end);
  f.pose = f.result;
  f.step(true);
  check(f.reading(0, 2) > f.air[0] && f.reading(1, 2) == f.reading(0, 2), "no benefit from accumulated heat");
}

void cancellation() {
  Group<2> f;
  f.model.heat_per_energy = 0.f;
  f.start.bodies.body_temp[0] = f.air[0] + 7.75f;
  f.start.bodies.body_temp[1] = f.air[0] - 7.75f;
  f.step();
  check(f.reading(0, 4) > 0.f && f.reading(0, 4) == -f.reading(1, 4), "opposing fluxes differ");
  check(f.cell() == sim::to_bf16(f.air[0]), "opposing fluxes changed the air");
}

void equilibrium() {
  Group<8> f;
  f.model.heat_per_energy = 0.f;
  f.model.insulation = 0.f;
  f.model.wind_speed = 30.f;
  f.step();
  const float target = (8.f * 4.f * f.env.body.initial_temp + f.air[0]) / 33.f;
  for (int i = 0; i < 8; ++i) {
    check(std::abs(f.end.bodies.body_temp[i] - target) < 1e-5f, "conductance exceeded shared equilibrium");
  }
  check(std::abs(sim::from_bf16(f.cell()) - target) <= .125f, "body capacity counted twice");
}

void permutation() {
  Group<5> f;
  std::array<int, 5> ids{0, 1, 2, 3, 4};
  const float temperature[]{-31.125f, 20.f, 20.f, 15.f, 14.f};
  const float energy[]{20.f, 8.f, 8.f, .5f, 10.f};
  const float action[]{.75f, .125f, 1.f, 1.f, 1.f};
  std::array<float, 5> cores{}, reserve{}, cost{};
  uint16_t cell{};
  bool first = true;
  do {
    for (int i = 0; i < 5; ++i) {
      const int id = ids[i];
      f.start.bodies.alive[i] = id != 4;
      f.start.bodies.body_temp[i] = temperature[id];
      f.start.bodies.energy[i] = energy[id];
      f.start.bodies.pos[3 * static_cast<size_t>(i)] = id == 3 ? 4 : 5;
      f.effort[i] = action[id];
    }
    f.step();
    if (first) cell = f.cell();
    check(f.cell() == cell, "body permutation changed the cell");
    for (int i = 0; i < 5; ++i) {
      const int id = ids[i];
      if (id == 4) {
        check(f.cost[i] == 0.f, "dead slot spent energy");
        for (int j = 0; j < sim::kHeatWidth; ++j) check(f.reading(i, j) == 0.f, "dead slot left a reading");
      } else {
        check(f.reading(i, 2) == f.air[0], "shared cell did not retain its initial reading");
      }
      if (first) {
        cores[id] = f.end.bodies.body_temp[i];
        reserve[id] = f.end.bodies.energy[i];
        cost[id] = f.cost[i];
      }
      check(f.end.bodies.body_temp[i] == cores[id] && f.end.bodies.energy[i] == reserve[id] && f.cost[i] == cost[id],
            "identity changed after sorting contacts");
    }
    first = false;
  } while (std::next_permutation(ids.begin(), ids.end()));
}

void isolated() {
  Group<4> f;
  f.start.bodies.pos[0] = 7;
  f.start.bodies.pos[3] = 3;
  f.start.bodies.alive[2] = false;
  f.effort = {.25f, 1.f, 1.f, .75f};
  const auto rock = sim::material_id("rock");
  f.start.cells.material[f.env.grid.index(7, 1, 5)] = rock;
  f.start.cells.material[f.env.grid.index(7, 2, 5)] = rock;
  f.start.cells.material[f.env.grid.index(3, 1, 5)] = rock;
  f.model.simultaneous = false;
  f.step();
  check(f.end.bodies.pos[4] == 2 && f.end.bodies.health[0] < f.end.bodies.health[1], "missing lift or crush");
  const auto cells = f.b;
  const auto report = f.readings;
  const auto paid = f.cost;
  f.model.simultaneous = true;
  f.step();
  check(f.b == cells && f.readings == report && f.cost == paid, "isolated bodies changed under simultaneous exchange");
}

}  // namespace

int main() {
  try {
    pair();
    cancellation();
    equilibrium();
    permutation();
    isolated();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
