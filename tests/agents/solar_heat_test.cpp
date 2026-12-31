// Check solar heat against the optical field and the signed body-to-cell transfer through the public step.
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "agents/environment.h"
#include "chemistry/temperature.h"

namespace {

void check(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}

struct Sun {
  sim::Environment env{sim::make_grid(16, 8, 8), 2};
  std::vector<std::byte> a, b, work;
  sim::Frame start, end;
  std::array<float, size_t{2} * sim::kMotionWidth> motion{};
  std::array<uint8_t, 2> codes{};
  std::array<float, 2> signal{}, effort{.5f, 1.f}, cost{}, gain{};
  std::array<float, size_t{2} * sim::kHeatWidth> readings{};
  std::array<float, 1> air{20.f}, solar{.75f};
  std::array<int32_t, 1> wind{};
  sim::ThermalConfig model{.reach = 3, .loss_response = true, .simultaneous = true, .max_active = .25f};
  const int site = env.grid.index(4, 1, 4);

  Sun()
      : a(sim::state_bytes(env)),
        b(a.size()),
        work(sim::environment_bytes(env)),
        start(sim::bind_state(env, a)),
        end(sim::bind_state(env, b)) {
    sim::reset(env, start, {}, work);
    const int32_t positions[]{4, 1, 4, 4, 1, 4};
    std::copy_n(positions, 6, start.bodies.pos);
    start.bodies.alive[1] = false;
    std::fill_n(start.cells.temp, env.grid.n, sim::to_bf16(air[0]));
  }

  sim::HeatExchange heat() { return {air, wind, readings, model, effort, cost, solar, gain}; }

  void advance(sim::HeatExchange heat, int ticks = 0) {
    sim::step(env, start.read(), {motion, codes, signal}, end, ticks, work, {.heat = heat});
  }

  float step(int ticks = 0) {
    gain.fill(-1.f);
    advance(heat(), ticks);
    if (!start.bodies.alive[1]) check(gain[1] == 0.f, "dead body absorbed solar heat");
    return end.bodies.body_temp[0];
  }

  void roof(const char* tile) {
    const auto rock = sim::material_id("rock");
    for (int y : {1, 2}) start.cells.material[env.grid.index(3, y, 4)] = rock;
    start.cells.material[env.grid.index(4, 2, 4)] = sim::material_id(tile);
  }
};

void optical_clock() {
  Sun f;
  f.env.season_ticks = 512;
  f.start.tick[0] = 128;
  f.step();
  check(f.gain[0] == 0.f, "a fresh reset has no stored incident light");
  f.step(1);
  check(f.gain[0] == .25f * f.solar[0], "ignored dim seasonal light");
  f.start.tick[0] = 384;
  f.step(1);
  check(f.gain[0] == f.solar[0], "ignored full seasonal light");
  f.solar[0] = 0.f;
  f.step(1);
  check(f.gain[0] == 0.f, "night command admitted heat");

  // Until the next scheduled light pass the thermal model sees the same field as growth.
  f.solar[0] = .75f;
  f.start.cells.light[f.site] = sim::to_bf16(.5f);
  f.roof("wood");
  f.step();
  check(f.gain[0] == .375f, "zero ticks recomputed the light field");
  f.start.tick[0] = 385;
  f.step(1);
  check(f.gain[0] == .375f, "an unscheduled light pass changed the stored transmission");
  f.start.tick[0] = 386;
  f.step(1);
  check(f.gain[0] == 0.f && f.end.cells.light[f.site] == 0, "opaque roof admitted light");
  f.roof("glass");
  f.step(1);
  const float through = sim::from_bf16(sim::to_bf16(f.env.chem.transparency[sim::material_id("glass")]));
  check(through > 0.f && through < 1.f && f.gain[0] == through * f.solar[0], "glass failed to attenuate solar heat");
}

void water_column() {
  Sun f;
  const auto g = f.env.grid;
  const auto water = sim::material_id("water");
  const float through = f.env.chem.transparency[water];
  float transmission = 1.f;
  for (int y : {1, 2, 3}) {
    for (int x = 1; x < g.nx - 1; ++x) {
      for (int z = 1; z < g.nz - 1; ++z) f.start.cells.material[g.index(x, y, z)] = water;
    }
    f.step(1);
    const float incident = sim::from_bf16(sim::to_bf16(transmission));
    check(f.end.cells.material[f.site] == water && f.readings[6] == 0.f, "submerged body experienced wind");
    check(f.gain[0] == incident * f.solar[0], "water attenuation did not match the overhead layers");
    transmission *= through;
  }
}

void batch() {
  sim::Environment env{sim::make_grid(8, 6, 8, 3), 2};
  std::vector<std::byte> a(sim::state_bytes(env)), b(a.size()), work(sim::environment_bytes(env));
  const auto start = sim::bind_state(env, a), end = sim::bind_state(env, b);
  std::array<float, size_t{6} * sim::kMotionWidth> motion{};
  std::array<uint8_t, 6> codes{};
  std::array<float, 6> signal{}, gain{};
  const std::array<float, 3> air{20.f, 20.f, 20.f}, solar{.25f, 0.f, .75f};
  const std::array<int32_t, 3> wind{};
  const sim::ThermalConfig model{.reach = 3, .insulation = 1.f, .heat_per_energy = 0.f};
  sim::reset(env, start, {}, work);
  Sun single;
  single.model = model;
  for (int ticks : {1, 4}) {
    sim::step(env, start.read(), {motion, codes, signal}, end, ticks, work,
              {.heat = {.outdoor = air, .direction = wind, .config = model, .solar = solar, .solar_gain = gain}});
    for (size_t w = 0; w < solar.size(); ++w) {
      single.solar[0] = solar[w];
      const float alone = single.step(ticks);
      check(alone == env.body.initial_temp + solar[w], "a solar action repeated for each material tick");
      for (size_t i : {2 * w, 2 * w + 1}) {
        check(gain[i] == solar[w] && end.bodies.body_temp[i] == alone, "power crossed worlds or body slots");
      }
    }
  }
}

void cooling() {
  Sun f;
  f.model.heat_per_energy = 0.f;
  f.model.insulation = 0.f;
  f.start.cells.light[f.site] = sim::to_bf16(1.f);
  const float windy = f.step();
  check(f.gain[0] == .75f && f.readings[3] == 0.f && f.cost[0] == 0.f, "solar heat consumed metabolic fuel");
  f.model.wind_speed = 0.f;
  const float still = f.step();
  check(f.gain[0] == .75f && windy < still, "wind must change convection alone");
  f.start.cells.material[f.site] = sim::material_id("water");
  const float wet = f.step();
  f.model.wind_speed = 16.f;
  check(f.step() == wet && wet < windy && f.gain[0] == .75f, "water cooling used the wind or changed absorption");
  f.model.insulation = 1.f;
  f.start.bodies.body_temp[0] = f.env.body.temp_comfort_hi;
  check(f.step() == f.env.body.temp_comfort_hi + .75f && f.end.bodies.health[0] < f.env.body.max_health,
        "solar heat skipped the thermal damage calculation");
}

void balance() {
  Sun f;
  f.start.bodies.alive[1] = true;
  f.start.bodies.body_temp[1] = 8.f;
  f.start.cells.light[f.site] = sim::to_bf16(.625f);
  f.step();
  const auto frame = f.b;
  const auto cost = f.cost;
  const auto absorbed = f.gain;
  const auto readings = f.readings;
  float total = 0.f;
  for (int i = 0; i < 2; ++i) {
    const auto* report = readings.data() + static_cast<size_t>(i) * sim::kHeatWidth;
    check(absorbed[i] == .625f * f.solar[0] && report[2] == f.air[0], "co-occupants sampled different fields");
    check(cost[i] == f.model.max_active * f.effort[i], "solar load changed voluntary heating");
    check(report[3] == f.env.body.life_cost + report[5] + cost[i], "solar load was reported as metabolic heat");
    const float warm = f.start.bodies.body_temp[i] + report[3] + absorbed[i];
    check(f.end.bodies.body_temp[i] == warm - report[4], "body lost or received heat twice");
    total += report[4];
  }
  check(f.end.cells.temp[f.site] == sim::stochastic_temp(f.air[0] + 4.f * total, f.site, f.end.keys[0].a),
        "the cell received more than the net sensible transfer");
  auto heat = f.heat();
  heat.solar_gain = {};
  f.advance(heat);
  check(f.b == frame && f.cost == cost && f.readings == readings, "omitting the gain output changed physics");
  const auto reserve = std::array{f.end.bodies.energy[0], f.end.bodies.energy[1]};
  f.solar[0] = 0.f;
  f.step();
  check(std::equal(reserve.begin(), reserve.end(), f.end.bodies.energy), "sunlight changed the energy reserve");
  check(f.readings[4] < readings[4], "the flux did not use the heated core");
}

void replay() {
  Sun f;
  f.start.cells.light[f.site] = sim::to_bf16(1.f);
  auto heat = f.heat();
  heat.solar = {};
  heat.solar_gain = {};
  f.advance(heat);
  const auto frame = f.b;
  const auto readings = f.readings;
  const auto cost = f.cost;
  heat.solar_gain = f.gain;
  f.gain.fill(-1.f);
  f.advance(heat);
  check(f.gain == std::array<float, 2>{}, "missing incident light left a stale gain");
  const float infinity = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  for (float input : {0.f, -0.f, -1.f, infinity, -infinity, nan}) {
    f.solar[0] = input;
    f.step();
    check(f.b == frame && f.readings == readings && f.cost == cost && f.gain[0] == 0.f, "invalid solar replay");
  }
  f.solar[0] = 1.f;
  for (float light : {0.f, -1.f, 1.5f, infinity, -infinity, nan}) {
    f.start.cells.light[f.site] = sim::to_bf16(light);
    f.step();
    check(f.gain[0] == 0.f && f.readings == readings, "invalid cached light added heat");
  }
}

void rejects(Sun& f, sim::HeatExchange heat) {
  try {
    f.advance(heat);
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("invalid solar buffers accepted");
}

void validation() {
  Sun f;
  rejects(f, {.solar = f.solar});
  rejects(f, {.solar_gain = f.gain});
  auto heat = f.heat();
  heat.solar = f.signal;
  rejects(f, heat);
  heat = f.heat();
  heat.solar_gain = f.air;
  rejects(f, heat);
  heat.solar_gain = f.cost;
  rejects(f, heat);
  heat.solar_gain = f.effort;
  rejects(f, heat);
}

}  // namespace

int main() {
  try {
    optical_clock();
    water_column();
    batch();
    cooling();
    balance();
    replay();
    validation();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
