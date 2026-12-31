// Exercise thermal exchange through the public agent step, including an occupied room and open water.
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "agents/environment.h"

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
  throw std::runtime_error("bad weather accepted");
}

struct Winter {
  sim::Environment env{sim::make_grid(12, 8, 10), 2};
  std::vector<std::byte> a, b, work;
  sim::Frame start, end;
  std::array<float, size_t{2} * sim::kMotionWidth> motion{};
  std::array<uint8_t, 2> interactions{};
  std::array<float, 2> signal{};
  std::array<float, 1> ambient{-16.f};
  std::array<int32_t, 1> wind{};
  std::array<float, size_t{2} * sim::kHeatWidth> readings{};
  sim::ThermalConfig model{.reach = 3};

  Winter()
      : a(sim::state_bytes(env)),
        b(a.size()),
        work(sim::environment_bytes(env)),
        start(sim::bind_state(env, a)),
        end(sim::bind_state(env, b)) {
    sim::reset(env, start, {}, work);
    std::fill_n(start.cells.temp, env.grid.n, sim::to_bf16(ambient[0]));
    const int32_t pair[]{5, 1, 5, 6, 1, 5};
    std::copy_n(pair, 6, start.bodies.pos);
    start.bodies.alive[1] = false;
  }

  void set(int x, int y, int z, const char* kind) {
    start.cells.material[env.grid.index(x, y, z)] = sim::material_id(kind);
  }

  void advance(sim::HeatExchange heat, int ticks = 0) {
    sim::step(env, start.read(), {motion, interactions, signal}, end, ticks, work, {.heat = heat});
  }

  float step(int ticks = 0) {
    advance({ambient, wind, readings, model}, ticks);
    return end.bodies.body_temp[0];
  }
};

void wind_and_material() {
  Winter f;
  f.model.heat_per_energy = 0;
  const float windy = f.step();
  check(f.readings[2] == -16.f && f.readings[6] == 9.f, "wrong initial air or speed");
  const float flux = f.readings[4];
  const int site = f.env.grid.index(5, 1, 5);
  const float deposited = sim::from_bf16(f.end.cells.temp[site]) + 16.f;
  check(std::abs(windy + flux - 20.f) < 1e-5f && std::abs(deposited - 4.f * flux) <= .0625f, "unbalanced heat");
  f.set(4, 1, 5, "wood");
  const float lee = f.step();
  check(lee > windy && f.readings[1] == .5f && f.readings[6] == 4.5f, "a lone block must leave a partial draft");
  check(f.readings[2] == -16.f, "blocking the wind raised the ambient temperature");
  f.model.airflow = sim::Airflow::SingleRay;
  const float still = f.step();
  check(f.readings[1] == 1.f && f.readings[6] == 0.f, "original wind replay changed");
  f.model.airflow = sim::Airflow::Ventilated;
  f.wind[0] = 1;
  check(f.step() == windy && f.readings[1] == 0.f, "an obstacle downwind sheltered the body");
  f.model.wind_speed = 0;
  check(f.step() == still && still > lee, "still air differed from complete wind protection");
  f.set(5, 1, 5, "water");
  check(f.step() < windy && f.readings[6] == 0.f, "water did not remove heat faster than air");
  f.model.insulation = 1;
  check(f.step() == 20.f && f.readings[4] == 0.f, "insulated body lost heat");
}

void airflow() {
  for (int direction = 0; direction < 4; ++direction) {
    Winter f;
    f.wind[0] = direction;
    const int sign = direction % 2 ? 1 : -1;
    const auto block = [&](int ahead, int side, int height, const char* material = "wood") {
      const int x = direction < 2 ? sign * ahead : side;
      const int z = direction < 2 ? side : sign * ahead;
      f.set(5 + x, 1 + height, 5 + z, material);
    };
    block(2, 0, 0);
    f.step();
    check(std::abs(f.readings[6] - 6.f) < 1e-5f, "distant windbreak did not lose strength");
    block(1, 0, 0);
    const float single = f.step();
    check(f.readings[6] == 4.5f, "extra depth blocked lateral flow");
    block(1, -1, 0);
    block(1, 1, 0);
    const float wide = f.step();
    check(wide > single && f.readings[6] == 2.25f, "wind did not pass over a low wall");
    block(1, 0, 1);
    const float tall = f.step();
    check(tall > wide && f.readings[6] == 1.125f, "an outdoor corner lost all wind");
    block(0, 0, 1);
    f.step();
    check(f.readings[6] > 0.f, "a narrow roof stopped mixing with open air at its edges");
    block(0, -1, 1);
    block(0, 1, 1);
    check(f.step() > tall && f.readings[6] == 0.f, "sheltered alcove leaked wind");
    block(1, 1, 0, "air");
    f.step();
    check(f.readings[6] > 0.f, "air could not turn through a side gap under a roof");
    block(1, 0, 0, "air");
    block(2, 0, 0, "air");
    f.step();
    check(f.readings[6] == 9.f, "an unobstructed path under a roof lost wind");
  }
}

void signed_exchange() {
  Winter f;
  f.model.heat_per_energy = 0;
  f.start.bodies.body_temp[0] = -16.f;
  check(f.step() == -16.f && f.readings[4] == 0.f, "wind chilled an equilibrated body");
  f.ambient[0] = 40.f;
  std::fill_n(f.start.cells.temp, f.env.grid.n, sim::to_bf16(40.f));
  f.start.bodies.body_temp[0] = 20.f;
  const float hot = f.step();
  check(hot > 20.f && f.readings[4] < 0.f, "hot air failed to warm the body");
  f.model.insulation = 0.75f;
  check(f.step() < hot, "insulation failed to slow incoming heat");
  f.model.insulation = .25f;
  f.model.wind_speed = 0;
  check(f.step() < hot, "forced convection failed in hot air");
}

void regulation() {
  Winter f;
  f.model.loss_response = true;
  f.model.max_shiver = 0.5f;
  f.start.bodies.body_temp[0] = 7.f;
  const auto supply = f.start.bodies.energy[0];
  const float outside = f.step(), open = f.readings[5];
  check(0 < open && open < f.model.max_shiver, "loss response saturated in ordinary winter air");
  check(std::abs(supply - f.end.bodies.energy[0] - f.readings[3]) < 1e-5f, "charged the wrong amount for heat");
  f.set(4, 1, 5, "wood");
  const float single = f.step(), behind = f.readings[5];
  f.set(4, 1, 4, "wood");
  f.set(4, 1, 6, "wood");
  check(f.step() > single && single > outside, "extra fuel erased the thermal benefit of a wall");
  check(f.readings[5] < behind && behind < open, "shelter did not reduce heating costs at the same core temperature");
  f.model.max_shiver = 0.01f;
  f.step();
  check(f.readings[5] == 0.01f, "shivering exceeded capacity");
  f.model.max_shiver = 0.5f;
  f.start.bodies.energy[0] = 0.3125f;
  f.step();
  check(f.readings[5] == 0.0625f && f.end.bodies.energy[0] == 0.f, "spent unfunded fuel");
  f.model.heat_per_energy = 0;
  f.step();
  check(f.readings[3] == 0 && f.readings[5] == 0, "shivering without heat conversion");
  f.model.heat_per_energy = 1;
  f.ambient[0] = 30.f;
  std::fill_n(f.start.cells.temp, f.env.grid.n, sim::to_bf16(f.ambient[0]));
  f.step();
  check(f.readings[5] == 0, "shivering despite a warm environment");
}

void fuel() {
  Winter f;
  f.start.bodies.body_temp[0] = 5.f;
  f.model.insulation = 1.f;
  f.start.bodies.energy[0] = 0.375f;
  check(f.step() == 5.375f && f.end.bodies.energy[0] == 0.f, "unfunded shivering");
  check(f.readings[3] == 0.375f && f.readings[5] == 0.125f, "incorrect fuel accounting");
  f.start.bodies.energy[0] = 0.f;
  check(f.step() == 5.f && f.readings[3] == 0, "starvation generated heat");
  f.start.bodies.energy[0] = 100.f;
  f.start.bodies.body_temp[0] = 20.f;
  check(f.step() == 20.25f && f.end.bodies.energy[0] == 99.75f, "maintenance paid twice");
  f.model.heat_per_energy = 0;
  f.start.bodies.body_temp[0] = 5.f;
  check(f.step() == 5.f && f.end.bodies.health[0] == 100.f && f.readings[5] == 0.f, "second passive cooling");
}

float room(bool closed, bool occupied, const char* material = "rock", bool gap = false) {
  Winter f;
  // Isolate occupant heat from geothermal heating through the foundation.
  f.env.chem.geo_temp = f.ambient.data();
  f.start.bodies.alive[1] = occupied;
  for (int x = 4; x <= 7; ++x) {
    for (int z = 4; z <= 6; ++z) {
      if (x == 4 || x == 7 || z != 5) f.set(x, 1, z, material);
      // Keep roof support constant. Metal has zero span and falls into the room.
      if (closed && !(gap && x == 5 && z == 4)) f.set(x, 2, z, "wood");
    }
  }
  if (gap) f.set(5, 1, 4, "air");
  for (int t = 0; t < 16; ++t) {
    f.step(4);
    check(f.end.bodies.pos[1] == 1, "a wall material changed the room geometry");
    check((f.readings[6] == 0.f) == (closed && !gap), "room openings did not affect the wind");
    std::swap(f.start, f.end);
  }
  return f.start.bodies.body_temp[0];
}

void openings() {
  Winter f;
  f.start.bodies.alive[0] = false;
  std::fill_n(f.start.cells.temp, f.env.grid.n, sim::to_bf16(0.f));
  f.set(5, 2, 5, "rock");
  const auto below = [&] {
    f.step();
    return sim::from_bf16(f.end.cells.temp[f.env.grid.index(5, 1, 5)]);
  };
  check(below() == -12.f, "a lone roof kept out the wind despite the open sides");
  for (auto replay : {sim::Airflow::SingleRay, sim::Airflow::Bypass}) {
    f.model.airflow = replay;
    check(below() == 0.f, "a replay gained ventilation through its sides");
  }
  f.model.airflow = sim::Airflow::Ventilated;
  f.set(4, 1, 5, "wood");
  const float partial = below();
  check(partial > -12.f && partial < 0.f, "a wall under a narrow roof must still leave a partial draft");
  f.wind[0] = 1;
  check(below() == -12.f, "wind reversal did not ventilate an open side");
  f.model.wind_speed = 4.5f;
  check(below() == -6.f, "weaker wind did not reduce outdoor air renewal");
  f.model.wind_speed = 0.f;
  check(below() == 0.f, "outdoor air entered through rock without wind");
  check(sim::from_bf16(f.end.cells.temp[f.env.grid.index(6, 1, 5)]) == -12.f, "wrong air renewal");
  check(std::all_of(f.readings.begin(), f.readings.end(), [](float v) { return v == 0.f; }), "dead body heat");
  const float alone = room(true, false);
  check(alone > room(false, false), "roof failed to retain heat");
  check(room(true, true) > alone, "heat did not reach another occupant through the air");
  const float wood = room(true, false, "wood");
  check(wood > alone && alone > room(true, false, "metal"), "surface resistance ignored the wall material");
  check(wood > room(true, false, "wood", true), "side opening did not leak heat");
}

void validation() {
  Winter f;
  rejects([&] { f.advance({f.ambient, {}}); });
  rejects([&] { f.advance({{}, f.wind}); });
  rejects([&] { f.advance({f.ambient, f.wind, f.signal}); });
  rejects([&] { f.advance({std::span<const float>(f.readings).first(1), f.wind, f.readings}); });
  f.model.airflow = static_cast<sim::Airflow>(255);
  rejects([&] { f.step(); });
  f.model.airflow = sim::Airflow::Ventilated;
  f.model.insulation = 1.1f;
  rejects([&] { f.step(); });
  f.model.insulation = 0.2f;
  f.model.wind_speed = std::numeric_limits<float>::infinity();
  rejects([&] { f.step(); });
  f.model.wind_speed = 1.f;
  f.model.heat_per_energy = -1.f;
  rejects([&] { f.step(); });
  f.model.heat_per_energy = 1.f;
  f.model.max_shiver = -1.f;
  rejects([&] { f.step(); });
}

}  // namespace

int main() {
  try {
    wind_and_material();
    airflow();
    signed_exchange();
    regulation();
    fuel();
    openings();
    validation();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
