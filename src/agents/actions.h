#pragma once

#include "agents/scene.h"
#include "movement/exchange.h"
#include "simulation/random.h"

namespace sim::agents {
namespace action_detail {

// JAX permutes by stable sorting on fresh uint32 draws. The number of sorts is
// ceil(3 * log(count) / log(UINT32_MAX)), with these cutoffs for int counts.
SIM_HD inline void draw_order(AgentScratch* scratch, int count, Key key) {
  for (int i = 0; i < count; ++i) scratch[i].order = i;
  if (count <= 1) return;
  const int rounds = 1 + (count > 1625) + (count > 2642245);
  for (int round = 0; round < rounds; ++round) {
    const Key draw = split(key, 1);
    key = split(key, 0);
    for (int i = 0; i < count; ++i) {
      const int agent = scratch[i].order;
      const uint32_t random = bits(draw, i);
      int j = i;
      while (j > 0 && scratch[j - 1].random > random) {
        scratch[j].random = scratch[j - 1].random;
        scratch[j].order = scratch[j - 1].order;
        --j;
      }
      scratch[j].random = random;
      scratch[j].order = agent;
    }
  }
}

SIM_HD inline float control(float value) {
  if ((float_bits(value) & 0x7fffffffU) >= 0x7f800000U) return 0.0f;
  return value < -1.0f ? -1.0f : (value > 1.0f ? 1.0f : value);
}

SIM_HD inline Interaction interaction(uint8_t code) {
  return code <= static_cast<uint8_t>(Interaction::Push) ? static_cast<Interaction>(code) : Interaction::None;
}

struct Command {
  const float* motion;
  Interaction interaction;
  const float* signal;

  SIM_HD float operator[](Motion index) const { return control(motion[index]); }
};

SIM_HD inline int step(float value) { return value > 0.33f ? 1 : (value < -0.33f ? -1 : 0); }

SIM_HD inline int clip(int x, int extent) { return x < 0 ? 0 : (x < extent ? x : extent - 1); }

struct Point {
  int x, y, z;

  SIM_HD bool operator==(Point other) const { return x == other.x && y == other.y && z == other.z; }

  SIM_HD Point operator+(Point d) const {
    return {static_cast<int32_t>(int64_t{x} + d.x), static_cast<int32_t>(int64_t{y} + d.y),
            static_cast<int32_t>(int64_t{z} + d.z)};
  }
  SIM_HD bool inside(Grid g) const { return x > 0 && x < g.nx - 1 && y > 0 && y < g.ny - 1 && z > 0 && z < g.nz - 1; }
  SIM_HD Point clipped(Grid g) const { return {clip(x, g.nx), clip(y, g.ny), clip(z, g.nz)}; }
  SIM_HD int index(Grid g) const { return g.index(x, y, z); }
};

SIM_HD inline Point position(const Bodies& b, int i) {
  const int32_t* p = b.pos + 3 * static_cast<size_t>(i);
  return {p[0], p[1], p[2]};
}

SIM_HD inline bool occupied(const Scene& s, Point p, int self) {
  for (int i = 0; i < s.agents; ++i) {
    if (i != self && s.bodies.alive[i] && position(s.bodies, i) == p) return true;
  }
  return false;
}

SIM_HD inline int state(const Scene& s, Point p) {
  const auto material = s.cells.material[p.clipped(s.grid).index(s.grid)];
  return s.chem.state[s.chem.id(material)];
}

SIM_HD inline bool passable(const Scene& s, Point p) {
  const int phase = state(s, p);
  return phase == kLiquid || phase == kGas;
}

SIM_HD inline bool grounded(const Scene& s, Point p, int i) {
  if (p.y <= 1 || state(s, p) == kLiquid) return true;
  const Point below{p.x, p.y - 1, p.z};
  return !passable(s, below) || occupied(s, below, i);
}

SIM_HD inline bool free_at(const Scene& s, Point p, int i) {
  return p.inside(s.grid) && passable(s, p) && !occupied(s, p, i);
}

SIM_HD inline Point direction(unsigned facing, int pitch = 0) {
  const int sign = (facing & 2U) ? -1 : 1;
  return (facing & 1U) ? Point{0, pitch, sign} : Point{sign, pitch, 0};
}

SIM_HD inline Point aim(Command a, int facing) {
  const int pitch = step(a[kPitch]);
  const float yaw = a[kYaw];
  if (pitch != 0 && fabsf(yaw) < 0.25f) return {0, pitch, 0};
  return direction(facing + step(yaw), pitch);
}

SIM_HD inline Point destination(const Scene& s, int i, Point p, Command a, int facing) {
  if (!grounded(s, p, i)) {
    const Point below{p.x, p.y - 1, p.z};
    return free_at(s, below, i) ? below : p;
  }
  const float forward = a[kForward], side = a[kStrafe];
  const bool strafe = fabsf(side) > fabsf(forward);
  const int intent = step(strafe ? side : forward);
  const Point next = p + direction(facing + strafe + (intent < 0 ? 2 : 0));
  const Point up{0, 1, 0};
  if (a[kJump] > 0.33f && free_at(s, p + up, i)) {
    if (intent && next.inside(s.grid) && !passable(s, next) && free_at(s, next + up, i)) return next + up;
    return p + up;
  }
  return intent && free_at(s, next, i) ? next : p;
}

SIM_HD inline void add_sound(const Scene& s, Point p, float amount) {
  p = p.clipped(s.grid);
  const int bin = ((p.x / 2) * (s.grid.ny / 2) + p.y / 2) * (s.grid.nz / 2) + p.z / 2;
  auto& sound = s.cells.sound[bin];
  sound = to_bf16(from_bf16(sound) + from_bf16(to_bf16(amount)));
}

struct Outcome {
  float cost{};
  int food = -1;
  bool digging{};
};

SIM_HD inline void clear_target(const Cells& cells, int site, uint8_t product) {
  cells.reset(site, product);
  cells.charge[site] = 0;
  cells.dig_progress[site] = 0;
}

SIM_HD inline Outcome interact(const Scene& s, int i, Interaction action, Point target, Point aim, int site,
                               uint8_t air) {
  if (action == Interaction::None) return {};
  const auto& b = s.bodies;
  const auto& c = s.cells;
  const auto& cfg = s.cfg;
  const auto& t = s.tables;
  const int mat = s.chem.id(c.material[site]);
  const bool empty = s.chem.empty[mat];
  const bool valid = target.inside(s.grid);
  const size_t first = static_cast<size_t>(i) * cfg.inventory_size;
  const size_t end = first + cfg.inventory_size;

  if (action == Interaction::Eat) {
    int food = -1;
    if (!valid || empty) {
      for (size_t slot = end; slot > first;) {
        if (!b.inv_has[--slot]) continue;
        const int held = s.chem.id(b.inv_mat[slot]);
        if (t.edible[held]) {
          food = held;
          b.inv_has[slot] = false;
        }
        break;
      }
    } else if (t.edible[mat] && t.hardness[mat] <= cfg.eat_max_hardness && !occupied(s, target, i)) {
      food = mat;
      clear_target(c, site, air);
    }
    return {.cost = cfg.eat_cost, .food = food};
  }

  if (!valid || occupied(s, target, i)) return {};
  if (action == Interaction::Place && cfg.allow_place && empty) {
    for (size_t slot = end; slot > first;) {
      if (!b.inv_has[--slot]) continue;
      const uint8_t moisture = b.inv_moisture ? b.inv_moisture[slot] : 0;
      c.store(site, {b.inv_mat[slot], b.inv_temp[slot], 0, b.inv_burn[slot], b.inv_age[slot], moisture});
      c.dig_progress[site] = 0;
      b.inv_has[slot] = false;
      return {};
    }
  }
  if (empty) return {};
  if (action == Interaction::PickUp && t.carryable[mat]) {
    for (size_t slot = first; slot < end; ++slot) {
      if (b.inv_has[slot]) continue;
      const auto parcel = c.load(site);
      b.inv_mat[slot] = parcel.material;
      b.inv_temp[slot] = parcel.temp;
      b.inv_age[slot] = parcel.age;
      b.inv_burn[slot] = parcel.burn;
      if (b.inv_moisture) b.inv_moisture[slot] = parcel.moisture;
      b.inv_has[slot] = true;
      clear_target(c, site, air);
      break;
    }
  }
  if (action == Interaction::Dig && t.hardness[mat] <= cfg.dig_strength) {
    if (++c.dig_progress[site] >= t.dig_steps[mat]) {
      const int product = s.chem.break_into[mat];
      clear_target(c, site, product >= 0 ? static_cast<uint8_t>(product) : air);
    }
    return {.cost = t.dig_cost[mat], .digging = true};
  }
  if (action == Interaction::Push && t.mass[mat] <= cfg.push_strength) {
    const Point beyond = target + aim;
    if (!beyond.inside(s.grid) || occupied(s, beyond, i)) return {};
    const int dest = beyond.index(s.grid);
    if (!s.chem.empty[s.chem.id(c.material[dest])]) return {};
    movement::exchange(c, site, dest);
    c.dig_progress[site] = c.dig_progress[dest] = 0;
    return {.cost = cfg.action_cost};
  }
  return {};
}

// The CPU reference folds upper lanes into lower lanes. The single-agent
// path instead adds one channel at a time.
SIM_HD inline float volume_sum(const float* values, int n, int width, float initial = 0.0f) {
  float lanes[8]{initial};
  for (int j = 0; j < n; ++j) lanes[j % width] += fabsf(values[j]);
  for (int stride = width / 2; stride > 0; stride /= 2) {
    for (int j = 0; j < stride; ++j) lanes[j] += lanes[j + stride];
  }
  return lanes[0];
}

SIM_HD inline float volume(float* values, int n, bool single) {
  // Wide reductions use centered windows. Reuse the start of the signal row
  // for partial sums, then restore those channels from the input.
  while (n > 32) {
    const int windows = (n - 1) / 32 + 1;
    const int pad = ((32 - n % 32) % 32) / 2;
    for (int w = 0; w < windows; ++w) {
      const int start = w == 0 ? 0 : w * 32 - pad;
      const int end = w == windows - 1 ? n : (w + 1) * 32 - pad;
      // A single trailing pad leaves the final eight entries in each window scalar.
      const int vector_end = !single && n % 32 == 31 ? start + 24 : end;
      float sum = volume_sum(values + start, vector_end - start, single ? 1 : 8);
      values[w] = volume_sum(values + vector_end, end - vector_end, 1, sum);
    }
    n = windows;
  }
  if (single || n <= 2) return volume_sum(values, n, 1);
  if (n <= 16) return volume_sum(values, n, 8);
  // At 20..23 channels the CPU uses four lanes with a short vector tail.
  const bool narrow = n >= 20 && n < 24;
  int end = n - n % 8;
  float total = volume_sum(values, end, narrow ? 4 : 8);
  if (narrow) {
    const int width = n < 22 ? 4 : 2;
    const int tail = n - n % width;
    total = volume_sum(values + end, tail - end, width, total);
    end = tail;
  }
  return volume_sum(values + end, n - end, 1, total);
}

SIM_HD inline float vocal(Command a, int channel, bool allowed) {
  const float value = control(a.signal[channel]);
  return allowed && fabsf(value) > 0.2f ? value : 0.0f;
}

SIM_HD inline float signal(const Scene& s, int i, Point p, Command a, float cost) {
  const int width = s.cfg.signal_width();
  float* stored = s.bodies.signal + static_cast<size_t>(i) * width;
  const bool allowed = s.bodies.alive[i] && s.cfg.allow_signal;
  if (!s.cfg.signal_channels) {
    stored[0] = 0.0f;
    const float strength = fabsf(control(a.signal[0]));
    if (!allowed || strength <= 0.2f) return cost;
    add_sound(s, p, strength * s.cfg.signal_amp);
    return cost + s.cfg.signal_cost * strength;
  }
  for (int j = 0; j < width; ++j) stored[j] = vocal(a, j, allowed);
  const float strength = volume(stored, width, s.agents == 1);
  if (width > 32) {
    for (int j = 0; j <= (width - 1) / 32; ++j) stored[j] = vocal(a, j, allowed);
  }
  if (width == 1 && (s.agents == 1 || !s.cfg.parallel_actions)) return cost + s.cfg.signal_cost * strength;
  return s.chem.multiply_add(s.cfg.signal_cost, strength, cost);
}

struct FullWork {
  SIM_HD Outcome operator()(const Scene& s, int i, Interaction action, Point target, Point delta, int site,
                            uint8_t air) const {
    return interact(s, i, action, target, delta, site, air);
  }
};

template <class Work>
SIM_HD inline void commit(const Scene& s, int i, Command a, uint8_t air, Point p, int facing, Point delta, bool moved,
                          float move_cost, const Work& work) {
  const auto& b = s.bodies;
  const bool alive = b.alive[i];
  const Point start = position(b, i);
  if (alive) {
    b.facing[i] = facing;
    if (p != start) {
      int32_t* pos = b.pos + 3 * static_cast<size_t>(i);
      pos[0] = p.x;
      pos[1] = p.y;
      pos[2] = p.z;
    }
  }
  // The reference scatter also adds zero on an inactive action, which normalizes -0.
  add_sound(s, p, moved ? s.cfg.passive_move_sound : 0.0f);

  const Point target = p + delta;
  const int site = target.clipped(s.grid).index(s.grid);
  const Outcome result = alive ? work(s, i, a.interaction, target, delta, site, air) : Outcome{};
  add_sound(s, target, result.digging ? s.cfg.passive_dig_sound : 0.0f);
  b.energy[i] += result.food >= 0 ? s.tables.energy[result.food] : 0.0f;
  b.health[i] += result.food >= 0 ? -s.tables.toxicity[result.food] : 0.0f;

  const float cost = signal(s, i, p, a, s.cfg.life_cost + move_cost + result.cost);
  if (alive) {
    b.energy[i] -= cost;
    b.grounded[i] = grounded(s, p, i);
  }
}

SIM_HD inline void resolve(const Scene& s, int i, Command a, uint8_t air) {
  const auto& b = s.bodies;
  const bool alive = b.alive[i];
  const int turn = step(a[kTurn]);
  const int facing = (static_cast<unsigned>(b.facing[i]) + turn) & 3U;
  const Point start = position(b, i);
  const Point p = alive ? destination(s, i, start, a, facing) : start;
  const bool moved = p != start;
  const float move_cost = (moved ? s.cfg.move_cost : 0.0f) + (turn ? s.cfg.turn_cost : 0.0f);
  commit(s, i, a, air, p, facing, aim(a, facing), moved, move_cost, FullWork{});
}

}  // namespace action_detail

// One thread owns a world. Conflict rounds preserve drawn order for every pair
// that can touch the same body, cell or sound bin, so this order covers both modes.
SIM_HD inline void apply_actions(const Scene& scene, const float* motion, const uint8_t* interaction,
                                 const float* signal, Key action_key, AgentScratch* scratch) {
  action_detail::draw_order(scratch, scene.agents, action_key);
  uint8_t air = 0;
  for (int m = 0; m < scene.chem.kinds; ++m) {
    if (scene.chem.empty[m]) {
      air = static_cast<uint8_t>(m);
      break;
    }
  }
  for (int rank = 0; rank < scene.agents; ++rank) {
    const int i = scratch[rank].order;
    const size_t row = i;
    const action_detail::Command command{motion + row * kMotionWidth, action_detail::interaction(interaction[i]),
                                         signal + row * scene.cfg.signal_width()};
    action_detail::resolve(scene, i, command, air);
  }
}

}  // namespace sim::agents
