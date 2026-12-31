// Integrate body-relative velocities and transfer fractional work into the ordinary material interactions.
#pragma once

#include "agents/actions.h"
#include "agents/capsule.h"

namespace sim::agents::continuous {
using action_detail::Command;
using action_detail::commit;
using action_detail::control;
using action_detail::direction;
using action_detail::draw_order;
using action_detail::free_at;
using action_detail::grounded;
using action_detail::interact;
using action_detail::interaction;
using action_detail::occupied;
using action_detail::Outcome;
using action_detail::passable;
using action_detail::Point;
using action_detail::position;

struct Buffers {
  const float* before{};
  float* after{};
  const float* effort{};
  bool legacy_cells = false;

  SIM_HD float* world(size_t start) const { return legacy_cells || !before ? nullptr : after + start * kPoseWidth; }

  // A later actor sees the positions already committed this step, and the others at their previous poses.
  SIM_HD void begin(size_t start, int count) const {
    if (!world(start)) return;
    for (int i = 0; i < count; ++i) {
      const size_t row = (start + i) * kPoseWidth;
      for (int j = X; j <= Z; ++j) after[row + j] = offset(before[row + j]);
    }
  }
};

struct Rotation {
  float x, z;
};

// Reduce to half a quadrant and evaluate the same polynomial on both backends. Integral turns remain exact.
SIM_HD inline Rotation rotation(int axis, float quarters) {
  const int turn = static_cast<int>(floorf(quarters + 0.5f));
  const float a = (quarters - turn) * 1.5707963267948966f;
  const float b = a * a;
  const float u = 1 + b * (-0.5f + b * (1.f / 24 + b * (-1.f / 720 + b * (1.f / 40320 - b / 3628800))));
  const float v = a * (1 + b * (-1.f / 6 + b * (1.f / 120 + b * (-1.f / 5040 + b / 362880))));
  const auto d = direction(static_cast<unsigned>(axis) + turn);
  return {u * d.x - v * d.z, v * d.x + u * d.z};
}

SIM_HD inline int cell(float value) { return value < -0.5f ? -1 : value >= 0.5f ? 1 : 0; }

// Reach from the side or hemisphere, whichever the aim ray exits first.
SIM_HD inline Point aim(const float* pose, int facing, bool legacy_cells = false) {
  const auto yaw = rotation(facing, pose[Heading] + pose[Yaw]);
  const auto pitch = rotation(0, pose[Pitch]);
  const float dx = yaw.x * pitch.x, dz = yaw.z * pitch.x, dy = pitch.z;
  if (!legacy_cells) {
    const float surface = capsule::surface(fabsf(pitch.x), fabsf(dy));
    const float reach = surface + (1.f - kBodyRadius);
    const float center = pose[Y] + (kBodyHeight - 1.f) * 0.5f;
    return {cell(pose[X] + dx * reach), cell(center + dy * reach), cell(pose[Z] + dz * reach)};
  }
  const float reach = 1.f / fmaxf(fabsf(dx), fmaxf(fabsf(dy), fabsf(dz)));
  return {cell(pose[X] + dx * reach), cell(pose[Y] + dy * reach), cell(pose[Z] + dz * reach)};
}

struct Axis {
  float start, speed;
  int crossing;
  SIM_HD Axis(float at, float velocity) : start(at), speed(velocity), crossing(cell(at + velocity)) {}
  SIM_HD float when() const { return crossing ? (0.5f * crossing - start) / speed : 2.f; }
};

SIM_HD inline void slide(const Scene& s, int i, Point& p, Axis axis, Point step, float& result) {
  if (axis.crossing && !free_at(s, p + step, i)) {
    result = axis.start;
    return;
  }
  p = p + step;
  result = offset(axis.start + axis.speed - axis.crossing);
}

SIM_HD inline Point walk(const Scene& s, int i, Point p, Axis x, Axis z, float* pose) {
  const Point along{x.crossing, 0, 0}, across{0, 0, z.crossing};
  // A tie may not squeeze through two opposing obstacles. Resolve the first crossed face before the other.
  if (x.when() <= z.when()) {
    slide(s, i, p, x, along, pose[X]);
    slide(s, i, p, z, across, pose[Z]);
  } else {
    slide(s, i, p, z, across, pose[Z]);
    slide(s, i, p, x, along, pose[X]);
  }
  return p;
}

SIM_HD inline Point fall(const Scene& s, int i, Point p, float* pose) {
  const Point below = p + Point{0, -1, 0};
  if (!grounded(s, p, i) && free_at(s, below, i)) {
    if (grounded(s, below, i)) pose[Y] = fmaxf(pose[Y], 0.f);
    return below;
  }
  pose[Y] = 0;
  return p;
}

SIM_HD inline Point legacy_travel(const Scene& s, int i, Point p, Command a, int facing, float* pose) {
  if (pose[Y] > 0 || !grounded(s, p, i)) return fall(s, i, p, pose);
  pose[Y] = 0;
  const auto dir = rotation(facing, pose[Heading]);
  const float f = a[kForward], r = a[kStrafe];
  const float speed = fmaxf(1.f, sqrtf(f * f + r * r));
  const Axis x(pose[X], (dir.x * f - dir.z * r) / speed), z(pose[Z], (dir.z * f + dir.x * r) / speed);
  const Point up{0, 1, 0};
  if (a[kJump] > 0 && free_at(s, p + up, i)) {
    const float height = a[kJump];
    pose[Y] = offset(height - cell(height));
    const Point next = p + Point{x.crossing, 0, z.crossing};
    if (height >= 1 && next.inside(s.grid) && !passable(s, next)) return walk(s, i, p + up, x, z, pose);
    return p + Point{0, cell(height), 0};
  }
  return walk(s, i, p, x, z, pose);
}

SIM_HD inline Point travel(const Scene& s, int i, Point p, Command a, int facing, float* pose, const float* world) {
  if (!world) return legacy_travel(s, i, p, a, facing, pose);
  const auto dir = rotation(facing, pose[Heading]);
  const float f = a[kForward], r = a[kStrafe];
  const float scale = fmaxf(1.f, sqrtf(f * f + r * r));
  const capsule::Vector speed{(dir.x * f - dir.z * r) / scale, (dir.z * f + dir.x * r) / scale};
  capsule::Body body{{pose[X], pose[Z]}, pose[Y]};
  capsule::Space{s, world, p, i}.move(body, speed, a[kJump]);
  return capsule::store(p, body, pose);
}

struct Plan {
  Point end, delta;
  int facing;
  float distance, turn;
};

SIM_HD inline Plan prepare(const Scene& s, int i, Command a, const float* prev, float* pose, const float* world) {
  const Point start = position(s.bodies, i);
  int facing = static_cast<unsigned>(s.bodies.facing[i]) & 3U;
  if (!s.bodies.alive[i]) {
    for (int j = 0; j < kPoseWidth; ++j) pose[j] = prev[j];
    return {start, {}, facing, 0, 0};
  }
  const float angle = offset(prev[Heading]) + a[kTurn];
  const int turns = static_cast<int>(floorf(angle + 0.5f));
  facing = static_cast<unsigned>(facing + turns) & 3U;
  pose[Heading] = offset(angle - turns);
  pose[Yaw] = a[kYaw];
  pose[Pitch] = a[kPitch];
  for (int j = Work; j < kPoseWidth; ++j) pose[j] = 0;
  for (int j = X; j <= Z; ++j) pose[j] = offset(prev[j]);
  const auto p = travel(s, i, start, a, facing, pose, world);
  const float dx = pose[Vx] = (p.x - start.x) + (pose[X] - offset(prev[X]));
  const float dy = pose[Vy] = (p.y - start.y) + (pose[Y] - offset(prev[Y]));
  const float dz = pose[Vz] = (p.z - start.z) + (pose[Z] - offset(prev[Z]));
  // A full-height step up an obstacle has the same cost as an ordinary climb.
  const float distance = fmaxf(sqrtf(dx * dx + dz * dz), fabsf(dy));
  return {p, aim(pose, facing, !world), facing, distance, fabsf(a[kTurn])};
}

struct Effort {
  const float* prev;
  float* pose;
  float fraction;
  const float* world;

  SIM_HD Outcome operator()(const Scene& s, int i, Interaction action, Point p, Point delta, int site,
                            uint8_t air) const {
    if (world && (action == Interaction::Place || action == Interaction::Push)) {
      if (capsule::occupied(s, world, action == Interaction::Place ? p : p + delta)) return {};
    }
    if (action != Interaction::Dig) return interact(s, i, action, p, delta, site, air);
    const int mat = s.chem.id(s.cells.material[site]);
    if (!p.inside(s.grid) || occupied(s, p, i) || s.chem.empty[mat] || s.tables.hardness[mat] > s.cfg.dig_strength) {
      return {};
    }
    const bool same = prev[SiteX] == p.x && prev[SiteY] == p.y && prev[SiteZ] == p.z && prev[Kind] == mat;
    const float progress = same ? fmaxf(0.f, control(prev[Work])) : 0.f;
    const float effort = fmaxf(0.f, control(fraction));
    const float amount = progress + effort;
    const float cost = s.tables.dig_cost[mat];
    if (amount >= 1) {
      interact(s, i, action, p, delta, site, air);
      if (s.cells.dig_progress[site] == 0) return {cost * (1 - progress), -1, true};
    }
    pose[Work] = amount >= 1 ? amount - 1 : amount;
    pose[SiteX] = static_cast<float>(p.x);
    pose[SiteY] = static_cast<float>(p.y);
    pose[SiteZ] = static_cast<float>(p.z);
    pose[Kind] = static_cast<float>(mat);
    return {cost * effort, -1, effort > 0};
  }
};

SIM_HD inline void execute(const Scene& s, int i, Command a, uint8_t air, const Plan& plan, Effort work) {
  const float cost = s.cfg.move_cost * plan.distance + s.cfg.turn_cost * plan.turn;
  commit(s, i, a, air, plan.end, plan.facing, plan.delta, plan.distance > 0, cost, work);
  if (!work.world && s.bodies.alive[i] && work.pose[Y] > 0) s.bodies.grounded[i] = false;
}

SIM_HD inline void apply(const Scene& scene, const float* motion, const uint8_t* codes, const float* signals, Key key,
                         AgentScratch* scratch, Buffers buffers, size_t start) {
  draw_order(scratch, scene.agents, key);
  buffers.begin(start, scene.agents);
  for (int rank = 0; rank < scene.agents; ++rank) {
    const int i = scratch[rank].order;
    const size_t row = start + i;
    const Command a{motion + row * kMotionWidth, interaction(codes[row]), signals + row * scene.cfg.signal_width()};
    const Effort work{buffers.before + row * kPoseWidth, buffers.after + row * kPoseWidth,
                      buffers.effort ? buffers.effort[row] : 1.f, buffers.world(start)};
    const auto plan = prepare(scene, i, a, work.prev, work.pose, work.world);
    execute(scene, i, a, scene.chem.air, plan, work);
  }
  if (buffers.world(start)) capsule::refresh_support(scene, buffers.world(start));
}
}  // namespace sim::agents::continuous
