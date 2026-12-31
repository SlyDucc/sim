// Sweep a moving disk against upright bodies and the rounded outline of each solid cell.
#pragma once

#include <cmath>

#include "agents/environment.h"

namespace sim::agents::capsule {

// Keep contact arithmetic local to the starting cell. The tolerance covers float roundoff at cell boundaries.
inline constexpr float kTolerance = 1.e-6f;

struct Vector {
  float x, z;

  SIM_HD Vector operator+(Vector v) const { return {x + v.x, z + v.z}; }
  SIM_HD Vector operator-(Vector v) const { return {x - v.x, z - v.z}; }
  SIM_HD Vector operator*(float t) const { return {x * t, z * t}; }
  SIM_HD float dot(Vector v) const { return x * v.x + z * v.z; }
};

SIM_HD inline float edge(float value) { return fmaxf(-0.5f, fminf(0.5f, value)); }

SIM_HD inline Vector from_cell(Vector v) { return {v.x - edge(v.x), v.z - edge(v.z)}; }

// Slice the rounded part at a fixed distance from its axis. Tangency leaves room to slide.
SIM_HD inline float section(float radius, float distance_squared) {
  const float squared = radius * radius - distance_squared;
  return squared > kTolerance ? sqrtf(squared) : 0.f;
}

struct Sweep {
  Vector velocity;
  float time = 1.f;
  Vector normal{};

  // Use the smaller root of |offset + velocity*t|^2 = radius^2. The factored form also works near contact.
  SIM_HD void circle(Vector offset, float radius) {
    const float approaching = -offset.dot(velocity);
    if (approaching <= 0 || approaching * approaching <= kTolerance * kTolerance * velocity.dot(velocity)) return;
    const float cross = offset.x * velocity.z - offset.z * velocity.x;
    const float discriminant = radius * radius * velocity.dot(velocity) - cross * cross;
    if (discriminant <= 0) return;
    const float gap = offset.dot(offset) - radius * radius;
    const float t = fmaxf(0.f, gap / (approaching + sqrtf(discriminant)));
    if (t >= time) return;
    const auto hit = offset + velocity * t;
    if (hit.dot(hit) == 0) return;
    time = t;
    normal = hit;
  }

  SIM_HD static float enter(float pos, float speed, float radius) {
    const float extent = 0.5f + radius;
    if (speed > 0) return (-extent - pos) / speed;
    if (speed < 0) return (extent - pos) / speed;
    return fabsf(pos) <= extent ? -1.f : 1.f;
  }

  SIM_HD void cell(Vector offset, float radius) {
    const float tx = enter(offset.x, velocity.x, radius), tz = enter(offset.z, velocity.z, radius);
    const float t = fmaxf(0.f, fmaxf(tx, tz));
    if (t >= time) return;
    const auto at = offset + velocity * t;
    const auto n = from_cell(at);
    if (fabsf(n.x) > radius + kTolerance || fabsf(n.z) > radius + kTolerance) return;
    // Entry outside both face strips: only the disk around this corner can be hit first.
    if (n.x != 0 && n.z != 0) {
      circle(offset - Vector{edge(at.x), edge(at.z)}, radius);
    } else if (n.dot(velocity) < 0) {
      time = t;
      normal = n;
    }
  }

  SIM_HD Vector slide() const {
    const auto remaining = velocity * (1 - time);
    // Project directly onto the tangent. Subtracting the normal can leave a tiny inward velocity at a wall.
    const Vector tangent{-normal.z, normal.x};
    return tangent * (remaining.dot(tangent) / tangent.dot(tangent));
  }
};

}  // namespace sim::agents::capsule
