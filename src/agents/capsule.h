// Solve ground support, head clearance and continuous body contacts in one world's action order.
#pragma once

#include "agents/actions.h"
#include "agents/sweep.h"

namespace sim::agents::continuous {
enum Field : uint8_t { X, Y, Z, Vx, Vy, Vz, Heading, Pitch, Yaw, Work, SiteX, SiteY, SiteZ, Kind };
static_assert(Kind + 1 == kPoseWidth);

SIM_HD inline float offset(float value) { return fmaxf(-0.5f, fminf(0.49999994f, action_detail::control(value))); }
}  // namespace sim::agents::continuous

namespace sim::agents::capsule {
using action_detail::Point;
using action_detail::position;
using continuous::X;
using continuous::Y;
using continuous::Z;

SIM_HD inline int floor_cell(float value) { return static_cast<int>(floorf(value)); }

inline constexpr float kSegment = kBodyHeight - 2.f * kBodyRadius;
static_assert(kSegment >= 0.f);

SIM_HD inline float surface(float horizontal, float vertical) {
  // The aim ray exits the straight part or the hemisphere in the direction of the pitch.
  constexpr float kHalf = 0.5f * kSegment;
  if (vertical * kBodyRadius <= horizontal * kHalf) return kBodyRadius / horizontal;
  return kHalf * vertical + sqrtf(kBodyRadius * kBodyRadius - kHalf * kHalf * horizontal * horizontal);
}

struct Body {
  Vector center;
  float feet;

  SIM_HD float gap(float bottom, float top) const {
    const float low = feet + kBodyRadius, high = feet + (kBodyHeight - kBodyRadius);
    return fmaxf(0.f, fmaxf(bottom - high, low - top));
  }

  SIM_HD float radius_at(int y) const {
    const float distance = gap(y, y + 1);
    return section(kBodyRadius, distance * distance);
  }

  SIM_HD bool intersects_cell() const {
    const auto delta = from_cell(center);
    const float vertical = gap(0, 1);
    return delta.dot(delta) + vertical * vertical < kBodyRadius * kBodyRadius - kTolerance;
  }
};

SIM_HD inline Body relative(const Scene& s, const float* poses, Point origin, int i) {
  const auto p = position(s.bodies, i);
  const float* pose = poses + static_cast<size_t>(i) * kPoseWidth;
  return {
      {int64_t{p.x} - origin.x + continuous::offset(pose[X]), int64_t{p.z} - origin.z + continuous::offset(pose[Z])},
      int64_t{p.y} - origin.y + continuous::offset(pose[Y])};
}

SIM_HD inline bool occupied(const Scene& s, const float* poses, Point cell) {
  for (int i = 0; i < s.agents; ++i) {
    if (!s.bodies.alive[i]) continue;
    const auto body = relative(s, poses, cell, i);
    if (body.intersects_cell()) return true;
  }
  return false;
}

struct Column {
  float floor = -2.f;
  float ceiling = 3.f;
  float buried = -2.f;
  float ledge = -3.f;

  // An obstacle excludes an interval of foot heights at the current horizontal position.
  SIM_HD void exclude(float feet, float low, float high, float surface = -3.f) {
    if (feet >= high - kTolerance) {
      if (high > floor) {
        floor = high;
        ledge = surface;
      }
    } else if (feet <= low + kTolerance) {
      ceiling = fminf(ceiling, low);
    } else {
      buried = fmaxf(buried, high);
    }
  }

  SIM_HD bool blocked() const { return buried > -2.f; }
};

// The cell center is the horizontal origin. Vertically the origin is the bottom face under the feet.
struct Bounds {
  int left, right;

  SIM_HD explicit Bounds(float start, float speed = 0)
      : left(floor_cell(0.5f + start + fminf(0.f, speed) - kBodyRadius)),
        right(floor_cell(0.5f + start + fmaxf(0.f, speed) + kBodyRadius)) {}
};

struct Space {
  const Scene& scene;
  const float* poses;
  Point origin;
  int self;

  SIM_HD bool solid(int x, int y, int z) const {
    const auto p = origin + Point{x, y, z};
    return !p.inside(scene.grid) || !action_detail::passable(scene, p);
  }

  SIM_HD Column column(Body body) const {
    Column limits;
    const Bounds xs(body.center.x), zs(body.center.z);
    const int bottom = floor_cell(body.feet - 1), top = floor_cell(body.feet + kBodyHeight + 1);
    for (int x = xs.left; x <= xs.right; ++x) {
      for (int z = zs.left; z <= zs.right; ++z) {
        const auto delta = from_cell({body.center.x - x, body.center.z - z});
        const float cap = section(kBodyRadius, delta.dot(delta));
        if (cap == 0) continue;
        const float inset = kBodyRadius - cap;
        for (int y = bottom; y <= top; ++y) {
          if (solid(x, y, z)) limits.exclude(body.feet, y - kBodyHeight + inset, y + 1 - inset, y + 1);
        }
      }
    }
    for (int i = 0; i < scene.agents; ++i) {
      if (i == self || !scene.bodies.alive[i]) continue;
      const auto other = relative(scene, poses, origin, i);
      const auto delta = body.center - other.center;
      const float cap = section(2.f * kBodyRadius, delta.dot(delta));
      if (cap == 0) continue;
      const float height = kSegment + cap;
      limits.exclude(body.feet, other.feet - height, other.feet + height);
    }
    return limits;
  }

  SIM_HD bool supported(Body body, const Column& limits) const {
    return body.feet <= limits.floor + kTolerance || action_detail::state(scene, origin) == kLiquid;
  }

  SIM_HD Sweep terrain(Body body, Vector speed) const {
    Sweep sweep{speed};
    const Bounds xs(body.center.x, speed.x), zs(body.center.z, speed.z);
    const int bottom = floor_cell(body.feet + kTolerance), top = floor_cell(body.feet + kBodyHeight - kTolerance);
    for (int x = xs.left; x <= xs.right; ++x) {
      for (int z = zs.left; z <= zs.right; ++z) {
        float radius = 0.f;
        for (int y = bottom; y <= top; ++y) {
          if (solid(x, y, z)) radius = fmaxf(radius, body.radius_at(y));
        }
        if (radius > 0) sweep.cell({body.center.x - x, body.center.z - z}, radius);
      }
    }
    return sweep;
  }

  SIM_HD Sweep contact(Body body, Vector speed) const {
    auto sweep = terrain(body, speed);
    for (int i = 0; i < scene.agents; ++i) {
      if (i == self || !scene.bodies.alive[i]) continue;
      const auto other = relative(scene, poses, origin, i);
      const float gap = fmaxf(0.f, fabsf(body.feet - other.feet) - kSegment);
      const float radius = section(2.f * kBodyRadius, gap * gap);
      if (radius > 0) sweep.circle(body.center - other.center, radius);
    }
    return sweep;
  }

  SIM_HD void walk(Body& body, Vector speed) const {
    // At a wedge, stop at the last safe point if successive tangents still meet another surface.
    for (int hit = 0; hit < 4 && speed.dot(speed) > 0; ++hit) {
      const auto sweep = contact(body, speed);
      body.center = body.center + speed * sweep.time;
      if (sweep.time == 1) return;
      speed = sweep.slide();
    }
  }

  SIM_HD void follow_floor(Body& body, Vector speed, const Column& limits) const {
    if (speed.dot(speed) == 0) return;
    // Clear only the curved portion of the current support. Otherwise the same edge becomes a wall
    // on the return trip. A higher block still requires a jump.
    const float original = body.feet;
    if (original <= limits.floor + kTolerance && limits.ledge > original) {
      body.feet = fminf(limits.ledge, limits.ceiling);
    }
    walk(body, speed);
    const auto end = column(body);
    if (fabsf(end.ledge - body.feet) <= kTolerance) {
      body.feet = end.floor;
    } else if (body.feet > original) {
      body.feet = fmaxf(original, end.floor);
    }
  }

  SIM_HD void move(Body& body, Vector speed, float jump) const {
    const auto limits = column(body);
    if (limits.blocked()) return;
    if (!supported(body, limits)) {
      body.feet = fmaxf(limits.floor, body.feet - 1);
      return;
    }
    if (jump > 0) {
      const float rise = fmaxf(0.f, fminf(jump, limits.ceiling - body.feet));
      const bool climb = rise == 1 && terrain(body, speed).time < 1;
      body.feet += rise;
      if (!climb && rise > 0) return;
    }
    follow_floor(body, speed, limits);
  }
};

SIM_HD inline Point store(Point origin, Body body, float* pose) {
  const Point shift{floor_cell(body.center.x + 0.5f), floor_cell(body.feet + 0.5f), floor_cell(body.center.z + 0.5f)};
  pose[X] = continuous::offset(body.center.x - shift.x);
  pose[Y] = continuous::offset(body.feet - shift.y);
  pose[Z] = continuous::offset(body.center.z - shift.z);
  return origin + shift;
}

SIM_HD inline bool grounded(const Scene& s, const float* poses, int i) {
  const auto p = position(s.bodies, i);
  const Space space{s, poses, p, i};
  const auto body = relative(s, poses, p, i);
  return space.supported(body, space.column(body));
}

SIM_HD inline void refresh_support(const Scene& s, const float* poses) {
  for (int i = 0; i < s.agents; ++i) {
    if (s.bodies.alive[i]) s.bodies.grounded[i] = grounded(s, poses, i);
  }
}

SIM_HD inline float inset(float value) {
  constexpr float kMargin = 0.5f - kBodyRadius;
  return fminf(kMargin, fmaxf(-kMargin, value));
}

// A material update can clip the rim or cover the whole cell. Correct the offset within this cell before
// trying the ordinary one-cell lift. If there is no clearance, the agent takes crush damage.
SIM_HD inline bool clear_contact(const Space& space, Body& body) {
  const auto limits = space.column(body);
  if (!limits.blocked()) return true;
  const Vector inside{inset(body.center.x), inset(body.center.z)};
  const Body fitted{inside, fminf(1.f - kBodyHeight, fmaxf(0.f, body.feet))};
  if (!space.column(fitted).blocked()) {
    body = fitted;
    return true;
  }
  Body lifted{body.center, limits.buried};
  if (lifted.feet > 1 + kTolerance) return false;
  if (space.column(lifted).blocked()) {
    lifted.center = inside;
    if (space.column(lifted).blocked()) return false;
  }
  body = lifted;
  return true;
}

SIM_HD inline void contacts(const Scene& s, AgentScratch* scratch, float* poses) {
  for (int i = 0; i < s.agents; ++i) {
    if (!s.bodies.alive[i]) continue;
    const auto p = position(s.bodies, i);
    auto body = relative(s, poses, p, i);
    const bool clear = clear_contact({s, poses, p, i}, body);
    const auto end = store(p, body, poses + static_cast<size_t>(i) * kPoseWidth);
    scratch[i].crush = clear ? 0.f : s.cfg.crush_damage;
    scratch[i].lift = end.y - p.y;
    s.bodies.pos[3 * static_cast<size_t>(i) + 1] = end.y;
  }
  refresh_support(s, poses);
}

}  // namespace sim::agents::capsule
