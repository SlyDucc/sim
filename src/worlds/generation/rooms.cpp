// Build the physical rooms and landmarks for the agent tasks.
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "worlds/generation/internal.h"

namespace sim::generation {
namespace {

using Column = std::pair<int, int>;
using std::to_string;

struct Rect {
  int x0, x1, z0, z1;
};

std::vector<Column> columns(Rect area) {
  std::vector<Column> result;
  for (int x = area.x0; x < area.x1; ++x) {
    for (int z = area.z0; z < area.z1; ++z) result.emplace_back(x, z);
  }
  return result;
}

struct Room {
  WorldCanvas world;
  int side{};

  Position position(int x, int z) const {
    const int last = world.grid.nx - 1;
    if (side == 1) return {last - x, 3, last - z};
    if (side == 2) return {last - z, 3, x};
    if (side == 3) return {z, 3, last - x};
    return {x, 3, z};
  }

  void paint(Column column, int y0, int y1, uint8_t material) const {
    const auto point = position(column.first, column.second);
    for (int y = y0; y < y1; ++y) world.set(point[0], y, point[2], material);
  }

  void fill(Rect area, int y0, int y1, uint8_t material) const {
    for (int x = area.x0; x < area.x1; ++x) {
      for (int z = area.z0; z < area.z1; ++z) paint({x, z}, y0, y1, material);
    }
  }

  void floor(uint8_t material) const { fill({1, world.grid.nx - 1, 1, world.grid.nz - 1}, 1, 3, material); }

  int index(int x, int z) const {
    const auto point = position(x, z);
    return point[0] * world.grid.nz + point[2];
  }

  FloorMask mask(Rect area) const {
    FloorMask result(static_cast<size_t>(world.grid.nx) * world.grid.nz);
    for (int x = area.x0; x < area.x1; ++x) {
      for (int z = area.z0; z < area.z1; ++z) result[index(x, z)] = 1;
    }
    return result;
  }
};

void check_square(Grid grid, const std::string& task, int width, int height) {
  if (grid.nx != grid.nz) {
    throw std::invalid_argument(task + " rotation needs a square grid, got " + to_string(grid.nx) + " by " +
                                to_string(grid.nz));
  }
  if (grid.nx < width || grid.ny < height) {
    throw std::invalid_argument(task + " needs a grid of at least " + to_string(width) + " by " + to_string(height) +
                                " by " + to_string(width) + ", got " + to_string(grid.nx) + " by " +
                                to_string(grid.ny) + " by " + to_string(grid.nz));
  }
}

int draw_side(Draws& rng, const WorldOptions& options) {
  const int side = options.side ? *options.side : rng.integer(0, 4);
  if (side < 0 || side > 3) throw std::invalid_argument("side must be 0, 1, 2, or 3, not " + to_string(side));
  return side;
}

void check_bricks(int count) {
  if (count < 1) throw std::invalid_argument("n_bricks must be at least 1, not " + to_string(count));
}

WorldLayout stage2(WorldCanvas world, const WorldOptions& options) {
  const Grid grid = world.grid;
  const int agents = options.agents;
  const int interior = (grid.nx - 2) * (grid.nz - 2);
  const int cues = options.per_cue.value_or(std::clamp(interior / 10, 4, 36));
  if (agents < 1) throw std::invalid_argument("n_agents must be 1 or more, not " + to_string(agents));
  if (cues < 0) throw std::invalid_argument("per_cue must be 0 or more, not " + to_string(cues));
  if (agents > grid.nx - 2) {
    throw std::invalid_argument("only " + to_string(grid.nx - 2) + " distinct spawn cells for " + to_string(agents) +
                                " agents on this grid");
  }
  if (2LL * cues > interior - agents) {
    throw std::invalid_argument("per_cue " + to_string(cues) + " needs " + to_string(2LL * cues) +
                                " floor columns, only " + to_string(interior - agents) + " free");
  }
  if (grid.ny < 6) throw std::invalid_argument("stage2 needs room for an interior standing row at y=3");

  WorldLayout layout;
  const Room room{world, 0};
  room.floor(material_id("soil"));
  // Match linspace followed by ties-to-even rounding, including its order of operations.
  const double stride = agents > 1 ? static_cast<double>(grid.nx - 3) / (agents - 1) : 0;
  for (int i = 0; i < agents - 1; ++i) {
    const int x = static_cast<int>(std::nearbyint(i * stride + 1));
    layout.spawn.push_back({x, 3, grid.nz / 2});
  }
  layout.spawn.push_back({agents == 1 ? grid.nx / 2 : grid.nx - 2, 3, grid.nz / 2});
  if (cues == 0) return layout;
  std::vector<Column> free;
  size_t next = 0;
  for (int x = 1; x < grid.nx - 1; ++x) {
    for (int z = 1; z < grid.nz - 1; ++z) {
      if (next < layout.spawn.size() && layout.spawn[next] == Position{x, 3, z}) {
        ++next;
      } else {
        free.emplace_back(x, z);
      }
    }
  }
  Draws(world.seed).shuffle(free);
  for (int i = 0; i < cues; ++i) {
    room.paint(free[i], 3, 4, material_id("fruit"));
    room.paint(free[i + cues], 3, 4, material_id("seed"));
  }
  return layout;
}

WorldLayout stage3(WorldCanvas world, const WorldOptions& options) {
  check_square(world.grid, "stage3", 12, 6);
  Draws rng(world.seed);
  const Room room{world, draw_side(rng, options)};
  const int n = world.grid.nx;
  const int berm = 6 + rng.integer(-1, 2);
  const int z0 = n / 2 - 4, z1 = n / 2 + 4;
  const Column spawn{n / 2 + 2, n / 2 - 1};
  auto terrace = columns({berm + 2, n - 2, z0, z1});
  std::erase(terrace, spawn);
  if (terrace.empty()) throw std::invalid_argument("no terrace column left for the dry seed on this grid");
  rng.shuffle(terrace);
  const Column seed = terrace.front();
  Column drain{berm + 2, n / 2};
  if (drain == seed) ++drain.first;

  room.floor(material_id("soil"));
  room.fill({1, berm + 1, z0 - 1, z1 + 1}, 1, 5, material_id("rock"));
  room.fill({2, berm, z0, z1}, 3, 5, material_id("water"));
  room.fill({berm, berm + 1, z0, z1}, 3, 4, material_id("clay"));
  room.paint(seed, 3, 4, material_id("seed"));
  room.paint(drain, 2, 3, material_id("air"));

  WorldLayout layout;
  layout.spawn.push_back(room.position(spawn.first, spawn.second));
  std::vector<Position> ridge;
  for (int z = z0; z < z1; ++z) ridge.push_back(room.position(berm, z));
  layout.fields["berm"] = std::move(ridge);
  layout.fields["berm_mask"] = room.mask({berm, berm + 1, z0, z1});
  layout.fields["terrace_mask"] = room.mask({berm + 1, n - 1, 1, n - 1});
  layout.fields["side"] = room.side;
  return layout;
}

WorldLayout communication(WorldCanvas world, const WorldOptions& options) {
  check_square(world.grid, "comm", 14, 8);
  Draws rng(world.seed);
  const int side = options.side ? *options.side : rng.integer(0, 4);
  const int food = options.food_side ? *options.food_side : rng.integer(0, 2);
  if (side < 0 || side > 3 || food < 0 || food > 1) {
    throw std::invalid_argument("side must be 0..3 and food_side 0..1, got " + to_string(side) + ", " +
                                to_string(food));
  }
  const Room room{world, side};
  const int n = world.grid.nx, cx = n / 2;
  const int glass = n >= 16 ? 5 : 4;
  const int front = glass + 1, back = front + glass;
  const Rect west{2, cx - 1, front, back}, east{cx + 1, n - 2, front, back};
  const auto rock = material_id("rock"), air = material_id("air"), fruit = material_id("fruit");
  room.floor(rock);
  room.fill({1, n - 1, glass, back + 1}, 1, 6, rock);
  room.fill(west, 1, 6, air);
  room.fill(east, 1, 6, air);
  room.fill({cx - 2, cx + 3, glass, front}, 3, 6, material_id("glass"));
  room.fill({3, n - 3, back - 2, back - 1}, 1, 6, rock);
  for (const int x : {cx - 3, cx + 1}) room.fill({x, x + 2, back, back + 1}, 3, 6, air);
  for (const int x : {cx - 3, cx + 3}) room.fill({x, x + 1, glass - 2, glass}, 3, 6, rock);
  room.fill({cx - 3, cx + 4, glass - 3, glass - 2}, 3, 6, rock);

  auto sites = columns(food == 0 ? Rect{3, west.x1, front, back - 2} : Rect{east.x0, n - 3, front, back - 2});
  rng.shuffle(sites);
  for (size_t i = 0; i < std::min<size_t>(8, sites.size()); ++i) room.paint(sites[i], 1, 2, fruit);
  const int x = food == 0 ? cx - 4 : cx + 1;
  room.fill({x, x + 3, front, front + 2}, 1, 6, fruit);

  WorldLayout layout;
  layout.spawn = {room.position(cx, glass - 1), room.position(cx, n - 2)};
  layout.fields["west_mask"] = room.mask(west);
  layout.fields["east_mask"] = room.mask(east);
  layout.fields["side"] = side;
  layout.fields["food_side"] = food;
  constexpr int kScoutFacing[] = {1, 3, 2, 0};
  const int facing = kScoutFacing[side];
  layout.fields["init_facing"] = std::vector<int32_t>{facing, (facing + 2) % 4};
  return layout;
}

struct Garden {
  std::vector<Column> beds;
  Column seed;
  std::vector<Column> bricks;
};

Garden garden(Draws& rng, int center, int breach, int width, int count) {
  Garden garden;
  std::vector<Column> dry;
  for (int x = 5; x <= center; ++x) {
    for (int z = center - 5; z < center + 5; ++z) {
      if (x < center - 1 && z >= center - 2 && z < center + 2) continue;
      garden.beds.emplace_back(x, z);
      if (x >= center - 1 && (z == center - 3 || z == center + 2)) dry.emplace_back(x, z);
    }
  }
  garden.seed = dry[rng.integer(0, static_cast<int>(dry.size()))];
  // Shuffle the near beds before removing the approach, so the draw order is independent of breach width.
  std::vector<Column> candidates, other;
  for (auto [x, z] : garden.beds) {
    if (z < center - 3 || z > center + 2 || (x == center && z == center) || Column{x, z} == garden.seed) continue;
    if (x >= center - 2 && z >= breach - 2 && z <= breach + 3) {
      candidates.emplace_back(x, z);
    } else {
      other.emplace_back(x, z);
    }
  }
  rng.shuffle(candidates);
  candidates.insert(candidates.end(), other.begin(), other.end());
  for (int z = center - 2; z < center + 2; ++z) candidates.emplace_back(center - 2, z);
  for (auto [x, z] : candidates) {
    if (z == breach || (x == center && z >= breach && z < breach + width)) continue;
    garden.bricks.emplace_back(x, z);
    if (garden.bricks.size() == static_cast<size_t>(count)) return garden;
  }
  throw std::invalid_argument("garden too small to place " + to_string(count) + " bricks near the breach");
}

WorldLayout building(WorldCanvas world, const WorldOptions& options) {
  check_square(world.grid, "building", 14, 8);
  Draws rng(world.seed);
  const Room room{world, draw_side(rng, options)};
  const int width = options.breach_width, count = options.n_bricks.value_or(4);
  if (width != 1 && width != 2) throw std::invalid_argument("breach_width must be 1 or 2, not " + to_string(width));
  check_bricks(count);
  const int n = world.grid.nx, center = n / 2, east = center + 1;
  const int breach = center - 1 + rng.integer(-1, 2);
  const auto plot = garden(rng, center, breach, width, count);
  const Rect pit{east + 1, n - 1, 2, n - 2}, opening{east, east + 1, breach, breach + width};
  const auto rock = material_id("rock"), air = material_id("air"), soil = material_id("soil");
  room.floor(soil);
  room.fill(pit, 1, 4, air);
  room.fill({1, 7, center - 4, center + 4}, 1, 3, rock);
  FloorMask beds(static_cast<size_t>(n) * n);
  for (auto [x, z] : plot.beds) {
    room.paint({x, z}, 1, 3, soil);
    beds[room.index(x, z)] = 1;
  }
  room.fill({1, 2, center - 4, center + 4}, 3, 5, rock);
  for (int z : {center - 4, center + 3, 2, n - 3}) room.fill({1, east + 1, z, z + 1}, 3, 5, rock);
  room.fill({east, east + 1, 2, n - 2}, 2, 5, rock);
  room.fill(opening, 3, 4, air);
  room.fill({2, 5, center - 3, center + 3}, 3, 5, material_id("water"));
  for (auto [x, z] : plot.bricks) {
    room.paint({x, z}, 1, 3, soil);
    room.paint({x, z}, 3, 4, material_id("brick"));
    beds[room.index(x, z)] = 1;
  }
  room.paint(plot.seed, 3, 4, material_id("seed"));

  WorldLayout layout;
  layout.spawn.push_back(room.position(center, center));
  layout.fields["breach_mask"] = room.mask(opening);
  layout.fields["garden_soil_mask"] = std::move(beds);
  layout.fields["pit_mask"] = room.mask(pit);
  layout.fields["side"] = room.side;
  return layout;
}

WorldLayout step_up(WorldCanvas world, const WorldOptions& options) {
  check_square(world.grid, "step-up", 12, 10);
  const int height = options.ledge_height, count = options.n_bricks.value_or(14);
  if (height != 2 && height != 3) throw std::invalid_argument("ledge_height must be 2 or 3, not " + to_string(height));
  check_bricks(count);
  Draws rng(world.seed);
  const Room room{world, draw_side(rng, options)};
  const int n = world.grid.nx, ledge = n / 2 + 1 + rng.integer(-1, 2), top = 3 + height;
  const Rect plateau{ledge, n - 1, 1, n - 1};
  auto bricks = columns({2, ledge - 1, 2, n - 2});
  if (bricks.size() < 2) throw std::invalid_argument("grid too small for a near floor beside the ledge");
  const int start = rng.permutation(static_cast<int>(bricks.size())).front();
  const auto [x, z] = bricks[start];
  bricks.erase(bricks.begin() + start);
  rng.shuffle(bricks);
  bricks.resize(std::min(bricks.size(), static_cast<size_t>(count)));
  auto orchard = columns({ledge + 1, n - 1, 1, n - 1});
  if (orchard.size() < 12) throw std::invalid_argument("grid too small for a twelve-fruit orchard on the plateau");
  rng.shuffle(orchard);
  orchard.resize(12);

  room.floor(material_id("soil"));
  room.fill(plateau, 3, top, material_id("rock"));
  const auto fruit = material_id("fruit"), brick = material_id("brick");
  for (auto point : orchard) room.paint(point, top, top + 1, fruit);
  rng.shuffle(orchard);
  for (int i = 0; i < 6; ++i) room.paint(orchard[i], top + 1, top + 2, fruit);
  for (auto point : bricks) room.paint(point, 3, 4, brick);

  WorldLayout layout;
  layout.spawn.push_back(room.position(x, z));
  layout.fields["apron_mask"] = room.mask({ledge - 1, ledge, 1, n - 1});
  layout.fields["plateau_mask"] = room.mask(plateau);
  layout.fields["top_y"] = top;
  layout.fields["ledge_height"] = height;
  layout.fields["side"] = room.side;
  return layout;
}

}  // namespace

WorldLayout room(WorldCanvas world, const WorldOptions& options) {
  if (options.preset == "stage2") return stage2(world, options);
  if (options.preset == "stage3") return stage3(world, options);
  if (options.preset == "comm") return communication(world, options);
  if (options.preset == "building") return building(world, options);
  if (options.preset == "step_up") return step_up(world, options);
  throw std::invalid_argument("unknown room preset: " + std::string(options.preset));
}

}  // namespace sim::generation
