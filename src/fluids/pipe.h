#pragma once

#include "worlds/state.h"

namespace sim {

// A pipe cycle follows the shortest liquid path and returns along a gas path.
// Distances are independent of queue order. Ties use -X, +X, -Y, +Y, -Z, +Z.
struct PipeSearch {
  Grid grid;
  const uint8_t* material;
  const uint8_t* gas;
  const uint8_t* remaining;
  const uint8_t* used;
  uint8_t* next;
  int32_t* sources;
  int32_t* scratch;

  SIM_HD int neighbor(int i, int face) const {
    const int j = grid.neighbor(i, face / 2, face % 2 == 0 ? -1 : 1);
    return j < 0 ? i : j;
  }

  SIM_HD void distances(int base, int root, bool through_gas, int32_t* distance, int32_t* queue) const {
    for (int i = 0; i < grid.n; ++i) distance[i] = -1;
    distance[root] = 0;
    queue[0] = root;
    int count = 1;
    for (int step = 0; step < count; ++step) {
      const int i = queue[step];
      for (int face = 0; face < 6; ++face) {
        const int j = neighbor(i, face);
        if (distance[j] >= 0 || used[base + j]) continue;
        const bool allowed = through_gas ? gas[base + j] : material[base + j] == material[base + root];
        if (allowed) {
          distance[j] = distance[i] + 1;
          queue[count++] = j;
        }
      }
    }
  }

  SIM_HD int parent(const int32_t* distance, int i) const {
    for (int face = 0; face < 6; ++face) {
      const int j = neighbor(i, face);
      if (distance[j] == distance[i] - 1) return j;
    }
    return i;
  }

  SIM_HD void run(int w) const {
    const int base = w * grid.n;
    auto* path = sources + base;
    int start = -1;
    for (int i = 0; i < grid.n; ++i) {
      path[i] = i;
      next[base + i] = remaining[base + i];
      if (remaining[base + i] && (start < 0 || grid.y(i) > grid.y(start))) start = i;
    }
    if (start < 0) return;
    auto* liquid = scratch + static_cast<size_t>(base) * 3;
    auto* air = liquid + grid.n;
    auto* queue = air + grid.n;
    const int top = neighbor(start, 3);
    distances(base, start, false, liquid, queue);
    distances(base, top, true, air, queue);
    int end = -1;
    for (int i = 0; i < grid.n; ++i) {
      if (!remaining[base + i] || liquid[i] < 0 || air[neighbor(i, 3)] < 0) continue;
      next[base + i] = 0;
      if (grid.y(i) + 1 < grid.y(start) && (end < 0 || grid.y(i) < grid.y(end))) end = i;
    }
    if (end < 0) return;
    const int outlet = neighbor(end, 3);
    for (int i = end; i != start; i = path[i]) path[i] = parent(liquid, i);
    for (int i = outlet; i != top;) {
      const int j = parent(air, i);
      path[j] = i;
      i = j;
    }
    path[outlet] = end;
    path[start] = top;
  }
};

void find_pipe_cycles(const PipeSearch& search);

}  // namespace sim
