#pragma once

#include "agents/types.h"

namespace sim::agents {

// All pointers in a scene start at one world. Agent indices are local to that world.
template <bool ReadOnly>
struct WorldView {
  Grid grid{};
  CellFields<ReadOnly> cells;
  BodyFields<ReadOnly> bodies;
  Chemistry chem;
  BodyTables tables;
  BodyConfig cfg;
  int agents{};

  SIM_HD WorldView<true> read() const { return {grid, cells.read(), bodies.read(), chem, tables, cfg, agents}; }
};

using Scene = WorldView<false>;
using ReadScene = WorldView<true>;

// A world only needs this scratch until settlement completes.
struct AgentScratch {
  float crush;
  int32_t lift;
  int32_t order;
  uint32_t random;
};

}  // namespace sim::agents
