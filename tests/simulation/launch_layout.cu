// Verify the byte offsets used by the release PTX checks with the CUDA compiler.
#include <cstddef>

#include "fluids/pipe.h"
#include "movement/movement.cuh"
#include "simulation/physics.h"

namespace sim {

static_assert(sizeof(int32_t) == 4);
static_assert(offsetof(PipeSearch, grid) == 0 && offsetof(Grid, worlds) == 16);
static_assert(offsetof(Pass, grid) == 0 && offsetof(Pass, phases) == 592);
static_assert(offsetof(Grid, nx) == 0 && offsetof(Grid, ny) == 4 && offsetof(Grid, nz) == 8);
static_assert(offsetof(movement::PlaneTiles, tiles_x) == 16 && offsetof(movement::PlaneTiles, tiles_z) == 20);
static_assert(sizeof(Phase) == 68 && offsetof(Phase, active) == 60);

}  // namespace sim
