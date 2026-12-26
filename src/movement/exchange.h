#pragma once

#include "worlds/state.h"

namespace sim::movement {

SIM_HD inline void exchange(Cells cells, int a, int b) {
  const auto tmp = cells.load(a);
  cells.store(a, cells.load(b));
  cells.store(b, tmp);
}

}  // namespace sim::movement
