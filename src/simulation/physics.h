#pragma once

#include "simulation/random.h"
#include "worlds/state.h"

namespace sim {

struct Coefficients {
  const uint8_t* downhill_rank{};
  const float* heat_share{};
};

struct Scratch {
  std::byte* data;
  size_t plane_bytes;

  template <class T>
  SIM_HD T* get(int plane) const {
    return reinterpret_cast<T*>(data + plane * plane_bytes);
  }
};

struct Phase {
  Key key{};
  Key draws[6]{};
  int phase{};
  bool active{};
  uint32_t heat_seed{};
};

struct Pass {
  Grid grid{};
  Cells cells;
  Chemistry chem;
  Scratch scratch{};
  const Phase* phases{};
  Coefficients coefficients{};

  SIM_HD bool active(int w) const { return phases[w].active; }
  SIM_HD int phase(int w) const { return phases[w].phase; }
  SIM_HD Key key(int w) const { return phases[w].key; }
  SIM_HD Key draw(int w, int j) const { return phases[w].draws[j]; }

  // Only the default draw type changes with JAX x64. Compare before narrowing the sample.
  SIM_HD bool trial(int w, int j, uint64_t index, float chance) const {
    const Key k = draw(w, j);
    return chem.x64_draws ? uniform64(k, index) < chance : uniform(k, index) < chance;
  }

  SIM_HD int choice(int w, int j, uint64_t index, int bound) const {
    const Key k = draw(w, j);
    return chem.x64_draws ? randint64(k, index, bound) : randint(k, index, bound);
  }
};

}  // namespace sim
