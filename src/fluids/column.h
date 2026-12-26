#pragma once

#include "fluids/flow.h"

namespace sim::fluid {

// One worker walks a column from the bottom. It keeps the original upper density
// across a swap so competing transfers always give priority to the lower face.
template <class Exec>
void column(const Exec& exec, Pass p, bool initialize = false) {
  const auto g = p.grid;
  exec.each("column flow", g.worlds, g.nx * g.nz, [=] SIM_DEVICE(int w, int col) {
    const auto c = p.cells.world(g, w);
    const auto& chem = p.chem;
    const float dx = *chem.cell_size_m, dt = *chem.tick_s;
    int i = g.index(col / g.nz, 0, col % g.nz);
    float lower = fluid_density(c, chem, i);
    float mu = chem.viscosity[chem.id(c.material[i])];
    bool previous = false;
    for (int y = 0; y < g.ny - 1; ++y, i += g.nz) {
      const int j = i + g.nz;
      const int f = exchange_index(g, i);
      const float upper = fluid_density(c, chem, j);
      const float next_mu = chem.viscosity[chem.id(c.material[j])];
      float speed = 0, pending = 0;
      if (!initialize && lower > 0 && upper > lower && !previous) {
        const float support = divide(c.pressure_pa[i] - c.pressure_pa[j], dx);
        const float acceleration = divide(support, upper) - kGravity;
        const float drag = divide(mu + next_mu, upper) * (1.f / (dx * dx));
        const float predicted =
            divide(chem.multiply_add(dt, acceleration, c.exchange_m_s[f]), chem.multiply_add(dt, drag, 1.f));
        if (predicted < -kRestSpeed) {
          speed = predicted;
          pending = c.exchange_displacement[f] + bound_delta(divide(speed * dt, dx));
        }
      }
      const bool accepted = pending <= -1.f;
      if (accepted) {
        movement::exchange(c, i, j);
        if (y > 0) c.exchange_m_s[f - g.nz] = c.exchange_displacement[f - g.nz] = 0;
      }
      c.exchange_m_s[f] = accepted ? 0 : speed;
      c.exchange_displacement[f] = accepted ? 0 : pending;
      previous = accepted;
      lower = upper;
      mu = next_mu;
    }
    float load = 0;
    for (int y = g.ny - 1; y >= 0; --y, i -= g.nz) {
      const float rho = fluid_density(c, chem, i);
      load = rho > 0 ? chem.multiply_add(rho, kGravity * dx, load) : 0;
      c.pressure_pa[i] = load;
    }
  });
}

}  // namespace sim::fluid
