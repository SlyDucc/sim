#include "simulation/simulation.h"

#include <limits>
#include <stdexcept>

#include "fluids/pipe.h"
#include "simulation/advance.h"

namespace sim {
namespace {
struct Cpu {
  void tick(int) const {}
  template <class Fn>
  void each(const char*, int, int size, const Fn& fn) const {
    for (int i = 0; i < size; ++i) fn(0, i);
  }
};
}  // namespace

Grid make_grid(int nx, int ny, int nz, int worlds) {
  constexpr int kLimit = std::numeric_limits<int>::max();
  if (worlds < 0) throw std::invalid_argument("negative world count");
  int n = 1;
  for (const int extent : {nx, ny, nz}) {
    if (extent < 4 || extent % 2 || extent > kLimit / n) {
      throw std::invalid_argument("expected even grid axes >= 4 and int32 indices");
    }
    n *= extent;
  }
  if (worlds > kLimit / n) throw std::invalid_argument("too many cells for int32 indexing");
  return {nx, ny, nz, n, worlds};
}

size_t workspace_bytes(Grid grid, int kinds, bool fluid) {
  const auto g = make_grid(grid.nx, grid.ny, grid.nz, grid.worlds);
  if (g.n != grid.n || kinds <= 0 || kinds > 256) throw std::invalid_argument("invalid grid volume or catalog size");
  if (!grid.worlds) return 0;
  static_assert(sizeof(size_t) >= 8);
  return detail::bytes_per_world(g, fluid) * g.worlds + sizeof(float) * kinds * kinds + kinds;
}

void detail::validate(const Batch& batch, const Schedule& schedule, std::span<std::byte> workspace) {
  const auto& c = batch.cells;
  const auto& chem = batch.chem;
  const bool fluid = c.pressure_pa != nullptr;
  const size_t bytes = workspace_bytes(batch.grid, chem.kinds, fluid);
  if (!bytes) return;
  if (workspace.size() < bytes || reinterpret_cast<uintptr_t>(workspace.data()) % alignof(float) != 0) {
    throw std::invalid_argument("missing or misaligned simulation workspace");
  }
  const auto first = schedule.ops[0];
  const bool projection = schedule.direct && (first == Operation::Relax || first == Operation::Project);
  const bool column = schedule.direct && (first == Operation::Column || first == Operation::InitColumn);
  const bool light = schedule.direct && first == Operation::Light;
  if (!batch.keys || !batch.tick || (!projection && (!c.material || !c.light)) ||
      (!projection && !light && (!c.temp || !c.charge || !c.burn || !c.age || !c.odor || !c.sound))) {
    throw std::invalid_argument("missing cell or schedule buffer");
  }
  if (projection && (!batch.projection.predicted || !batch.projection.response || !batch.projection.weight ||
                     (first == Operation::Project && !batch.projection.rounding))) {
    throw std::invalid_argument("incomplete pressure system");
  }
  if (fluid && !projection &&
      ((!column && (!c.velocity_m_s || !c.displacement)) || !c.exchange_m_s || !c.exchange_displacement)) {
    throw std::invalid_argument("incomplete fluid state");
  }
  if (chem.air < 0 || chem.air >= chem.kinds || chem.slots <= 0 || chem.slots > 2 || chem.emits <= 0 ||
      chem.emits > 3) {
    throw std::invalid_argument("invalid catalog dimensions");
  }
#define SIM_TABLE(type, name, shape) \
  if (!chem.name) throw std::invalid_argument("missing table " #name);
#include "catalog/tables.inc"
#undef SIM_TABLE
  if (schedule.ticks < 0 || schedule.count < 0 || schedule.count > kMaxPasses) {
    throw std::invalid_argument("invalid schedule");
  }
  if (schedule.direct &&
      (schedule.ticks != 1 || schedule.count != 1 || batch.dynamic_rates || schedule.rates[0] != 1)) {
    throw std::invalid_argument("direct calls require one pass with the supplied phase and key");
  }
  for (int i = 0; i < schedule.count; ++i) {
    const auto op = schedule.ops[i];
    const bool direct_fluid = op == Operation::Relax || op == Operation::Project || op == Operation::Refresh ||
                              op == Operation::Column || op == Operation::InitColumn;
    if (op == Operation::Hydrate && (!schedule.direct || !batch.saturation || !c.moisture)) {
      throw std::invalid_argument("hydration needs a direct call with saturation and moisture");
    }
    if (op > Operation::Hydrate || (direct_fluid && (!schedule.direct || !fluid)) ||
        (!fluid && op == Operation::Flow) || (!batch.dynamic_rates && schedule.rates[i] < 1)) {
      throw std::invalid_argument("invalid operation or rate");
    }
  }
}

void find_pipe_cycles(const PipeSearch& search) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (search.grid.worlds > 1)
#endif
  for (int w = 0; w < search.grid.worlds; ++w) search.run(w);
}

void run_ticks(const Batch& batch, const Schedule& schedule, std::span<std::byte> workspace) {
  detail::validate(batch, schedule, workspace);
  if (!batch.grid.worlds || !schedule.ticks) return;
  const auto coefficients = detail::prepare(Cpu{}, batch, workspace.data());
  const bool fluid = batch.cells.pressure_pa != nullptr;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (batch.grid.worlds > 1)
#endif
  for (int w = 0; w < batch.grid.worlds; ++w) {
    // CPU workers can reach different passes at the same time. Each needs its own scratch, including narrow fields.
    auto local = batch;
    local.chem.contract_reductions &= batch.grid.n * batch.grid.worlds < kSeparatePressureRounding;
    local.grid.worlds = 1;
    local.cells = batch.cells.world(batch.grid, w);
    local.keys += w;
    local.tick += w;
    if (local.rate_tick) local.rate_tick += w;
    if (local.dynamic_rates) local.dynamic_rates += static_cast<size_t>(w) * schedule.count;
    if (local.projection.response) {
      const size_t offset = static_cast<size_t>(w) * batch.grid.n;
      local.projection.response += 3 * offset;
      local.projection.predicted += 3 * offset;
      if (local.projection.threshold) local.projection.threshold += 3 * offset;
      local.projection.weight += offset;
      if (local.projection.rounding) local.projection.rounding += offset;
    }
    if (local.diffusivity) local.diffusivity += w;
    if (local.reserved) local.reserved += static_cast<size_t>(w) * batch.grid.n;
    if (local.active_blocks) local.active_blocks += static_cast<size_t>(w) * (batch.grid.n / 8);
    if (local.changed) local.changed += static_cast<size_t>(w) * batch.grid.n;
    if (local.reload) local.reload += static_cast<size_t>(w) * batch.grid.n;
    if (local.saturation) local.saturation += w;
    auto* data = workspace.data() + w * detail::bytes_per_world(local.grid, fluid);
    detail::advance(Cpu{}, local, schedule, detail::layout(local.grid, fluid, data), coefficients);
  }
}
}  // namespace sim
