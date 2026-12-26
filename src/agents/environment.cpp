#include "agents/environment.h"

#include "agents/lifecycle.h"

namespace sim {
namespace {

struct Host {
  template <class Fn>
  void each(const char*, int worlds, int count, const Fn& fn) const {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (worlds > 1 && worlds * count >= 4096)
#endif
    for (int w = 0; w < worlds; ++w) {
      for (int i = 0; i < count; ++i) fn(w, i);
    }
  }

  void run(const Batch& batch, const Schedule& schedule, std::span<std::byte> workspace) const {
    run_ticks(batch, schedule, workspace);
  }
};

}  // namespace

void reset(const Environment& env, Frame state, const Reset& options, std::span<std::byte> workspace) {
  agents::reset_batch(Host{}, env, state, options, workspace);
}

void step(const Environment& env, ReadFrame input, Actions actions, Frame output, int substeps,
          std::span<std::byte> workspace, const StepOptions& options) {
  agents::step_batch(Host{}, env, input, actions, output, substeps, workspace, options);
}

}  // namespace sim
