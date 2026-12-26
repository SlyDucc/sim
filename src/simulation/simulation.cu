#include <stdexcept>
#include <string>

#include "fluids/pipe.cuh"
#include "fluids/relaxation.cuh"
#include "movement/movement.cuh"
#include "simulation/advance.h"
#include "simulation/execution.cuh"
#include "simulation/simulation.cuh"

namespace sim {
namespace {

// Each world owns two distance maps and a bounded queue for its two searches.
__global__ void pipe_cycle_kernel(PipeSearch search) {
  const unsigned w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w < static_cast<unsigned>(search.grid.worlds)) search.run(w);
}

struct CudaExecutor : detail::CudaFor {
  int* current_tick;
  void tick(int step) const { *current_tick = step; }
  void downhill(Pass p, uint8_t* masks) const { cuda_downhill(stream, p, masks); }
  void support(Pass p) const { cuda_support(stream, p); }
  bool relax(Pass p, int iterations, fluid::FaceBuffers<float> faces, const float* weight, float* rounding,
             float* current, float* next) const {
    return threads == 128 && fluid::relax_block(stream, p, iterations, faces, weight, rounding, current, next);
  }
};
}  // namespace

void find_pipe_cycles_cuda(const PipeSearch& search, cudaStream_t stream) {
  if (search.grid.worlds == 0) return;
  constexpr int kThreads = 32;
  pipe_cycle_kernel<<<1 + (search.grid.worlds - 1) / kThreads, kThreads, 0, stream>>>(search);
  check_cuda(cudaGetLastError(), "pipe cycle");
}

void run_ticks_cuda(const Batch& batch, const Schedule& schedule, std::span<std::byte> workspace, cudaStream_t stream,
                    int threads) {
  detail::validate(batch, schedule, workspace);
  if (!batch.grid.worlds || !schedule.ticks) return;
  if (threads <= 0 || threads > 1024) throw std::invalid_argument("invalid CUDA block size");
  const auto ws = detail::layout(batch.grid, batch.cells.pressure_pa != nullptr, workspace.data());
  int step = 0;
  const CudaExecutor exec{{stream, threads}, &step};
  try {
    const auto coefficients = detail::prepare(exec, batch, workspace.data());
    detail::advance(exec, batch, schedule, ws, coefficients);
  } catch (const std::runtime_error& error) {
    throw std::runtime_error("tick offset " + std::to_string(step) + ": " + error.what());
  }
}
}  // namespace sim
