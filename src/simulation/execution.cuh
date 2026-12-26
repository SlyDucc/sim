#pragma once

#include "simulation/error.cuh"

namespace sim::detail {

// Each thread owns one logical item in one world. No thread crosses the
// boundary of the caller's stream or depends on another thread in this launch.
template <class Fn>
__global__ void apply_pass(Fn fn, int total, int count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= static_cast<unsigned>(total)) return;
  if (gridDim.y > 1 || total == count)
    fn(blockIdx.y, i);
  else
    fn(i / count, i % count);
}

struct CudaFor {
  cudaStream_t stream;
  int threads;

  template <class Fn>
  void each(const char* name, int worlds, int count, const Fn& fn) const {
    const int total = worlds * count;
    if (total == 0) return;
    const bool rows = worlds <= 65535 && count >= threads;
    const int width = rows ? count : total;
    const dim3 blocks(1 + (width - 1) / threads, rows ? worlds : 1);
    apply_pass<<<blocks, threads, 0, stream>>>(fn, width, count);
    check_cuda(cudaGetLastError(), name);
  }
};

}  // namespace sim::detail
