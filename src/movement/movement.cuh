#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "movement/movement.h"
#include "movement/tiles.h"

namespace sim::movement {

// Alternate buffers so a fast warp can publish the next distance while others read this one.
__device__ inline uint8_t downhill_mask(int weight, int barrier, int x, int z, unsigned phase, int reach) {
  const int slot = threadIdx.y * blockDim.x + threadIdx.x;
  const int pitch = blockDim.x;
  uint8_t mask = 0;
  extern __shared__ int levels[];
#pragma unroll
  for (int step = 0; step < reach; ++step) {
    auto* entry = levels + (step & 1) * blockDim.x * blockDim.y;
    entry[slot] = maximum(weight, barrier);
    __syncthreads();
    const int xp = threadIdx.y + 1 < blockDim.y ? entry[slot + pitch] : kBlocked;
    const int xm = threadIdx.y > 0 ? entry[slot - pitch] : kBlocked;
    const int zp = threadIdx.x + 1 < blockDim.x ? entry[slot + 1] : kBlocked;
    const int zm = threadIdx.x > 0 ? entry[slot - 1] : kBlocked;
    mask |= downhill_step(weight, barrier, x, z, phase, xp, xm, zp, zm);
  }
  return mask;
}

__device__ inline uint32_t unsupported_rows(const Column& col, bool wall) {
  const int slot = threadIdx.y * blockDim.x + threadIdx.x;
  const int pitch = blockDim.x;
  uint32_t reached = col.seed(wall);
  uint32_t held = reached & col.span(0);
  __shared__ uint32_t sources[2][PlaneTiles::kCapacity];
#pragma unroll
  for (int step = 0; step < kSupportReach; ++step) {
    auto* source = sources[step & 1];
    source[slot] = reached & col.solid;
    __syncthreads();
    uint32_t offer = source[slot] >> 1;
    if (threadIdx.x > 0) offer |= source[slot - 1];
    if (threadIdx.x + 1 < blockDim.x) offer |= source[slot + 1];
    if (threadIdx.y > 0) offer |= source[slot - pitch];
    if (threadIdx.y + 1 < blockDim.y) offer |= source[slot + pitch];
    reached = col.advance(reached, offer);
    held |= reached & col.span(step + 1);
  }
  return col.solid & ~held;
}

}  // namespace sim::movement

namespace sim {

void cuda_downhill(cudaStream_t stream, Pass p, uint8_t* masks);
void cuda_support(cudaStream_t stream, Pass p);

}  // namespace sim
