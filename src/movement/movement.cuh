#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "movement/movement.h"

namespace sim::movement {

// Share an entire horizontal plane when it fits. A larger plane needs a halo as wide
// as the maximum search distance. Only the interior of each tile publishes results.
struct PlaneTiles {
  static constexpr int kWidth = 32;
  static constexpr int kCapacity = kWidth * kWidth;

  int size_x, size_z;
  int halo_x, halo_z;
  int tiles_x, tiles_z;

  PlaneTiles(int nx, int nz, int halo) {
    const bool fits = nx <= kCapacity / nz;
    size_x = fits ? nx : std::min(nx, kWidth);
    size_z = fits ? nz : std::min(nz, kWidth);
    halo_x = nx > size_x ? halo : 0;
    halo_z = nz > size_z ? halo : 0;
    tiles_x = 1 + (nx - 1) / (size_x - 2 * halo_x);
    tiles_z = 1 + (nz - 1) / (size_z - 2 * halo_z);
  }

  dim3 threads() const { return dim3(size_z, size_x); }
  size_t buffer_bytes() const { return 2 * size_x * size_z * sizeof(int); }
  SIM_HD int count() const { return tiles_x * tiles_z; }

  __device__ int x(int tile_x) const { return tile_x * (size_x - 2 * halo_x) + static_cast<int>(threadIdx.y) - halo_x; }

  __device__ int z(int tile_z) const { return tile_z * (size_z - 2 * halo_z) + static_cast<int>(threadIdx.x) - halo_z; }

  __device__ bool owns() const {
    const int row = threadIdx.y;
    const int col = threadIdx.x;
    return row >= halo_x && row < size_x - halo_x && col >= halo_z && col < size_z - halo_z;
  }
};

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
