#pragma once

#include "fluids/flow.h"
#include "simulation/error.cuh"

namespace sim::fluid {
namespace {

constexpr int kMaxThreads = 1024;
constexpr size_t kSharedBytes = 48 * 1024;

struct PressureSite {
  int i;
  float weight, rounding;
  float response[6], predicted[6], threshold[6];

  __device__ void load(Pass p, int w, int index, FaceBuffers<float> faces, const float* weights, const float* errors) {
    i = index;
    const auto g = p.grid;
    const int idx = w * g.n + i;
    weight = weights[idx];
    if (weight == 0.f) return;
    rounding = errors[idx];
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      const size_t f = (static_cast<size_t>(w) * 3 + a) * g.n + i;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const size_t face = side ? f : f - g.stride(a);
        response[2 * a + side] = faces.mobility[face] * *p.chem.tick_s;
        predicted[2 * a + side] = faces.predicted[face];
        threshold[2 * a + side] = faces.threshold[face];
      }
    }
  }

  __device__ void sweep(Pass p, const float* current, float* next) {
    if (weight == 0.f) return;
    // The stored response already includes the time step.
    const FaceBuffers<float> faces{response, predicted, threshold, false};
    const float pressure = current[i];
    float imbalance = 0.f;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      const int stride = p.grid.stride(a);
      const float incoming = faces.correct(p.chem, 2 * a, current[i - stride] - pressure, 1.f);
      const float outgoing = faces.correct(p.chem, 2 * a + 1, pressure - current[i + stride], 1.f);
      imbalance += incoming - outgoing;
    }
    next[i] = update_pressure(p.chem, pressure, weight, imbalance, rounding);
  }
};

// A block owns one world. Each thread owns an interior site in each half of the X axis.
__global__ void __launch_bounds__(kMaxThreads)
    pressure_kernel(Pass p, int iterations, FaceBuffers<float> faces, const float* weight, float* rounding,
                    const float* pressure, float* result) {
  const int w = blockIdx.x;
  if (!p.active(w)) return;
  const auto g = p.grid;
  const int base = w * g.n;
  extern __shared__ float buffers[];
  float* current = buffers;
  float* next = buffers + g.n;
  // Shell and zero-weight sites retain their initial pressure in both buffers.
  for (int i = threadIdx.x; i < g.n; i += blockDim.x) {
    current[i] = next[i] = pressure[base + i];
  }

  const int row = threadIdx.x / (g.nz - 2);
  const int i = g.index(1 + row / (g.ny - 2), 1 + row % (g.ny - 2), 1 + threadIdx.x % (g.nz - 2));
  PressureSite first, second;
  first.load(p, w, i, faces, weight, rounding);
  second.load(p, w, i + (g.nx / 2 - 1) * g.stride(0), faces, weight, rounding);
  __syncthreads();
  for (int k = 0; k < iterations; ++k) {
    first.sweep(p, current, next);
    second.sweep(p, current, next);
    __syncthreads();
    auto* tmp = current;
    current = next;
    next = tmp;
  }
  if (first.weight != 0.f) rounding[base + first.i] = first.rounding;
  if (second.weight != 0.f) rounding[base + second.i] = second.rounding;
  for (int j = threadIdx.x; j < g.n; j += blockDim.x) result[base + j] = current[j];
}

bool relax_block(cudaStream_t stream, Pass p, int iterations, FaceBuffers<float> faces, const float* weight,
                 float* rounding, float* current, float* next) {
  const auto g = p.grid;
  const int threads = (g.nx / 2 - 1) * (g.ny - 2) * (g.nz - 2);
  const size_t bytes = 2 * sizeof(float) * g.n;
  if (iterations < 4 || faces.immediate || !faces.threshold || threads > kMaxThreads || bytes > kSharedBytes)
    return false;
  float* result = iterations % 2 ? next : current;
  pressure_kernel<<<g.worlds, threads, bytes, stream>>>(p, iterations, faces, weight, rounding, current, result);
  check_cuda(cudaGetLastError(), "fluid relaxation");
  return true;
}

}  // namespace
}  // namespace sim::fluid
