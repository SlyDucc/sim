#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <iostream>

#include "simulation/error.cuh"
#include "worlds/state.h"

namespace {

constexpr auto kBinary32Count = 1ULL << 32;
constexpr auto kBfloat16Count = 1U << 16;

struct Failures {
  unsigned long long encode;
  unsigned decode;
};

__device__ Failures first_error{kBinary32Count, kBfloat16Count};

__global__ void check_bfloat16() {
  const unsigned start = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned stride = gridDim.x * blockDim.x;
  for (unsigned word = start; word < kBfloat16Count; word += stride) {
    const float value = sim::from_bf16(static_cast<uint16_t>(word));
    if (__float_as_uint(value) != (word << 16)) atomicMin(&first_error.decode, word);
  }
  for (unsigned long long word = start; word < kBinary32Count; word += stride) {
    const float value = __uint_as_float(static_cast<unsigned>(word));
    const auto expected = isnan(value) ? 0x7fc0 : __bfloat16_as_ushort(__float2bfloat16_rn(value));
    if (sim::to_bf16(value) != expected) {
      atomicMin(&first_error.encode, word);
      break;
    }
  }
}

}  // namespace

int main() {
  try {
    check_bfloat16<<<16384, 256>>>();
    sim::check_cuda(cudaGetLastError(), "check bfloat16 conversions");
    Failures errors{};
    sim::check_cuda(cudaMemcpyFromSymbol(&errors, first_error, sizeof(errors)), "read conversion errors");
    if (errors.encode != kBinary32Count) std::cerr << "Incorrect to_bf16 for 0x" << std::hex << errors.encode << '\n';
    if (errors.decode != kBfloat16Count) std::cerr << "Incorrect from_bf16 for 0x" << std::hex << errors.decode << '\n';
    return errors.encode != kBinary32Count || errors.decode != kBfloat16Count;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
