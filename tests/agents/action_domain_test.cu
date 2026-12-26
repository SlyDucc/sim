#include <cuda_runtime.h>

#include <iostream>
#include <stdexcept>

#include "agents/actions.h"
#include "simulation/error.cuh"

namespace {

__global__ void check_every_action(unsigned* errors) {
  const uint64_t start = blockIdx.x * blockDim.x + threadIdx.x;
  if (start < 256) {
    const auto action = sim::agents::action_detail::interaction(static_cast<uint8_t>(start));
    if (static_cast<uint8_t>(action) != (start < 6 ? start : 0)) atomicExch(errors, 1U);
  }
  const uint64_t stride = gridDim.x * blockDim.x;
  for (uint64_t word = start; word < (uint64_t{1} << 32U); word += stride) {
    const float value = __uint_as_float(static_cast<unsigned>(word));
    const float actual = sim::agents::action_detail::control(value);
    const float expected = isfinite(value) ? copysignf(fminf(1.f, fabsf(value)), value) : 0.f;
    if (__float_as_uint(actual) != __float_as_uint(expected)) atomicExch(errors, 1U);
  }
}

}  // namespace

int main() {
  unsigned* flag = nullptr;
  try {
    sim::check_cuda(cudaMalloc(&flag, sizeof(unsigned)), "allocate error flag");
    sim::check_cuda(cudaMemset(flag, 0, sizeof(unsigned)), "initialize error flag");
    check_every_action<<<16384, 256>>>(flag);
    sim::check_cuda(cudaGetLastError(), "check every action");
    unsigned errors = 0;
    sim::check_cuda(cudaMemcpy(&errors, flag, sizeof(unsigned), cudaMemcpyDeviceToHost), "read error flag");
    sim::check_cuda(cudaFree(flag), "free error flag");
    if (errors) std::cerr << "Incorrect action sanitization on CUDA\n";
    return errors != 0;
  } catch (const std::exception& error) {
    if (flag) cudaFree(flag);
    std::cerr << error.what() << '\n';
    return 1;
  }
}
