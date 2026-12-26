#pragma once

#include <cuda_runtime.h>

#include "simulation/simulation.h"

namespace sim {

// Every pointer in batch and workspace must stay resident until the stream completes.
void run_ticks_cuda(const Batch& batch, const Schedule& schedule, std::span<std::byte> workspace, cudaStream_t stream,
                    int threads = 128);

}  // namespace sim
