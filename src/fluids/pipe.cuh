#pragma once

#include <cuda_runtime.h>

#include "fluids/pipe.h"

namespace sim {

void find_pipe_cycles_cuda(const PipeSearch& search, cudaStream_t stream);

}  // namespace sim
