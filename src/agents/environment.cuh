#pragma once

#include <cuda_runtime.h>

#include "agents/environment.h"

namespace sim {

// Copy only the catalog to the device. A reset initializes the actual worlds on the stream.
size_t device_catalog_bytes(const Environment& host);
Environment upload_catalog(const Environment& host, std::span<std::byte> device, cudaStream_t stream);

// All spans and field pointers refer to device memory. Calls enqueue work on the caller's stream.
void reset_cuda(const Environment& env, Frame state, const Reset& options, std::span<std::byte> workspace,
                cudaStream_t stream);
void step_cuda(const Environment& env, ReadFrame input, Actions actions, Frame output, int substeps,
               std::span<std::byte> workspace, cudaStream_t stream, const StepOptions& options = {});

}  // namespace sim
