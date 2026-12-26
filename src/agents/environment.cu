#include <stdexcept>

#include "agents/environment.cuh"
#include "agents/lifecycle.h"
#include "simulation/execution.cuh"
#include "simulation/simulation.cuh"

namespace sim {
namespace {

struct Device {
  cudaStream_t stream;

  template <class Fn>
  void each(const char* name, int worlds, int count, const Fn& fn) const {
    constexpr int kThreads = 128;
    // Give each serial world its own block when the entire batch would share one block.
    const int threads = count == 1 && worlds <= kThreads ? 1 : kThreads;
    detail::CudaFor{stream, threads}.each(name, worlds, count, fn);
  }

  void run(const Batch& batch, const Schedule& schedule, std::span<std::byte> workspace) const {
    run_ticks_cuda(batch, schedule, workspace, stream);
  }
};

size_t pack_catalog(Environment& env, std::byte* base, cudaStream_t stream) {
  size_t offset = 0;
  agents::visit_catalog(env, [&]<class T>(const T*& field, size_t count) {
    if (!field) throw std::invalid_argument("missing catalog field");
    offset = (offset + alignof(T) - 1) & ~(alignof(T) - 1);
    if (base) {
      auto* device = reinterpret_cast<T*>(base + offset);
      check_cuda(cudaMemcpyAsync(device, field, count * sizeof(T), cudaMemcpyHostToDevice, stream), "upload catalog");
      field = device;
    }
    offset += count * sizeof(T);
  });
  return offset;
}

}  // namespace

size_t device_catalog_bytes(const Environment& host) {
  agents::check_environment(host);
  auto env = host;
  return pack_catalog(env, nullptr, nullptr);
}

Environment upload_catalog(const Environment& host, std::span<std::byte> device, cudaStream_t stream) {
  if (device.size() < device_catalog_bytes(host) || !device.data() ||
      reinterpret_cast<uintptr_t>(device.data()) % alignof(float)) {
    throw std::invalid_argument("missing or misaligned device catalog storage");
  }
  auto env = host;
  pack_catalog(env, device.data(), stream);
  return env;
}

void reset_cuda(const Environment& env, Frame state, const Reset& options, std::span<std::byte> workspace,
                cudaStream_t stream) {
  agents::reset_batch(Device{stream}, env, state, options, workspace);
}

void step_cuda(const Environment& env, ReadFrame input, Actions actions, Frame output, int substeps,
               std::span<std::byte> workspace, cudaStream_t stream, const StepOptions& options) {
  agents::step_batch(Device{stream}, env, input, actions, output, substeps, workspace, options);
}

}  // namespace sim
