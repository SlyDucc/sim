#pragma once

#include <cuda_runtime.h>

#include <memory>

#include "worlds/worlds.h"

namespace sim {

// The constructor and download finish their copies before returning. advance
// enqueues work on the borrowed stream. Keep the stream alive through destruction.
class DeviceWorlds {
 public:
  DeviceWorlds(Worlds& host, cudaStream_t stream);

  Batch batch() const { return batch_; }
  void advance(Schedule schedule = {}, int threads = 128);
  void download(Worlds& host) const;

 private:
  struct Release {
    void operator()(std::byte* ptr) const noexcept;
  };
  cudaStream_t stream_;
  std::unique_ptr<std::byte, Release> storage_;
  Batch batch_;
  int32_t* ticks_ = nullptr;
  std::span<std::byte> workspace_;
};

}  // namespace sim
