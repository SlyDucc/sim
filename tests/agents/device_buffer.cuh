#pragma once

#include <cuda_runtime.h>

#include <span>
#include <stdexcept>
#include <vector>

namespace replay {

inline void cuda_check(cudaError_t result) {
  if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template <class T>
class Buffer {
 public:
  explicit Buffer(size_t count) : count_(count) {
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&data_), count * sizeof(T)));
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { cudaFree(data_); }

  std::span<T> span() { return {data_, count_}; }

  void upload(std::span<const T> values) {
    if (values.size() != count_) throw std::runtime_error("upload length");
    cuda_check(cudaMemcpyAsync(data_, values.data(), count_ * sizeof(T), cudaMemcpyHostToDevice, cudaStreamPerThread));
  }

  std::vector<T> read() {
    std::vector<T> result(count_);
    cuda_check(cudaMemcpyAsync(result.data(), data_, count_ * sizeof(T), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    cuda_check(cudaStreamSynchronize(cudaStreamPerThread));
    return result;
  }

 private:
  T* data_{};
  size_t count_;
};

}  // namespace replay
