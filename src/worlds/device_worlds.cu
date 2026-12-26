#include <cstdio>
#include <stdexcept>
#include <type_traits>

#include "simulation/error.cuh"
#include "simulation/simulation.cuh"
#include "worlds/device_worlds.cuh"

namespace sim {
namespace {

// Walk identical offsets for sizing, upload and download. Tables and scratch
// follow the world data and never need to cross back to the host.
struct Layout {
  std::byte* base = nullptr;
  cudaStream_t stream = nullptr;
  bool download = false;
  size_t offset = 0;

  template <class T>
  T* reserve(size_t count) {
    const size_t start = (offset + 15) & ~size_t{15};
    offset = start + count * sizeof(T);
    return base ? reinterpret_cast<T*>(base + start) : nullptr;
  }

  template <class T>
  auto field(T* host, size_t count) {
    auto* dest = reserve<std::remove_const_t<T>>(count);
    if (dest) {
      if constexpr (!std::is_const_v<T>) {
        if (download) {
          check_cuda(cudaMemcpyAsync(host, dest, count * sizeof(T), cudaMemcpyDeviceToHost, stream), "read world");
          return dest;
        }
      }
      check_cuda(cudaMemcpyAsync(dest, host, count * sizeof(T), cudaMemcpyHostToDevice, stream), "upload world");
    }
    return dest;
  }

  void state(Worlds& host, Batch& batch, int32_t*& ticks) {
    const auto grid = host.grid();
    const auto c = host.cells();
    const size_t count = static_cast<size_t>(grid.worlds) * grid.n;
    const size_t vertical = count - grid.worlds * grid.nx * grid.nz;
    auto& d = batch.cells;
    d.material = field(c.material, count);
    d.temp = field(c.temp, count);
    d.charge = field(c.charge, count);
    d.burn = field(c.burn, count);
    d.age = field(c.age, count);
    d.light = field(c.light, count);
    d.odor = field(c.odor, count / 8);
    d.sound = field(c.sound, count / 8);
    d.dig_progress = field(c.dig_progress, count);
    d.moisture = field(c.moisture, count);
    if (c.pressure_pa) {
      d.pressure_pa = field(c.pressure_pa, count);
      d.velocity_m_s = field(c.velocity_m_s, 3 * count);
      d.displacement = field(c.displacement, 3 * count);
      d.exchange_m_s = field(c.exchange_m_s, vertical);
      d.exchange_displacement = field(c.exchange_displacement, vertical);
    }
    batch.keys = field(host.keys().data(), grid.worlds);
    ticks = field(host.ticks().data(), grid.worlds);
    batch.tick = ticks;
  }

  Chemistry catalog() {
    auto chem = default_catalog();
    const int material = chem.kinds, pair = material * material;
    const int reaction = pair * chem.slots, emit = material * chem.emits, scalar = 1;
#define SIM_TABLE(type, name, shape) chem.name = field(chem.name, shape);
#include "catalog/tables.inc"
#undef SIM_TABLE
    return chem;
  }
};

// A single thread advances each world's clock after its last pass on this stream.
__global__ void advance_ticks(int32_t* ticks, int worlds, int count) {
  const unsigned w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w < static_cast<unsigned>(worlds)) ticks[w] = static_cast<int32_t>(static_cast<uint32_t>(ticks[w]) + count);
}

}  // namespace

void DeviceWorlds::Release::operator()(std::byte* ptr) const noexcept {
  if (const auto status = cudaFree(ptr); status != cudaSuccess)
    std::fprintf(stderr, "Free world state: %s\n", cudaGetErrorString(status));
}

DeviceWorlds::DeviceWorlds(Worlds& host, cudaStream_t stream) : stream_(stream), batch_{} {
  batch_.grid = host.grid();
  batch_.chem = default_catalog();
  if (!batch_.grid.worlds) return;
  const size_t bytes = workspace_bytes(batch_.grid, batch_.chem.kinds, host.cells().pressure_pa != nullptr);
  Layout size;
  size.state(host, batch_, ticks_);
  size.catalog();
  size.reserve<std::byte>(bytes);
  std::byte* buffer = nullptr;
  check_cuda(cudaMalloc(&buffer, size.offset), "allocate world state");
  storage_.reset(buffer);
  Layout upload{buffer, stream};
  upload.state(host, batch_, ticks_);
  batch_.chem = upload.catalog();
  workspace_ = {upload.reserve<std::byte>(bytes), bytes};
  check_cuda(cudaStreamSynchronize(stream), "finish world upload");
}

void DeviceWorlds::advance(Schedule schedule, int threads) {
  if (batch_.cells.pressure_pa) {
    for (auto& op : schedule.ops)
      if (op == Operation::Move) op = Operation::Flow;
  }
  run_ticks_cuda(batch_, schedule, workspace_, stream_, threads);
  const int worlds = batch_.grid.worlds;
  if (!worlds || !schedule.ticks) return;
  advance_ticks<<<1 + (worlds - 1) / threads, threads, 0, stream_>>>(ticks_, worlds, schedule.ticks);
  check_cuda(cudaGetLastError(), "advance ticks");
}

void DeviceWorlds::download(Worlds& host) const {
  const auto a = batch_.grid, b = host.grid();
  if (a.nx != b.nx || a.ny != b.ny || a.nz != b.nz || a.worlds != b.worlds ||
      (batch_.cells.pressure_pa != nullptr) != (host.cells().pressure_pa != nullptr))
    throw std::invalid_argument("world download shape or fluid mode differs");
  if (!a.worlds) return;
  Layout download{storage_.get(), stream_, true};
  Batch view{};
  int32_t* ticks = nullptr;
  download.state(host, view, ticks);
  check_cuda(cudaStreamSynchronize(stream_), "finish physics and world download");
}

}  // namespace sim
