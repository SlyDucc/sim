#include <cuda_runtime.h>

#include <algorithm>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "fluids/pipe.cuh"
#include "replay.h"
#include "simulation/error.cuh"
#include "simulation/simulation.cuh"
#include "worlds/device_worlds.cuh"
#include "worlds/generation.h"

namespace {

void check_movement_tiles() {
  const auto g = sim::make_grid(54, 6, 36, 2);
  sim::Worlds host(g, 243), copy(g);
  const auto rock = sim::material_id("rock"), water = sim::material_id("water");
  for (int w = 0; w < g.worlds; ++w) {
    auto c = host.cells().world(g, w);
    for (int x = 1; x + 1 < g.nx; ++x) {
      for (int z = 1; z + 1 < g.nz; ++z) {
        if ((x + 3 * z + w) % 17) c.material[g.index(x, 1, z)] = rock;
        if ((2 * x + z + w) % 5 == 0) c.material[g.index(x, 2, z)] = water;
        if ((x + z + w) % 4) c.material[g.index(x, 4, z)] = rock;
      }
    }
  }
  sim::DeviceWorlds device(host, cudaStreamPerThread);
  for (auto op : {sim::Operation::Move, sim::Operation::Support, sim::Operation::Move}) {
    const sim::Schedule plan{.direct = true, .count = 1, .ops = {op}};
    host.advance(plan);
    device.advance(plan);
    device.download(copy);
    for (int w = 0; w < g.worlds; ++w) {
      if (replay::digest(host, w) != replay::digest(copy, w))
        throw std::runtime_error("Tiled movement differs from CPU");
    }
  }
}

void check_generated_batch() {
  constexpr std::string_view kHabitats[] = {"groves", "valleys", "washes"};
  const auto grid = sim::make_grid(16, 10, 16, 2 + std::size(kHabitats));
  const auto single = sim::make_grid(grid.nx, grid.ny, grid.nz);
  sim::Worlds host(grid, 42), downloaded(grid);
  sim::generate_world(single, host.cells().world(grid, 0), 42);
  sim::generate_world(single, host.cells().world(grid, 1), 43, {.preset = "blank"}, sim::default_catalog(),
                      [](sim::WorldCanvas canvas, sim::WorldLayout&) { canvas.set(4, 3, 4, sim::material_id("ice")); });
  for (int w = 2; w < grid.worlds; ++w) {
    sim::generate_world(single, host.cells().world(grid, w), 44, {.preset = kHabitats[w - 2]});
  }
  sim::DeviceWorlds device(host, cudaStreamPerThread);
  const auto check = [&] {
    device.download(downloaded);
    for (int w = 0; w < grid.worlds; ++w) {
      if (replay::digest(host, w) != replay::digest(downloaded, w)) {
        throw std::runtime_error("CUDA generation mismatch in world " + std::to_string(w) + " at tick " +
                                 std::to_string(host.ticks()[w]));
      }
    }
  };
  check();
  const auto plan = sim::pass_rates_for_ticks(1);
  host.advance(plan);
  device.advance(plan);
  check();
  auto seasonal = plan;
  seasonal.season_ticks = 960;
  seasonal.ticks = 2;
  host.advance(seasonal);
  device.advance(seasonal);
  check();
}

void check_pressure(sim::Grid g, int iterations) {
  sim::Worlds worlds(g, 713);
  const auto water = sim::material_id("water"), wall = sim::material_id("metal");
  for (int w = 0; w < g.worlds; ++w) {
    worlds.ticks()[w] = w;
    const auto c = worlds.cells().world(g, w);
    for (int i = 0; i < g.n; ++i) {
      if (!g.interior(i)) continue;
      if (i % 3 == 0) c.material[i] = water;
      if (i % 11 == 0) c.material[i] = wall;
    }
  }
  worlds.enable_flow();
  const auto cells = worlds.cells();
  for (int i = 0; i < g.n * g.worlds; ++i) cells.pressure_pa[i] += (i % 37 - 18) * 0.25f;
  auto other = worlds;
  sim::DeviceWorlds block(worlds, cudaStreamPerThread);
  sim::DeviceWorlds full(other, cudaStreamPerThread);
  sim::Schedule plan;
  plan.count = 1;
  plan.ops[0] = sim::Operation::Flow;
  plan.rates[0] = 2;
  plan.iterations = iterations;
  block.advance(plan);
  // A nondefault thread count selects the full-grid path.
  full.advance(plan, 64);
  block.download(worlds);
  full.download(other);
  for (int w = 0; w < g.worlds; ++w) {
    if (replay::digest(worlds, w) != replay::digest(other, w)) {
      throw std::runtime_error("Shared pressure differs from full-grid relaxation at " + std::to_string(iterations) +
                               " sweeps");
    }
  }
}

void check_direct_passes() {
  constexpr int kCount = 2 * 6 * 6 * 6;
  struct Inputs {
    float weight[kCount]{};
    float rounding[kCount]{};
    float diffusivity[2]{1, 0};
    float saturation[2]{0.35f, 0.8f};
    uint8_t reserved[kCount]{};
    uint8_t reload[kCount]{};
    uint8_t active[kCount / 8]{};
  } extra;
  const auto grid = sim::make_grid(6, 6, 6, 2);
  sim::Worlds host(grid, 42);
  for (int w = 0; w < grid.worlds; ++w) {
    auto c = host.cells().world(grid, w);
    for (int i = 0; i < grid.n; ++i) {
      if (grid.interior(i) && (grid.x(i) + grid.y(i) + grid.z(i)) % 2) c.material[i] = sim::material_id("smoke");
    }
    c.material[grid.index(2, 3, 2)] = sim::material_id("sand");
    c.material[grid.index(3, 3, 3)] = sim::material_id("plant");
    c.age[grid.index(3, 3, 3)] = 255;
    c.moisture[grid.index(3, 2, 3)] = 200;
    extra.reserved[w * grid.n + grid.index(3, 3, 3)] = 1;
    extra.reload[w * grid.n + grid.index(2 + w, 4, 2)] = 1;
  }
  // With just the first world active, the second still has a falling parcel for the powder pass.
  std::fill_n(extra.active, grid.n / 8, 1);
  std::fill_n(extra.weight, kCount, 0.125f);
  host.enable_flow();
  std::fill_n(host.cells().displacement, 3 * kCount, 0.25f);
  host.cells().velocity_m_s[grid.index(2, 2, 2)] = 1;
  auto other = host;
  const auto stream = cudaStreamPerThread;
  sim::DeviceWorlds device(host, stream);
  auto cpu = host.batch();
  auto gpu = device.batch();
  const auto bytes = sim::workspace_bytes(grid, cpu.chem.kinds, true);
  std::vector<std::byte> scratch(bytes);
  std::byte* ptr = nullptr;
  sim::check_cuda(cudaMalloc(&ptr, sizeof(extra) + bytes), "allocate pass inputs");
  cudaError_t cleanup = cudaSuccess;
  const auto release = [&cleanup](std::byte* p) noexcept { cleanup = cudaFree(p); };
  std::unique_ptr<std::byte, decltype(release)> storage(ptr, release);
  sim::check_cuda(cudaMemcpyAsync(ptr, &extra, sizeof(extra), cudaMemcpyHostToDevice, stream), "upload pass inputs");
  const auto attach = [](sim::Batch& batch, const Inputs* inputs) {
    batch.projection = {batch.cells.displacement, batch.cells.velocity_m_s, nullptr, inputs->weight};
    batch.reserved = inputs->reserved;
    batch.changed = inputs->reserved;
    batch.reload = inputs->reload;
    batch.active_blocks = inputs->active;
    batch.diffusivity = inputs->diffusivity;
    batch.saturation = inputs->saturation;
  };
  attach(cpu, &extra);
  attach(gpu, reinterpret_cast<const Inputs*>(ptr));
  sim::Schedule plan;
  plan.direct = true;
  plan.count = 1;
  plan.iterations = 3;
  using sim::Operation;
  for (auto op : {Operation::Move, Operation::Powder, Operation::Diffuse, Operation::Column, Operation::Relax,
                  Operation::Light, Operation::Age, Operation::Emit, Operation::Refresh, Operation::InitColumn,
                  Operation::Hydrate, Operation::Project}) {
    plan.ops[0] = op;
    if (op == Operation::Project) {
      plan.iterations = 1;
      cpu.projection.rounding = extra.rounding;
      gpu.projection.rounding = reinterpret_cast<Inputs*>(ptr)->rounding;
    }
    sim::run_ticks(cpu, plan, scratch);
    sim::run_ticks_cuda(gpu, plan, {ptr + sizeof(extra), bytes}, stream);
    device.download(other);
    for (int w = 0; w < grid.worlds; ++w) {
      if (replay::digest(host, w) != replay::digest(other, w)) {
        throw std::runtime_error("Direct CUDA pass differs from CPU at operation " +
                                 std::to_string(static_cast<int>(op)));
      }
    }
  }
  storage.reset();
  sim::check_cuda(cleanup, "free pass inputs");
}

void run_reserved_flow(sim::Worlds& host, sim::Schedule plan, std::span<uint8_t> reserved) {
  const auto stream = cudaStreamPerThread;
  sim::DeviceWorlds device(host, stream);
  auto batch = device.batch();
  const auto bytes = sim::workspace_bytes(batch.grid, batch.chem.kinds, true);
  std::byte* ptr = nullptr;
  sim::check_cuda(cudaMalloc(&ptr, bytes + reserved.size_bytes()), "allocate reserved flow");
  cudaError_t cleanup = cudaSuccess;
  const auto release = [&cleanup](std::byte* p) noexcept { cleanup = cudaFree(p); };
  std::unique_ptr<std::byte, decltype(release)> storage(ptr, release);
  auto* mask = reinterpret_cast<uint8_t*>(ptr + bytes);
  sim::check_cuda(cudaMemcpyAsync(mask, reserved.data(), reserved.size_bytes(), cudaMemcpyHostToDevice, stream),
                  "upload reservations");
  batch.reserved = mask;
  sim::run_ticks_cuda(batch, plan, {ptr, bytes}, stream);
  sim::check_cuda(cudaMemcpyAsync(reserved.data(), mask, reserved.size_bytes(), cudaMemcpyDeviceToHost, stream),
                  "read reservations");
  device.download(host);
  storage.reset();
  sim::check_cuda(cleanup, "free reserved flow");
}

struct PipeData {
  static constexpr int kCount = 4 * 6 * 4 * 2;
  uint8_t material[kCount]{}, gas[kCount]{}, remaining[kCount]{}, used[kCount]{}, next[kCount]{};
  int32_t sources[kCount]{}, scratch[3 * kCount]{};
};

void check_pipes() {
  const auto grid = sim::make_grid(4, 6, 4, 2);
  const int loop[] = {grid.index(1, 3, 2), grid.index(1, 2, 2), grid.index(1, 1, 2), grid.index(2, 1, 2),
                      grid.index(2, 2, 2), grid.index(2, 3, 2), grid.index(2, 4, 2), grid.index(1, 4, 2)};
  PipeData host;
  for (int base : {0, grid.n}) {
    for (int i = 0; i < 4; ++i) {
      host.material[base + loop[i]] = 1;
      host.gas[base + loop[i + 4]] = 1;
    }
    host.remaining[base + loop[0]] = host.remaining[base + loop[3]] = 1;
  }
  host.used[grid.n + loop[5]] = 1;
  PipeData* ptr = nullptr;
  sim::check_cuda(cudaMalloc(&ptr, sizeof(host)), "allocate pipes");
  cudaError_t cleanup = cudaSuccess;
  const auto release = [&cleanup](PipeData* p) noexcept { cleanup = cudaFree(p); };
  std::unique_ptr<PipeData, decltype(release)> storage(ptr, release);
  const auto stream = cudaStreamPerThread;
  sim::check_cuda(cudaMemcpyAsync(ptr, &host, sizeof(host), cudaMemcpyHostToDevice, stream), "upload pipes");
  sim::find_pipe_cycles_cuda(
      {grid, ptr->material, ptr->gas, ptr->remaining, ptr->used, ptr->next, ptr->sources, ptr->scratch}, stream);
  sim::check_cuda(cudaMemcpyAsync(&host, ptr, sizeof(host), cudaMemcpyDeviceToHost, stream), "read pipes");
  sim::check_cuda(cudaStreamSynchronize(stream), "finish pipe search");
  storage.reset();
  sim::check_cuda(cleanup, "free pipes");
  for (int i = 0; i < 8; ++i) {
    if (host.sources[loop[i]] != loop[(i + 7) % 8] || host.sources[grid.n + loop[i]] != loop[i])
      throw std::runtime_error("Incorrect open or blocked pipe path");
  }
}

void compare(sim::Worlds worlds, bool golden) {
  auto other = worlds;
  auto plan = sim::pass_rates_for_ticks(golden ? 4 : 1);
  sim::DeviceWorlds first(worlds, cudaStreamPerThread);
  sim::DeviceWorlds second(worlds, cudaStreamPerThread);
  first.advance(plan, 128);
  first.advance(plan, 128);
  plan.ticks *= 2;
  second.advance(plan, 64);
  first.download(worlds);
  second.download(other);
  for (int w = 0; w < worlds.grid().worlds; ++w) {
    const auto result = replay::digest(worlds, w);
    if (result != replay::digest(other, w) || worlds.ticks()[w] != plan.ticks || other.ticks()[w] != plan.ticks ||
        (golden && result != replay::kAfterEight[w])) {
      std::cerr << "World " << w << ", tick " << plan.ticks << ", got " << std::hex << result << '\n';
      throw std::runtime_error("CUDA replay differs");
    }
  }
}

}  // namespace

int main() {
  try {
    replay::check_worlds([](sim::Worlds& worlds, sim::Schedule plan) {
      sim::DeviceWorlds device(worlds, cudaStreamPerThread);
      device.advance(plan);
      device.download(worlds);
    });
    replay::check_reserved_flow(run_reserved_flow);
    check_generated_batch();
    check_movement_tiles();
    check_direct_passes();
    check_pressure(sim::make_grid(4, 4, 4, 3), 4);
    check_pressure(sim::make_grid(16, 10, 16, 3), 5);
    check_pressure(sim::make_grid(10, 18, 18, 2), 16);
    check_pressure(sim::make_grid(10, 18, 20, 2), 16);
    check_pressure(sim::make_grid(4, 4, 384, 2), 5);
    check_pressure(sim::make_grid(4, 4, 386, 2), 5);
    check_pipes();
    compare(sim::Worlds(sim::make_grid(4, 4, 4, 0)), false);
    compare(replay::fixture(), true);
    auto fluid = replay::fixture();
    fluid.enable_flow();
    compare(fluid, false);
    sim::Worlds wide(sim::make_grid(34, 6, 32));
    wide.cells().material[wide.grid().index(16, 3, 15)] = sim::material_id("water");
    compare(wide, false);
    compare(sim::Worlds(sim::make_grid(4, 34, 6)), false);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
