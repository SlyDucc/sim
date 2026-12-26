#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "worlds/replay.h"
#include "worlds/worlds.h"
#ifdef SIM_BENCH_CUDA
#include "worlds/device_worlds.cuh"
#endif

namespace {

using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

struct Timing {
  double wall_ms{};
  std::optional<float> device_ms;
};

int positive(std::string_view input) {
  int value = 0;
  const auto [end, error] = std::from_chars(input.data(), input.data() + input.size(), value);
  if (error != std::errc{} || end != input.data() + input.size() || value <= 0) {
    throw std::invalid_argument("Expected a positive integer, got " + std::string(input));
  }
  return value;
}

sim::Worlds pools(int count) {
  const auto grid = sim::make_grid(16, 10, 16, count);
  sim::Worlds worlds(grid, 1000);
  const auto water = sim::material_id("water");
  const auto temperature = sim::to_bf16(sim::default_catalog().start_temp[water]);
  for (int w = 0; w < count; ++w) {
    auto cells = worlds.cells().world(grid, w);
    for (int i = 0; i < grid.n; ++i) {
      if (grid.interior(i) && grid.x(i) < 4 + w % 6 && grid.y(i) < 3 + w % 5) {
        cells.material[i] = water;
        cells.temp[i] = temperature;
      }
    }
  }
  worlds.enable_flow();
  return worlds;
}

Timing cpu(sim::Worlds& worlds, sim::Schedule plan) {
  const auto start = Clock::now();
  worlds.advance(plan);
  return {Milliseconds(Clock::now() - start).count(), std::nullopt};
}

#ifdef SIM_BENCH_CUDA
void check_cuda(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Event {
  cudaEvent_t handle{};
  Event() { check_cuda(cudaEventCreate(&handle)); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
  ~Event() { cudaEventDestroy(handle); }
};

Timing gpu(sim::Worlds& worlds, sim::Schedule plan) {
  const auto stream = cudaStreamPerThread;
  sim::DeviceWorlds device(worlds, stream);
  Event begin, end;
  const auto start = Clock::now();
  check_cuda(cudaEventRecord(begin.handle, stream));
  device.advance(plan);
  check_cuda(cudaEventRecord(end.handle, stream));
  check_cuda(cudaEventSynchronize(end.handle));
  const auto wall = Clock::now() - start;
  float elapsed = 0;
  check_cuda(cudaEventElapsedTime(&elapsed, begin.handle, end.handle));
  device.download(worlds);
  return {Milliseconds(wall).count(), elapsed};
}
#endif

double difference(float a, float b) {
  const double delta = std::abs(static_cast<double>(a) - b);
  if (!std::isfinite(delta)) throw std::runtime_error("Nonfinite pressure or velocity in replay");
  return delta;
}

void compare_pressure(decltype(cpu)* run, const sim::Worlds& initial, sim::Schedule plan,
                      std::span<const uint64_t> expected) {
  const int ticks = plan.ticks;
  plan.ticks = 1;
  auto baseline = plan;
  baseline.iterations = sim::Schedule{}.iterations;
  auto reference = initial, candidate = initial;
  const auto grid = initial.grid();
  const size_t cells = static_cast<size_t>(grid.worlds) * grid.n;
  const size_t vertical_faces = cells - static_cast<size_t>(grid.worlds) * grid.nx * grid.nz;
  int first_material_tick = 0;
  size_t max_material_differences = 0;
  double max_pressure = 0, max_velocity = 0, max_exchange = 0;
  for (int t = 0; t < ticks; ++t) {
    run(reference, baseline);
    run(candidate, plan);
    const auto a = reference.cells(), b = candidate.cells();
    size_t differences = 0;
    for (size_t i = 0; i < cells; ++i) {
      differences += a.material[i] != b.material[i];
      max_pressure = std::max(max_pressure, difference(a.pressure_pa[i], b.pressure_pa[i]));
    }
    for (size_t i = 0; i < 3 * cells; ++i) {
      max_velocity = std::max(max_velocity, difference(a.velocity_m_s[i], b.velocity_m_s[i]));
    }
    for (size_t i = 0; i < vertical_faces; ++i) {
      max_exchange = std::max(max_exchange, difference(a.exchange_m_s[i], b.exchange_m_s[i]));
    }
    if (differences && !first_material_tick) first_material_tick = t + 1;
    max_material_differences = std::max(max_material_differences, differences);
  }
  for (int w = 0; w < grid.worlds; ++w) {
    if (candidate.ticks()[w] != ticks || replay::digest(candidate, w) != expected[w]) {
      throw std::runtime_error("Single-tick replay differs from timed rollout in world " + std::to_string(w));
    }
  }
  std::cerr << "Pressure comparison baseline_iterations=" << baseline.iterations << " iterations=" << plan.iterations
            << " first_material_tick=" << first_material_tick
            << " max_material_differences=" << max_material_differences << " max_pressure_delta_pa=" << max_pressure
            << " max_velocity_delta_m_s=" << max_velocity << " max_exchange_delta_m_s=" << max_exchange << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5 && argc != 6) {
      throw std::invalid_argument("Usage: sim_rollout cpu|cuda WORLDS TICKS SAMPLES [ITERATIONS]");
    }
    const std::string_view backend = argv[1];
    auto run = cpu;
    if (backend == "cuda") {
#ifdef SIM_BENCH_CUDA
      run = gpu;
#else
      throw std::invalid_argument("This Sim installation does not include CUDA");
#endif
    } else if (backend != "cpu") {
      throw std::invalid_argument("Choose cpu or cuda");
    }
    const int count = positive(argv[2]), ticks = positive(argv[3]), samples = positive(argv[4]);
    auto plan = sim::pass_rates_for_ticks(4);
    plan.ticks = ticks;
    if (argc == 6) plan.iterations = positive(argv[5]);
    const auto initial = pools(count);
    std::vector<uint64_t> expected(count);
    std::cout << "backend,worlds,ticks,sample,wall_ms,device_ms,digest\n";
    constexpr int kWarmups = 2;
    for (int sample = -kWarmups; sample < samples; ++sample) {
      auto worlds = initial;
      const auto timing = run(worlds, plan);
      for (int w = 0; w < count; ++w) {
        const auto digest = replay::digest(worlds, w);
        if (sample == -kWarmups) expected[w] = digest;
        if (worlds.ticks()[w] != ticks || digest != expected[w]) {
          throw std::runtime_error("Rollout mismatch in world " + std::to_string(w) + ", sample " +
                                   std::to_string(sample));
        }
      }
      if (sample < 0) continue;
      std::cout << backend << ',' << count << ',' << ticks << ',' << sample << ',' << timing.wall_ms << ',';
      if (timing.device_ms) std::cout << *timing.device_ms;
      for (int w = 0; w < count; ++w) std::cout << (w ? ':' : ',') << std::hex << expected[w];
      std::cout << std::dec << '\n';
    }
    if (argc == 6) compare_pressure(run, initial, plan, expected);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
