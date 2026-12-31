// Compare CPU and CUDA resets, actions, contacts and settlement on the same input frames.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "agents/environment.cuh"
#include "device_buffer.cuh"
#include "push_pressure.h"

namespace {

void check(bool ok, const char* reason) {
  if (!ok) throw std::runtime_error(reason);
}

using replay::Buffer;
using replay::cuda_check;

void check_batch(int worlds) {
  const auto stream = cudaStreamPerThread;
  sim::Environment host{sim::make_grid(4, 4, 4, worlds), 1};
  host.body.initial_energy = 0.125f;  // Settlement must apply starvation damage in every world.
  host.body.max_health = 1.f;
  const size_t size = sim::state_bytes(host);
  std::vector<std::byte> input(size), expected(size), scratch(sim::environment_bytes(host));
  const auto start = sim::bind_state(host, input);
  std::vector<float> rows(worlds * sim::kMotionWidth), voices(worlds * host.body.signal_width());
  std::vector<uint8_t> codes(worlds);
  sim::reset(host, start, {.first_seed = 29}, {});
  const auto finish = sim::bind_state(host, expected);
  sim::step(host, start.read(), {rows, codes, voices}, finish, 0, scratch);
  for (int w = 0; w < worlds; ++w) check(!finish.bodies.alive[w], "host settlement did not exercise starvation");

  Buffer<std::byte> catalog(sim::device_catalog_bytes(host)), current(size), next(size), work(scratch.size());
  const auto env = sim::upload_catalog(host, catalog.span(), stream);
  const auto in = sim::bind_state(env, current.span());
  Buffer<float> motion(rows.size()), signal(voices.size());
  Buffer<uint8_t> interactions(codes.size());
  motion.upload(rows);
  signal.upload(voices);
  interactions.upload(codes);
  sim::reset_cuda(env, in, {.first_seed = 29}, {}, stream);
  check(current.read() == input, "device reset missed a world");
  const sim::Actions actions{motion.span(), interactions.span(), signal.span()};
  sim::step_cuda(env, in.read(), actions, sim::bind_state(env, next.span()), 0, work.span(), stream);
  check(next.read() == expected, "device action or settlement missed a world");
}

void check_capsules() {
  const auto stream = cudaStreamPerThread;
  sim::Environment host{sim::make_grid(8, 6, 6), 3};
  const auto size = sim::state_bytes(host);
  std::vector<std::byte> input(size), expected(size), scratch(sim::environment_bytes(host));
  auto start = sim::bind_state(host, input);
  sim::reset(host, start, {}, scratch);
  const int32_t positions[]{2, 1, 2, 2, 2, 2, 5, 2, 3};
  std::copy_n(positions, 9, start.bodies.pos);
  start.cells.material[host.grid.index(6, 1, 3)] = host.shell;
  std::vector<float> pose(3 * sim::kPoseWidth), result(pose.size()), rows(3 * sim::kMotionWidth), voices(3);
  std::vector<uint8_t> codes(3);
  pose[sim::kPoseWidth] = 0.4f;
  pose[2 * sim::kPoseWidth] = 0.2f;
  sim::step(host, start.read(), {rows, codes, voices}, sim::bind_state(host, expected), 0, scratch,
            {.continuous = {pose, result}});
  check(result[sim::kPoseWidth + 1] < 0 && result[2 * sim::kPoseWidth + 1] < 0, "expected two curved contacts");
  Buffer<std::byte> catalog(sim::device_catalog_bytes(host)), current(size), next(size), work(scratch.size());
  const auto env = sim::upload_catalog(host, catalog.span(), stream);
  Buffer<float> before(pose.size()), after(pose.size()), motion(rows.size()), signal(voices.size());
  Buffer<uint8_t> interactions(codes.size());
  before.upload(pose);
  current.upload(input);
  motion.upload(rows);
  signal.upload(voices);
  interactions.upload(codes);
  sim::step_cuda(env, sim::bind_state(env, current.span()).read(), {motion.span(), interactions.span(), signal.span()},
                 sim::bind_state(env, next.span()), 0, work.span(), stream,
                 {.continuous = {before.span(), after.span()}});
  check(next.read() == expected && after.read() == result, "CPU and CUDA capsule contacts differ");
}

void check_heat(int worlds, bool continuous, bool flow = false, bool active = false, bool sunlight = false) {
  const auto stream = cudaStreamPerThread;
  sim::Environment host{sim::make_grid(10, 6, 8, worlds), 2};
  host.flow = flow;
  const int n = worlds * host.agents;
  const auto size = sim::state_bytes(host);
  std::vector<std::byte> input(size), expected(size), scratch(sim::environment_bytes(host));
  auto start = sim::bind_state(host, input);
  sim::reset(host, start, {.first_seed = 101}, scratch);
  std::vector<float> air(worlds), rows(n * sim::kMotionWidth), voices(n), readings(n * sim::kHeatWidth);
  std::vector<float> effort(n), cost(n);
  std::vector<float> solar(worlds), gain(n);
  std::vector<float> pose(n * sim::kPoseWidth), result(pose.size());
  std::vector<uint8_t> codes(n);
  std::vector<int32_t> wind(worlds);
  for (int w = 0; w < worlds; ++w) {
    const int32_t positions[]{4, 1, 4, 5, 1, 4};
    std::copy_n(positions, 6, start.bodies.pos + 6 * w);
    if (active && w % 7 == 3) {
      start.bodies.pos[6 * w + 3] = 4;
      pose[(2 * w) * sim::kPoseWidth + 2] = -.425f;
      pose[(2 * w + 1) * sim::kPoseWidth + 2] = .425f;
    }
    start.bodies.body_temp[2 * w] = 9.25f;
    start.bodies.alive[2 * w + 1] = w % 5 != 0;
    auto cells = start.cells.world(host.grid, w);
    cells.material[host.grid.index(3, 1, 4)] = host.shell;
    if (w % 3 == 0) cells.material[host.grid.index(5, 2, 4)] = host.shell;
    if (w % 7 == 1) cells.material[host.grid.index(4, 1, 4)] = sim::material_id("water");
    if (sunlight) {
      const auto incident = sim::to_bf16(w % 7 == 1 ? .5f : 1.f);
      std::fill_n(cells.light, host.grid.n, incident);
      solar[w] = w % 9 == 4 ? 0.f : .75f;
      if (w % 9 == 5) solar[w] = std::numeric_limits<float>::quiet_NaN();
      if (w % 9 == 6) solar[w] = -1.f;
    }
    air[w] = w % 3 == 1 ? 32.f : -14.25f;
    wind[w] = w % 4;
    effort[2 * w] = w % 11 == 1 ? std::numeric_limits<float>::infinity() : 0.625f;
    effort[2 * w + 1] = static_cast<float>(w % 12 - 2) / 8.f;
  }
  const sim::ThermalConfig model{
      .reach = 4, .wind_speed = 7.25f, .loss_response = continuous, .simultaneous = active, .max_active = 0.175f};
  sim::StepOptions cpu{.heat = {air, wind, readings, model}};
  Buffer<std::byte> catalog(sim::device_catalog_bytes(host)), current(size), next(size), work(scratch.size());
  const auto env = sim::upload_catalog(host, catalog.span(), stream);
  Buffer<float> motion(rows.size()), signal(n), before(pose.size()), after(pose.size()), ambient(worlds);
  Buffer<uint8_t> interactions(n);
  Buffer<int32_t> direction(worlds);
  Buffer<float> report(readings.size());
  Buffer<float> command(n), spent(n);
  Buffer<float> incoming(worlds), absorbed(n);
  sim::StepOptions gpu{.heat = {ambient.span(), direction.span(), report.span(), model}};
  current.upload(input);
  motion.upload(rows);
  signal.upload(voices);
  interactions.upload(codes);
  ambient.upload(air);
  direction.upload(wind);
  before.upload(pose);
  if (active) {
    command.upload(effort);
    cpu.heat.effort = effort;
    cpu.heat.active_cost = cost;
    gpu.heat.effort = command.span();
    gpu.heat.active_cost = spent.span();
  }
  if (sunlight) {
    incoming.upload(solar);
    cpu.heat.solar = solar;
    cpu.heat.solar_gain = gain;
    gpu.heat.solar = incoming.span();
    gpu.heat.solar_gain = absorbed.span();
  }
  if (continuous) {
    cpu.continuous = {pose, result};
    gpu.continuous = {before.span(), after.span()};
  }
  for (int t = 0; t < 5; ++t) {
    sim::step(host, start.read(), {rows, codes, voices}, sim::bind_state(host, expected), t % 2, scratch, cpu);
    sim::step_cuda(env, sim::bind_state(env, current.span()).read(),
                   {motion.span(), interactions.span(), signal.span()}, sim::bind_state(env, next.span()), t % 2,
                   work.span(), stream, gpu);
    check(report.read() == readings, "CPU and CUDA heat readings differ");
    if (active) check(spent.read() == cost, "CPU and CUDA active fuel costs differ");
    if (sunlight) check(absorbed.read() == gain, "CPU and CUDA absorbed solar heat differ");
    if (t == 0) {
      check(readings[1] == .5f && readings[6] == 3.625f, "wind did not flow around an isolated obstacle");
      if (active) {
        check(cost[0] == 0.625f * model.max_active && cost[1] == 0.f, "wrong heating effort or dead slot");
        check(readings[6 * sim::kHeatWidth + 2] == readings[7 * sim::kHeatWidth + 2], "slot bias in shared air");
      }
      if (sunlight) {
        check(gain[0] == .75f && gain[1] == 0.f, "wrong daylight or dead body absorption");
        check(gain[2] == .375f && readings[2 * sim::kHeatWidth + 6] == 0.f, "wrong solar heat in water");
        check(gain[6] == .75f && gain[7] == gain[6], "shared occupants saw different light");
        check(gain[8] == 0.f && gain[10] == 0.f && gain[12] == 0.f, "night or invalid solar load admitted heat");
      }
    }
    check(next.read() == expected, "CPU and CUDA thermal states differ");
    if (continuous) {
      check(after.read() == result, "heat changed capsule parity");
      std::copy(result.begin(), result.end(), pose.begin());
      before.upload(pose);
    }
    std::copy(expected.begin(), expected.end(), input.begin());
    current.upload(input);
  }
}

void run(bool flow, int channels) {
  const auto stream = cudaStreamPerThread;
  sim::Environment host{sim::make_grid(8, 6, 6, 3), 3};
  host.body.signal_channels = channels;
  host.body.inventory_size = 2;
  host.body.initial_energy = 0.5f;
  host.body.max_health = 1.f;
  host.flow = flow;
  Buffer<std::byte> catalog(sim::device_catalog_bytes(host));
  const auto env = sim::upload_catalog(host, catalog.span(), stream);
  const size_t size = sim::state_bytes(env);
  Buffer<std::byte> current(size), next(size), work(sim::environment_bytes(env));
  auto in = sim::bind_state(env, current.span());
  auto out = sim::bind_state(env, next.span());
  Buffer<uint8_t> interactions(9), mask(3);
  Buffer<float> motion(9 * sim::kMotionWidth), signal(9 * env.body.signal_width());
  const sim::Actions actions{motion.span(), interactions.span(), signal.span()};
  Buffer<int32_t> spawn(27);

  sim::reset_cuda(env, in, {.first_seed = 19}, work.span(), stream);
  const auto before = current.read();
  cuda_check(cudaMemsetAsync(next.span().data(), 0xff, size, stream));
  sim::reset_cuda(env, out, {.first_seed = 19}, work.span(), stream);
  check(before == next.read(), "device reset left stale bytes");
  std::vector<float> rows(motion.span().size()), voices(signal.span().size());
  if (!flow) {
    std::vector<std::byte> input(size), expected(size), scratch(sim::environment_bytes(host));
    const auto start = sim::bind_state(host, input);
    sim::reset(host, start, {.first_seed = 19}, {});
    check(before == input, "CPU and CUDA resets differ");

    // Exercise every interaction, including unknown codes, with one target per agent.
    constexpr uint8_t kCodes[] = {0, 1, 2, 3, 4, 5, 6, 127, 255};
    for (int i = 0; i < 9; ++i) {
      const int z = i % 3 + 1;
      start.bodies.pos[3 * i] = 2;
      start.bodies.pos[3 * i + 2] = z;
      start.bodies.energy[i] = 20.f;
      const int site = (i / 3) * host.grid.n + host.grid.index(3, 1, z);
      if (i == 3) {
        start.bodies.inv_has[i * host.body.inventory_size] = 1;
        start.bodies.inv_mat[i * host.body.inventory_size] = sim::material_id("clay");
      } else {
        start.cells.material[site] = sim::material_id(i == 1 ? "fruit" : "sand");
      }
    }
    const int pushed = host.grid.n + host.grid.index(3, 1, 3);
    const int beyond = host.grid.n + host.grid.index(4, 1, 3);
    start.cells.temp[pushed] = sim::to_bf16(360);
    start.cells.charge[beyond] = -3;
    start.cells.age[beyond] = 47;
    for (size_t j = 0; j < voices.size(); ++j) voices[j] = (j % 9 - 4.f) * 0.375f;
    sim::step(host, start.read(), {rows, kCodes, voices}, sim::bind_state(host, expected), 0, scratch);
    current.upload(input);
    motion.upload(rows);
    interactions.upload(kCodes);
    signal.upload(voices);
    sim::step_cuda(env, in.read(), actions, out, 0, work.span(), stream);
    auto result = next.read();
    check(result == expected, "CPU and CUDA command results differ");
    const auto cells = sim::bind_state(host, result).cells;
    check(cells.temp[pushed] == start.cells.temp[beyond] && cells.charge[pushed] == -3 && cells.age[pushed] == 47 &&
              cells.material[beyond] == sim::material_id("sand"),
          "CUDA push lost the displaced air parcel");

    const size_t width = 9 * sim::kPoseWidth;
    Buffer<float> prior(width), updated(width), effort(9);
    std::vector<float> poses(width), expected_pose(width), amounts(9, 0.625f);
    for (size_t i = 0; i < 9; ++i) {
      poses[i * sim::kPoseWidth] = 0.125f;
      rows[i * sim::kMotionWidth + sim::kTurn] = (i - 4.f) * 0.07f;
      rows[i * sim::kMotionWidth + sim::kStrafe] = 0.25f;
      rows[i * sim::kMotionWidth + sim::kForward] = 0.15f;
    }
    sim::step(host, start.read(), {rows, kCodes, voices}, sim::bind_state(host, expected), 0, scratch,
              {.continuous = {poses, expected_pose, amounts}});
    motion.upload(rows);
    prior.upload(poses);
    effort.upload(amounts);
    sim::step_cuda(env, in.read(), actions, out, 0, work.span(), stream,
                   {.continuous = {prior.span(), updated.span(), effort.span()}});
    check(updated.read() == expected_pose && next.read() == expected, "CPU and CUDA continuous steps differ");
    current.upload(before);
  } else {
    auto input = before;
    std::vector<uint8_t> codes(interactions.span().size());
    sim::test::prepare_pushes(host, sim::bind_state(host, input), rows, codes);
    current.upload(input);
    motion.upload(rows);
    interactions.upload(codes);
    signal.upload(voices);
    sim::step_cuda(env, in.read(), actions, out, 0, work.span(), stream);
    auto result = next.read();
    sim::test::check_pushes(host, sim::bind_state(host, result).cells.read());
    current.upload(before);
  }

  std::fill(rows.begin(), rows.end(), std::numeric_limits<float>::quiet_NaN());
  std::fill(voices.begin(), voices.end(), -std::numeric_limits<float>::infinity());
  for (int i = 0; i < 9; ++i) {
    rows[i * sim::kMotionWidth + sim::kForward] =
        i < 3 ? std::numeric_limits<float>::max() : std::numeric_limits<float>::infinity();
  }
  motion.upload(rows);
  signal.upload(voices);
  cuda_check(cudaMemsetAsync(interactions.span().data(), 0xff, interactions.span().size_bytes(), stream));
  sim::step_cuda(env, in.read(), actions, out, 2, work.span(), stream);
  auto first = next.read();
  check(current.read() == before, "GPU step wrote to input");
  const auto after = sim::bind_state(host, first);
  for (int i = 0; i < 9; ++i) {
    check(after.bodies.alive[i] == (i >= 2), "unexpected first body state");
    check(std::isfinite(after.bodies.energy[i]) && std::isfinite(after.bodies.health[i]), "nonfinite body state");
  }
  for (float& x : rows) x = std::isfinite(x) ? std::clamp(x, -1.f, 1.f) : 0.f;
  motion.upload(rows);
  cuda_check(cudaMemsetAsync(signal.span().data(), 0, signal.span().size_bytes(), stream));
  cuda_check(cudaMemsetAsync(interactions.span().data(), 0, interactions.span().size_bytes(), stream));
  cuda_check(cudaMemsetAsync(next.span().data(), 0xff, size, stream));
  sim::step_cuda(env, in.read(), actions, out, 2, work.span(), stream);
  check(first == next.read(), "GPU command sanitization or complete output failed");

  constexpr uint8_t kMask[] = {0, 1, 0};
  mask.upload(kMask);
  sim::reset_cuda(env, out, {.first_seed = 19, .selected = mask.span()}, work.span(), stream);
  sim::step_cuda(env, out.read(), actions, in, 1, work.span(), stream);
  auto bytes = current.read();
  auto state = sim::bind_state(host, bytes);
  check(state.tick[0] == 3 && state.tick[1] == 1 && state.tick[2] == 3, "selected reset failed");
  for (int i = 0; i < 9; ++i) check(state.bodies.alive[i] == (i / 3 == 1), "wrong body state after masked reset");

  std::vector<int32_t> positions(27, 1);
  positions[18] = std::numeric_limits<int32_t>::max();
  spawn.upload(positions);
  sim::reset_cuda(env, in, {.mode = sim::ResetMode::BodiesOnly, .spawn = spawn.span()}, {}, stream);
  bytes = current.read();
  state = sim::bind_state(host, bytes);
  for (int i = 0; i < 9; ++i) check(state.bodies.alive[i] == (i < 6), "invalid device spawn accepted");
  check(state.tick[0] == 3 && state.tick[1] == 1 && state.tick[2] == 3, "body reset changed tick");
  for (int i = 18; i < 27; ++i) check(state.bodies.pos[i] == 1, "unsafe position after failed spawn");
}

}  // namespace

int main() {
  try {
    for (int worlds : {1, 128, 129}) check_batch(worlds);
    check_heat(1, false);
    check_heat(3, true, true);
    check_heat(129, true);
    check_heat(129, true, false, true);
    check_heat(129, true, false, true, true);
    check_capsules();
    run(false, 0);
    run(false, 3);
    run(true, 3);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
