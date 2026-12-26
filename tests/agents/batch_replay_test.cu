#include "agents/environment.cuh"
#include "batch_replay.h"
#include "device_buffer.cuh"

namespace {

struct Device {
  replay::Buffer<std::byte> catalog;
  sim::Environment env;
  replay::Buffer<std::byte> current, next, work;
  replay::Buffer<sim::Key> seeds;
  replay::Buffer<int32_t> rates;
  replay::Buffer<uint8_t> selected, interaction;
  replay::Buffer<float> motion, signal;

  explicit Device(const sim::Environment& host)
      : catalog(sim::device_catalog_bytes(host)),
        env(sim::upload_catalog(host, catalog.span(), cudaStreamPerThread)),
        current(sim::state_bytes(env)),
        next(sim::state_bytes(env)),
        work(sim::environment_bytes(env)),
        seeds(env.grid.worlds),
        rates(env.grid.worlds),
        selected(env.grid.worlds),
        interaction(env.grid.worlds * env.agents),
        motion(interaction.span().size() * sim::kMotionWidth),
        signal(interaction.span().size() * env.body.signal_width()) {}

  void reset(replay::State& state, const replay::Inputs& in, sim::ResetMode mode) {
    current.upload(state);
    selected.upload(in.selected);
    seeds.upload(in.seeds);
    sim::reset_cuda(env, sim::bind_state(env, current.span()),
                    {.mode = mode, .selected = selected.span(), .seeds = seeds.span()}, work.span(),
                    cudaStreamPerThread);
    state = current.read();
  }

  void step(replay::State& state, const replay::Inputs& in, int ticks) {
    current.upload(state);
    motion.upload(in.motion);
    interaction.upload(in.interaction);
    signal.upload(in.signal);
    sim::StepOptions options;
    if (!in.rates.empty()) {
      rates.upload(in.rates);
      options.rate_tick = rates.span();
    }
    sim::step_cuda(env, sim::bind_state(env, current.span()).read(), {motion.span(), interaction.span(), signal.span()},
                   sim::bind_state(env, next.span()), ticks, work.span(), cudaStreamPerThread, options);
    state = next.read();
  }
};

}  // namespace

int main(int argc, char** argv) { return replay::run_tests<Device>(argc, argv); }
