#include "batch_replay.h"

namespace {

bool flow_rounding() {
  constexpr uint32_t kSeed = 45;
  constexpr int kWorld[] = {0};
  auto env = replay::environment(kSeed);
  const auto check = [&](const char* expected) {
    auto frames = replay::run<replay::Host>(env, kWorld, kSeed, 52);
    const auto frame = sim::bind_state(env, frames.back());
    if (frame.tick[0] == 88 && frame.cells.material[146] == sim::material_id(expected)) return true;
    std::cerr << "Seed 45, tick " << frame.tick[0] << ", cell 146 expected " << expected << ", got material "
              << static_cast<int>(frame.cells.material[146]) << '\n';
    return false;
  };
  if (!check("air")) return false;
  env.chem.contract = true;
  return check("smoke");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 1 && !flow_rounding()) return 1;
  return replay::run_tests<replay::Host>(argc, argv);
}
