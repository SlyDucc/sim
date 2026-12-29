#include "batch_replay.h"

#include <vector>

namespace {

bool flow_rounding() {
  constexpr uint32_t kSeed = 45;
  constexpr int kWorld[] = {0};
  auto env = replay::environment(kSeed);
  // This rounding case reaches its smoke boundary only with the original fruit decay and emission rules.
  auto& chem = env.chem;
  const auto fruit = sim::material_id("fruit");
  const auto emit = static_cast<size_t>(fruit) * chem.emits;
  const int rules = chem.kinds * chem.emits;
  std::vector ages(chem.age_into, chem.age_into + chem.kinds);
  std::vector products(chem.emit_product, chem.emit_product + rules);
  std::vector chances(chem.emit_chance, chem.emit_chance + rules);
  ages[fruit] = sim::material_id("rot");
  products[emit] = sim::material_id("seed");
  chances[emit] = 0.024690088f;
  chem.age_into = ages.data();
  chem.emit_product = products.data();
  chem.emit_chance = chances.data();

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
