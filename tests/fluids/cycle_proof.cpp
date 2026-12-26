#include "fluids/flow.h"

extern unsigned nondet_uint();

int main() {
  constexpr int kSites = 8;
  int target[kSites];
  for (int& next : target) next = static_cast<int>(nondet_uint() % kSites);
  const int start = static_cast<int>(nondet_uint() % kSites);
  const bool owner = sim::fluid::owns_cycle(target, start);
  int at = start;
  int smallest = start;
  bool returns = false;
  for (int i = 0; i < kSites; ++i) {
    at = target[at];
    if (at < smallest) smallest = at;
    if (at == start) {
      returns = true;
      break;
    }
  }
  __ESBMC_assert(owner == (returns && smallest == start && target[start] != start),
                 "the smallest member owns each nontrivial cycle");
}
