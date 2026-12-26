#include <cstdint>

#include "agents/reset.h"

#ifndef AGENTS
#define AGENTS 4
#endif

extern int nondet_int();

int main() {
  constexpr int kAgents = AGENTS;
  static_assert(kAgents > 0);
  const int sites = nondet_int(), agent = nondet_int();
  __ESBMC_assume(sites >= kAgents && agent >= 0 && agent < kAgents);
  const int rank = sim::agents::floor_rank(agent, kAgents, sites);
  __ESBMC_assert(rank >= 0 && rank < sites, "spawn rank is in bounds");
  if constexpr (kAgents == 1) {
    __ESBMC_assert(rank == sites / 2, "single agent starts at the midpoint");
  } else {
    if (agent + 1 < kAgents) {
      const int next = sim::agents::floor_rank(agent + 1, kAgents, sites);
      __ESBMC_assert(rank < next, "spawn ranks never repeat or reverse");
    }
    const int64_t delta = int64_t{rank} * (kAgents - 1) - int64_t{agent} * (sites - 1);
    const int64_t error = 2 * (delta < 0 ? -delta : delta);
    __ESBMC_assert(error <= kAgents - 1 && (error < kAgents - 1 || rank % 2 == 0),
                   "choose nearest site with ties to even");
  }
}
