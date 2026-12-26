#pragma once

#include "agents/environment.h"
#include "agents/scene.h"
#include "simulation/physics.h"

namespace sim::agents {

struct Workspace {
  AgentScratch* scratch;
  Key* physics_keys;
  Phase* phases;
  std::span<std::byte> physics;
};

void check_environment(const Environment& env);
Phase* check_reset(const Environment& env, Frame frame, const Reset& options, std::span<std::byte> workspace);
Workspace check_step(const Environment& env, ReadFrame input, Actions actions, Frame output, int substeps,
                     std::span<std::byte> workspace, const StepOptions& options);

template <class Visit>
void visit_catalog(Environment& env, Visit visit) {
  auto& c = env.chem;
  const size_t material = c.kinds;
  const size_t pair = material * material;
  const size_t reaction = pair * c.slots, emit = material * c.emits, scalar = 1, rgb = 3 * material;
#define SIM_TABLE(type, name, shape) visit(c.name, shape);
#include "catalog/tables.inc"
#undef SIM_TABLE
#define SIM_BODY_TABLE(type, name, shape) visit(env.tables.name, shape);
#include "catalog/body_tables.inc"
#undef SIM_BODY_TABLE
}

}  // namespace sim::agents
