#include "agents/buffers.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace sim {
namespace {

void require(bool valid, const char* message) {
  if (!valid) throw std::invalid_argument(message);
}

struct Shape {
  size_t worlds, sites, vertical, agents, slots, signals;
  bool flow;

  explicit Shape(const Environment& env)
      : worlds(env.grid.worlds),
        sites(worlds * env.grid.n),
        vertical(sites - worlds * env.grid.nx * env.grid.nz),
        agents(worlds * env.agents),
        slots(agents * env.body.inventory_size),
        signals(agents * env.body.signal_width()),
        flow(env.flow) {}

  template <class Fields, class Visit>
  void cells(Fields& c, Visit visit) const {
    visit(c.material, sites);
    visit(c.temp, sites);
    visit(c.charge, sites);
    visit(c.burn, sites);
    visit(c.age, sites);
    visit(c.light, sites);
    visit(c.odor, sites / 8);
    visit(c.sound, sites / 8);
    visit(c.dig_progress, sites);
    visit(c.moisture, sites);
    if (flow) {
      visit(c.pressure_pa, sites);
      visit(c.velocity_m_s, 3 * sites);
      visit(c.displacement, 3 * sites);
      visit(c.exchange_m_s, vertical);
      visit(c.exchange_displacement, vertical);
    } else {
      require(!c.pressure_pa && !c.velocity_m_s && !c.displacement && !c.exchange_m_s && !c.exchange_displacement,
              "unexpected fluid buffers");
    }
  }

  template <class Fields, class Visit>
  void bodies(Fields& b, Visit visit) const {
    visit(b.pos, 3 * agents);
    visit(b.facing, agents);
    visit(b.energy, agents);
    visit(b.health, agents);
    visit(b.body_temp, agents);
    visit(b.signal, signals);
    visit(b.oxygen, agents);
    visit(b.inv_temp, slots);
    visit(b.grounded, agents);
    visit(b.inv_mat, slots);
    visit(b.inv_age, slots);
    visit(b.inv_burn, slots);
    visit(b.inv_has, slots);
    visit(b.alive, agents);
    visit(b.inv_moisture, slots);
  }

  template <class Fields, class Visit>
  void frame(Fields& f, Visit visit) const {
    cells(f.cells, visit);
    visit(f.keys, worlds);
    visit(f.tick, worlds);
    visit(f.step, worlds);
    bodies(f.bodies, visit);
  }
};

// Visit wider fields before narrower ones so every byte in a packed state belongs to a field.
struct Layout {
  std::byte* base{};
  size_t offset{};

  template <class T>
  T* take(size_t count) {
    T* ptr = base && count ? reinterpret_cast<T*>(base + offset) : nullptr;
    offset += count * sizeof(T);
    return ptr;
  }

  Frame state(const Shape& shape) {
    Frame result{};
    shape.frame(result, [this]<class T>(T*& field, size_t count) { field = take<T>(count); });
    return result;
  }

  agents::Workspace workspace(const Environment& env) {
    const Shape shape(env);
    agents::Workspace result{};
    result.phases = take<Phase>(env.flow ? shape.worlds : 0);
    result.scratch = take<agents::AgentScratch>(shape.agents);
    result.physics_keys = take<Key>(shape.worlds);
    const size_t bytes = workspace_bytes(env.grid, env.chem.kinds, env.flow);
    if (auto* data = take<std::byte>(bytes)) result.physics = {data, bytes};
    return result;
  }
};

void check_storage(std::span<std::byte> storage, size_t needed) {
  require(storage.size() >= needed && (!needed || storage.data()) &&
              reinterpret_cast<uintptr_t>(storage.data()) % alignof(float) == 0,
          "missing, undersized or misaligned storage");
}

// Read-only buffers may share storage, including broadcast inputs supplied by a compiler.
class Ranges {
  struct Range {
    uintptr_t start, end;
    bool write;
  };
  std::array<Range, 192> ranges_{};
  size_t used_ = 0;

 public:
  explicit Ranges(Environment env) {
    agents::visit_catalog(env, [this](auto* ptr, size_t count) { add(ptr, count, false); });
  }

  template <class T>
  void add(T* ptr, size_t count, bool write) {
    if (!count) return;
    const auto start = reinterpret_cast<uintptr_t>(ptr);
    require(ptr && start % alignof(T) == 0, "missing or misaligned field");
    require(count <= (std::numeric_limits<uintptr_t>::max() - start) / sizeof(T), "field address overflow");
    require(used_ < ranges_.size(), "too many buffers");
    ranges_[used_++] = {start, start + count * sizeof(T), write};
  }

  template <class T>
  void span(std::span<T> view, size_t count, bool optional = false) {
    if (optional && view.empty()) return;
    require(view.size() == count, "wrong tensor size");
    add(view.data(), count, !std::is_const_v<T>);
  }

  auto read() {
    return [this](auto* ptr, size_t count) { add(ptr, count, false); };
  }

  auto write() {
    return [this](auto* ptr, size_t count) { add(ptr, count, true); };
  }

  void check() {
    std::sort(ranges_.begin(), ranges_.begin() + used_,
              [](const Range& a, const Range& b) { return a.start < b.start; });
    uintptr_t end = 0, write_end = 0;
    for (size_t i = 0; i < used_; ++i) {
      const auto& r = ranges_[i];
      require(r.start >= (r.write ? end : write_end), "overlapping simulation buffers");
      end = std::max(end, r.end);
      if (r.write) write_end = r.end;
    }
  }
};

}  // namespace

void agents::check_environment(const Environment& env) {
  const auto& g = env.grid;
  const auto& c = env.chem;
  const auto& b = env.body;
  workspace_bytes(g, c.kinds, env.flow);
  require(env.season_ticks >= 0, "negative season length");
  require(c.air >= 0 && c.air < c.kinds && c.slots >= 1 && c.slots <= 2 && c.emits >= 1 && c.emits <= 3,
          "invalid catalog dimensions");
  constexpr int kLimit = std::numeric_limits<int>::max();
  // Positions, inventory and signal loops use signed indices within a single world.
  require(env.agents > 0 && env.agents <= kLimit / 3, "invalid agent count");
  require(b.inventory_size >= 1 && b.inventory_size <= kLimit / env.agents && b.signal_channels >= 0 &&
              b.signal_channels <= kLimit / env.agents,
          "invalid inventory or signal dimensions");
#define SIM_BODY_OPTION(type, name, value) require(std::isfinite(b.name), "nonfinite " #name);
#include "agents/body_config.inc"
#undef SIM_BODY_OPTION
  require(b.max_energy > 0 && b.max_health > 0 && b.initial_energy >= 0 && b.initial_energy <= b.max_energy &&
              b.temp_comfort_lo <= b.temp_comfort_hi,
          "invalid body bounds");
}

size_t state_bytes(const Environment& env) {
  agents::check_environment(env);
  Layout layout;
  layout.state(Shape(env));
  return layout.offset;
}

size_t reset_bytes(const Environment& env) {
  agents::check_environment(env);
  return env.flow ? static_cast<size_t>(env.grid.worlds) * sizeof(Phase) : 0;
}

size_t environment_bytes(const Environment& env) {
  agents::check_environment(env);
  Layout layout;
  layout.workspace(env);
  return layout.offset;
}

Frame bind_state(const Environment& env, std::span<std::byte> storage) {
  check_storage(storage, state_bytes(env));
  return Layout{storage.data()}.state(Shape(env));
}

Phase* agents::check_reset(const Environment& env, Frame frame, const Reset& options, std::span<std::byte> workspace) {
  check_environment(env);
  const Shape shape(env);
  const bool fresh = options.mode == ResetMode::Fresh;
  const bool bodies_only = options.mode == ResetMode::BodiesOnly;
  require(fresh || bodies_only || options.mode == ResetMode::UseCells, "invalid reset mode");
  require(!fresh || (env.shell >= 0 && env.shell < env.chem.kinds), "invalid shell material");
  Ranges ranges(env);
  if (fresh) {
    shape.cells(frame.cells, ranges.write());
  } else {
    shape.cells(frame.cells, ranges.read());
  }
  shape.bodies(frame.bodies, ranges.write());
  ranges.add(frame.keys, shape.worlds, true);
  ranges.add(frame.step, shape.worlds, true);
  ranges.add(frame.tick, shape.worlds, !bodies_only);
  ranges.span(options.selected, shape.worlds, true);
  ranges.span(options.seeds, shape.worlds, true);
  ranges.span(options.spawn, 3 * shape.agents, true);
  const size_t bytes = fresh && env.flow ? shape.worlds * sizeof(Phase) : 0;
  check_storage(workspace, bytes);
  ranges.add(workspace.data(), bytes, true);
  ranges.check();
  return bytes ? reinterpret_cast<Phase*>(workspace.data()) : nullptr;
}

agents::Workspace agents::check_step(const Environment& env, ReadFrame input, Actions actions, Frame output,
                                     int substeps, std::span<std::byte> workspace, const StepOptions& options) {
  require(substeps >= 0, "negative substep count");
  const size_t bytes = environment_bytes(env);
  check_storage(workspace, bytes);
  const Shape shape(env);
  Ranges ranges(env);
  shape.frame(input, ranges.read());
  shape.frame(output, ranges.write());
  ranges.span(actions.motion, shape.agents * kMotionWidth);
  ranges.span(actions.interaction, shape.agents);
  ranges.span(actions.signal, shape.signals);
  ranges.add(workspace.data(), bytes, true);
  ranges.span(options.rate_tick, shape.worlds, true);
  const auto& motion = options.continuous;
  if (!motion.before.empty() || !motion.after.empty() || !motion.effort.empty()) {
    ranges.span(motion.before, shape.agents * kPoseWidth);
    ranges.span(motion.after, shape.agents * kPoseWidth);
    ranges.span(motion.effort, shape.agents, true);
  }
  const auto& heat = options.heat;
  if (!heat.outdoor.empty() || !heat.direction.empty() || !heat.readings.empty() || !heat.effort.empty() ||
      !heat.active_cost.empty() || !heat.solar.empty() || !heat.solar_gain.empty()) {
    const auto& model = heat.config;
    require(model.reach > 0 && model.reach < std::min(env.grid.nx, env.grid.nz), "invalid wind reach");
    require(model.wind_speed >= 0 && std::isfinite(model.wind_speed), "invalid wind speed");
    require(model.insulation >= 0 && model.insulation <= 1, "invalid insulation");
    require(model.heat_per_energy >= 0 && std::isfinite(model.heat_per_energy), "invalid metabolic heat");
    require(model.max_shiver >= 0 && std::isfinite(model.max_shiver), "invalid shivering cost");
    require(model.max_active >= 0 && std::isfinite(model.max_active), "invalid active heating cost");
    require(
        model.airflow == Airflow::SingleRay || model.airflow == Airflow::Bypass || model.airflow == Airflow::Ventilated,
        "invalid airflow model");
    ranges.span(heat.outdoor, shape.worlds);
    ranges.span(heat.direction, shape.worlds);
    ranges.span(heat.readings, shape.agents * kHeatWidth, true);
    ranges.span(heat.effort, shape.agents, true);
    ranges.span(heat.active_cost, shape.agents, true);
    ranges.span(heat.solar, shape.worlds, true);
    ranges.span(heat.solar_gain, shape.agents, true);
  }
  ranges.check();
  return Layout{workspace.data()}.workspace(env);
}

}  // namespace sim
