#include "worlds/worlds.h"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <utility>

#include "agents/environment.h"
#include "fluids/flow.h"

namespace sim {
namespace {

constexpr float kInfinity = std::numeric_limits<float>::infinity();

template <class T, size_t Size>
constexpr auto table(T value, std::initializer_list<std::pair<size_t, T>> edits) {
  std::array<T, Size> data{};
  data.fill(value);
  for (const auto& [index, item] : edits) data[index] = item;
  return data;
}

#include "catalog/catalog.inc"

constexpr CatalogData kCatalog{};

struct Columns {
  template <class Fn>
  void each(const char*, int worlds, int columns, const Fn& fn) const {
    for (int w = 0; w < worlds; ++w) {
      for (int i = 0; i < columns; ++i) fn(w, i);
    }
  }
};

}  // namespace

std::span<const std::string_view> material_names() { return kNames; }

uint8_t material_id(std::string_view name) {
  const auto* found = std::find(std::begin(kNames), std::end(kNames), name);
  if (found == std::end(kNames)) throw std::invalid_argument("unknown material");
  return static_cast<uint8_t>(found - kNames);
}

Chemistry default_catalog() {
  Chemistry chem{};
  chem.kinds = std::size(kNames);
  chem.air = material_id("air");
  chem.slots = kSlots;
  chem.emits = kEmits;
#define SIM_TABLE(type, name, shape) chem.name = kCatalog.name.data();
#include "catalog/tables.inc"
#undef SIM_TABLE
  return chem;
}

BodyTables default_body_tables() {
  BodyTables result{};
#define SIM_BODY_TABLE(type, name, shape) result.name = kCatalog.name.data();
#include "catalog/body_tables.inc"
#undef SIM_BODY_TABLE
  return result;
}

Schedule pass_rates_for_ticks(int physics_ticks) {
  if (physics_ticks < 0) throw std::invalid_argument("negative tick count");
  Schedule schedule;
  schedule.ticks = physics_ticks;
  constexpr int kRates[] = {1, 1, 2, 2, 2, 2, 8, 2, 8};
  const int scale = physics_ticks > 0 && physics_ticks < 4 ? physics_ticks : 4;
  for (int i = 0; i < schedule.count; ++i) schedule.rates[i] = std::max(1, kRates[i] * scale / 4);
  return schedule;
}

Worlds::Worlds(Grid grid, uint32_t first_seed) : grid_(grid) {
  const auto chem = default_catalog();
  workspace_.resize(workspace_bytes(grid, chem.kinds, false));
  const size_t size = static_cast<size_t>(grid.n) * grid.worlds;
  keys_.resize(grid.worlds);
  ticks_.resize(grid.worlds);
  material_.resize(size);
  burn_.resize(size);
  age_.resize(size);
  dig_.resize(size);
  moisture_.resize(size);
  temp_.resize(size);
  light_.resize(size);
  odor_.resize(size / 8);
  sound_.resize(size / 8);
  charge_.resize(size);
  const auto shell = material_id("bedrock");
  for (int w = 0; w < grid.worlds; ++w) {
    keys_[w] = {0, first_seed + w};
    for (int i = 0; i < grid.n; ++i) {
      const int j = w * grid.n + i;
      material_[j] = grid.interior(i) ? chem.air : shell;
      temp_[j] = to_bf16(chem.start_temp[material_[j]]);
    }
  }
}

Cells Worlds::cells() {
  Cells result{material_.data(), temp_.data(), charge_.data(), burn_.data(), age_.data(),
               light_.data(),    odor_.data(), sound_.data(),  dig_.data(),  moisture_.data()};
  if (!pressure_.empty()) {
    result.pressure_pa = pressure_.data();
    result.velocity_m_s = velocity_.data();
    result.displacement = displacement_.data();
    result.exchange_m_s = exchange_.data();
    result.exchange_displacement = exchange_displacement_.data();
  }
  return result;
}

Batch Worlds::batch() { return {grid_, cells(), default_catalog(), keys_.data(), ticks_.data()}; }

void Worlds::enable_flow() {
  if (!pressure_.empty() || !grid_.worlds) return;
  const auto chem = default_catalog();
  workspace_.resize(workspace_bytes(grid_, chem.kinds, true));
  const size_t size = material_.size();
  const size_t vertical = size - static_cast<size_t>(grid_.worlds) * grid_.nx * grid_.nz;
  velocity_.resize(3 * size);
  displacement_.resize(3 * size);
  exchange_.resize(vertical);
  exchange_displacement_.resize(vertical);
  pressure_.resize(size);
  std::vector<Phase> phases(grid_.worlds);
  for (auto& phase : phases) phase.active = true;
  refresh_flow(Columns{}, Pass{grid_, cells(), chem, {}, phases.data()}, nullptr);
}

void Worlds::advance(Schedule schedule) {
  if (!pressure_.empty()) {
    for (auto& op : schedule.ops) {
      if (op == Operation::Move) op = Operation::Flow;
    }
  }
  run_ticks(batch(), schedule, workspace_);
  for (auto& tick : ticks_) tick = static_cast<int32_t>(static_cast<uint32_t>(tick) + schedule.ticks);
}

}  // namespace sim
