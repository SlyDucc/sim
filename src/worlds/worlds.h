#pragma once

#include <span>
#include <string_view>
#include <vector>

#include "simulation/simulation.h"

namespace sim {

Chemistry default_catalog();
std::span<const std::string_view> material_names();
uint8_t material_id(std::string_view name);
Schedule pass_rates_for_ticks(int physics_ticks);

// Owns the default initial cells, clocks, keys and reusable host workspace.
// A view borrows its buffers until the owner moves, enables flow or is destroyed.
class Worlds {
 public:
  explicit Worlds(Grid grid, uint32_t first_seed = 0);

  Grid grid() const { return grid_; }
  Cells cells();
  std::span<Key> keys() { return keys_; }
  std::span<int32_t> ticks() { return ticks_; }
  Batch batch();
  void enable_flow();
  void advance(Schedule schedule = {});

 private:
  Grid grid_;
  std::vector<Key> keys_;
  std::vector<int32_t> ticks_;
  std::vector<uint8_t> material_, burn_, age_, dig_, moisture_;
  std::vector<uint16_t> temp_, light_, odor_, sound_;
  std::vector<int8_t> charge_;
  std::vector<float> pressure_, velocity_, displacement_, exchange_, exchange_displacement_;
  std::vector<std::byte> workspace_;
};

}  // namespace sim
