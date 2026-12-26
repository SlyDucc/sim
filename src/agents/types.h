#pragma once

#include <cstdint>
#include <span>
#include <type_traits>

#include "worlds/state.h"

namespace sim {

enum Motion : uint8_t { kTurn, kForward, kStrafe, kJump, kPitch, kYaw };
inline constexpr int kMotionWidth = 6;
enum class Interaction : uint8_t { None, Eat, PickUp, Place, Dig, Push };

struct Actions {
  std::span<const float> motion;         // [worlds, agents, kMotionWidth]
  std::span<const uint8_t> interaction;  // [worlds, agents], unknown codes act as None
  std::span<const float> signal;         // [worlds, agents, body.signal_width()]
};

struct BodyConfig {
#define SIM_BODY_OPTION(type, name, value) type name = value;
#include "agents/body_config.inc"
#undef SIM_BODY_OPTION

  SIM_HD int signal_width() const { return signal_channels > 0 ? signal_channels : 1; }
};

struct BodyTables {
#define SIM_BODY_TABLE(type, name, shape) const type* name{};
#include "catalog/body_tables.inc"
#undef SIM_BODY_TABLE
};

template <bool ReadOnly>
struct BodyFields {
  template <class T>
  using Pointer = std::conditional_t<ReadOnly, const T*, T*>;

  Pointer<int32_t> pos{};
  Pointer<int32_t> facing{};
  Pointer<float> energy{};
  Pointer<float> health{};
  Pointer<float> body_temp{};
  Pointer<uint8_t> grounded{};
  Pointer<uint8_t> inv_mat{};
  Pointer<uint16_t> inv_temp{};
  Pointer<uint8_t> inv_age{};
  Pointer<uint8_t> inv_burn{};
  Pointer<uint8_t> inv_has{};
  Pointer<uint8_t> alive{};
  Pointer<float> signal{};
  Pointer<float> oxygen{};
  Pointer<uint8_t> inv_moisture{};

  SIM_HD BodyFields<true> read() const {
    return {pos,     facing,   energy,  health, body_temp, grounded, inv_mat,     inv_temp,
            inv_age, inv_burn, inv_has, alive,  signal,    oxygen,   inv_moisture};
  }

  SIM_HD BodyFields world(int w, int agents, const BodyConfig& cfg) const {
    const size_t index = static_cast<size_t>(w) * agents;
    const size_t slot = index * cfg.inventory_size;
    return {pos + 3 * index,
            facing + index,
            energy + index,
            health + index,
            body_temp + index,
            grounded + index,
            inv_mat + slot,
            inv_temp + slot,
            inv_age + slot,
            inv_burn + slot,
            inv_has + slot,
            alive + index,
            signal + index * cfg.signal_width(),
            oxygen + index,
            inv_moisture + slot};
  }
};

using Bodies = BodyFields<false>;
using ReadBodies = BodyFields<true>;

}  // namespace sim
