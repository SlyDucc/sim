#pragma once

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#ifdef __CUDACC__
#define SIM_HD __host__ __device__
#define SIM_DEVICE __device__
#else
#define SIM_HD
#define SIM_DEVICE
#endif

namespace sim {

struct Key {
  uint32_t a, b;
};

// Keep the approximate CUDA quotient for clients such as Bruh's sensors.
// Physics uses ordinary division because one bit can change a threshold decision.
SIM_HD inline float divide(float a, float b) {
#ifdef __CUDA_ARCH__
  return __fdividef(a, b);
#else
  return a / b;
#endif
}

SIM_HD inline uint32_t float_bits(float value) {
#ifdef __CUDA_ARCH__
  return __float_as_uint(value);
#else
  return std::bit_cast<uint32_t>(value);
#endif
}

SIM_HD inline float from_bf16(uint16_t value) {
  const auto word = static_cast<uint32_t>(value) << 16U;
#ifdef __CUDA_ARCH__
  return __uint_as_float(word);
#else
  return std::bit_cast<float>(word);
#endif
}

SIM_HD inline uint16_t to_bf16(float value) {
  const auto word = float_bits(value);
  if ((word & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
  return static_cast<uint16_t>((word + 0x7fffU + ((word >> 16U) & 1U)) >> 16U);
}

struct Grid {
  int nx, ny, nz, n, worlds;

  SIM_HD int x(int i) const { return i / (ny * nz); }
  SIM_HD int y(int i) const { return (i / nz) % ny; }
  SIM_HD int z(int i) const { return i % nz; }
  SIM_HD int index(int x, int y, int z) const { return (x * ny + y) * nz + z; }
  SIM_HD bool interior(int i) const {
    return x(i) > 0 && x(i) < nx - 1 && y(i) > 0 && y(i) < ny - 1 && z(i) > 0 && z(i) < nz - 1;
  }
  SIM_HD int stride(int axis) const { return axis == 0 ? ny * nz : (axis == 1 ? nz : 1); }
  SIM_HD int extent(int axis) const { return axis == 0 ? nx : (axis == 1 ? ny : nz); }
  SIM_HD int neighbor(int i, int axis, int sign) const {
    const int coord = axis == 0 ? x(i) : (axis == 1 ? y(i) : z(i));
    return coord + sign < 0 || coord + sign >= extent(axis) ? -1 : i + sign * stride(axis);
  }
  struct Faces {
    static constexpr int kMissing = -1;
    int neighbors[6];
    SIM_HD bool floor() const { return neighbors[3] == kMissing; }
    SIM_HD bool sky() const { return neighbors[2] == kMissing; }
  };

  SIM_HD static unsigned offset(unsigned i, unsigned stride) {
    const unsigned mask = stride - 1U;
    return (stride & mask) ? i % stride : i & mask;
  }

  SIM_HD Faces faces(int i) const {
    const int plane = ny * nz;
    const int yz = offset(i, plane);
    const int z = offset(i, nz);
    constexpr auto kMissing = Faces::kMissing;
    return {{i < n - plane ? i + plane : kMissing, i >= plane ? i - plane : kMissing,
             yz < plane - nz ? i + nz : kMissing, yz >= nz ? i - nz : kMissing, z + 1 < nz ? i + 1 : kMissing,
             z ? i - 1 : kMissing}};
  }

  SIM_HD int roll(int i, int axis, int sign) const {
    const int j = neighbor(i, axis, sign);
    return j >= 0 ? j : i - sign * stride(axis) * (extent(axis) - 1);
  }
};

struct Parcel {
  uint8_t material;
  uint16_t temp;
  int8_t charge;
  uint8_t burn, age, moisture;
};

// One contiguous array per field. Only parcels travel when matter moves.
template <bool ReadOnly>
struct CellFields {
  template <class T>
  using Pointer = std::conditional_t<ReadOnly, const T*, T*>;

  Pointer<uint8_t> material{};
  Pointer<uint16_t> temp{};
  Pointer<int8_t> charge{};
  Pointer<uint8_t> burn{};
  Pointer<uint8_t> age{};
  Pointer<uint16_t> light{};
  Pointer<uint16_t> odor{};
  Pointer<uint16_t> sound{};
  Pointer<uint8_t> dig_progress{};
  Pointer<uint8_t> moisture{};
  Pointer<float> pressure_pa{};
  Pointer<float> velocity_m_s{};
  Pointer<float> displacement{};
  Pointer<float> exchange_m_s{};
  Pointer<float> exchange_displacement{};

  SIM_HD CellFields<true> read() const {
    return {material,    temp,         charge,       burn,         age,
            light,       odor,         sound,        dig_progress, moisture,
            pressure_pa, velocity_m_s, displacement, exchange_m_s, exchange_displacement};
  }
  SIM_HD CellFields world(Grid g, int w) const {
    CellFields c = *this;
    const size_t base = static_cast<size_t>(w) * g.n;
    if (material) c.material += base;
    if (temp) c.temp += base;
    if (charge) c.charge += base;
    if (burn) c.burn += base;
    if (age) c.age += base;
    if (light) c.light += base;
    if (odor) c.odor += base / 8;
    if (sound) c.sound += base / 8;
    if (dig_progress) c.dig_progress += base;
    if (moisture) c.moisture += base;
    if (pressure_pa) c.pressure_pa += base;
    if (velocity_m_s) c.velocity_m_s += 3 * base;
    if (displacement) c.displacement += 3 * base;
    if (exchange_m_s) {
      const size_t face = static_cast<size_t>(w) * (g.n - g.nx * g.nz);
      c.exchange_m_s += face;
      c.exchange_displacement += face;
    }
    return c;
  }
  SIM_HD Parcel load(int i) const {
    return {material[i], temp[i], charge[i], burn[i], age[i], moisture ? moisture[i] : uint8_t{0}};
  }
  SIM_HD void store(int i, Parcel v) const
    requires(!ReadOnly)
  {
    material[i] = v.material;
    temp[i] = v.temp;
    charge[i] = v.charge;
    burn[i] = v.burn;
    age[i] = v.age;
    if (moisture) moisture[i] = v.moisture;
  }
  SIM_HD void reset(int i, uint8_t product) const
    requires(!ReadOnly)
  {
    material[i] = product;
    age[i] = 0;
    burn[i] = 0;
    if (moisture) moisture[i] = 0;
  }
};

using Cells = CellFields<false>;
using ReadCells = CellFields<true>;

enum State : int8_t { kSolid, kPowder, kLiquid, kGas };
inline constexpr int kFall = 0;
inline constexpr int kBreak = 1;

struct Chemistry {
  int kinds{}, air{}, slots{}, emits{};
#define SIM_TABLE(type, name, shape) const type* name{};
#include "catalog/tables.inc"
#undef SIM_TABLE

  bool contract = false;
  bool x64_draws = false;

  SIM_HD float multiply_add(float a, float b, float c) const {
#ifdef __CUDA_ARCH__
    return __fadd_rn(__fmul_rn(a, b), c);
#else
    if (contract) return fmaf(a, b, c);
    // An inlined caller can fuse either product into the sum (see computed_addend in worlds_test.cpp).
#if defined(__GNUC__) && __GNUC__ >= 12 && !defined(__CUDACC__)
    return __builtin_assoc_barrier(a * b) + __builtin_assoc_barrier(c);
#else
    const volatile float product = a * b;
    const volatile float addend = c;
    return product + addend;
#endif
#endif
  }

  SIM_HD int id(uint8_t m) const { return m < kinds ? m : kinds - 1; }
  SIM_HD float effective_density(uint8_t m, uint16_t t) const {
    const int i = id(m);
    if (state[i] != kGas) return density[i];
    const float temp = from_bf16(t);
    const float kelvin = (temp < -200.f ? -200.f : temp) + 273.15f;
    return density[i] * (293.15f / kelvin);
  }
};

struct Projection {
  const float* response{};
  const float* predicted{};
  const float* threshold{};
  const float* weight{};
  float* rounding{};
};

}  // namespace sim
