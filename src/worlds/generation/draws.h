// Reproduce NumPy default_rng terrain draws independently of the simulation tick keys.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace sim::generation {

class Draws {
 public:
  explicit Draws(uint64_t seed) {
    const auto words = seed_sequence(seed);
    increment_ = {(words[2] << 1U) | (words[3] >> 63U), (words[3] << 1U) | 1U};
    state_ = {words[0], words[1]};
    add_increment();
    advance();
  }

  double random() { return static_cast<double>(next64() >> 11U) * 0x1p-53; }

  int integer(int low, int high) {
    if (high <= low) throw std::invalid_argument("empty integer range");
    const auto width = static_cast<uint32_t>(static_cast<int64_t>(high) - low);
    return static_cast<int>(static_cast<int64_t>(low) + integer(width));
  }

  uint32_t integer(uint32_t high) {
    if (high == 0) throw std::invalid_argument("empty integer range");
    if (high == 1) return 0;
    // NumPy uses Lemire rejection for integers and masked indices for shuffles.
    const uint32_t threshold = (0U - high) % high;
    uint64_t product;
    do {
      product = static_cast<uint64_t>(next32()) * high;
    } while (static_cast<uint32_t>(product) < threshold);
    return static_cast<uint32_t>(product >> 32U);
  }

  std::vector<int> permutation(int count) {
    if (count < 0) throw std::invalid_argument("negative permutation size");
    std::vector<int> order(count);
    std::iota(order.begin(), order.end(), 0);
    shuffle(order);
    return order;
  }

  template <class T>
  void shuffle(std::vector<T>& values) {
    for (auto remaining = values.size(); remaining > 1; --remaining) {
      const auto last = remaining - 1;
      const auto mask = std::bit_ceil(remaining) - 1;
      uint64_t index;
      do {
        index = (last <= UINT32_MAX ? next32() : next64()) & mask;
      } while (index > last);
      std::iter_swap(values.begin() + last, values.begin() + index);
    }
  }

 private:
  struct Word128 {
    uint64_t high;
    uint64_t low;
  };

  Word128 state_{};
  Word128 increment_{};
  uint32_t high_half_{};
  bool pending_{};

  // NumPy SeedSequence expands a scalar into two words for the state and two for the stream.
  static std::array<uint64_t, 4> seed_sequence(uint64_t seed) {
    uint32_t factor = 0x43b0d7e5U;
    auto hash = [&factor](uint32_t word) {
      word ^= factor;
      factor *= 0x931e8875U;
      word *= factor;
      return word ^ (word >> 16U);
    };
    std::array<uint32_t, 4> pool{static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32U), 0, 0};
    for (auto& word : pool) word = hash(word);
    for (const auto& source : pool) {
      for (auto& dest : pool) {
        if (&source == &dest) continue;
        const uint32_t mixed = 0xca01f9ddU * dest - 0x4973f715U * hash(source);
        dest = mixed ^ (mixed >> 16U);
      }
    }
    factor = 0x8b51f9ddU;
    std::array<uint64_t, 4> words{};
    for (unsigned i = 0; i < 8; ++i) {
      uint32_t value = pool[i % pool.size()] ^ factor;
      factor *= 0x58f38dedU;
      value *= factor;
      words[i / 2] |= static_cast<uint64_t>(value ^ (value >> 16U)) << (32 * (i % 2));
    }
    return words;
  }

  // Split the low-word product at 32 bits to keep the PCG64 carry portable.
  static uint64_t product_high(uint64_t a, uint64_t b) {
    const uint64_t a0 = static_cast<uint32_t>(a), a1 = a >> 32U;
    const uint64_t b0 = static_cast<uint32_t>(b), b1 = b >> 32U;
    const uint64_t middle = a1 * b0 + ((a0 * b0) >> 32U);
    const uint64_t carry = (a0 * b1 + static_cast<uint32_t>(middle)) >> 32U;
    return a1 * b1 + (middle >> 32U) + carry;
  }

  void add_increment() {
    state_.low += increment_.low;
    state_.high += increment_.high + (state_.low < increment_.low);
  }

  void advance() {
    constexpr Word128 kMultiplier{0x2360ed051fc65da4ULL, 0x4385df649fccf645ULL};
    state_.high =
        state_.high * kMultiplier.low + state_.low * kMultiplier.high + product_high(state_.low, kMultiplier.low);
    state_.low *= kMultiplier.low;
    add_increment();
  }

  uint64_t next64() {
    advance();
    return std::rotr(state_.high ^ state_.low, static_cast<int>(state_.high >> 58U));
  }

  uint32_t next32() {
    // An intervening double leaves the high half pending. See draws_test.cpp.
    if (pending_) {
      pending_ = false;
      return high_half_;
    }
    const uint64_t bits = next64();
    high_half_ = static_cast<uint32_t>(bits >> 32U);
    pending_ = true;
    return static_cast<uint32_t>(bits);
  }
};

}  // namespace sim::generation
