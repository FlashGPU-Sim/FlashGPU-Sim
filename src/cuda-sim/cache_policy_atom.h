#pragma once

// Simulator-internal encoding for the opaque 64-bit PTX cache policy created
// by `createpolicy`, plus the scalar f32 operations used by the supported
// atom/red subset.  A cache policy is a performance hint only: no functional
// result may depend on these bits, so the layout below is deliberately not a
// claim about any hardware encoding.  It is deterministic, distinguishes the
// policy kind and eviction priorities, preserves a fractional policy's f32
// fraction exactly, and distinguishes range policies by a truncated mix of
// (base, primary-size, total-size).
//
//   bits 63:60  magic (0xC)
//   bit  59     kind: 0 = fractional, 1 = range
//   bits 58:56  primary eviction priority
//   bits 55:53  secondary eviction priority (7 = absent)
//   bits 52:32  zero for fractional; range mix bits for range
//   bits 31:0   f32 fraction bits for fractional; range mix bits for range

#include <cmath>
#include <cstdint>
#include <cstring>

namespace flash_gpgpu_sim {

enum class evict_priority : unsigned {
  normal = 0,
  first = 1,
  last = 2,
  unchanged = 3,
  no_allocate = 4,
  absent = 7,
};

inline bool valid_evict_priority(unsigned priority, bool allow_absent) {
  return priority <= static_cast<unsigned>(evict_priority::no_allocate) ||
         (allow_absent &&
          priority == static_cast<unsigned>(evict_priority::absent));
}

inline uint64_t policy_header(bool range, unsigned primary,
                              unsigned secondary) {
  return (0xCULL << 60) | (range ? (1ULL << 59) : 0ULL) |
         (static_cast<uint64_t>(primary & 7U) << 56) |
         (static_cast<uint64_t>(secondary & 7U) << 53);
}

// Returns false (and leaves *bits untouched) for any input outside the
// supported, well-formed subset: unknown priorities, a non-finite fraction,
// or a fraction outside [0, 1].
inline bool encode_fractional_policy(unsigned primary, unsigned secondary,
                                     float fraction, uint64_t *bits) {
  if (bits == nullptr || !valid_evict_priority(primary, false) ||
      !valid_evict_priority(secondary, true) || !std::isfinite(fraction) ||
      fraction < 0.0f || fraction > 1.0f) {
    return false;
  }
  uint32_t fraction_bits = 0;
  std::memcpy(&fraction_bits, &fraction, sizeof(fraction_bits));
  *bits = policy_header(false, primary, secondary) | fraction_bits;
  return true;
}

inline uint64_t policy_mix(uint64_t value) {
  // splitmix64 finalizer: deterministic across hosts and runs.
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

// Returns false for unknown priorities, an empty total range, or a primary
// range larger than the total range.
inline bool encode_range_policy(unsigned primary, unsigned secondary,
                                uint64_t base, uint64_t primary_size,
                                uint64_t total_size, uint64_t *bits) {
  if (bits == nullptr || !valid_evict_priority(primary, false) ||
      !valid_evict_priority(secondary, true) || total_size == 0 ||
      primary_size > total_size) {
    return false;
  }
  const uint64_t mix = policy_mix(base ^ policy_mix(primary_size) ^
                                  policy_mix(total_size + 0x9e3779b97f4a7c15ULL));
  *bits = policy_header(true, primary, secondary) |
          (mix & ((1ULL << 53) - 1ULL));
  return true;
}

inline bool is_valid_policy_bits(uint64_t bits) {
  if ((bits >> 60) != 0xCULL) return false;
  const unsigned primary = static_cast<unsigned>((bits >> 56) & 7ULL);
  const unsigned secondary = static_cast<unsigned>((bits >> 53) & 7ULL);
  if (!valid_evict_priority(primary, false) ||
      !valid_evict_priority(secondary, true)) {
    return false;
  }
  if ((bits & (1ULL << 59)) == 0) {
    if (((bits >> 32) & ((1ULL << 21) - 1ULL)) != 0) return false;
    const uint32_t fraction_bits = static_cast<uint32_t>(bits);
    float fraction = 0.0f;
    std::memcpy(&fraction, &fraction_bits, sizeof(fraction));
    return std::isfinite(fraction) && fraction >= 0.0f && fraction <= 1.0f;
  }
  return true;
}

// .noftz f32 atom/red operations.  Host float arithmetic preserves
// subnormals here (no FTZ is requested or enabled by these helpers), NaN
// inputs to min/max yield the non-NaN operand, and signed zeroes follow PTX
// min/max: min(-0, +0) is -0 and max(-0, +0) is +0.
inline float atom_f32_add_noftz(float a, float b) { return a + b; }

inline float atom_f32_min_noftz(float a, float b) {
  if (std::isnan(a)) return b;
  if (std::isnan(b)) return a;
  if (a == b) return std::signbit(a) || std::signbit(b) ? -0.0f : a;
  return a < b ? a : b;
}

inline float atom_f32_max_noftz(float a, float b) {
  if (std::isnan(a)) return b;
  if (std::isnan(b)) return a;
  if (a == b) return std::signbit(a) && std::signbit(b) ? -0.0f : 0.0f;
  return a > b ? a : b;
}

}  // namespace flash_gpgpu_sim
