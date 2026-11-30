#ifndef FLASHGPU_BF16_BITS_H
#define FLASHGPU_BF16_BITS_H
#include <cmath>
#include <cstdint>
#include <cstring>

inline uint16_t bf16_round_f32_rn(uint32_t bits) {
  if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fffU;
  return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

inline float bf16_as_float(uint16_t bits) {
  uint32_t word = static_cast<uint32_t>(bits) << 16;
  float value;
  std::memcpy(&value, &word, sizeof(value));
  return value;
}

// BF16 products are exact in binary64. FastTwoSum retains the residual of
// adding the BF16 addend, including a tiny addend at a BF16 rounding tie.
// This avoids double rounding through a binary32 FMA.
inline uint16_t bf16_fma_rn_bits(uint16_t a, uint16_t b, uint16_t c) {
  double product = static_cast<double>(bf16_as_float(a)) * bf16_as_float(b);
  double addend = bf16_as_float(c);
  double hi = product + addend;
  double lo = std::fabs(product) >= std::fabs(addend)
                  ? addend - (hi - product)
                  : product - (hi - addend);
  float rounded = static_cast<float>(hi);
  uint32_t bits;
  std::memcpy(&bits, &rounded, sizeof(bits));
  if (std::isfinite(hi) && (bits & 0xffffU) == 0x8000U) {
    double difference = hi - static_cast<double>(rounded);
    double residual = difference != 0 ? difference : lo;
    if (residual != 0) {
      bool increase_magnitude = (residual > 0) != static_cast<bool>(bits >> 31);
      return static_cast<uint16_t>((bits >> 16) + (increase_magnitude ? 1 : 0));
    }
  }
  return bf16_round_f32_rn(bits);
}
#endif
