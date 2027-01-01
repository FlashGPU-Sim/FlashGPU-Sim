#pragma once
#include "descriptor.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <vector>

namespace flash_gpgpu_sim {
// SM100 dense I8. Its N granularity differs from the floating-point families.
// Sparse and WS forms are qualified separately; neither is implied here.
inline bool tcgen05_i8_descriptor_supported(uint32_t raw, unsigned group) {
  const unsigned m = ((raw >> 24) & 31) * 16;
  const unsigned n = ((raw >> 17) & 63) * 8;
  constexpr uint32_t forbidden = 0xe081e047u;
  return !(raw & forbidden) && ((raw >> 4) & 3) == 2 && ((raw >> 7) & 7) <= 1 &&
         ((raw >> 10) & 7) <= 1 &&
         (group == 1 ? (m == 64 || m == 128)
                     : group == 2 && (m == 128 || m == 256)) &&
         n && n <= 256 && (group == 1 ? (n <= 32 || n % 16 == 0) : n % 32 == 0);
}
inline tcgen05_mma_descriptor_t
tcgen05_decode_i8_mma_descriptor(uint32_t raw, unsigned group) {
  assert(tcgen05_i8_descriptor_supported(raw, group));
  tcgen05_mma_descriptor_t d{};
  d.d_type = 2;
  d.a_type = (raw >> 7) & 7;
  d.b_type = (raw >> 10) & 7;
  d.saturate = raw & 8;
  d.m = ((raw >> 24) & 31) * 16;
  d.n = ((raw >> 17) & 63) * 8;
  d.k = 32;
  return d;
}
inline std::vector<uint32_t> tcgen05_mma_i8_compute_words(
    const tcgen05_mma_descriptor_t &d, const std::vector<uint8_t> &a,
    const std::vector<uint8_t> &b, const std::vector<uint32_t> &input,
    bool accumulate) {
  assert(d.d_type == 2 && d.a_type <= 1 && d.b_type <= 1 &&
         (d.k == 32 || (d.sparse && d.k == 64)));
  assert(!d.transpose_a && !d.transpose_b && !d.negate_a && !d.negate_b);
  assert(a.size() == d.m * d.k && b.size() == d.n * d.k);
  assert(!accumulate || input.size() == d.m * d.n);
  const auto extend = [](uint8_t value, bool sign) {
    return sign && value >= 128 ? int(value) - 256 : int(value);
  };
  std::vector<uint32_t> out(d.m * d.n);
  for (unsigned row = 0; row < d.m; ++row)
    for (unsigned col = 0; col < d.n; ++col) {
      const unsigned index = row * d.n + col;
      const uint32_t initial = accumulate ? input[index] : 0;
      int64_t sum =
          int64_t(initial) - ((initial & 0x80000000u) ? 0x100000000ll : 0);
      for (unsigned k = 0; k < d.k; ++k)
        sum += extend(a[row * d.k + k], d.a_type) *
               extend(b[col * d.k + k], d.b_type);
      if (d.saturate)
        sum = std::clamp(sum, int64_t(std::numeric_limits<int32_t>::min()),
                         int64_t(std::numeric_limits<int32_t>::max()));
      // Conversion to unsigned defines modulo 2^32, without signed overflow.
      out[index] = uint32_t(sum);
    }
  return out;
}
} // namespace flash_gpgpu_sim
