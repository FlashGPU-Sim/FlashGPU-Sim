#pragma once
#include "sparse_mma.h"
#include "ws_mask.h"

namespace flash_gpgpu_sim {
// WS reuses the ordinary type encoding but has its own M/N and shift fields.
// Normalize only those fields before invoking the common datatype decoder.
inline uint32_t tcgen05_ws_type_descriptor(uint32_t raw) {
  return (raw & ~0xdf000000u) | (8u << 24);
}
template <typename T>
bool tcgen05_ws_descriptor_supported(uint32_t raw, unsigned group,
                                     bool integer = false) {
  const unsigned m = ((raw >> 24) & 31) * 16;
  const unsigned n = ((raw >> 17) & 63) * 8;
  if (group != 1 || (m != 32 && m != 64 && m != 128) ||
      (n != 64 && n != 128 && n != 256) || (m == 32 && (raw >> 30) == 3))
    return false;
  const auto normalized = tcgen05_ws_type_descriptor(raw);
  if (raw & 4)
    return n != 256 && tcgen05_sparse_unscaled_descriptor_supported<T>(
                           normalized, 1, integer);
  if constexpr (std::is_same_v<T, uint16_t>)
    return tcgen05_f16_descriptor_supported(normalized, 1);
  else if constexpr (std::is_same_v<T, uint32_t>)
    return tcgen05_tf32_descriptor_supported(normalized, 1);
  else
    return integer ? tcgen05_i8_descriptor_supported(normalized, 1)
                   : tcgen05_fp8_descriptor_supported(normalized, 1);
}
template <typename T>
tcgen05_mma_descriptor_t tcgen05_decode_ws_descriptor(uint32_t raw,
                                                      unsigned group,
                                                      bool integer = false) {
  assert(tcgen05_ws_descriptor_supported<T>(raw, group, integer));
  const auto normalized = tcgen05_ws_type_descriptor(raw);
  tcgen05_mma_descriptor_t d;
  if (raw & 4)
    d = tcgen05_decode_sparse_unscaled_descriptor<T>(normalized, 1, integer);
  else if constexpr (std::is_same_v<T, uint16_t>)
    d = tcgen05_decode_f16_mma_descriptor(normalized, 1);
  else if constexpr (std::is_same_v<T, uint32_t>)
    d = tcgen05_decode_tf32_mma_descriptor(normalized, 1);
  else
    d = integer ? tcgen05_decode_i8_mma_descriptor(normalized, 1)
                : tcgen05_decode_fp8_mma_descriptor(normalized, 1);
  d.m = ((raw >> 24) & 31) * 16;
  return d;
}
} // namespace flash_gpgpu_sim
