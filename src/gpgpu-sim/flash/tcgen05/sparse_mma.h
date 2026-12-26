#pragma once
#include "dense_unscaled.h"

namespace flash_gpgpu_sim {
// SM100 ordinary small-float / I8 sparse MMA. Metadata is two TMEM words
// per datapath (PTX Figures 291/292); selector must be zero. Other metadata
// layouts and the SM107 K128 extension are deliberately not implied here.
inline bool tcgen05_sparse_byte_descriptor_supported(uint32_t raw,
                                                     unsigned group,
                                                     bool integer) {
  return (raw & 7) == 4 &&
         (integer ? tcgen05_i8_descriptor_supported(raw & ~7u, group)
                  : tcgen05_fp8_descriptor_supported(raw & ~7u, group));
}
inline tcgen05_mma_descriptor_t
tcgen05_decode_sparse_byte_descriptor(uint32_t raw, unsigned group,
                                      bool integer) {
  assert(tcgen05_sparse_byte_descriptor_supported(raw, group, integer));
  auto d = integer ? tcgen05_decode_i8_mma_descriptor(raw & ~7u, group)
                   : tcgen05_decode_fp8_mma_descriptor(raw & ~7u, group);
  d.sparse = true;
  d.k = 64;
  return d;
}
template <typename T>
bool tcgen05_sparse_unscaled_descriptor_supported(uint32_t raw, unsigned group,
                                                  bool integer = false) {
  if constexpr (std::is_same_v<T, uint8_t>)
    return tcgen05_sparse_byte_descriptor_supported(raw, group, integer);
  if ((raw & 6) != 4)
    return false; // half/TF32 selector is 0 or 1
  if constexpr (std::is_same_v<T, uint16_t>)
    return tcgen05_f16_descriptor_supported(raw & ~7u, group);
  else
    return tcgen05_tf32_descriptor_supported(raw & ~7u, group);
}
template <typename T>
tcgen05_mma_descriptor_t
tcgen05_decode_sparse_unscaled_descriptor(uint32_t raw, unsigned group,
                                          bool integer = false) {
  assert(tcgen05_sparse_unscaled_descriptor_supported<T>(raw, group, integer));
  if constexpr (std::is_same_v<T, uint8_t>)
    return tcgen05_decode_sparse_byte_descriptor(raw, group, integer);
  else {
    auto d = std::is_same_v<T, uint16_t>
                 ? tcgen05_decode_f16_mma_descriptor(raw & ~7u, group)
                 : tcgen05_decode_tf32_mma_descriptor(raw & ~7u, group);
    d.sparse = true;
    d.sparsity_selector = raw & 1;
    d.k *= 2;
    return d;
  }
}

inline bool tcgen05_sparse_pair_valid(unsigned nibble) {
  // PTX explicitly includes 0x6: first element at index 2, second at 1.
  return nibble == 4 || nibble == 8 || nibble == 12 || nibble == 9 ||
         nibble == 13 || nibble == 6 || nibble == 14;
}

// Convert shared logical A or TMEM physical A into expanded physical images.
// The common TMEM assembler then selects full or half datapaths. Sparse
// CTA2/M128 uses Layout C, unlike the folded Layout B of dense CTA2/M128.
template <typename T>
bool tcgen05_expand_sparse_a(const tcgen05_mma_descriptor_t &d,
                             const std::vector<T> &shared_a,
                             const std::vector<std::vector<T>> &tmem_a,
                             const std::vector<std::vector<uint32_t>> &metadata,
                             bool folded, unsigned origin,
                             std::vector<std::vector<T>> &expanded,
                             bool compact_fp4 = false) {
  const unsigned group = metadata.size();
  constexpr bool bytes = std::is_same_v<T, uint8_t>;
  constexpr bool tf32 = std::is_same_v<T, uint32_t>;
  assert(!compact_fp4 || bytes);
  const unsigned pair_size = compact_fp4 ? 2 : 1;
  const unsigned elements = (tf32 ? 1 : 2) * pair_size;
  const unsigned chunk_width = (tf32 ? 2 : 4) * pair_size;
  const unsigned packed_k = d.k / 2, chunks = d.k / chunk_width;
  assert(d.sparse && (group == 1 || group == 2));
  assert(d.k == (compact_fp4 ? 128u : bytes ? 64u : tf32 ? 16u : 32u));
  const unsigned local_m = d.m / group;
  assert(!(group == 2 && local_m == 64 && folded) &&
         "Sparse M128/CTA2 requires half-datapath Layout C, not Layout B");
  assert((tmem_a.empty() && shared_a.size() == d.m * packed_k) ||
         tmem_a.size() == group);
  assert(origin == 0 || (!folded && local_m == 64 && origin == 16));
  expanded.assign(group, std::vector<T>(128 * d.k, 0));
  for (unsigned rank = 0; rank < group; ++rank) {
    assert(metadata[rank].size() == 256);
    assert(tmem_a.empty() || tmem_a[rank].size() == 128 * packed_k);
    for (unsigned row = 0; row < local_m; ++row)
      for (unsigned part = 0; part < (folded ? 128u / local_m : 1u); ++part) {
        const unsigned physical = folded ? row + part * local_m
                                  : local_m == 64
                                      ? row / 16 * 32 + row % 16 + origin
                                      : row;
        for (unsigned chunk = 0; chunk < chunks; ++chunk) {
          // F16/TF32 metadata swaps row-bit 3 with the upper K half.
          // Each selector chooses one 32-bit column (PTX Figures287-290).
          // Byte formats instead use consecutive nibbles across two columns.
          const unsigned meta_row =
              bytes ? physical
                    : (physical / 16) * 16 + physical % 8 + (chunk / 4) * 8;
          const unsigned word = bytes ? chunk / 8 : d.sparsity_selector;
          const unsigned shift =
              bytes ? chunk % 8 * 4
                    : (physical % 16 / 8) * 16 + (chunk % 4) * 4;
          const unsigned indices =
              (metadata[rank][meta_row * 2 + word] >> shift) & 15;
          if (tf32 ? (indices != 4 && indices != 14)
                   : !tcgen05_sparse_pair_valid(indices))
            return false;
          for (unsigned element = 0; element < elements; ++element) {
            const unsigned compressed_k = chunk * elements + element;
            const unsigned a_index =
                d.transpose_a
                    ? compressed_k * d.m + rank * local_m + row
                    : (rank * local_m + row) * packed_k + compressed_k;
            const auto value =
                tmem_a.empty()
                    ? shared_a[a_index]
                    : tmem_a[rank][physical * packed_k + compressed_k];
            expanded[rank][physical * d.k + chunk * chunk_width +
                           (tf32 ? unsigned(indices == 14)
                                 : ((indices >> (element / pair_size * 2)) &
                                    3) * pair_size +
                                       element % pair_size)] = value;
          }
        }
      }
  }
  return true;
}
} // namespace flash_gpgpu_sim
