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
inline bool tcgen05_sparse_pair_valid(unsigned nibble) {
  // PTX explicitly includes 0x6: first element at index 2, second at 1.
  return nibble == 4 || nibble == 8 || nibble == 12 || nibble == 9 ||
         nibble == 13 || nibble == 6 || nibble == 14;
}

// Convert shared logical A or TMEM physical A into expanded physical images.
// The existing common TMEM assembler then handles CTA2 folded N partitions.
// Metadata may differ between the two folded images even for shared A.
inline bool tcgen05_expand_sparse_byte_a(
    const tcgen05_mma_descriptor_t &d, const std::vector<uint8_t> &shared_a,
    const std::vector<std::vector<uint8_t>> &tmem_a,
    const std::vector<std::vector<uint32_t>> &metadata, bool folded,
    unsigned origin, std::vector<std::vector<uint8_t>> &expanded) {
  const unsigned group = metadata.size();
  assert(d.sparse && d.k == 64 && (group == 1 || group == 2));
  const unsigned local_m = d.m / group;
  assert((tmem_a.empty() && shared_a.size() == d.m * 32) ||
         tmem_a.size() == group);
  assert(origin == 0 || (!folded && local_m == 64 && origin == 16));
  expanded.assign(group, std::vector<uint8_t>(128 * 64, 0));
  for (unsigned rank = 0; rank < group; ++rank) {
    assert(metadata[rank].size() == 256);
    assert(tmem_a.empty() || tmem_a[rank].size() == 128 * 32);
    for (unsigned row = 0; row < local_m; ++row)
      for (unsigned part = 0; part < (folded ? 2u : 1u); ++part) {
        const unsigned physical = folded ? row + part * 64
                                  : local_m == 64
                                      ? row / 16 * 32 + row % 16 + origin
                                      : row;
        for (unsigned chunk = 0; chunk < 16; ++chunk) {
          const unsigned indices =
              (metadata[rank][physical * 2 + chunk / 8] >> (chunk % 8 * 4)) &
              15;
          if (!tcgen05_sparse_pair_valid(indices))
            return false;
          for (unsigned element = 0; element < 2; ++element) {
            const unsigned compressed_k = chunk * 2 + element;
            const unsigned a_index =
                d.transpose_a ? compressed_k * d.m + rank * local_m + row
                              : (rank * local_m + row) * 32 + compressed_k;
            const auto value = tmem_a.empty()
                                   ? shared_a[a_index]
                                   : tmem_a[rank][physical * 32 + compressed_k];
            expanded[rank][physical * 64 + chunk * 4 +
                           ((indices >> (element * 2)) & 3)] = value;
          }
        }
      }
  }
  return true;
}
} // namespace flash_gpgpu_sim
