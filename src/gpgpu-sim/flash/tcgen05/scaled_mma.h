#pragma once
#include "mma.h"
#include "operands.h"

namespace flash_gpgpu_sim {
// Common block32 data path. Frontends provide storage ownership/access; the
// descriptor, packing and arithmetic decisions must agree across PTX/SASS.
inline bool tcgen05_scaled_descriptor_supported(uint32_t raw, unsigned group,
                                                bool compact) {
  return compact ? tcgen05_blackwell_fp4_descriptor_supported(raw, group)
                 : tcgen05_blackwell_mixed_descriptor_supported(raw, group);
}
inline tcgen05_mma_descriptor_t
tcgen05_decode_scaled_descriptor(uint32_t raw, unsigned group, bool compact) {
  assert(tcgen05_scaled_descriptor_supported(raw, group, compact));
  return compact ? tcgen05_decode_mxf4_mma_descriptor(raw, group)
                 : tcgen05_decode_mxf8f6f4_mma_descriptor(raw, group);
}
template <typename Read>
bool tcgen05_gather_scaled(const tcgen05_shared_descriptor_t &sd, unsigned rows,
                           unsigned k, unsigned group, uint8_t format,
                           bool compact, std::vector<uint8_t> &values,
                           Read read) {
  assert(group && rows % group == 0);
  values.resize(rows * k);
  for (unsigned rank = 0; rank < group; ++rank)
    if (!tcgen05_gather_mixed_partition(sd, rows / group, k,
                                        compact ? TCGEN05_MXF8F6F4_FORMAT_E2M1
                                                : format,
                                        compact, rank, values, read))
      return false;
  return true;
}
inline std::vector<uint32_t> tcgen05_scaled_compute(
    const tcgen05_mma_descriptor_t &desc, bool compact,
    const std::vector<uint8_t> &a, const std::vector<uint8_t> &b,
    const std::vector<uint8_t> &sa, const std::vector<uint8_t> &sb,
    const std::vector<uint32_t> &input, bool accumulate) {
  return compact ? tcgen05_mma_mxf4_compute_words(desc, a, b, sa, sb, 32, input,
                                                  accumulate)
                 : tcgen05_mma_mxf8f6f4_compute_words(desc, a, b, sa, sb, input,
                                                      accumulate);
}
} // namespace flash_gpgpu_sim
