#pragma once
#include "dense_unscaled.h"
#include "operands.h"
#include "sparse_mma.h"

namespace flash_gpgpu_sim {
// Common block-scaled data path. Frontends provide storage ownership/access;
// the descriptor, packing and arithmetic decisions must agree across PTX/SASS.
inline bool tcgen05_scaled_descriptor_supported(uint32_t raw, unsigned group,
                                                bool compact,
                                                unsigned block_size = 32,
                                                bool sparse = false) {
  if (sparse) {
    // Blackwell metadata selector zero; paired sparse scaled MMA is M256 only.
    if ((raw & 7) != 4 || (group == 2 && ((raw >> 27) & 3) != 2))
      return false;
    raw &= ~7u;
  }
  return compact ? tcgen05_blackwell_fp4_descriptor_supported(raw, group,
                                                              block_size)
                 : block_size == 32 &&
                       tcgen05_blackwell_mixed_descriptor_supported(raw, group);
}
inline tcgen05_mma_descriptor_t
tcgen05_decode_scaled_descriptor(uint32_t raw, unsigned group, bool compact,
                                 unsigned block_size = 32,
                                 bool sparse = false) {
  assert(tcgen05_scaled_descriptor_supported(raw, group, compact, block_size,
                                             sparse));
  auto desc = compact
                  ? tcgen05_decode_mxf4_mma_descriptor(raw & ~7u, group, false,
                                                       block_size)
                  : tcgen05_decode_mxf8f6f4_mma_descriptor(raw & ~7u, group);
  desc.sparse = sparse;
  if (sparse)
    desc.k *= 2;
  return desc;
}
template <typename Read>
bool tcgen05_gather_scaled(const tcgen05_shared_descriptor_t &sd, unsigned rows,
                           unsigned k, unsigned group, uint8_t format,
                           bool compact, std::vector<uint8_t> &values,
                           Read read, bool transpose = false) {
  assert(group && rows % group == 0);
  if (!tcgen05_mma_shared_type_supported(sd, 1, transpose))
    return false;
  values.resize(rows * k);
  for (unsigned rank = 0; rank < group; ++rank)
    if (!tcgen05_gather_mixed_partition(sd, rows / group, k,
                                        compact ? TCGEN05_MXF8F6F4_FORMAT_E2M1
                                                : format,
                                        compact, rank, values, read, transpose))
      return false;
  return true;
}
inline std::vector<uint32_t> tcgen05_scaled_compute(
    const tcgen05_mma_descriptor_t &desc, bool compact,
    const std::vector<uint8_t> &a, const std::vector<uint8_t> &b,
    const std::vector<uint8_t> &sa, const std::vector<uint8_t> &sb,
    const std::vector<uint32_t> &input, bool accumulate) {
  return compact ? tcgen05_mma_mxf4_compute_words(desc, a, b, sa, sb,
                                                  desc.scale_block_size, input,
                                                  accumulate)
                 : tcgen05_mma_mxf8f6f4_compute_words(desc, a, b, sa, sb, input,
                                                      accumulate);
}

// B200 native address-tag probes: each output-row CTA reads its own SFB
// image. Dense M128/CTA2 folds N into two datapath groups; with the required
// replicated scale partitions both groups read the same N/2 prefix.
// This models replicated 32-lane partitions, not arbitrary unequal replicas.
template <typename Read>
std::vector<std::vector<uint8_t>>
tcgen05_read_b_scales(const tcgen05_mma_descriptor_t &desc, unsigned group,
                      Read read) {
  assert(group == 1 || group == 2);
  const bool folded = group == 2 && desc.m == 128 && !desc.sparse;
  const unsigned rows = folded ? desc.n / 2 : desc.n;
  const unsigned blocks = desc.k / tcgen05_scale_k_span(desc);
  std::vector<std::vector<uint8_t>> images;
  for (unsigned rank = 0; rank < group; ++rank) {
    auto values = read(rank, rows, blocks, desc.b_scale_factor_id);
    assert(values.size() == rows * blocks);
    if (folded) {
      const auto prefix = values;
      values.insert(values.end(), prefix.begin(), prefix.end());
    }
    images.push_back(std::move(values));
  }
  return images;
}

inline std::vector<uint32_t> tcgen05_scaled_cta_compute(
    const tcgen05_mma_descriptor_t &desc, bool compact,
    const std::vector<uint8_t> &a, const std::vector<uint8_t> &b,
    const std::vector<uint8_t> &sa, const std::vector<std::vector<uint8_t>> &sb,
    const std::vector<uint32_t> &input, bool accumulate) {
  assert(sb.size() == 1 || sb.size() == 2);
  // Usual replicated scales retain the original compute path and cost.
  if (sb.size() == 1 || sb[0] == sb[1])
    return tcgen05_scaled_compute(desc, compact, a, b, sa, sb[0], input,
                                  accumulate);
  const unsigned local_m = desc.m / sb.size();
  const unsigned blocks = desc.k / tcgen05_scale_k_span(desc);
  std::vector<uint32_t> output;
  output.reserve(desc.m * desc.n);
  for (unsigned rank = 0; rank < sb.size(); ++rank) {
    auto part_desc = desc;
    part_desc.m = local_m;
    std::vector<uint8_t> part_a(local_m * desc.k);
    for (unsigned row = 0; row < local_m; ++row)
      for (unsigned k = 0; k < desc.k; ++k)
        part_a[desc.transpose_a ? k * local_m + row : row * desc.k + k] =
            a[desc.transpose_a ? k * desc.m + rank * local_m + row
                               : (rank * local_m + row) * desc.k + k];
    const auto first_scale = sa.begin() + rank * local_m * blocks;
    const std::vector<uint8_t> part_sa(first_scale,
                                       first_scale + local_m * blocks);
    std::vector<uint32_t> part_input;
    if (accumulate) {
      const auto first = input.begin() + rank * local_m * desc.n;
      part_input.assign(first, first + local_m * desc.n);
    }
    const auto part =
        tcgen05_scaled_compute(part_desc, compact, part_a, b, part_sa, sb[rank],
                               part_input, accumulate);
    output.insert(output.end(), part.begin(), part.end());
  }
  return output;
}
// Compact FP4 packs two raw nibbles per byte. Mixed K32 instead uses
// byte containers (FP4 in bits 5:2), as does ordinary small-float MMA.
inline std::vector<uint8_t>
tcgen05_unpack_scaled_a(const std::vector<uint32_t> &words, uint8_t format,
                        bool compact) {
  if (!compact)
    return tcgen05_unpack_dense_a<uint8_t>(words, format);
  std::vector<uint8_t> values(words.size() * 8);
  for (unsigned i = 0; i < values.size(); ++i)
    values[i] = (words[i / 8] >> ((i % 8) * 4)) & 15;
  return values;
}
inline std::vector<uint32_t> tcgen05_scaled_tmem_compute(
    const tcgen05_mma_descriptor_t &desc, bool compact,
    const std::vector<std::vector<uint8_t>> &physical,
    const std::vector<uint8_t> &b, const std::vector<uint8_t> &sa,
    const std::vector<std::vector<uint8_t>> &sb,
    const std::vector<uint32_t> &input, bool accumulate, bool folded) {
  const unsigned blocks = desc.k / tcgen05_scale_k_span(desc);
  assert(sb.size() == physical.size());
  return tcgen05_mma_from_tmem(
      desc, physical, b, input, accumulate, folded, 0,
      [&](const auto &d, const auto &a, const auto &part_b,
          const auto &part_input, bool add, unsigned first_column) {
        std::vector<std::vector<uint8_t>> part_sb;
        for (const auto &image : sb) {
          assert(image.size() == desc.n * blocks);
          part_sb.emplace_back(image.begin() + first_column * blocks,
                               image.begin() + (first_column + d.n) * blocks);
        }
        return tcgen05_scaled_cta_compute(d, compact, a, part_b, sa, part_sb,
                                          part_input, add);
      });
}
} // namespace flash_gpgpu_sim
