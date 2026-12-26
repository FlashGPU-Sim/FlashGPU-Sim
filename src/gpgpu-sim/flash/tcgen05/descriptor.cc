#include "descriptor.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>

namespace flash_gpgpu_sim {

namespace {

constexpr uint32_t kTcgen05DescriptorMask = 0x3fff;

uint32_t decode_matrix_descriptor_field(uint64_t desc, unsigned shift) {
  return static_cast<uint32_t>(((desc >> shift) & kTcgen05DescriptorMask) << 4);
}

[[noreturn]] void fail(const char *message) {
  std::fprintf(stderr, "GPGPU-Sim ERROR: %s\n", message);
  std::abort();
}

} // namespace

tcgen05_shared_descriptor_t tcgen05_decode_shared_descriptor(uint64_t desc) {
  tcgen05_shared_descriptor_t decoded;
  decoded.start_address = decode_matrix_descriptor_field(desc, 0);
  decoded.leading_dimension_byte_offset =
      decode_matrix_descriptor_field(desc, 16);
  decoded.stride_dimension_byte_offset =
      decode_matrix_descriptor_field(desc, 32);
  decoded.fixed_constant = static_cast<uint8_t>((desc >> 46) & 0x7);
  decoded.base_offset = static_cast<uint8_t>((desc >> 49) & 0x7);
  decoded.leading_dimension_absolute = ((desc >> 52) & 0x1) != 0;
  decoded.swizzle_mode = static_cast<uint8_t>((desc >> 61) & 0x7);

  assert(decoded.fixed_constant == 1 &&
         "TCGen05 shared descriptor fixed bits must be 0b001");
  assert((decoded.swizzle_mode == 0 || decoded.swizzle_mode == 1 ||
          decoded.swizzle_mode == 2 || decoded.swizzle_mode == 4 ||
          decoded.swizzle_mode == 6) &&
         "TCGen05 shared descriptor swizzle mode is invalid");
  return decoded;
}

std::string tcgen05_mma_shape_error(tcgen05_mma_kind_t kind, unsigned cta_group,
                                    bool sparse, uint32_t m, uint32_t n) {
  (void)kind; // f16 and tf32 share the Table 38 shape sets.
  (void)sparse;
  if (cta_group != 1 && cta_group != 2)
    return "tcgen05.mma cta_group must be ::1 or ::2";
  if (n < 8 || n > 256)
    return "tcgen05.mma N must be in [8, 256]";
  if (cta_group == 1) {
    if (m == 64) {
      if (n % 8 != 0)
        return "tcgen05.mma cta_group::1 M=64 requires N in steps of 8";
    } else if (m == 128) {
      if (n % 16 != 0)
        return "tcgen05.mma cta_group::1 M=128 requires N in steps of 16";
    } else {
      return "tcgen05.mma cta_group::1 (non-.ws) requires M=64 or M=128";
    }
  } else {
    if (m != 128 && m != 256)
      return "tcgen05.mma cta_group::2 requires M=128 or M=256";
    if (n % 32 != 0)
      return "tcgen05.mma cta_group::2 requires N in steps of 32";
  }
  return "";
}

tcgen05_mma_descriptor_t tcgen05_decode_mma_descriptor(uint32_t idesc,
                                                       tcgen05_mma_kind_t kind,
                                                       unsigned cta_group,
                                                       bool sparse) {
  tcgen05_mma_descriptor_t decoded;
  decoded.kind = kind;
  decoded.cta_group = cta_group;
  decoded.sparsity_selector = static_cast<uint8_t>(idesc & 0x3);
  decoded.sparse = ((idesc >> 2) & 0x1) != 0;
  decoded.d_type = static_cast<uint8_t>((idesc >> 4) & 0x3);
  decoded.a_type = static_cast<uint8_t>((idesc >> 7) & 0x7);
  decoded.b_type = static_cast<uint8_t>((idesc >> 10) & 0x7);
  decoded.negate_a = ((idesc >> 13) & 0x1) != 0;
  decoded.negate_b = ((idesc >> 14) & 0x1) != 0;
  decoded.transpose_a = ((idesc >> 15) & 0x1) != 0;
  decoded.transpose_b = ((idesc >> 16) & 0x1) != 0;
  decoded.n = ((idesc >> 17) & 0x3f) << 3;
  decoded.m = ((idesc >> 24) & 0x1f) << 4;
  const uint32_t dense_k = kind == TCGEN05_MMA_KIND_TF32 ? 8 : 16;
  decoded.k = decoded.sparse ? 2 * dense_k : dense_k;

  if (decoded.sparse != sparse)
    fail("tcgen05.mma instruction descriptor sparsity bit does not match "
         "the .sp qualifier");
  if (((idesc >> 3) & 0x1) != 0)
    fail("tcgen05.mma f16/tf32 saturate bit must be zero");
  if (((idesc >> 6) & 0x1) != 0)
    fail("tcgen05.mma instruction descriptor reserved bit 6 must be zero");
  if (((idesc >> 23) & 0x1) != 0)
    fail("tcgen05.mma instruction descriptor reserved bit 23 must be zero");
  if (((idesc >> 29) & 0x1) != 0)
    fail("tcgen05.mma instruction descriptor reserved bit 29 must be zero");
  if (((idesc >> 30) & 0x3) != 0)
    fail("tcgen05.mma maximum-shift field is only valid for .ws, which is "
         "not executed by this change");
  if (decoded.sparse && decoded.sparsity_selector > 1)
    fail("tcgen05.mma.sp f16/tf32 sparsity selector must be 0 or 1");

  if (kind == TCGEN05_MMA_KIND_F16) {
    if (decoded.d_type > 1)
      fail("tcgen05.mma kind::f16 D type must be f16 (0) or f32 (1)");
    if (decoded.a_type > 1 || decoded.b_type > 1)
      fail("tcgen05.mma kind::f16 A/B types must be f16 (0) or bf16 (1)");
  } else {
    if (decoded.d_type != 1)
      fail("tcgen05.mma kind::tf32 D type must be f32 (1)");
    if (decoded.a_type != TCGEN05_MMA_TYPE_FIELD_TF32 ||
        decoded.b_type != TCGEN05_MMA_TYPE_FIELD_TF32)
      fail("tcgen05.mma kind::tf32 A/B types must be tf32 (2)");
  }

  const std::string shape_error =
      tcgen05_mma_shape_error(kind, cta_group, sparse, decoded.m, decoded.n);
  if (!shape_error.empty()) {
    std::fprintf(stderr, "GPGPU-Sim ERROR: %s (M=%u N=%u)\n",
                 shape_error.c_str(), decoded.m, decoded.n);
    std::abort();
  }
  return decoded;
}

tcgen05_mma_descriptor_t tcgen05_decode_f16_mma_descriptor(uint32_t idesc,
                                                           unsigned cta_group) {
  const bool sparse = ((idesc >> 2) & 0x1) != 0;
  return tcgen05_decode_mma_descriptor(idesc, TCGEN05_MMA_KIND_F16, cta_group,
                                       sparse);
}

tcgen05_layout_t tcgen05_mma_layout(const tcgen05_mma_descriptor_t &desc) {
  if (desc.cta_group == 2) {
    if (desc.m == 256)
      return TCGEN05_LAYOUT_A;
    return desc.sparse ? TCGEN05_LAYOUT_C : TCGEN05_LAYOUT_B;
  }
  return desc.m == 128 ? TCGEN05_LAYOUT_D : TCGEN05_LAYOUT_F;
}

uint32_t tcgen05_rows_per_cta(const tcgen05_mma_descriptor_t &desc) {
  return desc.cta_group == 2 ? desc.m / 2 : desc.m;
}

bool tcgen05_layout_half_datapath(tcgen05_layout_t layout) {
  return layout == TCGEN05_LAYOUT_C || layout == TCGEN05_LAYOUT_F;
}

tcgen05_tmem_cell_t tcgen05_d_cell(tcgen05_layout_t layout, uint32_t n_dim,
                                   uint32_t lane_alignment, uint32_t m_local,
                                   uint32_t n) {
  switch (layout) {
  case TCGEN05_LAYOUT_A: // 128 rows/CTA, all lanes, N columns
  case TCGEN05_LAYOUT_D: // 128 rows, all lanes, N columns
    return tcgen05_tmem_cell_t{m_local, n};
  case TCGEN05_LAYOUT_B: { // 64 rows/CTA, N/2 columns, N halves stacked
    const uint32_t half = n_dim / 2;
    return tcgen05_tmem_cell_t{m_local + 64 * (n / half), n % half};
  }
  case TCGEN05_LAYOUT_C: // 64 rows/CTA, half lanes, N columns
  case TCGEN05_LAYOUT_F: // 64 rows, half lanes, N columns
    return tcgen05_tmem_cell_t{
        32 * (m_local / 16) + (m_local % 16) + lane_alignment, n};
  }
  fail("tcgen05_d_cell: unknown layout");
}

uint32_t tcgen05_a_tmem_lane(tcgen05_layout_t layout, uint32_t lane_alignment,
                             uint32_t m_local) {
  if (tcgen05_layout_half_datapath(layout))
    return 32 * (m_local / 16) + (m_local % 16) + lane_alignment;
  return m_local;
}

tcgen05_sparse_meta_cell_t
tcgen05_sparse_meta_cell(tcgen05_layout_t layout, uint32_t lane_alignment,
                         uint8_t selector, uint32_t m_local, uint32_t chunk) {
  // Rows are grouped by 32-lane subpartition: 32 rows for the full
  // layouts (A/D), 16 rows for the half-datapath layouts (C/F), where
  // lane_alignment selects the used half of each subpartition.
  const uint32_t rows_per_subpartition =
      tcgen05_layout_half_datapath(layout) ? 16 : 32;
  const uint32_t subpartition = m_local / rows_per_subpartition;
  const uint32_t r = m_local % rows_per_subpartition;
  tcgen05_sparse_meta_cell_t cell;
  cell.lane = subpartition * 32 + lane_alignment + (r % 8) +
              (chunk >= 4 ? 8 : 0) + (r >= 16 ? 16 : 0);
  cell.column = selector;
  cell.bit_offset = ((r / 8) % 2) * 16 + (chunk % 4) * 4;
  return cell;
}

uint32_t tcgen05_sparse_index_positions(tcgen05_mma_kind_t kind, uint32_t index,
                                        uint32_t *positions) {
  if (kind == TCGEN05_MMA_KIND_TF32) {
    // 1:2 granularity; the only meaningful indices are 0b0100 (the
    // stored element is K position 0 of the pair) and 0b1110
    // (position 1).
    if (index == 0x4) {
      positions[0] = 0;
      return 1;
    }
    if (index == 0xe) {
      positions[0] = 1;
      return 1;
    }
    fail("tcgen05.mma.sp kind::tf32 sparsity metadata index is not one of "
         "the PTX meaningful values (0b0100, 0b1110)");
  }
  // f16 2:4 granularity. The PTX meaningful indices are
  // 0100 1000 1100 1001 1101 0110 1110, encoding the two stored
  // elements' positions in the 4-wide chunk as (index & 3) and
  // (index >> 2) & 3, in packed order.
  switch (index) {
  case 0x4:
  case 0x8:
  case 0xc:
  case 0x9:
  case 0xd:
  case 0x6:
  case 0xe:
    positions[0] = index & 0x3;
    positions[1] = (index >> 2) & 0x3;
    return 2;
  default:
    fail("tcgen05.mma.sp kind::f16 sparsity metadata index is not one of "
         "the PTX meaningful values");
  }
}

} // namespace flash_gpgpu_sim
