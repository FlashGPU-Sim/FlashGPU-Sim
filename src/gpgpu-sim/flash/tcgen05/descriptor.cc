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
  // PTX Table 38 shape sets.  Non-block kinds: cta_group::1 M=64/128
  // with N in steps of 8, cta_group::2 M=128/256 with N in steps of
  // 16 (i8 has its own small-N set, below).  Block-scaled kinds:
  // cta_group::1 M=128 only, cta_group::2 M=128/256 dense but
  // M=256 only sparse, N steps 8 (::1) / 16 (::2).
  if (cta_group != 1 && cta_group != 2)
    return "tcgen05.mma cta_group must be ::1 or ::2";
  if (n < 8 || n > 256)
    return "tcgen05.mma N must be in [8, 256]";
  const bool block_scaled = kind == TCGEN05_MMA_KIND_MXF8F6F4 ||
                            kind == TCGEN05_MMA_KIND_MXF4 ||
                            kind == TCGEN05_MMA_KIND_MXF4NVF4;
  if (block_scaled) {
    if (cta_group == 1) {
      if (m != 128)
        return "tcgen05.mma block-scaled cta_group::1 requires M=128";
      if (n % 8 != 0)
        return "tcgen05.mma block-scaled cta_group::1 requires N in "
               "steps of 8";
    } else {
      if (sparse && m != 256)
        return "tcgen05.mma.sp block-scaled cta_group::2 requires "
               "M=256";
      if (!sparse && m != 128 && m != 256)
        return "tcgen05.mma block-scaled cta_group::2 requires "
               "M=128 or M=256";
      if (n % 16 != 0)
        return "tcgen05.mma block-scaled cta_group::2 requires N in "
               "steps of 16";
    }
    return "";
  }
  if (cta_group == 1) {
    if (m != 64 && m != 128)
      return "tcgen05.mma cta_group::1 (non-.ws) requires M=64 or "
             "M=128";
    if (kind == TCGEN05_MMA_KIND_I8) {
      // PTX i8 cta_group::1 N set: {8,16,24,32,48,...,256}.
      if (!(n == 8 || n == 16 || n == 24 || (n >= 32 && n % 16 == 0)))
        return "tcgen05.mma kind::i8 cta_group::1 requires N in "
               "{8,16,24,32,48,...,256}";
    } else if (n % 8 != 0) {
      return "tcgen05.mma cta_group::1 requires N in steps of 8";
    }
  } else {
    if (m != 128 && m != 256)
      return "tcgen05.mma cta_group::2 requires M=128 or M=256";
    if (kind == TCGEN05_MMA_KIND_I8) {
      if (n % 32 != 0)
        return "tcgen05.mma kind::i8 cta_group::2 requires N in "
               "steps of 32";
    } else if (n % 16 != 0) {
      return "tcgen05.mma cta_group::2 requires N in steps of 16";
    }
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
  // One TMEM column holds eight 4-bit indices per row (chunks 0-7).
  // f16/tf32 (8 chunks/row) select that column with the sparsity
  // selector.  Narrow/block-scaled kinds have 16 chunks/row, no
  // selector (assumed 0, all columns selected), so chunks 8-15 use
  // the next TMEM column with the same lane/bit pattern.
  const uint32_t chunk_in_column = chunk % 8;
  cell.lane = subpartition * 32 + lane_alignment + (r % 8) +
              (chunk_in_column >= 4 ? 8 : 0) + (r >= 16 ? 16 : 0);
  cell.column = selector + chunk / 8;
  cell.bit_offset = ((r / 8) % 2) * 16 + (chunk_in_column % 4) * 4;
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
  // 2:4 granularity (f16, f8f6f4, mxf8f6f4, i8) and, for
  // mxf4/mxf4nvf4, 4:8 granularity in 2-element pairs: the same
  // seven PTX meaningful indices 0100 1000 1100 1001 1101 0110 1110
  // encode the two stored positions (2:4) or the two stored pair
  // positions (mxf4) as (index & 3) and (index >> 2) & 3, in packed
  // order.  For mxf4 each pair position p expands to K positions
  // 2p and 2p+1 of the 8-wide chunk.
  switch (index) {
  case 0x4:
  case 0x8:
  case 0xc:
  case 0x9:
  case 0xd:
  case 0x6:
  case 0xe: {
    const uint32_t first = index & 0x3;
    const uint32_t second = (index >> 2) & 0x3;
    if (kind == TCGEN05_MMA_KIND_MXF4 ||
        kind == TCGEN05_MMA_KIND_MXF4NVF4) {
      positions[0] = 2 * first;
      positions[1] = 2 * first + 1;
      positions[2] = 2 * second;
      positions[3] = 2 * second + 1;
      return 4;
    }
    positions[0] = first;
    positions[1] = second;
    return 2;
  }
  default:
    fail("tcgen05.mma.sp sparsity metadata index is not one of the "
         "PTX meaningful values");
  }
}

bool tcgen05_narrow_format_supported(uint8_t format) {
  return format == TCGEN05_NARROW_FORMAT_E4M3 ||
         format == TCGEN05_NARROW_FORMAT_E5M2 ||
         format == TCGEN05_NARROW_FORMAT_E2M3 ||
         format == TCGEN05_NARROW_FORMAT_E3M2 ||
         format == TCGEN05_NARROW_FORMAT_E2M1;
}

uint32_t tcgen05_narrow_format_bits(uint8_t format) {
  switch (format) {
  case TCGEN05_NARROW_FORMAT_E4M3:
  case TCGEN05_NARROW_FORMAT_E5M2:
    return 8;
  case TCGEN05_NARROW_FORMAT_E2M3:
  case TCGEN05_NARROW_FORMAT_E3M2:
    return 6;
  case TCGEN05_NARROW_FORMAT_E2M1:
    return 4;
  default:
    assert(false && "Unsupported TCGen05 narrow format field");
    return 0;
  }
}

tcgen05_mma_descriptor_t
tcgen05_decode_narrow_mma_descriptor(uint32_t idesc, unsigned cta_group,
                                     tcgen05_mma_kind_t kind, bool sparse) {
  if (kind != TCGEN05_MMA_KIND_F8F6F4 && kind != TCGEN05_MMA_KIND_I8)
    fail("tcgen05_decode_narrow_mma_descriptor: kind must be f8f6f4 "
         "or i8");
  tcgen05_mma_descriptor_t decoded;
  decoded.kind = kind;
  decoded.cta_group = cta_group;
  decoded.sparsity_selector = static_cast<uint8_t>(idesc & 0x3);
  decoded.sparse = ((idesc >> 2) & 0x1) != 0;
  decoded.saturate = ((idesc >> 3) & 0x1) != 0;
  decoded.d_type = static_cast<uint8_t>((idesc >> 4) & 0x3);
  decoded.a_type = static_cast<uint8_t>((idesc >> 7) & 0x7);
  decoded.b_type = static_cast<uint8_t>((idesc >> 10) & 0x7);
  decoded.negate_a = ((idesc >> 13) & 0x1) != 0;
  decoded.negate_b = ((idesc >> 14) & 0x1) != 0;
  decoded.transpose_a = ((idesc >> 15) & 0x1) != 0;
  decoded.transpose_b = ((idesc >> 16) & 0x1) != 0;
  decoded.n = ((idesc >> 17) & 0x3f) << 3;
  decoded.m = ((idesc >> 24) & 0x1f) << 4;
  // Sparse A is packed Mx(K/2) with 2:4 granularity; logical K
  // doubles from 32 to 64.
  decoded.k = decoded.sparse ? 64 : 32;

  if (decoded.sparse != sparse)
    fail("tcgen05.mma instruction descriptor sparsity bit does not "
         "match the .sp qualifier");
  // The sparsity selector exists only for f16/tf32; for f8f6f4/i8 it
  // must be zero (all metadata columns are selected).
  if (decoded.sparsity_selector != 0)
    fail("tcgen05.mma kind::f8f6f4/i8 sparsity selector must be zero");
  if (((idesc >> 6) & 0x1) != 0)
    fail("tcgen05.mma instruction descriptor reserved bit 6 must be "
         "zero");
  if (((idesc >> 23) & 0x1) != 0)
    fail("tcgen05.mma instruction descriptor reserved bit 23 must be "
         "zero");
  if (((idesc >> 29) & 0x1) != 0)
    fail("tcgen05.mma instruction descriptor reserved bit 29 must be "
         "zero");
  if (((idesc >> 30) & 0x3) != 0)
    fail("tcgen05.mma maximum-shift field is only valid for .ws, "
         "which is not executed by this change");
  const std::string shape_error =
      tcgen05_mma_shape_error(kind, cta_group, sparse, decoded.m,
                              decoded.n);
  if (!shape_error.empty()) {
    std::fprintf(stderr, "GPGPU-Sim ERROR: %s (M=%u N=%u)\n",
                 shape_error.c_str(), decoded.m, decoded.n);
    std::abort();
  }
  if (kind == TCGEN05_MMA_KIND_F8F6F4) {
    if (decoded.saturate)
      fail("tcgen05.mma kind::f8f6f4 saturate bit must be zero");
    if (decoded.d_type > 1)
      fail("tcgen05.mma kind::f8f6f4 D type must be f16 (0) or "
           "f32 (1)");
    if (!tcgen05_narrow_format_supported(decoded.a_type) ||
        !tcgen05_narrow_format_supported(decoded.b_type))
      fail("tcgen05.mma kind::f8f6f4 A/B format field is not a PTX "
           "E4M3/E5M2/E3M2/E2M3/E2M1 encoding");
    // PTX defines MN-major (transposed) narrow operands only for
    // 8-bit element formats; sub-byte operands are K-major only.
    if ((decoded.transpose_a &&
         tcgen05_narrow_format_bits(decoded.a_type) != 8) ||
        (decoded.transpose_b &&
         tcgen05_narrow_format_bits(decoded.b_type) != 8))
      fail("tcgen05.mma kind::f8f6f4 transpose requires an 8-bit "
           "format");
  } else {
    if (decoded.d_type != 2)
      fail("tcgen05.mma kind::i8 D type must be s32 (2)");
    if ((decoded.a_type != TCGEN05_I8_FORMAT_U8 &&
         decoded.a_type != TCGEN05_I8_FORMAT_S8) ||
        (decoded.b_type != TCGEN05_I8_FORMAT_U8 &&
         decoded.b_type != TCGEN05_I8_FORMAT_S8))
      fail("tcgen05.mma kind::i8 A/B format field must be u8 (0) or "
           "s8 (1)");
    if (decoded.negate_a || decoded.negate_b)
      fail("tcgen05.mma kind::i8 does not support operand negation");
  }
  return decoded;
}

tcgen05_mma_descriptor_t tcgen05_decode_block_scaled_mma_descriptor(
    uint32_t idesc, unsigned cta_group, tcgen05_mma_kind_t kind,
    uint32_t scale_vec, bool sparse) {
  if (kind != TCGEN05_MMA_KIND_MXF8F6F4 &&
      kind != TCGEN05_MMA_KIND_MXF4 &&
      kind != TCGEN05_MMA_KIND_MXF4NVF4)
    fail("tcgen05_decode_block_scaled_mma_descriptor: kind must be "
         "mxf8f6f4, mxf4 or mxf4nvf4");
  tcgen05_mma_descriptor_t decoded;
  decoded.kind = kind;
  decoded.cta_group = cta_group;
  decoded.sparse = ((idesc >> 2) & 0x1) != 0;
  decoded.b_scale_factor_id = static_cast<uint8_t>((idesc >> 4) & 0x3);
  decoded.a_type = static_cast<uint8_t>((idesc >> 7) & 0x7);
  decoded.b_type = static_cast<uint8_t>((idesc >> 10) & 0x7);
  decoded.negate_a = ((idesc >> 13) & 0x1) != 0;
  decoded.negate_b = ((idesc >> 14) & 0x1) != 0;
  decoded.transpose_a = ((idesc >> 15) & 0x1) != 0;
  decoded.transpose_b = ((idesc >> 16) & 0x1) != 0;
  decoded.n = ((idesc >> 17) & 0x3f) << 3;
  decoded.scale_format = static_cast<uint8_t>((idesc >> 23) & 0x1);
  decoded.m = ((idesc >> 27) & 0x3) << 7;
  decoded.a_scale_factor_id = static_cast<uint8_t>((idesc >> 29) & 0x3);
  decoded.d_type = 1; // block-scaled kinds accumulate into f32 D

  if (decoded.sparse != sparse)
    fail("tcgen05.mma instruction descriptor sparsity bit does not "
         "match the .sp qualifier");
  // Block-scaled descriptors have no sparsity-selector field; bits
  // 0-1 are reserved and the selector is assumed zero (all metadata
  // columns selected).
  if ((idesc & 0x3) != 0)
    fail("tcgen05.mma block-scaled descriptor reserved bits 0-1 "
         "must be zero");
  if (((idesc >> 3) & 0x1) != 0)
    fail("tcgen05.mma block-scaled descriptor reserved bit 3 must "
         "be zero");
  if (((idesc >> 6) & 0x1) != 0)
    fail("tcgen05.mma block-scaled descriptor reserved bit 6 must "
         "be zero");
  if (((idesc >> 24) & 0x7) != 0)
    fail("tcgen05.mma block-scaled descriptor reserved bits 24-26 "
         "must be zero");
  if (scale_vec != 1 && scale_vec != 2 && scale_vec != 4)
    fail("tcgen05.mma block-scaled scale_vec must be 1, 2 or 4");
  const std::string shape_error =
      tcgen05_mma_shape_error(kind, cta_group, sparse, decoded.m,
                              decoded.n);
  if (!shape_error.empty()) {
    std::fprintf(stderr, "GPGPU-Sim ERROR: %s (M=%u N=%u)\n",
                 shape_error.c_str(), decoded.m, decoded.n);
    std::abort();
  }

  if (kind == TCGEN05_MMA_KIND_MXF8F6F4) {
    // 2:4 sparse: logical K doubles 32 -> 64; the scale-vector
    // count does not change, so one scale covers all 64 sparse K.
    decoded.k = decoded.sparse ? 64 : 32;
    if (((idesc >> 31) & 0x1) != 0)
      fail("tcgen05.mma kind::mxf8f6f4 descriptor reserved bit 31 "
           "must be zero");
    if (decoded.scale_format != TCGEN05_SCALE_FORMAT_UE8M0)
      fail("tcgen05.mma kind::mxf8f6f4 scale type must be UE8M0");
    if (scale_vec != 1)
      fail("tcgen05.mma kind::mxf8f6f4 requires .scale_vec::1X "
           "(.block32)");
    if (!tcgen05_narrow_format_supported(decoded.a_type) ||
        !tcgen05_narrow_format_supported(decoded.b_type))
      fail("tcgen05.mma kind::mxf8f6f4 A/B format field is not a "
           "PTX E4M3/E5M2/E3M2/E2M3/E2M1 encoding");
    if ((decoded.transpose_a &&
         tcgen05_narrow_format_bits(decoded.a_type) != 8) ||
        (decoded.transpose_b &&
         tcgen05_narrow_format_bits(decoded.b_type) != 8))
      fail("tcgen05.mma kind::mxf8f6f4 transpose requires an 8-bit "
           "format");
  } else {
    // .kind::mxf4 / .kind::mxf4nvf4: 4:8-in-pairs sparse, logical
    // K doubles 64 -> 128.  The K=96 encoding (bit 31, dense only,
    // restricted targets) is rejected rather than silently
    // truncated to K=64.
    decoded.k = decoded.sparse ? 128 : 64;
    if (((idesc >> 31) & 0x1) != 0)
      fail("tcgen05.mma kind::mxf4/mxf4nvf4 K=96 form (bit 31) is "
           "not executed by this change");
    if (decoded.a_type != TCGEN05_MXF4_FORMAT_E2M1 ||
        (decoded.b_type & 0x3) != TCGEN05_MXF4_FORMAT_E2M1)
      fail("tcgen05.mma kind::mxf4/mxf4nvf4 A/B format field must "
           "be E2M1");
    if (((idesc >> 12) & 0x1) != 0)
      fail("tcgen05.mma kind::mxf4/mxf4nvf4 descriptor reserved "
           "bit 12 must be zero");
    if (decoded.transpose_a || decoded.transpose_b)
      fail("tcgen05.mma kind::mxf4/mxf4nvf4 operands are K-major "
           "only (no transpose)");
    if (kind == TCGEN05_MMA_KIND_MXF4) {
      if (decoded.scale_format != TCGEN05_SCALE_FORMAT_UE8M0)
        fail("tcgen05.mma kind::mxf4 scale type must be UE8M0");
      if (scale_vec != 2)
        fail("tcgen05.mma kind::mxf4 requires .scale_vec::2X "
             "(.block32)");
    } else {
      // NVFP4: UE4M3 scales exist only in the .block16 form
      // (.scale_vec::4X); UE8M0 allows .block32 (2X) or .block16
      // (4X).
      if (scale_vec != 2 && scale_vec != 4)
        fail("tcgen05.mma kind::mxf4nvf4 requires .scale_vec::2X/"
             ".block32 or .scale_vec::4X/.block16");
      if (decoded.scale_format != TCGEN05_SCALE_FORMAT_UE8M0 &&
          scale_vec != 4)
        fail("tcgen05.mma kind::mxf4nvf4 UE4M3 scales require "
             ".scale_vec::4X (.block16)");
    }
  }

  // Scale-factor IDs select byte sub-columns of TMEM words and must
  // keep the scale vector inside one 4-byte word.
  if (decoded.a_scale_factor_id + scale_vec > 4 ||
      decoded.b_scale_factor_id + scale_vec > 4)
    fail("tcgen05.mma block-scaled scale-factor ID is out of range "
         "for scale_vec");
  if (scale_vec == 2 &&
      ((decoded.a_scale_factor_id % 2) != 0 ||
       (decoded.b_scale_factor_id % 2) != 0))
    fail("tcgen05.mma .scale_vec::2X scale-factor IDs must be 0 "
         "or 2");
  if (scale_vec == 4 &&
      (decoded.a_scale_factor_id != 0 ||
       decoded.b_scale_factor_id != 0))
    fail("tcgen05.mma .scale_vec::4X scale-factor IDs must be "
         "zero");
  return decoded;
}

uint32_t tcgen05_shared_k_major_chunk_address(
    const tcgen05_shared_descriptor_t &desc, uint32_t matrix_row,
    uint32_t packed_k_byte, uint32_t row_bytes) {
  assert(!desc.leading_dimension_absolute &&
         "TCGen05 MMA absolute leading-dimension mode is not implemented");
  assert((packed_k_byte % 16) == 0);
  assert(desc.swizzle_mode != 1 &&
         "TCGen05 128B-with-32B-atomicity swizzle is not implemented");

  const uint32_t chunk = packed_k_byte / 16;
  if (desc.swizzle_mode == 0) {
    // Core-matrix layout: 8 rows x 16B cores.  LBO strides between
    // cores along K, SBO between 8-row groups.  A zero LBO/SBO field
    // selects the contiguous default for a row_bytes-wide tile.
    const uint32_t lbo = desc.leading_dimension_byte_offset != 0
                             ? desc.leading_dimension_byte_offset
                             : 8 * 16;
    const uint32_t sbo = desc.stride_dimension_byte_offset != 0
                             ? desc.stride_dimension_byte_offset
                             : 8 * row_bytes;
    return desc.start_address + (matrix_row / 8) * sbo + chunk * lbo +
           (matrix_row % 8) * 16;
  }

  uint32_t swizzle_bytes = 0;
  switch (desc.swizzle_mode) {
  case 2:
    swizzle_bytes = 128;
    break;
  case 4:
    swizzle_bytes = 64;
    break;
  case 6:
    swizzle_bytes = 32;
    break;
  default:
    assert(false && "TCGen05 shared descriptor swizzle mode is invalid");
    return 0;
  }
  // Swizzle atom: 8 rows x swizzle_bytes, row-major inside the atom,
  // with the 16B chunk index XORed by row bits (128B: row[2:0],
  // 64B: row[2:1], 32B: row[2]).  SBO strides between 8-row atoms;
  // chunks beyond one atom along K advance by LBO (default: one atom).
  const uint32_t atom_bytes = 8 * swizzle_bytes;
  const uint32_t sbo = desc.stride_dimension_byte_offset != 0
                           ? desc.stride_dimension_byte_offset
                           : atom_bytes;
  const uint32_t lbo = desc.leading_dimension_byte_offset != 0
                           ? desc.leading_dimension_byte_offset
                           : atom_bytes;
  const uint32_t chunks_per_atom = swizzle_bytes / 16;
  const uint32_t atom_index = chunk / chunks_per_atom;
  const uint32_t chunk_in_atom = chunk % chunks_per_atom;
  uint32_t xor_bits = 0;
  if (swizzle_bytes == 128)
    xor_bits = matrix_row % 8;
  else if (swizzle_bytes == 64)
    xor_bits = (matrix_row % 8) >> 1;
  else
    xor_bits = (matrix_row % 8) >> 2;
  const uint32_t swizzled_chunk = chunk_in_atom ^ xor_bits;
  return desc.start_address + (matrix_row / 8) * sbo + atom_index * lbo +
         (matrix_row % 8) * swizzle_bytes + swizzled_chunk * 16;
}

} // namespace flash_gpgpu_sim
