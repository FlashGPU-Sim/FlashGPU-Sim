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
                                    bool sparse, uint32_t m, uint32_t n,
                                    bool ws) {
  if (ws) {
    // .ws / .ws.sp (PTX ISA shape table): cta_group::1 only, kinds
    // f16/tf32/f8f6f4/i8 (no block-scaled .ws), M=32/64/128, dense
    // N=64/128/256, sparse N=64/128.
    if (kind == TCGEN05_MMA_KIND_MXF8F6F4 || kind == TCGEN05_MMA_KIND_MXF4 ||
        kind == TCGEN05_MMA_KIND_MXF4NVF4)
      return "tcgen05.mma.ws has no block-scaled form";
    if (cta_group != 1)
      return "tcgen05.mma.ws requires cta_group::1";
    if (m != 32 && m != 64 && m != 128)
      return "tcgen05.mma.ws requires M=32, M=64 or M=128";
    if (sparse) {
      if (n != 64 && n != 128)
        return "tcgen05.mma.ws.sp requires N=64 or N=128";
    } else if (n != 64 && n != 128 && n != 256) {
      return "tcgen05.mma.ws requires N=64, N=128 or N=256";
    }
    return "";
  }
  (void)kind; // f16/tf32/f8f6f4/i8 share the non-.ws shape sets.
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

tcgen05_zero_column_mask_t
tcgen05_decode_zero_column_mask(uint64_t desc, uint32_t m, uint32_t n) {
  if (((desc >> 36) & 0x7) != 0 || ((desc >> 62) & 0x3) != 0)
    fail("tcgen05.mma.ws zero-column-mask descriptor reserved bits "
         "36-38 and 62-63 must be zero");
  tcgen05_zero_column_mask_t result;
  result.mask.assign(n, 0);
  result.enable = ((desc >> 39) & 0x1) != 0;
  if (!result.enable)
    return result; // all-zero mask, zero shift, other fields ignored
  const uint32_t skip_span = static_cast<uint32_t>((desc >> 40) & 0xff);
  const uint32_t use_span = static_cast<uint32_t>((desc >> 48) & 0xff);
  result.column_shift = static_cast<uint32_t>((desc >> 56) & 0x3f);
  const uint32_t max_shift = m == 32 ? 16 : 32;
  if (result.column_shift > max_shift)
    fail("tcgen05.mma.ws zero-column-mask column shift exceeds the "
         "maximum for this M (16 for M=32, 32 otherwise)");
  const uint32_t submasks = m == 128 ? 1 : (m == 64 ? 2 : 4);
  if (m != 128 && m != 64 && m != 32)
    fail("tcgen05.mma.ws zero-column-mask requires M=32, M=64 or M=128");
  const uint32_t sub_n = n / submasks;
  for (uint32_t i = 0; i < submasks; ++i) {
    const uint32_t start_count =
        static_cast<uint32_t>((desc >> (8 * i)) & 0xff);
    uint32_t bit = static_cast<uint32_t>((desc >> (32 + i)) & 0x1);
    // First span is shortened by start_count already-consumed LSBs;
    // a start count covering the whole first span rolls into the
    // following spans.
    uint32_t remaining = (bit ? skip_span : use_span) + 1;
    uint32_t skip_ahead = start_count;
    while (skip_ahead >= remaining) {
      skip_ahead -= remaining;
      bit ^= 1;
      remaining = (bit ? skip_span : use_span) + 1;
    }
    remaining -= skip_ahead;
    for (uint32_t j = 0; j < sub_n; ++j) {
      result.mask[i * sub_n + j] = static_cast<uint8_t>(bit);
      if (--remaining == 0) {
        bit ^= 1;
        remaining = (bit ? skip_span : use_span) + 1;
      }
    }
  }
  return result;
}

namespace {
// idesc bits 30-31: maximum B-reuse shift for .ws, encoding
// 0/8/16/32 columns.  Nonzero outside .ws is illegal.
uint32_t decode_max_b_reuse_shift(uint32_t idesc, bool ws) {
  const uint32_t code = (idesc >> 30) & 0x3;
  if (!ws && code != 0)
    fail("tcgen05.mma maximum-shift field (idesc bits 30-31) is only "
         "valid for .ws");
  const uint32_t shifts[4] = {0, 8, 16, 32};
  return shifts[code];
}
} // namespace

tcgen05_mma_descriptor_t tcgen05_decode_mma_descriptor(uint32_t idesc,
                                                       tcgen05_mma_kind_t kind,
                                                       unsigned cta_group,
                                                       bool sparse, bool ws) {
  tcgen05_mma_descriptor_t decoded;
  decoded.kind = kind;
  decoded.cta_group = cta_group;
  decoded.ws = ws;
  decoded.max_b_reuse_shift = decode_max_b_reuse_shift(idesc, ws);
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
      tcgen05_mma_shape_error(kind, cta_group, sparse, decoded.m, decoded.n, ws);
  if (!shape_error.empty()) {
    std::fprintf(stderr, "GPGPU-Sim ERROR: %s (M=%u N=%u)\n",
                 shape_error.c_str(), decoded.m, decoded.n);
    std::abort();
  }
  return decoded;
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
                                     tcgen05_mma_kind_t kind, bool sparse,
                                     bool ws) {
  if (kind != TCGEN05_MMA_KIND_F8F6F4 && kind != TCGEN05_MMA_KIND_I8)
    fail("tcgen05 narrow descriptor decode requires kind::f8f6f4 or "
         "kind::i8");
  tcgen05_mma_descriptor_t decoded;
  decoded.kind = kind;
  decoded.cta_group = cta_group;
  decoded.ws = ws;
  decoded.max_b_reuse_shift = decode_max_b_reuse_shift(idesc, ws);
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
  decoded.k = decoded.sparse ? 64 : 32;

  if (decoded.sparse != sparse)
    fail("tcgen05.mma instruction descriptor sparsity bit does not match "
         "the .sp qualifier");
  if (decoded.sparsity_selector != 0)
    fail("tcgen05.mma f8f6f4/i8 sparsity selector must be zero");
  if (((idesc >> 6) & 0x1) != 0)
    fail("tcgen05.mma narrow instruction descriptor reserved bit 6 must "
         "be zero");
  if (((idesc >> 23) & 0x1) != 0)
    fail("tcgen05.mma narrow instruction descriptor reserved bit 23 must "
         "be zero");
  if (((idesc >> 29) & 0x1) != 0)
    fail("tcgen05.mma narrow instruction descriptor bit 29 (K-dimension "
         "selector) is sm_107-family only and must be zero on sm_100");
  const std::string shape_error = tcgen05_mma_shape_error(
      kind, cta_group, sparse, decoded.m, decoded.n, ws);
  if (!shape_error.empty()) {
    std::fprintf(stderr, "GPGPU-Sim ERROR: %s (M=%u N=%u)\n",
                 shape_error.c_str(), decoded.m, decoded.n);
    std::abort();
  }
  if (kind == TCGEN05_MMA_KIND_F8F6F4) {
    if (decoded.saturate)
      fail("tcgen05.mma kind::f8f6f4 saturate bit must be zero");
    if (decoded.d_type != 1)
      fail("tcgen05.mma kind::f8f6f4 D type must be f32 (1)");
    if (!tcgen05_narrow_format_supported(decoded.a_type) ||
        !tcgen05_narrow_format_supported(decoded.b_type))
      fail("tcgen05.mma kind::f8f6f4 A/B format field is unsupported");
    // PTX defines MN-major (transposed) narrow operands only for
    // 8-bit element formats; sub-byte operands are K-major only.
    if ((decoded.transpose_a &&
         tcgen05_narrow_format_bits(decoded.a_type) != 8) ||
        (decoded.transpose_b &&
         tcgen05_narrow_format_bits(decoded.b_type) != 8))
      fail("tcgen05.mma kind::f8f6f4 transpose requires an 8-bit format");
  } else {
    if (decoded.d_type != 2)
      fail("tcgen05.mma kind::i8 D type must be s32 (2)");
    if ((decoded.a_type != TCGEN05_I8_FORMAT_U8 &&
         decoded.a_type != TCGEN05_I8_FORMAT_S8) ||
        (decoded.b_type != TCGEN05_I8_FORMAT_U8 &&
         decoded.b_type != TCGEN05_I8_FORMAT_S8))
      fail("tcgen05.mma kind::i8 A/B format field is unsupported");
    if (decoded.negate_a || decoded.negate_b)
      fail("tcgen05.mma kind::i8 does not support operand negation");
  }
  return decoded;
}

tcgen05_mma_descriptor_t tcgen05_decode_block_scaled_mma_descriptor(
    uint32_t idesc, unsigned cta_group, tcgen05_mma_kind_t kind,
    uint32_t scale_vec) {
  assert(kind == TCGEN05_MMA_KIND_MXF8F6F4 || kind == TCGEN05_MMA_KIND_MXF4 ||
         kind == TCGEN05_MMA_KIND_MXF4NVF4);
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

  assert(cta_group == 1 && "Only TCGen05 cta_group::1 is supported");
  assert(!decoded.sparse &&
         "Sparse TCGen05 block-scaled MMA is not supported");
  assert((idesc & 0x3) == 0 &&
         "TCGen05 block-scaled MMA reserved bits 0-1 must be zero");
  assert(((idesc >> 3) & 0x1) == 0 &&
         "TCGen05 block-scaled MMA reserved bit 3 must be zero");
  assert(((idesc >> 6) & 0x1) == 0 &&
         "TCGen05 block-scaled MMA reserved bit 6 must be zero");
  assert(((idesc >> 24) & 0x7) == 0 &&
         "TCGen05 block-scaled MMA reserved bits 24-26 must be zero");
  assert(decoded.m == 128 &&
         "TCGen05 block-scaled dense cta_group::1 supports M=128");
  assert(decoded.n >= 8 && decoded.n <= 256 && decoded.n % 8 == 0 &&
         "TCGen05 block-scaled dense cta_group::1 supports N in steps of 8");
  assert(scale_vec == 1 || scale_vec == 2 || scale_vec == 4);

  if (kind == TCGEN05_MMA_KIND_MXF8F6F4) {
    decoded.k = 32;
    assert(((idesc >> 31) & 0x1) == 0 &&
           "TCGen05 mxf8f6f4 MMA reserved bit 31 must be zero");
    assert(decoded.scale_format == TCGEN05_SCALE_FORMAT_UE8M0 &&
           "TCGen05 mxf8f6f4 scale type must be UE8M0");
    assert(scale_vec == 1 &&
           "TCGen05 mxf8f6f4 requires .scale_vec::1X (.block32)");
    assert(tcgen05_narrow_format_supported(decoded.a_type) &&
           "Unsupported TCGen05 mxf8f6f4 A format field");
    assert(tcgen05_narrow_format_supported(decoded.b_type) &&
           "Unsupported TCGen05 mxf8f6f4 B format field");
    assert((!decoded.transpose_a ||
            tcgen05_narrow_format_bits(decoded.a_type) == 8) &&
           "TCGen05 mxf8f6f4 transpose A requires an 8-bit format");
    assert((!decoded.transpose_b ||
            tcgen05_narrow_format_bits(decoded.b_type) == 8) &&
           "TCGen05 mxf8f6f4 transpose B requires an 8-bit format");
  } else {
    // .kind::mxf4 / .kind::mxf4nvf4, dense K=64.  The K=96 encoding
    // (bit 31) is rejected rather than silently truncated to K=64.
    decoded.k = 64;
    assert(((idesc >> 31) & 0x1) == 0 &&
           "TCGen05 mxf4 K=96 form is not supported");
    assert(decoded.a_type == TCGEN05_MXF4_FORMAT_E2M1 &&
           "TCGen05 mxf4 A format field must be E2M1");
    assert((decoded.b_type & 0x3) == TCGEN05_MXF4_FORMAT_E2M1 &&
           "TCGen05 mxf4 B format field must be E2M1");
    assert(((idesc >> 12) & 0x1) == 0 &&
           "TCGen05 mxf4 reserved bit 12 must be zero");
    assert(!decoded.transpose_a && !decoded.transpose_b &&
           "TCGen05 mxf4 operands are K-major only");
    if (kind == TCGEN05_MMA_KIND_MXF4) {
      assert(decoded.scale_format == TCGEN05_SCALE_FORMAT_UE8M0 &&
             "TCGen05 mxf4 scale type must be UE8M0");
      assert(scale_vec == 2 &&
             "TCGen05 mxf4 requires .scale_vec::2X (.block32)");
    } else {
      // NVFP4: UE4M3 scales exist only in the .block16 form
      // (.scale_vec::4X); UE8M0 allows .block32 (2X) or .block16 (4X).
      assert(scale_vec == 2 || scale_vec == 4);
      assert(decoded.scale_format == TCGEN05_SCALE_FORMAT_UE8M0 ||
             scale_vec == 4);
    }
  }

  // Scale-factor IDs select byte sub-columns of TMEM words and must
  // keep the scale vector inside one 4-byte word.
  assert(decoded.a_scale_factor_id + scale_vec <= 4 &&
         "TCGen05 A scale-factor ID is out of range for scale_vec");
  assert(decoded.b_scale_factor_id + scale_vec <= 4 &&
         "TCGen05 B scale-factor ID is out of range for scale_vec");
  if (scale_vec == 2) {
    assert((decoded.a_scale_factor_id % 2) == 0 &&
           (decoded.b_scale_factor_id % 2) == 0 &&
           "TCGen05 .scale_vec::2X scale-factor IDs must be 0 or 2");
  }
  if (scale_vec == 4) {
    assert(decoded.a_scale_factor_id == 0 &&
           decoded.b_scale_factor_id == 0 &&
           "TCGen05 .scale_vec::4X scale-factor IDs must be zero");
  }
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

tcgen05_mma_descriptor_t tcgen05_decode_f16_mma_descriptor(uint32_t idesc,
                                                           unsigned cta_group) {
  const bool sparse = ((idesc >> 2) & 0x1) != 0;
  return tcgen05_decode_mma_descriptor(idesc, TCGEN05_MMA_KIND_F16, cta_group,
                                       sparse);
}

tcgen05_layout_t tcgen05_mma_layout(const tcgen05_mma_descriptor_t &desc) {
  if (desc.ws) {
    if (desc.m == 128)
      return TCGEN05_LAYOUT_D;
    return desc.m == 64 ? TCGEN05_LAYOUT_E : TCGEN05_LAYOUT_G;
  }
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
  case TCGEN05_LAYOUT_E: { // .ws M=64: N halves stacked on lane halves
    const uint32_t half = n_dim / 2;
    return tcgen05_tmem_cell_t{m_local + 64 * (n / half), n % half};
  }
  case TCGEN05_LAYOUT_G: { // .ws M=32: N quarters on lane quarters
    const uint32_t quarter = n_dim / 4;
    return tcgen05_tmem_cell_t{m_local + 32 * (n / quarter), n % quarter};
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
  const uint32_t chunk_in_word = chunk % 8;
  cell.lane = subpartition * 32 + lane_alignment + (r % 8) +
              (chunk_in_word >= 4 ? 8 : 0) + (r >= 16 ? 16 : 0);
  // Narrow sparse (K=64) has 16 chunks; chunks 8-15 live in the next
  // TMEM column (selector is 0 for those kinds, so no aliasing).
  cell.column = selector + chunk / 8;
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
    fail("tcgen05.mma.sp sparsity metadata index is not one of "
         "the PTX meaningful values");
  }
}

} // namespace flash_gpgpu_sim
