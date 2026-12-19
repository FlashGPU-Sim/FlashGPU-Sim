#include "descriptor.h"

#include <cassert>

namespace flash_gpgpu_sim {

namespace {

constexpr uint32_t kTcgen05DescriptorMask = 0x3fff;

uint32_t decode_matrix_descriptor_field(uint64_t desc, unsigned shift) {
  return static_cast<uint32_t>(((desc >> shift) & kTcgen05DescriptorMask) << 4);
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

tcgen05_mma_descriptor_t tcgen05_decode_f16_mma_descriptor(uint32_t idesc,
                                                           unsigned cta_group) {
  tcgen05_mma_descriptor_t decoded;
  decoded.kind = TCGEN05_MMA_KIND_F16;
  decoded.sparsity_selector = idesc & 0x3;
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
  decoded.k = decoded.sparse ? 32 : 16;

  assert(cta_group == 1 && "Only TCGen05 cta_group::1 is supported");
  assert(!decoded.sparse && "Sparse TCGen05 f16 MMA is not supported");
  assert(((idesc >> 3) & 0x1) == 0 &&
         "TCGen05 f16 MMA saturate bit must be zero");
  assert(((idesc >> 6) & 0x1) == 0 &&
         "TCGen05 f16 MMA reserved bit 6 must be zero");
  assert(((idesc >> 23) & 0x1) == 0 &&
         "TCGen05 f16 MMA reserved bit 23 must be zero");
  assert(((idesc >> 29) & 0x1) == 0 &&
         "TCGen05 f16 MMA reserved bit 29 must be zero");
  assert(decoded.d_type == TCGEN05_MMA_TYPE_FIELD_ONE &&
         "Only TCGen05 f16 MMA with f32 D is supported");
  assert((decoded.a_type == TCGEN05_MMA_TYPE_FIELD_F16 ||
          decoded.a_type == TCGEN05_MMA_TYPE_FIELD_ONE) &&
         "Only TCGen05 f16/BF16 A input is supported");
  assert((decoded.b_type == TCGEN05_MMA_TYPE_FIELD_F16 ||
          decoded.b_type == TCGEN05_MMA_TYPE_FIELD_ONE) &&
         "Only TCGen05 f16/BF16 B input is supported");
  assert((decoded.m == 64 || decoded.m == 128) &&
         "TCGen05 f16 dense cta_group::1 supports M=64 or M=128");
  assert(decoded.n >= 8 && decoded.n <= 256 && decoded.n % 8 == 0 &&
         "TCGen05 f16 dense cta_group::1 supports N in steps of 8");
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
                                     tcgen05_mma_kind_t kind) {
  assert(kind == TCGEN05_MMA_KIND_F8F6F4 || kind == TCGEN05_MMA_KIND_I8);
  tcgen05_mma_descriptor_t decoded;
  decoded.kind = kind;
  decoded.sparsity_selector = idesc & 0x3;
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
  decoded.k = 32;

  assert(cta_group == 1 && "Only TCGen05 cta_group::1 is supported");
  assert(!decoded.sparse && "Sparse TCGen05 narrow MMA is not supported");
  assert(decoded.sparsity_selector == 0 &&
         "TCGen05 narrow MMA sparsity selector must be zero when dense");
  assert(((idesc >> 6) & 0x1) == 0 &&
         "TCGen05 narrow MMA reserved bit 6 must be zero");
  assert(((idesc >> 23) & 0x1) == 0 &&
         "TCGen05 narrow MMA reserved bit 23 must be zero");
  assert(((idesc >> 29) & 0x1) == 0 &&
         "TCGen05 narrow MMA reserved bit 29 must be zero");
  assert(((idesc >> 30) & 0x3) == 0 &&
         "TCGen05 narrow MMA max-shift bits require .ws, unsupported");
  assert((decoded.m == 64 || decoded.m == 128) &&
         "TCGen05 narrow dense cta_group::1 supports M=64 or M=128");
  assert(decoded.n >= 8 && decoded.n <= 256 && decoded.n % 8 == 0 &&
         "TCGen05 narrow dense cta_group::1 supports N in steps of 8");
  if (kind == TCGEN05_MMA_KIND_F8F6F4) {
    assert(!decoded.saturate &&
           "TCGen05 f8f6f4 MMA saturate bit must be zero");
    assert(decoded.d_type == 1 &&
           "Only TCGen05 f8f6f4 MMA with f32 D is supported");
    assert(tcgen05_narrow_format_supported(decoded.a_type) &&
           "Unsupported TCGen05 f8f6f4 A format field");
    assert(tcgen05_narrow_format_supported(decoded.b_type) &&
           "Unsupported TCGen05 f8f6f4 B format field");
    // PTX defines MN-major (transposed) narrow operands only for
    // 8-bit element formats; sub-byte operands are K-major only.
    assert((!decoded.transpose_a ||
            tcgen05_narrow_format_bits(decoded.a_type) == 8) &&
           "TCGen05 f8f6f4 transpose A requires an 8-bit format");
    assert((!decoded.transpose_b ||
            tcgen05_narrow_format_bits(decoded.b_type) == 8) &&
           "TCGen05 f8f6f4 transpose B requires an 8-bit format");
  } else {
    assert(decoded.d_type == 2 &&
           "Only TCGen05 i8 MMA with s32 D is supported");
    assert((decoded.a_type == TCGEN05_I8_FORMAT_U8 ||
            decoded.a_type == TCGEN05_I8_FORMAT_S8) &&
           "Unsupported TCGen05 i8 A format field");
    assert((decoded.b_type == TCGEN05_I8_FORMAT_U8 ||
            decoded.b_type == TCGEN05_I8_FORMAT_S8) &&
           "Unsupported TCGen05 i8 B format field");
    assert(!decoded.negate_a && !decoded.negate_b &&
           "TCGen05 i8 MMA does not support operand negation");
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

} // namespace flash_gpgpu_sim
