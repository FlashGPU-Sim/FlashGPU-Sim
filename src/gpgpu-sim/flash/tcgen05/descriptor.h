#ifndef FLASH_GPGPU_SIM_TCGEN05_DESCRIPTOR_H
#define FLASH_GPGPU_SIM_TCGEN05_DESCRIPTOR_H

#include <cstdint>

namespace flash_gpgpu_sim {

enum tcgen05_mma_type_field_t {
  TCGEN05_MMA_TYPE_FIELD_F16 = 0,
  TCGEN05_MMA_TYPE_FIELD_ONE = 1,
};

// MMA kinds with a functional implementation.  The numeric values are
// local to the simulator; they do not encode any PTX/SASS field.
enum tcgen05_mma_kind_t {
  TCGEN05_MMA_KIND_F16 = 0,
  TCGEN05_MMA_KIND_F8F6F4 = 1,
  TCGEN05_MMA_KIND_I8 = 2,
  TCGEN05_MMA_KIND_MXF8F6F4 = 3,
  TCGEN05_MMA_KIND_MXF4 = 4,
  TCGEN05_MMA_KIND_MXF4NVF4 = 5,
};

// atype/btype encodings for .kind::f8f6f4 and .kind::mxf8f6f4
// (PTX ISA, instruction descriptor tables for tcgen05.mma).
enum tcgen05_narrow_format_t {
  TCGEN05_NARROW_FORMAT_E4M3 = 0,
  TCGEN05_NARROW_FORMAT_E5M2 = 1,
  TCGEN05_NARROW_FORMAT_E2M3 = 3,
  TCGEN05_NARROW_FORMAT_E3M2 = 4,
  TCGEN05_NARROW_FORMAT_E2M1 = 5,
};

// atype/btype encoding for .kind::mxf4 / .kind::mxf4nvf4.  This is a
// different namespace from the f8f6f4 encoding above even though both
// name E2M1; keeping them separate prevents decoding a descriptor
// with the wrong kind.
enum tcgen05_mxf4_format_t {
  TCGEN05_MXF4_FORMAT_E2M1 = 1,
};

// atype/btype encodings for .kind::i8.
enum tcgen05_i8_format_t {
  TCGEN05_I8_FORMAT_U8 = 0,
  TCGEN05_I8_FORMAT_S8 = 1,
};

// Scale-factor type field (bit 23) for block-scaled kinds.
enum tcgen05_scale_format_t {
  TCGEN05_SCALE_FORMAT_UE4M3 = 0,
  TCGEN05_SCALE_FORMAT_UE8M0 = 1,
};

struct tcgen05_shared_descriptor_t {
  uint32_t start_address;
  uint32_t leading_dimension_byte_offset;
  uint32_t stride_dimension_byte_offset;
  uint8_t fixed_constant;
  uint8_t base_offset;
  bool leading_dimension_absolute;
  uint8_t swizzle_mode;
};

struct tcgen05_mma_descriptor_t {
  tcgen05_mma_kind_t kind = TCGEN05_MMA_KIND_F16;
  bool sparse = false;
  uint8_t sparsity_selector = 0;
  bool saturate = false;
  uint8_t d_type = 0;
  uint8_t a_type = 0;
  uint8_t b_type = 0;
  bool negate_a = false;
  bool negate_b = false;
  bool transpose_a = false;
  bool transpose_b = false;
  // Block-scaled kinds only.
  uint8_t a_scale_factor_id = 0;
  uint8_t b_scale_factor_id = 0;
  uint8_t scale_format = TCGEN05_SCALE_FORMAT_UE8M0;
  uint32_t m = 0;
  uint32_t n = 0;
  uint32_t k = 0;
};

tcgen05_shared_descriptor_t tcgen05_decode_shared_descriptor(uint64_t desc);
tcgen05_mma_descriptor_t tcgen05_decode_f16_mma_descriptor(uint32_t idesc,
                                                           unsigned cta_group);

// Decode a dense .kind::f8f6f4 or .kind::i8 instruction descriptor
// (PTX ISA Table 43 layout, shared with .kind::f16/.kind::tf32).
// cta_group::1 only, matching the rest of the tcgen05 model.
tcgen05_mma_descriptor_t
tcgen05_decode_narrow_mma_descriptor(uint32_t idesc, unsigned cta_group,
                                     tcgen05_mma_kind_t kind);

// Decode a dense block-scaled instruction descriptor
// (.kind::mxf8f6f4, .kind::mxf4 or .kind::mxf4nvf4; PTX ISA
// Tables 44/45).  scale_vec is the number of scale factors consumed
// per operand row (1, 2 or 4 for .scale_vec::1X/2X/4X; the .block16
// and .block32 aliases map onto the same values).  The caller is
// responsible for deriving scale_vec from the instruction qualifiers;
// this function validates it against the kind and scale type.
tcgen05_mma_descriptor_t tcgen05_decode_block_scaled_mma_descriptor(
    uint32_t idesc, unsigned cta_group, tcgen05_mma_kind_t kind,
    uint32_t scale_vec);

// Element width in bits for an f8f6f4/mxf8f6f4 format field.
uint32_t tcgen05_narrow_format_bits(uint8_t format);
bool tcgen05_narrow_format_supported(uint8_t format);

// Shared-memory byte address of one 16-byte chunk of a K-major narrow
// operand.  matrix_row is the M (A) or N (B) index, packed_k_byte is
// the byte offset along K of the chunk start (multiple of 16), and
// row_bytes is the packed K extent of one row in bytes, used only to
// derive default strides when the descriptor leaves them zero.
// Supported swizzle modes are none (0), 128B (2), 64B (4) and
// 32B (6); the 128B-with-32B-atomicity mode (1) is rejected.
uint32_t tcgen05_shared_k_major_chunk_address(
    const tcgen05_shared_descriptor_t &desc, uint32_t matrix_row,
    uint32_t packed_k_byte, uint32_t row_bytes);

} // namespace flash_gpgpu_sim

#endif // FLASH_GPGPU_SIM_TCGEN05_DESCRIPTOR_H
