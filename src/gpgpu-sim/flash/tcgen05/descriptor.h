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

// The .scale_vectorsize qualifier as written in PTX.  This is not
// the same as the number of scale factors consumed per operand row:
// .block32/.block16 name the K extent covered by one scale factor,
// so at K=96 they consume 3 (block32) or 6 (block16) scale factors
// per row, while .scale_vec::2X/.scale_vec::4X always consume 2 or
// 4 and each scale factor then covers K/2 or K/4 elements (PTX ISA
// Table 68).  The decoder resolves a qualifier plus the descriptor
// K field into tcgen05_mma_descriptor_t::scale_vec.
enum tcgen05_scale_qualifier_t {
  TCGEN05_SCALE_QUALIFIER_VEC_1X = 0,
  TCGEN05_SCALE_QUALIFIER_VEC_2X = 1,
  TCGEN05_SCALE_QUALIFIER_VEC_4X = 2,
  TCGEN05_SCALE_QUALIFIER_BLOCK16 = 3,
  TCGEN05_SCALE_QUALIFIER_BLOCK32 = 4,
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
  // Block-scaled kinds only.  scale_vec is the effective number of
  // scale factors per operand row after resolving the qualifier
  // against K: 1, 2, 3, 4 or 6 (3 and 6 only from .block32/.block16
  // at K=96).  It stays 0 for non-block-scaled kinds.
  uint8_t a_scale_factor_id = 0;
  uint8_t b_scale_factor_id = 0;
  uint8_t scale_format = TCGEN05_SCALE_FORMAT_UE8M0;
  uint32_t scale_vec = 0;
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
// instruction-descriptor tables for those kinds).  The qualifier is
// the .scale_vectorsize as written; the decoder validates it
// against the kind, scale type and the K field (dense K=64 or K=96
// for the mxf4 kinds, K=96 being the sm_103a/sm_107a form encoded
// by idesc bit 31 with bit 3 clear) and records the effective
// scale-factor count in the returned descriptor's scale_vec.
// compute_capability is major*10+minor of the simulated device
// (100 for B200/sm_100a, the default): the mxf4 K=96 form does not
// exist on sm_100a and is rejected there rather than silently
// executed; it executes only for 103 (sm_103a) or 107 (sm_107a).
tcgen05_mma_descriptor_t tcgen05_decode_block_scaled_mma_descriptor(
    uint32_t idesc, unsigned cta_group, tcgen05_mma_kind_t kind,
    tcgen05_scale_qualifier_t scale_qualifier,
    unsigned compute_capability = 100);

// Element width in bits for an f8f6f4/mxf8f6f4 format field.
uint32_t tcgen05_narrow_format_bits(uint8_t format);
bool tcgen05_narrow_format_supported(uint8_t format);

// Shared-memory byte address of one 16-byte chunk of a K-major narrow
// operand.  matrix_row is the M (A) or N (B) index, packed_k_byte is
// the byte offset along K of the chunk start (multiple of 16), and
// row_bytes is the packed K extent of one row in bytes, used only to
// derive default strides when the descriptor leaves them zero.
// Supported swizzle modes are none (0), 128B (2), 64B (4) and
// 32B (6); the 128B-with-32B-atomicity mode (1) is rejected: PTX
// reserves it for transposed 32-bit (tf32) operands, and transposed
// 8-bit operands must not use it.  The swizzle XOR is applied to
// the address within its repeat period (as in the wgmma model), so
// a start address that is not period-aligned swizzles the way the
// address-based hardware pattern does; the descriptor base-offset
// field is not consulted.  The leading-dimension absolute-address
// mode is rejected.
uint32_t tcgen05_shared_k_major_chunk_address(
    const tcgen05_shared_descriptor_t &desc, uint32_t matrix_row,
    uint32_t packed_k_byte, uint32_t row_bytes);

// Shared-memory byte address of one 16-byte chunk of an MN-major
// (transposed) narrow operand.  Only 8-bit element formats may be
// MN-major (f8f6f4/mxf8f6f4 E4M3/E5M2 and i8); sub-byte formats are
// K-major only and mxf4 kinds never transpose, both rejected at
// descriptor decode.  k_line is the K index, packed_mn_byte is the
// byte offset along M (A) or N (B) of the chunk start (multiple of
// 16), and mn_bytes is the M/N extent in bytes, used only to derive
// default strides when the descriptor leaves them zero.  Layout
// follows the PTX canonical MN-major layouts: a core matrix is
// 8 K lines of 16 bytes; with no swizzle LBO strides between
// 8-K-line groups and SBO between 16-element MN groups, while the
// 32B/64B/128B swizzle atoms span 32/64/128 MN elements by 8 K
// lines with LBO between MN atoms and SBO between 8-K-line groups.
uint32_t tcgen05_shared_mn_major_chunk_address(
    const tcgen05_shared_descriptor_t &desc, uint32_t k_line,
    uint32_t packed_mn_byte, uint32_t mn_bytes);

} // namespace flash_gpgpu_sim

#endif // FLASH_GPGPU_SIM_TCGEN05_DESCRIPTOR_H
