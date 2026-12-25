#ifndef FLASH_GPGPU_SIM_TCGEN05_DESCRIPTOR_H
#define FLASH_GPGPU_SIM_TCGEN05_DESCRIPTOR_H

#include <cstdint>
#include <string>
#include <vector>

namespace flash_gpgpu_sim {

enum tcgen05_mma_type_field_t {
  TCGEN05_MMA_TYPE_FIELD_F16 = 0,
  TCGEN05_MMA_TYPE_FIELD_ONE = 1,
  TCGEN05_MMA_TYPE_FIELD_TF32 = 2,
};

// MMA kinds with a functional implementation.  The numeric values are
// local to the simulator; they do not encode any PTX/SASS field.
// (.kind::ti16 is sm_107-family only and is rejected fail-closed.)
enum tcgen05_mma_kind_t {
  TCGEN05_MMA_KIND_F16 = 0,
  TCGEN05_MMA_KIND_TF32 = 1,
  TCGEN05_MMA_KIND_F8F6F4 = 2,
  TCGEN05_MMA_KIND_I8 = 3,
  TCGEN05_MMA_KIND_MXF8F6F4 = 4,
  TCGEN05_MMA_KIND_MXF4 = 5,
  TCGEN05_MMA_KIND_MXF4NVF4 = 6,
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
  unsigned cta_group = 1;
  bool sparse = false;
  uint8_t sparsity_selector = 0;
  bool saturate = false;
  uint8_t d_type = 1;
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
  // .ws (weight-stationary) form and its idesc bits 30-31 maximum
  // B-reuse shift (0/8/16/32 columns; zero outside .ws).
  bool ws = false;
  uint32_t max_b_reuse_shift = 0;
};

tcgen05_shared_descriptor_t tcgen05_decode_shared_descriptor(uint64_t desc);

// Decode the instruction descriptor shared by .kind::f16 and
// .kind::tf32 (PTX ISA Table 41 layout), dense or sparse (.sp),
// cta_group::1 or cta_group::2. Illegal shapes / reserved bits /
// unsupported type fields abort with a named message (fail-closed in
// release builds too, unlike a bare assert).
tcgen05_mma_descriptor_t tcgen05_decode_mma_descriptor(uint32_t idesc,
                                                       tcgen05_mma_kind_t kind,
                                                       unsigned cta_group,
                                                       bool sparse,
                                                       bool ws = false);

// Backwards-compatible dense/sparse f16 entry point.
tcgen05_mma_descriptor_t tcgen05_decode_f16_mma_descriptor(uint32_t idesc,
                                                           unsigned cta_group);

// Decode a .kind::f8f6f4 or .kind::i8 instruction descriptor
// (PTX ISA Table 43 layout, shared with .kind::f16/.kind::tf32),
// dense or sparse (.sp, K=64, selector must be 0), cta_group::1 or
// ::2, and the .ws form (cta_group::1, M=32/64/128, N=64/128/256
// dense or N=64/128 sparse).
tcgen05_mma_descriptor_t
tcgen05_decode_narrow_mma_descriptor(uint32_t idesc, unsigned cta_group,
                                     tcgen05_mma_kind_t kind,
                                     bool sparse = false, bool ws = false);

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
// Returns "" when (kind, cta_group, sparse, m, n) is a PTX-legal
// non-.ws shape (PTX ISA Table 38), else a description of the violated
// constraint. Pure; used by the decoder and by unit tests.
std::string tcgen05_mma_shape_error(tcgen05_mma_kind_t kind, unsigned cta_group,
                                    bool sparse, uint32_t m, uint32_t n,
                                    bool ws = false);

// ---- Zero-column-mask descriptor (.ws / .ws.sp only) ----
// Bits 0-31: start counts sc0..sc3 (8 bits each); bits 32-35: first
// spans fs0..fs3; bits 36-38 reserved; bit 39 enable; bits 40-47
// skip span; bits 48-55 use span; bits 56-61 column shift; bits
// 62-63 reserved.  When enable is 0 the generated mask is all-zero
// and the column shift is 0 regardless of the other fields (reserved
// bits are still validated).  mask has n entries; 1 means the B
// column is zeroed.  Submasks: M=128 one n-bit mask, M=64 two n/2
// masks, M=32 four n/4 masks.  A skip run is skip_span+1 one bits, a
// use run is use_span+1 zero bits; fs_i is the first span's value and
// sc_i the number of its LSBs already consumed.
struct tcgen05_zero_column_mask_t {
  bool enable = false;
  uint32_t column_shift = 0;
  std::vector<uint8_t> mask;
};
tcgen05_zero_column_mask_t
tcgen05_decode_zero_column_mask(uint64_t desc, uint32_t m, uint32_t n);

// ---- TMEM datapath layouts (PTX ISA "Data Path Layout Organization") ----
//
// Layout A: M=256 cta_group::2 (dense or sparse)
// Layout B: M=128 cta_group::2 dense
// Layout C: M=128 cta_group::2 sparse   (half datapath lanes)
// Layout D: M=128 cta_group::1 (dense or sparse)
// Layout E: M=64  .ws (N halves stacked across lane halves)
// Layout F: M=64  cta_group::1 (dense or sparse, half datapath lanes)
// Layout G: M=32  .ws (N quarters stacked across lane quarters)
enum tcgen05_layout_t {
  TCGEN05_LAYOUT_A = 0,
  TCGEN05_LAYOUT_B,
  TCGEN05_LAYOUT_C,
  TCGEN05_LAYOUT_D,
  TCGEN05_LAYOUT_E,
  TCGEN05_LAYOUT_F,
  TCGEN05_LAYOUT_G,
};

tcgen05_layout_t tcgen05_mma_layout(const tcgen05_mma_descriptor_t &desc);
// Rows of D (and of A / sparsity metadata) held by one CTA.
uint32_t tcgen05_rows_per_cta(const tcgen05_mma_descriptor_t &desc);
// True for the half-datapath layouts C and F, whose TMEM lane alignment
// (0 or 16) must agree across A, D and the sparsity metadata.
bool tcgen05_layout_half_datapath(tcgen05_layout_t layout);

struct tcgen05_tmem_cell_t {
  uint32_t lane;
  uint32_t column;
};

// TMEM cell holding D[m_local][n] in one CTA, relative to the d-tmem
// address (lane_alignment is the lane field of that address: 0, or 0/16
// for layouts C/F). m_local is the row within this CTA's half.
tcgen05_tmem_cell_t tcgen05_d_cell(tcgen05_layout_t layout, uint32_t n_dim,
                                   uint32_t lane_alignment, uint32_t m_local,
                                   uint32_t n);

// TMEM lane holding row m_local of A-in-TMEM / sparsity metadata,
// relative to that operand's tmem address lane field.
uint32_t tcgen05_a_tmem_lane(tcgen05_layout_t layout, uint32_t lane_alignment,
                             uint32_t m_local);

// Location of one 4-bit sparsity-metadata index: the TMEM cell
// (relative to the sp-meta address, column already includes the
// sparsity selector) and the bit offset of the index within that word.
// chunk is in [0,8): f16 2:4 chunks of 4 K elements, tf32 1:2 chunks
// of 2 K elements. Derived from the PTX sparsity-metadata layout
// figures for M=64 and M=128/256 (both kinds share the cell mapping;
// only the label granularity differs).
struct tcgen05_sparse_meta_cell_t {
  uint32_t lane;
  uint32_t column;
  uint32_t bit_offset;
};
tcgen05_sparse_meta_cell_t
tcgen05_sparse_meta_cell(tcgen05_layout_t layout, uint32_t lane_alignment,
                         uint8_t selector, uint32_t m_local, uint32_t chunk);

// Decode one sparsity-metadata index into the K positions of the packed
// A elements of its chunk. f16/f8f6f4/i8 (2:4): writes two positions,
// returns 2.
// tf32 (1:2): writes one position, returns 1. Values outside the PTX
// meaningful set abort (PTX leaves them undefined; the simulator fails
// closed instead of inventing a mapping).
uint32_t tcgen05_sparse_index_positions(tcgen05_mma_kind_t kind, uint32_t index,
                                        uint32_t *positions);

} // namespace flash_gpgpu_sim

#endif // FLASH_GPGPU_SIM_TCGEN05_DESCRIPTOR_H
