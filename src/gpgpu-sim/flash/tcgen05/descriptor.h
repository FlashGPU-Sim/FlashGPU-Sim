#ifndef FLASH_GPGPU_SIM_TCGEN05_DESCRIPTOR_H
#define FLASH_GPGPU_SIM_TCGEN05_DESCRIPTOR_H

#include <cstdint>
#include <string>

namespace flash_gpgpu_sim {

enum tcgen05_mma_type_field_t {
  TCGEN05_MMA_TYPE_FIELD_F16 = 0,
  TCGEN05_MMA_TYPE_FIELD_ONE = 1,
  TCGEN05_MMA_TYPE_FIELD_TF32 = 2,
};

// MMA kinds executed by this simulator. The remaining PTX kinds
// (f8f6f4 / i8 / mxf8f6f4 / mxf4 / mxf4nvf4) are covered by the
// standalone narrow/block-scaled change; ti16 is sm_107-family only.
// Both are rejected fail-closed by the instruction handler.
enum tcgen05_mma_kind_t {
  TCGEN05_MMA_KIND_F16 = 0,
  TCGEN05_MMA_KIND_TF32 = 1,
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
  uint8_t d_type = 1;
  uint8_t a_type = 0;
  uint8_t b_type = 0;
  bool negate_a = false;
  bool negate_b = false;
  bool transpose_a = false;
  bool transpose_b = false;
  uint32_t m = 0;
  uint32_t n = 0;
  uint32_t k = 0;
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
                                                       bool sparse);

// Backwards-compatible dense/sparse f16 entry point.
tcgen05_mma_descriptor_t tcgen05_decode_f16_mma_descriptor(uint32_t idesc,
                                                           unsigned cta_group);

// Returns "" when (kind, cta_group, sparse, m, n) is a PTX-legal
// non-.ws shape (PTX ISA Table 38), else a description of the violated
// constraint. Pure; used by the decoder and by unit tests.
std::string tcgen05_mma_shape_error(tcgen05_mma_kind_t kind, unsigned cta_group,
                                    bool sparse, uint32_t m, uint32_t n);

// ---- TMEM datapath layouts (PTX ISA "Data Path Layout Organization") ----
//
// Layout A: M=256 cta_group::2 (dense or sparse)
// Layout B: M=128 cta_group::2 dense
// Layout C: M=128 cta_group::2 sparse   (half datapath lanes)
// Layout D: M=128 cta_group::1 (dense or sparse)
// Layout F: M=64  cta_group::1 (dense or sparse, half datapath lanes)
// (.ws layouts E/G are not executed here.)
enum tcgen05_layout_t {
  TCGEN05_LAYOUT_A = 0,
  TCGEN05_LAYOUT_B,
  TCGEN05_LAYOUT_C,
  TCGEN05_LAYOUT_D,
  TCGEN05_LAYOUT_F,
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
// A elements of its chunk. f16 (2:4): writes two positions, returns 2.
// tf32 (1:2): writes one position, returns 1. Values outside the PTX
// meaningful set abort (PTX leaves them undefined; the simulator fails
// closed instead of inventing a mapping).
uint32_t tcgen05_sparse_index_positions(tcgen05_mma_kind_t kind, uint32_t index,
                                        uint32_t *positions);

} // namespace flash_gpgpu_sim

#endif // FLASH_GPGPU_SIM_TCGEN05_DESCRIPTOR_H
