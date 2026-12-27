#ifndef FLASH_GPGPU_SIM_TCGEN05_DESCRIPTOR_H
#define FLASH_GPGPU_SIM_TCGEN05_DESCRIPTOR_H

#include <cstdint>

namespace flash_gpgpu_sim {

enum tcgen05_mma_type_field_t {
  TCGEN05_MMA_TYPE_FIELD_F16 = 0,
  TCGEN05_MMA_TYPE_FIELD_ONE = 1,
};

enum tcgen05_mxf4_format_t {
  TCGEN05_MXF4_FORMAT_E2M1 = 1,
};

// The three-bit atype/btype encoding used by kind::mxf8f6f4 is different
// from the strict kind::mxf4 encoding above.  Keep the two namespaces
// separate even for E2M1 so an instruction descriptor cannot silently be
// decoded with the wrong MMA kind.
enum tcgen05_mxf8f6f4_format_t {
  TCGEN05_MXF8F6F4_FORMAT_E4M3 = 0,
  TCGEN05_MXF8F6F4_FORMAT_E5M2 = 1,
  TCGEN05_MXF8F6F4_FORMAT_E2M3 = 3,
  TCGEN05_MXF8F6F4_FORMAT_E3M2 = 4,
  TCGEN05_MXF8F6F4_FORMAT_E2M1 = 5,
};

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
  bool sparse;
  bool saturate = false;
  uint8_t sparsity_selector;
  uint8_t d_type;
  uint8_t a_type;
  uint8_t b_type;
  bool negate_a;
  bool negate_b;
  bool transpose_a;
  bool transpose_b;
  uint8_t a_scale_factor_id;
  uint8_t b_scale_factor_id;
  uint8_t scale_format;
  unsigned scale_block_size = 32;
  uint32_t m;
  uint32_t n;
  uint32_t k;
};

// PTX Blackwell transpose restrictions are datatype/shape dependent; an
// assembler-accepted descriptor token does not make every combination legal.
inline bool
tcgen05_mma_shared_type_supported(const tcgen05_shared_descriptor_t &sd,
                                  unsigned bytes, bool transpose) {
  if (sd.swizzle_mode == 1 && (bytes != 4 || !transpose))
    return false;
  return bytes != 4 || !transpose || sd.swizzle_mode == 1;
}
inline bool
tcgen05_mma_transpose_shape_supported(const tcgen05_mma_descriptor_t &d,
                                      unsigned group, unsigned bytes) {
  return bytes != 1 || !d.transpose_b || d.n % (16 * group) == 0;
}

// Sparse scale-vector names count compressed A elements. Each factor covers
// twice as many elements along the expanded reduction axis, for both A and B.
inline unsigned tcgen05_scale_k_span(const tcgen05_mma_descriptor_t &d) {
  return d.scale_block_size * (d.sparse ? 2 : 1);
}

struct tcgen05_mxf8f6f4_shared_location_t {
  uint32_t byte_offset;
  uint8_t bit_offset;
};

// Apply the descriptor pattern phase to a logical shared address.
uint64_t tcgen05_shared_swizzle(uint64_t address, unsigned mode,
                                unsigned phase);
tcgen05_shared_descriptor_t tcgen05_decode_shared_descriptor(uint64_t desc);
// Blackwell relative-address MMA descriptors. The 32B atom is MN-major only.
bool tcgen05_mma_shared_descriptor_supported(uint64_t desc,
                                             bool mn_major = false);
tcgen05_shared_descriptor_t
tcgen05_decode_mma_shared_descriptor(uint64_t desc, bool mn_major = false);
uint32_t tcgen05_shared_k_major_packed_byte_address(
    const tcgen05_shared_descriptor_t &desc, uint32_t matrix_row,
    uint32_t packed_k, uint32_t default_packed_k_per_row);
uint32_t
tcgen05_shared_mn_major_byte_address(const tcgen05_shared_descriptor_t &desc,
                                     uint32_t matrix_mn, uint32_t matrix_k,
                                     uint32_t element_size,
                                     uint32_t default_mn_elements_per_row);
bool tcgen05_mxf4_dense_shape_supported(uint32_t m, uint32_t n, uint32_t k,
                                        unsigned cta_group);
bool tcgen05_mxf8f6f4_format_supported(uint8_t format);
// Blackwell compact K64 block16/block32 and padded K32 block32 descriptors.
bool tcgen05_blackwell_fp4_descriptor_supported(uint32_t idesc, unsigned group,
                                                unsigned block_size = 32);

bool tcgen05_blackwell_mixed_descriptor_supported(uint32_t idesc,
                                                  unsigned cta_group);
uint32_t tcgen05_mxf8f6f4_format_bits(uint8_t format);
tcgen05_mxf8f6f4_shared_location_t
tcgen05_mxf8f6f4_shared_location(uint32_t logical_k, uint8_t format);
bool tcgen05_mxf8f6f4_dense_shape_supported(uint32_t m, uint32_t n, uint32_t k,
                                            unsigned cta_group);
bool tcgen05_fp8_descriptor_supported(uint32_t idesc, unsigned group = 1);
tcgen05_mma_descriptor_t tcgen05_decode_fp8_mma_descriptor(uint32_t idesc,
                                                           unsigned group = 1);
// Datapath alignment for dense A/D: Layout F can start at lane 0 or 16;
// full and folded layouts start at lane 0. TMEM A and D must agree.
bool tcgen05_mma_tmem_alignment_supported(unsigned local_m, bool folded,
                                          uint32_t d, bool tmem_a, uint32_t a);
bool tcgen05_tf32_descriptor_supported(uint32_t idesc, unsigned group = 1);
tcgen05_mma_descriptor_t tcgen05_decode_tf32_mma_descriptor(uint32_t idesc,
                                                            unsigned group = 1);
bool tcgen05_f16_descriptor_supported(uint32_t idesc, unsigned cta_group,
                                      bool ws = false);
tcgen05_mma_descriptor_t tcgen05_decode_f16_mma_descriptor(uint32_t idesc,
                                                           unsigned cta_group,
                                                           bool ws = false);
tcgen05_mma_descriptor_t
tcgen05_decode_mxf4_mma_descriptor(uint32_t idesc, unsigned cta_group,
                                   bool sm107 = false,
                                   unsigned block_size = 32);
tcgen05_mma_descriptor_t
tcgen05_decode_mxf8f6f4_mma_descriptor(uint32_t idesc, unsigned cta_group);

} // namespace flash_gpgpu_sim

#endif // FLASH_GPGPU_SIM_TCGEN05_DESCRIPTOR_H
