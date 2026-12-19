#ifndef FLASH_GPGPU_SIM_TCGEN05_DESCRIPTOR_H
#define FLASH_GPGPU_SIM_TCGEN05_DESCRIPTOR_H

#include <cstdint>

namespace flash_gpgpu_sim {

enum tcgen05_mma_type_field_t {
  TCGEN05_MMA_TYPE_FIELD_F16 = 0,
  TCGEN05_MMA_TYPE_FIELD_ONE = 1,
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
  uint8_t sparsity_selector;
  uint8_t d_type;
  uint8_t a_type;
  uint8_t b_type;
  bool negate_a;
  bool negate_b;
  bool transpose_a;
  bool transpose_b;
  uint32_t m;
  uint32_t n;
  uint32_t k;
};

enum tcgen05_mma_kind_t {
  TCGEN05_MMA_KIND_F16,
  TCGEN05_MMA_KIND_TF32,
  TCGEN05_MMA_KIND_I8,
  TCGEN05_MMA_KIND_F8F6F4,
  TCGEN05_MMA_KIND_MXF8F6F4,
  TCGEN05_MMA_KIND_MXF4,
  TCGEN05_MMA_KIND_MXF4NVF4,
  TCGEN05_MMA_KIND_UNKNOWN
};

enum tcgen05_ldst_shape_t {
  TCGEN05_LDST_SHAPE_16X64B,
  TCGEN05_LDST_SHAPE_16X128B,
  TCGEN05_LDST_SHAPE_16X256B,
  TCGEN05_LDST_SHAPE_32X32B,
  TCGEN05_LDST_SHAPE_16X32BX2,
  TCGEN05_LDST_SHAPE_UNKNOWN
};

const char *tcgen05_mma_kind_name(tcgen05_mma_kind_t kind);
// Dense K for the kind (sparse doubles it); 0 for an unknown kind.
uint32_t tcgen05_mma_dense_k(tcgen05_mma_kind_t kind);
// nullptr when (kind, cta_group, sparse, M, N, K) is a PTX-legal dense or
// sparse tcgen05.mma shape (the .ws forms are not parsed); otherwise a
// static string naming the violated constraint. Legality is not the same
// as simulator support: only dense kind::f16 cta_group::1 executes.
const char *tcgen05_mma_shape_error(tcgen05_mma_kind_t kind, unsigned cta_group,
                                    bool sparse, uint32_t m, uint32_t n,
                                    uint32_t k);
// b32 registers per thread for a tcgen05.ld/st shape x .num combination,
// or 0 when the combination is not PTX-legal (vector would exceed the
// 128-register-per-thread limit).
unsigned tcgen05_ldst_registers_per_thread(tcgen05_ldst_shape_t shape,
                                           unsigned num);
// nullptr when shape/.num/vector length agree; otherwise a static string
// naming the violated constraint.
const char *tcgen05_ldst_shape_error(tcgen05_ldst_shape_t shape, unsigned num,
                                     unsigned vector_nelem);

tcgen05_shared_descriptor_t tcgen05_decode_shared_descriptor(uint64_t desc);
tcgen05_mma_descriptor_t tcgen05_decode_f16_mma_descriptor(uint32_t idesc,
                                                           unsigned cta_group);

} // namespace flash_gpgpu_sim

#endif // FLASH_GPGPU_SIM_TCGEN05_DESCRIPTOR_H
