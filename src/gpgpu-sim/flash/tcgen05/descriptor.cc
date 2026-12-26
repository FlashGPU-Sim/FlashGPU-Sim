#include "descriptor.h"

#include <cstdio>
#include <cstdlib>

namespace flash_gpgpu_sim {

namespace {

constexpr uint32_t kTcgen05DescriptorMask = 0x3fff;

// Shape/descriptor violations must stay fatal in release builds too:
// an assert-only check silently executes an illegal shape under NDEBUG.
[[noreturn]] void tcgen05_descriptor_fatal(const char *message) {
  fprintf(stderr, "GPGPU-Sim PTX: ERROR ** %s\n", message);
  abort();
}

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

  if (decoded.fixed_constant != 1)
    tcgen05_descriptor_fatal(
        "TCGen05 shared descriptor fixed bits must be 0b001");
  if (!(decoded.swizzle_mode == 0 || decoded.swizzle_mode == 1 ||
        decoded.swizzle_mode == 2 || decoded.swizzle_mode == 4 ||
        decoded.swizzle_mode == 6))
    tcgen05_descriptor_fatal(
        "TCGen05 shared descriptor swizzle mode is invalid");
  return decoded;
}

tcgen05_mma_descriptor_t tcgen05_decode_f16_mma_descriptor(uint32_t idesc,
                                                           unsigned cta_group) {
  tcgen05_mma_descriptor_t decoded;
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

  if (cta_group != 1)
    tcgen05_descriptor_fatal(
        "TCGen05 cta_group::2 is PTX-legal but not implemented");
  if (decoded.sparse)
    tcgen05_descriptor_fatal(
        "Sparse TCGen05 f16 MMA is PTX-legal but not implemented");
  if (((idesc >> 3) & 0x1) != 0)
    tcgen05_descriptor_fatal("TCGen05 f16 MMA saturate bit must be zero");
  if (((idesc >> 6) & 0x1) != 0)
    tcgen05_descriptor_fatal("TCGen05 f16 MMA reserved bit 6 must be zero");
  if (((idesc >> 23) & 0x1) != 0)
    tcgen05_descriptor_fatal("TCGen05 f16 MMA reserved bit 23 must be zero");
  if (((idesc >> 29) & 0x1) != 0)
    tcgen05_descriptor_fatal("TCGen05 f16 MMA reserved bit 29 must be zero");
  if (decoded.d_type != TCGEN05_MMA_TYPE_FIELD_ONE)
    tcgen05_descriptor_fatal("Only TCGen05 f16 MMA with f32 D is supported");
  if (!(decoded.a_type == TCGEN05_MMA_TYPE_FIELD_F16 ||
        decoded.a_type == TCGEN05_MMA_TYPE_FIELD_ONE))
    tcgen05_descriptor_fatal("Only TCGen05 f16/BF16 A input is supported");
  if (!(decoded.b_type == TCGEN05_MMA_TYPE_FIELD_F16 ||
        decoded.b_type == TCGEN05_MMA_TYPE_FIELD_ONE))
    tcgen05_descriptor_fatal("Only TCGen05 f16/BF16 B input is supported");
  if (const char *error = tcgen05_mma_shape_error(
          TCGEN05_MMA_KIND_F16, cta_group, decoded.sparse, decoded.m, decoded.n,
          decoded.k)) {
    fprintf(stderr,
            "GPGPU-Sim PTX: ERROR ** invalid tcgen05.mma shape "
            "M=%u N=%u K=%u kind::f16 cta_group::%u: %s\n",
            decoded.m, decoded.n, decoded.k, cta_group, error);
    abort();
  }
  return decoded;
}

const char *tcgen05_mma_kind_name(tcgen05_mma_kind_t kind) {
  switch (kind) {
  case TCGEN05_MMA_KIND_F16:
    return "kind::f16";
  case TCGEN05_MMA_KIND_TF32:
    return "kind::tf32";
  case TCGEN05_MMA_KIND_I8:
    return "kind::i8";
  case TCGEN05_MMA_KIND_F8F6F4:
    return "kind::f8f6f4";
  case TCGEN05_MMA_KIND_MXF8F6F4:
    return "kind::mxf8f6f4";
  case TCGEN05_MMA_KIND_MXF4:
    return "kind::mxf4";
  case TCGEN05_MMA_KIND_MXF4NVF4:
    return "kind::mxf4nvf4";
  default:
    return "kind::<unknown>";
  }
}

uint32_t tcgen05_mma_dense_k(tcgen05_mma_kind_t kind) {
  switch (kind) {
  case TCGEN05_MMA_KIND_F16:
    return 16;
  case TCGEN05_MMA_KIND_TF32:
    return 8;
  case TCGEN05_MMA_KIND_I8:
  case TCGEN05_MMA_KIND_F8F6F4:
  case TCGEN05_MMA_KIND_MXF8F6F4:
    return 32;
  case TCGEN05_MMA_KIND_MXF4:
  case TCGEN05_MMA_KIND_MXF4NVF4:
    return 64;
  default:
    return 0;
  }
}

const char *tcgen05_mma_shape_error(tcgen05_mma_kind_t kind, unsigned cta_group,
                                    bool sparse, uint32_t m, uint32_t n,
                                    uint32_t k) {
  const uint32_t dense_k = tcgen05_mma_dense_k(kind);
  if (dense_k == 0)
    return "unknown .kind";
  if (cta_group != 1 && cta_group != 2)
    return "cta_group must be ::1 or ::2";
  const bool block_scaled = kind == TCGEN05_MMA_KIND_MXF8F6F4 ||
                            kind == TCGEN05_MMA_KIND_MXF4 ||
                            kind == TCGEN05_MMA_KIND_MXF4NVF4;
  if (block_scaled && sparse)
    return "block-scaled kinds have no sparse form";
  if (k != (sparse ? 2 * dense_k : dense_k))
    return "K does not match the .kind (sparse doubles the dense K)";
  // Block-scaled kinds start at M=128 even for cta_group::1; the other
  // kinds allow M=64 there. cta_group::2 spans M=128 or M=256.
  if (cta_group == 1) {
    if (block_scaled ? (m != 128) : (m != 64 && m != 128))
      return "M is not supported for this .kind with cta_group::1";
  } else if (m != 128 && m != 256) {
    return "M must be 128 or 256 with cta_group::2";
  }
  if (kind == TCGEN05_MMA_KIND_I8) {
    // cta_group::1: N in {8,16,24,32} then steps of 16; ::2: steps of 32.
    if (cta_group == 1) {
      if (n < 8 || n > 256 || n % 8 != 0 || (n > 32 && n % 16 != 0))
        return "N must be 8/16/24/32 or a multiple of 16 up to 256 "
               "for kind::i8 cta_group::1";
    } else if (n < 32 || n > 256 || n % 32 != 0) {
      return "N must be a multiple of 32 up to 256 for kind::i8 "
             "cta_group::2";
    }
    return nullptr;
  }
  if (cta_group == 1) {
    if (n < 8 || n > 256 || n % 8 != 0)
      return "N must be a multiple of 8 in [8,256] with cta_group::1";
  } else if (n < 16 || n > 256 || n % 16 != 0) {
    return "N must be a multiple of 16 in [16,256] with cta_group::2";
  }
  return nullptr;
}

unsigned tcgen05_ldst_registers_per_thread(tcgen05_ldst_shape_t shape,
                                           unsigned num) {
  unsigned registers_per_num = 0;
  switch (shape) {
  case TCGEN05_LDST_SHAPE_16X64B:
  case TCGEN05_LDST_SHAPE_32X32B:
  case TCGEN05_LDST_SHAPE_16X32BX2:
    registers_per_num = 1;
    break;
  case TCGEN05_LDST_SHAPE_16X128B:
    registers_per_num = 2;
    break;
  case TCGEN05_LDST_SHAPE_16X256B:
    registers_per_num = 4;
    break;
  default:
    return 0;
  }
  if (num == 0 || num > 128 || (num & (num - 1)) != 0)
    return 0;
  const unsigned registers = registers_per_num * num;
  // PTX caps the vector at 128 b32 registers per thread, which is what
  // makes e.g. .16x256b.x64 and .16x128b.x128 illegal.
  return registers <= 128 ? registers : 0;
}

const char *tcgen05_ldst_shape_error(tcgen05_ldst_shape_t shape, unsigned num,
                                     unsigned vector_nelem) {
  const unsigned registers = tcgen05_ldst_registers_per_thread(shape, num);
  if (registers == 0)
    return "shape/.num combination is not PTX-legal (the register "
           "vector would exceed 128 b32 registers per thread)";
  if (vector_nelem != registers)
    return "register vector length does not match the shape/.num "
           "combination";
  return nullptr;
}

} // namespace flash_gpgpu_sim
