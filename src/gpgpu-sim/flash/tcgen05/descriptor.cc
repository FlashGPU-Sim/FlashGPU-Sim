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

uint32_t tcgen05_shared_matrix_address(const tcgen05_shared_descriptor_t &desc,
                                       uint32_t mn, uint32_t k, bool mn_major,
                                       uint32_t element_bytes) {
  if (desc.leading_dimension_absolute) {
    std::fprintf(stderr,
                 "TCGen05 absolute leading-dimension mode (sm_103a K=48B) "
                 "is not implemented\n");
    std::abort();
  }
  assert(element_bytes == 1 || element_bytes == 2 || element_bytes == 4 ||
         element_bytes == 8 || element_bytes == 16);
  // Elements per 128-bit chunk; canonical layouts normalize to 128 bits.
  const uint32_t t = 16 / element_bytes;
  const uint32_t lbo = desc.leading_dimension_byte_offset;
  const uint32_t sbo = desc.stride_dimension_byte_offset;

  uint32_t offset = 0;
  uint32_t swizzle_bits = 0;
  switch (desc.swizzle_mode) {
  case 0: // No swizzling (interleaved core matrices).
    if (mn_major) {
      // ((T,1,m),(8,k)):((1,T,SBO),(1T,LBO)) in elements.
      offset = (mn % t) * element_bytes + (mn / t) * sbo + (k % 8) * 16 +
               (k / 8) * lbo;
    } else {
      // ((8,m),(T,2k)):((1T,SBO),(1,LBO)) in elements.
      offset = (mn % 8) * 16 + (mn / 8) * sbo + (k % t) * element_bytes +
               (k / t) * lbo;
    }
    break;
  case 1: { // 128B swizzling with 32B atomicity, MN-major only.
    assert(mn_major && "TCGen05 128B/32B-atomicity swizzle requires MN-major");
    assert(element_bytes == 4 &&
           "TCGen05 128B/32B-atomicity swizzle requires 32-bit elements");
    const uint32_t mn_bytes = mn * element_bytes;
    offset = (mn_bytes % 128) + (mn_bytes / 128) * lbo + (k % 4) * 128 +
             (k / 4) * sbo;
    const uint32_t address = desc.start_address + offset;
    // Swizzle<2,5,2>: bits [5:7) ^= phase bits [7:9), where the phase is
    // shifted by desc.base_offset so it is zero at the pattern start
    // (PTX ISA Table 50).
    const uint32_t phase = ((address >> 7) - desc.base_offset) & 0x3;
    return address ^ (phase << 5);
  }
  case 2:   // 128B swizzling.
  case 4:   // 64B swizzling.
  case 6: { // 32B swizzling.
    // Swizzle atom width in 16B chunks; LBO is unused for K-major.
    const uint32_t s = desc.swizzle_mode == 2   ? 8
                       : desc.swizzle_mode == 4 ? 4
                                                : 2;
    swizzle_bits = desc.swizzle_mode == 2 ? 3 : desc.swizzle_mode == 4 ? 2 : 1;
    if (mn_major) {
      // ((T,s,m),(8,k)):((1,T,LBO),(sT,SBO)) in elements.
      offset = (mn % t) * element_bytes + ((mn / t) % s) * 16 +
               (mn / (t * s)) * lbo + (k % 8) * (s * 16) + (k / 8) * sbo;
    } else {
      assert(k / t < s &&
             "TCGen05 K-major swizzled layout spans one swizzle atom in K");
      // ((8,m),(T,2)):((sT,SBO),(1,T)) in elements, k/t < s.
      offset = (mn % 8) * (s * 16) + (mn / 8) * sbo + (k % t) * element_bytes +
               (k / t) * 16;
    }
    break;
  }
  default:
    assert(false && "TCGen05 shared descriptor swizzle mode is invalid");
    return desc.start_address;
  }

  const uint32_t address = desc.start_address + offset;
  if (swizzle_bits == 0)
    return address;
  // Swizzle<B,4,3>: bits [4:4+B) ^= phase, where phase bits [7:7+B) are
  // shifted by desc.base_offset so the phase is zero at the pattern start
  // address (PTX ISA Table 50). This matches the PTX TMA swizzle model,
  // which swizzles relative to the tile base.
  const uint32_t phase =
      ((address >> 7) - desc.base_offset) & ((1u << swizzle_bits) - 1);
  return address ^ (phase << 4);
}

} // namespace flash_gpgpu_sim
