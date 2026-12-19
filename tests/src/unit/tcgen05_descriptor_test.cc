#include <gtest/gtest.h>

#include "gpgpu-sim/flash/tcgen05/descriptor.h"

#include <cstdint>
#include <set>

using namespace flash_gpgpu_sim;

namespace {

tcgen05_shared_descriptor_t make_desc(uint32_t start, uint32_t lbo,
                                      uint32_t sbo, uint8_t swizzle) {
  tcgen05_shared_descriptor_t desc{};
  desc.start_address = start;
  desc.leading_dimension_byte_offset = lbo;
  desc.stride_dimension_byte_offset = sbo;
  desc.fixed_constant = 1;
  desc.base_offset = 0;
  desc.leading_dimension_absolute = false;
  desc.swizzle_mode = swizzle;
  return desc;
}

void expect_bijection(const tcgen05_shared_descriptor_t &desc, uint32_t mn_dim,
                      uint32_t k_dim, bool mn_major, uint32_t element_bytes) {
  std::set<uint32_t> addresses;
  for (uint32_t mn = 0; mn < mn_dim; ++mn) {
    for (uint32_t k = 0; k < k_dim; ++k) {
      const uint32_t address =
          tcgen05_shared_matrix_address(desc, mn, k, mn_major, element_bytes);
      EXPECT_EQ(address % element_bytes, 0u);
      addresses.insert(address);
    }
  }
  EXPECT_EQ(addresses.size(), mn_dim * k_dim);
  EXPECT_EQ(*addresses.rbegin() - *addresses.begin(),
            (mn_dim * k_dim - 1) * element_bytes);
}

}  // namespace

// K-major 32B swizzle, f16 A tile 128x16 staged as 32B rows whose two
// 16B chunks are XOR-swizzled by row bits [2] (descriptor LBO=16, SBO=256).
TEST(Tcgen05DescriptorTest, KMajorSwizzle32MatchesStaging) {
  const auto desc = make_desc(0, 16, 256, 6);
  for (uint32_t m = 0; m < 128; ++m) {
    for (uint32_t k = 0; k < 16; ++k) {
      const uint32_t chunk = (k / 8) ^ ((m >> 2) & 1);
      const uint32_t expected = (m * 16 + chunk * 8 + (k % 8)) * 2;
      EXPECT_EQ(tcgen05_shared_matrix_address(desc, m, k, false, 2), expected)
          << "m=" << m << " k=" << k;
    }
  }
}

// MN-major 128B swizzle, f16 B tile 64x16 staged as 128B rows (one per k)
// whose eight 16B chunks are XOR-swizzled by k (descriptor LBO=0,
// SBO=1024).
TEST(Tcgen05DescriptorTest, MnMajorSwizzle128MatchesStaging) {
  const auto desc = make_desc(0, 0, 1024, 2);
  for (uint32_t n = 0; n < 64; ++n) {
    for (uint32_t k = 0; k < 16; ++k) {
      const uint32_t chunk = (n / 8) ^ (k & 7);
      const uint32_t expected = (k * 64 + chunk * 8 + (n % 8)) * 2;
      EXPECT_EQ(tcgen05_shared_matrix_address(desc, n, k, true, 2), expected)
          << "n=" << n << " k=" << k;
    }
  }
}

// K-major 128B swizzle with a full 128B row: chunk index XORs with the
// row within the 8-row atom.
TEST(Tcgen05DescriptorTest, KMajorSwizzle128MatchesStaging) {
  const auto desc = make_desc(0, 16, 1024, 2);
  for (uint32_t m = 0; m < 64; ++m) {
    for (uint32_t k = 0; k < 64; ++k) {
      const uint32_t chunk = (k / 8) ^ (m & 7);
      const uint32_t expected = m * 128 + chunk * 16 + (k % 8) * 2;
      EXPECT_EQ(tcgen05_shared_matrix_address(desc, m, k, false, 2), expected)
          << "m=" << m << " k=" << k;
    }
  }
}

// PTX ISA canonical-layout example: MN-major 32B swizzle, bf16,
// ((8,2,2),(8,2)):((1,8,128),(16,256)) elements, LBO=256B, SBO=512B.
TEST(Tcgen05DescriptorTest, MnMajorSwizzle32CanonicalExample) {
  const auto desc = make_desc(0, 256, 512, 6);
  for (uint32_t mn = 0; mn < 32; ++mn) {
    for (uint32_t k = 0; k < 16; ++k) {
      const uint32_t elem_offset = (mn % 8) + ((mn / 8) % 2) * 8 +
                                   (mn / 16) * 128 + (k % 8) * 16 +
                                   (k / 8) * 256;
      const uint32_t byte_offset = elem_offset * 2;
      const uint32_t expected = byte_offset ^ ((byte_offset >> 3) & 0x10);
      EXPECT_EQ(tcgen05_shared_matrix_address(desc, mn, k, true, 2), expected)
          << "mn=" << mn << " k=" << k;
    }
  }
}

// Every swizzle mode and major-ness must be a permutation of the tile
// bytes for compact canonical descriptor strides.
TEST(Tcgen05DescriptorTest, AllModesArePermutations) {
  // No swizzling.
  expect_bijection(make_desc(0, 1024, 128, 0), 64, 16, false, 2);
  expect_bijection(make_desc(0, 1024, 128, 0), 64, 16, true, 2);
  // 128B with 32B atomicity (MN-major only).
  expect_bijection(make_desc(0, 512, 512, 1), 32, 8, true, 4);
  // 128B / 64B / 32B swizzling, both major-nesses.
  expect_bijection(make_desc(0, 16, 1024, 2), 64, 64, false, 2);
  expect_bijection(make_desc(0, 1024, 1024, 2), 64, 16, true, 2);
  expect_bijection(make_desc(0, 16, 512, 4), 64, 32, false, 2);
  expect_bijection(make_desc(0, 512, 512, 4), 32, 16, true, 2);
  expect_bijection(make_desc(0, 16, 256, 6), 64, 16, false, 2);
  expect_bijection(make_desc(0, 256, 256, 6), 16, 16, true, 2);
}

// A start address on the pattern boundary shifts the whole tile; the
// swizzle phase follows the absolute address.
TEST(Tcgen05DescriptorTest, StartAddressShiftsTile) {
  const auto base = make_desc(0, 0, 1024, 2);
  const auto shifted = make_desc(2048, 0, 1024, 2);
  for (uint32_t n = 0; n < 64; ++n) {
    for (uint32_t k = 0; k < 16; ++k) {
      EXPECT_EQ(tcgen05_shared_matrix_address(shifted, n, k, true, 2),
                2048 + tcgen05_shared_matrix_address(base, n, k, true, 2));
    }
  }
}

// Non-pattern-boundary tile: base_offset shifts swizzle phase to zero at
// pattern start (PTX ISA Table 50). 128B swizzle K-major f16 at start=128,
// base_offset=1: row 0 chunks unswizzled, row 1 chunk XOR 1, etc.
TEST(Tcgen05DescriptorTest, BaseOffsetShiftsPhase) {
  auto desc = make_desc(128, 16, 1024, 2);
  desc.base_offset = 1;
  EXPECT_EQ(tcgen05_shared_matrix_address(desc, 0, 0, false, 2), 128u);
  EXPECT_EQ(tcgen05_shared_matrix_address(desc, 0, 8, false, 2), 144u);
  EXPECT_EQ(tcgen05_shared_matrix_address(desc, 1, 0, false, 2), 272u);
  EXPECT_EQ(tcgen05_shared_matrix_address(desc, 1, 8, false, 2), 256u);
  // 64B and 32B modes at start=128, base_offset=1.
  auto desc64 = make_desc(128, 16, 512, 4);
  desc64.base_offset = 1;
  EXPECT_EQ(tcgen05_shared_matrix_address(desc64, 0, 0, false, 2), 128u);
  EXPECT_EQ(tcgen05_shared_matrix_address(desc64, 2, 0, false, 2), 272u);
  auto desc32 = make_desc(128, 16, 256, 6);
  desc32.base_offset = 1;
  EXPECT_EQ(tcgen05_shared_matrix_address(desc32, 0, 0, false, 2), 128u);
  EXPECT_EQ(tcgen05_shared_matrix_address(desc32, 4, 0, false, 2), 272u);
  // 128B/32B-atomicity MN-major tf32 at start=128, base_offset=1.
  auto desc1 = make_desc(128, 512, 512, 1);
  desc1.base_offset = 1;
  EXPECT_EQ(tcgen05_shared_matrix_address(desc1, 0, 0, true, 4), 128u);
  EXPECT_EQ(tcgen05_shared_matrix_address(desc1, 0, 1, true, 4), 288u);
}

// Multi-atom MN extents exercise LBO for swizzled MN-major modes, and
// element sizes other than 2 bytes.
TEST(Tcgen05DescriptorTest, MultiAtomLboAndElementSizes) {
  expect_bijection(make_desc(0, 2048, 1024, 2), 128, 16, true, 2);
  expect_bijection(make_desc(0, 1024, 512, 4), 64, 16, true, 2);
  expect_bijection(make_desc(0, 512, 256, 6), 32, 16, true, 2);
  expect_bijection(make_desc(0, 1024, 512, 1), 64, 8, true, 4);
  expect_bijection(make_desc(0, 16, 1024, 2), 64, 128, false, 1);
  expect_bijection(make_desc(0, 16, 1024, 2), 64, 32, false, 4);
  expect_bijection(make_desc(0, 16, 1024, 2), 64, 8, false, 16);
}
