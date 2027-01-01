#include <gtest/gtest.h>
#include <set>
#include "gpgpu-sim/flash/tcgen05/copy.h"
#include "gpgpu-sim/flash/tcgen05/tmem.h"
using namespace flash_gpgpu_sim;
TEST(Tcgen05CopyLayout, BroadcastSelectorsCoverAllDatapaths) {
  for (auto shape :
       {tcgen05_copy_shape::warpx4, tcgen05_copy_shape::warpx2_02_13,
        tcgen05_copy_shape::warpx2_01_23}) {
    std::vector<uint32_t> addresses;
    ASSERT_TRUE(tcgen05_copy_addresses((1ull << 46) | (8ull << 32) | 0x40,
                                       shape, addresses));
    ASSERT_EQ(addresses.size(), 512u);
    for (unsigned row = 0; row < 128; ++row)
      for (unsigned col = 0; col < 4; ++col) {
        const unsigned source = shape == tcgen05_copy_shape::warpx4 ? row % 32
                                : shape == tcgen05_copy_shape::warpx2_02_13
                                    ? row % 64
                                    : (row / 64) * 32 + row % 32;
        EXPECT_EQ(addresses[row * 4 + col], 0x400 + source * 16 + col * 4);
      }
  }
}
TEST(Tcgen05CopyLayout, MalformedDescriptorsFailBeforeProducingAddresses) {
  constexpr uint64_t valid = (1ull << 46) | 0x40;
  for (unsigned bit :
       {14u, 15u, 16u, 30u, 31u, 32u, 47u, 48u, 49u, 52u, 60u, 61u, 62u, 63u}) {
    std::vector<uint32_t> addresses{0xdeadbeef};
    EXPECT_FALSE(tcgen05_copy_addresses(valid ^ (1ull << bit),
                                        tcgen05_copy_shape::warpx4, addresses));
    EXPECT_TRUE(addresses.empty());
  }
  std::vector<uint32_t> addresses;
  EXPECT_FALSE(tcgen05_copy_addresses(
      valid, tcgen05_copy_shape::rows128_bits256, addresses));
}
TEST(Tcgen05CopyLayout, SwizzledCopyIsPermutationAndKeepsRowWidths) {
  for (unsigned mode : {2u, 4u, 6u}) {
    const unsigned width = mode == 2 ? 128 : mode == 4 ? 64 : 32;
    const uint64_t descriptor = (uint64_t(mode) << 61) | (1ull << 46) |
                                (uint64_t(width / 2) << 32) | (1ull << 16) |
                                0x80;
    std::vector<uint32_t> addresses;
    ASSERT_TRUE(tcgen05_copy_addresses(
        descriptor, tcgen05_copy_shape::rows128_bits256, addresses));
    std::set<uint32_t> unique(addresses.begin(), addresses.end());
    EXPECT_EQ(unique.size(), 1024u);
    EXPECT_GE(*unique.begin(), 0x800u);
    EXPECT_LT(*unique.rbegin(), 0x800u + 128 * width);
  }
}

TEST(Tcgen05CopyLayout, ZeroStrideRepeatsEightRowsInsteadOfContiguousImage) {
  for (auto shape :
       {tcgen05_copy_shape::warpx4, tcgen05_copy_shape::warpx2_02_13,
        tcgen05_copy_shape::warpx2_01_23}) {
    std::vector<uint32_t> zero_stride, explicit_stride;
    ASSERT_TRUE(tcgen05_copy_addresses(0x400000003140ull, shape, zero_stride));
    ASSERT_TRUE(
        tcgen05_copy_addresses(0x400800003140ull, shape, explicit_stride));
    EXPECT_NE(zero_stride, explicit_stride);
    ASSERT_EQ(zero_stride.size(), 512u);
    for (unsigned row = 0; row < 128; ++row)
      for (unsigned col = 0; col < 4; ++col)
        EXPECT_EQ(zero_stride[row * 4 + col],
                  0x31400u + (row % 8) * 16 + col * 4);
    EXPECT_EQ(std::set<uint32_t>(zero_stride.begin(), zero_stride.end()).size(),
              32u);
  }
}

TEST(Tcgen05CopyLayout, PatternPhaseKeepsTranslatedCanonicalPermutation) {
  for (unsigned mode : {2u, 4u, 6u})
    for (unsigned phase = 1; phase < 8; ++phase) {
      const unsigned width = mode == 2 ? 128 : mode == 4 ? 64 : 32;
      const unsigned origin = 0x1000 + phase * 128;
      const uint64_t raw = (uint64_t(mode) << 61) | (uint64_t(phase) << 49) |
                           (1ull << 46) | (uint64_t(width / 2) << 32) |
                           (1ull << 16) | ((origin + 128) >> 4);
      std::vector<uint32_t> addresses;
      ASSERT_TRUE(tcgen05_copy_addresses(
          raw, tcgen05_copy_shape::rows128_bits256, addresses));
      for (unsigned row = 0; row < 128; ++row)
        for (unsigned col = 0; col < 8; ++col) {
          const unsigned relative = 128 + row * width + col * 4;
          EXPECT_EQ(addresses[row * 8 + col],
                    origin + (relative ^
                              (((relative >> 7) & (width / 16 - 1)) << 4)));
        }
    }
}

TEST(Tcgen05CopyLayout, PaddedAtomsExpandAllValuesAndIgnorePadding) {
  for (unsigned bits : {4u, 6u}) {
    std::vector<uint32_t> input(16, 0);
    for (unsigned atom = 0; atom < 4; ++atom) {
      for (unsigned i = 0; i < 16; ++i) {
        unsigned value = (atom * 16 + i) & ((1u << bits) - 1);
        const unsigned offset = i * bits;
        input[atom * 4 + offset / 32] |= value << (offset % 32);
        if (offset % 32 + bits > 32)
          input[atom * 4 + offset / 32 + 1] |= value >> (32 - offset % 32);
      }
      for (unsigned word = bits / 2; word < 4; ++word)
        input[atom * 4 + word] = 0xffffffffu;
    }
    ASSERT_TRUE(tcgen05_copy_decompress(input, bits));
    for (unsigned i = 0; i < 64; ++i) {
      const unsigned value = (input[i / 4] >> ((i % 4) * 8)) & 255;
      EXPECT_EQ(value, (i & ((1u << bits) - 1)) << (bits == 4 ? 2 : 0));
    }
  }
  std::vector<uint32_t> invalid{1, 2, 3};
  EXPECT_FALSE(tcgen05_copy_decompress(invalid, 4));
  EXPECT_EQ(invalid, (std::vector<uint32_t>{1, 2, 3}));
  invalid.push_back(4);
  EXPECT_FALSE(tcgen05_copy_decompress(invalid, 5));
  EXPECT_TRUE(tcgen05_copy_decompress(invalid, 8));
  EXPECT_EQ(invalid, (std::vector<uint32_t>{1, 2, 3, 4}));
}
TEST(Tcgen05CopyLayout, FourRowsWriteOneLanePerPartitionAndKeepGuards) {
  const auto shape = tcgen05_copy_shape::rows4_bits256;
  tcgen05_tmem_manager_t memory;
  const tcgen05_tmem_scope_t scope{0, 0, 1};
  ASSERT_EQ(memory.alloc(scope, 32), 0u);
  std::vector<uint32_t> values(32);
  for (unsigned i = 0; i < values.size(); ++i) values[i] = 100 + i;
  for (unsigned lane : {0u, 7u, 16u, 31u}) {
    std::vector<uint32_t> image(128 * 16, 0xdeadbeef);
    memory.write_matrix_words(scope, 0, image, 128, 16);
    const unsigned base = (lane << 16) + 8;
    ASSERT_TRUE(tcgen05_copy_destination_valid(base, shape));
    tcgen05_write_copy(memory, scope, base, shape, values);
    for (unsigned partition = 0; partition < 4; ++partition)
      for (unsigned col = 0; col < 8; ++col)
        image[(partition * 32 + lane) * 16 + 8 + col] =
            values[partition * 8 + col];
    EXPECT_EQ(memory.read_matrix_words(scope, 0, 128, 16), image);
  }
  EXPECT_FALSE(tcgen05_copy_destination_valid(32u << 16, shape));
  EXPECT_FALSE(tcgen05_copy_destination_valid(1, shape));
  EXPECT_FALSE(tcgen05_copy_destination_valid(512, shape));
  std::vector<uint32_t> addresses;
  ASSERT_TRUE(tcgen05_copy_addresses((1ull << 46) | (8ull << 32) | (4ull << 16),
                                     shape, addresses));
  ASSERT_EQ(addresses.size(), 32u);
  for (unsigned row = 0; row < 4; ++row)
    for (unsigned col = 0; col < 8; ++col)
      EXPECT_EQ(addresses[row * 8 + col],
                row * 16 + (col / 4) * 64 + (col % 4) * 4);
}
