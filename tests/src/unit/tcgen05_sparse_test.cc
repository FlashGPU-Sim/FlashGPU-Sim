#include <gtest/gtest.h>
#include "gpgpu-sim/flash/tcgen05/sparse_mma.h"
#include "gpgpu-sim/flash/tcgen05/timing_metadata.h"
using namespace flash_gpgpu_sim;

TEST(Tcgen05SparseByte, DescriptorAndInvalidMetadata) {
  const unsigned raw = (8u << 24) | (4u << 17) | (2u << 4) | 4;
  EXPECT_TRUE(tcgen05_sparse_byte_descriptor_supported(raw, 1, true));
  EXPECT_FALSE(tcgen05_sparse_byte_descriptor_supported(raw | 1, 1, true));
  EXPECT_FALSE(
      tcgen05_sparse_byte_descriptor_supported(raw | (1u << 31), 1, true));
  auto d = tcgen05_decode_sparse_byte_descriptor(raw, 1, true);
  EXPECT_EQ(d.k, 64u);
  const auto timing = tcgen05_metadata(tcgen05_mma_kind::i8, d);
  EXPECT_TRUE(timing.sparse);
  EXPECT_EQ(timing.profile, tcgen05_native_profile::unknown);
  std::vector<std::vector<uint32_t>> metadata(
      1, std::vector<uint32_t>(256, 0x66666666));
  std::vector<std::vector<uint8_t>> expanded;
  ASSERT_TRUE(tcgen05_expand_sparse_a(d, std::vector<uint8_t>(128 * 32, 3), {},
                                      metadata, false, 0, expanded));
  EXPECT_EQ(expanded[0][0], 0u);
  EXPECT_EQ(expanded[0][1], 3u);
  EXPECT_EQ(expanded[0][2], 3u);
  EXPECT_EQ(expanded[0][3], 0u);
  metadata[0][1] = 0;
  EXPECT_FALSE(tcgen05_expand_sparse_a(d, std::vector<uint8_t>(128 * 32, 3), {},
                                       metadata, false, 0, expanded));
}
TEST(Tcgen05SparseByte, FoldedSharedAUsesEachMetadataImage) {
  const auto d = tcgen05_decode_sparse_byte_descriptor(
      (8u << 24) | (4u << 17) | (2u << 4) | 4, 2, true);
  std::vector<std::vector<uint32_t>> meta(
      2, std::vector<uint32_t>(256, 0x44444444));
  for (auto &peer : meta)
    for (unsigned row = 64; row < 128; ++row)
      peer[row * 2] = peer[row * 2 + 1] = 0xeeeeeeee;
  std::vector<std::vector<uint8_t>> a;
  ASSERT_TRUE(tcgen05_expand_sparse_a(d, std::vector<uint8_t>(128 * 32, 1), {},
                                      meta, true, 0, a));
  std::vector<uint8_t> b(32 * 64);
  for (unsigned c = 0; c < 32; ++c)
    for (unsigned k = 0; k < 64; ++k) b[c * 64 + k] = k % 4 + 1;
  const auto out =
      tcgen05_dense_unscaled_tmem_compute(d, a, b, {}, false, true, 0, 0);
  for (unsigned r = 0; r < 128; ++r)
    for (unsigned c = 0; c < 32; ++c)
      EXPECT_EQ(out[r * 32 + c], c < 16 ? 48u : 112u);
}
TEST(Tcgen05SparseByte, HalfDatapathsAndTransposedSharedRows) {
  auto d = tcgen05_decode_sparse_byte_descriptor(
      (4u << 24) | (2u << 17) | (1u << 15) | (1u << 4) | 4, 1, false);
  std::vector<uint8_t> shared(64 * 32);
  for (unsigned k = 0; k < 32; ++k)
    for (unsigned row = 0; row < 64; ++row) shared[k * 64 + row] = row + k;
  for (unsigned origin : {0u, 16u}) {
    std::vector<std::vector<uint32_t>> meta(1, std::vector<uint32_t>(256));
    for (unsigned row = 0; row < 64; ++row) {
      const unsigned physical = row / 16 * 32 + row % 16 + origin;
      meta[0][physical * 2] = meta[0][physical * 2 + 1] = 0x88888888;
    }
    std::vector<std::vector<uint8_t>> out;
    ASSERT_TRUE(
        tcgen05_expand_sparse_a(d, shared, {}, meta, false, origin, out));
    for (unsigned row = 0; row < 64; ++row) {
      const unsigned physical = row / 16 * 32 + row % 16 + origin;
      for (unsigned k = 0; k < 64; ++k) {
        const unsigned expected = k % 4 == 0   ? row + k / 2
                                  : k % 4 == 2 ? row + k / 2
                                               : 0;
        EXPECT_EQ(out[0][physical * 64 + k], expected);
      }
    }
  }
}

TEST(Tcgen05SparseWide, DescriptorSelectorsAndReductionShape) {
  const unsigned half = (8u << 24) | (2u << 17) | 0x10 | 4;
  const unsigned tf32 = half | (2u << 7) | (2u << 10);
  for (unsigned selector : {0u, 1u}) {
    const auto h =
        tcgen05_decode_sparse_unscaled_descriptor<uint16_t>(half | selector, 1);
    EXPECT_EQ(h.k, 32u);
    EXPECT_EQ(h.sparsity_selector, selector);
    const auto t =
        tcgen05_decode_sparse_unscaled_descriptor<uint32_t>(tf32 | selector, 2);
    EXPECT_EQ(t.k, 16u);
    EXPECT_EQ(t.sparsity_selector, selector);
    EXPECT_EQ(tcgen05_metadata(tcgen05_mma_kind::half, h).profile,
              tcgen05_native_profile::unknown);
  }
  EXPECT_FALSE(
      tcgen05_sparse_unscaled_descriptor_supported<uint16_t>(half | 2, 1));
  EXPECT_FALSE(
      tcgen05_sparse_unscaled_descriptor_supported<uint32_t>(tf32 & ~4u, 1));
}
TEST(Tcgen05SparseWide, HalfMetadataExchangesRowEightAndKHalf) {
  auto d = tcgen05_decode_sparse_unscaled_descriptor<uint16_t>(
      (8u << 24) | (1u << 17) | 0x10 | 5, 1);
  std::vector<uint16_t> a(128 * 16);
  for (unsigned row = 0; row < 128; ++row)
    for (unsigned k = 0; k < 16; ++k) a[row * 16 + k] = row * 16 + k + 1;
  std::vector<std::vector<uint32_t>> meta(1, std::vector<uint32_t>(256));
  for (unsigned row = 0; row < 128; ++row) meta[0][row * 2 + 1] = 0x44444444;
  // Column1: low16 belongs to row0; high16 belongs to row8.
  meta[0][1] = 0xdddd8888;
  // Physical row8 carries the second K half for the same logical rows.
  meta[0][17] = 0xeeee6666;
  std::vector<std::vector<uint16_t>> expanded;
  ASSERT_TRUE(tcgen05_expand_sparse_a(d, a, {}, meta, false, 0, expanded));
  EXPECT_EQ(expanded[0][0], 1u);  // row0, first A -> k0
  EXPECT_EQ(expanded[0][2], 2u);  // row0, second A -> k2
  EXPECT_EQ(expanded[0][16 + 2], 9u);
  EXPECT_EQ(expanded[0][16 + 1], 10u);  // metadata0x6 reverses the indices
  EXPECT_EQ(expanded[0][8 * 32 + 1], 129u);
  EXPECT_EQ(expanded[0][8 * 32 + 3], 130u);
  EXPECT_EQ(expanded[0][8 * 32 + 16 + 2], 137u);
  EXPECT_EQ(expanded[0][8 * 32 + 16 + 3], 138u);
}
TEST(Tcgen05SparseWide, Tf32SelectorAndFullReduction) {
  auto d = tcgen05_decode_sparse_unscaled_descriptor<uint32_t>(
      (8u << 24) | (1u << 17) | 0x10 | (2u << 7) | (2u << 10) | 5, 1);
  std::vector<std::vector<uint32_t>> meta(1, std::vector<uint32_t>(256));
  for (unsigned row = 0; row < 128; ++row) meta[0][row * 2 + 1] = 0xeeeeeeee;
  std::vector<std::vector<uint32_t>> expanded;
  ASSERT_TRUE(tcgen05_expand_sparse_a(
      d, std::vector<uint32_t>(128 * 8, tcgen05_f32_to_bits(2)), {}, meta,
      false, 0, expanded));
  std::vector<uint32_t> b(8 * 16);
  for (unsigned c = 0; c < 8; ++c)
    for (unsigned k = 0; k < 16; ++k)
      b[c * 16 + k] = tcgen05_f32_to_bits(k + 1);
  const auto result = tcgen05_dense_unscaled_tmem_compute(d, expanded, b, {},
                                                          false, false, 0, 0);
  for (auto v : result) EXPECT_EQ(tcgen05_bits_to_f32(v), 144.0f);
  meta[0][1] = 0xdddddddd;
  EXPECT_FALSE(tcgen05_expand_sparse_a(
      d, std::vector<uint32_t>(128 * 8, tcgen05_f32_to_bits(2)), {}, meta,
      false, 0, expanded));
}
