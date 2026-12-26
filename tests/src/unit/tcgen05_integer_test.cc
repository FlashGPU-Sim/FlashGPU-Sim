#include <gtest/gtest.h>
#include "gpgpu-sim/flash/tcgen05/dense_unscaled.h"
#include "gpgpu-sim/flash/tcgen05/timing_metadata.h"
#include "gpgpu-sim/flash/tcgen05/sparse_mma.h"

using namespace flash_gpgpu_sim;

TEST(Tcgen05Integer, ShapeAndDescriptorBoundaries) {
  for (unsigned group : {1u, 2u})
    for (unsigned m : {32u, 64u, 128u, 256u})
      for (unsigned n = 8; n <= 264; n += 8) {
        const unsigned raw = (m / 16 << 24) | (n / 8 << 17) | (2u << 4);
        const bool shape =
            (group == 1 ? (m == 64 || m == 128) : (m == 128 || m == 256)) &&
            n <= 256 && (group == 1 ? (n <= 32 || n % 16 == 0) : n % 32 == 0);
        EXPECT_EQ(tcgen05_i8_descriptor_supported(raw, group), shape);
        if (shape) {
          for (unsigned bit : {0u, 1u, 2u, 6u, 8u, 11u, 13u, 14u, 15u, 16u, 23u,
                               29u, 30u, 31u})
            EXPECT_FALSE(
                tcgen05_i8_descriptor_supported(raw | (1u << bit), group));
          const auto d =
              tcgen05_decode_i8_mma_descriptor(raw | 8 | (1u << 7), group);
          EXPECT_TRUE(d.saturate);
          EXPECT_EQ(d.a_type, 1);
          EXPECT_EQ(d.b_type, 0);
          EXPECT_EQ(d.k, 32u);
          EXPECT_EQ(tcgen05_metadata(tcgen05_mma_kind::i8, d, group).profile,
                    tcgen05_native_profile::unknown);
        }
      }
}
TEST(Tcgen05Integer, SignedAndUnsignedBytesAreNotFloatingPoint) {
  tcgen05_mma_descriptor_t d{};
  d.m = d.n = 1;
  d.k = 32;
  d.d_type = 2;
  for (unsigned a = 0; a < 2; ++a)
    for (unsigned b = 0; b < 2; ++b) {
      d.a_type = a;
      d.b_type = b;
      const int expected = 32 * (a ? -2 : 254) * (b ? -3 : 253);
      EXPECT_EQ(tcgen05_mma_i8_compute_words(d, std::vector<uint8_t>(32, 254),
                                             std::vector<uint8_t>(32, 253),
                                             {0x7fffffff}, false)[0],
                uint32_t(expected));
    }
  EXPECT_EQ(tcgen05_unpack_dense_a<uint8_t>({0x80ff7f00}, 1),
            (std::vector<uint8_t>{0, 127, 255, 128}));
}
TEST(Tcgen05Integer, SaturateAndWrapAtBothSignedLimits) {
  tcgen05_mma_descriptor_t d{};
  d.m = d.n = 1;
  d.k = 32;
  d.d_type = 2;
  d.a_type = 1;
  d.b_type = 0;
  const std::vector<uint8_t> b(32, 127);
  for (bool saturate : {false, true}) {
    d.saturate = saturate;
    EXPECT_EQ(tcgen05_mma_i8_compute_words(d, std::vector<uint8_t>(32, 127), b,
                                           {0x7fffff00}, true)[0],
              saturate ? 0x7fffffffu : uint32_t(2147483392ll + 516128));
    EXPECT_EQ(tcgen05_mma_i8_compute_words(d, std::vector<uint8_t>(32, 128), b,
                                           {0x80000100}, true)[0],
              saturate ? 0x80000000u : uint32_t(-2147483392ll - 520192));
  }
}
TEST(Tcgen05Integer, TmemFoldedPartsUseIntegerArithmetic) {
  auto d =
      tcgen05_decode_i8_mma_descriptor((8u << 24) | (4u << 17) | (2u << 4), 2);
  std::vector<std::vector<uint8_t>> a(2, std::vector<uint8_t>(128 * 32, 2));
  for (auto &peer : a)
    for (unsigned row = 64; row < 128; ++row)
      for (unsigned k = 0; k < 32; ++k) peer[row * 32 + k] = 5;
  const auto out = tcgen05_dense_unscaled_tmem_compute(
      d, a, std::vector<uint8_t>(32 * 32, 3),
      std::vector<uint32_t>(128 * 32, 7), true, true, 0, 0);
  for (unsigned row = 0; row < 128; ++row)
    for (unsigned col = 0; col < 32; ++col)
      EXPECT_EQ(out[row * 32 + col], col < 16 ? 199u : 487u);
}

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
  ASSERT_TRUE(tcgen05_expand_sparse_byte_a(d, std::vector<uint8_t>(128 * 32, 3),
                                           {}, metadata, false, 0, expanded));
  EXPECT_EQ(expanded[0][0], 0u);
  EXPECT_EQ(expanded[0][1], 3u);
  EXPECT_EQ(expanded[0][2], 3u);
  EXPECT_EQ(expanded[0][3], 0u);
  metadata[0][1] = 0;
  EXPECT_FALSE(tcgen05_expand_sparse_byte_a(
      d, std::vector<uint8_t>(128 * 32, 3), {}, metadata, false, 0, expanded));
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
  ASSERT_TRUE(tcgen05_expand_sparse_byte_a(d, std::vector<uint8_t>(128 * 32, 1),
                                           {}, meta, true, 0, a));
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
        tcgen05_expand_sparse_byte_a(d, shared, {}, meta, false, origin, out));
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
