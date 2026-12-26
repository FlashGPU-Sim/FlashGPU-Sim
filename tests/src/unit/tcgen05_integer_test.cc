#include <gtest/gtest.h>
#include "gpgpu-sim/flash/tcgen05/dense_unscaled.h"
#include "gpgpu-sim/flash/tcgen05/timing_metadata.h"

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
