#include <gtest/gtest.h>
#include "gpgpu-sim/flash/tcgen05/scaled_mma.h"
#include "gpgpu-sim/flash/tcgen05/a_collector.h"
#include <utility>

using namespace flash_gpgpu_sim;

TEST(Tcgen05NativeLayout, TransposeDatatypeAndShapeRejections) {
  tcgen05_shared_descriptor_t sd{};
  for (unsigned mode : {0u, 1u, 2u, 4u, 6u}) {
    sd.swizzle_mode = mode;
    for (unsigned bytes : {1u, 2u, 4u}) {
      EXPECT_EQ(tcgen05_mma_shared_type_supported(sd, bytes, true),
                bytes == 4 ? mode == 1 : mode != 1);
      EXPECT_EQ(tcgen05_mma_shared_type_supported(sd, bytes, false), mode != 1);
    }
  }
  tcgen05_mma_descriptor_t d{};
  d.transpose_b = true;
  for (unsigned group : {1u, 2u})
    for (unsigned n : {8u, 16u, 24u, 32u, 64u, 128u, 256u}) {
      d.n = n;
      EXPECT_EQ(tcgen05_mma_transpose_shape_supported(d, group, 1),
                n % (16 * group) == 0);
      EXPECT_TRUE(tcgen05_mma_transpose_shape_supported(d, group, 2));
    }
}

TEST(Tcgen05NativeLayout, SparseFoldedAshiftIsNotQualified) {
  for (auto op : {tcgen05_collector_op::discard,
                  tcgen05_collector_op::lastuse}) {
    EXPECT_FALSE(tcgen05_ashift_supported(128, true, false, false, op, 2, true));
    EXPECT_TRUE(tcgen05_ashift_supported(128, true, false, false, op, 2, false));
    EXPECT_TRUE(tcgen05_ashift_supported(256, true, false, false, op, 2, true));
    EXPECT_TRUE(tcgen05_ashift_supported(128, true, false, false, op, 1, true));
  }
}

TEST(Tcgen05ScaledNative, CtaLocalScaleAddressMap) {
  for (auto shape : {std::pair<unsigned, unsigned>{128, 16}, {128, 64},
                      {128, 256}, {256, 32}}) {
    tcgen05_mma_descriptor_t d{};
    d.m = shape.first;
    d.n = shape.second;
    d.k = 64;
    d.b_scale_factor_id = 2;
    const unsigned prefix = d.m == 128 ? d.n / 2 : d.n;
    const auto images = tcgen05_read_b_scales(
        d, 2, [&](unsigned rank, unsigned rows, unsigned blocks,
                   unsigned selector) {
          EXPECT_EQ(rows, prefix);
          EXPECT_EQ(blocks, 2u);
          EXPECT_EQ(selector, 2u);
          std::vector<uint8_t> values(rows * blocks);
          for (unsigned row = 0; row < rows; ++row)
            for (unsigned k = 0; k < blocks; ++k)
              values[row * blocks + k] = 127 + rank + (row & 1) + k;
          return values;
        });
    ASSERT_EQ(images.size(), 2u);
    for (unsigned rank = 0; rank < 2; ++rank)
      for (unsigned col = 0; col < d.n; ++col)
        for (unsigned k = 0; k < 2; ++k)
          EXPECT_EQ(images[rank][col * 2 + k],
                    127 + rank + ((col % prefix) & 1) + k);
  }
}

TEST(Tcgen05ScaledNative, DistinctCtaScalesSharedAndFoldedTmem) {
  for (bool compact : {false, true}) {
    tcgen05_mma_descriptor_t d{};
    d.m = 128;
    d.n = 16;
    d.k = compact ? 64 : 32;
    d.a_type = d.b_type = compact ? TCGEN05_MXF4_FORMAT_E2M1
                                 : TCGEN05_MXF8F6F4_FORMAT_E4M3;
    d.scale_format = TCGEN05_SCALE_FORMAT_UE8M0;
    const unsigned blocks = d.k / 32;
    const uint8_t one = compact ? 2 : 0x38;
    std::vector<uint8_t> a(d.m * d.k, one), b(d.n * d.k, one);
    std::vector<uint8_t> sa(d.m * blocks, 127);
    std::vector<std::vector<uint8_t>> sb{
        std::vector<uint8_t>(d.n * blocks, 127),
        std::vector<uint8_t>(d.n * blocks, 128)};
    std::vector<uint32_t> input(d.m * d.n, tcgen05_f32_to_bits(7));
    const auto shared =
        tcgen05_scaled_cta_compute(d, compact, a, b, sa, sb, input, true);
    const auto tmem = tcgen05_scaled_tmem_compute(
        d, compact, {a, a}, b, sa, sb, input, true, true);
    EXPECT_EQ(shared, tmem);
    for (unsigned row = 0; row < d.m; ++row)
      for (unsigned col = 0; col < d.n; ++col)
        EXPECT_EQ(tcgen05_bits_to_f32(shared[row * d.n + col]),
                  7 + d.k * (row < 64 ? 1 : 2));
    if (!compact) {
      d.transpose_a = d.transpose_b = true;
      EXPECT_EQ(tcgen05_scaled_cta_compute(d, compact, a, b, sa, sb, input, true),
                shared);
    }
  }
}
