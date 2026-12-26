#include <gtest/gtest.h>

#include "gpgpu-sim/flash/tcgen05.h"

#include <cmath>
#include <cstdint>
#include <vector>

using namespace flash_gpgpu_sim;

namespace {

constexpr tcgen05_tmem_scope_t kScope{0, 0, 1};

uint32_t narrow_idesc(uint32_t m, uint32_t n, uint8_t a_type, uint8_t b_type,
                      uint8_t d_type, bool negate_a = false,
                      bool transpose_b = false, bool saturate = false,
                      bool transpose_a = false) {
  return (static_cast<uint32_t>(saturate) << 3) |
         (static_cast<uint32_t>(d_type) << 4) |
         (static_cast<uint32_t>(a_type) << 7) |
         (static_cast<uint32_t>(b_type) << 10) |
         (static_cast<uint32_t>(negate_a) << 13) |
         (static_cast<uint32_t>(transpose_a) << 15) |
         (static_cast<uint32_t>(transpose_b) << 16) | ((n >> 3) << 17) |
         ((m >> 4) << 24);
}

uint32_t block_idesc(uint32_t n, uint8_t a_type, uint8_t b_type,
                     uint8_t scale_format, uint8_t a_scale_id = 0,
                     uint8_t b_scale_id = 0, bool k96 = false,
                     bool transpose_a = false, bool transpose_b = false) {
  // K=96 encoding: idesc bit 31 set, bit 3 clear.
  return (static_cast<uint32_t>(b_scale_id) << 4) |
         (static_cast<uint32_t>(a_type) << 7) |
         (static_cast<uint32_t>(b_type) << 10) |
         (static_cast<uint32_t>(transpose_a) << 15) |
         (static_cast<uint32_t>(transpose_b) << 16) | ((n >> 3) << 17) |
         (static_cast<uint32_t>(scale_format) << 23) | (1u << 27) |
         (static_cast<uint32_t>(a_scale_id) << 29) |
         (k96 ? (1u << 31) : 0u);
}

float word_f32(uint32_t word) { return tcgen05_bits_to_f32(word); }

} // namespace

TEST(Tcgen05NarrowDecodeTest, FormatValues) {
  // E4M3: 1.0, 0.5, subnormal min, NaN, max finite 448.
  EXPECT_FLOAT_EQ(tcgen05_narrow_to_f32(TCGEN05_NARROW_FORMAT_E4M3, 0x38),
                  1.0f);
  EXPECT_FLOAT_EQ(tcgen05_narrow_to_f32(TCGEN05_NARROW_FORMAT_E4M3, 0x30),
                  0.5f);
  EXPECT_FLOAT_EQ(tcgen05_narrow_to_f32(TCGEN05_NARROW_FORMAT_E4M3, 0x01),
                  std::ldexp(1.0f, -9));
  EXPECT_TRUE(std::isnan(
      tcgen05_narrow_to_f32(TCGEN05_NARROW_FORMAT_E4M3, 0x7f)));
  EXPECT_FLOAT_EQ(tcgen05_narrow_to_f32(TCGEN05_NARROW_FORMAT_E4M3, 0x7e),
                  448.0f);
  // E5M2: inf and NaN exist.
  EXPECT_TRUE(std::isinf(
      tcgen05_narrow_to_f32(TCGEN05_NARROW_FORMAT_E5M2, 0x7c)));
  EXPECT_TRUE(std::isnan(
      tcgen05_narrow_to_f32(TCGEN05_NARROW_FORMAT_E5M2, 0x7d)));
  EXPECT_FLOAT_EQ(tcgen05_narrow_to_f32(TCGEN05_NARROW_FORMAT_E5M2, 0x3c),
                  1.0f);
  // E2M1 table: 0, .5, 1, 1.5, 2, 3, 4, 6 and negatives.
  const float e2m1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  for (uint32_t i = 0; i < 8; ++i) {
    EXPECT_FLOAT_EQ(tcgen05_narrow_to_f32(TCGEN05_NARROW_FORMAT_E2M1, i),
                    e2m1[i]);
    EXPECT_FLOAT_EQ(tcgen05_narrow_to_f32(TCGEN05_NARROW_FORMAT_E2M1, i | 8),
                    -e2m1[i]);
  }
  // FP6 formats are all finite.
  EXPECT_FLOAT_EQ(tcgen05_narrow_to_f32(TCGEN05_NARROW_FORMAT_E2M3, 0x14),
                  3.0f);
  EXPECT_FLOAT_EQ(tcgen05_narrow_to_f32(TCGEN05_NARROW_FORMAT_E3M2, 0x1a),
                  12.0f);
}

TEST(Tcgen05NarrowDecodeTest, ScaleValues) {
  EXPECT_FLOAT_EQ(tcgen05_scale_to_f32(TCGEN05_SCALE_FORMAT_UE8M0, 127), 1.0f);
  EXPECT_FLOAT_EQ(tcgen05_scale_to_f32(TCGEN05_SCALE_FORMAT_UE8M0, 128), 2.0f);
  EXPECT_FLOAT_EQ(tcgen05_scale_to_f32(TCGEN05_SCALE_FORMAT_UE8M0, 0),
                  std::ldexp(1.0f, -127));
  EXPECT_TRUE(std::isnan(tcgen05_scale_to_f32(TCGEN05_SCALE_FORMAT_UE8M0,
                                              0xff)));
  // UE4M3: 0x38 = 1.0, 0x40 = 2.0, 0x7f = NaN, subnormal 0x01 = 2^-9.
  EXPECT_FLOAT_EQ(tcgen05_scale_to_f32(TCGEN05_SCALE_FORMAT_UE4M3, 0x38), 1.0f);
  EXPECT_FLOAT_EQ(tcgen05_scale_to_f32(TCGEN05_SCALE_FORMAT_UE4M3, 0x40), 2.0f);
  EXPECT_FLOAT_EQ(tcgen05_scale_to_f32(TCGEN05_SCALE_FORMAT_UE4M3, 0x01),
                  std::ldexp(1.0f, -9));
  EXPECT_TRUE(std::isnan(tcgen05_scale_to_f32(TCGEN05_SCALE_FORMAT_UE4M3,
                                              0x7f)));
}

TEST(Tcgen05NarrowDescriptorTest, F8f6f4AndI8) {
  auto f8 = tcgen05_decode_narrow_mma_descriptor(
      narrow_idesc(128, 64, TCGEN05_NARROW_FORMAT_E4M3,
                   TCGEN05_NARROW_FORMAT_E5M2, 1),
      1, TCGEN05_MMA_KIND_F8F6F4);
  EXPECT_EQ(f8.m, 128u);
  EXPECT_EQ(f8.n, 64u);
  EXPECT_EQ(f8.k, 32u);

  auto i8 = tcgen05_decode_narrow_mma_descriptor(
      narrow_idesc(64, 8, TCGEN05_I8_FORMAT_S8, TCGEN05_I8_FORMAT_U8, 2,
                   false, false, true),
      1, TCGEN05_MMA_KIND_I8);
  EXPECT_EQ(i8.m, 64u);
  EXPECT_EQ(i8.k, 32u);
  EXPECT_TRUE(i8.saturate);
}

TEST(Tcgen05NarrowDescriptorTest, BlockScaledKinds) {
  // NVFP4 form: UE4M3 scales, .scale_vec::4X, K=64.
  auto nvf4 = tcgen05_decode_block_scaled_mma_descriptor(
      block_idesc(128, TCGEN05_MXF4_FORMAT_E2M1, TCGEN05_MXF4_FORMAT_E2M1,
                  TCGEN05_SCALE_FORMAT_UE4M3),
      1, TCGEN05_MMA_KIND_MXF4NVF4,
      TCGEN05_SCALE_QUALIFIER_VEC_4X);
  EXPECT_EQ(nvf4.m, 128u);
  EXPECT_EQ(nvf4.n, 128u);
  EXPECT_EQ(nvf4.k, 64u);
  EXPECT_EQ(nvf4.scale_format, TCGEN05_SCALE_FORMAT_UE4M3);

  auto mxf4 = tcgen05_decode_block_scaled_mma_descriptor(
      block_idesc(64, TCGEN05_MXF4_FORMAT_E2M1, TCGEN05_MXF4_FORMAT_E2M1,
                  TCGEN05_SCALE_FORMAT_UE8M0, 2, 2),
      1, TCGEN05_MMA_KIND_MXF4,
      TCGEN05_SCALE_QUALIFIER_VEC_2X);
  EXPECT_EQ(mxf4.a_scale_factor_id, 2);
  EXPECT_EQ(mxf4.b_scale_factor_id, 2);

  auto mxf8 = tcgen05_decode_block_scaled_mma_descriptor(
      block_idesc(32, TCGEN05_NARROW_FORMAT_E4M3, TCGEN05_NARROW_FORMAT_E2M1,
                  TCGEN05_SCALE_FORMAT_UE8M0, 3, 1),
      1, TCGEN05_MMA_KIND_MXF8F6F4,
      TCGEN05_SCALE_QUALIFIER_VEC_1X);
  EXPECT_EQ(mxf8.k, 32u);
}

TEST(Tcgen05NarrowComputeTest, F8f6f4MixedTypes) {
  auto desc = tcgen05_decode_narrow_mma_descriptor(
      narrow_idesc(64, 8, TCGEN05_NARROW_FORMAT_E4M3,
                   TCGEN05_NARROW_FORMAT_E4M3, 1),
      1, TCGEN05_MMA_KIND_F8F6F4);
  std::vector<uint32_t> a(64 * 32, 0x38); // all 1.0
  std::vector<uint32_t> b(32 * 8, 0x40);  // all 2.0
  auto out = tcgen05_mma_f8f6f4_compute_words(desc, a, b, {}, false);
  for (uint32_t word : out)
    EXPECT_FLOAT_EQ(word_f32(word), 64.0f);

  // enable-input-d adds the accumulator; negate_a flips the product.
  auto neg = tcgen05_decode_narrow_mma_descriptor(
      narrow_idesc(64, 8, TCGEN05_NARROW_FORMAT_E4M3,
                   TCGEN05_NARROW_FORMAT_E4M3, 1, true),
      1, TCGEN05_MMA_KIND_F8F6F4);
  std::vector<uint32_t> d(64 * 8, tcgen05_f32_to_bits(1.0f));
  out = tcgen05_mma_f8f6f4_compute_words(neg, a, b, d, true);
  for (uint32_t word : out)
    EXPECT_FLOAT_EQ(word_f32(word), -63.0f);
}

TEST(Tcgen05NarrowComputeTest, I8SaturateAndWrap) {
  auto desc = tcgen05_decode_narrow_mma_descriptor(
      narrow_idesc(64, 8, TCGEN05_I8_FORMAT_S8, TCGEN05_I8_FORMAT_S8, 2),
      1, TCGEN05_MMA_KIND_I8);
  std::vector<uint32_t> a(64 * 32, 0x80); // -128
  std::vector<uint32_t> b(32 * 8, 0x7f);  // 127
  auto out = tcgen05_mma_i8_compute_words(desc, a, b, {}, false);
  for (uint32_t word : out)
    EXPECT_EQ(static_cast<int32_t>(word), -128 * 127 * 32);

  auto sat = tcgen05_decode_narrow_mma_descriptor(
      narrow_idesc(64, 8, TCGEN05_I8_FORMAT_U8, TCGEN05_I8_FORMAT_U8, 2,
                   false, false, true),
      1, TCGEN05_MMA_KIND_I8);
  std::vector<uint32_t> ones_a(64 * 32, 255);
  std::vector<uint32_t> ones_b(32 * 8, 255);
  std::vector<uint32_t> d(64 * 8, static_cast<uint32_t>(INT32_MAX - 10));
  out = tcgen05_mma_i8_compute_words(sat, ones_a, ones_b, d, true);
  for (uint32_t word : out)
    EXPECT_EQ(static_cast<int32_t>(word), INT32_MAX);
}

TEST(Tcgen05NarrowComputeTest, Mxf4nvf4Ue4m3Block16) {
  auto desc = tcgen05_decode_block_scaled_mma_descriptor(
      block_idesc(8, TCGEN05_MXF4_FORMAT_E2M1, TCGEN05_MXF4_FORMAT_E2M1,
                  TCGEN05_SCALE_FORMAT_UE4M3),
      1, TCGEN05_MMA_KIND_MXF4NVF4,
      TCGEN05_SCALE_QUALIFIER_VEC_4X);
  // A all E2M1 1.0 (0x2), B all E2M1 0.5 (0x1).
  std::vector<uint32_t> a(128 * 64, 0x2);
  std::vector<uint32_t> b(64 * 8, 0x1);
  // A scales per 16-K chunk: 1, 2, 4, 8 (UE4M3 0x38/0x40/0x48/0x50);
  // B scales all 1.  Sum = 16*0.5*(1+2+4+8) = 120.
  std::vector<uint8_t> scale_a(128 * 4);
  for (uint32_t row = 0; row < 128; ++row) {
    scale_a[row * 4 + 0] = 0x38;
    scale_a[row * 4 + 1] = 0x40;
    scale_a[row * 4 + 2] = 0x48;
    scale_a[row * 4 + 3] = 0x50;
  }
  std::vector<uint8_t> scale_b(4 * 8, 0x38);
  auto out = tcgen05_mma_block_scaled_compute_words(desc, 4, a, b, scale_a,
                                                    scale_b, {}, false);
  ASSERT_EQ(out.size(), 128u * 8u);
  for (uint32_t word : out)
    EXPECT_FLOAT_EQ(word_f32(word), 120.0f);
}

TEST(Tcgen05NarrowComputeTest, Mxf8f6f4Ue8m0) {
  auto desc = tcgen05_decode_block_scaled_mma_descriptor(
      block_idesc(8, TCGEN05_NARROW_FORMAT_E4M3, TCGEN05_NARROW_FORMAT_E4M3,
                  TCGEN05_SCALE_FORMAT_UE8M0),
      1, TCGEN05_MMA_KIND_MXF8F6F4,
      TCGEN05_SCALE_QUALIFIER_VEC_1X);
  std::vector<uint32_t> a(128 * 32, 0x38); // 1.0
  std::vector<uint32_t> b(32 * 8, 0x38);   // 1.0
  std::vector<uint8_t> scale_a(128, 128);  // 2.0
  std::vector<uint8_t> scale_b(8, 126);    // 0.5
  auto out = tcgen05_mma_block_scaled_compute_words(desc, 1, a, b, scale_a,
                                                    scale_b, {}, false);
  for (uint32_t word : out)
    EXPECT_FLOAT_EQ(word_f32(word), 32.0f);
}

TEST(Tcgen05ScaleTmemTest, LayoutAndScaleFactorId) {
  tcgen05_tmem_manager_t manager;
  uint32_t base = manager.alloc(kScope, 64);
  // Write the 32-lane x 4-column scale tile for 128 rows: row r word
  // bytes are {r, r+1, r+2, r+3} truncated to bytes.
  std::vector<uint32_t> tile(32 * 4, 0);
  for (uint32_t lane = 0; lane < 32; ++lane) {
    for (uint32_t col = 0; col < 4; ++col) {
      uint32_t row = col * 32 + lane;
      tile[lane * 4 + col] = (row & 0xff) | (((row + 1) & 0xff) << 8) |
                             (((row + 2) & 0xff) << 16) |
                             (((row + 3) & 0xff) << 24);
    }
  }
  manager.write_matrix_words(kScope, base, tile, 32, 4);

  auto scales = manager.read_scale_matrix(kScope, base, 128, 4, 0);
  ASSERT_EQ(scales.size(), 128u * 4u);
  for (uint32_t row = 0; row < 128; ++row)
    for (uint32_t i = 0; i < 4; ++i)
      EXPECT_EQ(scales[row * 4 + i], static_cast<uint8_t>(row + i));

  // scale_vec::2X with ID 2 selects the upper half of each word.
  auto upper = manager.read_scale_matrix(kScope, base, 128, 2, 2);
  for (uint32_t row = 0; row < 128; ++row) {
    EXPECT_EQ(upper[row * 2 + 0], static_cast<uint8_t>(row + 2));
    EXPECT_EQ(upper[row * 2 + 1], static_cast<uint8_t>(row + 3));
  }
}

TEST(Tcgen05SharedLayoutTest, KMajorChunkAddress) {
  tcgen05_shared_descriptor_t desc{};
  desc.start_address = 0x1000;
  desc.leading_dimension_byte_offset = 128;
  desc.stride_dimension_byte_offset = 512;
  desc.swizzle_mode = 0;
  // Core-matrix: row 9, K byte 32 -> group 1, chunk 2, lane row 1.
  EXPECT_EQ(tcgen05_shared_k_major_chunk_address(desc, 9, 32, 64),
            0x1000u + 512 + 256 + 16);
  EXPECT_EQ(tcgen05_shared_k_major_chunk_address(desc, 0, 0, 64), 0x1000u);

  desc.swizzle_mode = 2; // 128B
  desc.leading_dimension_byte_offset = 0;
  desc.stride_dimension_byte_offset = 0;
  // Row 3 XORs chunk index with 3: chunk 5 lands at chunk 6.
  EXPECT_EQ(tcgen05_shared_k_major_chunk_address(desc, 3, 5 * 16, 128),
            0x1000u + 3 * 128 + 6 * 16);
  // Second atom along K advances by one atom (default LBO).
  EXPECT_EQ(tcgen05_shared_k_major_chunk_address(desc, 0, 8 * 16, 256),
            0x1000u + 1024);
}

TEST(Tcgen05Mxf4K96Test, DescriptorAndScaleVecResolution) {
  // .block32 at K=96 is 3X; any scale-factor ID 0-3 is legal.
  for (uint8_t id = 0; id < 4; ++id) {
    auto desc = tcgen05_decode_block_scaled_mma_descriptor(
        block_idesc(64, TCGEN05_MXF4_FORMAT_E2M1, TCGEN05_MXF4_FORMAT_E2M1,
                    TCGEN05_SCALE_FORMAT_UE8M0, id, id, true),
        1, TCGEN05_MMA_KIND_MXF4, TCGEN05_SCALE_QUALIFIER_BLOCK32, 103);
    EXPECT_EQ(desc.k, 96u);
    EXPECT_EQ(desc.scale_vec, 3u);
  }
  // .block16 at K=96 is 6X (mxf4nvf4, UE4M3), IDs 0 or 2.
  auto nvf4 = tcgen05_decode_block_scaled_mma_descriptor(
      block_idesc(64, TCGEN05_MXF4_FORMAT_E2M1, TCGEN05_MXF4_FORMAT_E2M1,
                  TCGEN05_SCALE_FORMAT_UE4M3, 2, 0, true),
      1, TCGEN05_MMA_KIND_MXF4NVF4, TCGEN05_SCALE_QUALIFIER_BLOCK16, 107);
  EXPECT_EQ(nvf4.k, 96u);
  EXPECT_EQ(nvf4.scale_vec, 6u);
  // .scale_vec counts stay 2/4 at K=96 (48/24 K per scale factor).
  auto vec2 = tcgen05_decode_block_scaled_mma_descriptor(
      block_idesc(64, TCGEN05_MXF4_FORMAT_E2M1, TCGEN05_MXF4_FORMAT_E2M1,
                  TCGEN05_SCALE_FORMAT_UE8M0, 0, 0, true),
      1, TCGEN05_MMA_KIND_MXF4, TCGEN05_SCALE_QUALIFIER_VEC_2X, 103);
  EXPECT_EQ(vec2.scale_vec, 2u);
  auto vec4 = tcgen05_decode_block_scaled_mma_descriptor(
      block_idesc(64, TCGEN05_MXF4_FORMAT_E2M1, TCGEN05_MXF4_FORMAT_E2M1,
                  TCGEN05_SCALE_FORMAT_UE4M3, 0, 0, true),
      1, TCGEN05_MMA_KIND_MXF4NVF4, TCGEN05_SCALE_QUALIFIER_VEC_4X, 103);
  EXPECT_EQ(vec4.scale_vec, 4u);
  // K=64 regressions: block32 -> 2X, block16 -> 4X.
  auto k64 = tcgen05_decode_block_scaled_mma_descriptor(
      block_idesc(64, TCGEN05_MXF4_FORMAT_E2M1, TCGEN05_MXF4_FORMAT_E2M1,
                  TCGEN05_SCALE_FORMAT_UE8M0),
      1, TCGEN05_MMA_KIND_MXF4, TCGEN05_SCALE_QUALIFIER_BLOCK32, 100);
  EXPECT_EQ(k64.k, 64u);
  EXPECT_EQ(k64.scale_vec, 2u);
}

TEST(Tcgen05Mxf4K96Test, RejectedOnSm100AndIllegalForms) {
  // K=96 does not exist on sm_100a (B200): explicit rejection, and
  // the default compute capability is 100 so it cannot slip through.
  EXPECT_DEATH(tcgen05_decode_block_scaled_mma_descriptor(
                   block_idesc(64, TCGEN05_MXF4_FORMAT_E2M1,
                               TCGEN05_MXF4_FORMAT_E2M1,
                               TCGEN05_SCALE_FORMAT_UE8M0, 0, 0, true),
                   1, TCGEN05_MMA_KIND_MXF4,
                   TCGEN05_SCALE_QUALIFIER_BLOCK32, 100),
               "sm_103a/sm_107a");
  EXPECT_DEATH(tcgen05_decode_block_scaled_mma_descriptor(
                   block_idesc(64, TCGEN05_MXF4_FORMAT_E2M1,
                               TCGEN05_MXF4_FORMAT_E2M1,
                               TCGEN05_SCALE_FORMAT_UE8M0, 0, 0, true),
                   1, TCGEN05_MMA_KIND_MXF4,
                   TCGEN05_SCALE_QUALIFIER_BLOCK32),
               "sm_103a/sm_107a");
  // mxf4 never transposes.
  EXPECT_DEATH(tcgen05_decode_block_scaled_mma_descriptor(
                   block_idesc(64, TCGEN05_MXF4_FORMAT_E2M1,
                               TCGEN05_MXF4_FORMAT_E2M1,
                               TCGEN05_SCALE_FORMAT_UE8M0, 0, 0, false,
                               true),
                   1, TCGEN05_MMA_KIND_MXF4,
                   TCGEN05_SCALE_QUALIFIER_BLOCK32, 103),
               "K-major only");
  // .block16 is mxf4nvf4-only; UE4M3 needs a 16-element-block form.
  EXPECT_DEATH(tcgen05_decode_block_scaled_mma_descriptor(
                   block_idesc(64, TCGEN05_MXF4_FORMAT_E2M1,
                               TCGEN05_MXF4_FORMAT_E2M1,
                               TCGEN05_SCALE_FORMAT_UE8M0, 0, 0, true),
                   1, TCGEN05_MMA_KIND_MXF4,
                   TCGEN05_SCALE_QUALIFIER_BLOCK16, 103),
               "block16");
  EXPECT_DEATH(tcgen05_decode_block_scaled_mma_descriptor(
                   block_idesc(64, TCGEN05_MXF4_FORMAT_E2M1,
                               TCGEN05_MXF4_FORMAT_E2M1,
                               TCGEN05_SCALE_FORMAT_UE4M3, 0, 0, true),
                   1, TCGEN05_MMA_KIND_MXF4NVF4,
                   TCGEN05_SCALE_QUALIFIER_BLOCK32, 103),
               ".*");
  // 6X scale-factor ID must be 0 or 2.
  EXPECT_DEATH(tcgen05_decode_block_scaled_mma_descriptor(
                   block_idesc(64, TCGEN05_MXF4_FORMAT_E2M1,
                               TCGEN05_MXF4_FORMAT_E2M1,
                               TCGEN05_SCALE_FORMAT_UE4M3, 1, 0, true),
                   1, TCGEN05_MMA_KIND_MXF4NVF4,
                   TCGEN05_SCALE_QUALIFIER_BLOCK16, 103),
               "0 or 2");
}

TEST(Tcgen05Mxf4K96Test, ComputeChunkBoundaries) {
  // A all E2M1 1.0, B all E2M1 0.5; distinct per-chunk A scales
  // prove each chunk boundary (32/16/48/24 K per scale factor).
  std::vector<uint32_t> a(128 * 96, 0x2);
  std::vector<uint32_t> b(96 * 8, 0x1);
  auto run = [&](tcgen05_mma_kind_t kind, tcgen05_scale_qualifier_t qual,
                 uint8_t scale_format, const std::vector<uint8_t> &sa_row,
                 uint8_t sb_byte, float expected) {
    auto desc = tcgen05_decode_block_scaled_mma_descriptor(
        block_idesc(8, TCGEN05_MXF4_FORMAT_E2M1, TCGEN05_MXF4_FORMAT_E2M1,
                    scale_format, 0, 0, true),
        1, kind, qual, 103);
    const uint32_t vec = desc.scale_vec;
    ASSERT_EQ(sa_row.size(), vec);
    std::vector<uint8_t> scale_a(128 * vec);
    for (uint32_t row = 0; row < 128; ++row)
      for (uint32_t i = 0; i < vec; ++i)
        scale_a[row * vec + i] = sa_row[i];
    std::vector<uint8_t> scale_b(vec * 8, sb_byte);
    auto out = tcgen05_mma_block_scaled_compute_words(desc, vec, a, b,
                                                      scale_a, scale_b, {},
                                                      false);
    for (uint32_t word : out)
      EXPECT_FLOAT_EQ(word_f32(word), expected);
  };
  // block32/3X, UE8M0 scales 1,2,4: 32*0.5*(1+2+4) = 112.
  run(TCGEN05_MMA_KIND_MXF4, TCGEN05_SCALE_QUALIFIER_BLOCK32,
      TCGEN05_SCALE_FORMAT_UE8M0, {127, 128, 129}, 127, 112.0f);
  // block16/6X, UE4M3 scales 1,2,4,8,16,32: 16*0.5*63 = 504.
  run(TCGEN05_MMA_KIND_MXF4NVF4, TCGEN05_SCALE_QUALIFIER_BLOCK16,
      TCGEN05_SCALE_FORMAT_UE4M3, {0x38, 0x40, 0x48, 0x50, 0x58, 0x60},
      0x38, 504.0f);
  // scale_vec::2X at K=96, 48 K/chunk, scales 1,2: 48*0.5*3 = 72.
  run(TCGEN05_MMA_KIND_MXF4, TCGEN05_SCALE_QUALIFIER_VEC_2X,
      TCGEN05_SCALE_FORMAT_UE8M0, {127, 128}, 127, 72.0f);
  // scale_vec::4X at K=96, 24 K/chunk, scales 1,2,4,8: 24*0.5*15.
  run(TCGEN05_MMA_KIND_MXF4NVF4, TCGEN05_SCALE_QUALIFIER_VEC_4X,
      TCGEN05_SCALE_FORMAT_UE4M3, {0x38, 0x40, 0x48, 0x50}, 0x38, 180.0f);
}

TEST(Tcgen05ScaleTmemTest, K96SpillLayout) {
  tcgen05_tmem_manager_t manager;
  uint32_t base = manager.alloc(kScope, 64);
  // Word at (lane, col) has bytes {(col<<2)|0, (col<<2)|1, ...} so a
  // read byte identifies its column and byte position.
  std::vector<uint32_t> tile(32 * 16, 0);
  for (uint32_t lane = 0; lane < 32; ++lane)
    for (uint32_t col = 0; col < 16; ++col) {
      uint32_t word = 0;
      for (uint32_t byte = 0; byte < 4; ++byte)
        word |= ((col << 2) | byte) << (8 * byte);
      tile[lane * 16 + col] = word;
    }
  manager.write_matrix_words(kScope, base, tile, 32, 16);

  // 6X with ID 2 (PTX block16 K=96 figure): row 0 reads bytes 2,3 of
  // column 0 then bytes 0-3 of column 4; row 32 shifts by one group.
  auto six = manager.read_scale_matrix(kScope, base, 128, 6, 2);
  const uint8_t expect_row0[6] = {2, 3, 16, 17, 18, 19};
  const uint8_t expect_row32[6] = {6, 7, 20, 21, 22, 23};
  for (uint32_t i = 0; i < 6; ++i) {
    EXPECT_EQ(six[i], expect_row0[i]);
    EXPECT_EQ(six[32 * 6 + i], expect_row32[i]);
  }
  // 3X with ID 3 spills after the first byte.
  auto three = manager.read_scale_matrix(kScope, base, 128, 3, 3);
  EXPECT_EQ(three[0], 3);
  EXPECT_EQ(three[1], 16);
  EXPECT_EQ(three[2], 17);
  // Rows > 128: group stride 8.  Row 128 is group 4 at column 4
  // (3X/ID0) and spills to column 12 (6X/ID2).
  auto wide3 = manager.read_scale_matrix(kScope, base, 256, 3, 0);
  EXPECT_EQ(wide3[128 * 3 + 0], 16);
  EXPECT_EQ(wide3[224 * 3 + 0], 28);
  auto wide6 = manager.read_scale_matrix(kScope, base, 256, 6, 2);
  EXPECT_EQ(wide6[128 * 6 + 0], 18);
  EXPECT_EQ(wide6[128 * 6 + 2], 48);
}

TEST(Tcgen05MnMajorTest, ChunkAddresses) {
  tcgen05_shared_descriptor_t desc{};
  desc.start_address = 0x1000;
  desc.swizzle_mode = 0;
  // No swizzle, default strides, 128 MN bytes: SBO=128 (one core),
  // LBO=1024 (8 MN groups).  Chunk addresses are 16B-aligned starts.
  EXPECT_EQ(tcgen05_shared_mn_major_chunk_address(desc, 0, 16, 128),
            0x1000u + 128);
  EXPECT_EQ(tcgen05_shared_mn_major_chunk_address(desc, 8, 0, 128),
            0x1000u + 1024);
  EXPECT_EQ(tcgen05_shared_mn_major_chunk_address(desc, 3, 16, 128),
            0x1000u + 128 + 48);
  // Explicit strides: SBO between MN groups, LBO between K groups.
  desc.leading_dimension_byte_offset = 2048;
  desc.stride_dimension_byte_offset = 256;
  EXPECT_EQ(tcgen05_shared_mn_major_chunk_address(desc, 9, 32, 128),
            0x1000u + 2 * 256 + 2048 + 16);

  // 128B swizzle, defaults: atom 1024B, LBO=atom, SBO=atom (one MN
  // atom for 128 MN bytes).  K line 1 XORs chunk 0<->1.
  desc.leading_dimension_byte_offset = 0;
  desc.stride_dimension_byte_offset = 0;
  desc.swizzle_mode = 2;
  EXPECT_EQ(tcgen05_shared_mn_major_chunk_address(desc, 1, 0, 128),
            0x1000u + 128 + 16);
  EXPECT_EQ(tcgen05_shared_mn_major_chunk_address(desc, 1, 16, 128),
            0x1000u + 128);
  EXPECT_EQ(tcgen05_shared_mn_major_chunk_address(desc, 8, 0, 128),
            0x1000u + 1024);
  EXPECT_EQ(tcgen05_shared_mn_major_chunk_address(desc, 0, 128, 256),
            0x1000u + 1024);
  // 32B swizzle: K line 4 flips the single chunk bit.
  desc.swizzle_mode = 6;
  EXPECT_EQ(tcgen05_shared_mn_major_chunk_address(desc, 4, 0, 64),
            0x1000u + 128 + 16);
  EXPECT_EQ(tcgen05_shared_mn_major_chunk_address(desc, 0, 32, 64),
            0x1000u + 256);
  // 64B swizzle: K line 2 XORs chunk bits with 1.
  desc.swizzle_mode = 4;
  EXPECT_EQ(tcgen05_shared_mn_major_chunk_address(desc, 2, 0, 64),
            0x1000u + 128 + 16);
  EXPECT_EQ(tcgen05_shared_mn_major_chunk_address(desc, 2, 16, 64),
            0x1000u + 128);
  // 128B-with-32B-atomicity is tf32-only; rejected for narrow MN.
  desc.swizzle_mode = 1;
  EXPECT_DEATH(tcgen05_shared_mn_major_chunk_address(desc, 0, 0, 128),
               "tf32");
  EXPECT_DEATH(tcgen05_shared_k_major_chunk_address(desc, 0, 0, 32),
               "tf32");
  // Non-period-aligned start keeps its swizzle phase (address-based
  // pattern, as in the wgmma model): start 0x1080 is K line 1 of the
  // 128B period, so chunk 0 lands one chunk later.
  desc.swizzle_mode = 2;
  desc.start_address = 0x1080;
  EXPECT_EQ(tcgen05_shared_mn_major_chunk_address(desc, 0, 0, 128),
            0x1090u);
  EXPECT_EQ(tcgen05_shared_k_major_chunk_address(desc, 0, 0, 128),
            0x1090u);
}

TEST(Tcgen05MnMajorTest, TransposeLegality) {
  // 8-bit transpose A and B decode; transpose-B N=16 step 16 (cta1).
  auto desc = tcgen05_decode_narrow_mma_descriptor(
      narrow_idesc(64, 16, TCGEN05_NARROW_FORMAT_E4M3,
                   TCGEN05_NARROW_FORMAT_E5M2, 1, false, true, false, true),
      1, TCGEN05_MMA_KIND_F8F6F4);
  EXPECT_TRUE(desc.transpose_a);
  EXPECT_TRUE(desc.transpose_b);
  // Sub-byte transpose is illegal, both operands, both kinds.
  EXPECT_DEATH(tcgen05_decode_narrow_mma_descriptor(
                   narrow_idesc(64, 16, TCGEN05_NARROW_FORMAT_E2M1,
                                TCGEN05_NARROW_FORMAT_E4M3, 1, false, false,
                                false, true),
                   1, TCGEN05_MMA_KIND_F8F6F4),
               "K-major only");
  EXPECT_DEATH(tcgen05_decode_block_scaled_mma_descriptor(
                   block_idesc(16, TCGEN05_NARROW_FORMAT_E4M3,
                               TCGEN05_NARROW_FORMAT_E2M3,
                               TCGEN05_SCALE_FORMAT_UE8M0, 0, 0, false,
                               false, true),
                   1, TCGEN05_MMA_KIND_MXF8F6F4,
                   TCGEN05_SCALE_QUALIFIER_BLOCK32, 100),
               "K-major only");
  // Transpose-B N=8 illegal for 8-bit B; cta_group::2 needs step 32.
  EXPECT_DEATH(tcgen05_decode_narrow_mma_descriptor(
                   narrow_idesc(64, 8, TCGEN05_NARROW_FORMAT_E4M3,
                                TCGEN05_NARROW_FORMAT_E4M3, 1, false, true),
                   1, TCGEN05_MMA_KIND_F8F6F4),
               "transpose B");
  EXPECT_DEATH(tcgen05_decode_narrow_mma_descriptor(
                   narrow_idesc(64, 16, TCGEN05_I8_FORMAT_S8,
                                TCGEN05_I8_FORMAT_S8, 2, false, true),
                   2, TCGEN05_MMA_KIND_I8),
               "transpose B");
  // i8 N steps: 8 to 32, then 16.
  EXPECT_DEATH(tcgen05_decode_narrow_mma_descriptor(
                   narrow_idesc(64, 40, TCGEN05_I8_FORMAT_S8,
                                TCGEN05_I8_FORMAT_S8, 2),
                   1, TCGEN05_MMA_KIND_I8),
               "i8");
}

TEST(Tcgen05MnMajorTest, TransposedComputeOrientation) {
  auto desc = tcgen05_decode_narrow_mma_descriptor(
      narrow_idesc(64, 16, TCGEN05_NARROW_FORMAT_E4M3,
                   TCGEN05_NARROW_FORMAT_E4M3, 1, false, true, false, true),
      1, TCGEN05_MMA_KIND_F8F6F4);
  // A stored k x m, B stored n x k.  Only A[k=0][row=0]=1 and
  // B[col=0][k=0]=2 are nonzero, so only D[0][0]=2.
  std::vector<uint32_t> a(32 * 64, 0);
  std::vector<uint32_t> b(16 * 32, 0);
  a[0 * 64 + 0] = 0x38;
  b[0 * 32 + 0] = 0x40;
  auto out = tcgen05_mma_f8f6f4_compute_words(desc, a, b, {}, false);
  EXPECT_FLOAT_EQ(word_f32(out[0]), 2.0f);
  for (uint32_t i = 1; i < out.size(); ++i)
    EXPECT_FLOAT_EQ(word_f32(out[i]), 0.0f);
}

TEST(Tcgen05TmemATest, UnpackNarrowWords) {
  // mxf4 K=96 A in TMEM: 48 packed bytes = 12 words, low nibble
  // first.
  auto desc = tcgen05_decode_block_scaled_mma_descriptor(
      block_idesc(8, TCGEN05_MXF4_FORMAT_E2M1, TCGEN05_MXF4_FORMAT_E2M1,
                  TCGEN05_SCALE_FORMAT_UE8M0, 0, 0, true),
      1, TCGEN05_MMA_KIND_MXF4, TCGEN05_SCALE_QUALIFIER_BLOCK32, 103);
  std::vector<uint32_t> words(128 * 12, 0);
  words[0] = 0x00004321; // bytes 21 43 00 00 -> elements 1,2,3,4
  words[11] = 0x50000000; // last byte 0x50 -> elements 0 (k=94), 5
  auto values = tcgen05_unpack_tmem_narrow_words(desc, words, 12);
  EXPECT_EQ(values[0], 1u);
  EXPECT_EQ(values[1], 2u);
  EXPECT_EQ(values[2], 3u);
  EXPECT_EQ(values[3], 4u);
  EXPECT_EQ(values[94], 0u);
  EXPECT_EQ(values[95], 5u);
  // f8f6f4 container form: one byte per element, low bits used.
  auto f8 = tcgen05_decode_narrow_mma_descriptor(
      narrow_idesc(64, 8, TCGEN05_NARROW_FORMAT_E2M1,
                   TCGEN05_NARROW_FORMAT_E4M3, 1),
      1, TCGEN05_MMA_KIND_F8F6F4);
  std::vector<uint32_t> f8_words(64 * 8, 0);
  f8_words[0] = 0x0a020100;
  auto f8_values = tcgen05_unpack_tmem_narrow_words(f8, f8_words, 8);
  EXPECT_EQ(f8_values[0], 0u);
  EXPECT_EQ(f8_values[1], 1u);
  EXPECT_EQ(f8_values[2], 2u);
  EXPECT_EQ(f8_values[3], 0xau);
}
