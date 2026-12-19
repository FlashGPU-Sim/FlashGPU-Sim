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
                      bool transpose_b = false, bool saturate = false) {
  return (static_cast<uint32_t>(saturate) << 3) |
         (static_cast<uint32_t>(d_type) << 4) |
         (static_cast<uint32_t>(a_type) << 7) |
         (static_cast<uint32_t>(b_type) << 10) |
         (static_cast<uint32_t>(negate_a) << 13) |
         (static_cast<uint32_t>(transpose_b) << 16) | ((n >> 3) << 17) |
         ((m >> 4) << 24);
}

uint32_t block_idesc(uint32_t n, uint8_t a_type, uint8_t b_type,
                     uint8_t scale_format, uint8_t a_scale_id = 0,
                     uint8_t b_scale_id = 0) {
  return (static_cast<uint32_t>(b_scale_id) << 4) |
         (static_cast<uint32_t>(a_type) << 7) |
         (static_cast<uint32_t>(b_type) << 10) | ((n >> 3) << 17) |
         (static_cast<uint32_t>(scale_format) << 23) | (1u << 27) |
         (static_cast<uint32_t>(a_scale_id) << 29);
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
      1, TCGEN05_MMA_KIND_MXF4NVF4, 4);
  EXPECT_EQ(nvf4.m, 128u);
  EXPECT_EQ(nvf4.n, 128u);
  EXPECT_EQ(nvf4.k, 64u);
  EXPECT_EQ(nvf4.scale_format, TCGEN05_SCALE_FORMAT_UE4M3);

  auto mxf4 = tcgen05_decode_block_scaled_mma_descriptor(
      block_idesc(64, TCGEN05_MXF4_FORMAT_E2M1, TCGEN05_MXF4_FORMAT_E2M1,
                  TCGEN05_SCALE_FORMAT_UE8M0, 2, 2),
      1, TCGEN05_MMA_KIND_MXF4, 2);
  EXPECT_EQ(mxf4.a_scale_factor_id, 2);
  EXPECT_EQ(mxf4.b_scale_factor_id, 2);

  auto mxf8 = tcgen05_decode_block_scaled_mma_descriptor(
      block_idesc(32, TCGEN05_NARROW_FORMAT_E4M3, TCGEN05_NARROW_FORMAT_E2M1,
                  TCGEN05_SCALE_FORMAT_UE8M0, 3, 1),
      1, TCGEN05_MMA_KIND_MXF8F6F4, 1);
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
      1, TCGEN05_MMA_KIND_MXF4NVF4, 4);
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
      1, TCGEN05_MMA_KIND_MXF8F6F4, 1);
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
