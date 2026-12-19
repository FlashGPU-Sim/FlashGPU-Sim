// Unit coverage for sparse narrow + sparse block-scaled
// tcgen05.mma.sp (.kind::f8f6f4, .kind::i8, .kind::mxf8f6f4,
// .kind::mxf4, .kind::mxf4nvf4): descriptor decode (K doubling,
// selector rules, shapes incl. block-scaled cta_group::2 M=256-only
// sparse), 2:4 and 4:8-in-pairs metadata indices, the 16-chunk
// sp-meta TMEM layout, sparse expansion differentials against the
// dense compute, and sparse scale-factor chunking.

#include <gtest/gtest.h>

#include "gpgpu-sim/flash/tcgen05.h"

#include <cmath>
#include <set>
#include <tuple>
#include <vector>

using namespace flash_gpgpu_sim;

namespace {

// Non-block idesc (Table 42): selector, sparse, saturate, d_type,
// a_type, b_type, negate, transpose, N, M.
uint32_t narrow_idesc(uint32_t m, uint32_t n, uint8_t a_type, uint8_t b_type,
                      uint8_t d_type, bool sparse = false,
                      uint8_t selector = 0, bool saturate = false,
                      bool negate_a = false, bool transpose_a = false,
                      bool transpose_b = false) {
  return selector | (static_cast<uint32_t>(sparse) << 2) |
         (static_cast<uint32_t>(saturate) << 3) |
         (static_cast<uint32_t>(d_type) << 4) |
         (static_cast<uint32_t>(a_type) << 7) |
         (static_cast<uint32_t>(b_type) << 10) |
         (static_cast<uint32_t>(negate_a) << 13) |
         (static_cast<uint32_t>(transpose_a) << 15) |
         (static_cast<uint32_t>(transpose_b) << 16) | ((n >> 3) << 17) |
         ((m >> 4) << 24);
}

// Block-scaled idesc (Tables 43/44): sparse, B scale id, a_type,
// b_type, negate, transpose, N, scale format, M>>7, A scale id.
uint32_t block_idesc(uint32_t m, uint32_t n, uint8_t a_type, uint8_t b_type,
                     uint8_t scale_format, bool sparse = false,
                     uint8_t a_scale_id = 0, uint8_t b_scale_id = 0,
                     bool transpose_a = false) {
  return (static_cast<uint32_t>(sparse) << 2) |
         (static_cast<uint32_t>(b_scale_id) << 4) |
         (static_cast<uint32_t>(a_type) << 7) |
         (static_cast<uint32_t>(b_type) << 10) |
         (static_cast<uint32_t>(transpose_a) << 15) | ((n >> 3) << 17) |
         (static_cast<uint32_t>(scale_format) << 23) |
         ((m >> 7) << 27) | (static_cast<uint32_t>(a_scale_id) << 29);
}

const uint32_t kIndices[7] = {0x4, 0x8, 0xc, 0x9, 0xd, 0x6, 0xe};

std::vector<uint32_t> meta_for(uint32_t rows, uint32_t seed) {
  std::vector<uint32_t> meta(rows * 16);
  for (uint32_t row = 0; row < rows; ++row)
    for (uint32_t chunk = 0; chunk < 16; ++chunk)
      meta[row * 16 + chunk] = kIndices[(row + chunk + seed) % 7];
  return meta;
}

}  // namespace

TEST(Tcgen05SparseNarrowBlockTest, ShapeTable) {
  // f8f6f4: cta1 M64/128 N step 8, cta2 M128/256 N step 16.
  EXPECT_EQ(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_F8F6F4, 1, true, 64, 8),
            "");
  EXPECT_EQ(
      tcgen05_mma_shape_error(TCGEN05_MMA_KIND_F8F6F4, 1, true, 128, 24), "");
  EXPECT_EQ(
      tcgen05_mma_shape_error(TCGEN05_MMA_KIND_F8F6F4, 2, true, 128, 16), "");
  EXPECT_NE(
      tcgen05_mma_shape_error(TCGEN05_MMA_KIND_F8F6F4, 2, true, 256, 24), "");
  EXPECT_NE(
      tcgen05_mma_shape_error(TCGEN05_MMA_KIND_F8F6F4, 1, true, 256, 32), "");
  // i8: cta1 N in {8,16,24,32,48,...}, cta2 N step 32.
  EXPECT_EQ(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_I8, 1, true, 64, 24), "");
  EXPECT_NE(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_I8, 1, true, 64, 40), "");
  EXPECT_EQ(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_I8, 2, true, 128, 32),
            "");
  EXPECT_NE(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_I8, 2, true, 256, 16),
            "");
  // Block-scaled: cta1 M128 only; cta2 sparse M256 only, dense
  // M128/256; N steps 8 / 16.
  for (auto kind : {TCGEN05_MMA_KIND_MXF8F6F4, TCGEN05_MMA_KIND_MXF4,
                    TCGEN05_MMA_KIND_MXF4NVF4}) {
    EXPECT_EQ(tcgen05_mma_shape_error(kind, 1, true, 128, 8), "");
    EXPECT_NE(tcgen05_mma_shape_error(kind, 1, true, 64, 32), "");
    EXPECT_EQ(tcgen05_mma_shape_error(kind, 2, true, 256, 16), "");
    EXPECT_NE(tcgen05_mma_shape_error(kind, 2, true, 128, 32), "");
    EXPECT_EQ(tcgen05_mma_shape_error(kind, 2, false, 128, 16), "");
    EXPECT_NE(tcgen05_mma_shape_error(kind, 2, false, 256, 24), "");
  }
}

TEST(Tcgen05SparseNarrowBlockTest, DecodeSparseNarrow) {
  auto f8 = tcgen05_decode_narrow_mma_descriptor(
      narrow_idesc(64, 24, TCGEN05_NARROW_FORMAT_E4M3,
                   TCGEN05_NARROW_FORMAT_E2M1, 0, /*sparse=*/true),
      1, TCGEN05_MMA_KIND_F8F6F4, /*sparse=*/true);
  EXPECT_EQ(f8.k, 64u);  // logical K doubles
  EXPECT_EQ(f8.d_type, 0u);  // f16 D is legal for f8f6f4
  EXPECT_TRUE(f8.sparse);
  EXPECT_EQ(tcgen05_mma_layout(f8), TCGEN05_LAYOUT_F);

  auto f8_pair = tcgen05_decode_narrow_mma_descriptor(
      narrow_idesc(128, 16, TCGEN05_NARROW_FORMAT_E5M2,
                   TCGEN05_NARROW_FORMAT_E5M2, 1, true),
      2, TCGEN05_MMA_KIND_F8F6F4, true);
  EXPECT_EQ(f8_pair.cta_group, 2u);
  EXPECT_EQ(tcgen05_mma_layout(f8_pair), TCGEN05_LAYOUT_C);
  EXPECT_EQ(tcgen05_rows_per_cta(f8_pair), 64u);

  auto i8 = tcgen05_decode_narrow_mma_descriptor(
      narrow_idesc(256, 32, TCGEN05_I8_FORMAT_S8, TCGEN05_I8_FORMAT_U8, 2,
                   true, 0, /*saturate=*/true),
      2, TCGEN05_MMA_KIND_I8, true);
  EXPECT_EQ(i8.k, 64u);
  EXPECT_TRUE(i8.saturate);
  EXPECT_EQ(tcgen05_mma_layout(i8), TCGEN05_LAYOUT_A);

  // Selector must be zero for f8f6f4/i8 (only f16/tf32 have one).
  EXPECT_DEATH(tcgen05_decode_narrow_mma_descriptor(
                   narrow_idesc(128, 32, 0, 0, 1, true, /*selector=*/1), 1,
                   TCGEN05_MMA_KIND_F8F6F4, true),
               "sparsity selector must be zero");
  EXPECT_DEATH(tcgen05_decode_narrow_mma_descriptor(
                   narrow_idesc(128, 32, 1, 1, 2, true, /*selector=*/2), 1,
                   TCGEN05_MMA_KIND_I8, true),
               "sparsity selector must be zero");
  // Sparsity bit / .sp qualifier mismatch.
  EXPECT_DEATH(tcgen05_decode_narrow_mma_descriptor(
                   narrow_idesc(128, 32, 0, 0, 1, true), 1,
                   TCGEN05_MMA_KIND_F8F6F4, false),
               "sparsity bit");
  // i8 negate is PTX-illegal; f8f6f4 sub-byte transpose is illegal.
  EXPECT_DEATH(tcgen05_decode_narrow_mma_descriptor(
                   narrow_idesc(128, 32, 1, 1, 2, true, 0, false,
                                /*negate_a=*/true),
                   1, TCGEN05_MMA_KIND_I8, true),
               "negation");
  EXPECT_DEATH(tcgen05_decode_narrow_mma_descriptor(
                   narrow_idesc(128, 32, TCGEN05_NARROW_FORMAT_E2M1, 0, 1,
                                true, 0, false, false,
                                /*transpose_a=*/true),
                   1, TCGEN05_MMA_KIND_F8F6F4, true),
               "8-bit");
  // Illegal format field / D type.
  EXPECT_DEATH(tcgen05_decode_narrow_mma_descriptor(
                   narrow_idesc(128, 32, 2, 0, 1, true), 1,
                   TCGEN05_MMA_KIND_F8F6F4, true),
               "format field");
  EXPECT_DEATH(tcgen05_decode_narrow_mma_descriptor(
                   narrow_idesc(128, 32, 0, 0, 2, true), 1,
                   TCGEN05_MMA_KIND_F8F6F4, true),
               "D type");
}

TEST(Tcgen05SparseNarrowBlockTest, DecodeSparseBlockScaled) {
  auto mxf8 = tcgen05_decode_block_scaled_mma_descriptor(
      block_idesc(128, 32, TCGEN05_NARROW_FORMAT_E4M3,
                  TCGEN05_NARROW_FORMAT_E3M2, TCGEN05_SCALE_FORMAT_UE8M0,
                  /*sparse=*/true, 3, 1),
      1, TCGEN05_MMA_KIND_MXF8F6F4, 1, /*sparse=*/true);
  EXPECT_EQ(mxf8.k, 64u);
  EXPECT_EQ(tcgen05_mma_layout(mxf8), TCGEN05_LAYOUT_D);

  auto mxf4 = tcgen05_decode_block_scaled_mma_descriptor(
      block_idesc(256, 16, TCGEN05_MXF4_FORMAT_E2M1,
                  TCGEN05_MXF4_FORMAT_E2M1, TCGEN05_SCALE_FORMAT_UE8M0, true,
                  2, 0),
      2, TCGEN05_MMA_KIND_MXF4, 2, true);
  EXPECT_EQ(mxf4.k, 128u);
  EXPECT_EQ(tcgen05_mma_layout(mxf4), TCGEN05_LAYOUT_A);
  EXPECT_EQ(tcgen05_rows_per_cta(mxf4), 128u);

  auto nvf4 = tcgen05_decode_block_scaled_mma_descriptor(
      block_idesc(128, 8, TCGEN05_MXF4_FORMAT_E2M1,
                  TCGEN05_MXF4_FORMAT_E2M1, TCGEN05_SCALE_FORMAT_UE4M3, true),
      1, TCGEN05_MMA_KIND_MXF4NVF4, 4, true);
  EXPECT_EQ(nvf4.k, 128u);
  EXPECT_EQ(nvf4.scale_format, TCGEN05_SCALE_FORMAT_UE4M3);

  // Sparse block-scaled cta_group::2 M=128 is PTX-illegal.
  EXPECT_DEATH(tcgen05_decode_block_scaled_mma_descriptor(
                   block_idesc(128, 32, 1, 1, TCGEN05_SCALE_FORMAT_UE8M0,
                               true),
                   2, TCGEN05_MMA_KIND_MXF4, 2, true),
               "M=256");
  // Reserved selector bits 0-1 (mx kinds have no selector).
  EXPECT_DEATH(tcgen05_decode_block_scaled_mma_descriptor(
                   block_idesc(128, 32, 0, 0, TCGEN05_SCALE_FORMAT_UE8M0,
                               true) |
                       1u,
                   1, TCGEN05_MMA_KIND_MXF8F6F4, 1, true),
               "reserved bits 0-1");
  // Wrong scale_vec / scale format combinations.
  EXPECT_DEATH(tcgen05_decode_block_scaled_mma_descriptor(
                   block_idesc(128, 32, 0, 0, TCGEN05_SCALE_FORMAT_UE8M0,
                               true),
                   1, TCGEN05_MMA_KIND_MXF8F6F4, 2, true),
               "scale_vec::1X");
  EXPECT_DEATH(tcgen05_decode_block_scaled_mma_descriptor(
                   block_idesc(128, 32, 1, 1, TCGEN05_SCALE_FORMAT_UE4M3,
                               true),
                   1, TCGEN05_MMA_KIND_MXF4NVF4, 2, true),
               "UE4M3");
  // mxf4 transpose never; K=96 bit rejected, not truncated.
  EXPECT_DEATH(tcgen05_decode_block_scaled_mma_descriptor(
                   block_idesc(128, 32, 1, 1, TCGEN05_SCALE_FORMAT_UE8M0,
                               true, 0, 0, /*transpose_a=*/true),
                   1, TCGEN05_MMA_KIND_MXF4, 2, true),
               "K-major only");
  EXPECT_DEATH(tcgen05_decode_block_scaled_mma_descriptor(
                   block_idesc(128, 32, 1, 1, TCGEN05_SCALE_FORMAT_UE8M0,
                               true) |
                       (1u << 31),
                   1, TCGEN05_MMA_KIND_MXF4, 2, true),
               "K=96");
  // Scale-factor ID alignment.
  EXPECT_DEATH(tcgen05_decode_block_scaled_mma_descriptor(
                   block_idesc(128, 32, 1, 1, TCGEN05_SCALE_FORMAT_UE8M0,
                               true, /*a_scale_id=*/1),
                   1, TCGEN05_MMA_KIND_MXF4, 2, true),
               "scale-factor ID");
}

TEST(Tcgen05SparseNarrowBlockTest, IndexPositions) {
  uint32_t pos[4];
  // 2:4 kinds share the f16 index set.
  for (auto kind : {TCGEN05_MMA_KIND_F8F6F4, TCGEN05_MMA_KIND_I8,
                    TCGEN05_MMA_KIND_MXF8F6F4}) {
    EXPECT_EQ(tcgen05_sparse_index_positions(kind, 0xc, pos), 2u);
    EXPECT_EQ(pos[0], 0u);
    EXPECT_EQ(pos[1], 3u);
    EXPECT_EQ(tcgen05_sparse_index_positions(kind, 0x6, pos), 2u);
    EXPECT_EQ(pos[0], 2u);
    EXPECT_EQ(pos[1], 1u);
    EXPECT_DEATH(tcgen05_sparse_index_positions(kind, 0x0, pos),
                 "meaningful");
    EXPECT_DEATH(tcgen05_sparse_index_positions(kind, 0xa, pos),
                 "meaningful");
  }
  // mxf4 4:8 in pairs: pair positions expand to 2p, 2p+1.
  for (auto kind : {TCGEN05_MMA_KIND_MXF4, TCGEN05_MMA_KIND_MXF4NVF4}) {
    EXPECT_EQ(tcgen05_sparse_index_positions(kind, 0x4, pos), 4u);
    EXPECT_EQ(pos[0], 0u);
    EXPECT_EQ(pos[1], 1u);
    EXPECT_EQ(pos[2], 2u);
    EXPECT_EQ(pos[3], 3u);
    EXPECT_EQ(tcgen05_sparse_index_positions(kind, 0xe, pos), 4u);
    EXPECT_EQ(pos[0], 4u);
    EXPECT_EQ(pos[1], 5u);
    EXPECT_EQ(pos[2], 6u);
    EXPECT_EQ(pos[3], 7u);
    // 0x6: packed pair order is reversed ({1,2} pairs, second first).
    EXPECT_EQ(tcgen05_sparse_index_positions(kind, 0x6, pos), 4u);
    EXPECT_EQ(pos[0], 4u);
    EXPECT_EQ(pos[1], 5u);
    EXPECT_EQ(pos[2], 2u);
    EXPECT_EQ(pos[3], 3u);
    EXPECT_DEATH(tcgen05_sparse_index_positions(kind, 0xf, pos),
                 "meaningful");
  }
}

TEST(Tcgen05SparseNarrowBlockTest, MetaLayout16Chunks) {
  // Chunks 8-15 land in the next TMEM column, same lane/bit pattern.
  auto c0 = tcgen05_sparse_meta_cell(TCGEN05_LAYOUT_D, 0, 0, 5, 3);
  auto c8 = tcgen05_sparse_meta_cell(TCGEN05_LAYOUT_D, 0, 0, 5, 11);
  EXPECT_EQ(c0.lane, c8.lane);
  EXPECT_EQ(c0.bit_offset, c8.bit_offset);
  EXPECT_EQ(c0.column, 0u);
  EXPECT_EQ(c8.column, 1u);

  // Every (row, chunk) of a CTA half maps to a distinct
  // (lane, column, bit_offset) in each sparse layout, covering
  // exactly rows*16 indices in 2 TMEM columns.
  struct Case {
    tcgen05_layout_t layout;
    uint32_t rows;
    uint32_t alignment;
  };
  for (Case c : {Case{TCGEN05_LAYOUT_D, 128, 0}, Case{TCGEN05_LAYOUT_A, 128, 0},
                 Case{TCGEN05_LAYOUT_F, 64, 0}, Case{TCGEN05_LAYOUT_F, 64, 16},
                 Case{TCGEN05_LAYOUT_C, 64, 0}, Case{TCGEN05_LAYOUT_C, 64, 16}}) {
    std::set<std::tuple<uint32_t, uint32_t, uint32_t>> seen;
    for (uint32_t row = 0; row < c.rows; ++row)
      for (uint32_t chunk = 0; chunk < 16; ++chunk) {
        auto cell = tcgen05_sparse_meta_cell(c.layout, c.alignment, 0, row,
                                             chunk);
        EXPECT_LT(cell.lane, 128u);
        EXPECT_LT(cell.column, 2u);
        EXPECT_TRUE(
            seen.emplace(cell.lane, cell.column, cell.bit_offset).second)
            << "layout=" << c.layout << " row=" << row << " chunk=" << chunk;
      }
    EXPECT_EQ(seen.size(), static_cast<size_t>(c.rows) * 16);
  }
}

// Differential: sparse expansion + compute equals dense compute on
// the explicitly zero-filled A, for each sparse narrow/block kind.
TEST(Tcgen05SparseNarrowBlockTest, SparseF8f6f4MatchesDense) {
  auto desc = tcgen05_decode_narrow_mma_descriptor(
      narrow_idesc(64, 16, TCGEN05_NARROW_FORMAT_E4M3,
                   TCGEN05_NARROW_FORMAT_E4M3, 1, true),
      1, TCGEN05_MMA_KIND_F8F6F4, true);
  std::vector<uint32_t> packed(64 * 32);
  for (uint32_t i = 0; i < packed.size(); ++i)
    packed[i] = 0x30 + (i % 9);  // E4M3 values around 0.5..1.25
  std::vector<uint32_t> b(64 * 16, 0x38);  // 1.0
  auto meta = meta_for(64, 1);
  auto dense_a = tcgen05_expand_sparse_a_narrow(desc, packed, meta);
  // Exactly half of A is stored; the rest is zero-filled.
  uint32_t nonzero = 0;
  for (uint32_t v : dense_a) nonzero += v != 0;
  EXPECT_EQ(nonzero, 64u * 32u);
  auto out = tcgen05_mma_f8f6f4_compute_words(desc, dense_a, b, {}, false);
  for (uint32_t row = 0; row < 64; ++row) {
    float expected = 0;
    for (uint32_t k = 0; k < 64; ++k)
      expected += tcgen05_narrow_to_f32(TCGEN05_NARROW_FORMAT_E4M3,
                                        dense_a[row * 64 + k]);
    for (uint32_t col = 0; col < 16; ++col)
      EXPECT_FLOAT_EQ(tcgen05_bits_to_f32(out[row * 16 + col]), expected);
  }

  // f16 D: input read from the low half, output packed to f16.
  auto desc_f16d = tcgen05_decode_narrow_mma_descriptor(
      narrow_idesc(64, 16, TCGEN05_NARROW_FORMAT_E4M3,
                   TCGEN05_NARROW_FORMAT_E4M3, 0, true),
      1, TCGEN05_MMA_KIND_F8F6F4, true);
  std::vector<uint32_t> d(64 * 16, tcgen05_f32_to_f16(0.5f));
  auto out16 =
      tcgen05_mma_f8f6f4_compute_words(desc_f16d, dense_a, b, d, true);
  for (uint32_t i = 0; i < out.size(); ++i)
    EXPECT_EQ(out16[i],
              tcgen05_f32_to_f16(tcgen05_bits_to_f32(out[i]) + 0.5f));
}

TEST(Tcgen05SparseNarrowBlockTest, SparseI8MatchesDense) {
  auto desc = tcgen05_decode_narrow_mma_descriptor(
      narrow_idesc(128, 32, TCGEN05_I8_FORMAT_S8, TCGEN05_I8_FORMAT_U8, 2,
                   true, 0, /*saturate=*/true),
      1, TCGEN05_MMA_KIND_I8, true);
  std::vector<uint32_t> packed(128 * 32);
  for (uint32_t i = 0; i < packed.size(); ++i)
    packed[i] = (i * 7) & 0xff;
  std::vector<uint32_t> b(64 * 32, 3);
  auto dense_a = tcgen05_expand_sparse_a_narrow(desc, packed, meta_for(128, 2));
  auto out = tcgen05_mma_i8_compute_words(desc, dense_a, b, {}, false);
  for (uint32_t row = 0; row < 128; ++row) {
    int64_t expected = 0;
    for (uint32_t k = 0; k < 64; ++k)
      expected += static_cast<int8_t>(dense_a[row * 64 + k]) * 3;
    for (uint32_t col = 0; col < 32; ++col)
      EXPECT_EQ(static_cast<int32_t>(out[row * 32 + col]),
                static_cast<int32_t>(expected));
  }
}

TEST(Tcgen05SparseNarrowBlockTest, SparseMxf8ScaleCoversSparseK) {
  // scale_vec::1X: one scale per row/column covering all 64 sparse
  // logical K elements (the count does not double with K).
  auto desc = tcgen05_decode_block_scaled_mma_descriptor(
      block_idesc(128, 8, TCGEN05_NARROW_FORMAT_E4M3,
                  TCGEN05_NARROW_FORMAT_E4M3, TCGEN05_SCALE_FORMAT_UE8M0,
                  true),
      1, TCGEN05_MMA_KIND_MXF8F6F4, 1, true);
  std::vector<uint32_t> packed(128 * 32, 0x38);  // 1.0
  std::vector<uint32_t> b(64 * 8, 0x38);         // 1.0
  auto dense_a = tcgen05_expand_sparse_a_narrow(desc, packed, meta_for(128, 0));
  std::vector<uint8_t> scale_a(128, 128);  // 2.0
  std::vector<uint8_t> scale_b(8, 126);    // 0.5
  auto out = tcgen05_mma_block_scaled_compute_words(desc, 1, dense_a, b,
                                                    scale_a, scale_b, {},
                                                    false);
  // 32 stored nonzeros * 1 * 2 * 1 * 0.5 = 32.
  for (uint32_t word : out)
    EXPECT_FLOAT_EQ(tcgen05_bits_to_f32(word), 32.0f);
}

TEST(Tcgen05SparseNarrowBlockTest, SparseMxf4PairsAndScales) {
  auto desc = tcgen05_decode_block_scaled_mma_descriptor(
      block_idesc(256, 16, TCGEN05_MXF4_FORMAT_E2M1,
                  TCGEN05_MXF4_FORMAT_E2M1, TCGEN05_SCALE_FORMAT_UE8M0, true),
      2, TCGEN05_MMA_KIND_MXF4, 2, true);
  // One CTA half: 128 rows, packed K=64, logical K=128.
  tcgen05_mma_descriptor_t half = desc;
  half.m = 128;
  std::vector<uint32_t> packed(128 * 64, 0x2);  // E2M1 1.0
  auto dense_a = tcgen05_expand_sparse_a_narrow(half, packed, meta_for(128, 3));
  uint32_t nonzero = 0;
  for (uint32_t v : dense_a) nonzero += v != 0;
  EXPECT_EQ(nonzero, 128u * 64u);
  // Nonzeros come in adjacent pairs (4:8 in 2-element sub-chunks).
  for (uint32_t row = 0; row < 128; ++row)
    for (uint32_t chunk = 0; chunk < 16; ++chunk) {
      uint32_t pairs = 0;
      for (uint32_t p = 0; p < 4; ++p) {
        bool lo = dense_a[row * 128 + chunk * 8 + 2 * p] != 0;
        bool hi = dense_a[row * 128 + chunk * 8 + 2 * p + 1] != 0;
        EXPECT_EQ(lo, hi);
        pairs += lo;
      }
      EXPECT_EQ(pairs, 2u);
    }
  // scale_vec::2X over sparse K=128: each scale covers 64 logical
  // K.  A scales {1, 2}, B scales {1, 1}: 32 nonzeros per half.
  std::vector<uint32_t> b(128 * 16, 0x2);  // 1.0
  std::vector<uint8_t> scale_a(256 * 2);
  for (uint32_t row = 0; row < 256; ++row) {
    scale_a[row * 2 + 0] = 127;  // 1.0
    scale_a[row * 2 + 1] = 128;  // 2.0
  }
  std::vector<uint8_t> scale_b(2 * 16, 127);
  std::vector<uint32_t> full_a(256 * 128);
  for (uint32_t row = 0; row < 256; ++row)
    for (uint32_t k = 0; k < 128; ++k)
      full_a[row * 128 + k] = dense_a[(row % 128) * 128 + k];
  auto out = tcgen05_mma_block_scaled_compute_words(desc, 2, full_a, b,
                                                    scale_a, scale_b, {},
                                                    false);
  for (uint32_t word : out)
    EXPECT_FLOAT_EQ(tcgen05_bits_to_f32(word), 32.0f + 64.0f);
}

TEST(Tcgen05SparseNarrowBlockTest, SparseNvf4Ue4m3Block16) {
  auto desc = tcgen05_decode_block_scaled_mma_descriptor(
      block_idesc(128, 8, TCGEN05_MXF4_FORMAT_E2M1,
                  TCGEN05_MXF4_FORMAT_E2M1, TCGEN05_SCALE_FORMAT_UE4M3, true),
      1, TCGEN05_MMA_KIND_MXF4NVF4, 4, true);
  std::vector<uint32_t> packed(128 * 64, 0x2);  // 1.0
  auto dense_a = tcgen05_expand_sparse_a_narrow(desc, packed, meta_for(128, 0));
  std::vector<uint32_t> b(128 * 8, 0x1);  // 0.5
  // .block16 over sparse K=128: 4 scales, each covering 32 logical
  // K (16 stored nonzeros): A scales 1,2,4,8; B scales 1.
  std::vector<uint8_t> scale_a(128 * 4);
  for (uint32_t row = 0; row < 128; ++row) {
    scale_a[row * 4 + 0] = 0x38;
    scale_a[row * 4 + 1] = 0x40;
    scale_a[row * 4 + 2] = 0x48;
    scale_a[row * 4 + 3] = 0x50;
  }
  std::vector<uint8_t> scale_b(4 * 8, 0x38);
  auto out = tcgen05_mma_block_scaled_compute_words(desc, 4, dense_a, b,
                                                    scale_a, scale_b, {},
                                                    false);
  for (uint32_t word : out)
    EXPECT_FLOAT_EQ(tcgen05_bits_to_f32(word), 16 * 0.5f * (1 + 2 + 4 + 8));
}
