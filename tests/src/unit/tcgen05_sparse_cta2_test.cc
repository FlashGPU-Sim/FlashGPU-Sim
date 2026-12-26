#include <gtest/gtest.h>

#include "gpgpu-sim/flash/tcgen05.h"

#include <cmath>
#include <set>
#include <utility>
#include <vector>

using namespace flash_gpgpu_sim;

namespace {

uint32_t make_idesc(uint32_t m, uint32_t n, bool sparse = false,
                    uint8_t selector = 0, uint8_t d_type = 1,
                    uint8_t a_type = 0, uint8_t b_type = 0) {
  return selector | (static_cast<uint32_t>(sparse) << 2) |
         (static_cast<uint32_t>(d_type) << 4) |
         (static_cast<uint32_t>(a_type) << 7) |
         (static_cast<uint32_t>(b_type) << 10) | ((n >> 3) << 17) |
         ((m >> 4) << 24);
}

// Deterministic pseudo-random values in [-2, 2] with 1/8 steps, exactly
// representable in f16/bf16/tf32 so differential comparisons are exact.
float pattern_value(uint32_t i) {
  return static_cast<float>(static_cast<int>((i * 37 + 11) % 33) - 16) / 8.0f;
}

}  // namespace

TEST(Tcgen05SparseCta2Test, ShapeTable) {
  // cta_group::1
  EXPECT_EQ(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_F16, 1, false, 64, 8), "");
  EXPECT_EQ(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_TF32, 1, true, 64, 256),
            "");
  EXPECT_EQ(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_F16, 1, false, 64, 24),
            "");
  EXPECT_EQ(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_F16, 1, false, 128, 16),
            "");
  // PTX cta_group::1 N step is 8 at both M=64 and M=128.
  EXPECT_EQ(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_F16, 1, false, 128, 24),
            "");
  EXPECT_NE(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_F16, 1, false, 256, 32),
            "");
  EXPECT_NE(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_F16, 1, false, 32, 64),
            "");
  // cta_group::2
  EXPECT_EQ(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_F16, 2, false, 256, 32),
            "");
  EXPECT_EQ(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_TF32, 2, true, 128, 256),
            "");
  // PTX cta_group::2 N step is 16.
  EXPECT_EQ(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_F16, 2, false, 256, 16),
            "");
  EXPECT_NE(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_F16, 2, false, 256, 24),
            "");
  EXPECT_NE(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_F16, 2, false, 64, 32),
            "");
  EXPECT_NE(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_F16, 3, false, 128, 32),
            "");
}

TEST(Tcgen05SparseCta2Test, DecodeTf32SparseCta2) {
  tcgen05_mma_descriptor_t desc = tcgen05_decode_mma_descriptor(
      make_idesc(256, 64, /*sparse=*/true, /*selector=*/1, /*d_type=*/1,
                 /*a_type=*/2, /*b_type=*/2),
      TCGEN05_MMA_KIND_TF32, /*cta_group=*/2, /*sparse=*/true);
  EXPECT_EQ(desc.m, 256u);
  EXPECT_EQ(desc.n, 64u);
  EXPECT_EQ(desc.k, 16u);
  EXPECT_TRUE(desc.sparse);
  EXPECT_EQ(desc.sparsity_selector, 1u);
  EXPECT_EQ(tcgen05_mma_layout(desc), TCGEN05_LAYOUT_A);
  EXPECT_EQ(tcgen05_rows_per_cta(desc), 128u);
}

TEST(Tcgen05SparseCta2Test, DecodeRejectsIllegal) {
  // Sparsity bit set but no .sp qualifier.
  EXPECT_DEATH(tcgen05_decode_mma_descriptor(make_idesc(128, 32, true),
                                             TCGEN05_MMA_KIND_F16, 1, false),
               "sparsity bit");
  // Selector 2 is not meaningful for f16/tf32.
  EXPECT_DEATH(
      tcgen05_decode_mma_descriptor(make_idesc(128, 32, true, /*selector=*/2),
                                    TCGEN05_MMA_KIND_F16, 1, true),
      "sparsity selector");
  // tf32 with f16 type fields.
  EXPECT_DEATH(tcgen05_decode_mma_descriptor(make_idesc(128, 32),
                                             TCGEN05_MMA_KIND_TF32, 1, false),
               "tf32");
  // Illegal cta_group::2 shape (N step).
  EXPECT_DEATH(tcgen05_decode_mma_descriptor(make_idesc(256, 24),
                                             TCGEN05_MMA_KIND_F16, 2, false),
               "steps of 16");
  // Reserved bit.
  EXPECT_DEATH(tcgen05_decode_mma_descriptor(make_idesc(128, 32) | (1u << 23),
                                             TCGEN05_MMA_KIND_F16, 1, false),
               "reserved bit 23");
}

TEST(Tcgen05SparseCta2Test, SparseIndexPositions) {
  uint32_t pos[2];
  EXPECT_EQ(tcgen05_sparse_index_positions(TCGEN05_MMA_KIND_F16, 0x4, pos), 2u);
  EXPECT_EQ(pos[0], 0u);
  EXPECT_EQ(pos[1], 1u);
  EXPECT_EQ(tcgen05_sparse_index_positions(TCGEN05_MMA_KIND_F16, 0xe, pos), 2u);
  EXPECT_EQ(pos[0], 2u);
  EXPECT_EQ(pos[1], 3u);
  EXPECT_EQ(tcgen05_sparse_index_positions(TCGEN05_MMA_KIND_F16, 0x6, pos), 2u);
  EXPECT_EQ(pos[0], 2u);
  EXPECT_EQ(pos[1], 1u);
  EXPECT_DEATH(tcgen05_sparse_index_positions(TCGEN05_MMA_KIND_F16, 0x0, pos),
               "meaningful");
  EXPECT_DEATH(tcgen05_sparse_index_positions(TCGEN05_MMA_KIND_F16, 0x5, pos),
               "meaningful");

  EXPECT_EQ(tcgen05_sparse_index_positions(TCGEN05_MMA_KIND_TF32, 0x4, pos),
            1u);
  EXPECT_EQ(pos[0], 0u);
  EXPECT_EQ(tcgen05_sparse_index_positions(TCGEN05_MMA_KIND_TF32, 0xe, pos),
            1u);
  EXPECT_EQ(pos[0], 1u);
  EXPECT_DEATH(tcgen05_sparse_index_positions(TCGEN05_MMA_KIND_TF32, 0x8, pos),
               "meaningful");
}

// Differential: sparse f16 expansion + compute must equal dense compute
// on the explicitly zero-filled A, for every meaningful metadata index.
TEST(Tcgen05SparseCta2Test, SparseF16MatchesDense) {
  const uint32_t m = 64, n = 32;
  tcgen05_mma_descriptor_t sparse_desc = tcgen05_decode_mma_descriptor(
      make_idesc(m, n, true), TCGEN05_MMA_KIND_F16, 1, true);
  ASSERT_EQ(sparse_desc.k, 32u);
  const uint32_t indices[7] = {0x4, 0x8, 0xc, 0x9, 0xd, 0x6, 0xe};
  std::vector<uint16_t> packed(m * 16);
  std::vector<uint32_t> meta(m * 8);
  for (uint32_t i = 0; i < packed.size(); ++i)
    packed[i] = tcgen05_f32_to_f16(pattern_value(i));
  for (uint32_t i = 0; i < meta.size(); ++i) meta[i] = indices[i % 7];
  std::vector<uint16_t> b(sparse_desc.k * n);
  for (uint32_t i = 0; i < b.size(); ++i)
    b[i] = tcgen05_f32_to_f16(pattern_value(i + 5));

  std::vector<uint16_t> dense_a =
      tcgen05_expand_sparse_a_f16(sparse_desc, packed, meta);
  // Each row keeps exactly half its elements.
  for (uint32_t row = 0; row < m; ++row) {
    uint32_t zeros = 0;
    for (uint32_t k = 0; k < sparse_desc.k; ++k)
      if (dense_a[row * sparse_desc.k + k] == 0) ++zeros;
    EXPECT_GE(zeros, 16u);  // pattern itself may contain a zero
  }
  std::vector<uint32_t> sparse_out =
      tcgen05_mma_f16_compute_words(sparse_desc, dense_a, b, {}, false);

  // Independent reference in double precision.
  for (uint32_t row = 0; row < m; ++row) {
    for (uint32_t col = 0; col < n; ++col) {
      double sum = 0;
      for (uint32_t k = 0; k < sparse_desc.k; ++k)
        sum += static_cast<double>(
                   tcgen05_f16_to_f32(dense_a[row * sparse_desc.k + k])) *
               tcgen05_f16_to_f32(b[k * n + col]);
      EXPECT_FLOAT_EQ(tcgen05_bits_to_f32(sparse_out[row * n + col]),
                      static_cast<float>(sum));
    }
  }
}

TEST(Tcgen05SparseCta2Test, SparseTf32MatchesDenseAndTruncates) {
  const uint32_t m = 128, n = 32;
  tcgen05_mma_descriptor_t desc = tcgen05_decode_mma_descriptor(
      make_idesc(m, n, true, 0, 1, 2, 2), TCGEN05_MMA_KIND_TF32, 2, true);
  ASSERT_EQ(desc.k, 16u);
  std::vector<uint32_t> packed(m * 8), meta(m * 8), b(desc.k * n);
  for (uint32_t i = 0; i < packed.size(); ++i)
    // Low mantissa bits set: must be dropped by tf32 truncation.
    packed[i] = tcgen05_f32_to_bits(pattern_value(i)) | 0x1fff;
  for (uint32_t i = 0; i < meta.size(); ++i) meta[i] = (i % 2) ? 0xe : 0x4;
  for (uint32_t i = 0; i < b.size(); ++i)
    b[i] = tcgen05_f32_to_bits(pattern_value(i + 3)) | 0x1555;

  std::vector<uint32_t> dense_a =
      tcgen05_expand_sparse_a_tf32(desc, packed, meta);
  std::vector<uint32_t> out =
      tcgen05_mma_tf32_compute_words(desc, dense_a, b, {}, false);
  for (uint32_t row = 0; row < m; ++row) {
    for (uint32_t col = 0; col < n; ++col) {
      double sum = 0;
      for (uint32_t k = 0; k < desc.k; ++k)
        sum += static_cast<double>(
                   tcgen05_tf32_to_f32(dense_a[row * desc.k + k])) *
               tcgen05_tf32_to_f32(b[k * n + col]);
      EXPECT_FLOAT_EQ(tcgen05_bits_to_f32(out[row * n + col]),
                      static_cast<float>(sum));
    }
  }
  EXPECT_FLOAT_EQ(tcgen05_tf32_to_f32(tcgen05_f32_to_bits(1.5f) | 0x1fff),
                  1.5f);
}

TEST(Tcgen05SparseCta2Test, F16AccumulatorAndScaleInputD) {
  tcgen05_mma_descriptor_t desc =
      tcgen05_decode_mma_descriptor(make_idesc(64, 8, false, 0, /*d_type=*/0),
                                    TCGEN05_MMA_KIND_F16, 1, false);
  std::vector<uint16_t> a(desc.m * desc.k, tcgen05_f32_to_f16(0.5f));
  std::vector<uint16_t> b(desc.k * desc.n, tcgen05_f32_to_f16(1.0f));
  std::vector<uint32_t> input_d(desc.m * desc.n, tcgen05_f32_to_f16(16.0f));
  // sum = 16 * 0.5 + 16 * 2^-2 = 12, stored as f16 in the low half.
  std::vector<uint32_t> out =
      tcgen05_mma_f16_compute_words(desc, a, b, input_d, true, 2);
  EXPECT_EQ(out[0], tcgen05_f32_to_f16(12.0f));
  EXPECT_EQ(out[0] >> 16, 0u);
  EXPECT_DEATH(tcgen05_mma_f16_compute_words(desc, a, b, input_d, true, 16),
               "scale-input-d");
}

TEST(Tcgen05SparseCta2Test, F32ToF16RoundNearestEven) {
  EXPECT_EQ(tcgen05_f32_to_f16(1.0f), 0x3c00);
  EXPECT_EQ(tcgen05_f32_to_f16(-2.0f), 0xc000);
  // Halfway between 1.0 and the next f16 (1 + 2^-10): ties to even.
  EXPECT_EQ(tcgen05_f32_to_f16(1.0f + 0x1p-11f), 0x3c00);
  EXPECT_EQ(tcgen05_f32_to_f16(1.0f + 3 * 0x1p-11f), 0x3c02);
  // Subnormal: 2^-24 is the smallest positive f16.
  EXPECT_EQ(tcgen05_f32_to_f16(0x1p-24f), 0x0001);
  EXPECT_EQ(tcgen05_f32_to_f16(0x1p-25f), 0x0000);  // tie to even zero
  EXPECT_EQ(tcgen05_f32_to_f16(65504.0f), 0x7bff);
  EXPECT_EQ(tcgen05_f32_to_f16(65520.0f), 0x7c00);  // rounds to inf
  EXPECT_EQ(tcgen05_f32_to_f16(INFINITY), 0x7c00);
  EXPECT_TRUE(std::isnan(tcgen05_f16_to_f32(tcgen05_f32_to_f16(NAN))));
}

// D-cell maps must be bijections onto each layout's TMEM rectangle.
TEST(Tcgen05SparseCta2Test, DLayoutBijections) {
  struct Case {
    uint32_t m, n;
    unsigned cta_group;
    bool sparse;
    uint32_t rows_per_cta, lanes, cols;
  };
  const Case cases[] = {
      {256, 64, 2, false, 128, 128, 64},  // A
      {256, 64, 2, true, 128, 128, 64},   // A sparse
      {128, 64, 2, false, 64, 128, 32},   // B
      {128, 64, 2, true, 64, 128, 64},    // C (half lanes of 128)
      {128, 64, 1, false, 128, 128, 64},  // D
      {64, 64, 1, true, 64, 128, 64},     // F (half lanes of 128)
  };
  for (const Case &c : cases) {
    tcgen05_mma_descriptor_t desc = tcgen05_decode_mma_descriptor(
        make_idesc(c.m, c.n, c.sparse), TCGEN05_MMA_KIND_F16, c.cta_group,
        c.sparse);
    tcgen05_layout_t layout = tcgen05_mma_layout(desc);
    std::set<std::pair<uint32_t, uint32_t>> cells;
    for (uint32_t row = 0; row < c.rows_per_cta; ++row)
      for (uint32_t col = 0; col < c.n; ++col) {
        tcgen05_tmem_cell_t cell = tcgen05_d_cell(layout, c.n, 0, row, col);
        EXPECT_LT(cell.lane, c.lanes);
        EXPECT_LT(cell.column, c.cols);
        cells.insert({cell.lane, cell.column});
      }
    EXPECT_EQ(cells.size(), static_cast<size_t>(c.rows_per_cta) * c.n);
  }
  // Layout B spot checks: N halves stack in lane halves.
  tcgen05_tmem_cell_t cell =
      tcgen05_d_cell(TCGEN05_LAYOUT_B, 64, 0, /*m=*/5, /*n=*/40);
  EXPECT_EQ(cell.lane, 69u);
  EXPECT_EQ(cell.column, 8u);
  // Layout F with alignment 16 uses the odd half of each subpartition.
  cell = tcgen05_d_cell(TCGEN05_LAYOUT_F, 64, 16, /*m=*/17, /*n=*/3);
  EXPECT_EQ(cell.lane, 32u + 1 + 16);
  EXPECT_EQ(cell.column, 3u);
}

// Sparsity-metadata cells: spot-check against the PTX layout figures
// and verify every (row, chunk) index lands in a distinct 4-bit field.
TEST(Tcgen05SparseCta2Test, SparseMetaLayout) {
  // M=128 (layout D): row 0 chunks 0-3 in lane 0 low half, chunks 4-7
  // in lane 8; row 8 shares lane 0's high half; row 16 in lane 16;
  // row 32 in the next subpartition (lane 32).
  auto cell = tcgen05_sparse_meta_cell(TCGEN05_LAYOUT_D, 0, 0, 0, 0);
  EXPECT_EQ(cell.lane, 0u);
  EXPECT_EQ(cell.bit_offset, 0u);
  cell = tcgen05_sparse_meta_cell(TCGEN05_LAYOUT_D, 0, 0, 0, 5);
  EXPECT_EQ(cell.lane, 8u);
  EXPECT_EQ(cell.bit_offset, 4u);
  cell = tcgen05_sparse_meta_cell(TCGEN05_LAYOUT_D, 0, 0, 8, 0);
  EXPECT_EQ(cell.lane, 0u);
  EXPECT_EQ(cell.bit_offset, 16u);
  cell = tcgen05_sparse_meta_cell(TCGEN05_LAYOUT_D, 0, 0, 16, 0);
  EXPECT_EQ(cell.lane, 16u);
  cell = tcgen05_sparse_meta_cell(TCGEN05_LAYOUT_D, 0, 1, 32, 0);
  EXPECT_EQ(cell.lane, 32u);
  EXPECT_EQ(cell.column, 1u);  // selector picks the TMEM column

  for (tcgen05_layout_t layout : {TCGEN05_LAYOUT_A, TCGEN05_LAYOUT_C,
                                  TCGEN05_LAYOUT_D, TCGEN05_LAYOUT_F}) {
    const uint32_t rows =
        layout == TCGEN05_LAYOUT_A || layout == TCGEN05_LAYOUT_D ? 128 : 64;
    std::set<std::pair<uint32_t, uint32_t>> fields;
    for (uint32_t row = 0; row < rows; ++row)
      for (uint32_t chunk = 0; chunk < 8; ++chunk) {
        auto c = tcgen05_sparse_meta_cell(layout, 0, 0, row, chunk);
        EXPECT_LT(c.lane, 128u);
        fields.insert({c.lane, c.bit_offset});
      }
    EXPECT_EQ(fields.size(), static_cast<size_t>(rows) * 8);
  }
}

// cta_group::2 split differential: computing the two CTA halves
// (A rows and B columns split, D halves) and recombining must equal
// the dense full-tile reference.
TEST(Tcgen05SparseCta2Test, CtaPairSplitMatchesFullTile) {
  const uint32_t m = 256, n = 64;
  tcgen05_mma_descriptor_t desc = tcgen05_decode_mma_descriptor(
      make_idesc(m, n), TCGEN05_MMA_KIND_F16, 2, false);
  std::vector<uint16_t> a(m * desc.k), b(desc.k * n);
  for (uint32_t i = 0; i < a.size(); ++i)
    a[i] = tcgen05_f32_to_f16(pattern_value(i));
  for (uint32_t i = 0; i < b.size(); ++i)
    b[i] = tcgen05_f32_to_f16(pattern_value(i + 7));

  std::vector<uint32_t> full =
      tcgen05_mma_f16_compute_words(desc, a, b, {}, false);

  // Per-CTA halves as the handler gathers them: A rows [cta*128, ...),
  // B columns [cta*32, ...) from that CTA's shared memory.
  for (uint32_t cta = 0; cta < 2; ++cta) {
    std::vector<uint16_t> a_half(a.begin() + cta * 128 * desc.k,
                                 a.begin() + (cta + 1) * 128 * desc.k);
    std::vector<uint16_t> b_half(desc.k * (n / 2));
    for (uint32_t k = 0; k < desc.k; ++k)
      for (uint32_t col = 0; col < n / 2; ++col)
        b_half[k * (n / 2) + col] = b[k * n + cta * (n / 2) + col];
    tcgen05_mma_descriptor_t half_desc = desc;
    half_desc.m = 128;
    half_desc.n = n / 2;
    std::vector<uint32_t> half =
        tcgen05_mma_f16_compute_words(half_desc, a_half, b_half, {}, false);
    for (uint32_t row = 0; row < 128; ++row)
      for (uint32_t col = 0; col < n / 2; ++col)
        EXPECT_EQ(half[row * (n / 2) + col],
                  full[(cta * 128 + row) * n + cta * (n / 2) + col]);
  }
}

TEST(Tcgen05SparseCta2Test, TmemCellsAndShift) {
  tcgen05_tmem_manager_t manager;
  const tcgen05_tmem_scope_t scope{0, 0, 1};
  uint32_t base = manager.alloc(scope, 64);
  std::vector<uint32_t> addresses;
  for (uint32_t lane = 0; lane < 32; ++lane)
    addresses.push_back(tcgen05_encode_tmem_address(lane, base + lane % 8));
  std::vector<uint32_t> values(32);
  for (uint32_t i = 0; i < 32; ++i) values[i] = 100 + i;
  manager.write_cells(scope, addresses, values);
  EXPECT_EQ(manager.read_cells(scope, addresses), values);

  // shift.down: 8 columns at base, lanes 0..31; row i takes row i-1.
  std::vector<uint32_t> block;
  for (uint32_t lane = 0; lane < 32; ++lane)
    for (uint32_t col = 0; col < 8; ++col) block.push_back(lane * 10 + col);
  manager.write_matrix_words(scope, base, block, 32, 8);
  manager.shift_down(scope, base);
  std::vector<uint32_t> shifted = manager.read_matrix_words(scope, base, 32, 8);
  for (uint32_t col = 0; col < 8; ++col) EXPECT_EQ(shifted[col], 0u);
  for (uint32_t lane = 1; lane < 32; ++lane)
    for (uint32_t col = 0; col < 8; ++col)
      EXPECT_EQ(shifted[lane * 8 + col], (lane - 1) * 10 + col);
}
