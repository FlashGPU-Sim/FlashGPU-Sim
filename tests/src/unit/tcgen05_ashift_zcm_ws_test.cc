// Part C: tcgen05 .ashift, nonzero zero-column-mask, and .ws
// combinations (all kinds, dense/sparse). Unit-level coverage of the
// pure helpers: shape validation, idesc max-B-reuse-shift decode,
// zero-column-mask generation, layout E/G cell maps, ashift row
// transform, and sparse narrow expansion.
#include <gtest/gtest.h>

#include "gpgpu-sim/flash/tcgen05.h"

#include <set>
#include <utility>
#include <vector>

using namespace flash_gpgpu_sim;

namespace {

uint32_t make_idesc(uint32_t m, uint32_t n, bool sparse = false,
                    uint8_t selector = 0, uint8_t d_type = 1,
                    uint8_t a_type = 0, uint8_t b_type = 0,
                    uint32_t max_shift_code = 0) {
  return selector | (static_cast<uint32_t>(sparse) << 2) |
         (static_cast<uint32_t>(d_type) << 4) |
         (static_cast<uint32_t>(a_type) << 7) |
         (static_cast<uint32_t>(b_type) << 10) | ((n >> 3) << 17) |
         ((m >> 4) << 24) | (max_shift_code << 30);
}

// Zero-column-mask descriptor builder (PTX ISA zero-column-mask
// descriptor table): sc0..3 bits 0-31, fs0..3 bits 32-35, enable
// bit 39, skip span bits 40-47, use span bits 48-55, column shift
// bits 56-61.
uint64_t make_zcm(uint8_t sc0, uint8_t sc1, uint8_t sc2, uint8_t sc3,
                  uint8_t fs, uint8_t skip, uint8_t use, uint8_t shift,
                  bool enable = true) {
  return static_cast<uint64_t>(sc0) | (static_cast<uint64_t>(sc1) << 8) |
         (static_cast<uint64_t>(sc2) << 16) |
         (static_cast<uint64_t>(sc3) << 24) |
         (static_cast<uint64_t>(fs) << 32) |
         (static_cast<uint64_t>(enable ? 1 : 0) << 39) |
         (static_cast<uint64_t>(skip) << 40) |
         (static_cast<uint64_t>(use) << 48) |
         (static_cast<uint64_t>(shift) << 56);
}

}  // namespace

TEST(Tcgen05AshfitZcmWs, WsShapeTable) {
  for (uint32_t m : {32u, 64u, 128u}) {
    for (uint32_t n : {64u, 128u, 256u}) {
      EXPECT_EQ(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_F16, 1, false, m, n,
                                        /*ws=*/true),
                "")
          << "dense ws M=" << m << " N=" << n;
    }
    for (uint32_t n : {64u, 128u}) {
      EXPECT_EQ(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_I8, 1, true, m, n,
                                        /*ws=*/true),
                "")
          << "sparse ws M=" << m << " N=" << n;
    }
    EXPECT_NE(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_F16, 1, true, m, 256,
                                      /*ws=*/true),
              "");
    EXPECT_NE(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_F16, 1, false, m, 32,
                                      /*ws=*/true),
              "");
    EXPECT_NE(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_F16, 1, false, m, 96,
                                      /*ws=*/true),
              "");
  }
  // .ws is cta_group::1 only; M=256 never legal.
  EXPECT_NE(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_F16, 2, false, 128, 64,
                                    /*ws=*/true),
            "");
  EXPECT_NE(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_F16, 1, false, 256, 64,
                                    /*ws=*/true),
            "");
  // Block-scaled kinds have no .ws form.
  EXPECT_NE(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_MXF4, 1, false, 128, 64,
                                    /*ws=*/true),
            "");
  // Non-.ws M=32 remains illegal.
  EXPECT_NE(tcgen05_mma_shape_error(TCGEN05_MMA_KIND_F16, 1, false, 32, 64),
            "");
}

TEST(Tcgen05AshfitZcmWs, MaxBReuseShiftDecode) {
  const uint32_t shifts[4] = {0, 8, 16, 32};
  for (uint32_t code = 0; code < 4; ++code) {
    tcgen05_mma_descriptor_t desc = tcgen05_decode_mma_descriptor(
        make_idesc(64, 64, false, 0, 1, 0, 0, code), TCGEN05_MMA_KIND_F16, 1,
        false, /*ws=*/true);
    EXPECT_EQ(desc.max_b_reuse_shift, shifts[code]);
    EXPECT_TRUE(desc.ws);
  }
  // Nonzero max-shift outside .ws fails closed.
  EXPECT_DEATH(tcgen05_decode_mma_descriptor(make_idesc(64, 64, false, 0, 1, 0,
                                                        0, 1),
                                             TCGEN05_MMA_KIND_F16, 1, false),
               "maximum-shift");
  // Narrow .ws decode carries it too.
  tcgen05_mma_descriptor_t narrow = tcgen05_decode_narrow_mma_descriptor(
      make_idesc(32, 128, false, 0, 2, 1, 1, 3), 1, TCGEN05_MMA_KIND_I8,
      false, /*ws=*/true);
  EXPECT_EQ(narrow.max_b_reuse_shift, 32u);
  EXPECT_EQ(narrow.k, 32u);
}

TEST(Tcgen05AshfitZcmWs, NarrowSparseAndCta2Decode) {
  tcgen05_mma_descriptor_t sp = tcgen05_decode_narrow_mma_descriptor(
      make_idesc(128, 64, true, 0, 1, 0, 0), 1, TCGEN05_MMA_KIND_F8F6F4, true);
  EXPECT_EQ(sp.k, 64u);
  EXPECT_TRUE(sp.sparse);
  tcgen05_mma_descriptor_t cta2 = tcgen05_decode_narrow_mma_descriptor(
      make_idesc(256, 64, false, 0, 2, 1, 1), 2, TCGEN05_MMA_KIND_I8, false);
  EXPECT_EQ(cta2.m, 256u);
  // Selector must be zero for narrow sparse.
  EXPECT_DEATH(tcgen05_decode_narrow_mma_descriptor(
                   make_idesc(128, 64, true, 1, 1, 0, 0), 1,
                   TCGEN05_MMA_KIND_F8F6F4, true),
               "selector");
  // Sparsity bit / qualifier mismatch fails closed.
  EXPECT_DEATH(tcgen05_decode_narrow_mma_descriptor(
                   make_idesc(128, 64, true, 0, 1, 0, 0), 1,
                   TCGEN05_MMA_KIND_F8F6F4, false),
               "sparsity bit");
  // f8f6f4 K-selector bit (sm_107 K=64 dense) rejected on sm_100.
  EXPECT_DEATH(tcgen05_decode_narrow_mma_descriptor(
                   make_idesc(128, 64) | (1u << 29), 1,
                   TCGEN05_MMA_KIND_F8F6F4, false),
               "bit 29");
}

TEST(Tcgen05AshfitZcmWs, ZeroColumnMaskExamples) {
  // PTX example: skip=2 (3 zeroed), use=3 (4 used), fs=0, sc=0:
  // LSB-first 0000 111 0000 111 ...
  auto z = tcgen05_decode_zero_column_mask(
      make_zcm(0, 0, 0, 0, /*fs=*/0, /*skip=*/2, /*use=*/3, /*shift=*/0), 128,
      64);
  EXPECT_TRUE(z.enable);
  EXPECT_EQ(z.column_shift, 0u);
  ASSERT_EQ(z.mask.size(), 64u);
  const uint8_t expect0[14] = {0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1};
  for (uint32_t i = 0; i < 14; ++i) EXPECT_EQ(z.mask[i], expect0[i]) << i;

  // fs=1: first span is the skip (1) span: 111 0000 ...
  z = tcgen05_decode_zero_column_mask(make_zcm(0, 0, 0, 0, 1, 2, 3, 0), 128,
                                      64);
  const uint8_t expect1[7] = {1, 1, 1, 0, 0, 0, 0};
  for (uint32_t i = 0; i < 7; ++i) EXPECT_EQ(z.mask[i], expect1[i]) << i;

  // fs=1, sc=1: first 1-run shortened to 2.
  z = tcgen05_decode_zero_column_mask(make_zcm(1, 0, 0, 0, 1, 2, 3, 0), 128,
                                      64);
  const uint8_t expect2[6] = {1, 1, 0, 0, 0, 0};
  for (uint32_t i = 0; i < 6; ++i) EXPECT_EQ(z.mask[i], expect2[i]) << i;

  // fs=0, sc=2: first 0-run shortened to 2.
  z = tcgen05_decode_zero_column_mask(make_zcm(2, 0, 0, 0, 0, 2, 3, 0), 128,
                                      64);
  const uint8_t expect3[5] = {0, 0, 1, 1, 1};
  for (uint32_t i = 0; i < 5; ++i) EXPECT_EQ(z.mask[i], expect3[i]) << i;

  // Enable bit 0: mask all-zero and shift zero regardless of fields.
  z = tcgen05_decode_zero_column_mask(
      make_zcm(3, 3, 3, 3, 0xf, 5, 5, 7, /*enable=*/false), 64, 128);
  EXPECT_FALSE(z.enable);
  EXPECT_EQ(z.column_shift, 0u);
  for (uint8_t bit : z.mask) EXPECT_EQ(bit, 0u);
}

TEST(Tcgen05AshfitZcmWs, ZeroColumnMaskSubmasks) {
  // M=64: two N/2 submasks with independent fs/sc. fs0=0, fs1=1.
  auto z = tcgen05_decode_zero_column_mask(
      make_zcm(0, 0, 0, 0, /*fs=*/0x2, /*skip=*/0, /*use=*/0, /*shift=*/2),
      64, 64);
  EXPECT_EQ(z.column_shift, 2u);
  for (uint32_t i = 0; i < 32; ++i) EXPECT_EQ(z.mask[i], i % 2) << i;
  for (uint32_t i = 32; i < 64; ++i) EXPECT_EQ(z.mask[i], 1 - (i % 2)) << i;

  // M=32: four N/4 submasks; sc2=1 shortens submask 2's first span.
  z = tcgen05_decode_zero_column_mask(
      make_zcm(0, 0, 1, 0, /*fs=*/0x4, /*skip=*/1, /*use=*/1, /*shift=*/16),
      32, 128);
  EXPECT_EQ(z.column_shift, 16u);
  // Submask 0 (fs=0): 00 11 00 11...
  EXPECT_EQ(z.mask[0], 0u);
  EXPECT_EQ(z.mask[2], 1u);
  // Submask 2 starts at 64, fs=1 sc=1: first 1-run length 1, then 00.
  EXPECT_EQ(z.mask[64], 1u);
  EXPECT_EQ(z.mask[65], 0u);
  EXPECT_EQ(z.mask[66], 0u);
  EXPECT_EQ(z.mask[67], 1u);
}

TEST(Tcgen05AshfitZcmWs, ZeroColumnMaskRejects) {
  // Reserved bits 36-38.
  EXPECT_DEATH(tcgen05_decode_zero_column_mask(
                   make_zcm(0, 0, 0, 0, 0, 0, 0, 0) | (1ull << 36), 128, 64),
               "reserved");
  // Reserved bits 62-63.
  EXPECT_DEATH(tcgen05_decode_zero_column_mask(
                   make_zcm(0, 0, 0, 0, 0, 0, 0, 0) | (1ull << 62), 128, 64),
               "reserved");
  // Column shift limits: M=32 max 16, otherwise max 32.
  EXPECT_DEATH(tcgen05_decode_zero_column_mask(make_zcm(0, 0, 0, 0, 0, 0, 0,
                                                        17),
                                               32, 64),
               "column shift");
  EXPECT_DEATH(tcgen05_decode_zero_column_mask(make_zcm(0, 0, 0, 0, 0, 0, 0,
                                                        33),
                                               128, 64),
               "column shift");
}

TEST(Tcgen05AshfitZcmWs, LayoutEGCellsUnique) {
  for (uint32_t n : {64u, 128u, 256u}) {
    std::set<std::pair<uint32_t, uint32_t>> cells;
    for (uint32_t m = 0; m < 64; ++m)
      for (uint32_t col = 0; col < n; ++col) {
        auto cell = tcgen05_d_cell(TCGEN05_LAYOUT_E, n, 0, m, col);
        EXPECT_LT(cell.lane, 128u);
        EXPECT_LT(cell.column, n / 2);
        EXPECT_TRUE(cells.insert({cell.lane, cell.column}).second);
      }
    EXPECT_EQ(cells.size(), 64u * n);
    cells.clear();
    for (uint32_t m = 0; m < 32; ++m)
      for (uint32_t col = 0; col < n; ++col) {
        auto cell = tcgen05_d_cell(TCGEN05_LAYOUT_G, n, 0, m, col);
        EXPECT_LT(cell.lane, 128u);
        EXPECT_LT(cell.column, n / 4);
        EXPECT_TRUE(cells.insert({cell.lane, cell.column}).second);
      }
    EXPECT_EQ(cells.size(), 32u * n);
  }
  // Layout selection for .ws.
  tcgen05_mma_descriptor_t desc = tcgen05_decode_mma_descriptor(
      make_idesc(32, 64), TCGEN05_MMA_KIND_F16, 1, false, true);
  EXPECT_EQ(tcgen05_mma_layout(desc), TCGEN05_LAYOUT_G);
  desc = tcgen05_decode_mma_descriptor(make_idesc(64, 64),
                                       TCGEN05_MMA_KIND_F16, 1, false, true);
  EXPECT_EQ(tcgen05_mma_layout(desc), TCGEN05_LAYOUT_E);
  desc = tcgen05_decode_mma_descriptor(make_idesc(128, 64),
                                       TCGEN05_MMA_KIND_F16, 1, false, true);
  EXPECT_EQ(tcgen05_mma_layout(desc), TCGEN05_LAYOUT_D);
}

TEST(Tcgen05AshfitZcmWs, AshfitRowTransform) {
  // m=4, k=2 packed rows; row0 vacated (zero), row i gets old i-1,
  // last old row dropped.
  std::vector<uint32_t> a = {1, 2, 3, 4, 5, 6, 7, 8};
  tcgen05_ashift_a_rows(&a, 4, 2);
  EXPECT_EQ(a, (std::vector<uint32_t>{0, 0, 1, 2, 3, 4, 5, 6}));
}

TEST(Tcgen05AshfitZcmWs, SparseNarrowExpansion) {
  tcgen05_mma_descriptor_t desc = tcgen05_decode_narrow_mma_descriptor(
      make_idesc(64, 64, true, 0, 1, 0, 0), 1, TCGEN05_MMA_KIND_F8F6F4, true);
  ASSERT_EQ(desc.k, 64u);
  // 16 chunks of 4 per row; index 0xc = positions (0,3).
  std::vector<uint32_t> packed(64 * 32);
  for (uint32_t i = 0; i < packed.size(); ++i) packed[i] = i % 251;
  std::vector<uint32_t> meta(64 * 16, 0xc);
  std::vector<uint32_t> dense = tcgen05_expand_sparse_a_u32(desc, packed, meta);
  ASSERT_EQ(dense.size(), 64u * 64u);
  for (uint32_t row = 0; row < 64; ++row)
    for (uint32_t chunk = 0; chunk < 16; ++chunk) {
      EXPECT_EQ(dense[row * 64 + chunk * 4 + 0],
                packed[row * 32 + chunk * 2 + 0]);
      EXPECT_EQ(dense[row * 64 + chunk * 4 + 1], 0u);
      EXPECT_EQ(dense[row * 64 + chunk * 4 + 2], 0u);
      EXPECT_EQ(dense[row * 64 + chunk * 4 + 3],
                packed[row * 32 + chunk * 2 + 1]);
    }
  uint32_t pos[2];
  EXPECT_EQ(tcgen05_sparse_index_positions(TCGEN05_MMA_KIND_I8, 0xe, pos), 2u);
  EXPECT_EQ(pos[0], 2u);
  EXPECT_EQ(pos[1], 3u);
}
