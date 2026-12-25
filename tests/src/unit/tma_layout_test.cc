#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <set>

#include "../../../src/gpgpu-sim/flash/tma_layout.h"

using flash_gpgpu_sim::tma_swizzle_inner_limit_bytes;
using flash_gpgpu_sim::tma_swizzle_mode_valid;
using flash_gpgpu_sim::tma_swizzled_offset;

namespace {

// A minimal legal 2D descriptor: 64 f16 per row (128 bytes), 8 rows.
tensormap_descriptor_t make_desc() {
  tensormap_descriptor_t tm;
  memset(&tm, 0, sizeof(tm));
  tm.fields.globalAddress = 0x10000;
  tm.fields.tensorRank = 1;
  tm.fields.tensorDataType = TMA_DTYPE_F16;
  tm.fields.boxDim[0] = 64;
  tm.fields.boxDim[1] = 8;
  tm.fields.globalDim[0] = 64;
  tm.fields.globalDim[1] = 8;
  tm.fields.globalStrides[0] = 128;
  tm.fields.elementStrides[0] = 1;
  tm.fields.elementStrides[1] = 1;
  return tm;
}

} // namespace

TEST(TmaSwizzleLayoutTest, InnerLimits) {
  EXPECT_EQ(tma_swizzle_inner_limit_bytes(TMA_SWIZZLE_NONE), 0u);
  EXPECT_EQ(tma_swizzle_inner_limit_bytes(TMA_SWIZZLE_32B), 32u);
  EXPECT_EQ(tma_swizzle_inner_limit_bytes(TMA_SWIZZLE_64B), 64u);
  EXPECT_EQ(tma_swizzle_inner_limit_bytes(TMA_SWIZZLE_96B), 96u);
  EXPECT_EQ(tma_swizzle_inner_limit_bytes(TMA_SWIZZLE_128B), 128u);
  EXPECT_EQ(tma_swizzle_inner_limit_bytes(TMA_SWIZZLE_128B_ATOM_32B), 128u);
  EXPECT_EQ(tma_swizzle_inner_limit_bytes(TMA_SWIZZLE_128B_ATOM_32B_FLIP_8B),
            128u);
  EXPECT_EQ(tma_swizzle_inner_limit_bytes(TMA_SWIZZLE_128B_ATOM_64B), 128u);
  EXPECT_TRUE(tma_swizzle_mode_valid(TMA_SWIZZLE_96B));
  EXPECT_FALSE(tma_swizzle_mode_valid(8));
}

TEST(TmaSwizzleLayoutTest, PtxTablesAtPatternBoundary) {
  // PTX ISA 5.5.7 destination tables, one 128-byte line per row, cells
  // are 16-byte chunks.  Row r of the table lists which source chunk
  // lands in each destination slot; the offset map is its inverse,
  // which for these XOR patterns is the same permutation.
  const uint32_t modes[] = {TMA_SWIZZLE_32B, TMA_SWIZZLE_64B,
                            TMA_SWIZZLE_96B, TMA_SWIZZLE_128B};
  const uint32_t periods[] = {2, 4, 2, 8};
  for (int m = 0; m < 4; m++) {
    for (uint32_t line = 0; line < periods[m]; line++) {
      const uint32_t x = line & (periods[m] - 1);
      // 96B shares the two-row table of 32B (mask 1), not mask 3.
      const uint32_t mask = modes[m] == TMA_SWIZZLE_96B ? (line & 1) : x;
      for (uint32_t chunk = 0; chunk < 8; chunk++) {
        uint64_t offset = line * 128 + chunk * 16;
        EXPECT_EQ(tma_swizzled_offset(offset, 0, modes[m]),
                  line * 128 + (chunk ^ mask) * 16)
            << "mode=" << modes[m] << " line=" << line << " chunk=" << chunk;
      }
    }
  }
}

TEST(TmaSwizzleLayoutTest, AtomicitySubModes) {
  // 32-byte atoms: atom index XORs with line & 3, chunks inside an atom
  // keep their order.
  for (uint32_t line = 0; line < 4; line++) {
    for (uint32_t chunk = 0; chunk < 8; chunk++) {
      uint64_t offset = line * 128 + chunk * 16;
      uint32_t expect_chunk = chunk ^ ((line & 3) << 1);
      EXPECT_EQ(tma_swizzled_offset(offset, 0, TMA_SWIZZLE_128B_ATOM_32B),
                line * 128 + expect_chunk * 16);
      // The flip sub-mode additionally swaps 8-byte halves on odd lines.
      uint64_t flipped = tma_swizzled_offset(
          offset, 0, TMA_SWIZZLE_128B_ATOM_32B_FLIP_8B);
      EXPECT_EQ(flipped, line * 128 + expect_chunk * 16 + (line & 1 ? 8 : 0));
      EXPECT_EQ(tma_swizzled_offset(offset + 8, 0,
                                    TMA_SWIZZLE_128B_ATOM_32B_FLIP_8B),
                line * 128 + expect_chunk * 16 + (line & 1 ? 0 : 8));
    }
  }
  // 64-byte atoms: half-line index XORs with line & 1.
  for (uint32_t line = 0; line < 2; line++) {
    for (uint32_t chunk = 0; chunk < 8; chunk++) {
      uint64_t offset = line * 128 + chunk * 16;
      EXPECT_EQ(tma_swizzled_offset(offset, 0, TMA_SWIZZLE_128B_ATOM_64B),
                line * 128 + (chunk ^ ((line & 1) << 2)) * 16);
    }
  }
}

TEST(TmaSwizzleLayoutTest, BasePhaseAndBijectivity) {
  const uint32_t modes[] = {TMA_SWIZZLE_32B,
                            TMA_SWIZZLE_64B,
                            TMA_SWIZZLE_96B,
                            TMA_SWIZZLE_128B,
                            TMA_SWIZZLE_128B_ATOM_32B,
                            TMA_SWIZZLE_128B_ATOM_32B_FLIP_8B,
                            TMA_SWIZZLE_128B_ATOM_64B};
  for (uint32_t mode : modes) {
    for (uint32_t base : {0u, 128u, 256u, 384u, 1024u, 1152u}) {
      std::set<uint64_t> seen;
      for (uint64_t offset = 0; offset < 4096; offset += 8) {
        uint64_t mapped = tma_swizzled_offset(offset, base, mode);
        EXPECT_LT(mapped, 4096u) << "mode=" << mode << " base=" << base;
        EXPECT_TRUE(seen.insert(mapped).second)
            << "mode=" << mode << " base=" << base << " offset=" << offset;
        // Involution: applying the map to a chunk-aligned offset twice
        // returns it (loads and stores share the mapping).  The flip
        // sub-mode is an involution at 8-byte granularity too.
        EXPECT_EQ(tma_swizzled_offset(mapped, base, mode), offset);
      }
    }
  }
  // A tile one line past the pattern boundary starts at phase 1.
  EXPECT_EQ(tma_swizzled_offset(0, 128, TMA_SWIZZLE_96B), 16u);
  EXPECT_EQ(tma_swizzled_offset(0, 256, TMA_SWIZZLE_96B), 0u);
  EXPECT_EQ(tma_swizzled_offset(0, 128, TMA_SWIZZLE_128B), 16u);
  EXPECT_EQ(tma_swizzled_offset(0, 1024, TMA_SWIZZLE_128B), 0u);
}

TEST(TmaDescriptorValidationTest, LegalDescriptors) {
  auto tm = make_desc();
  EXPECT_EQ(tm.validate(), nullptr);
  tm.fields.swizzle = TMA_SWIZZLE_128B;
  EXPECT_EQ(tm.validate(), nullptr);
  tm.fields.swizzle = TMA_SWIZZLE_128B_ATOM_64B;
  EXPECT_EQ(tm.validate(), nullptr);
  // 96-byte swizzle with a 96-byte inner box.
  tm.fields.swizzle = TMA_SWIZZLE_96B;
  tm.fields.boxDim[0] = 48;
  EXPECT_EQ(tm.validate(), nullptr);
  // Interleaved 3D, 16-byte slices, any swizzle.
  tm = make_desc();
  tm.fields.tensorRank = 2;
  tm.fields.boxDim[0] = 8;
  tm.fields.boxDim[2] = 2;
  tm.fields.globalDim[0] = 8;
  tm.fields.globalDim[2] = 2;
  tm.fields.globalStrides[0] = 16;
  tm.fields.globalStrides[1] = 128;
  tm.fields.elementStrides[2] = 1;
  tm.fields.interleave = TMA_INTERLEAVE_16B;
  tm.fields.swizzle = TMA_SWIZZLE_128B;
  EXPECT_EQ(tm.validate(), nullptr);
  // 32-byte interleave with its required 32-byte swizzle.
  tm.fields.interleave = TMA_INTERLEAVE_32B;
  tm.fields.swizzle = TMA_SWIZZLE_32B;
  tm.fields.globalStrides[0] = 32;
  tm.fields.globalStrides[1] = 256;
  EXPECT_EQ(tm.validate(), nullptr);
}

TEST(TmaDescriptorValidationTest, IllegalDescriptors) {
  auto expect_bad = [](tensormap_descriptor_t tm) {
    EXPECT_NE(tm.validate(), nullptr);
  };
  auto tm = make_desc();
  tm.fields.tensorRank = 5;
  expect_bad(tm);
  tm = make_desc();
  tm.fields.globalAddress = 0;
  expect_bad(tm);
  tm = make_desc();
  tm.fields.globalAddress += 8; // not 16-byte aligned
  expect_bad(tm);
  tm = make_desc();
  tm.fields.tensorDataType = 13; // sub-byte packed type
  expect_bad(tm);
  tm = make_desc();
  tm.fields.interleave = 3;
  expect_bad(tm);
  tm = make_desc();
  tm.fields.oobFill = 2;
  expect_bad(tm);
  tm = make_desc();
  tm.fields.boxDim[0] = 0;
  expect_bad(tm);
  tm = make_desc();
  tm.fields.boxDim[1] = 257;
  expect_bad(tm);
  tm = make_desc();
  tm.fields.globalDim[1] = 0;
  expect_bad(tm);
  // A stored element stride of 0 reads as 1 (hardware minus-one
  // encoding; replace-built descriptors leave higher dims zeroed).
  tm = make_desc();
  tm.fields.elementStrides[1] = 0;
  EXPECT_EQ(tm.validate(), nullptr);
  EXPECT_EQ(tm.traversal_stride(1), 1u);
  tm = make_desc();
  tm.fields.elementStrides[1] = 9;
  expect_bad(tm);
  tm = make_desc();
  tm.fields.globalStrides[0] = 24; // not a multiple of 16
  expect_bad(tm);
  tm = make_desc();
  tm.fields.globalStrides[0] = 1ull << 40;
  expect_bad(tm);
  tm = make_desc();
  tm.fields.boxDim[0] = 60; // 120 bytes: not a multiple of 16
  expect_bad(tm);
  tm = make_desc();
  tm.fields.swizzle = TMA_SWIZZLE_64B; // inner 128 > 64
  expect_bad(tm);
  tm = make_desc();
  tm.fields.swizzle = TMA_SWIZZLE_96B; // inner 128 > 96
  expect_bad(tm);
  tm = make_desc();
  tm.fields.swizzle = 8;
  expect_bad(tm);
  // Interleave requires rank >= 3.
  tm = make_desc();
  tm.fields.interleave = TMA_INTERLEAVE_16B;
  expect_bad(tm);
  // 96-byte swizzle forbids interleave.
  tm = make_desc();
  tm.fields.tensorRank = 2;
  tm.fields.boxDim[0] = 48;
  tm.fields.boxDim[2] = 1;
  tm.fields.globalDim[2] = 1;
  tm.fields.globalStrides[1] = 1024;
  tm.fields.elementStrides[2] = 1;
  tm.fields.interleave = TMA_INTERLEAVE_16B;
  tm.fields.swizzle = TMA_SWIZZLE_96B;
  expect_bad(tm);
  // 32-byte interleave requires 32-byte swizzle and 32-byte alignment.
  tm.fields.interleave = TMA_INTERLEAVE_32B;
  tm.fields.swizzle = TMA_SWIZZLE_128B;
  tm.fields.globalStrides[0] = 128;
  expect_bad(tm);
  tm.fields.swizzle = TMA_SWIZZLE_32B;
  tm.fields.globalStrides[0] = 16; // stride not 32-byte aligned
  expect_bad(tm);
}

TEST(TmaTraversalStrideTest, LoadedExtentsAndTileSize) {
  auto tm = make_desc();
  tm.fields.elementStrides[1] = 3; // box 8 -> ceil(8/3) = 3 rows
  EXPECT_EQ(tm.loaded_box_dim(0), 64u);
  EXPECT_EQ(tm.loaded_box_dim(1), 3u);
  EXPECT_EQ(tm.get_tile_size_bytes(), 64u * 3u * 2u);
  // Dimension-0 stride is ignored without interleave...
  tm.fields.elementStrides[0] = 4;
  EXPECT_EQ(tm.traversal_stride(0), 1u);
  EXPECT_EQ(tm.loaded_box_dim(0), 64u);
  // ...and honored with an interleaved layout.
  tm.fields.tensorRank = 2;
  tm.fields.boxDim[2] = 1;
  tm.fields.globalDim[2] = 1;
  tm.fields.globalStrides[1] = 1024;
  tm.fields.elementStrides[2] = 1;
  tm.fields.interleave = TMA_INTERLEAVE_16B;
  EXPECT_EQ(tm.traversal_stride(0), 4u);
  EXPECT_EQ(tm.loaded_box_dim(0), 16u);
  EXPECT_EQ(tm.get_tile_size_bytes(), 16u * 3u * 2u);
}

TEST(TmaTraversalStrideTest, ElementSizes) {
  auto tm = make_desc();
  tm.fields.tensorDataType = TMA_DTYPE_S64;
  EXPECT_EQ(tm.get_element_size(), 8u);
  tm.fields.tensorDataType = TMA_DTYPE_S32;
  EXPECT_EQ(tm.get_element_size(), 4u);
  tm.fields.tensorDataType = TMA_DTYPE_TF32_FTZ;
  EXPECT_EQ(tm.get_element_size(), 4u);
}
