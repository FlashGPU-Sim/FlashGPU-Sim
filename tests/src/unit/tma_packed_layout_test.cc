#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <set>
#include <vector>

#include "../../../src/gpgpu-sim/flash/tma_packed_layout.h"

using namespace flash_gpgpu_sim;

namespace {

tensormap_descriptor_t make_desc(uint32_t rank, uint32_t dtype) {
  tensormap_descriptor_t tm;
  std::memset(&tm, 0, sizeof(tm));
  tm.fields.globalAddress = 0x10000;
  tm.fields.tensorRank = rank - 1;
  tm.fields.tensorDataType = dtype;
  for (int i = 0; i < 5; ++i) {
    tm.fields.globalDim[i] = 64;
    tm.fields.boxDim[i] = 8;
    tm.fields.elementStrides[i] = 1;
    tm.fields.globalStrides[i] = 4096;
  }
  return tm;
}

uint64_t plan_smem_sum(const tma_plan &plan) {
  uint64_t sum = 0;
  for (const auto &segment : plan.segments)
    sum += segment.smem_size;
  return sum;
}

std::string validate(const tensormap_descriptor_t &tm, tma_load_mode mode,
                     bool is_load = true, bool is_reduce = false,
                     int32_t coord0 = 0) {
  const int32_t coords[5] = {coord0, 0, 0, 0, 0};
  return tma_validate_descriptor(tm, mode, is_load, is_reduce, coords);
}

}  // namespace

TEST(TmaSwizzleTest, InvolutionAndBijectiveForAllModes) {
  for (uint32_t mode = 0; mode <= TMA_SWIZZLE_128B_ATOM_64B; ++mode) {
    for (uint32_t base : {0u, 128u, 256u, 384u, 1024u}) {
      std::set<uint64_t> seen;
      for (uint64_t offset = 0; offset < 4096; offset += 8) {
        const uint64_t swizzled = tma_swizzled_offset(offset, base, mode);
        EXPECT_LT(swizzled, 4096u) << "mode " << mode;
        EXPECT_EQ(tma_swizzled_offset(swizzled, base, mode), offset)
            << "mode " << mode << " base " << base;
        seen.insert(swizzled);
      }
      EXPECT_EQ(seen.size(), 512u) << "mode " << mode;
    }
  }
}

TEST(TmaSwizzleTest, KnownPermutations) {
  // 32B/96B: line 1 swaps 16B chunks 0<->1, 2<->3, ...
  EXPECT_EQ(tma_swizzled_offset(128, 0, TMA_SWIZZLE_32B), 144u);
  EXPECT_EQ(tma_swizzled_offset(128, 0, TMA_SWIZZLE_96B), 144u);
  EXPECT_EQ(tma_swizzled_offset(0, 0, TMA_SWIZZLE_96B), 0u);
  // Base phase: a tile starting one line in is permuted as line 1.
  EXPECT_EQ(tma_swizzled_offset(0, 128, TMA_SWIZZLE_32B), 16u);
  // 128B: line 3 XORs chunk index with 3.
  EXPECT_EQ(tma_swizzled_offset(3 * 128, 0, TMA_SWIZZLE_128B), 3 * 128 + 48);
  // Atom32 keeps 32B atoms intact: line 1 swaps atoms 0<->1.
  EXPECT_EQ(tma_swizzled_offset(128, 0, TMA_SWIZZLE_128B_ATOM_32B), 128 + 32);
  EXPECT_EQ(tma_swizzled_offset(128 + 16, 0, TMA_SWIZZLE_128B_ATOM_32B),
            128 + 48);
  // Flip additionally swaps 8B halves inside chunks on odd lines.
  EXPECT_EQ(tma_swizzled_offset(128, 0, TMA_SWIZZLE_128B_ATOM_32B_FLIP_8B),
            128 + 32 + 8);
  EXPECT_EQ(tma_swizzled_offset(0, 0, TMA_SWIZZLE_128B_ATOM_32B_FLIP_8B), 0u);
  // Atom64: line 1 swaps 64B halves.
  EXPECT_EQ(tma_swizzled_offset(128, 0, TMA_SWIZZLE_128B_ATOM_64B), 128 + 64);
  EXPECT_EQ(tma_swizzled_offset(128 + 32, 0, TMA_SWIZZLE_128B_ATOM_64B),
            128 + 96);
  EXPECT_EQ(tma_swizzle_inner_limit_bytes(TMA_SWIZZLE_96B), 96u);
  EXPECT_FALSE(tma_swizzle_mode_valid(8));
}

TEST(TmaSubbyteTest, GroupTransforms) {
  uint8_t global[12];
  uint8_t smem[16];
  for (int i = 0; i < 12; ++i)
    global[i] = static_cast<uint8_t>(0xa0 + i);

  std::memset(smem, 0xff, sizeof(smem));
  tma_subbyte_expand_group(TMA_DTYPE_B4X16_P64, global, smem);
  EXPECT_EQ(std::memcmp(smem, global, 8), 0);
  for (int i = 8; i < 16; ++i)
    EXPECT_EQ(smem[i], 0) << "padding must be deterministic zero";

  std::memset(smem, 0xff, sizeof(smem));
  tma_subbyte_expand_group(TMA_DTYPE_B6X16, global, smem);
  EXPECT_EQ(std::memcmp(smem, global, 12), 0);
  for (int i = 12; i < 16; ++i)
    EXPECT_EQ(smem[i], 0);

  // .b6p2x16 store: low 6 bits of each shared byte, LSB-first.
  uint8_t lanes[16];
  for (int i = 0; i < 16; ++i)
    lanes[i] = static_cast<uint8_t>(0xc0 | i);  // padding bits set
  uint8_t packed[12];
  tma_subbyte_pack_group(TMA_DTYPE_B6X16, lanes, packed);
  // Lane 0 = 0, lane 1 = 1 at bit 6, lane 2 = 2 at bit 12.
  EXPECT_EQ(packed[0], 0x40);
  EXPECT_EQ(packed[1], 0x20);
  // Round trip through a bit reader.
  for (int lane = 0; lane < 16; ++lane) {
    const unsigned bit = lane * 6;
    uint32_t value = packed[bit / 8] >> (bit % 8);
    if (bit % 8 > 2)
      value |= uint32_t{packed[bit / 8 + 1]} << (8 - bit % 8);
    EXPECT_EQ(value & 0x3f, static_cast<uint32_t>(lane));
  }

  EXPECT_EQ(tma_subbyte_global_group_bytes(TMA_DTYPE_B4X16), 8u);
  EXPECT_EQ(tma_subbyte_smem_group_bytes(TMA_DTYPE_B4X16), 8u);
  EXPECT_EQ(tma_subbyte_smem_group_bytes(TMA_DTYPE_B4X16_P64), 16u);
  EXPECT_EQ(tma_subbyte_global_group_bytes(TMA_DTYPE_B6X16), 12u);
}

TEST(TmaValidationTest, SubbyteMatrix) {
  auto tm = make_desc(2, TMA_DTYPE_B4X16_P64);
  tm.fields.globalDim[0] = 256;
  tm.fields.boxDim[0] = 128;
  tm.fields.boxDim[1] = 4;
  tm.fields.globalStrides[0] = 128;  // 32B aligned
  EXPECT_EQ(validate(tm, tma_load_mode::kTile), "");
  EXPECT_NE(validate(tm, tma_load_mode::kTile, false).find("store direction"),
            std::string::npos);
  EXPECT_NE(validate(tm, tma_load_mode::kTile, true, true).find("reduction"),
            std::string::npos);
  tm.fields.oobFill = TMA_OOB_NAN;
  EXPECT_NE(validate(tm, tma_load_mode::kTile).find("OOB-NaN"),
            std::string::npos);
  tm.fields.oobFill = TMA_OOB_ZERO;
  tm.fields.boxDim[0] = 64;
  EXPECT_NE(validate(tm, tma_load_mode::kTile).find("128 lanes"),
            std::string::npos);
  tm.fields.boxDim[0] = 128;
  EXPECT_NE(validate(tm, tma_load_mode::kTile, true, false, 64)
                .find("multiple of 128"),
            std::string::npos);
  tm.fields.swizzle = TMA_SWIZZLE_96B;
  EXPECT_NE(validate(tm, tma_load_mode::kTile).find("96-byte"),
            std::string::npos);
  tm.fields.swizzle = TMA_SWIZZLE_128B;
  EXPECT_EQ(validate(tm, tma_load_mode::kTile), "");
  tm.fields.interleave = TMA_INTERLEAVE_16B;
  EXPECT_NE(validate(tm, tma_load_mode::kTile).find("interleaved"),
            std::string::npos);

  auto b4 = make_desc(2, TMA_DTYPE_B4X16);
  b4.fields.boxDim[0] = 64;  // 32 shared bytes
  b4.fields.boxDim[1] = 2;
  EXPECT_EQ(validate(b4, tma_load_mode::kTile), "");
  EXPECT_EQ(validate(b4, tma_load_mode::kTile, false), "");
  b4.fields.boxDim[0] = 48;
  EXPECT_NE(validate(b4, tma_load_mode::kTile).find("multiple of 32"),
            std::string::npos);
}

TEST(TmaValidationTest, InterleaveAndSwizzleRules) {
  auto tm = make_desc(4, TMA_DTYPE_F16);
  tm.fields.boxDim[0] = 16;
  tm.fields.interleave = TMA_INTERLEAVE_32B;
  tm.fields.swizzle = TMA_SWIZZLE_128B;
  EXPECT_NE(validate(tm, tma_load_mode::kTile).find("32-byte swizzle"),
            std::string::npos);
  tm.fields.swizzle = TMA_SWIZZLE_32B;
  EXPECT_EQ(validate(tm, tma_load_mode::kTile), "");
  // Interleave is rejected for im2col::w modes.
  EXPECT_NE(validate(tm, tma_load_mode::kIm2colW).find("im2col::w"),
            std::string::npos);
  // 96B rules.
  tm.fields.interleave = TMA_INTERLEAVE_NONE;
  tm.fields.swizzle = TMA_SWIZZLE_96B;
  tm.fields.boxDim[0] = 48;  // 96 bytes
  EXPECT_EQ(validate(tm, tma_load_mode::kTile), "");
  tm.fields.boxDim[0] = 64;  // 128 bytes > 96
  EXPECT_NE(validate(tm, tma_load_mode::kTile).find("96-byte"),
            std::string::npos);
  // Flip is load-only.
  tm.fields.swizzle = TMA_SWIZZLE_128B_ATOM_32B_FLIP_8B;
  EXPECT_EQ(validate(tm, tma_load_mode::kTile), "");
  EXPECT_NE(validate(tm, tma_load_mode::kTile, false).find("load-only"),
            std::string::npos);
  // Rank < 3 interleave.
  auto tm2 = make_desc(2, TMA_DTYPE_F16);
  tm2.fields.interleave = TMA_INTERLEAVE_16B;
  EXPECT_NE(validate(tm2, tma_load_mode::kTile).find("rank >= 3"),
            std::string::npos);
}

TEST(TmaTilePlanTest, InterleavedChannelCompaction) {
  auto tm = make_desc(4, TMA_DTYPE_F16);
  tm.fields.globalDim[0] = 64;
  tm.fields.globalDim[1] = 4;
  tm.fields.globalDim[2] = 4;
  tm.fields.globalDim[3] = 2;
  tm.fields.boxDim[0] = 16;  // channel span
  tm.fields.boxDim[1] = 2;
  tm.fields.boxDim[2] = 1;
  tm.fields.boxDim[3] = 1;
  tm.fields.elementStrides[0] = 2;  // load channels 0,2,...,14
  tm.fields.interleave = TMA_INTERLEAVE_16B;
  tm.fields.swizzle = TMA_SWIZZLE_32B;
  tm.fields.globalStrides[0] = 128;
  tm.fields.globalStrides[1] = 512;
  tm.fields.globalStrides[2] = 2048;
  EXPECT_EQ(validate(tm, tma_load_mode::kTile), "");
  EXPECT_EQ(tm.loaded_box_dim(0), 8u);
  EXPECT_EQ(tm.get_tile_size_bytes(), 32u);  // 2 rows * 8ch * 2B

  const int32_t coords[5] = {0, 0, 0, 0, 0};
  const tma_plan plan = make_tma_tile_plan(tm, coords);
  EXPECT_TRUE(plan.error.empty());
  EXPECT_EQ(plan.size_bytes, 32u);
  EXPECT_EQ(plan_smem_sum(plan), plan.size_bytes);
  ASSERT_EQ(plan.segments.size(), 16u);
  for (int i = 0; i < 8; ++i) {
    EXPECT_TRUE(plan.segments[i].valid);
    EXPECT_EQ(plan.segments[i].global_addr,
              0x10000u + static_cast<uint64_t>(i * 2 * 2));
    EXPECT_EQ(plan.segments[i].smem_offset, static_cast<uint64_t>(i * 2));
  }
  // Second row starts one W stride later.
  EXPECT_EQ(plan.segments[8].global_addr, 0x10000u + 128u);
}

TEST(TmaTilePlanTest, OobFillAndTraversalStrides) {
  auto tm = make_desc(2, TMA_DTYPE_U8);
  tm.fields.globalDim[0] = 32;
  tm.fields.globalDim[1] = 4;
  tm.fields.boxDim[0] = 32;
  tm.fields.boxDim[1] = 8;         // span 8, stride 2 -> 4 rows
  tm.fields.elementStrides[1] = 2;
  tm.fields.globalStrides[0] = 64;
  const int32_t coords[5] = {16, 1, 0, 0, 0};  // rows y=1,3,5,7
  const tma_plan plan = make_tma_tile_plan(tm, coords);
  EXPECT_EQ(plan.size_bytes, 128u);
  EXPECT_EQ(plan_smem_sum(plan), plan.size_bytes);
  uint64_t valid_bytes = 0;
  for (const auto &segment : plan.segments)
    if (segment.valid)
      valid_bytes += segment.smem_size;
  // Two in-bounds rows, each half valid in x.
  EXPECT_EQ(valid_bytes, 32u);
}

TEST(TmaIm2colPlanTest, InterleavedIm2col) {
  auto tm = make_desc(4, TMA_DTYPE_F16);
  tm.fields.globalDim[0] = 64;  // C
  tm.fields.globalDim[1] = 4;   // W
  tm.fields.globalDim[2] = 4;   // H
  tm.fields.globalDim[3] = 2;   // N
  tm.fields.boxDim[0] = 16;     // channelsPerPixel (span)
  tm.fields.boxDim[1] = 8;      // pixelsPerColumn
  tm.fields.boxDim[2] =
      tensormap_descriptor_t::pack_im2col_corners(-1, -1);  // W
  tm.fields.boxDim[3] =
      tensormap_descriptor_t::pack_im2col_corners(-1, -1);  // H
  tm.fields.elementStrides[0] = 2;
  tm.fields.interleave = TMA_INTERLEAVE_16B;
  tm.fields.swizzle = TMA_SWIZZLE_32B;
  tm.fields.globalStrides[0] = 128;
  tm.fields.globalStrides[1] = 512;
  tm.fields.globalStrides[2] = 2048;
  EXPECT_EQ(validate(tm, tma_load_mode::kIm2col), "");
  EXPECT_EQ(tm.im2col_loaded_channels(), 8u);
  EXPECT_EQ(tm.get_im2col_row_bytes(), 16u);

  const int32_t coords[5] = {0, 0, 0, 0, 0};
  const int32_t info[3] = {0, 0, 0};
  const tma_plan plan =
      make_tma_im2col_plan(tm, coords, tma_load_mode::kIm2col, info);
  EXPECT_TRUE(plan.error.empty()) << plan.error;
  EXPECT_EQ(plan.size_bytes, 128u);  // 8 pixels * 16B
  EXPECT_EQ(plan_smem_sum(plan), plan.size_bytes);
  // Traversal starts at the instruction coordinates (W=0,H=0) inside
  // the window W,H in [-1,2], W fastest: pixels are (0,0), (1,0),
  // (2,0), then W wraps to -1 and H carries: (-1,1) is OOB fill and
  // (0,1) follows.  Channels 0,2,..,14 compact into each pixel row.
  for (int i = 0; i < 8; ++i) {
    EXPECT_TRUE(plan.segments[i].valid);
    EXPECT_EQ(plan.segments[i].global_addr,
              0x10000u + static_cast<uint64_t>(i * 4));
    EXPECT_EQ(plan.segments[i].smem_offset, static_cast<uint64_t>(i * 2));
    EXPECT_FALSE(plan.segments[3 * 8 + i].valid);
    EXPECT_TRUE(plan.segments[4 * 8 + i].valid);
    EXPECT_EQ(plan.segments[4 * 8 + i].global_addr,
              0x10000u + 512u + static_cast<uint64_t>(i * 4));
  }
}

TEST(TmaIm2colPlanTest, WideHaloAndW128Groups) {
  auto tm = make_desc(4, TMA_DTYPE_F16);
  tm.fields.globalDim[0] = 16;
  tm.fields.globalDim[1] = 256;
  tm.fields.globalDim[2] = 4;
  tm.fields.globalDim[3] = 1;
  tm.fields.boxDim[0] = 16;
  tm.fields.boxDim[1] = 4;  // pixelsPerColumn
  tm.fields.boxDim[2] = tensormap_descriptor_t::pack_im2col_corners(0, 0);
  tm.fields.boxDim[3] = tensormap_descriptor_t::pack_im2col_corners(0, 0);
  tm.fields.swizzle = TMA_SWIZZLE_32B;
  tm.fields.globalStrides[0] = 32;
  tm.fields.globalStrides[1] = 8192;
  tm.fields.globalStrides[2] = 32768;
  const int32_t coords[5] = {0, 10, 0, 0, 0};
  const int32_t info[3] = {2, 0, 0};  // wHalo=2, wOffset=0
  const tma_plan plan =
      make_tma_im2col_plan(tm, coords, tma_load_mode::kIm2colW, info);
  EXPECT_TRUE(plan.error.empty()) << plan.error;
  EXPECT_EQ(plan.size_bytes, 6 * 32u);
  EXPECT_EQ(plan_smem_sum(plan), plan.size_bytes);
  // Halo rows follow the last main pixel (W=13): W=14,15.
  EXPECT_EQ(plan.segments[4].global_addr, 0x10000u + 14 * 32u);
  EXPECT_EQ(plan.segments[5].global_addr, 0x10000u + 15 * 32u);

  const tma_plan plan128 =
      make_tma_im2col_plan(tm, coords, tma_load_mode::kIm2colW128, info);
  EXPECT_TRUE(plan128.error.empty()) << plan128.error;
  EXPECT_EQ(plan128.size_bytes, (128 + 8) * 32u);
  EXPECT_EQ(plan_smem_sum(plan128), plan128.size_bytes);
  // First halo row after group 0 (W=10..41) is W=42 at row 32.
  EXPECT_EQ(plan128.segments[32].global_addr, 0x10000u + 42 * 32u);
}

TEST(TmaIm2colPlanTest, NoOffsWStopsAfterOob) {
  auto tm = make_desc(3, TMA_DTYPE_U8);
  tm.fields.globalDim[0] = 16;  // C
  tm.fields.globalDim[1] = 4;   // W
  tm.fields.globalDim[2] = 2;   // N
  tm.fields.boxDim[0] = 16;
  tm.fields.boxDim[1] = 6;
  tm.fields.boxDim[2] = tensormap_descriptor_t::pack_im2col_corners(0, 0);
  tm.fields.globalStrides[0] = 16;
  tm.fields.globalStrides[1] = 64;
  const int32_t coords[5] = {0, 2, 0, 0, 0};  // W=2,3,4(OOB), then stop
  const int32_t info[3] = {0, 0, 0};
  const tma_plan plan =
      make_tma_im2col_plan(tm, coords, tma_load_mode::kIm2colNoOffsW, info);
  EXPECT_TRUE(plan.error.empty()) << plan.error;
  EXPECT_EQ(plan_smem_sum(plan), plan.size_bytes);
  ASSERT_EQ(plan.segments.size(), 6u);
  EXPECT_TRUE(plan.segments[0].valid);
  EXPECT_TRUE(plan.segments[1].valid);
  for (int i = 2; i < 6; ++i)
    EXPECT_FALSE(plan.segments[i].valid);
}

TEST(TmaSubbytePlanTest, PaddedSegmentsAccountPadding) {
  auto tm = make_desc(2, TMA_DTYPE_B6X16);
  tm.fields.globalDim[0] = 128;
  tm.fields.globalDim[1] = 4;
  tm.fields.boxDim[0] = 128;
  tm.fields.boxDim[1] = 2;
  tm.fields.globalStrides[0] = 96;  // 128 lanes * 6 bits = 96B
  EXPECT_EQ(tm.get_tile_size_bytes(), 256u);  // 2 rows * 128B smem
  const int32_t coords[5] = {0, 3, 0, 0, 0};  // second row OOB
  const tma_plan plan = make_tma_tile_plan(tm, coords);
  EXPECT_EQ(plan.size_bytes, 256u);
  EXPECT_EQ(plan_smem_sum(plan), plan.size_bytes);
  ASSERT_EQ(plan.segments.size(), 16u);
  for (int i = 0; i < 8; ++i) {
    EXPECT_TRUE(plan.segments[i].valid);
    EXPECT_EQ(plan.segments[i].global_size, 12u);
    EXPECT_EQ(plan.segments[i].smem_size, 16u);
    EXPECT_EQ(plan.segments[i].global_addr,
              0x10000u + 3 * 96u + static_cast<uint64_t>(i * 12));
  }
  for (int i = 8; i < 16; ++i)
    EXPECT_FALSE(plan.segments[i].valid);
}
