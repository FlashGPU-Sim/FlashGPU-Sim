#include <gtest/gtest.h>

#include "gpgpu-sim/flash/tcgen05/cp.h"

#include <cstdint>
#include <vector>

using namespace flash_gpgpu_sim;

namespace {

// Pack 16 element values into a 16-byte source chunk, little-endian,
// with the padding bytes filled with a sentinel that must be ignored.
std::array<uint32_t, 4> pack_chunk(const std::vector<uint32_t> &elems,
                                   uint32_t elem_bits) {
  std::array<uint32_t, 4> words = {0xdeadbeefu, 0xdeadbeefu, 0xdeadbeefu,
                                   0xdeadbeefu};
  const uint32_t data_bits = 16 * elem_bits;
  for (uint32_t bit = 0; bit < data_bits; ++bit) {
    const uint32_t elem = elems[bit / elem_bits];
    const uint32_t value = (elem >> (bit % elem_bits)) & 1u;
    uint32_t &word = words[bit / 32];
    if (value)
      word |= 1u << (bit % 32);
    else
      word &= ~(1u << (bit % 32));
  }
  return words;
}

std::vector<uint32_t> unpack_bytes(const std::array<uint32_t, 4> &words) {
  std::vector<uint32_t> bytes;
  for (uint32_t i = 0; i < 16; ++i)
    bytes.push_back((words[i / 4] >> (8 * (i % 4))) & 0xffu);
  return bytes;
}

std::vector<uint32_t> sequence(uint32_t first, uint32_t count) {
  std::vector<uint32_t> values;
  for (uint32_t i = 0; i < count; ++i) values.push_back(first + i);
  return values;
}

}  // namespace

TEST(Tcgen05CpTest, ShapeTable) {
  EXPECT_EQ(tcgen05_cp_shape_rows(tcgen05_cp_shape_t::k128x256b), 128u);
  EXPECT_EQ(tcgen05_cp_shape_words_per_row(tcgen05_cp_shape_t::k128x256b), 8u);
  EXPECT_EQ(tcgen05_cp_shape_rows(tcgen05_cp_shape_t::k4x256b), 4u);
  EXPECT_EQ(tcgen05_cp_shape_words_per_row(tcgen05_cp_shape_t::k4x256b), 8u);
  EXPECT_EQ(tcgen05_cp_shape_rows(tcgen05_cp_shape_t::k128x128b), 128u);
  EXPECT_EQ(tcgen05_cp_shape_words_per_row(tcgen05_cp_shape_t::k128x128b), 4u);
  EXPECT_EQ(tcgen05_cp_shape_rows(tcgen05_cp_shape_t::k64x128b), 64u);
  EXPECT_EQ(tcgen05_cp_shape_words_per_row(tcgen05_cp_shape_t::k64x128b), 4u);
  EXPECT_EQ(tcgen05_cp_shape_rows(tcgen05_cp_shape_t::k32x128b), 32u);
  EXPECT_EQ(tcgen05_cp_shape_words_per_row(tcgen05_cp_shape_t::k32x128b), 4u);
}

TEST(Tcgen05CpTest, QualifierValidation) {
  using shape = tcgen05_cp_shape_t;
  using mc = tcgen05_cp_multicast_t;
  // Legal combinations.
  EXPECT_EQ(tcgen05_cp_qualifier_error(shape::k128x256b, mc::kNone, 0, 0),
            nullptr);
  EXPECT_EQ(tcgen05_cp_qualifier_error(shape::k4x256b, mc::kNone, 1, 1),
            nullptr);
  EXPECT_EQ(tcgen05_cp_qualifier_error(shape::k128x128b, mc::kNone, 1, 1),
            nullptr);
  EXPECT_EQ(
      tcgen05_cp_qualifier_error(shape::k64x128b, mc::kWarpx2_02_13, 0, 0),
      nullptr);
  EXPECT_EQ(
      tcgen05_cp_qualifier_error(shape::k64x128b, mc::kWarpx2_01_23, 1, 1),
      nullptr);
  EXPECT_EQ(tcgen05_cp_qualifier_error(shape::k32x128b, mc::kWarpx4, 1, 1),
            nullptr);
  // 64x128b / 32x128b without (or with the wrong) multicast.
  EXPECT_NE(tcgen05_cp_qualifier_error(shape::k64x128b, mc::kNone, 0, 0),
            nullptr);
  EXPECT_NE(tcgen05_cp_qualifier_error(shape::k64x128b, mc::kWarpx4, 0, 0),
            nullptr);
  EXPECT_NE(tcgen05_cp_qualifier_error(shape::k32x128b, mc::kNone, 0, 0),
            nullptr);
  EXPECT_NE(
      tcgen05_cp_qualifier_error(shape::k32x128b, mc::kWarpx2_02_13, 0, 0),
      nullptr);
  // Multicast on shapes that do not take it.
  EXPECT_NE(
      tcgen05_cp_qualifier_error(shape::k128x128b, mc::kWarpx4, 0, 0),
      nullptr);
  EXPECT_NE(
      tcgen05_cp_qualifier_error(shape::k128x256b, mc::kWarpx2_01_23, 0, 0),
      nullptr);
  EXPECT_NE(tcgen05_cp_qualifier_error(shape::k4x256b, mc::kWarpx4, 0, 0),
            nullptr);
  // Unpaired or duplicated decompression formats.
  EXPECT_NE(tcgen05_cp_qualifier_error(shape::k128x128b, mc::kNone, 1, 0),
            nullptr);
  EXPECT_NE(tcgen05_cp_qualifier_error(shape::k128x128b, mc::kNone, 0, 1),
            nullptr);
  EXPECT_NE(tcgen05_cp_qualifier_error(shape::k128x128b, mc::kNone, 2, 1),
            nullptr);
  EXPECT_NE(tcgen05_cp_qualifier_error(shape::k128x128b, mc::kNone, 1, 2),
            nullptr);
}

TEST(Tcgen05CpTest, DecompressB4x16P64) {
  // All 16 nibble values, in order; padding bytes are sentinel-filled.
  std::vector<uint32_t> elems = sequence(0, 16);
  auto src = pack_chunk(elems, 4);
  auto dst = tcgen05_cp_decompress_chunk(src, tcgen05_cp_src_fmt_t::kB4x16P64);
  EXPECT_EQ(unpack_bytes(dst), elems);
  // Byte containers carry the value in the low nibble, zeros above.
  for (uint32_t word : dst) EXPECT_EQ(word & 0xf0f0f0f0u, 0u);
}

TEST(Tcgen05CpTest, DecompressB4ElementOrder) {
  // Element 0 is the low nibble of byte 0, element 1 the high nibble.
  std::array<uint32_t, 4> src = {0x00000021u, 0, 0, 0};
  auto dst = tcgen05_cp_decompress_chunk(src, tcgen05_cp_src_fmt_t::kB4x16P64);
  EXPECT_EQ(dst[0] & 0xffu, 1u);
  EXPECT_EQ((dst[0] >> 8) & 0xffu, 2u);
  EXPECT_EQ(dst[0] >> 16, 0u);
}

TEST(Tcgen05CpTest, DecompressB6x16P32) {
  std::vector<uint32_t> elems;
  for (uint32_t i = 0; i < 16; ++i) elems.push_back((i * 7 + 3) & 0x3fu);
  elems[0] = 0;
  elems[15] = 0x3f;
  auto src = pack_chunk(elems, 6);
  auto dst = tcgen05_cp_decompress_chunk(src, tcgen05_cp_src_fmt_t::kB6x16P32);
  EXPECT_EQ(unpack_bytes(dst), elems);
  for (uint32_t word : dst) EXPECT_EQ(word & 0xc0c0c0c0u, 0u);
}

TEST(Tcgen05CpTest, DecompressB6CrossesWordBoundaries) {
  // Element 5 occupies bits 30..35, straddling words 0 and 1; element 10
  // occupies bits 60..65, straddling words 1 and 2.
  std::vector<uint32_t> elems(16, 0);
  elems[5] = 0x2a;
  elems[10] = 0x15;
  auto src = pack_chunk(elems, 6);
  auto dst = tcgen05_cp_decompress_chunk(src, tcgen05_cp_src_fmt_t::kB6x16P32);
  EXPECT_EQ(unpack_bytes(dst), elems);
}

TEST(Tcgen05CpTest, DecompressTileMultipleChunksPerRow) {
  // 256b rows hold two 16-byte chunks; each decompresses independently.
  std::vector<uint32_t> tile;
  auto chunk0 = pack_chunk(sequence(0, 16), 4);
  auto chunk1 = pack_chunk(sequence(15, 16), 4);  // wraps past 15 in pack
  // sequence(15,16) values exceed 4 bits; pack_chunk keeps low bits via
  // the per-bit extraction, so element i is (15 + i) & 0xf.
  tile.insert(tile.end(), chunk0.begin(), chunk0.end());
  tile.insert(tile.end(), chunk1.begin(), chunk1.end());
  tcgen05_cp_decompress_tile(&tile, 1, 8, tcgen05_cp_src_fmt_t::kB4x16P64);
  std::array<uint32_t, 4> first = {tile[0], tile[1], tile[2], tile[3]};
  std::array<uint32_t, 4> second = {tile[4], tile[5], tile[6], tile[7]};
  EXPECT_EQ(unpack_bytes(first), sequence(0, 16));
  std::vector<uint32_t> expected_second;
  for (uint32_t i = 0; i < 16; ++i) expected_second.push_back((15 + i) & 0xf);
  EXPECT_EQ(unpack_bytes(second), expected_second);
}

TEST(Tcgen05CpTest, DecompressNoneIsIdentity) {
  std::vector<uint32_t> tile = sequence(100, 8);
  std::vector<uint32_t> copy = tile;
  tcgen05_cp_decompress_tile(&tile, 2, 4, tcgen05_cp_src_fmt_t::kNone);
  EXPECT_EQ(tile, copy);
}

TEST(Tcgen05CpTest, MulticastWarpx4Replicates32Rows) {
  std::vector<uint32_t> tile = sequence(0, 32 * 4);
  auto expanded = tcgen05_cp_expand_multicast(
      tile, 32, 4, tcgen05_cp_multicast_t::kWarpx4);
  ASSERT_EQ(expanded.size(), 128u * 4u);
  for (uint32_t warp = 0; warp < 4; ++warp)
    for (uint32_t i = 0; i < 32 * 4; ++i)
      EXPECT_EQ(expanded[warp * 32 * 4 + i], tile[i]);
}

TEST(Tcgen05CpTest, MulticastWarpx2_02_13) {
  // Pairs (0,2) and (1,3): warps 0,1 get rows 0..31; warps 2,3 get
  // rows 32..63.
  std::vector<uint32_t> tile = sequence(0, 64 * 4);
  auto expanded = tcgen05_cp_expand_multicast(
      tile, 64, 4, tcgen05_cp_multicast_t::kWarpx2_02_13);
  ASSERT_EQ(expanded.size(), 128u * 4u);
  const uint32_t src_base[4] = {0, 0, 32, 32};
  for (uint32_t warp = 0; warp < 4; ++warp)
    for (uint32_t row = 0; row < 32; ++row)
      for (uint32_t i = 0; i < 4; ++i)
        EXPECT_EQ(expanded[(warp * 32 + row) * 4 + i],
                  tile[(src_base[warp] + row) * 4 + i]);
}

TEST(Tcgen05CpTest, MulticastWarpx2_01_23) {
  // Pairs (0,1) and (2,3): warps 0,2 get rows 0..31; warps 1,3 get
  // rows 32..63. This must differ from the 02_13 mapping.
  std::vector<uint32_t> tile = sequence(0, 64 * 4);
  auto expanded = tcgen05_cp_expand_multicast(
      tile, 64, 4, tcgen05_cp_multicast_t::kWarpx2_01_23);
  ASSERT_EQ(expanded.size(), 128u * 4u);
  const uint32_t src_base[4] = {0, 32, 0, 32};
  for (uint32_t warp = 0; warp < 4; ++warp)
    for (uint32_t row = 0; row < 32; ++row)
      for (uint32_t i = 0; i < 4; ++i)
        EXPECT_EQ(expanded[(warp * 32 + row) * 4 + i],
                  tile[(src_base[warp] + row) * 4 + i]);
  auto other = tcgen05_cp_expand_multicast(
      tile, 64, 4, tcgen05_cp_multicast_t::kWarpx2_02_13);
  EXPECT_NE(expanded, other);
}

TEST(Tcgen05CpTest, MulticastNoneIsIdentity) {
  std::vector<uint32_t> tile = sequence(7, 128 * 4);
  auto expanded = tcgen05_cp_expand_multicast(
      tile, 128, 4, tcgen05_cp_multicast_t::kNone);
  EXPECT_EQ(expanded, tile);
}
