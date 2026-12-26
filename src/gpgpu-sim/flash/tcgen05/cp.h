#ifndef FLASH_GPGPU_SIM_TCGEN05_CP_H
#define FLASH_GPGPU_SIM_TCGEN05_CP_H

#include <array>
#include <cstdint>
#include <vector>

namespace flash_gpgpu_sim {

// tcgen05.cp data-movement shapes (PTX ISA, Tensor Memory Data Movement
// Instructions). The shape is "<lanes>x<bits per lane>".
enum class tcgen05_cp_shape_t {
  k128x256b,
  k4x256b,
  k128x128b,
  k64x128b,
  k32x128b,
};

enum class tcgen05_cp_multicast_t {
  kNone,
  kWarpx2_02_13,
  kWarpx2_01_23,
  kWarpx4,
};

// Optional decompression source format. The destination format is always
// .b8x16 when a source format is present.
enum class tcgen05_cp_src_fmt_t {
  kNone,
  kB6x16P32,
  kB4x16P64,
};

inline uint32_t tcgen05_cp_shape_rows(tcgen05_cp_shape_t shape) {
  switch (shape) {
  case tcgen05_cp_shape_t::k128x256b:
  case tcgen05_cp_shape_t::k128x128b:
    return 128;
  case tcgen05_cp_shape_t::k64x128b:
    return 64;
  case tcgen05_cp_shape_t::k32x128b:
    return 32;
  case tcgen05_cp_shape_t::k4x256b:
    return 4;
  }
  return 0;
}

inline uint32_t tcgen05_cp_shape_words_per_row(tcgen05_cp_shape_t shape) {
  switch (shape) {
  case tcgen05_cp_shape_t::k128x256b:
  case tcgen05_cp_shape_t::k4x256b:
    return 8;  // 256 bits per lane.
  case tcgen05_cp_shape_t::k128x128b:
  case tcgen05_cp_shape_t::k64x128b:
  case tcgen05_cp_shape_t::k32x128b:
    return 4;  // 128 bits per lane.
  }
  return 0;
}

// Returns nullptr when the qualifier combination is PTX-legal, otherwise a
// static string naming the violated constraint. Per PTX ISA:
//   .64x128b requires .warpx2::02_13 or .warpx2::01_23
//   .32x128b requires .warpx4
// and no other shape takes a multicast qualifier. Decompression requires
// the .b8x16 destination format paired with exactly one source format;
// the counts let the caller reject duplicated or unpaired format
// qualifiers instead of silently ignoring them.
inline const char *tcgen05_cp_qualifier_error(tcgen05_cp_shape_t shape,
                                              tcgen05_cp_multicast_t multicast,
                                              unsigned dst_fmt_count,
                                              unsigned src_fmt_count) {
  switch (shape) {
  case tcgen05_cp_shape_t::k64x128b:
    if (multicast != tcgen05_cp_multicast_t::kWarpx2_02_13 &&
        multicast != tcgen05_cp_multicast_t::kWarpx2_01_23)
      return "tcgen05.cp .64x128b requires .warpx2::02_13 or "
             ".warpx2::01_23";
    break;
  case tcgen05_cp_shape_t::k32x128b:
    if (multicast != tcgen05_cp_multicast_t::kWarpx4)
      return "tcgen05.cp .32x128b requires .warpx4";
    break;
  case tcgen05_cp_shape_t::k128x256b:
  case tcgen05_cp_shape_t::k4x256b:
  case tcgen05_cp_shape_t::k128x128b:
    if (multicast != tcgen05_cp_multicast_t::kNone)
      return "tcgen05.cp multicast qualifier is only legal with "
             ".64x128b and .32x128b";
    break;
  }
  if (dst_fmt_count > 1 || src_fmt_count > 1)
    return "tcgen05.cp takes at most one .dst_fmt and one .src_fmt";
  if ((dst_fmt_count == 1) != (src_fmt_count == 1))
    return "tcgen05.cp decompression requires .b8x16 paired with "
           ".b6x16_p32 or .b4x16_p64";
  return nullptr;
}

// Decompress one 16-byte chunk. The source chunk holds 16 sub-byte
// elements packed contiguously, little-endian (element 0 in the lowest
// bits), followed by padding that is ignored: 16x6 bits + 32 padding bits
// for .b6x16_p32, 16x4 bits + 64 padding bits for .b4x16_p64. Each
// element is widened into its own byte container with the value in the
// low bits and zeros above, matching the byte-container layout the
// tensor core expects for 4/6-bit operands in TMEM (the same layout as
// the e2m3x2/e3m2x2 packed register formats, where each .b8 element
// carries the 6-bit value with the two MSBs zero). This is a structural
// widening, not a floating-point format conversion: the instruction
// descriptor of a consuming tcgen05.mma still names the element type.
inline std::array<uint32_t, 4>
tcgen05_cp_decompress_chunk(const std::array<uint32_t, 4> &src,
                            tcgen05_cp_src_fmt_t fmt) {
  const uint32_t elem_bits = fmt == tcgen05_cp_src_fmt_t::kB6x16P32 ? 6 : 4;
  const uint32_t elem_mask = (1u << elem_bits) - 1;
  std::array<uint32_t, 4> dst = {0, 0, 0, 0};
  for (uint32_t i = 0; i < 16; ++i) {
    const uint32_t bit = i * elem_bits;
    const uint32_t word = bit / 32;
    const uint32_t shift = bit % 32;
    uint32_t value = src[word] >> shift;
    if (shift + elem_bits > 32 && word + 1 < src.size())
      value |= src[word + 1] << (32 - shift);
    value &= elem_mask;
    dst[i / 4] |= value << (8 * (i % 4));
  }
  return dst;
}

// Apply decompression in place to a rows x words_per_row tile. Every row
// is a whole number of 16-byte (4-word) chunks for all cp shapes.
inline void tcgen05_cp_decompress_tile(std::vector<uint32_t> *values,
                                       uint32_t rows, uint32_t words_per_row,
                                       tcgen05_cp_src_fmt_t fmt) {
  if (fmt == tcgen05_cp_src_fmt_t::kNone)
    return;
  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t chunk = 0; chunk < words_per_row / 4; ++chunk) {
      const uint32_t base = row * words_per_row + chunk * 4;
      std::array<uint32_t, 4> src = {(*values)[base], (*values)[base + 1],
                                     (*values)[base + 2], (*values)[base + 3]};
      std::array<uint32_t, 4> dst = tcgen05_cp_decompress_chunk(src, fmt);
      for (uint32_t i = 0; i < 4; ++i)
        (*values)[base + i] = dst[i];
    }
  }
}

// Expand a multicast tile to the full 128 TMEM lanes. TMEM lanes are
// grouped in four warp blocks of 32 lanes. PTX ISA: with a .warpx2
// qualifier "the data being copied is multicasted into warp pairs and
// each warp in the warp pair receive half of the data", so each pair
// receives a full copy of the 64-row tile, split across its two warps:
//   .warpx2::02_13 pairs (0,2) and (1,3):
//     warp0 = rows 0..31, warp2 = rows 32..63,
//     warp1 = rows 0..31, warp3 = rows 32..63
//   .warpx2::01_23 pairs (0,1) and (2,3):
//     warp0 = rows 0..31, warp1 = rows 32..63,
//     warp2 = rows 0..31, warp3 = rows 32..63
// With .warpx4 the 32-row tile is multicasted into all four warps.
// Returns the input unchanged (rows lanes) when there is no multicast.
inline std::vector<uint32_t>
tcgen05_cp_expand_multicast(const std::vector<uint32_t> &values, uint32_t rows,
                            uint32_t words_per_row,
                            tcgen05_cp_multicast_t multicast) {
  if (multicast == tcgen05_cp_multicast_t::kNone)
    return values;
  std::vector<uint32_t> expanded(128 * words_per_row, 0);
  for (uint32_t warp = 0; warp < 4; ++warp) {
    uint32_t src_row_base = 0;
    switch (multicast) {
    case tcgen05_cp_multicast_t::kWarpx2_02_13:
      // First half goes to warps 0 and 1, second half to warps 2 and 3.
      src_row_base = (warp >= 2) ? 32 : 0;
      break;
    case tcgen05_cp_multicast_t::kWarpx2_01_23:
      // First half goes to warps 0 and 2, second half to warps 1 and 3.
      src_row_base = (warp & 1) ? 32 : 0;
      break;
    case tcgen05_cp_multicast_t::kWarpx4:
    case tcgen05_cp_multicast_t::kNone:
      src_row_base = 0;
      break;
    }
    for (uint32_t row = 0; row < 32; ++row) {
      const uint32_t src = (src_row_base + row) * words_per_row;
      const uint32_t dst = (warp * 32 + row) * words_per_row;
      for (uint32_t i = 0; i < words_per_row; ++i)
        expanded[dst + i] = values[src + i];
    }
  }
  (void)rows;
  return expanded;
}

} // namespace flash_gpgpu_sim

#endif
