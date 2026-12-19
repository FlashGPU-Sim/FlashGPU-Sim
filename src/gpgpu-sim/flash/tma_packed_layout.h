#ifndef FLASH_GPGPU_SIM_TMA_PACKED_LAYOUT_H
#define FLASH_GPGPU_SIM_TMA_PACKED_LAYOUT_H

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "tensormap.h"

// Pure layout/transfer planning for the TMA corners that plain tiled
// transfers do not cover: interleaved layouts (dimension-0 traversal
// stride), im2col modes (including interleaved im2col), the 96-byte
// and 128-byte-atomicity swizzle modes, and the sub-byte packed
// element types (.b4x16, .b4x16_p64, .b6x16_p32 / .b6p2x16).
//
// Both the functional transfer and the timing AGU consume the segment
// plan produced here, so they cover exactly the same bytes: segment
// smem_size values sum to the shared-memory tile size (the mbarrier
// complete-tx count), valid segments name the global bytes that move,
// and invalid segments are out-of-bounds fill (loads) or skipped
// pixels (stores).  For padded sub-byte types a valid segment's
// smem_size exceeds its global_size by the padding the hardware
// appends on loads (or discards on .b6p2x16 stores); the AGU credits
// that difference as fill traffic so its byte accounting still sums
// to the tile size.
//
// Interleaved layouts: dimension 0 is the channel dimension.  With an
// interleaved layout the dimension-0 traversal stride selects which
// channels of each 16/32-byte slice are loaded (coord0, coord0+stride,
// ... within the box/channel span) and the loaded channels are
// compacted in shared memory, matching the driver contract that TMA
// loads ceil(boxDim[0]/elementStrides[0]) elements along dimension 0.
// The slice dimension itself is an ordinary tensor dimension in the
// descriptor (NC/8HWC8 as [C8, W, H, C/8, N] tiled, or the channel
// span of an im2col descriptor).  Interleave is not supported for
// .im2col::w / .im2col::w::128 (PTX ISA 5.5.6) and is rejected there.
//
// Sub-byte types (PTX ISA 5.5.1.1): dimensions count scalar lanes.
//   .b4x16      16 lanes in an 8-byte container, copied as-is both ways.
//   .b4x16_p64  load only: each 8-byte packed group lands in a 16-byte
//               shared slot with 8 bytes of padding appended.
//   .b6x16_p32  load: each 12-byte packed group lands in a 16-byte
//               shared slot with 4 bytes of padding appended.
//   .b6p2x16    store (same descriptor encoding as .b6x16_p32): each
//               shared byte holds one lane in its low 6 bits; the
//               lanes are packed contiguously into 12 global bytes.
// Padding bytes are uninitialized on hardware; the simulator writes
// zeros so results are deterministic.

namespace flash_gpgpu_sim {

enum class tma_load_mode {
  kTile,
  kIm2col,       // .im2col load, info = {offW, offH, offD}
  kIm2colW,      // .im2col::w load, info = {wHalo, wOffset}
  kIm2colW128,   // .im2col::w::128 load, info = {wHalo, wOffset}
  kIm2colNoOffs, // .im2col_no_offs store
  kIm2colNoOffsW // .im2col_no_offs::w store
};

inline bool tma_mode_is_im2col(tma_load_mode mode) {
  return mode != tma_load_mode::kTile;
}
inline bool tma_mode_is_w(tma_load_mode mode) {
  return mode == tma_load_mode::kIm2colW ||
         mode == tma_load_mode::kIm2colW128 ||
         mode == tma_load_mode::kIm2colNoOffsW;
}

// ---------------------------------------------------------------------
// Swizzle permutation (PTX ISA 5.5.7)
//
// Data is permuted in 16-byte chunks within each 128-byte
// shared-memory line; the chunk index is XORed with bits of the line
// index.  The line index includes the base phase of the destination
// tile ((smem_base / 128) % period), so a tile that does not sit on a
// pattern boundary is permuted exactly as hardware permutes it.  The
// mapping is an involution, so loads and stores share it.
//
//   mode          chunk XOR          period
//   32B / 96B     line & 1           2
//   64B           line & 3           4
//   128B          line & 7           8
//   128B atom32   (line & 3) << 1    4   (32-byte atoms intact)
//   128B atom32f  atom32 plus an 8-byte flip inside each 16-byte
//                 chunk on odd lines (load direction only)
//   128B atom64   (line & 1) << 2    2   (64-byte atoms intact)
//
// The 96B mode differs from 32B only in the legal inner extent
// (<= 96 bytes instead of <= 32); it requires no interleave and
// 16-byte atomicity and is encodable only through
// tensormap.replace.tile.swizzle_mode value 4.
// ---------------------------------------------------------------------

inline uint32_t tma_swizzle_inner_limit_bytes(uint32_t swizzle_mode) {
  switch (swizzle_mode) {
  case TMA_SWIZZLE_32B:
    return 32;
  case TMA_SWIZZLE_64B:
    return 64;
  case TMA_SWIZZLE_96B:
    return 96;
  case TMA_SWIZZLE_128B:
  case TMA_SWIZZLE_128B_ATOM_32B:
  case TMA_SWIZZLE_128B_ATOM_32B_FLIP_8B:
  case TMA_SWIZZLE_128B_ATOM_64B:
    return 128;
  default:
    return 0;
  }
}

inline bool tma_swizzle_mode_valid(uint32_t swizzle_mode) {
  return swizzle_mode == TMA_SWIZZLE_NONE ||
         tma_swizzle_inner_limit_bytes(swizzle_mode) != 0;
}

// Map a logical tile byte offset to its swizzled shared-memory offset
// relative to a tile base at smem_base_addr.  Byte-granular: bytes
// keep their position inside their 16-byte chunk (except the 8-byte
// flip sub-mode, which swaps the two halves of a chunk on odd lines).
inline uint64_t tma_swizzled_offset(uint64_t linear_offset,
                                    uint32_t smem_base_addr,
                                    uint32_t swizzle_mode) {
  uint32_t period = 0;
  uint32_t chunk_mask = 0;
  uint32_t chunk_shift = 0;
  bool flip_8b = false;
  switch (swizzle_mode) {
  case TMA_SWIZZLE_NONE:
    return linear_offset;
  case TMA_SWIZZLE_32B:
  case TMA_SWIZZLE_96B:
    period = 2;
    chunk_mask = 0x1;
    break;
  case TMA_SWIZZLE_64B:
    period = 4;
    chunk_mask = 0x3;
    break;
  case TMA_SWIZZLE_128B:
    period = 8;
    chunk_mask = 0x7;
    break;
  case TMA_SWIZZLE_128B_ATOM_32B:
  case TMA_SWIZZLE_128B_ATOM_32B_FLIP_8B:
    period = 4;
    chunk_mask = 0x3;
    chunk_shift = 1;
    flip_8b = swizzle_mode == TMA_SWIZZLE_128B_ATOM_32B_FLIP_8B;
    break;
  case TMA_SWIZZLE_128B_ATOM_64B:
    period = 2;
    chunk_mask = 0x1;
    chunk_shift = 2;
    break;
  default:
    return linear_offset; // validation rejects unknown modes earlier
  }
  const uint32_t base_offset = (smem_base_addr / 128u) % period;
  const uint64_t line = base_offset + (linear_offset >> 7);
  uint64_t result =
      linear_offset ^ ((line & chunk_mask) << (4 + chunk_shift));
  if (flip_8b && (line & 1u))
    result ^= 8u;
  return result;
}

// ---------------------------------------------------------------------
// Sub-byte packed transforms, one 16-lane group at a time.
// ---------------------------------------------------------------------

// Global bytes holding 16 packed lanes.
inline uint32_t tma_subbyte_global_group_bytes(uint32_t dtype) {
  switch (dtype) {
  case TMA_DTYPE_B4X16:
  case TMA_DTYPE_B4X16_P64:
    return 8;
  case TMA_DTYPE_B6X16:
    return 12;
  default:
    return 0;
  }
}
// Shared-memory bytes one 16-lane group occupies.
inline uint32_t tma_subbyte_smem_group_bytes(uint32_t dtype) {
  switch (dtype) {
  case TMA_DTYPE_B4X16:
    return 8;
  case TMA_DTYPE_B4X16_P64:
  case TMA_DTYPE_B6X16:
    return 16;
  default:
    return 0;
  }
}

// Load direction: expand one packed group into its shared slot.
// Padding is zero-filled (uninitialized on hardware).
inline void tma_subbyte_expand_group(uint32_t dtype, const uint8_t *global,
                                     uint8_t *smem) {
  const uint32_t global_bytes = tma_subbyte_global_group_bytes(dtype);
  const uint32_t smem_bytes = tma_subbyte_smem_group_bytes(dtype);
  std::memcpy(smem, global, global_bytes);
  if (smem_bytes > global_bytes)
    std::memset(smem + global_bytes, 0, smem_bytes - global_bytes);
}

// Store direction: pack one shared group into global bytes.  Only
// .b4x16 (copy) and .b6p2x16 (discard the 2 padding bits of each
// shared byte, pack the 6-bit lanes LSB-first) are legal stores;
// .b4x16_p64 stores are rejected during validation.
inline void tma_subbyte_pack_group(uint32_t dtype, const uint8_t *smem,
                                   uint8_t *global) {
  if (dtype == TMA_DTYPE_B6X16) {
    std::memset(global, 0, 12);
    for (unsigned lane = 0; lane < 16; ++lane) {
      const uint32_t value = smem[lane] & 0x3fu;
      const unsigned bit = lane * 6;
      global[bit / 8] |= static_cast<uint8_t>(value << (bit % 8));
      if (bit % 8 > 2)
        global[bit / 8 + 1] |=
            static_cast<uint8_t>(value >> (8 - bit % 8));
    }
    return;
  }
  std::memcpy(global, smem, tma_subbyte_global_group_bytes(dtype));
}

// ---------------------------------------------------------------------
// Descriptor validation for one transfer direction/mode.  Returns an
// empty string when legal, otherwise a precise reason.  This is the
// fail-closed gate: anything outside the implemented/spec'd space is
// rejected here instead of being silently misinterpreted.
// ---------------------------------------------------------------------

inline std::string tma_validate_descriptor(const tensormap_descriptor_t &tm,
                                           tma_load_mode mode, bool is_load,
                                           bool is_reduce,
                                           const int32_t coords[5]) {
  const auto &f = tm.fields;
  if (f.tensorRank > 4)
    return "tensor rank exceeds 5 dimensions";
  if (f.globalAddress == 0)
    return "global address is null";
  if (f.tensorDataType > TMA_DTYPE_B6X16)
    return "unsupported tensor element type";
  if (f.interleave > TMA_INTERLEAVE_32B)
    return "invalid interleave layout";
  if (!tma_swizzle_mode_valid(f.swizzle))
    return "invalid swizzle mode";
  if (f.oobFill > TMA_OOB_NAN)
    return "invalid out-of-bounds fill mode";
  const uint32_t dims = tm.num_dims();
  const bool im2col = tma_mode_is_im2col(mode);
  if (im2col && (dims < 3 || dims > 5))
    return "im2col tensor rank must be 3, 4, or 5";
  if (f.interleave != TMA_INTERLEAVE_NONE) {
    if (dims < 3)
      return "interleaved layout requires rank >= 3";
    if (tma_mode_is_w(mode))
      return "interleaved layout is not supported for im2col::w modes";
    if (f.interleave == TMA_INTERLEAVE_32B && f.swizzle != TMA_SWIZZLE_32B)
      return "32-byte interleave requires 32-byte swizzle";
  }
  const uint32_t addr_align = f.interleave == TMA_INTERLEAVE_32B ? 32 : 16;
  if (f.globalAddress % addr_align != 0)
    return "global address is not aligned for the interleave layout";
  for (uint32_t d = 0; d < dims; ++d) {
    if (f.globalDim[d] == 0)
      return "global dimension is zero";
    if (f.elementStrides[d] > 8)
      return "element stride is outside 1..8";
    if (d + 1 < dims) {
      if (f.globalStrides[d] % addr_align != 0)
        return "global stride is not aligned for the interleave layout";
      if (f.globalStrides[d] >= (1ull << 40))
        return "global stride is not below 2^40";
    }
  }

  uint32_t inner_lanes = 0; // dimension-0 span in elements
  if (im2col) {
    if (tm.im2col_channels_per_pixel() == 0 ||
        tm.im2col_channels_per_pixel() > 256)
      return "im2col channelsPerPixel must be in [1, 256]";
    if (mode != tma_load_mode::kIm2colW128 &&
        (tm.im2col_pixels_per_column() == 0 ||
         tm.im2col_pixels_per_column() > 1024))
      return "im2col pixelsPerColumn must be in [1, 1024]";
    inner_lanes = tm.im2col_channels_per_pixel();
  } else {
    for (uint32_t d = 0; d < dims; ++d)
      if (f.boxDim[d] == 0 || f.boxDim[d] > 256)
        return "box dimension is outside 1..256";
    inner_lanes = f.boxDim[0];
  }
  const uint64_t row_bytes =
      im2col ? tm.get_im2col_row_bytes()
             : tm.get_smem_row_bytes(tm.loaded_box_dim(0));

  if (f.swizzle == TMA_SWIZZLE_96B) {
    if (f.interleave != TMA_INTERLEAVE_NONE)
      return "96-byte swizzle requires no interleave layout";
    if (f.tensorDataType == TMA_DTYPE_B4X16_P64 ||
        f.tensorDataType == TMA_DTYPE_B6X16)
      return "96-byte swizzle does not support padded sub-byte types";
    if (mode == tma_load_mode::kIm2colW128)
      return "96-byte swizzle is not supported for im2col::w::128";
    if (row_bytes > 96)
      return "box inner dimension exceeds the 96-byte swizzle size";
  } else if (f.swizzle != TMA_SWIZZLE_NONE &&
             f.interleave == TMA_INTERLEAVE_NONE &&
             row_bytes > tma_swizzle_inner_limit_bytes(f.swizzle)) {
    return "box inner dimension exceeds the swizzle size";
  }
  if (f.swizzle == TMA_SWIZZLE_128B_ATOM_32B_FLIP_8B) {
    if (!is_load)
      return "128-byte swizzle with 32-byte atomicity and 8-byte flip "
             "is load-only";
    if (tma_mode_is_w(mode))
      return "128-byte swizzle with 8-byte flip is not supported for "
             "im2col::w modes";
  }
  if (tma_mode_is_w(mode) && f.swizzle == TMA_SWIZZLE_NONE)
    return "im2col::w modes require a swizzle mode";

  if (tm.is_subbyte()) {
    if (is_reduce)
      return "tensor reduction does not support sub-byte element types";
    if (f.oobFill == TMA_OOB_NAN)
      return "OOB-NaN fill does not support sub-byte element types";
    if (f.interleave != TMA_INTERLEAVE_NONE)
      return "sub-byte element types do not support interleaved layout";
    if (f.tensorDataType == TMA_DTYPE_B4X16) {
      if (inner_lanes % 32 != 0)
        return ".b4x16 inner dimension must be a multiple of 32 lanes "
               "(16 shared bytes)";
      if (coords[0] % 32 != 0)
        return ".b4x16 first coordinate must be a multiple of 32 lanes";
    } else {
      // Padded types: PTX fixes the inner extent at 128 lanes
      // (64B for .b4x16_p64, 96B for .b6x16_p32/.b6p2x16).
      if (!is_load && f.tensorDataType == TMA_DTYPE_B4X16_P64)
        return ".b4x16_p64 does not support the store direction";
      if (inner_lanes != 128)
        return "padded sub-byte inner dimension must be exactly 128 lanes";
      if (f.globalDim[0] % 128 != 0)
        return "padded sub-byte global dimension 0 must be a multiple "
               "of 128 lanes";
      if (coords[0] % 128 != 0)
        return "padded sub-byte first coordinate must be a multiple "
               "of 128 lanes";
      if (f.globalAddress % 32 != 0)
        return "padded sub-byte global address must be 32-byte aligned";
      for (uint32_t d = 0; d + 1 < dims; ++d)
        if (f.globalStrides[d] % 32 != 0)
          return "padded sub-byte global strides must be 32-byte aligned";
      if (f.swizzle != TMA_SWIZZLE_NONE &&
          f.swizzle != TMA_SWIZZLE_128B &&
          f.swizzle != TMA_SWIZZLE_128B_ATOM_32B &&
          f.swizzle != TMA_SWIZZLE_128B_ATOM_64B)
        return "padded sub-byte types support only no swizzle or "
               "128-byte swizzle without 8-byte flip";
    }
  } else if (f.interleave == TMA_INTERLEAVE_NONE && row_bytes % 16 != 0) {
    return "box inner dimension is not a multiple of 16 bytes";
  }
  return "";
}

// ---------------------------------------------------------------------
// Segment plans
// ---------------------------------------------------------------------

struct tma_segment {
  uint64_t global_addr = 0; // would-be address even for fill segments
  uint64_t smem_offset = 0;
  uint32_t global_size = 0; // bytes that move in global memory
  uint32_t smem_size = 0;   // bytes occupied in shared memory
  bool valid = false;       // false: OOB fill / skipped store pixel
};

struct tma_plan {
  std::vector<tma_segment> segments;
  uint64_t size_bytes = 0; // shared tile size (complete-tx count)
  uint32_t row_bytes = 0;
  std::string error;
};

namespace tma_detail {

inline int64_t global_byte_offset(const tensormap_descriptor_t &tm,
                                  const int64_t coord[5]) {
  int64_t offset = coord[0] * static_cast<int64_t>(tm.get_element_bits()) / 8;
  for (uint32_t d = 1; d < tm.num_dims(); ++d)
    offset += coord[d] * static_cast<int64_t>(tm.fields.globalStrides[d - 1]);
  return offset;
}

inline uint64_t addr_at(const tensormap_descriptor_t &tm,
                        const int64_t coord[5]) {
  return static_cast<uint64_t>(
      static_cast<int64_t>(tm.fields.globalAddress) +
      global_byte_offset(tm, coord));
}

// Emit one dimension-0 row starting at global coordinate `coord`
// (coord[0] is the first channel), compacted at smem_offset.  The
// caller guarantees the higher dimensions are in bounds when
// row_in_bounds is true.
inline void emit_row(const tensormap_descriptor_t &tm, const int64_t coord[5],
                     bool row_in_bounds, uint64_t smem_offset, tma_plan &plan) {
  const auto &f = tm.fields;
  if (tm.is_subbyte()) {
    const uint32_t lanes = f.tensorDataType == TMA_DTYPE_B4X16
                               ? static_cast<uint32_t>(plan.row_bytes * 2)
                               : plan.row_bytes;
    const uint32_t global_group = tma_subbyte_global_group_bytes(f.tensorDataType);
    const uint32_t smem_group = tma_subbyte_smem_group_bytes(f.tensorDataType);
    const bool dim0_in = coord[0] >= 0 &&
                         coord[0] + lanes <= f.globalDim[0];
    for (uint32_t group = 0; group < lanes / 16; ++group) {
      int64_t group_coord[5];
      for (int d = 0; d < 5; ++d)
        group_coord[d] = coord[d];
      group_coord[0] += group * 16;
      tma_segment segment;
      segment.global_addr = addr_at(tm, group_coord);
      segment.smem_offset = smem_offset + group * smem_group;
      segment.global_size = global_group;
      segment.smem_size = smem_group;
      segment.valid = row_in_bounds && dim0_in;
      if (!segment.valid)
        segment.global_size = segment.smem_size; // fill accounting
      plan.segments.push_back(segment);
    }
    return;
  }

  const uint32_t elem_size = tm.get_element_size();
  const uint32_t stride0 = tm.traversal_stride(0);
  const uint32_t loaded = plan.row_bytes / elem_size;
  if (stride0 == 1) {
    const int64_t start = coord[0];
    const int64_t end = start + loaded;
    const int64_t valid_start = start < 0 ? 0 : start;
    const int64_t valid_end =
        end > f.globalDim[0] ? f.globalDim[0] : end;
    auto emit_span = [&](int64_t span_start, int64_t span_end, bool valid) {
      if (span_start >= span_end)
        return;
      int64_t span_coord[5];
      for (int d = 0; d < 5; ++d)
        span_coord[d] = coord[d];
      span_coord[0] = span_start;
      tma_segment segment;
      segment.global_addr = addr_at(tm, span_coord);
      segment.smem_offset =
          smem_offset + static_cast<uint64_t>(span_start - start) * elem_size;
      segment.global_size =
          static_cast<uint32_t>(span_end - span_start) * elem_size;
      segment.smem_size = segment.global_size;
      segment.valid = valid && row_in_bounds;
      plan.segments.push_back(segment);
    };
    emit_span(start, valid_start, false);
    emit_span(valid_start, valid_end, true);
    emit_span(valid_end, end, false);
    return;
  }
  // Interleaved: loaded channels are coord0 + i*stride0, compacted.
  for (uint32_t i = 0; i < loaded; ++i) {
    int64_t channel_coord[5];
    for (int d = 0; d < 5; ++d)
      channel_coord[d] = coord[d];
    channel_coord[0] += static_cast<int64_t>(i) * stride0;
    tma_segment segment;
    segment.global_addr = addr_at(tm, channel_coord);
    segment.smem_offset = smem_offset + uint64_t{i} * elem_size;
    segment.global_size = elem_size;
    segment.smem_size = elem_size;
    segment.valid = row_in_bounds && channel_coord[0] >= 0 &&
                    channel_coord[0] < f.globalDim[0];
    plan.segments.push_back(segment);
  }
}

} // namespace tma_detail

// Tiled-mode plan: rows are dimension-0 spans, higher dimensions step
// by their traversal strides and compact in the tile.
inline tma_plan make_tma_tile_plan(const tensormap_descriptor_t &tm,
                                   const int32_t coords[5]) {
  tma_plan plan;
  const uint32_t dims = tm.num_dims();
  plan.row_bytes =
      static_cast<uint32_t>(tm.get_smem_row_bytes(tm.loaded_box_dim(0)));
  uint32_t loaded[5] = {1, 1, 1, 1, 1};
  uint64_t rows = 1;
  for (uint32_t d = 1; d < dims; ++d) {
    loaded[d] = tm.loaded_box_dim(d);
    rows *= loaded[d];
  }
  plan.size_bytes = rows * plan.row_bytes;

  uint32_t index[5] = {0, 0, 0, 0, 0};
  for (uint64_t row = 0; row < rows; ++row) {
    int64_t coord[5] = {coords[0], 0, 0, 0, 0};
    bool in_bounds = true;
    for (uint32_t d = 1; d < dims; ++d) {
      coord[d] = int64_t{coords[d]} +
                 int64_t{index[d]} * tm.traversal_stride(d);
      if (coord[d] < 0 || coord[d] >= tm.fields.globalDim[d])
        in_bounds = false;
    }
    tma_detail::emit_row(tm, coord, in_bounds, row * plan.row_bytes, plan);
    for (uint32_t d = 1; d < dims; ++d) {
      if (++index[d] < loaded[d])
        break;
      index[d] = 0;
    }
  }
  return plan;
}

// Im2col-family plan.  Tensor dimensions are [C, W, H, D, N] truncated
// to the rank; coords use the same order.  The destination is
// pixel-major: each pixel occupies one row of loaded channels.
//
// Traversal window: for each spatial dimension d the descriptor's
// pixel-box corners and the instruction offset define the inclusive
// window [lower+offset, globalDim[d]-1+upper+offset] and the first
// pixel is at coords[d]+offset.  Pixels advance W fastest, then H,
// then D, stepping by the traversal strides; a dimension that passes
// its upper bound wraps to its lower bound and carries into the next
// dimension and finally into N.  The ::w modes traverse W only and
// append wHalo halo rows (linear W successors of the last main pixel,
// or of each 32-pixel group for ::w::128).  Interleaved descriptors
// compact the strided channel selection into each pixel row exactly
// as in tiled mode; ::w modes reject interleave during validation.
inline tma_plan make_tma_im2col_plan(const tensormap_descriptor_t &tm,
                                     const int32_t coords[5],
                                     tma_load_mode mode,
                                     const int32_t info[3]) {
  tma_plan plan;
  const uint32_t rank = tm.num_dims();
  plan.row_bytes = static_cast<uint32_t>(tm.get_im2col_row_bytes());

  const bool w_mode = tma_mode_is_w(mode);
  int64_t w_halo = 0;
  int64_t w_offset = 0;
  if (mode == tma_load_mode::kIm2colW ||
      mode == tma_load_mode::kIm2colW128) {
    w_halo = info[0];
    w_offset = info[1];
    const int64_t halo_limit = mode == tma_load_mode::kIm2colW128 ? 32 : 512;
    if (w_halo < 0 || w_halo >= halo_limit || w_offset < 0 ||
        w_offset >= 32) {
      plan.error = "im2col::w wHalo/wOffset out of range";
      return plan;
    }
  }
  const uint32_t main_pixels = mode == tma_load_mode::kIm2colW128
                                   ? 128
                                   : tm.im2col_pixels_per_column();
  const uint32_t halo_pixels =
      mode == tma_load_mode::kIm2colW128 ? static_cast<uint32_t>(4 * w_halo)
                                         : static_cast<uint32_t>(w_halo);
  plan.size_bytes = uint64_t{main_pixels + halo_pixels} * plan.row_bytes;

  int64_t lower[5] = {0, 0, 0, 0, 0};
  int64_t upper[5] = {0, 0, 0, 0, 0};
  int64_t pos[5] = {0, 0, 0, 0, 0};
  for (uint32_t d = 0; d < rank; ++d)
    pos[d] = coords[d];
  for (uint32_t d = 1; d + 1 < rank; ++d) {
    int64_t offset = 0;
    if (mode == tma_load_mode::kIm2col)
      offset = info[d - 1];
    else if (w_mode && d == 1)
      offset = w_offset;
    const uint32_t packed = tm.im2col_packed_corners(d);
    lower[d] =
        int64_t{tensormap_descriptor_t::im2col_corner_lower(packed)} + offset;
    upper[d] = int64_t{tm.fields.globalDim[d]} - 1 +
               tensormap_descriptor_t::im2col_corner_upper(packed) + offset;
    if (upper[d] < lower[d]) {
      plan.error = "im2col pixel box has empty extent";
      return plan;
    }
    pos[d] = int64_t{coords[d]} + offset;
  }
  if (mode == tma_load_mode::kIm2colNoOffsW) {
    const uint32_t packed = tm.im2col_packed_corners(1);
    if (tensormap_descriptor_t::im2col_corner_lower(packed) < 0 ||
        tensormap_descriptor_t::im2col_corner_upper(packed) > 0) {
      plan.error = "im2col_no_offs::w pixel box must stay within the tensor";
      return plan;
    }
  }

  uint32_t pixel_index = 0;
  bool stopped = false; // .im2col_no_offs::w stops at first OOB pixel
  auto emit_pixel = [&](const int64_t pixel_pos[5]) {
    const uint64_t row_offset = uint64_t{pixel_index++} * plan.row_bytes;
    bool in_bounds = pixel_pos[rank - 1] >= 0 &&
                     pixel_pos[rank - 1] < tm.fields.globalDim[rank - 1];
    for (uint32_t d = 1; d + 1 < rank && in_bounds; ++d)
      in_bounds = pixel_pos[d] >= 0 && pixel_pos[d] < tm.fields.globalDim[d];
    if (stopped)
      in_bounds = false;
    const size_t before = plan.segments.size();
    tma_detail::emit_row(tm, pixel_pos, in_bounds, row_offset, plan);
    if (mode == tma_load_mode::kIm2colNoOffsW && !stopped) {
      // PTX: once an out-of-boundary pixel is detected, subsequent
      // pixel operations are not performed.  The valid part of this
      // row (if any) is still stored; later rows become fill.
      bool row_has_fill = false;
      for (size_t i = before; i < plan.segments.size(); ++i)
        row_has_fill = row_has_fill || !plan.segments[i].valid;
      if (row_has_fill)
        stopped = true;
    }
  };
  auto advance = [&]() {
    if (w_mode) {
      // ::w modes traverse W only, linearly: pixels past the upper
      // bound are OOB (fill on loads; stores stop at the first one).
      pos[1] += tm.traversal_stride(1);
      return;
    }
    const uint32_t last_spatial = rank - 2;
    for (uint32_t d = 1; d <= last_spatial; ++d) {
      pos[d] += tm.traversal_stride(d);
      if (pos[d] <= upper[d])
        return;
      pos[d] = lower[d];
    }
    pos[rank - 1] += tm.traversal_stride(rank - 1);
  };
  auto emit_halo_after = [&](const int64_t main_pos[5]) {
    for (int64_t i = 1; i <= w_halo; ++i) {
      int64_t halo_pos[5];
      for (int d = 0; d < 5; ++d)
        halo_pos[d] = main_pos[d];
      halo_pos[1] = main_pos[1] + i * tm.traversal_stride(1);
      emit_pixel(halo_pos);
    }
  };

  if (mode == tma_load_mode::kIm2colW128) {
    for (unsigned group = 0; group < 4; ++group) {
      int64_t group_last[5] = {0, 0, 0, 0, 0};
      for (unsigned i = 0; i < 32; ++i) {
        emit_pixel(pos);
        for (int d = 0; d < 5; ++d)
          group_last[d] = pos[d];
        advance();
      }
      emit_halo_after(group_last);
    }
  } else {
    int64_t last[5] = {0, 0, 0, 0, 0};
    for (uint32_t i = 0; i < main_pixels; ++i) {
      emit_pixel(pos);
      for (int d = 0; d < 5; ++d)
        last[d] = pos[d];
      advance();
    }
    if (w_halo > 0)
      emit_halo_after(last);
  }
  return plan;
}

inline tma_plan make_tma_plan(const tensormap_descriptor_t &tm,
                              const int32_t coords[5], tma_load_mode mode,
                              const int32_t info[3]) {
  if (mode == tma_load_mode::kTile)
    return make_tma_tile_plan(tm, coords);
  return make_tma_im2col_plan(tm, coords, mode, info);
}

} // namespace flash_gpgpu_sim

#endif
