#ifndef FLASH_GPGPU_SIM_TMA_IM2COL_H
#define FLASH_GPGPU_SIM_TMA_IM2COL_H

#include <cstdint>
#include <string>
#include <vector>

#include "tensormap.h"

namespace flash_gpgpu_sim {

// cp.async.bulk.tensor im2col-family load/store modes.  The tile mode is
// handled by the ordinary tensor traversal and is not represented here.
enum class tma_im2col_mode {
  kIm2col,       // .im2col load, im2colInfo = {offW, offH, offD}
  kIm2colW,      // .im2col::w load, im2colInfo = {wHalo, wOffset}
  kIm2colW128,   // .im2col::w::128 load, im2colInfo = {wHalo, wOffset}
  kIm2colNoOffs, // .im2col_no_offs store, no im2colInfo
  kIm2colNoOffsW // .im2col_no_offs::w store, no im2colInfo
};

// One pixel's channel row (or the in-bounds part of it) in shared memory.
// Segments with valid=false are out-of-bounds pixels: a load fills them
// with the descriptor's OOB pattern and a store skips them (the
// .im2col_no_offs::w store additionally stops at the first one, per PTX).
// A valid segment may cover only part of the row when the channel range
// crosses the tensor boundary; the rest of the row is OOB fill / skipped.
struct tma_im2col_segment {
  uint64_t global_addr = 0;
  uint64_t smem_offset = 0;
  uint32_t size = 0;
  bool valid = false;
};

struct tma_im2col_plan {
  std::vector<tma_im2col_segment> segments;
  uint32_t pixels = 0;     // destination rows, including halo rows
  uint32_t row_bytes = 0;  // channelsPerPixel * element size
  uint64_t size_bytes = 0; // pixels * row_bytes (mbarrier complete-tx)
  std::string error;       // non-empty when the request is unsupported
};

// Enumerate the pixels of one im2col-family transfer.
//
// Tensor dimensions are ordered [C, W, H, D, N] truncated to the rank:
// dimension 0 is channels (contiguous), dimensions 1..rank-2 are the
// spatial axes W/H/D, and dimension rank-1 is the batch N.  coords use
// the same order.  The destination is pixel-major: each pixel occupies
// one row of channelsPerPixel elements, in traversal order.
//
// Traversal window: for each spatial dimension d the descriptor's pixel
// box corners and the instruction offset define the inclusive window
//   [lower_d + offset_d, globalDim[d]-1 + upper_d + offset_d]
// and the first pixel is at coords[d] + offset_d.  Pixels advance W
// fastest, then H, then D, stepping by the descriptor's element strides;
// a dimension that passes its upper bound wraps to its lower bound and
// carries into the next dimension, and finally into N (which has no
// window and simply increments).  A pixel outside the tensor bounds in
// any dimension (including N and the channel range) is OOB.
//
// The ::w modes traverse W only, holding H/D/N at the coordinates, and
// append wHalo halo rows after the main rows: the halo pixels are the
// linear W successors of the last main pixel (no window wrap), so they
// duplicate the following main-load pixels or fall in the padding region.
// .im2col::w::128 loads exactly 128 main pixels in four groups of 32,
// inserting wHalo halo rows after every group; the main traversal then
// resumes after the group, so halo rows duplicate the next group's head.
inline tma_im2col_plan make_tma_im2col_plan(const tensormap_descriptor_t &tm,
                                            const int32_t coords[5],
                                            tma_im2col_mode mode,
                                            const int32_t info[3]) {
  tma_im2col_plan plan;
  const unsigned rank = tm.num_dims();
  if (rank < 3 || rank > 5) {
    plan.error = "im2col tensor rank must be 3, 4, or 5";
    return plan;
  }
  if (tm.fields.interleave != TMA_INTERLEAVE_NONE) {
    plan.error = "im2col interleave layout is not supported";
    return plan;
  }
  const uint32_t channels = tm.im2col_channels_per_pixel();
  const uint32_t pixels_per_column = tm.im2col_pixels_per_column();
  if (channels == 0 || channels > 256) {
    plan.error = "im2col channelsPerPixel must be in [1, 256]";
    return plan;
  }
  if (pixels_per_column == 0 || pixels_per_column > 1024) {
    plan.error = "im2col pixelsPerColumn must be in [1, 1024]";
    return plan;
  }

  const bool w_mode = mode == tma_im2col_mode::kIm2colW ||
                      mode == tma_im2col_mode::kIm2colW128 ||
                      mode == tma_im2col_mode::kIm2colNoOffsW;
  int64_t w_halo = 0;
  int64_t w_offset = 0;
  if (mode == tma_im2col_mode::kIm2colW ||
      mode == tma_im2col_mode::kIm2colW128) {
    w_halo = info[0];
    w_offset = info[1];
    const int64_t halo_limit = mode == tma_im2col_mode::kIm2colW128 ? 32 : 512;
    if (w_halo < 0 || w_halo >= halo_limit || w_offset < 0 || w_offset >= 32) {
      plan.error = "im2col::w wHalo/wOffset out of range";
      return plan;
    }
  }

  const uint32_t elem_size = tm.get_element_size();
  plan.row_bytes = channels * elem_size;
  const uint32_t main_pixels =
      mode == tma_im2col_mode::kIm2colW128 ? 128 : pixels_per_column;
  const uint32_t halo_pixels = mode == tma_im2col_mode::kIm2colW128
                                   ? static_cast<uint32_t>(4 * w_halo)
                                   : static_cast<uint32_t>(w_halo);
  plan.pixels = main_pixels + halo_pixels;
  plan.size_bytes = uint64_t{plan.pixels} * plan.row_bytes;

  // Per-dimension traversal state.  Index 0 is C, 1..rank-2 spatial,
  // rank-1 is N.
  int64_t lower[5] = {0, 0, 0, 0, 0};
  int64_t upper[5] = {0, 0, 0, 0, 0};
  int64_t pos[5] = {0, 0, 0, 0, 0};
  int64_t stride[5] = {1, 1, 1, 1, 1};
  for (unsigned d = 0; d < rank; ++d) {
    stride[d] = tm.fields.elementStrides[d] ? tm.fields.elementStrides[d] : 1;
    if (stride[d] < 1 || stride[d] > 8) {
      plan.error = "im2col element stride must be in [1, 8]";
      return plan;
    }
    pos[d] = coords[d];
  }
  for (unsigned d = 1; d + 1 < rank; ++d) {
    int64_t offset = 0;
    if (mode == tma_im2col_mode::kIm2col)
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
  if (mode == tma_im2col_mode::kIm2colNoOffsW) {
    // PTX requires the store bounding box to stay within the tensor:
    // lower corner non-negative and upper corner non-positive.
    const uint32_t packed = tm.im2col_packed_corners(1);
    if (tensormap_descriptor_t::im2col_corner_lower(packed) < 0 ||
        tensormap_descriptor_t::im2col_corner_upper(packed) > 0) {
      plan.error = "im2col_no_offs::w pixel box must stay within the tensor";
      return plan;
    }
  }

  uint32_t pixel_index = 0;
  auto emit_pixel = [&](const int64_t pixel_pos[5]) {
    const uint64_t row_offset = uint64_t{pixel_index++} * plan.row_bytes;
    tma_im2col_segment segment;
    segment.smem_offset = row_offset;
    segment.size = plan.row_bytes;
    bool in_bounds = pixel_pos[rank - 1] >= 0 &&
                     pixel_pos[rank - 1] < tm.fields.globalDim[rank - 1];
    for (unsigned d = 1; d + 1 < rank && in_bounds; ++d)
      in_bounds = pixel_pos[d] >= 0 && pixel_pos[d] < tm.fields.globalDim[d];
    const int64_t channel_start = pixel_pos[0];
    const int64_t valid_start = channel_start < 0 ? 0 : channel_start;
    const int64_t valid_end = channel_start + channels < tm.fields.globalDim[0]
                                  ? channel_start + channels
                                  : int64_t{tm.fields.globalDim[0]};
    if (!in_bounds || valid_start >= valid_end) {
      plan.segments.push_back(segment);
      return;
    }
    int64_t byte_offset = valid_start * elem_size;
    for (unsigned d = 1; d < rank; ++d)
      byte_offset +=
          pixel_pos[d] * static_cast<int64_t>(tm.fields.globalStrides[d - 1]);
    segment.global_addr = static_cast<uint64_t>(
        static_cast<int64_t>(tm.fields.globalAddress) + byte_offset);
    segment.smem_offset +=
        uint64_t{static_cast<uint64_t>(valid_start - channel_start)} *
        elem_size;
    segment.size = static_cast<uint32_t>(valid_end - valid_start) * elem_size;
    segment.valid = true;
    plan.segments.push_back(segment);
    // Channel ranges crossing the tensor boundary leave fill remainders
    // on either side of the valid part.  Emit them as invalid segments
    // so segment bytes always sum to the full row: the timing AGU
    // credits mbarrier complete-tx from segment traffic, and a partial
    // row must still complete the whole row's bytes.  They follow the
    // valid segment so an .im2col_no_offs::w store writes the valid
    // part before stopping at the out-of-bounds remainder.
    if (valid_start > channel_start) {
      tma_im2col_segment fill;
      fill.smem_offset = row_offset;
      fill.size =
          static_cast<uint32_t>(valid_start - channel_start) * elem_size;
      plan.segments.push_back(fill);
    }
    if (valid_end < channel_start + channels) {
      tma_im2col_segment fill;
      fill.smem_offset =
          row_offset +
          uint64_t{static_cast<uint64_t>(valid_end - channel_start)} *
              elem_size;
      fill.size = static_cast<uint32_t>(channel_start + channels - valid_end) *
                  elem_size;
      plan.segments.push_back(fill);
    }
  };

  auto advance = [&]() {
    // Odometer over the spatial dimensions (W only in ::w modes),
    // carrying into N for the general modes.
    const unsigned last_spatial = w_mode ? 1 : rank - 2;
    for (unsigned d = 1; d <= last_spatial; ++d) {
      pos[d] += stride[d];
      if (pos[d] <= upper[d])
        return;
      pos[d] = lower[d];
    }
    if (!w_mode)
      pos[rank - 1] += stride[rank - 1];
  };

  auto emit_halo_after = [&](const int64_t main_pos[5]) {
    for (int64_t i = 1; i <= w_halo; ++i) {
      int64_t halo_pos[5];
      for (unsigned d = 0; d < 5; ++d)
        halo_pos[d] = main_pos[d];
      halo_pos[1] = main_pos[1] + i * stride[1];
      emit_pixel(halo_pos);
    }
  };

  if (mode == tma_im2col_mode::kIm2colW128) {
    for (unsigned group = 0; group < 4; ++group) {
      int64_t group_last[5] = {0, 0, 0, 0, 0};
      for (unsigned i = 0; i < 32; ++i) {
        emit_pixel(pos);
        for (unsigned d = 0; d < 5; ++d)
          group_last[d] = pos[d];
        advance();
      }
      emit_halo_after(group_last);
    }
  } else {
    int64_t last[5] = {0, 0, 0, 0, 0};
    for (uint32_t i = 0; i < main_pixels; ++i) {
      emit_pixel(pos);
      for (unsigned d = 0; d < 5; ++d)
        last[d] = pos[d];
      advance();
    }
    if (w_halo > 0)
      emit_halo_after(last);
  }
  return plan;
}

} // namespace flash_gpgpu_sim

#endif
