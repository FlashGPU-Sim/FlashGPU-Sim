// Copyright (c) 2026 University of British Columbia
// All rights reserved.
//
// Shared decoding of PTX structured-sparsity metadata for the warp-level
// mma.sp and warpgroup-level wgmma.mma_async.sp instructions.
//
// Both instructions view one warp's worth of matrix A as 16 rows.  Rows
// r and r + 8 (0 <= r < 8) belong to the group of four consecutive lanes
// 4r..4r+3.  Depending on the shape, the sparsity metadata for the group
// is contributed by one lane of the group (selector in 0..3), by a lane
// pair (selector 0 selects lanes T0/T1 of the group, selector 1 selects
// T2/T3), or by all four lanes (selector must be 0).
//
// A contributing lane's 32-bit metadata register holds eight 4-bit
// fields.  Fields 0..3 describe four consecutive sparsity chunks of row
// r and fields 4..7 describe the same four chunks of row r + 8.  Which
// four chunks a contributor covers depends on its position within the
// contributing set: contributor j (0-based, in lane order) covers chunks
// 4j..4j+3.  For the single-contributor shapes there are only four
// chunks per row, so the selected lane covers all of them.
//
// Each 4-bit field encodes the positions of the non-zero elements inside
// one chunk:
//   * 2:4 sparsity (f16/bf16/fp8/int8): two 2-bit indices, the index of
//     the first stored non-zero element in bits [1:0] and the index of
//     the second in bits [3:2].  Equal indices are invalid.  The
//     .sp::ordered_metadata variant additionally requires the first
//     index to be smaller than the second.
//   * 1:2 sparsity (tf32): 0b0100 selects position 0 of the two-wide
//     chunk and 0b1110 selects position 1; every other value is
//     invalid.
//
// PTX declares invalid metadata and out-of-range selectors to be
// undefined behavior.  This simulator fails closed instead: decoding
// aborts with an explicit diagnostic rather than silently computing
// with a guessed pattern.

#ifndef FLASH_GPGPU_SIM_SPARSE_METADATA_H
#define FLASH_GPGPU_SIM_SPARSE_METADATA_H

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace flash_gpgpu_sim {

enum class sparse_contributor_mode {
  single_lane,  // selector in 0..3, 4 chunks per row
  lane_pair,    // selector in 0..1, 8 chunks per row
  all_lanes,    // selector must be 0, 16 chunks per row
};

[[noreturn]] inline void sparse_fail(const char *instruction,
                                     const char *reason) {
  std::fprintf(stderr, "GPGPU-Sim ERROR: %s: %s\n", instruction, reason);
  std::fflush(stderr);
  std::abort();
}

// Decoded non-zero positions for one warp's 16 rows of matrix A.
// index[row][chunk][slot] is the position, within the chunk, of the
// slot-th stored non-zero element.  tf32 chunks store a single element,
// so only slot 0 is meaningful there.
struct sparse_metadata_t {
  static constexpr int kMaxChunksPerRow = 16;
  uint8_t index[16][kMaxChunksPerRow][2];
};

// meta_by_lane holds the metadata operand value of every lane in the
// warp; only contributor lanes are read, so non-contributors may hold
// arbitrary values, exactly as on hardware.
inline sparse_metadata_t decode_sparse_metadata(const char *instruction,
                                                const uint32_t meta_by_lane[32],
                                                int selector,
                                                sparse_contributor_mode mode,
                                                int chunks_per_row, bool tf32,
                                                bool ordered_metadata) {
  int contributors = 0;
  int first_contributor_offset = 0;
  switch (mode) {
    case sparse_contributor_mode::single_lane:
      if (selector < 0 || selector > 3)
        sparse_fail(instruction,
                    "sparsity selector must be in 0..3 for this shape");
      if (chunks_per_row != 4)
        sparse_fail(instruction,
                    "internal: single-lane metadata shape "
                    "must have 4 chunks per row");
      contributors = 1;
      first_contributor_offset = selector;
      break;
    case sparse_contributor_mode::lane_pair:
      if (selector < 0 || selector > 1)
        sparse_fail(instruction,
                    "sparsity selector must be 0 or 1 for this shape");
      if (chunks_per_row != 8)
        sparse_fail(instruction,
                    "internal: lane-pair metadata shape "
                    "must have 8 chunks per row");
      contributors = 2;
      first_contributor_offset = selector * 2;
      break;
    case sparse_contributor_mode::all_lanes:
      if (selector != 0)
        sparse_fail(instruction, "sparsity selector must be 0 for this shape");
      if (chunks_per_row != 16)
        sparse_fail(instruction,
                    "internal: all-lane metadata shape "
                    "must have 16 chunks per row");
      contributors = 4;
      first_contributor_offset = 0;
      break;
  }

  sparse_metadata_t result{};
  for (int group = 0; group < 8; ++group) {
    for (int contributor = 0; contributor < contributors; ++contributor) {
      const int lane = group * 4 + first_contributor_offset + contributor;
      const uint32_t meta = meta_by_lane[lane];
      for (int half = 0; half < 2; ++half) {
        const int row = group + half * 8;
        for (int field = 0; field < 4; ++field) {
          const int chunk = contributor * 4 + field;
          const unsigned nibble = (meta >> ((half * 4 + field) * 4)) & 0xFu;
          if (tf32) {
            if (nibble == 0x4u) {
              result.index[row][chunk][0] = 0;
            } else if (nibble == 0xEu) {
              result.index[row][chunk][0] = 1;
            } else {
              sparse_fail(instruction,
                          "invalid tf32 sparsity metadata field (only "
                          "0b0100 and 0b1110 are meaningful)");
            }
            result.index[row][chunk][1] = 0;
          } else {
            const unsigned first = nibble & 0x3u;
            const unsigned second = (nibble >> 2) & 0x3u;
            if (first == second)
              sparse_fail(instruction,
                          "invalid sparsity metadata field (the two "
                          "non-zero indices in a chunk must differ)");
            if (ordered_metadata && first > second)
              sparse_fail(instruction,
                          "sparsity metadata indices are not in "
                          "increasing order as required by "
                          ".sp::ordered_metadata");
            result.index[row][chunk][0] = static_cast<uint8_t>(first);
            result.index[row][chunk][1] = static_cast<uint8_t>(second);
          }
        }
      }
    }
  }
  return result;
}

}  // namespace flash_gpgpu_sim

#endif  // FLASH_GPGPU_SIM_SPARSE_METADATA_H
