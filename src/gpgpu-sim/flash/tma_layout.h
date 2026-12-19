#ifndef FLASH_GPGPU_SIM_TMA_LAYOUT_H
#define FLASH_GPGPU_SIM_TMA_LAYOUT_H

#include "tensormap.h"

#include <cstdint>

// Pure shared-memory layout helpers for TMA tensor transfers.
//
// Swizzle patterns follow PTX ISA 5.5.7.  Data is permuted in 16-byte
// chunks within each 128-byte shared-memory line; the chunk index is XORed
// with bits of the line index:
//
//   mode          chunk-index XOR        line period  base-offset divisor
//   32B           line & 1               2            (dst / 128) % 2
//   64B           line & 3               4            (dst / 128) % 4
//   96B           line & 1               2            (dst / 128) % 2
//   128B          line & 7               8            (dst / 128) % 8
//   128B atom32   (line & 3) << 1        4            (dst / 128) % 4
//   128B atom32f  (line & 3) << 1, plus an 8-byte flip inside every 16-byte
//                 chunk on odd lines (store direction only)
//   128B atom64   (line & 1) << 2        2            (dst / 128) % 2
//
// The 96B mode differs from 32B only in the legal bounding-box inner
// extent (<= 96 bytes instead of <= 32); its permutation table in the PTX
// ISA has the same two-row period as 32B.  It requires no interleave and
// 16-byte swizzle atomicity, and is only encodable through
// tensormap.replace.tile.swizzle_mode (value 4); the CUDA driver API has
// no 96B enumerator (its value 4 is 128B with 32-byte atomicity).
//
// The line index includes the swizzle base offset derived from the
// destination shared-memory address, so a tile placed at a non-pattern
// boundary is permuted exactly as hardware permutes it.  The mapping is
// an involution on chunk granularity, so loads and stores share it.

namespace flash_gpgpu_sim {

// Inner-extent limit in bytes imposed by a swizzle mode, or 0 for no
// swizzle / unknown mode.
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
// relative to a tile base at smem_base_addr.  Callers pass 16-byte-aligned
// offsets (the permutation granularity); trailing bytes of a partial
// chunk keep their position inside the chunk.
inline uint64_t tma_swizzled_offset(uint64_t linear_offset,
                                    uint32_t smem_base_addr,
                                    uint32_t swizzle_mode) {
  uint32_t period = 0;     // lines before the pattern repeats
  uint32_t chunk_mask = 0; // XOR mask applied to the 16B chunk index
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
    chunk_shift = 1; // 32-byte atoms stay intact
    flip_8b = swizzle_mode == TMA_SWIZZLE_128B_ATOM_32B_FLIP_8B;
    break;
  case TMA_SWIZZLE_128B_ATOM_64B:
    period = 2;
    chunk_mask = 0x1;
    chunk_shift = 2; // 64-byte atoms stay intact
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

} // namespace flash_gpgpu_sim

#endif
