// Shared helpers for sparse MMA / WGMMA integration tests.
//
// The tests build a dense matrix A with a known structured-sparsity
// pattern (exactly the stored non-zero positions are non-zero), feed
// the packed fragments plus sparsity metadata to the sparse
// instruction, and compare against a dense CPU reference.  Metadata
// packing here follows the PTX ISA fragment figures: within a group of
// four consecutive lanes covering rows r and r + 8 of a warp's 16-row
// block, contributor j holds fields for chunks 4j..4j+3, fields 0..3
// for row r and fields 4..7 for row r + 8, each field a 4-bit nibble
// at bits [4*field+3 : 4*field].  Non-contributor lanes are filled
// with 0, an invalid metadata word, so a model that reads metadata
// from the wrong lanes fails loudly.

#ifndef TEST_SRC_SPARSE_TEST_COMMON_CUH
#define TEST_SRC_SPARSE_TEST_COMMON_CUH

#include <cstdint>
#include <random>
#include <vector>

namespace sparse_test {

// Contributor modes, mirroring the PTX selector rules.
enum class ContributorMode { kSingle, kPair, kAll };

inline ContributorMode mode_for_chunks(int chunks_per_row) {
  if (chunks_per_row == 4) return ContributorMode::kSingle;
  if (chunks_per_row == 8) return ContributorMode::kPair;
  return ContributorMode::kAll;
}

// idx[row * chunks_per_row * 2 + chunk * 2 + slot] is the position of
// the slot-th stored non-zero element inside its chunk.  For tf32
// (chunk_elems == 2) only slot 0 is used.  With ordered=false some
// chunks store their two indices in descending order, which plain
// .sp permits and .sp::ordered_metadata forbids.
inline std::vector<uint8_t> make_pattern(int rows, int chunks_per_row,
                                         int chunk_elems, uint32_t seed,
                                         bool ordered = true) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> idx(rows * chunks_per_row * 2, 0);
  for (int row = 0; row < rows; ++row) {
    for (int chunk = 0; chunk < chunks_per_row; ++chunk) {
      uint8_t *dst = &idx[(row * chunks_per_row + chunk) * 2];
      if (chunk_elems == 2) {
        dst[0] = static_cast<uint8_t>(rng() % 2);
        dst[1] = 0;
      } else {
        int first = static_cast<int>(rng() % 4);
        int second = static_cast<int>(rng() % 3);
        if (second >= first) ++second;
        if (first > second) std::swap(first, second);
        if (!ordered && (rng() % 2)) std::swap(first, second);
        dst[0] = static_cast<uint8_t>(first);
        dst[1] = static_cast<uint8_t>(second);
      }
    }
  }
  return idx;
}

__host__ __device__ __forceinline__ uint32_t pack_metadata(
    const uint8_t *idx, int row_base, int chunks_per_row, int chunk_elems,
    int lane, int selector) {
  const int group = lane >> 2;
  const int offset = lane % 4;
  int contributor = -1;
  if (chunks_per_row == 4) {
    if (offset == selector) contributor = 0;
  } else if (chunks_per_row == 8) {
    if (offset == selector * 2 || offset == selector * 2 + 1)
      contributor = offset - selector * 2;
  } else {
    contributor = offset;
  }
  if (contributor < 0) return 0;  // invalid word: must be ignored

  uint32_t meta = 0;
  for (int half = 0; half < 2; ++half) {
    const int row = row_base + group + half * 8;
    for (int field = 0; field < 4; ++field) {
      const int chunk = contributor * 4 + field;
      const uint8_t *src = &idx[(row * chunks_per_row + chunk) * 2];
      uint32_t nibble;
      if (chunk_elems == 2) {
        nibble = src[0] == 0 ? 0x4u : 0xEu;
      } else {
        nibble = static_cast<uint32_t>(src[0]) |
                 (static_cast<uint32_t>(src[1]) << 2);
      }
      meta |= nibble << ((half * 4 + field) * 4);
    }
  }
  return meta;
}

// Exact small values, representable in f16/bf16/tf32/fp8 alike.
inline float pick_value(std::mt19937 &rng) {
  static const float values[] = {-2.0f, -1.0f, -0.5f, 0.5f, 1.0f, 2.0f};
  return values[rng() % 6];
}

}  // namespace sparse_test

#endif  // TEST_SRC_SPARSE_TEST_COMMON_CUH
