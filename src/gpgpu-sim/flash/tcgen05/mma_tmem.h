#pragma once
#include "descriptor.h"
#include <cassert>
#include <vector>

namespace flash_gpgpu_sim {
// Assemble logical A and the matching B/D column partition from physical TMEM.
// Both frontends and datatypes use the same folded-layout interpretation.
template <typename T, typename Compute>
std::vector<uint32_t>
tcgen05_mma_from_tmem(const tcgen05_mma_descriptor_t &desc,
                      const std::vector<std::vector<T>> &physical_a,
                      const std::vector<T> &b,
                      const std::vector<uint32_t> &input, bool accumulate,
                      bool folded, unsigned lane_origin, Compute compute) {
  const unsigned group = physical_a.size();
  const unsigned m = desc.m, n = desc.n, width = desc.k;
  assert((group == 1 || group == 2) && width > 0 && !desc.transpose_a);
  const unsigned local_m = m / group;
  assert(folded ? (local_m == 32 || local_m == 64)
                : (local_m == 64 || local_m == 128));
  assert(lane_origin == 0 || (!folded && local_m == 64 && lane_origin == 16));
  assert(n && n % (folded ? 128 / local_m : 1u) == 0);
  assert(b.size() == n * width && (!accumulate || input.size() == m * n));
  for (const auto &image : physical_a)
    assert(image.size() == 128 * width);
  // Layout B (dense M128/CTA2), E (M64/WS) and G (M32/WS) map
  // N halves/quarters to distinct datapath groups. A images need not equal:
  // retained FlashMLA uses different images for its dual GEMM.
  const unsigned parts = folded ? 128 / local_m : 1, part_n = n / parts;
  std::vector<T> a(m * width);
  std::vector<uint32_t> output(m * n);
  for (unsigned part = 0; part < parts; ++part) {
    for (unsigned rank = 0; rank < group; ++rank)
      for (unsigned row = 0; row < local_m; ++row)
        for (unsigned k = 0; k < width; ++k)
          a[(rank * local_m + row) * width + k] =
              physical_a[rank][(folded ? row + part * local_m
                                : local_m == 64
                                    ? (row / 16) * 32 + row % 16 + lane_origin
                                    : row) *
                                   width +
                               k];
    std::vector<T> part_b(part_n * width);
    for (unsigned col = 0; col < part_n; ++col)
      for (unsigned k = 0; k < width; ++k)
        part_b[desc.transpose_b ? k * part_n + col : col * width + k] =
            b[desc.transpose_b ? k * n + part * part_n + col
                               : (part * part_n + col) * width + k];
    std::vector<uint32_t> part_input;
    if (accumulate) {
      part_input.resize(m * part_n);
      for (unsigned row = 0; row < m; ++row)
        for (unsigned col = 0; col < part_n; ++col)
          part_input[row * part_n + col] = input[row * n + part * part_n + col];
    }
    auto part_desc = desc;
    part_desc.n = part_n;
    const auto result =
        compute(part_desc, a, part_b, part_input, accumulate, part * part_n);
    for (unsigned row = 0; row < m; ++row)
      for (unsigned col = 0; col < part_n; ++col)
        output[row * n + part * part_n + col] = result[row * part_n + col];
  }
  return output;
}

} // namespace flash_gpgpu_sim
