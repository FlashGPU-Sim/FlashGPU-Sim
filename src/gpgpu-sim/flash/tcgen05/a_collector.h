#pragma once
#include "collector.h"
#include "descriptor.h"
#include <cassert>

namespace flash_gpgpu_sim {
inline bool tcgen05_ashift_supported(unsigned m, bool tmem_a, bool ws,
                                     bool scaled, tcgen05_collector_op op,
                                     unsigned group = 1, bool sparse = false) {
  // Native F16/FP8 Layout-C probes trap with fused shift while identical
  // no-shift and M256 controls pass. Do not qualify this combination.
  if (group == 2 && m == 128 && sparse)
    return false;
  return (m == 128 || m == 256) && tmem_a && !ws && !scaled &&
         (op == tcgen05_collector_op::discard ||
          op == tcgen05_collector_op::lastuse);
}
template <typename T, typename Apply>
bool tcgen05_collect_a(const tcgen05_mma_descriptor_t &desc, unsigned group,
                       bool folded, unsigned origin, bool integer, bool compact,
                       tcgen05_collector_op op, const std::vector<T> &shared,
                       std::vector<std::vector<T>> &physical, Apply apply) {
  const unsigned k = desc.sparse ? desc.k / 2 : desc.k;
  const tcgen05_a_signature signature{desc.m,      k,       group,
                                      desc.a_type, origin,  folded,
                                      desc.sparse, integer, compact};
  std::vector<T> flat;
  if (op == tcgen05_collector_op::discard)
    return apply(signature, flat);
  if (!tcgen05_collector_reuses(op)) {
    if (physical.empty()) {
      if (shared.size() != std::size_t(desc.m) * k)
        return false;
      const unsigned rows = desc.m / group, parts = folded ? 128 / rows : 1;
      physical.assign(group, std::vector<T>(128 * k));
      for (unsigned rank = 0; rank < group; ++rank)
        for (unsigned part = 0; part < parts; ++part)
          for (unsigned row = 0; row < rows; ++row) {
            const unsigned dst = folded ? row + part * rows
                                 : rows == 64
                                     ? (row / 16) * 32 + row % 16 + origin
                                     : row;
            for (unsigned col = 0; col < k; ++col)
              physical[rank][dst * k + col] =
                  shared[desc.transpose_a ? col * desc.m + rank * rows + row
                                          : (rank * rows + row) * k + col];
          }
    }
    if (physical.size() != group)
      return false;
    for (const auto &rank : physical) {
      if (rank.size() != 128 * k)
        return false;
      flat.insert(flat.end(), rank.begin(), rank.end());
    }
  }
  if (!apply(signature, flat))
    return false;
  if (flat.size() != std::size_t(group) * 128 * k)
    return false;
  physical.resize(group);
  for (unsigned rank = 0; rank < group; ++rank)
    physical[rank].assign(flat.begin() + rank * 128 * k,
                          flat.begin() + (rank + 1) * 128 * k);
  return true;
}
} // namespace flash_gpgpu_sim
