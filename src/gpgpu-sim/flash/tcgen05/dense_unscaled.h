#pragma once
#include "mma.h"
#include "mma_tmem.h"
#include <type_traits>

namespace flash_gpgpu_sim {
// Frontends retain physical words until this common, endian-independent unpack.
// TF32 uses one element per word; dense FP8 uses four byte containers.
template <typename T>
std::vector<T> tcgen05_unpack_dense_a(const std::vector<uint32_t> &words) {
  std::vector<T> values(words.size() * (4 / sizeof(T)));
  for (unsigned i = 0; i < values.size(); ++i)
    values[i] = T(words[i / (4 / sizeof(T))] >>
                  ((i % (4 / sizeof(T))) * sizeof(T) * 8));
  return values;
}

template <typename T>
std::vector<uint32_t>
tcgen05_dense_unscaled_compute(const tcgen05_mma_descriptor_t &desc,
                               const std::vector<T> &a, const std::vector<T> &b,
                               const std::vector<uint32_t> &input,
                               bool accumulate, unsigned scale_input_d) {
  if constexpr (std::is_same_v<T, uint32_t>) {
    return tcgen05_mma_tf32_compute_words(desc.m, desc.n, a, b, input,
                                          accumulate, desc.negate_a,
                                          desc.negate_b, scale_input_d);
  } else {
    static_assert(std::is_same_v<T, uint8_t>);
    assert(scale_input_d == 0);
    // Arithmetic only: identity factors do not introduce scale-memory traffic.
    return tcgen05_mma_mxf8f6f4_compute_words(
        desc, a, b, std::vector<uint8_t>(desc.m, 127),
        std::vector<uint8_t>(desc.n, 127), input, accumulate);
  }
}

template <typename T>
std::vector<uint32_t> tcgen05_dense_unscaled_tmem_compute(
    const tcgen05_mma_descriptor_t &desc,
    const std::vector<std::vector<T>> &physical, const std::vector<T> &b,
    const std::vector<uint32_t> &input, bool accumulate, bool folded,
    unsigned lane_origin, unsigned scale_input_d) {
  return tcgen05_mma_from_tmem(
      desc, physical, b, input, accumulate, folded, lane_origin,
      [scale_input_d](const auto &d, const auto &a, const auto &b,
                      const auto &input, bool accumulate) {
        return tcgen05_dense_unscaled_compute(d, a, b, input, accumulate,
                                              scale_input_d);
      });
}
} // namespace flash_gpgpu_sim
