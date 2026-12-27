#pragma once
#include "integer_mma.h"
#include "mma.h"
#include "mma_tmem.h"
#include "operands.h"
#include <type_traits>

namespace flash_gpgpu_sim {
// Frontends retain physical words until this common, endian-independent unpack.
// TF32 uses one element per word, F16/BF16 two; small floats and I8
// use byte containers.
// Integer u8/s8 have the same whole-byte layouts as format codes 0/1.
template <typename T>
std::vector<T> tcgen05_unpack_dense_a(const std::vector<uint32_t> &words,
                                      uint8_t format) {
  std::vector<T> values(words.size() * (4 / sizeof(T)));
  for (unsigned i = 0; i < values.size(); ++i) {
    auto raw =
        words[i / (4 / sizeof(T))] >> ((i % (4 / sizeof(T))) * sizeof(T) * 8);
    if constexpr (std::is_same_v<T, uint8_t>) {
      // PTX Figure202: E2M1 is bits5:2 in an 8-bit TMEM container.
      // E2M3/E3M2 use bits5:0; E4M3/E5M2 use the whole byte.
      if (format == TCGEN05_MXF8F6F4_FORMAT_E2M1)
        raw >>= 2;
      raw &= (1u << tcgen05_mxf8f6f4_format_bits(format)) - 1;
    }
    values[i] = T(raw);
  }
  return values;
}

template <typename T, typename Read>
bool tcgen05_gather_unscaled(const tcgen05_shared_descriptor_t &sd,
                             unsigned rows, unsigned k, unsigned group,
                             uint8_t format, bool transpose,
                             std::vector<T> &values, Read read) {
  if (!tcgen05_mma_shared_type_supported(sd, sizeof(T), transpose))
    return false;
  if constexpr (sizeof(T) >= 2)
    return tcgen05_gather_shared(sd, rows, k, group, transpose, values, read);
  else
    return tcgen05_gather_small_float(sd, rows, k, group, format, transpose,
                                      values, read);
}

template <typename T>
std::vector<uint32_t>
tcgen05_dense_unscaled_compute(const tcgen05_mma_descriptor_t &desc,
                               const std::vector<T> &a, const std::vector<T> &b,
                               const std::vector<uint32_t> &input,
                               bool accumulate, unsigned scale_input_d) {
  if constexpr (std::is_same_v<T, uint32_t>) {
    return tcgen05_mma_tf32_compute_words(
        desc.m, desc.n, a, b, input, accumulate, desc.negate_a, desc.negate_b,
        scale_input_d, desc.transpose_a, desc.transpose_b, desc.k);
  } else if constexpr (std::is_same_v<T, uint16_t>) {
    return tcgen05_mma_f16_compute_words(desc, a, b, input, accumulate,
                                         scale_input_d);
  } else {
    static_assert(std::is_same_v<T, uint8_t>);
    assert(scale_input_d == 0);
    if (desc.d_type == 2)
      return tcgen05_mma_i8_compute_words(desc, a, b, input, accumulate);
    // Arithmetic only: identity factors do not introduce scale-memory traffic.
    auto input_f32 = input;
    if (accumulate && desc.d_type == TCGEN05_MMA_TYPE_FIELD_F16)
      for (auto &word : input_f32)
        word = tcgen05_f32_to_bits(tcgen05_f16_to_f32(uint16_t(word)));
    auto output = tcgen05_mma_mxf8f6f4_compute_words(
        desc, a, b,
        std::vector<uint8_t>(desc.m * desc.k / tcgen05_scale_k_span(desc), 127),
        std::vector<uint8_t>(desc.n * desc.k / tcgen05_scale_k_span(desc), 127),
        input_f32, accumulate);
    if (desc.d_type == TCGEN05_MMA_TYPE_FIELD_F16)
      for (auto &word : output)
        word = tcgen05_f32_to_f16(tcgen05_bits_to_f32(word));
    return output;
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
                      const auto &input, bool accumulate, unsigned) {
        return tcgen05_dense_unscaled_compute(d, a, b, input, accumulate,
                                              scale_input_d);
      });
}
} // namespace flash_gpgpu_sim
