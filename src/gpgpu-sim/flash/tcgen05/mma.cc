#include "mma.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace flash_gpgpu_sim {

namespace {

[[noreturn]] void fail(const char *message) {
  std::fprintf(stderr, "GPGPU-Sim ERROR: %s\n", message);
  std::abort();
}

float f16_input_to_f32(uint16_t value, uint8_t type) {
  switch (type) {
  case TCGEN05_MMA_TYPE_FIELD_F16:
    return tcgen05_f16_to_f32(value);
  case TCGEN05_MMA_TYPE_FIELD_ONE:
    return tcgen05_bf16_to_f32(value);
  default:
    fail("unsupported tcgen05 kind::f16 input data type");
  }
}

float scaled_input_d(const tcgen05_mma_descriptor_t &desc, uint32_t word,
                     bool enable_input_d, uint32_t scale_input_d) {
  if (!enable_input_d)
    return 0.0f;
  float value = desc.d_type == 0
                    ? tcgen05_f16_to_f32(static_cast<uint16_t>(word & 0xffff))
                    : tcgen05_bits_to_f32(word);
  if (scale_input_d != 0)
    value = std::ldexp(value, -static_cast<int>(scale_input_d));
  return value;
}

uint32_t pack_output_d(const tcgen05_mma_descriptor_t &desc, float sum) {
  if (desc.d_type == 0)
    return tcgen05_f32_to_f16(sum);
  return tcgen05_f32_to_bits(sum);
}

void check_scale_input_d(uint32_t scale_input_d) {
  if (scale_input_d > 15)
    fail("tcgen05.mma scale-input-d must be in [0, 15]");
}

} // namespace

float tcgen05_f16_to_f32(uint16_t f16) {
  uint32_t sign = (f16 >> 15) & 0x1;
  uint32_t exp = (f16 >> 10) & 0x1f;
  uint32_t frac = f16 & 0x3ff;

  if (exp == 0) {
    if (frac == 0)
      return sign ? -0.0f : 0.0f;
    float result = frac / 1024.0f / 16384.0f;
    return sign ? -result : result;
  }
  if (exp == 31)
    return frac ? NAN : (sign ? -INFINITY : INFINITY);

  uint32_t f32_exp = exp - 15 + 127;
  uint32_t f32_frac = frac << 13;
  uint32_t f32_bits = (sign << 31) | (f32_exp << 23) | f32_frac;
  return tcgen05_bits_to_f32(f32_bits);
}

float tcgen05_bf16_to_f32(uint16_t bf16) {
  return tcgen05_bits_to_f32(static_cast<uint32_t>(bf16) << 16);
}

uint16_t tcgen05_f32_to_f16(float f32) {
  const uint32_t bits = tcgen05_f32_to_bits(f32);
  const uint32_t sign = (bits >> 16) & 0x8000;
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xff) - 127;
  uint32_t frac = bits & 0x7fffff;

  if (exp == 128) // inf / NaN
    return static_cast<uint16_t>(sign | 0x7c00 | (frac ? 0x200 : 0));
  if (exp > 15)
    return static_cast<uint16_t>(sign | 0x7c00);
  if (exp >= -14) {
    // Normal f16: round the 23-bit mantissa to 10 bits, ties to even.
    uint32_t mantissa = frac >> 13;
    const uint32_t remainder = frac & 0x1fff;
    if (remainder > 0x1000 || (remainder == 0x1000 && (mantissa & 1))) {
      ++mantissa;
      if (mantissa == 0x400) {
        mantissa = 0;
        if (exp == 15)
          return static_cast<uint16_t>(sign | 0x7c00);
        return static_cast<uint16_t>(sign |
                                     (static_cast<uint32_t>(exp + 16) << 10));
      }
    }
    return static_cast<uint16_t>(
        sign | (static_cast<uint32_t>(exp + 15) << 10) | mantissa);
  }
  if (exp < -24)
    return static_cast<uint16_t>(sign);
  // Subnormal f16: value = (1.frac) * 2^exp, in units of 2^-24.
  frac |= 0x800000;
  const int shift = -exp - 1; // 14..23
  uint32_t mantissa = frac >> shift;
  const uint32_t remainder = frac & ((1u << shift) - 1);
  const uint32_t halfway = 1u << (shift - 1);
  if (remainder > halfway || (remainder == halfway && (mantissa & 1)))
    ++mantissa;
  return static_cast<uint16_t>(sign | mantissa);
}

uint32_t tcgen05_f32_to_bits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

float tcgen05_bits_to_f32(uint32_t value) {
  float bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

float tcgen05_tf32_to_f32(uint32_t tf32_bits) {
  return tcgen05_bits_to_f32(tf32_bits & ~0x1fffu);
}

std::vector<uint16_t>
tcgen05_expand_sparse_a_f16(const tcgen05_mma_descriptor_t &desc,
                            const std::vector<uint16_t> &packed_a,
                            const std::vector<uint32_t> &meta_indices) {
  assert(desc.sparse && desc.kind == TCGEN05_MMA_KIND_F16);
  assert(packed_a.size() == static_cast<size_t>(desc.m) * (desc.k / 2));
  assert(meta_indices.size() == static_cast<size_t>(desc.m) * 8);
  std::vector<uint16_t> dense(static_cast<size_t>(desc.m) * desc.k, 0);
  for (uint32_t row = 0; row < desc.m; ++row) {
    for (uint32_t chunk = 0; chunk < 8; ++chunk) {
      uint32_t positions[2];
      tcgen05_sparse_index_positions(desc.kind, meta_indices[row * 8 + chunk],
                                     positions);
      for (uint32_t i = 0; i < 2; ++i) {
        dense[row * desc.k + chunk * 4 + positions[i]] =
            packed_a[row * (desc.k / 2) + chunk * 2 + i];
      }
    }
  }
  return dense;
}

std::vector<uint32_t>
tcgen05_expand_sparse_a_tf32(const tcgen05_mma_descriptor_t &desc,
                             const std::vector<uint32_t> &packed_a,
                             const std::vector<uint32_t> &meta_indices) {
  assert(desc.sparse && desc.kind == TCGEN05_MMA_KIND_TF32);
  assert(packed_a.size() == static_cast<size_t>(desc.m) * (desc.k / 2));
  assert(meta_indices.size() == static_cast<size_t>(desc.m) * 8);
  std::vector<uint32_t> dense(static_cast<size_t>(desc.m) * desc.k, 0);
  for (uint32_t row = 0; row < desc.m; ++row) {
    for (uint32_t chunk = 0; chunk < 8; ++chunk) {
      uint32_t positions[2];
      tcgen05_sparse_index_positions(desc.kind, meta_indices[row * 8 + chunk],
                                     positions);
      dense[row * desc.k + chunk * 2 + positions[0]] =
          packed_a[row * (desc.k / 2) + chunk];
    }
  }
  return dense;
}

std::vector<uint32_t> tcgen05_mma_f16_compute_words(
    const tcgen05_mma_descriptor_t &desc, const std::vector<uint16_t> &a,
    const std::vector<uint16_t> &b, const std::vector<uint32_t> &input_d,
    bool enable_input_d, uint32_t scale_input_d) {
  check_scale_input_d(scale_input_d);
  assert(a.size() == static_cast<size_t>(desc.m) * desc.k &&
         "TCGen05 MMA A matrix size does not match descriptor");
  assert(b.size() == static_cast<size_t>(desc.k) * desc.n &&
         "TCGen05 MMA B matrix size does not match descriptor");
  assert((!enable_input_d ||
          input_d.size() == static_cast<size_t>(desc.m) * desc.n) &&
         "TCGen05 MMA D matrix size does not match descriptor");

  std::vector<uint32_t> output(static_cast<size_t>(desc.m) * desc.n, 0);
  for (uint32_t row = 0; row < desc.m; ++row) {
    for (uint32_t col = 0; col < desc.n; ++col) {
      float sum =
          scaled_input_d(desc, enable_input_d ? input_d[row * desc.n + col] : 0,
                         enable_input_d, scale_input_d);
      for (uint32_t k = 0; k < desc.k; ++k) {
        uint32_t a_index =
            desc.transpose_a ? (k * desc.m + row) : (row * desc.k + k);
        uint32_t b_index =
            desc.transpose_b ? (col * desc.k + k) : (k * desc.n + col);
        float a_value = f16_input_to_f32(a[a_index], desc.a_type);
        float b_value = f16_input_to_f32(b[b_index], desc.b_type);
        if (desc.negate_a)
          a_value = -a_value;
        if (desc.negate_b)
          b_value = -b_value;
        sum += a_value * b_value;
      }
      output[row * desc.n + col] = pack_output_d(desc, sum);
    }
  }
  return output;
}

std::vector<uint32_t> tcgen05_mma_tf32_compute_words(
    const tcgen05_mma_descriptor_t &desc, const std::vector<uint32_t> &a,
    const std::vector<uint32_t> &b, const std::vector<uint32_t> &input_d,
    bool enable_input_d, uint32_t scale_input_d) {
  check_scale_input_d(scale_input_d);
  assert(desc.kind == TCGEN05_MMA_KIND_TF32 && desc.d_type == 1);
  assert(a.size() == static_cast<size_t>(desc.m) * desc.k &&
         "TCGen05 MMA A matrix size does not match descriptor");
  assert(b.size() == static_cast<size_t>(desc.k) * desc.n &&
         "TCGen05 MMA B matrix size does not match descriptor");
  assert((!enable_input_d ||
          input_d.size() == static_cast<size_t>(desc.m) * desc.n) &&
         "TCGen05 MMA D matrix size does not match descriptor");

  std::vector<uint32_t> output(static_cast<size_t>(desc.m) * desc.n, 0);
  for (uint32_t row = 0; row < desc.m; ++row) {
    for (uint32_t col = 0; col < desc.n; ++col) {
      float sum =
          scaled_input_d(desc, enable_input_d ? input_d[row * desc.n + col] : 0,
                         enable_input_d, scale_input_d);
      for (uint32_t k = 0; k < desc.k; ++k) {
        uint32_t a_index =
            desc.transpose_a ? (k * desc.m + row) : (row * desc.k + k);
        uint32_t b_index =
            desc.transpose_b ? (col * desc.k + k) : (k * desc.n + col);
        float a_value = tcgen05_tf32_to_f32(a[a_index]);
        float b_value = tcgen05_tf32_to_f32(b[b_index]);
        if (desc.negate_a)
          a_value = -a_value;
        if (desc.negate_b)
          b_value = -b_value;
        sum += a_value * b_value;
      }
      output[row * desc.n + col] = tcgen05_f32_to_bits(sum);
    }
  }
  return output;
}

} // namespace flash_gpgpu_sim
