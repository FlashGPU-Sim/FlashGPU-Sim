// CUDA kernels with inline PTX for FP8 mma.sync instructions:
//   mma.sync.aligned.m16n8k16.row.col.dtype.f8type.f8type.ctype
//   mma.sync.aligned.m16n8k32.row.col.dtype.f8type.f8type.ctype
// with .e4m3/.e5m2 inputs (independently per operand) and .f16/.f32
// accumulator. All test values are exactly representable in the input and
// accumulator formats, so results are compared exactly.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int M = 16;
constexpr int N = 8;

float decode_e4m3(uint8_t bits) {
  const int sign = (bits >> 7) & 0x1;
  const int exp = (bits >> 3) & 0xF;
  const int mant = bits & 0x7;
  float value;
  if (exp == 0) {
    value = std::ldexp(static_cast<float>(mant) / 8.0f, -6);
  } else if (exp == 0xF && mant == 0x7) {
    value = NAN;
  } else {
    value = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
  }
  return sign ? -value : value;
}

float decode_e5m2(uint8_t bits) {
  const int sign = (bits >> 7) & 0x1;
  const int exp = (bits >> 2) & 0x1F;
  const int mant = bits & 0x3;
  float value;
  if (exp == 0) {
    value = std::ldexp(static_cast<float>(mant) / 4.0f, -14);
  } else if (exp == 0x1F) {
    value = mant == 0 ? INFINITY : NAN;
  } else {
    value = std::ldexp(1.0f + static_cast<float>(mant) / 4.0f, exp - 15);
  }
  return sign ? -value : value;
}

float decode_fp8(uint8_t bits, bool is_e4m3) {
  return is_e4m3 ? decode_e4m3(bits) : decode_e5m2(bits);
}

// Find the encoding of an exactly representable value by exhaustive search.
uint8_t encode_fp8(float value, bool is_e4m3) {
  for (int bits = 0; bits < 256; bits++) {
    if (decode_fp8(static_cast<uint8_t>(bits), is_e4m3) == value)
      return static_cast<uint8_t>(bits);
  }
  return 0xFF;
}

__device__ uint32_t pack4(const uint8_t *v) {
  return static_cast<uint32_t>(v[0]) | (static_cast<uint32_t>(v[1]) << 8) |
         (static_cast<uint32_t>(v[2]) << 16) |
         (static_cast<uint32_t>(v[3]) << 24);
}

// Load this lane's A fragment. A is row-major M x K.
// K=16: a[0..3] row groupID, a[4..7] row groupID+8, col 4t+(i&3).
// K=32: a[0..3] row groupID, a[4..7] row groupID+8, a[8..11] row groupID
//       at col+16, a[12..15] row groupID+8 at col+16.
template <int K>
__device__ void load_a_frag(const uint8_t *A, int groupID, int t,
                            uint32_t *a_frag) {
  const int a_regs = K / 8;
  for (int reg = 0; reg < a_regs; reg++) {
    uint8_t vals[4];
    int row, col_base;
    if (K == 16) {
      row = (reg == 0) ? groupID : groupID + 8;
      col_base = t * 4;
    } else {
      row = (reg % 2 == 0) ? groupID : groupID + 8;
      col_base = t * 4 + (reg >= 2 ? 16 : 0);
    }
    for (int j = 0; j < 4; j++) vals[j] = A[row * K + col_base + j];
    a_frag[reg] = pack4(vals);
  }
}

// Load this lane's B fragment. B is column-major K x N (B[col * K + k]).
template <int K>
__device__ void load_b_frag(const uint8_t *B, int groupID, int t,
                            uint32_t *b_frag) {
  const int b_regs = K / 16;
  for (int reg = 0; reg < b_regs; reg++) {
    uint8_t vals[4];
    const int row_base = t * 4 + (reg == 1 ? 16 : 0);
    for (int j = 0; j < 4; j++) vals[j] = B[groupID * K + row_base + j];
    b_frag[reg] = pack4(vals);
  }
}

__device__ void load_c_frag_f32(const float *C, int groupID, int t,
                                float *c_frag) {
  for (int i = 0; i < 4; i++) {
    const int row = (i < 2) ? groupID : groupID + 8;
    const int col = t * 2 + (i & 1);
    c_frag[i] = C[row * N + col];
  }
}

__device__ void store_d_frag_f32(float *D, int groupID, int t,
                                 const float *d_frag) {
  for (int i = 0; i < 4; i++) {
    const int row = (i < 2) ? groupID : groupID + 8;
    const int col = t * 2 + (i & 1);
    D[row * N + col] = d_frag[i];
  }
}

__device__ void load_c_frag_f16(const __half *C, int groupID, int t,
                                uint32_t *c_frag) {
  for (int reg = 0; reg < 2; reg++) {
    const int row = (reg == 0) ? groupID : groupID + 8;
    const int col = t * 2;
    const uint16_t lo = reinterpret_cast<const uint16_t *>(C)[row * N + col];
    const uint16_t hi =
        reinterpret_cast<const uint16_t *>(C)[row * N + col + 1];
    c_frag[reg] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  }
}

__device__ void store_d_frag_f16(__half *D, int groupID, int t,
                                 const uint32_t *d_frag) {
  for (int reg = 0; reg < 2; reg++) {
    const int row = (reg == 0) ? groupID : groupID + 8;
    const int col = t * 2;
    reinterpret_cast<uint16_t *>(D)[row * N + col] =
        static_cast<uint16_t>(d_frag[reg] & 0xFFFFu);
    reinterpret_cast<uint16_t *>(D)[row * N + col + 1] =
        static_cast<uint16_t>((d_frag[reg] >> 16) & 0xFFFFu);
  }
}

#define MMA_FP8_F32(KVAL, ATYPE, BTYPE)                                        \
  __global__ void mma_m16n8k##KVAL##_f32_##ATYPE##_##BTYPE##_kernel(           \
      const uint8_t *A, const uint8_t *B, const float *C, float *D) {          \
    const int lane = threadIdx.x % 32;                                         \
    const int groupID = lane >> 2;                                             \
    const int t = lane % 4;                                                    \
    uint32_t a_frag[KVAL / 8], b_frag[KVAL / 16];                              \
    float c_frag[4], d_frag[4];                                                \
    load_a_frag<KVAL>(A, groupID, t, a_frag);                                  \
    load_b_frag<KVAL>(B, groupID, t, b_frag);                                  \
    load_c_frag_f32(C, groupID, t, c_frag);                                    \
    if constexpr (KVAL == 32) {                                                \
      asm volatile(                                                            \
          "mma.sync.aligned.m16n8k32.row.col.f32." #ATYPE "." #BTYPE           \
          ".f32 "                                                              \
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "                     \
          "{%10, %11, %12, %13};\n"                                            \
          : "=f"(d_frag[0]), "=f"(d_frag[1]), "=f"(d_frag[2]), "=f"(d_frag[3]) \
          : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]),    \
            "r"(b_frag[0]), "r"(b_frag[1]), "f"(c_frag[0]), "f"(c_frag[1]),    \
            "f"(c_frag[2]), "f"(c_frag[3]));                                   \
    } else {                                                                   \
      asm volatile(                                                            \
          "mma.sync.aligned.m16n8k16.row.col.f32." #ATYPE "." #BTYPE           \
          ".f32 "                                                              \
          "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"             \
          : "=f"(d_frag[0]), "=f"(d_frag[1]), "=f"(d_frag[2]), "=f"(d_frag[3]) \
          : "r"(a_frag[0]), "r"(a_frag[1]), "r"(b_frag[0]), "f"(c_frag[0]),    \
            "f"(c_frag[1]), "f"(c_frag[2]), "f"(c_frag[3]));                   \
    }                                                                          \
    store_d_frag_f32(D, groupID, t, d_frag);                                   \
  }

#define MMA_FP8_F16(KVAL, ATYPE, BTYPE)                                       \
  __global__ void mma_m16n8k##KVAL##_f16_##ATYPE##_##BTYPE##_kernel(          \
      const uint8_t *A, const uint8_t *B, const __half *C, __half *D) {       \
    const int lane = threadIdx.x % 32;                                        \
    const int groupID = lane >> 2;                                            \
    const int t = lane % 4;                                                   \
    uint32_t a_frag[KVAL / 8], b_frag[KVAL / 16];                             \
    uint32_t c_frag[2], d_frag[2];                                            \
    load_a_frag<KVAL>(A, groupID, t, a_frag);                                 \
    load_b_frag<KVAL>(B, groupID, t, b_frag);                                 \
    load_c_frag_f16(C, groupID, t, c_frag);                                   \
    if constexpr (KVAL == 32) {                                               \
      asm volatile("mma.sync.aligned.m16n8k32.row.col.f16." #ATYPE "." #BTYPE \
                   ".f16 "                                                    \
                   "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"        \
                   : "=r"(d_frag[0]), "=r"(d_frag[1])                         \
                   : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]),          \
                     "r"(a_frag[3]), "r"(b_frag[0]), "r"(b_frag[1]),          \
                     "r"(c_frag[0]), "r"(c_frag[1]));                         \
    } else {                                                                  \
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f16." #ATYPE "." #BTYPE \
                   ".f16 "                                                    \
                   "{%0, %1}, {%2, %3}, {%4}, {%5, %6};\n"                    \
                   : "=r"(d_frag[0]), "=r"(d_frag[1])                         \
                   : "r"(a_frag[0]), "r"(a_frag[1]), "r"(b_frag[0]),          \
                     "r"(c_frag[0]), "r"(c_frag[1]));                         \
    }                                                                         \
    store_d_frag_f16(D, groupID, t, d_frag);                                  \
  }

MMA_FP8_F32(32, e4m3, e4m3)
MMA_FP8_F32(32, e5m2, e5m2)
MMA_FP8_F32(32, e4m3, e5m2)
MMA_FP8_F32(16, e5m2, e4m3)
MMA_FP8_F16(32, e4m3, e4m3)
MMA_FP8_F16(16, e5m2, e5m2)

#undef MMA_FP8_F32
#undef MMA_FP8_F16

using F32Kernel = void (*)(const uint8_t *, const uint8_t *, const float *,
                           float *);
using F16Kernel = void (*)(const uint8_t *, const uint8_t *, const __half *,
                           __half *);

// Deterministic distinct values, exactly representable in both FP8 formats.
float pattern_value(int i, int j, int seed, bool small) {
  static const float kValues[] = {-2.0f, -1.5f, -1.0f, -0.5f, -0.25f,
                                  0.0f,  0.25f, 0.5f,  0.75f, 1.0f,
                                  1.25f, 1.5f,  2.0f,  3.0f};
  static const float kSmall[] = {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f};
  if (small) return kSmall[(i * 3 + j * 7 + seed) % 5];
  return kValues[(i * 5 + j * 3 + seed) % 14];
}

struct Case {
  int k;
  bool a_is_e4m3;
  bool b_is_e4m3;
  bool acc_is_f16;
  std::vector<uint8_t> a_bits, b_bits;
  std::vector<float> a_vals, b_vals, c_vals, ref;
};

Case make_case(int k, bool a_is_e4m3, bool b_is_e4m3, bool acc_is_f16) {
  Case c;
  c.k = k;
  c.a_is_e4m3 = a_is_e4m3;
  c.b_is_e4m3 = b_is_e4m3;
  c.acc_is_f16 = acc_is_f16;
  c.a_bits.resize(M * k);
  c.b_bits.resize(k * N);
  c.a_vals.resize(M * k);
  c.b_vals.resize(k * N);
  c.c_vals.resize(M * N);
  c.ref.resize(M * N);
  for (int row = 0; row < M; row++) {
    for (int kk = 0; kk < k; kk++) {
      const float v = pattern_value(row, kk, 1, acc_is_f16);
      c.a_vals[row * k + kk] = v;
      c.a_bits[row * k + kk] = encode_fp8(v, a_is_e4m3);
    }
  }
  for (int col = 0; col < N; col++) {
    for (int kk = 0; kk < k; kk++) {
      const float v = pattern_value(kk, col, 4, acc_is_f16);
      c.b_vals[col * k + kk] = v;
      c.b_bits[col * k + kk] = encode_fp8(v, b_is_e4m3);
    }
  }
  for (int row = 0; row < M; row++)
    for (int col = 0; col < N; col++)
      c.c_vals[row * N + col] =
          static_cast<float>((row * 3 + col * 5) % 9 - 4) * 0.5f;
  for (int row = 0; row < M; row++) {
    for (int col = 0; col < N; col++) {
      double sum = c.c_vals[row * N + col];
      for (int kk = 0; kk < k; kk++)
        sum += static_cast<double>(c.a_vals[row * k + kk]) *
               c.b_vals[col * k + kk];
      c.ref[row * N + col] = static_cast<float>(sum);
    }
  }
  return c;
}

void run_f32_case(F32Kernel kernel, const Case &c) {
  uint8_t *d_a = nullptr, *d_b = nullptr;
  float *d_c = nullptr, *d_d = nullptr;
  ASSERT_EQ(cudaMalloc(&d_a, c.a_bits.size()), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_b, c.b_bits.size()), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_c, M * N * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_d, M * N * sizeof(float)), cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(d_a, c.a_bits.data(), c.a_bits.size(), cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(d_b, c.b_bits.data(), c.b_bits.size(), cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_c, c.c_vals.data(), M * N * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  kernel<<<1, 32>>>(d_a, d_b, d_c, d_d);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  std::vector<float> got(M * N);
  ASSERT_EQ(cudaMemcpy(got.data(), d_d, M * N * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);
  cudaFree(d_d);
  for (int i = 0; i < M * N; i++)
    EXPECT_EQ(got[i], c.ref[i]) << "mismatch at index " << i;
}

void run_f16_case(F16Kernel kernel, const Case &c) {
  std::vector<__half> h_c(M * N), h_d(M * N);
  for (int i = 0; i < M * N; i++) h_c[i] = __float2half(c.c_vals[i]);
  uint8_t *d_a = nullptr, *d_b = nullptr;
  __half *d_c = nullptr, *d_d = nullptr;
  ASSERT_EQ(cudaMalloc(&d_a, c.a_bits.size()), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_b, c.b_bits.size()), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_c, M * N * sizeof(__half)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_d, M * N * sizeof(__half)), cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(d_a, c.a_bits.data(), c.a_bits.size(), cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(d_b, c.b_bits.data(), c.b_bits.size(), cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_c, h_c.data(), M * N * sizeof(__half),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  kernel<<<1, 32>>>(d_a, d_b, d_c, d_d);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(h_d.data(), d_d, M * N * sizeof(__half),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);
  cudaFree(d_d);
  for (int i = 0; i < M * N; i++)
    EXPECT_EQ(__half2float(h_d[i]), c.ref[i]) << "mismatch at index " << i;
}

// Run an .f32 kernel and return the raw D fragment values (for NaN/inf
// cases EXPECT_EQ cannot compare).
std::vector<float> run_f32_kernel_raw(F32Kernel kernel, const Case &c) {
  uint8_t *d_a = nullptr, *d_b = nullptr;
  float *d_c = nullptr, *d_d = nullptr;
  EXPECT_EQ(cudaMalloc(&d_a, c.a_bits.size()), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&d_b, c.b_bits.size()), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&d_c, M * N * sizeof(float)), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&d_d, M * N * sizeof(float)), cudaSuccess);
  EXPECT_EQ(
      cudaMemcpy(d_a, c.a_bits.data(), c.a_bits.size(), cudaMemcpyHostToDevice),
      cudaSuccess);
  EXPECT_EQ(
      cudaMemcpy(d_b, c.b_bits.data(), c.b_bits.size(), cudaMemcpyHostToDevice),
      cudaSuccess);
  EXPECT_EQ(cudaMemcpy(d_c, c.c_vals.data(), M * N * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  kernel<<<1, 32>>>(d_a, d_b, d_c, d_d);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  std::vector<float> got(M * N);
  EXPECT_EQ(cudaMemcpy(got.data(), d_d, M * N * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);
  cudaFree(d_d);
  return got;
}

// Run an .f16 kernel and return the raw D half bit patterns (for exact
// rounding/overflow checks). C values come from c.c_vals, which must be
// exactly representable in f16.
std::vector<uint16_t> run_f16_kernel_raw_bits(F16Kernel kernel,
                                              const Case &c) {
  std::vector<__half> h_c(M * N), h_d(M * N);
  for (int i = 0; i < M * N; i++) h_c[i] = __float2half(c.c_vals[i]);
  uint8_t *d_a = nullptr, *d_b = nullptr;
  __half *d_c = nullptr, *d_d = nullptr;
  EXPECT_EQ(cudaMalloc(&d_a, c.a_bits.size()), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&d_b, c.b_bits.size()), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&d_c, M * N * sizeof(__half)), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&d_d, M * N * sizeof(__half)), cudaSuccess);
  EXPECT_EQ(
      cudaMemcpy(d_a, c.a_bits.data(), c.a_bits.size(), cudaMemcpyHostToDevice),
      cudaSuccess);
  EXPECT_EQ(
      cudaMemcpy(d_b, c.b_bits.data(), c.b_bits.size(), cudaMemcpyHostToDevice),
      cudaSuccess);
  EXPECT_EQ(cudaMemcpy(d_c, h_c.data(), M * N * sizeof(__half),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  kernel<<<1, 32>>>(d_a, d_b, d_c, d_d);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(h_d.data(), d_d, M * N * sizeof(__half),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);
  cudaFree(d_d);
  std::vector<uint16_t> bits(M * N);
  for (int i = 0; i < M * N; i++)
    bits[i] = reinterpret_cast<const uint16_t *>(h_d.data())[i];
  return bits;
}

}  // namespace

TEST(MMAFP8Test, EncodingAnchors) {
  EXPECT_EQ(decode_e4m3(0x7E), 448.0f);              // largest finite E4M3
  EXPECT_EQ(decode_e4m3(0x01), 0.001953125f);        // smallest E4M3 subnormal
  EXPECT_TRUE(std::isnan(decode_e4m3(0x7F)));        // E4M3 NaN
  EXPECT_EQ(decode_e5m2(0x7B), 57344.0f);            // largest finite E5M2
  EXPECT_EQ(decode_e5m2(0x01), 1.52587890625e-05f);  // smallest E5M2 subnormal
  EXPECT_TRUE(std::isinf(decode_e5m2(0x7C)));        // E5M2 infinity
  EXPECT_TRUE(std::isnan(decode_e5m2(0x7D)));        // E5M2 NaN
}

TEST(MMAFP8Test, M16N8K32F32E4M3E4M3) {
  run_f32_case(mma_m16n8k32_f32_e4m3_e4m3_kernel,
               make_case(32, true, true, false));
}

TEST(MMAFP8Test, M16N8K32F32E5M2E5M2) {
  run_f32_case(mma_m16n8k32_f32_e5m2_e5m2_kernel,
               make_case(32, false, false, false));
}

TEST(MMAFP8Test, M16N8K32F32E4M3E5M2) {
  run_f32_case(mma_m16n8k32_f32_e4m3_e5m2_kernel,
               make_case(32, true, false, false));
}

TEST(MMAFP8Test, M16N8K16F32E5M2E4M3) {
  run_f32_case(mma_m16n8k16_f32_e5m2_e4m3_kernel,
               make_case(16, false, true, false));
}

TEST(MMAFP8Test, M16N8K32F16E4M3E4M3) {
  run_f16_case(mma_m16n8k32_f16_e4m3_e4m3_kernel,
               make_case(32, true, true, true));
}

TEST(MMAFP8Test, M16N8K16F16E5M2E5M2) {
  run_f16_case(mma_m16n8k16_f16_e5m2_e5m2_kernel,
               make_case(16, false, false, true));
}

// Largest finite E4M3 value, smallest subnormal, and NaN propagation
// (positive and negative): A row 0 is all 448, row 1 is all 2^-9, row 2
// holds a NaN, row 3 is all -448, row 4 is all -2^-9, row 5 holds a
// negative NaN; B is one-hot
// in k (B[k=0][col] = 1, else 0) and C is zero, so D[row][col] = A[row][0].
TEST(MMAFP8Test, M16N8K32F32E4M3SpecialValues) {
  Case c = make_case(32, true, true, false);
  std::fill(c.a_bits.begin(), c.a_bits.end(), encode_fp8(0.0f, true));
  std::fill(c.b_bits.begin(), c.b_bits.end(), encode_fp8(0.0f, true));
  std::fill(c.c_vals.begin(), c.c_vals.end(), 0.0f);
  for (int kk = 0; kk < 32; kk++) {
    c.a_bits[0 * 32 + kk] = 0x7E;  // 448
    c.a_bits[1 * 32 + kk] = 0x01;  // 2^-9
    c.a_bits[2 * 32 + kk] = encode_fp8(1.0f, true);
    c.a_bits[3 * 32 + kk] = 0xFE;  // -448
    c.a_bits[4 * 32 + kk] = 0x81;  // -2^-9 (negative subnormal)
    c.a_bits[5 * 32 + kk] = encode_fp8(1.0f, true);
  }
  c.a_bits[2 * 32 + 0] = 0x7F;  // NaN
  c.a_bits[5 * 32 + 0] = 0xFF;  // negative NaN
  for (int col = 0; col < N; col++)
    c.b_bits[col * 32 + 0] = encode_fp8(1.0f, true);
  for (int row = 0; row < M; row++) {
    for (int col = 0; col < N; col++) {
      float expected = 0.0f;
      if (row == 0)
        expected = 448.0f;
      else if (row == 1)
        expected = 0.001953125f;
      else if (row == 2 || row == 5)
        expected = NAN;
      else if (row == 3)
        expected = -448.0f;
      else if (row == 4)
        expected = -0.001953125f;
      c.ref[row * N + col] = expected;
    }
  }
  // run_f32_case compares with EXPECT_EQ, which NaN never satisfies; run
  // the kernel directly here instead.
  uint8_t *d_a = nullptr, *d_b = nullptr;
  float *d_c = nullptr, *d_d = nullptr;
  ASSERT_EQ(cudaMalloc(&d_a, c.a_bits.size()), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_b, c.b_bits.size()), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_c, M * N * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_d, M * N * sizeof(float)), cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(d_a, c.a_bits.data(), c.a_bits.size(), cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(d_b, c.b_bits.data(), c.b_bits.size(), cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_c, c.c_vals.data(), M * N * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  mma_m16n8k32_f32_e4m3_e4m3_kernel<<<1, 32>>>(d_a, d_b, d_c, d_d);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  std::vector<float> got(M * N);
  ASSERT_EQ(cudaMemcpy(got.data(), d_d, M * N * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);
  cudaFree(d_d);
  for (int row = 0; row < M; row++) {
    for (int col = 0; col < N; col++) {
      const float expected = c.ref[row * N + col];
      if (std::isnan(expected)) {
        EXPECT_TRUE(std::isnan(got[row * N + col]))
            << "expected NaN at row " << row << " col " << col;
      } else {
        EXPECT_EQ(got[row * N + col], expected)
            << "mismatch at row " << row << " col " << col;
      }
    }
  }
}

// E5M2 infinity: A row 0 is +inf at k=0 and 0 elsewhere, B is one-hot in k
// with B[k=0][0] = 1 and B[k=0][col>0] = 0, so D[0][0] = +inf and
// D[0][col>0] = NaN (inf * 0). All other rows are zero.
TEST(MMAFP8Test, M16N8K32F32E5M2Infinity) {
  Case c = make_case(32, false, false, false);
  std::fill(c.a_bits.begin(), c.a_bits.end(), encode_fp8(0.0f, false));
  std::fill(c.b_bits.begin(), c.b_bits.end(), encode_fp8(0.0f, false));
  std::fill(c.c_vals.begin(), c.c_vals.end(), 0.0f);
  c.a_bits[0] = 0x7C;  // +inf
  c.b_bits[0] = encode_fp8(1.0f, false);
  uint8_t *d_a = nullptr, *d_b = nullptr;
  float *d_c = nullptr, *d_d = nullptr;
  ASSERT_EQ(cudaMalloc(&d_a, c.a_bits.size()), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_b, c.b_bits.size()), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_c, M * N * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_d, M * N * sizeof(float)), cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(d_a, c.a_bits.data(), c.a_bits.size(), cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(d_b, c.b_bits.data(), c.b_bits.size(), cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_c, c.c_vals.data(), M * N * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  mma_m16n8k32_f32_e5m2_e5m2_kernel<<<1, 32>>>(d_a, d_b, d_c, d_d);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  std::vector<float> got(M * N);
  ASSERT_EQ(cudaMemcpy(got.data(), d_d, M * N * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);
  cudaFree(d_d);
  EXPECT_TRUE(std::isinf(got[0]) && got[0] > 0);
  for (int col = 1; col < N; col++)
    EXPECT_TRUE(std::isnan(got[col])) << "expected NaN at col " << col;
  for (int i = N; i < M * N; i++)
    EXPECT_EQ(got[i], 0.0f) << "mismatch at index " << i;
}

// E5M2 special values through the instruction (the EncodingAnchors test
// only exercises the host decode helpers): largest finite, smallest
// subnormal, direct NaN, and -inf, positive and negative. B is one-hot
// in k (B[k=0][col] = 1, else 0) and C is zero, so D[row][col] =
// A[row][0].
TEST(MMAFP8Test, M16N8K32F32E5M2SpecialValues) {
  Case c = make_case(32, false, false, false);
  std::fill(c.a_bits.begin(), c.a_bits.end(), encode_fp8(0.0f, false));
  std::fill(c.b_bits.begin(), c.b_bits.end(), encode_fp8(0.0f, false));
  std::fill(c.c_vals.begin(), c.c_vals.end(), 0.0f);
  const uint8_t kRowBits[] = {0x7B,  // 57344 (largest finite E5M2)
                              0x01,  // 2^-16 (smallest subnormal)
                              0x7D,  // NaN
                              0xFC,  // -inf
                              0xFB,  // -57344
                              0x81}; // -2^-16 (negative subnormal)
  // Only k=0 carries the special value (rest 1.0): with B one-hot in k,
  // a NaN/-inf at k>0 would meet B=0 and poison the sum (inf * 0 = NaN).
  for (int row = 0; row < 6; row++) {
    for (int kk = 0; kk < 32; kk++)
      c.a_bits[row * 32 + kk] = encode_fp8(1.0f, false);
    c.a_bits[row * 32 + 0] = kRowBits[row];
  }
  for (int col = 0; col < N; col++)
    c.b_bits[col * 32 + 0] = encode_fp8(1.0f, false);
  const std::vector<float> got =
      run_f32_kernel_raw(mma_m16n8k32_f32_e5m2_e5m2_kernel, c);
  for (int col = 0; col < N; col++) {
    EXPECT_EQ(got[0 * N + col], 57344.0f) << "col " << col;
    EXPECT_EQ(got[1 * N + col], 1.52587890625e-05f) << "col " << col;
    EXPECT_TRUE(std::isnan(got[2 * N + col])) << "col " << col;
    EXPECT_TRUE(std::isinf(got[3 * N + col]) && got[3 * N + col] < 0)
        << "col " << col;
    EXPECT_EQ(got[4 * N + col], -57344.0f) << "col " << col;
    EXPECT_EQ(got[5 * N + col], -1.52587890625e-05f) << "col " << col;
  }
  for (int i = 6 * N; i < M * N; i++)
    EXPECT_EQ(got[i], 0.0f) << "mismatch at index " << i;
}

// .f16 accumulator store rounding: round-to-nearest-even on an exact tie
// and overflow to +inf. Only k=0 contributes: A[0][0] = 2^-9 (E4M3
// subnormal 0x01), A[1][0] = 448 (0x7E); B[0][0] = 0.25, B[0][1] = 256,
// other B entries 0; C[0][0] = 1 + 2^-10 (f16 0x3c01), other C entries 0.
//   D[0][0] = 1 + 2^-10 + 2^-11: exact tie between 0x3c01 and 0x3c02,
//             RNE picks the even mantissa 0x3c02 (RZ would give 0x3c01)
//   D[0][1] = 2^-9 * 256 = 0.5 (0x3800)
//   D[1][0] = 448 * 0.25 = 112 (0x5700)
//   D[1][1] = 448 * 256 = 114688 > 65504, overflows to +inf (0x7c00)
TEST(MMAFP8Test, M16N8K32F16RneTieAndOverflow) {
  Case c = make_case(32, true, true, true);
  std::fill(c.a_bits.begin(), c.a_bits.end(), encode_fp8(0.0f, true));
  std::fill(c.b_bits.begin(), c.b_bits.end(), encode_fp8(0.0f, true));
  std::fill(c.c_vals.begin(), c.c_vals.end(), 0.0f);
  c.a_bits[0 * 32 + 0] = 0x01;                    // 2^-9
  c.a_bits[1 * 32 + 0] = 0x7E;                    // 448
  c.b_bits[0 * 32 + 0] = encode_fp8(0.25f, true);
  c.b_bits[1 * 32 + 0] = encode_fp8(256.0f, true);
  c.c_vals[0] = 1.0009765625f;  // f16 0x3c01
  const std::vector<uint16_t> got =
      run_f16_kernel_raw_bits(mma_m16n8k32_f16_e4m3_e4m3_kernel, c);
  EXPECT_EQ(got[0 * N + 0], 0x3c02);  // RNE tie to even
  EXPECT_EQ(got[0 * N + 1], 0x3800);  // 0.5
  EXPECT_EQ(got[1 * N + 0], 0x5700);  // 112
  EXPECT_EQ(got[1 * N + 1], 0x7c00);  // +inf overflow
  for (int i = 0; i < M * N; i++) {
    if (i == 0 || i == 1 || i == N || i == N + 1) continue;
    EXPECT_EQ(got[i], 0x0000) << "mismatch at index " << i;
  }
}
