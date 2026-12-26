#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>

// dp4a.atype.btype (PTX ISA, Integer Arithmetic Instructions: dp4a) and
// sub/mul.f16x2 (PTX ISA, Half Precision Floating-Point Instructions).
// Expected values below are worked out from those semantics directly:
// dp4a sign- or zero-extends each packed byte per its operand type and
// accumulates into the third operand; f16x2 forms operate on the two
// half-word lanes in parallel, low lane first.

namespace {

struct Dp4aCase {
  uint32_t a;
  uint32_t b;
  uint32_t c;
  uint32_t expected;
};

__global__ void dp4a_kernel(const Dp4aCase *cases, uint32_t *output) {
  const unsigned index = threadIdx.x;
  const uint32_t a = cases[index].a;
  const uint32_t b = cases[index].b;
  const uint32_t c = cases[index].c;
  uint32_t result = 0;
  // One case per sign combination, then the two wrap cases repeat
  // .u32.u32 and .s32.s32.
  switch (index) {
    case 0:
    case 5:
    case 6:
      asm volatile("dp4a.s32.s32 %0, %1, %2, %3;"
                   : "=r"(result) : "r"(a), "r"(b), "r"(c));
      break;
    case 1:
    case 4:
      asm volatile("dp4a.u32.u32 %0, %1, %2, %3;"
                   : "=r"(result) : "r"(a), "r"(b), "r"(c));
      break;
    case 2:
      asm volatile("dp4a.s32.u32 %0, %1, %2, %3;"
                   : "=r"(result) : "r"(a), "r"(b), "r"(c));
      break;
    default:
      asm volatile("dp4a.u32.s32 %0, %1, %2, %3;"
                   : "=r"(result) : "r"(a), "r"(b), "r"(c));
      break;
  }
  output[index] = result;
}

TEST(PtxDp4a, SignCombinationsAndWrap) {
  // Bytes are packed little-endian: byte 0 is the least significant.
  const Dp4aCase cases[] = {
      // a={1,-2,127,-128}, b={3,4,-1,2}, c=1000:
      // 3 - 8 - 127 - 256 + 1000 = 612.
      {0x807ffe01u, 0x02ff0403u, 1000u, 612u},
      // a={255,128,0,1}, b={2,2,255,255}, c=7:
      // 510 + 256 + 0 + 255 + 7 = 1028.
      {0x010080ffu, 0xffff0202u, 7u, 1028u},
      // a={-1,2,-3,4} signed, b={255,10,20,30} unsigned, c=-100:
      // -255 + 20 - 60 + 120 - 100 = -275.
      {0x04fd02ffu, 0x1e140affu, static_cast<uint32_t>(-100),
       static_cast<uint32_t>(-275)},
      // a={255,2,3,4} unsigned, b={-1,10,-20,30} signed, c=50:
      // -255 + 20 - 60 + 120 + 50 = -125.
      {0x040302ffu, 0x1eec0affu, 50u, static_cast<uint32_t>(-125)},
      // a=b={255,255,255,255}, c=UINT32_MAX: the sum 4*255*255 wraps
      // modulo 2^32 to 260099.
      {0xffffffffu, 0xffffffffu, 0xffffffffu, 260099u},
      // a={127,127,127,127}, b={-128,-128,-128,-128}, c=INT32_MIN:
      // INT32_MIN - 4*127*128 wraps past INT32_MIN to 0x7fff0200.
      {0x7f7f7f7fu, 0x80808080u, 0x80000000u, 0x7fff0200u},
      // a=b={-128,-128,-128,-128}, c=INT32_MAX:
      // INT32_MAX + 4*16384 wraps past INT32_MAX to 0x8000ffff.
      {0x80808080u, 0x80808080u, 0x7fffffffu, 0x8000ffffu},
  };
  constexpr unsigned kCases = sizeof(cases) / sizeof(cases[0]);
  Dp4aCase *device_cases = nullptr;
  uint32_t *device_output = nullptr;
  uint32_t output[kCases] = {};
  ASSERT_EQ(cudaSuccess, cudaMalloc(&device_cases, sizeof(cases)));
  ASSERT_EQ(cudaSuccess, cudaMalloc(&device_output, sizeof(output)));
  ASSERT_EQ(cudaSuccess, cudaMemcpy(device_cases, cases, sizeof(cases),
                                    cudaMemcpyHostToDevice));
  dp4a_kernel<<<1, kCases>>>(device_cases, device_output);
  ASSERT_EQ(cudaSuccess, cudaGetLastError());
  ASSERT_EQ(cudaSuccess, cudaMemcpy(output, device_output, sizeof(output),
                                    cudaMemcpyDeviceToHost));
  ASSERT_EQ(cudaSuccess, cudaFree(device_output));
  ASSERT_EQ(cudaSuccess, cudaFree(device_cases));
  for (unsigned i = 0; i < kCases; ++i)
    EXPECT_EQ(cases[i].expected, output[i]) << "case " << i;
}


__global__ void dp4a_immediate_kernel(uint32_t *output) {
  const uint32_t a = 0x04fd02ffu;  // {-1, 2, -3, 4}
  const uint32_t b = 0x1e140affu;  // {255, 10, 20, 30} unsigned
  uint32_t result = 0;
  // Literal accumulator, as nvcc emits for __dp4a(a, b, 0) and with a
  // negative literal: -255 + 20 - 60 + 120 = -175, then -275.
  asm volatile("dp4a.s32.u32 %0, %1, %2, 0;"
               : "=r"(result) : "r"(a), "r"(b));
  output[0] = result;
  asm volatile("dp4a.s32.u32 %0, %1, %2, -100;"
               : "=r"(result) : "r"(a), "r"(b));
  output[1] = result;
}

TEST(PtxDp4a, ImmediateAccumulator) {
  uint32_t *device_output = nullptr;
  uint32_t output[2] = {};
  ASSERT_EQ(cudaSuccess, cudaMalloc(&device_output, sizeof(output)));
  dp4a_immediate_kernel<<<1, 1>>>(device_output);
  ASSERT_EQ(cudaSuccess, cudaGetLastError());
  ASSERT_EQ(cudaSuccess, cudaMemcpy(output, device_output, sizeof(output),
                                    cudaMemcpyDeviceToHost));
  ASSERT_EQ(cudaSuccess, cudaFree(device_output));
  EXPECT_EQ(static_cast<uint32_t>(-175), output[0]);
  EXPECT_EQ(static_cast<uint32_t>(-275), output[1]);
}

struct F16x2Case {
  uint32_t a;
  uint32_t b;
  uint32_t expected;
};

// Lane values are given as (low, high) f16 bit patterns.
__host__ __device__ constexpr uint32_t pack2(uint16_t low, uint16_t high) {
  return (static_cast<uint32_t>(high) << 16) | low;
}

__global__ void f16x2_kernel(const F16x2Case *cases, uint32_t *output,
                             unsigned count) {
  const unsigned index = threadIdx.x;
  if (index >= count) return;
  const uint32_t a = cases[index].a;
  const uint32_t b = cases[index].b;
  uint32_t result = 0;
  switch (index) {
    case 0:  // sub.f16x2
    case 2:  // sub.f16x2, subnormal result kept
    case 8:  // sub.f16x2, subnormal input kept
      asm volatile("sub.f16x2 %0, %1, %2;" : "=r"(result) : "r"(a), "r"(b));
      break;
    case 1:  // mul.f16x2
    case 3:  // mul.f16x2, subnormal result kept
    case 10:  // mul.rn.f16x2, exact tie rounds to even
      asm volatile("mul.rn.f16x2 %0, %1, %2;" : "=r"(result) : "r"(a), "r"(b));
      break;
    case 4:  // sub.ftz.f16x2, subnormal result flushed
    case 9:  // sub.ftz.f16x2, subnormal inputs flushed
      asm volatile("sub.ftz.f16x2 %0, %1, %2;"
                   : "=r"(result) : "r"(a), "r"(b));
      break;
    case 5:  // mul.ftz.f16x2, subnormal result flushed
      asm volatile("mul.ftz.f16x2 %0, %1, %2;"
                   : "=r"(result) : "r"(a), "r"(b));
      break;
    case 6:   // sub.sat.f16x2
    case 11:  // sub.sat.f16x2, NaN lane flushed to +0
    case 13:  // sub.sat.f16x2, -0 lanes clamped to +0
      asm volatile("sub.sat.f16x2 %0, %1, %2;"
                   : "=r"(result) : "r"(a), "r"(b));
      break;
    case 7:   // mul.sat.f16x2
    case 12:  // mul.sat.f16x2, NaN lane flushed to +0
    case 14:  // mul.sat.f16x2, -0 lanes clamped to +0
      asm volatile("mul.sat.f16x2 %0, %1, %2;"
                   : "=r"(result) : "r"(a), "r"(b));
      break;
    case 15:  // mul.rn.ftz.sat.f16x2, flushed -0 clamped to +0
      asm volatile("mul.rn.ftz.sat.f16x2 %0, %1, %2;"
                   : "=r"(result) : "r"(a), "r"(b));
      break;
    case 16:  // sub.ftz.sat.f16x2, flushed -0 clamped to +0
      asm volatile("sub.ftz.sat.f16x2 %0, %1, %2;"
                   : "=r"(result) : "r"(a), "r"(b));
      break;
    case 17:  // mul.ftz.f16x2, unbounded-exponent tininess boundary
    case 18:  // mul.ftz.f16x2, tie at 2^-14 - 2^-26 kept
    case 19:  // mul.ftz.f16x2, subnormal inputs flushed
    case 21:  // mul.ftz.f16x2, negative subnormal result -> -0
      asm volatile("mul.ftz.f16x2 %0, %1, %2;"
                   : "=r"(result) : "r"(a), "r"(b));
      break;
    case 20:  // sub.ftz.f16x2, negative subnormal result -> -0
      asm volatile("sub.ftz.f16x2 %0, %1, %2;"
                   : "=r"(result) : "r"(a), "r"(b));
      break;
    case 22:  // mul.f16x2 (no .rn), overflow to +/-inf
    case 27:  // mul.f16x2 (no .rn)
      asm volatile("mul.f16x2 %0, %1, %2;" : "=r"(result) : "r"(a), "r"(b));
      break;
    case 23:  // sub.f16x2, overflow to +/-inf
      asm volatile("sub.f16x2 %0, %1, %2;" : "=r"(result) : "r"(a), "r"(b));
      break;
    case 24:  // add.sat.f16x2, -0 and NaN lanes flushed to +0
      asm volatile("add.sat.f16x2 %0, %1, %2;"
                   : "=r"(result) : "r"(a), "r"(b));
      break;
    case 25:  // add.ftz.f16x2, subnormal input and result flushed
      asm volatile("add.ftz.f16x2 %0, %1, %2;"
                   : "=r"(result) : "r"(a), "r"(b));
      break;
    case 26:  // add.ftz.sat.f16x2, flushed -0 clamped to +0
      asm volatile("add.ftz.sat.f16x2 %0, %1, %2;"
                   : "=r"(result) : "r"(a), "r"(b));
      break;
    default:  // case 28: sub.rn.f16x2
      asm volatile("sub.rn.f16x2 %0, %1, %2;"
                   : "=r"(result) : "r"(a), "r"(b));
      break;
  }
  output[index] = result;
}

TEST(PtxF16x2, SubAndMulLanesFtzSat) {
  const F16x2Case cases[] = {
      // 0: (1.5, -2.0) - (0.5, 0.25) = (1.0, -2.25).
      {pack2(0x3e00, 0xc000), pack2(0x3800, 0x3400),
       pack2(0x3c00, 0xc080)},
      // 1: (1.5, -2.0) * (2.0, 0.25) = (3.0, -0.5).
      {pack2(0x3e00, 0xc000), pack2(0x4000, 0x3400),
       pack2(0x4200, 0xb800)},
      // 2: (2^-13, 1.0) - (2^-13 - 2^-24, 0.5) = (2^-24, 0.5);
      // 2^-24 is the smallest subnormal f16 and is kept without .ftz.
      {pack2(0x0800, 0x3c00), pack2(0x07ff, 0x3800),
       pack2(0x0001, 0x3800)},
      // 3: (2^-7, 1.5) * (2^-8, 2.0) = (2^-15, 3.0);
      // 2^-15 is subnormal and is kept without .ftz.
      {pack2(0x2000, 0x3e00), pack2(0x1c00, 0x4000),
       pack2(0x0200, 0x4200)},
      // 4: case 2 with .ftz: the subnormal result flushes to +0.
      {pack2(0x0800, 0x3c00), pack2(0x07ff, 0x3800),
       pack2(0x0000, 0x3800)},
      // 5: case 3 with .ftz: the subnormal result flushes to +0.
      {pack2(0x2000, 0x3e00), pack2(0x1c00, 0x4000),
       pack2(0x0000, 0x4200)},
      // 6: (0.5, 2.0) - (1.0, 0.5) = (-0.5, 1.5), saturated to (0, 1).
      {pack2(0x3800, 0x4000), pack2(0x3c00, 0x3800),
       pack2(0x0000, 0x3c00)},
      // 7: (-1.0, 2.0) * (1.0, 1.0) = (-1.0, 2.0), saturated to (0, 1).
      {pack2(0xbc00, 0x4000), pack2(0x3c00, 0x3c00),
       pack2(0x0000, 0x3c00)},
      // 8: (2^-24, -2^-24) - (0, 0) keeps both subnormal inputs.
      {pack2(0x0001, 0x8001), pack2(0x0000, 0x0000),
       pack2(0x0001, 0x8001)},
      // 9: case 8 with .ftz: subnormal inputs flush to sign-preserving
      // zero, so the result is (+0, -0).
      {pack2(0x0001, 0x8001), pack2(0x0000, 0x0000),
       pack2(0x0000, 0x8000)},
      // 10: (1 + 2^-10, 1.0) * (3.0, 1.0): the low product
      // 3 + 3*2^-10 lies exactly between the f16 values 0x4201 and
      // 0x4202 and rounds to even (0x4202) under .rn.
      {pack2(0x3c01, 0x3c00), pack2(0x4200, 0x3c00),
       pack2(0x4202, 0x3c00)},
      // 11: (+inf, 0.5) - (+inf, 0.25) = (NaN, 0.25); .sat flushes
      // the NaN lane to +0.
      {pack2(0x7c00, 0x3800), pack2(0x7c00, 0x3400),
       pack2(0x0000, 0x3400)},
      // 12: (NaN, 60000) * (1.0, 2.0) = (NaN, +inf); .sat flushes
      // NaN to +0 and clamps +inf to 1.
      {pack2(0x7e00, 0x7b53), pack2(0x3c00, 0x4000),
       pack2(0x0000, 0x3c00)},
      // 13: (-0, -0) - (+0, -0) = (-0, +0); .sat clamps -0 to +0.
      {pack2(0x8000, 0x8000), pack2(0x0000, 0x8000),
       pack2(0x0000, 0x0000)},
      // 14: (-1.0, -0) * (+0, 1.0) = (-0, -0); .sat clamps to +0.
      {pack2(0xbc00, 0x8000), pack2(0x0000, 0x3c00),
       pack2(0x0000, 0x0000)},
      // 15: (-2^-24, 2^-24) * (1.0, 1.0) with .ftz.sat: inputs flush
      // to (-0, +0), and .sat clamps the -0 lane to +0.
      {pack2(0x8001, 0x0001), pack2(0x3c00, 0x3c00),
       pack2(0x0000, 0x0000)},
      // 16: (2^-24, -2^-24) - (0, 0) with .ftz.sat: inputs flush to
      // (+0, -0), and .sat clamps the -0 lane to +0.
      {pack2(0x0001, 0x8001), pack2(0x0000, 0x0000),
       pack2(0x0000, 0x0000)},
      // 17: (+/-2^-14) * (1 - 2^-11) = +/-(2^-14 - 2^-25). Hardware
      // .ftz tininess uses unbounded-exponent rounding (threshold
      // 2^-14 - 2^-26), so both lanes flush to sign-preserving zero
      // even though bounded-exponent rounding would give +/-2^-14.
      {pack2(0x0400, 0x8400), pack2(0x3bff, 0x3bff),
       pack2(0x0000, 0x8000)},
      // 18: the exact tie +/-(2^-14 - 2^-26) rounds up to the
      // smallest normal +/-2^-14 and is not flushed.
      {pack2(0x0410, 0x8410), pack2(0x3be0, 0x3be0),
       pack2(0x0400, 0x8400)},
      // 19: (2.0, -2^-24) * (max subnormal, 1.0) with .ftz: subnormal
      // inputs flush first, giving (+0, -0). Without input flushing
      // the low lane would be the normal 0x07fe.
      {pack2(0x4000, 0x8001), pack2(0x03ff, 0x3c00),
       pack2(0x0000, 0x8000)},
      // 20: ((2^-13 - 2^-24), 1.0) - (2^-13, 0.5) = (-2^-24, 0.5);
      // .ftz flushes the negative subnormal result to -0.
      {pack2(0x07ff, 0x3c00), pack2(0x0800, 0x3800),
       pack2(0x8000, 0x3800)},
      // 21: (-2^-7, 1.5) * (2^-8, 2.0) = (-2^-15, 3.0); .ftz flushes
      // the negative subnormal result to -0.
      {pack2(0xa000, 0x3e00), pack2(0x1c00, 0x4000),
       pack2(0x8000, 0x4200)},
      // 22: (65504, -65504) * (2.0, 2.0) overflows to (+inf, -inf).
      {pack2(0x7bff, 0xfbff), pack2(0x4000, 0x4000),
       pack2(0x7c00, 0xfc00)},
      // 23: (-65504, 65504) - (65504, -65504) overflows to
      // (-inf, +inf).
      {pack2(0xfbff, 0x7bff), pack2(0x7bff, 0xfbff),
       pack2(0xfc00, 0x7c00)},
      // 24: add.sat: (-0, +inf) + (-0, -inf) = (-0, NaN), both
      // flushed/clamped to +0.
      {pack2(0x8000, 0x7c00), pack2(0x8000, 0xfc00),
       pack2(0x0000, 0x0000)},
      // 25: add.ftz: (2^-24, 2^-13) + (0, -(2^-13 - 2^-24)): the
      // subnormal input flushes to +0 and the subnormal result
      // 2^-24 flushes to +0.
      {pack2(0x0001, 0x0800), pack2(0x0000, 0x87ff),
       pack2(0x0000, 0x0000)},
      // 26: add.ftz.sat: (-2^-24, -1.0) + (0, 0): the input flushes
      // to -0 and .sat clamps both lanes to +0.
      {pack2(0x8001, 0xbc00), pack2(0x0000, 0x0000),
       pack2(0x0000, 0x0000)},
      // 27: plain mul.f16x2 (no .rn): same lanes as case 1.
      {pack2(0x3e00, 0xc000), pack2(0x4000, 0x3400),
       pack2(0x4200, 0xb800)},
      // 28: sub.rn.f16x2: same lanes as case 0.
      {pack2(0x3e00, 0xc000), pack2(0x3800, 0x3400),
       pack2(0x3c00, 0xc080)},
  };
  constexpr unsigned kCases = sizeof(cases) / sizeof(cases[0]);
  F16x2Case *device_cases = nullptr;
  uint32_t *device_output = nullptr;
  uint32_t output[kCases] = {};
  ASSERT_EQ(cudaSuccess, cudaMalloc(&device_cases, sizeof(cases)));
  ASSERT_EQ(cudaSuccess, cudaMalloc(&device_output, sizeof(output)));
  ASSERT_EQ(cudaSuccess, cudaMemcpy(device_cases, cases, sizeof(cases),
                                    cudaMemcpyHostToDevice));
  f16x2_kernel<<<1, kCases>>>(device_cases, device_output, kCases);
  ASSERT_EQ(cudaSuccess, cudaGetLastError());
  ASSERT_EQ(cudaSuccess, cudaMemcpy(output, device_output, sizeof(output),
                                    cudaMemcpyDeviceToHost));
  ASSERT_EQ(cudaSuccess, cudaFree(device_output));
  ASSERT_EQ(cudaSuccess, cudaFree(device_cases));
  for (unsigned i = 0; i < kCases; ++i)
    EXPECT_EQ(cases[i].expected, output[i]) << "case " << i;
}


__global__ void f16x2_nan_kernel(uint32_t *output) {
  uint32_t result = 0;
  // .ftz flushes the subnormal input to +0, and +0 * +inf is NaN.
  asm volatile("mul.ftz.f16x2 %0, %1, %2;"
               : "=r"(result)
               : "r"(pack2(0x0001, 0x3c00)), "r"(pack2(0x7c00, 0x3c00)));
  output[0] = result;
  // +inf - +inf is NaN in the low lane; 1.0 - 0.5 = 0.5 high.
  asm volatile("sub.f16x2 %0, %1, %2;"
               : "=r"(result)
               : "r"(pack2(0x7c00, 0x3c00)), "r"(pack2(0x7c00, 0x3800)));
  output[1] = result;
  // NaN * 1.0 is NaN in the low lane; 2.0 * 2.0 = 4.0 high.
  asm volatile("mul.f16x2 %0, %1, %2;"
               : "=r"(result)
               : "r"(pack2(0x7e00, 0x4000)), "r"(pack2(0x3c00, 0x4000)));
  output[2] = result;
}

TEST(PtxF16x2, NanPropagation) {
  // PTX leaves the NaN bit pattern unspecified, so check the NaN
  // classification of the low lane and the exact high lane.
  uint32_t *device_output = nullptr;
  uint32_t output[3] = {};
  const uint16_t expected_high[3] = {0x3c00, 0x3800, 0x4400};
  ASSERT_EQ(cudaSuccess, cudaMalloc(&device_output, sizeof(output)));
  f16x2_nan_kernel<<<1, 1>>>(device_output);
  ASSERT_EQ(cudaSuccess, cudaGetLastError());
  ASSERT_EQ(cudaSuccess, cudaMemcpy(output, device_output, sizeof(output),
                                    cudaMemcpyDeviceToHost));
  ASSERT_EQ(cudaSuccess, cudaFree(device_output));
  for (unsigned i = 0; i < 3; ++i) {
    const uint16_t low = static_cast<uint16_t>(output[i]);
    EXPECT_EQ(0x7c00u, low & 0x7c00u) << "case " << i;
    EXPECT_NE(0u, low & 0x03ffu) << "case " << i;
    EXPECT_EQ(expected_high[i], static_cast<uint16_t>(output[i] >> 16))
        << "case " << i;
  }
}

}  // namespace
