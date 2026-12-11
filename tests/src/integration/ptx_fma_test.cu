#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <vector>

#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ >= 1000
#define TEST_PACKED_FMA 1
#endif

#if defined(TEST_PACKED_FMA)
__global__ void packed_fma_single_round(unsigned long long *out) {
  const unsigned long long a=0x3f8000013f800001ull;
  const unsigned long long b=0x3f7ffffe3f7ffffeull;
  const unsigned long long c=0xbf800000bf800000ull;
  unsigned long long d;
  asm volatile("fma.rn.f32x2 %0,%1,%2,%3;" : "=l"(d) : "l"(a),"l"(b),"l"(c));
  out[threadIdx.x]=d;
}
#endif

TEST(PtxFma, PackedFmaUsesOneRoundingStep) {
#if defined(TEST_PACKED_FMA)
  unsigned long long *dst=nullptr;
  ASSERT_EQ(cudaMalloc(&dst,32*8),cudaSuccess);
  packed_fma_single_round<<<1,32>>>(dst);
  ASSERT_EQ(cudaDeviceSynchronize(),cudaSuccess);
  std::vector<unsigned long long> values(32);
  ASSERT_EQ(cudaMemcpy(values.data(),dst,32*8,cudaMemcpyDeviceToHost),cudaSuccess);
  // (1+2^-23)*(1-2^-23)-1 = -2^-46 exactly; two roundings produce zero.
  for (auto value:values) EXPECT_EQ(value,0xa8800000a8800000ull);
  ASSERT_EQ(cudaFree(dst),cudaSuccess);
#else
  GTEST_SKIP() << "Packed FP32 FMA requires SM100+.";
#endif
}

__global__ void scalar_fma_single_round(unsigned *out) {
  float d;
  asm volatile("fma.rn.f32 %0,%1,%2,%3;" : "=f"(d)
               : "f"(__uint_as_float(0x3f800001)),
                 "f"(__uint_as_float(0x3f7ffffe)), "f"(-1.0f));
  const unsigned i=threadIdx.x*5;
  out[i]=__float_as_uint(d);
  asm volatile("fma.rn.ftz.f32 %0,%1,%2,%3;" : "=f"(d)
               : "f"(__uint_as_float(0x80000001)), "f"(1.0f), "f"(-0.0f));
  out[i+1]=__float_as_uint(d);
  asm volatile("fma.rn.ftz.f32 %0,%1,%2,%3;" : "=f"(d)
               : "f"(-0x1p-126f), "f"(0.5f), "f"(-0.0f));
  out[i+2]=__float_as_uint(d);
  asm volatile("fma.rn.sat.f32 %0,%1,%2,%3;" : "=f"(d)
               : "f"(__uint_as_float(0x7fc00001)), "f"(1.0f), "f"(0.0f));
  out[i+3]=__float_as_uint(d);
  asm volatile("fma.rn.f32 %0,%1,%2,%3;" : "=f"(d)
               : "f"(0x1p-126f), "f"(0.5f), "f"(0.0f));
  out[i+4]=__float_as_uint(d);
}
TEST(PtxFma, ScalarFmaUsesOneRoundingStep) {
  unsigned *dst=nullptr;unsigned values[160];
  ASSERT_EQ(cudaMalloc(&dst,sizeof(values)),cudaSuccess);
  scalar_fma_single_round<<<1,32>>>(dst);
  ASSERT_EQ(cudaDeviceSynchronize(),cudaSuccess);
  ASSERT_EQ(cudaMemcpy(values,dst,sizeof(values),cudaMemcpyDeviceToHost),cudaSuccess);
  // (1+2^-23)*(1-2^-23)-1 = -2^-46. A separately rounded product yields 0.
  const unsigned expected[]={0xa8800000u,0x80000000u,0x80000000u,0u,0x00400000u};
  for(unsigned i=0;i<160;++i) EXPECT_EQ(values[i],expected[i%5]);
  ASSERT_EQ(cudaFree(dst),cudaSuccess);
}

#if defined(TEST_PACKED_FMA)
__global__ void packed_fma_modifiers(const unsigned long long *in,
                                     unsigned long long *out) {
  // Runtime operands keep ptxas from replacing FMA with constant-folded adds.
  const unsigned long long one = in[0];
  const unsigned long long signed_one = in[1];
  const unsigned long long half_ulp = in[2];
  const unsigned long long three_half_ulps = in[3];
  const unsigned long long signed_zero = in[4];
  const unsigned long long subnormal = in[5];
  const unsigned long long normal = in[6];
  const unsigned long long half = in[7];
  unsigned long long d;
#define PACKED_FMA(index, modifiers, a, b, c)                              \
  asm volatile("fma." modifiers ".f32x2 %0,%1,%2,%3;"                      \
               : "=l"(d) : "l"(a), "l"(b), "l"(c));                     \
  out[threadIdx.x * 10 + index] = d
  // Low/high halves round positive/negative halfway values independently.
  PACKED_FMA(0, "rn", signed_one, one, half_ulp);
  PACKED_FMA(1, "rz", signed_one, one, half_ulp);
  PACKED_FMA(2, "rm", signed_one, one, half_ulp);
  PACKED_FMA(3, "rp", signed_one, one, half_ulp);
  // Distinct operands prevent ptxas from eliminating this following RN check.
  PACKED_FMA(9, "rn", signed_one, one, three_half_ulps);
  // Flush each input position and an underflowing result, preserving zero signs.
  PACKED_FMA(4, "rn.ftz", subnormal, one, signed_zero);
  PACKED_FMA(5, "rn.ftz", signed_one, subnormal, signed_zero);
  PACKED_FMA(6, "rn.ftz", signed_zero, one, subnormal);
  PACKED_FMA(7, "rn.ftz", normal, half, signed_zero);
  PACKED_FMA(8, "rn", normal, half, signed_zero);
#undef PACKED_FMA
}
#endif

TEST(PtxFma, PackedModifiersPreserveIndependentHalves) {
#if defined(TEST_PACKED_FMA)
  unsigned long long *dst = nullptr;
  std::vector<unsigned long long> values(32 * 10);
  ASSERT_EQ(cudaMalloc(&dst, values.size() * sizeof(*dst)), cudaSuccess);
  const unsigned long long inputs[] = {
      0x3f8000003f800000ull, 0xbf8000003f800000ull,
      0xb380000033800000ull, 0xb440000034400000ull,
      0x8000000000000000ull, 0x8000000100000001ull,
      0x8080000000800000ull, 0x3f0000003f000000ull};
  unsigned long long *src = nullptr;
  ASSERT_EQ(cudaMalloc(&src, sizeof(inputs)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(src, inputs, sizeof(inputs), cudaMemcpyHostToDevice),
            cudaSuccess);
  packed_fma_modifiers<<<1, 32>>>(src, dst);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(values.data(), dst, values.size() * sizeof(*dst),
                       cudaMemcpyDeviceToHost), cudaSuccess);
  const unsigned long long expected[] = {
      0xbf8000003f800000ull, 0xbf8000003f800000ull,
      0xbf8000013f800000ull, 0xbf8000003f800001ull,
      0x8000000000000000ull, 0x0000000000000000ull,
      0x8000000000000000ull, 0x8000000000000000ull,
      0x8040000000400000ull, 0xbf8000023f800002ull};
  for (unsigned i = 0; i < values.size(); ++i)
    EXPECT_EQ(values[i], expected[i % 10]) << "lane " << i / 10
                                         << ", case " << i % 10;
  EXPECT_EQ(cudaFree(src), cudaSuccess);
  EXPECT_EQ(cudaFree(dst), cudaSuccess);
#else
  GTEST_SKIP() << "Packed FP32 FMA requires SM100+.";
#endif
}
