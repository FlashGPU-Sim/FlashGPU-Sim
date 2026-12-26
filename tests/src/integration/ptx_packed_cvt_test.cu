#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>

// Packed narrow-float cvt differential (PTX ISA cvt .e4m3x2/.e5m2x2/
// .e2m1x2): first source packs into the upper lane, second into the
// lower lane. Hand-derived codes:
//   e4m3: 1.0=0x38 2.0=0x40 448(MAX)=0x7e NaN=0x7f -1.0=0xb8
//         1.0625 ties-to-even -> 1.0 (0x38); 1.1875 ties -> 1.25 (0x3a)
//   e5m2: 1.0=0x3c 2.0=0x40 MAX=0x7b NaN=0x7f -2.0=0xc0
//   e2m1: 1.0=0x2 6.0(MAX)=0x7 -6.0=0xf 0.25 ties-to-even -> 0.0
//         0.75 ties-to-even -> 1.0 (0x2); NaN -> +MAX (0x7)
//   relu: negative lane -> +0, NaN lane -> canonical NaN.
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ >= 1000
#define TEST_PACKED_CVT 1
#endif

namespace {
#if defined(TEST_PACKED_CVT)
__global__ void cvt_kernel(uint32_t *out) {
  uint32_t r; uint16_t h;
  float nan = __int_as_float(0x7fc00000);
  float inf = __int_as_float(0x7f800000);
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h)
               : "f"(1.0f), "f"(2.0f));
  r = h; out[0] = r;  // 0x3840 (a upper, b lower)
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h)
               : "f"(1000.0f), "f"(nan));
  r = h; out[1] = r;  // 0x7e7f (satfinite clamp, NaN preserved)
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h)
               : "f"(1.0625f), "f"(1.1875f));
  r = h; out[2] = r;  // 0x383a
  asm volatile("cvt.rn.satfinite.relu.e4m3x2.f32 %0, %1, %2;" : "=h"(h)
               : "f"(-1.0f), "f"(nan));
  r = h; out[3] = r;  // 0x007f
  asm volatile("cvt.rn.satfinite.e5m2x2.f32 %0, %1, %2;" : "=h"(h)
               : "f"(1.0f), "f"(-2.0f));
  r = h; out[4] = r;  // 0x3cc0
  asm volatile("cvt.rn.satfinite.e5m2x2.f32 %0, %1, %2;" : "=h"(h)
               : "f"(inf), "f"(nan));
  r = h; out[5] = r;  // 0x7b7f
  asm volatile("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u32.u8 %0, t; }" : "=r"(r)
               : "f"(1.0f), "f"(6.0f));
  out[6] = r;  // 0x27
  asm volatile("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u32.u8 %0, t; }" : "=r"(r)
               : "f"(100.0f), "f"(nan));
  out[7] = r;  // 0x77
  asm volatile("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u32.u8 %0, t; }" : "=r"(r)
               : "f"(0.25f), "f"(0.75f));
  out[8] = r;  // 0x02
  // Round trips through f16x2.
  asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"((uint16_t)0x4038u));
  out[9] = r;  // (1.0, 2.0) f16x2 = 0x40003c00
  asm volatile("{ .reg .b8 t; cvt.u8.u32 t, 0x27; cvt.rn.f16x2.e2m1x2 %0, t; }" : "=r"(r));
  out[10] = r;  // hi=1.0 lo=6.0 f16x2 = 0x3c004600
  asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(h)
               : "r"(0x40003c00u));
  r = h; out[11] = r;  // 0x4038
}
#endif  // TEST_PACKED_CVT
}  // namespace

TEST(PtxPackedCvtTest, NarrowPackedConversions) {
#if defined(TEST_PACKED_CVT)
  uint32_t *d = nullptr;
  ASSERT_EQ(cudaMalloc(&d, 12 * sizeof(uint32_t)), cudaSuccess);
  cvt_kernel<<<1, 1>>>(d);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint32_t h[12] = {};
  ASSERT_EQ(cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost), cudaSuccess);
  cudaFree(d);
  const uint32_t expected[12] = {0x3840u, 0x7e7fu, 0x383au, 0x007fu,
                                 0x3cc0u, 0x7b7fu, 0x27u,   0x77u,
                                 0x02u,   0x40003c00u, 0x3c004600u, 0x4038u};
  for (int i = 0; i < 12; ++i) EXPECT_EQ(h[i], expected[i]) << "case " << i;
#else
  GTEST_SKIP() << "Packed narrow-float cvt requires SM100+.";
#endif
}
