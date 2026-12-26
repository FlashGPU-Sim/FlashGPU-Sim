#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>

// redux.sync differential (PTX ISA redux.sync), one warp:
//   integer add/min/max/and/or/xor and an even-lane membermask subset;
//   f32 min/max ignoring a NaN lane, .NaN propagation to canonical NaN,
//   .abs reduction, all-NaN canonical NaN, and signed-zero ordering
//   (+0 above -0) on a two-lane mask.
// redux.sync f32 is SM100-class only; it is not supported on SM120.
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ >= 1000 && \
    __CUDA_ARCH_LIST__ < 1100
#define TEST_REDUX_SYNC 1
#endif

namespace {
#if defined(TEST_REDUX_SYNC)
__global__ void redux_kernel(uint32_t *out) {
  const unsigned lane = threadIdx.x;
  uint32_t r;
  asm volatile("redux.sync.add.s32 %0, %1, %2;" : "=r"(r)
               : "r"((int)lane), "r"(0xffffffffu));
  out[0] = r;  // 496
  asm volatile("redux.sync.min.u32 %0, %1, %2;" : "=r"(r)
               : "r"(lane), "r"(0xffffffffu));
  out[1] = r;  // 0
  asm volatile("redux.sync.max.s32 %0, %1, %2;" : "=r"(r)
               : "r"((int)lane - 16), "r"(0xffffffffu));
  out[2] = r;  // 15
  asm volatile("redux.sync.and.b32 %0, %1, %2;" : "=r"(r)
               : "r"(lane | 0x100u), "r"(0xffffffffu));
  out[3] = r;  // 0x100
  asm volatile("redux.sync.or.b32 %0, %1, %2;" : "=r"(r)
               : "r"(lane | 0x100u), "r"(0xffffffffu));
  out[4] = r;  // 0x11f
  asm volatile("redux.sync.xor.b32 %0, %1, %2;" : "=r"(r)
               : "r"(lane), "r"(0xffffffffu));
  out[5] = r;  // 0
  asm volatile("redux.sync.add.s32 %0, %1, %2;" : "=r"(r)
               : "r"((int)lane), "r"(0x55555555u));
  out[6] = r;  // even lanes: 240 (odd lanes also receive it)

  float f = (float)((int)lane - 16);
  if (lane == 31) f = __int_as_float(0x7fc00000);  // NaN lane
  float fr;
  asm volatile("redux.sync.min.f32 %0, %1, %2;" : "=f"(fr)
               : "f"(f), "r"(0xffffffffu));
  out[7] = __float_as_uint(fr);  // -16
  asm volatile("redux.sync.max.f32 %0, %1, %2;" : "=f"(fr)
               : "f"(f), "r"(0xffffffffu));
  out[8] = __float_as_uint(fr);  // 14 (NaN ignored)
  asm volatile("redux.sync.max.NaN.f32 %0, %1, %2;" : "=f"(fr)
               : "f"(f), "r"(0xffffffffu));
  out[9] = __float_as_uint(fr);  // canonical NaN
  asm volatile("redux.sync.min.abs.f32 %0, %1, %2;" : "=f"(fr)
               : "f"(f), "r"(0xffffffffu));
  out[10] = __float_as_uint(fr);  // 0
  asm volatile("redux.sync.max.abs.NaN.f32 %0, %1, %2;" : "=f"(fr)
               : "f"(f), "r"(0xffffffffu));
  out[11] = __float_as_uint(fr);  // canonical NaN
  float nan = __int_as_float(0x7fc00000);
  asm volatile("redux.sync.min.f32 %0, %1, %2;" : "=f"(fr)
               : "f"(nan), "r"(0xffffffffu));
  out[12] = __float_as_uint(fr);  // all NaN -> canonical NaN
  float zero = lane == 0 ? -0.0f : 0.0f;
  asm volatile("redux.sync.max.f32 %0, %1, %2;" : "=f"(fr)
               : "f"(zero), "r"(0x3u));
  out[13] = __float_as_uint(fr);  // +0
  asm volatile("redux.sync.min.f32 %0, %1, %2;" : "=f"(fr)
               : "f"(zero), "r"(0x3u));
  out[14] = __float_as_uint(fr);  // -0
}
#endif  // TEST_REDUX_SYNC
}  // namespace

TEST(PtxReduxSyncTest, IntegerAndFloatReductions) {
#if defined(TEST_REDUX_SYNC)
  uint32_t *d = nullptr;
  ASSERT_EQ(cudaMalloc(&d, 15 * sizeof(uint32_t)), cudaSuccess);
  redux_kernel<<<1, 32>>>(d);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint32_t h[15] = {};
  ASSERT_EQ(cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost), cudaSuccess);
  cudaFree(d);
  const uint32_t expected[15] = {
      496u, 0u, 15u, 0x100u, 0x11fu, 0u, 240u,
      0xc1800000u,  // -16.0f
      0x41600000u,  // 14.0f
      0x7fc00000u,  // canonical NaN
      0u,           // +0
      0x7fc00000u, 0x7fc00000u, 0u, 0x80000000u};
  for (int i = 0; i < 15; ++i) EXPECT_EQ(h[i], expected[i]) << "case " << i;
#else
  GTEST_SKIP() << "redux.sync f32 requires SM100-class targets.";
#endif
}
