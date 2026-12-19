#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>

// Packed-half epilogue differential: scale/bias/clamp/exp2 over packed
// f16x2 lanes, checked against values worked out from PTX
// half-precision semantics (low lane first).
//   a = (2, 4) 0x44004000, b = (3, 5) 0x45004200, c = (7, 11) 0x49804700
//   fma.rn.f16x2 -> (13, 31); fma.rn.sat.f16x2 -> (1, 1);
//   fma.rn.relu.f16x2 with b = (-1, -1), c = 0 -> (0, 0);
//   min.f16x2 a b -> a; max.f16x2 a b -> b;
//   min(NaN, 1) -> 1 per lane; max(-0, +0) -> +0; min(-0, +0) -> -0;
//   ex2.approx.f16x2 (1, 2) -> (2, 4); (-1, 0) -> (0.5, 1);
//   plain fma preserves subnormal halves, fma.ftz flushes them.
namespace {
__global__ void epilogue_kernel(uint32_t *out) {
  const uint32_t a = 0x44004000u, b = 0x45004200u, c = 0x49804700u;
  uint32_t r;
  asm volatile("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  out[0] = r;
  asm volatile("fma.rn.sat.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  out[1] = r;
  asm volatile("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r)
               : "r"(a), "r"(0xbc00bc00u), "r"(0u));
  out[2] = r;
  asm volatile("min.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  out[3] = r;
  asm volatile("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  out[4] = r;
  asm volatile("min.f16x2 %0, %1, %2;" : "=r"(r)
               : "r"(0x7e007e00u), "r"(0x3c003c00u));
  out[5] = r;
  asm volatile("max.f16x2 %0, %1, %2;" : "=r"(r)
               : "r"(0x80008000u), "r"(0x00000000u));
  out[6] = r;
  asm volatile("min.f16x2 %0, %1, %2;" : "=r"(r)
               : "r"(0x80008000u), "r"(0x00000000u));
  out[7] = r;
  asm volatile("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(0x40003c00u));
  out[8] = r;
  asm volatile("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(0x0000bc00u));
  out[9] = r;
  asm volatile("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r)
               : "r"(0x00020001u), "r"(0x3c003c00u), "r"(0u));
  out[10] = r;
  asm volatile("fma.rn.ftz.f16x2 %0, %1, %2, %3;" : "=r"(r)
               : "r"(0x00020001u), "r"(0x3c003c00u), "r"(0u));
  out[11] = r;
}
}  // namespace

TEST(PtxF16x2EpilogueTest, PackedHalfEpilogue) {
  uint32_t *d = nullptr;
  ASSERT_EQ(cudaMalloc(&d, 12 * sizeof(uint32_t)), cudaSuccess);
  epilogue_kernel<<<1, 1>>>(d);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint32_t h[12] = {};
  ASSERT_EQ(cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost), cudaSuccess);
  cudaFree(d);
  const uint32_t expected[12] = {0x4fc04a80u, 0x3c003c00u, 0u, 0x44004000u,
                                 0x45004200u, 0x3c003c00u, 0u, 0x80008000u,
                                 0x44004000u, 0x3c003800u, 0x00020001u, 0u};
  for (int i = 0; i < 12; ++i) EXPECT_EQ(h[i], expected[i]) << "case " << i;
}
