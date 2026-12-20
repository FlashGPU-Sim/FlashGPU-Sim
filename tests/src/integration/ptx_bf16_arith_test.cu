// PTX bf16 arithmetic tests: scalar add/sub/mul/fma/neg/abs/min/max,
// packed bf16x2 add/sub/mul/fma, and brkpt.  The bf16 cases used to hit assert(0) in the functional
// simulator and brkpt was reported as not implemented; brkpt is a
// breakpoint with no architectural effect when no debugger is attached.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>

namespace {

__global__ void bf16_kernel(uint16_t *out) {
  if (threadIdx.x != 0) return;
  uint16_t a = 0x3fc0;  // 1.5
  uint16_t b = 0x4010;  // 2.25
  uint16_t c = 0x3f00;  // 0.5
  uint16_t r = 0;
  asm volatile("add.bf16 %0, %1, %2;" : "=h"(r) : "h"(a), "h"(b));
  out[0] = r;  // 3.75 = 0x4070
  asm volatile("sub.bf16 %0, %1, %2;" : "=h"(r) : "h"(b), "h"(a));
  out[1] = r;  // 0.75 = 0x3f40
  asm volatile("mul.bf16 %0, %1, %2;" : "=h"(r) : "h"(a), "h"(b));
  out[2] = r;  // 3.375 = 0x4058
  asm volatile("fma.rn.bf16 %0, %1, %2, %3;" : "=h"(r) : "h"(a), "h"(b), "h"(c));
  out[3] = r;  // 3.875 = 0x4078
  asm volatile("neg.bf16 %0, %1;" : "=h"(r) : "h"(a));
  out[4] = r;  // -1.5 = 0xbfc0
  uint16_t neg_a = 0xbfc0;
  asm volatile("abs.bf16 %0, %1;" : "=h"(r) : "h"(neg_a));
  out[5] = r;  // 1.5
  asm volatile("min.bf16 %0, %1, %2;" : "=h"(r) : "h"(a), "h"(b));
  out[6] = r;  // 1.5
  asm volatile("max.bf16 %0, %1, %2;" : "=h"(r) : "h"(a), "h"(b));
  out[7] = r;  // 2.25
  uint16_t nan = 0x7fc0;
  asm volatile("min.bf16 %0, %1, %2;" : "=h"(r) : "h"(nan), "h"(a));
  out[8] = r;  // non-NaN wins: 1.5
  asm volatile("max.bf16 %0, %1, %2;" : "=h"(r) : "h"(a), "h"(nan));
  out[9] = r;  // 1.5
  uint16_t one = 0x3f80;       // 1.0
  uint16_t half_ulp = 0x3b80;  // 2^-8, half a bf16 ulp at 1.0
  asm volatile("add.bf16 %0, %1, %2;" : "=h"(r) : "h"(one), "h"(half_ulp));
  out[10] = r;  // round-to-nearest-even tie -> 1.0 = 0x3f80
  asm volatile("brkpt;");
  out[11] = 0x1234;  // execution continues past brkpt
}

__global__ void bf16x2_kernel(uint32_t *out) {
  if (threadIdx.x != 0) return;
  // Low lane first: a = {1.5, -2.0}, b = {2.25, 0.5}, c = {0.5, 1.0}.
  uint32_t a = (0xc000u << 16) | 0x3fc0u;
  uint32_t b = (0x3f00u << 16) | 0x4010u;
  uint32_t c = (0x3f80u << 16) | 0x3f00u;
  uint32_t r = 0;
  asm volatile("add.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  out[0] = r;  // {3.75, -1.5}
  asm volatile("add.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  out[1] = r;
  asm volatile("sub.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(b), "r"(a));
  out[2] = r;  // {0.75, 2.5}
  asm volatile("mul.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  out[3] = r;  // {3.375, -1.0}
  asm volatile("fma.rn.bf16x2 %0, %1, %2, %3;"
               : "=r"(r) : "r"(a), "r"(b), "r"(c));
  out[4] = r;  // {3.875, 0.0}
  // Rounding tie in the low lane, NaN in the high lane.
  uint32_t tie = (0x7fc0u << 16) | 0x3f80u;   // {1.0, NaN}
  uint32_t half_ulp = 0x3b80u;                // {2^-8, +0}
  asm volatile("add.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(tie), "r"(half_ulp));
  out[5] = r;  // {1.0 (tie to even), canonical NaN}
  // Infinity and signed-zero lanes.
  uint32_t inf_zero = (0x8000u << 16) | 0x7f80u;  // {+inf, -0}
  uint32_t one_negzero = (0x8000u << 16) | 0x3f80u;
  asm volatile("mul.bf16x2 %0, %1, %2;"
               : "=r"(r) : "r"(inf_zero), "r"(one_negzero));
  out[6] = r;  // {+inf, +0}
  asm volatile("sub.bf16x2 %0, %1, %2;"
               : "=r"(r) : "r"(inf_zero), "r"(inf_zero));
  out[7] = r;  // {NaN, +0}
}

}  // namespace

TEST(PtxBf16ArithTest, PackedBf16x2) {
  uint32_t *dev = nullptr;
  ASSERT_EQ(cudaMalloc(&dev, 8 * sizeof(uint32_t)), cudaSuccess);
  bf16x2_kernel<<<1, 32>>>(dev);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint32_t host[8] = {};
  ASSERT_EQ(cudaMemcpy(host, dev, sizeof(host), cudaMemcpyDeviceToHost),
            cudaSuccess);
  const uint32_t expected[8] = {
      (0xbfc0u << 16) | 0x4070u, (0xbfc0u << 16) | 0x4070u,
      (0x4020u << 16) | 0x3f40u, (0xbf80u << 16) | 0x4058u,
      (0x0000u << 16) | 0x4078u, (0x7fc0u << 16) | 0x3f80u,
      (0x0000u << 16) | 0x7f80u, (0x0000u << 16) | 0x7fc0u};
  for (int i = 0; i < 8; i++)
    EXPECT_EQ(host[i], expected[i]) << "index " << i;
  cudaFree(dev);
}

TEST(PtxBf16ArithTest, ScalarBf16AndBrkpt) {
  uint16_t *dev = nullptr;
  ASSERT_EQ(cudaMalloc(&dev, 12 * sizeof(uint16_t)), cudaSuccess);
  bf16_kernel<<<1, 32>>>(dev);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint16_t host[12] = {};
  ASSERT_EQ(cudaMemcpy(host, dev, sizeof(host), cudaMemcpyDeviceToHost),
            cudaSuccess);
  const uint16_t expected[12] = {0x4070, 0x3f40, 0x4058, 0x4078,
                                 0xbfc0, 0x3fc0, 0x3fc0, 0x4010,
                                 0x3fc0, 0x3fc0, 0x3f80, 0x1234};
  for (int i = 0; i < 12; i++)
    EXPECT_EQ(host[i], expected[i]) << "index " << i;
  cudaFree(dev);
}
