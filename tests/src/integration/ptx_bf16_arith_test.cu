// Scalar PTX bf16 arithmetic tests: add/sub/mul/fma/neg/abs/min/max.bf16
// and brkpt.  The bf16 cases used to hit assert(0) in the functional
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

}  // namespace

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
