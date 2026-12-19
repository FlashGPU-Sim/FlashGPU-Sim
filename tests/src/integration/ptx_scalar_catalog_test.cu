#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace {

__shared__ unsigned char static_smem[1024];

__global__ void scalar_catalog_kernel(const unsigned *input, unsigned *output) {
  const unsigned a = input[0];
  const unsigned b = input[1];
  unsigned d = 0, e = 0, f = 0;
  unsigned *out = output + threadIdx.x * 40;

  // Carry chain: add.cc/addc, sub.cc/subc, madc.hi, addc.cc chain, 64-bit.
  asm volatile("add.cc.u32 %0,%2,%3; addc.u32 %1,%4,%5;"
               : "=&r"(d), "=&r"(e)
               : "r"(0xffffffffu), "r"(1u), "r"(5u), "r"(7u));
  out[0] = d;  // 0
  out[1] = e;  // 13
  asm volatile("sub.cc.u32 %0,%2,%3; subc.u32 %1,%4,%5;"
               : "=&r"(d), "=&r"(e)
               : "r"(0u), "r"(1u), "r"(10u), "r"(3u));
  out[2] = d;  // 0xffffffff
  out[3] = e;  // 6
  asm volatile(
      "add.cc.u32 %0,%2,%3; madc.hi.u32 %1,%4,%5,%6;"
      : "=&r"(d), "=&r"(e)
      : "r"(0xffffffffu), "r"(1u), "r"(0xffffffffu), "r"(0xffffffffu), "r"(1u));
  out[4] = e;  // 0xfffffffe + 1 + carry(1) wraps to 0
  asm volatile(
      "add.cc.u32 %0,%3,%4; addc.cc.u32 %1,%5,%6; addc.u32 %2,%7,%8;"
      : "=&r"(d), "=&r"(e), "=r"(f)
      : "r"(0xffffffffu), "r"(1u), "r"(0xffffffffu), "r"(0u), "r"(0u), "r"(0u));
  out[5] = d;
  out[6] = e;
  out[7] = f;  // 1
  long long d64 = 0, e64 = 0;
  asm volatile("add.cc.s64 %0,%2,%3; addc.s64 %1,%4,%5;"
               : "=&l"(d64), "=&l"(e64)
               : "l"(-1LL), "l"(1LL), "l"(40LL), "l"(2LL));
  out[8] = (unsigned)d64;  // 0
  out[9] = (unsigned)e64;  // 43

  // vote.uni: uniform true, mixed false.
  asm volatile(
      "{ .reg .pred q, r; setp.eq.u32 q, %1, %1;"
      "  vote.sync.uni.pred r, q, 0xffffffff; selp.u32 %0, 1, 0, r; }"
      : "=r"(d)
      : "r"(a));
  out[10] = d;  // 1
  asm volatile(
      "{ .reg .pred q, r; setp.lt.u32 q, %1, 16;"
      "  vote.sync.uni.pred r, q, 0xffffffff; selp.u32 %0, 1, 0, r; }"
      : "=r"(d)
      : "r"(threadIdx.x));
  out[11] = d;  // 0

  asm volatile("pmevent 0;");

  // Scalar video instructions.
  asm volatile("vadd.u32.u32.u32.sat %0,%1,%2;"
               : "=r"(d)
               : "r"(0xfffffff0u), "r"(0x20u));
  out[12] = d;  // 0xffffffff
  asm volatile("vadd.u32.u32.u32 %0,%1,%2;"
               : "=r"(d)
               : "r"(0xfffffff0u), "r"(0x20u));
  out[13] = d;  // 0x10
  asm volatile("vsub.s32.s32.s32.sat %0,%1,%2;"
               : "=r"(d)
               : "r"(0x80000000u), "r"(1u));
  out[14] = d;  // 0x80000000
  asm volatile("vabsdiff.u32.u32.u32.add %0,%1,%2,%3;"
               : "=r"(d)
               : "r"(3u), "r"(10u), "r"(5u));
  out[15] = d;  // 12
  asm volatile("vmin.s32.s32.s32.max %0,%1,%2,%3;"
               : "=r"(d)
               : "r"((unsigned)-5), "r"(3u), "r"(10u));
  out[16] = d;  // 10
  asm volatile("vmax.u32.u32.u32.min %0,%1,%2,%3;"
               : "=r"(d)
               : "r"(5u), "r"(3u), "r"(2u));
  out[17] = d;  // 2
  asm volatile("vmad.s32.s32.s32 %0,%1,%2,%3;"
               : "=r"(d)
               : "r"((unsigned)-3), "r"(7u), "r"(100u));
  out[18] = d;  // 79
  asm volatile("vset.eq.u32.u32 %0,%1,%2;" : "=r"(d) : "r"(a), "r"(a));
  out[19] = d;  // 1
  asm volatile("vset.lt.u32.s32 %0,%1,%2;"
               : "=r"(d)
               : "r"((unsigned)-1), "r"(1u));
  out[20] = d;  // 1
  asm volatile("vshl.clamp.u32.u32.u32 %0,%1,%2;"
               : "=r"(d)
               : "r"(1u), "r"(40u));
  out[21] = d;  // 0
  asm volatile("vshr.clamp.u32.s32.u32 %0,%1,%2;"
               : "=r"(d)
               : "r"((unsigned)-16), "r"(2u));
  out[22] = d;  // -4

  // setp with predicate boolOp.
  asm volatile(
      "{ .reg .pred q, r; setp.eq.u32 q, %1, 0;"
      "  setp.ne.and.u32 r, %1, 0, q; selp.u32 %0, 1, 0, r; }"
      : "=r"(d)
      : "r"(0u));
  out[23] = d;  // 0
  asm volatile(
      "{ .reg .pred q, r; setp.eq.u32 q, %1, 0;"
      "  setp.eq.or.u32 r, %1, 1, q; selp.u32 %0, 1, 0, r; }"
      : "=r"(d)
      : "r"(0u));
  out[24] = d;  // 1
  asm volatile(
      "{ .reg .pred q, r; setp.eq.u32 q, %1, 0;"
      "  setp.eq.xor.u32 r, %1, 0, q; selp.u32 %0, 1, 0, r; }"
      : "=r"(d)
      : "r"(0u));
  out[25] = d;  // 0

  // Special registers.
  asm volatile("mov.u32 %0, %%lanemask_eq;" : "=r"(d));
  out[26] = d;
  asm volatile("mov.u32 %0, %%lanemask_lt;" : "=r"(d));
  out[27] = d;
  asm volatile("mov.u32 %0, %%lanemask_le;" : "=r"(d));
  out[28] = d;
  asm volatile("mov.u32 %0, %%lanemask_gt;" : "=r"(d));
  out[29] = d;
  asm volatile("mov.u32 %0, %%lanemask_ge;" : "=r"(d));
  out[30] = d;
  asm volatile("mov.u32 %0, %%nwarpid;" : "=r"(d));
  out[31] = d;  // 1
  asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(d));
  out[32] = d;  // 2048
  asm volatile("mov.u32 %0, %%total_smem_size;" : "=r"(d));
  out[33] = d;  // >= 3072
  asm volatile("mov.u32 %0, %%aggr_smem_size;" : "=r"(d));
  out[34] = d;  // == total (non-cluster)
  static_smem[threadIdx.x] = (unsigned char)b;
  out[35] = static_smem[threadIdx.x];
}

}  // namespace

TEST(PtxScalarCatalog, CarryVideoVoteSpecialRegs) {
  const unsigned inputs[] = {7u, 9u};
  unsigned *source = nullptr, *destination = nullptr;
  std::vector<unsigned> values(32 * 40, 0xdeadbeefu);
  ASSERT_EQ(cudaMalloc(&source, sizeof(inputs)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&destination, values.size() * sizeof(unsigned)),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(source, inputs, sizeof(inputs), cudaMemcpyHostToDevice),
            cudaSuccess);
  scalar_catalog_kernel<<<1, 32, 2048>>>(source, destination);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(values.data(), destination,
                       values.size() * sizeof(unsigned),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  const unsigned expected[] = {
      0u,          13u,         0xffffffffu, 6u,          0u,
      0u,          0u,          1u,          0u,          43u,
      1u,          0u,          0xffffffffu, 0x10u,       0x80000000u,
      12u,         10u,         2u,          79u,         1u,
      1u,          0u,          (unsigned)-4, 0u,         1u,
      0u,
  };
  for (unsigned lane = 0; lane < 32; ++lane) {
    const unsigned *out = &values[lane * 40];
    for (unsigned i = 0; i < 26; ++i)
      EXPECT_EQ(out[i], expected[i]) << "lane " << lane << " case " << i;
    EXPECT_EQ(out[26], 1u << lane) << "lane " << lane;
    EXPECT_EQ(out[27], lane == 0 ? 0u : ((1u << lane) - 1u));
    EXPECT_EQ(out[28], lane == 31 ? 0xffffffffu : ((1u << (lane + 1)) - 1u));
    EXPECT_EQ(out[29], lane == 31 ? 0u : (0xfffffffeu << lane));
    EXPECT_EQ(out[30], 0xffffffffu << lane);
    EXPECT_EQ(out[31], 1u);
    EXPECT_EQ(out[32], 2048u);
    EXPECT_GE(out[33], 3072u);
    EXPECT_EQ(out[34], out[33]);
    EXPECT_EQ(out[35], 9u);
  }
  EXPECT_EQ(cudaFree(source), cudaSuccess);
  EXPECT_EQ(cudaFree(destination), cudaSuccess);
}
