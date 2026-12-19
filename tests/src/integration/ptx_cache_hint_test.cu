#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <vector>

namespace {
__global__ void cache_hint_kernel(unsigned *data, unsigned *output) {
  unsigned *ptr = data + threadIdx.x;
  unsigned value = 0;
  unsigned *out = output + threadIdx.x * 8;

  asm volatile("ld.global.L1::evict_last.b32 %0,[%1];"
               : "=r"(value)
               : "l"(ptr));
  out[0] = value;
  asm volatile("ld.global.nc.L1::no_allocate.b32 %0,[%1];"
               : "=r"(value)
               : "l"(ptr));
  out[1] = value;
  asm volatile("ld.global.L2::256B.b32 %0,[%1];" : "=r"(value) : "l"(ptr));
  out[2] = value;
  asm volatile("ld.global.L2::cache_hint.b32 %0,[%1],%2;"
               : "=r"(value)
               : "l"(ptr), "l"(0ULL));
  out[3] = value;

  asm volatile("st.global.L1::evict_first.b32 [%0],%1;"
               :
               : "l"(ptr), "r"(value + 1));
  asm volatile("prefetch.global.L2::evict_last [%0];" : : "l"(ptr));
  asm volatile("prefetch.global.L1 [%0];" : : "l"(ptr));
  asm volatile("prefetchu.L1 [%0];" : : "l"(ptr));
  asm volatile("prefetch.tensormap [%0];" : : "l"(ptr));
  asm volatile("discard.global.L2 [%0], 128;" : : "l"(ptr));
  asm volatile("fence.proxy.alias;");
  asm volatile("fence.proxy.async.shared::cta;");

  unsigned old = 0;
  asm volatile("atom.global.add.L2::cache_hint.u32 %0,[%1],%2,%3;"
               : "=r"(old)
               : "l"(ptr), "r"(10u), "l"(0ULL));
  out[4] = old;
  asm volatile("ld.global.L1::evict_unchanged.b32 %0,[%1];"
               : "=r"(value)
               : "l"(ptr));
  out[5] = value;
}
}  // namespace

TEST(PtxCacheHints, EvictDiscardPrefetchForms) {
  std::vector<unsigned> host(32);
  for (unsigned i = 0; i < 32; ++i) host[i] = 100 + i;
  unsigned *data = nullptr, *output = nullptr;
  std::vector<unsigned> values(32 * 8, 0);
  ASSERT_EQ(cudaMalloc(&data, host.size() * sizeof(unsigned)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&output, values.size() * sizeof(unsigned)),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(data, host.data(), host.size() * sizeof(unsigned),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  cache_hint_kernel<<<1, 32>>>(data, output);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(values.data(), output, values.size() * sizeof(unsigned),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (unsigned lane = 0; lane < 32; ++lane) {
    const unsigned *out = &values[lane * 8];
    EXPECT_EQ(out[0], 100 + lane);
    EXPECT_EQ(out[1], 100 + lane);
    EXPECT_EQ(out[2], 100 + lane);
    EXPECT_EQ(out[3], 100 + lane);
    EXPECT_EQ(out[4], 101 + lane);   // old value after st evict_first
    EXPECT_EQ(out[5], 111 + lane);   // after atom +10
  }
  EXPECT_EQ(cudaFree(data), cudaSuccess);
  EXPECT_EQ(cudaFree(output), cudaSuccess);
}
