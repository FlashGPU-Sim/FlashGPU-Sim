#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <vector>

namespace {
template<unsigned Columns, unsigned Rounds>
__global__ void allocate_reuse(unsigned *out) {
  __shared__ unsigned base;
  const unsigned t = threadIdx.x;
  for (unsigned round = 0; round < Rounds; ++round) {
    if (t < 32)
      asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],%1;" ::
        "r"((unsigned)__cvta_generic_to_shared(&base)), "n"(Columns) : "memory");
    __syncthreads();
    const unsigned value = 1 + (blockIdx.x * Rounds + round) * 128 + t;
    asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" :: "r"(base), "r"(value) : "memory");
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    unsigned delay = value;
    #pragma unroll 1
    for (unsigned i = 0; i < 32; ++i)
      asm volatile("add.u32 %0,%0,1;" : "+r"(delay));
    unsigned got;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0},[%1];" : "=r"(got) : "r"(base));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    out[(blockIdx.x * Rounds + round) * 128 + t] = base < 512 ? got : 0;
    __syncthreads();
    if (t < 32)
      asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,%1;" :: "r"(base), "n"(Columns) : "memory");
    __syncthreads();
  }
  if (t < 32)
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}
template<unsigned Columns, unsigned Rounds>
void check_reuse(unsigned ctas) {
  std::vector<unsigned> result(ctas * Rounds * 128);
  unsigned *d;
  ASSERT_EQ(cudaMalloc(&d, result.size() * 4), cudaSuccess);
  allocate_reuse<Columns, Rounds><<<ctas,128>>>(d);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(result.data(), d, result.size() * 4, cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(cudaFree(d), cudaSuccess);
  for (unsigned i = 0; i < result.size(); ++i) EXPECT_EQ(result[i], i + 1) << i;
}
TEST(Tcgen05Allocation, ReuseBeyondPhysicalAddressSpace) { check_reuse<64, 12>(2); }
TEST(Tcgen05Allocation, CapacityAcrossResidentCtas) { check_reuse<256, 2>(32); }
} // namespace
