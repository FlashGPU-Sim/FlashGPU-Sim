#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <vector>

namespace {
template<unsigned Rounds>
__global__ void cluster_slot_reuse(unsigned *out) {
  unsigned value = threadIdx.x + blockIdx.x * 128;
  for (unsigned round = 0; round < Rounds; ++round) {
    __syncthreads();
    asm volatile("barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::: "memory");
    // Vary arrival/exit order without introducing a cross-CTA spin dependency.
    if (threadIdx.x < 32) {
      #pragma unroll 1
      for (unsigned i = 0; i < 16; ++i)
        asm volatile("add.u32 %0,%0,1;" : "+r"(value));
    }
    __syncthreads();
  }
  out[blockIdx.x * 128 + threadIdx.x] = value;
}
template<unsigned Rounds>
void launch_reuse(unsigned *d) {
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {2, 1, 1};
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(2); cfg.blockDim = dim3(128);
  cfg.attrs = &attr; cfg.numAttrs = 1;
  ASSERT_EQ(cudaLaunchKernelEx(&cfg, cluster_slot_reuse<Rounds>, d), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<unsigned> values(256);
  ASSERT_EQ(cudaMemcpy(values.data(), d, values.size() * 4, cudaMemcpyDeviceToHost), cudaSuccess);
  for (unsigned i = 0; i < values.size(); ++i)
    EXPECT_EQ(values[i], i + (i % 128 < 32 ? Rounds * 16 : 0)) << i;
}
TEST(ClusterLifecycle, RepeatedKernelsReuseWarpSlots) {
  unsigned *d;
  ASSERT_EQ(cudaMalloc(&d, 256 * 4), cudaSuccess);
  // More launches than available cluster slots in the eight-SM qualification.
  for (unsigned i = 0; i < 4; ++i) {
    launch_reuse<1>(d);
    launch_reuse<3>(d);
    launch_reuse<2>(d);
  }
  EXPECT_EQ(cudaFree(d), cudaSuccess);
}
} // namespace
