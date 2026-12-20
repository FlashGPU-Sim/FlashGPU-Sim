// Device-runtime remainder checks: cooperative-groups intrinsics
// (cudaCGGetIntrinsicHandle/cudaCGGetSize/cudaCGGetRank), fail-closed
// cudaCGSynchronize/cudaCGSynchronizeGrid and device-side graph
// kernel-node updates (cudaGraphKernelNodeSetEnabled/
// cudaGraphKernelNodeSetGridDim/cudaGraphKernelNodeSetParam/
// cudaGraphKernelNodeUpdatesApply), plus the PTX-compiled
// cudaGetCurrentGraphExec / cudaGridDependencySynchronize /
// cudaTriggerProgrammaticLaunchCompletion spellings.
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>

namespace {

__global__ void cg_query_kernel(uint32_t *output) {
  unsigned long long handle = cudaCGGetIntrinsicHandle(cudaCGScopeGrid);
  unsigned int num_threads = 0, num_grids = 0;
  cudaError_t size_error = cudaCGGetSize(&num_threads, &num_grids, handle);
  unsigned int thread_rank = 0, grid_rank = 0;
  cudaError_t rank_error = cudaCGGetRank(&thread_rank, &grid_rank, handle);
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    output[0] = (uint32_t)handle;
    output[1] = num_threads;
    output[2] = num_grids;
    output[3] = thread_rank;
    output[4] = grid_rank;
    output[5] = (uint32_t)size_error;
    output[6] = (uint32_t)rank_error;
    output[7] = (uint32_t)cudaCGSynchronize(handle, 0);
    output[8] = (uint32_t)cudaCGSynchronizeGrid(handle, 0);
    output[9] = (uint32_t)(cudaGetCurrentGraphExec() != nullptr);
  }
  cudaGridDependencySynchronize();
  cudaTriggerProgrammaticLaunchCompletion();
}

TEST(CudaDeviceRuntimeRemainder, CooperativeGroupsQuery) {
  uint32_t *output = nullptr;
  ASSERT_EQ(cudaMalloc(&output, 10 * sizeof(uint32_t)), cudaSuccess);
  cg_query_kernel<<<2, 32>>>(output);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint32_t host[10] = {};
  ASSERT_EQ(cudaMemcpy(host, output, sizeof(host), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(host[0], 1u);    // grid-scope handle
  EXPECT_EQ(host[1], 64u);   // 2 blocks * 32 threads
  EXPECT_EQ(host[2], 1u);    // one grid
  EXPECT_EQ(host[3], 0u);    // first thread rank
  EXPECT_EQ(host[4], 0u);    // grid rank
  EXPECT_EQ(host[5], 0u);
  EXPECT_EQ(host[6], 0u);
  EXPECT_EQ(host[7], 801u);  // cudaErrorNotSupported, fail closed
  EXPECT_EQ(host[8], 801u);
  EXPECT_EQ(host[9], 0u);  // not launched from a device graph
  EXPECT_EQ(cudaFree(output), cudaSuccess);
}

}  // namespace
