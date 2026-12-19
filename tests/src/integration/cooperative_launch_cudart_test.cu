// Cooperative launch grid.sync and stream attributes in the cudart shim.
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

__global__ void coop_kernel(int *out) {
  namespace cg = cooperative_groups;
  cg::grid_group grid = cg::this_grid();
  out[blockIdx.x * blockDim.x + threadIdx.x] = (int)blockIdx.x + 1;
  grid.sync();
  grid.sync();
  if (threadIdx.x == 0) {
    int sum = 0;
    for (unsigned b = 0; b < gridDim.x; ++b) sum += out[b * blockDim.x];
    out[blockIdx.x * blockDim.x] = sum;
  }
}

TEST(CudartApi, CooperativeLaunchAndStreamAttributes) {
  int *dout;
  ASSERT_EQ(cudaMalloc(&dout, 128 * 4), cudaSuccess);
  void *args[] = {&dout};
  ASSERT_EQ(cudaLaunchCooperativeKernel((const void *)coop_kernel, dim3(4),
                                        dim3(32), args, 0, nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<int> out(128);
  ASSERT_EQ(cudaMemcpy(out.data(), dout, 512, cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int b = 0; b < 4; ++b) EXPECT_EQ(out[b * 32], 10);  // 1+2+3+4

  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  cudaStreamAttrValue value;
  std::memset(&value, 0, sizeof(value));
  value.accessPolicyWindow.hitRatio = 0.5f;
  EXPECT_EQ(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow,
                                   &value),
            cudaSuccess);
  cudaStreamAttrValue readback;
  std::memset(&readback, 0, sizeof(readback));
  EXPECT_EQ(cudaStreamGetAttribute(stream, cudaStreamAttributeAccessPolicyWindow,
                                   &readback),
            cudaSuccess);
  EXPECT_EQ(readback.accessPolicyWindow.hitRatio, 0.5f);
  EXPECT_EQ(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow,
                                   nullptr),
            cudaErrorInvalidValue);
  (void)cudaGetLastError();
  cudaStreamDestroy(stream);
  cudaFree(dout);
}

}  // namespace
