#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace {

__global__ void scaleKernel(float *data, float factor, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) data[idx] *= factor;
}

constexpr int kElements = 1024;

void fillAndCheck(cudaStream_t stream) {
  std::vector<float> host(kElements);
  for (int i = 0; i < kElements; ++i) host[i] = static_cast<float>(i) + 0.5f;

  float *device = nullptr;
  ASSERT_EQ(cudaMallocAsync(&device, kElements * sizeof(float), stream),
            cudaSuccess);
  ASSERT_NE(device, nullptr);
  // Synchronous copies: this test covers the allocation API, not stream
  // copy ordering.
  ASSERT_EQ(cudaMemcpy(device, host.data(), kElements * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  scaleKernel<<<kElements / 256, 256, 0, stream>>>(device, 2.0f, kElements);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  std::vector<float> result(kElements, 0.0f);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(result.data(), device, kElements * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int i = 0; i < kElements; ++i) {
    EXPECT_FLOAT_EQ(result[i], host[i] * 2.0f) << "index " << i;
  }
  ASSERT_EQ(cudaFreeAsync(device, stream), cudaSuccess);
}

}  // namespace

TEST(CudaMallocAsyncTest, DefaultStreamRoundTrip) {
  fillAndCheck(static_cast<cudaStream_t>(0));
}

TEST(CudaMallocAsyncTest, ExplicitStreamAndReuseAfterFree) {
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  // Grow-and-replace pattern: free the old pool on the stream, allocate a
  // larger one, and keep using it on the same stream.
  float *pool = nullptr;
  ASSERT_EQ(cudaMallocAsync(&pool, 256 * sizeof(float), stream), cudaSuccess);
  ASSERT_NE(pool, nullptr);
  ASSERT_EQ(cudaFreeAsync(pool, stream), cudaSuccess);
  fillAndCheck(stream);
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(CudaMallocAsyncTest, NullAndZeroSize) {
  EXPECT_EQ(cudaFreeAsync(nullptr, static_cast<cudaStream_t>(0)), cudaSuccess);
  float *device = reinterpret_cast<float *>(0x1);
  EXPECT_EQ(cudaMallocAsync(reinterpret_cast<void **>(&device), 0,
                            static_cast<cudaStream_t>(0)),
            cudaSuccess);
  EXPECT_EQ(device, nullptr);
  EXPECT_EQ(cudaMallocAsync(nullptr, sizeof(float),
                            static_cast<cudaStream_t>(0)),
            cudaErrorInvalidValue);
  EXPECT_EQ(cudaMallocAsync(nullptr, 0, static_cast<cudaStream_t>(0)),
            cudaErrorInvalidValue);
  // Clear the sticky error so it cannot leak into later tests.
  EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidValue);
}

TEST(CudaMallocAsyncTest, LiveAllocationsAreDisjoint) {
  // Two simultaneously live allocations must not overlap, must be
  // 256-byte aligned, and must hold independent contents. The sentinel
  // stream values must be accepted without being dereferenced.
  float *a = nullptr;
  float *b = nullptr;
  ASSERT_EQ(cudaMallocAsync(&a, kElements * sizeof(float), cudaStreamLegacy),
            cudaSuccess);
  ASSERT_EQ(
      cudaMallocAsync(&b, kElements * sizeof(float), cudaStreamPerThread),
      cudaSuccess);
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(a) % 256, 0u);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(b) % 256, 0u);
  const uintptr_t a_lo = reinterpret_cast<uintptr_t>(a);
  const uintptr_t b_lo = reinterpret_cast<uintptr_t>(b);
  const uintptr_t bytes = kElements * sizeof(float);
  EXPECT_TRUE(a_lo + bytes <= b_lo || b_lo + bytes <= a_lo)
      << "allocations overlap: a=" << a << " b=" << b;

  std::vector<float> host_a(kElements, 1.0f);
  std::vector<float> host_b(kElements, 2.0f);
  ASSERT_EQ(cudaMemcpy(a, host_a.data(), bytes, cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(b, host_b.data(), bytes, cudaMemcpyHostToDevice),
            cudaSuccess);
  std::vector<float> result(kElements, 0.0f);
  ASSERT_EQ(cudaMemcpy(result.data(), a, bytes, cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int i = 0; i < kElements; ++i) EXPECT_FLOAT_EQ(result[i], 1.0f);
  ASSERT_EQ(cudaMemcpy(result.data(), b, bytes, cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int i = 0; i < kElements; ++i) EXPECT_FLOAT_EQ(result[i], 2.0f);
  EXPECT_EQ(cudaFreeAsync(a, cudaStreamLegacy), cudaSuccess);
  EXPECT_EQ(cudaFreeAsync(b, cudaStreamPerThread), cudaSuccess);
}
