#include <cuda.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <cstdint>
#include <vector>

namespace {

// Enough dependent work that the host cannot win the race against the
// simulation thread: if stream synchronization returns before the queued
// kernel and copy complete, the host buffer still holds its initial value.
constexpr int kElements = 1024;
constexpr int kBusyIterations = 32;

__global__ void increment_after_busy_work(int *data, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint32_t acc = static_cast<uint32_t>(data[i]) + 1u;
  for (int iter = 0; iter < kBusyIterations; ++iter) {
    acc ^= acc << 13;
    acc ^= acc >> 17;
    acc ^= acc << 5;
  }
  asm volatile("" ::"r"(acc));
  data[i] += 1;
}

std::vector<int> pattern(int base) {
  std::vector<int> values(kElements);
  for (int i = 0; i < kElements; ++i) values[i] = base + i;
  return values;
}

void expect_values(const std::vector<int> &actual,
                   const std::vector<int> &expected) {
  for (int i = 0; i < kElements; ++i)
    EXPECT_EQ(actual[i], expected[i]) << "index " << i;
}

}  // namespace

// Per-thread default stream entry points and driver _ptsz variants are
// not declared in the public headers.
extern "C" cudaError_t cudaStreamSynchronize_ptsz(cudaStream_t stream);
extern "C" cudaError_t cudaStreamQuery_ptsz(cudaStream_t stream);
extern "C" cudaError_t cudaMemcpyAsync_ptsz(void *dst, const void *src,
                                            size_t count,
                                            enum cudaMemcpyKind kind,
                                            cudaStream_t stream);
extern "C" cudaError_t cudaMemsetAsync_ptsz(void *mem, int c, size_t count,
                                            cudaStream_t stream);
extern "C" cudaError_t cudaEventRecord_ptsz(cudaEvent_t event,
                                            cudaStream_t stream);
extern "C" cudaError_t cudaStreamWaitEvent_ptsz(cudaStream_t stream,
                                                cudaEvent_t event,
                                                unsigned int flags);
extern "C" cudaError_t cudaLaunchKernel_ptsz(const char *hostFun, dim3 gridDim,
                                             dim3 blockDim, const void **args,
                                             size_t sharedMem,
                                             cudaStream_t stream);
extern "C" CUresult cuStreamSynchronize_ptsz(CUstream hStream);
extern "C" CUresult cuStreamQuery_ptsz(CUstream hStream);

// Calls made before any cudaMalloc or kernel launch must initialize the
// simulator instead of dereferencing the not-yet-created stream manager.
// This case is first in the suite, so in a process running only this
// suite it executes before any device allocation.  The default-stream sentinels are
// valid synchronization/query targets but cannot be destroyed.
TEST(CudaStreamAsyncMemcpy, MemsetAndSentinelSyncBeforeInit) {
  EXPECT_EQ(cudaMemset(nullptr, 0, 0), cudaSuccess);
  EXPECT_EQ(cudaMemsetAsync(nullptr, 0, 0, 0), cudaSuccess);
  EXPECT_EQ(cudaStreamSynchronize(0), cudaSuccess);
  EXPECT_EQ(cudaStreamQuery(0), cudaSuccess);
  EXPECT_EQ(cudaStreamSynchronize(cudaStreamLegacy), cudaSuccess);
  EXPECT_EQ(cudaStreamSynchronize(cudaStreamPerThread), cudaSuccess);
  EXPECT_EQ(cudaStreamQuery(cudaStreamLegacy), cudaSuccess);
  EXPECT_EQ(cudaStreamQuery(cudaStreamPerThread), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(0), cudaErrorInvalidResourceHandle);
  EXPECT_EQ(cudaStreamDestroy(cudaStreamLegacy),
            cudaErrorInvalidResourceHandle);
  EXPECT_EQ(cudaStreamDestroy(cudaStreamPerThread),
            cudaErrorInvalidResourceHandle);
  EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidResourceHandle);
}

// Operations issued to one stream execute in issue order, and
// cudaStreamSynchronize blocks until all of them complete: the host must
// observe the kernel output copied back by the asynchronous D2H transfer,
// not the buffer contents from before the copy.
TEST(CudaStreamAsyncMemcpy, D2HOrderedAfterKernelOnSameStream) {
  const std::vector<int> input = pattern(1000);
  const std::vector<int> expected = pattern(1001);
  std::vector<int> output(kElements, 0);
  int *device = nullptr;
  ASSERT_EQ(cudaMalloc(&device, kElements * sizeof(int)), cudaSuccess);
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  ASSERT_EQ(cudaMemcpyAsync(device, input.data(), kElements * sizeof(int),
                            cudaMemcpyHostToDevice, stream),
            cudaSuccess);
  increment_after_busy_work<<<8, 128, 0, stream>>>(device, kElements);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(output.data(), device, kElements * sizeof(int),
                            cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  EXPECT_EQ(cudaStreamQuery(stream), cudaSuccess);
  expect_values(output, expected);

  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
}

// Device-to-device copies and asynchronous memsets are stream operations
// too: a memset issued after a kernel must not be applied before the
// kernel runs, and a D2D copy must observe the preceding H2D copy.
TEST(CudaStreamAsyncMemcpy, D2DAndMemsetOrderedOnSameStream) {
  const std::vector<int> input = pattern(2000);
  std::vector<int> output(kElements, -1);
  int *device = nullptr;
  int *device_copy = nullptr;
  ASSERT_EQ(cudaMalloc(&device, kElements * sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&device_copy, kElements * sizeof(int)), cudaSuccess);
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  ASSERT_EQ(cudaMemcpyAsync(device, input.data(), kElements * sizeof(int),
                            cudaMemcpyHostToDevice, stream),
            cudaSuccess);
  increment_after_busy_work<<<8, 128, 0, stream>>>(device, kElements);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync(device, 0, kElements * sizeof(int), stream),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(output.data(), device, kElements * sizeof(int),
                            cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  expect_values(output, std::vector<int>(kElements, 0));

  ASSERT_EQ(cudaMemcpyAsync(device, input.data(), kElements * sizeof(int),
                            cudaMemcpyHostToDevice, stream),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(device_copy, device, kElements * sizeof(int),
                            cudaMemcpyDeviceToDevice, stream),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(output.data(), device_copy, kElements * sizeof(int),
                            cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  expect_values(output, input);

  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
  EXPECT_EQ(cudaFree(device_copy), cudaSuccess);
}

// An event recorded after a kernel on one stream orders work issued to
// another stream after cudaStreamWaitEvent: the D2H copy on the second
// stream must observe the completed kernel output.
TEST(CudaStreamAsyncMemcpy, EventOrdersCopyAcrossStreams) {
  const std::vector<int> input = pattern(3000);
  const std::vector<int> expected = pattern(3001);
  std::vector<int> output(kElements, 0);
  int *device = nullptr;
  ASSERT_EQ(cudaMalloc(&device, kElements * sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(device, input.data(), kElements * sizeof(int),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  cudaStream_t compute;
  cudaStream_t copy;
  ASSERT_EQ(cudaStreamCreate(&compute), cudaSuccess);
  ASSERT_EQ(cudaStreamCreate(&copy), cudaSuccess);
  cudaEvent_t done;
  ASSERT_EQ(cudaEventCreate(&done), cudaSuccess);

  increment_after_busy_work<<<8, 128, 0, compute>>>(device, kElements);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaEventRecord(done, compute), cudaSuccess);
  ASSERT_EQ(cudaStreamWaitEvent(copy, done, 0), cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(output.data(), device, kElements * sizeof(int),
                            cudaMemcpyDeviceToHost, copy),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(copy), cudaSuccess);
  EXPECT_EQ(cudaEventQuery(done), cudaSuccess);
  expect_values(output, expected);

  EXPECT_EQ(cudaEventDestroy(done), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(compute), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(copy), cudaSuccess);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
}

// Work issued to the legacy and per-thread default stream sentinels runs
// on stream zero and synchronizes like the NULL stream, and a non-zero
// cudaMemsetAsync fill byte is applied to every byte.
TEST(CudaStreamAsyncMemcpy, SentinelStreamsAndNonzeroMemsetAsync) {
  const std::vector<int> input = pattern(4000);
  const std::vector<int> expected = pattern(4001);
  std::vector<int> output(kElements, 0);
  int *device = nullptr;
  ASSERT_EQ(cudaMalloc(&device, kElements * sizeof(int)), cudaSuccess);

  ASSERT_EQ(cudaMemcpyAsync(device, input.data(), kElements * sizeof(int),
                            cudaMemcpyHostToDevice, cudaStreamPerThread),
            cudaSuccess);
  increment_after_busy_work<<<8, 128, 0, cudaStreamLegacy>>>(device, kElements);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(output.data(), device, kElements * sizeof(int),
                            cudaMemcpyDeviceToHost, cudaStreamLegacy),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(cudaStreamLegacy), cudaSuccess);
  EXPECT_EQ(cudaStreamQuery(cudaStreamPerThread), cudaSuccess);
  expect_values(output, expected);

  ASSERT_EQ(cudaMemsetAsync(device, 0x5a, kElements * sizeof(int),
                            cudaStreamPerThread),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(output.data(), device, kElements * sizeof(int),
                            cudaMemcpyDeviceToHost, cudaStreamPerThread),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(cudaStreamPerThread), cudaSuccess);
  expect_values(output, std::vector<int>(kElements, 0x5a5a5a5a));

  EXPECT_EQ(cudaFree(device), cudaSuccess);
}

// The synchronous cudaMemset is ordered after work already queued on a
// non-default stream: it must zero the kernel output, not be overwritten
// by the kernel.
TEST(CudaStreamAsyncMemcpy, SyncMemsetOrderedAfterAsyncKernel) {
  const std::vector<int> input = pattern(5000);
  std::vector<int> output(kElements, -1);
  int *device = nullptr;
  ASSERT_EQ(cudaMalloc(&device, kElements * sizeof(int)), cudaSuccess);
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  ASSERT_EQ(cudaMemcpyAsync(device, input.data(), kElements * sizeof(int),
                            cudaMemcpyHostToDevice, stream),
            cudaSuccess);
  increment_after_busy_work<<<8, 128, 0, stream>>>(device, kElements);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaMemset(device, 0, kElements * sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(output.data(), device, kElements * sizeof(int),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  expect_values(output, std::vector<int>(kElements, 0));

  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
}

// The driver API stream calls wait and report like the runtime ones
// (including the _ptsz variants and the sentinel streams) without
// overwriting the runtime API last error.
TEST(CudaStreamAsyncMemcpy, DriverStreamSyncAndQuery) {
  const std::vector<int> input = pattern(6000);
  const std::vector<int> expected = pattern(6001);
  std::vector<int> output(kElements, 0);
  int *device = nullptr;
  ASSERT_EQ(cudaMalloc(&device, kElements * sizeof(int)), cudaSuccess);
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  ASSERT_EQ(cudaMemcpyAsync(device, input.data(), kElements * sizeof(int),
                            cudaMemcpyHostToDevice, stream),
            cudaSuccess);
  increment_after_busy_work<<<8, 128, 0, stream>>>(device, kElements);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(output.data(), device, kElements * sizeof(int),
                            cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
  // Busy or already done are both valid here; the synchronize below is
  // what must not return before the copy completes.
  const CUresult query = cuStreamQuery(reinterpret_cast<CUstream>(stream));
  EXPECT_TRUE(query == CUDA_SUCCESS || query == CUDA_ERROR_NOT_READY);
  ASSERT_EQ(cuStreamSynchronize(reinterpret_cast<CUstream>(stream)),
            CUDA_SUCCESS);
  EXPECT_EQ(cuStreamQuery(reinterpret_cast<CUstream>(stream)), CUDA_SUCCESS);
  expect_values(output, expected);

  EXPECT_EQ(cuStreamSynchronize(CU_STREAM_LEGACY), CUDA_SUCCESS);
  EXPECT_EQ(cuStreamQuery(CU_STREAM_PER_THREAD), CUDA_SUCCESS);
  EXPECT_EQ(cuStreamSynchronize_ptsz(CU_STREAM_PER_THREAD), CUDA_SUCCESS);
  EXPECT_EQ(cuStreamQuery_ptsz(CU_STREAM_LEGACY), CUDA_SUCCESS);

  // A pending runtime error survives driver API stream calls.
  ASSERT_EQ(cudaStreamDestroy(cudaStreamLegacy),
            cudaErrorInvalidResourceHandle);
  EXPECT_EQ(cuStreamSynchronize(CU_STREAM_LEGACY), CUDA_SUCCESS);
  EXPECT_EQ(cuStreamQuery(reinterpret_cast<CUstream>(stream)), CUDA_SUCCESS);
  EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidResourceHandle);

  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
}

// The runtime _ptsz entry points used by --default-stream per-thread
// binaries link and forward to the stream operations above.
TEST(CudaStreamAsyncMemcpy, RuntimePtszEntryPoints) {
  EXPECT_NE(reinterpret_cast<void *>(&cudaLaunchKernel_ptsz), nullptr);
  const std::vector<int> input = pattern(7000);
  std::vector<int> output(kElements, 0);
  int *device = nullptr;
  ASSERT_EQ(cudaMalloc(&device, kElements * sizeof(int)), cudaSuccess);
  cudaEvent_t done;
  ASSERT_EQ(cudaEventCreate(&done), cudaSuccess);

  ASSERT_EQ(cudaMemcpyAsync_ptsz(device, input.data(), kElements * sizeof(int),
                                 cudaMemcpyHostToDevice, cudaStreamPerThread),
            cudaSuccess);
  ASSERT_EQ(cudaEventRecord_ptsz(done, cudaStreamPerThread), cudaSuccess);
  ASSERT_EQ(cudaStreamWaitEvent_ptsz(cudaStreamPerThread, done, 0),
            cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync_ptsz(device, 0, kElements * sizeof(int),
                                 cudaStreamPerThread),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync_ptsz(output.data(), device, kElements * sizeof(int),
                                 cudaMemcpyDeviceToHost, cudaStreamPerThread),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize_ptsz(cudaStreamPerThread), cudaSuccess);
  EXPECT_EQ(cudaStreamQuery_ptsz(cudaStreamPerThread), cudaSuccess);
  expect_values(output, std::vector<int>(kElements, 0));

  EXPECT_EQ(cudaEventDestroy(done), cudaSuccess);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
}
