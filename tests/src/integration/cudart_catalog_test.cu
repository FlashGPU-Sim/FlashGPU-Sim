#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstring>
#include <vector>

namespace {
int g_host_fn_calls = 0;
void host_fn(void *data) { g_host_fn_calls += *static_cast<int *>(data); }
int g_callback_calls = 0;
void stream_callback(cudaStream_t, cudaError_t status, void *data) {
  EXPECT_EQ(status, cudaSuccess);
  g_callback_calls += *static_cast<int *>(data);
}
}  // namespace

TEST(CudartCatalog, CaptureMemPoolHostFuncAnd3D) {
  // Capture queries report "not capturing"; capture itself fails explicitly.
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusActive;
  EXPECT_EQ(cudaStreamIsCapturing(stream, &status), cudaSuccess);
  EXPECT_EQ(status, cudaStreamCaptureStatusNone);
  unsigned long long capture_id = 7;
  EXPECT_EQ(cudaStreamGetCaptureInfo(stream, &status, &capture_id),
            cudaSuccess);
  EXPECT_EQ(status, cudaStreamCaptureStatusNone);
  EXPECT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
            (cudaError_t)900);
  cudaGraph_t graph = nullptr;
  EXPECT_EQ(cudaStreamEndCapture(stream, &graph), (cudaError_t)900);
  EXPECT_EQ(graph, nullptr);
  cudaStreamCaptureMode mode = cudaStreamCaptureModeThreadLocal;
  EXPECT_EQ(cudaThreadExchangeStreamCaptureMode(&mode), cudaSuccess);
  EXPECT_EQ(mode, cudaStreamCaptureModeGlobal);
  mode = cudaStreamCaptureModeGlobal;
  EXPECT_EQ(cudaThreadExchangeStreamCaptureMode(&mode), cudaSuccess);
  EXPECT_EQ(mode, cudaStreamCaptureModeThreadLocal);

  // Stream info.
  unsigned int flags = 99;
  EXPECT_EQ(cudaStreamGetFlags(stream, &flags), cudaSuccess);
  EXPECT_EQ(flags, 0u);
  unsigned long long stream_id = 0;
  EXPECT_EQ(cudaStreamGetId(stream, &stream_id), cudaSuccess);
  int stream_device = -1, device = -2;
  EXPECT_EQ(cudaGetDevice(&device), cudaSuccess);
  EXPECT_EQ(cudaStreamGetDevice(stream, &stream_device), cudaSuccess);
  EXPECT_EQ(stream_device, device);

  // Host function + callback run in stream order before synchronize returns.
  int add_host = 3, add_callback = 5;
  g_host_fn_calls = 0;
  g_callback_calls = 0;
  EXPECT_EQ(cudaLaunchHostFunc(stream, host_fn, &add_host), cudaSuccess);
  EXPECT_EQ(cudaStreamAddCallback(stream, stream_callback, &add_callback, 0),
            cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(g_host_fn_calls, 3);
  EXPECT_EQ(g_callback_calls, 5);

  // Mempool handle/attributes and pool allocation.
  cudaMemPool_t pool = nullptr;
  EXPECT_EQ(cudaDeviceGetDefaultMemPool(&pool, device), cudaSuccess);
  ASSERT_NE(pool, nullptr);
  unsigned long long threshold = 12345;
  EXPECT_EQ(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold,
                                    &threshold),
            cudaSuccess);
  unsigned long long readback = 0;
  EXPECT_EQ(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReleaseThreshold,
                                    &readback),
            cudaSuccess);
  EXPECT_EQ(readback, 12345ull);
  void *pool_ptr = nullptr;
  EXPECT_EQ(cudaMallocFromPoolAsync(&pool_ptr, 256, pool, stream),
            cudaSuccess);
  ASSERT_NE(pool_ptr, nullptr);
  EXPECT_EQ(cudaMemsetAsync(pool_ptr, 0x5a, 256, stream), cudaSuccess);
  EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  EXPECT_EQ(cudaFree(pool_ptr), cudaSuccess);
  EXPECT_EQ(cudaMemPoolTrimTo(pool, 0), cudaSuccess);

  // Same-device peer copy; cross-device fails explicitly.
  unsigned *src = nullptr, *dst = nullptr;
  ASSERT_EQ(cudaMalloc(&src, 4 * sizeof(unsigned)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dst, 4 * sizeof(unsigned)), cudaSuccess);
  unsigned host_src[4] = {10, 20, 30, 40};
  ASSERT_EQ(cudaMemcpy(src, host_src, sizeof(host_src),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  EXPECT_EQ(cudaMemcpyPeer(dst, device, src, device, sizeof(host_src)),
            cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  unsigned host_dst[4] = {};
  ASSERT_EQ(cudaMemcpy(host_dst, dst, sizeof(host_dst),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(std::memcmp(host_src, host_dst, sizeof(host_src)), 0);
  EXPECT_EQ(cudaMemcpyPeer(dst, device + 1, src, device, sizeof(host_src)),
            (cudaError_t)801);

  // 3D allocation, memset, and copy round-trip.
  cudaExtent extent = make_cudaExtent(16, 4, 3);
  cudaPitchedPtr pitched{};
  ASSERT_EQ(cudaMalloc3D(&pitched, extent), cudaSuccess);
  EXPECT_EQ(cudaMemset3D(pitched, 0x11, extent), cudaSuccess);
  std::vector<unsigned char> host3d(pitched.pitch * extent.height *
                                    extent.depth);
  cudaMemcpy3DParms parms{};
  parms.srcPtr = pitched;
  parms.dstPtr = make_cudaPitchedPtr(host3d.data(), pitched.pitch,
                                     extent.width, extent.height);
  parms.extent = extent;
  parms.kind = cudaMemcpyDeviceToHost;
  EXPECT_EQ(cudaMemcpy3D(&parms), cudaSuccess);
  for (size_t z = 0; z < extent.depth; z++)
    for (size_t y = 0; y < extent.height; y++)
      for (size_t x = 0; x < extent.width; x++)
        EXPECT_EQ(host3d[z * pitched.pitch * extent.height + y * pitched.pitch +
                         x],
                  0x11);

  // Cache / shared-memory config round-trip.
  EXPECT_EQ(cudaDeviceSetCacheConfig(cudaFuncCachePreferL1), cudaSuccess);
  cudaFuncCache cache = cudaFuncCachePreferNone;
  EXPECT_EQ(cudaDeviceGetCacheConfig(&cache), cudaSuccess);
  EXPECT_EQ(cache, cudaFuncCachePreferL1);
  EXPECT_EQ(cudaDeviceSetSharedMemConfig(cudaSharedMemBankSizeEightByte),
            cudaSuccess);
  cudaSharedMemConfig smem = cudaSharedMemBankSizeDefault;
  EXPECT_EQ(cudaDeviceGetSharedMemConfig(&smem), cudaSuccess);
  EXPECT_EQ(smem, cudaSharedMemBankSizeEightByte);

  EXPECT_EQ(cudaFree(src), cudaSuccess);
  EXPECT_EQ(cudaFree(dst), cudaSuccess);
  EXPECT_EQ(cudaFree(pitched.ptr), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}
