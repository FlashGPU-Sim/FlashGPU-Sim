// Missing driver symbol tests: device UUID/LUID, context id/flags,
// function introspection, stream attributes/id, cooperative and host
// function launch, memory pools with stream-ordered allocation, and
// cuGetProcAddress / cudaGetDriverEntryPoint resolution.  These entry
// points previously had no exported symbol at all, and driver entry point
// lookup only resolved three names.

#include <cuda.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>

namespace {
__global__ void symbols_kernel(int *out) {
  if (threadIdx.x == 0) out[0] = 99;
}
void host_fn(void *user_data) { *static_cast<int *>(user_data) += 1; }
}  // namespace

TEST(DriverMissingSymbolsTest, DeviceIdentityAndContext) {
  CUuuid uuid = {};
  ASSERT_EQ(cuDeviceGetUuid(&uuid, 0), CUDA_SUCCESS);
  CUuuid uuid2 = {};
  ASSERT_EQ(cuDeviceGetUuid_v2(&uuid2, 0), CUDA_SUCCESS);
  EXPECT_EQ(memcmp(uuid.bytes, uuid2.bytes, 16), 0);
  EXPECT_EQ(cuDeviceGetUuid(&uuid, 1), CUDA_ERROR_INVALID_DEVICE);
  char luid[8] = {};
  unsigned mask = 0;
  ASSERT_EQ(cuDeviceGetLuid(luid, &mask, 0), CUDA_SUCCESS);
  EXPECT_EQ(mask, 1u);
  size_t max_width = 0;
  ASSERT_EQ(cuDeviceGetTexture1DLinearMaxWidth(
                &max_width, CU_AD_FORMAT_UNSIGNED_INT8, 1, 0),
            CUDA_SUCCESS);
  EXPECT_GT(max_width, 0u);
  EXPECT_EQ(cuCtxSetFlags(0), CUDA_SUCCESS);
  EXPECT_EQ(cuCtxResetPersistingL2Cache(), CUDA_SUCCESS);
  EXPECT_EQ(cuFlushGPUDirectRDMAWrites(
                CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX,
                CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_ALL_DEVICES),
            CUDA_SUCCESS);
}

TEST(DriverMissingSymbolsTest, FunctionIntrospectionAndLaunch) {
  int *dev = nullptr;
  ASSERT_EQ(cudaMalloc(&dev, sizeof(int)), cudaSuccess);
  symbols_kernel<<<1, 32>>>(dev);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  CUfunction func = (CUfunction)(void *)symbols_kernel;
  const char *name = nullptr;
  ASSERT_EQ(cuFuncGetName(&name, func), CUDA_SUCCESS);
  ASSERT_NE(name, nullptr);
  EXPECT_NE(strstr(name, "symbols_kernel"), nullptr);
  size_t offset = 0, size = 0;
  ASSERT_EQ(cuFuncGetParamInfo(func, 0, &offset, &size), CUDA_SUCCESS);
  EXPECT_EQ(size, sizeof(int *));
  EXPECT_EQ(cuFuncGetParamInfo(func, 99, &offset, &size),
            CUDA_ERROR_INVALID_VALUE);
  CUfunctionLoadingState state = CU_FUNCTION_LOADING_STATE_UNLOADED;
  ASSERT_EQ(cuFuncIsLoaded(&state, func), CUDA_SUCCESS);
  EXPECT_EQ(state, CU_FUNCTION_LOADING_STATE_LOADED);
  EXPECT_EQ(cuFuncLoad(func), CUDA_SUCCESS);
  size_t dynamic_smem = 0;
  ASSERT_EQ(cuOccupancyAvailableDynamicSMemPerBlock(&dynamic_smem, func, 1,
                                                    32),
            CUDA_SUCCESS);
  EXPECT_GT(dynamic_smem, 0u);

  ASSERT_EQ(cudaMemset(dev, 0, sizeof(int)), cudaSuccess);
  void *args[] = {&dev};
  ASSERT_EQ(cuLaunchCooperativeKernel(func, 1, 1, 1, 32, 1, 1, 0, nullptr,
                                      args),
            CUDA_SUCCESS);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  int value = 0;
  ASSERT_EQ(cudaMemcpy(&value, dev, sizeof(value), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(value, 99);
  int host_calls = 0;
  ASSERT_EQ(cuLaunchHostFunc(nullptr, host_fn, &host_calls), CUDA_SUCCESS);
  EXPECT_EQ(host_calls, 1);
  cudaFree(dev);
}

TEST(DriverMissingSymbolsTest, StreamAttributesAndPools) {
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  CUstream cu_stream = (CUstream)stream;
  CUdevice device = -1;
  ASSERT_EQ(cuStreamGetDevice(cu_stream, &device), CUDA_SUCCESS);
  EXPECT_EQ(device, 0);
  unsigned long long stream_id = 0, stream_id2 = 0;
  ASSERT_EQ(cuStreamGetId(cu_stream, &stream_id), CUDA_SUCCESS);
  ASSERT_EQ(cuStreamGetId(cu_stream, &stream_id2), CUDA_SUCCESS);
  EXPECT_EQ(stream_id, stream_id2);
  CUstreamAttrValue attr = {};
  attr.priority = 3;
  ASSERT_EQ(cuStreamSetAttribute(cu_stream, CU_STREAM_ATTRIBUTE_PRIORITY,
                                 &attr),
            CUDA_SUCCESS);
  CUstreamAttrValue readback = {};
  ASSERT_EQ(cuStreamGetAttribute(cu_stream, CU_STREAM_ATTRIBUTE_PRIORITY,
                                 &readback),
            CUDA_SUCCESS);
  EXPECT_EQ(readback.priority, 3);

  CUmemoryPool pool = nullptr;
  ASSERT_EQ(cuDeviceGetDefaultMemPool(&pool, 0), CUDA_SUCCESS);
  ASSERT_NE(pool, nullptr);
  CUdeviceptr ptr = 0;
  ASSERT_EQ(cuMemAllocFromPoolAsync(&ptr, 256, pool, cu_stream),
            CUDA_SUCCESS);
  EXPECT_NE(ptr, 0u);
  ASSERT_EQ(cuMemFreeAsync(ptr, cu_stream), CUDA_SUCCESS);
  CUmemPoolProps props = {};
  props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
  props.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  props.location.id = 0;
  CUmemoryPool created = nullptr;
  ASSERT_EQ(cuMemPoolCreate(&created, &props), CUDA_SUCCESS);
  ASSERT_EQ(cuDeviceSetMemPool(0, created), CUDA_SUCCESS);
  CUmemoryPool current = nullptr;
  ASSERT_EQ(cuDeviceGetMemPool(&current, 0), CUDA_SUCCESS);
  EXPECT_EQ(current, created);
  ASSERT_EQ(cuDeviceSetMemPool(0, pool), CUDA_SUCCESS);
  EXPECT_EQ(cuMemPoolDestroy(created), CUDA_SUCCESS);
  EXPECT_EQ(cuMemPoolDestroy(created), CUDA_ERROR_INVALID_HANDLE);
  cudaStreamDestroy(stream);
}

TEST(DriverMissingSymbolsTest, ProcAddressResolution) {
  void *fn = nullptr;
  CUdriverProcAddressQueryResult status =
      CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT;
  ASSERT_EQ(cuGetProcAddress("cuLaunchKernel", &fn, 12000, 0, &status),
            CUDA_SUCCESS);
  EXPECT_NE(fn, nullptr);
  EXPECT_EQ(status, CU_GET_PROC_ADDRESS_SUCCESS);
  fn = reinterpret_cast<void *>(0x1);
  ASSERT_EQ(cuGetProcAddress("cuNoSuchEntryPoint", &fn, 12000, 0, &status),
            CUDA_SUCCESS);
  EXPECT_EQ(fn, nullptr);
  EXPECT_EQ(status, CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND);

  void *driver_fn = nullptr;
  cudaDriverEntryPointQueryResult driver_status =
      cudaDriverEntryPointSymbolNotFound;
  ASSERT_EQ(cudaGetDriverEntryPoint("cuMemAlloc", &driver_fn, 0,
                                    &driver_status),
            cudaSuccess);
  EXPECT_NE(driver_fn, nullptr);
  EXPECT_EQ(driver_status, cudaDriverEntryPointSuccess);
  driver_fn = reinterpret_cast<void *>(0x1);
  ASSERT_EQ(cudaGetDriverEntryPoint("cuNoSuchEntryPoint", &driver_fn, 0,
                                    &driver_status),
            cudaSuccess);
  EXPECT_EQ(driver_fn, nullptr);
  EXPECT_EQ(driver_status, cudaDriverEntryPointSymbolNotFound);
}
