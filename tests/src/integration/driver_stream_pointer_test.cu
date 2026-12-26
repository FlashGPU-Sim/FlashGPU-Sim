// Driver stream/pointer/legacy tests: host registration, pointer
// attributes, managed-memory advice/prefetch readback, stream callback,
// wait/write value and batch mem ops, legacy cuParamSet*/cuLaunchGrid
// launch, link state data/complete/destroy, and graphics-interop handles
// failing closed.  These entry points used to print a warning and return
// success without recording or reporting anything.

#include <cuda.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

namespace {
__global__ void legacy_kernel(int *out, int value) {
  if (threadIdx.x == 0) out[0] = value;
}
void stream_callback(CUstream, CUresult status, void *user_data) {
  EXPECT_EQ(status, CUDA_SUCCESS);
  *static_cast<int *>(user_data) += 1;
}
}  // namespace

TEST(DriverStreamPointerTest, HostRegisterAndPointerAttributes) {
  std::vector<char> host(256, 0);
  ASSERT_EQ(cuMemHostRegister(host.data(), host.size(), 0), CUDA_SUCCESS);
  EXPECT_EQ(cuMemHostRegister(host.data(), host.size(), 0),
            CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED);
  CUmemorytype type = CU_MEMORYTYPE_DEVICE;
  ASSERT_EQ(cuPointerGetAttribute(&type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                                  (CUdeviceptr)host.data()),
            CUDA_SUCCESS);
  EXPECT_EQ(type, CU_MEMORYTYPE_HOST);
  void *host_ptr = nullptr;
  ASSERT_EQ(cuPointerGetAttribute(&host_ptr,
                                  CU_POINTER_ATTRIBUTE_HOST_POINTER,
                                  (CUdeviceptr)host.data()),
            CUDA_SUCCESS);
  EXPECT_EQ(host_ptr, host.data());
  ASSERT_EQ(cuMemHostUnregister(host.data()), CUDA_SUCCESS);
  EXPECT_EQ(cuMemHostUnregister(host.data()), CUDA_ERROR_INVALID_VALUE);

  int *dev = nullptr;
  ASSERT_EQ(cudaMalloc(&dev, sizeof(int)), cudaSuccess);
  ASSERT_EQ(cuPointerGetAttribute(&type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                                  (CUdeviceptr)dev),
            CUDA_SUCCESS);
  EXPECT_EQ(type, CU_MEMORYTYPE_DEVICE);
  int ordinal = -1, managed = -1, sync = -1;
  CUpointer_attribute attrs[] = {CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
                                 CU_POINTER_ATTRIBUTE_IS_MANAGED,
                                 CU_POINTER_ATTRIBUTE_SYNC_MEMOPS};
  void *data[] = {&ordinal, &managed, &sync};
  ASSERT_EQ(cuPointerGetAttributes(3, attrs, data, (CUdeviceptr)dev),
            CUDA_SUCCESS);
  EXPECT_EQ(ordinal, 0);
  EXPECT_EQ(managed, 0);
  EXPECT_EQ(sync, 0);
  int one = 1;
  ASSERT_EQ(cuPointerSetAttribute(&one, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,
                                  (CUdeviceptr)dev),
            CUDA_SUCCESS);
  ASSERT_EQ(cuPointerGetAttribute(&sync, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,
                                  (CUdeviceptr)dev),
            CUDA_SUCCESS);
  EXPECT_EQ(sync, 1);
  EXPECT_EQ(cuPointerGetAttribute(nullptr, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                                  (CUdeviceptr)dev),
            CUDA_ERROR_INVALID_VALUE);
  cudaFree(dev);
}

TEST(DriverStreamPointerTest, AdviceAndPrefetchReadback) {
  int *dev = nullptr;
  ASSERT_EQ(cudaMalloc(&dev, 64), cudaSuccess);
  ASSERT_EQ(cuMemAdvise((CUdeviceptr)dev, 64, CU_MEM_ADVISE_SET_READ_MOSTLY,
                        0),
            CUDA_SUCCESS);
  ASSERT_EQ(cuMemAdvise((CUdeviceptr)dev, 64,
                        CU_MEM_ADVISE_SET_PREFERRED_LOCATION, 0),
            CUDA_SUCCESS);
  ASSERT_EQ(cuMemPrefetchAsync((CUdeviceptr)dev, 64, 0, nullptr),
            CUDA_SUCCESS);
  int read_mostly = 0, preferred = -9, last_prefetch = -9;
  CUmem_range_attribute attrs[] = {
      CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY,
      CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION,
      CU_MEM_RANGE_ATTRIBUTE_LAST_PREFETCH_LOCATION};
  void *data[] = {&read_mostly, &preferred, &last_prefetch};
  size_t sizes[] = {sizeof(int), sizeof(int), sizeof(int)};
  ASSERT_EQ(cuMemRangeGetAttributes(data, sizes, attrs, 3, (CUdeviceptr)dev,
                                    64),
            CUDA_SUCCESS);
  EXPECT_EQ(read_mostly, 1);
  EXPECT_EQ(preferred, 0);
  EXPECT_EQ(last_prefetch, 0);
  EXPECT_EQ(cuMemAdvise((CUdeviceptr)dev, 64, CU_MEM_ADVISE_SET_READ_MOSTLY, 7),
            CUDA_ERROR_INVALID_DEVICE);
  cudaFree(dev);
}

TEST(DriverStreamPointerTest, StreamCallbackWaitWriteBatch) {
  int callbacks = 0;
  ASSERT_EQ(cuStreamAddCallback(nullptr, stream_callback, &callbacks, 0),
            CUDA_SUCCESS);
  EXPECT_EQ(callbacks, 1);
  EXPECT_EQ(cuStreamAddCallback(nullptr, nullptr, nullptr, 0),
            CUDA_ERROR_INVALID_VALUE);

  uint32_t *dev = nullptr;
  ASSERT_EQ(cudaMalloc(&dev, sizeof(uint64_t)), cudaSuccess);
  ASSERT_EQ(cudaMemset(dev, 0, sizeof(uint64_t)), cudaSuccess);
  ASSERT_EQ(cuStreamWriteValue32(nullptr, (CUdeviceptr)dev, 42, 0),
            CUDA_SUCCESS);
  uint32_t value = 0;
  ASSERT_EQ(cudaMemcpy(&value, dev, sizeof(value), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(value, 42u);
  ASSERT_EQ(cuStreamWaitValue32(nullptr, (CUdeviceptr)dev, 42,
                                CU_STREAM_WAIT_VALUE_EQ),
            CUDA_SUCCESS);
  EXPECT_EQ(cuStreamWriteValue32(nullptr, (CUdeviceptr)dev + 2, 1, 0),
            CUDA_ERROR_INVALID_VALUE);

  CUstreamBatchMemOpParams ops[3] = {};
  ops[0].operation = CU_STREAM_MEM_OP_WRITE_VALUE_64;
  ops[0].writeValue.address = (CUdeviceptr)dev;
  ops[0].writeValue.value64 = 0x1122334455667788ull;
  ops[1].operation = CU_STREAM_MEM_OP_WAIT_VALUE_64;
  ops[1].waitValue.address = (CUdeviceptr)dev;
  ops[1].waitValue.value64 = 0x1122334455667788ull;
  ops[1].waitValue.flags = CU_STREAM_WAIT_VALUE_EQ;
  ops[2].operation = CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES;
  ASSERT_EQ(cuStreamBatchMemOp(nullptr, 3, ops, 0), CUDA_SUCCESS);
  uint64_t value64 = 0;
  ASSERT_EQ(
      cudaMemcpy(&value64, dev, sizeof(value64), cudaMemcpyDeviceToHost),
      cudaSuccess);
  EXPECT_EQ(value64, 0x1122334455667788ull);
  ops[0].operation = (CUstreamBatchMemOpType)99;
  EXPECT_EQ(cuStreamBatchMemOp(nullptr, 1, ops, 0), CUDA_ERROR_INVALID_VALUE);
  cudaFree(dev);
}

TEST(DriverStreamPointerTest, LegacyLaunch) {
  int *dev = nullptr;
  ASSERT_EQ(cudaMalloc(&dev, sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(dev, 0, sizeof(int)), cudaSuccess);
  CUfunction func = (CUfunction)(void *)legacy_kernel;
  ASSERT_EQ(cuFuncSetBlockShape(func, 32, 1, 1), CUDA_SUCCESS);
  EXPECT_EQ(cuFuncSetBlockShape(func, 0, 1, 1), CUDA_ERROR_INVALID_VALUE);
  ASSERT_EQ(cuParamSetSize(func, 16), CUDA_SUCCESS);
  ASSERT_EQ(cuParamSetv(func, 0, &dev, sizeof(dev)), CUDA_SUCCESS);
  ASSERT_EQ(cuParamSeti(func, 8, 123), CUDA_SUCCESS);
  ASSERT_EQ(cuLaunchGrid(func, 1, 1), CUDA_SUCCESS);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  int value = 0;
  ASSERT_EQ(cudaMemcpy(&value, dev, sizeof(value), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(value, 123);
  cudaFree(dev);
}

TEST(DriverStreamPointerTest, LinkStateAndGraphicsFailClosed) {
  CUlinkState state = nullptr;
  ASSERT_EQ(cuLinkCreate(0, nullptr, nullptr, &state), CUDA_SUCCESS);
  ASSERT_NE(state, nullptr);
  const char *ptx = ".version 8.5\n.target sm_90\n";
  ASSERT_EQ(cuLinkAddData(state, CU_JIT_INPUT_PTX, (void *)ptx, strlen(ptx),
                          "k.ptx", 0, nullptr, nullptr),
            CUDA_SUCCESS);
  void *cubin = nullptr;
  size_t size = 0;
  ASSERT_EQ(cuLinkComplete(state, &cubin, &size), CUDA_SUCCESS);
  EXPECT_EQ(size, strlen(ptx));
  EXPECT_EQ(memcmp(cubin, ptx, size), 0);
  ASSERT_EQ(cuLinkDestroy(state), CUDA_SUCCESS);
  EXPECT_EQ(cuLinkDestroy(state), CUDA_ERROR_INVALID_HANDLE);
  EXPECT_EQ(cuLinkCreate(0, nullptr, nullptr, nullptr),
            CUDA_ERROR_INVALID_VALUE);

  CUgraphicsResource resource = (CUgraphicsResource)(uintptr_t)0x1234;
  EXPECT_EQ(cuGraphicsMapResources(0, nullptr, nullptr), CUDA_SUCCESS);
  EXPECT_EQ(cuGraphicsMapResources(1, &resource, nullptr),
            CUDA_ERROR_INVALID_HANDLE);
  EXPECT_EQ(cuGraphicsUnregisterResource(resource),
            CUDA_ERROR_INVALID_HANDLE);
  CUdeviceptr mapped = 1;
  size_t mapped_size = 1;
  EXPECT_EQ(cuGraphicsResourceGetMappedPointer(&mapped, &mapped_size,
                                               resource),
            CUDA_ERROR_INVALID_HANDLE);
  EXPECT_EQ(mapped, 0u);
  EXPECT_EQ(mapped_size, 0u);
}
