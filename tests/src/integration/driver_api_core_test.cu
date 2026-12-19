// Driver-API core tests: device properties/compute capability, context
// limits and cache/shared-memory preferences, PCI bus id, peer access on a
// single device, module global lookup/unload, function attributes, driver
// occupancy queries, and profiler start/stop.  These entry points used to
// print a warning and return success without writing their outputs.

#include <cuda.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>

// Profiler entry points were removed from recent CUDA headers; the
// simulator still exports them for older binaries.
extern "C" {
cudaError_t cudaProfilerStart();
cudaError_t cudaProfilerStop();
CUresult cuProfilerInitialize(const char *, const char *, int);
CUresult cuProfilerStart();
CUresult cuProfilerStop();
}
constexpr int CU_OUTPUT_KEY_VALUE_PAIR = 0;

namespace {

__global__ void driver_core_kernel(int *out) {
  if (threadIdx.x == 0) out[0] = 7;
}

const char *kPtx = R"PTX(
.version 8.5
.target sm_90
.address_size 64

.global .align 4 .u32 driver_core_global;

.visible .entry driver_core_set_global(
    .param .u64 driver_core_set_global_param_0
)
{
    .reg .b32 %r<3>;
    mov.u32 %r1, 1234;
    st.global.u32 [driver_core_global], %r1;
    ret;
}
)PTX";

}  // namespace

TEST(DriverApiCoreTest, DevicePropertiesAndCapability) {
  ASSERT_EQ(cuInit(0), CUDA_SUCCESS);
  CUdevice dev = -1;
  ASSERT_EQ(cuDeviceGet(&dev, 0), CUDA_SUCCESS);
  EXPECT_EQ(dev, 0);
  EXPECT_EQ(cuDeviceGet(&dev, 1), CUDA_ERROR_INVALID_DEVICE);

  CUdevprop prop = {};
  ASSERT_EQ(cuDeviceGetProperties(&prop, dev), CUDA_SUCCESS);
  cudaDeviceProp runtime_prop = {};
  ASSERT_EQ(cudaGetDeviceProperties(&runtime_prop, 0), cudaSuccess);
  EXPECT_EQ(prop.maxThreadsPerBlock, runtime_prop.maxThreadsPerBlock);
  EXPECT_EQ(prop.maxThreadsDim[0], runtime_prop.maxThreadsDim[0]);
  EXPECT_EQ(prop.maxGridSize[0], runtime_prop.maxGridSize[0]);
  EXPECT_EQ(prop.sharedMemPerBlock, (int)runtime_prop.sharedMemPerBlock);
  EXPECT_EQ(prop.SIMDWidth, runtime_prop.warpSize);
  EXPECT_EQ(prop.regsPerBlock, runtime_prop.regsPerBlock);
  EXPECT_EQ(cuDeviceGetProperties(nullptr, dev), CUDA_ERROR_INVALID_VALUE);
  EXPECT_EQ(cuDeviceGetProperties(&prop, 1), CUDA_ERROR_INVALID_DEVICE);

  int major = -1, minor = -1;
  ASSERT_EQ(cuDeviceComputeCapability(&major, &minor, dev), CUDA_SUCCESS);
  EXPECT_EQ(major, runtime_prop.major);
  EXPECT_EQ(minor, runtime_prop.minor);
  EXPECT_EQ(cuDeviceComputeCapability(nullptr, &minor, dev),
            CUDA_ERROR_INVALID_VALUE);
}

TEST(DriverApiCoreTest, ContextLimitsRoundTrip) {
  ASSERT_EQ(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 8192), CUDA_SUCCESS);
  size_t value = 0;
  ASSERT_EQ(cuCtxGetLimit(&value, CU_LIMIT_STACK_SIZE), CUDA_SUCCESS);
  EXPECT_EQ(value, 8192u);
  // Runtime setter/getter observe the same stored value family.
  ASSERT_EQ(cudaDeviceSetLimit(cudaLimitPrintfFifoSize, 4096), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetLimit(&value, cudaLimitPrintfFifoSize), cudaSuccess);
  EXPECT_EQ(value, 4096u);
  ASSERT_EQ(cuCtxGetLimit(&value, CU_LIMIT_PRINTF_FIFO_SIZE), CUDA_SUCCESS);
  EXPECT_GT(value, 0u);
  // Query-only and out-of-range limits fail closed.
  EXPECT_EQ(cuCtxSetLimit(CU_LIMIT_SHMEM_SIZE, 1024),
            CUDA_ERROR_INVALID_VALUE);
  EXPECT_EQ(cudaDeviceSetLimit(cudaLimitMaxL2FetchGranularity, 256),
            cudaErrorInvalidValue);
  ASSERT_EQ(cuCtxGetLimit(&value, CU_LIMIT_SHMEM_SIZE), CUDA_SUCCESS);
  EXPECT_GT(value, 0u);
  ASSERT_EQ(cuCtxGetLimit(&value, CU_LIMIT_CIG_ENABLED), CUDA_SUCCESS);
  EXPECT_EQ(value, 0u);
  EXPECT_EQ(cuCtxGetLimit(nullptr, CU_LIMIT_STACK_SIZE),
            CUDA_ERROR_INVALID_VALUE);
  // Restore a conventional stack limit for later tests in this process.
  ASSERT_EQ(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 1024), CUDA_SUCCESS);
}

TEST(DriverApiCoreTest, CacheAndSharedMemPreferences) {
  ASSERT_EQ(cuCtxSetCacheConfig(CU_FUNC_CACHE_PREFER_L1), CUDA_SUCCESS);
  CUfunc_cache cache = CU_FUNC_CACHE_PREFER_NONE;
  ASSERT_EQ(cuCtxGetCacheConfig(&cache), CUDA_SUCCESS);
  EXPECT_EQ(cache, CU_FUNC_CACHE_PREFER_L1);
  EXPECT_EQ(cuCtxSetCacheConfig((CUfunc_cache)99), CUDA_ERROR_INVALID_VALUE);
  ASSERT_EQ(cuCtxSetCacheConfig(CU_FUNC_CACHE_PREFER_NONE), CUDA_SUCCESS);

  ASSERT_EQ(cuCtxSetSharedMemConfig(CU_SHARED_MEM_CONFIG_EIGHT_BYTE_BANK_SIZE),
            CUDA_SUCCESS);
  CUsharedconfig shared = CU_SHARED_MEM_CONFIG_DEFAULT_BANK_SIZE;
  ASSERT_EQ(cuCtxGetSharedMemConfig(&shared), CUDA_SUCCESS);
  EXPECT_EQ(shared, CU_SHARED_MEM_CONFIG_EIGHT_BYTE_BANK_SIZE);
  EXPECT_EQ(cuCtxSetSharedMemConfig((CUsharedconfig)99),
            CUDA_ERROR_INVALID_VALUE);
  ASSERT_EQ(cuCtxSetSharedMemConfig(CU_SHARED_MEM_CONFIG_DEFAULT_BANK_SIZE),
            CUDA_SUCCESS);
  EXPECT_EQ(cuCtxGetCacheConfig(nullptr), CUDA_ERROR_INVALID_VALUE);
  EXPECT_EQ(cuCtxGetSharedMemConfig(nullptr), CUDA_ERROR_INVALID_VALUE);
}

TEST(DriverApiCoreTest, PciBusIdAndPeerAccess) {
  char bus_id[32] = {};
  ASSERT_EQ(cuDeviceGetPCIBusId(bus_id, sizeof(bus_id), 0), CUDA_SUCCESS);
  EXPECT_STREQ(bus_id, "0000:00:00.0");
  CUdevice dev = -1;
  ASSERT_EQ(cuDeviceGetByPCIBusId(&dev, bus_id), CUDA_SUCCESS);
  EXPECT_EQ(dev, 0);
  EXPECT_EQ(cuDeviceGetByPCIBusId(&dev, "0000:01:00.0"),
            CUDA_ERROR_INVALID_DEVICE);
  char runtime_bus_id[32] = {};
  ASSERT_EQ(cudaDeviceGetPCIBusId(runtime_bus_id, sizeof(runtime_bus_id), 0),
            cudaSuccess);
  EXPECT_STREQ(runtime_bus_id, bus_id);

  int can_access = -1;
  ASSERT_EQ(cuDeviceCanAccessPeer(&can_access, 0, 0), CUDA_SUCCESS);
  EXPECT_EQ(can_access, 0);
  int p2p = -1;
  ASSERT_EQ(cuDeviceGetP2PAttribute(&p2p, CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED,
                                    0, 0),
            CUDA_SUCCESS);
  EXPECT_EQ(p2p, 0);
  EXPECT_EQ(cuDeviceCanAccessPeer(&can_access, 0, 1),
            CUDA_ERROR_INVALID_DEVICE);

  CUcontext ctx = nullptr;
  ASSERT_EQ(cuCtxAttach(&ctx, 0), CUDA_SUCCESS);
  ASSERT_NE(ctx, nullptr);
  EXPECT_EQ(cuCtxEnablePeerAccess(ctx, 0), CUDA_SUCCESS);
  EXPECT_EQ(cuCtxDisablePeerAccess(ctx), CUDA_SUCCESS);
  EXPECT_EQ(cuCtxEnablePeerAccess(nullptr, 0), CUDA_ERROR_INVALID_CONTEXT);
  EXPECT_EQ(cuCtxDetach(ctx), CUDA_SUCCESS);
  EXPECT_EQ(cuCtxDetach(nullptr), CUDA_ERROR_INVALID_CONTEXT);
}

TEST(DriverApiCoreTest, ModuleGlobalAndUnload) {
  char tmpl[] = "/tmp/driver-core-XXXXXX";
  char *made = mkdtemp(tmpl);
  ASSERT_NE(made, nullptr);
  std::string dir = made;
  {
    std::ofstream ptx(dir + "/k.ptx");
    ptx << kPtx;
    std::ofstream cubin(dir + "/k.cubin");
  }
  CUmodule module = nullptr;
  ASSERT_EQ(cuModuleLoad(&module, (dir + "/k.cubin").c_str()), CUDA_SUCCESS);
  ASSERT_NE(module, nullptr);

  CUdeviceptr dptr = 0;
  size_t bytes = 0;
  ASSERT_EQ(cuModuleGetGlobal(&dptr, &bytes, module, "driver_core_global"),
            CUDA_SUCCESS);
  EXPECT_NE(dptr, 0u);
  EXPECT_EQ(bytes, 4u);
  EXPECT_EQ(cuModuleGetGlobal(&dptr, &bytes, module, "no_such_global"),
            CUDA_ERROR_NOT_FOUND);

  CUfunction func = nullptr;
  ASSERT_EQ(cuModuleGetFunction(&func, module, "driver_core_set_global"),
            CUDA_SUCCESS);
  CUdeviceptr unused = 0;
  void *args[] = {&unused};
  ASSERT_EQ(cuLaunchKernel(func, 1, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr),
            CUDA_SUCCESS);
  ASSERT_EQ(cuCtxSynchronize(), CUDA_SUCCESS);
  unsigned value = 0;
  ASSERT_EQ(cudaMemcpy(&value, (void *)dptr, sizeof(value),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(value, 1234u);

  ASSERT_EQ(cuModuleUnload(module), CUDA_SUCCESS);
  EXPECT_EQ(cuModuleUnload(module), CUDA_ERROR_INVALID_HANDLE);
  EXPECT_EQ(cuModuleGetGlobal(&dptr, &bytes, module, "driver_core_global"),
            CUDA_ERROR_INVALID_HANDLE);
  EXPECT_EQ(cuModuleUnload(nullptr), CUDA_ERROR_INVALID_HANDLE);
  EXPECT_EQ(cuModuleLoadFatBinary(&module, nullptr), CUDA_ERROR_INVALID_VALUE);
}

TEST(DriverApiCoreTest, FunctionAttributesAndOccupancy) {
  int *d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, sizeof(int)), cudaSuccess);
  driver_core_kernel<<<1, 32>>>(d_out);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  int host_out = 0;
  ASSERT_EQ(cudaMemcpy(&host_out, d_out, sizeof(int), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(host_out, 7);

  CUfunction func = (CUfunction)(void *)driver_core_kernel;
  int value = -1;
  ASSERT_EQ(cuFuncGetAttribute(&value, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                               func),
            CUDA_SUCCESS);
  EXPECT_GT(value, 0);
  ASSERT_EQ(cuFuncGetAttribute(&value, CU_FUNC_ATTRIBUTE_NUM_REGS, func),
            CUDA_SUCCESS);
  EXPECT_GT(value, 0);
  ASSERT_EQ(cuFuncGetAttribute(
                &value, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, func),
            CUDA_SUCCESS);
  EXPECT_GE(value, 0);
  EXPECT_EQ(cuFuncGetAttribute(nullptr, CU_FUNC_ATTRIBUTE_NUM_REGS, func),
            CUDA_ERROR_INVALID_VALUE);
  EXPECT_EQ(cuFuncGetAttribute(&value, (CUfunction_attribute)999, func),
            CUDA_ERROR_INVALID_VALUE);

  EXPECT_EQ(cuFuncSetCacheConfig(func, CU_FUNC_CACHE_PREFER_L1), CUDA_SUCCESS);
  ASSERT_EQ(cuFuncGetAttribute(&value, CU_FUNC_ATTRIBUTE_CACHE_MODE_CA, func),
            CUDA_SUCCESS);
  EXPECT_EQ(value, 1);
  EXPECT_EQ(cuFuncSetCacheConfig(func, (CUfunc_cache)99),
            CUDA_ERROR_INVALID_VALUE);
  EXPECT_EQ(cuFuncSetSharedMemConfig(
                func, CU_SHARED_MEM_CONFIG_FOUR_BYTE_BANK_SIZE),
            CUDA_SUCCESS);
  EXPECT_EQ(cuFuncSetBlockShape(func, 32, 1, 1), CUDA_SUCCESS);
  EXPECT_EQ(cuFuncSetBlockShape(func, 0, 1, 1), CUDA_ERROR_INVALID_VALUE);
  EXPECT_EQ(cuFuncSetSharedSize(func, 1024), CUDA_SUCCESS);
  EXPECT_EQ(cuFuncSetSharedSize(func, 1u << 30), CUDA_ERROR_INVALID_VALUE);

  int blocks = -1;
  ASSERT_EQ(cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, func, 32, 0),
            CUDA_SUCCESS);
  EXPECT_GT(blocks, 0);
  int blocks_flags = -1;
  ASSERT_EQ(cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
                &blocks_flags, func, 32, 0, CU_OCCUPANCY_DEFAULT),
            CUDA_SUCCESS);
  EXPECT_EQ(blocks_flags, blocks);
  int min_grid = -1, block_size = -1;
  ASSERT_EQ(cuOccupancyMaxPotentialBlockSize(&min_grid, &block_size, func,
                                             nullptr, 0, 0),
            CUDA_SUCCESS);
  EXPECT_GT(block_size, 0);
  EXPECT_GT(min_grid, 0);
  int min_grid2 = -1, block_size2 = -1;
  ASSERT_EQ(cuOccupancyMaxPotentialBlockSizeWithFlags(
                &min_grid2, &block_size2, func, nullptr, 0, 256,
                CU_OCCUPANCY_DEFAULT),
            CUDA_SUCCESS);
  EXPECT_GT(block_size2, 0);
  EXPECT_LE(block_size2, 256);
  EXPECT_EQ(cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, func, 0, 0),
            CUDA_ERROR_INVALID_VALUE);
  ASSERT_EQ(cudaFree(d_out), cudaSuccess);
}

TEST(DriverApiCoreTest, ProfilerStartStop) {
  EXPECT_EQ(cudaProfilerStart(), cudaSuccess);
  EXPECT_EQ(cudaProfilerStop(), cudaSuccess);
  EXPECT_EQ(cuProfilerInitialize(nullptr, nullptr, CU_OUTPUT_KEY_VALUE_PAIR),
            CUDA_SUCCESS);
  EXPECT_EQ(cuProfilerStart(), CUDA_SUCCESS);
  EXPECT_EQ(cuProfilerStop(), CUDA_SUCCESS);
  int priority = -1;
  ASSERT_EQ(cudaStreamGetPriority(nullptr, &priority), cudaSuccess);
  EXPECT_EQ(priority, 0);
}
