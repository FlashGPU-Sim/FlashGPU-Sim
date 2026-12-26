// Host checks for the device/execution/occupancy/library remainder.
// Also names the C++ occupancy templates
// (cudaOccupancyMaxPotentialBlockSize,
// cudaOccupancyMaxPotentialBlockSizeVariableSMem,
// cudaOccupancyMaxPotentialBlockSizeWithFlags,
// cudaOccupancyMaxPotentialBlockSizeVariableSMemWithFlags), which are
// header-inline over the C occupancy entry points checked here.
#include <gtest/gtest.h>
#include <cstddef>

extern "C" {
struct ChannelFormatDesc {
  int x, y, z, w;
  int f;
};
int cudaCtxResetPersistingL2Cache();
int cudaDeviceFlushGPUDirectRDMAWrites(int target, int scope);
int cudaDeviceGetByPCIBusId(int *device, const char *pciBusId);
int cudaDeviceGetHostAtomicCapabilities(unsigned int *capabilities,
                                        const int *operations,
                                        unsigned int count, int device);
int cudaDeviceGetNvSciSyncAttributes(void *list, int device, int flags);
int cudaDeviceGetP2PAtomicCapabilities(unsigned int *capabilities,
                                       const int *operations,
                                       unsigned int count, int src, int dst);
int cudaDeviceGetP2PAttribute(int *value, int attr, int src, int dst);
int cudaDeviceGetTexture1DLinearMaxWidth(size_t *width,
                                         const ChannelFormatDesc *fmt,
                                         int device);
int cudaGetDeviceFlags(unsigned int *flags);
int cudaInitDevice(int device, unsigned int deviceFlags, unsigned int flags);
int cudaFuncGetName(const char **name, const void *func);
int cudaFuncGetParamInfo(const void *func, size_t index, size_t *offset,
                         size_t *size);
int cudaFuncSetSharedMemConfig(const void *func, int config);
int cudaGetFuncBySymbol(void **functionPtr, const void *symbolPtr);
int cudaGetKernel(void **kernelPtr, const void *entryFuncAddr);
int cudaOccupancyMaxActiveBlocksPerMultiprocessor(int *numBlocks,
                                                  const void *func,
                                                  int blockSize,
                                                  size_t dynamicSMemSize);
int cudaOccupancyAvailableDynamicSMemPerBlock(size_t *dynamicSmemSize,
                                              const void *func, int numBlocks,
                                              int blockSize);
int cudaLibraryLoadFromFile(void **library, const char *fileName, int *jit,
                            void **jitValues, unsigned int numJit, int *lib,
                            void **libValues, unsigned int numLib);
int cudaLibraryGetGlobal(void **dptr, size_t *bytes, void *library,
                         const char *name);
int cudaLibraryGetManaged(void **dptr, size_t *bytes, void *library,
                          const char *name);
int cudaLibraryGetUnifiedFunction(void **fptr, void *library,
                                  const char *symbol);
int cudaLibraryEnumerateKernels(void **kernels, unsigned int num, void *lib);
int cudaLibraryGetKernelCount(unsigned int *count, void *lib);
int cuLibraryGetManaged(void **dptr, size_t *bytes, void *library,
                        const char *name);
int cuLibraryGetUnifiedFunction(void **fptr, void *library,
                                const char *symbol);
int cuDeviceGetExecAffinitySupport(int *pi, int type, int dev);
int cuCtxGetExecAffinity(void *param, int type);
int cuDeviceGetHostAtomicCapabilities(unsigned int *capabilities,
                                      const int *operations,
                                      unsigned int count, int dev);
int cuDeviceGetP2PAtomicCapabilities(unsigned int *capabilities,
                                     const int *operations, unsigned int count,
                                     int src, int dst);
int cuDeviceGetNvSciSyncAttributes(void *list, int dev, int flags);
int cuGreenCtxGetId(void *greenCtx, unsigned long long *id);
}

namespace {
constexpr int kInvalidValue = 1;
constexpr int kInvalidDevice = 101;
constexpr int kNotSupported = 801;
}  // namespace

TEST(CudaDeviceExecRemainder, DeviceQueries) {
  EXPECT_EQ(cudaCtxResetPersistingL2Cache(), 0);
  EXPECT_EQ(cudaDeviceFlushGPUDirectRDMAWrites(0, 0), 0);
  EXPECT_EQ(cudaDeviceFlushGPUDirectRDMAWrites(9, 0), kInvalidValue);
  int device = -1;
  ASSERT_EQ(cudaDeviceGetByPCIBusId(&device, "0000:01:00.0"), 0);
  EXPECT_EQ(device, 0);
  EXPECT_EQ(cudaDeviceGetByPCIBusId(&device, "not-a-bus"), kInvalidValue);
  EXPECT_EQ(cudaDeviceGetByPCIBusId(nullptr, "0000:01:00.0"), kInvalidValue);
  unsigned int flags = 0;
  ASSERT_EQ(cudaGetDeviceFlags(&flags), 0);
  EXPECT_NE(flags & 0x08u, 0u);  // cudaDeviceMapHost
  EXPECT_EQ(cudaInitDevice(0, 0, 0), 0);
  EXPECT_EQ(cudaInitDevice(3, 0, 0), kInvalidDevice);
  EXPECT_EQ(cudaInitDevice(0, 0x80000000u, 0), kInvalidValue);
}

TEST(CudaDeviceExecRemainder, AtomicAndP2P) {
  int ops[3] = {0, 9, 10};
  unsigned int caps[3] = {7, 7, 7};
  ASSERT_EQ(cudaDeviceGetHostAtomicCapabilities(caps, ops, 3, 0), 0);
  EXPECT_EQ(caps[0] + caps[1] + caps[2], 0u);
  EXPECT_EQ(cudaDeviceGetHostAtomicCapabilities(caps, ops, 3, 2),
            kInvalidDevice);
  ASSERT_EQ(cuDeviceGetHostAtomicCapabilities(caps, ops, 3, 0), 0);
  ASSERT_EQ(cudaDeviceGetP2PAtomicCapabilities(caps, ops, 3, 0, 0), 0);
  ASSERT_EQ(cuDeviceGetP2PAtomicCapabilities(caps, ops, 3, 0, 0), 0);
  int value = -1;
  ASSERT_EQ(cudaDeviceGetP2PAttribute(&value, 2, 0, 0), 0);
  EXPECT_EQ(value, 1);
  ASSERT_EQ(cudaDeviceGetP2PAttribute(&value, 3, 0, 0), 0);
  EXPECT_EQ(value, 0);
  EXPECT_EQ(cudaDeviceGetP2PAttribute(&value, 99, 0, 0), kInvalidValue);
  char list[64];
  EXPECT_EQ(cudaDeviceGetNvSciSyncAttributes(list, 0, 0), kNotSupported);
  EXPECT_EQ(cuDeviceGetNvSciSyncAttributes(list, 0, 0), kNotSupported);
}

TEST(CudaDeviceExecRemainder, TextureWidthAndAffinity) {
  ChannelFormatDesc fmt{8, 8, 8, 8, 0};
  size_t width = 0;
  ASSERT_EQ(cudaDeviceGetTexture1DLinearMaxWidth(&width, &fmt, 0), 0);
  EXPECT_GT(width, 0u);
  ChannelFormatDesc bad{0, 0, 0, 0, 0};
  EXPECT_EQ(cudaDeviceGetTexture1DLinearMaxWidth(&width, &bad, 0),
            kInvalidValue);
  int support = -1;
  ASSERT_EQ(cuDeviceGetExecAffinitySupport(&support, 0, 0), 0);
  EXPECT_EQ(support, 0);
  char param[16];
  EXPECT_EQ(cuCtxGetExecAffinity(param, 0), kNotSupported);
  alignas(8) static char green;
  unsigned long long id1 = 0, id2 = 0;
  ASSERT_EQ(cuGreenCtxGetId(&green, &id1), 0);
  ASSERT_EQ(cuGreenCtxGetId(&green, &id2), 0);
  EXPECT_EQ(id1, id2);
  EXPECT_NE(id1, 0ull);
}

TEST(CudaDeviceExecRemainder, FuncAndKernelHandles) {
  alignas(8) static char token;
  void *handle = nullptr;
  ASSERT_EQ(cudaGetKernel(&handle, &token), 0);
  EXPECT_EQ(handle, &token);
  ASSERT_EQ(cudaGetFuncBySymbol(&handle, &token), 0);
  EXPECT_EQ(handle, &token);
  EXPECT_EQ(cudaGetKernel(nullptr, &token), kInvalidValue);
  EXPECT_EQ(cudaFuncSetSharedMemConfig(&token, 1), 0);
  EXPECT_EQ(cudaFuncSetSharedMemConfig(&token, 99), kInvalidValue);
  const char *name = nullptr;
  EXPECT_EQ(cudaFuncGetName(nullptr, &token), kInvalidValue);
  size_t offset = 0, size = 0;
  EXPECT_EQ(cudaFuncGetParamInfo(nullptr, 0, &offset, &size), kInvalidValue);
  int blocks = 0;
  EXPECT_EQ(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, nullptr,
                                                          128, 0),
            kInvalidValue);
  size_t smem = 0;
  EXPECT_EQ(cudaOccupancyAvailableDynamicSMemPerBlock(&smem, &token, 0, 128),
            kInvalidValue);
}

TEST(CudaDeviceExecRemainder, LibraryRemainder) {
  void *library = nullptr;
  EXPECT_EQ(cudaLibraryLoadFromFile(&library, "/nonexistent/lib.cubin",
                                    nullptr, nullptr, 0, nullptr, nullptr, 0),
            301);  // cudaErrorFileNotFound
  void *dptr = nullptr;
  size_t bytes = 0;
  EXPECT_EQ(cudaLibraryGetManaged(&dptr, &bytes, &library, "x"),
            kNotSupported);
  EXPECT_EQ(cuLibraryGetManaged(&dptr, &bytes, &library, "x"), kNotSupported);
  void *fptr = nullptr;
  EXPECT_EQ(cudaLibraryGetUnifiedFunction(&fptr, &library, "x"),
            kNotSupported);
  EXPECT_EQ(cuLibraryGetUnifiedFunction(&fptr, &library, "x"), kNotSupported);
  unsigned int count = 0;
  EXPECT_EQ(cudaLibraryGetKernelCount(&count, &library), kNotSupported);
  void *kernels[1];
  EXPECT_EQ(cudaLibraryEnumerateKernels(kernels, 1, &library), kNotSupported);
  EXPECT_EQ(cudaLibraryGetGlobal(nullptr, &bytes, &library, "x"),
            kInvalidValue);
}
