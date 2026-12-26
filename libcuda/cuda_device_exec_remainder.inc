// Device / execution / occupancy / library runtime+driver remainder.
//
// Implemented functionally where the simulator model has the answer
// (single simulated device, occupancy delegation, library globals via
// the module layer, PCI bus id parsing, shared-memory config registry,
// green-context identity).  Entry points whose underlying hardware
// feature is not modeled -- NvSciSync attribute lists, managed and
// unified-function library symbols, library kernel enumeration, and
// execution-affinity contexts -- fail closed with
// cudaErrorNotSupported / CUDA_ERROR_NOT_SUPPORTED and a printed
// reason naming the entry point, never aborting or silently
// succeeding.  Atomic-capability queries truthfully report no
// host/P2P native atomic capability in this model.
//
// The C++ occupancy templates (cudaOccupancyMaxPotentialBlockSize,
// ...VariableSMem, ...WithFlags, ...VariableSMemWithFlags in
// cuda_runtime.h) are header-inline over
// cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags, so they are
// covered by the C entry points below plus that existing function.

#include <cstdio>
#include <map>
#include <mutex>
#include <string>

namespace {

const cudaError_t kRemNotSupported = (cudaError_t)801;

cudaError_t rem_fail(cudaError_t error, const char *what) {
  printf("GPGPU-Sim PTX: %s (error %d)\n", what, (int)error);
  fflush(stdout);
  return g_last_cudaError = error;
}

bool rem_device_valid(int device) { return device == 0; }

// Per-function shared-memory config (cudaFuncSetSharedMemConfig) and
// green-context identities (cuGreenCtxGetId), keyed by handle value
// so handles minted elsewhere are accepted without dereferencing.
struct RemRegistry {
  std::mutex mutex;
  std::map<const void *, int> shared_mem_config;
  std::map<const void *, unsigned long long> green_ctx_ids;
  unsigned long long next_green_ctx_id = 1;
};
RemRegistry &rem_registry() {
  static RemRegistry registry;
  return registry;
}

cudaError_t rem_atomic_capabilities(unsigned int *capabilities,
                                    const int *operations,
                                    unsigned int count, int device,
                                    const char *name) {
  if (capabilities == NULL || (count > 0 && operations == NULL))
    return g_last_cudaError = cudaErrorInvalidValue;
  if (!rem_device_valid(device))
    return g_last_cudaError = cudaErrorInvalidDevice;
  for (unsigned int i = 0; i < count; i++) {
    if (operations[i] < 0 || operations[i] > 12)
      return g_last_cudaError = cudaErrorInvalidValue;
    // No host-coherent or peer native atomics are modeled.
    capabilities[i] = 0;
  }
  (void)name;
  return g_last_cudaError = cudaSuccess;
}

}  // namespace

extern "C" {

// ------------------------------------------------------------------
// Device management / error handling remainder (runtime)
// ------------------------------------------------------------------

__host__ cudaError_t CUDARTAPI cudaCtxResetPersistingL2Cache(void) {
  // No persisting L2 carve-out is modeled; nothing to reset.
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaDeviceFlushGPUDirectRDMAWrites(
    enum cudaFlushGPUDirectRDMAWritesTarget target,
    enum cudaFlushGPUDirectRDMAWritesScope scope) {
  if ((int)target < 0 || (int)target > 1 || (int)scope < 0 ||
      (int)scope > 1)
    return g_last_cudaError = cudaErrorInvalidValue;
  // Device writes are coherent in the simulated memory model and no
  // RDMA writes can be outstanding, so the flush is already complete.
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaDeviceGetByPCIBusId(int *device,
                                                       const char *pciBusId) {
  if (device == NULL || pciBusId == NULL)
    return g_last_cudaError = cudaErrorInvalidValue;
  // Canonical form: domain:bus:device.function (hex).  The simulator
  // exposes a single device and does not model a PCI topology, so a
  // well-formed address resolves to device 0.
  unsigned int domain, bus, dev, function;
  char tail;
  if (sscanf(pciBusId, "%x:%x:%x.%x%c", &domain, &bus, &dev, &function,
             &tail) != 4 ||
      bus > 0xff || dev > 0x1f || function > 7)
    return g_last_cudaError = cudaErrorInvalidValue;
  *device = 0;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaDeviceGetHostAtomicCapabilities(
    unsigned int *capabilities, const enum cudaAtomicOperation *operations,
    unsigned int count, int device) {
  return rem_atomic_capabilities(capabilities, (const int *)operations,
                                 count, device,
                                 "cudaDeviceGetHostAtomicCapabilities");
}

__host__ cudaError_t CUDARTAPI cudaDeviceGetNvSciSyncAttributes(
    void *nvSciSyncAttrList, int device, int flags) {
  (void)nvSciSyncAttrList;
  (void)flags;
  if (!rem_device_valid(device))
    return g_last_cudaError = cudaErrorInvalidDevice;
  return rem_fail(kRemNotSupported,
                  "cudaDeviceGetNvSciSyncAttributes is not supported "
                  "(no NvSciSync in the simulator)");
}

__host__ cudaError_t CUDARTAPI cudaDeviceGetP2PAtomicCapabilities(
    unsigned int *capabilities, const enum cudaAtomicOperation *operations,
    unsigned int count, int srcDevice, int dstDevice) {
  if (!rem_device_valid(dstDevice))
    return g_last_cudaError = cudaErrorInvalidDevice;
  return rem_atomic_capabilities(capabilities, (const int *)operations,
                                 count, srcDevice,
                                 "cudaDeviceGetP2PAtomicCapabilities");
}

__host__ cudaError_t CUDARTAPI cudaDeviceGetP2PAttribute(
    int *value, enum cudaDeviceP2PAttr attr, int srcDevice, int dstDevice) {
  if (value == NULL) return g_last_cudaError = cudaErrorInvalidValue;
  if (!rem_device_valid(srcDevice) || !rem_device_valid(dstDevice))
    return g_last_cudaError = cudaErrorInvalidDevice;
  switch ((int)attr) {
    case 1:  // cudaDevP2PAttrPerformanceRank
      *value = 0;
      break;
    case 2:  // cudaDevP2PAttrAccessSupported: same simulated device
      *value = 1;
      break;
    case 3:  // cudaDevP2PAttrNativeAtomicSupported
    case 4:  // cudaDevP2PAttrCudaArrayAccessSupported
    case 5:  // cudaDevP2PAttrOnlyPartialNativeAtomicSupported
      *value = 0;
      break;
    default:
      return g_last_cudaError = cudaErrorInvalidValue;
  }
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaDeviceGetTexture1DLinearMaxWidth(
    size_t *maxWidthInElements, const struct cudaChannelFormatDesc *fmtDesc,
    int device) {
  if (maxWidthInElements == NULL || fmtDesc == NULL)
    return g_last_cudaError = cudaErrorInvalidValue;
  if (!rem_device_valid(device))
    return g_last_cudaError = cudaErrorInvalidDevice;
  int bits = fmtDesc->x + fmtDesc->y + fmtDesc->z + fmtDesc->w;
  if (bits <= 0 || (bits % 8) != 0)
    return g_last_cudaError = cudaErrorInvalidValue;
  int width_bytes = 0;
  // cudaDevAttrMaxTexture1DLinearWidth == 69.
  cudaError_t error =
      cudaDeviceGetAttribute(&width_bytes, (enum cudaDeviceAttr)69, device);
  if (error != cudaSuccess) return g_last_cudaError = error;
  *maxWidthInElements = (size_t)width_bytes / (size_t)(bits / 8);
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGetDeviceFlags(unsigned int *flags) {
  if (flags == NULL) return g_last_cudaError = cudaErrorInvalidValue;
  // cudaDeviceMapHost is implicitly always on in this shim (see
  // cudaSetDeviceFlags); no other device flags are in effect.
  *flags = cudaDeviceMapHost;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaInitDevice(int device,
                                              unsigned int deviceFlags,
                                              unsigned int flags) {
  if (!rem_device_valid(device))
    return g_last_cudaError = cudaErrorInvalidDevice;
  // Only the scheduling/map-host device flags this shim accepts in
  // cudaSetDeviceFlags, and no init flags, are valid here.
  const unsigned int kKnownDeviceFlags =
      cudaDeviceScheduleAuto | cudaDeviceScheduleSpin |
      cudaDeviceScheduleYield | cudaDeviceScheduleBlockingSync |
      cudaDeviceMapHost | cudaDeviceLmemResizeToMax;
  if ((deviceFlags & ~kKnownDeviceFlags) != 0 || flags != 0)
    return g_last_cudaError = cudaErrorInvalidValue;
  return g_last_cudaError = cudaSuccess;
}

// ------------------------------------------------------------------
// Execution control remainder (runtime)
// ------------------------------------------------------------------

__host__ cudaError_t CUDARTAPI cudaFuncGetName(const char **name,
                                               const void *func) {
  if (name == NULL || func == NULL)
    return g_last_cudaError = cudaErrorInvalidValue;
  CUctx_st *context = GPGPUSim_Context(GPGPU_Context());
  if (context->has_sass_function((const char *)func)) {
    // Stable storage for the returned name.
    static thread_local std::string storage;
    storage = context->get_sass_kernel_name((const char *)func);
    *name = storage.c_str();
    return g_last_cudaError = cudaSuccess;
  }
  return rem_fail(cudaErrorInvalidDeviceFunction,
                  "cudaFuncGetName: no registered kernel name for the "
                  "given function");
}

__host__ cudaError_t CUDARTAPI cudaFuncGetParamInfo(const void *func,
                                                    size_t paramIndex,
                                                    size_t *paramOffset,
                                                    size_t *paramSize) {
  if (func == NULL || paramOffset == NULL || paramSize == NULL)
    return g_last_cudaError = cudaErrorInvalidValue;
  CUctx_st *context = GPGPUSim_Context(GPGPU_Context());
  function_info *entry = context->get_kernel((const char *)func);
  if (entry == NULL || paramIndex >= entry->num_args())
    return g_last_cudaError = cudaErrorInvalidValue;
  size_t offset = 0;
  for (size_t i = 0; i <= paramIndex; i++) {
    size_t size = entry->get_arg(i)->get_size_in_bytes();
    size_t align = size < 8 ? size : 8;
    if (align > 1) offset = (offset + align - 1) & ~(align - 1);
    if (i == paramIndex) {
      *paramOffset = offset;
      *paramSize = size;
    }
    offset += size;
  }
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaFuncSetSharedMemConfig(
    const void *func, enum cudaSharedMemConfig config) {
  if (func == NULL) return g_last_cudaError = cudaErrorInvalidValue;
  if ((int)config < 0 || (int)config > 3)
    return g_last_cudaError = cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(rem_registry().mutex);
  rem_registry().shared_mem_config[func] = (int)config;
  // The carve-out preference does not change the functional model;
  // it is recorded so the setting round-trips per function.
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGetFuncBySymbol(cudaFunction_t *functionPtr,
                                                   const void *symbolPtr) {
  if (functionPtr == NULL || symbolPtr == NULL)
    return g_last_cudaError = cudaErrorInvalidValue;
  // Kernel handles in this shim are the registered host-function
  // tokens themselves (same convention as cudaLibraryGetKernel).
  *functionPtr = (cudaFunction_t)symbolPtr;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGetKernel(cudaKernel_t *kernelPtr,
                                             const void *entryFuncAddr) {
  if (kernelPtr == NULL || entryFuncAddr == NULL)
    return g_last_cudaError = cudaErrorInvalidValue;
  *kernelPtr = (cudaKernel_t)entryFuncAddr;
  return g_last_cudaError = cudaSuccess;
}

// ------------------------------------------------------------------
// Occupancy remainder (runtime)
// ------------------------------------------------------------------

__host__ cudaError_t CUDARTAPI cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    int *numBlocks, const void *func, int blockSize,
    size_t dynamicSMemSize) {
  if (numBlocks == NULL || func == NULL || blockSize <= 0)
    return g_last_cudaError = cudaErrorInvalidValue;
  return cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
      numBlocks, func, blockSize, dynamicSMemSize, cudaOccupancyDefault);
}

__host__ cudaError_t CUDARTAPI cudaOccupancyAvailableDynamicSMemPerBlock(
    size_t *dynamicSmemSize, const void *func, int numBlocks,
    int blockSize) {
  if (dynamicSmemSize == NULL || func == NULL || numBlocks <= 0 ||
      blockSize <= 0)
    return g_last_cudaError = cudaErrorInvalidValue;
  struct cudaDeviceProp prop;
  cudaError_t error = cudaGetDeviceProperties(&prop, 0);
  if (error != cudaSuccess) return g_last_cudaError = error;
  struct cudaFuncAttributes attr = {};
  error = cudaFuncGetAttributes(&attr, (const char *)func);
  if (error != cudaSuccess) return g_last_cudaError = error;
  size_t per_block = prop.sharedMemPerMultiprocessor / (size_t)numBlocks;
  *dynamicSmemSize =
      per_block > attr.sharedSizeBytes ? per_block - attr.sharedSizeBytes : 0;
  return g_last_cudaError = cudaSuccess;
}

// ------------------------------------------------------------------
// Library management remainder (runtime + driver)
// ------------------------------------------------------------------

__host__ cudaError_t CUDARTAPI cudaLibraryLoadFromFile(
    cudaLibrary_t *library, const char *fileName,
    enum cudaJitOption *jitOptions, void **jitOptionsValues,
    unsigned int numJitOptions, enum cudaLibraryOption *libraryOptions,
    void **libraryOptionValues, unsigned int numLibraryOptions) {
  if (library == NULL || fileName == NULL)
    return g_last_cudaError = cudaErrorInvalidValue;
  FILE *file = fopen(fileName, "rb");
  if (file == NULL) return g_last_cudaError = cudaErrorFileNotFound;
  fclose(file);
  // Library loading resolves against the registered module image in
  // this shim, exactly as cudaLibraryLoadData does.
  return cudaLibraryLoadData(library, NULL, jitOptions, jitOptionsValues,
                             numJitOptions, libraryOptions,
                             libraryOptionValues, numLibraryOptions);
}

__host__ cudaError_t CUDARTAPI cudaLibraryGetGlobal(void **dptr,
                                                    size_t *bytes,
                                                    cudaLibrary_t library,
                                                    const char *name) {
  if (dptr == NULL || library == NULL || name == NULL)
    return g_last_cudaError = cudaErrorInvalidValue;
  CUresult result =
      cuModuleGetGlobal((CUdeviceptr *)dptr, bytes, (CUmodule)library, name);
  return g_last_cudaError = (cudaError_t)(int)result;
}

__host__ cudaError_t CUDARTAPI cudaLibraryGetManaged(void **dptr,
                                                     size_t *bytes,
                                                     cudaLibrary_t library,
                                                     const char *name) {
  (void)dptr;
  (void)bytes;
  (void)library;
  (void)name;
  return rem_fail(kRemNotSupported,
                  "cudaLibraryGetManaged is not supported (no managed "
                  "library symbols in the simulator)");
}

__host__ cudaError_t CUDARTAPI cudaLibraryGetUnifiedFunction(
    void **fptr, cudaLibrary_t library, const char *symbol) {
  (void)fptr;
  (void)library;
  (void)symbol;
  return rem_fail(kRemNotSupported,
                  "cudaLibraryGetUnifiedFunction is not supported (no "
                  "unified host/device functions in the simulator)");
}

__host__ cudaError_t CUDARTAPI cudaLibraryEnumerateKernels(
    cudaKernel_t *kernels, unsigned int numKernels, cudaLibrary_t lib) {
  (void)kernels;
  (void)numKernels;
  (void)lib;
  return rem_fail(kRemNotSupported,
                  "cudaLibraryEnumerateKernels is not supported "
                  "(library kernel enumeration is not modeled)");
}

__host__ cudaError_t CUDARTAPI cudaLibraryGetKernelCount(
    unsigned int *count, cudaLibrary_t lib) {
  (void)count;
  (void)lib;
  return rem_fail(kRemNotSupported,
                  "cudaLibraryGetKernelCount is not supported "
                  "(library kernel enumeration is not modeled)");
}

CUresult CUDAAPI cuLibraryGetManaged(CUdeviceptr *dptr, size_t *bytes,
                                     CUlibrary library, const char *name) {
  return (CUresult)(int)cudaLibraryGetManaged(
      (void **)dptr, bytes, (cudaLibrary_t)library, name);
}

CUresult CUDAAPI cuLibraryGetUnifiedFunction(void **fptr, CUlibrary library,
                                             const char *symbol) {
  return (CUresult)(int)cudaLibraryGetUnifiedFunction(
      fptr, (cudaLibrary_t)library, symbol);
}

// ------------------------------------------------------------------
// Driver device/context remainder
// ------------------------------------------------------------------

CUresult CUDAAPI cuDeviceGetExecAffinitySupport(int *pi,
                                                CUexecAffinityType type,
                                                CUdevice dev) {
  if (pi == NULL) return CUDA_ERROR_INVALID_VALUE;
  if (!rem_device_valid(dev)) return CUDA_ERROR_INVALID_DEVICE;
  if ((int)type != 0) return CUDA_ERROR_INVALID_VALUE;
  *pi = 0;  // execution-affinity (SM-limited) contexts not modeled
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetExecAffinity(CUexecAffinityParam *pExecAffinity,
                                      CUexecAffinityType type) {
  (void)pExecAffinity;
  (void)type;
  printf("GPGPU-Sim PTX: cuCtxGetExecAffinity is not supported "
         "(execution-affinity contexts are not modeled)\n");
  fflush(stdout);
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuDeviceGetHostAtomicCapabilities(
    unsigned int *capabilities, const CUatomicOperation *operations,
    unsigned int count, CUdevice dev) {
  return (CUresult)(int)rem_atomic_capabilities(
      capabilities, (const int *)operations, count, dev,
      "cuDeviceGetHostAtomicCapabilities");
}

CUresult CUDAAPI cuDeviceGetP2PAtomicCapabilities(
    unsigned int *capabilities, const CUatomicOperation *operations,
    unsigned int count, CUdevice srcDevice, CUdevice dstDevice) {
  return (CUresult)(int)cudaDeviceGetP2PAtomicCapabilities(
      capabilities, (const enum cudaAtomicOperation *)operations, count,
      srcDevice, dstDevice);
}

CUresult CUDAAPI cuDeviceGetNvSciSyncAttributes(void *nvSciSyncAttrList,
                                                CUdevice dev, int flags) {
  return (CUresult)(int)cudaDeviceGetNvSciSyncAttributes(nvSciSyncAttrList,
                                                         dev, flags);
}

CUresult CUDAAPI cuGreenCtxGetId(CUgreenCtx greenCtx,
                                 unsigned long long *greenCtxId) {
  if (greenCtx == NULL || greenCtxId == NULL)
    return CUDA_ERROR_INVALID_VALUE;
  std::lock_guard<std::mutex> lock(rem_registry().mutex);
  auto &ids = rem_registry().green_ctx_ids;
  auto it = ids.find((const void *)greenCtx);
  if (it == ids.end())
    it = ids.emplace((const void *)greenCtx,
                     rem_registry().next_green_ctx_id++)
             .first;
  *greenCtxId = it->second;
  return CUDA_SUCCESS;
}

}  // extern "C"
