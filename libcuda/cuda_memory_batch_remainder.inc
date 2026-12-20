// Memory batch / prefetch / discard / peer / driver-mempool remainder.
//
// Batch copies execute as stream-ordered sequences of the existing
// single-copy entry points.  Prefetch/discard batches validate their
// arguments and complete as no-ops: managed memory lives on the
// single simulated device, and discarded contents are undefined by
// contract.  Hardware batch decompression and sparse-array mapping
// are not modeled and fail closed by name.  The driver mempool
// entry points keep their own pool registry (default/current pool
// per location, shareable-handle and pointer export encodings
// matching the runtime spellings).

#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <sys/mman.h>
#include <tuple>
#include <unistd.h>

namespace {

const cudaError_t kMemNotSupported = (cudaError_t)801;

cudaError_t mem_fail(cudaError_t error, const char *what) {
  printf("GPGPU-Sim PTX: %s (error %d)\n", what, (int)error);
  fflush(stdout);
  return g_last_cudaError = error;
}

bool mem_batch_valid(const void *const *ptrs, const size_t *sizes,
                     size_t count) {
  if (count > 0 && (ptrs == NULL || sizes == NULL)) return false;
  for (size_t i = 0; i < count; i++)
    if (sizes[i] > 0 && ptrs[i] == NULL) return false;
  return true;
}

cudaError_t mem_prefetch_batch(void *const *dptrs, const size_t *sizes,
                               size_t count, const void *prefetchLocs,
                               const size_t *prefetchLocIdxs,
                               size_t numPrefetchLocs,
                               unsigned long long flags, const char *name) {
  (void)prefetchLocs;
  if (!mem_batch_valid(dptrs, sizes, count) || flags != 0)
    return g_last_cudaError = cudaErrorInvalidValue;
  if (numPrefetchLocs > 0 && prefetchLocIdxs == NULL)
    return g_last_cudaError = cudaErrorInvalidValue;
  for (size_t i = 0; i < numPrefetchLocs; i++)
    if (prefetchLocIdxs[i] > count)
      return g_last_cudaError = cudaErrorInvalidValue;
  (void)name;  // already resident on the single simulated device
  return g_last_cudaError = cudaSuccess;
}

struct DrvMemPools {
  std::mutex mutex;
  std::map<void *, unsigned long long> identities;
  std::map<std::tuple<int, int, int>, void *> current;
  unsigned long long next_identity = 1;
  char default_token;
};
DrvMemPools &drv_mem_pools() {
  static DrvMemPools pools;
  return pools;
}
unsigned long long drv_pool_identity(void *pool) {
  DrvMemPools &pools = drv_mem_pools();
  auto it = pools.identities.find(pool);
  if (it == pools.identities.end())
    it = pools.identities.emplace(pool, pools.next_identity++).first;
  return it->second;
}
bool drv_location_valid(const CUmemLocation *location,
                        CUmemAllocationType type) {
  if (location == NULL || (int)type != 1) return false;  // pinned only
  switch ((int)location->type) {
    case 1:  // CU_MEM_LOCATION_TYPE_DEVICE
      return location->id == 0;
    case 2:  // host
    case 4:  // host NUMA current
      return true;
    case 3:  // host NUMA
      return location->id >= 0;
    default:
      return false;
  }
}
struct DrvShareable {
  unsigned long long magic;
  unsigned long long identity;
};
const unsigned long long kDrvPoolMagic = 0x464c53484d503031ULL;
struct DrvPtrData {
  unsigned long long magic;
  unsigned long long ptr;
  unsigned long long check;
};
const unsigned long long kDrvPtrMagic = 0x464c534850503031ULL;

}  // namespace

extern "C" {

// ------------------------------------------------------------------
// Runtime batch copies / peer 3D
// ------------------------------------------------------------------

__host__ cudaError_t CUDARTAPI cudaMemcpyBatchAsync(
    void *const *dsts, const void *const *srcs, const size_t *sizes,
    size_t count, struct cudaMemcpyAttributes *attrs, size_t *attrsIdxs,
    size_t numAttrs, cudaStream_t stream) {
  (void)attrs;
  if (count > 0 && (dsts == NULL || srcs == NULL || sizes == NULL))
    return g_last_cudaError = cudaErrorInvalidValue;
  if (numAttrs > 0 && attrsIdxs == NULL)
    return g_last_cudaError = cudaErrorInvalidValue;
  for (size_t i = 0; i < count; i++) {
    if (sizes[i] == 0) continue;
    if (dsts[i] == NULL || srcs[i] == NULL)
      return g_last_cudaError = cudaErrorInvalidValue;
    cudaError_t error = cudaMemcpyAsync(dsts[i], srcs[i], sizes[i],
                                        cudaMemcpyDeviceToDevice, stream);
    if (error != cudaSuccess) return g_last_cudaError = error;
  }
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMemcpy3DBatchAsync(
    size_t numOps, struct cudaMemcpy3DBatchOp *opList,
    unsigned long long flags, cudaStream_t stream) {
  if ((numOps > 0 && opList == NULL) || flags != 0)
    return g_last_cudaError = cudaErrorInvalidValue;
  for (size_t i = 0; i < numOps; i++) {
    struct cudaMemcpy3DBatchOp &op = opList[i];
    struct cudaMemcpy3DParms parms = {};
    parms.extent = op.extent;
    parms.kind = cudaMemcpyDeviceToDevice;
    if ((int)op.src.type == 1) {  // pointer operand
      parms.srcPtr.ptr = op.src.op.ptr.ptr;
      parms.srcPtr.pitch = op.src.op.ptr.rowLength;
      parms.srcPtr.xsize = op.src.op.ptr.rowLength;
      parms.srcPtr.ysize = op.src.op.ptr.layerHeight;
    } else if ((int)op.src.type == 2) {  // array operand
      parms.srcArray = op.src.op.array.array;
      parms.srcPos.x = op.src.op.array.offset.x;
      parms.srcPos.y = op.src.op.array.offset.y;
      parms.srcPos.z = op.src.op.array.offset.z;
    } else {
      return g_last_cudaError = cudaErrorInvalidValue;
    }
    if ((int)op.dst.type == 1) {
      parms.dstPtr.ptr = op.dst.op.ptr.ptr;
      parms.dstPtr.pitch = op.dst.op.ptr.rowLength;
      parms.dstPtr.xsize = op.dst.op.ptr.rowLength;
      parms.dstPtr.ysize = op.dst.op.ptr.layerHeight;
    } else if ((int)op.dst.type == 2) {
      parms.dstArray = op.dst.op.array.array;
      parms.dstPos.x = op.dst.op.array.offset.x;
      parms.dstPos.y = op.dst.op.array.offset.y;
      parms.dstPos.z = op.dst.op.array.offset.z;
    } else {
      return g_last_cudaError = cudaErrorInvalidValue;
    }
    cudaError_t error = cudaMemcpy3DAsync(&parms, stream);
    if (error != cudaSuccess) return g_last_cudaError = error;
  }
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMemcpy3DPeerAsync(
    const struct cudaMemcpy3DPeerParms *p, cudaStream_t stream) {
  if (p == NULL) return g_last_cudaError = cudaErrorInvalidValue;
  if (p->srcDevice != 0 || p->dstDevice != 0)
    return mem_fail(kMemNotSupported,
                    "cudaMemcpy3DPeerAsync across devices is not "
                    "supported (single simulated device)");
  struct cudaMemcpy3DParms parms = {};
  parms.srcArray = p->srcArray;
  parms.srcPos = p->srcPos;
  parms.srcPtr = p->srcPtr;
  parms.dstArray = p->dstArray;
  parms.dstPos = p->dstPos;
  parms.dstPtr = p->dstPtr;
  parms.extent = p->extent;
  parms.kind = cudaMemcpyDeviceToDevice;
  return cudaMemcpy3DAsync(&parms, stream);
}

__host__ cudaError_t CUDARTAPI cudaMemcpy3DPeer(
    const struct cudaMemcpy3DPeerParms *p) {
  cudaError_t error = cudaMemcpy3DPeerAsync(p, (cudaStream_t)0);
  if (error != cudaSuccess) return g_last_cudaError = error;
  return cudaStreamSynchronize((cudaStream_t)0);
}

// ------------------------------------------------------------------
// Runtime prefetch/discard batches, host flags, mipmapped queries
// ------------------------------------------------------------------

__host__ cudaError_t CUDARTAPI cudaMemPrefetchBatchAsync(
    void **dptrs, size_t *sizes, size_t count,
    struct cudaMemLocation *prefetchLocs, size_t *prefetchLocIdxs,
    size_t numPrefetchLocs, unsigned long long flags, cudaStream_t stream) {
  (void)stream;
  return mem_prefetch_batch(dptrs, sizes, count, prefetchLocs,
                            prefetchLocIdxs, numPrefetchLocs, flags,
                            "cudaMemPrefetchBatchAsync");
}

__host__ cudaError_t CUDARTAPI cudaMemDiscardBatchAsync(
    void **dptrs, size_t *sizes, size_t count, unsigned long long flags,
    cudaStream_t stream) {
  (void)stream;
  if (!mem_batch_valid(dptrs, sizes, count) || flags != 0)
    return g_last_cudaError = cudaErrorInvalidValue;
  // Discarded contents are undefined; no data movement is required.
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMemDiscardAndPrefetchBatchAsync(
    void **dptrs, size_t *sizes, size_t count,
    struct cudaMemLocation *prefetchLocs, size_t *prefetchLocIdxs,
    size_t numPrefetchLocs, unsigned long long flags, cudaStream_t stream) {
  (void)stream;
  return mem_prefetch_batch(dptrs, sizes, count, prefetchLocs,
                            prefetchLocIdxs, numPrefetchLocs, flags,
                            "cudaMemDiscardAndPrefetchBatchAsync");
}

__host__ cudaError_t CUDARTAPI cudaHostGetFlags(unsigned int *pFlags,
                                                void *pHost) {
  if (pFlags == NULL || pHost == NULL)
    return g_last_cudaError = cudaErrorInvalidValue;
  gpgpu_context *ctx = GPGPU_Context();
  if (ctx->api->pinned_memory_size.find(pHost) ==
      ctx->api->pinned_memory_size.end())
    return g_last_cudaError = cudaErrorInvalidValue;
  *pFlags = cudaHostRegisterDefault;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMipmappedArrayGetSparseProperties(
    struct cudaArraySparseProperties *sparseProperties,
    cudaMipmappedArray_t mipmap) {
  if (sparseProperties == NULL || mipmap == NULL)
    return g_last_cudaError = cudaErrorInvalidValue;
  // Mipmapped arrays in this simulator are densely allocated.
  memset(sparseProperties, 0, sizeof(*sparseProperties));
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMipmappedArrayGetMemoryRequirements(
    struct cudaArrayMemoryRequirements *memoryRequirements,
    cudaMipmappedArray_t mipmap, int device) {
  if (memoryRequirements == NULL || mipmap == NULL)
    return g_last_cudaError = cudaErrorInvalidValue;
  if (device != 0) return g_last_cudaError = cudaErrorInvalidDevice;
  memset(memoryRequirements, 0, sizeof(*memoryRequirements));
  return g_last_cudaError = cudaSuccess;
}

// ------------------------------------------------------------------
// Driver batch copies / prefetch / discard / decompress / map
// ------------------------------------------------------------------

CUresult CUDAAPI cuMemcpyBatchAsync(CUdeviceptr *dsts, CUdeviceptr *srcs,
                                    size_t *sizes, size_t count,
                                    CUmemcpyAttributes *attrs,
                                    size_t *attrsIdxs, size_t numAttrs,
                                    CUstream hStream) {
  return (CUresult)(int)cudaMemcpyBatchAsync(
      (void *const *)dsts, (const void *const *)srcs, sizes, count,
      (struct cudaMemcpyAttributes *)attrs, attrsIdxs, numAttrs,
      (cudaStream_t)hStream);
}

CUresult CUDAAPI cuMemcpy3DBatchAsync(size_t numOps,
                                      CUDA_MEMCPY3D_BATCH_OP *opList,
                                      unsigned long long flags,
                                      CUstream hStream) {
  // The driver and runtime batch-op layouts are field-identical.
  return (CUresult)(int)cudaMemcpy3DBatchAsync(
      numOps, (struct cudaMemcpy3DBatchOp *)opList, flags,
      (cudaStream_t)hStream);
}

CUresult CUDAAPI cuMemPrefetchBatchAsync(CUdeviceptr *dptrs, size_t *sizes,
                                         size_t count,
                                         CUmemLocation *prefetchLocs,
                                         size_t *prefetchLocIdxs,
                                         size_t numPrefetchLocs,
                                         unsigned long long flags,
                                         CUstream hStream) {
  (void)hStream;
  return (CUresult)(int)mem_prefetch_batch(
      (void *const *)dptrs, sizes, count, prefetchLocs, prefetchLocIdxs,
      numPrefetchLocs, flags, "cuMemPrefetchBatchAsync");
}

CUresult CUDAAPI cuMemDiscardBatchAsync(CUdeviceptr *dptrs, size_t *sizes,
                                        size_t count,
                                        unsigned long long flags,
                                        CUstream hStream) {
  return (CUresult)(int)cudaMemDiscardBatchAsync(
      (void **)dptrs, sizes, count, flags, (cudaStream_t)hStream);
}

CUresult CUDAAPI cuMemDiscardAndPrefetchBatchAsync(
    CUdeviceptr *dptrs, size_t *sizes, size_t count,
    CUmemLocation *prefetchLocs, size_t *prefetchLocIdxs,
    size_t numPrefetchLocs, unsigned long long flags, CUstream hStream) {
  (void)hStream;
  return (CUresult)(int)mem_prefetch_batch(
      (void *const *)dptrs, sizes, count, prefetchLocs, prefetchLocIdxs,
      numPrefetchLocs, flags, "cuMemDiscardAndPrefetchBatchAsync");
}

CUresult CUDAAPI cuMemBatchDecompressAsync(CUmemDecompressParams *paramsArray,
                                           size_t count, unsigned int flags,
                                           size_t *errorIndex,
                                           CUstream stream) {
  (void)paramsArray;
  (void)flags;
  (void)stream;
  if (errorIndex != NULL) *errorIndex = 0;
  if (count == 0) return CUDA_SUCCESS;
  printf("GPGPU-Sim PTX: cuMemBatchDecompressAsync is not supported "
         "(no hardware decompression in the simulator)\n");
  fflush(stdout);
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuMemMapArrayAsync(CUarrayMapInfo *mapInfoList,
                                    unsigned int count, CUstream hStream) {
  (void)mapInfoList;
  (void)hStream;
  if (count == 0) return CUDA_SUCCESS;
  printf("GPGPU-Sim PTX: cuMemMapArrayAsync is not supported "
         "(sparse array mapping is not modeled)\n");
  fflush(stdout);
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuMipmappedArrayGetSparseProperties(
    CUDA_ARRAY_SPARSE_PROPERTIES *sparseProperties,
    CUmipmappedArray mipmap) {
  return (CUresult)(int)cudaMipmappedArrayGetSparseProperties(
      (struct cudaArraySparseProperties *)sparseProperties,
      (cudaMipmappedArray_t)mipmap);
}

CUresult CUDAAPI cuMipmappedArrayGetMemoryRequirements(
    CUDA_ARRAY_MEMORY_REQUIREMENTS *memoryRequirements,
    CUmipmappedArray mipmap, CUdevice device) {
  return (CUresult)(int)cudaMipmappedArrayGetMemoryRequirements(
      (struct cudaArrayMemoryRequirements *)memoryRequirements,
      (cudaMipmappedArray_t)mipmap, device);
}

// ------------------------------------------------------------------
// Driver stream-ordered memory pool remainder
// ------------------------------------------------------------------

CUresult CUDAAPI cuMemGetDefaultMemPool(CUmemoryPool *pool_out,
                                        CUmemLocation *location,
                                        CUmemAllocationType type) {
  if (pool_out == NULL || !drv_location_valid(location, type))
    return CUDA_ERROR_INVALID_VALUE;
  std::lock_guard<std::mutex> lock(drv_mem_pools().mutex);
  void *pool = (void *)&drv_mem_pools().default_token;
  drv_pool_identity(pool);
  *pool_out = (CUmemoryPool)pool;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemGetMemPool(CUmemoryPool *pool, CUmemLocation *location,
                                 CUmemAllocationType type) {
  if (pool == NULL || !drv_location_valid(location, type))
    return CUDA_ERROR_INVALID_VALUE;
  DrvMemPools &pools = drv_mem_pools();
  std::lock_guard<std::mutex> lock(pools.mutex);
  auto key = std::make_tuple((int)location->type, location->id, (int)type);
  auto it = pools.current.find(key);
  void *result = it == pools.current.end()
                     ? (void *)&pools.default_token
                     : it->second;
  drv_pool_identity(result);
  *pool = (CUmemoryPool)result;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemSetMemPool(CUmemLocation *location,
                                 CUmemAllocationType type,
                                 CUmemoryPool pool) {
  if (pool == NULL || !drv_location_valid(location, type))
    return CUDA_ERROR_INVALID_VALUE;
  DrvMemPools &pools = drv_mem_pools();
  std::lock_guard<std::mutex> lock(pools.mutex);
  drv_pool_identity((void *)pool);
  auto key = std::make_tuple((int)location->type, location->id, (int)type);
  pools.current[key] = (void *)pool;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemPoolExportToShareableHandle(
    void *handle_out, CUmemoryPool pool,
    CUmemAllocationHandleType handleType, unsigned long long flags) {
  if (handle_out == NULL || pool == NULL || flags != 0)
    return CUDA_ERROR_INVALID_VALUE;
  if ((int)handleType != 1)  // CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    return CUDA_ERROR_NOT_SUPPORTED;
  DrvShareable descriptor;
  descriptor.magic = kDrvPoolMagic;
  {
    std::lock_guard<std::mutex> lock(drv_mem_pools().mutex);
    descriptor.identity = drv_pool_identity((void *)pool);
  }
  int fd = memfd_create("flash-mempool", 0);
  if (fd < 0) return CUDA_ERROR_OPERATING_SYSTEM;
  if (write(fd, &descriptor, sizeof(descriptor)) !=
      (ssize_t)sizeof(descriptor)) {
    close(fd);
    return CUDA_ERROR_OPERATING_SYSTEM;
  }
  *(int *)handle_out = fd;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemPoolImportFromShareableHandle(
    CUmemoryPool *pool_out, void *handle,
    CUmemAllocationHandleType handleType, unsigned long long flags) {
  if (pool_out == NULL || handle == NULL || flags != 0)
    return CUDA_ERROR_INVALID_VALUE;
  if ((int)handleType != 1) return CUDA_ERROR_NOT_SUPPORTED;
  int fd = *(int *)handle;
  if (fd < 0) return CUDA_ERROR_INVALID_VALUE;
  DrvShareable descriptor;
  if (pread(fd, &descriptor, sizeof(descriptor), 0) !=
          (ssize_t)sizeof(descriptor) ||
      descriptor.magic != kDrvPoolMagic)
    return CUDA_ERROR_INVALID_VALUE;
  DrvMemPools &pools = drv_mem_pools();
  std::lock_guard<std::mutex> lock(pools.mutex);
  for (auto &entry : pools.identities) {
    if (entry.second == descriptor.identity) {
      *pool_out = (CUmemoryPool)entry.first;
      return CUDA_SUCCESS;
    }
  }
  void *pool = (void *)new char;
  pools.identities[pool] = descriptor.identity;
  *pool_out = (CUmemoryPool)pool;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemPoolExportPointer(CUmemPoolPtrExportData *shareData_out,
                                        CUdeviceptr ptr) {
  if (shareData_out == NULL || ptr == 0) return CUDA_ERROR_INVALID_VALUE;
  DrvPtrData data;
  data.magic = kDrvPtrMagic;
  data.ptr = (unsigned long long)ptr;
  data.check = data.magic ^ data.ptr;
  static_assert(sizeof(data) <= sizeof(shareData_out->reserved),
                "export data must fit CUmemPoolPtrExportData");
  memset(shareData_out, 0, sizeof(*shareData_out));
  memcpy(shareData_out, &data, sizeof(data));
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemPoolImportPointer(CUdeviceptr *ptr_out,
                                        CUmemoryPool pool,
                                        CUmemPoolPtrExportData *shareData) {
  if (ptr_out == NULL || pool == NULL || shareData == NULL)
    return CUDA_ERROR_INVALID_VALUE;
  DrvPtrData data;
  memcpy(&data, shareData, sizeof(data));
  if (data.magic != kDrvPtrMagic || data.check != (data.magic ^ data.ptr))
    return CUDA_ERROR_INVALID_VALUE;
  *ptr_out = (CUdeviceptr)data.ptr;
  return CUDA_SUCCESS;
}

}  // extern "C"
