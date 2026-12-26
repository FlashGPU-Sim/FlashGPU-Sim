// Stream-ordered memory pool runtime remainder:
// cudaMemGetDefaultMemPool, cudaMemGetMemPool, cudaMemSetMemPool,
// cudaMemPoolGetAccess, cudaMemPoolExportToShareableHandle,
// cudaMemPoolImportFromShareableHandle, cudaMemPoolExportPointer,
// cudaMemPoolImportPointer.
//
// Pool handles are opaque tokens; per-pool state (access flags per
// location, identity for shareable handles) lives in a registry
// keyed by the handle value, so handles minted by other pool entry
// points are accepted without dereferencing them.  The default pool
// for a location and the pool currently set for a location are
// tracked per (location type, id, allocation type).
//
// Shareable handles: POSIX fd export writes a small descriptor
// (magic + pool identity) to a memfd; importing it in this process
// returns the same pool, importing an unknown identity creates a
// tracked imported pool.  Pointer export encodes the pointer and a
// checksum in cudaMemPoolPtrExportData; import validates the
// encoding and returns the same device pointer (allocations are in
// one simulated address space).

#include <fcntl.h>
#include <mutex>
#include <tuple>
#include <sys/mman.h>
#include <unistd.h>

namespace {

struct FlashMemPoolState {
  unsigned long long identity = 0;
  // (location type, id) -> cudaMemAccessFlags
  std::map<std::pair<int, int>, int> access;
};

struct FlashMemPools {
  std::mutex mutex;
  std::map<void *, FlashMemPoolState> pools;
  // (location type, id, alloc type) -> pool handle
  std::map<std::tuple<int, int, int>, void *> current;
  unsigned long long next_identity = 1;
  char default_token = 0;
};

FlashMemPools &flash_mem_pools() {
  static FlashMemPools pools;
  return pools;
}

FlashMemPoolState &flash_mem_pool_state(void *pool) {
  FlashMemPools &pools = flash_mem_pools();
  auto it = pools.pools.find(pool);
  if (it == pools.pools.end()) {
    FlashMemPoolState state;
    state.identity = pools.next_identity++;
    it = pools.pools.emplace(pool, state).first;
  }
  return it->second;
}

bool flash_mem_location_valid(const struct cudaMemLocation *location,
                              enum cudaMemAllocationType type) {
  if (location == NULL) return false;
  if (type != cudaMemAllocationTypePinned) return false;
  switch (location->type) {
    case cudaMemLocationTypeDevice:
      return location->id == 0;
    case cudaMemLocationTypeHost:
    case cudaMemLocationTypeHostNumaCurrent:
      return true;
    case cudaMemLocationTypeHostNuma:
      return location->id >= 0;
    default:
      return false;
  }
}

void *flash_mem_default_pool() {
  return (void *)&flash_mem_pools().default_token;
}

struct FlashMemPoolShareable {
  unsigned long long magic;  // 'FLSHMP01'
  unsigned long long identity;
};
const unsigned long long kFlashMemPoolMagic = 0x464c53484d503031ULL;

struct FlashMemPoolPtrData {
  unsigned long long magic;  // 'FLSHPP01'
  unsigned long long ptr;
  unsigned long long check;
};
const unsigned long long kFlashMemPoolPtrMagic = 0x464c534850503031ULL;

}  // namespace

extern "C" {

cudaError_t CUDARTAPI cudaMemGetDefaultMemPool(
    cudaMemPool_t *memPool, struct cudaMemLocation *location,
    enum cudaMemAllocationType type) {
  if (memPool == NULL ||
      !flash_mem_location_valid(location, type)) {
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  std::lock_guard<std::mutex> lock(flash_mem_pools().mutex);
  void *pool = flash_mem_default_pool();
  flash_mem_pool_state(pool);
  *memPool = (cudaMemPool_t)pool;
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemGetMemPool(cudaMemPool_t *memPool,
                                        struct cudaMemLocation *location,
                                        enum cudaMemAllocationType type) {
  if (memPool == NULL || !flash_mem_location_valid(location, type)) {
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  FlashMemPools &pools = flash_mem_pools();
  std::lock_guard<std::mutex> lock(pools.mutex);
  auto key = std::make_tuple((int)location->type, location->id, (int)type);
  auto it = pools.current.find(key);
  void *pool = it == pools.current.end() ? flash_mem_default_pool()
                                         : it->second;
  flash_mem_pool_state(pool);
  *memPool = (cudaMemPool_t)pool;
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemSetMemPool(struct cudaMemLocation *location,
                                        enum cudaMemAllocationType type,
                                        cudaMemPool_t memPool) {
  if (memPool == NULL || !flash_mem_location_valid(location, type)) {
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  FlashMemPools &pools = flash_mem_pools();
  std::lock_guard<std::mutex> lock(pools.mutex);
  flash_mem_pool_state((void *)memPool);
  auto key = std::make_tuple((int)location->type, location->id, (int)type);
  pools.current[key] = (void *)memPool;
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemPoolGetAccess(enum cudaMemAccessFlags *flags,
                                           cudaMemPool_t memPool,
                                           struct cudaMemLocation *location) {
  if (flags == NULL || memPool == NULL || location == NULL) {
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  std::lock_guard<std::mutex> lock(flash_mem_pools().mutex);
  FlashMemPoolState &state = flash_mem_pool_state((void *)memPool);
  auto it = state.access.find({(int)location->type, location->id});
  if (it != state.access.end()) {
    *flags = (enum cudaMemAccessFlags)it->second;
  } else if (location->type == cudaMemLocationTypeDevice &&
             location->id == 0) {
    *flags = cudaMemAccessFlagsProtReadWrite;
  } else {
    *flags = cudaMemAccessFlagsProtNone;
  }
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemPoolExportToShareableHandle(
    void *shareableHandle, cudaMemPool_t memPool,
    enum cudaMemAllocationHandleType handleType, unsigned long long flags) {
  if (shareableHandle == NULL || memPool == NULL || flags != 0) {
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  if (handleType != cudaMemHandleTypePosixFileDescriptor) {
    return g_last_cudaError = cudaErrorNotSupported;
  }
  FlashMemPoolShareable descriptor;
  descriptor.magic = kFlashMemPoolMagic;
  {
    std::lock_guard<std::mutex> lock(flash_mem_pools().mutex);
    descriptor.identity = flash_mem_pool_state((void *)memPool).identity;
  }
  int fd = memfd_create("flash-mempool", 0);
  if (fd < 0) return g_last_cudaError = cudaErrorOperatingSystem;
  if (write(fd, &descriptor, sizeof(descriptor)) !=
      (ssize_t)sizeof(descriptor)) {
    close(fd);
    return g_last_cudaError = cudaErrorOperatingSystem;
  }
  *(int *)shareableHandle = fd;
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemPoolImportFromShareableHandle(
    cudaMemPool_t *memPool, void *shareableHandle,
    enum cudaMemAllocationHandleType handleType, unsigned long long flags) {
  if (memPool == NULL || shareableHandle == NULL || flags != 0) {
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  if (handleType != cudaMemHandleTypePosixFileDescriptor) {
    return g_last_cudaError = cudaErrorNotSupported;
  }
  int fd = *(int *)shareableHandle;
  if (fd < 0) return g_last_cudaError = cudaErrorInvalidValue;
  FlashMemPoolShareable descriptor;
  if (pread(fd, &descriptor, sizeof(descriptor), 0) !=
          (ssize_t)sizeof(descriptor) ||
      descriptor.magic != kFlashMemPoolMagic) {
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  FlashMemPools &pools = flash_mem_pools();
  std::lock_guard<std::mutex> lock(pools.mutex);
  for (auto &entry : pools.pools) {
    if (entry.second.identity == descriptor.identity) {
      *memPool = (cudaMemPool_t)entry.first;
      return g_last_cudaError = cudaSuccess;
    }
  }
  // Unknown identity (exported by another process): track an
  // imported pool carrying that identity.
  void *pool = (void *)new char;
  FlashMemPoolState state;
  state.identity = descriptor.identity;
  pools.pools[pool] = state;
  *memPool = (cudaMemPool_t)pool;
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemPoolExportPointer(
    struct cudaMemPoolPtrExportData *exportData, void *ptr) {
  if (exportData == NULL || ptr == NULL) {
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  FlashMemPoolPtrData data;
  data.magic = kFlashMemPoolPtrMagic;
  data.ptr = (unsigned long long)(uintptr_t)ptr;
  data.check = data.magic ^ data.ptr;
  static_assert(sizeof(data) <= sizeof(exportData->reserved),
                "export data must fit cudaMemPoolPtrExportData");
  memset(exportData, 0, sizeof(*exportData));
  memcpy(exportData, &data, sizeof(data));
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemPoolImportPointer(
    void **ptr, cudaMemPool_t memPool,
    struct cudaMemPoolPtrExportData *exportData) {
  if (ptr == NULL || memPool == NULL || exportData == NULL) {
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  FlashMemPoolPtrData data;
  memcpy(&data, exportData, sizeof(data));
  if (data.magic != kFlashMemPoolPtrMagic ||
      data.check != (data.magic ^ data.ptr) || data.ptr == 0) {
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  {
    std::lock_guard<std::mutex> lock(flash_mem_pools().mutex);
    flash_mem_pool_state((void *)memPool);
  }
  *ptr = (void *)(uintptr_t)data.ptr;
  return g_last_cudaError = cudaSuccess;
}

}  // extern "C"
