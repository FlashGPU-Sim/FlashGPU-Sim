// External memory / external semaphore runtime API:
// cudaImportExternalMemory, cudaExternalMemoryGetMappedBuffer,
// cudaExternalMemoryGetMappedMipmappedArray, cudaDestroyExternalMemory,
// cudaImportExternalSemaphore, cudaSignalExternalSemaphoresAsync,
// cudaWaitExternalSemaphoresAsync, cudaDestroyExternalSemaphore.
//
// Model (POSIX opaque-fd handles, the only handle type a headless
// simulator can honour; Win32/NvSci types fail closed with
// cudaErrorNotSupported):
//  - Imported memory is mmap'ed from a duplicated fd and backed by a
//    device allocation.  Contents are copied in at import and copied
//    back to the mapping at destroy, so data written through the
//    mapped buffer is visible to the fd owner after destroy, and the
//    fd owner's initial contents are visible through the buffer.
//  - Imported semaphores wrap a duplicated eventfd-style fd.
//    Signalling writes the fence value (1 for opaque-fd semaphores),
//    waiting reads it.  The simulator executes synchronously, so the
//    Async forms perform the operation before returning; stream
//    ordering with queued kernels is therefore conservative.
//  - Mipmapped-array mapping validates and records the descriptor;
//    the base library has no mipmapped-array materialisation to hand
//    back, so the returned handle is an opaque tracked object and
//    must only be released through cudaDestroyExternalMemory's
//    counterpart lifetime (it is freed with the external memory).

#include <fcntl.h>
#include <mutex>
#include <sys/mman.h>
#include <unistd.h>

namespace {

struct FlashExternalMemory {
  int fd = -1;
  void *mapping = NULL;
  size_t size = 0;
  void *dev_ptr = NULL;
  struct FlashExternalMipmap {
    unsigned long long offset;
    unsigned int num_levels;
  };
  std::vector<FlashExternalMipmap *> mipmaps;
};

struct FlashExternalSemaphore {
  int fd = -1;
  int type = 0;  // cudaExternalSemaphoreHandleType
};

struct FlashExternalState {
  std::mutex mutex;
  std::set<FlashExternalMemory *> memories;
  std::set<FlashExternalSemaphore *> semaphores;
};

FlashExternalState &flash_external_state() {
  static FlashExternalState state;
  return state;
}

cudaError_t flash_external_fail(cudaError_t error) {
  return g_last_cudaError = error;
}


cudaError_t flash_external_semaphore_op(
    const cudaExternalSemaphore_t *extSemArray, const void *paramsArray,
    unsigned int numExtSems, bool signal) {
  if (numExtSems == 0) return g_last_cudaError = cudaSuccess;
  if (extSemArray == NULL || paramsArray == NULL) {
    return flash_external_fail(cudaErrorInvalidValue);
  }
  FlashExternalState &state = flash_external_state();
  std::vector<FlashExternalSemaphore *> semaphores;
  std::vector<unsigned long long> values;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    for (unsigned int i = 0; i < numExtSems; i++) {
      FlashExternalSemaphore *semaphore =
          (FlashExternalSemaphore *)extSemArray[i];
      if (state.semaphores.count(semaphore) == 0) {
        return flash_external_fail(cudaErrorInvalidResourceHandle);
      }
      const struct cudaExternalSemaphoreSignalParams *params =
          (const struct cudaExternalSemaphoreSignalParams *)paramsArray + i;
      if (params->flags != 0) {
        return flash_external_fail(cudaErrorInvalidValue);
      }
      semaphores.push_back(semaphore);
      values.push_back(semaphore->type ==
                               cudaExternalSemaphoreHandleTypeOpaqueFd
                           ? 1
                           : params->params.fence.value);
    }
  }
  for (size_t i = 0; i < semaphores.size(); i++) {
    unsigned long long value = values[i];
    if (signal) {
      if (value == 0) value = 1;
      ssize_t written = write(semaphores[i]->fd, &value, sizeof(value));
      if (written != (ssize_t)sizeof(value)) {
        return flash_external_fail(cudaErrorOperatingSystem);
      }
    } else {
      unsigned long long read_value = 0;
      ssize_t got = read(semaphores[i]->fd, &read_value, sizeof(read_value));
      if (got != (ssize_t)sizeof(read_value)) {
        return flash_external_fail(cudaErrorOperatingSystem);
      }
    }
  }
  return g_last_cudaError = cudaSuccess;
}


}  // namespace

extern "C" {

cudaError_t CUDARTAPI cudaImportExternalMemory(
    cudaExternalMemory_t *extMem_out,
    const struct cudaExternalMemoryHandleDesc *memHandleDesc) {
  if (extMem_out == NULL || memHandleDesc == NULL) {
    return flash_external_fail(cudaErrorInvalidValue);
  }
  *extMem_out = NULL;
  if (memHandleDesc->type != cudaExternalMemoryHandleTypeOpaqueFd) {
    return flash_external_fail(cudaErrorNotSupported);
  }
  if (memHandleDesc->flags & ~cudaExternalMemoryDedicated) {
    return flash_external_fail(cudaErrorInvalidValue);
  }
  if (memHandleDesc->size == 0 || memHandleDesc->handle.fd < 0) {
    return flash_external_fail(cudaErrorInvalidValue);
  }
  int fd = dup(memHandleDesc->handle.fd);
  if (fd < 0) return flash_external_fail(cudaErrorOperatingSystem);
  size_t size = (size_t)memHandleDesc->size;
  void *mapping =
      mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (mapping == MAP_FAILED) {
    close(fd);
    return flash_external_fail(cudaErrorOperatingSystem);
  }
  void *dev_ptr = NULL;
  cudaError_t error = cudaMalloc(&dev_ptr, size);
  if (error != cudaSuccess) {
    munmap(mapping, size);
    close(fd);
    return flash_external_fail(error);
  }
  error = cudaMemcpy(dev_ptr, mapping, size, cudaMemcpyHostToDevice);
  if (error != cudaSuccess) {
    cudaFree(dev_ptr);
    munmap(mapping, size);
    close(fd);
    return flash_external_fail(error);
  }
  FlashExternalMemory *memory = new FlashExternalMemory();
  memory->fd = fd;
  memory->mapping = mapping;
  memory->size = size;
  memory->dev_ptr = dev_ptr;
  FlashExternalState &state = flash_external_state();
  std::lock_guard<std::mutex> lock(state.mutex);
  state.memories.insert(memory);
  *extMem_out = (cudaExternalMemory_t)memory;
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaExternalMemoryGetMappedBuffer(
    void **devPtr, cudaExternalMemory_t extMem,
    const struct cudaExternalMemoryBufferDesc *bufferDesc) {
  if (devPtr == NULL || bufferDesc == NULL) {
    return flash_external_fail(cudaErrorInvalidValue);
  }
  if (bufferDesc->flags != 0) {
    return flash_external_fail(cudaErrorInvalidValue);
  }
  FlashExternalState &state = flash_external_state();
  std::lock_guard<std::mutex> lock(state.mutex);
  FlashExternalMemory *memory = (FlashExternalMemory *)extMem;
  if (state.memories.count(memory) == 0) {
    return flash_external_fail(cudaErrorInvalidResourceHandle);
  }
  if (bufferDesc->offset > memory->size ||
      bufferDesc->size > memory->size - bufferDesc->offset) {
    return flash_external_fail(cudaErrorInvalidValue);
  }
  *devPtr = (char *)memory->dev_ptr + bufferDesc->offset;
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaExternalMemoryGetMappedMipmappedArray(
    cudaMipmappedArray_t *mipmap, cudaExternalMemory_t extMem,
    const struct cudaExternalMemoryMipmappedArrayDesc *mipmapDesc) {
  if (mipmap == NULL || mipmapDesc == NULL) {
    return flash_external_fail(cudaErrorInvalidValue);
  }
  if (mipmapDesc->numLevels == 0 || mipmapDesc->extent.width == 0) {
    return flash_external_fail(cudaErrorInvalidValue);
  }
  FlashExternalState &state = flash_external_state();
  std::lock_guard<std::mutex> lock(state.mutex);
  FlashExternalMemory *memory = (FlashExternalMemory *)extMem;
  if (state.memories.count(memory) == 0) {
    return flash_external_fail(cudaErrorInvalidResourceHandle);
  }
  if (mipmapDesc->offset >= memory->size) {
    return flash_external_fail(cudaErrorInvalidValue);
  }
  FlashExternalMemory::FlashExternalMipmap *handle =
      new FlashExternalMemory::FlashExternalMipmap();
  handle->offset = mipmapDesc->offset;
  handle->num_levels = mipmapDesc->numLevels;
  memory->mipmaps.push_back(handle);
  *mipmap = (cudaMipmappedArray_t)handle;
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaDestroyExternalMemory(cudaExternalMemory_t extMem) {
  FlashExternalState &state = flash_external_state();
  FlashExternalMemory *memory = (FlashExternalMemory *)extMem;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.memories.count(memory) == 0) {
      return flash_external_fail(cudaErrorInvalidResourceHandle);
    }
    state.memories.erase(memory);
  }
  // Copy device contents back so the fd owner observes writes made
  // through the mapped buffer.
  cudaMemcpy(memory->mapping, memory->dev_ptr, memory->size,
             cudaMemcpyDeviceToHost);
  for (auto *mipmap : memory->mipmaps) delete mipmap;
  cudaFree(memory->dev_ptr);
  munmap(memory->mapping, memory->size);
  close(memory->fd);
  delete memory;
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaImportExternalSemaphore(
    cudaExternalSemaphore_t *extSem_out,
    const struct cudaExternalSemaphoreHandleDesc *semHandleDesc) {
  if (extSem_out == NULL || semHandleDesc == NULL) {
    return flash_external_fail(cudaErrorInvalidValue);
  }
  *extSem_out = NULL;
  if (semHandleDesc->type != cudaExternalSemaphoreHandleTypeOpaqueFd &&
      semHandleDesc->type !=
          cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd) {
    return flash_external_fail(cudaErrorNotSupported);
  }
  if (semHandleDesc->flags != 0 || semHandleDesc->handle.fd < 0) {
    return flash_external_fail(cudaErrorInvalidValue);
  }
  int fd = dup(semHandleDesc->handle.fd);
  if (fd < 0) return flash_external_fail(cudaErrorOperatingSystem);
  FlashExternalSemaphore *semaphore = new FlashExternalSemaphore();
  semaphore->fd = fd;
  semaphore->type = (int)semHandleDesc->type;
  FlashExternalState &state = flash_external_state();
  std::lock_guard<std::mutex> lock(state.mutex);
  state.semaphores.insert(semaphore);
  *extSem_out = (cudaExternalSemaphore_t)semaphore;
  return g_last_cudaError = cudaSuccess;
}


cudaError_t CUDARTAPI cudaSignalExternalSemaphoresAsync(
    const cudaExternalSemaphore_t *extSemArray,
    const struct cudaExternalSemaphoreSignalParams *paramsArray,
    unsigned int numExtSems, cudaStream_t stream) {
  (void)stream;  // synchronous model: see file comment
  return flash_external_semaphore_op(extSemArray, paramsArray, numExtSems,
                                     true);
}

cudaError_t CUDARTAPI cudaWaitExternalSemaphoresAsync(
    const cudaExternalSemaphore_t *extSemArray,
    const struct cudaExternalSemaphoreWaitParams *paramsArray,
    unsigned int numExtSems, cudaStream_t stream) {
  (void)stream;
  return flash_external_semaphore_op(extSemArray, paramsArray, numExtSems,
                                     false);
}

cudaError_t CUDARTAPI cudaDestroyExternalSemaphore(
    cudaExternalSemaphore_t extSem) {
  FlashExternalState &state = flash_external_state();
  FlashExternalSemaphore *semaphore = (FlashExternalSemaphore *)extSem;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.semaphores.count(semaphore) == 0) {
      return flash_external_fail(cudaErrorInvalidResourceHandle);
    }
    state.semaphores.erase(semaphore);
  }
  close(semaphore->fd);
  delete semaphore;
  return g_last_cudaError = cudaSuccess;
}

}  // extern "C"
