// Graph symbol-node / stream / graphics-interop / async-notification
// remainder.
//
// Graphics interop has no display context in a headless simulator:
// registration-side queries fail closed by name, while map/unmap of
// zero resources and unregister/set-flags on a token are tracked in a
// registry so callers get consistent errors.  Async-notification
// callbacks are registered and unregistered in a registry (no device
// events exist to fire them).  Stream attribute copy and capture
// info report the not-capturing state.  Graph symbol memcpy nodes
// require the graph engine; without it they fail closed by name
// rather than silently dropping the copy.

#include <cstdio>
#include <map>
#include <mutex>
#include <set>

namespace {

const cudaError_t kGfxNotSupported = (cudaError_t)801;

cudaError_t gfx_fail(cudaError_t error, const char *what) {
  printf("GPGPU-Sim PTX: %s (error %d)\n", what, (int)error);
  fflush(stdout);
  return g_last_cudaError = error;
}

struct GfxRegistry {
  std::mutex mutex;
  std::map<void *, unsigned int> resource_flags;
  std::set<void *> mapped;
  std::map<void *, void *> async_callbacks;  // handle -> callback
  unsigned long long next_handle = 1;
};
GfxRegistry &gfx_registry() {
  static GfxRegistry registry;
  return registry;
}

}  // namespace

extern "C" {

// ------------------------------------------------------------------
// Graphics interoperability (fail closed / registry)
// ------------------------------------------------------------------

__host__ cudaError_t CUDARTAPI cudaGraphicsMapResources(
    int count, cudaGraphicsResource_t *resources, cudaStream_t stream) {
  (void)stream;
  if (count < 0 || (count > 0 && resources == NULL))
    return g_last_cudaError = cudaErrorInvalidValue;
  if (count == 0) return g_last_cudaError = cudaSuccess;
  return gfx_fail(kGfxNotSupported,
                  "cudaGraphicsMapResources is not supported (no "
                  "graphics interop in a headless simulator)");
}

__host__ cudaError_t CUDARTAPI cudaGraphicsUnmapResources(
    int count, cudaGraphicsResource_t *resources, cudaStream_t stream) {
  (void)stream;
  if (count < 0 || (count > 0 && resources == NULL))
    return g_last_cudaError = cudaErrorInvalidValue;
  if (count == 0) return g_last_cudaError = cudaSuccess;
  return gfx_fail(kGfxNotSupported,
                  "cudaGraphicsUnmapResources is not supported (no "
                  "graphics interop in a headless simulator)");
}

__host__ cudaError_t CUDARTAPI cudaGraphicsResourceGetMappedPointer(
    void **devPtr, size_t *size, cudaGraphicsResource_t resource) {
  (void)devPtr;
  (void)size;
  (void)resource;
  return gfx_fail(kGfxNotSupported,
                  "cudaGraphicsResourceGetMappedPointer is not "
                  "supported (no graphics interop in a headless "
                  "simulator)");
}

__host__ cudaError_t CUDARTAPI cudaGraphicsResourceGetMappedMipmappedArray(
    cudaMipmappedArray_t *mipmappedArray, cudaGraphicsResource_t resource) {
  (void)mipmappedArray;
  (void)resource;
  return gfx_fail(kGfxNotSupported,
                  "cudaGraphicsResourceGetMappedMipmappedArray is not "
                  "supported (no graphics interop in a headless "
                  "simulator)");
}

__host__ cudaError_t CUDARTAPI cudaGraphicsSubResourceGetMappedArray(
    cudaArray_t *array, cudaGraphicsResource_t resource,
    unsigned int arrayIndex, unsigned int mipLevel) {
  (void)array;
  (void)resource;
  (void)arrayIndex;
  (void)mipLevel;
  return gfx_fail(kGfxNotSupported,
                  "cudaGraphicsSubResourceGetMappedArray is not "
                  "supported (no graphics interop in a headless "
                  "simulator)");
}

__host__ cudaError_t CUDARTAPI cudaGraphicsResourceSetMapFlags(
    cudaGraphicsResource_t resource, unsigned int flags) {
  if (resource == NULL) return g_last_cudaError = cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(gfx_registry().mutex);
  gfx_registry().resource_flags[(void *)resource] = flags;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGraphicsUnregisterResource(
    cudaGraphicsResource_t resource) {
  if (resource == NULL) return g_last_cudaError = cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(gfx_registry().mutex);
  gfx_registry().resource_flags.erase((void *)resource);
  gfx_registry().mapped.erase((void *)resource);
  return g_last_cudaError = cudaSuccess;
}

// ------------------------------------------------------------------
// Async notification registration (runtime + driver)
// ------------------------------------------------------------------

__host__ cudaError_t CUDARTAPI cudaDeviceRegisterAsyncNotification(
    int device, cudaAsyncCallback callbackFunc, void *userData,
    cudaAsyncCallbackHandle_t *callback) {
  (void)userData;
  if (device != 0) return g_last_cudaError = cudaErrorInvalidDevice;
  if (callbackFunc == NULL || callback == NULL)
    return g_last_cudaError = cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(gfx_registry().mutex);
  void *handle = (void *)(uintptr_t)(gfx_registry().next_handle++);
  gfx_registry().async_callbacks[handle] = (void *)callbackFunc;
  *callback = (cudaAsyncCallbackHandle_t)handle;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaDeviceUnregisterAsyncNotification(
    int device, cudaAsyncCallbackHandle_t callback) {
  if (device != 0) return g_last_cudaError = cudaErrorInvalidDevice;
  std::lock_guard<std::mutex> lock(gfx_registry().mutex);
  if (gfx_registry().async_callbacks.erase((void *)callback) == 0)
    return g_last_cudaError = cudaErrorInvalidValue;
  return g_last_cudaError = cudaSuccess;
}

CUresult CUDAAPI cuDeviceRegisterAsyncNotification(
    CUdevice device, CUasyncCallback callbackFunc, void *userData,
    CUasyncCallbackHandle *callback) {
  return (CUresult)(int)cudaDeviceRegisterAsyncNotification(
      device, (cudaAsyncCallback)callbackFunc, userData,
      (cudaAsyncCallbackHandle_t *)callback);
}

CUresult CUDAAPI cuDeviceUnregisterAsyncNotification(
    CUdevice device, CUasyncCallbackHandle callback) {
  return (CUresult)(int)cudaDeviceUnregisterAsyncNotification(
      device, (cudaAsyncCallbackHandle_t)callback);
}

// ------------------------------------------------------------------
// Stream remainder
// ------------------------------------------------------------------

__host__ cudaError_t CUDARTAPI cudaStreamCopyAttributes(cudaStream_t dst,
                                                        cudaStream_t src) {
  (void)dst;
  (void)src;
  // Stream attributes (priority/access policy) are not modeled per
  // stream; copying them is a no-op in this simulator.
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaStreamGetCaptureInfo(
    cudaStream_t stream, enum cudaStreamCaptureStatus *captureStatus_out,
    unsigned long long *id_out, cudaGraph_t *graph_out,
    const cudaGraphNode_t **dependencies_out,
    const cudaGraphEdgeData **edgeData_out, size_t *numDependencies_out) {
  (void)stream;
  if (captureStatus_out == NULL)
    return g_last_cudaError = cudaErrorInvalidValue;
  *captureStatus_out = cudaStreamCaptureStatusNone;
  if (id_out) *id_out = 0;
  if (graph_out) *graph_out = NULL;
  if (dependencies_out) *dependencies_out = NULL;
  if (edgeData_out) *edgeData_out = NULL;
  if (numDependencies_out) *numDependencies_out = 0;
  return g_last_cudaError = cudaSuccess;
}

// ------------------------------------------------------------------
// Graph symbol memcpy nodes (fail closed without the graph engine)
// ------------------------------------------------------------------

#define GRAPH_SYMBOL_UNSUPPORTED(Name, Signature)                          \
  __host__ cudaError_t CUDARTAPI Name Signature {                          \
    return gfx_fail(kGfxNotSupported,                                      \
                    #Name " is not supported without the CUDA graph "     \
                          "engine");                                       \
  }

GRAPH_SYMBOL_UNSUPPORTED(cudaGraphAddMemcpyNodeFromSymbol,
                         (cudaGraphNode_t *, cudaGraph_t,
                          const cudaGraphNode_t *, size_t, void *,
                          const void *, size_t, size_t,
                          enum cudaMemcpyKind))
GRAPH_SYMBOL_UNSUPPORTED(cudaGraphAddMemcpyNodeToSymbol,
                         (cudaGraphNode_t *, cudaGraph_t,
                          const cudaGraphNode_t *, size_t, const void *,
                          const void *, size_t, size_t,
                          enum cudaMemcpyKind))
GRAPH_SYMBOL_UNSUPPORTED(cudaGraphMemcpyNodeSetParamsFromSymbol,
                         (cudaGraphNode_t, void *, const void *, size_t,
                          size_t, enum cudaMemcpyKind))
GRAPH_SYMBOL_UNSUPPORTED(cudaGraphMemcpyNodeSetParamsToSymbol,
                         (cudaGraphNode_t, const void *, const void *,
                          size_t, size_t, enum cudaMemcpyKind))
GRAPH_SYMBOL_UNSUPPORTED(cudaGraphExecMemcpyNodeSetParamsFromSymbol,
                         (cudaGraphExec_t, cudaGraphNode_t, void *,
                          const void *, size_t, size_t,
                          enum cudaMemcpyKind))
GRAPH_SYMBOL_UNSUPPORTED(cudaGraphExecMemcpyNodeSetParamsToSymbol,
                         (cudaGraphExec_t, cudaGraphNode_t, const void *,
                          const void *, size_t, size_t,
                          enum cudaMemcpyKind))
#undef GRAPH_SYMBOL_UNSUPPORTED

// External-semaphore and graph memory alloc/free nodes likewise fail
// closed by name where the graph engine is absent.
#define GRAPH_NODE_UNSUPPORTED(Name, Signature)                            \
  __host__ cudaError_t CUDARTAPI Name Signature {                          \
    return gfx_fail(kGfxNotSupported,                                      \
                    #Name " is not supported without the CUDA graph "     \
                          "engine");                                       \
  }
GRAPH_NODE_UNSUPPORTED(cudaGraphAddExternalSemaphoresSignalNode,
                       (cudaGraphNode_t *, cudaGraph_t,
                        const cudaGraphNode_t *, size_t,
                        const struct cudaExternalSemaphoreSignalNodeParams *))
GRAPH_NODE_UNSUPPORTED(cudaGraphAddExternalSemaphoresWaitNode,
                       (cudaGraphNode_t *, cudaGraph_t,
                        const cudaGraphNode_t *, size_t,
                        const struct cudaExternalSemaphoreWaitNodeParams *))
GRAPH_NODE_UNSUPPORTED(cudaGraphExternalSemaphoresSignalNodeGetParams,
                       (cudaGraphNode_t,
                        struct cudaExternalSemaphoreSignalNodeParams *))
GRAPH_NODE_UNSUPPORTED(cudaGraphExternalSemaphoresSignalNodeSetParams,
                       (cudaGraphNode_t,
                        const struct cudaExternalSemaphoreSignalNodeParams *))
GRAPH_NODE_UNSUPPORTED(cudaGraphExternalSemaphoresWaitNodeGetParams,
                       (cudaGraphNode_t,
                        struct cudaExternalSemaphoreWaitNodeParams *))
GRAPH_NODE_UNSUPPORTED(cudaGraphExternalSemaphoresWaitNodeSetParams,
                       (cudaGraphNode_t,
                        const struct cudaExternalSemaphoreWaitNodeParams *))
GRAPH_NODE_UNSUPPORTED(cudaGraphExecExternalSemaphoresSignalNodeSetParams,
                       (cudaGraphExec_t, cudaGraphNode_t,
                        const struct cudaExternalSemaphoreSignalNodeParams *))
GRAPH_NODE_UNSUPPORTED(cudaGraphExecExternalSemaphoresWaitNodeSetParams,
                       (cudaGraphExec_t, cudaGraphNode_t,
                        const struct cudaExternalSemaphoreWaitNodeParams *))
GRAPH_NODE_UNSUPPORTED(cudaGraphAddMemAllocNode,
                       (cudaGraphNode_t *, cudaGraph_t,
                        const cudaGraphNode_t *, size_t,
                        struct cudaMemAllocNodeParams *))
GRAPH_NODE_UNSUPPORTED(cudaGraphMemAllocNodeGetParams,
                       (cudaGraphNode_t, struct cudaMemAllocNodeParams *))
GRAPH_NODE_UNSUPPORTED(cudaGraphAddMemFreeNode,
                       (cudaGraphNode_t *, cudaGraph_t,
                        const cudaGraphNode_t *, size_t, void *))
GRAPH_NODE_UNSUPPORTED(cudaGraphMemFreeNodeGetParams,
                       (cudaGraphNode_t, void *))
#undef GRAPH_NODE_UNSUPPORTED

}  // extern "C"
