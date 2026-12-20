// Host checks for graph symbol-node, stream, graphics-interop and
// async-notification remainder entry points.
#include <gtest/gtest.h>
#include <cstddef>

extern "C" {
int cudaGraphicsMapResources(int count, void **resources, void *stream);
int cudaGraphicsUnmapResources(int count, void **resources, void *stream);
int cudaGraphicsResourceGetMappedPointer(void **devPtr, size_t *size,
                                         void *resource);
int cudaGraphicsResourceGetMappedMipmappedArray(void **mipmappedArray,
                                                void *resource);
int cudaGraphicsSubResourceGetMappedArray(void **array, void *resource,
                                          unsigned int arrayIndex,
                                          unsigned int mipLevel);
int cudaGraphicsResourceSetMapFlags(void *resource, unsigned int flags);
int cudaGraphicsUnregisterResource(void *resource);
typedef void (*AsyncCallback)(void *, int, void *);
int cudaDeviceRegisterAsyncNotification(int device, AsyncCallback callback,
                                        void *userData, void **handle);
int cudaDeviceUnregisterAsyncNotification(int device, void *handle);
int cuDeviceRegisterAsyncNotification(int device, AsyncCallback callback,
                                      void *userData, void **handle);
int cuDeviceUnregisterAsyncNotification(int device, void *handle);
int cudaStreamCopyAttributes(void *dst, void *src);
int cudaStreamGetCaptureInfo(void *stream, int *status, unsigned long long *id,
                             void **graph, const void ***deps,
                             const void **edgeData, size_t *numDeps);
int cudaGraphAddMemcpyNodeFromSymbol(void **node, void *graph,
                                     const void **deps, size_t numDeps,
                                     void *dst, const void *symbol,
                                     size_t count, size_t offset, int kind);
int cudaGraphAddMemcpyNodeToSymbol(void **node, void *graph, const void **deps,
                                   size_t numDeps, const void *symbol,
                                   const void *src, size_t count,
                                   size_t offset, int kind);
int cudaGraphMemcpyNodeSetParamsFromSymbol(void *node, void *dst,
                                           const void *symbol, size_t count,
                                           size_t offset, int kind);
int cudaGraphMemcpyNodeSetParamsToSymbol(void *node, const void *symbol,
                                         const void *src, size_t count,
                                         size_t offset, int kind);
int cudaGraphExecMemcpyNodeSetParamsFromSymbol(void *exec, void *node,
                                               void *dst, const void *symbol,
                                               size_t count, size_t offset,
                                               int kind);
int cudaGraphExecMemcpyNodeSetParamsToSymbol(void *exec, void *node,
                                             const void *symbol,
                                             const void *src, size_t count,
                                             size_t offset, int kind);
int cudaGraphAddExternalSemaphoresSignalNode(void **node, void *graph,
                                             const void **deps, size_t numDeps,
                                             const void *params);
int cudaGraphAddExternalSemaphoresWaitNode(void **node, void *graph,
                                           const void **deps, size_t numDeps,
                                           const void *params);
int cudaGraphExternalSemaphoresSignalNodeGetParams(void *node, void *params);
int cudaGraphExternalSemaphoresSignalNodeSetParams(void *node,
                                                   const void *params);
int cudaGraphExternalSemaphoresWaitNodeGetParams(void *node, void *params);
int cudaGraphExternalSemaphoresWaitNodeSetParams(void *node,
                                                 const void *params);
int cudaGraphExecExternalSemaphoresSignalNodeSetParams(void *exec, void *node,
                                                       const void *params);
int cudaGraphExecExternalSemaphoresWaitNodeSetParams(void *exec, void *node,
                                                     const void *params);
int cudaGraphAddMemAllocNode(void **node, void *graph, const void **deps,
                             size_t numDeps, void *params);
int cudaGraphMemAllocNodeGetParams(void *node, void *params);
int cudaGraphAddMemFreeNode(void **node, void *graph, const void **deps,
                            size_t numDeps, void *dptr);
int cudaGraphMemFreeNodeGetParams(void *node, void *dptr);
}

namespace {
constexpr int kInvalidValue = 1;
constexpr int kNotSupported = 801;
void callback(void *, int, void *) {}
}  // namespace

TEST(CudaGraphStreamGraphics, GraphicsInterop) {
  alignas(8) static char resource;
  void *resources[1] = {&resource};
  EXPECT_EQ(cudaGraphicsMapResources(0, nullptr, nullptr), 0);
  EXPECT_EQ(cudaGraphicsMapResources(1, resources, nullptr), kNotSupported);
  EXPECT_EQ(cudaGraphicsUnmapResources(1, resources, nullptr), kNotSupported);
  void *ptr = nullptr;
  size_t size = 0;
  EXPECT_EQ(cudaGraphicsResourceGetMappedPointer(&ptr, &size, &resource),
            kNotSupported);
  void *mipmap = nullptr;
  EXPECT_EQ(cudaGraphicsResourceGetMappedMipmappedArray(&mipmap, &resource),
            kNotSupported);
  void *array = nullptr;
  EXPECT_EQ(cudaGraphicsSubResourceGetMappedArray(&array, &resource, 0, 0),
            kNotSupported);
  EXPECT_EQ(cudaGraphicsResourceSetMapFlags(&resource, 1), 0);
  EXPECT_EQ(cudaGraphicsUnregisterResource(&resource), 0);
  EXPECT_EQ(cudaGraphicsUnregisterResource(nullptr), kInvalidValue);
}

TEST(CudaGraphStreamGraphics, AsyncNotification) {
  void *handle = nullptr;
  ASSERT_EQ(cudaDeviceRegisterAsyncNotification(0, callback, nullptr, &handle),
            0);
  ASSERT_NE(handle, nullptr);
  EXPECT_EQ(cudaDeviceUnregisterAsyncNotification(0, handle), 0);
  EXPECT_EQ(cudaDeviceUnregisterAsyncNotification(0, handle), kInvalidValue);
  ASSERT_EQ(cuDeviceRegisterAsyncNotification(0, callback, nullptr, &handle),
            0);
  EXPECT_EQ(cuDeviceUnregisterAsyncNotification(0, handle), 0);
  EXPECT_EQ(cudaDeviceRegisterAsyncNotification(0, nullptr, nullptr, &handle),
            kInvalidValue);
}

TEST(CudaGraphStreamGraphics, StreamAndGraphNodes) {
  EXPECT_EQ(cudaStreamCopyAttributes(nullptr, nullptr), 0);
  int status = -1;
  unsigned long long id = 99;
  void *graph = &status;
  const void **deps = nullptr;
  const void *edge = nullptr;
  size_t num = 99;
  ASSERT_EQ(cudaStreamGetCaptureInfo(nullptr, &status, &id, &graph, &deps,
                                     &edge, &num),
            0);
  EXPECT_EQ(status, 0);  // cudaStreamCaptureStatusNone
  EXPECT_EQ(id, 0ull);
  EXPECT_EQ(graph, nullptr);
  EXPECT_EQ(num, 0u);
  alignas(8) static char token;
  void *node = nullptr;
  EXPECT_EQ(cudaGraphAddMemcpyNodeFromSymbol(&node, &token, nullptr, 0, &token,
                                             &token, 4, 0, 2),
            kNotSupported);
  EXPECT_EQ(cudaGraphAddMemcpyNodeToSymbol(&node, &token, nullptr, 0, &token,
                                           &token, 4, 0, 1),
            kNotSupported);
  EXPECT_EQ(cudaGraphMemcpyNodeSetParamsFromSymbol(&token, &token, &token, 4, 0,
                                                   2),
            kNotSupported);
  EXPECT_EQ(
      cudaGraphMemcpyNodeSetParamsToSymbol(&token, &token, &token, 4, 0, 1),
      kNotSupported);
  EXPECT_EQ(cudaGraphExecMemcpyNodeSetParamsFromSymbol(&token, &token, &token,
                                                       &token, 4, 0, 2),
            kNotSupported);
  EXPECT_EQ(cudaGraphExecMemcpyNodeSetParamsToSymbol(&token, &token, &token,
                                                     &token, 4, 0, 1),
            kNotSupported);
  char params[128] = {};
  EXPECT_EQ(cudaGraphAddExternalSemaphoresSignalNode(&node, &token, nullptr, 0,
                                                     params),
            kNotSupported);
  EXPECT_EQ(cudaGraphAddExternalSemaphoresWaitNode(&node, &token, nullptr, 0,
                                                   params),
            kNotSupported);
  EXPECT_EQ(cudaGraphExternalSemaphoresSignalNodeGetParams(&token, params),
            kNotSupported);
  EXPECT_EQ(cudaGraphExternalSemaphoresSignalNodeSetParams(&token, params),
            kNotSupported);
  EXPECT_EQ(cudaGraphExternalSemaphoresWaitNodeGetParams(&token, params),
            kNotSupported);
  EXPECT_EQ(cudaGraphExternalSemaphoresWaitNodeSetParams(&token, params),
            kNotSupported);
  EXPECT_EQ(cudaGraphExecExternalSemaphoresSignalNodeSetParams(&token, &token,
                                                               params),
            kNotSupported);
  EXPECT_EQ(cudaGraphExecExternalSemaphoresWaitNodeSetParams(&token, &token,
                                                             params),
            kNotSupported);
  EXPECT_EQ(cudaGraphAddMemAllocNode(&node, &token, nullptr, 0, params),
            kNotSupported);
  EXPECT_EQ(cudaGraphMemAllocNodeGetParams(&token, params), kNotSupported);
  EXPECT_EQ(cudaGraphAddMemFreeNode(&node, &token, nullptr, 0, &token),
            kNotSupported);
  EXPECT_EQ(cudaGraphMemFreeNodeGetParams(&token, &token), kNotSupported);
}
