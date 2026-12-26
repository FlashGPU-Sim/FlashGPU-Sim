// Host checks for the memory batch/prefetch/discard/peer and
// driver-mempool remainder.
#include <gtest/gtest.h>
#include <cstddef>
#include <cstring>
#include <unistd.h>

extern "C" {
struct MemLocation {
  int type;
  int id;
};
struct PtrExportData {
  unsigned char reserved[64];
};
int cudaMalloc(void **devPtr, size_t size);
int cudaFree(void *devPtr);
int cudaMemcpy(void *dst, const void *src, size_t count, int kind);
int cudaMemset(void *devPtr, int value, size_t count);
int cudaStreamSynchronize(void *stream);
int cudaMemcpyBatchAsync(void *const *dsts, const void *const *srcs,
                         const size_t *sizes, size_t count, void *attrs,
                         size_t *attrsIdxs, size_t numAttrs, void *stream);
int cudaMemcpy3DBatchAsync(size_t numOps, void *opList,
                           unsigned long long flags, void *stream);
int cudaMemcpy3DPeer(const void *p);
int cudaMemcpy3DPeerAsync(const void *p, void *stream);
int cudaMemPrefetchBatchAsync(void **dptrs, size_t *sizes, size_t count,
                              MemLocation *locs, size_t *idxs, size_t numLocs,
                              unsigned long long flags, void *stream);
int cudaMemDiscardBatchAsync(void **dptrs, size_t *sizes, size_t count,
                             unsigned long long flags, void *stream);
int cudaMemDiscardAndPrefetchBatchAsync(void **dptrs, size_t *sizes,
                                        size_t count, MemLocation *locs,
                                        size_t *idxs, size_t numLocs,
                                        unsigned long long flags,
                                        void *stream);
int cudaHostAlloc(void **pHost, size_t size, unsigned int flags);
int cudaHostGetFlags(unsigned int *pFlags, void *pHost);
int cudaMipmappedArrayGetSparseProperties(void *props, void *mipmap);
int cudaMipmappedArrayGetMemoryRequirements(void *req, void *mipmap,
                                            int device);
int cuMemcpyBatchAsync(void **dsts, void **srcs, size_t *sizes, size_t count,
                       void *attrs, size_t *attrsIdxs, size_t numAttrs,
                       void *stream);
int cuMemcpy3DBatchAsync(size_t numOps, void *opList,
                         unsigned long long flags, void *stream);
int cuMemPrefetchBatchAsync(void **dptrs, size_t *sizes, size_t count,
                            MemLocation *locs, size_t *idxs, size_t numLocs,
                            unsigned long long flags, void *stream);
int cuMemDiscardBatchAsync(void **dptrs, size_t *sizes, size_t count,
                           unsigned long long flags, void *stream);
int cuMemDiscardAndPrefetchBatchAsync(void **dptrs, size_t *sizes,
                                      size_t count, MemLocation *locs,
                                      size_t *idxs, size_t numLocs,
                                      unsigned long long flags, void *stream);
int cuMemBatchDecompressAsync(void *params, size_t count, unsigned int flags,
                              size_t *errorIndex, void *stream);
int cuMemMapArrayAsync(void *mapInfoList, unsigned int count, void *stream);
int cuMipmappedArrayGetSparseProperties(void *props, void *mipmap);
int cuMipmappedArrayGetMemoryRequirements(void *req, void *mipmap, int device);
int cuMemGetDefaultMemPool(void **pool, MemLocation *location, int type);
int cuMemGetMemPool(void **pool, MemLocation *location, int type);
int cuMemSetMemPool(MemLocation *location, int type, void *pool);
int cuMemPoolExportToShareableHandle(void *handle, void *pool, int handleType,
                                     unsigned long long flags);
int cuMemPoolImportFromShareableHandle(void **pool, void *handle,
                                       int handleType,
                                       unsigned long long flags);
int cuMemPoolExportPointer(PtrExportData *data, void *ptr);
int cuMemPoolImportPointer(void **ptr, void *pool, PtrExportData *data);
}

namespace {
constexpr int kInvalidValue = 1;
constexpr int kNotSupported = 801;
constexpr int kMemcpyDeviceToHost = 2;
constexpr int kMemcpyHostToDevice = 1;
}  // namespace

TEST(CudaMemoryBatchRemainder, BatchCopy) {
  void *src = nullptr, *dst = nullptr;
  ASSERT_EQ(cudaMalloc(&src, 256), 0);
  ASSERT_EQ(cudaMalloc(&dst, 256), 0);
  ASSERT_EQ(cudaMemset(src, 0x5a, 256), 0);
  ASSERT_EQ(cudaMemset(dst, 0, 256), 0);
  void *dsts[1] = {dst};
  const void *srcs[1] = {src};
  size_t sizes[1] = {256};
  ASSERT_EQ(cudaMemcpyBatchAsync(dsts, srcs, sizes, 1, nullptr, nullptr, 0,
                                 nullptr),
            0);
  ASSERT_EQ(cudaStreamSynchronize(nullptr), 0);
  unsigned char host[256];
  ASSERT_EQ(cudaMemcpy(host, dst, 256, kMemcpyDeviceToHost), 0);
  EXPECT_EQ(host[0], 0x5a);
  EXPECT_EQ(host[255], 0x5a);
  // Driver spelling.
  ASSERT_EQ(cudaMemset(dst, 0, 256), 0);
  void *drv_srcs[1] = {src};
  ASSERT_EQ(cuMemcpyBatchAsync(dsts, drv_srcs, sizes, 1, nullptr, nullptr, 0,
                               nullptr),
            0);
  ASSERT_EQ(cudaStreamSynchronize(nullptr), 0);
  ASSERT_EQ(cudaMemcpy(host, dst, 256, kMemcpyDeviceToHost), 0);
  EXPECT_EQ(host[128], 0x5a);
  EXPECT_EQ(cudaMemcpyBatchAsync(nullptr, srcs, sizes, 1, nullptr, nullptr, 0,
                                 nullptr),
            kInvalidValue);
  EXPECT_EQ(cudaFree(src), 0);
  EXPECT_EQ(cudaFree(dst), 0);
}

TEST(CudaMemoryBatchRemainder, PrefetchDiscard) {
  void *dev = nullptr;
  ASSERT_EQ(cudaMalloc(&dev, 128), 0);
  void *ptrs[1] = {dev};
  size_t sizes[1] = {128};
  MemLocation loc{1, 0};
  size_t idxs[1] = {1};
  EXPECT_EQ(cudaMemPrefetchBatchAsync(ptrs, sizes, 1, &loc, idxs, 1, 0,
                                      nullptr),
            0);
  EXPECT_EQ(cuMemPrefetchBatchAsync(ptrs, sizes, 1, &loc, idxs, 1, 0, nullptr),
            0);
  EXPECT_EQ(cudaMemDiscardBatchAsync(ptrs, sizes, 1, 0, nullptr), 0);
  EXPECT_EQ(cuMemDiscardBatchAsync(ptrs, sizes, 1, 0, nullptr), 0);
  EXPECT_EQ(cudaMemDiscardAndPrefetchBatchAsync(ptrs, sizes, 1, &loc, idxs, 1,
                                                0, nullptr),
            0);
  EXPECT_EQ(cuMemDiscardAndPrefetchBatchAsync(ptrs, sizes, 1, &loc, idxs, 1, 0,
                                              nullptr),
            0);
  size_t bad_idx[1] = {99};
  EXPECT_EQ(cudaMemPrefetchBatchAsync(ptrs, sizes, 1, &loc, bad_idx, 1, 0,
                                      nullptr),
            kInvalidValue);
  EXPECT_EQ(cudaFree(dev), 0);
}

TEST(CudaMemoryBatchRemainder, FailClosedAndQueries) {
  size_t error_index = 123;
  char params[64] = {};
  EXPECT_EQ(cuMemBatchDecompressAsync(params, 1, 0, &error_index, nullptr),
            kNotSupported);
  EXPECT_EQ(error_index, 0u);
  EXPECT_EQ(cuMemBatchDecompressAsync(nullptr, 0, 0, nullptr, nullptr), 0);
  char map_info[64] = {};
  EXPECT_EQ(cuMemMapArrayAsync(map_info, 1, nullptr), kNotSupported);
  alignas(8) static char mipmap;
  unsigned char props[256];
  std::memset(props, 0xff, sizeof(props));
  ASSERT_EQ(cudaMipmappedArrayGetSparseProperties(props, &mipmap), 0);
  EXPECT_EQ(props[0], 0);
  ASSERT_EQ(cuMipmappedArrayGetSparseProperties(props, &mipmap), 0);
  unsigned char req[64];
  ASSERT_EQ(cudaMipmappedArrayGetMemoryRequirements(req, &mipmap, 0), 0);
  ASSERT_EQ(cuMipmappedArrayGetMemoryRequirements(req, &mipmap, 0), 0);
  EXPECT_EQ(cudaMipmappedArrayGetSparseProperties(props, nullptr),
            kInvalidValue);
  void *host = nullptr;
  ASSERT_EQ(cudaHostAlloc(&host, 64, 0), 0);
  unsigned int flags = 99;
  ASSERT_EQ(cudaHostGetFlags(&flags, host), 0);
  EXPECT_EQ(flags, 0u);
  alignas(8) static char untracked;
  EXPECT_EQ(cudaHostGetFlags(&flags, &untracked), kInvalidValue);
}

TEST(CudaMemoryBatchRemainder, DriverMemPool) {
  MemLocation device{1, 0};
  void *pool = nullptr;
  ASSERT_EQ(cuMemGetDefaultMemPool(&pool, &device, 1), 0);
  ASSERT_NE(pool, nullptr);
  void *current = nullptr;
  ASSERT_EQ(cuMemGetMemPool(&current, &device, 1), 0);
  EXPECT_EQ(current, pool);
  alignas(8) static char token;
  ASSERT_EQ(cuMemSetMemPool(&device, 1, &token), 0);
  ASSERT_EQ(cuMemGetMemPool(&current, &device, 1), 0);
  EXPECT_EQ(current, &token);
  ASSERT_EQ(cuMemSetMemPool(&device, 1, pool), 0);
  int fd = -1;
  ASSERT_EQ(cuMemPoolExportToShareableHandle(&fd, pool, 1, 0), 0);
  void *imported = nullptr;
  ASSERT_EQ(cuMemPoolImportFromShareableHandle(&imported, &fd, 1, 0), 0);
  EXPECT_EQ(imported, pool);
  close(fd);
  void *dev = nullptr;
  ASSERT_EQ(cudaMalloc(&dev, 64), 0);
  PtrExportData data;
  ASSERT_EQ(cuMemPoolExportPointer(&data, dev), 0);
  void *ptr = nullptr;
  ASSERT_EQ(cuMemPoolImportPointer(&ptr, pool, &data), 0);
  EXPECT_EQ(ptr, dev);
  data.reserved[10] ^= 0xff;
  EXPECT_EQ(cuMemPoolImportPointer(&ptr, pool, &data), kInvalidValue);
  EXPECT_EQ(cudaFree(dev), 0);
  MemLocation bad{1, 9};
  EXPECT_EQ(cuMemGetDefaultMemPool(&pool, &bad, 1), kInvalidValue);
}

TEST(CudaMemoryBatchRemainder, Batch3DValidation) {
  EXPECT_EQ(cudaMemcpy3DBatchAsync(1, nullptr, 0, nullptr), kInvalidValue);
  EXPECT_EQ(cuMemcpy3DBatchAsync(1, nullptr, 0, nullptr), kInvalidValue);
  EXPECT_EQ(cudaMemcpy3DBatchAsync(0, nullptr, 0, nullptr), 0);
  EXPECT_EQ(cudaMemcpy3DPeer(nullptr), kInvalidValue);
  EXPECT_EQ(cudaMemcpy3DPeerAsync(nullptr, nullptr), kInvalidValue);
}
