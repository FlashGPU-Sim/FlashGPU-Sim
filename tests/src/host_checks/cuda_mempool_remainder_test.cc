// Host checks for the stream-ordered memory pool runtime remainder.
#include <gtest/gtest.h>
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
int cudaMemGetDefaultMemPool(void **pool, MemLocation *location, int type);
int cudaMemGetMemPool(void **pool, MemLocation *location, int type);
int cudaMemSetMemPool(MemLocation *location, int type, void *pool);
int cudaMemPoolGetAccess(int *flags, void *pool, MemLocation *location);
int cudaMemPoolExportToShareableHandle(void *handle, void *pool,
                                       int handleType,
                                       unsigned long long flags);
int cudaMemPoolImportFromShareableHandle(void **pool, void *handle,
                                         int handleType,
                                         unsigned long long flags);
int cudaMemPoolExportPointer(PtrExportData *data, void *ptr);
int cudaMemPoolImportPointer(void **ptr, void *pool, PtrExportData *data);
int cudaMalloc(void **devPtr, size_t size);
int cudaFree(void *devPtr);
}

namespace {
constexpr int kLocationDevice = 1;
constexpr int kLocationHost = 2;
constexpr int kPinned = 1;
constexpr int kPosixFd = 1;
constexpr int kInvalidValue = 1;
constexpr int kNotSupported = 801;
}  // namespace

TEST(CudaMemPoolRemainder, DefaultAndCurrent) {
  MemLocation device{kLocationDevice, 0};
  void *pool = nullptr;
  ASSERT_EQ(cudaMemGetDefaultMemPool(&pool, &device, kPinned), 0);
  ASSERT_NE(pool, nullptr);
  void *current = nullptr;
  ASSERT_EQ(cudaMemGetMemPool(&current, &device, kPinned), 0);
  EXPECT_EQ(current, pool);
  // Setting the current pool to itself is a no-op round trip; a
  // distinct token becomes current for the location.
  alignas(8) static char token;
  ASSERT_EQ(cudaMemSetMemPool(&device, kPinned, &token), 0);
  ASSERT_EQ(cudaMemGetMemPool(&current, &device, kPinned), 0);
  EXPECT_EQ(current, &token);
  ASSERT_EQ(cudaMemSetMemPool(&device, kPinned, pool), 0);

  MemLocation bad_device{kLocationDevice, 9};
  EXPECT_EQ(cudaMemGetDefaultMemPool(&pool, &bad_device, kPinned),
            kInvalidValue);
  EXPECT_EQ(cudaMemGetDefaultMemPool(&pool, &device, 0), kInvalidValue);
  EXPECT_EQ(cudaMemGetDefaultMemPool(nullptr, &device, kPinned),
            kInvalidValue);
  EXPECT_EQ(cudaMemSetMemPool(&device, kPinned, nullptr), kInvalidValue);
}

TEST(CudaMemPoolRemainder, GetAccess) {
  MemLocation device{kLocationDevice, 0};
  void *pool = nullptr;
  ASSERT_EQ(cudaMemGetDefaultMemPool(&pool, &device, kPinned), 0);
  int flags = -1;
  ASSERT_EQ(cudaMemPoolGetAccess(&flags, pool, &device), 0);
  EXPECT_EQ(flags, 3);  // ProtReadWrite on the owning device
  MemLocation host{kLocationHost, 0};
  ASSERT_EQ(cudaMemPoolGetAccess(&flags, pool, &host), 0);
  EXPECT_EQ(flags, 0);  // ProtNone elsewhere by default
  EXPECT_EQ(cudaMemPoolGetAccess(nullptr, pool, &device), kInvalidValue);
  EXPECT_EQ(cudaMemPoolGetAccess(&flags, nullptr, &device), kInvalidValue);
}

TEST(CudaMemPoolRemainder, ShareableHandleRoundTrip) {
  MemLocation device{kLocationDevice, 0};
  void *pool = nullptr;
  ASSERT_EQ(cudaMemGetDefaultMemPool(&pool, &device, kPinned), 0);
  int fd = -1;
  ASSERT_EQ(cudaMemPoolExportToShareableHandle(&fd, pool, kPosixFd, 0), 0);
  ASSERT_GE(fd, 0);
  void *imported = nullptr;
  ASSERT_EQ(cudaMemPoolImportFromShareableHandle(&imported, &fd, kPosixFd, 0),
            0);
  EXPECT_EQ(imported, pool);
  close(fd);
  EXPECT_EQ(cudaMemPoolExportToShareableHandle(&fd, pool, 2, 0),
            kNotSupported);
  int bad_fd = -1;
  EXPECT_EQ(
      cudaMemPoolImportFromShareableHandle(&imported, &bad_fd, kPosixFd, 0),
      kInvalidValue);
}

TEST(CudaMemPoolRemainder, PointerExportImport) {
  MemLocation device{kLocationDevice, 0};
  void *pool = nullptr;
  ASSERT_EQ(cudaMemGetDefaultMemPool(&pool, &device, kPinned), 0);
  void *dev = nullptr;
  ASSERT_EQ(cudaMalloc(&dev, 256), 0);
  PtrExportData data;
  std::memset(&data, 0xff, sizeof(data));
  ASSERT_EQ(cudaMemPoolExportPointer(&data, dev), 0);
  void *imported = nullptr;
  ASSERT_EQ(cudaMemPoolImportPointer(&imported, pool, &data), 0);
  EXPECT_EQ(imported, dev);
  data.reserved[10] ^= 0xff;  // corrupt the encoding
  EXPECT_EQ(cudaMemPoolImportPointer(&imported, pool, &data), kInvalidValue);
  EXPECT_EQ(cudaMemPoolExportPointer(&data, nullptr), kInvalidValue);
  EXPECT_EQ(cudaFree(dev), 0);
}
