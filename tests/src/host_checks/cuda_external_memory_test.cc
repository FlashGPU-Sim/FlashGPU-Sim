// Host checks for external memory / external semaphore runtime API
// over POSIX opaque-fd handles (memfd + eventfd).
#define _GNU_SOURCE
#include <gtest/gtest.h>
#include <cstring>
#include <fcntl.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <unistd.h>

extern "C" {
struct ExtMemHandleDesc {
  int type;
  union {
    int fd;
    struct {
      void *handle;
      const void *name;
    } win32;
    const void *nvSciBufObject;
  } handle;
  unsigned long long size;
  unsigned int flags;
};
struct ExtMemBufferDesc {
  unsigned long long offset;
  unsigned long long size;
  unsigned int flags;
};
struct ExtSemHandleDesc {
  int type;
  union {
    int fd;
    struct {
      void *handle;
      const void *name;
    } win32;
    const void *nvSciSyncObj;
  } handle;
  unsigned int flags;
};
struct ExtSemParams {
  struct {
    struct {
      unsigned long long value;
    } fence;
    union {
      void *fence;
      unsigned long long reserved;
    } nvSciSync;
    struct {
      unsigned long long key;
    } keyedMutex;
    unsigned int reserved[12];
  } params;
  unsigned int flags;
};
int cudaImportExternalMemory(void **extMem, const ExtMemHandleDesc *desc);
int cudaExternalMemoryGetMappedBuffer(void **devPtr, void *extMem,
                                      const ExtMemBufferDesc *desc);
int cudaDestroyExternalMemory(void *extMem);
int cudaImportExternalSemaphore(void **extSem, const ExtSemHandleDesc *desc);
int cudaSignalExternalSemaphoresAsync(const void **sems,
                                      const ExtSemParams *params,
                                      unsigned int count, void *stream);
int cudaWaitExternalSemaphoresAsync(const void **sems,
                                    const ExtSemParams *params,
                                    unsigned int count, void *stream);
int cudaDestroyExternalSemaphore(void *extSem);
int cudaMemcpy(void *dst, const void *src, size_t count, int kind);
}

namespace {
constexpr int kOpaqueFd = 1;
constexpr int kTimelineFd = 9;
constexpr int kInvalidValue = 1;
constexpr int kInvalidResourceHandle = 400;
constexpr int kNotSupported = 801;
}  // namespace

TEST(CudaExternalMemory, MemfdRoundTrip) {
  const size_t size = 4096;
  int fd = memfd_create("flash-extmem", 0);
  ASSERT_GE(fd, 0);
  ASSERT_EQ(ftruncate(fd, size), 0);
  unsigned char pattern[size];
  for (size_t i = 0; i < size; i++) pattern[i] = (unsigned char)(i * 7 + 1);
  ASSERT_EQ(pwrite(fd, pattern, size, 0), (ssize_t)size);

  ExtMemHandleDesc desc{};
  desc.type = kOpaqueFd;
  desc.handle.fd = fd;
  desc.size = size;
  desc.flags = 0;
  void *ext = nullptr;
  ASSERT_EQ(cudaImportExternalMemory(&ext, &desc), 0);
  ASSERT_NE(ext, nullptr);

  ExtMemBufferDesc buffer{};
  buffer.offset = 128;
  buffer.size = 256;
  void *dev = nullptr;
  ASSERT_EQ(cudaExternalMemoryGetMappedBuffer(&dev, ext, &buffer), 0);
  ASSERT_NE(dev, nullptr);
  unsigned char host[256];
  ASSERT_EQ(cudaMemcpy(host, dev, sizeof(host), 2), 0);
  EXPECT_EQ(std::memcmp(host, pattern + 128, sizeof(host)), 0);

  // Write through the mapped buffer; destroy copies back to the fd.
  std::memset(host, 0xa5, sizeof(host));
  ASSERT_EQ(cudaMemcpy(dev, host, sizeof(host), 1), 0);
  ASSERT_EQ(cudaDestroyExternalMemory(ext), 0);
  unsigned char back[size];
  ASSERT_EQ(pread(fd, back, size, 0), (ssize_t)size);
  EXPECT_EQ(back[127], pattern[127]);
  EXPECT_EQ(back[128], 0xa5);
  EXPECT_EQ(back[383], 0xa5);
  EXPECT_EQ(back[384], pattern[384]);
  EXPECT_EQ(cudaDestroyExternalMemory(ext), kInvalidResourceHandle);
  close(fd);
}

TEST(CudaExternalMemory, Validation) {
  ExtMemHandleDesc desc{};
  desc.type = 2;  // Win32: not modelled
  desc.size = 4096;
  void *ext = nullptr;
  EXPECT_EQ(cudaImportExternalMemory(&ext, &desc), kNotSupported);
  EXPECT_EQ(cudaImportExternalMemory(nullptr, &desc), kInvalidValue);
  EXPECT_EQ(cudaImportExternalMemory(&ext, nullptr), kInvalidValue);
  desc.type = kOpaqueFd;
  desc.handle.fd = -1;
  EXPECT_EQ(cudaImportExternalMemory(&ext, &desc), kInvalidValue);
  ExtMemBufferDesc buffer{};
  void *dev = nullptr;
  EXPECT_EQ(cudaExternalMemoryGetMappedBuffer(&dev, nullptr, &buffer),
            kInvalidResourceHandle);
}

TEST(CudaExternalSemaphore, EventfdSignalWait) {
  int fd = eventfd(0, 0);
  ASSERT_GE(fd, 0);
  ExtSemHandleDesc desc{};
  desc.type = kTimelineFd;
  desc.handle.fd = fd;
  desc.flags = 0;
  void *sem = nullptr;
  ASSERT_EQ(cudaImportExternalSemaphore(&sem, &desc), 0);
  ExtSemParams params{};
  params.params.fence.value = 3;
  const void *sems[] = {sem};
  ASSERT_EQ(cudaSignalExternalSemaphoresAsync(sems, &params, 1, nullptr), 0);
  ASSERT_EQ(cudaWaitExternalSemaphoresAsync(sems, &params, 1, nullptr), 0);
  EXPECT_EQ(cudaSignalExternalSemaphoresAsync(nullptr, &params, 1, nullptr),
            kInvalidValue);
  const void *bad[] = {nullptr};
  EXPECT_EQ(cudaSignalExternalSemaphoresAsync(bad, &params, 1, nullptr),
            kInvalidResourceHandle);
  EXPECT_EQ(cudaSignalExternalSemaphoresAsync(sems, &params, 0, nullptr), 0);
  ASSERT_EQ(cudaDestroyExternalSemaphore(sem), 0);
  EXPECT_EQ(cudaDestroyExternalSemaphore(sem), kInvalidResourceHandle);
  close(fd);

  ExtSemHandleDesc win{};
  win.type = 2;
  void *sem2 = nullptr;
  EXPECT_EQ(cudaImportExternalSemaphore(&sem2, &win), kNotSupported);
}
