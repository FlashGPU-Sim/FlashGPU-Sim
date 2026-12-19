// Driver-API tests for virtual memory, multicast, external memory /
// semaphore and green contexts.  Uses the vendored driver header so the
// test also pins the public ABI layouts.
#define _GNU_SOURCE
#include <gtest/gtest.h>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include "../../../libcuda/cuda_api.h"

namespace {
constexpr size_t kGranule = 64 * 1024;

CUmemAllocationProp device_prop(unsigned handle_types = 0) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.requestedHandleTypes = (CUmemAllocationHandleType)handle_types;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = 0;
  return prop;
}
CUmemAccessDesc rw_desc() {
  CUmemAccessDesc desc{};
  desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  desc.location.id = 0;
  desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  return desc;
}
struct VmAlloc {
  CUmemGenericAllocationHandle handle = 0;
  CUdeviceptr va = 0;
  size_t size = 0;
  void create(size_t bytes, unsigned handle_types = 0) {
    size = bytes;
    auto prop = device_prop(handle_types);
    ASSERT_EQ(cuMemCreate(&handle, size, &prop, 0), CUDA_SUCCESS);
    ASSERT_EQ(cuMemAddressReserve(&va, size, 0, 0, 0), CUDA_SUCCESS);
    ASSERT_EQ(cuMemMap(va, size, 0, handle, 0), CUDA_SUCCESS);
    auto desc = rw_desc();
    ASSERT_EQ(cuMemSetAccess(va, size, &desc, 1), CUDA_SUCCESS);
  }
  void destroy() {
    if (va) {
      cuMemUnmap(va, size);
      cuMemAddressFree(va, size);
      va = 0;
    }
    if (handle) {
      cuMemRelease(handle);
      handle = 0;
    }
  }
  ~VmAlloc() { destroy(); }
};
}  // namespace

TEST(VirtualMemory, GranularityAndValidation) {
  ASSERT_EQ(cuInit(0), CUDA_SUCCESS);
  CUdevice dev = -1;
  ASSERT_EQ(cuDeviceGet(&dev, 0), CUDA_SUCCESS);
  EXPECT_EQ(dev, 0);
  int supported = 0;
  ASSERT_EQ(cuDeviceGetAttribute(
                &supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                dev),
            CUDA_SUCCESS);
  EXPECT_EQ(supported, 1);
  ASSERT_EQ(cuDeviceGetAttribute(&supported,
                                 CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, dev),
            CUDA_SUCCESS);
  EXPECT_EQ(supported, 1);
  auto prop = device_prop();
  size_t granule = 0;
  ASSERT_EQ(cuMemGetAllocationGranularity(
                &granule, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
            CUDA_SUCCESS);
  EXPECT_EQ(granule, kGranule);
  size_t recommended = 0;
  ASSERT_EQ(cuMemGetAllocationGranularity(
                &recommended, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED),
            CUDA_SUCCESS);
  EXPECT_GE(recommended, granule);
  CUmemGenericAllocationHandle handle = 0;
  EXPECT_NE(cuMemCreate(&handle, 12345, &prop, 0), CUDA_SUCCESS);
  EXPECT_NE(cuMemCreate(&handle, kGranule, nullptr, 0), CUDA_SUCCESS);
}

TEST(VirtualMemory, AliasAccessAndRemap) {
  VmAlloc a;
  a.create(kGranule);
  // Second VA aliasing the same physical allocation.
  CUdeviceptr alias = 0;
  ASSERT_EQ(cuMemAddressReserve(&alias, kGranule, 0, 0, 0), CUDA_SUCCESS);
  ASSERT_EQ(cuMemMap(alias, kGranule, 0, a.handle, 0), CUDA_SUCCESS);
  // Fresh mappings have no access: copies must fail until SetAccess.
  int value = 0x12345678;
  EXPECT_NE(cuMemcpyHtoD(alias, &value, sizeof(value)), CUDA_SUCCESS);
  auto desc = rw_desc();
  ASSERT_EQ(cuMemSetAccess(alias, kGranule, &desc, 1), CUDA_SUCCESS);
  unsigned long long flags = 0;
  CUmemLocation loc{CU_MEM_LOCATION_TYPE_DEVICE, 0};
  ASSERT_EQ(cuMemGetAccess(&flags, &loc, alias), CUDA_SUCCESS);
  EXPECT_EQ(flags, (unsigned long long)CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
  ASSERT_EQ(cuMemcpyHtoD(alias, &value, sizeof(value)), CUDA_SUCCESS);
  int readback = 0;
  ASSERT_EQ(cuMemcpyDtoH(&readback, a.va, sizeof(readback)), CUDA_SUCCESS);
  EXPECT_EQ(readback, value);
  // Read-only access blocks writes but not reads.
  desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READ;
  ASSERT_EQ(cuMemSetAccess(alias, kGranule, &desc, 1), CUDA_SUCCESS);
  EXPECT_NE(cuMemcpyHtoD(alias, &value, sizeof(value)), CUDA_SUCCESS);
  ASSERT_EQ(cuMemcpyDtoH(&readback, alias, sizeof(readback)), CUDA_SUCCESS);
  // Unmap + remap preserves contents; double-map and bad unmap fail.
  ASSERT_EQ(cuMemUnmap(alias, kGranule), CUDA_SUCCESS);
  EXPECT_NE(cuMemUnmap(alias, kGranule), CUDA_SUCCESS);
  EXPECT_NE(cuMemcpyDtoH(&readback, alias, sizeof(readback)), CUDA_SUCCESS);
  ASSERT_EQ(cuMemMap(alias, kGranule, 0, a.handle, 0), CUDA_SUCCESS);
  EXPECT_NE(cuMemMap(alias, kGranule, 0, a.handle, 0), CUDA_SUCCESS);
  desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  ASSERT_EQ(cuMemSetAccess(alias, kGranule, &desc, 1), CUDA_SUCCESS);
  readback = 0;
  ASSERT_EQ(cuMemcpyDtoH(&readback, alias, sizeof(readback)), CUDA_SUCCESS);
  EXPECT_EQ(readback, value);
  // Retain + properties round-trip.
  CUmemGenericAllocationHandle retained = 0;
  ASSERT_EQ(cuMemRetainAllocationHandle(&retained, (void *)(alias + 16)),
            CUDA_SUCCESS);
  EXPECT_EQ(retained, a.handle);
  CUmemAllocationProp prop{};
  ASSERT_EQ(cuMemGetAllocationPropertiesFromHandle(&prop, retained),
            CUDA_SUCCESS);
  EXPECT_EQ(prop.type, CU_MEM_ALLOCATION_TYPE_PINNED);
  EXPECT_EQ(prop.location.id, 0);
  ASSERT_EQ(cuMemRelease(retained), CUDA_SUCCESS);
  cuMemUnmap(alias, kGranule);
  cuMemAddressFree(alias, kGranule);
}

TEST(VirtualMemory, ShareableHandleExportImport) {
  VmAlloc a;
  a.create(kGranule, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
  int value = 0x0badf00d;
  ASSERT_EQ(cuMemcpyHtoD(a.va, &value, sizeof(value)), CUDA_SUCCESS);
  int fd = -1;
  ASSERT_EQ(cuMemExportToShareableHandle(
                &fd, a.handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0),
            CUDA_SUCCESS);
  ASSERT_GE(fd, 0);
  CUmemGenericAllocationHandle imported = 0;
  ASSERT_EQ(cuMemImportFromShareableHandle(
                &imported, &fd, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR),
            CUDA_SUCCESS);
  CUdeviceptr va = 0;
  ASSERT_EQ(cuMemAddressReserve(&va, kGranule, 0, 0, 0), CUDA_SUCCESS);
  ASSERT_EQ(cuMemMap(va, kGranule, 0, imported, 0), CUDA_SUCCESS);
  auto desc = rw_desc();
  ASSERT_EQ(cuMemSetAccess(va, kGranule, &desc, 1), CUDA_SUCCESS);
  int readback = 0;
  ASSERT_EQ(cuMemcpyDtoH(&readback, va, sizeof(readback)), CUDA_SUCCESS);
  EXPECT_EQ(readback, value);
  // Coherent both ways through the shared mapping.
  int value2 = 0x13572468;
  ASSERT_EQ(cuMemcpyHtoD(va, &value2, sizeof(value2)), CUDA_SUCCESS);
  ASSERT_EQ(cuMemcpyDtoH(&readback, a.va, sizeof(readback)), CUDA_SUCCESS);
  EXPECT_EQ(readback, value2);
  cuMemUnmap(va, kGranule);
  cuMemAddressFree(va, kGranule);
  cuMemRelease(imported);
  close(fd);
}

TEST(Multicast, BroadcastStoreAndUnbind) {
  VmAlloc a, b;
  a.create(kGranule);
  b.create(kGranule);
  CUmulticastObjectProp prop{};
  prop.numDevices = 2;
  prop.size = kGranule;
  size_t granule = 0;
  ASSERT_EQ(cuMulticastGetGranularity(&granule, &prop,
                                      CU_MULTICAST_GRANULARITY_MINIMUM),
            CUDA_SUCCESS);
  EXPECT_EQ(granule, kGranule);
  CUmemGenericAllocationHandle mc = 0;
  ASSERT_EQ(cuMulticastCreate(&mc, &prop), CUDA_SUCCESS);
  // Binding before any device is added fails.
  EXPECT_NE(cuMulticastBindMem(mc, 0, a.handle, 0, kGranule, 0), CUDA_SUCCESS);
  ASSERT_EQ(cuMulticastAddDevice(mc, 0), CUDA_SUCCESS);
  ASSERT_EQ(cuMulticastAddDevice(mc, 0), CUDA_SUCCESS);
  EXPECT_NE(cuMulticastAddDevice(mc, 0), CUDA_SUCCESS);  // team full
  ASSERT_EQ(cuMulticastBindMem(mc, 0, a.handle, 0, kGranule, 0), CUDA_SUCCESS);
  ASSERT_EQ(cuMulticastBindMem(mc, 0, b.handle, 0, kGranule, 0), CUDA_SUCCESS);
  CUdeviceptr mc_va = 0;
  ASSERT_EQ(cuMemAddressReserve(&mc_va, kGranule, 0, 0, 0), CUDA_SUCCESS);
  ASSERT_EQ(cuMemMap(mc_va, kGranule, 0, mc, 0), CUDA_SUCCESS);
  auto desc = rw_desc();
  ASSERT_EQ(cuMemSetAccess(mc_va, kGranule, &desc, 1), CUDA_SUCCESS);
  float value = 3.25f;
  ASSERT_EQ(cuMemcpyHtoD(mc_va, &value, sizeof(value)), CUDA_SUCCESS);
  float ra = 0, rb = 0;
  ASSERT_EQ(cuMemcpyDtoH(&ra, a.va, sizeof(ra)), CUDA_SUCCESS);
  ASSERT_EQ(cuMemcpyDtoH(&rb, b.va, sizeof(rb)), CUDA_SUCCESS);
  EXPECT_EQ(ra, value);
  EXPECT_EQ(rb, value);
  ASSERT_EQ(cuMulticastUnbind(mc, 0, 0, kGranule), CUDA_SUCCESS);
  value = 9.5f;
  ASSERT_EQ(cuMemcpyHtoD(mc_va, &value, sizeof(value)), CUDA_SUCCESS);
  ASSERT_EQ(cuMemcpyDtoH(&ra, a.va, sizeof(ra)), CUDA_SUCCESS);
  ASSERT_EQ(cuMemcpyDtoH(&rb, b.va, sizeof(rb)), CUDA_SUCCESS);
  // One binding was removed; exactly one allocation keeps the old value.
  EXPECT_TRUE((ra == 3.25f) != (rb == 3.25f));
  cuMemUnmap(mc_va, kGranule);
  cuMemAddressFree(mc_va, kGranule);
  cuMemRelease(mc);
}

TEST(ExternalMemory, FdImportCoherence) {
#ifdef __linux__
  int fd = memfd_create("flashgpu-ext-test", MFD_CLOEXEC);
  ASSERT_GE(fd, 0);
  ASSERT_EQ(ftruncate(fd, (off_t)kGranule), 0);
  int *host = (int *)mmap(nullptr, kGranule, PROT_READ | PROT_WRITE,
                          MAP_SHARED, fd, 0);
  ASSERT_NE(host, MAP_FAILED);
  host[0] = 0x24681357;
  CUDA_EXTERNAL_MEMORY_HANDLE_DESC desc{};
  desc.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
  desc.handle.fd = fd;
  desc.size = kGranule;
  desc.flags = CUDA_EXTERNAL_MEMORY_DEDICATED;
  CUexternalMemory ext = nullptr;
  ASSERT_EQ(cuImportExternalMemory(&ext, &desc), CUDA_SUCCESS);
  CUDA_EXTERNAL_MEMORY_BUFFER_DESC buf{};
  buf.offset = 0;
  buf.size = kGranule;
  CUdeviceptr dev_ptr = 0;
  ASSERT_EQ(cuExternalMemoryGetMappedBuffer(&dev_ptr, ext, &buf),
            CUDA_SUCCESS);
  int readback = 0;
  ASSERT_EQ(cuMemcpyDtoH(&readback, dev_ptr, sizeof(readback)), CUDA_SUCCESS);
  EXPECT_EQ(readback, 0x24681357);
  int value = 0x10203040;
  ASSERT_EQ(cuMemcpyHtoD(dev_ptr, &value, sizeof(value)), CUDA_SUCCESS);
  EXPECT_EQ(host[0], value);
  ASSERT_EQ(cuMemFree(dev_ptr), CUDA_SUCCESS);
  ASSERT_EQ(cuDestroyExternalMemory(ext), CUDA_SUCCESS);
  EXPECT_NE(cuDestroyExternalMemory(ext), CUDA_SUCCESS);
  munmap(host, kGranule);
  close(fd);
#endif
}

TEST(ExternalSemaphore, TimelineSignalWait) {
#ifdef __linux__
  int fd = memfd_create("flashgpu-sem-test", MFD_CLOEXEC);
  ASSERT_GE(fd, 0);
  CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC desc{};
  desc.type = CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD;
  desc.handle.fd = fd;
  CUexternalSemaphore sem = nullptr;
  ASSERT_EQ(cuImportExternalSemaphore(&sem, &desc), CUDA_SUCCESS);
  CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS signal{};
  signal.params.fence.value = 7;
  ASSERT_EQ(cuSignalExternalSemaphoresAsync(&sem, &signal, 1, nullptr),
            CUDA_SUCCESS);
  CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS wait{};
  wait.params.fence.value = 7;
  ASSERT_EQ(cuWaitExternalSemaphoresAsync(&sem, &wait, 1, nullptr),
            CUDA_SUCCESS);
  ASSERT_EQ(cuDestroyExternalSemaphore(sem), CUDA_SUCCESS);
  close(fd);
#endif
}

TEST(GreenContext, SplitCreateStream) {
  CUdevResource full{};
  ASSERT_EQ(cuDeviceGetDevResource(0, &full, CU_DEV_RESOURCE_TYPE_SM),
            CUDA_SUCCESS);
  ASSERT_GT(full.sm.smCount, 1u);
  unsigned nb_groups = 0;
  ASSERT_EQ(cuDevSmResourceSplitByCount(nullptr, &nb_groups, &full, nullptr, 0,
                                        1),
            CUDA_SUCCESS);
  EXPECT_EQ(nb_groups, full.sm.smCount);
  CUdevResource parts[2]{};
  CUdevResource remaining{};
  nb_groups = 2;
  unsigned min_count = full.sm.smCount / 2;
  ASSERT_EQ(cuDevSmResourceSplitByCount(parts, &nb_groups, &full, &remaining,
                                        0, min_count),
            CUDA_SUCCESS);
  EXPECT_EQ(nb_groups, 2u);
  EXPECT_EQ(parts[0].sm.smCount + parts[1].sm.smCount, full.sm.smCount);
  EXPECT_EQ(remaining.sm.smCount, 0u);
  CUdevResourceDesc desc = nullptr;
  ASSERT_EQ(cuDevResourceGenerateDesc(&desc, &parts[0], 1), CUDA_SUCCESS);
  CUgreenCtx green = nullptr;
  ASSERT_EQ(cuGreenCtxCreate(&green, desc, 0, CU_GREEN_CTX_DEFAULT_STREAM),
            CUDA_SUCCESS);
  CUdevResource got{};
  ASSERT_EQ(cuGreenCtxGetDevResource(green, &got, CU_DEV_RESOURCE_TYPE_SM),
            CUDA_SUCCESS);
  EXPECT_EQ(got.sm.smCount, parts[0].sm.smCount);
  CUcontext ctx = nullptr;
  ASSERT_EQ(cuCtxFromGreenCtx(&ctx, green), CUDA_SUCCESS);
  ASSERT_NE(ctx, nullptr);
  ASSERT_EQ(cuCtxPushCurrent(ctx), CUDA_SUCCESS);
  CUcontext current = nullptr;
  ASSERT_EQ(cuCtxGetCurrent(&current), CUDA_SUCCESS);
  EXPECT_EQ(current, ctx);
  CUdevResource ctx_res{};
  ASSERT_EQ(cuCtxGetDevResource(ctx, &ctx_res, CU_DEV_RESOURCE_TYPE_SM),
            CUDA_SUCCESS);
  EXPECT_EQ(ctx_res.sm.smCount, parts[0].sm.smCount);
  CUcontext popped = nullptr;
  ASSERT_EQ(cuCtxPopCurrent(&popped), CUDA_SUCCESS);
  EXPECT_EQ(popped, ctx);
  CUstream stream = nullptr;
  ASSERT_EQ(cuGreenCtxStreamCreate(&stream, green, CU_STREAM_NON_BLOCKING, 0),
            CUDA_SUCCESS);
  CUgreenCtx stream_green = nullptr;
  ASSERT_EQ(cuStreamGetGreenCtx(stream, &stream_green), CUDA_SUCCESS);
  EXPECT_EQ(stream_green, green);
  CUevent event = nullptr;
  ASSERT_EQ(cuEventCreate(&event, 0), CUDA_SUCCESS);
  ASSERT_EQ(cuGreenCtxRecordEvent(green, event), CUDA_SUCCESS);
  ASSERT_EQ(cuGreenCtxWaitEvent(green, event), CUDA_SUCCESS);
  ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
  ASSERT_EQ(cuEventSynchronize(event), CUDA_SUCCESS);
  cuEventDestroy(event);
  cuStreamDestroy(stream);
  ASSERT_EQ(cuGreenCtxDestroy(green), CUDA_SUCCESS);
  EXPECT_NE(cuGreenCtxDestroy(green), CUDA_SUCCESS);
}

TEST(DriverCore, ContextAllocMemcpyMemset) {
  CUcontext ctx = nullptr;
  ASSERT_EQ(cuCtxCreate(&ctx, 0, 0), CUDA_SUCCESS);
  CUdeviceptr ptr = 0;
  ASSERT_EQ(cuMemAlloc(&ptr, 4096), CUDA_SUCCESS);
  ASSERT_EQ(cuMemsetD32(ptr, 0xdeadbeef, 16), CUDA_SUCCESS);
  unsigned values[16] = {};
  ASSERT_EQ(cuMemcpyDtoH(values, ptr, sizeof(values)), CUDA_SUCCESS);
  for (unsigned v : values) EXPECT_EQ(v, 0xdeadbeefu);
  CUdeviceptr base = 0;
  size_t size = 0;
  ASSERT_EQ(cuMemGetAddressRange(&base, &size, ptr + 8), CUDA_SUCCESS);
  EXPECT_EQ(base, ptr);
  EXPECT_EQ(size, 4096u);
  size_t free_bytes = 0, total = 0;
  ASSERT_EQ(cuMemGetInfo(&free_bytes, &total), CUDA_SUCCESS);
  EXPECT_GT(total, 0u);
  EXPECT_LE(free_bytes, total);
  ASSERT_EQ(cuMemFree(ptr), CUDA_SUCCESS);
  CUcontext popped = nullptr;
  ASSERT_EQ(cuCtxPopCurrent(&popped), CUDA_SUCCESS);
  EXPECT_EQ(popped, ctx);
  ASSERT_EQ(cuCtxDestroy(ctx), CUDA_SUCCESS);
  EXPECT_NE(cuCtxPushCurrent(ctx), CUDA_SUCCESS);
}
