#include <cuda.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {
__global__ void fill_kernel(int *values, int value) {
  values[threadIdx.x] = value + static_cast<int>(threadIdx.x);
}

void corrupt_handle(char *reserved) { reserved[20] ^= 0x5a; }
}  // namespace

TEST(CudaIpcStreamAttach, MemHandleAliasesAllocationAndCloseIsRefcounted) {
  int *device = nullptr;
  ASSERT_EQ(cudaMalloc(&device, 4 * sizeof(int)), cudaSuccess);
  const int input[4] = {10, 20, 30, 40};
  ASSERT_EQ(cudaMemcpy(device, input, sizeof(input), cudaMemcpyHostToDevice),
            cudaSuccess);

  cudaIpcMemHandle_t handle;
  ASSERT_EQ(cudaIpcGetMemHandle(&handle, device), cudaSuccess);

  int *opened = nullptr;
  ASSERT_EQ(cudaIpcOpenMemHandle(reinterpret_cast<void **>(&opened), handle,
                                 cudaIpcMemLazyEnablePeerAccess),
            cudaSuccess);
  ASSERT_NE(opened, nullptr);
  int output[4] = {};
  ASSERT_EQ(cudaMemcpy(output, opened, sizeof(output),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(std::memcmp(input, output, sizeof(input)), 0);

  // Writes through the mapping are visible through the original pointer.
  const int replacement[4] = {1, 2, 3, 4};
  ASSERT_EQ(cudaMemcpy(opened, replacement, sizeof(replacement),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(output, device, sizeof(output),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(std::memcmp(replacement, output, sizeof(replacement)), 0);

  // A second open of the same handle needs its own close, and the allocation
  // cannot be freed while any imported mapping is still open.
  int *opened_again = nullptr;
  ASSERT_EQ(cudaIpcOpenMemHandle(reinterpret_cast<void **>(&opened_again),
                                 handle, cudaIpcMemLazyEnablePeerAccess),
            cudaSuccess);
  EXPECT_EQ(cudaFree(device), cudaErrorInvalidValue);
  EXPECT_EQ(cudaIpcCloseMemHandle(opened), cudaSuccess);
  EXPECT_EQ(cudaFree(device), cudaErrorInvalidValue);
  EXPECT_EQ(cudaIpcCloseMemHandle(opened_again), cudaSuccess);
  EXPECT_EQ(cudaIpcCloseMemHandle(opened_again),
            cudaErrorInvalidResourceHandle);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
  EXPECT_EQ(cudaFree(device), cudaErrorInvalidValue);
}

TEST(CudaIpcStreamAttach, MemHandleValidationFailsClosed) {
  int *device = nullptr;
  ASSERT_EQ(cudaMalloc(&device, 64), cudaSuccess);
  cudaIpcMemHandle_t handle;
  ASSERT_EQ(cudaIpcGetMemHandle(&handle, device), cudaSuccess);

  EXPECT_EQ(cudaIpcGetMemHandle(nullptr, device), cudaErrorInvalidValue);
  EXPECT_EQ(cudaIpcGetMemHandle(&handle, nullptr), cudaErrorInvalidValue);
  // Interior and host pointers are not allocation bases.
  EXPECT_EQ(cudaIpcGetMemHandle(&handle, device + 1),
            cudaErrorInvalidResourceHandle);
  int host_value = 0;
  EXPECT_EQ(cudaIpcGetMemHandle(&handle, &host_value),
            cudaErrorInvalidResourceHandle);
  // Closing the original allocation (never opened) is an error.
  EXPECT_EQ(cudaIpcCloseMemHandle(device), cudaErrorInvalidResourceHandle);
  EXPECT_EQ(cudaIpcCloseMemHandle(nullptr), cudaErrorInvalidValue);

  void *opened = reinterpret_cast<void *>(uintptr_t{0x1234});
  EXPECT_EQ(cudaIpcOpenMemHandle(&opened, handle, 0x8000u),
            cudaErrorInvalidValue);
  EXPECT_EQ(opened, nullptr);

  cudaIpcMemHandle_t corrupt = handle;
  corrupt_handle(corrupt.reserved);
  opened = reinterpret_cast<void *>(uintptr_t{0x1234});
  EXPECT_EQ(cudaIpcOpenMemHandle(&opened, corrupt,
                                 cudaIpcMemLazyEnablePeerAccess),
            cudaErrorInvalidResourceHandle);
  EXPECT_EQ(opened, nullptr);

  cudaIpcMemHandle_t zero{};
  EXPECT_EQ(cudaIpcOpenMemHandle(&opened, zero,
                                 cudaIpcMemLazyEnablePeerAccess),
            cudaErrorInvalidResourceHandle);
  EXPECT_EQ(opened, nullptr);

  // An event handle must not open as memory.
  cudaEvent_t event = nullptr;
  ASSERT_EQ(cudaEventCreateWithFlags(
                &event, cudaEventDisableTiming | cudaEventInterprocess),
            cudaSuccess);
  cudaIpcEventHandle_t event_handle;
  ASSERT_EQ(cudaIpcGetEventHandle(&event_handle, event), cudaSuccess);
  cudaIpcMemHandle_t wrong_kind;
  std::memcpy(&wrong_kind, &event_handle, sizeof(wrong_kind));
  EXPECT_EQ(cudaIpcOpenMemHandle(&opened, wrong_kind,
                                 cudaIpcMemLazyEnablePeerAccess),
            cudaErrorInvalidResourceHandle);
  EXPECT_EQ(cudaEventDestroy(event), cudaSuccess);

  // A handle minted before the allocation was freed is stale.
  ASSERT_EQ(cudaFree(device), cudaSuccess);
  EXPECT_EQ(cudaIpcOpenMemHandle(&opened, handle,
                                 cudaIpcMemLazyEnablePeerAccess),
            cudaErrorInvalidResourceHandle);
  EXPECT_EQ(opened, nullptr);
}

TEST(CudaIpcStreamAttach, EventHandleSharesCompletionState) {
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  cudaEvent_t event = nullptr;
  ASSERT_EQ(cudaEventCreateWithFlags(
                &event, cudaEventDisableTiming | cudaEventInterprocess),
            cudaSuccess);
  cudaIpcEventHandle_t handle;
  ASSERT_EQ(cudaIpcGetEventHandle(&handle, event), cudaSuccess);

  cudaEvent_t imported = nullptr;
  ASSERT_EQ(cudaIpcOpenEventHandle(&imported, handle), cudaSuccess);
  ASSERT_NE(imported, nullptr);
  EXPECT_NE(imported, event);

  int *device = nullptr;
  ASSERT_EQ(cudaMalloc(&device, 32 * sizeof(int)), cudaSuccess);
  fill_kernel<<<1, 32, 0, stream>>>(device, 7);
  ASSERT_EQ(cudaEventRecord(imported, stream), cudaSuccess);
  // Recording through the imported handle completes the exported event.
  ASSERT_EQ(cudaEventSynchronize(event), cudaSuccess);
  EXPECT_EQ(cudaEventQuery(imported), cudaSuccess);
  EXPECT_EQ(cudaStreamWaitEvent(stream, event, 0), cudaSuccess);
  EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  // Imported/exported IPC events carry no timing data.
  float elapsed = 0;
  EXPECT_EQ(cudaEventElapsedTime(&elapsed, event, imported),
            cudaErrorInvalidValue);

  // Destroying the imported handle leaves the exported event usable.
  EXPECT_EQ(cudaEventDestroy(imported), cudaSuccess);
  EXPECT_EQ(cudaEventDestroy(imported), cudaErrorInvalidValue);
  EXPECT_EQ(cudaEventQuery(event), cudaSuccess);
  EXPECT_EQ(cudaEventDestroy(event), cudaSuccess);

  // Opening after the exported event is destroyed fails closed.
  cudaEvent_t reopened = reinterpret_cast<cudaEvent_t>(uintptr_t{0x1234});
  EXPECT_EQ(cudaIpcOpenEventHandle(&reopened, handle),
            cudaErrorInvalidResourceHandle);
  EXPECT_EQ(reopened, nullptr);

  EXPECT_EQ(cudaFree(device), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(CudaIpcStreamAttach, EventHandleValidationFailsClosed) {
  // Interprocess without disable-timing is rejected at creation.
  cudaEvent_t event = nullptr;
  EXPECT_EQ(cudaEventCreateWithFlags(&event, cudaEventInterprocess),
            cudaErrorInvalidValue);
  EXPECT_EQ(event, nullptr);
  EXPECT_EQ(cudaEventCreateWithFlags(&event, 0x8000), cudaErrorInvalidValue);

  // A plain event cannot be exported.
  ASSERT_EQ(cudaEventCreate(&event), cudaSuccess);
  cudaIpcEventHandle_t handle;
  EXPECT_EQ(cudaIpcGetEventHandle(&handle, event),
            cudaErrorInvalidResourceHandle);
  EXPECT_EQ(cudaIpcGetEventHandle(nullptr, event), cudaErrorInvalidValue);
  EXPECT_EQ(cudaEventDestroy(event), cudaSuccess);
  EXPECT_EQ(cudaEventDestroy(event), cudaErrorInvalidValue);
  EXPECT_EQ(cudaEventSynchronize(event), cudaErrorInvalidValue);

  ASSERT_EQ(cudaEventCreateWithFlags(
                &event, cudaEventDisableTiming | cudaEventInterprocess),
            cudaSuccess);
  ASSERT_EQ(cudaIpcGetEventHandle(&handle, event), cudaSuccess);
  cudaIpcEventHandle_t corrupt = handle;
  corrupt_handle(corrupt.reserved);
  cudaEvent_t imported = reinterpret_cast<cudaEvent_t>(uintptr_t{0x1234});
  EXPECT_EQ(cudaIpcOpenEventHandle(&imported, corrupt),
            cudaErrorInvalidResourceHandle);
  EXPECT_EQ(imported, nullptr);
  EXPECT_EQ(cudaIpcOpenEventHandle(nullptr, handle), cudaErrorInvalidValue);
  EXPECT_EQ(cudaEventDestroy(event), cudaSuccess);
}

TEST(CudaIpcStreamAttach, StreamAttachOrdersAndValidates) {
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  std::vector<int> host(64, 0);

  EXPECT_EQ(cudaStreamAttachMemAsync(stream, host.data(),
                                     host.size() * sizeof(int),
                                     cudaMemAttachSingle),
            cudaSuccess);
  EXPECT_EQ(cudaStreamAttachMemAsync(stream, host.data(),
                                     host.size() * sizeof(int),
                                     cudaMemAttachHost),
            cudaSuccess);
  EXPECT_EQ(cudaStreamAttachMemAsync(nullptr, host.data(),
                                     host.size() * sizeof(int),
                                     cudaMemAttachGlobal),
            cudaSuccess);

  // Work enqueued after the attach operations still runs in stream order.
  int *device = nullptr;
  ASSERT_EQ(cudaMalloc(&device, 32 * sizeof(int)), cudaSuccess);
  fill_kernel<<<1, 32, 0, stream>>>(device, 100);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  int output[32] = {};
  ASSERT_EQ(cudaMemcpy(output, device, sizeof(output),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int i = 0; i < 32; i++) EXPECT_EQ(output[i], 100 + i);

  // Device-only allocations are not attachable.
  EXPECT_EQ(cudaStreamAttachMemAsync(stream, device, 32 * sizeof(int),
                                     cudaMemAttachSingle),
            cudaErrorInvalidValue);
  EXPECT_EQ(cudaStreamAttachMemAsync(stream, nullptr, 64, cudaMemAttachHost),
            cudaErrorInvalidValue);
  EXPECT_EQ(cudaStreamAttachMemAsync(stream, host.data(), 0,
                                     cudaMemAttachHost),
            cudaErrorInvalidValue);
  EXPECT_EQ(cudaStreamAttachMemAsync(stream, host.data(), 64, 0),
            cudaErrorInvalidValue);
  EXPECT_EQ(cudaStreamAttachMemAsync(
                stream, host.data(), 64,
                cudaMemAttachGlobal | cudaMemAttachHost),
            cudaErrorInvalidValue);
  EXPECT_EQ(cudaStreamAttachMemAsync(
                stream, host.data(),
                std::numeric_limits<size_t>::max(), cudaMemAttachHost),
            cudaErrorInvalidValue);
  cudaStream_t bogus = reinterpret_cast<cudaStream_t>(uintptr_t{0x1234});
  EXPECT_EQ(cudaStreamAttachMemAsync(bogus, host.data(), 64,
                                     cudaMemAttachHost),
            cudaErrorInvalidValue);
  EXPECT_EQ(cudaStreamDestroy(bogus), cudaErrorInvalidValue);
  EXPECT_EQ(cudaStreamSynchronize(bogus), cudaErrorInvalidValue);

  EXPECT_EQ(cudaFree(device), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(CudaIpcStreamAttach, DriverApiRoundTrip) {
  ASSERT_EQ(cuInit(0), CUDA_SUCCESS);

  CUdeviceptr device = 0;
  ASSERT_EQ(cuMemAlloc(&device, 256), CUDA_SUCCESS);
  ASSERT_NE(device, 0u);
  CUipcMemHandle mem_handle;
  ASSERT_EQ(cuIpcGetMemHandle(&mem_handle, device), CUDA_SUCCESS);
  CUdeviceptr opened = 0;
  ASSERT_EQ(cuIpcOpenMemHandle(&opened, mem_handle,
                               CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS),
            CUDA_SUCCESS);
  EXPECT_NE(opened, 0u);
  EXPECT_EQ(cuMemFree(device), CUDA_ERROR_INVALID_VALUE);
  EXPECT_EQ(cuIpcCloseMemHandle(opened), CUDA_SUCCESS);
  EXPECT_EQ(cuIpcCloseMemHandle(opened), CUDA_ERROR_INVALID_HANDLE);
  EXPECT_EQ(cuMemFree(device), CUDA_SUCCESS);
  EXPECT_EQ(cuMemFree(device), CUDA_ERROR_INVALID_VALUE);
  EXPECT_EQ(cuIpcOpenMemHandle(&opened, mem_handle,
                               CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS),
            CUDA_ERROR_INVALID_HANDLE);
  EXPECT_EQ(opened, 0u);

  CUstream stream = nullptr;
  ASSERT_EQ(cuStreamCreate(&stream, CU_STREAM_DEFAULT), CUDA_SUCCESS);
  std::vector<int> host(16, 0);
  EXPECT_EQ(cuStreamAttachMemAsync(
                stream, reinterpret_cast<CUdeviceptr>(host.data()),
                host.size() * sizeof(int), CU_MEM_ATTACH_SINGLE),
            CUDA_SUCCESS);
  EXPECT_EQ(cuStreamAttachMemAsync(stream, 0, 64, CU_MEM_ATTACH_HOST),
            CUDA_ERROR_INVALID_VALUE);
  EXPECT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
  EXPECT_EQ(cuStreamQuery(stream), CUDA_SUCCESS);

  CUevent event = nullptr;
  ASSERT_EQ(cuEventCreate(&event,
                          CU_EVENT_DISABLE_TIMING | CU_EVENT_INTERPROCESS),
            CUDA_SUCCESS);
  CUipcEventHandle event_handle;
  ASSERT_EQ(cuIpcGetEventHandle(&event_handle, event), CUDA_SUCCESS);
  CUevent imported = nullptr;
  ASSERT_EQ(cuIpcOpenEventHandle(&imported, event_handle), CUDA_SUCCESS);
  ASSERT_EQ(cuEventRecord(imported, stream), CUDA_SUCCESS);
  EXPECT_EQ(cuEventSynchronize(event), CUDA_SUCCESS);
  EXPECT_EQ(cuEventQuery(imported), CUDA_SUCCESS);
  EXPECT_EQ(cuStreamWaitEvent(stream, event, 0), CUDA_SUCCESS);
  EXPECT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
  EXPECT_EQ(cuEventDestroy(imported), CUDA_SUCCESS);
  EXPECT_EQ(cuEventDestroy(event), CUDA_SUCCESS);
  EXPECT_EQ(cuIpcOpenEventHandle(&imported, event_handle),
            CUDA_ERROR_INVALID_HANDLE);
  EXPECT_EQ(imported, nullptr);

  // Managed allocation is not implemented; it must not fake success.
  CUdeviceptr managed = 0x1234;
  EXPECT_EQ(cuMemAllocManaged(&managed, 256, CU_MEM_ATTACH_GLOBAL),
            CUDA_ERROR_NOT_SUPPORTED);
  EXPECT_EQ(managed, 0u);

  EXPECT_EQ(cuStreamDestroy(stream), CUDA_SUCCESS);
}
