#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

// cudaMemcpyToSymbolAsync/cudaMemcpyFromSymbolAsync and the related symbol
// APIs: host and device peers, stream ordering, offsets, and
// cudaGetSymbolAddress/cudaGetSymbolSize.
namespace {
constexpr int kCount = 64;
__constant__ float symbol_coeff[kCount];
__device__ float symbol_values[kCount];

__global__ void scale_by_coeff(float *out, float factor) {
  const int i = threadIdx.x;
  if (i < kCount) {
    symbol_values[i] = symbol_coeff[i] * factor;
    out[i] = symbol_values[i];
  }
}

std::vector<float> ramp(float base) {
  std::vector<float> values(kCount);
  for (int i = 0; i < kCount; ++i) values[i] = base + static_cast<float>(i);
  return values;
}

void expect_scaled(const std::vector<float> &got,
                   const std::vector<float> &coeff, float factor) {
  ASSERT_EQ(got.size(), coeff.size());
  for (int i = 0; i < kCount; ++i)
    EXPECT_FLOAT_EQ(got[i], coeff[i] * factor) << "index " << i;
}
}  // namespace

TEST(CudaSymbolMemcpy, AsyncHostToConstantOnStream) {
  const std::vector<float> coeff = ramp(1.0f);
  float *device_out = nullptr;
  ASSERT_EQ(cudaMalloc(&device_out, kCount * sizeof(float)), cudaSuccess);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  ASSERT_EQ(cudaMemcpyToSymbolAsync(symbol_coeff, coeff.data(),
                                    kCount * sizeof(float), 0,
                                    cudaMemcpyHostToDevice, stream),
            cudaSuccess);
  scale_by_coeff<<<1, kCount, 0, stream>>>(device_out, 2.0f);
  std::vector<float> from_symbol(kCount, -1.0f);
  ASSERT_EQ(cudaMemcpyFromSymbolAsync(from_symbol.data(), symbol_values,
                                      kCount * sizeof(float), 0,
                                      cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  expect_scaled(from_symbol, coeff, 2.0f);

  std::vector<float> from_kernel(kCount, -1.0f);
  ASSERT_EQ(cudaMemcpy(from_kernel.data(), device_out,
                       kCount * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess);
  expect_scaled(from_kernel, coeff, 2.0f);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  EXPECT_EQ(cudaFree(device_out), cudaSuccess);
}

TEST(CudaSymbolMemcpy, AsyncDeviceToDevice) {
  const std::vector<float> coeff = ramp(100.0f);
  float *device_coeff = nullptr;
  float *device_copy = nullptr;
  float *device_out = nullptr;
  ASSERT_EQ(cudaMalloc(&device_coeff, kCount * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&device_copy, kCount * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&device_out, kCount * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(device_coeff, coeff.data(), kCount * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);

  // Device-to-device into __constant__ memory, then back out of the
  // __device__ array the kernel filled, both on the default stream.
  ASSERT_EQ(cudaMemcpyToSymbolAsync(symbol_coeff, device_coeff,
                                    kCount * sizeof(float), 0,
                                    cudaMemcpyDeviceToDevice),
            cudaSuccess);
  scale_by_coeff<<<1, kCount>>>(device_out, 3.0f);
  ASSERT_EQ(cudaMemcpyFromSymbolAsync(device_copy, symbol_values,
                                      kCount * sizeof(float), 0,
                                      cudaMemcpyDeviceToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<float> got(kCount, -1.0f);
  ASSERT_EQ(cudaMemcpy(got.data(), device_copy, kCount * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  expect_scaled(got, coeff, 3.0f);
  EXPECT_EQ(cudaFree(device_coeff), cudaSuccess);
  EXPECT_EQ(cudaFree(device_copy), cudaSuccess);
  EXPECT_EQ(cudaFree(device_out), cudaSuccess);
}

TEST(CudaSymbolMemcpy, OffsetAndDefaultKind) {
  std::vector<float> coeff = ramp(1000.0f);
  ASSERT_EQ(cudaMemcpyToSymbol(symbol_coeff, coeff.data(),
                               kCount * sizeof(float)),
            cudaSuccess);
  // Overwrite the second half through an offset device-to-device copy with
  // the transfer direction inferred from the peer pointer.
  const std::vector<float> tail = ramp(2000.0f);
  float *device_tail = nullptr;
  ASSERT_EQ(cudaMalloc(&device_tail, (kCount / 2) * sizeof(float)),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(device_tail, tail.data(),
                       (kCount / 2) * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpyToSymbolAsync(
                symbol_coeff, device_tail, (kCount / 2) * sizeof(float),
                (kCount / 2) * sizeof(float), cudaMemcpyDefault),
            cudaSuccess);
  for (int i = 0; i < kCount / 2; ++i) coeff[kCount / 2 + i] = tail[i];

  float *device_out = nullptr;
  ASSERT_EQ(cudaMalloc(&device_out, kCount * sizeof(float)), cudaSuccess);
  scale_by_coeff<<<1, kCount>>>(device_out, 1.0f);
  std::vector<float> got(kCount, -1.0f);
  ASSERT_EQ(cudaMemcpyFromSymbolAsync(got.data(), symbol_values,
                                      kCount * sizeof(float), 0,
                                      cudaMemcpyDefault),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  expect_scaled(got, coeff, 1.0f);
  EXPECT_EQ(cudaFree(device_tail), cudaSuccess);
  EXPECT_EQ(cudaFree(device_out), cudaSuccess);
}

TEST(CudaSymbolMemcpy, GetSymbolAddressAndSize) {
  void *address = nullptr;
  size_t size = 0;
  ASSERT_EQ(cudaGetSymbolAddress(&address, symbol_coeff), cudaSuccess);
  EXPECT_NE(address, nullptr);
  ASSERT_EQ(cudaGetSymbolSize(&size, symbol_coeff), cudaSuccess);
  EXPECT_EQ(size, kCount * sizeof(float));
  ASSERT_EQ(cudaGetSymbolSize(&size, symbol_values), cudaSuccess);
  EXPECT_EQ(size, kCount * sizeof(float));

  // The reported address must alias the symbol: writing through it changes
  // what the kernel reads from __constant__ memory.
  const std::vector<float> coeff = ramp(7.0f);
  ASSERT_EQ(cudaMemcpy(address, coeff.data(), kCount * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  float *device_out = nullptr;
  ASSERT_EQ(cudaMalloc(&device_out, kCount * sizeof(float)), cudaSuccess);
  scale_by_coeff<<<1, kCount>>>(device_out, 5.0f);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<float> got(kCount, -1.0f);
  ASSERT_EQ(cudaMemcpy(got.data(), device_out, kCount * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  expect_scaled(got, coeff, 5.0f);
  EXPECT_EQ(cudaFree(device_out), cudaSuccess);
}

TEST(CudaSymbolMemcpy, InvalidArguments) {
  float host_value = 1.0f;
  EXPECT_EQ(cudaMemcpyToSymbolAsync(symbol_coeff, &host_value, sizeof(float),
                                    0, cudaMemcpyDeviceToHost),
            cudaErrorInvalidMemcpyDirection);
  EXPECT_EQ(cudaMemcpyFromSymbolAsync(&host_value, symbol_values,
                                      sizeof(float), 0,
                                      cudaMemcpyHostToDevice),
            cudaErrorInvalidMemcpyDirection);
  EXPECT_EQ(cudaGetSymbolAddress(nullptr, symbol_coeff),
            cudaErrorInvalidValue);
  EXPECT_EQ(cudaGetSymbolSize(nullptr, symbol_values),
            cudaErrorInvalidValue);
  // Null and unregistered symbols are errors, not crashes.
  void *address = nullptr;
  size_t size = 0;
  EXPECT_EQ(cudaGetSymbolAddress(&address, nullptr),
            cudaErrorInvalidSymbol);
  EXPECT_EQ(cudaGetSymbolSize(&size, nullptr), cudaErrorInvalidSymbol);
  int not_a_symbol = 0;
  EXPECT_EQ(cudaGetSymbolAddress(&address, &not_a_symbol),
            cudaErrorInvalidSymbol);
  EXPECT_EQ(cudaGetSymbolSize(&size, &not_a_symbol),
            cudaErrorInvalidSymbol);
  EXPECT_EQ(cudaMemcpyToSymbolAsync(&not_a_symbol, &host_value,
                                    sizeof(float)),
            cudaErrorInvalidSymbol);
  EXPECT_EQ(cudaMemcpyFromSymbolAsync(&host_value, &not_a_symbol,
                                      sizeof(float)),
            cudaErrorInvalidSymbol);
  // Out-of-bounds offset/count are rejected upfront.
  std::vector<float> too_big(kCount + 1, 0.0f);
  EXPECT_EQ(cudaMemcpyToSymbolAsync(symbol_coeff, too_big.data(),
                                    too_big.size() * sizeof(float)),
            cudaErrorInvalidValue);
  EXPECT_EQ(cudaMemcpyToSymbolAsync(symbol_coeff, &host_value, sizeof(float),
                                    kCount * sizeof(float)),
            cudaErrorInvalidValue);
  EXPECT_EQ(cudaMemcpyFromSymbolAsync(&host_value, symbol_values,
                                      sizeof(float),
                                      kCount * sizeof(float)),
            cudaErrorInvalidValue);
  // Leave no sticky error behind for later tests.
  EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidValue);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

TEST(CudaSymbolMemcpy, ZeroCountAndSentinelStreams) {
  EXPECT_EQ(cudaMemcpyToSymbolAsync(symbol_coeff, nullptr, 0, 0,
                                    cudaMemcpyDefault),
            cudaSuccess);
  EXPECT_EQ(cudaMemcpyFromSymbolAsync(nullptr, symbol_values, 0, 0,
                                      cudaMemcpyDefault),
            cudaSuccess);
  const std::vector<float> coeff = ramp(3.0f);
  EXPECT_EQ(cudaMemcpyToSymbolAsync(symbol_coeff, coeff.data(),
                                    kCount * sizeof(float), 0,
                                    cudaMemcpyHostToDevice, cudaStreamLegacy),
            cudaSuccess);
  EXPECT_EQ(cudaStreamSynchronize(cudaStreamLegacy), cudaSuccess);
  EXPECT_EQ(cudaMemcpyToSymbolAsync(symbol_coeff, coeff.data(),
                                    kCount * sizeof(float), 0,
                                    cudaMemcpyHostToDevice,
                                    cudaStreamPerThread),
            cudaSuccess);
  EXPECT_EQ(cudaStreamSynchronize(cudaStreamPerThread), cudaSuccess);
}

TEST(CudaSymbolMemcpy, StreamOrdering) {
  // kernel -> async symbol write -> kernel on one stream: the first kernel
  // must observe the old coefficients, the second the new ones. An
  // implementation that performed the copy immediately on the host would
  // clobber the first kernel's input.
  const std::vector<float> before = ramp(10.0f);
  const std::vector<float> after = ramp(20.0f);
  ASSERT_EQ(cudaMemcpyToSymbol(symbol_coeff, before.data(),
                               kCount * sizeof(float)),
            cudaSuccess);
  float *device_first = nullptr;
  float *device_second = nullptr;
  ASSERT_EQ(cudaMalloc(&device_first, kCount * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&device_second, kCount * sizeof(float)), cudaSuccess);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  scale_by_coeff<<<1, kCount, 0, stream>>>(device_first, 1.0f);
  ASSERT_EQ(cudaMemcpyToSymbolAsync(symbol_coeff, after.data(),
                                    kCount * sizeof(float), 0,
                                    cudaMemcpyHostToDevice, stream),
            cudaSuccess);
  scale_by_coeff<<<1, kCount, 0, stream>>>(device_second, 1.0f);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::vector<float> first(kCount, -1.0f);
  std::vector<float> second(kCount, -1.0f);
  ASSERT_EQ(cudaMemcpy(first.data(), device_first, kCount * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(second.data(), device_second, kCount * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  expect_scaled(first, before, 1.0f);
  expect_scaled(second, after, 1.0f);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  EXPECT_EQ(cudaFree(device_first), cudaSuccess);
  EXPECT_EQ(cudaFree(device_second), cudaSuccess);
}

TEST(CudaSymbolMemcpy, DeviceSymbolAddressAndFromOffset) {
  void *address = nullptr;
  ASSERT_EQ(cudaGetSymbolAddress(&address, symbol_values), cudaSuccess);
  EXPECT_NE(address, nullptr);
  const std::vector<float> values = ramp(50.0f);
  // cudaMemcpyDefault must classify the symbol address as device memory.
  ASSERT_EQ(cudaMemcpy(address, values.data(), kCount * sizeof(float),
                       cudaMemcpyDefault),
            cudaSuccess);
  std::vector<float> tail(kCount / 2, -1.0f);
  ASSERT_EQ(cudaMemcpyFromSymbolAsync(tail.data(), symbol_values,
                                      (kCount / 2) * sizeof(float),
                                      (kCount / 2) * sizeof(float),
                                      cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (int i = 0; i < kCount / 2; ++i)
    EXPECT_FLOAT_EQ(tail[i], values[kCount / 2 + i]) << "index " << i;
}
