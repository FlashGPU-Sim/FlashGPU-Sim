#include <cuda.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <string>

// Reported device identity/capacity must be self-consistent across
// cudaDeviceProp, cudaDeviceGetAttribute, the driver API, and
// cudaMemGetInfo. Configs that name a known product are checked against
// that product's nominal capacity/topology; other configs (legacy
// fallbacks) only get the consistency invariants.
namespace {

constexpr int kDevice = 0;
constexpr uint64_t kGiB = 1024ull * 1024 * 1024;
constexpr uint64_t kMiB = 1024ull * 1024;

struct ExpectedDevice {
  const char *name;
  int multi_processor_count;
  uint64_t total_global_mem;
  int l2_cache_size;
  int memory_bus_width_bits;
  int memory_clock_khz;
  int boost_clock_khz;
};

// Nominal product values as configured in configs/*/gpgpusim.config.
// totalGlobalMem is nominal capacity, not driver-reserved usable bytes.
const ExpectedDevice kExpectedDevices[] = {
    {"NVIDIA H100 80GB HBM3", 132, 80 * kGiB, (int)(50 * kMiB), 5120,
     2619000, 1980000},
    {"NVIDIA H100 NVL", 132, 94 * kGiB, (int)(50 * kMiB), 6016, 2619000,
     1785000},
    {"NVIDIA H100 PCIe", 114, 80 * kGiB, (int)(50 * kMiB), 5120, 1593000,
     1755000},
    // Driver reports 6144-bit / 60 MiB; timing models 6016-bit / 58.75 MiB.
    {"NVIDIA H200 NVL", 132, 141 * kGiB, (int)(60 * kMiB), 6144, 3201000,
     1785000},
    {"NVIDIA H200", 132, 141 * kGiB, (int)(60 * kMiB), 6144, 3201000,
     1980000},
    {"NVIDIA B200", 148, 180 * kGiB, 132644864, 8192, 3996000, 1965000},
    {"NVIDIA GB200", 152, 186 * kGiB, 135528448, 8192, 3996000, 2062000},
};

int GetAttribute(cudaDeviceAttr attr) {
  int value = 0;
  EXPECT_EQ(cudaDeviceGetAttribute(&value, attr, kDevice), cudaSuccess);
  return value;
}

}  // namespace

TEST(DevicePropertiesTest, ReportsConsistentIdentityAndCapacity) {
  ASSERT_EQ(cudaSetDevice(kDevice), cudaSuccess);
  cudaDeviceProp prop{};
  ASSERT_EQ(cudaGetDeviceProperties(&prop, kDevice), cudaSuccess);

  EXPECT_GT(prop.multiProcessorCount, 0);
  EXPECT_GE(prop.totalGlobalMem, (size_t)(2 * kGiB));
  EXPECT_EQ(prop.totalConstMem, (size_t)65536);
  EXPECT_EQ(GetAttribute(cudaDevAttrTotalConstantMemory), 65536);
  EXPECT_EQ(GetAttribute(cudaDevAttrMultiProcessorCount),
            prop.multiProcessorCount);
  EXPECT_EQ(GetAttribute(cudaDevAttrL2CacheSize), prop.l2CacheSize);
#if CUDART_VERSION < 13000
  EXPECT_EQ(GetAttribute(cudaDevAttrClockRate), prop.clockRate);
  EXPECT_EQ(GetAttribute(cudaDevAttrMemoryClockRate), prop.memoryClockRate);
  EXPECT_EQ(GetAttribute(cudaDevAttrGlobalMemoryBusWidth),
            prop.memoryBusWidth);
#endif
#if CUDART_VERSION >= 11000
  EXPECT_EQ(GetAttribute(cudaDevAttrMaxBlocksPerMultiprocessor),
            prop.maxBlocksPerMultiProcessor);
  EXPECT_GT(prop.maxBlocksPerMultiProcessor, 0);
#endif

  size_t free_bytes = 0;
  size_t total_bytes = 0;
  ASSERT_EQ(cudaMemGetInfo(&free_bytes, &total_bytes), cudaSuccess);
  EXPECT_EQ(total_bytes, prop.totalGlobalMem);
  EXPECT_LE(free_bytes, total_bytes);

  ASSERT_EQ(cuInit(0), CUDA_SUCCESS);
  CUdevice driver_device = -1;
  ASSERT_EQ(cuDeviceGet(&driver_device, kDevice), CUDA_SUCCESS);
  char driver_name[256] = {};
  ASSERT_EQ(cuDeviceGetName(driver_name, sizeof(driver_name), driver_device),
            CUDA_SUCCESS);
  EXPECT_EQ(std::string(driver_name), std::string(prop.name));
  size_t driver_total = 0;
  ASSERT_EQ(cuDeviceTotalMem(&driver_total, driver_device), CUDA_SUCCESS);
  EXPECT_EQ(driver_total, prop.totalGlobalMem);
  int driver_value = 0;
  ASSERT_EQ(cuDeviceGetAttribute(&driver_value,
                                 CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
                                 driver_device),
            CUDA_SUCCESS);
  EXPECT_EQ(driver_value, prop.l2CacheSize);

  for (const ExpectedDevice &expected : kExpectedDevices) {
    if (std::strcmp(prop.name, expected.name) != 0) continue;
    EXPECT_EQ(prop.multiProcessorCount, expected.multi_processor_count);
    EXPECT_EQ(prop.totalGlobalMem, (size_t)expected.total_global_mem);
    EXPECT_EQ(prop.l2CacheSize, expected.l2_cache_size);
#if CUDART_VERSION < 13000
    EXPECT_EQ(prop.memoryBusWidth, expected.memory_bus_width_bits);
    EXPECT_EQ(prop.memoryClockRate, expected.memory_clock_khz);
    EXPECT_EQ(prop.clockRate, expected.boost_clock_khz);
#endif
#if CUDART_VERSION >= 11000
    EXPECT_EQ(prop.maxBlocksPerMultiProcessor, 32);
#endif
    return;
  }
}
