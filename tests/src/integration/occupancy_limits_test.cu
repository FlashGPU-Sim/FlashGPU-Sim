#include <cuda.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace {

// Per-SM occupancy limits by compute capability (NVIDIA Hopper, Blackwell
// and Blackwell GeForce Tuning Guides, "Occupancy"; CUDA Programming Guide
// compute capability table):
//   CC 9.0 / 10.0 (datacenter): 2048 threads (64 warps), 32 CTAs,
//                               65536 registers, 228 KiB shared memory.
//   CC 12.0 (GeForce):          1536 threads (48 warps), 24 CTAs,
//                               65536 registers, 100 KiB shared memory.
// The datacenter configurations must not inherit the GeForce limits and
// vice versa.
struct ExpectedLimits {
  int threads_per_sm;
  int blocks_per_sm;
  int registers_per_sm;
  int shared_memory_per_sm;
  int blocks_at_256_threads;
  int blocks_at_1024_threads;
  int blocks_with_64k_dynamic_shared;
};

bool ExpectedFor(int major, int minor, ExpectedLimits *expected) {
  if ((major == 9 || major == 10) && minor == 0) {
    *expected = {2048, 32, 65536, 228 * 1024, 8, 2, 3};
    return true;
  }
  if (major == 12 && minor == 0) {
    *expected = {1536, 24, 65536, 100 * 1024, 6, 1, 1};
    return true;
  }
  return false;
}

// Minimal kernel so register/shared-memory use cannot mask the thread and
// CTA limits under test.
__global__ void occupancy_probe_kernel(uint32_t *output) {
  extern __shared__ uint8_t dynamic_shared[];
  if (threadIdx.x == 0) {
    dynamic_shared[0] = 1;
    output[blockIdx.x] = dynamic_shared[0];
  }
}

class OccupancyLimitsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    ASSERT_EQ(cudaGetDeviceProperties(&properties_, 0), cudaSuccess);
    if (!ExpectedFor(properties_.major, properties_.minor, &expected_)) {
      GTEST_SKIP() << "no occupancy expectations for CC " << properties_.major
                   << "." << properties_.minor;
    }
    cudaFuncAttributes attributes{};
    ASSERT_EQ(cudaFuncGetAttributes(&attributes, occupancy_probe_kernel),
              cudaSuccess);
    // Filling every CTA slot with 64-thread CTAs needs at most
    // registers_per_sm / (blocks_per_sm * 64) registers per thread (32 on
    // CC 9.0/10.0, 42 on CC 12.0); fail loudly if the probe kernel ever
    // grows past that instead of silently testing the register limit.
    ASSERT_LE(attributes.numRegs,
              expected_.registers_per_sm / (expected_.blocks_per_sm * 64))
        << "probe kernel register use would mask the CTA limit";
    ASSERT_EQ(attributes.sharedSizeBytes, 0u);
  }

  int MaxActiveBlocks(int block_size, size_t dynamic_shared_bytes) {
    int blocks = -1;
    EXPECT_EQ(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                  &blocks, occupancy_probe_kernel, block_size,
                  dynamic_shared_bytes),
              cudaSuccess);
    return blocks;
  }

  cudaDeviceProp properties_{};
  ExpectedLimits expected_{};
};

TEST_F(OccupancyLimitsTest, ReportsArchitecturalDeviceLimits) {
  EXPECT_EQ(properties_.maxThreadsPerMultiProcessor,
            expected_.threads_per_sm);
  EXPECT_EQ(properties_.maxBlocksPerMultiProcessor, expected_.blocks_per_sm);
  EXPECT_EQ(properties_.regsPerMultiprocessor, expected_.registers_per_sm);
  EXPECT_EQ(properties_.sharedMemPerMultiprocessor,
            static_cast<size_t>(expected_.shared_memory_per_sm));

  int value = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(
                &value, cudaDevAttrMaxThreadsPerMultiProcessor, 0),
            cudaSuccess);
  EXPECT_EQ(value, expected_.threads_per_sm);
  ASSERT_EQ(cudaDeviceGetAttribute(
                &value, cudaDevAttrMaxBlocksPerMultiprocessor, 0),
            cudaSuccess);
  EXPECT_EQ(value, expected_.blocks_per_sm);
  ASSERT_EQ(cudaDeviceGetAttribute(
                &value, cudaDevAttrMaxRegistersPerMultiprocessor, 0),
            cudaSuccess);
  EXPECT_EQ(value, expected_.registers_per_sm);
  ASSERT_EQ(cudaDeviceGetAttribute(
                &value, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0),
            cudaSuccess);
  EXPECT_EQ(value, expected_.shared_memory_per_sm);

  ASSERT_EQ(cuInit(0), CUDA_SUCCESS);
  CUdevice driver_device = -1;
  ASSERT_EQ(cuDeviceGet(&driver_device, 0), CUDA_SUCCESS);
  ASSERT_EQ(cuDeviceGetAttribute(
                &value, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
                driver_device),
            CUDA_SUCCESS);
  EXPECT_EQ(value, expected_.threads_per_sm);
  ASSERT_EQ(cuDeviceGetAttribute(
                &value, CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR,
                driver_device),
            CUDA_SUCCESS);
  EXPECT_EQ(value, expected_.blocks_per_sm);
}

TEST_F(OccupancyLimitsTest, ResidentCtasReachThreadAndCtaLimits) {
  // CTA limit binds for one-warp CTAs.
  EXPECT_EQ(MaxActiveBlocks(32, 0), expected_.blocks_per_sm);
  // Thread, warp and CTA limits coincide at 64 threads per CTA:
  // blocks_per_sm * 64 == threads_per_sm on both limit sets.
  const int blocks_64 = MaxActiveBlocks(64, 0);
  EXPECT_EQ(blocks_64, expected_.blocks_per_sm);
  EXPECT_EQ(blocks_64 * 64, expected_.threads_per_sm);
  EXPECT_EQ(blocks_64 * 64 / properties_.warpSize,
            expected_.threads_per_sm / properties_.warpSize);
  // Thread limit binds at larger block sizes.
  EXPECT_EQ(MaxActiveBlocks(256, 0), expected_.blocks_at_256_threads);
  EXPECT_EQ(MaxActiveBlocks(1024, 0), expected_.blocks_at_1024_threads);
}

TEST_F(OccupancyLimitsTest, DynamicSharedMemoryLimitsResidentCtas) {
  constexpr int kDynamicBytes = 64 * 1024;
  ASSERT_EQ(cudaFuncSetAttribute(occupancy_probe_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 kDynamicBytes),
            cudaSuccess);
  // The occupancy query must account for the requested dynamic shared
  // memory instead of reporting the CTA limit: floor(228 KiB / 64 KiB) = 3
  // on CC 9.0/10.0, floor(100 KiB / 64 KiB) = 1 on CC 12.0.
  EXPECT_EQ(MaxActiveBlocks(64, kDynamicBytes),
            expected_.blocks_with_64k_dynamic_shared);
}

TEST_F(OccupancyLimitsTest, LaunchesFullResidentGrid) {
  const int blocks = expected_.blocks_per_sm * properties_.multiProcessorCount;
  uint32_t *device_output = nullptr;
  ASSERT_EQ(cudaMalloc(&device_output, blocks * sizeof(uint32_t)),
            cudaSuccess);
  ASSERT_EQ(cudaMemset(device_output, 0, blocks * sizeof(uint32_t)),
            cudaSuccess);
  occupancy_probe_kernel<<<blocks, 64, 1>>>(device_output);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint32_t> output(blocks, 0);
  ASSERT_EQ(cudaMemcpy(output.data(), device_output,
                       blocks * sizeof(uint32_t), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(cudaFree(device_output), cudaSuccess);
  for (int block = 0; block < blocks; ++block) {
    ASSERT_EQ(output[block], 1u) << "block " << block << " did not run";
  }
}

}  // namespace
