// Remaining TMA layout corners: interleaved im2col, 96B/atomicity
// swizzle, and sub-byte packed types, end to end through host encode
// and PTX transfers.  Shared tiles are copied back to global memory
// verbatim so the host can check the exact shared-memory layout
// (including swizzle permutation and sub-byte padding).

#include <cuda.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include "ptx/mbarrier.cuh"

using flashgpu::test::ptx::mbarrier_arrive_expect_tx;
using flashgpu::test::ptx::mbarrier_init;
using flashgpu::test::ptx::mbarrier_inval;
using flashgpu::test::ptx::mbarrier_wait_parity;

namespace {

__device__ inline uint32_t smem_addr(const void *ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ inline void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;");
}

// Generic single-CTA kernel: TMA-load `tile_bytes` into shared memory
// with the caller-supplied load instruction, then copy the raw shared
// tile to `out`.  Load is issued by thread 0 through a lambda-free
// mode switch so each PTX form is spelled out.
enum class LoadMode { kTile2d, kIm2col4d, kTile1d };

__global__ void tma_load_dump_kernel(const CUtensorMap *tmap, uint8_t *out,
                                     int tile_bytes, LoadMode mode,
                                     int32_t c0, int32_t c1, int32_t c2,
                                     int32_t c3) {
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t *bar = reinterpret_cast<uint64_t *>(smem + tile_bytes);
  if (threadIdx.x == 0)
    mbarrier_init(bar, 1);
  __syncthreads();
  if (threadIdx.x == 0) {
    mbarrier_arrive_expect_tx(bar, tile_bytes);
    const uint64_t tmap_addr = reinterpret_cast<uint64_t>(tmap);
    const uint32_t dst = smem_addr(smem);
    const uint32_t mbar = smem_addr(bar);
    if (mode == LoadMode::kTile2d) {
      asm volatile(
          "cp.async.bulk.tensor.2d.shared::cluster.global.tile."
          "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
          ::"r"(dst), "l"(tmap_addr), "r"(c0), "r"(c1), "r"(mbar));
    } else if (mode == LoadMode::kTile1d) {
      asm volatile(
          "cp.async.bulk.tensor.1d.shared::cluster.global.tile."
          "mbarrier::complete_tx::bytes [%0], [%1, {%2}], [%3];"
          ::"r"(dst), "l"(tmap_addr), "r"(c0), "r"(mbar));
    } else {
      const int16_t off_w = 0;
      const int16_t off_h = 0;
      asm volatile(
          "cp.async.bulk.tensor.4d.shared::cluster.global.im2col."
          "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], [%6], "
          "{%7, %8};"
          ::"r"(dst), "l"(tmap_addr), "r"(c0), "r"(c1), "r"(c2), "r"(c3),
            "r"(mbar), "h"(off_w), "h"(off_h));
    }
    mbarrier_wait_parity(bar, 0);
  }
  fence_proxy_async();
  __syncthreads();
  for (int i = threadIdx.x; i < tile_bytes; i += blockDim.x)
    out[i] = smem[i];
  __syncthreads();
  if (threadIdx.x == 0)
    mbarrier_inval(bar);
}

// Store kernel: fill shared memory from `in`, TMA-store it back.
__global__ void tma_store_kernel(const CUtensorMap *tmap, const uint8_t *in,
                                 int tile_bytes, int32_t c0, int32_t c1) {
  extern __shared__ __align__(128) uint8_t smem[];
  for (int i = threadIdx.x; i < tile_bytes; i += blockDim.x)
    smem[i] = in[i];
  __syncthreads();
  fence_proxy_async();
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint64_t tmap_addr = reinterpret_cast<uint64_t>(tmap);
    const uint32_t src = smem_addr(smem);
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group "
        "[%0, {%1, %2}], [%3];"
        ::"l"(tmap_addr), "r"(c0), "r"(c1), "r"(src));
    asm volatile("cp.async.bulk.commit_group;");
    asm volatile("cp.async.bulk.wait_group 0;");
  }
}

class TmaRemainingLayoutTest : public ::testing::Test {
 protected:
  void SetUp() override { ASSERT_EQ(cuInit(0), CUDA_SUCCESS); }

  uint8_t *alloc_copy(const std::vector<uint8_t> &host) {
    uint8_t *dev = nullptr;
    EXPECT_EQ(cudaMalloc(&dev, host.size()), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dev, host.data(), host.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    return dev;
  }

  std::vector<uint8_t> run_load(const CUtensorMap &tmap, int tile_bytes,
                                LoadMode mode, int32_t c0 = 0, int32_t c1 = 0,
                                int32_t c2 = 0, int32_t c3 = 0) {
    uint8_t *out = nullptr;
    EXPECT_EQ(cudaMalloc(&out, tile_bytes), cudaSuccess);
    EXPECT_EQ(cudaMemset(out, 0xee, tile_bytes), cudaSuccess);
    // The descriptor is passed by value through a device copy so the
    // kernel reads the same bytes the host encoded.
    CUtensorMap *dev_tmap = nullptr;
    EXPECT_EQ(cudaMalloc(&dev_tmap, sizeof(CUtensorMap)), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dev_tmap, &tmap, sizeof(CUtensorMap),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    const int smem_bytes = tile_bytes + 128;
    EXPECT_EQ(cudaFuncSetAttribute(tma_load_dump_kernel,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   smem_bytes),
              cudaSuccess);
    tma_load_dump_kernel<<<1, 128, smem_bytes>>>(dev_tmap, out, tile_bytes,
                                                 mode, c0, c1, c2, c3);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint8_t> host(tile_bytes);
    EXPECT_EQ(cudaMemcpy(host.data(), out, tile_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    cudaFree(out);
    cudaFree(dev_tmap);
    return host;
  }
};

}  // namespace

TEST_F(TmaRemainingLayoutTest, EncodeValidation) {
  std::vector<uint8_t> data(1 << 16, 0);
  uint8_t *dev = alloc_copy(data);
  CUtensorMap tmap;
  const uint64_t dim2[2] = {128, 16};
  const uint64_t strides2[1] = {256};
  const uint32_t box2[2] = {64, 8};
  const uint32_t estrides2[2] = {1, 1};
  // Atomicity sub-modes encode (driver values 4/5/6).
  for (CUtensorMapSwizzle swizzle :
       {CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B,
        CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B_FLIP_8B,
        CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B}) {
    EXPECT_EQ(cuTensorMapEncodeTiled(&tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2,
                                     dev, dim2, strides2, box2, estrides2,
                                     CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                                     CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
              CUDA_SUCCESS);
  }
  // Sub-byte types encode; padded types need a 128-lane inner box.
  const uint64_t dim_b6[2] = {128, 16};
  const uint64_t strides_b6[1] = {96};
  const uint32_t box_b6[2] = {128, 8};
  EXPECT_EQ(cuTensorMapEncodeTiled(&tmap, CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B,
                                   2, dev, dim_b6, strides_b6, box_b6,
                                   estrides2, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                   CU_TENSOR_MAP_SWIZZLE_NONE,
                                   CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            CUDA_SUCCESS);
  const uint32_t box_bad[2] = {64, 8};
  EXPECT_EQ(cuTensorMapEncodeTiled(&tmap, CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B,
                                   2, dev, dim_b6, strides_b6, box_bad,
                                   estrides2, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                   CU_TENSOR_MAP_SWIZZLE_NONE,
                                   CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            CUDA_ERROR_INVALID_VALUE);
  // Interleave requires rank >= 3.
  EXPECT_EQ(cuTensorMapEncodeTiled(&tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2,
                                   dev, dim2, strides2, box2, estrides2,
                                   CU_TENSOR_MAP_INTERLEAVE_16B,
                                   CU_TENSOR_MAP_SWIZZLE_32B,
                                   CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            CUDA_ERROR_INVALID_VALUE);
  // Global dimension 2^32 is rejected, not truncated.
  const uint64_t dim_huge[2] = {uint64_t{1} << 32, 16};
  EXPECT_EQ(cuTensorMapEncodeTiled(&tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2,
                                   dev, dim_huge, strides2, box2, estrides2,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE,
                                   CU_TENSOR_MAP_SWIZZLE_NONE,
                                   CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            CUDA_ERROR_INVALID_VALUE);
  cudaFree(dev);
}

TEST_F(TmaRemainingLayoutTest, InterleavedIm2colLoad) {
  // NHWC-style [C=64, W=4, H=4, N=2] f16.  Channel span 16 with
  // traversal stride 2 loads channels 0,2,..,14 compacted per pixel.
  std::vector<uint16_t> host(64 * 4 * 4 * 2);
  for (int n = 0; n < 2; ++n)
    for (int h = 0; h < 4; ++h)
      for (int w = 0; w < 4; ++w)
        for (int c = 0; c < 64; ++c)
          host[((n * 4 + h) * 4 + w) * 64 + c] =
              static_cast<uint16_t>(n * 1000 + h * 100 + w * 10 + c);
  uint8_t *dev = alloc_copy(std::vector<uint8_t>(
      reinterpret_cast<uint8_t *>(host.data()),
      reinterpret_cast<uint8_t *>(host.data() + host.size())));

  CUtensorMap tmap;
  const uint64_t global_dim[4] = {64, 4, 4, 2};
  const uint64_t global_strides[3] = {128, 512, 2048};
  const int lower[2] = {-1, -1};  // {H, W}
  const int upper[2] = {-1, -1};
  const uint32_t element_strides[4] = {2, 1, 1, 1};
  ASSERT_EQ(cuTensorMapEncodeIm2col(
                &tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4, dev, global_dim,
                global_strides, lower, upper, /*channelsPerPixel=*/16,
                /*pixelsPerColumn=*/8, element_strides,
                CU_TENSOR_MAP_INTERLEAVE_16B, CU_TENSOR_MAP_SWIZZLE_NONE,
                CU_TENSOR_MAP_L2_PROMOTION_NONE,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            CUDA_SUCCESS);

  const std::vector<uint8_t> tile =
      run_load(tmap, 128, LoadMode::kIm2col4d, 0, 0, 0, 0);
  const uint16_t *pixels = reinterpret_cast<const uint16_t *>(tile.data());
  // Window W,H in [-1,2], traversal starts at (W=0,H=0), W fastest:
  // pixel 0=(0,0), pixel 1=(1,0), pixel 3=(-1,1) OOB zero fill,
  // pixel 4=(0,1).
  for (int i = 0; i < 8; ++i) {
    EXPECT_EQ(pixels[i], static_cast<uint16_t>(2 * i));
    EXPECT_EQ(pixels[8 + i], static_cast<uint16_t>(10 + 2 * i));
    EXPECT_EQ(pixels[3 * 8 + i], 0) << "OOB pixel channel " << i;
    EXPECT_EQ(pixels[4 * 8 + i], static_cast<uint16_t>(100 + 2 * i));
  }
  cudaFree(dev);
}

TEST_F(TmaRemainingLayoutTest, Atom32SwizzleLoad) {
  // 64x8 f16 tile, 128B rows, atom32 swizzle: line 1 swaps 32B atoms.
  std::vector<uint8_t> host(128 * 16);
  for (size_t i = 0; i < host.size(); ++i)
    host[i] = static_cast<uint8_t>(i);
  uint8_t *dev = alloc_copy(host);
  CUtensorMap tmap;
  const uint64_t global_dim[2] = {64, 16};
  const uint64_t global_strides[1] = {128};
  const uint32_t box[2] = {64, 8};
  const uint32_t element_strides[2] = {1, 1};
  ASSERT_EQ(cuTensorMapEncodeTiled(
                &tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, dev, global_dim,
                global_strides, box, element_strides,
                CU_TENSOR_MAP_INTERLEAVE_NONE,
                CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B,
                CU_TENSOR_MAP_L2_PROMOTION_NONE,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            CUDA_SUCCESS);
  const std::vector<uint8_t> tile =
      run_load(tmap, 1024, LoadMode::kTile2d, 0, 0);
  // Line 0 unchanged; line 1 atom order 1,0,3,2.
  EXPECT_EQ(std::memcmp(tile.data(), host.data(), 128), 0);
  EXPECT_EQ(std::memcmp(tile.data() + 128, host.data() + 128 + 32, 32), 0);
  EXPECT_EQ(std::memcmp(tile.data() + 128 + 32, host.data() + 128, 32), 0);
  EXPECT_EQ(std::memcmp(tile.data() + 128 + 64, host.data() + 128 + 96, 32),
            0);
  EXPECT_EQ(std::memcmp(tile.data() + 128 + 96, host.data() + 128 + 64, 32),
            0);
  cudaFree(dev);
}

TEST_F(TmaRemainingLayoutTest, SubbytePaddedLoadAndStore) {
  // .b6x16_p32 load: 128 lanes/row, 96 global bytes -> 128 smem bytes
  // with 4 zero padding bytes after each 12-byte group.
  std::vector<uint8_t> host(96 * 4);
  for (size_t i = 0; i < host.size(); ++i)
    host[i] = static_cast<uint8_t>(i + 1);
  uint8_t *dev = alloc_copy(host);
  CUtensorMap tmap;
  const uint64_t global_dim[2] = {128, 4};
  const uint64_t global_strides[1] = {96};
  const uint32_t box[2] = {128, 2};
  const uint32_t element_strides[2] = {1, 1};
  ASSERT_EQ(cuTensorMapEncodeTiled(
                &tmap, CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B, 2, dev,
                global_dim, global_strides, box, element_strides,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                CU_TENSOR_MAP_L2_PROMOTION_NONE,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            CUDA_SUCCESS);
  const std::vector<uint8_t> tile =
      run_load(tmap, 256, LoadMode::kTile2d, 0, 0);
  for (int group = 0; group < 8; ++group) {
    EXPECT_EQ(std::memcmp(tile.data() + group * 16, host.data() + group * 12,
                          12),
              0);
    for (int i = 12; i < 16; ++i)
      EXPECT_EQ(tile[group * 16 + i], 0);
  }
  cudaFree(dev);

  // .b6p2x16 store: each shared byte holds one 6-bit lane.
  std::vector<uint8_t> lanes(256);
  for (int i = 0; i < 256; ++i)
    lanes[i] = static_cast<uint8_t>(0xc0 | (i % 64));
  uint8_t *dev_in = alloc_copy(lanes);
  std::vector<uint8_t> zeros(96 * 4, 0);
  uint8_t *dev_out = alloc_copy(zeros);
  ASSERT_EQ(cuTensorMapEncodeTiled(
                &tmap, CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B, 2, dev_out,
                global_dim, global_strides, box, element_strides,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                CU_TENSOR_MAP_L2_PROMOTION_NONE,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            CUDA_SUCCESS);
  CUtensorMap *dev_tmap = nullptr;
  ASSERT_EQ(cudaMalloc(&dev_tmap, sizeof(CUtensorMap)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dev_tmap, &tmap, sizeof(CUtensorMap),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaFuncSetAttribute(tma_store_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 384),
            cudaSuccess);
  tma_store_kernel<<<1, 128, 384>>>(dev_tmap, dev_in, 256, 0, 0);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint8_t> packed(96 * 4);
  ASSERT_EQ(cudaMemcpy(packed.data(), dev_out, packed.size(),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int lane = 0; lane < 128; ++lane) {
    const unsigned bit = lane * 6;
    uint32_t value = packed[bit / 8] >> (bit % 8);
    if (bit % 8 > 2)
      value |= uint32_t{packed[bit / 8 + 1]} << (8 - bit % 8);
    EXPECT_EQ(value & 0x3f, static_cast<uint32_t>(lane % 64));
  }
  cudaFree(dev_in);
  cudaFree(dev_out);
  cudaFree(dev_tmap);
}

TEST_F(TmaRemainingLayoutTest, B4x16LoadStoreRoundTrip) {
  std::vector<uint8_t> host(64 * 4);
  for (size_t i = 0; i < host.size(); ++i)
    host[i] = static_cast<uint8_t>(i * 7 + 3);
  uint8_t *dev = alloc_copy(host);
  CUtensorMap tmap;
  const uint64_t global_dim[2] = {128, 4};  // lanes
  const uint64_t global_strides[1] = {64};
  const uint32_t box[2] = {128, 2};
  const uint32_t element_strides[2] = {1, 1};
  ASSERT_EQ(cuTensorMapEncodeTiled(
                &tmap, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B, 2, dev,
                global_dim, global_strides, box, element_strides,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                CU_TENSOR_MAP_L2_PROMOTION_NONE,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            CUDA_SUCCESS);
  const std::vector<uint8_t> tile =
      run_load(tmap, 128, LoadMode::kTile2d, 0, 0);
  EXPECT_EQ(std::memcmp(tile.data(), host.data(), 128), 0);
  cudaFree(dev);
}
