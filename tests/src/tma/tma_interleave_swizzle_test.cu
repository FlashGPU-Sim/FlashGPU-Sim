// TMA interleave layouts, traversal strides, 96-byte and atomicity
// swizzle modes, and cuTensorMapEncodeTiled descriptor validation.
//
// The 96-byte swizzle has no CUDA driver enumerator; it is selected with
// tensormap.replace.tile.swizzle_mode value 4, as on sm_103a.  The
// 128-byte atomicity sub-modes are selected through the driver enum
// (CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B / _ATOM_64B), whose values must
// not be confused with the PTX swizzle_mode numbering.

#include <cuda.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include "ptx/mbarrier.cuh"
#include "ptx/tma.cuh"

using flashgpu::test::ptx::cp_async_bulk_tensor_2d_load;
using flashgpu::test::ptx::cp_async_bulk_tensor_3d_load;
using flashgpu::test::ptx::fence_proxy_tensormap_acquire;
using flashgpu::test::ptx::mbarrier_arrive_expect_tx;
using flashgpu::test::ptx::mbarrier_init;
using flashgpu::test::ptx::mbarrier_wait_parity;
using flashgpu::test::ptx::tensormap_cp_fenceproxy;

namespace {

#define CHECK_CUDA(expr) ASSERT_EQ((expr), cudaSuccess) << #expr

// Load one tile, dump its raw shared-memory bytes to `dump`, record the
// tile's shared-memory offset in `meta`, and optionally store the tile
// back through `store_tmap` at the same coordinates.
template <int DIM, int TILE_BYTES>
__global__ void load_dump_store_kernel(const CUtensorMap *load_tmap,
                                       const CUtensorMap *store_tmap,
                                       int32_t c0, int32_t c1, int32_t c2,
                                       uint8_t *dump, uint32_t *meta) {
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t *tile = smem;
  uint64_t *bar = reinterpret_cast<uint64_t *>(smem + TILE_BYTES);

  if (threadIdx.x == 0) {
    mbarrier_init(bar, 1);
    mbarrier_arrive_expect_tx(bar, TILE_BYTES);
    uint32_t tile_addr = static_cast<uint32_t>(__cvta_generic_to_shared(tile));
    uint32_t bar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    uint64_t tmap_addr = reinterpret_cast<uint64_t>(load_tmap);
    if (DIM == 2) {
      cp_async_bulk_tensor_2d_load(tile_addr, tmap_addr, c0, c1, bar_addr);
    } else {
      cp_async_bulk_tensor_3d_load(tile_addr, tmap_addr, c0, c1, c2, bar_addr);
    }
    meta[0] = tile_addr;
  }
  __syncthreads();
  if (threadIdx.x == 0)
    mbarrier_wait_parity(bar, 0);
  asm volatile("fence.proxy.async.shared::cta;");
  __syncthreads();

  for (int i = threadIdx.x; i < TILE_BYTES; i += blockDim.x)
    dump[i] = tile[i];
  __syncthreads();

  if (store_tmap != nullptr && threadIdx.x == 0) {
    uint32_t tile_addr = static_cast<uint32_t>(__cvta_generic_to_shared(tile));
    uint64_t tmap_addr = reinterpret_cast<uint64_t>(store_tmap);
    if (DIM == 2) {
      asm volatile(
          "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group "
          "[%0, {%1, %2}], [%3];" ::"l"(tmap_addr),
          "r"(c0), "r"(c1), "r"(tile_addr));
    } else {
      asm volatile(
          "cp.async.bulk.tensor.3d.global.shared::cta.bulk_group "
          "[%0, {%1, %2, %3}], [%4];" ::"l"(tmap_addr),
          "r"(c0), "r"(c1), "r"(c2), "r"(tile_addr));
    }
    asm volatile("cp.async.bulk.commit_group;");
    asm volatile("cp.async.bulk.wait_group 0;");
  }
}

// 96-byte swizzle: copy the encoded descriptor into shared memory,
// replace swizzle_mode with 4, publish it to global scratch, then load.
__global__ void load_swizzle96_kernel(const CUtensorMap *load_tmap,
                                      uint8_t *global_scratch, uint8_t *dump,
                                      uint32_t *meta) {
  constexpr int TILE_BYTES = 96 * 8;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t *tile = smem;
  uint64_t *bar = reinterpret_cast<uint64_t *>(smem + TILE_BYTES);
  uint8_t *tmap_smem = smem + TILE_BYTES + 128;

  if (threadIdx.x < 32) {
    const uint32_t *src = reinterpret_cast<const uint32_t *>(load_tmap);
    uint32_t *dst = reinterpret_cast<uint32_t *>(tmap_smem);
    dst[threadIdx.x] = src[threadIdx.x];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    uint64_t tmap_s = __cvta_generic_to_shared(tmap_smem);
    asm volatile(
        "tensormap.replace.tile.swizzle_mode.shared::cta.b1024.b32 [%0], "
        "0x4;" ::"l"(tmap_s));
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    uint64_t tmap_s = __cvta_generic_to_shared(tmap_smem);
    uint64_t tmap_g = reinterpret_cast<uint64_t>(global_scratch);
    tensormap_cp_fenceproxy(tmap_g, tmap_s);
    fence_proxy_tensormap_acquire(tmap_g);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    mbarrier_init(bar, 1);
    mbarrier_arrive_expect_tx(bar, TILE_BYTES);
    uint32_t tile_addr = static_cast<uint32_t>(__cvta_generic_to_shared(tile));
    uint32_t bar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    cp_async_bulk_tensor_2d_load(
        tile_addr, reinterpret_cast<uint64_t>(global_scratch), 0, 0, bar_addr);
    meta[0] = tile_addr;
  }
  __syncthreads();
  if (threadIdx.x == 0)
    mbarrier_wait_parity(bar, 0);
  asm volatile("fence.proxy.async.shared::cta;");
  __syncthreads();
  for (int i = threadIdx.x; i < TILE_BYTES; i += blockDim.x)
    dump[i] = tile[i];
}

CUtensorMap *upload_tmap(const CUtensorMap &host) {
  CUtensorMap *dev = nullptr;
  // CHECK_CUDA is ASSERT-based and cannot return from this non-void helper.
  EXPECT_EQ(cudaMalloc(&dev, sizeof(CUtensorMap)), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(dev, &host, sizeof(CUtensorMap),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  return dev;
}

template <int DIM, int TILE_BYTES>
void run_load(const CUtensorMap &load_host, const CUtensorMap *store_host,
              int32_t c0, int32_t c1, int32_t c2,
              std::vector<uint8_t> *dump, uint32_t *tile_offset) {
  CUtensorMap *d_load = upload_tmap(load_host);
  CUtensorMap *d_store = store_host ? upload_tmap(*store_host) : nullptr;
  uint8_t *d_dump = nullptr;
  uint32_t *d_meta = nullptr;
  CHECK_CUDA(cudaMalloc(&d_dump, TILE_BYTES));
  CHECK_CUDA(cudaMalloc(&d_meta, sizeof(uint32_t)));
  load_dump_store_kernel<DIM, TILE_BYTES>
      <<<1, 128, TILE_BYTES + 128>>>(d_load, d_store, c0, c1, c2, d_dump,
                                     d_meta);
  CHECK_CUDA(cudaDeviceSynchronize());
  dump->assign(TILE_BYTES, 0);
  CHECK_CUDA(cudaMemcpy(dump->data(), d_dump, TILE_BYTES,
                        cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(tile_offset, d_meta, sizeof(uint32_t),
                        cudaMemcpyDeviceToHost));
  cudaFree(d_load);
  cudaFree(d_store);
  cudaFree(d_dump);
  cudaFree(d_meta);
}

// Expected shared offset of a logical tile byte under a swizzle mode,
// mirroring PTX ISA 5.5.7 (16-byte chunks, base phase from tile base).
uint64_t expected_swizzled(uint64_t offset, uint32_t tile_base, int mode) {
  // mode: 96, 128-atom32, 128-atom64
  uint32_t period = mode == 96 ? 2 : mode == 32 ? 4 : 2;
  uint32_t shift = mode == 96 ? 4 : mode == 32 ? 5 : 6;
  uint32_t mask = period - 1;
  uint64_t line = (tile_base / 128) % period + (offset >> 7);
  return offset ^ ((line & mask) << shift);
}

CUresult encode(CUtensorMap *tmap, CUtensorMapDataType dtype, uint32_t rank,
                void *addr, const uint64_t *dims, const uint64_t *strides,
                const uint32_t *box, const uint32_t *esteps,
                CUtensorMapInterleave interleave, CUtensorMapSwizzle swizzle) {
  return cuTensorMapEncodeTiled(
      tmap, dtype, rank, addr, dims, strides, box, esteps, interleave,
      swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

} // namespace

TEST(TmaEncodeValidationTest, RejectsIllegalDescriptors) {
  alignas(64) CUtensorMap tmap;
  uint8_t *addr = reinterpret_cast<uint8_t *>(0x100000);
  const uint64_t dims2[2] = {64, 8};
  const uint64_t strides2[1] = {128};
  const uint32_t box2[2] = {64, 8};
  const uint32_t esteps2[2] = {1, 1};

  // Legal baseline, including the atomicity sub-modes.
  EXPECT_EQ(encode(&tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, addr, dims2,
                   strides2, box2, esteps2, CU_TENSOR_MAP_INTERLEAVE_NONE,
                   CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B),
            CUDA_SUCCESS);
  EXPECT_EQ(encode(&tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, addr, dims2,
                   strides2, box2, esteps2, CU_TENSOR_MAP_INTERLEAVE_NONE,
                   CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B),
            CUDA_SUCCESS);

  // Interleave requires rank >= 3.
  EXPECT_NE(encode(&tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, addr, dims2,
                   strides2, box2, esteps2, CU_TENSOR_MAP_INTERLEAVE_16B,
                   CU_TENSOR_MAP_SWIZZLE_NONE),
            CUDA_SUCCESS);
  // Box inner dimension wider than the swizzle size.
  EXPECT_NE(encode(&tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, addr, dims2,
                   strides2, box2, esteps2, CU_TENSOR_MAP_INTERLEAVE_NONE,
                   CU_TENSOR_MAP_SWIZZLE_64B),
            CUDA_SUCCESS);
  // Misaligned global address / stride.
  EXPECT_NE(encode(&tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, addr + 8, dims2,
                   strides2, box2, esteps2, CU_TENSOR_MAP_INTERLEAVE_NONE,
                   CU_TENSOR_MAP_SWIZZLE_NONE),
            CUDA_SUCCESS);
  const uint64_t bad_stride[1] = {24};
  EXPECT_NE(encode(&tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, addr, dims2,
                   bad_stride, box2, esteps2, CU_TENSOR_MAP_INTERLEAVE_NONE,
                   CU_TENSOR_MAP_SWIZZLE_NONE),
            CUDA_SUCCESS);
  // Global dimension that cannot be represented without truncation.
  const uint64_t huge_dims[2] = {1ull << 32, 8};
  EXPECT_NE(encode(&tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, addr, huge_dims,
                   strides2, box2, esteps2, CU_TENSOR_MAP_INTERLEAVE_NONE,
                   CU_TENSOR_MAP_SWIZZLE_NONE),
            CUDA_SUCCESS);
  // 32-byte interleave requires 32-byte swizzle.
  const uint64_t dims3[3] = {16, 4, 2};
  const uint64_t strides3[2] = {32, 128};
  const uint32_t box3[3] = {16, 4, 2};
  const uint32_t esteps3[3] = {1, 1, 1};
  EXPECT_NE(encode(&tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, addr, dims3,
                   strides3, box3, esteps3, CU_TENSOR_MAP_INTERLEAVE_32B,
                   CU_TENSOR_MAP_SWIZZLE_128B),
            CUDA_SUCCESS);
  EXPECT_EQ(encode(&tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, addr, dims3,
                   strides3, box3, esteps3, CU_TENSOR_MAP_INTERLEAVE_32B,
                   CU_TENSOR_MAP_SWIZZLE_32B),
            CUDA_SUCCESS);
}

TEST(TmaInterleaveTest, LoadStoreWithTraversalStrides) {
  // NC/8HWC8-style layout as a 3D tensor: dim0 = 8 channels (16 bytes),
  // dim1 = W=4, dim2 = 2 channel slices.  Traversal stride 2 on dim0
  // loads channels {0,2,4,6} of each slice, compacted in the tile.
  constexpr int kElems = 8 * 4 * 2;
  std::vector<uint16_t> host(kElems);
  for (int s = 0; s < 2; s++)
    for (int w = 0; w < 4; w++)
      for (int c = 0; c < 8; c++)
        host[(s * 4 + w) * 8 + c] = s * 1000 + w * 100 + c;

  uint16_t *d_in = nullptr;
  uint16_t *d_out = nullptr;
  CHECK_CUDA(cudaMalloc(&d_in, kElems * 2));
  CHECK_CUDA(cudaMalloc(&d_out, kElems * 2));
  CHECK_CUDA(cudaMemcpy(d_in, host.data(), kElems * 2, cudaMemcpyHostToDevice));
  std::vector<uint16_t> sentinel(kElems, 0xBEEF);
  CHECK_CUDA(cudaMemcpy(d_out, sentinel.data(), kElems * 2,
                        cudaMemcpyHostToDevice));

  const uint64_t dims[3] = {8, 4, 2};
  const uint64_t strides[2] = {16, 64};
  const uint32_t box[3] = {8, 4, 2};
  const uint32_t esteps[3] = {2, 1, 1};
  alignas(64) CUtensorMap load_tmap, store_tmap;
  ASSERT_EQ(encode(&load_tmap, CU_TENSOR_MAP_DATA_TYPE_UINT16, 3, d_in, dims,
                   strides, box, esteps, CU_TENSOR_MAP_INTERLEAVE_16B,
                   CU_TENSOR_MAP_SWIZZLE_NONE),
            CUDA_SUCCESS);
  ASSERT_EQ(encode(&store_tmap, CU_TENSOR_MAP_DATA_TYPE_UINT16, 3, d_out, dims,
                   strides, box, esteps, CU_TENSOR_MAP_INTERLEAVE_16B,
                   CU_TENSOR_MAP_SWIZZLE_NONE),
            CUDA_SUCCESS);

  constexpr int kTileBytes = 4 * 4 * 2 * 2; // loaded {4,4,2} u16
  std::vector<uint8_t> dump;
  uint32_t tile_offset = 0;
  run_load<3, kTileBytes>(load_tmap, &store_tmap, 0, 0, 0, &dump,
                          &tile_offset);

  const uint16_t *tile = reinterpret_cast<const uint16_t *>(dump.data());
  int idx = 0;
  for (int s = 0; s < 2; s++)
    for (int w = 0; w < 4; w++)
      for (int c = 0; c < 8; c += 2)
        EXPECT_EQ(tile[idx++], s * 1000 + w * 100 + c);

  // The store wrote only the loaded channels; the rest keep the sentinel.
  std::vector<uint16_t> back(kElems);
  CHECK_CUDA(cudaMemcpy(back.data(), d_out, kElems * 2,
                        cudaMemcpyDeviceToHost));
  for (int i = 0; i < kElems; i++) {
    int c = i % 8;
    EXPECT_EQ(back[i], c % 2 == 0 ? host[i] : 0xBEEF) << "i=" << i;
  }
  cudaFree(d_in);
  cudaFree(d_out);
}

TEST(TmaInterleaveTest, OutOfBoundsFillWithStridedDim0) {
  // Same layout, coordinate 6 on dim0: loaded channels {6,8,10,12},
  // only the first is in bounds; the rest are zero-filled.
  constexpr int kElems = 8 * 4 * 2;
  std::vector<uint16_t> host(kElems);
  for (int i = 0; i < kElems; i++)
    host[i] = i + 1;
  uint16_t *d_in = nullptr;
  CHECK_CUDA(cudaMalloc(&d_in, kElems * 2));
  CHECK_CUDA(cudaMemcpy(d_in, host.data(), kElems * 2, cudaMemcpyHostToDevice));

  const uint64_t dims[3] = {8, 4, 2};
  const uint64_t strides[2] = {16, 64};
  const uint32_t box[3] = {8, 4, 2};
  const uint32_t esteps[3] = {2, 1, 1};
  alignas(64) CUtensorMap load_tmap;
  ASSERT_EQ(encode(&load_tmap, CU_TENSOR_MAP_DATA_TYPE_UINT16, 3, d_in, dims,
                   strides, box, esteps, CU_TENSOR_MAP_INTERLEAVE_16B,
                   CU_TENSOR_MAP_SWIZZLE_NONE),
            CUDA_SUCCESS);

  constexpr int kTileBytes = 4 * 4 * 2 * 2;
  std::vector<uint8_t> dump;
  uint32_t tile_offset = 0;
  run_load<3, kTileBytes>(load_tmap, nullptr, 6, 0, 0, &dump, &tile_offset);
  const uint16_t *tile = reinterpret_cast<const uint16_t *>(dump.data());
  int idx = 0;
  for (int s = 0; s < 2; s++)
    for (int w = 0; w < 4; w++)
      for (int k = 0; k < 4; k++) {
        uint16_t expected = k == 0 ? host[(s * 4 + w) * 8 + 6] : 0;
        EXPECT_EQ(tile[idx++], expected) << "s=" << s << " w=" << w;
      }
  cudaFree(d_in);
}

TEST(TmaTraversalStrideTest, StridedRows) {
  // 2D f32, box {16,8} with row traversal stride 3 loads rows 0,3,6.
  constexpr int kRows = 8, kCols = 16;
  std::vector<float> host(kRows * kCols);
  for (int r = 0; r < kRows; r++)
    for (int c = 0; c < kCols; c++)
      host[r * kCols + c] = r * 100 + c;
  float *d_in = nullptr;
  CHECK_CUDA(cudaMalloc(&d_in, host.size() * 4));
  CHECK_CUDA(cudaMemcpy(d_in, host.data(), host.size() * 4,
                        cudaMemcpyHostToDevice));

  const uint64_t dims[2] = {kCols, kRows};
  const uint64_t strides[1] = {kCols * 4};
  const uint32_t box[2] = {kCols, kRows};
  const uint32_t esteps[2] = {1, 3};
  alignas(64) CUtensorMap load_tmap;
  ASSERT_EQ(encode(&load_tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, d_in, dims,
                   strides, box, esteps, CU_TENSOR_MAP_INTERLEAVE_NONE,
                   CU_TENSOR_MAP_SWIZZLE_NONE),
            CUDA_SUCCESS);

  constexpr int kTileBytes = 16 * 3 * 4;
  std::vector<uint8_t> dump;
  uint32_t tile_offset = 0;
  run_load<2, kTileBytes>(load_tmap, nullptr, 0, 0, 0, &dump, &tile_offset);
  const float *tile = reinterpret_cast<const float *>(dump.data());
  int idx = 0;
  for (int r : {0, 3, 6})
    for (int c = 0; c < kCols; c++)
      EXPECT_EQ(tile[idx++], host[r * kCols + c]);
  cudaFree(d_in);
}

TEST(TmaSwizzleTest, Swizzle96ViaReplace) {
  constexpr int kCols = 96, kRows = 8;
  std::vector<uint8_t> host(kCols * kRows);
  for (int i = 0; i < kCols * kRows; i++)
    host[i] = static_cast<uint8_t>(i % 251);
  uint8_t *d_in = nullptr;
  uint8_t *d_scratch = nullptr;
  uint8_t *d_dump = nullptr;
  uint32_t *d_meta = nullptr;
  CHECK_CUDA(cudaMalloc(&d_in, host.size()));
  CHECK_CUDA(cudaMalloc(&d_scratch, 256));
  CHECK_CUDA(cudaMalloc(&d_dump, host.size()));
  CHECK_CUDA(cudaMalloc(&d_meta, sizeof(uint32_t)));
  CHECK_CUDA(cudaMemcpy(d_in, host.data(), host.size(),
                        cudaMemcpyHostToDevice));

  const uint64_t dims[2] = {kCols, kRows};
  const uint64_t strides[1] = {kCols};
  const uint32_t box[2] = {kCols, kRows};
  const uint32_t esteps[2] = {1, 1};
  alignas(64) CUtensorMap load_tmap;
  ASSERT_EQ(encode(&load_tmap, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, d_in, dims,
                   strides, box, esteps, CU_TENSOR_MAP_INTERLEAVE_NONE,
                   CU_TENSOR_MAP_SWIZZLE_NONE),
            CUDA_SUCCESS);
  CUtensorMap *d_tmap = upload_tmap(load_tmap);

  load_swizzle96_kernel<<<1, 128, kCols * kRows + 512>>>(
      d_tmap, d_scratch, d_dump, d_meta);
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<uint8_t> dump(host.size());
  uint32_t tile_offset = 0;
  CHECK_CUDA(cudaMemcpy(dump.data(), d_dump, host.size(),
                        cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(&tile_offset, d_meta, sizeof(uint32_t),
                        cudaMemcpyDeviceToHost));
  for (int i = 0; i < kCols * kRows; i++) {
    EXPECT_EQ(dump[expected_swizzled(i, tile_offset, 96)], host[i])
        << "logical offset " << i;
  }
  cudaFree(d_in);
  cudaFree(d_scratch);
  cudaFree(d_dump);
  cudaFree(d_meta);
  cudaFree(d_tmap);
}

TEST(TmaSwizzleTest, AtomicitySubModesViaEncode) {
  constexpr int kCols = 64, kRows = 8; // f16 row = 128 bytes
  std::vector<uint16_t> host(kCols * kRows);
  for (int i = 0; i < kCols * kRows; i++)
    host[i] = static_cast<uint16_t>(i);
  uint16_t *d_in = nullptr;
  CHECK_CUDA(cudaMalloc(&d_in, host.size() * 2));
  CHECK_CUDA(cudaMemcpy(d_in, host.data(), host.size() * 2,
                        cudaMemcpyHostToDevice));

  const uint64_t dims[2] = {kCols, kRows};
  const uint64_t strides[1] = {kCols * 2};
  const uint32_t box[2] = {kCols, kRows};
  const uint32_t esteps[2] = {1, 1};

  for (auto [swizzle, mode] :
       {std::pair{CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B, 32},
        std::pair{CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B, 64}}) {
    alignas(64) CUtensorMap load_tmap;
    ASSERT_EQ(encode(&load_tmap, CU_TENSOR_MAP_DATA_TYPE_UINT16, 2, d_in, dims,
                     strides, box, esteps, CU_TENSOR_MAP_INTERLEAVE_NONE,
                     swizzle),
              CUDA_SUCCESS);
    constexpr int kTileBytes = kCols * kRows * 2;
    std::vector<uint8_t> dump;
    uint32_t tile_offset = 0;
    run_load<2, kTileBytes>(load_tmap, nullptr, 0, 0, 0, &dump, &tile_offset);
    const uint8_t *src = reinterpret_cast<const uint8_t *>(host.data());
    for (int i = 0; i < kTileBytes; i++) {
      EXPECT_EQ(dump[expected_swizzled(i, tile_offset, mode)], src[i])
          << "mode=" << mode << " logical offset " << i;
    }
  }
  cudaFree(d_in);
}
