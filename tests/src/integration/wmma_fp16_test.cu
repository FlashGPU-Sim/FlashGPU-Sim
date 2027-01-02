#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <mma.h>

namespace {
namespace wmma = nvcuda::wmma;

template <typename C, typename D>
struct alignas(32) Tile {
  half a[256], b[256];
  C c[256];
  D d[256];
};

template <bool Chain = false, typename C, typename D>
__global__ void wmma_fp16(Tile<C, D> *tile) {
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
  wmma::fragment<wmma::accumulator, 16, 16, 16, C> c;
  wmma::fragment<wmma::accumulator, 16, 16, 16, D> d;
  wmma::load_matrix_sync(fa, tile->a, 16);
  wmma::load_matrix_sync(fb, tile->b, 16);
  wmma::load_matrix_sync(c, tile->c, 16, wmma::mem_row_major);
  wmma::mma_sync(d, fa, fb, c);
  if constexpr (Chain) wmma::mma_sync(d, fa, fb, d);
  wmma::store_matrix_sync(tile->d, d, 16, wmma::mem_row_major);
}

__global__ void wmma_shared(Tile<float, float> *tile) {
  __shared__ __align__(32) half a[256], b[256];
  __shared__ __align__(32) float c[256], d[256];
  for (int i = threadIdx.x; i < 256; i += 32) {
    a[i] = tile->a[i];
    b[i] = tile->b[i];
    c[i] = tile->c[i];
    d[i] = -1.0f;
  }
  __syncthreads();
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::load_matrix_sync(fa, a, 16);
  wmma::load_matrix_sync(fb, b, 16);
  wmma::load_matrix_sync(acc, c, 16, wmma::mem_row_major);
  wmma::mma_sync(acc, fa, fb, acc);
  wmma::store_matrix_sync(d, acc, 16, wmma::mem_row_major);
  __syncthreads();
  for (int i = threadIdx.x; i < 256; i += 32) tile->d[i] = d[i];
}

__global__ void wmma_default_stride(Tile<half, half> *tile) {
  // Omit the address space and stride on both instructions. Transposing
  // through a fragment also checks the C/D layout independently of MMA.
  asm volatile(
      "{\n\t"
      ".reg .b32 f<4>;\n\t"
      "wmma.load.c.sync.aligned.row.m16n16k16.f16 {f0,f1,f2,f3}, [%0];\n\t"
      "wmma.store.d.sync.aligned.col.m16n16k16.f16 [%1], {f0,f1,f2,f3};\n\t"
      "}"
      :
      : "l"(tile->c), "l"(tile->d)
      : "memory");
}

template <typename C, typename D, typename Kernel>
void run_tile(Tile<C, D> &tile, Kernel kernel) {
  Tile<C, D> *device;
  ASSERT_EQ(cudaMalloc(&device, sizeof(tile)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(device, &tile, sizeof(tile), cudaMemcpyHostToDevice),
            cudaSuccess);
  kernel<<<1, 32>>>(device);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(tile.d, device->d, sizeof(tile.d), cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaFree(device), cudaSuccess);
}

template <typename Accum, bool Chain = false>
void check_fp16_pairs() {
  // All inputs and results are exactly representable in binary16.
  Tile<Accum, Accum> tile{};
  for (int i = 0; i < 256; ++i) {
    tile.a[i] = __float2half(i % 17 == 0 ? (i / 16 % 2 ? -2.0f : 1.0f) : 0.0f);
    tile.b[i] = __float2half((i - 128) * 0.25f);
    tile.c[i] = Accum(Chain ? i * 0.125f : 0.5f);
  }
  ASSERT_NO_FATAL_FAILURE(run_tile(tile, wmma_fp16<Chain, Accum, Accum>));
  for (int i = 0; i < 256; ++i) {
    const float scale = __half2float(tile.a[(i / 16) * 17]);
    const float product = scale * __half2float(tile.b[i]);
    EXPECT_EQ(static_cast<float>(tile.d[i]),
              (Chain ? 2 : 1) * product + static_cast<float>(tile.c[i]))
        << "element " << i;
  }
}

TEST(PtxWmma, Fp16InputsFp32Accumulator) { check_fp16_pairs<float>(); }
TEST(PtxWmma, Fp16InputsFp16Accumulator) { check_fp16_pairs<half>(); }
TEST(PtxWmma, ChainedFp16Accumulator) { check_fp16_pairs<half, true>(); }

template <typename C, typename D>
void check_precision(float initial, float expected) {
  Tile<C, D> tile{};
  for (int i = 0; i < 256; ++i) {
    tile.a[i] = __float2half(i % 17 == 0 ? 256.0f : 0.0f);
    tile.b[i] = __float2half(256.0f);
    tile.c[i] = C(initial);
    tile.d[i] = D(-1.0f);
  }
  ASSERT_NO_FATAL_FAILURE(run_tile(tile, wmma_fp16<false, C, D>));
  for (int i = 0; i < 256; ++i)
    EXPECT_EQ(static_cast<float>(tile.d[i]), expected) << "element " << i;
}

TEST(PtxWmma, Fp32ProductExceedsHalfRange) {
  check_precision<float, float>(0.5f, 65536.5f);
}

TEST(PtxWmma, Fp16ToFp32ProductExceedsHalfRange) {
  check_precision<half, float>(0.5f, 65536.5f);
}

TEST(PtxWmma, Fp32ToFp16CancellationBeforeRounding) {
  check_precision<float, half>(-65536.0f, 0.0f);
}

TEST(PtxWmma, Fp32RetainsSmallDotProductTerms) {
  // The sum 2048 + 1 is halfway between two FP16 values. All three
  // products and the exact final result are representable in FP16.
  Tile<float, float> tile{};
  for (int i = 0; i < 16; ++i) {
    tile.a[16 * i] = __float2half(2048.0f);
    tile.a[16 * i + 1] = __float2half(1.0f);
    tile.a[16 * i + 2] = __float2half(-2048.0f);
  }
  for (auto &value : tile.b) value = __float2half(1.0f);
  ASSERT_NO_FATAL_FAILURE(run_tile(tile, wmma_fp16<false, float, float>));
  for (int i = 0; i < 256; ++i)
    EXPECT_EQ(tile.d[i], 1.0f) << "element " << i;
}

TEST(PtxWmma, SharedInputsAndOutput) {
  Tile<float, float> tile{};
  for (int i = 0; i < 256; ++i) {
    tile.a[i] = __float2half(i % 17 == 0 ? 1.0f : 0.0f);
    tile.b[i] = __float2half(i + 1.0f);
    tile.c[i] = 2.0f;
  }
  ASSERT_NO_FATAL_FAILURE(run_tile(tile, wmma_shared));
  for (int i = 0; i < 256; ++i)
    EXPECT_EQ(tile.d[i], i + 3.0f) << "element " << i;
}

TEST(PtxWmma, DefaultStrideAndColumnMajorStore) {
  Tile<half, half> tile{};
  for (int i = 0; i < 256; ++i) tile.c[i] = __float2half(i + 1.0f);
  ASSERT_NO_FATAL_FAILURE(run_tile(tile, wmma_default_stride));
  for (int i = 0; i < 256; ++i)
    EXPECT_EQ(__half2float(tile.d[i]), (i % 16) * 16 + i / 16 + 1.0f)
        << "element " << i;
}
}  // namespace
