#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <mma.h>

namespace {
namespace wmma = nvcuda::wmma;

template <typename Accum>
__global__ void wmma_fp16(const half *a, const half *b, Accum *out) {
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
  wmma::fragment<wmma::accumulator, 16, 16, 16, Accum> acc;
  wmma::load_matrix_sync(fa, a, 16);
  wmma::load_matrix_sync(fb, b, 16);
  wmma::fill_fragment(acc, Accum(0.5f));
  wmma::mma_sync(acc, fa, fb, acc);
  wmma::store_matrix_sync(out, acc, 16, wmma::mem_row_major);
}

template <typename Accum>
void check_fp16_pairs() {
  // A signed diagonal and distinct adjacent B elements expose swapped halves.
  // All inputs and results are exactly representable in binary16.
  half a[256], b[256];
  Accum out[256];
  for (int i = 0; i < 256; ++i) {
    a[i] = __float2half(i % 17 == 0 ? (i / 16 % 2 ? -2.0f : 1.0f) : 0.0f);
    b[i] = __float2half((i - 128) * 0.25f);
  }

  half *da, *db;
  Accum *result;
  ASSERT_EQ(cudaMalloc(&da, sizeof(a)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&db, sizeof(b)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&result, sizeof(out)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(da, a, sizeof(a), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(db, b, sizeof(b), cudaMemcpyHostToDevice), cudaSuccess);
  wmma_fp16<<<1, 32>>>(da, db, result);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(out, result, sizeof(out), cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaFree(result), cudaSuccess);
  ASSERT_EQ(cudaFree(db), cudaSuccess);
  ASSERT_EQ(cudaFree(da), cudaSuccess);

  for (int i = 0; i < 256; ++i) {
    const float scale = __half2float(a[(i / 16) * 17]);
    EXPECT_EQ(static_cast<float>(out[i]), scale * __half2float(b[i]) + 0.5f)
        << "element " << i;
  }
}

TEST(PtxWmma, Fp16InputsFp32Accumulator) { check_fp16_pairs<float>(); }

TEST(PtxWmma, Fp16InputsFp16Accumulator) { check_fp16_pairs<half>(); }
}  // namespace
