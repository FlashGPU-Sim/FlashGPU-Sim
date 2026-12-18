// FP64 DMMA (mma.sync m16n8k4/k8 f64) fragment layout and accumulation.
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

// FP64 DMMA fragment layout (m16n8): lane groupID=lane/4, tig=lane%4.
// A (16xK): regs [(groupID,tig),(groupID+8,tig)] and for K=8 also
// [(groupID,tig+4),(groupID+8,tig+4)]. B (Kx8): [(tig,groupID)] and for
// K=8 also [(tig+4,groupID)]. C/D (16x8): [(groupID,2*tig),(groupID,2*tig+1),
// (groupID+8,2*tig),(groupID+8,2*tig+1)].
template <int K>
__global__ void dmma_kernel(const double *A, const double *B, const double *C,
                            double *D) {
  const int lane = threadIdx.x & 31;
  const int group = lane / 4, tig = lane % 4;
  double a[4], b[2], c[4], d[4];
  a[0] = A[group * K + tig];
  a[1] = A[(group + 8) * K + tig];
  b[0] = B[tig * 8 + group];
  if (K == 8) {
    a[2] = A[group * K + tig + 4];
    a[3] = A[(group + 8) * K + tig + 4];
    b[1] = B[(tig + 4) * 8 + group];
  }
  c[0] = C[group * 8 + tig * 2];
  c[1] = C[group * 8 + tig * 2 + 1];
  c[2] = C[(group + 8) * 8 + tig * 2];
  c[3] = C[(group + 8) * 8 + tig * 2 + 1];
  if (K == 8) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f64.f64.f64.f64 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=d"(d[0]), "=d"(d[1]), "=d"(d[2]), "=d"(d[3])
        : "d"(a[0]), "d"(a[1]), "d"(a[2]), "d"(a[3]), "d"(b[0]), "d"(b[1]),
          "d"(c[0]), "d"(c[1]), "d"(c[2]), "d"(c[3]));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k4.row.col.f64.f64.f64.f64 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};"
        : "=d"(d[0]), "=d"(d[1]), "=d"(d[2]), "=d"(d[3])
        : "d"(a[0]), "d"(a[1]), "d"(b[0]), "d"(c[0]), "d"(c[1]), "d"(c[2]),
          "d"(c[3]));
  }
  D[group * 8 + tig * 2] = d[0];
  D[group * 8 + tig * 2 + 1] = d[1];
  D[(group + 8) * 8 + tig * 2] = d[2];
  D[(group + 8) * 8 + tig * 2 + 1] = d[3];
}

template <int K>
void check_dmma() {
  std::vector<double> A(16 * K), B(K * 8), C(16 * 8), D(16 * 8, -999.0);
  for (int i = 0; i < 16 * K; ++i)
    A[i] = ((i % 7) - 3 + 0.25 * (i % 3)) * 1e10 + 1e-10 * (i % 3);
  for (int i = 0; i < K * 8; ++i) B[i] = (i % 5) - 2 - 0.5 * (i % 2);
  for (int i = 0; i < 16 * 8; ++i) C[i] = 0.125 * i - 4.0;
  double *dA, *dB, *dC, *dD;
  ASSERT_EQ(cudaMalloc(&dA, A.size() * 8), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dB, B.size() * 8), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dC, C.size() * 8), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dD, D.size() * 8), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dA, A.data(), A.size() * 8, cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dB, B.data(), B.size() * 8, cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dC, C.data(), C.size() * 8, cudaMemcpyHostToDevice),
            cudaSuccess);
  dmma_kernel<K><<<1, 32>>>(dA, dB, dC, dD);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(D.data(), dD, D.size() * 8, cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int m = 0; m < 16; ++m)
    for (int n = 0; n < 8; ++n) {
      double expect = C[m * 8 + n];
      for (int k = 0; k < K; ++k) expect += A[m * K + k] * B[k * 8 + n];
      EXPECT_NEAR(D[m * 8 + n], expect, 1e-9 * (1.0 + std::fabs(expect)))
          << m << "," << n;
    }
  cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dD);
}

TEST(Fp64Dmma, M16N8K8) { check_dmma<8>(); }
TEST(Fp64Dmma, M16N8K4) { check_dmma<4>(); }

}  // namespace
