// Warp-collective PTX: redux.sync, match.sync, and copysign.
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

__global__ void redux_kernel(const int *in, int *out) {
  const int lane = threadIdx.x & 31;
  const int v = in[blockIdx.x * 32 + lane];
  int add, mx, mn;
  unsigned uadd, band, bor, bxor;
  const unsigned uv = static_cast<unsigned>(v);
  asm volatile("redux.sync.add.s32 %0, %1, 0xffffffff;" : "=r"(add) : "r"(v));
  asm volatile("redux.sync.max.s32 %0, %1, 0xffffffff;" : "=r"(mx) : "r"(v));
  asm volatile("redux.sync.min.s32 %0, %1, 0xffffffff;" : "=r"(mn) : "r"(v));
  asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(uadd) : "r"(uv));
  asm volatile("redux.sync.and.b32 %0, %1, 0xffffffff;" : "=r"(band) : "r"(uv));
  asm volatile("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(bor) : "r"(uv));
  asm volatile("redux.sync.xor.b32 %0, %1, 0xffffffff;" : "=r"(bxor) : "r"(uv));
  // Partial membermask: only even lanes participate.
  int even_add;
  asm volatile("redux.sync.add.s32 %0, %1, 0x55555555;" : "=r"(even_add) : "r"(v));
  int *o = out + blockIdx.x * 32 * 8 + lane * 8;
  o[0] = add; o[1] = mx; o[2] = mn; o[3] = static_cast<int>(uadd);
  o[4] = static_cast<int>(band); o[5] = static_cast<int>(bor);
  o[6] = static_cast<int>(bxor); o[7] = even_add;
}

TEST(WarpCollective, ReduxSyncOpsAndMembermask) {
  constexpr int kWarps = 4;
  std::vector<int> in(kWarps * 32), out(kWarps * 32 * 8, -777);
  for (int i = 0; i < kWarps * 32; ++i) in[i] = (i * 37) % 61 - 30;
  int *din, *dout;
  ASSERT_EQ(cudaMalloc(&din, in.size() * 4), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dout, out.size() * 4), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(din, in.data(), in.size() * 4, cudaMemcpyHostToDevice),
            cudaSuccess);
  redux_kernel<<<kWarps, 32>>>(din, dout);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(out.data(), dout, out.size() * 4,
                       cudaMemcpyDeviceToHost), cudaSuccess);
  for (int w = 0; w < kWarps; ++w) {
    int add = 0, mx = INT32_MIN, mn = INT32_MAX, even = 0;
    unsigned band = 0xffffffffu, bor = 0, bxor = 0;
    for (int l = 0; l < 32; ++l) {
      const int v = in[w * 32 + l];
      add += v; mx = std::max(mx, v); mn = std::min(mn, v);
      band &= static_cast<unsigned>(v); bor |= static_cast<unsigned>(v);
      bxor ^= static_cast<unsigned>(v);
      if ((l & 1) == 0) even += v;
    }
    for (int l = 0; l < 32; ++l) {
      const int *o = &out[(w * 32 + l) * 8];
      EXPECT_EQ(o[0], add); EXPECT_EQ(o[1], mx); EXPECT_EQ(o[2], mn);
      EXPECT_EQ(o[3], add);
      EXPECT_EQ(static_cast<unsigned>(o[4]), band);
      EXPECT_EQ(static_cast<unsigned>(o[5]), bor);
      EXPECT_EQ(static_cast<unsigned>(o[6]), bxor);
      if ((l & 1) == 0) EXPECT_EQ(o[7], even);
    }
  }
  cudaFree(din); cudaFree(dout);
}
__global__ void match_kernel(const unsigned *in, unsigned *out) {
  const int lane = threadIdx.x & 31;
  const unsigned v = in[lane];
  unsigned any_mask, all_mask, all_pred;
  asm volatile("match.any.sync.b32 %0, %1, 0xffffffff;" : "=r"(any_mask) : "r"(v));
  asm volatile(
      "{.reg .pred p; match.all.sync.b32 %0|p, %2, 0xffffffff;"
      " selp.u32 %1, 1, 0, p;}"
      : "=r"(all_mask), "=r"(all_pred) : "r"(v));
  unsigned partial;
  asm volatile("match.any.sync.b32 %0, %1, 0x0000ffff;" : "=r"(partial) : "r"(v));
  out[lane * 4 + 0] = any_mask;
  out[lane * 4 + 1] = all_mask;
  out[lane * 4 + 2] = all_pred;
  out[lane * 4 + 3] = partial;
}

TEST(WarpCollective, MatchAnyAllAndPartialMask) {
  std::vector<unsigned> in(32), out(128, 0xdeadbeefu);
  for (int i = 0; i < 32; ++i) in[i] = (i % 5) * 7 + 1;
  unsigned *din, *dout;
  ASSERT_EQ(cudaMalloc(&din, 128), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dout, 512), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(din, in.data(), 128, cudaMemcpyHostToDevice), cudaSuccess);
  match_kernel<<<1, 32>>>(din, dout);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(out.data(), dout, 512, cudaMemcpyDeviceToHost), cudaSuccess);
  for (int l = 0; l < 32; ++l) {
    unsigned expect = 0, partial = 0;
    for (int p = 0; p < 32; ++p) {
      if (in[p] == in[l]) {
        expect |= 1u << p;
        if (p < 16) partial |= 1u << p;
      }
    }
    EXPECT_EQ(out[l * 4 + 0], expect) << l;
    EXPECT_EQ(out[l * 4 + 1], 0u) << l;  // match.all mismatch: d = 0
    EXPECT_EQ(out[l * 4 + 2], expect == 0xffffffffu ? 1u : 0u) << l;
    EXPECT_EQ(out[l * 4 + 3], partial) << l;
  }
  // Uniform input: match.all succeeds with d = full mask, p = true.
  std::vector<unsigned> uniform(32, 42u);
  ASSERT_EQ(cudaMemcpy(din, uniform.data(), 128, cudaMemcpyHostToDevice),
            cudaSuccess);
  match_kernel<<<1, 32>>>(din, dout);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(out.data(), dout, 512, cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int l = 0; l < 32; ++l) {
    EXPECT_EQ(out[l * 4 + 0], 0xffffffffu) << l;
    EXPECT_EQ(out[l * 4 + 1], 0xffffffffu) << l;
    EXPECT_EQ(out[l * 4 + 2], 1u) << l;
    EXPECT_EQ(out[l * 4 + 3], 0x0000ffffu) << l;
  }
  cudaFree(din); cudaFree(dout);
}
__global__ void copysign_kernel(const double *a, const double *b, double *d,
                                const float *af, const float *bf, float *df) {
  const int i = threadIdx.x;
  asm volatile("copysign.f64 %0, %1, %2;" : "=d"(d[i]) : "d"(a[i]), "d"(b[i]));
  asm volatile("copysign.f32 %0, %1, %2;" : "=f"(df[i]) : "f"(af[i]), "f"(bf[i]));
}

TEST(Copysign, F64F32SignBit) {
  // PTX copysign.type d, a, b takes the sign bit of a and magnitude of b
  // (reverse of C99 copysign(mag, sign)).
  const std::vector<double> a = {-1.0, 1.0, -1.0, 1.0};
  const std::vector<double> b = {3.5, -3.5, 0.0, -0.0};
  const std::vector<float> af = {-1.0f, 1.0f, -1.0f, 1.0f};
  const std::vector<float> bf = {3.5f, -3.5f, 0.0f, -0.0f};
  std::vector<double> d(4);
  std::vector<float> df(4);
  double *da, *db, *dd;
  float *daf, *dbf, *ddf;
  ASSERT_EQ(cudaMalloc(&da, 32), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&db, 32), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dd, 32), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&daf, 16), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dbf, 16), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&ddf, 16), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(da, a.data(), 32, cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(db, b.data(), 32, cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(daf, af.data(), 16, cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dbf, bf.data(), 16, cudaMemcpyHostToDevice), cudaSuccess);
  copysign_kernel<<<1, 4>>>(da, db, dd, daf, dbf, ddf);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d.data(), dd, 32, cudaMemcpyDeviceToHost), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(df.data(), ddf, 16, cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(d[0], -3.5); EXPECT_EQ(d[1], 3.5);
  EXPECT_TRUE(d[2] == 0 && std::signbit(d[2]));
  EXPECT_TRUE(d[3] == 0 && !std::signbit(d[3]));
  EXPECT_EQ(df[0], -3.5f); EXPECT_EQ(df[1], 3.5f);
  EXPECT_TRUE(df[2] == 0 && std::signbit(df[2]));
  EXPECT_TRUE(df[3] == 0 && !std::signbit(df[3]));
  cudaFree(da); cudaFree(db); cudaFree(dd);
  cudaFree(daf); cudaFree(dbf); cudaFree(ddf);
}

}  // namespace
