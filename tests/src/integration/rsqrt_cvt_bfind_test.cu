// bfind.shiftamt, rsqrt.approx edge semantics, and 64-bit int-to-float cvt.
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

__global__ void bfind_kernel(const unsigned *in, unsigned *out) {
  const int i = threadIdx.x;
  unsigned plain, shiftamt;
  asm volatile("bfind.u32 %0, %1;" : "=r"(plain) : "r"(in[i]));
  asm volatile("bfind.shiftamt.u32 %0, %1;" : "=r"(shiftamt) : "r"(in[i]));
  out[i * 2] = plain;
  out[i * 2 + 1] = shiftamt;
}

TEST(WarpCollective, BfindShiftamt) {
  const std::vector<unsigned> in = {0u, 1u, 2u, 3u, 0x80000000u, 0xffffffffu,
                                    0x00010000u, 0x40000000u};
  std::vector<unsigned> out(in.size() * 2, 0xdeadbeefu);
  unsigned *din, *dout;
  ASSERT_EQ(cudaMalloc(&din, in.size() * 4), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dout, out.size() * 4), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(din, in.data(), in.size() * 4, cudaMemcpyHostToDevice),
            cudaSuccess);
  bfind_kernel<<<1, static_cast<int>(in.size())>>>(din, dout);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(out.data(), dout, out.size() * 4,
                       cudaMemcpyDeviceToHost), cudaSuccess);
  for (size_t i = 0; i < in.size(); ++i) {
    if (in[i] == 0) {
      EXPECT_EQ(out[i * 2], 0xffffffffu);
      EXPECT_EQ(out[i * 2 + 1], 0xffffffffu);
    } else {
      const unsigned bit = 31u - __builtin_clz(in[i]);
      EXPECT_EQ(out[i * 2], bit) << in[i];
      EXPECT_EQ(out[i * 2 + 1], 31u - bit) << in[i];
    }
  }
  cudaFree(din); cudaFree(dout);
}
__global__ void rsqrt_kernel(const double *in64, double *out64,
                             const float *in32, float *out32) {
  const int i = threadIdx.x;
  double d;
  asm volatile("rsqrt.approx.f64 %0, %1;" : "=d"(d) : "d"(in64[i]));
  out64[i] = d;
  float f;
  asm volatile("rsqrt.approx.f32 %0, %1;" : "=f"(f) : "f"(in32[i]));
  out32[i] = f;
}

TEST(RsqrtApprox, F64F32EdgeSemantics) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<double> in64 = {4.0, 2.0, 0.25, 1.0, 0.0, -0.0, -1.0,
                                    nan, 3.0, 1e300, 1e-300};
  const std::vector<float> in32 = {4.0f, 2.0f, 0.25f, 1.0f, 0.0f, -0.0f,
                                   -1.0f, nan, 3.0f, 1e30f, 1e-30f};
  const int n = static_cast<int>(in64.size());
  std::vector<double> out64(n);
  std::vector<float> out32(n);
  double *din64, *dout64;
  float *din32, *dout32;
  ASSERT_EQ(cudaMalloc(&din64, n * 8), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dout64, n * 8), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&din32, n * 4), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dout32, n * 4), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(din64, in64.data(), n * 8, cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(din32, in32.data(), n * 4, cudaMemcpyHostToDevice),
            cudaSuccess);
  rsqrt_kernel<<<1, n>>>(din64, dout64, din32, dout32);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(out64.data(), dout64, n * 8, cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(out32.data(), dout32, n * 4, cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int i = 0; i < n; ++i) {
    if (std::isnan(in64[i]) || in64[i] < 0) {
      uint64_t bits;
      std::memcpy(&bits, &out64[i], 8);
      EXPECT_EQ(bits, 0x7ff8000000000000ull) << i;
    } else if (in64[i] == 0) {
      EXPECT_TRUE(std::isinf(out64[i])) << i;
      EXPECT_EQ(std::signbit(out64[i]), std::signbit(in64[i])) << i;
    } else {
      EXPECT_NEAR(out64[i], 1.0 / std::sqrt(in64[i]),
                  1e-12 * (1.0 / std::sqrt(in64[i]))) << i;
    }
    if (std::isnan(in32[i]) || in32[i] < 0) {
      uint32_t bits;
      std::memcpy(&bits, &out32[i], 4);
      EXPECT_EQ(bits, 0x7fc00000u) << i;
    } else if (in32[i] == 0) {
      EXPECT_TRUE(std::isinf(out32[i])) << i;
      EXPECT_EQ(std::signbit(out32[i]), std::signbit(in32[i])) << i;
    } else {
      EXPECT_NEAR(out32[i], 1.0f / std::sqrt(in32[i]),
                  1e-5f * (1.0f / std::sqrt(in32[i]))) << i;
    }
  }
  cudaFree(din64); cudaFree(dout64); cudaFree(din32); cudaFree(dout32);
}
__global__ void cvt64_kernel(const long long *si, const unsigned long long *ui,
                             double *sd, double *ud, float *sf, float *uf) {
  const int i = threadIdx.x;
  asm volatile("cvt.rn.f64.s64 %0, %1;" : "=d"(sd[i]) : "l"(si[i]));
  asm volatile("cvt.rn.f64.u64 %0, %1;" : "=d"(ud[i]) : "l"(ui[i]));
  asm volatile("cvt.rn.f32.s64 %0, %1;" : "=f"(sf[i]) : "l"(si[i]));
  asm volatile("cvt.rz.f32.u64 %0, %1;" : "=f"(uf[i]) : "l"(ui[i]));
}

TEST(Cvt64, Int64ToFloat) {
  const std::vector<long long> si = {16384, -3, 9007199254740993LL, 0};
  const std::vector<unsigned long long> ui = {16384, 3, 9007199254740993ULL, 0};
  std::vector<double> sd(4), ud(4);
  std::vector<float> sf(4), uf(4);
  long long *dsi; unsigned long long *dui;
  double *dsd, *dud; float *dsf, *duf;
  ASSERT_EQ(cudaMalloc(&dsi, 32), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dui, 32), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dsd, 32), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dud, 32), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dsf, 16), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&duf, 16), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dsi, si.data(), 32, cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dui, ui.data(), 32, cudaMemcpyHostToDevice), cudaSuccess);
  cvt64_kernel<<<1, 4>>>(dsi, dui, dsd, dud, dsf, duf);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(sd.data(), dsd, 32, cudaMemcpyDeviceToHost), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(ud.data(), dud, 32, cudaMemcpyDeviceToHost), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(sf.data(), dsf, 16, cudaMemcpyDeviceToHost), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(uf.data(), duf, 16, cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(sd[0], 16384.0); EXPECT_EQ(sd[1], -3.0);
  EXPECT_EQ(sd[2], 9007199254740992.0); EXPECT_EQ(sd[3], 0.0);
  EXPECT_EQ(ud[0], 16384.0); EXPECT_EQ(ud[1], 3.0);
  EXPECT_EQ(ud[2], 9007199254740992.0); EXPECT_EQ(ud[3], 0.0);
  EXPECT_EQ(sf[0], 16384.0f); EXPECT_EQ(sf[1], -3.0f);
  EXPECT_EQ(sf[2], 9007199254740992.0f); EXPECT_EQ(sf[3], 0.0f);
  EXPECT_EQ(uf[0], 16384.0f); EXPECT_EQ(uf[1], 3.0f);
  EXPECT_EQ(uf[2], 9007199254740992.0f); EXPECT_EQ(uf[3], 0.0f);
  cudaFree(dsi); cudaFree(dui); cudaFree(dsd);
  cudaFree(dud); cudaFree(dsf); cudaFree(duf);
}

}  // namespace
