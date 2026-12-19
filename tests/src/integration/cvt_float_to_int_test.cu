// Float-to-integer cvt: 64-bit range, saturation, NaN, rounding modes.
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

__global__ void cvt_d64_kernel(const double *in, long long *s64,
                               unsigned long long *u64) {
  const int i = threadIdx.x;
  asm volatile("cvt.rzi.s64.f64 %0, %1;" : "=l"(s64[i]) : "d"(in[i]));
  asm volatile("cvt.rzi.u64.f64 %0, %1;" : "=l"(u64[i]) : "d"(in[i]));
}

__global__ void cvt_f64_kernel(const float *in, long long *s64,
                               unsigned long long *u64) {
  const int i = threadIdx.x;
  asm volatile("cvt.rzi.s64.f32 %0, %1;" : "=l"(s64[i]) : "f"(in[i]));
  asm volatile("cvt.rzi.u64.f32 %0, %1;" : "=l"(u64[i]) : "f"(in[i]));
}

__global__ void cvt_nan_kernel(double dnan, float fnan, int *out) {
  asm volatile("cvt.rzi.s32.f32 %0, %1;" : "=r"(out[0]) : "f"(fnan));
  asm volatile("cvt.rzi.u32.f32 %0, %1;" : "=r"(out[1]) : "f"(fnan));
  asm volatile("cvt.rzi.s32.f64 %0, %1;" : "=r"(out[2]) : "d"(dnan));
  asm volatile("cvt.rzi.u32.f64 %0, %1;" : "=r"(out[3]) : "d"(dnan));
}

__global__ void cvt_round_kernel(const double *in, int *out) {
  const int i = threadIdx.x;
  asm volatile("cvt.rzi.s32.f64 %0, %1;" : "=r"(out[i * 4 + 0]) : "d"(in[i]));
  asm volatile("cvt.rni.s32.f64 %0, %1;" : "=r"(out[i * 4 + 1]) : "d"(in[i]));
  asm volatile("cvt.rmi.s32.f64 %0, %1;" : "=r"(out[i * 4 + 2]) : "d"(in[i]));
  asm volatile("cvt.rpi.s32.f64 %0, %1;" : "=r"(out[i * 4 + 3]) : "d"(in[i]));
}

__global__ void cvt_narrow_kernel(const double *in, int *out) {
  const int i = threadIdx.x;
  asm volatile("cvt.rzi.s8.f64 %0, %1;" : "=r"(out[i * 2 + 0]) : "d"(in[i]));
  asm volatile("cvt.rzi.u8.f64 %0, %1;" : "=r"(out[i * 2 + 1]) : "d"(in[i]));
}

template <typename T>
T *copy_to_device(const std::vector<T> &host) {
  T *dev;
  EXPECT_EQ(cudaMalloc(&dev, host.size() * sizeof(T)), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(dev, host.data(), host.size() * sizeof(T),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  return dev;
}

template <typename T>
std::vector<T> copy_to_host(T *dev, size_t n) {
  std::vector<T> host(n);
  EXPECT_EQ(cudaMemcpy(host.data(), dev, n * sizeof(T),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(dev);
  return host;
}

TEST(CvtFloatToInt, F64ToInt64) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  const double scale = 70368744177664.0;  // 2^46
  const std::vector<double> in = {scale, -scale, 5.52e15, 1e20, -1e20,
                                  nan,   inf,    -inf,   -1.0,  2.9};
  const int n = static_cast<int>(in.size());
  double *din = copy_to_device(in);
  long long *ds64;
  unsigned long long *du64;
  ASSERT_EQ(cudaMalloc(&ds64, n * 8), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&du64, n * 8), cudaSuccess);
  cvt_d64_kernel<<<1, n>>>(din, ds64, du64);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto s64 = copy_to_host(ds64, n);
  const auto u64 = copy_to_host(du64, n);
  cudaFree(din);
  EXPECT_EQ(s64[0], 70368744177664LL);
  EXPECT_EQ(s64[1], -70368744177664LL);
  EXPECT_EQ(s64[2], 5520000000000000LL);
  EXPECT_EQ(s64[3], INT64_MAX);
  EXPECT_EQ(s64[4], INT64_MIN);
  EXPECT_EQ(s64[5], INT64_MIN);
  EXPECT_EQ(s64[6], INT64_MAX);
  EXPECT_EQ(s64[7], INT64_MIN);
  EXPECT_EQ(s64[8], -1);
  EXPECT_EQ(s64[9], 2);
  EXPECT_EQ(u64[0], 70368744177664ULL);
  EXPECT_EQ(u64[1], 0ULL);
  EXPECT_EQ(u64[2], 5520000000000000ULL);
  EXPECT_EQ(u64[3], UINT64_MAX);
  EXPECT_EQ(u64[4], 0ULL);
  EXPECT_EQ(u64[5], 1ULL << 63);
  EXPECT_EQ(u64[6], UINT64_MAX);
  EXPECT_EQ(u64[7], 0ULL);
  EXPECT_EQ(u64[8], 0ULL);
  EXPECT_EQ(u64[9], 2ULL);
}

TEST(CvtFloatToInt, F32ToInt64) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const std::vector<float> in = {1e10f, -1e10f, nan, inf, -inf, 3.9f};
  const int n = static_cast<int>(in.size());
  float *din = copy_to_device(in);
  long long *ds64;
  unsigned long long *du64;
  ASSERT_EQ(cudaMalloc(&ds64, n * 8), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&du64, n * 8), cudaSuccess);
  cvt_f64_kernel<<<1, n>>>(din, ds64, du64);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto s64 = copy_to_host(ds64, n);
  const auto u64 = copy_to_host(du64, n);
  cudaFree(din);
  EXPECT_EQ(s64[0], 10000000000LL);
  EXPECT_EQ(s64[1], -10000000000LL);
  EXPECT_EQ(s64[2], INT64_MIN);
  EXPECT_EQ(s64[3], INT64_MAX);
  EXPECT_EQ(s64[4], INT64_MIN);
  EXPECT_EQ(s64[5], 3);
  EXPECT_EQ(u64[0], 10000000000ULL);
  EXPECT_EQ(u64[1], 0ULL);
  EXPECT_EQ(u64[2], 1ULL << 63);
  EXPECT_EQ(u64[3], UINT64_MAX);
  EXPECT_EQ(u64[4], 0ULL);
  EXPECT_EQ(u64[5], 3ULL);
}

TEST(CvtFloatToInt, NaNNarrowDestinations) {
  int *dout;
  ASSERT_EQ(cudaMalloc(&dout, 16), cudaSuccess);
  cvt_nan_kernel<<<1, 1>>>(std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<float>::quiet_NaN(), dout);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto out = copy_to_host(dout, 4);
  EXPECT_EQ(out[0], 0);
  EXPECT_EQ(out[1], 0);
  EXPECT_EQ(out[2], INT32_MIN);
  EXPECT_EQ(static_cast<unsigned>(out[3]), 1u << 31);
}

TEST(CvtFloatToInt, RoundingModes) {
  const std::vector<double> in = {2.5, 3.5, -2.5, -3.5};
  double *din = copy_to_device(in);
  int *dout;
  ASSERT_EQ(cudaMalloc(&dout, 64), cudaSuccess);
  cvt_round_kernel<<<1, 4>>>(din, dout);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto out = copy_to_host(dout, 16);
  cudaFree(din);
  // rzi, rni (ties to even), rmi, rpi
  const int expected[16] = {2, 2, 2, 3, 3, 4, 3, 4,
                            -2, -2, -3, -2, -3, -4, -4, -3};
  for (int i = 0; i < 16; ++i) EXPECT_EQ(out[i], expected[i]) << i;
}

TEST(CvtFloatToInt, NarrowSaturation) {
  const std::vector<double> in = {1000.0, -1000.0, 100.0, -5.0};
  double *din = copy_to_device(in);
  int *dout;
  ASSERT_EQ(cudaMalloc(&dout, 32), cudaSuccess);
  cvt_narrow_kernel<<<1, 4>>>(din, dout);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto out = copy_to_host(dout, 8);
  cudaFree(din);
  EXPECT_EQ(out[0], 127);
  EXPECT_EQ(out[1], 255);
  EXPECT_EQ(out[2], -128);
  EXPECT_EQ(out[3], 0);
  EXPECT_EQ(out[4], 100);
  EXPECT_EQ(out[5], 100);
  EXPECT_EQ(out[6], -5);
  EXPECT_EQ(out[7], 0);
}

__global__ void cvt_narrow_nan_kernel(double dnan, int *out) {
  asm volatile("cvt.rzi.s8.f64 %0, %1;" : "=r"(out[0]) : "d"(dnan));
  asm volatile("cvt.rzi.u8.f64 %0, %1;" : "=r"(out[1]) : "d"(dnan));
  asm volatile("cvt.rzi.s16.f64 %0, %1;" : "=r"(out[2]) : "d"(dnan));
  asm volatile("cvt.rzi.s16.f64 %0, %1;" : "=r"(out[3]) : "d"(-5.0));
  asm volatile("cvt.rzi.u32.f64 %0, %1;" : "=r"(out[4]) : "d"(3000000000.0));
}

TEST(CvtFloatToInt, NarrowNaNAndU32AboveS32Max) {
  int *dout;
  ASSERT_EQ(cudaMalloc(&dout, 20), cudaSuccess);
  cvt_narrow_nan_kernel<<<1, 1>>>(
      std::numeric_limits<double>::quiet_NaN(), dout);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto out = copy_to_host(dout, 5);
  EXPECT_EQ(out[0], -128);
  EXPECT_EQ(out[1], 128);
  EXPECT_EQ(out[2], -32768);
  EXPECT_EQ(out[3], -5);
  EXPECT_EQ(static_cast<unsigned>(out[4]), 3000000000u);
}

__global__ void cvt_ftz_kernel(float pos, float neg, int *out) {
  asm volatile("cvt.rpi.s32.f32 %0, %1;" : "=r"(out[0]) : "f"(pos));
  asm volatile("cvt.rpi.ftz.s32.f32 %0, %1;" : "=r"(out[1]) : "f"(pos));
  asm volatile("cvt.rmi.s32.f32 %0, %1;" : "=r"(out[2]) : "f"(neg));
  asm volatile("cvt.rmi.ftz.s32.f32 %0, %1;" : "=r"(out[3]) : "f"(neg));
}

TEST(CvtFloatToInt, SubnormalFtz) {
  int *dout;
  ASSERT_EQ(cudaMalloc(&dout, 16), cudaSuccess);
  cvt_ftz_kernel<<<1, 1>>>(1e-40f, -1e-40f, dout);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto out = copy_to_host(dout, 4);
  EXPECT_EQ(out[0], 1);
  EXPECT_EQ(out[1], 0);
  EXPECT_EQ(out[2], -1);
  EXPECT_EQ(out[3], 0);
}

}  // namespace
