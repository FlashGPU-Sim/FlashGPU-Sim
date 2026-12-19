// TMA im2col modes, createpolicy, and dp4a differential tests.
//
// The tensor is NHWC with C=4 uint32 channels, so one pixel row is 16B.
// Tensor-map dimensions/coords are ordered {C, W, H, N}; pixel-box corner
// arrays passed to cuTensorMapEncodeIm2col are ordered {H, W} at rank 4.
// Expected results are computed by an independent host reference that
// enumerates pixels directly from the PTX bounding-box rules.
#include <cstdint>
#include <cstring>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "ptx/mbarrier.cuh"

using flashgpu::test::ptx::mbarrier_arrive_expect_tx;
using flashgpu::test::ptx::mbarrier_init;
using flashgpu::test::ptx::mbarrier_inval;
using flashgpu::test::ptx::mbarrier_wait_parity;

namespace {

constexpr int kChannels = 4;
constexpr int kW = 4;
constexpr int kH = 4;
constexpr int kN = 2;
constexpr int kMaxPixels = 160;

uint32_t value_at(int n, int h, int w, int c) {
  return static_cast<uint32_t>(n * 1000 + h * 100 + w * 10 + c);
}

std::vector<uint32_t> make_tensor() {
  std::vector<uint32_t> data(kN * kH * kW * kChannels);
  for (int n = 0; n < kN; ++n)
    for (int h = 0; h < kH; ++h)
      for (int w = 0; w < kW; ++w)
        for (int c = 0; c < kChannels; ++c)
          data[((n * kH + h) * kW + w) * kChannels + c] = value_at(n, h, w, c);
  return data;
}

// Host reference for .im2col at rank 4.  lower/upper are {W,H} corners,
// offsets are {offW, offH}, coord is {C,W,H,N}.
std::vector<uint32_t> reference_im2col(const std::vector<uint32_t> &tensor,
                                       int lower_w, int upper_w, int lower_h,
                                       int upper_h, int off_w, int off_h,
                                       int coord_c, int coord_w, int coord_h,
                                       int coord_n, int pixels,
                                       int stride_w = 1, int stride_h = 1) {
  const int win_lo_w = lower_w + off_w;
  const int win_hi_w = (kW - 1) + upper_w + off_w;
  const int win_lo_h = lower_h + off_h;
  const int win_hi_h = (kH - 1) + upper_h + off_h;
  int w = coord_w + off_w;
  int h = coord_h + off_h;
  int n = coord_n;
  std::vector<uint32_t> out(pixels * kChannels, 0);
  for (int p = 0; p < pixels; ++p) {
    for (int c = 0; c < kChannels; ++c) {
      const int channel = coord_c + c;
      if (n >= 0 && n < kN && h >= 0 && h < kH && w >= 0 && w < kW &&
          channel >= 0 && channel < kChannels)
        out[p * kChannels + c] =
            tensor[((n * kH + h) * kW + w) * kChannels + channel];
    }
    w += stride_w;
    if (w > win_hi_w) {
      w = win_lo_w;
      h += stride_h;
      if (h > win_hi_h) {
        h = win_lo_h;
        ++n;
      }
    }
  }
  return out;
}

__device__ uint32_t smem_u32(const void *ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

// mode: 0=.im2col load, 1=.im2col_no_offs store, 2=.im2col::w load,
//       3=.im2col::w::128 load, 4=.im2col_no_offs::w store
template <int MODE>
__global__ void im2col_kernel(const CUtensorMap *tmap, uint32_t *out,
                              const uint32_t *in, int coord_c, int coord_w,
                              int coord_h, int coord_n, int info0, int info1,
                              int pixels) {
  __shared__ alignas(128) uint32_t smem[kMaxPixels * kChannels];
  __shared__ uint64_t bar;
  const int tid = threadIdx.x;
  const int bytes = pixels * kChannels * 4;
  if (tid == 0) mbarrier_init(&bar, 1);
  __syncthreads();
  if (MODE == 1 || MODE == 4) {
    for (int i = tid; i < pixels * kChannels; i += blockDim.x) smem[i] = in[i];
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;");
    __syncthreads();
    if (tid == 0) {
      const uint64_t tmap_addr = reinterpret_cast<uint64_t>(tmap);
      if (MODE == 1) {
        asm volatile(
            "cp.async.bulk.tensor.4d.global.shared::cta.im2col_no_offs"
            ".bulk_group [%0, {%1, %2, %3, %4}], [%5];"
            ::"l"(tmap_addr), "r"(coord_c), "r"(coord_w), "r"(coord_h),
              "r"(coord_n), "r"(smem_u32(smem)));
      } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || \
     (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
        asm volatile(
            "cp.async.bulk.tensor.4d.global.shared::cta.im2col_no_offs::w"
            ".bulk_group [%0, {%1, %2, %3, %4}], [%5];"
            ::"l"(tmap_addr), "r"(coord_c), "r"(coord_w), "r"(coord_h),
              "r"(coord_n), "r"(smem_u32(smem)));
#endif
      }
      asm volatile("cp.async.bulk.commit_group;");
      asm volatile("cp.async.bulk.wait_group.read 0;");
    }
    return;
  }
  if (tid == 0) {
    mbarrier_arrive_expect_tx(&bar, bytes);
    const uint64_t tmap_addr = reinterpret_cast<uint64_t>(tmap);
    if (MODE == 0) {
      asm volatile(
          "cp.async.bulk.tensor.4d.shared::cta.global.im2col"
          ".mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], [%6], "
          "{%7, %8};"
          ::"r"(smem_u32(smem)), "l"(tmap_addr), "r"(coord_c), "r"(coord_w),
            "r"(coord_h), "r"(coord_n), "r"(smem_u32(&bar)),
            "h"(static_cast<uint16_t>(info0)),
            "h"(static_cast<uint16_t>(info1)));
    } else if (MODE == 2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
      asm volatile(
          "cp.async.bulk.tensor.4d.shared::cta.global.im2col::w"
          ".mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], [%6], "
          "{%7, %8};"
          ::"r"(smem_u32(smem)), "l"(tmap_addr), "r"(coord_c), "r"(coord_w),
            "r"(coord_h), "r"(coord_n), "r"(smem_u32(&bar)),
            "h"(static_cast<uint16_t>(info0)),
            "h"(static_cast<uint16_t>(info1)));
#endif
    } else if (MODE == 3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
      asm volatile(
          "cp.async.bulk.tensor.4d.shared::cta.global.im2col::w::128"
          ".mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], [%6], "
          "{%7, %8};"
          ::"r"(smem_u32(smem)), "l"(tmap_addr), "r"(coord_c), "r"(coord_w),
            "r"(coord_h), "r"(coord_n), "r"(smem_u32(&bar)),
            "h"(static_cast<uint16_t>(info0)),
            "h"(static_cast<uint16_t>(info1)));
#endif
    }
  }
  mbarrier_wait_parity(&bar, 0);
  for (int i = tid; i < pixels * kChannels; i += blockDim.x) out[i] = smem[i];
  __syncthreads();
  if (tid == 0) mbarrier_inval(&bar);
}

struct DeviceBuffer {
  uint32_t *ptr = nullptr;
  explicit DeviceBuffer(size_t count) {
    EXPECT_EQ(cudaMalloc(&ptr, count * sizeof(uint32_t)), cudaSuccess);
  }
  ~DeviceBuffer() { cudaFree(ptr); }
};

// Encode a rank-4 im2col descriptor for the standard tensor and copy it to
// device memory.  Corners are {H, W} in driver-API order.
CUtensorMap *make_device_tmap(uint32_t *tensor, const int lower_hw[2],
                              const int upper_hw[2], int pixels,
                              const uint32_t element_strides[4] = nullptr,
                              bool wide = false) {
  static const uint32_t ones[4] = {1, 1, 1, 1};
  const uint64_t global_dim[4] = {kChannels, kW, kH, kN};
  const uint64_t global_strides[3] = {kChannels * 4, kW * kChannels * 4,
                                      kH * kW * kChannels * 4};
  CUtensorMap tmap;
  CUresult result;
  if (wide) {
    result = cuTensorMapEncodeIm2colWide(
        &tmap, CU_TENSOR_MAP_DATA_TYPE_UINT32, 4, tensor, global_dim,
        global_strides, lower_hw[1], upper_hw[1], kChannels, pixels,
        element_strides ? element_strides : ones,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_IM2COL_WIDE_MODE_W,
        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  } else {
    result = cuTensorMapEncodeIm2col(
        &tmap, CU_TENSOR_MAP_DATA_TYPE_UINT32, 4, tensor, global_dim,
        global_strides, lower_hw, upper_hw, kChannels, pixels,
        element_strides ? element_strides : ones,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  }
  EXPECT_EQ(result, CUDA_SUCCESS);
  CUtensorMap *device_tmap = nullptr;
  EXPECT_EQ(cudaMalloc(&device_tmap, sizeof(CUtensorMap)), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(device_tmap, &tmap, sizeof(CUtensorMap),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  return device_tmap;
}

template <int MODE>
std::vector<uint32_t> run_load(CUtensorMap *tmap, int coord_c, int coord_w,
                               int coord_h, int coord_n, int info0, int info1,
                               int pixels) {
  DeviceBuffer out(pixels * kChannels);
  im2col_kernel<MODE><<<1, 32>>>(tmap, out.ptr, nullptr, coord_c, coord_w,
                                 coord_h, coord_n, info0, info1, pixels);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint32_t> result(pixels * kChannels);
  EXPECT_EQ(cudaMemcpy(result.data(), out.ptr,
                       result.size() * sizeof(uint32_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  return result;
}

TEST(TmaIm2col, PaddedWindow) {
  const auto tensor = make_tensor();
  DeviceBuffer device_tensor(tensor.size());
  ASSERT_EQ(cudaMemcpy(device_tensor.ptr, tensor.data(),
                       tensor.size() * sizeof(uint32_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  const int lower[2] = {-1, -1};
  const int upper[2] = {-1, -1};
  CUtensorMap *tmap = make_device_tmap(device_tensor.ptr, lower, upper, 16);
  // Window H,W in [-1,2]: first row and column are padding.
  EXPECT_EQ(run_load<0>(tmap, 0, -1, -1, 0, 0, 0, 16),
            reference_im2col(tensor, -1, -1, -1, -1, 0, 0, 0, -1, -1, 0, 16));
  // Offsets shift the window onto the full tensor.
  EXPECT_EQ(run_load<0>(tmap, 0, -1, -1, 0, 1, 1, 16),
            reference_im2col(tensor, -1, -1, -1, -1, 1, 1, 0, -1, -1, 0, 16));
  cudaFree(tmap);
}

TEST(TmaIm2col, WrapAcrossRowsAndBatch) {
  const auto tensor = make_tensor();
  DeviceBuffer device_tensor(tensor.size());
  ASSERT_EQ(cudaMemcpy(device_tensor.ptr, tensor.data(),
                       tensor.size() * sizeof(uint32_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  const int zero[2] = {0, 0};
  CUtensorMap *tmap = make_device_tmap(device_tensor.ptr, zero, zero, 16);
  // Start at (H=1,W=3): wraps rows and continues into batch 1.
  EXPECT_EQ(run_load<0>(tmap, 0, 3, 1, 0, 0, 0, 16),
            reference_im2col(tensor, 0, 0, 0, 0, 0, 0, 0, 3, 1, 0, 16));
  // Batch past the end fills with zeros but keeps counting pixels.
  EXPECT_EQ(run_load<0>(tmap, 0, 0, 3, 1, 0, 0, 16),
            reference_im2col(tensor, 0, 0, 0, 0, 0, 0, 0, 0, 3, 1, 16));
  cudaFree(tmap);
}

TEST(TmaIm2col, ElementStrideAndPartialChannels) {
  const auto tensor = make_tensor();
  DeviceBuffer device_tensor(tensor.size());
  ASSERT_EQ(cudaMemcpy(device_tensor.ptr, tensor.data(),
                       tensor.size() * sizeof(uint32_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  const int zero[2] = {0, 0};
  const uint32_t strides[4] = {1, 2, 1, 1};
  CUtensorMap *tmap =
      make_device_tmap(device_tensor.ptr, zero, zero, 8, strides);
  EXPECT_EQ(run_load<0>(tmap, 0, 0, 0, 0, 0, 0, 8),
            reference_im2col(tensor, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 2, 1));
  cudaFree(tmap);

  CUtensorMap *plain = make_device_tmap(device_tensor.ptr, zero, zero, 4);
  // Channel window [2,6): two valid channels, two fill.
  EXPECT_EQ(run_load<0>(plain, 2, 0, 0, 0, 0, 0, 4),
            reference_im2col(tensor, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 4));
  // Channel window [-2,2): two fill, two valid.
  EXPECT_EQ(run_load<0>(plain, -2, 0, 0, 0, 0, 0, 4),
            reference_im2col(tensor, 0, 0, 0, 0, 0, 0, -2, 0, 0, 0, 4));
  cudaFree(plain);
}

TEST(TmaIm2col, StoreNoOffsSkipsPadding) {
  const uint32_t sentinel = 0xdeadbeefu;
  std::vector<uint32_t> tensor(kN * kH * kW * kChannels, sentinel);
  DeviceBuffer device_tensor(tensor.size());
  ASSERT_EQ(cudaMemcpy(device_tensor.ptr, tensor.data(),
                       tensor.size() * sizeof(uint32_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  const int lower[2] = {-1, -1};
  const int upper[2] = {-1, -1};
  CUtensorMap *tmap = make_device_tmap(device_tensor.ptr, lower, upper, 16);
  std::vector<uint32_t> in(16 * kChannels);
  for (size_t i = 0; i < in.size(); ++i) in[i] = 5000 + i;
  DeviceBuffer device_in(in.size());
  ASSERT_EQ(cudaMemcpy(device_in.ptr, in.data(),
                       in.size() * sizeof(uint32_t), cudaMemcpyHostToDevice),
            cudaSuccess);
  im2col_kernel<1><<<1, 32>>>(tmap, nullptr, device_in.ptr, 0, -1, -1, 0, 0, 0,
                              16);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint32_t> result(tensor.size());
  ASSERT_EQ(cudaMemcpy(result.data(), device_tensor.ptr,
                       result.size() * sizeof(uint32_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  // Pixel (h,w) of the window [-1,2]x[-1,2] lands at tensor (h,w) when in
  // bounds; padding pixels are skipped.
  std::vector<uint32_t> expected = tensor;
  int pixel = 0;
  for (int h = -1; h <= 2; ++h)
    for (int w = -1; w <= 2; ++w, ++pixel) {
      if (h < 0 || w < 0) continue;
      for (int c = 0; c < kChannels; ++c)
        expected[((0 * kH + h) * kW + w) * kChannels + c] =
            in[pixel * kChannels + c];
    }
  EXPECT_EQ(result, expected);
  cudaFree(tmap);
}

#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ >= 1000
TEST(TmaIm2col, WideLoadWithHalo) {
  const auto tensor = make_tensor();
  DeviceBuffer device_tensor(tensor.size());
  ASSERT_EQ(cudaMemcpy(device_tensor.ptr, tensor.data(),
                       tensor.size() * sizeof(uint32_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  // W window [-2,1] shifted by wOffset=2 onto [0,3]; 4 main pixels plus
  // 2 halo pixels past the right edge (OOB fill).
  const int lower[2] = {0, -2};
  const int upper[2] = {0, -2};
  CUtensorMap *tmap =
      make_device_tmap(device_tensor.ptr, lower, upper, 4, nullptr, true);
  const auto got = run_load<2>(tmap, 0, -2, 1, 0, /*wHalo=*/2,
                               /*wOffset=*/2, 6);
  std::vector<uint32_t> expected(6 * kChannels, 0);
  for (int w = 0; w < 4; ++w)
    for (int c = 0; c < kChannels; ++c)
      expected[w * kChannels + c] = value_at(0, 1, w, c);
  EXPECT_EQ(got, expected);
  cudaFree(tmap);
}

TEST(TmaIm2col, Wide128GroupsWithHalo) {
  // W=160 row; 128 main pixels in groups of 32, 2 halo rows after each
  // group duplicating the next group's head.
  constexpr int kWideW = 160;
  std::vector<uint32_t> tensor(kWideW * kChannels);
  for (int w = 0; w < kWideW; ++w)
    for (int c = 0; c < kChannels; ++c)
      tensor[w * kChannels + c] = w * 10 + c;
  DeviceBuffer device_tensor(tensor.size());
  ASSERT_EQ(cudaMemcpy(device_tensor.ptr, tensor.data(),
                       tensor.size() * sizeof(uint32_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  const uint64_t global_dim[4] = {kChannels, kWideW, 1, 1};
  const uint64_t global_strides[3] = {kChannels * 4, kWideW * kChannels * 4,
                                      kWideW * kChannels * 4};
  const uint32_t ones[4] = {1, 1, 1, 1};
  CUtensorMap tmap;
  ASSERT_EQ(cuTensorMapEncodeIm2colWide(
                &tmap, CU_TENSOR_MAP_DATA_TYPE_UINT32, 4, device_tensor.ptr,
                global_dim, global_strides, 0, 0, kChannels, 128, ones,
                CU_TENSOR_MAP_INTERLEAVE_NONE,
                CU_TENSOR_MAP_IM2COL_WIDE_MODE_W128,
                CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            CUDA_SUCCESS);
  CUtensorMap *device_tmap = nullptr;
  ASSERT_EQ(cudaMalloc(&device_tmap, sizeof(CUtensorMap)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(device_tmap, &tmap, sizeof(CUtensorMap),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  const auto got = run_load<3>(device_tmap, 0, 0, 0, 0, /*wHalo=*/2,
                               /*wOffset=*/0, 128 + 8);
  std::vector<uint32_t> expected;
  for (int group = 0; group < 4; ++group) {
    for (int i = 0; i < 32; ++i) {
      const int w = group * 32 + i;
      for (int c = 0; c < kChannels; ++c) expected.push_back(w * 10 + c);
    }
    for (int i = 0; i < 2; ++i) {
      const int w = group * 32 + 32 + i;
      for (int c = 0; c < kChannels; ++c) expected.push_back(w * 10 + c);
    }
  }
  EXPECT_EQ(got, expected);
  cudaFree(device_tmap);
}

#if defined(__CUDACC_VER_MAJOR__) &&                                            \
    (__CUDACC_VER_MAJOR__ > 13 ||                                              \
     (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
TEST(TmaIm2col, StoreNoOffsWideStopsAtOob) {
  const uint32_t sentinel = 0xdeadbeefu;
  std::vector<uint32_t> tensor(kN * kH * kW * kChannels, sentinel);
  DeviceBuffer device_tensor(tensor.size());
  ASSERT_EQ(cudaMemcpy(device_tensor.ptr, tensor.data(),
                       tensor.size() * sizeof(uint32_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  const int zero[2] = {0, 0};
  CUtensorMap *tmap =
      make_device_tmap(device_tensor.ptr, zero, zero, 8, nullptr, true);
  std::vector<uint32_t> in(8 * kChannels);
  for (size_t i = 0; i < in.size(); ++i) in[i] = 7000 + i;
  DeviceBuffer device_in(in.size());
  ASSERT_EQ(cudaMemcpy(device_in.ptr, in.data(),
                       in.size() * sizeof(uint32_t), cudaMemcpyHostToDevice),
            cudaSuccess);
  // Start at W=2: pixels W=2,3 land, W=4 is OOB and stops the store, so
  // the wrapped W=0,1 pixels must not be written.
  im2col_kernel<4><<<1, 32>>>(tmap, nullptr, device_in.ptr, 0, 2, 1, 0, 0, 0,
                              8);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint32_t> result(tensor.size());
  ASSERT_EQ(cudaMemcpy(result.data(), device_tensor.ptr,
                       result.size() * sizeof(uint32_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  std::vector<uint32_t> expected = tensor;
  for (int p = 0; p < 2; ++p)
    for (int c = 0; c < kChannels; ++c)
      expected[((0 * kH + 1) * kW + 2 + p) * kChannels + c] =
          in[p * kChannels + c];
  EXPECT_EQ(result, expected);
  cudaFree(tmap);
}
#endif
#endif

TEST(TmaIm2col, EncodeValidation) {
  uint32_t dummy[64] = {};
  const uint64_t global_dim[4] = {kChannels, kW, kH, kN};
  const uint64_t global_strides[3] = {16, 64, 256};
  const uint32_t ones[4] = {1, 1, 1, 1};
  const int zero[2] = {0, 0};
  CUtensorMap tmap;
  // Rank below 3 is not an im2col tensor.
  EXPECT_EQ(cuTensorMapEncodeIm2col(
                &tmap, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, dummy, global_dim,
                global_strides, zero, zero, kChannels, 16, ones,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                CU_TENSOR_MAP_L2_PROMOTION_NONE,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            CUDA_ERROR_INVALID_VALUE);
  // Zero channels / pixels.
  EXPECT_EQ(cuTensorMapEncodeIm2col(
                &tmap, CU_TENSOR_MAP_DATA_TYPE_UINT32, 4, dummy, global_dim,
                global_strides, zero, zero, 0, 16, ones,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                CU_TENSOR_MAP_L2_PROMOTION_NONE,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            CUDA_ERROR_INVALID_VALUE);
  EXPECT_EQ(cuTensorMapEncodeIm2col(
                &tmap, CU_TENSOR_MAP_DATA_TYPE_UINT32, 4, dummy, global_dim,
                global_strides, zero, zero, kChannels, 0, ones,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                CU_TENSOR_MAP_L2_PROMOTION_NONE,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            CUDA_ERROR_INVALID_VALUE);
  // Corner offset outside the rank-4 int8 range.
  const int big[2] = {200, 0};
  EXPECT_EQ(cuTensorMapEncodeIm2col(
                &tmap, CU_TENSOR_MAP_DATA_TYPE_UINT32, 4, dummy, global_dim,
                global_strides, big, zero, kChannels, 16, ones,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                CU_TENSOR_MAP_L2_PROMOTION_NONE,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            CUDA_ERROR_INVALID_VALUE);
  // Empty bounding box: lower corner past the upper corner.
  const int lower[2] = {0, 4};
  const int upper[2] = {0, -1};
  EXPECT_EQ(cuTensorMapEncodeIm2col(
                &tmap, CU_TENSOR_MAP_DATA_TYPE_UINT32, 4, dummy, global_dim,
                global_strides, lower, upper, kChannels, 16, ones,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                CU_TENSOR_MAP_L2_PROMOTION_NONE,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            CUDA_ERROR_INVALID_VALUE);
  // Unknown wide mode.
  EXPECT_EQ(cuTensorMapEncodeIm2colWide(
                &tmap, CU_TENSOR_MAP_DATA_TYPE_UINT32, 4, dummy, global_dim,
                global_strides, 0, 0, kChannels, 16, ones,
                CU_TENSOR_MAP_INTERLEAVE_NONE,
                static_cast<CUtensorMapIm2ColWideMode>(7),
                CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            CUDA_ERROR_INVALID_VALUE);
}

__global__ void createpolicy_dp4a_kernel(uint64_t *policies, int32_t *dots,
                                         const uint32_t *data) {
  if (threadIdx.x != 0) return;
  uint64_t policy;
  // fractional with explicit fraction
  asm volatile(
      "createpolicy.fractional.L2::evict_last.L2::evict_first.b64 %0, 0.5;"
      : "=l"(policy));
  policies[0] = policy;
  // fractional default fraction, different priority
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0;"
               : "=l"(policy));
  policies[1] = policy;
  // range over the data buffer
  const uint64_t base = reinterpret_cast<uint64_t>(data);
  asm volatile(
      "createpolicy.range.L2::evict_last.b64 %0, [%1], 64, 256;"
      : "=l"(policy)
      : "l"(base));
  policies[2] = policy;
  // same range, different primary size: must differ
  asm volatile(
      "createpolicy.range.L2::evict_last.b64 %0, [%1], 128, 256;"
      : "=l"(policy)
      : "l"(base));
  policies[3] = policy;
  // cvt passes the access property through
  const uint64_t property = 0x0123456789abcdefULL;
  asm volatile("createpolicy.cvt.L2.b64 %0, %1;" : "=l"(policy) : "l"(property));
  policies[4] = policy;
#if defined(__CUDACC_VER_MAJOR__) &&                                            \
    (__CUDACC_VER_MAJOR__ > 13 ||                                              \
     (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
  // range.fabric (PTX 9.4; older ptxas rejects the modifier)
  const uint64_t leid = 3;
  const uint64_t off = 4096;
  asm volatile(
      "createpolicy.range.fabric.L2::evict_first.b64 %0, [%1, %2], 64, 256;"
      : "=l"(policy)
      : "l"(leid), "l"(off));
  policies[5] = policy;
#else
  policies[5] = 0;
#endif

  // dp4a: a bytes {1,-2,3,-4}, b bytes {-5,6,-7,8}, c=100
  const uint32_t a = 0xfc03fe01u;
  const uint32_t b = 0x08f906fbu;
  int32_t dot;
  asm volatile("dp4a.s32.s32 %0, %1, %2, %3;"
               : "=r"(dot)
               : "r"(a), "r"(b), "r"(100));
  dots[0] = dot;  // 100 + (1*-5 + -2*6 + 3*-7 + -4*8) = 30
  asm volatile("dp4a.u32.u32 %0, %1, %2, %3;"
               : "=r"(dot)
               : "r"(a), "r"(b), "r"(0));
  dots[1] = dot;  // 1*251 + 254*6 + 3*249 + 252*8 = 4538
  asm volatile("dp4a.s32.u32 %0, %1, %2, %3;"
               : "=r"(dot)
               : "r"(a), "r"(b), "r"(0));
  dots[2] = dot;  // 1*251 + -2*6 + 3*249 - 4*8 = 954
  asm volatile("dp4a.u32.s32 %0, %1, %2, %3;"
               : "=r"(dot)
               : "r"(a), "r"(b), "r"(-1000));
  dots[3] = dot;  // -1000 + (1*-5 + 254*6 + 3*-7 + 252*8) = 2514
}

TEST(CreatepolicyDp4a, PolicyEncodingAndDotProduct) {
  DeviceBuffer data(64);
  uint64_t *device_policies = nullptr;
  int32_t *device_dots = nullptr;
  ASSERT_EQ(cudaMalloc(&device_policies, 6 * sizeof(uint64_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&device_dots, 4 * sizeof(int32_t)), cudaSuccess);
  createpolicy_dp4a_kernel<<<1, 32>>>(device_policies, device_dots, data.ptr);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint64_t policies[6];
  int32_t dots[4];
  ASSERT_EQ(cudaMemcpy(policies, device_policies, sizeof(policies),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dots, device_dots, sizeof(dots),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  // Header: [63:60] form, [59:56] primary, [55:52] secondary.
  // Priority codes: unchanged=1, first=2, normal=3, last=4.
  EXPECT_EQ(policies[0] >> 60, 1u);            // fractional
  EXPECT_EQ((policies[0] >> 56) & 0xf, 4u);    // evict_last
  EXPECT_EQ((policies[0] >> 52) & 0xf, 2u);    // evict_first
  EXPECT_EQ((policies[0] >> 20) & 0xffffffffu, 0x3f000000u);  // 0.5f bits
  EXPECT_EQ(policies[1] >> 60, 1u);
  EXPECT_EQ((policies[1] >> 56) & 0xf, 3u);    // evict_normal
  EXPECT_EQ((policies[1] >> 52) & 0xf, 1u);    // default unchanged
  EXPECT_EQ((policies[1] >> 20) & 0xffffffffu, 0x3f800000u);  // 1.0f bits
  EXPECT_EQ(policies[2] >> 60, 2u);            // range
  EXPECT_EQ((policies[2] >> 56) & 0xf, 4u);
  EXPECT_NE(policies[2], policies[3]);         // primary size matters
  EXPECT_EQ(policies[4], 0x0123456789abcdefULL);  // cvt passthrough
  if (policies[5] != 0) {
    EXPECT_EQ(policies[5] >> 60, 3u);          // range.fabric
    EXPECT_EQ((policies[5] >> 56) & 0xf, 2u);
  }
  EXPECT_EQ(dots[0], 30);
  EXPECT_EQ(dots[1], 4538);
  EXPECT_EQ(dots[2], 954);
  EXPECT_EQ(dots[3], 2514);
  cudaFree(device_policies);
  cudaFree(device_dots);
}

}  // namespace
