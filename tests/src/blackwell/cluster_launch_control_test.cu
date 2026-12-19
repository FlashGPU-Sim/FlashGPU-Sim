// Cluster Launch Control (clusterlaunchcontrol.try_cancel / query_cancel).
//
// Persistent-kernel work stealing: resident CTAs cancel not-yet-started
// CTAs and take over their tiles. Every tile must be processed exactly
// once, and at least one cancellation must succeed (the grid is far
// larger than the resident set, enforced with a large dynamic shared
// memory allocation so only one CTA is resident per SM).
//
// Also covers the generic-address and multicast try_cancel forms and
// the query_cancel decoders on the failure path (single-CTA grid: the
// only CTA is already running, so nothing can be canceled).

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "ptx/mbarrier.cuh"

namespace {

using flashgpu::test::ptx::mbarrier_arrive_expect_tx;
using flashgpu::test::ptx::mbarrier_init;
using flashgpu::test::ptx::mbarrier_wait_parity;
using flashgpu::test::ptx::smem_u32_addr;

__device__ __forceinline__ void clc_try_cancel_shared(void* response,
                                                      void* mbarrier) {
  asm volatile(
      "clusterlaunchcontrol.try_cancel.async.shared::cta."
      "mbarrier::complete_tx::bytes.b128 [%0], [%1];\n"
      :
      : "r"(smem_u32_addr(response)), "r"(smem_u32_addr(mbarrier)));
}

__device__ __forceinline__ void clc_try_cancel_generic(void* response,
                                                       void* mbarrier) {
  asm volatile(
      "clusterlaunchcontrol.try_cancel.async."
      "mbarrier::complete_tx::bytes.b128 [%0], [%1];\n"
      :
      : "l"(reinterpret_cast<uint64_t>(response)),
        "l"(reinterpret_cast<uint64_t>(mbarrier)));
}

__device__ __forceinline__ void clc_try_cancel_multicast(void* response,
                                                         void* mbarrier) {
  asm volatile(
      "clusterlaunchcontrol.try_cancel.async.shared::cta."
      "mbarrier::complete_tx::bytes.multicast::cluster::all.b128 "
      "[%0], [%1];\n"
      :
      : "r"(smem_u32_addr(response)), "r"(smem_u32_addr(mbarrier)));
}

__device__ __forceinline__ uint32_t clc_is_canceled(void* response) {
  uint32_t canceled = 0;
  asm volatile(
      "{\n"
      ".reg.b128 h;\n"
      ".reg.pred p;\n"
      "ld.shared.b128 h, [%1];\n"
      "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, h;\n"
      "selp.u32 %0, 1, 0, p;\n"
      "}\n"
      : "=r"(canceled)
      : "r"(smem_u32_addr(response)));
  return canceled;
}

__device__ __forceinline__ void clc_first_ctaid(void* response, uint32_t* x,
                                                uint32_t* y, uint32_t* z,
                                                uint32_t* x_v4) {
  uint32_t ignored = 0;
  asm volatile(
      "{\n"
      ".reg.b128 h;\n"
      "ld.shared.b128 h, [%5];\n"
      "clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, h;\n"
      "clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %1, h;\n"
      "clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %2, h;\n"
      "clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 "
      "{%3, %1, %2, %4}, h;\n"
      "}\n"
      : "=r"(*x), "=r"(*y), "=r"(*z), "=r"(*x_v4), "=r"(ignored)
      : "r"(smem_u32_addr(response)));
  (void)ignored;
}

// Persistent work-stealing kernel. Dynamic shared memory is sized by the
// host launch so a single CTA occupies each SM; the remaining grid can
// only be covered by cancellation or by later issue.
__global__ void clc_persistent_kernel(int* tile_counts, int* steal_count,
                                      int* error_count) {
  extern __shared__ uint8_t dynamic_shared[];
  (void)dynamic_shared;
  __shared__ alignas(16) uint64_t response[2];
  __shared__ alignas(8) uint64_t mbarrier;
  __shared__ int tile;
  __shared__ int done;

  if (threadIdx.x == 0) {
    tile = static_cast<int>(blockIdx.x);
    done = 0;
    mbarrier_init(&mbarrier, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n");
  }
  __syncthreads();

  uint32_t parity = 0;
  while (true) {
    if (threadIdx.x == 0) {
      atomicAdd(&tile_counts[tile], 1);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
      // Issue before arrive.expect_tx, as libcu++ work-stealing helpers
      // do: the completion must be retained by the mbarrier.
      clc_try_cancel_shared(response, &mbarrier);
      mbarrier_arrive_expect_tx(&mbarrier, 16);
      mbarrier_wait_parity(&mbarrier, parity);
      parity ^= 1;
      if (clc_is_canceled(response)) {
        uint32_t x = 0, y = 0, z = 0, x_v4 = 0;
        clc_first_ctaid(response, &x, &y, &z, &x_v4);
        if (y != 0 || z != 0 || x_v4 != x) {
          atomicAdd(error_count, 1);
        }
        tile = static_cast<int>(x);
        atomicAdd(steal_count, 1);
      } else {
        done = 1;
      }
    }
    __syncthreads();
    if (done) break;
  }
}

// Single CTA: nothing is left to cancel, so every form must report
// is_canceled == false and still complete the mbarrier phase.
// Mode 0: generic addresses. Mode 1: multicast form.
__global__ void clc_no_cancel_kernel(int mode, int* out) {
  __shared__ alignas(16) uint64_t response[2];
  __shared__ alignas(8) uint64_t mbarrier;
  if (threadIdx.x != 0) return;

  mbarrier_init(&mbarrier, 1);
  asm volatile("fence.mbarrier_init.release.cluster;\n");
  mbarrier_arrive_expect_tx(&mbarrier, 16);
  if (mode == 0) {
    clc_try_cancel_generic(response, &mbarrier);
  } else {
    clc_try_cancel_multicast(response, &mbarrier);
  }
  mbarrier_wait_parity(&mbarrier, 0);

  // Round-trip the opaque handle through mov.b128 unpack/pack before
  // querying, as compiler-generated code may do.
  uint32_t canceled = 0;
  asm volatile(
      "{\n"
      ".reg.b128 h;\n"
      ".reg.b64 lo;\n"
      ".reg.b64 hi;\n"
      ".reg.pred p;\n"
      "ld.shared.b128 h, [%1];\n"
      "mov.b128 {lo, hi}, h;\n"
      "mov.b128 h, {lo, hi};\n"
      "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, h;\n"
      "selp.u32 %0, 1, 0, p;\n"
      "}\n"
      : "=r"(canceled)
      : "r"(smem_u32_addr(response)));
  out[0] = static_cast<int>(canceled);
  out[1] = 1;
}

}  // namespace

TEST(ClusterLaunchControl, PersistentWorkStealingCoversGridExactlyOnce) {
  constexpr int kTiles = 512;
  constexpr int kBlock = 32;
  constexpr int kDynamicSharedBytes = 200 * 1024;

  int* d_counts = nullptr;
  int* d_steals = nullptr;
  int* d_errors = nullptr;
  ASSERT_EQ(cudaMalloc(&d_counts, kTiles * sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_steals, sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_errors, sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_counts, 0, kTiles * sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_steals, 0, sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_errors, 0, sizeof(int)), cudaSuccess);

  ASSERT_EQ(cudaFuncSetAttribute(clc_persistent_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 kDynamicSharedBytes),
            cudaSuccess);
  clc_persistent_kernel<<<kTiles, kBlock, kDynamicSharedBytes>>>(
      d_counts, d_steals, d_errors);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<int> counts(kTiles, 0);
  int steals = 0;
  int errors = 0;
  ASSERT_EQ(cudaMemcpy(counts.data(), d_counts, kTiles * sizeof(int),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(&steals, d_steals, sizeof(int), cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(&errors, d_errors, sizeof(int), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(errors, 0);
  EXPECT_GT(steals, 0) << "no CTA was canceled; work stealing not exercised";
  for (int i = 0; i < kTiles; i++) {
    EXPECT_EQ(counts[i], 1) << "tile " << i << " processed " << counts[i]
                            << " times";
  }

  cudaFree(d_counts);
  cudaFree(d_steals);
  cudaFree(d_errors);
}

TEST(ClusterLaunchControl, GenericFormReportsNotCanceledOnSingleCta) {
  int* d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, 2 * sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_out, 0, 2 * sizeof(int)), cudaSuccess);
  clc_no_cancel_kernel<<<1, 32>>>(0, d_out);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  int out[2] = {-1, -1};
  ASSERT_EQ(cudaMemcpy(out, d_out, 2 * sizeof(int), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(out[0], 0);
  EXPECT_EQ(out[1], 1);
  cudaFree(d_out);
}

TEST(ClusterLaunchControl, MulticastFormReportsNotCanceledOnSingleCta) {
  int* d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, 2 * sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_out, 0, 2 * sizeof(int)), cudaSuccess);
  clc_no_cancel_kernel<<<1, 32>>>(1, d_out);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  int out[2] = {-1, -1};
  ASSERT_EQ(cudaMemcpy(out, d_out, 2 * sizeof(int), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(out[0], 0);
  EXPECT_EQ(out[1], 1);
  cudaFree(d_out);
}
