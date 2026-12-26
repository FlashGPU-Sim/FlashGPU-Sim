#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>

#include "common/cluster_launch.h"
#include "common/gpgpusim_config_topology.h"

namespace {

// red is the no-return form of atom: atomicAdd with an ignored result
// compiles to it (for example red.relaxed.gpu.global.add.f32).
__global__ void redGlobalF32Kernel(float *counter, int n) {
  if (threadIdx.x < n) {
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;"
                 :
                 : "l"(counter), "f"(1.5f)
                 : "memory");
  }
}

__global__ void redGlobalU32Kernel(uint32_t *counter, int n) {
  if (threadIdx.x < n) {
    asm volatile("red.global.add.u32 [%0], %1;"
                 :
                 : "l"(counter), "r"(3u)
                 : "memory");
  }
}

__global__ void redSharedKernel(uint32_t *output) {
  __shared__ uint32_t value;
  if (threadIdx.x == 0) value = 10;
  __syncthreads();
  asm volatile("red.shared.add.u32 [%0], %1;"
               :
               : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&value))),
                 "r"(2u)
               : "memory");
  __syncthreads();
  if (threadIdx.x == 0) output[0] = value;
}

template <typename T>
T runCounterKernel(void (*kernel)(T *, int), T initial, int threads) {
  T *device = nullptr;
  EXPECT_EQ(cudaMalloc(&device, sizeof(T)), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(device, &initial, sizeof(T), cudaMemcpyHostToDevice),
            cudaSuccess);
  kernel<<<1, 256>>>(device, threads);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  T result{};
  EXPECT_EQ(cudaMemcpy(&result, device, sizeof(T), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
  return result;
}

}  // namespace

TEST(PtxRedTest, GlobalAddF32) {
  EXPECT_FLOAT_EQ(runCounterKernel<float>(redGlobalF32Kernel, 0.25f, 100),
                  0.25f + 100 * 1.5f);
}

TEST(PtxRedTest, GlobalAddU32) {
  EXPECT_EQ(runCounterKernel<uint32_t>(redGlobalU32Kernel, 7u, 100),
            7u + 100 * 3u);
}

TEST(PtxRedTest, SharedAddU32) {
  uint32_t *device = nullptr;
  ASSERT_EQ(cudaMalloc(&device, sizeof(uint32_t)), cudaSuccess);
  redSharedKernel<<<1, 64>>>(device);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint32_t result = 0;
  ASSERT_EQ(cudaMemcpy(&result, device, sizeof(result), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(result, 10u + 64 * 2u);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
}

namespace {

// .shared::cta is an address space, .cta alone is only a scope. Both
// forms below must hit shared memory; the generic global form with a
// .cta scope must still hit global memory.
__global__ void redSharedCtaKernel(uint32_t *output) {
  __shared__ uint32_t value;
  if (threadIdx.x == 0) value = 100;
  __syncthreads();
  if (threadIdx.x < 40) {  // partial warp coverage
    asm volatile("red.relaxed.cta.shared::cta.add.u32 [%0], %1;"
                 :
                 : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&value))),
                   "r"(threadIdx.x + 1)
                 : "memory");
  }
  __syncthreads();
  if (threadIdx.x == 0) output[0] = value;
}

__global__ void atomSharedCtaKernel(uint32_t *output) {
  __shared__ uint32_t value;
  if (threadIdx.x == 0) value = 7;
  __syncthreads();
  uint32_t old = 0;
  asm volatile("atom.relaxed.cta.shared::cta.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&value))),
                 "r"(3u)
               : "memory");
  __syncthreads();
  if (threadIdx.x == 0) output[0] = value;
}

__global__ void redSharedClusterLocalKernel(uint32_t *output) {
  __shared__ uint32_t value;
  if (threadIdx.x == 0) value = 5;
  __syncthreads();
  asm volatile("red.relaxed.cluster.shared::cluster.add.u32 [%0], %1;"
               :
               : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&value))),
                 "r"(2u)
               : "memory");
  __syncthreads();
  if (threadIdx.x == 0) output[0] = value;
}

// Generic-space red: shared pointer, and global pointer with .cta scope.
__global__ void redGenericSharedKernel(uint32_t *output) {
  __shared__ uint32_t value;
  if (threadIdx.x == 0) value = 1;
  __syncthreads();
  asm volatile("red.relaxed.cta.add.u32 [%0], %1;"
               :
               : "l"(&value), "r"(4u)
               : "memory");
  __syncthreads();
  if (threadIdx.x == 0) output[0] = value;
}

__global__ void redGenericGlobalCtaScopeKernel(uint32_t *counter, int n) {
  if (threadIdx.x < n) {
    asm volatile("red.relaxed.cta.add.u32 [%0], %1;"
                 :
                 : "l"(counter), "r"(6u)
                 : "memory");
  }
}

// A bare scope followed by an explicit .global space
// (red.relaxed.cta.global / red.release.cluster.global) is not a TMA
// shared::cta.global option pair: .global must resolve as the address
// space, not be swallowed as GLOBAL_OPTION.
__global__ void redScopedGlobalKernel(uint32_t *values, int n) {
  if (threadIdx.x < n) {
    asm volatile("red.relaxed.cta.global.add.u32 [%0], %1;"
                 :
                 : "l"(values), "r"(3u)
                 : "memory");
    asm volatile("red.release.cluster.global.add.u32 [%0], %1;"
                 :
                 : "l"(values + 1), "r"(5u)
                 : "memory");
  }
}

__global__ void redGlobalF64Kernel(double *counter, int n) {
  if (threadIdx.x < n) {
    asm volatile("red.global.add.f64 [%0], %1;"
                 :
                 : "l"(counter), "d"(0.25)
                 : "memory");
  }
}

__global__ void redGlobalU64Kernel(uint64_t *counter, int n) {
  if (threadIdx.x < n) {
    asm volatile("red.global.add.u64 [%0], %1;"
                 :
                 : "l"(counter), "l"(10000000000ull + threadIdx.x)
                 : "memory");
  }
}

__global__ void redGlobalS32Kernel(int32_t *counter, int n) {
  if (threadIdx.x < n) {
    asm volatile("red.global.add.s32 [%0], %1;"
                 :
                 : "l"(counter), "r"(-3)
                 : "memory");
  }
}

__global__ void redGlobalOffsetKernel(uint32_t *values, int n) {
  if (threadIdx.x < n) {
    asm volatile("red.global.add.u32 [%0+4], %1;"
                 :
                 : "l"(values), "r"(5u)
                 : "memory");
  }
}

// Address register produced by a load immediately before the red: the
// scoreboard must track the address operand as an input.
__global__ void redDependentAddressKernel(uint32_t **table, int n) {
  if (threadIdx.x < n) {
    asm volatile(
        "{ .reg .u64 %rd<1>; ld.global.u64 %rd0, [%0]; "
        "red.global.add.u32 [%rd0], %1; }"
        :
        : "l"(table), "r"(9u)
        : "memory");
  }
}

template <typename T>
T runDeviceKernel(void (*kernel)(T *, int), T initial, int threads) {
  T *device = nullptr;
  EXPECT_EQ(cudaMalloc(&device, sizeof(T)), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(device, &initial, sizeof(T), cudaMemcpyHostToDevice),
            cudaSuccess);
  kernel<<<1, 256>>>(device, threads);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  T result{};
  EXPECT_EQ(cudaMemcpy(&result, device, sizeof(T), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
  return result;
}

uint32_t runSharedKernel(void (*kernel)(uint32_t *), int threads) {
  uint32_t *device = nullptr;
  EXPECT_EQ(cudaMalloc(&device, sizeof(uint32_t)), cudaSuccess);
  kernel<<<1, threads>>>(device);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint32_t result = 0;
  EXPECT_EQ(cudaMemcpy(&result, device, sizeof(result), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
  return result;
}

}  // namespace

TEST(PtxRedTest, SharedCtaAddPartialWarpThreadVarying) {
  uint32_t expected = 100;
  for (uint32_t i = 0; i < 40; ++i) expected += i + 1;
  EXPECT_EQ(runSharedKernel(redSharedCtaKernel, 64), expected);
}

TEST(PtxRedTest, AtomSharedCtaAdd) {
  EXPECT_EQ(runSharedKernel(atomSharedCtaKernel, 32), 7u + 32 * 3u);
}

TEST(PtxRedTest, SharedClusterLocalAdd) {
  EXPECT_EQ(runSharedKernel(redSharedClusterLocalKernel, 32), 5u + 32 * 2u);
}

TEST(PtxRedTest, GenericSharedAdd) {
  EXPECT_EQ(runSharedKernel(redGenericSharedKernel, 32), 1u + 32 * 4u);
}

TEST(PtxRedTest, GenericGlobalCtaScopeAdd) {
  EXPECT_EQ(runDeviceKernel<uint32_t>(redGenericGlobalCtaScopeKernel, 2u, 50),
            2u + 50 * 6u);
}

TEST(PtxRedTest, ScopedGlobalAdd) {
  uint32_t *device = nullptr;
  ASSERT_EQ(cudaMalloc(&device, 2 * sizeof(uint32_t)), cudaSuccess);
  uint32_t initial[2] = {10u, 20u};
  ASSERT_EQ(
      cudaMemcpy(device, initial, sizeof(initial), cudaMemcpyHostToDevice),
      cudaSuccess);
  redScopedGlobalKernel<<<1, 256>>>(device, 40);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint32_t result[2] = {};
  ASSERT_EQ(cudaMemcpy(result, device, sizeof(result), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(result[0], 10u + 40 * 3u);
  EXPECT_EQ(result[1], 20u + 40 * 5u);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
}

TEST(PtxRedTest, GlobalAddF64) {
  EXPECT_DOUBLE_EQ(runDeviceKernel<double>(redGlobalF64Kernel, 0.5, 64),
                   0.5 + 64 * 0.25);
}

TEST(PtxRedTest, GlobalAddU64ThreadVarying) {
  uint64_t expected = 3;
  for (uint64_t i = 0; i < 40; ++i) expected += 10000000000ull + i;
  EXPECT_EQ(runDeviceKernel<uint64_t>(redGlobalU64Kernel, 3ull, 40), expected);
}

TEST(PtxRedTest, GlobalAddS32Negative) {
  EXPECT_EQ(runDeviceKernel<int32_t>(redGlobalS32Kernel, 1000, 100),
            1000 - 300);
}

TEST(PtxRedTest, GlobalAddNonZeroOffset) {
  uint32_t *device = nullptr;
  ASSERT_EQ(cudaMalloc(&device, 2 * sizeof(uint32_t)), cudaSuccess);
  uint32_t initial[2] = {11u, 22u};
  ASSERT_EQ(
      cudaMemcpy(device, initial, sizeof(initial), cudaMemcpyHostToDevice),
      cudaSuccess);
  redGlobalOffsetKernel<<<1, 256>>>(device, 30);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint32_t result[2] = {};
  ASSERT_EQ(cudaMemcpy(result, device, sizeof(result), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(result[0], 11u);
  EXPECT_EQ(result[1], 22u + 30 * 5u);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
}

TEST(PtxRedTest, DependentAddressFromLoad) {
  uint32_t *counter = nullptr;
  uint32_t **table = nullptr;
  ASSERT_EQ(cudaMalloc(&counter, sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&table, sizeof(uint32_t *)), cudaSuccess);
  uint32_t initial = 1;
  ASSERT_EQ(
      cudaMemcpy(counter, &initial, sizeof(initial), cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(table, &counter, sizeof(counter), cudaMemcpyHostToDevice),
      cudaSuccess);
  redDependentAddressKernel<<<1, 256>>>(table, 20);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint32_t result = 0;
  ASSERT_EQ(
      cudaMemcpy(&result, counter, sizeof(result), cudaMemcpyDeviceToHost),
      cudaSuccess);
  EXPECT_EQ(result, 1u + 20 * 9u);
  EXPECT_EQ(cudaFree(table), cudaSuccess);
  EXPECT_EQ(cudaFree(counter), cudaSuccess);
}

namespace {

__global__ void redNonAddKernel(uint32_t *values) {
  // values: [min.s32, max.u32, and.b32, or.b32, xor.b32, inc, dec]
  asm volatile("red.global.min.s32 [%0], %1;"
               :
               : "l"(values + 0), "r"(static_cast<int32_t>(threadIdx.x) - 20)
               : "memory");
  asm volatile("red.global.max.u32 [%0], %1;"
               :
               : "l"(values + 1), "r"(threadIdx.x * 3u)
               : "memory");
  asm volatile("red.global.and.b32 [%0], %1;"
               :
               : "l"(values + 2), "r"(0xFFu | (threadIdx.x << 8))
               : "memory");
  asm volatile("red.global.or.b32 [%0], %1;"
               :
               : "l"(values + 3), "r"(1u << (threadIdx.x % 16))
               : "memory");
  asm volatile("red.global.xor.b32 [%0], %1;"
               :
               : "l"(values + 4), "r"(0x5Au)
               : "memory");
  asm volatile("red.global.inc.u32 [%0], %1;"
               :
               : "l"(values + 5), "r"(10u)
               : "memory");
  asm volatile("red.global.dec.u32 [%0], %1;"
               :
               : "l"(values + 6), "r"(10u)
               : "memory");
}

__global__ void redB64LogicKernel(uint64_t *values) {
  asm volatile("red.global.and.b64 [%0], %1;"
               :
               : "l"(values + 0),
                 "l"(0xFFFFFFFFull | (static_cast<uint64_t>(threadIdx.x) << 32))
               : "memory");
  asm volatile("red.global.or.b64 [%0], %1;"
               :
               : "l"(values + 1), "l"(1ull << (threadIdx.x % 40))
               : "memory");
  asm volatile("red.global.xor.b64 [%0], %1;"
               :
               : "l"(values + 2), "l"(0x123456789ull)
               : "memory");
}

__global__ void redHalfAddKernel(uint32_t *values) {
  // values[0]: f16 in low half, values[1]: bf16 low, values[2]: f16x2,
  // values[3]: bf16x2. Each lane adds 0.5 (f16 0x3800, bf16 0x3f00).
  asm volatile("red.add.noftz.f16 [%0], %1;"
               :
               : "l"(reinterpret_cast<uint16_t *>(values + 0)),
                 "h"(static_cast<uint16_t>(0x3800))
               : "memory");
  asm volatile("red.add.noftz.bf16 [%0], %1;"
               :
               : "l"(reinterpret_cast<uint16_t *>(values + 1)),
                 "h"(static_cast<uint16_t>(0x3f00))
               : "memory");
  asm volatile("red.add.noftz.f16x2 [%0], %1;"
               :
               : "l"(values + 2), "r"(0x38003800u)
               : "memory");
  asm volatile("red.add.noftz.bf16x2 [%0], %1;"
               :
               : "l"(values + 3), "r"(0x3f003f00u)
               : "memory");
}

}  // namespace

TEST(PtxRedTest, GlobalNonAddOps) {
  uint32_t *device = nullptr;
  ASSERT_EQ(cudaMalloc(&device, 7 * sizeof(uint32_t)), cudaSuccess);
  uint32_t initial[7] = {100u, 0u, 0xFFFFFFFFu, 0u, 0u, 0u, 0u};
  ASSERT_EQ(
      cudaMemcpy(device, initial, sizeof(initial), cudaMemcpyHostToDevice),
      cudaSuccess);
  redNonAddKernel<<<1, 32>>>(device);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint32_t result[7] = {};
  ASSERT_EQ(cudaMemcpy(result, device, sizeof(result), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(static_cast<int32_t>(result[0]), -20);
  EXPECT_EQ(result[1], 31u * 3u);
  EXPECT_EQ(result[2], 0xFFu);
  EXPECT_EQ(result[3], 0xFFFFu);
  EXPECT_EQ(result[4], 0u);  // 32 xor of the same value cancels
  uint32_t inc = 0, dec = 0;
  for (int i = 0; i < 32; ++i) {
    inc = (inc >= 10u) ? 0u : inc + 1u;
    dec = (dec == 0u || dec > 10u) ? 10u : dec - 1u;
  }
  EXPECT_EQ(result[5], inc);
  EXPECT_EQ(result[6], dec);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
}

TEST(PtxRedTest, GlobalB64LogicOps) {
  uint64_t *device = nullptr;
  ASSERT_EQ(cudaMalloc(&device, 3 * sizeof(uint64_t)), cudaSuccess);
  uint64_t initial[3] = {~0ull, 0ull, 0ull};
  ASSERT_EQ(
      cudaMemcpy(device, initial, sizeof(initial), cudaMemcpyHostToDevice),
      cudaSuccess);
  redB64LogicKernel<<<1, 32>>>(device);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint64_t result[3] = {};
  ASSERT_EQ(cudaMemcpy(result, device, sizeof(result), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(result[0], 0xFFFFFFFFull);
  uint64_t expected_or = 0;
  for (int i = 0; i < 32; ++i) expected_or |= 1ull << (i % 40);
  EXPECT_EQ(result[1], expected_or);
  EXPECT_EQ(result[2], 0ull);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
}

TEST(PtxRedTest, GlobalHalfAddNoftz) {
  uint32_t *device = nullptr;
  ASSERT_EQ(cudaMalloc(&device, 4 * sizeof(uint32_t)), cudaSuccess);
  // f16 1.0 = 0x3c00, bf16 1.0 = 0x3f80; packed pairs of 1.0.
  uint32_t initial[4] = {0x00003c00u, 0x00003f80u, 0x3c003c00u, 0x3f803f80u};
  ASSERT_EQ(
      cudaMemcpy(device, initial, sizeof(initial), cudaMemcpyHostToDevice),
      cudaSuccess);
  redHalfAddKernel<<<1, 32>>>(device);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint32_t result[4] = {};
  ASSERT_EQ(cudaMemcpy(result, device, sizeof(result), cudaMemcpyDeviceToHost),
            cudaSuccess);
  // 1.0 + 32 * 0.5 = 17.0; f16 17.0 = 0x4c40, bf16 17.0 = 0x4188.
  EXPECT_EQ(result[0] & 0xFFFFu, 0x4c40u);
  EXPECT_EQ(result[1] & 0xFFFFu, 0x4188u);
  EXPECT_EQ(result[2], 0x4c404c40u);
  EXPECT_EQ(result[3], 0x41884188u);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
}


namespace {
// Cluster red / red.async: rank 0 reduces into rank 1 shared memory
// (plain add/min/and plus red.async add completing rank 1's mbarrier
// with exactly the 4-byte transaction count); rank 1 waits on the
// mbarrier phase and reads the reduced values. The issuer's local
// shared slots must keep their sentinel.
__global__ void redClusterRemoteKernel(uint32_t *out, volatile int *ready) {
  __shared__ uint32_t value[4];
  __shared__ unsigned long long bar;
  const int rank = blockIdx.x;
  if (threadIdx.x != 0) return;
  if (rank == 1) {
    value[0] = 10; value[1] = 100; value[2] = 0xffu; value[3] = 7;
    uint32_t bar_addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar_addr)
                 : "memory");
    asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], 4;" ::"r"(bar_addr)
                 : "memory");
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar_addr)
                 : "memory");
    ready[0] = 1;
    __threadfence_system();
    asm volatile(
        "{\n.reg .pred P1;\nLAB_RED_ASYNC_WAIT:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], 0;\n"
        "@!P1 bra.uni LAB_RED_ASYNC_WAIT;\n}\n" ::"r"(bar_addr)
        : "memory");
    out[1] = value[0];
    out[2] = value[1];
    out[3] = value[2];
    out[4] = value[3];
    ready[1] = 1;
    __threadfence_system();
  } else {
    value[0] = 0x11111111u;
    while (ready[0] == 0) {
    }
    auto remote_addr = [&](uint32_t *local) {
      uint32_t local_addr =
          static_cast<uint32_t>(__cvta_generic_to_shared(local));
      uint32_t remote = 0;
      asm volatile("mapa.shared::cluster.u32 %0, %1, 1;"
                   : "=r"(remote) : "r"(local_addr));
      return remote;
    };
    asm volatile(
        "red.relaxed.cluster.shared::cluster.add.u32 [%0], %1;"
        ::"r"(remote_addr(&value[0])), "r"(5u) : "memory");
    asm volatile(
        "red.relaxed.cluster.shared::cluster.min.u32 [%0], %1;"
        ::"r"(remote_addr(&value[1])), "r"(12u) : "memory");
    asm volatile(
        "red.relaxed.cluster.shared::cluster.and.b32 [%0], %1;"
        ::"r"(remote_addr(&value[2])), "r"(0xf0u) : "memory");
    uint32_t remote_bar = 0;
    {
      uint32_t local_bar =
          static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
      asm volatile("mapa.shared::cluster.u32 %0, %1, 1;"
                   : "=r"(remote_bar) : "r"(local_bar));
    }
    asm volatile(
        "red.async.relaxed.cluster.shared::cluster."
        "mbarrier::complete_tx::bytes.add.u32 [%0], %1, [%2];"
        ::"r"(remote_addr(&value[3])), "r"(35u), "r"(remote_bar)
        : "memory");
    out[0] = value[0];
    while (ready[1] == 0) {
    }
  }
}

// Local red.async: same completion semantics with local target/mbarrier.
__global__ void redAsyncLocalKernel(uint32_t *out) {
  __shared__ uint32_t value;
  __shared__ unsigned long long bar;
  if (threadIdx.x != 0) return;
  value = 3;
  uint32_t value_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(&value));
  uint32_t bar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar_addr)
               : "memory");
  asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], 4;" ::"r"(bar_addr)
               : "memory");
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar_addr)
               : "memory");
  asm volatile(
      "red.async.relaxed.cluster.shared::cluster."
      "mbarrier::complete_tx::bytes.add.u32 [%0], %1, [%2];"
      ::"r"(value_addr), "r"(7u), "r"(bar_addr) : "memory");
  asm volatile(
      "{\n.reg .pred P1;\nLAB_RED_ASYNC_LOCAL_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], 0;\n"
      "@!P1 bra.uni LAB_RED_ASYNC_LOCAL_WAIT;\n}\n" ::"r"(bar_addr)
      : "memory");
  out[0] = value;
}
}  // namespace

TEST(PtxRedTest, ClusterRemoteRedAndRedAsync) {
  SKIP_IF_N_CORES_PER_CLUSTER_LT(2);
  uint32_t *d_out = nullptr;
  int *d_ready = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, 5 * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_ready, 2 * sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_out, 0, 5 * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_ready, 0, 2 * sizeof(int)), cudaSuccess);
  dim3 grid(2), block(32), cluster(2, 1, 1);
  void *args[] = {&d_out, &d_ready};
  ASSERT_EQ(flash_test::launch_kernel_with_cluster(
                (const void *)redClusterRemoteKernel, grid, block, cluster,
                args),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint32_t h[5] = {};
  ASSERT_EQ(cudaMemcpy(h, d_out, sizeof(h), cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_out);
  cudaFree(d_ready);
  EXPECT_EQ(h[0], 0x11111111u) << "issuer local smem mutated";
  EXPECT_EQ(h[1], 15u);
  EXPECT_EQ(h[2], 12u);
  EXPECT_EQ(h[3], 0xf0u);
  EXPECT_EQ(h[4], 42u);
}

TEST(PtxRedTest, RedAsyncLocal) {
  EXPECT_EQ(runSharedKernel(redAsyncLocalKernel, 32), 10u);
}
