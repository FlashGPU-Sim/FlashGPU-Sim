// Integration coverage for tcgen05.mma.sp and cta_group::2.
//
// CtaPairDense: a 2-CTA cluster executes one M=256 N=32 K=16
// kind::f16 cta_group::2 MMA. Each CTA stages half the A rows and
// half the B columns in its own shared memory; rank 0 issues the MMA
// and commit; each CTA drains its 128 D rows from its own TMEM.
//
// SparseSingleCta: M=128 N=32 K=32 kind::f16 .sp cta_group::1 with
// 2:4 sparsity metadata planted in TMEM through tcgen05.st.
//
// Expected values are computed on the host from the same patterns.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "common/cluster_launch.h"
#include "common/gpgpusim_config_topology.h"

namespace {

__device__ __forceinline__ uint64_t make_desc(const void *smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  return (static_cast<uint64_t>((addr >> 4) & 0x3fff)) |
         (static_cast<uint64_t>(1) << 46);
}

__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive;\n");
  asm volatile("barrier.cluster.wait;\n");
}

__device__ __forceinline__ void mbarrier_wait(uint64_t *bar, int parity) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_TCGEN05_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra.uni LAB_TCGEN05_WAIT;\n"
      "}\n" ::"r"(addr),
      "r"(parity));
}

// Drain 128 D rows x 32 cols: warp w reads lanes 32w..32w+31.
__device__ __forceinline__ void drain_d(uint32_t taddr, float *out,
                                        int row_offset) {
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  for (int chunk = 0; chunk < 8; ++chunk) {
    uint32_t r[4];
    uint32_t addr = taddr + ((warp * 32) << 16) + chunk * 4;
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x4.b32 "
        "{%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr));
    asm volatile("tcgen05.wait::ld.sync.aligned;\n");
    for (int i = 0; i < 4; ++i)
      out[(row_offset + warp * 32 + lane) * 32 + chunk * 4 + i] =
          __int_as_float(static_cast<int>(r[i]));
  }
}

__global__ void cta_pair_dense_kernel(float *out) {
#if __CUDA_ARCH__ >= 1000
  __shared__ __align__(1024) __half a_half[128 * 16];
  __shared__ __align__(1024) __half b_half[16 * 16];
  __shared__ uint64_t mbar;
  __shared__ uint32_t taddr_smem;
  const int rank = blockIdx.x;
  const int tid = threadIdx.x;

  for (int i = tid; i < 128 * 16; i += blockDim.x) {
    int m = rank * 128 + i / 16, k = i % 16;
    a_half[i] = __float2half(static_cast<float>((m + k) % 5 - 2) * 0.5f);
  }
  for (int i = tid; i < 16 * 16; i += blockDim.x) {
    int k = i / 16, n = rank * 16 + i % 16;
    b_half[i] = __float2half(static_cast<float>((k * 3 + n) % 7 - 3) * 0.25f);
  }
  if (tid == 0) {
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(mbar_addr),
                 "r"(1));
  }
  if (tid < 32) {
    uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&taddr_smem));
    asm volatile(
        "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n" ::
            "r"(dst),
        "r"(32));
  }
  cluster_sync();
  __syncthreads();
  const uint32_t taddr = taddr_smem;

  if (rank == 0 && tid == 0) {
    uint64_t adesc = make_desc(a_half);
    uint64_t bdesc = make_desc(b_half);
    // idesc: dtype f32, N=32, M=256.
    uint32_t idesc = (1u << 4) | (4u << 17) | (16u << 24);
    asm volatile(
        "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, 0;\n" ::"r"(
            taddr),
        "l"(adesc), "l"(bdesc), "r"(idesc));
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar));
    asm volatile(
        "tcgen05.commit.cta_group::2.mbarrier::arrive::one.b64 [%0];\n" ::"r"(
            mbar_addr));
    mbarrier_wait(&mbar, 0);
  }
  cluster_sync();
  drain_d(taddr, out, rank * 128);
  cluster_sync();
  if (tid < 32) {
    asm volatile(
        "tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::"r"(taddr),
        "r"(32));
    asm volatile(
        "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n");
  }
#endif
}

__global__ void sparse_single_cta_kernel(const uint32_t *meta_words,
                                         float *out) {
#if __CUDA_ARCH__ >= 1000
  __shared__ __align__(1024) __half a_packed[128 * 16];
  __shared__ __align__(1024) __half b[32 * 32];
  __shared__ __align__(1024) uint32_t meta_smem[128 * 4];
  __shared__ uint64_t mbar;
  __shared__ uint32_t taddr_smem;
  const int tid = threadIdx.x;

  for (int i = tid; i < 128 * 4; i += blockDim.x)
    meta_smem[i] = (i % 4 == 0) ? meta_words[i / 4] : 0;
  for (int i = tid; i < 128 * 16; i += blockDim.x) {
    int m = i / 16, j = i % 16;
    a_packed[i] = __float2half(static_cast<float>((m + j) % 5 - 2) * 0.5f);
  }
  for (int i = tid; i < 32 * 32; i += blockDim.x) {
    int k = i / 32, n = i % 32;
    b[i] = __float2half(static_cast<float>((k * 3 + n) % 7 - 3) * 0.25f);
  }
  if (tid == 0) {
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(mbar_addr),
                 "r"(1));
  }
  if (tid < 32) {
    uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&taddr_smem));
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n" ::
            "r"(dst),
        "r"(64));
  }
  __syncthreads();
  const uint32_t taddr = taddr_smem;
  const uint32_t meta_taddr = taddr + 32;  // selector 0 column

  // Plant sparsity metadata with tcgen05.cp (128 lanes x 128b; the
  // selector-0 metadata column is the first of the four words).
  if (tid == 0) {
    uint64_t mdesc = make_desc(meta_smem);
    asm volatile(
        "tcgen05.cp.cta_group::1.128x128b [%0], %1;\n" ::"r"(meta_taddr),
        "l"(mdesc));
    asm volatile("tcgen05.fence::before_thread_sync;\n");
  }
  __syncthreads();

  if (tid == 0) {
    uint64_t adesc = make_desc(a_packed);
    uint64_t bdesc = make_desc(b);
    // idesc: sparse, selector 0, dtype f32, N=32, M=128.
    uint32_t idesc = (1u << 2) | (1u << 4) | (4u << 17) | (8u << 24);
    asm volatile(
        "tcgen05.mma.sp.cta_group::1.kind::f16 [%0], %1, %2, [%3], %4, 0;\n" ::
            "r"(taddr),
        "l"(adesc), "l"(bdesc), "r"(meta_taddr), "r"(idesc));
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar));
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];\n" ::"r"(
            mbar_addr));
    mbarrier_wait(&mbar, 0);
  }
  __syncthreads();
  drain_d(taddr, out, 0);
  __syncthreads();
  if (tid < 32) {
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::"r"(taddr),
        "r"(64));
    asm volatile(
        "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n");
  }
#endif
}

float a_value(int m, int k) {
  return static_cast<float>((m + k) % 5 - 2) * 0.5f;
}
float b_value(int k, int n) {
  return static_cast<float>((k * 3 + n) % 7 - 3) * 0.25f;
}

}  // namespace

#define SKIP_UNLESS_SM100()                                               \
  do {                                                                    \
    int major = 0;                                                        \
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, \
                               0) != cudaSuccess ||                       \
        major != 10)                                                      \
      GTEST_SKIP() << "tcgen05 requires sm_100";                          \
  } while (0)

TEST(Tcgen05SparseCta2Integration, CtaPairDense) {
  SKIP_UNLESS_SM100();
  // The base SM100_B200 config is flattened to one SM per cluster;
  // the measured B200 GPC skyline that enables clusters is the
  // standalone topology change. Skip until it lands.
  SKIP_IF_N_CORES_PER_CLUSTER_LT(2);
  float *d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, 256 * 32 * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_out, 0, 256 * 32 * sizeof(float)), cudaSuccess);
  void *args[] = {&d_out};
  ASSERT_EQ(flash_test::launch_kernel_with_cluster(
                (const void *)cta_pair_dense_kernel, dim3(2), dim3(128),
                dim3(2), args),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<float> out(256 * 32);
  ASSERT_EQ(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_out);
  for (int m = 0; m < 256; ++m)
    for (int n = 0; n < 32; ++n) {
      float expected = 0;
      for (int k = 0; k < 16; ++k) expected += a_value(m, k) * b_value(k, n);
      EXPECT_FLOAT_EQ(out[m * 32 + n], expected) << "m=" << m << " n=" << n;
    }
}

TEST(Tcgen05SparseCta2Integration, SparseSingleCta) {
  SKIP_UNLESS_SM100();
  // Metadata indices cycle through all seven meaningful 2:4 values.
  const uint32_t indices[7] = {0x4, 0x8, 0xc, 0x9, 0xd, 0x6, 0xe};
  std::vector<uint32_t> meta_words(128, 0);
  auto index_for = [&](int row, int chunk) {
    return indices[(row + chunk) % 7];
  };
  // PTX sparsity-metadata layout for M=128 (see descriptor.cc).
  for (int row = 0; row < 128; ++row) {
    for (int chunk = 0; chunk < 8; ++chunk) {
      int sub = row / 32, r = row % 32;
      int lane = sub * 32 + (r % 8) + (chunk >= 4 ? 8 : 0) + (r >= 16 ? 16 : 0);
      int bit = ((r / 8) % 2) * 16 + (chunk % 4) * 4;
      meta_words[lane] |= index_for(row, chunk) << bit;
    }
  }
  uint32_t *d_meta = nullptr;
  float *d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_meta, meta_words.size() * sizeof(uint32_t)),
            cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(d_meta, meta_words.data(),
                 meta_words.size() * sizeof(uint32_t), cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, 128 * 32 * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_out, 0, 128 * 32 * sizeof(float)), cudaSuccess);
  sparse_single_cta_kernel<<<1, 128>>>(d_meta, d_out);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<float> out(128 * 32);
  ASSERT_EQ(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_meta);
  cudaFree(d_out);
  for (int m = 0; m < 128; ++m) {
    float dense_a[32] = {};
    for (int chunk = 0; chunk < 8; ++chunk) {
      uint32_t index = index_for(m, chunk);
      int pos[2] = {static_cast<int>(index & 3),
                    static_cast<int>((index >> 2) & 3)};
      for (int i = 0; i < 2; ++i)
        dense_a[chunk * 4 + pos[i]] = a_value(m, chunk * 2 + i);
    }
    for (int n = 0; n < 32; ++n) {
      float expected = 0;
      for (int k = 0; k < 32; ++k) expected += dense_a[k] * b_value(k, n);
      EXPECT_FLOAT_EQ(out[m * 32 + n], expected) << "m=" << m << " n=" << n;
    }
  }
}
