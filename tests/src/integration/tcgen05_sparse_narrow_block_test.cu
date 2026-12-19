// Integration coverage for sparse narrow + sparse block-scaled
// tcgen05.mma.sp.
//
// F8SparseDisableLane: M=128 N=32 K=64 kind::f8f6f4 .sp
// cta_group::1, A/B in shared memory (K-major core-matrix layout),
// 16-chunk sparsity metadata in TMEM (2 columns), and a
// disable-output-lane mask leaving two D rows at their sentinel.
//
// Mxf4SparseBlockScaled: M=128 N=16 K=128 kind::mxf4 .sp
// .block_scale.scale_vec::2X cta_group::1 (4:8-in-pairs sparsity),
// scale-A/scale-B in TMEM; no disable-output-lane / scale-input-d
// operands exist in this form.
//
// I8SparseAInTmem: M=128 N=16 K=64 kind::i8 .sp cta_group::1 with
// the packed A operand in Tensor Memory and saturating s32 D.
//
// Expected values are computed on the host from the same patterns.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace {

__device__ __forceinline__ uint64_t make_desc(const void *smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  return (static_cast<uint64_t>((addr >> 4) & 0x3fff)) |
         (static_cast<uint64_t>(1) << 46);
}

__device__ __forceinline__ void mbarrier_wait(uint64_t *bar, int parity) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_TCGEN05_SNB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra.uni LAB_TCGEN05_SNB_WAIT;\n"
      "}\n" ::"r"(addr),
      "r"(parity));
}

// Core-matrix K-major byte offset (no swizzle, default LBO/SBO).
__device__ __host__ __forceinline__ int core_offset(int row, int byte_off,
                                                    int row_bytes) {
  return (row / 8) * (8 * row_bytes) + (byte_off / 16) * 128 +
         (row % 8) * 16 + (byte_off % 16);
}

__device__ __forceinline__ void alloc_tmem(uint32_t *taddr_smem,
                                           uint32_t columns) {
  if (threadIdx.x < 32) {
    uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(taddr_smem));
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], "
        "%1;\n" ::"r"(dst),
        "r"(columns));
  }
  __syncthreads();
}

__device__ __forceinline__ void dealloc_tmem(uint32_t taddr, uint32_t columns) {
  __syncthreads();
  if (threadIdx.x < 32) {
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::"r"(
            taddr),
        "r"(columns));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n");
  }
}

// Plant a 128-lane x 4-column TMEM tile from shared memory.
__device__ __forceinline__ void cp_tile(uint32_t taddr, const uint32_t *smem) {
  if (threadIdx.x == 0) {
    uint64_t desc = make_desc(smem);
    asm volatile("tcgen05.cp.cta_group::1.128x128b [%0], %1;\n" ::"r"(taddr),
                 "l"(desc));
    asm volatile("tcgen05.fence::before_thread_sync;\n");
  }
  __syncthreads();
}

__device__ __forceinline__ void commit_wait(uint64_t *mbar) {
  uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];\n" ::"r"(
          mbar_addr));
  mbarrier_wait(mbar, 0);
}

// Drain 128 D rows x cols (cols a multiple of 4): warp w reads
// lanes 32w..32w+31.
__device__ __forceinline__ void drain_d(uint32_t taddr, uint32_t *out,
                                        int cols) {
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  for (int chunk = 0; chunk < cols / 4; ++chunk) {
    uint32_t r[4];
    uint32_t addr = taddr + ((warp * 32) << 16) + chunk * 4;
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x4.b32 "
        "{%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr));
    asm volatile("tcgen05.wait::ld.sync.aligned;\n");
    for (int i = 0; i < 4; ++i)
      out[(warp * 32 + lane) * cols + chunk * 4 + i] = r[i];
  }
}

__global__ void f8_sparse_kernel(const uint32_t *meta_words, float *out) {
#if __CUDA_ARCH__ >= 1000
  __shared__ __align__(1024) uint8_t a_smem[4096];
  __shared__ __align__(1024) uint8_t b_smem[2048];
  __shared__ __align__(1024) uint32_t meta_smem[128 * 4];
  __shared__ __align__(1024) uint32_t sentinel_smem[128 * 4];
  __shared__ uint64_t mbar;
  __shared__ uint32_t taddr_smem;
  const int tid = threadIdx.x;
  // E4M3 encodings: 0.5, 1.0, 1.5, 2.0.
  const uint8_t enc[4] = {0x30, 0x38, 0x3c, 0x40};
  for (int i = tid; i < 128 * 32; i += blockDim.x) {
    int row = i / 32, j = i % 32;
    a_smem[core_offset(row, j, 32)] = enc[j % 4];
  }
  for (int i = tid; i < 32 * 64; i += blockDim.x) {
    int n = i / 64, k = i % 64;
    b_smem[core_offset(n, k, 64)] = enc[k % 3];
  }
  for (int i = tid; i < 128 * 4; i += blockDim.x) {
    meta_smem[i] = (i % 4 < 2) ? meta_words[(i / 4) * 2 + (i % 4)] : 0;
    sentinel_smem[i] = __float_as_uint(7.0f);
  }
  if (tid == 0) {
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(mbar_addr),
                 "r"(1));
  }
  alloc_tmem(&taddr_smem, 64);
  const uint32_t taddr = taddr_smem;
  const uint32_t meta_taddr = taddr + 32;
  for (int c = 0; c < 32; c += 4) cp_tile(taddr + c, sentinel_smem);
  cp_tile(meta_taddr, meta_smem);
  if (tid == 0) {
    uint64_t adesc = make_desc(a_smem);
    uint64_t bdesc = make_desc(b_smem);
    // idesc: sparse, dtype f32, E4M3/E4M3, N=32, M=128.
    uint32_t idesc = (1u << 2) | (1u << 4) | (4u << 17) | (8u << 24);
    // Disable D lanes 5 and 100.
    asm volatile(
        "tcgen05.mma.sp.cta_group::1.kind::f8f6f4 [%0], %1, %2, [%3], "
        "%4, {%5, %6, %7, %8}, 0;\n" ::"r"(taddr),
        "l"(adesc), "l"(bdesc), "r"(meta_taddr), "r"(idesc),
        "r"(1u << 5), "r"(0u), "r"(0u), "r"(1u << 4));
    commit_wait(&mbar);
  }
  __syncthreads();
  drain_d(taddr, reinterpret_cast<uint32_t *>(out), 32);
  dealloc_tmem(taddr, 64);
#endif
}

__global__ void mxf4_sparse_kernel(const uint32_t *meta_words, float *out) {
#if __CUDA_ARCH__ >= 1000
  __shared__ __align__(1024) uint8_t a_smem[4096];
  __shared__ __align__(1024) uint8_t b_smem[1024];
  __shared__ __align__(1024) uint32_t meta_smem[128 * 4];
  __shared__ __align__(1024) uint32_t scale_a_smem[128 * 4];
  __shared__ __align__(1024) uint32_t scale_b_smem[128 * 4];
  __shared__ uint64_t mbar;
  __shared__ uint32_t taddr_smem;
  const int tid = threadIdx.x;
  // Packed E2M1 1.0/1.0 per byte.
  for (int i = tid; i < 128 * 32; i += blockDim.x)
    a_smem[core_offset(i / 32, i % 32, 32)] = 0x22;
  for (int i = tid; i < 16 * 64; i += blockDim.x)
    b_smem[core_offset(i / 64, i % 64, 64)] = 0x22;
  for (int i = tid; i < 128 * 4; i += blockDim.x) {
    meta_smem[i] = (i % 4 < 2) ? meta_words[(i / 4) * 2 + (i % 4)] : 0;
    // Scale-A: row r at lane r%32, column r/32; bytes {127, 128}
    // (UE8M0 1.0, 2.0) for scale_vec::2X at scale-factor ID 0.
    scale_a_smem[i] = 127u | (128u << 8);
    // Scale-B: one row per B column, bytes {127, 127}.
    scale_b_smem[i] = 127u | (127u << 8);
  }
  if (tid == 0) {
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(mbar_addr),
                 "r"(1));
  }
  alloc_tmem(&taddr_smem, 64);
  const uint32_t taddr = taddr_smem;
  const uint32_t meta_taddr = taddr + 16;
  const uint32_t scale_a_taddr = taddr + 32;
  const uint32_t scale_b_taddr = taddr + 40;
  cp_tile(meta_taddr, meta_smem);
  cp_tile(scale_a_taddr, scale_a_smem);
  cp_tile(scale_b_taddr, scale_b_smem);
  if (tid == 0) {
    uint64_t adesc = make_desc(a_smem);
    uint64_t bdesc = make_desc(b_smem);
    // idesc: sparse, E2M1/E2M1, N=16, UE8M0, M=128.
    uint32_t idesc = (1u << 2) | (1u << 7) | (1u << 10) | (2u << 17) |
                     (1u << 23) | (1u << 27);
    asm volatile(
        "tcgen05.mma.sp.cta_group::1.kind::mxf4.block_scale."
        "scale_vec::2X [%0], %1, %2, [%3], %4, [%5], [%6], 0;\n" ::"r"(
            taddr),
        "l"(adesc), "l"(bdesc), "r"(meta_taddr), "r"(idesc),
        "r"(scale_a_taddr), "r"(scale_b_taddr));
    commit_wait(&mbar);
  }
  __syncthreads();
  drain_d(taddr, reinterpret_cast<uint32_t *>(out), 16);
  dealloc_tmem(taddr, 64);
#endif
}

__global__ void i8_sparse_tmem_kernel(const uint32_t *meta_words, int32_t *out) {
#if __CUDA_ARCH__ >= 1000
  __shared__ __align__(1024) uint8_t b_smem[1024];
  __shared__ __align__(1024) uint32_t meta_smem[128 * 4];
  __shared__ __align__(1024) uint32_t a_smem[128 * 4];
  __shared__ uint64_t mbar;
  __shared__ uint32_t taddr_smem;
  const int tid = threadIdx.x;
  for (int i = tid; i < 16 * 64; i += blockDim.x)
    b_smem[core_offset(i / 64, i % 64, 64)] = 2;  // u8 2
  for (int i = tid; i < 128 * 4; i += blockDim.x) {
    meta_smem[i] = (i % 4 < 2) ? meta_words[(i / 4) * 2 + (i % 4)] : 0;
    a_smem[i] = 0x01010101u;  // four packed s8 1s per TMEM word
  }
  if (tid == 0) {
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(mbar_addr),
                 "r"(1));
  }
  alloc_tmem(&taddr_smem, 64);
  const uint32_t taddr = taddr_smem;
  const uint32_t meta_taddr = taddr + 16;
  const uint32_t a_taddr = taddr + 32;
  cp_tile(meta_taddr, meta_smem);
  cp_tile(a_taddr, a_smem);
  cp_tile(a_taddr + 4, a_smem);
  if (tid == 0) {
    uint64_t bdesc = make_desc(b_smem);
    // idesc: sparse, saturate, dtype s32, s8/u8, N=16, M=128.
    uint32_t idesc = (1u << 2) | (1u << 3) | (2u << 4) | (1u << 7) |
                     (2u << 17) | (8u << 24);
    asm volatile(
        "tcgen05.mma.sp.cta_group::1.kind::i8 [%0], [%1], %2, [%3], %4, "
        "0;\n" ::"r"(taddr),
        "r"(a_taddr), "l"(bdesc), "r"(meta_taddr), "r"(idesc));
    commit_wait(&mbar);
  }
  __syncthreads();
  drain_d(taddr, reinterpret_cast<uint32_t *>(out), 16);
  dealloc_tmem(taddr, 64);
#endif
}

const uint32_t kIndices[7] = {0x4, 0x8, 0xc, 0x9, 0xd, 0x6, 0xe};

uint32_t index_for(int row, int chunk) {
  return kIndices[(row + chunk) % 7];
}

// 128 lanes x 2 metadata columns for M=128 (layout D), 16 chunks.
std::vector<uint32_t> meta_words_m128() {
  std::vector<uint32_t> words(128 * 2, 0);
  for (int row = 0; row < 128; ++row) {
    for (int chunk = 0; chunk < 16; ++chunk) {
      int sub = row / 32, r = row % 32;
      int c = chunk % 8;
      int lane = sub * 32 + (r % 8) + (c >= 4 ? 8 : 0) + (r >= 16 ? 16 : 0);
      int bit = ((r / 8) % 2) * 16 + (c % 4) * 4;
      words[lane * 2 + chunk / 8] |= index_for(row, chunk) << bit;
    }
  }
  return words;
}

uint32_t *upload_meta() {
  auto words = meta_words_m128();
  uint32_t *d_meta = nullptr;
  if (cudaMalloc(&d_meta, words.size() * sizeof(uint32_t)) != cudaSuccess)
    return nullptr;
  cudaMemcpy(d_meta, words.data(), words.size() * sizeof(uint32_t),
             cudaMemcpyHostToDevice);
  return d_meta;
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

TEST(Tcgen05SparseNarrowBlockIntegration, F8SparseDisableLane) {
  SKIP_UNLESS_SM100();
  uint32_t *d_meta = upload_meta();
  ASSERT_NE(d_meta, nullptr);
  float *d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, 128 * 32 * sizeof(float)), cudaSuccess);
  f8_sparse_kernel<<<1, 128>>>(d_meta, d_out);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<float> out(128 * 32);
  ASSERT_EQ(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_meta);
  cudaFree(d_out);
  const float a_val[4] = {0.5f, 1.0f, 1.5f, 2.0f};
  for (int m = 0; m < 128; ++m) {
    float expected = 0;
    for (int chunk = 0; chunk < 16; ++chunk) {
      uint32_t index = index_for(m, chunk);
      int pos[2] = {static_cast<int>(index & 3),
                    static_cast<int>((index >> 2) & 3)};
      for (int i = 0; i < 2; ++i) {
        int k = chunk * 4 + pos[i];
        expected += a_val[(chunk * 2 + i) % 4] * a_val[k % 3];
      }
    }
    for (int n = 0; n < 32; ++n) {
      float want = (m == 5 || m == 100) ? 7.0f : expected;
      EXPECT_FLOAT_EQ(out[m * 32 + n], want) << "m=" << m << " n=" << n;
    }
  }
}

TEST(Tcgen05SparseNarrowBlockIntegration, Mxf4SparseBlockScaled) {
  SKIP_UNLESS_SM100();
  uint32_t *d_meta = upload_meta();
  ASSERT_NE(d_meta, nullptr);
  float *d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, 128 * 16 * sizeof(float)), cudaSuccess);
  mxf4_sparse_kernel<<<1, 128>>>(d_meta, d_out);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<float> out(128 * 16);
  ASSERT_EQ(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_meta);
  cudaFree(d_out);
  // 64 stored nonzeros of 1.0 x 1.0; A scales {1, 2} over the two
  // 64-wide logical-K halves (32 nonzeros each): 32 + 64 = 96.
  for (float v : out) EXPECT_FLOAT_EQ(v, 96.0f);
}

TEST(Tcgen05SparseNarrowBlockIntegration, I8SparseAInTmem) {
  SKIP_UNLESS_SM100();
  uint32_t *d_meta = upload_meta();
  ASSERT_NE(d_meta, nullptr);
  int32_t *d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, 128 * 16 * sizeof(int32_t)), cudaSuccess);
  i8_sparse_tmem_kernel<<<1, 128>>>(d_meta, d_out);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<int32_t> out(128 * 16);
  ASSERT_EQ(cudaMemcpy(out.data(), d_out, out.size() * sizeof(int32_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_meta);
  cudaFree(d_out);
  for (int32_t v : out) EXPECT_EQ(v, 64);  // 32 nonzeros x 1 x 2
}
