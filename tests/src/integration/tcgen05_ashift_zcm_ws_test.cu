// Part C integration: tcgen05.mma.ws with nonzero zero-column-mask
// (+ collector B fill/lastuse under the mask) and tcgen05.mma.ashift
// with A in Tensor Memory.
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <array>
#include <cstdint>

#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ >= 1000 && \
    __CUDA_ARCH_LIST__ < 1200
#define SM100_ASHIFT_ZCM_WS 1
#endif

namespace {
#if defined(SM100_ASHIFT_ZCM_WS)

__device__ __forceinline__ uint64_t make_desc(unsigned smem_addr) {
  return (static_cast<uint64_t>((smem_addr >> 4) & 0x3fff)) |
         (static_cast<uint64_t>(1) << 46);
}

__device__ __forceinline__ void commit_wait(unsigned bp, unsigned parity) {
  if (threadIdx.x == 0)
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];"
        ::"r"(bp) : "memory");
  asm volatile(
      "{.reg .pred ready; retry_%=:"
      " mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], %1;"
      " @!ready bra retry_%=;}"
      ::"r"(bp), "r"(parity) : "memory");
}

// .ws M=64 N=64 f16, A=ones, B[k][phys]=phys.  Zero-column-mask:
// enable, skip=0/use=0 (alternating zeroed columns), column shift 2,
// so D[m][j] = 16*(j+2) for even j and 0 for odd j.  Second MMA is
// collector::b0::lastuse after B is destroyed in shared memory.
__global__ void ws_zcm_kernel(float *out) {
  __shared__ __align__(128) unsigned short a_smem[64 * 16];
  __shared__ __align__(128) unsigned short b_smem[16 * 66];
  __shared__ __align__(8) unsigned long long bar;
  __shared__ __align__(4) unsigned tmem_base;
  for (int i = threadIdx.x; i < 64 * 16; i += 32) a_smem[i] = 0x3c00;
  for (int i = threadIdx.x; i < 16 * 66; i += 32)
    b_smem[i] = __half_as_ushort(__float2half_rn(static_cast<float>(i % 66)));
  const unsigned bp = static_cast<unsigned>(__cvta_generic_to_shared(&bar));
  const unsigned tp =
      static_cast<unsigned>(__cvta_generic_to_shared(&tmem_base));
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bp)
                 : "memory");
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;"
        ::"r"(tp) : "memory");
  }
  __syncthreads();
  const unsigned d0 = tmem_base;
  const unsigned d1 = tmem_base + 128;
  const uint64_t a_desc =
      make_desc(static_cast<unsigned>(__cvta_generic_to_shared(a_smem)));
  const uint64_t b_desc =
      make_desc(static_cast<unsigned>(__cvta_generic_to_shared(b_smem)));
  const unsigned idesc = (1u << 4) | ((64u >> 3) << 17) | ((64u >> 4) << 24) |
                         (2u << 30);  // max B-reuse shift 16
  const unsigned long long zcm = (1ull << 39) | (2ull << 56);
  if (threadIdx.x == 0) {
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    asm volatile(
        "{.reg .pred p; setp.eq.u32 p, 0, 1;"
        " tcgen05.mma.ws.cta_group::1.kind::f16.collector::b0::fill"
        " [%0], %1, %2, %3, p, %4;}"
        ::"r"(d0), "l"(a_desc), "l"(b_desc), "r"(idesc), "l"(zcm)
        : "memory");
  }
  commit_wait(bp, 0);
  for (int i = threadIdx.x; i < 16 * 66; i += 32) b_smem[i] = 0;
  __syncthreads();
  if (threadIdx.x == 0) {
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    asm volatile(
        "{.reg .pred p; setp.eq.u32 p, 0, 1;"
        " tcgen05.mma.ws.cta_group::1.kind::f16.collector::b0::lastuse"
        " [%0], %1, %2, %3, p, %4;}"
        ::"r"(d1), "l"(a_desc), "l"(b_desc), "r"(idesc), "l"(zcm)
        : "memory");
  }
  commit_wait(bp, 1);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  // Layout E: D[m][j] at lane m + 64*(j/32), column j%32.
  unsigned v[4];
  const unsigned addrs[4] = {d0, d0 + 2, d0 + (64u << 16), d1};
  for (int i = 0; i < 4; ++i)
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
                 : "=r"(v[i]) : "r"(addrs[i]));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  for (int i = 0; i < 4; ++i) out[i * 32 + threadIdx.x] = __uint_as_float(v[i]);
  __syncthreads();
  if (threadIdx.x == 0)
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;"
                 ::"r"(tmem_base) : "memory");
}

TEST(Tcgen05AshfitZcmWs, WsZeroColumnMaskCollector) {
  float *dst = nullptr;
  ASSERT_EQ(cudaMalloc(&dst, 128 * sizeof(float)), cudaSuccess);
  ws_zcm_kernel<<<1, 32>>>(dst);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::array<float, 128> v{};
  ASSERT_EQ(cudaMemcpy(v.data(), dst, sizeof(v), cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int i = 0; i < 32; ++i) {
    EXPECT_FLOAT_EQ(v[i], 32.0f);        // D[row][0] = 16*(0+2)
    EXPECT_FLOAT_EQ(v[32 + i], 64.0f);   // D[row][2] = 16*(2+2)
    EXPECT_FLOAT_EQ(v[64 + i], 544.0f);  // D[row][32] = 16*(32+2)
    EXPECT_FLOAT_EQ(v[96 + i], 32.0f);   // lastuse under same mask
  }
  EXPECT_EQ(cudaFree(dst), cudaSuccess);
}

// .ashift M=128 N=16 f16, A in TMEM with A[m][0]=m (rest 0),
// B[0][0]=1 (rest 0): D[m][0] = m-1 for m>0, D[0][0]=0 (vacated
// first row; documented simulator assumption).
__global__ void ashift_kernel(float *out) {
  __shared__ __align__(128) unsigned short b_smem[16 * 16];
  __shared__ __align__(8) unsigned long long bar;
  __shared__ __align__(4) unsigned tmem_base;
  for (int i = threadIdx.x; i < 16 * 16; i += 32)
    b_smem[i] = (i == 0) ? 0x3c00 : 0;
  const unsigned bp = static_cast<unsigned>(__cvta_generic_to_shared(&bar));
  const unsigned tp =
      static_cast<unsigned>(__cvta_generic_to_shared(&tmem_base));
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bp)
                 : "memory");
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 64;"
        ::"r"(tp) : "memory");
  }
  __syncthreads();
  const unsigned a_tmem = tmem_base;
  const unsigned d_tmem = tmem_base + 16;
  {
    const unsigned zero = 0;
    unsigned w0 = __half_as_ushort(__float2half_rn((float)threadIdx.x));
    asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2};"
                 ::"r"(a_tmem), "r"(w0), "r"(zero) : "memory");
    w0 = __half_as_ushort(__float2half_rn((float)(32 + threadIdx.x)));
    asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2};"
                 ::"r"(a_tmem + (32u << 16)), "r"(w0), "r"(zero) : "memory");
    w0 = __half_as_ushort(__float2half_rn((float)(64 + threadIdx.x)));
    asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2};"
                 ::"r"(a_tmem + (64u << 16)), "r"(w0), "r"(zero) : "memory");
    w0 = __half_as_ushort(__float2half_rn((float)(96 + threadIdx.x)));
    asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2, %2};"
                 ::"r"(a_tmem + (96u << 16)), "r"(w0), "r"(zero) : "memory");
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  __syncthreads();
  const uint64_t b_desc =
      make_desc(static_cast<unsigned>(__cvta_generic_to_shared(b_smem)));
  const unsigned idesc = (1u << 4) | ((16u >> 3) << 17) | ((128u >> 4) << 24);
  if (threadIdx.x == 0) {
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    asm volatile(
        "{.reg .pred p; setp.eq.u32 p, 0, 1;"
        " tcgen05.mma.cta_group::1.kind::f16.ashift"
        " [%0], [%1], %2, %3, p;}"
        ::"r"(d_tmem), "r"(a_tmem), "l"(b_desc), "r"(idesc) : "memory");
  }
  commit_wait(bp, 0);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  unsigned v0, v1;
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
               : "=r"(v0) : "r"(d_tmem));
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
               : "=r"(v1) : "r"(d_tmem + (96u << 16)));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  out[threadIdx.x] = __uint_as_float(v0);
  out[32 + threadIdx.x] = __uint_as_float(v1);
  __syncthreads();
  if (threadIdx.x == 0)
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 64;"
                 ::"r"(tmem_base) : "memory");
}

TEST(Tcgen05AshfitZcmWs, AshfitATmem) {
  float *dst = nullptr;
  ASSERT_EQ(cudaMalloc(&dst, 64 * sizeof(float)), cudaSuccess);
  ashift_kernel<<<1, 32>>>(dst);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::array<float, 64> v{};
  ASSERT_EQ(cudaMemcpy(v.data(), dst, sizeof(v), cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int i = 0; i < 32; ++i) {
    EXPECT_FLOAT_EQ(v[i], i == 0 ? 0.0f : static_cast<float>(i - 1));
    EXPECT_FLOAT_EQ(v[32 + i], static_cast<float>(95 + i));
  }
  EXPECT_EQ(cudaFree(dst), cudaSuccess);
}

#else
TEST(Tcgen05AshfitZcmWs, RequiresSm100) {
  GTEST_SKIP() << "tcgen05 ashift/zcm/ws coverage requires SM100.";
}
#endif
}  // namespace
