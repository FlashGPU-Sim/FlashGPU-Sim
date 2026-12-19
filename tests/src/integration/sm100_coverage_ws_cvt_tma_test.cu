// SM100 coverage: tcgen05.mma.ws + collector buffers, tcgen05.shift,
// cvt.rs stochastic rounding and packed/block-scale cvt, TMA
// tile::gather4 / tile::scatter4, cp.reduce.async.bulk ops,
// tensormap.replace (global) + fence.proxy.tensormap, and getctarank.
#include <cuda.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ >= 1000 && \
    __CUDA_ARCH_LIST__ < 1200
#define SM100_COVERAGE 1
#endif

namespace {
#if defined(SM100_COVERAGE)

// ---------------------------------------------------------------- cvt ----
__global__ void cvt_kernel(unsigned *out) {
  if (threadIdx.x != 0) return;
  unsigned r;
  // cvt.rs f16x2: a is exactly halfway (frac 1/2), rbits 0x1000/0x2000
  // pushes it up; b is exact and must not move despite all-ones rbits.
  asm volatile("cvt.rs.satfinite.f16x2.f32 %0, %1, %2, %3;"
               : "=r"(r) : "f"(1.0f + 0x1p-11f), "f"(1.0f), "r"(0x10001fffu));
  out[0] = r;
  asm volatile("cvt.rs.satfinite.bf16x2.f32 %0, %1, %2, %3;"
               : "=r"(r) : "f"(1.0f + 0x1p-8f), "f"(1.0f), "r"(0x8000ffffu));
  out[1] = r;
  // e4m3x4: a/b share rbits[31:16]=0x8000, e/f share rbits[15:0]=0.
  asm volatile(
      "cvt.rs.satfinite.e4m3x4.f32 %0, {%1, %2, %3, %4}, %5;"
      : "=r"(r)
      : "f"(1.0625f), "f"(1.0f), "f"(1.0625f), "f"(1.0f), "r"(0x80000000u));
  out[2] = r;
  // e2m1x4: one rbits byte per lane, a=[31:24] .. f=[7:0].
  unsigned short h4;
  asm volatile(
      "cvt.rs.satfinite.e2m1x4.f32 %0, {%1, %2, %3, %4}, %5;"
      : "=h"(h4)
      : "f"(1.25f), "f"(1.0f), "f"(1.25f), "f"(1.0f), "r"(0x80ff00ffu));
  out[3] = h4;
  unsigned short h;
  asm volatile("cvt.rn.satfinite.e5m2x2.f32 %0, %1, %2;"
               : "=h"(h) : "f"(1.25f), "f"(-2.0f));
  out[4] = h;
  asm volatile(
      "{.reg .b8 t; cvt.rn.satfinite.relu.e2m1x2.f32 t, %1, %2;"
      " cvt.u32.u8 %0, t;}"
      : "=r"(r) : "f"(-100.0f), "f"(100.0f));
  out[5] = r;
  asm volatile("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;"
               : "=h"(h) : "f"(3.0f), "f"(0.5f));
  out[6] = h;
  asm volatile("cvt.rz.satfinite.ue8m0x2.f32 %0, %1, %2;"
               : "=h"(h) : "f"(3.0f), "f"(0.5f));
  out[7] = h;
  // Packed up-conversion e4m3x2 {1,1} -> f16x2. (The
  // .scaled::n2::ue8m0 form is PTX 9.2; CUDA 12.8 ptxas cannot emit it,
  // though the simulator parses and executes it.)
  asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;"
               : "=r"(r) : "h"((unsigned short)0x3838));
  out[8] = r;
  asm volatile(
      "{.reg .b8 t; cvt.u8.u32 t, 0x32; cvt.rn.f16x2.e2m1x2 %0, t;}"
      : "=r"(r));
  out[9] = r;
  // x4 fp6 (e2m3, no NaN encoding, max 7.5) stochastic + satfinite.
  asm volatile(
      "cvt.rs.satfinite.e2m3x4.f32 %0, {%1, %2, %3, %4}, %5;"
      : "=r"(r)
      : "f"(100.0f), "f"(1.0f), "f"(-100.0f), "f"(0.0f), "r"(0u));
  out[10] = r;
}

TEST(Sm100Coverage, PackedAndStochasticCvt) {
  unsigned *dst = nullptr;
  ASSERT_EQ(cudaMalloc(&dst, 11 * sizeof(unsigned)), cudaSuccess);
  cvt_kernel<<<1, 32>>>(dst);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::array<unsigned, 11> v{};
  ASSERT_EQ(cudaMemcpy(v.data(), dst, sizeof(v), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(v[0], 0x3c013c00u);   // f16x2 rs
  EXPECT_EQ(v[1], 0x3f813f80u);   // bf16x2 rs
  EXPECT_EQ(v[2], 0x39383838u);   // e4m3x4 rs
  EXPECT_EQ(v[3], 0x3222u);       // e2m1x4 rs
  EXPECT_EQ(v[4], 0x3dc0u);       // e5m2x2 rn
  EXPECT_EQ(v[5], 0x07u);         // e2m1x2 relu satfinite
  EXPECT_EQ(v[6], 0x817eu);       // ue8m0x2 rp
  EXPECT_EQ(v[7], 0x807eu);       // ue8m0x2 rz
  EXPECT_EQ(v[8], 0x3c003c00u);   // f16x2 from e4m3x2
  EXPECT_EQ(v[9], 0x3e003c00u);   // f16x2 from e2m1x2
  EXPECT_EQ(v[10], 0x1f083f00u);  // e2m3x4: 7.5, 1.0, -7.5, 0
  EXPECT_EQ(cudaFree(dst), cudaSuccess);
}

// ------------------------------------------------- getctarank/tensormap --
__global__ void rank_tensormap_kernel(unsigned *out, void *global_tmap,
                                      unsigned long long new_address) {
  __shared__ __align__(16) unsigned smem[16];
  if (threadIdx.x != 0) return;
  unsigned saddr =
      static_cast<unsigned>(__cvta_generic_to_shared(smem));
  unsigned rank;
  asm volatile("getctarank.u32 %0, %1;" : "=r"(rank) : "r"(saddr));
  out[0] = rank;
  unsigned mapped;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
               : "=r"(mapped) : "r"(saddr), "r"(0u));
  asm volatile("getctarank.shared::cluster.u32 %0, %1;"
               : "=r"(rank) : "r"(mapped));
  out[1] = rank;
  asm volatile(
      "tensormap.replace.tile.global_address.global.b1024.b64 [%0], %1;"
      ::"l"(global_tmap), "l"(new_address) : "memory");
  asm volatile("fence.proxy.tensormap::generic.release.gpu;" ::: "memory");
  asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 0x80;"
               ::"l"(global_tmap) : "memory");
}

TEST(Sm100Coverage, GetCtaRankAndTensormapReplaceGlobal) {
  unsigned *dst = nullptr;
  void *tmap = nullptr;
  ASSERT_EQ(cudaMalloc(&dst, 2 * sizeof(unsigned)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&tmap, 128), cudaSuccess);
  ASSERT_EQ(cudaMemset(tmap, 0, 128), cudaSuccess);
  rank_tensormap_kernel<<<1, 32>>>(dst, tmap, 0x1122334455667788ull);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::array<unsigned, 2> v{};
  ASSERT_EQ(cudaMemcpy(v.data(), dst, sizeof(v), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(v[0], 0u);
  EXPECT_EQ(v[1], 0u);
  unsigned long long first = 0;
  ASSERT_EQ(cudaMemcpy(&first, tmap, 8, cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(first, 0x1122334455667788ull);
  EXPECT_EQ(cudaFree(dst), cudaSuccess);
  EXPECT_EQ(cudaFree(tmap), cudaSuccess);
}

// ----------------------------------------------------------------- TMA ---
__global__ void gather4_kernel(const __grid_constant__ CUtensorMap map,
                               unsigned *out) {
  __shared__ __align__(128) unsigned tile[128];
  __shared__ __align__(8) unsigned long long bar;
  const unsigned bp = static_cast<unsigned>(__cvta_generic_to_shared(&bar));
  if (threadIdx.x == 0)
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bp)
                 : "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(tile));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 512;"
                 ::"r"(bp) : "memory");
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4."
        "mbarrier::complete_tx::bytes.cta_group::1 [%0], "
        "[%1, {%2, %3, %4, %5, %6}], [%7];"
        ::"r"(dst), "l"(&map), "r"(0), "r"(5), "r"(1), "r"(7), "r"(0),
          "r"(bp)
        : "memory");
  }
  asm volatile(
      "{.reg .pred ready; retry: "
      "mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], 0; "
      "@!ready bra retry;}"
      ::"r"(bp) : "memory");
  for (int i = 0; i < 4; ++i) out[i * 32 + threadIdx.x] = tile[i * 32 + threadIdx.x];
}

__global__ void scatter4_reduce_kernel(const __grid_constant__ CUtensorMap map,
                                       unsigned *reduce_dst) {
  __shared__ __align__(128) unsigned tile[128];
  for (int i = 0; i < 4; ++i)
    tile[i * 32 + threadIdx.x] = 1000 * (i + 1) + threadIdx.x;
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned src = static_cast<unsigned>(__cvta_generic_to_shared(tile));
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.tile::scatter4."
        "bulk_group [%0, {%1, %2, %3, %4, %5}], [%6];"
        ::"l"(&map), "r"(0), "r"(3), "r"(6), "r"(2), "r"(4), "r"(src)
        : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    // Linear reductions on the first 64 bytes of each segment.
    unsigned long long gdst;
    asm volatile("cvta.to.global.u64 %0, %1;" : "=l"(gdst) : "l"(reduce_dst));
    asm volatile(
        "cp.reduce.async.bulk.global.shared::cta.add.s32.bulk_group "
        "[%0], [%1], 64;"
        ::"l"(gdst), "r"(src) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile(
        "cp.reduce.async.bulk.global.shared::cta.xor.b32.bulk_group "
        "[%0], [%1], 64;"
        ::"l"(gdst + 128), "r"(src) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
}

TEST(Sm100Coverage, TmaGather4Scatter4Reduce) {
  std::vector<unsigned> input(8 * 32);
  for (unsigned i = 0; i < input.size(); ++i) input[i] = i;
  unsigned *din = nullptr, *dout = nullptr, *dred = nullptr;
  ASSERT_EQ(cudaMalloc(&din, input.size() * 4), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dout, input.size() * 4), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dred, 64 * 4), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(din, input.data(), input.size() * 4,
                       cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemset(dout, 0, input.size() * 4), cudaSuccess);
  std::vector<unsigned> red_init(64, 0);
  for (int i = 0; i < 16; ++i) red_init[i] = 7;          // add.s32 segment
  for (int i = 32; i < 48; ++i) red_init[i] = 0xff00u;   // xor.u32 segment
  ASSERT_EQ(cudaMemcpy(dred, red_init.data(), 64 * 4, cudaMemcpyHostToDevice),
            cudaSuccess);

  CUtensorMap map{};
  cuuint64_t dims[] = {32, 8}, strides[] = {128};
  cuuint32_t box[] = {32, 1}, steps[] = {1, 1};
  ASSERT_EQ(cuTensorMapEncodeTiled(
                &map, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, din, dims, strides,
                box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
                CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            CUDA_SUCCESS);
  unsigned *gathered = nullptr;
  ASSERT_EQ(cudaMalloc(&gathered, 128 * 4), cudaSuccess);
  gather4_kernel<<<1, 32>>>(map, gathered);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<unsigned> got(128);
  ASSERT_EQ(cudaMemcpy(got.data(), gathered, 128 * 4, cudaMemcpyDeviceToHost),
            cudaSuccess);
  const int rows[4] = {5, 1, 7, 0};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 32; ++j)
      EXPECT_EQ(got[i * 32 + j], input[rows[i] * 32 + j]);

  CUtensorMap smap{};
  ASSERT_EQ(cuTensorMapEncodeTiled(
                &smap, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, dout, dims, strides,
                box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
                CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            CUDA_SUCCESS);
  scatter4_reduce_kernel<<<1, 32>>>(smap, dred);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<unsigned> scattered(input.size());
  ASSERT_EQ(cudaMemcpy(scattered.data(), dout, input.size() * 4,
                       cudaMemcpyDeviceToHost), cudaSuccess);
  const int srows[4] = {3, 6, 2, 4};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 32; ++j)
      EXPECT_EQ(scattered[srows[i] * 32 + j],
                static_cast<unsigned>(1000 * (i + 1) + j));
  std::vector<unsigned> red(64);
  ASSERT_EQ(cudaMemcpy(red.data(), dred, 64 * 4, cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int j = 0; j < 16; ++j) {
    EXPECT_EQ(red[j], static_cast<unsigned>(7 + 1000 + j));
    EXPECT_EQ(red[32 + j], 0xff00u ^ static_cast<unsigned>(1000 + j));
  }
  EXPECT_EQ(cudaFree(din), cudaSuccess);
  EXPECT_EQ(cudaFree(dout), cudaSuccess);
  EXPECT_EQ(cudaFree(dred), cudaSuccess);
  EXPECT_EQ(cudaFree(gathered), cudaSuccess);
}

// ------------------------------------------------------------- tcgen05 ---
__device__ __forceinline__ uint64_t make_desc(unsigned smem_addr) {
  return (static_cast<uint64_t>((smem_addr >> 4) & 0x3fff)) |
         (static_cast<uint64_t>(1) << 46);
}

__global__ void tcgen05_ws_kernel(float *out) {
  __shared__ __align__(128) unsigned short a_smem[64 * 16];
  __shared__ __align__(128) unsigned short b_smem[16 * 64];
  __shared__ __align__(8) unsigned long long bar;
  __shared__ __align__(4) unsigned tmem_base;
  for (int i = threadIdx.x; i < 64 * 16; i += 32) a_smem[i] = 0x3c00;  // 1.0
  for (int i = threadIdx.x; i < 16 * 64; i += 32)
    b_smem[i] = (i % 64 == 0) ? 0x3c00 : 0;  // B[k][0] = 1, else 0
  const unsigned bp = static_cast<unsigned>(__cvta_generic_to_shared(&bar));
  const unsigned tp =
      static_cast<unsigned>(__cvta_generic_to_shared(&tmem_base));
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bp)
                 : "memory");
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128;"
        ::"r"(tp) : "memory");
  }
  __syncthreads();
  const unsigned d0 = tmem_base;
  const unsigned d1 = tmem_base + 64;
  const uint64_t a_desc =
      make_desc(static_cast<unsigned>(__cvta_generic_to_shared(a_smem)));
  const uint64_t b_desc =
      make_desc(static_cast<unsigned>(__cvta_generic_to_shared(b_smem)));
  // M=64, N=64, f32 D, f16 A/B.
  const unsigned idesc = (1u << 4) | ((64u >> 3) << 17) | ((64u >> 4) << 24);
  if (threadIdx.x == 0) {
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    asm volatile(
        "{.reg .pred p; setp.eq.u32 p, 0, 1;"
        " tcgen05.mma.ws.cta_group::1.kind::f16.collector::b0::fill "
        "[%0], %1, %2, %3, p;}"
        ::"r"(d0), "l"(a_desc), "l"(b_desc), "r"(idesc) : "memory");
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];"
        ::"r"(bp) : "memory");
  }
  asm volatile(
      "{.reg .pred ready; retry0: "
      "mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], 0; "
      "@!ready bra retry0;}"
      ::"r"(bp) : "memory");
  // Destroy B in shared memory; the ::use MMA must read the collector.
  for (int i = threadIdx.x; i < 16 * 64; i += 32) b_smem[i] = 0;
  __syncthreads();
  if (threadIdx.x == 0) {
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    asm volatile(
        "{.reg .pred p; setp.eq.u32 p, 0, 1;"
        " tcgen05.mma.ws.cta_group::1.kind::f16.collector::b0::lastuse "
        "[%0], %1, %2, %3, p;}"
        ::"r"(d1), "l"(a_desc), "l"(b_desc), "r"(idesc) : "memory");
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];"
        ::"r"(bp) : "memory");
  }
  asm volatile(
      "{.reg .pred ready; retry1: "
      "mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], 1; "
      "@!ready bra retry1;}"
      ::"r"(bp) : "memory");
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  unsigned v0, v1;
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
      : "=r"(v0) : "r"(d0));
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
      : "=r"(v1) : "r"(d1));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  out[threadIdx.x] = __uint_as_float(v0);
  out[32 + threadIdx.x] = __uint_as_float(v1);

  // tcgen05.shift.down: store row index in each row, shift, read back.
  unsigned v = threadIdx.x;
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
      "{%1, %1, %1, %1, %1, %1, %1, %1, %1, %1, %1, %1, %1, %1, %1, %1};"
      ::"r"(d0), "r"(v) : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  __syncthreads();
  if (threadIdx.x == 0) {
    asm volatile("tcgen05.shift.cta_group::1.down [%0];" ::"r"(d0)
                 : "memory");
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];"
        ::"r"(bp) : "memory");
  }
  asm volatile(
      "{.reg .pred ready; retry2: "
      "mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], 0; "
      "@!ready bra retry2;}"
      ::"r"(bp) : "memory");
  unsigned shifted;
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
      : "=r"(shifted) : "r"(d0));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  out[64 + threadIdx.x] = static_cast<float>(shifted);
  __syncthreads();
  if (threadIdx.x == 0)
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 128;"
        ::"r"(tmem_base) : "memory");
}

TEST(Sm100Coverage, Tcgen05WsCollectorAndShift) {
  float *dst = nullptr;
  ASSERT_EQ(cudaMalloc(&dst, 96 * sizeof(float)), cudaSuccess);
  tcgen05_ws_kernel<<<1, 32>>>(dst);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::array<float, 96> v{};
  ASSERT_EQ(cudaMemcpy(v.data(), dst, sizeof(v), cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int i = 0; i < 32; ++i) {
    EXPECT_FLOAT_EQ(v[i], 16.0f);       // fill MMA, D[row][0] = sum_k 1*1
    EXPECT_FLOAT_EQ(v[32 + i], 16.0f);  // lastuse: B from collector
    EXPECT_FLOAT_EQ(v[64 + i], i == 0 ? 0.0f : static_cast<float>(i - 1));
  }
  EXPECT_EQ(cudaFree(dst), cudaSuccess);
}

#else
TEST(Sm100Coverage, RequiresSm100) {
  GTEST_SKIP() << "tcgen05/cvt.rs coverage requires SM100.";
}
#endif
}  // namespace
