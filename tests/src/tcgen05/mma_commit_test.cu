#include <cuda.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <limits>
#include <vector>

namespace {
template <bool Mixed, unsigned Compact = 0, unsigned Issuer = 0,
          unsigned ScaleSyntax = 0, unsigned NvMode = 0, bool TmemA = false>
__global__ void mma_commit(float *out) {
  __shared__ __align__(16) unsigned short a[128 * 16], b[8 * 16];
  __shared__ __align__(8) unsigned long long barrier;
  __shared__ unsigned tmem;
  const unsigned t = threadIdx.x;
  for (unsigned i = t; i < 128 * 16; i += 128)
    a[i] = Mixed ? 0x2222 : 0x4000;                                     // 2
  if (t < 8 * 16) b[t] = Compact ? 0x4444 : (Mixed ? 0x3838 : 0xbc00);  // -1
  const unsigned ba = (unsigned)__cvta_generic_to_shared(&barrier);
  if (t == 0)
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(ba) : "memory");
  if (t < 32)
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],32;" ::
            "r"((unsigned)__cvta_generic_to_shared(&tmem))
        : "memory");
  __syncthreads();
  if constexpr (Mixed) {
    const unsigned address = tmem + ((t / 32) << 21);
    if constexpr (TmemA) {
      static_assert(Compact, "This fixture uses compact FP4 TMEM packing");
      const unsigned value = 0x22222222u;
      asm volatile(
          "tcgen05.st.sync.aligned.32x32b.x8.b32 [%0],"
          "{%1,%1,%1,%1,%1,%1,%1,%1};" ::"r"(address + 24),
          "r"(value)
          : "memory");
    }
    const unsigned scale = NvMode == 2 ? 0x403c3438
                           : Compact   ? 0x7f807d7f
                                       : 0x7f7f7f7f;
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x4.b32 [%0],{%1,%1,%1,%1};" ::"r"(
            address + 16),
        "r"(scale)
        : "memory");
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x4.b32 [%0],{%1,%1,%1,%1};" ::"r"(
            address + 20),
        "r"(scale)
        : "memory");
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    __syncthreads();
  }
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if (t == Issuer) {
    // Canonical interleaved K-major, 16-byte atoms, eight rows per atom.
    const unsigned long long ad = ((unsigned)__cvta_generic_to_shared(a) >> 4) |
                                  (8ull << 16) | (16ull << 32) | (1ull << 46);
    const unsigned long long bd = ((unsigned)__cvta_generic_to_shared(b) >> 4) |
                                  (8ull << 16) | (16ull << 32) | (1ull << 46);
    if constexpr (Compact) {
      const unsigned id = Compact == 2 ? 2 : 0;
      const unsigned desc = (1u << 27) | (unsigned(NvMode != 2) << 23) |
                            (1u << 17) | (1u << 7) | (1u << 10) | (id << 29) |
                            (id << 4);
#define COMPACT_MMA(A, C, V, KIND, SUFFIX)                                    \
  asm volatile(                                                               \
      "{ .reg .pred p; mov.pred p,0; "                                        \
      "tcgen05.mma.cta_group::1.kind::" KIND ".block_scale" SUFFIX " [%0]," A \
      ",%2,%3,[%4],[%5],p; mov.pred p,1; "                                    \
      "tcgen05.mma.cta_group::1.kind::" KIND ".block_scale" SUFFIX " [%0]," A \
      ",%2,%3,[%4],[%5],p; }" ::"r"(tmem),                                    \
      C(V), "l"(bd), "r"(desc), "r"(tmem + 16), "r"(tmem + 20)                \
      : "memory")
#define COMPACT_SOURCE(KIND, SUFFIX)                   \
  if constexpr (TmemA) {                               \
    COMPACT_MMA("[%1]", "r", tmem + 24, KIND, SUFFIX); \
  } else {                                             \
    COMPACT_MMA("%1", "l", ad, KIND, SUFFIX);          \
  }
      if constexpr (NvMode == 1 || NvMode == 2) {
        COMPACT_SOURCE("mxf4nvf4", ".block16");
      } else if constexpr (NvMode == 3) {
        COMPACT_SOURCE("mxf4nvf4", ".block32");
      } else if constexpr (ScaleSyntax == 1) {
        COMPACT_SOURCE("mxf4", "");
      } else if constexpr (ScaleSyntax == 2) {
        COMPACT_SOURCE("mxf4", ".scale_vec::2X");
      } else {
        COMPACT_SOURCE("mxf4", ".block32");
      }

#undef COMPACT_SOURCE
#undef COMPACT_MMA
    } else if constexpr (Mixed) {
      const unsigned desc = (1u << 27) | (1u << 23) | (1u << 17) | (5u << 7);
#define MIXED_MMA(SUFFIX)                                          \
  asm volatile(                                                    \
      "{ .reg .pred p; mov.pred p,0; "                             \
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale" SUFFIX \
      " [%0],%1,%2,%3,[%4],[%5],p; }" ::"r"(tmem),                 \
      "l"(ad), "l"(bd), "r"(desc), "r"(tmem + 16), "r"(tmem + 20)  \
      : "memory")
      if constexpr (ScaleSyntax == 1) {
        MIXED_MMA(".block32");
      } else if constexpr (ScaleSyntax == 2) {
        MIXED_MMA(".scale_vec::1X");
      } else {
        MIXED_MMA("");
      }
#undef MIXED_MMA
    } else {
      const unsigned desc = (8u << 24) | (1u << 17) | 0x10;
      asm volatile(
          "{ .reg .pred p; mov.pred p,0; tcgen05.mma.cta_group::1.kind::f16 "
          "[%0],%1,%2,%3,p; }" ::"r"(tmem),
          "l"(ad), "l"(bd), "r"(desc)
          : "memory");
    }
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(ba)
        : "memory");
  }
  asm volatile(
      "{ .reg .pred p; wait: mbarrier.try_wait.parity.shared::cta.b64 "
      "p,[%0],0; @!p bra wait; }" ::"r"(ba)
      : "memory");
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  unsigned v[8];
  const unsigned address = tmem + ((t / 32) << 21);
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]),
        "=r"(v[6]), "=r"(v[7])
      : "r"(address));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  for (unsigned i = 0; i < 8; ++i) out[t * 8 + i] = __uint_as_float(v[i]);
  __syncthreads();
  if (t < 32) {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::
                     : "memory");
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,32;" ::"r"(tmem)
        : "memory");
  }
}
}  // namespace
TEST(Tcgen05Mma, SharedOperandsCommitAndWarpPartitionLoad) {
  float *device = nullptr;
  std::vector<float> result(128 * 8);
  ASSERT_EQ(cudaMalloc(&device, result.size() * sizeof(float)), cudaSuccess);
  mma_commit<false><<<1, 128>>>(device);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(result.data(), device, result.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (unsigned i = 0; i < result.size(); ++i)
    ASSERT_EQ(result[i], -32.0f) << i;
  ASSERT_EQ(cudaFree(device), cudaSuccess);
}
TEST(Tcgen05Mma, NonzeroIssuingLane) {
  float *device = nullptr;
  std::vector<float> result(128 * 8);
  ASSERT_EQ(cudaMalloc(&device, result.size() * sizeof(float)), cudaSuccess);
  mma_commit<false, 0, 7><<<1, 128>>>(device);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(result.data(), device, result.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (unsigned i = 0; i < result.size(); ++i)
    ASSERT_EQ(result[i], -32.0f) << i;
  ASSERT_EQ(cudaFree(device), cudaSuccess);
}
TEST(Tcgen05Mma, BlockScaledFp4Fp8ThroughSharedBackend) {
  float *device = nullptr;
  std::vector<float> result(128 * 8);
  ASSERT_EQ(cudaMalloc(&device, result.size() * sizeof(float)), cudaSuccess);
  mma_commit<true><<<1, 128>>>(device);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(result.data(), device, result.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (unsigned i = 0; i < result.size(); ++i) ASSERT_EQ(result[i], 32.0f) << i;
  ASSERT_EQ(cudaFree(device), cudaSuccess);
}

TEST(Tcgen05Mma, CompactFp4Block32ScaleSelectorsAndAccumulate) {
  float *device = nullptr;
  std::vector<float> result(128 * 8);
  ASSERT_EQ(cudaMalloc(&device, result.size() * sizeof(float)), cudaSuccess);
  for (unsigned id : {0u, 2u}) {
    if (id == 0)
      mma_commit<true, 1><<<1, 128>>>(device);
    else
      mma_commit<true, 2><<<1, 128>>>(device);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(result.data(), device, result.size() * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    // A=1, B=2. Per-32 scales are {1, 1/4} or {2, 1}; two accumulated MMAs.
    for (unsigned i = 0; i < result.size(); ++i)
      ASSERT_EQ(result[i], id ? 640.0f : 136.0f) << id << ':' << i;
  }
  ASSERT_EQ(cudaFree(device), cudaSuccess);
}

namespace {
template <unsigned Compact, unsigned Syntax>
void check_scale_alias(float *device) {
  mma_commit<true, Compact, 0, Syntax><<<1, 128>>>(device);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<float> out(128 * 8);
  ASSERT_EQ(
      cudaMemcpy(out.data(), device, out.size() * 4, cudaMemcpyDeviceToHost),
      cudaSuccess);
  const float expected = Compact == 2 ? 640.0f : Compact == 1 ? 136.0f : 32.0f;
  for (unsigned i = 0; i < out.size(); ++i)
    EXPECT_EQ(out[i], expected) << Compact << ':' << Syntax << ':' << i;
}
TEST(Tcgen05Mma, CompactFp4ScaleSyntaxAliases) {
  float *device;
  ASSERT_EQ(cudaMalloc(&device, 128 * 8 * 4), cudaSuccess);
  check_scale_alias<1, 1>(device);
  check_scale_alias<1, 2>(device);
  check_scale_alias<2, 1>(device);
  check_scale_alias<2, 2>(device);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
}
TEST(Tcgen05Mma, MixedScaleSyntaxAliases) {
  float *device;
  ASSERT_EQ(cudaMalloc(&device, 128 * 8 * 4), cudaSuccess);
  check_scale_alias<0, 1>(device);
  check_scale_alias<0, 2>(device);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
}
}  // namespace

namespace {
template <unsigned M, bool Sparse = false, bool SharedA = false, bool Selector = false>
__global__ void tf32_tmem_mma(float *out) {
  constexpr unsigned K = Sparse ? 16 : 8;
  __shared__ __align__(16) float b[8 * K], a[M * 8];
  __shared__ __align__(8) unsigned long long barrier;
  __shared__ unsigned tmem;
  const unsigned t = threadIdx.x, warp = t / 32, lane = t % 32;
  for (unsigned i = t; i < 8 * K; i += 128) {
    unsigned col = i / K, k = i % K;
    b[col * 4 + (k / 4) * 32 + k % 4] = float(int(col) - int(k));
  }
  if constexpr (SharedA)
    for (unsigned i = t; i < M * 8; i += 128) {
      const unsigned r = i / 8, k = i % 8;
      a[(r / 8) * 64 + r % 8 * 4 + k / 4 * 32 + k % 4] = float(r + k + 1);
    }
  unsigned bar = (unsigned)__cvta_generic_to_shared(&barrier);
  if (!t)
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(bar) : "memory");
  if (t < 32)
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],32;" ::
            "r"((unsigned)__cvta_generic_to_shared(&tmem))
        : "memory");
  __syncthreads();
  // All four warps deliberately use the same TMEM base, as real mHC does.
  unsigned address = tmem, row = M == 64 ? warp * 16 + lane : t;
  unsigned values[8];
  for (unsigned k = 0; k < 8; ++k)
    values[k] = __float_as_uint(float(row + k + 1)) | 0x123u;
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x8.b32 [%0],{%1,%2,%3,%4,%5,%6,%7,%8};" ::
          "r"(address + 16),
      "r"(values[0]), "r"(values[1]), "r"(values[2]), "r"(values[3]),
      "r"(values[4]), "r"(values[5]), "r"(values[6]), "r"(values[7])
      : "memory");
  if constexpr (Sparse) {
    for (unsigned word = 0; word < 2; ++word) {
      unsigned packed = 0;
      for (unsigned nibble = 0; nibble < 8; ++nibble) {
        const unsigned physical = t / 16 * 16 + t % 8 + nibble / 4 * 8;
        const unsigned chunk = t % 16 / 8 * 4 + nibble % 4;
        if (word == unsigned(Selector))
          packed |= ((physical + chunk) % 2 ? 14u : 4u) << (nibble * 4);
      }
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::
          "r"(tmem + 24 + word), "r"(packed) : "memory");
    }
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  for (unsigned round = 0; round < 2; ++round) {
    if (!t) {
      const unsigned long long bd =
          ((unsigned)__cvta_generic_to_shared(b) >> 4) | (8ull << 16) |
          (16ull << 32) | (1ull << 46);
      const unsigned idesc =
          ((M / 16) << 24) | (1u << 17) | 0x10 | (2u << 7) | (2u << 10) | (Sparse ? 4u | unsigned(Selector) : 0u);
      if constexpr (Sparse) {
        const unsigned long long ad = ((unsigned)__cvta_generic_to_shared(a) >> 4) |
            (8ull << 16) | (16ull << 32) | (1ull << 46);
#define SPARSE_TF32(A, C, V) \
        asm volatile( \
          "{ .reg .pred p; setp.ne.u32 p,%4,0; " \
          "tcgen05.mma.sp.cta_group::1.kind::tf32 [%0]," A \
          ",%2,[%5],%3,p; }" :: "r"(tmem), C(V), "l"(bd), "r"(idesc), \
          "r"(round), "r"(tmem + 24) : "memory")
        if constexpr (SharedA) { SPARSE_TF32("%1", "l", ad); }
        else { SPARSE_TF32("[%1]", "r", tmem + 16); }
#undef SPARSE_TF32
      } else {
      asm volatile(
          "{ .reg .pred p; setp.ne.u32 p,%4,0; "
          "tcgen05.mma.cta_group::1.kind::tf32 [%0],[%1],%2,%3,p; }" ::"r"(
              tmem),
          "r"(tmem + 16), "l"(bd), "r"(idesc), "r"(round)
          : "memory");
      }
      asm volatile(
          "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(
              bar)
          : "memory");
    }
    asm volatile(
        "{ .reg .pred p; wait: mbarrier.try_wait.parity.shared::cta.b64 "
        "p,[%0],%1; @!p bra wait; }" ::"r"(bar),
        "r"(round)
        : "memory");
    __syncthreads();
  }
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
      : "=r"(values[0]), "=r"(values[1]), "=r"(values[2]), "=r"(values[3]),
        "=r"(values[4]), "=r"(values[5]), "=r"(values[6]), "=r"(values[7])
      : "r"(address));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  if (M == 128 || lane < 16)
    for (unsigned col = 0; col < 8; ++col)
      out[row * 8 + col] = __uint_as_float(values[col]);
  __syncthreads();
  if (t < 32) {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::
                     : "memory");
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,32;" ::"r"(tmem)
        : "memory");
  }
}
TEST(Tcgen05Mma, Tf32TmemOperandsAndPartitionLayout) {
  float *dst = nullptr;
  ASSERT_EQ(cudaMalloc(&dst, 128 * 8 * 4), cudaSuccess);
  for (unsigned m : {64u, 128u}) {
    if (m == 64)
      tf32_tmem_mma<64><<<1, 128>>>(dst);
    else
      tf32_tmem_mma<128><<<1, 128>>>(dst);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<float> out(m * 8);
    ASSERT_EQ(
        cudaMemcpy(out.data(), dst, out.size() * 4, cudaMemcpyDeviceToHost),
        cudaSuccess);
    for (unsigned row = 0; row < m; ++row)
      for (unsigned col = 0; col < 8; ++col) {
        float expected = 0;
        for (unsigned k = 0; k < 8; ++k)
          expected += float(row + k + 1) * float(int(col) - int(k));
        EXPECT_EQ(out[row * 8 + col], 2 * expected)
            << m << "," << row << "," << col;
      }
  }
  ASSERT_EQ(cudaFree(dst), cudaSuccess);
}

template <unsigned M, bool SharedA, bool Selector>
void check_sparse_tf32_single() {
  float *dst = nullptr;
  ASSERT_EQ(cudaMalloc(&dst, M * 8 * 4), cudaSuccess);
  tf32_tmem_mma<M, true, SharedA, Selector><<<1, 128>>>(dst);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<float> out(M * 8);
  ASSERT_EQ(cudaMemcpy(out.data(), dst, out.size() * 4, cudaMemcpyDeviceToHost), cudaSuccess);
  for (unsigned r = 0; r < M; ++r)
    for (unsigned c = 0; c < 8; ++c) {
      const unsigned physical = M == 64 ? r / 16 * 32 + r % 16 : r;
      float expected = 0;
      for (unsigned k = 0; k < 8; ++k) {
        const unsigned bk = 2 * k + (physical + k) % 2;
        expected += float(r + k + 1) * float(int(c) - int(bk));
      }
      ASSERT_EQ(out[r * 8 + c], 2 * expected) << r << ':' << c;
    }
  ASSERT_EQ(cudaFree(dst), cudaSuccess);
}
TEST(Tcgen05SparseHalfMma, Tf32SingleSharedSelectors) {
  check_sparse_tf32_single<64, true, false>();
  check_sparse_tf32_single<128, true, true>();
}
TEST(Tcgen05SparseHalfMma, Tf32SingleTmemSelectors) {
  check_sparse_tf32_single<64, false, true>();
  check_sparse_tf32_single<128, false, false>();
}

}  // namespace

namespace {
template <unsigned Mode, bool TmemA = false>
void check_nvfp4_single() {
  float *device = nullptr;
  std::vector<float> result(128 * 8);
  ASSERT_EQ(cudaMalloc(&device, result.size() * 4), cudaSuccess);
  mma_commit<true, 1, 0, 0, Mode, TmemA><<<1, 128>>>(device);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(result.data(), device, result.size() * 4,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  // A=1, B=2, two MMAs; each block16 contributes 64 * scale^2.
  const float expected = Mode == 1 ? 388.0f : Mode == 2 ? 500.0f : 136.0f;
  for (unsigned i = 0; i < result.size(); ++i)
    ASSERT_EQ(result[i], expected) << i;
  EXPECT_EQ(cudaFree(device), cudaSuccess);
}
TEST(Tcgen05Nvfp4, SingleUE8M0Block16) {
  check_nvfp4_single<1>();
  check_nvfp4_single<1, true>();
}
TEST(Tcgen05Nvfp4, SingleUE4M3Block16) {
  check_nvfp4_single<2>();
  check_nvfp4_single<2, true>();
}
TEST(Tcgen05Nvfp4, SingleUE8M0Block32) {
  check_nvfp4_single<3>();
  check_nvfp4_single<3, true>();
}
}  // namespace
