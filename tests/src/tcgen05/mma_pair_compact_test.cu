#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <vector>

namespace {
// Compact K64 uses 32 bytes per row, with no per-16-element shared padding.
// Peer CTAs own separate M/N partitions. SFB is CTA-local; folded M128
// uses an N/2 scale prefix.
template <unsigned M, unsigned N, unsigned Selector, bool TmemA = false,
          unsigned NvMode = 0>
__global__ __cluster_dims__(2, 1, 1) void compact_pair(float *out) {
  constexpr unsigned Allocation = NvMode ? 512 : 256;
  constexpr unsigned ABase = NvMode ? 256 : 64;
  constexpr unsigned SfaBase = NvMode ? 384 : 128;
  constexpr unsigned SfbBase = SfaBase + 4;
  __shared__ __align__(16) unsigned a[M / 2 * 8], b[N / 2 * 8];
  __shared__ __align__(8) unsigned long long barrier;
  __shared__ unsigned tmem;
  const unsigned t = threadIdx.x, rank = blockIdx.x % 2;
  for (unsigned i = t; i < M / 2 * 8; i += 128) {
    const unsigned row = i / 8, word = i % 8;
    const unsigned nibble =
        (word < 4 ? 2 : 4) | ((row + blockIdx.x / 2) % 2 ? 8 : 0);
    a[(row / 8) * 64 + (word / 4) * 32 + (row % 8) * 4 + word % 4] =
        nibble * 0x11111111u;
  }
  for (unsigned i = t; i < N / 2 * 8; i += 128) {
    const unsigned row = i / 8, word = i % 8;
    const unsigned nibble = 2 + 2 * rank + (word < 4 ? 0 : 2);
    b[(row / 8) * 64 + (word / 4) * 32 + (row % 8) * 4 + word % 4] =
        nibble * 0x11111111u;
  }
  const unsigned bp = (unsigned)__cvta_generic_to_shared(&barrier);
  if (!t)
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(bp) : "memory");
  if (t < 32)
    asm volatile(
        "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0],%1;" ::
            "r"((unsigned)__cvta_generic_to_shared(&tmem)),
        "n"(Allocation)
        : "memory");
  __syncthreads();
  if constexpr (TmemA) {
    for (unsigned col = 0; col < 8; ++col) {
      const unsigned nibble =
          (col < 4 ? 2 : 4) |
          ((t + blockIdx.x / 2 + (M == 128 ? t / 64 : 0)) % 2 ? 8 : 0);
      const unsigned word = nibble * 0x11111111u;
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::"r"(
                       tmem + ABase + col),
                   "r"(word)
                   : "memory");
    }
  }
  for (unsigned col = 0; col < (N > 128 ? N / 32 : 4); ++col) {
    const unsigned logical_row = t % 32 + col * 32;
    const unsigned half = logical_row >= N / 2;
    const unsigned sa = NvMode == 2 ? 0x38303c38u + rank * 0x08080808u
                                    : 0x7f7e807fu + rank * 0x01010101u;
    const unsigned sb = NvMode == 2 ? 0x38403438u + half * 0x08080808u
                                    : 0x7f807d7fu + half * 0x01010101u;
    if (col < 4)
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::"r"(
                       tmem + SfaBase + col),
                   "r"(sa)
                   : "memory");
    asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::"r"(
                     tmem + SfbBase + col),
                 "r"(sb)
                 : "memory");
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile(
      "barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::
          : "memory");
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  if (t == 5 && !rank) {
    const unsigned long long ad = ((unsigned)__cvta_generic_to_shared(a) >> 4) |
                                  (8ull << 16) | (16ull << 32) | (1ull << 46);
    const unsigned long long bd = ((unsigned)__cvta_generic_to_shared(b) >> 4) |
                                  (8ull << 16) | (16ull << 32) | (1ull << 46);
    const unsigned desc = ((M / 128) << 27) | ((N / 8) << 17) |
                          (unsigned(NvMode != 2) << 23) | (1u << 7) |
                          (1u << 10) | (Selector << 29) | (Selector << 4);
#define COMPACT_PAIR_MMA(A, C, V, KIND, BLOCK, ALIAS)                         \
  asm volatile(                                                               \
      "{ .reg .pred p; mov.pred p,0; "                                        \
      "tcgen05.mma.cta_group::2.kind::" KIND ".block_scale." BLOCK " [%0]," A \
      ",%2,%3,[%4],[%5],p; "                                                  \
      "mov.pred p,1; "                                                        \
      "tcgen05.mma.cta_group::2.kind::" KIND ".block_scale." ALIAS " [%0]," A \
      ",%2,%3,[%4],[%5],p; }" ::"r"(tmem),                                    \
      C(V), "l"(bd), "r"(desc), "r"(tmem + SfaBase), "r"(tmem + SfbBase)      \
      : "memory")
#define COMPACT_PAIR_SOURCE(KIND, BLOCK, ALIAS)                      \
  if constexpr (TmemA) {                                             \
    COMPACT_PAIR_MMA("[%1]", "r", tmem + ABase, KIND, BLOCK, ALIAS); \
  } else {                                                           \
    COMPACT_PAIR_MMA("%1", "l", ad, KIND, BLOCK, ALIAS);             \
  }
    if constexpr (NvMode == 1 || NvMode == 2) {
      COMPACT_PAIR_SOURCE("mxf4nvf4", "block16", "scale_vec::4X");
    } else if constexpr (NvMode == 3) {
      COMPACT_PAIR_SOURCE("mxf4nvf4", "block32", "scale_vec::2X");
    } else {
      COMPACT_PAIR_SOURCE("mxf4", "block32", "scale_vec::2X");
    }
#undef COMPACT_PAIR_SOURCE
#undef COMPACT_PAIR_MMA
    asm volatile(
        "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster."
        "multicast::cluster.b64 [%0],%1;" ::"r"(bp),
        "h"((unsigned short)3)
        : "memory");
  }
  asm volatile(
      "{ .reg .pred p; wait: mbarrier.try_wait.parity.shared::cta.b64 "
      "p,[%0],0; @!p bra wait; }" ::"r"(bp)
      : "memory");
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  for (unsigned col = 0; col < (M == 128 ? N / 2 : N); ++col) {
    unsigned value;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0},[%1];"
                 : "=r"(value)
                 : "r"(tmem + col));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    const unsigned row = blockIdx.x * (M / 2) + (M == 128 ? t % 64 : t);
    out[row * N + (M == 128 ? t / 64 * (N / 2) : 0) + col] =
        __uint_as_float(value);
  }
  __syncthreads();
  asm volatile(
      "barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::
          : "memory");
  if (t < 32) {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::
                     : "memory");
    asm volatile(
        "tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0,%1;" ::"r"(tmem),
        "n"(Allocation)
        : "memory");
  }
}
template <unsigned M, unsigned N, unsigned Selector, bool TmemA = false,
          unsigned NvMode = 0>
void check_compact_pair() {
  float *dst;
  ASSERT_EQ(cudaMalloc(&dst, 2 * M * N * 4), cudaSuccess);
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(4, 1, 1);
  cfg.blockDim = dim3(128, 1, 1);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {2, 1, 1};
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  ASSERT_EQ(cudaLaunchKernelEx(
                &cfg, compact_pair<M, N, Selector, TmemA, NvMode>, dst),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<float> values(2 * M * N);
  ASSERT_EQ(
      cudaMemcpy(values.data(), dst, values.size() * 4, cudaMemcpyDeviceToHost),
      cudaSuccess);
  for (unsigned row = 0; row < 2 * M; ++row)
    for (unsigned col = 0; col < N; ++col) {
      const unsigned arank = row / (M / 2) % 2, brank = col / (N / 2);
      // Two K32 blocks, independent UE8M0 scales, then two accumulated MMAs.
      const float sign =
          (row + row / M + (TmemA && M == 128 ? brank : 0)) % 2 ? -1.0f : 1.0f;
      float expected = 64.0f * (Selector ? 5 : 3) * (brank + 1) *
                       (1u << (arank + (M == 128 ? 0 : brank))) * sign;
      if constexpr (NvMode == 1 || NvMode == 2) {
        const float sa[4] = {1, NvMode == 2 ? 1.5f : 2, 0.5f, 1};
        const float sb[4] = {1, NvMode == 2 ? 0.75f : 0.25f, 2, 1};
        expected = 0;
        for (unsigned block = 0; block < 4; ++block)
          expected += 32.0f * (block < 2 ? 1 : 2) * (brank + 1) *
                      (block < 2 ? 1 : 2) * sa[block] * sb[block];
        expected *= (1u << (arank + (M == 128 ? 0 : brank))) * sign;
      }
      ASSERT_EQ(values[row * N + col], expected)
          << M << ':' << N << ':' << row << ':' << col;
    }
  EXPECT_EQ(cudaFree(dst), cudaSuccess);
}
TEST(Tcgen05ScaledPair, CompactFp4FoldedAndFullLayouts) {
  check_compact_pair<128, 16, 0>();
  check_compact_pair<256, 32, 0>();
}
TEST(Tcgen05ScaledPair, CompactFp4NonzeroScaleSelectors) {
  check_compact_pair<128, 64, 2>();
  check_compact_pair<256, 64, 2>();
}
TEST(Tcgen05ScaledPair, CompactFp4TmemFoldedAndFullLayouts) {
  check_compact_pair<128, 32, 0, true>();
  check_compact_pair<256, 32, 0, true>();
}
TEST(Tcgen05ScaledPair, CompactFp4TmemNonzeroScaleSelectors) {
  check_compact_pair<128, 64, 2, true>();
  check_compact_pair<256, 64, 2, true>();
}
}  // namespace

TEST(Tcgen05Nvfp4Pair, SharedBlock16BothScaleTypes) {
  check_compact_pair<128, 64, 0, false, 2>();
  check_compact_pair<256, 32, 0, false, 1>();
}
TEST(Tcgen05Nvfp4Pair, TmemBlock16BothScaleTypes) {
  check_compact_pair<128, 32, 0, true, 1>();
  check_compact_pair<256, 64, 0, true, 2>();
}
TEST(Tcgen05Nvfp4Pair, Block32AliasesAndNonzeroSelectors) {
  check_compact_pair<128, 32, 2, false, 3>();
  check_compact_pair<256, 64, 2, true, 3>();
}

TEST(Tcgen05Nvfp4Pair, MaximumNFullAndFoldedLayouts) {
  check_compact_pair<256, 256, 0, false, 2>();
  check_compact_pair<128, 256, 0, true, 1>();
}
