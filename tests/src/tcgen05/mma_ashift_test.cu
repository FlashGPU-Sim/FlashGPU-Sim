#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <cstring>
#include <vector>
#include "mma_a_test_format.h"
#include "mma_test_layout.h"
#include "raw_dump.h"

namespace {
// The fused path is an explicit native qualification probe: original-A MMA,
// row movement (including all four boundaries), then a second MMA reading A.
// It records every raw A word, so a different native boundary/order is visible.
template <unsigned Kind, unsigned G, unsigned M, bool Sparse, bool LastUse>
__global__ __cluster_dims__(G, 1, 1) void fused_shift(unsigned *out) {
  using F = Format<Kind>;
  constexpr unsigned N = 32, LM = M / G, LN = N / G,
                     K = F::K * (Sparse ? 2 : 1);
  constexpr bool Fold = G == 2 && M == 128 && !Sparse;
  constexpr unsigned PN = Fold ? N / 2 : N;
  using B = MmaTestLayout<0, false, LN, K, F::Bytes>;
  __shared__ __align__(128) unsigned char b[B::Storage];
  __shared__ unsigned base;
  __shared__ __align__(8) unsigned long long barrier;
  const unsigned t = threadIdx.x, rank = blockIdx.x % G,
                 bp = __cvta_generic_to_shared(&barrier);
  for (unsigned i = t; i < LN * K; i += 128) {
    const unsigned value = F::bits(1 + (i / K % 2));
    auto *ptr = b + B::offset(i / K, i % K);
    if constexpr (F::Bytes == 4)
      *reinterpret_cast<unsigned *>(ptr) = value;
    else if constexpr (F::Bytes == 2)
      *reinterpret_cast<unsigned short *>(ptr) = value;
    else
      *ptr = value;
  }
  if (!t)
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(bp) : "memory");
#define GROUP(ONE, TWO)   \
  if constexpr (G == 1) { \
    ONE;                  \
  } else {                \
    TWO;                  \
  }
  if (t < 32) {
    const unsigned addr = __cvta_generic_to_shared(&base);
    GROUP(asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta."
                       "b32 [%0],512;" ::"r"(addr) : "memory"),
          asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta."
                       "b32 [%0],512;" ::"r"(addr) : "memory"))
  }
  __syncthreads();
  unsigned packed = 0;
  for (unsigned j = 0; j < 4 / F::Bytes; ++j)
    packed |= F::bits(1 + ((t / 8 + rank) & 1)) << (j * F::Bytes * 8);
  for (unsigned word = 0; word < 8; ++word)
    asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::"r"(
                     base + 256 + word),
                 "r"(packed)
                 : "memory");
  if constexpr (Sparse)
    for (unsigned word = 0; word < 2; ++word)
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::"r"(
                       base + 280 + word),
                   "r"(0x44444444u)
                   : "memory");
  asm volatile(
      "tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;" ::
          : "memory");
  __syncthreads();
  asm volatile(
      "fence.proxy.async.shared::cta; barrier.cluster.arrive.aligned; "
      "barrier.cluster.wait.aligned; tcgen05.fence::after_thread_sync;" ::
          : "memory");
  for (unsigned round = 0; round < (LastUse ? 3u : 2u); ++round) {
    if (t == 3 && !rank) {
      const unsigned long long bd =
          (__cvta_generic_to_shared(b) >> 4) | (uint64_t(B::Lbo / 16) << 16) |
          (uint64_t(B::Sbo / 16) << 32) | (1ull << 46);
      constexpr unsigned Type = Kind <= 2 ? Kind : Kind == 4 ? 1 : 0;
      const unsigned desc = (M / 16 << 24) | (N / 8 << 17) | (Type << 7) |
                            (Type << 10) | (Kind == 4 ? 2u << 4 : 1u << 4) |
                            (Sparse ? 4u : 0u);
#define OP(GR, SP, TYPE, MOD, META)                                      \
  asm volatile("{ .reg .pred p; mov.pred p,0; tcgen05.mma." SP           \
               "cta_group::" GR ".kind::" TYPE MOD " [%0],[%1],%2," META \
               "%3,p; }" ::"r"(base),                                    \
               "r"(base + 256), "l"(bd), "r"(desc), "r"(base + 280)      \
               : "memory")
#define SPARSITY(GR, TYPE, MOD)        \
  if constexpr (Sparse) {              \
    OP(GR, "sp.", TYPE, MOD, "[%4],"); \
  } else {                             \
    OP(GR, "", TYPE, MOD, "");         \
  }
#define TYPE(GR, MOD)               \
  if constexpr (Kind < 2) {         \
    SPARSITY(GR, "f16", MOD)        \
  } else if constexpr (Kind == 2) { \
    SPARSITY(GR, "tf32", MOD)       \
  } else if constexpr (Kind == 3) { \
    SPARSITY(GR, "f8f6f4", MOD)     \
  } else {                          \
    SPARSITY(GR, "i8", MOD)         \
  }
#define ISSUE(MOD)        \
  if constexpr (G == 1) { \
    TYPE("1", MOD)        \
  } else {                \
    TYPE("2", MOD)        \
  }
      if (LastUse && !round) {
        ISSUE(".collector::a::fill")
      } else if (round == unsigned(LastUse)) {
        if constexpr (LastUse) {
          ISSUE(".ashift.collector::a::lastuse")
        } else {
          ISSUE(".ashift")
        }
      } else {
        ISSUE("")
      }
#undef ISSUE
#undef TYPE
#undef SPARSITY
#undef OP
      GROUP(asm volatile(
                "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::
                    "r"(bp) : "memory"),
            asm volatile(
                "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::"
                "cluster.multicast::cluster.b64 [%0],%1;" ::"r"(bp),
                "h"((unsigned short)3) : "memory"))
    }
    asm volatile(
        "{ .reg .pred p; retry: mbarrier.try_wait.parity.shared::cta.b64 "
        "p,[%0],%1; @!p bra retry; }" ::"r"(bp),
        "r"(round & 1)
        : "memory");
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    for (unsigned col = 0; col < PN; ++col) {
      unsigned value;
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0},[%1];"
                   : "=r"(value)
                   : "r"(base + col));
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      const unsigned row = Fold ? t % LM : LM == 64 ? t / 32 * 16 + t % 16 : t;
      if (round >= unsigned(LastUse) && (Fold || LM == 128 || t % 32 < 16))
        out[((round - unsigned(LastUse)) * M + rank * LM + row) * N +
            (Fold ? t / LM * PN : 0) + col] = value;
    }
    if (round == unsigned(LastUse))
      for (unsigned word = 0; word < 8; ++word) {
        unsigned value;
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0},[%1];"
                     : "=r"(value)
                     : "r"(base + 256 + word));
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        out[2 * M * N + (rank * 128 + t) * 8 + word] = value;
      }
    __syncthreads();
    asm volatile(
        "barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::
            : "memory");
  }
  if (t < 32) {
    GROUP(
        asm volatile(
            "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,512; "
            "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::"r"(
                base) : "memory"),
        asm volatile(
            "tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0,512; "
            "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::"r"(
                base) : "memory"))
  }
#undef GROUP
}
template <unsigned Kind, unsigned G, unsigned M, bool Sparse = false,
          bool LastUse = false>
void check() {
  using F = Format<Kind>;
  constexpr unsigned N = 32, LM = M / G, Words = 2 * M * N + G * 128 * 8;
  constexpr bool Fold = G == 2 && M == 128 && !Sparse;
  unsigned *dst;
  ASSERT_EQ(cudaMalloc(&dst, Words * 4), cudaSuccess);
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(G, 1, 1);
  cfg.blockDim = dim3(128, 1, 1);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {G, 1, 1};
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  ASSERT_EQ(
      cudaLaunchKernelEx(&cfg, fused_shift<Kind, G, M, Sparse, LastUse>, dst),
      cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<unsigned> out(Words);
  ASSERT_EQ(cudaMemcpy(out.data(), dst, Words * 4, cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_TRUE(tcgen05_dump_raw(
      "ashift-kind" + std::to_string(Kind) + "-g" + std::to_string(G) + "-m" +
          std::to_string(M) + "-sparse" + std::to_string(Sparse) + "-lastuse" +
          std::to_string(LastUse),
      out));
  for (unsigned rank = 0; rank < G; ++rank)
    for (unsigned row = 0; row < 128; ++row) {
      unsigned next = row % 32 == 31 ? row : row + 1, packed = 0;
      for (unsigned j = 0; j < 4 / F::Bytes; ++j)
        packed |= F::bits(1 + ((next / 8 + rank) & 1)) << (j * F::Bytes * 8);
      for (unsigned word = 0; word < 8; ++word)
        ASSERT_EQ(out[2 * M * N + (rank * 128 + row) * 8 + word], packed)
            << "A row " << row << " word " << word;
    }
  for (unsigned stage = 0; stage < 2; ++stage)
    for (unsigned row = 0; row < M; ++row)
      for (unsigned col = 0; col < N; ++col) {
        unsigned physical = Fold       ? row % LM + col / (N / 2) * LM
                            : LM == 64 ? (row % LM) / 16 * 32 + row % 16
                                       : row % LM;
        if (stage && physical % 32 != 31) ++physical;
        const float expected =
            F::K * (1 + ((physical / 8 + row / LM) & 1)) * (1 + col % 2);
        const unsigned value = out[(stage * M + row) * N + col];
        float result;
        if constexpr (Kind == 4)
          result = float(int(value));
        else
          std::memcpy(&result, &value, 4);
        ASSERT_EQ(result, expected) << stage << ':' << row << ':' << col;
      }
  EXPECT_EQ(cudaFree(dst), cudaSuccess);
}
TEST(Tcgen05AShift, DenseDatatypesAndGroupLayouts) {
  check<0, 1, 128>();
  check<1, 2, 128>();
  check<2, 2, 256>();
  check<3, 1, 128>();
  check<4, 2, 256>();
}
TEST(Tcgen05AShift, LastuseAndSparseDatatypes) {
  check<0, 1, 128, false, true>();
  check<1, 2, 256, true, true>();
  check<2, 1, 128, true, true>();
  // B200 Layout C (sparse M128/CTA2) traps with ashift. M256 is measured.
  check<3, 2, 256, true, true>();
  check<4, 1, 128, true>();
}
}  // namespace
