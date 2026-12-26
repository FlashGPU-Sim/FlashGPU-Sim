#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <vector>
#include "mma_a_test_format.h"
#include "mma_test_layout.h"

namespace {
__host__ __device__ unsigned a_value(unsigned row, unsigned k, unsigned rank) {
  return 1 + ((row / 8 + k + rank) & 1);
}
__host__ __device__ unsigned b_value(unsigned col, unsigned k, unsigned round) {
  return 1 + ((col / 8 + k / 2 + k + round) & 1);
}
template <unsigned Kind, unsigned G, unsigned M, bool TA, bool Sparse,
          bool Transpose = false>
__global__ __cluster_dims__(G, 1, 1) void a_collect(float *out) {
  using F = Format<Kind>;
  constexpr unsigned N = 32, LM = M / G, LN = N / G, AK = F::K;
  constexpr unsigned K = AK * (Sparse ? 2 : 1), Width = F::Compact ? 2 : 1;
  constexpr bool Fold = G == 2 && M == 128 && !Sparse;
  constexpr unsigned PN = Fold ? N / 2 : N;
  static_assert(!TA || !Transpose);
  using A = MmaTestLayout<0, Transpose, LM, AK / Width, F::Bytes>;
  using B = MmaTestLayout<0, false, LN, K / Width, F::Bytes>;
  __shared__ __align__(128) unsigned char a[A::Storage], b[B::Storage];
  __shared__ unsigned base;
  __shared__ __align__(8) unsigned long long barrier;
  unsigned t = threadIdx.x, rank = blockIdx.x % G;
  const unsigned bp = __cvta_generic_to_shared(&barrier);
  if (!t)
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(bp) : "memory");
#define GROUP_OP(ONE, TWO) \
  if constexpr (G == 1) {  \
    ONE;                   \
  } else {                 \
    TWO;                   \
  }
  if (t < 32) {
    const unsigned address = __cvta_generic_to_shared(&base);
    GROUP_OP(asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta."
                          "b32 [%0],512;" ::"r"(address) : "memory"),
             asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta."
                          "b32 [%0],512;" ::"r"(address) : "memory"))
  }
  __syncthreads();
  for (unsigned round = 0; round < 4; ++round) {
    for (unsigned i = t; i < LM * AK / Width; i += 128) {
      const unsigned row = i / (AK / Width), k = i % (AK / Width) * Width;
      unsigned bits = 0;
      for (unsigned j = 0; j < Width; ++j)
        bits |= F::bits(round ? 0 : a_value(row, k + j, rank)) << (j * 4);
      auto *ptr = a + A::offset(row, k / Width);
      if constexpr (F::Bytes == 4)
        *reinterpret_cast<unsigned *>(ptr) = bits;
      else if constexpr (F::Bytes == 2)
        *reinterpret_cast<unsigned short *>(ptr) = bits;
      else
        *ptr = bits;
    }
    for (unsigned i = t; i < LN * K / Width; i += 128) {
      const unsigned col = i / (K / Width), k = i % (K / Width) * Width;
      unsigned bits = 0;
      for (unsigned j = 0; j < Width; ++j)
        bits |= F::bits(b_value(rank * LN + col, k + j, round)) << (j * 4);
      auto *ptr = b + B::offset(col, k / Width);
      if constexpr (F::Bytes == 4)
        *reinterpret_cast<unsigned *>(ptr) = bits;
      else if constexpr (F::Bytes == 2)
        *reinterpret_cast<unsigned short *>(ptr) = bits;
      else
        *ptr = bits;
    }
    if constexpr (TA) {
      for (unsigned word = 0; word < 8; ++word) {
        constexpr unsigned PerWord = 4 / F::Bytes * Width;
        unsigned packed = 0;
        for (unsigned j = 0; j < PerWord; ++j)
          packed |= F::bits(round ? 0 : a_value(t, word * PerWord + j, rank))
                    << (j * (32 / PerWord));
        asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::"r"(
                         base + 256 + word),
                     "r"(packed)
                     : "memory");
      }
    }
    if constexpr (Sparse) {
      unsigned packed = (round & 1) ? 0xeeeeeeeeu : 0x44444444u;
      for (unsigned word = 0; word < 2; ++word)
        asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::"r"(
                         base + 280 + word),
                     "r"(packed)
                     : "memory");
    }
    if constexpr (F::Scaled) {
      // SFA changes independently of cached A. It must still be read each MMA.
      const unsigned sa = (round & 1) ? 0x80808080u : 0x7f7f7f7fu;
      const unsigned sb = 0x7f7f7f7fu;
      for (unsigned word = 0; word < 4; ++word) {
        asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::"r"(
                         base + 288 + word),
                     "r"(sa)
                     : "memory");
        asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::"r"(
                         base + 292 + word),
                     "r"(sb)
                     : "memory");
      }
    }
    asm volatile(
        "tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;" ::
            : "memory");
    __syncthreads();
    asm volatile(
        "fence.proxy.async.shared::cta; barrier.cluster.arrive.aligned; "
        "barrier.cluster.wait.aligned; tcgen05.fence::after_thread_sync;" ::
            : "memory");
    if (t == 3 && !rank) {
      const unsigned long long ad =
          (__cvta_generic_to_shared(a) >> 4) | (uint64_t(A::Lbo / 16) << 16) |
          (uint64_t(A::Sbo / 16) << 32) | (1ull << 46);
      const unsigned long long bd =
          (__cvta_generic_to_shared(b) >> 4) | (uint64_t(B::Lbo / 16) << 16) |
          (uint64_t(B::Sbo / 16) << 32) | (1ull << 46);
      constexpr unsigned Type = F::Compact  ? 1
                                : Kind <= 2 ? Kind
                                : Kind == 4 ? 1
                                            : 0;
      const unsigned desc = (M / 16 << 24) | (N / 8 << 17) | (Type << 7) |
                            (Type << 10) |
                            (F::Scaled   ? 1u << 23
                             : Kind == 4 ? 2u << 4
                                         : 1u << 4) |
                            (unsigned(Transpose) << 15) | (Sparse ? 4u : 0u);
#define OP(GR, SP, TYPE, COL, AOP, CON, V, META, SCALES)                     \
  asm volatile("{ .reg .pred p; mov.pred p,0; tcgen05.mma." SP               \
               "cta_group::" GR ".kind::" TYPE ".collector::a::" COL         \
               " [%0]," AOP ",%2," META "%3," SCALES "p; }" ::"r"(base),     \
               CON(V), "l"(bd), "r"(desc), "r"(base + 280), "r"(base + 288), \
               "r"(base + 292)                                               \
               : "memory")
#define SRC(GR, SP, TYPE, COL, META, SCALES)                      \
  if constexpr (TA) {                                             \
    OP(GR, SP, TYPE, COL, "[%1]", "r", base + 256, META, SCALES); \
  } else {                                                        \
    OP(GR, SP, TYPE, COL, "%1", "l", ad, META, SCALES);           \
  }
#define SPARSITY(GR, TYPE, COL, SCALES)        \
  if constexpr (Sparse) {                      \
    SRC(GR, "sp.", TYPE, COL, "[%4],", SCALES) \
  } else {                                     \
    SRC(GR, "", TYPE, COL, "", SCALES)         \
  }
#define TYPE(GR, COL)                                               \
  if constexpr (Kind < 2) {                                         \
    SPARSITY(GR, "f16", COL, "")                                    \
  } else if constexpr (Kind == 2) {                                 \
    SPARSITY(GR, "tf32", COL, "")                                   \
  } else if constexpr (Kind == 3) {                                 \
    SPARSITY(GR, "f8f6f4", COL, "")                                 \
  } else if constexpr (Kind == 4) {                                 \
    SPARSITY(GR, "i8", COL, "")                                     \
  } else if constexpr (Kind == 5) {                                 \
    SPARSITY(GR, "mxf8f6f4.block_scale.block32", COL, "[%5],[%6],") \
  } else if constexpr (Kind == 6) {                                 \
    SPARSITY(GR, "mxf4.block_scale.block32", COL, "[%5],[%6],")     \
  } else {                                                          \
    SPARSITY(GR, "mxf4nvf4.block_scale.block16", COL, "[%5],[%6],") \
  }
#define ISSUE(COL)        \
  if constexpr (G == 1) { \
    TYPE("1", COL)        \
  } else {                \
    TYPE("2", COL)        \
  }
      if (!round) {
        ISSUE("fill")
      } else if (round == 1) {
        ISSUE("use")
      } else if (round == 2) {
        ISSUE("lastuse")
      } else {
        ISSUE("discard")
      }
#undef ISSUE
#undef TYPE
#undef SPARSITY
#undef SRC
#undef OP
      GROUP_OP(
          asm volatile(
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
      if (Fold || LM == 128 || t % 32 < 16)
        out[(round * M + rank * LM + row) * N + (Fold ? t / LM * PN : 0) +
            col] = Kind == 4 ? float(int(value)) : __uint_as_float(value);
    }
    __syncthreads();
    asm volatile(
        "barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::
            : "memory");
  }
  if (t < 32) {
    GROUP_OP(
        asm volatile(
            "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,512; "
            "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::"r"(
                base) : "memory"),
        asm volatile(
            "tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0,512; "
            "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::"r"(
                base) : "memory"))
  }
#undef GROUP_OP
}
template <unsigned Kind, unsigned G, unsigned M, bool TA, bool Sparse = false,
          bool Transpose = false>
void check() {
  using F = Format<Kind>;
  constexpr unsigned N = 32, LM = M / G;
  constexpr bool Fold = G == 2 && M == 128 && !Sparse;
  float *dst;
  ASSERT_EQ(cudaMalloc(&dst, 4 * M * N * 4), cudaSuccess);
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(G, 1, 1);
  cfg.blockDim = dim3(128, 1, 1);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {G, 1, 1};
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  ASSERT_EQ(cudaLaunchKernelEx(
                &cfg, a_collect<Kind, G, M, TA, Sparse, Transpose>, dst),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<float> values(4 * M * N);
  ASSERT_EQ(
      cudaMemcpy(values.data(), dst, values.size() * 4, cudaMemcpyDeviceToHost),
      cudaSuccess);
  for (unsigned round = 0; round < 4; ++round)
    for (unsigned row = 0; row < M; ++row)
      for (unsigned col = 0; col < N; ++col) {
        const unsigned logical = row % LM;
        const unsigned physical = Fold       ? logical + (col / (N / 2)) * LM
                                  : LM == 64 ? logical / 16 * 32 + logical % 16
                                             : logical;
        unsigned expected = 0;
        if (round < 3)
          for (unsigned k = 0; k < F::K; ++k) {
            unsigned bk = k;
            if constexpr (Sparse) {
              if constexpr (Kind == 2)
                bk = 2 * k + (round & 1);
              else if constexpr (F::Compact)
                bk = k / 4 * 8 + k % 4 + (round & 1) * 4;
              else
                bk = k / 2 * 4 + k % 2 + (round & 1) * 2;
            }
            expected += a_value(TA ? physical : logical, k, row / LM) *
                        b_value(col, bk, round);
          }
        if constexpr (F::Scaled) expected *= (round & 1) ? 2 : 1;
        ASSERT_EQ(values[(round * M + row) * N + col], float(expected))
            << round << ':' << row << ':' << col;
      }
  EXPECT_EQ(cudaFree(dst), cudaSuccess);
}
TEST(Tcgen05ACollector, HalfAndBfloatSharedAndTmem) {
  check<0, 1, 128, false>();
  check<0, 1, 64, true>();
  check<1, 2, 128, false>();
  check<1, 2, 256, true>();
}
TEST(Tcgen05ACollector, Tf32AndByteSharedAndTmem) {
  check<2, 1, 128, true>();
  check<2, 2, 256, false>();
  check<3, 1, 64, false>();
  check<3, 2, 128, true>();
  check<4, 1, 128, true>();
  check<4, 2, 256, false>();
}
TEST(Tcgen05ACollector, ScaledSharedAndTmem) {
  check<5, 1, 128, false>();
  check<5, 2, 256, true>();
  check<6, 1, 128, true>();
  check<6, 2, 128, false>();
  check<7, 1, 128, false>();
  check<7, 2, 256, true>();
}
TEST(Tcgen05ACollector, SparseSharedAndTmem) {
  check<0, 1, 64, false>();  // dense control for half-datapath destination
  check<0, 1, 128, true, true>();
  check<1, 2, 128, false, true>();
  check<2, 1, 128, false, true>();
  check<2, 2, 256, true, true>();
  check<3, 1, 128, true, true>();
  check<4, 2, 128, false, true>();
  check<5, 1, 128, false, true>();
  check<6, 2, 256, true, true>();
  check<7, 1, 128, true, true>();
}
TEST(Tcgen05ACollector, SharedTransposedNormalization) {
  check<0, 1, 128, false, false, true>();
  check<1, 2, 128, false, false, true>();
  check<2, 1, 128, false, true, true>();
  check<3, 2, 256, false, true, true>();
  check<5, 1, 128, false, false, true>();
}
}  // namespace
