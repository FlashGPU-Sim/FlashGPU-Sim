#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <cstdint>
#include <vector>
#include "mma_test_layout.h"

namespace {
__host__ __device__ unsigned sparse_indices(unsigned physical, unsigned chunk,
                                             unsigned seed) {
  const unsigned patterns[] = {4, 8, 12, 9, 13, 6, 14};
  return patterns[(physical * 3 + chunk + seed) % 7];
}
__host__ __device__ int operand_value(unsigned index, unsigned k, unsigned seed,
                                      bool sign, bool b) {
  const int magnitude = (sign ? (b ? 60 : 100) : (b ? 220 : 190)) +
                        int((index + seed * 3) % 11) + int(k % 7);
  return sign && (index & 1) ? -magnitude : magnitude;
}
__host__ __device__ unsigned mask_word(unsigned rank, unsigned partition) {
  return 1u << ((rank * 7 + partition * 5 + 1) % 32);
}
template <unsigned G, unsigned M, unsigned N, bool SA, bool SB, bool TA,
          bool Saturate, bool Mask, unsigned Init, bool Accumulate,
          unsigned Swizzle = 0, bool Sparse = false, bool Upper = false, bool WS = false>
__global__ __cluster_dims__(G, 1, 1) void integer_mma(unsigned *out) {
  constexpr unsigned LM = M / G, LN = N / G;
  constexpr bool Fold = (G == 2 && M == 128 && !Sparse) || (WS && M < 128);
  static_assert(!WS || (G == 1 && !Mask && !Upper));
  constexpr unsigned Origin = Upper ? 16 : 0;
  static_assert(!Upper || (Sparse && LM == 64));
  constexpr unsigned PN = Fold ? N / (128 / LM) : N;
  using A = MmaTestLayout<Swizzle, false, LM, 32, 1>;
  constexpr unsigned BK = Sparse ? 64 : 32;
  using B = MmaTestLayout<Swizzle, false, LN, BK, 1>;
  __shared__ __align__(1024) unsigned char a[A::Storage], b[B::Storage];
  __shared__ __align__(8) unsigned long long barrier;
  __shared__ unsigned base;
  const unsigned t = threadIdx.x, rank = blockIdx.x % G;
  const unsigned seed = blockIdx.x;
  for (unsigned i = t; i < LM * 32; i += 128)
    a[A::offset(i / 32, i % 32)] =
        (unsigned char)operand_value(i / 32, i % 32, seed, SA, false);
  for (unsigned i = t; i < LN * BK; i += 128)
    b[B::offset(i / BK, i % BK)] =
        (unsigned char)operand_value(i / BK, i % BK, seed, SB, true);
  const unsigned bar = (unsigned)__cvta_generic_to_shared(&barrier);
  if (!t)
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(bar) : "memory");
  if (t < 32) {
    const unsigned address = (unsigned)__cvta_generic_to_shared(&base);
    if constexpr (G == 1)
      asm volatile(
          "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],512;" ::
              "r"(address)
          : "memory");
    else
      asm volatile(
          "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0],512;" ::
              "r"(address)
          : "memory");
  }
  __syncthreads();
  for (unsigned col = 0; col < PN; ++col)
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::"r"(base + col),
        "r"(Init)
        : "memory");
  if constexpr (Sparse) {
    for (unsigned word = 0; word < 2; ++word) {
      unsigned packed = 0;
      for (unsigned chunk = 0; chunk < 8; ++chunk)
        packed |= sparse_indices(t, word * 8 + chunk, seed) << (chunk * 4);
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::
          "r"(base + 288 + word), "r"(packed) : "memory");
    }
  }
  if constexpr (TA) {
    const unsigned logical_row = Fold       ? t % LM
                                 : LM == 64 ? t / 32 * 16 + t % 16
                                            : t;
    const unsigned arow = logical_row + (Fold ? t / LM * 3 : 0);
    for (unsigned col = 0; col < 8; ++col) {
      unsigned packed = 0;
      for (unsigned k = 0; k < 4; ++k)
        packed |= unsigned((unsigned char)operand_value(arow, col * 4 + k, seed,
                                                        SA, false))
                  << (k * 8);
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::"r"(
                       base + 256 + col),
                   "r"(packed)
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
  if (t == 5 && !rank) {
    const unsigned long long ad = ((unsigned)__cvta_generic_to_shared(a) >> 4) |
                                  ((unsigned long long)(A::Lbo / 16) << 16) |
                                  ((unsigned long long)(A::Sbo / 16) << 32) |
                                  (1ull << 46) |
                                  ((unsigned long long)Swizzle << 61);
    const unsigned long long bd = ((unsigned)__cvta_generic_to_shared(b) >> 4) |
                                  ((unsigned long long)(B::Lbo / 16) << 16) |
                                  ((unsigned long long)(B::Sbo / 16) << 32) |
                                  (1ull << 46) |
                                  ((unsigned long long)Swizzle << 61);
    const unsigned desc = (M / 16 << 24) | (N / 8 << 17) | (unsigned(SA) << 7) |
                          (unsigned(SB) << 10) | (2u << 4) |
                          (unsigned(Saturate) << 3) | (unsigned(Sparse) << 2);
    const unsigned ma[8] = {
        Mask ? mask_word(0, 0) : 0, Mask ? mask_word(0, 1) : 0,
        Mask ? mask_word(0, 2) : 0, Mask ? mask_word(0, 3) : 0,
        Mask ? mask_word(1, 0) : 0, Mask ? mask_word(1, 1) : 0,
        Mask ? mask_word(1, 2) : 0, Mask ? mask_word(1, 3) : 0};
#define I8_SINGLE(AOP, CONSTRAINT, VALUE)                            \
  asm volatile(                                                      \
      "{ .reg .pred p; setp.ne.u32 p,%8,0; "                         \
      "tcgen05.mma.cta_group::1.kind::i8 [%0]," AOP                  \
      ",%2,%3,{%4,%5,%6,%7},p; }" ::"r"(base),                       \
      CONSTRAINT(VALUE), "l"(bd), "r"(desc), "r"(ma[0]), "r"(ma[1]), \
      "r"(ma[2]), "r"(ma[3]), "r"(unsigned(Accumulate))              \
      : "memory")
#define I8_PAIR(AOP, CONSTRAINT, VALUE)                                       \
  asm volatile(                                                               \
      "{ .reg .pred p; setp.ne.u32 p,%12,0; "                                 \
      "tcgen05.mma.cta_group::2.kind::i8 [%0]," AOP                           \
      ",%2,%3,{%4,%5,%6,%7,%8,%9,%10,%11},p; }" ::"r"(base),                  \
      CONSTRAINT(VALUE), "l"(bd), "r"(desc), "r"(ma[0]), "r"(ma[1]),          \
      "r"(ma[2]), "r"(ma[3]), "r"(ma[4]), "r"(ma[5]), "r"(ma[6]), "r"(ma[7]), \
      "r"(unsigned(Accumulate))                                               \
      : "memory")
#define I8_SP_SINGLE(AOP, CONSTRAINT, VALUE)                                  \
  asm volatile(                                                               \
      "{ .reg .pred p; setp.ne.u32 p,%9,0; "                                  \
      "tcgen05.mma.sp.cta_group::1.kind::i8 [%0]," AOP                         \
      ",%2,[%3],%4,{%5,%6,%7,%8},p; }" :: "r"(base + (Origin << 16)),                          \
      CONSTRAINT(VALUE), "l"(bd), "r"(base + 288 + (Origin << 16)), "r"(desc),                  \
      "r"(ma[0]), "r"(ma[1]), "r"(ma[2]), "r"(ma[3]),                         \
      "r"(unsigned(Accumulate)) : "memory")
#define I8_SP_PAIR(AOP, CONSTRAINT, VALUE)                                    \
  asm volatile(                                                               \
      "{ .reg .pred p; setp.ne.u32 p,%13,0; "                                 \
      "tcgen05.mma.sp.cta_group::2.kind::i8 [%0]," AOP                         \
      ",%2,[%3],%4,{%5,%6,%7,%8,%9,%10,%11,%12},p; }" :: "r"(base + (Origin << 16)),           \
      CONSTRAINT(VALUE), "l"(bd), "r"(base + 288 + (Origin << 16)), "r"(desc),                  \
      "r"(ma[0]), "r"(ma[1]), "r"(ma[2]), "r"(ma[3]), "r"(ma[4]),             \
      "r"(ma[5]), "r"(ma[6]), "r"(ma[7]), "r"(unsigned(Accumulate)) : "memory")
#define WS_I8(A, C, V) \
    if constexpr (Sparse) { \
      asm volatile("{ .reg .pred p; setp.ne.u32 p,%5,0; " \
        "tcgen05.mma.ws.sp.cta_group::1.kind::i8 [%0]," A \
        ",%2,[%4],%3,p; }" :: "r"(base), C(V), "l"(bd), "r"(desc), \
        "r"(base + 288), "r"(unsigned(Accumulate)) : "memory"); \
    } else { \
      asm volatile("{ .reg .pred p; setp.ne.u32 p,%4,0; " \
        "tcgen05.mma.ws.cta_group::1.kind::i8 [%0]," A \
        ",%2,%3,p; }" :: "r"(base), C(V), "l"(bd), "r"(desc), \
        "r"(unsigned(Accumulate)) : "memory"); \
    }
    if constexpr (WS) {
      if constexpr (TA) { WS_I8("[%1]", "r", base + 256); }
      else { WS_I8("%1", "l", ad); }
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" :: "r"(bar) : "memory");
    } else
#undef WS_I8
    if constexpr (G == 1) {
      if constexpr (TA) {
        if constexpr (Sparse) { I8_SP_SINGLE("[%1]", "r", base + 256 + (Origin << 16)); }
        else { I8_SINGLE("[%1]", "r", base + 256); }
      } else {
        if constexpr (Sparse) { I8_SP_SINGLE("%1", "l", ad); }
        else { I8_SINGLE("%1", "l", ad); }
      }
      asm volatile(
          "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(
              bar)
          : "memory");
    } else {
      if constexpr (TA) {
        if constexpr (Sparse) { I8_SP_PAIR("[%1]", "r", base + 256 + (Origin << 16)); }
        else { I8_PAIR("[%1]", "r", base + 256); }
      } else {
        if constexpr (Sparse) { I8_SP_PAIR("%1", "l", ad); }
        else { I8_PAIR("%1", "l", ad); }
      }
      asm volatile(
          "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster."
          "multicast::cluster.b64 [%0],%1;" ::"r"(bar),
          "h"((unsigned short)3)
          : "memory");
    }
#undef I8_SINGLE
#undef I8_PAIR
#undef I8_SP_SINGLE
#undef I8_SP_PAIR
  }
  asm volatile(
      "{ .reg .pred p; wait: mbarrier.try_wait.parity.shared::cta.b64 "
      "p,[%0],0; @!p bra wait; }" ::"r"(bar)
      : "memory");
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  for (unsigned col = 0; col < PN; ++col) {
    unsigned value;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0},[%1];"
                 : "=r"(value)
                 : "r"(base + col));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    const unsigned row = Fold ? t % LM : LM == 64 ? t / 32 * 16 + t % 16 : t;
    if (Fold || LM != 64 || (t % 32 >= Origin && t % 32 < Origin + 16))
      out[(blockIdx.x * LM + row) * N + (Fold ? t / LM * PN : 0) + col] = value;
  }
  __syncthreads();
  asm volatile(
      "barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::
          : "memory");
  if (t < 32) {
    if constexpr (G == 1)
      asm volatile(
          "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,512; "
          "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::"r"(
              base)
          : "memory");
    else
      asm volatile(
          "tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0,512; "
          "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::"r"(
              base)
          : "memory");
  }
}
template <unsigned G, unsigned M, unsigned N, bool SA, bool SB, bool TA = false,
          bool Saturate = false, bool Mask = false, unsigned Init = 0x11223344,
          bool Accumulate = false, unsigned Swizzle = 0, bool Sparse = false, bool Upper = false, bool WS = false>
void check_integer() {
  constexpr unsigned LM = M / G, LN = N / G;
  constexpr bool Fold = (G == 2 && M == 128 && !Sparse) || (WS && M < 128);
  static_assert(!WS || (G == 1 && !Mask && !Upper));
  constexpr unsigned Origin = Upper ? 16 : 0;
  static_assert(!Upper || (Sparse && LM == 64));
  unsigned *dst;
  ASSERT_EQ(cudaMalloc(&dst, 2 * M * N * 4), cudaSuccess);
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(2 * G);
  cfg.blockDim = dim3(128);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {G, 1, 1};
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  ASSERT_EQ(cudaLaunchKernelEx(&cfg,
                               integer_mma<G, M, N, SA, SB, TA, Saturate, Mask,
                                           Init, Accumulate, Swizzle, Sparse, Upper, WS>,
                               dst),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<unsigned> values(2 * M * N);
  ASSERT_EQ(
      cudaMemcpy(values.data(), dst, values.size() * 4, cudaMemcpyDeviceToHost),
      cudaSuccess);
  for (unsigned row = 0; row < 2 * M; ++row)
    for (unsigned col = 0; col < N; ++col) {
      const unsigned rank = row / LM % G, cluster = row / M, local = row % LM;
      const unsigned physical = Fold       ? local + (col / (N / (128 / LM))) * LM
                                : LM == 64 ? local / 16 * 32 + local % 16 + Origin
                                           : local;
      int64_t expected =
          Accumulate
              ? int64_t(Init) - ((Init & 0x80000000u) ? 0x100000000ll : 0)
              : 0;
      const unsigned arow = local + (TA && Fold ? col / (N / (128 / LM)) * 3 : 0);
      for (unsigned k = 0; k < 32; ++k)
        expected +=
            operand_value(arow, k, cluster * G + rank, SA, false) *
            operand_value(col % LN,
                Sparse ? (k / 2 * 4 + ((sparse_indices(physical, k / 2, cluster * G + rank) >> (k % 2 * 2)) & 3)) : k,
                cluster * G + col / LN, SB, true);
      if (Saturate)
        expected = expected > 2147483647ll    ? 2147483647ll
                   : expected < -2147483648ll ? -2147483648ll
                                              : expected;
      unsigned bits = unsigned(expected);
      if (Mask && ((mask_word(rank, physical / 32) >> (physical % 32)) & 1))
        bits = Init;
      ASSERT_EQ(values[row * N + col], bits)
          << G << ':' << M << ':' << N << ':' << row << ':' << col;
    }
  EXPECT_EQ(cudaFree(dst), cudaSuccess);
}
TEST(Tcgen05IntegerMma, SignednessAndSmallN) {
  check_integer<1, 64, 8, false, false>();
  check_integer<1, 128, 16, true, false>();
  check_integer<1, 64, 24, false, true>();
  check_integer<1, 128, 32, true, true>();
}
TEST(Tcgen05IntegerMma, TmemSourcesAndSwizzles) {
  check_integer<1, 64, 48, true, false, true, false, false, 7, true, 6>();
  check_integer<1, 128, 256, false, true, true, false, false, 7, true, 2>();
}
TEST(Tcgen05IntegerMma, SaturationAndWrapping) {
  check_integer<1, 128, 32, true, true, false, false, false, 0x7fffff00,
                true>();
  check_integer<1, 128, 32, true, true, false, true, false, 0x7fffff00, true>();
  check_integer<1, 128, 32, true, false, true, false, false, 0x80000100,
                true>();
  check_integer<1, 128, 32, true, false, true, true, false, 0x80000100, true>();
}
TEST(Tcgen05IntegerMma, OutputMasksPreserveDisabledLanes) {
  check_integer<1, 64, 16, false, true, false, false, true>();
  check_integer<1, 128, 64, true, false, true, true, true, 0x7fffff00, true>();
}
TEST(Tcgen05IntegerMma, PairedSharedAndTmemLayouts) {
  check_integer<2, 128, 32, true, false>();
  check_integer<2, 256, 64, false, true>();
  check_integer<2, 128, 64, true, true, true>();
  check_integer<2, 256, 256, false, false, true>();
}
TEST(Tcgen05IntegerMma, PairedMasksAndSaturation) {
  check_integer<2, 128, 64, true, false, true, true, true, 0x80000100, true>();
  check_integer<2, 256, 32, true, true, false, false, true, 0x7fffff00, true,
                4>();
}
TEST(Tcgen05SparseByteMma, IntegerSharedAndTmem) {
  check_integer<1, 64, 24, true, false, false, false, false, 7, true, 0, true>();
  check_integer<1, 128, 48, false, true, true, false, false, 7, true, 4, true>();
}
TEST(Tcgen05SparseByteMma, IntegerMasksAndSaturation) {
  check_integer<1, 64, 16, true, true, true, true, true, 0x7fffff00, true, 4, true>();
  check_integer<1, 128, 32, true, false, false, false, true, 0x80000100, true, 2, true>();
}
TEST(Tcgen05SparseByteMma, PairedIntegerHalfDatapathsAndFull) {
  check_integer<2, 128, 32, true, true, false, false, false, 7, true, 0, true>();
  check_integer<2, 128, 64, true, false, true, false, false, 7, true, 0, true>();
  check_integer<2, 256, 64, false, true, false, false, false, 7, true, 4, true>();
  check_integer<2, 256, 256, false, false, true, false, false, 7, true, 2, true>();
}
TEST(Tcgen05SparseByteMma, PairedIntegerMasksAndSaturation) {
  check_integer<2, 128, 64, true, false, true, true, true, 0x80000100, true, 0, true>();
  check_integer<2, 256, 32, true, true, false, false, true, 0x7fffff00, true, 4, true>();
}
}  // namespace

TEST(Tcgen05SparseByteMma, PairedIntegerUpperHalfDatapaths) {
  check_integer<2, 128, 32, true, false, true, true, true, 0x80000100, true, 4, true, true>();
  check_integer<2, 128, 64, false, true, false, false, true, 7, true, 0, true, true>();
}

TEST(Tcgen05WsTypes, IntegerSignednessAndShapes) {
  check_integer<1, 32, 64, false, false, false, false, false, 7, false, 0, false, false, true>();
  check_integer<1, 64, 128, true, false, true, false, false, 7, true, 4, false, false, true>();
  check_integer<1, 128, 256, false, true, true, false, false, 7, true, 0, false, false, true>();
}
TEST(Tcgen05WsTypes, IntegerSaturationAndSparse) {
  check_integer<1, 32, 128, true, true, true, true, false, 0x7fffffff, true, 0, false, false, true>();
  check_integer<1, 64, 64, false, false, false, false, false, 0x7fffffff, true, 0, true, false, true>();
  check_integer<1, 128, 128, true, false, true, true, false, 0x80000000, true, 0, true, false, true>();
}
