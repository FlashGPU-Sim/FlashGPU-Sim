#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>
#include <vector>
#include "mma_test_layout.h"

__host__ __device__ unsigned pair_sparse_indices(unsigned row, unsigned chunk, unsigned rank, bool tf32 = false) {
  if (tf32) return (row + chunk + rank) % 2 ? 14u : 4u;
  const unsigned indices[] = {4, 8, 12, 9, 13, 6, 14};
  return indices[(row + chunk + rank * 3) % 7];
}

// Probe kind codes: E4M3=0, E5M2=1, TF32=2, E2M3=3, E3M2=4, E2M1=5,
// F16=6, BF16=7. This last pair is a test tag, not an instruction type field.
template <unsigned Kind>
__device__ unsigned pair_element(float value) {
  if constexpr (Kind == 2) return __float_as_uint(value);
  if constexpr (Kind == 6) return __half_as_ushort(__float2half_rn(value));
  if constexpr (Kind == 7) return __float_as_uint(value) >> 16;
  // All probe magnitudes are normal and exactly representable. Build
  // their bytes without introducing an unrelated packed CVT into this fixture.
  const unsigned bits = __float_as_uint(value);
  constexpr unsigned mantissa = Kind == 0 || Kind == 3 ? 3 : Kind == 5 ? 1 : 2;
  constexpr unsigned bias = Kind == 0 ? 7 : Kind == 1 ? 15 : Kind == 4 ? 3 : 1;
  constexpr unsigned width = Kind < 2 ? 8 : Kind == 5 ? 4 : 6;
  return ((bits >> 31) << (width - 1)) |
         ((((bits >> 23) & 255) - 127 + bias) << mantissa) |
         ((bits & 0x7fffffu) >> (23 - mantissa));
}
template <unsigned Kind>
__device__ unsigned pair_a_word(float value) {
  unsigned bits = pair_element<Kind>(value);
  if constexpr (Kind == 5) bits <<= 2;  // FP4 TMEM uses bits 5:2.
  return Kind == 2 ? bits : Kind >= 6 ? bits * 0x00010001u : bits * 0x01010101u;
}

// Pack a 16-element atom independently of simulator address helpers. FP6/4
// shared operands have tail padding; TMEM above instead uses byte containers.
template <unsigned Kind>
__device__ unsigned pair_packed_word(float a, unsigned rank, unsigned word,
                                     bool operand_b) {
  constexpr unsigned width = Kind == 5 ? 4 : 6;
  unsigned result = 0;
  for (unsigned bit = 0; bit < 32; ++bit) {
    const unsigned position = (word % 4) * 32 + bit;
    if (position < 16 * width) {
      const unsigned element = position / width;
      const float value = operand_b ? float((rank + 1) * (element % 2 + 1)) : a;
      result |= ((pair_element<Kind>(value) >> (position % width)) & 1u) << bit;
    }
  }
  return result;
}

// Distinct CTA/cluster values and physical TMEM halves expose Layout B
// aliasing.
template <unsigned M, unsigned N, bool TmemA, bool Masked, unsigned Shift = 0,
          unsigned Kind = 2, unsigned BKind = Kind, bool TransposeA = false,
          bool TransposeB = false, bool BlockScaled = false, bool Sparse = false, bool Selector = false, bool Upper = false>
__global__ __cluster_dims__(2, 1, 1) void paired_unscaled_mma(float *out) {
  static_assert((!TransposeA && !TransposeB) || Kind == 2);
  static_assert(!BlockScaled || (Kind != 2 && Shift == 0 && !Masked));
  constexpr bool Fold = M == 128 && !Sparse;
  constexpr bool Half = M == 128 && Sparse;
  constexpr unsigned Origin = Upper ? 16 : 0;
  static_assert(!Upper || Half);
  constexpr unsigned Alloc = BlockScaled ? 256 : 128;
  static_assert(!TmemA || !TransposeA);
  using A = MmaTestLayout<(TransposeA ? 1 : 0), TransposeA, M / 2, 8, 4>;
  constexpr unsigned BWords = Sparse ? 16 : 8;
  using B = MmaTestLayout<(TransposeB ? 1 : 0), TransposeB, N / 2, BWords, 4>;
  __shared__ __align__(1024) unsigned a[A::Storage / 4];
  __shared__ __align__(1024) unsigned b[B::Storage / 4];
  __shared__ __align__(8) unsigned long long barrier;
  __shared__ unsigned tmem;
  const unsigned t = threadIdx.x, rank = blockIdx.x % 2;
  for (unsigned i = t; i < M / 2 * 8; i += 128) {
    const unsigned row = i / 8, k = i % 8;
    const float value =
        (Kind >= 3 && Kind <= 5) ? float((rank + 1) * (row % 2 + 1)) *
                        (blockIdx.x / 2 ? -1.0f : 1.0f)
                  : float((rank + 1) * (row % 4 + 1) * (blockIdx.x / 2 + 1));
    a[A::offset(row, k) / 4] =
        (Kind >= 3 && Kind <= 5) ? pair_packed_word<Kind>(value, rank, k, false)
                  : pair_a_word<Kind>(value);
  }
  for (unsigned i = t; i < N / 2 * BWords; i += 128) {
    const unsigned row = i / BWords, k = i % BWords;
    unsigned bits = 0;
    if constexpr ((BKind >= 3 && BKind <= 5))
      bits = pair_packed_word<BKind>(0, rank, k, true);
    else if constexpr (BKind == 2)
      bits = pair_element<BKind>(float((rank + 1) * (k % 4 + 1)));
    else if constexpr (BKind >= 6)
      for (unsigned elem = 0; elem < 2; ++elem)
        bits |= pair_element<BKind>(float((rank + 1) * ((k * 2 + elem) % 4 + 1))) << (16 * elem);
    else
      for (unsigned elem = 0; elem < 4; ++elem)
        bits |= pair_element<BKind>(float((rank + 1) * (elem + 1)))
                << (8 * elem);
    b[B::offset(row, k) / 4] = bits;
  }
  const unsigned bar = (unsigned)__cvta_generic_to_shared(&barrier);
  if (!t)
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(bar) : "memory");
  if (t < 32)
    asm volatile(
        "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0],%1;" ::
            "r"((unsigned)__cvta_generic_to_shared(&tmem)),
        "n"(Alloc)
        : "memory");
  __syncthreads();
  if constexpr (TmemA) {
    const unsigned bits = pair_a_word<Kind>(
        (Kind >= 3 && Kind <= 5) ? float((rank + 1) * (t % 2 + 1)) *
                        ((blockIdx.x / 2 + (Fold ? t / 64 : 0)) % 2 ? -1.0f
                                                                        : 1.0f)
                  : float((rank + 1) * (t % 4 + 1) * (blockIdx.x / 2 + 1) *
                          (Fold ? t / 64 + 1 : 1)));
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x8.b32 "
        "[%0],{%1,%1,%1,%1,%1,%1,%1,%1};" ::"r"(tmem + 64),
        "r"(bits)
        : "memory");
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  }
  if constexpr (Sparse) {
    for (unsigned word = 0; word < 2; ++word) {
      unsigned bits = 0;
      for (unsigned nibble = 0; nibble < 8; ++nibble) {
        if constexpr (Kind == 2 || Kind >= 6) {
          const unsigned row = t / 16 * 16 + t % 8 + nibble / 4 * 8;
          const unsigned chunk = t % 16 / 8 * 4 + nibble % 4;
          if (word == unsigned(Selector))
            bits |= pair_sparse_indices(row, chunk, rank, Kind == 2) << (nibble * 4);
        } else {
          bits |= pair_sparse_indices(t, word * 8 + nibble, rank) << (nibble * 4);
        }
      }
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::
          "r"(tmem + 96 + word), "r"(bits) : "memory");
    }
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  }
  if constexpr (BlockScaled) {
    for (unsigned col = 0; col < 4; ++col) {
      const unsigned row = t % 32 + col * 32;
      const unsigned sa = 0x7f7f7f7fu + rank * 0x01010101u;
      const unsigned sb = 0x7f7f7f7fu + (row >= N / 2 ? 0x01010101u : 0);
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::"r"(
                       tmem + 128 + col),
                   "r"(sa)
                   : "memory");
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::"r"(
                       tmem + 132 + col),
                   "r"(sb)
                   : "memory");
    }
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  }
  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile(
      "barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::
          : "memory");
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  for (unsigned round = 0; round < 2; ++round) {
    // A nonzero issuing lane exercises uniform operand publication as well.
    if (t == 3 && !rank) {
      const unsigned long long ad =
          ((unsigned)__cvta_generic_to_shared(a) >> 4) |
          (uint64_t(A::Lbo / 16) << 16) | (uint64_t(A::Sbo / 16) << 32) |
          (1ull << 46) | (uint64_t(TransposeA ? 1 : 0) << 61);
      const unsigned long long bd =
          ((unsigned)__cvta_generic_to_shared(b) >> 4) |
          (uint64_t(B::Lbo / 16) << 16) | (uint64_t(B::Sbo / 16) << 32) |
          (1ull << 46) | (uint64_t(TransposeB ? 1 : 0) << 61);
      const unsigned desc = ((M / 16) << 24) | ((N / 8) << 17) |
                            (BlockScaled ? (1u << 23) : 0x10) | ((Kind >= 6 ? Kind - 6 : Kind) << 7) |
                            ((BKind >= 6 ? BKind - 6 : BKind) << 10) | (1u << 13) |
                            (unsigned(TransposeA) << 15) |
                            (unsigned(TransposeB) << 16) | (Sparse ? 4u | unsigned(Selector) : 0u);  // negate A
      const unsigned mask = Masked && round ? 1 : 0;
#define ISSUE_DENSE(KIND, SCALE, A, CONSTRAINT, VALUE)              \
  asm volatile(                                                     \
      "{ .reg .pred p; setp.ne.u32 p,%4,0; "                        \
      "tcgen05.mma.cta_group::2.kind::" KIND " [%0]," A             \
      ",%2,%3,"                                                     \
      "{%5,%6,%7,%8,%8,%7,%6,%5},p" SCALE "; }" ::"r"(tmem + (Origin << 16)),        \
      CONSTRAINT(VALUE), "l"(bd), "r"(desc), "r"(round), "r"(mask), \
      "r"(mask << 1), "r"(mask << 2), "r"(mask << 3), "n"(Shift)    \
      : "memory")
      if constexpr (Sparse) {
        static_assert(!BlockScaled && (Kind == 2 || Kind >= 6 || (Shift == 0 && !Selector)));
#define ISSUE_SPARSE(KIND, SCALE, A, C, V) \
        asm volatile( \
            "{ .reg .pred p; setp.ne.u32 p,%4,0; " \
            "tcgen05.mma.sp.cta_group::2.kind::" KIND " [%0]," A \
            ",%2,[%9],%3,{%5,%6,%7,%8,%8,%7,%6,%5},p" SCALE "; }" :: "r"(tmem + (Origin << 16)), \
            C(V), "l"(bd), "r"(desc), "r"(round), "r"(mask), \
            "r"(mask << 1), "r"(mask << 2), "r"(mask << 3), "r"(tmem + 96 + (Origin << 16)), "n"(Shift) : "memory")
        if constexpr (TmemA) {
          if constexpr (Kind == 2) { ISSUE_SPARSE("tf32", ",%10", "[%1]", "r", tmem + 64 + (Origin << 16)); }
          else if constexpr (Kind >= 6) { ISSUE_SPARSE("f16", ",%10", "[%1]", "r", tmem + 64 + (Origin << 16)); }
          else { ISSUE_SPARSE("f8f6f4", "", "[%1]", "r", tmem + 64 + (Origin << 16)); }
        } else {
          if constexpr (Kind == 2) { ISSUE_SPARSE("tf32", ",%10", "%1", "l", ad); }
          else if constexpr (Kind >= 6) { ISSUE_SPARSE("f16", ",%10", "%1", "l", ad); }
          else { ISSUE_SPARSE("f8f6f4", "", "%1", "l", ad); }
        }
#undef ISSUE_SPARSE
      } else if constexpr (BlockScaled) {
#define ISSUE_SCALED(A, C, V)                                                \
  asm volatile(                                                              \
      "{ .reg .pred p; setp.ne.u32 p,%6,0; "                                 \
      "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale.block32 "         \
      "[%0]," A ",%2,%3,[%4],[%5],p; }" ::"r"(tmem + (Origin << 16)),                         \
      C(V), "l"(bd), "r"(desc), "r"(tmem + 128), "r"(tmem + 132), "r"(round) \
      : "memory")
        if constexpr (TmemA) {
          ISSUE_SCALED("[%1]", "r", tmem + 64 + (Origin << 16));
        } else {
          ISSUE_SCALED("%1", "l", ad);
        }
#undef ISSUE_SCALED
      } else if constexpr (TmemA) {
        if constexpr (Kind == 2) {
          ISSUE_DENSE("tf32", ",%9", "[%1]", "r", tmem + 64 + (Origin << 16));
        } else {
          ISSUE_DENSE("f8f6f4", "", "[%1]", "r", tmem + 64 + (Origin << 16));
        }
      } else {
        if constexpr (Kind == 2) {
          ISSUE_DENSE("tf32", ",%9", "%1", "l", ad);
        } else {
          ISSUE_DENSE("f8f6f4", "", "%1", "l", ad);
        }
      }
#undef ISSUE_DENSE
      asm volatile(
          "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster."
          "multicast::cluster.b64 [%0],%1;" ::"r"(bar),
          "h"((unsigned short)3)
          : "memory");
    }
    asm volatile(
        "{ .reg .pred p; wait: mbarrier.try_wait.parity.shared::cta.b64 "
        "p,[%0],%1; @!p bra wait; }" ::"r"(bar),
        "r"(round)
        : "memory");
    __syncthreads();
    asm volatile(
        "barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::
            : "memory");
  }
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  for (unsigned part = 0; part < (Fold ? N / 16 : N / 8); ++part) {
    unsigned v[8];
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]),
          "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
        : "r"(tmem + part * 8));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    const unsigned row = blockIdx.x * (M / 2) +
                         (Fold ? t % 64 : Half ? t / 32 * 16 + t % 16 : t);
    const unsigned col = (Fold ? (t / 64) * (N / 2) : 0) + part * 8;
    if (!Half || (t % 32 >= Origin && t % 32 < Origin + 16))
      for (unsigned i = 0; i < 8; ++i)
        out[row * N + col + i] = __uint_as_float(v[i]);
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
        "n"(Alloc)
        : "memory");
  }
}

template <unsigned M, unsigned N, bool TmemA, bool Masked = false,
          unsigned Shift = 0, unsigned Kind = 2, unsigned BKind = Kind,
          bool TransposeA = false, bool TransposeB = false,
          bool BlockScaled = false, bool Sparse = false, bool Selector = false, bool Upper = false>
void check_unscaled_pair() {
  constexpr bool Fold = M == 128 && !Sparse;
  constexpr bool Half = M == 128 && Sparse;
  float *dst = nullptr;
  ASSERT_EQ(cudaMalloc(&dst, 2 * M * N * sizeof(float)), cudaSuccess);
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(4, 1, 1);
  cfg.blockDim = dim3(128, 1, 1);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {2, 1, 1};
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  ASSERT_EQ(cudaLaunchKernelEx(
                &cfg,
                paired_unscaled_mma<M, N, TmemA, Masked, Shift, Kind, BKind,
                                    TransposeA, TransposeB, BlockScaled, Sparse, Selector, Upper>,
                dst),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<float> values(2 * M * N);
  ASSERT_EQ(cudaMemcpy(values.data(), dst, values.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (unsigned row = 0; row < 2 * M; ++row)
    for (unsigned col = 0; col < N; ++col) {
      const unsigned rank = row / (M / 2) % 2;
      const unsigned lane =
          Fold ? row % 64 + (col / (N / 2)) * 64
          : Half ? (row % 64) / 16 * 32 + row % 16 + (Upper ? 16 : 0)
                 : row % 128;
      const unsigned mask_bit = rank ? 3 - lane / 32 : lane / 32;
      const bool masked = Masked && lane % 32 == mask_bit;
      float dot =
          (Kind >= 3 && Kind <= 5)
              ? -48.0f * (rank + 1) * (row % 2 + 1) * (col / (N / 2) + 1) *
                    ((row / M + (TmemA && Fold ? col / (N / 2) : 0)) % 2
                         ? -1.0f
                         : 1.0f)
              : (Kind == 2 ? -20.0f : -80.0f) * (rank + 1) * (row % 4 + 1) *
                    (row / M + 1) * (col / (N / 2) + 1) *
                    (TmemA && Fold ? col / (N / 2) + 1 : 1);
      if constexpr (Sparse) {
        const float av = (Kind >= 3 && Kind <= 5) ? float((rank + 1) * (row % 2 + 1)) *
            ((row / M + (TmemA && Fold ? col / (N / 2) : 0)) % 2 ? -1.0f : 1.0f)
            : float((rank + 1) * (row % 4 + 1) * (row / M + 1) *
                (TmemA && Fold ? col / (N / 2) + 1 : 1));
        dot = 0;
        for (unsigned k = 0; k < (Kind == 2 ? 8 : Kind >= 6 ? 16 : 32); ++k) {
          const unsigned indices = pair_sparse_indices(lane, Kind == 2 ? k : k / 2, rank, Kind == 2);
          const unsigned bk = Kind == 2 ? k * 2 + unsigned(indices == 14) : k / 2 * 4 + ((indices >> (k % 2 * 2)) & 3);
          const float bv = float((col / (N / 2) + 1) * (bk % ((BKind >= 3 && BKind <= 5) ? 2 : 4) + 1));
          dot -= av * bv;
        }
      }
      EXPECT_EQ(values[row * N + col],
                (masked ? 1.0f : 1.0f + 1.0f / (1u << Shift)) * dot *
                    (BlockScaled ? float(1u << (rank + (M == 128 ? 0 : col / (N / 2)))) : 1.0f))
          << M << ':' << N << ':' << TmemA << ':' << row << ':' << col;
    }
  ASSERT_EQ(cudaFree(dst), cudaSuccess);
}
TEST(Tcgen05Pair, Tf32SharedFoldedAndFullLayouts) {
  check_unscaled_pair<128, 16, false>();
  check_unscaled_pair<256, 32, false>();
}
TEST(Tcgen05Pair, Tf32TmemPhysicalImagesAndMasks) {
  check_unscaled_pair<128, 32, true, true>();
  check_unscaled_pair<256, 64, true, true>();
}

TEST(Tcgen05Pair, Tf32ScaleInputDWithMasks) {
  check_unscaled_pair<128, 16, false, true, 1>();
  check_unscaled_pair<256, 32, true, true, 15>();
}

TEST(Tcgen05Pair, Fp8SharedFoldedAndFullLayouts) {
  check_unscaled_pair<128, 16, false, false, 0, 0>();
  check_unscaled_pair<256, 32, false, false, 0, 0>();
  check_unscaled_pair<128, 16, false, false, 0, 1>();
  check_unscaled_pair<256, 32, false, false, 0, 1>();
}
TEST(Tcgen05Pair, Fp8TmemPhysicalImagesAndMasks) {
  check_unscaled_pair<128, 32, true, true, 0, 0>();
  check_unscaled_pair<256, 64, true, true, 0, 0>();
  check_unscaled_pair<128, 32, true, true, 0, 1>();
  check_unscaled_pair<256, 64, true, true, 0, 1>();
}

TEST(Tcgen05Pair, E2M3SharedAndTmemLayouts) {
  check_unscaled_pair<128, 16, false, false, 0, 3>();
  check_unscaled_pair<256, 32, false, false, 0, 3>();
  check_unscaled_pair<128, 32, true, true, 0, 3>();
  check_unscaled_pair<256, 64, true, true, 0, 3>();
}
TEST(Tcgen05Pair, E3M2SharedAndTmemLayouts) {
  check_unscaled_pair<128, 16, false, false, 0, 4>();
  check_unscaled_pair<256, 32, false, false, 0, 4>();
  check_unscaled_pair<128, 32, true, true, 0, 4>();
  check_unscaled_pair<256, 64, true, true, 0, 4>();
}
TEST(Tcgen05Pair, E2M1SharedAndTmemLayouts) {
  check_unscaled_pair<128, 16, false, false, 0, 5>();
  check_unscaled_pair<256, 32, false, false, 0, 5>();
  check_unscaled_pair<128, 32, true, true, 0, 5>();
  check_unscaled_pair<256, 64, true, true, 0, 5>();
}
TEST(Tcgen05Pair, DifferentSmallFloatOperandFormats) {
  check_unscaled_pair<128, 16, false, false, 0, 3, 5>();
  check_unscaled_pair<256, 32, false, false, 0, 5, 4>();
  check_unscaled_pair<128, 32, true, true, 0, 4, 5>();
  check_unscaled_pair<256, 64, true, true, 0, 5, 3>();
}

TEST(Tcgen05Pair, Tf32TransposeSharedAndTmemB) {
  check_unscaled_pair<128, 16, false, false, 0, 2, 2, true, false>();
  check_unscaled_pair<256, 32, false, true, 0, 2, 2, true, true>();
  check_unscaled_pair<128, 32, true, true, 0, 2, 2, false, true>();
}

TEST(Tcgen05ScaledPair, MixedTmemFp8AndFp4) {
  check_unscaled_pair<128, 32, true, false, 0, 0, 0, false, false, true>();
  check_unscaled_pair<256, 64, true, false, 0, 5, 5, false, false, true>();
}
TEST(Tcgen05ScaledPair, MixedTmemFp6AndDifferentFormats) {
  check_unscaled_pair<128, 32, true, false, 0, 3, 4, false, false, true>();
  check_unscaled_pair<256, 64, true, false, 0, 4, 5, false, false, true>();
}

TEST(Tcgen05SparseByteMma, PairedFloat8SharedAndTmem) {
  check_unscaled_pair<128, 32, false, false, 0, 0, 0, false, false, false, true>();
  check_unscaled_pair<256, 64, false, true, 0, 1, 1, false, false, false, true>();
  check_unscaled_pair<128, 64, true, true, 0, 0, 1, false, false, false, true>();
  check_unscaled_pair<256, 32, true, false, 0, 1, 0, false, false, false, true>();
}
TEST(Tcgen05SparseByteMma, PairedSmallFloatSharedAndTmem) {
  check_unscaled_pair<128, 32, false, true, 0, 3, 3, false, false, false, true>();
  check_unscaled_pair<256, 32, true, true, 0, 3, 5, false, false, false, true>();
  check_unscaled_pair<256, 32, false, false, 0, 4, 0, false, false, false, true>();
  check_unscaled_pair<128, 64, true, false, 0, 4, 4, false, false, false, true>();
  check_unscaled_pair<128, 32, false, true, 0, 5, 1, false, false, false, true>();
  check_unscaled_pair<256, 32, true, true, 0, 5, 3, false, false, false, true>();
}

TEST(Tcgen05SparseHalfMma, PairedTf32SharedAndTranspose) {
  check_unscaled_pair<128, 32, false, false, 1, 2, 2, false, false, false, true, true>();
  check_unscaled_pair<256, 32, false, true, 0, 2, 2, true, true, false, true>();
}
TEST(Tcgen05SparseHalfMma, PairedTf32TmemAndSelectors) {
  check_unscaled_pair<128, 64, true, true, 15, 2, 2, false, true, false, true>();
  check_unscaled_pair<256, 32, true, false, 1, 2, 2, false, false, false, true, true>();
}

TEST(Tcgen05SparseHalfMma, PairedF16Bf16Shared) {
  check_unscaled_pair<128, 32, false, true, 1, 6, 6, false, false, false, true, true>();
  check_unscaled_pair<256, 32, false, true, 0, 7, 7, false, false, false, true>();
}
TEST(Tcgen05SparseHalfMma, PairedF16Bf16Tmem) {
  check_unscaled_pair<256, 32, true, true, 15, 6, 6, false, false, false, true>();
  check_unscaled_pair<128, 64, true, true, 1, 7, 7, false, false, false, true, true>();
}

TEST(Tcgen05SparseHalfMma, PairedLayoutCUpperHalfDatapaths) {
  check_unscaled_pair<128, 32, false, true, 0, 6, 6, false, false, false, true, false, true>();
  check_unscaled_pair<128, 32, true, true, 1, 7, 7, false, false, false, true, true, true>();
  check_unscaled_pair<128, 32, true, true, 1, 2, 2, false, false, false, true, false, true>();
}
TEST(Tcgen05SparseByteMma, PairedLayoutCUpperHalfDatapaths) {
  check_unscaled_pair<128, 32, false, true, 0, 0, 0, false, false, false, true, false, true>();
  check_unscaled_pair<128, 32, true, true, 0, 5, 3, false, false, false, true, false, true>();
}
