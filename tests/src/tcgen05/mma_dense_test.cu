#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "mma_test_layout.h"
namespace {
enum PatternFlags : unsigned {
  kTransposeA = 1,
  kTransposeB = 2,
  kHalfOutput = 4,
  kUpperDatapaths = 8,
  kNegateB = 16,
  kSwizzle32 = 32,
  kSwizzle64 = 64,
  kSwizzle128 = 96,
  kSwizzle128Atom32 = 128,
  kShiftBase = 256,
  kNegatedAccumulatorPredicate = 512,
  kSparseSelector1 = 1024
};
unsigned sparse_pattern(unsigned row, unsigned chunk) {
  constexpr unsigned patterns[] = {4, 8, 12, 9, 13, 6, 14};
  return patterns[(row * 3 + chunk) % 7];
}
float pattern_a(unsigned row, unsigned k, bool half_output) {
  float value = float((row % 3 + 1 + row / 64) * (k % 2 + 1));
  if (half_output)
    value = __half2float(__float2half(value + float(k % 3) / 64));
  return value;
}
// Independent host-side small-float probe encoder/oracle. All chosen values
// are exactly representable, including the E2M1/E2M3 subnormal 0.5.
float packed_pattern(unsigned row, unsigned k, bool is_b) {
  constexpr float values[] = {0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float value = values[(row * (is_b ? 3 : 1) + k) % 7];
  return (row + k) % 3 == 0 ? -value : value;
}
template <unsigned Kind>
unsigned packed_bits(float value) {
  constexpr unsigned eb = Kind == 5 ? 3 : 2, mb = Kind == 4   ? 3
                                                  : Kind == 5 ? 2
                                                              : 1;
  constexpr unsigned bias = (1u << (eb - 1)) - 1;
  for (unsigned raw = 0; raw < (1u << (1 + eb + mb)); ++raw) {
    const unsigned exponent = (raw >> mb) & ((1u << eb) - 1),
                   mantissa = raw & ((1u << mb) - 1);
    float decoded =
        std::ldexp(float(exponent ? (1u << mb) + mantissa : mantissa),
                   int(exponent ? exponent : 1) - int(bias) - int(mb));
    if (raw & (1u << (eb + mb))) decoded = -decoded;
    if (decoded == value) return raw;
  }
  std::abort();
}
template <unsigned Kind, unsigned M, unsigned N, bool TmemA, unsigned Flags, bool Sparse = false>
struct PatternLayouts {
  static constexpr unsigned Mode = (Flags & 224) == kSwizzle32          ? 6
                                   : (Flags & 224) == kSwizzle64        ? 4
                                   : (Flags & 224) == kSwizzle128       ? 2
                                   : (Flags & 224) == kSwizzle128Atom32 ? 1
                                                                        : 0;
  static constexpr unsigned Prefix = Flags & kShiftBase ? 128 : 0;
  static constexpr unsigned PatternA = TmemA ? 0 : ((Flags >> 16) & 7) * 128;
  static constexpr unsigned PatternB = ((Flags >> 19) & 7) * 128;
  using ABaseLayout = MmaTestLayout < TmemA ? 0 : Mode,
        bool(Flags &kTransposeA), TmemA ? 128 : M, Kind < 2 ? 16 : 32,
        Kind<2 ? 2 : 1, TmemA ? 0 : Prefix>;
  using BBaseLayout = MmaTestLayout < Mode, bool(Flags &kTransposeB), N,
        (Kind < 2 ? 16 : 32) * (Sparse ? 2 : 1), Kind<2 ? 2 : 1, Prefix>;
  struct A : ABaseLayout {
    static constexpr unsigned Storage = ABaseLayout::Storage + PatternA;
    __host__ __device__ static unsigned offset(unsigned row, unsigned k) {
      return PatternA + ABaseLayout::offset(row,k);
    }
  };
  struct B : BBaseLayout {
    static constexpr unsigned Storage = BBaseLayout::Storage + PatternB;
    __host__ __device__ static unsigned offset(unsigned row, unsigned k) {
      return PatternB + BBaseLayout::offset(row,k);
    }
  };
};
template <unsigned Kind, unsigned M, unsigned N = 16, bool WS = false,
          bool TmemA = false, unsigned Flags = 0, bool BlockScaled = false, bool Sparse = false>
__global__ void dense_patterns(const unsigned char *input, float *output) {
  constexpr unsigned K = Kind < 2 ? 16 : 32;
  constexpr unsigned ARows = TmemA ? 128 : M, Alloc = (BlockScaled || Sparse || (WS && M == 128 && N == 256)) ? 512
                                                      : (WS || TmemA) ? 256
                                                                      : 32;
  static_assert(!BlockScaled ||
                (Kind >= 2 && M == 128 && !WS && !(Flags & kHalfOutput)));
  constexpr unsigned ABase = WS && M == 128 && N == 256 ? 256 : 128;
  constexpr unsigned Origin = Flags & kUpperDatapaths ? 16 : 0;
  static_assert(!TmemA || !(Flags & kTransposeA));
  static_assert(!Origin || (M == 64 && !WS));
  using Layouts = PatternLayouts<Kind, M, N, TmemA, Flags, Sparse>;
  using A = typename Layouts::A;
  using B = typename Layouts::B;
  __shared__ __align__(1024) unsigned char a[A::Storage], b[B::Storage];
  __shared__ unsigned base;
  __shared__ unsigned long long bar;
  const unsigned t = threadIdx.x;
  for (unsigned i = t; i < A::Storage; i += 128) a[i] = input[i];
  for (unsigned i = t; i < B::Storage; i += 128) b[i] = input[A::Storage + i];
  const unsigned bp = (unsigned)__cvta_generic_to_shared(&bar);
  if (t == 0)
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(bp) : "memory");
  if (t < 32)
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],%1;" ::
            "r"((unsigned)__cvta_generic_to_shared(&base)),
        "n"(Alloc)
        : "memory");
  __syncthreads();
  if constexpr (TmemA) {
    // Populate every physical row, with distinct values in the two N halves.
    for (unsigned k = 0; k < 8; ++k) {
      const unsigned offset =
          (t / 8) * 256 + (t % 8) * 16 + (k / 4) * 128 + (k % 4) * 4;
      const unsigned word = *reinterpret_cast<const unsigned *>(a + offset);
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::"r"(
                       base + ABase + k),
                   "r"(word)
                   : "memory");
    }
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  }
  if constexpr (BlockScaled) {
    const unsigned sa = 0x7e807f7d, sb = 0x7d807e7f;
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x4.b32 [%0],{%1,%1,%1,%1};" ::"r"(base +
                                                                          256),
        "r"(sa)
        : "memory");
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x4.b32 [%0],{%1,%1,%1,%1};" ::"r"(base +
                                                                          260),
        "r"(sb)
        : "memory");
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  }
  if constexpr (Sparse) {
    const auto *metadata = reinterpret_cast<const unsigned *>(input + A::Storage + B::Storage);
    for (unsigned word = 0; word < 2; ++word) {
      const unsigned packed = metadata[t * 2 + word];
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::
          "r"(base + 384 + word), "r"(packed) : "memory");
    }
    asm volatile("tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  }
  const unsigned destination = base + (Origin << 16);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if (t == 0) {
    const unsigned long long ad = (((unsigned)__cvta_generic_to_shared(a) +
                                    (TmemA ? 0 : Layouts::Prefix) + Layouts::PatternA) >>
                                   4) |
                                  (uint64_t(A::Lbo / 16) << 16) |
                                  (uint64_t(A::Sbo / 16) << 32) | (1ull << 46) |
                                  (uint64_t(TmemA ? 0 : Layouts::Mode) << 61) |
                                  (uint64_t(Layouts::PatternA / 128) << 49);
    const unsigned long long bd =
        (((unsigned)__cvta_generic_to_shared(b) + Layouts::Prefix + Layouts::PatternB) >> 4) |
        (uint64_t(B::Lbo / 16) << 16) | (uint64_t(B::Sbo / 16) << 32) |
        (1ull << 46) | (uint64_t(Layouts::Mode) << 61) |
        (uint64_t(Layouts::PatternB / 128) << 49);
    constexpr unsigned format = Kind < 4 ? Kind % 2 : Kind - 1;
    const unsigned desc = ((M / 16) << 24) | ((N / 8) << 17) |
                          (BlockScaled ? (1u << 23) | (1u << 29) | (2u << 4)
                           : Flags & kHalfOutput ? 0
                                                 : 0x10) |
                          (format << 7) | (format << 10) | (1u << 13) |
                          ((Flags & kTransposeA ? 1u : 0u) << 15) |
                          ((Flags & kTransposeB ? 1u : 0u) << 16) |
                          ((Flags & kNegateB ? 1u : 0u) << 14) | (Sparse ? 4u | (Flags & kSparseSelector1 ? 1u : 0u) : 0u);
#define DENSE_MMA(KIND)                                                      \
  asm volatile(                                                              \
      "{ .reg .pred p; mov.pred p,0; tcgen05.mma.cta_group::1.kind::" KIND   \
      " [%0],%1,%2,%3,p; mov.pred p,1; tcgen05.mma.cta_group::1.kind::" KIND \
      " [%0],%1,%2,%3,p; }" ::"r"(destination),                              \
      "l"(ad), "l"(bd), "r"(desc)                                            \
      : "memory")
    if constexpr (Sparse && !BlockScaled) {
#define SPARSE_OP(WS_OP, KIND, A, C, V) \
      asm volatile( \
          "{ .reg .pred p; mov.pred p,0; " \
          "tcgen05.mma." WS_OP "sp.cta_group::1.kind::" KIND " [%0]," A \
          ",%2,[%4],%3,p; mov.pred p,1; " \
          "tcgen05.mma." WS_OP "sp.cta_group::1.kind::" KIND " [%0]," A \
          ",%2,[%4],%3,p; }" :: "r"(destination), C(V), "l"(bd), "r"(desc), \
          "r"(base + 384 + (Origin << 16)) : "memory")
#define SPARSE_MMA(KIND,A,C,V) \
      if constexpr (WS) { SPARSE_OP("ws.",KIND,A,C,V); } \
      else { SPARSE_OP("",KIND,A,C,V); }
      if constexpr (TmemA) {
        if constexpr (Kind < 2) { SPARSE_MMA("f16", "[%1]", "r", base + ABase + (Origin << 16)); }
        else { SPARSE_MMA("f8f6f4", "[%1]", "r", base + ABase + (Origin << 16)); }
      } else {
        if constexpr (Kind < 2) { SPARSE_MMA("f16", "%1", "l", ad); }
        else { SPARSE_MMA("f8f6f4", "%1", "l", ad); }
      }
#undef SPARSE_MMA
#undef SPARSE_OP
    } else if constexpr (BlockScaled && Sparse) {
#define SPARSE_SCALED_MMA(A, C, V) \
      asm volatile( \
        "{ .reg .pred p; mov.pred p,0; " \
        "tcgen05.mma.sp.cta_group::1.kind::mxf8f6f4.block_scale.block32 [%0]," A \
        ",%2,[%6],%3,[%4],[%5],p; mov.pred p,1; " \
        "tcgen05.mma.sp.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X [%0]," A \
        ",%2,[%6],%3,[%4],[%5],p; }" :: "r"(destination), C(V), "l"(bd), \
        "r"(desc), "r"(base + 256), "r"(base + 260), "r"(base + 384) : "memory")
      if constexpr (TmemA) { SPARSE_SCALED_MMA("[%1]", "r", base + ABase); }
      else { SPARSE_SCALED_MMA("%1", "l", ad); }
#undef SPARSE_SCALED_MMA
    } else if constexpr (BlockScaled) {
#define SCALED_MMA(A, C, V)                                                 \
  asm volatile(                                                             \
      "{ .reg .pred p; mov.pred p,0; "                                      \
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.block32 [%0]," A \
      ",%2,%3,[%4],[%5],p; "                                                \
      "mov.pred p,1; "                                                      \
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.block32 [%0]," A \
      ",%2,%3,[%4],[%5],p; }" ::"r"(destination),                           \
      C(V), "l"(bd), "r"(desc), "r"(base + 256), "r"(base + 260)            \
      : "memory")
      if constexpr (TmemA) {
        SCALED_MMA("[%1]", "r", base + ABase);
      } else {
        SCALED_MMA("%1", "l", ad);
      }
#undef SCALED_MMA
    } else if constexpr (Flags & kNegatedAccumulatorPredicate) {
      static_assert(Kind < 2 && !WS && !TmemA);
      asm volatile(
          "{ .reg .pred p; mov.pred p,1; "
          "tcgen05.mma.cta_group::1.kind::f16 [%0],%1,%2,%3,!p; "
          "mov.pred p,0; "
          "tcgen05.mma.cta_group::1.kind::f16 [%0],%1,%2,%3,!p; }" ::"r"(
              destination),
          "l"(ad), "l"(bd), "r"(desc)
          : "memory");
    } else if constexpr (WS) {
#define WS_MMA(KIND, A, C, V) \
      asm volatile("{ .reg .pred p; mov.pred p,0; " \
         "tcgen05.mma.ws.cta_group::1.kind::" KIND " [%0]," A \
         ",%2,%3,p; mov.pred p,1; " \
         "tcgen05.mma.ws.cta_group::1.kind::" KIND " [%0]," A \
         ",%2,%3,p; }" :: "r"(destination), C(V), "l"(bd), "r"(desc) : "memory")
      if constexpr (TmemA) {
        if constexpr (Kind < 2) { WS_MMA("f16", "[%1]", "r", base + ABase); }
        else { WS_MMA("f8f6f4", "[%1]", "r", base + ABase); }
      } else {
        if constexpr (Kind < 2) { WS_MMA("f16", "%1", "l", ad); }
        else { WS_MMA("f8f6f4", "%1", "l", ad); }
      }
#undef WS_MMA
    } else if constexpr (TmemA) {
#define DENSE_TMEM_MMA(KIND)                               \
  asm volatile(                                            \
      "{ .reg .pred p; mov.pred p,0; "                     \
      "tcgen05.mma.cta_group::1.kind::" KIND               \
      " [%0],[%1],%2,%3,p; "                               \
      "mov.pred p,1; "                                     \
      "tcgen05.mma.cta_group::1.kind::" KIND               \
      " [%0],[%1],%2,%3,p; }" ::"r"(destination),          \
      "r"(base + ABase + (Origin << 16)), "l"(bd), "r"(desc) \
      : "memory")
      if constexpr (Kind < 2) {
        DENSE_TMEM_MMA("f16");
      } else {
        DENSE_TMEM_MMA("f8f6f4");
      }
#undef DENSE_TMEM_MMA
    } else if constexpr (Kind < 2) {
      DENSE_MMA("f16");
    } else {
      DENSE_MMA("f8f6f4");
    }
#undef DENSE_MMA
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(bp)
        : "memory");
  }
  asm volatile(
      "{ .reg .pred p; wait: mbarrier.try_wait.parity.shared::cta.b64 "
      "p,[%0],0; @!p bra wait; }" ::"r"(bp)
      : "memory");
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  for (unsigned col = 0; col < (WS ? N / (128 / M) : N); ++col) {
    unsigned value;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0},[%1];"
                 : "=r"(value)
                 : "r"(base + col));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    const float result = Flags & kHalfOutput
                             ? __half2float(__ushort_as_half(value & 0xffff))
                             : __uint_as_float(value);
    if constexpr (WS) {
      output[(blockIdx.x * M + t % M) * N + (t / M) * (N / (128 / M)) + col] = result;
    } else if (M == 128 || (t % 32 >= Origin && t % 32 < Origin + 16)) {
      const unsigned row = M == 128 ? t : (t / 32) * 16 + t % 32 - Origin;
      output[(blockIdx.x * M + row) * N + col] = result;
    }
  }
  __syncthreads();
  if (t < 32) {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::
                     : "memory");
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,%1;" ::"r"(base),
        "n"(Alloc)
        : "memory");
  }
}
template <unsigned Kind, unsigned M, unsigned N = 16, bool WS = false,
          bool TmemA = false, unsigned Flags = 0, bool BlockScaled = false, bool Sparse = false>
void check_dense() {
  constexpr unsigned K = Kind < 2 ? 16 : 32, bytes = Kind < 2 ? 2 : 1;
  constexpr unsigned ARows = TmemA ? 128 : M;
  using Layouts = PatternLayouts<Kind, M, N, TmemA, Flags, Sparse>;
  using A = typename Layouts::A;
  using B = typename Layouts::B;
  std::vector<unsigned char> input(A::Storage + B::Storage + (Sparse ? 1024 : 0));
  auto fill = [&](unsigned rows, unsigned start, bool is_b) {
    for (unsigned r = 0; r < rows; ++r)
      for (unsigned k = 0; k < K * (Sparse && is_b ? 2 : 1); ++k) {
        float value = Kind >= 4 ? packed_pattern(r, k, is_b)
                      : is_b
                          ? float(int((r + k) % 5) - 2)
                          : pattern_a(r, k, Kind < 2 && (Flags & kHalfOutput));
        unsigned bits = 0;
        if constexpr (Kind == 0) {
          __half h = __float2half(value);
          std::memcpy(&bits, &h, 2);
        }
        if constexpr (Kind == 1) {
          std::memcpy(&bits, &value, 4);
          bits >>= 16;
        }
        if constexpr (Kind == 2 || Kind == 3)
          bits = __nv_cvt_float_to_fp8(value, __NV_SATFINITE,
                                       Kind == 2 ? __NV_E4M3 : __NV_E5M2);
        if constexpr (Kind >= 4) {
          bits = packed_bits<Kind>(value);
          if (TmemA && !is_b) {
            input[start + A::offset(r, k)] = Kind == 6 ? bits << 2 : bits;
          } else {
            constexpr unsigned width = Kind == 6 ? 4 : 6;
            const bool transpose =
                is_b ? bool(Flags & kTransposeB) : bool(Flags & kTransposeA);
            const unsigned x = transpose ? r : k;
            const unsigned bit = (x % 16) * width;
            const unsigned packed_x = (x / 16) * 16 + bit / 8;
            const unsigned rr = transpose ? packed_x : r,
                           kk = transpose ? k : packed_x;
            const unsigned offset =
                start + (is_b ? B::offset(rr, kk) : A::offset(rr, kk));
            input[offset] |= bits << (bit % 8);
            if (bit % 8 + width > 8) input[offset + 1] |= bits >> (8 - bit % 8);
          }
        } else {
          const unsigned offset =
              start + (is_b ? B::offset(r, k) : A::offset(r, k));
          std::memcpy(input.data() + offset, &bits, bytes);
        }
      }
  };
  fill(ARows, 0, false);
  fill(N, A::Storage, true);
  if constexpr (Sparse) {
    auto *metadata = reinterpret_cast<unsigned *>(input.data() + A::Storage + B::Storage);
    for (unsigned row = 0; row < 128; ++row)
      for (unsigned chunk = 0; chunk < K / 2; ++chunk) {
        const unsigned meta_row = Kind < 2 ? row / 16 * 16 + row % 8 + chunk / 4 * 8 : row;
        const unsigned word = Kind < 2 ? (Flags & kSparseSelector1 ? 1 : 0) : chunk / 8;
        const unsigned shift = Kind < 2 ? row % 16 / 8 * 16 + chunk % 4 * 4 : chunk % 8 * 4;
        metadata[meta_row * 2 + word] |= sparse_pattern(row, chunk) << shift;
      }
  }
  unsigned char *in = nullptr;
  float *out = nullptr;
  ASSERT_EQ(cudaMalloc(&in, input.size()), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&out, 2 * M * N * 4), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(in, input.data(), input.size(), cudaMemcpyHostToDevice),
            cudaSuccess);
  dense_patterns<Kind, M, N, WS, TmemA, Flags, BlockScaled, Sparse>
      <<<2, 128>>>(in, out);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<float> output(2 * M * N);
  ASSERT_EQ(
      cudaMemcpy(output.data(), out, output.size() * 4, cudaMemcpyDeviceToHost),
      cudaSuccess);
  for (unsigned cta = 0; cta < 2; ++cta)
    for (unsigned r = 0; r < M; ++r)
      for (unsigned n = 0; n < N; ++n) {
        float expected = 0;
        const unsigned ar = !TmemA    ? r
                            : WS      ? r + (n / (N / (128 / M))) * M
                            : M == 64 ? (r / 16) * 32 + r % 16 +
                                            (Flags & kUpperDatapaths ? 16 : 0)
                                      : r;
        float dot = 0;
        for (unsigned k = 0; k < K; ++k) {
          const unsigned physical_row = WS ? r + (n / (N / (128 / M))) * M : M == 128 ? r : r / 16 * 32 + r % 16 + (Flags & kUpperDatapaths ? 16 : 0);
          const unsigned bk = Sparse ? k / 2 * 4 + ((sparse_pattern(physical_row, k / 2) >> (k % 2 * 2)) & 3) : k;
          dot += (Flags & kNegateB ? 1 : -1) *
                 (Kind >= 4
                      ? packed_pattern(ar, k, false)
                      : pattern_a(ar, k, Kind < 2 && (Flags & kHalfOutput))) *
                 (Kind >= 4 ? packed_pattern(n, bk, true)
                            : float(int((n + bk) % 5) - 2));
        }
        expected = Flags & kHalfOutput
                       ? __half2float(__float2half(
                             __half2float(__float2half(dot)) + dot))
                       : (BlockScaled ? 4 : 2) * dot;
        ASSERT_EQ(output[(cta * M + r) * N + n], expected)
            << Kind << ':' << r << ':' << n;
      }
  EXPECT_EQ(cudaFree(in), cudaSuccess);
  EXPECT_EQ(cudaFree(out), cudaSuccess);
}
TEST(Tcgen05Mma, NegatedAccumulatorPredicate) {
  check_dense<0, 64, 16, false, false, kNegatedAccumulatorPredicate>();
  check_dense<1, 128, 16, false, false, kNegatedAccumulatorPredicate>();
}
TEST(Tcgen05Mma, DenseF16PatternsAndAccumulation) {
  check_dense<0, 64>();
  check_dense<0, 128>();
}
TEST(Tcgen05Mma, DenseBf16PatternsAndAccumulation) {
  check_dense<1, 64>();
  check_dense<1, 128>();
}
TEST(Tcgen05Mma, DenseE4M3PatternsAndAccumulation) { check_dense<2, 128>(); }
TEST(Tcgen05Mma, DenseE5M2PatternsAndAccumulation) { check_dense<3, 128>(); }
TEST(Tcgen05Mma, OrdinaryTmemFp8FormatsAndAccumulation) {
  check_dense<2, 128, 16, false, true>();
  check_dense<3, 128, 16, false, true>();
}
TEST(Tcgen05Mma, WsSharedF16ShapesAndAccumulation) {
  check_dense<0, 64, 64, true>();
  check_dense<0, 64, 128, true>();
  check_dense<0, 64, 256, true>();
}
TEST(Tcgen05Mma, WsTmemF16ShapesAndAccumulation) {
  check_dense<0, 64, 64, true, true>();
  check_dense<0, 64, 128, true, true>();
  check_dense<0, 64, 256, true, true>();
}
TEST(Tcgen05Mma, WsSharedBf16PatternsAndAccumulation) {
  check_dense<1, 64, 64, true>();
}
TEST(Tcgen05Mma, WsTmemBf16PatternsAndAccumulation) {
  check_dense<1, 64, 128, true, true>();
}
TEST(Tcgen05Mma, OrdinaryTmemF16LayoutsAndAccumulation) {
  check_dense<0, 64, 16, false, true>();
  check_dense<0, 64, 16, false, true, kUpperDatapaths>();
  check_dense<0, 128, 16, false, true>();
}
TEST(Tcgen05Mma, OrdinaryTmemBf16LayoutsAndAccumulation) {
  check_dense<1, 64, 16, false, true>();
  check_dense<1, 128, 16, false, true>();
}
TEST(Tcgen05Mma, F16OutputAndAccumulation) {
  check_dense<0, 64, 16, false, false, kHalfOutput>();
  check_dense<0, 128, 16, false, true, kHalfOutput>();
  check_dense<0, 64, 64, true, true, kHalfOutput>();
}
TEST(Tcgen05Mma, F16SharedTransposeCombinations) {
  check_dense<0, 64, 16, false, false, kTransposeA>();
  check_dense<0, 128, 16, false, false, kTransposeB>();
  check_dense<0, 64, 16, false, false, kTransposeA | kTransposeB | kNegateB>();
}
TEST(Tcgen05Mma, Bf16SharedTransposeCombinations) {
  check_dense<1, 128, 16, false, false, kTransposeA>();
  check_dense<1, 64, 16, false, false, kTransposeB>();
  check_dense<1, 128, 16, false, false, kTransposeA | kTransposeB | kNegateB>();
}
TEST(Tcgen05Mma, TmemATransposeBAndNegation) {
  check_dense<0, 128, 16, false, true, kTransposeB | kNegateB>();
  check_dense<1, 64, 64, true, true, kTransposeB>();
}
TEST(Tcgen05Mma, SwizzledKMajorSharedOperands) {
  check_dense<0, 64, 16, false, false, kSwizzle32>();
  check_dense<1, 128, 16, false, false, kSwizzle64>();
  check_dense<0, 128, 16, false, false, kSwizzle128>();
}
TEST(Tcgen05Mma, SwizzledMnMajorSharedOperands) {
  check_dense<0, 64, 16, false, false,
              kSwizzle32 | kTransposeA | kTransposeB>();
  check_dense<1, 128, 16, false, false,
              kSwizzle64 | kTransposeA | kTransposeB>();
  check_dense<0, 128, 16, false, false,
              kSwizzle128 | kTransposeA | kTransposeB>();
}
TEST(Tcgen05Mma, SwizzledNonPeriodAlignedStart) {
  check_dense<0, 64, 16, false, false, kSwizzle128 | kShiftBase>();
  check_dense<1, 128, 16, false, false,
              kSwizzle64 | kTransposeA | kTransposeB | kShiftBase>();
}
TEST(Tcgen05Mma, MnMajor128BWith32BAtoms) {
  check_dense<0, 64, 16, false, false,
              kSwizzle128Atom32 | kTransposeA | kTransposeB>();
  check_dense<1, 128, 16, false, false,
              kSwizzle128Atom32 | kTransposeA | kTransposeB | kShiftBase>();
}
TEST(Tcgen05Mma, SwizzledTmemAAndWs) {
  check_dense<0, 128, 16, false, true, kSwizzle128>();
  check_dense<1, 64, 64, true, false, kSwizzle64>();
  check_dense<0, 64, 64, true, true, kSwizzle128Atom32 | kTransposeB>();
}
}  // namespace

TEST(Tcgen05Mma, Fp8SmallShapesAndHalfAccumulator) {
  check_dense<2, 64, 8>();
  check_dense<3, 64, 24, false, true, kUpperDatapaths>();
  check_dense<2, 128, 16, false, true, kHalfOutput>();
}
TEST(Tcgen05Mma, Fp8TransposeLayouts) {
  check_dense<2, 128, 16, false, false, kTransposeA>();
  check_dense<3, 64, 24, false, false, kTransposeB>();
  check_dense<2, 128, 16, false, true, kTransposeB | kSwizzle64>();
}
template <unsigned Kind>
void check_packed_forms() {
  check_dense<Kind, 64, 8>();
  check_dense<Kind, 128, 16, false, true>();
  check_dense<Kind, 64, 24, false, false, kTransposeA | kTransposeB>();
  check_dense<Kind, 128, 16, false, true,
              kTransposeB | kSwizzle64 | kHalfOutput>();
}
TEST(Tcgen05Mma, E2M3PackedSharedAndTmemForms) { check_packed_forms<4>(); }
TEST(Tcgen05Mma, E3M2PackedSharedAndTmemForms) { check_packed_forms<5>(); }
TEST(Tcgen05Mma, E2M1PackedSharedAndTmemForms) { check_packed_forms<6>(); }

TEST(Tcgen05Mma, MixedTmemSmallFloatFormats) {
  check_dense<2, 128, 16, false, true, 0, true>();
  check_dense<3, 128, 16, false, true, 0, true>();
  check_dense<4, 128, 16, false, true, 0, true>();
  check_dense<5, 128, 16, false, true, 0, true>();
  check_dense<6, 128, 16, false, true, 0, true>();
}
TEST(Tcgen05Mma, MixedSharedTransposePacking) {
  check_dense<2, 128, 16, false, false, kTransposeA, true>();
  check_dense<4, 128, 16, false, false, kTransposeA | kTransposeB, true>();
  check_dense<5, 128, 16, false, false, kTransposeB, true>();
  check_dense<6, 128, 16, false, false, kTransposeA | kTransposeB, true>();
}
TEST(Tcgen05Mma, MixedTmemWithTransposedB) {
  check_dense<2, 128, 16, false, true, kTransposeB | kSwizzle32, true>();
  check_dense<4, 128, 16, false, true, kTransposeB | kSwizzle64, true>();
  check_dense<6, 128, 16, false, true, kTransposeB | kSwizzle64, true>();
}

TEST(Tcgen05SparseByteMma, Float8SharedAndTmem) {
  check_dense<2, 64, 8, false, false, 0, false, true>();
  check_dense<3, 128, 16, false, true, kTransposeB, false, true>();
}
TEST(Tcgen05SparseByteMma, Float8TransposeAndHalfOutput) {
  check_dense<2, 64, 24, false, false, kTransposeA | kTransposeB | kHalfOutput, false, true>();
  check_dense<3, 64, 16, false, true, kUpperDatapaths | kSwizzle64, false, true>();
}
TEST(Tcgen05SparseByteMma, PackedSmallFloatSharedAndTmem) {
  check_dense<4, 128, 16, false, false, kTransposeA | kTransposeB, false, true>();
  check_dense<4, 64, 16, false, true, 0, false, true>();
  check_dense<5, 64, 16, false, false, kSwizzle128, false, true>();
  check_dense<5, 128, 16, false, true, kTransposeB, false, true>();
  check_dense<6, 128, 16, false, false, kTransposeA, false, true>();
  check_dense<6, 64, 16, false, true, kUpperDatapaths | kTransposeB, false, true>();
}

TEST(Tcgen05SparseHalfMma, F16SharedTransposeAndSelectors) {
  check_dense<0, 64, 16, false, false, kSparseSelector1, false, true>();
  check_dense<0, 128, 24, false, false, kTransposeA | kTransposeB, false, true>();
  check_dense<0, 128, 16, false, false, kHalfOutput | kSparseSelector1 | kSwizzle64, false, true>();
}
TEST(Tcgen05SparseHalfMma, Bf16SharedAndTmem) {
  check_dense<1, 128, 16, false, false, kTransposeA | kSparseSelector1, false, true>();
  check_dense<1, 64, 16, false, true, kUpperDatapaths | kTransposeB, false, true>();
  check_dense<1, 128, 16, false, true, kSparseSelector1 | kSwizzle128, false, true>();
}
TEST(Tcgen05SparseHalfMma, F16TmemAlignmentAndHalfOutput) {
  check_dense<0, 64, 16, false, true, kUpperDatapaths | kHalfOutput | kSparseSelector1, false, true>();
  check_dense<0, 128, 24, false, true, kTransposeB, false, true>();
}

TEST(Tcgen05SparseScaledMma, MixedSingleSharedFormatsAndTranspose) {
  check_dense<2, 128, 8, false, false, 0, true, true>();
  check_dense<4, 128, 32, false, false, kTransposeA | kTransposeB, true, true>();
  check_dense<6, 128, 64, false, false, kSwizzle64, true, true>();
}
TEST(Tcgen05SparseScaledMma, MixedSingleTmemFormats) {
  check_dense<3, 128, 16, false, true, 0, true, true>();
  check_dense<5, 128, 32, false, true, kTransposeB, true, true>();
  check_dense<6, 128, 64, false, true, kSwizzle64, true, true>();
}

TEST(Tcgen05WsShape, M32SharedAndTmemF16) {
  check_dense<0, 32, 64, true>();
  check_dense<0, 32, 128, true, true>();
  check_dense<0, 32, 256, true, true, kHalfOutput>();
}
TEST(Tcgen05WsShape, M128SharedAndTmemF16) {
  check_dense<0, 128, 64, true>();
  check_dense<0, 128, 128, true, true>();
  check_dense<0, 128, 256, true, true, kHalfOutput>();
}
TEST(Tcgen05WsShape, M32Bf16TransposeAndSwizzle) {
  check_dense<1, 32, 64, true, false, kTransposeA | kTransposeB>();
  check_dense<1, 32, 256, true, true, kSwizzle128 | kTransposeB>();
}
TEST(Tcgen05WsShape, M128Bf16TransposeAndSwizzle) {
  check_dense<1, 128, 128, true, false, kSwizzle64>();
  check_dense<1, 128, 256, true, true, kSwizzle128 | kTransposeB>();
}

TEST(Tcgen05WsTypes, Fp8AllShapesAndOutputs) {
  check_dense<2, 32, 64, true>();
  check_dense<3, 64, 128, true, true>();
  check_dense<2, 128, 256, true, true>();
  check_dense<3, 32, 128, true, false, kHalfOutput>();
}
TEST(Tcgen05WsTypes, PackedSmallFloatLayouts) {
  check_dense<4, 32, 64, true, false, kTransposeA | kTransposeB>();
  check_dense<5, 64, 128, true, true, kTransposeB>();
  check_dense<6, 128, 256, true, true>();
}
TEST(Tcgen05WsTypes, SparseHalfPhysicalPartitions) {
  check_dense<0, 32, 64, true, false, kSparseSelector1, false, true>();
  check_dense<1, 64, 128, true, true, 0, false, true>();
  check_dense<0, 128, 64, true, true, kHalfOutput | kTransposeB, false, true>();
}
TEST(Tcgen05WsTypes, SparseBytePhysicalPartitions) {
  check_dense<2, 32, 64, true, false, 0, false, true>();
  check_dense<3, 64, 128, true, true, 0, false, true>();
  check_dense<4, 128, 64, true, false, kTransposeB, false, true>();
  check_dense<5, 32, 128, true, true, 0, false, true>();
  check_dense<6, 64, 64, true, true, 0, false, true>();
}

TEST(Tcgen05Mma, DescriptorPatternPhasesAndInteriorSubtiles) {
  constexpr unsigned Phases = (1u << 16) | (3u << 19);
  check_dense<0,128,16,false,false,kSwizzle32 | Phases>();
  check_dense<1,64,16,false,false,kSwizzle64 | Phases | kShiftBase>();
  check_dense<0,128,16,false,false,kSwizzle128 | (7u<<16) | (5u<<19)>();
  check_dense<1,128,16,false,false,kSwizzle128Atom32 | Phases | kTransposeA | kTransposeB>();
  check_dense<0,64,16,false,false,kSwizzle128Atom32 | Phases | kTransposeA | kTransposeB | kShiftBase>();
  check_dense<2,128,16,false,false,kSwizzle64 | Phases>();
  check_dense<4,128,16,false,false,kSwizzle32 | Phases>();
  check_dense<6,128,16,false,false,kSwizzle128 | Phases | kTransposeA | kTransposeB,true>();
}
