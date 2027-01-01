#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <cmath>
#include <vector>
#include "mma_test_layout.h"

namespace {
// Independent host oracle: signed powers of two, varying along rows and K.
// Compact Blackwell sparse FP4 selects two pairs from each eight elements;
// mixed sparse selects two individual elements from each four.
unsigned pattern(unsigned row, unsigned chunk) {
  constexpr unsigned table[] = {4, 8, 12, 9, 13, 6, 14};
  return table[(row * 3 + chunk) % 7];
}
float value(unsigned row, unsigned k) {
  return float(1u << ((row + k / 3) % 2)) * ((row + k) % 3 ? 1 : -1);
}
template <unsigned Format>
unsigned encode(unsigned row, unsigned k) {
  constexpr unsigned one = Format == 0   ? 56
                           : Format == 1 ? 60
                           : Format == 3 ? 8
                           : Format == 4 ? 12
                                         : 2;
  constexpr unsigned delta = Format == 0   ? 8
                             : Format == 1 ? 4
                             : Format == 3 ? 8
                             : Format == 4 ? 4
                                           : 2;
  constexpr unsigned sign = Format < 2 ? 128 : Format == 5 ? 8 : 32;
  return one + delta * ((row + k / 3) % 2) + ((row + k) % 3 ? 0 : sign);
}
int scale_exp(unsigned row, unsigned block, bool is_b) {
  return int((row + block * (is_b ? 2 : 1)) % 3) - 1;
}

template <unsigned Group, bool Compact, bool TmemA, unsigned Mode,
          unsigned Format, unsigned N>
struct Shape {
  static constexpr unsigned M = Group * 128, K = Compact ? 128 : 64;
  static constexpr unsigned Block = Mode == 1 || Mode == 2 ? 16 : 32;
  static constexpr unsigned Blocks = K / (2 * Block);
  static constexpr unsigned AId = Compact ? (Block == 16 ? 0 : 2) : 1;
  static constexpr unsigned BId = Compact ? (Block == 16 ? 0 : 2) : 3;
  static constexpr unsigned Bits = Compact || Format == 5 ? 4
                                   : Format < 2           ? 8
                                                          : 6;
  using A = MmaTestLayout<0, false, 128, 32, 1>;
  using B = MmaTestLayout<0, false, N / Group, 64, 1>;
  static constexpr unsigned Stride = A::Storage + B::Storage + 1024;
};

template <unsigned Group, bool Compact, bool TmemA, unsigned Mode,
          unsigned Format, unsigned N>
__global__ __cluster_dims__(Group, 1,
                            1) void sparse_scaled(const unsigned char *input,
                                                  float *out) {
  using S = Shape<Group, Compact, TmemA, Mode, Format, N>;
  using A = typename S::A;
  using B = typename S::B;
  __shared__ __align__(16) unsigned char a[A::Storage], b[B::Storage];
  __shared__ __align__(8) unsigned long long barrier;
  __shared__ unsigned base;
  const unsigned t = threadIdx.x, rank = blockIdx.x % Group;
  input += blockIdx.x * S::Stride;
  for (unsigned i = t; i < A::Storage; i += 128) a[i] = input[i];
  for (unsigned i = t; i < B::Storage; i += 128) b[i] = input[A::Storage + i];
  const unsigned bp = (unsigned)__cvta_generic_to_shared(&barrier);
  if (!t)
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(bp) : "memory");
  if (t < 32) {
    if constexpr (Group == 1)
      asm volatile(
          "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],512;" ::
              "r"((unsigned)__cvta_generic_to_shared(&base))
          : "memory");
    else
      asm volatile(
          "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0],512;" ::
              "r"((unsigned)__cvta_generic_to_shared(&base))
          : "memory");
  }
  __syncthreads();
  if constexpr (TmemA) {
    for (unsigned c = 0; c < 8; ++c) {
      const unsigned word =
          *reinterpret_cast<const unsigned *>(a + A::offset(t, c * 4));
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::"r"(
                       base + 256 + c),
                   "r"(word)
                   : "memory");
    }
  }
  for (unsigned col = 0; col < 4; ++col) {
    const unsigned row = t % 32 + col * 32;
    unsigned sa = 0, sb = 0;
    for (unsigned j = 0; j < 4; ++j) {
      const int ae = int((blockIdx.x * 128 + row + j) % 3) - 1;
      const int be = int((row + j * 2) % 3) - 1;
      sa |= (Mode == 2 ? unsigned(0x38 + ae * 8) : unsigned(127 + ae))
            << (j * 8);
      sb |= (Mode == 2 ? unsigned(0x38 + be * 8) : unsigned(127 + be))
            << (j * 8);
    }
    asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::"r"(
                     base + 384 + col),
                 "r"(sa)
                 : "memory");
    asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::"r"(
                     base + 392 + col),
                 "r"(sb)
                 : "memory");
  }
  const auto *meta =
      reinterpret_cast<const unsigned *>(input + A::Storage + B::Storage);
  for (unsigned c = 0; c < 2; ++c) {
    const unsigned word = meta[t * 2 + c];
    asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::"r"(
                     base + 400 + c),
                 "r"(word)
                 : "memory");
  }
  asm volatile(
      "tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;" ::
          : "memory");
  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if constexpr (Group == 2)
    asm volatile(
        "barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::
            : "memory");
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  if (t == 5 && !rank) {
    const unsigned long long ad = ((unsigned)__cvta_generic_to_shared(a) >> 4) |
                                  (uint64_t(A::Lbo / 16) << 16) |
                                  (uint64_t(A::Sbo / 16) << 32) | (1ull << 46);
    const unsigned long long bd = ((unsigned)__cvta_generic_to_shared(b) >> 4) |
                                  (uint64_t(B::Lbo / 16) << 16) |
                                  (uint64_t(B::Sbo / 16) << 32) | (1ull << 46);
    constexpr unsigned type = Compact ? 1 : Format;
    const unsigned desc = (Group << 27) | ((N / 8) << 17) |
                          (unsigned(Mode != 2) << 23) | (type << 7) |
                          (type << 10) | (S::AId << 29) | (S::BId << 4) | 4;
#define MMA(G, KIND, BLOCK, ALIAS, OP, C, V)                              \
  asm volatile(                                                           \
      "{ .reg .pred p; mov.pred p,0; "                                    \
      "tcgen05.mma.sp.cta_group::" G ".kind::" KIND ".block_scale." BLOCK \
      " [%0]," OP                                                         \
      ",%2,[%6],%3,[%4],[%5],p; mov.pred p,1; "                           \
      "tcgen05.mma.sp.cta_group::" G ".kind::" KIND ".block_scale." ALIAS \
      " [%0]," OP ",%2,[%6],%3,[%4],[%5],p; }" ::"r"(base),               \
      C(V), "l"(bd), "r"(desc), "r"(base + 384), "r"(base + 392),         \
      "r"(base + 400)                                                     \
      : "memory")
#define SOURCE(G, KIND, BLOCK, ALIAS)                    \
  if constexpr (TmemA) {                                 \
    MMA(G, KIND, BLOCK, ALIAS, "[%1]", "r", base + 256); \
  } else {                                               \
    MMA(G, KIND, BLOCK, ALIAS, "%1", "l", ad);           \
  }
#define GROUP(G)                                       \
  if constexpr (!Compact) {                            \
    SOURCE(G, "mxf8f6f4", "block32", "scale_vec::1X"); \
  } else if constexpr (S::Block == 16) {               \
    SOURCE(G, "mxf4nvf4", "block16", "scale_vec::4X"); \
  } else if constexpr (Mode == 3) {                    \
    SOURCE(G, "mxf4nvf4", "block32", "scale_vec::2X"); \
  } else {                                             \
    SOURCE(G, "mxf4", "block32", "scale_vec::2X");     \
  }
    if constexpr (Group == 1) {
      GROUP("1");
    } else {
      GROUP("2");
    }
#undef GROUP
#undef SOURCE
#undef MMA
    if constexpr (Group == 1)
      asm volatile(
          "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 "
          "[%0];" ::"r"(bp)
          : "memory");
    else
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
  for (unsigned col = 0; col < N; ++col) {
    unsigned v;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0},[%1];"
                 : "=r"(v)
                 : "r"(base + col));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    out[(blockIdx.x * 128 + t) * N + col] = __uint_as_float(v);
  }
  __syncthreads();
  if constexpr (Group == 2)
    asm volatile(
        "barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::
            : "memory");
  if (t < 32) {
    if constexpr (Group == 1)
      asm volatile(
          "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned; "
          "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,512;" ::"r"(base)
          : "memory");
    else
      asm volatile(
          "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned; "
          "tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0,512;" ::"r"(base)
          : "memory");
  }
}

template <unsigned Group, bool Compact, bool TmemA, unsigned Mode = 0,
          unsigned Format = 5, unsigned N = 32>
void check() {
  using S = Shape<Group, Compact, TmemA, Mode, Format, N>;
  using A = typename S::A;
  using B = typename S::B;
  std::vector<unsigned char> input(2 * Group * S::Stride);
  for (unsigned cta = 0; cta < 2 * Group; ++cta) {
    auto *image = input.data() + cta * S::Stride;
    for (bool is_b : {false, true}) {
      const unsigned rows = is_b ? N / Group : 128,
                     ksize = is_b ? S::K : S::K / 2;
      for (unsigned r = 0; r < rows; ++r)
        for (unsigned k = 0; k < ksize; ++k) {
          const unsigned row = is_b ? (cta % Group) * rows + r : cta * rows + r;
          const unsigned raw = encode<Compact ? 5 : Format>(row, k);
          unsigned byte, shift, bits = S::Bits, container = raw;
          if (TmemA && !is_b && !Compact) {
            byte = k;
            shift = 0;
            bits = 8;
            if (Format == 5) container <<= 2;
          } else {
            byte = Compact ? k * bits / 8 : (k / 16) * 16 + (k % 16) * bits / 8;
            shift = (k * bits) % 8;
          }
          const unsigned offset =
              is_b ? A::Storage + B::offset(r, byte) : A::offset(r, byte);
          image[offset] |= container << shift;
          if (shift + bits > 8) image[offset + 1] |= container >> (8 - shift);
        }
    }
    auto *meta = reinterpret_cast<unsigned *>(image + A::Storage + B::Storage);
    for (unsigned r = 0; r < 128; ++r)
      for (unsigned c = 0; c < 16; ++c)
        meta[r * 2 + c / 8] |= pattern(cta * 128 + r, c) << (c % 8 * 4);
  }
  unsigned char *in;
  float *out;
  ASSERT_EQ(cudaMalloc(&in, input.size()), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&out, 2 * S::M * N * 4), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(in, input.data(), input.size(), cudaMemcpyHostToDevice),
            cudaSuccess);
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(2 * Group, 1, 1);
  cfg.blockDim = dim3(128, 1, 1);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {Group, 1, 1};
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  ASSERT_EQ(
      cudaLaunchKernelEx(
          &cfg, sparse_scaled<Group, Compact, TmemA, Mode, Format, N>, in, out),
      cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<float> result(2 * S::M * N);
  ASSERT_EQ(
      cudaMemcpy(result.data(), out, result.size() * 4, cudaMemcpyDeviceToHost),
      cudaSuccess);
  for (unsigned row = 0; row < 2 * S::M; ++row)
    for (unsigned col = 0; col < N; ++col) {
      float expected = 0;
      constexpr unsigned pair = Compact ? 2 : 1;
      for (unsigned k = 0; k < S::K / 2; ++k) {
        const unsigned chunk = k / (2 * pair), element = (k / pair) % 2;
        const unsigned bk =
            chunk * 4 * pair +
            ((pattern(row, chunk) >> (element * 2)) & 3) * pair + k % pair;
        const unsigned block = bk / (2 * S::Block);
        expected += value(row, k) * value(col, bk) *
                    std::ldexp(1.0f, scale_exp(row, block + S::AId, false) +
                                         scale_exp(col, block + S::BId, true));
      }
      ASSERT_EQ(result[row * N + col], 2 * expected)
          << Group << ':' << Compact << ':' << Mode << ':' << row << ':' << col;
    }
  EXPECT_EQ(cudaFree(in), cudaSuccess);
  EXPECT_EQ(cudaFree(out), cudaSuccess);
}
}  // namespace

TEST(Tcgen05SparseScaledMma, CompactSingleSharedAndTmem) {
  check<1, true, false>();
  check<1, true, true>();
}
TEST(Tcgen05SparseScaledMma, CompactPairSharedAndTmem) {
  check<2, true, false>();
  check<2, true, true>();
}
TEST(Tcgen05SparseScaledMma, Nvfp4SingleBlock16ScaleFormats) {
  check<1, true, false, 1>();
  check<1, true, true, 2>();
}
TEST(Tcgen05SparseScaledMma, Nvfp4PairBlock16ScaleFormats) {
  check<2, true, true, 1>();
  check<2, true, false, 2>();
}
TEST(Tcgen05SparseScaledMma, Nvfp4Block32Aliases) {
  check<1, true, false, 3>();
  check<2, true, true, 3>();
}
TEST(Tcgen05SparseScaledMma, MixedPairFormatsSharedAndTmem) {
  check<2, false, false, 0, 0>();
  check<2, false, true, 0, 1>();
  check<2, false, false, 0, 3>();
  check<2, false, true, 0, 4>();
  check<2, false, false>();
  check<2, false, true>();
}
