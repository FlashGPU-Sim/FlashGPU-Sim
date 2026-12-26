#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <vector>

template <unsigned Kind>
__device__ unsigned pair_element(float value) {
  if constexpr (Kind == 2) return __float_as_uint(value);
  // All probe values are positive, normal and exactly representable. Build
  // their bytes without introducing an unrelated packed CVT into this fixture.
  const unsigned bits = __float_as_uint(value);
  constexpr unsigned mantissa = Kind == 0 ? 3 : 2;
  constexpr unsigned bias = Kind == 0 ? 7 : 15;
  return (((bits >> 23) - 127 + bias) << mantissa) |
         ((bits & 0x7fffffu) >> (23 - mantissa));
}
template <unsigned Kind>
__device__ unsigned pair_a_word(float value) {
  const unsigned bits = pair_element<Kind>(value);
  return Kind == 2 ? bits : bits * 0x01010101u;
}

// Distinct CTA/cluster values and physical TMEM halves expose Layout B
// aliasing.
template <unsigned M, unsigned N, bool TmemA, bool Masked, unsigned Shift = 0,
          unsigned Kind = 2>
__global__ __cluster_dims__(2, 1, 1) void paired_unscaled_mma(float *out) {
  __shared__ __align__(16) unsigned a[M / 2 * 8], b[N / 2 * 8];
  __shared__ __align__(8) unsigned long long barrier;
  __shared__ unsigned tmem;
  const unsigned t = threadIdx.x, rank = blockIdx.x % 2;
  for (unsigned i = t; i < M / 2 * 8; i += 128) {
    const unsigned row = i / 8, k = i % 8;
    const float value =
        float((rank + 1) * (row % 4 + 1) * (blockIdx.x / 2 + 1));
    a[(row / 8) * 64 + (k / 4) * 32 + (row % 8) * 4 + k % 4] =
        pair_a_word<Kind>(value);
  }
  for (unsigned i = t; i < N / 2 * 8; i += 128) {
    const unsigned row = i / 8, k = i % 8;
    unsigned bits = 0;
    if constexpr (Kind == 2)
      bits = pair_element<Kind>(float((rank + 1) * (k % 4 + 1)));
    else
      for (unsigned elem = 0; elem < 4; ++elem)
        bits |= pair_element<Kind>(float((rank + 1) * (elem + 1)))
                << (8 * elem);
    b[(row / 8) * 64 + (k / 4) * 32 + (row % 8) * 4 + k % 4] = bits;
  }
  const unsigned bar = (unsigned)__cvta_generic_to_shared(&barrier);
  if (!t)
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(bar) : "memory");
  if (t < 32)
    asm volatile(
        "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0],128;" ::
            "r"((unsigned)__cvta_generic_to_shared(&tmem))
        : "memory");
  __syncthreads();
  if constexpr (TmemA) {
    const unsigned bits = pair_a_word<Kind>(
        float((rank + 1) * (t % 4 + 1) * (blockIdx.x / 2 + 1) *
              (M == 128 ? t / 64 + 1 : 1)));
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x8.b32 "
        "[%0],{%1,%1,%1,%1,%1,%1,%1,%1};" ::"r"(tmem + 64),
        "r"(bits)
        : "memory");
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  }
  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile(
      "barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::
          : "memory");
  for (unsigned round = 0; round < 2; ++round) {
    // A nonzero issuing lane exercises uniform operand publication as well.
    if (t == 3 && !rank) {
      const unsigned long long ad =
          ((unsigned)__cvta_generic_to_shared(a) >> 4) | (8ull << 16) |
          (16ull << 32) | (1ull << 46);
      const unsigned long long bd =
          ((unsigned)__cvta_generic_to_shared(b) >> 4) | (8ull << 16) |
          (16ull << 32) | (1ull << 46);
      const unsigned desc = ((M / 16) << 24) | ((N / 8) << 17) | 0x10 |
                            (Kind << 7) | (Kind << 10) |
                            (1u << 13);  // negate A
      const unsigned mask = Masked && round ? 1 : 0;
#define ISSUE_DENSE(KIND, SCALE, A, CONSTRAINT, VALUE)              \
  asm volatile(                                                     \
      "{ .reg .pred p; setp.ne.u32 p,%4,0; "                        \
      "tcgen05.mma.cta_group::2.kind::" KIND " [%0]," A             \
      ",%2,%3,"                                                     \
      "{%5,%6,%7,%8,%8,%7,%6,%5},p" SCALE "; }" ::"r"(tmem),        \
      CONSTRAINT(VALUE), "l"(bd), "r"(desc), "r"(round), "r"(mask), \
      "r"(mask << 1), "r"(mask << 2), "r"(mask << 3), "n"(Shift)    \
      : "memory")
      if constexpr (TmemA) {
        if constexpr (Kind == 2) {
          ISSUE_DENSE("tf32", ",%9", "[%1]", "r", tmem + 64);
        } else {
          ISSUE_DENSE("f8f6f4", "", "[%1]", "r", tmem + 64);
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
  for (unsigned part = 0; part < (M == 128 ? N / 16 : N / 8); ++part) {
    unsigned v[8];
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]),
          "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
        : "r"(tmem + part * 8));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    const unsigned row = blockIdx.x * (M / 2) + (M == 128 ? t % 64 : t);
    const unsigned col = (M == 128 ? (t / 64) * (N / 2) : 0) + part * 8;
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
        "tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0,128;" ::"r"(tmem)
        : "memory");
  }
}

template <unsigned M, unsigned N, bool TmemA, bool Masked = false,
          unsigned Shift = 0, unsigned Kind = 2>
void check_unscaled_pair() {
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
  ASSERT_EQ(
      cudaLaunchKernelEx(
          &cfg, paired_unscaled_mma<M, N, TmemA, Masked, Shift, Kind>, dst),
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
          M == 128 ? row % 64 + (col / (N / 2)) * 64 : row % 128;
      const unsigned mask_bit = rank ? 3 - lane / 32 : lane / 32;
      const bool masked = Masked && lane % 32 == mask_bit;
      const float dot = (Kind == 2 ? -20.0f : -80.0f) * (rank + 1) *
                        (row % 4 + 1) * (row / M + 1) * (col / (N / 2) + 1) *
                        (TmemA && M == 128 ? col / (N / 2) + 1 : 1);
      EXPECT_EQ(values[row * N + col],
                (masked ? 1.0f : 1.0f + 1.0f / (1u << Shift)) * dot)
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
