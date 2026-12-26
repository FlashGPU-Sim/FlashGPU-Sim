#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <vector>

// All kinds consume the same eight physical TMEM columns: K16 x16b or K8 x32b.
template <unsigned Kind, unsigned Shift, bool HalfD = false>
__global__ void scale_d_mma(float *out) {
  __shared__ __align__(16) unsigned b[64];
  __shared__ __align__(8) unsigned long long barrier;
  __shared__ unsigned tmem;
  const unsigned t = threadIdx.x;
  if (t < 64) b[t] = Kind == 2 ? 0x40000000u : 0x40004000u;
  const unsigned bar = (unsigned)__cvta_generic_to_shared(&barrier);
  if (!t)
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(bar) : "memory");
  if (t < 32)
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],32;" ::
            "r"((unsigned)__cvta_generic_to_shared(&tmem))
        : "memory");
  __syncthreads();
  const float value = float(t % 4 + 1);
  const unsigned half_bits = Kind == 1
                                 ? __float_as_uint(value) >> 16
                                 : __half_as_ushort(__float2half_rn(value));
  const unsigned bits =
      Kind == 2 ? __float_as_uint(value) : half_bits | (half_bits << 16);
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x8.b32 [%0],{%1,%1,%1,%1,%1,%1,%1,%1};" ::
          "r"(tmem + 16),
      "r"(bits)
      : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  for (unsigned round = 0; round < 2; ++round) {
    if (!t) {
      const unsigned long long bd =
          ((unsigned)__cvta_generic_to_shared(b) >> 4) | (8ull << 16) |
          (16ull << 32) | (1ull << 46);
      const unsigned desc = (8u << 24) | (1u << 17) | (HalfD ? 0 : 0x10) |
                            (Kind << 7) | (Kind << 10);
#define ISSUE_SCALE_D(KIND)                                      \
  asm volatile(                                                  \
      "{ .reg .pred p; setp.ne.u32 p,%4,0; "                     \
      "tcgen05.mma.cta_group::1.kind::" KIND                     \
      " [%0],[%1],%2,%3,p,%5; }" ::"r"(tmem),                    \
      "r"(tmem + 16), "l"(bd), "r"(desc), "r"(round), "n"(Shift) \
      : "memory")
      if constexpr (Kind == 2) {
        ISSUE_SCALE_D("tf32");
      } else {
        ISSUE_SCALE_D("f16");
      }
#undef ISSUE_SCALE_D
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
  unsigned v[8];
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]),
        "=r"(v[6]), "=r"(v[7])
      : "r"(tmem));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  for (unsigned i = 0; i < 8; ++i)
    out[t * 8 + i] =
        HalfD ? __half2float(__ushort_as_half(v[i])) : __uint_as_float(v[i]);
  __syncthreads();
  if (t < 32) {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::
                     : "memory");
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,32;" ::"r"(tmem)
        : "memory");
  }
}
template <unsigned Kind, unsigned Shift, bool HalfD = false>
void check_scale_d() {
  float *dst = nullptr;
  ASSERT_EQ(cudaMalloc(&dst, 128 * 8 * sizeof(float)), cudaSuccess);
  scale_d_mma<Kind, Shift, HalfD><<<1, 128>>>(dst);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<float> values(128 * 8);
  ASSERT_EQ(cudaMemcpy(values.data(), dst, values.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (unsigned row = 0; row < 128; ++row) {
    float expected = (Kind == 2 ? 16.0f : 32.0f) * (row % 4 + 1) *
                     (1.0f + 1.0f / (1u << Shift));
    if constexpr (HalfD) expected = __half2float(__float2half_rn(expected));
    for (unsigned col = 0; col < 8; ++col)
      EXPECT_EQ(values[row * 8 + col], expected) << row << ':' << col;
  }
  ASSERT_EQ(cudaFree(dst), cudaSuccess);
}
TEST(Tcgen05Mma, ScaleInputDHalfBfloatAndTf32) {
  check_scale_d<0, 0>();
  check_scale_d<0, 1>();
  check_scale_d<1, 15>();
  check_scale_d<2, 1>();
  check_scale_d<2, 15>();
  check_scale_d<0, 1, true>();
}
