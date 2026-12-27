#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <vector>
#include "mma_test_layout.h"

namespace {
template <unsigned M, unsigned N, bool TmemA, bool Sparse, bool TransposeA,
          bool TransposeB, bool Selector>
__global__ void ws_tf32(float *out) {
  constexpr unsigned K = Sparse ? 16 : 8, PN = N / (128 / M);
  using A = MmaTestLayout<(TransposeA ? 1 : 0), TransposeA, M, 8, 4>;
  using B = MmaTestLayout<(TransposeB ? 1 : 0), TransposeB, N, K, 4>;
  static_assert(!TmemA || !TransposeA);
  __shared__ __align__(1024) unsigned char a[A::Storage];
  __shared__ __align__(1024) unsigned char b[B::Storage];
  __shared__ unsigned base;
  __shared__ __align__(8) unsigned long long barrier;
  const unsigned t = threadIdx.x, bp = __cvta_generic_to_shared(&barrier);
  for (unsigned i = t; i < M * 8; i += 128)
    *reinterpret_cast<float *>(a + A::offset(i / 8, i % 8)) = float(i / 8 + i % 8 + 1);
  for (unsigned i = t; i < N * K; i += 128)
    *reinterpret_cast<float *>(b + B::offset(i / K, i % K)) = float(int(i / K % 7) - int(i % K));
  if (!t) asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(bp) : "memory");
  if (t < 32)
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],512;" ::
        "r"((unsigned)__cvta_generic_to_shared(&base)) : "memory");
  __syncthreads();
  if constexpr (TmemA)
    for (unsigned k = 0; k < 8; ++k) {
      const unsigned value = __float_as_uint(float(t + k + 1)) | 0x123u;
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::
          "r"(base + 256 + k), "r"(value) : "memory");
    }
  if constexpr (Sparse)
    for (unsigned word = 0; word < 2; ++word) {
      unsigned packed = 0;
      for (unsigned slot = 0; slot < 8; ++slot) {
        const unsigned row = t / 16 * 16 + t % 8 + slot / 4 * 8;
        const unsigned chunk = t % 16 / 8 * 4 + slot % 4;
        if (word == unsigned(Selector)) packed |= ((row + chunk) % 2 ? 14u : 4u) << (slot * 4);
      }
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::
          "r"(base + 272 + word), "r"(packed) : "memory");
    }
  asm volatile("tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  for (unsigned round = 0; round < 4; ++round) {
    // Keep B unchanged through fill/use/lastuse; change only for discard.
    if (round == 3)
      for (unsigned i = t; i < B::Storage; i += 128) b[i] = 0;
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (t == 3) {
      const unsigned long long ad = (__cvta_generic_to_shared(a) >> 4) |
          (uint64_t(A::Lbo / 16) << 16) | (uint64_t(A::Sbo / 16) << 32) | (1ull << 46) | (uint64_t(TransposeA ? 1 : 0) << 61);
      const unsigned long long bd = (__cvta_generic_to_shared(b) >> 4) |
          (uint64_t(B::Lbo / 16) << 16) | (uint64_t(B::Sbo / 16) << 32) | (1ull << 46) | (uint64_t(TransposeB ? 1 : 0) << 61);
      const unsigned desc = (M / 16 << 24) | (N / 8 << 17) | 0x10 | (2 << 7) | (2 << 10) |
          (unsigned(TransposeA) << 15) | (unsigned(TransposeB) << 16) |
          (Sparse ? 4u | unsigned(Selector) : 0u);
#define OP(SP, COL, AOP, C, V, META) \
      asm volatile("{ .reg .pred p; setp.ne.u32 p,%4,0; " \
        "tcgen05.mma.ws." SP "cta_group::1.kind::tf32.collector::b3::" COL \
        " [%0]," AOP ",%2," META "%3,p; }" :: "r"(base), C(V), "l"(bd), \
        "r"(desc), "r"(round), "r"(base + 272) : "memory")
#define ISSUE(COL) \
      if constexpr (Sparse) { \
        if constexpr (TmemA) { OP("sp.",COL,"[%1]","r",base + 256,"[%5],"); } \
        else { OP("sp.",COL,"%1","l",ad,"[%5],"); } \
      } else { \
        if constexpr (TmemA) { OP("",COL,"[%1]","r",base + 256,""); } \
        else { OP("",COL,"%1","l",ad,""); } \
      }
      if (round == 0) { ISSUE("fill") }
      else if (round == 1) { ISSUE("use") }
      else if (round == 2) { ISSUE("lastuse") }
      else { ISSUE("discard") }
#undef ISSUE
#undef OP
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" :: "r"(bp) : "memory");
    }
    asm volatile("{ .reg .pred p; retry: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra retry; }" ::
        "r"(bp), "r"(round & 1) : "memory");
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    __syncthreads();
  }
  for (unsigned col = 0; col < PN; ++col) {
    unsigned value;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0},[%1];" : "=r"(value) : "r"(base + col));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    out[(blockIdx.x * M + t % M) * N + t / M * PN + col] = __uint_as_float(value);
  }
  __syncthreads();
  if (t < 32)
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,512; tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::
        "r"(base) : "memory");
}
template <unsigned M, unsigned N, bool TA, bool Sparse = false, bool TransposeA = false,
          bool TransposeB = false, bool Selector = false>
void check() {
  float *dst;
  ASSERT_EQ(cudaMalloc(&dst, 2 * M * N * 4), cudaSuccess);
  ws_tf32<M,N,TA,Sparse,TransposeA,TransposeB,Selector><<<2,128>>>(dst);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<float> output(2*M*N);
  ASSERT_EQ(cudaMemcpy(output.data(), dst, output.size()*4, cudaMemcpyDeviceToHost), cudaSuccess);
  for (unsigned cta=0;cta<2;++cta)
    for (unsigned row=0;row<M;++row)
      for (unsigned col=0;col<N;++col) {
        const unsigned physical = row + col/(N/(128/M))*M;
        float expected=0;
        for (unsigned k=0;k<8;++k) {
          const unsigned bk=Sparse ? 2*k+(physical+k)%2 : k;
          expected += float((TA ? physical : row)+k+1)*float(int(col%7)-int(bk));
        }
        ASSERT_EQ(output[(cta*M+row)*N+col],3*expected) << row << ':' << col;
      }
  EXPECT_EQ(cudaFree(dst), cudaSuccess);
}
TEST(Tcgen05WsTypes, Tf32CollectorsSharedAndTmemShapes) {
  check<32,64,false>();
  check<64,128,true>();
  check<128,256,true>();
}
TEST(Tcgen05WsTypes, Tf32CollectorsTransposeAndSparse) {
  check<32,128,false,false,true,true>();
  check<64,64,true,false,false,true>();
  check<32,64,true,true,false,true,true>();
  check<64,128,false,true,true,false,false>();
  check<128,128,true,true,false,false,true>();
}
} // namespace
