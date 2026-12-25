
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CHECK(x)                                              \
  do {                                                        \
    auto e = (x);                                             \
    if (e != cudaSuccess) {                                   \
      fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); \
      exit(1);                                                \
    }                                                         \
  } while (0)
__device__ __forceinline__ unsigned long long ready_clock(unsigned addr) {
  unsigned long long t;
  asm volatile(
      "{.reg .u32 x; .reg .pred p; ld.shared.u32 x,[%1]; setp.eq.u32 "
      "p,x,0xffffffff; @p bra A; mov.u64 %0,%%clock64; bra B; A: mov.u64 "
      "%0,%%clock64; add.u64 %0,%0,1; B:}"
      : "=l"(t)
      : "r"(addr)
      : "memory");
  return t;
}
__device__ __forceinline__ unsigned long long alu_clock(unsigned x) {
  unsigned long long t;
  asm volatile(
      "{.reg .pred p; setp.eq.u32 p,%1,0xffffffff; @p bra A; mov.u64 "
      "%0,%%clock64; bra B; A: mov.u64 %0,%%clock64; add.u64 %0,%0,1; B:}"
      : "=l"(t)
      : "r"(x)
      : "memory");
  return t - (x == 0xffffffffu);
}
template <int N, int Fence>
__device__ __forceinline__ void stores(unsigned addr, unsigned lane,
                                       unsigned count) {
#pragma unroll
  for (int i = 0; i < N; ++i) {
    unsigned data = lane + 1 + i;
    asm volatile(
        "{.reg .pred p; setp.lt.u32 p,%2,%3; @p st.volatile.shared.u32 "
        "[%0],%1;}" ::"r"(addr + i * 4096),
        "r"(data), "r"(lane), "r"(count)
        : "memory");
  }
  if constexpr (Fence)
    asm volatile(
        "{.reg .pred p;setp.lt.u32 p,%0,%1;@p fence.acq_rel.cta;}" ::"r"(lane),
        "r"(count)
        : "memory");
}
__device__ __forceinline__ unsigned checkpoint(unsigned lane) {
  unsigned long long t;
  asm volatile("mov.u64 %0,%%clock64;" : "=l"(t)::"memory");
  return unsigned(t) + lane;
}
template <int Chain>
__device__ __forceinline__ unsigned compute(unsigned x) {
#pragma unroll
  for (int i = 0; i < Chain; ++i)
    asm volatile("mad.lo.u32 %0,%0,1664525,1013904223;" : "+r"(x));
  return x;
}
// Path0: explicit predication, all lanes execute subsequent independent ALU.
// Path1: divergent branches with ALU/timestamp inside each branch.
// Path2: explicit predication, timestamp depends on a later unrelated LDS.
template <int Path, int N, int Fence, int Chain>
__global__ void probe(unsigned long long* out, unsigned* value, int stride,
                      int count, int sample) {
  __shared__ unsigned buf[8256];
  unsigned lane = threadIdx.x;
  buf[8192 + lane] = 123;
  buf[8224 + lane] = 123;
  unsigned sentinel = (unsigned)__cvta_generic_to_shared(buf + 8192 + lane);
  unsigned addr = (unsigned)__cvta_generic_to_shared(buf + lane * stride);
  __syncthreads();
  unsigned long long a = ready_clock(sentinel), b;
  unsigned x = unsigned(a) + lane;
  unsigned seed = x;
  if constexpr (Path == 1) {
    if (lane < unsigned(count)) {
      stores<N, Fence>(addr, lane, count);
      x = checkpoint(lane);
      seed = x;
      x = compute<Chain>(x);
      b = alu_clock(x);
    } else {
      x = checkpoint(lane);
      seed = x;
      x = compute<Chain>(x);
      b = alu_clock(x);
    }
  } else {
    stores<N, Fence>(addr, lane, count);
    x = checkpoint(lane);
    seed = x;
    x = compute<Chain>(x);
    if constexpr (Path == 2)
      b = ready_clock(sentinel);
    else
      b = alu_clock(x);
  }
  unsigned long long memory_end = ready_clock(sentinel + unsigned(b & 1) * 128);
  out[sample * 32 + lane] = b - a;
  out[(64 + sample) * 32 + lane] = memory_end - a;
  unsigned expect = seed;
#pragma unroll
  for (int i = 0; i < Chain; ++i) expect = expect * 1664525u + 1013904223u;
  value[sample * 32 + lane] = (expect == x);
}
template <int P, int N, int F, int C>
void run(unsigned long long* d, unsigned* v, int stride, int count) {
  constexpr int R = 64;
  for (int i = 0; i < 8; ++i)
    probe<P, N, F, C><<<1, 32>>>(d, v, stride, count, i);
  CHECK(cudaDeviceSynchronize());
  for (int i = 0; i < R; ++i)
    probe<P, N, F, C><<<1, 32>>>(d, v, stride, count, i);
  CHECK(cudaDeviceSynchronize());
  std::vector<unsigned long long> h(R * 64);
  std::vector<unsigned> x(R * 32);
  CHECK(cudaMemcpy(h.data(), d, h.size() * 8, cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(x.data(), v, x.size() * 4, cudaMemcpyDeviceToHost));
  for (unsigned y : x)
    if (y != 1) {
      fprintf(stderr, "ALU validation failed\n");
      exit(2);
    }
  for (int lane : {0, 16, 31}) {
    std::vector<unsigned long long> a;
    for (int i = 0; i < R; ++i) {
      a.push_back(h[i * 32 + lane]);
      printf("raw,%d,%d,%d,%d,%d,%d,%d,%d,%llu\n", P, N, F, C, stride, count,
             lane, i, h[i * 32 + lane]);
    }
    std::sort(a.begin(), a.end());
    printf("summary,%d,%d,%d,%d,%d,%d,%d,%llu,%llu,%llu\n", P, N, F, C, stride,
           count, lane, a.front(), a[R / 2], a.back());
    std::vector<unsigned long long> m;
    for (int i = 0; i < R; ++i) {
      m.push_back(h[(R + i) * 32 + lane]);
      printf("memory_raw,%d,%d,%d,%d,%d,%d,%d,%d,%llu\n", P, N, F, C, stride,
             count, lane, i, h[(R + i) * 32 + lane]);
    }
    std::sort(m.begin(), m.end());
    printf("memory_summary,%d,%d,%d,%d,%d,%d,%d,%llu,%llu,%llu\n", P, N, F, C,
           stride, count, lane, m.front(), m[R / 2], m.back());
  }
}
template <int P, int N, int C>
void fs(unsigned long long* d, unsigned* v, int s, int n) {
  run<P, N, 0, C>(d, v, s, n);
  run<P, N, 1, C>(d, v, s, n);
}
template <int P, int N>
void chains(unsigned long long* d, unsigned* v, int s, int n) {
  fs<P, N, 0>(d, v, s, n);
  fs<P, N, 16>(d, v, s, n);
  fs<P, N, 64>(d, v, s, n);
}
template <int P>
void ns(unsigned long long* d, unsigned* v, int s, int n) {
  chains<P, 0>(d, v, s, n);
  chains<P, 8>(d, v, s, n);
}
int main() {
  cudaDeviceProp p;
  CHECK(cudaGetDeviceProperties(&p, 0));
  printf("device,%s,sm%d%d\n", p.name, p.major, p.minor);
  unsigned long long* d;
  unsigned* v;
  CHECK(cudaMalloc(&d, 64 * 64 * 8));
  CHECK(cudaMalloc(&v, 64 * 32 * 4));
  for (int i = 0; i < 2000; ++i) probe<0, 8, 1, 16><<<1, 32>>>(d, v, 32, 32, 0);
  CHECK(cudaDeviceSynchronize());
  for (int s : {1, 32})
    for (int n : {32, 16, 1}) {
      ns<0>(d, v, s, n);
      ns<1>(d, v, s, n);
      ns<2>(d, v, s, n);
    }
  puts("VALIDATION PASS");
  CHECK(cudaFree(d));
  CHECK(cudaFree(v));
}
