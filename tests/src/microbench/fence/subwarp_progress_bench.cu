
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CK(x)                                                 \
  do {                                                        \
    auto e = (x);                                             \
    if (e != cudaSuccess) {                                   \
      fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); \
      exit(1);                                                \
    }                                                         \
  } while (0)
struct Record {
  unsigned long long entry, pre, post, done;
  unsigned seen, iters;
};
__device__ __forceinline__ unsigned long long tick() {
  unsigned long long t;
  asm volatile("mov.u64 %0,%%clock64;" : "=l"(t)::"memory");
  return t;
}
__device__ __forceinline__ void publish(unsigned addr) {
  asm volatile("st.release.cta.shared.u32 [%0],1;" ::"r"(addr) : "memory");
}
__device__ __forceinline__ unsigned poll(unsigned addr) {
  unsigned x;
  asm volatile("ld.acquire.cta.shared.u32 %0,[%1];"
               : "=r"(x)
               : "r"(addr)
               : "memory");
  return x;
}
template <int F>
__device__ __forceinline__ void fence() {
  if constexpr (F == 1) asm volatile("fence.acq_rel.cta;" ::: "memory");
  if constexpr (F == 2) asm volatile("membar.sys;" ::: "memory");
  if constexpr (F == 3)
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
template <int F, int Sleep, int Reverse>
__global__ void handshake(Record* out, unsigned* global) {
  __shared__ unsigned flags[2];
  __shared__ unsigned buf[8192];
  unsigned lane = threadIdx.x;
  bool a = Reverse ? (lane >= 16) : (lane < 16);
  if (lane == 0) {
    flags[0] = 0;
    flags[1] = 0;
  }
  __syncthreads();
  unsigned start = (unsigned)__cvta_generic_to_shared(flags), ready = start + 4;
  unsigned addr = (unsigned)__cvta_generic_to_shared(buf + lane * 32);
  Record r = {};
  r.entry = tick();
  if (a) {
    if (lane == (Reverse ? 16 : 0)) publish(start);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if constexpr (F == 2)
        asm volatile("st.volatile.global.u32 [%0],%1;" ::"l"(global + j * 2048 +
                                                             lane * 32),
                     "r"(lane + j)
                     : "memory");
      else
        asm volatile("st.volatile.shared.u32 [%0],%1;" ::"r"(addr + j * 4096),
                     "r"(lane + j)
                     : "memory");
    }
    r.pre = tick();
    fence<F>();
    r.post = tick();
    for (unsigned i = 0; i < 256; ++i) {
      r.iters = i + 1;
      r.seen = poll(ready);
      if (r.seen) break;
      if constexpr (Sleep) asm volatile("nanosleep.u32 64;" ::: "memory");
    }
    r.done = tick();
  } else {
    r.pre = tick();
    for (unsigned i = 0; i < 256; ++i) {
      r.iters = i + 1;
      r.seen = poll(start);
      if (r.seen) break;
      if constexpr (Sleep) asm volatile("nanosleep.u32 64;" ::: "memory");
    }
    r.post = tick();
    if (lane == (Reverse ? 0 : 16)) publish(ready);
    r.done = tick();
  }
  out[lane] = r;
}
// A nondivergent ordering control demonstrates both shared flags work.
__global__ void control(Record* out) {
  __shared__ unsigned flags[2];
  unsigned l = threadIdx.x;
  if (l == 0) {
    flags[0] = 0;
    flags[1] = 0;
  }
  __syncthreads();
  unsigned a = (unsigned)__cvta_generic_to_shared(flags);
  if (l == 0) publish(a);
  __syncwarp();
  if (l == 16) publish(a + 4);
  __syncwarp();
  Record r = {};
  r.seen = poll(a + (l < 16 ? 4 : 0));
  out[l] = r;
}
template <int F, int S, int R>
void run(Record* d, unsigned* g) {
  for (int repeat = 0; repeat < 1; ++repeat) {
    handshake<F, S, R><<<1, 32>>>(d, g);
    CK(cudaDeviceSynchronize());
    Record h[32];
    CK(cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost));
    unsigned all = 1;
    for (auto r : h) all &= r.seen;
    if (!all) {
      fprintf(stderr, "HANDSHAKE FAIL F=%d S=%d R=%d\n", F, S, R);
      exit(3);
    }
    for (int l : {0, 16}) {
      auto r = h[l];
      printf("handshake,%d,%d,%d,%d,%d,%u,%u,%llu,%llu,%llu,%llu,all=%u\n", F,
             S, R, repeat, l, r.seen, r.iters, r.entry, r.pre, r.post, r.done,
             all);
    }
  }
}
template <int F>
void modes(Record* d, unsigned* g) {
  run<F, 0, 0>(d, g);
  run<F, 0, 1>(d, g);
  run<F, 1, 0>(d, g);
  run<F, 1, 1>(d, g);
}
int main(int argc, char** argv) {
  const bool shared_only = argc == 2 && !strcmp(argv[1], "--shared-only");
  if (argc > 1 && !shared_only) {
    fprintf(stderr, "usage: %s [--shared-only]\n", argv[0]);
    return 1;
  }
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, 0));
  printf("device,%s,sm%d%d\n", p.name, p.major, p.minor);
  Record* d;
  unsigned* g;
  CK(cudaMalloc(&d, 32 * sizeof(Record)));
  CK(cudaMalloc(&g, 65536 * sizeof(unsigned)));
  CK(cudaMemset(g, 0, 65536 * 4));
  control<<<1, 32>>>(d);
  CK(cudaDeviceSynchronize());
  Record h[32];
  CK(cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost));
  for (auto r : h)
    if (r.seen != 1) {
      puts("CONTROL FAIL");
      return 2;
    }
  puts("CONTROL PASS");
  modes<0>(d, g);
  modes<1>(d, g);
  if (!shared_only) modes<2>(d, g);
  modes<3>(d, g);
  puts("RUN COMPLETE");
  CK(cudaFree(d));
  CK(cudaFree(g));
}
