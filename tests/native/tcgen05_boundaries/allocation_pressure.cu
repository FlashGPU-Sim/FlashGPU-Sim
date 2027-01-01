// Native-only allocator probe. No cross-CTA spin dependency is introduced:
// a CTA holding TMEM releases it after a bounded local delay.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
struct Sample {
  unsigned sm, cta, round, base;
  unsigned long long begin, acquired, release_begin, released;
};
#define CUDA_OK(call)                                                   \
  do {                                                                  \
    auto err = (call);                                                  \
    if (err != cudaSuccess) {                                           \
      std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(err)); \
      std::exit(1);                                                     \
    }                                                                   \
  } while (0)
template <unsigned Columns>
__global__ void pressure(Sample *out, unsigned hold) {
  __shared__ unsigned base;
  __shared__ unsigned long long acquired;
  const unsigned slot = (unsigned)__cvta_generic_to_shared(&base);
  unsigned sm;
  asm volatile("mov.u32 %0,%%smid;" : "=r"(sm));
  for (unsigned round = 0; round < 3; ++round) {
    const unsigned long long begin = clock64();
    if (threadIdx.x < 32)
      asm volatile(
          "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],%1;" ::
              "r"(slot),
          "n"(Columns)
          : "memory");
    __syncthreads();
    if (threadIdx.x == 0) acquired = clock64();
    __syncthreads();
    while (clock64() - acquired < hold) asm volatile("" ::: "memory");
    __syncthreads();
    const unsigned long long release_begin = clock64();
    const unsigned address = base;
    if (threadIdx.x < 32)
      asm volatile(
          "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,%1;" ::"r"(address),
          "n"(Columns)
          : "memory");
    const unsigned long long released = clock64();
    if (threadIdx.x == 0)
      out[blockIdx.x * 3 + round] = {
          sm,    blockIdx.x, round,         address,
          begin, acquired,   release_begin, released};
    __syncthreads();
  }
  if (threadIdx.x < 32)
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::
                     : "memory");
}
template <unsigned Columns>
void run(unsigned ctas, unsigned hold) {
  std::vector<Sample> result(ctas * 3);
  Sample *device;
  CUDA_OK(cudaMalloc(&device, result.size() * sizeof(Sample)));
  pressure<Columns><<<ctas, 128>>>(device, hold);
  CUDA_OK(cudaGetLastError());
  CUDA_OK(cudaDeviceSynchronize());
  CUDA_OK(cudaMemcpy(result.data(), device, result.size() * sizeof(Sample),
                     cudaMemcpyDeviceToHost));
  CUDA_OK(cudaFree(device));
  for (auto s : result)
    std::printf("%u,%u,%u,%u,%u,%u,%u,%llu,%llu,%llu,%llu\n", Columns, ctas,
                hold, s.sm, s.cta, s.round, s.base, s.begin, s.acquired,
                s.release_begin, s.released);
}
int main(int argc, char **argv) {
  if (argc > 1) {
    std::puts(
        "Native TMEM allocation: columns=128,256,512; 1x/4x SM CTAs; 3 "
        "allocate/free rounds. No GPU initialization in --help.");
    return 0;
  }
  cudaDeviceProp props;
  CUDA_OK(cudaGetDeviceProperties(&props, 0));
  std::puts(
      "columns,ctas,hold_cycles,sm,cta,round,base,begin,acquired,release_begin,"
      "released");
  for (unsigned wave : {1u, 4u}) {
    const unsigned grid = props.multiProcessorCount * wave;
    run<128>(grid, 10000);
    run<256>(grid, 10000);
    run<512>(grid, 10000);
  }
}
