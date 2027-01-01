// Paired native/simulator clock windows. Allocation, initialization and output
// are outside the window. Every batch drains before reusing its destinations.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include "copy_test_ops.h"

#define CUDA_OK(call)                                                 \
  do {                                                                \
    const auto e = (call);                                            \
    if (e != cudaSuccess) {                                           \
      std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); \
      std::exit(1);                                                   \
    }                                                                 \
  } while (0)
struct Sample {
  unsigned long long cycles;
  unsigned sm, errors, first;
};

template <unsigned Shape, unsigned Bits, unsigned Group, unsigned Depth,
          bool Control = false>
__global__ void copy_timing(Sample *output, unsigned iterations) {
  constexpr unsigned Rows = Shape == 2   ? 4
                            : Shape >= 3 ? (Shape == 5 ? 32 : 64)
                                         : 128;
  constexpr unsigned Words = Shape == 0 || Shape == 2 ? 8 : 4;
  __shared__ __align__(1024) unsigned source[128 * 8];
  __shared__ __align__(8) unsigned long long barrier[4096];
  __shared__ unsigned base;
  const unsigned tid = threadIdx.x, rank = blockIdx.x;
  const unsigned bar = (unsigned)__cvta_generic_to_shared(barrier);
  for (unsigned i = tid; i < 128 * 8; i += 128) source[i] = 0;
  __syncthreads();
  for (unsigned row = tid; row < Rows; row += 128)
    for (unsigned atom = 0; atom < Words / 4; ++atom) {
      unsigned packed[4] = {};
      for (unsigned element = 0; element < 16; ++element) {
        const unsigned bit = element * Bits, value = rank + 1;
        packed[bit / 32] |= value << (bit % 32);
        if (bit % 32 + Bits > 32)
          packed[bit / 32 + 1] |= value >> (32 - bit % 32);
      }
      for (unsigned word = 0; word < 4; ++word)
        source[row * 4 + atom * Rows * 4 + word] = packed[word];
    }
  for (unsigned i = tid; i < iterations; i += 128)
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(bar + i * 8)
                 : "memory");
  if (tid < 32) {
    const unsigned pointer = (unsigned)__cvta_generic_to_shared(&base);
    if constexpr (Group == 1)
      asm volatile(
          "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],64;" ::
              "r"(pointer)
          : "memory");
    else
      asm volatile(
          "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0],64;" ::
              "r"(pointer)
          : "memory");
  }
  __syncthreads();
  for (unsigned col = 0; col < 64; col += 4)
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x4.b32 [%0],{%1,%1,%1,%1};" ::"r"(base +
                                                                          col),
        "r"(0u)
        : "memory");
  asm volatile(
      "tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;" ::
          : "memory");
  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if constexpr (Group == 2)
    asm volatile(
        "barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::
            : "memory");
  if (!tid) {
    unsigned sm;
    asm volatile("mov.u32 %0,%%smid;" : "=r"(sm));
    const unsigned long long descriptor =
        ((unsigned)__cvta_generic_to_shared(source) >> 4) |
        (static_cast<unsigned long long>(Shape <= 2 ? Rows : 0) << 16) |
        (8ull << 32) | (1ull << 46);
    const auto start = clock64();
#pragma unroll 1
    for (unsigned i = 0; i < iterations; ++i) {
      if (!rank) {
        if constexpr (!Control) {
#pragma unroll
          for (unsigned j = 0; j < Depth; ++j)
            tcgen05_test_copy<Shape, Bits, Group>(base + j * 8, descriptor);
        }
        if constexpr (Group == 1)
          asm volatile(
              "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::
                  "r"(bar + i * 8)
              : "memory");
        else
          asm volatile(
              "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::"
              "cluster.multicast::cluster.b64 [%0],%1;" ::"r"(bar + i * 8),
              "h"((unsigned short)3)
              : "memory");
      }
      asm volatile(
          "{ .reg .pred p; retry: mbarrier.try_wait.parity.shared::cta.b64 "
          "p,[%0],%1; @!p bra retry; }" ::"r"(bar + i * 8),
          "r"(0)
          : "memory");
    }
    output[rank] = {(unsigned long long)(clock64() - start), sm, 0, 0};
  }
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  const unsigned element = (rank + 1) << (Bits == 4 ? 2 : 0);
  for (unsigned col = 0; col < 64; ++col) {
    unsigned got;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0},[%1];"
                 : "=r"(got)
                 : "r"(base + col));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    const bool touched = !Control && col / 8 < Depth && col % 8 < Words &&
                         (Shape != 2 || tid % 32 == 0);
    const unsigned expected = touched ? element * 0x01010101u : 0;
    if (got != expected) atomicAdd(&output[rank].errors, 1);
    if (!tid && !col) output[rank].first = got;
  }
  __syncthreads();
  if constexpr (Group == 2)
    asm volatile(
        "barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::
            : "memory");
  if (tid < 32) {
    if constexpr (Group == 1)
      asm volatile(
          "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,64; "
          "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::"r"(
              base)
          : "memory");
    else
      asm volatile(
          "tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0,64; "
          "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::"r"(
              base)
          : "memory");
  }
}

unsigned sequence = 0;
int selection = -1;
bool list_only = false;
template <unsigned Shape, unsigned Bits, unsigned Group, unsigned Depth,
          bool Control = false>
void run(unsigned iterations, unsigned repetition) {
  const unsigned index = sequence++;
  if (list_only) {
    std::printf("%u,%u,%u,%u,%u,%u,%u\n", index, Shape, Bits, Group, Depth,
                Control, iterations);
    return;
  }
  if (selection >= 0 && index != unsigned(selection)) return;
  Sample *device, result[Group];
  CUDA_OK(cudaMalloc(&device, sizeof(result)));
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {Group, 1, 1};
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(Group);
  cfg.blockDim = dim3(128);
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  CUDA_OK(cudaLaunchKernelEx(&cfg,
                             copy_timing<Shape, Bits, Group, Depth, Control>,
                             device, iterations));
  CUDA_OK(cudaDeviceSynchronize());
  CUDA_OK(cudaMemcpy(result, device, sizeof(result), cudaMemcpyDeviceToHost));
  CUDA_OK(cudaFree(device));
  for (unsigned rank = 0; rank < Group; ++rank) {
    const auto &s = result[rank];
    std::printf("%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%llu,%u,%u\n", index, Shape,
                Bits, Group, Depth, Control, iterations, repetition, rank, s.sm,
                s.cycles, s.errors, s.first);
    if (s.errors) std::exit(2);
  }
}
template <unsigned Shape, unsigned Group>
void formats(unsigned n, unsigned rep) {
  run<Shape, 8, Group, 1>(n, rep);
  run<Shape, 6, Group, 1>(n, rep);
  run<Shape, 4, Group, 1>(n, rep);
  run<Shape, 8, Group, 8>(n, rep);
  run<Shape, 6, Group, 8>(n, rep);
  run<Shape, 4, Group, 8>(n, rep);
}
template <unsigned Group>
void shapes(unsigned n, unsigned rep) {
  run<0, 8, Group, 1, true>(n, rep);
  formats<0, Group>(n, rep);
  formats<1, Group>(n, rep);
  formats<2, Group>(n, rep);
  formats<3, Group>(n, rep);
  formats<4, Group>(n, rep);
  formats<5, Group>(n, rep);
}
int main(int argc, char **argv) {
  list_only = argc > 1 && std::strcmp(argv[1], "--list") == 0;
  if (const char *value = std::getenv("TCGEN05_PROBE_CASE"))
    selection = std::atoi(value);
  const unsigned reps = list_only ? 1 : argc > 1 ? std::atoi(argv[1]) : 3;
  const unsigned n = argc > 2 ? std::atoi(argv[2]) : 64;
  if (!reps || !n || n > 1024 || selection >= int(reps * 148)) return 1;
  std::puts(list_only ? "case,shape,bits,group,depth,control,iterations"
                      : "case,shape,bits,group,depth,control,iterations,rep,"
                        "rank,sm,cycles,errors,first");
  for (unsigned rep = 0; rep < reps; ++rep)
    for (unsigned count : {n, 4 * n}) {
      shapes<1>(count, rep);
      shapes<2>(count, rep);
    }
}
