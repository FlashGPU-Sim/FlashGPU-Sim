// Native and simulator use the same cubin. Clock windows exclude allocation,
// initialization and output, and never synchronize unrelated resident CTAs.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_OK(call) do { auto e = (call); if (e != cudaSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); \
  std::exit(1); } } while (0)
struct Sample { unsigned long long cycles; unsigned sm, check; unsigned actual[128]; };

__device__ __forceinline__ void wait(unsigned bar, unsigned phase) {
  asm volatile("{ .reg .pred p; wait_done: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra wait_done; }"
               :: "r"(bar), "r"(phase) : "memory");
}
// Op=0: empty commit control; 1: serialized same-address SHIFT;
// 2: independent SHIFT batches; 3: CP; 4: empty SHIFT-batch control.
template<unsigned Op, bool Serial, bool Remote, unsigned Copies = 1>
__global__ void timing(Sample *out, unsigned iterations) {
  static_assert(!Remote || Serial, "Remote probes join local and peer completion each round");
  static_assert(Op != 1 || Serial, "SHIFT->SHIFT has no implicit dependency ordering");
  static_assert(Op != 3 || Serial, "Wait before a CP batch reuses its destinations");
  constexpr bool Batched = !Serial && (Op == 2 || Op == 4);
  __shared__ unsigned base;
  __shared__ __align__(8) unsigned long long barrier[4096];
  __shared__ __align__(1024) unsigned source[128 * 8];
  const unsigned t = threadIdx.x;
  const unsigned bar = (unsigned)__cvta_generic_to_shared(barrier);
  const unsigned completions = Serial ? iterations : Batched ? (iterations + 15) / 16 : 1u;
  for (unsigned i = t; i < completions; i += 128)
    asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(bar + i * 8), "r"(Remote ? 2u : 1u) : "memory");
  if (t < 32) asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],128;"
    :: "r"((unsigned)__cvta_generic_to_shared(&base)) : "memory");
  for (unsigned i = t; i < 128 * 8; i += 128) source[i] = 0x12345678u;
  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  #pragma unroll 1
  for (unsigned col = 0; col < 128; col += 4) {
    unsigned v = t + 1;
    asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0],{%1,%1,%1,%1};"
                 :: "r"(base + col), "r"(v) : "memory");
  }
  asm volatile("tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::: "memory");
  unsigned target = bar;
  if constexpr (Remote)
    asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(target) : "r"(bar), "r"((blockIdx.x % 2) ^ 1u));
  const unsigned long long desc = (((unsigned)__cvta_generic_to_shared(source) & 0x3ffffu) >> 4) |
    (128ull << 16) | (8ull << 32) | (1ull << 46);
  if (!t) {
    unsigned sm;
    asm volatile("mov.u32 %0,%%smid;" : "=r"(sm));
    unsigned loop_control = 0;
    const auto begin = clock64();
    #pragma unroll 1
    for (unsigned i = 0; i < iterations; ++i) {
      asm volatile("add.u32 %0,%0,1;" : "+r"(loop_control));
      if constexpr (Op == 1 || Op == 2) {
        const unsigned address = base + (Op == 2 ? (i % 16) * 8 : 0);
        asm volatile("tcgen05.shift.cta_group::1.down [%0];" :: "r"(address) : "memory");
      } else if constexpr (Op == 3) {
        #pragma unroll
        for (unsigned c = 0; c < Copies; ++c)
          // CP->CP is not an implicit dependency chain. Use disjoint columns
          // inside the batch, then wait before the next batch reuses them.
          asm volatile("tcgen05.cp.cta_group::1.128x256b [%0],%1;" :: "r"(base + c * 8), "l"(desc) : "memory");
      }
      if constexpr (Serial) {
        // A peer arrival alone does not prove our own CP batch has finished.
        // Join both notifications before reusing local destinations. The
        // remote empty-commit control uses this same two-arrival protocol.
        if constexpr (Remote)
          asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(bar + i * 8) : "memory");
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(target + i * 8) : "memory");
        wait(bar + i * 8, 0);
      }
      if constexpr (Batched) {
        if ((i + 1) % 16 == 0 || i + 1 == iterations) {
          const unsigned batch_bar = bar + (i / 16) * 8;
          asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(batch_bar) : "memory");
          wait(batch_bar, 0);
        }
      }
    }
    if constexpr (!Serial && !Batched) {
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(target) : "memory");
      wait(bar, 0);
    }
    out[blockIdx.x] = {(unsigned long long)(clock64() - begin), sm, 0};
  }
  __syncthreads();
  // A remote arrival proves the peer's work is done. The cluster rendezvous
  // additionally proves our own work has completed before LD/free.
  asm volatile("barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned; tcgen05.fence::after_thread_sync;" ::: "memory");
  unsigned got;
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0},[%1];" : "=r"(got) : "r"(base));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  unsigned count = Op == 2 ? (iterations + 15) / 16 : iterations;
  unsigned row = t % 32 + count;
  if (row > 31) row = 31;
  unsigned expected = Op == 0 || Op == 4 ? t + 1 : Op == 3 ? 0x12345678u : (t / 32) * 32 + row + 1;
  // No atomics in the measured window. Every warp contributes its own failure.
  out[blockIdx.x].actual[t] = got;
  if (got != expected) atomicAdd(&out[blockIdx.x].check, 1);
  if constexpr (Op == 3 && Copies > 1)
    for (unsigned c = 1; c < Copies; ++c) {
      unsigned other;
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0},[%1];"
                   : "=r"(other) : "r"(base + c * 8));
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      if (other != expected) atomicAdd(&out[blockIdx.x].check, 1);
    }
  __syncthreads();
  if (t < 32) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,128; tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" :: "r"(base) : "memory");
}

unsigned case_sequence = 0;
int requested_case = -1;
template<unsigned Op, bool Serial, bool Remote, unsigned Copies = 1>
void run(unsigned iterations, unsigned rep) {
  const unsigned index = case_sequence++;
  if (requested_case >= 0 && index != (unsigned)requested_case) return;
  Sample *d;
  Sample result[2]{};
  CUDA_OK(cudaMalloc(&d, sizeof(result)));
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {2, 1, 1};
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(2); cfg.blockDim = dim3(128);
  cfg.attrs = &attr; cfg.numAttrs = 1;
  CUDA_OK(cudaLaunchKernelEx(&cfg, timing<Op, Serial, Remote, Copies>, d, iterations));
  CUDA_OK(cudaDeviceSynchronize());
  CUDA_OK(cudaMemcpy(result, d, sizeof(result), cudaMemcpyDeviceToHost));
  CUDA_OK(cudaFree(d));
  for (unsigned cta = 0; cta < 2; ++cta) {
    const auto s = result[cta];
    std::printf("%u,%u,%u,%u,%u,%u,%u,%u,%llu,%u\n", Op, Serial, Remote, Copies, iterations, rep, cta, s.sm, s.cycles, s.check);
    if (s.check) {
      for (unsigned lane = 0; lane < 128; ++lane)
        std::fprintf(stderr, "op=%u cta=%u lane=%u got=0x%x\n", Op, cta, lane, s.actual[lane]);
      std::exit(2);
    }
  }
}
int main(int argc, char **argv) {
  if (argc > 1 && argv[1][0] == '-') {
    std::puts("Usage: timing [repetitions=3] [short_iterations=64]; long=4*short. Ops: 0 control, 1 serialized SHIFT, 2 independent SHIFT batches16, 3 CP, 4 empty batch control. All launches cluster2,128threads/CTA.");
    return 0;
  }
  if (const char *choice = std::getenv("TCGEN05_PROBE_CASE")) requested_case = std::atoi(choice);
  unsigned reps = argc > 1 ? std::atoi(argv[1]) : 3;
  unsigned short_n = argc > 2 ? std::atoi(argv[2]) : 64;
  if (!reps || !short_n || short_n > 1024) return 1;
  std::puts("op,serial,remote,copies,iterations,rep,cta,sm,cycles,errors");
  for (unsigned rep = 0; rep < reps; ++rep)
    for (unsigned n : {short_n, 4 * short_n}) {
      run<0,true,false>(n,rep); run<0,true,true>(n,rep);
      run<0,false,false>(n,rep);
      run<1,true,false>(n,rep); run<4,false,false>(n,rep);
      run<2,false,false>(n,rep);
      run<3,true,false>(n,rep); run<3,true,true>(n,rep);
      run<3,true,false,8>(n,rep); run<3,true,true,8>(n,rep);
    }
}
