// SM100 CP/control decomposition. Exactly two clocks per launch; output,
// allocation, initialization and exhaustive validation are outside the window.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "copy_test_ops.h"

#define CK(call) do { const auto e = (call); if (e != cudaSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); std::exit(2); \
} } while (0)
struct Sample {
  unsigned long long cycles;
  unsigned errors, sm, polls, checksum;
};

template <unsigned Kind>
__device__ __forceinline__ unsigned poll(unsigned address) {
  unsigned done;
  if constexpr (Kind == 0)
    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 "
                 "p,[%1],0; selp.u32 %0,1,0,p; }" : "=r"(done) : "r"(address) : "memory");
  else if constexpr (Kind == 1)
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 "
                 "p,[%1],0; selp.u32 %0,1,0,p; }" : "=r"(done) : "r"(address) : "memory");
  else if constexpr (Kind == 2)
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 "
                 "p,[%1],0,0; selp.u32 %0,1,0,p; }" : "=r"(done) : "r"(address) : "memory");
  else
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 "
                 "p,[%1],0,128; selp.u32 %0,1,0,p; }" : "=r"(done) : "r"(address) : "memory");
  return done;
}

// Mode: 0 loop control, 1 already-completed barrier, 2 ordinary arrive/wait,
// 3 empty TC commit/wait, 4 CP batch/commit/wait. Gap is dependent integer work,
// NOT a claimed number of hardware cycles or a clock64 polling loop.
template <unsigned Mode, unsigned Shape, unsigned Group, unsigned Depth,
          unsigned Wait, unsigned Gap>
__global__ void control_probe(Sample *out, unsigned n) {
  __shared__ unsigned base;
  __shared__ __align__(8) unsigned long long barriers[1024];
  __shared__ __align__(1024) unsigned source[1024];
  const unsigned tid = threadIdx.x, rank = blockIdx.x;
  const unsigned bar = (unsigned)__cvta_generic_to_shared(barriers);
  for (unsigned i = tid; i < 1024; i += 128)
    source[i] = (rank + 1) * 0x01010101u;
  for (unsigned i = tid; i < n; i += 128) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(bar + i * 8) : "memory");
    if constexpr (Mode == 1)
      asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(bar + i * 8) : "memory");
  }
  if (tid < 32) {
    const unsigned ptr = (unsigned)__cvta_generic_to_shared(&base);
    if constexpr (Group == 1)
      asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],64;" :: "r"(ptr) : "memory");
    else
      asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0],64;" :: "r"(ptr) : "memory");
  }
  __syncthreads();
  for (unsigned c = 0; c < 64; c += 4)
    asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0],{%1,%1,%1,%1};"
                 :: "r"(base + c), "r"(0u) : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if constexpr (Group == 2)
    asm volatile("barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::: "memory");
  if (tid == 0) {
    // Prove the ready-query case is actually complete before entering its
    // window. Each subsequent query uses its own already-completed object.
    if constexpr (Mode == 1)
      for (unsigned i = 0; i < n; ++i)
        while (!poll<0>(bar + i * 8)) {}
    constexpr unsigned Rows = Shape == 2 ? 4 : 128;
    const unsigned long long desc = ((unsigned)__cvta_generic_to_shared(source) >> 4) |
        (static_cast<unsigned long long>(Rows) << 16) | (8ull << 32) | (1ull << 46);
    const unsigned tmem = base;
    unsigned sm, checksum = 0x1234, polls = 0;
    asm volatile("mov.u32 %0,%%smid;" : "=r"(sm));
    const auto start = clock64();
    #pragma unroll 1
    for (unsigned i = 0; i < n; ++i) {
      asm volatile("add.u32 %0,%0,1;" : "+r"(checksum));
      const unsigned address = bar + i * 8;
      if constexpr (Mode == 2)
        asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(address) : "memory");
      if constexpr (Mode >= 3) {
        if (rank == 0) {
          if constexpr (Mode == 4) {
            #pragma unroll
            for (unsigned d = 0; d < Depth; ++d)
              tcgen05_test_copy<Shape, 8, Group>(tmem + d * 8, desc);
          }
          if constexpr (Group == 1)
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" :: "r"(address) : "memory");
          else
            asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0],%1;"
                         :: "r"(address), "h"((unsigned short)3) : "memory");
        }
      }
      #pragma unroll
      for (unsigned g = 0; g < Gap; ++g)
        asm volatile("mad.lo.u32 %0,%0,1664525,1013904223;" : "+r"(checksum));
      if constexpr (Mode != 0) {
        unsigned done;
        do { done = poll<Wait>(address); ++polls; } while (!done);
      }
    }
    const unsigned long long elapsed = clock64() - start;
    out[rank] = {elapsed, 0, sm, polls, checksum};
  }
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  for (unsigned c = 0; c < 64; ++c) {
    unsigned got;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0},[%1];" : "=r"(got) : "r"(base + c));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    const bool touched = Mode == 4 && c / 8 < Depth && c % 8 < (Shape == 1 ? 4 : 8) &&
                         (Shape != 2 || tid % 32 == 0);
    const unsigned expected = touched ? (rank + 1) * 0x01010101u : 0;
    if (got != expected) atomicAdd(&out[rank].errors, 1);
  }
  __syncthreads();
  if constexpr (Group == 2)
    asm volatile("barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::: "memory");
  if (tid < 32) {
    if constexpr (Group == 1)
      asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,64; tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" :: "r"(base) : "memory");
    else
      asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0,64; tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" :: "r"(base) : "memory");
  }
}

template <unsigned Mode, unsigned Shape, unsigned Group, unsigned Depth,
          unsigned Wait, unsigned Gap>
void launch(unsigned id, unsigned n) {
  Sample *device, result[Group];
  CK(cudaMalloc(&device, sizeof(result)));
  cudaLaunchAttribute attr{}; attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {Group, 1, 1};
  cudaLaunchConfig_t cfg{}; cfg.gridDim = dim3(Group); cfg.blockDim = dim3(128);
  cfg.attrs = &attr; cfg.numAttrs = 1;
  CK(cudaLaunchKernelEx(&cfg, control_probe<Mode,Shape,Group,Depth,Wait,Gap>, device, n));
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(result, device, sizeof(result), cudaMemcpyDeviceToHost)); CK(cudaFree(device));
  unsigned expected = 0x1234;
  for (unsigned i = 0; i < n; ++i) {
    ++expected;
    for (unsigned g = 0; g < Gap; ++g) expected = expected * 1664525u + 1013904223u;
  }
  unsigned errors = 0;
  for (unsigned rank = 0; rank < Group; ++rank) {
    auto &r = result[rank];
    r.errors += r.checksum != expected || (Mode == 0 ? r.polls != 0 : r.polls < n);
    std::printf("%u,%u,%u,%u,%u,%llu,%u,%u,%u\n", id,n,Group,rank,r.sm,r.cycles,r.errors,r.polls,r.checksum);
    errors += r.errors;
  }
  if (errors) std::exit(3);
}
#include "control_generated.cuh"
int main(int argc, char **argv) {
  if (argc != 3) return 1;
  const unsigned id = std::strtoul(argv[1],nullptr,10), n = std::strtoul(argv[2],nullptr,10);
  if (!n || n > 1024) return 1;
  dispatch(id,n);
}
