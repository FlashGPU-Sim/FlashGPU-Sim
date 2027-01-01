#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(call) do { auto e = (call); if (e != cudaSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); std::exit(2); \
} } while (0)

struct Sample { unsigned long long cycles; unsigned errors, sm; };
template <int Form, int Mode>
__device__ void timed(unsigned, unsigned, unsigned long long &, unsigned &);

template <int Form, int Mode, bool Packed>
__global__ void probe(Sample *out, unsigned n, unsigned warps) {
  __shared__ unsigned base;
  unsigned tid = threadIdx.x, warp = tid / 32;
  if (warp == 0)
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],512;"
                 :: "r"((unsigned)__cvta_generic_to_shared(&base)) : "memory");
  __syncthreads();
  if (warp < warps) {
    // Packed loads select low halves; unpacked stores expand into low halves.
    unsigned value = Packed ? 0x32 : 0x00320032;
    for (unsigned col = 0; col < 512; col += 4)
      asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0],{%1,%1,%1,%1};"
                   :: "r"(base + col), "r"(value) : "memory");
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  }
  __syncthreads();
  if (warp < warps) {
    unsigned errors, sm;
    unsigned long long cycles;
    timed<Form, Mode>(base, n, cycles, errors);
    asm volatile("mov.u32 %0,%%smid;" : "=r"(sm));
    // All lanes are checked by the host. No output instruction in the window.
    out[tid] = {cycles, errors, sm};
  }
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,512;" :: "r"(base) : "memory");
  }
}

template <int Form, int Mode, bool Packed>
void launch(unsigned id, unsigned n, unsigned warps, bool list) {
  if (list) { std::printf("%u,%u,%u,%u,%u\n",id,Form,Mode,Packed,warps); return; }
  Sample *device;
  CK(cudaMalloc(&device, 128 * sizeof(Sample)));
  probe<Form,Mode,Packed><<<1,128>>>(device,n,warps);
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  std::vector<Sample> result(warps * 32);
  CK(cudaMemcpy(result.data(), device, result.size() * sizeof(Sample), cudaMemcpyDeviceToHost));
  CK(cudaFree(device));
  unsigned total = 0;
  for (unsigned w = 0; w < warps; ++w) {
    unsigned errors = 0;
    for (unsigned lane = 0; lane < 32; ++lane) errors += result[w * 32 + lane].errors;
    const auto &r = result[w * 32];
    std::printf("%u,%u,%u,%u,%u,%llu,%u\n",id,n,warps,w,r.sm,r.cycles,errors);
    total += errors;
  }
  if (total) std::exit(3);
}

#include "tmem_generated.cuh"

int main(int argc, char **argv) {
  bool list = argc == 2 && !std::strcmp(argv[1],"--list");
  if (!list && argc != 3) return 1;
  unsigned id = list ? 0 : std::strtoul(argv[1],nullptr,10);
  unsigned n = list ? 0 : std::strtoul(argv[2],nullptr,10);
  if (!list && (!n || n > 4096)) return 1;
  std::puts(list ? "case,form,mode,packed,warps" : "case,iterations,warps,warp,sm,cycles,errors");
  dispatch(id,n,list);
}
