// New-format/collector timing probes, not new fitted simulator parameters.
// One dependent accumulator chain; historical independent-chain measurements
// are retained separately. Check output outside the clock64 window.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include "mma_a_test_format.h"
#include "mma_test_layout.h"

#define CUDA_OK(call)                                                 \
  do {                                                                \
    const auto e = (call);                                            \
    if (e != cudaSuccess) {                                           \
      std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); \
      std::exit(1);                                                   \
    }                                                                 \
  } while (0)
struct Sample {
  unsigned long long cycles, first_cycles;
  unsigned sm, errors, first;
};

template <unsigned Kind, bool TA, bool Sparse, unsigned Operation>
__device__ __forceinline__ void issue(unsigned base, unsigned long long ad,
                                      unsigned long long bd,
                                      unsigned descriptor) {
  static_assert(Operation != 4 || (TA && Kind < 5),
                "Fused shift uses unscaled TMEM A");
#define OP(SP, TYPE, MOD, AOP, CON, VAL, META, SCALES)                 \
  asm volatile("{ .reg .pred p; mov.pred p,1; tcgen05.mma." SP         \
               "cta_group::1.kind::" TYPE MOD " [%0]," AOP ",%2," META \
               "%3," SCALES "p; }" ::"r"(base),                        \
               CON(VAL), "l"(bd), "r"(descriptor), "r"(base + 280),    \
               "r"(base + 288), "r"(base + 292)                        \
               : "memory")
#define SRC(SP, TYPE, MOD, META, SCALES)                      \
  if constexpr (TA) {                                         \
    OP(SP, TYPE, MOD, "[%1]", "r", base + 256, META, SCALES); \
  } else {                                                    \
    OP(SP, TYPE, MOD, "%1", "l", ad, META, SCALES);           \
  }
#define SPARSE(TYPE, MOD, SCALES)          \
  if constexpr (Sparse) {                  \
    SRC("sp.", TYPE, MOD, "[%4],", SCALES) \
  } else {                                 \
    SRC("", TYPE, MOD, "", SCALES)         \
  }
#define TYPE(MOD)                                             \
  if constexpr (Kind < 2) {                                   \
    SPARSE("f16", MOD, "")                                    \
  } else if constexpr (Kind == 2) {                           \
    SPARSE("tf32", MOD, "")                                   \
  } else if constexpr (Kind == 3) {                           \
    SPARSE("f8f6f4", MOD, "")                                 \
  } else if constexpr (Kind == 4) {                           \
    SPARSE("i8", MOD, "")                                     \
  } else if constexpr (Kind == 5) {                           \
    SPARSE("mxf8f6f4.block_scale.block32", MOD, "[%5],[%6],") \
  } else if constexpr (Kind == 6) {                           \
    SPARSE("mxf4.block_scale.block32", MOD, "[%5],[%6],")     \
  } else {                                                    \
    SPARSE("mxf4nvf4.block_scale.block16", MOD, "[%5],[%6],") \
  }
  if constexpr (Operation == 0) {
    TYPE(".collector::a::discard")
  } else if constexpr (Operation == 1) {
    TYPE(".collector::a::fill")
  } else if constexpr (Operation == 2) {
    TYPE(".collector::a::use")
  } else if constexpr (Operation == 3) {
    TYPE(".collector::a::lastuse")
  } else {
    TYPE(".ashift")
  }
#undef TYPE
#undef SPARSE
#undef SRC
#undef OP
}

__device__ __forceinline__ void complete(unsigned bar) {
  asm volatile(
      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(bar)
      : "memory");
  asm volatile(
      "{ .reg .pred p; retry: mbarrier.try_wait.parity.shared::cta.b64 "
      "p,[%0],0; @!p bra retry; }" ::"r"(bar)
      : "memory");
}

// Mode0 discard, Mode1 cached A, Mode2 fused shift. All modes include an
// independently timed first MMA before the main window, with initialized D.
template <unsigned Kind, bool TA, bool Sparse, unsigned Mode, bool Serial>
__global__ void mma_timing(Sample *out, unsigned iterations) {
  using F = Format<Kind>;
  constexpr unsigned M = 128, N = 64, Width = F::Compact ? 2 : 1;
  constexpr unsigned AK = F::K, K = AK * (Sparse ? 2 : 1);
  using A = MmaTestLayout<0, false, M, AK / Width, F::Bytes>;
  using B = MmaTestLayout<0, false, N, K / Width, F::Bytes>;
  __shared__ __align__(128) unsigned char a[A::Storage], b[B::Storage];
  __shared__ __align__(8) unsigned long long barriers[4098];
  __shared__ unsigned base;
  const unsigned t = threadIdx.x,
                 bar = (unsigned)__cvta_generic_to_shared(barriers);
  for (unsigned i = t; i < iterations + 2; i += 128)
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(bar + i * 8)
                 : "memory");
  if (t < 32)
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],512;" ::
            "r"((unsigned)__cvta_generic_to_shared(&base))
        : "memory");
  const unsigned value = F::bits(1) * (F::Compact ? 17 : 1);
  for (unsigned which = 0; which < 2; ++which)
    for (unsigned i = t; i < (which ? N * K : M * AK) / Width; i += 128) {
      const unsigned r = i / (which ? K / Width : AK / Width),
                     k = i % (which ? K / Width : AK / Width);
      unsigned char *p = which ? b + B::offset(r, k) : a + A::offset(r, k);
      if constexpr (F::Bytes == 4)
        *reinterpret_cast<unsigned *>(p) = value;
      else if constexpr (F::Bytes == 2)
        *reinterpret_cast<unsigned short *>(p) = value;
      else
        *p = value;
    }
  __syncthreads();
  for (unsigned col = 0; col < N; col += 4)
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x4.b32 [%0],{%1,%1,%1,%1};" ::"r"(base +
                                                                          col),
        "r"(0u)
        : "memory");
  unsigned packed = 0;
  for (unsigned i = 0; i < 4 / F::Bytes; ++i)
    packed |= value << (i * 8 * F::Bytes);
  for (unsigned word = 0; word < 8; ++word)
    asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::"r"(
                     base + 256 + word),
                 "r"(packed)
                 : "memory");
  if constexpr (Sparse)
    for (unsigned word = 0; word < 2; ++word)
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::"r"(
                       base + 280 + word),
                   "r"(0x44444444u)
                   : "memory");
  if constexpr (F::Scaled)
    for (unsigned word = 0; word < 8; ++word)
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::"r"(
                       base + 288 + word),
                   "r"(0x7f7f7f7fu)
                   : "memory");
  asm volatile(
      "tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;" ::
          : "memory");
  __syncthreads();
  asm volatile(
      "fence.proxy.async.shared::cta; tcgen05.fence::after_thread_sync;" ::
          : "memory");
  if (!t) {
    const unsigned long long ad = (__cvta_generic_to_shared(a) >> 4) |
                                  (uint64_t(A::Lbo / 16) << 16) |
                                  (uint64_t(A::Sbo / 16) << 32) | (1ull << 46);
    const unsigned long long bd = (__cvta_generic_to_shared(b) >> 4) |
                                  (uint64_t(B::Lbo / 16) << 16) |
                                  (uint64_t(B::Sbo / 16) << 32) | (1ull << 46);
    constexpr unsigned Type = F::Compact  ? 1
                              : Kind <= 2 ? Kind
                              : Kind == 4 ? 1
                                          : 0;
    constexpr unsigned descriptor = (M / 16 << 24) | (N / 8 << 17) |
                                    (Type << 7) | (Type << 10) |
                                    (F::Scaled   ? 1u << 23
                                     : Kind == 4 ? 2u << 4
                                                 : 1u << 4) |
                                    (Sparse ? 4u : 0);
    unsigned sm;
    asm volatile("mov.u32 %0,%%smid;" : "=r"(sm));
    const auto first_start = clock64();
    issue<Kind, TA, Sparse, Mode == 1 ? 1 : 0>(base, ad, bd, descriptor);
    complete(bar);
    const auto first_cycles = clock64() - first_start;
    const auto start = clock64();
#pragma unroll 1
    for (unsigned i = 0; i < iterations; ++i) {
      if constexpr (Mode == 1) {
        if (i + 1 == iterations)
          issue<Kind, TA, Sparse, 3>(base, ad, bd, descriptor);
        else
          issue<Kind, TA, Sparse, 2>(base, ad, bd, descriptor);
      } else
        issue<Kind, TA, Sparse, Mode == 2 ? 4 : 0>(base, ad, bd, descriptor);
      if constexpr (Serial) complete(bar + (i + 1) * 8);
    }
    if constexpr (!Serial) complete(bar + 8);
    out[0] = {(unsigned long long)(clock64() - start),
              (unsigned long long)first_cycles, sm, 0, 0};
  }
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  const float expected = float(AK * (iterations + 1));
  for (unsigned col = 0; col < N; ++col) {
    unsigned got;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0},[%1];"
                 : "=r"(got)
                 : "r"(base + col));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    const bool match = Kind == 4 ? got == unsigned(expected)
                                 : __uint_as_float(got) == expected;
    if (!match) atomicAdd(&out[0].errors, 1);
    if (!t && !col) out[0].first = got;
  }
  __syncthreads();
  if (t < 32)
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,512; "
        "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::"r"(base)
        : "memory");
}

unsigned sequence = 0;
int selection = -1;
bool list_only = false;
template <unsigned Kind, bool TA, bool Sparse, unsigned Mode, bool Serial>
void run(unsigned n, unsigned rep) {
  const unsigned index = sequence++;
  if (list_only) {
    std::printf("%u,%u,%u,%u,%u,%u,%u\n", index, Kind, TA, Sparse, Mode, Serial,
                n);
    return;
  }
  if (selection >= 0 && index != unsigned(selection)) return;
  Sample *device, result;
  CUDA_OK(cudaMalloc(&device, sizeof(result)));
  mma_timing<Kind, TA, Sparse, Mode, Serial><<<1, 128>>>(device, n);
  CUDA_OK(cudaGetLastError());
  CUDA_OK(cudaDeviceSynchronize());
  CUDA_OK(cudaMemcpy(&result, device, sizeof(result), cudaMemcpyDeviceToHost));
  CUDA_OK(cudaFree(device));
  std::printf("%u,%u,%u,%u,%u,%u,%u,%u,%u,%llu,%llu,%u,%u\n", index, Kind, TA,
              Sparse, Mode, Serial, n, rep, result.sm, result.cycles,
              result.first_cycles, result.errors, result.first);
  if (result.errors) std::exit(2);
}
template <unsigned Kind, bool Sparse>
void modes(unsigned n, unsigned rep) {
  run<Kind, false, Sparse, 0, false>(n, rep);
  run<Kind, false, Sparse, 1, false>(n, rep);
  run<Kind, true, Sparse, 0, false>(n, rep);
  run<Kind, true, Sparse, 1, false>(n, rep);
  run<Kind, true, Sparse, 0, true>(n, rep);
  run<Kind, true, Sparse, 1, true>(n, rep);
  if constexpr (Kind < 5) {
    run<Kind, true, Sparse, 2, false>(n, rep);
    run<Kind, true, Sparse, 2, true>(n, rep);
  }
}
template <unsigned Kind>
void sparsity(unsigned n, unsigned rep) {
  modes<Kind, false>(n, rep);
  modes<Kind, true>(n, rep);
}
int main(int argc, char **argv) {
  list_only = argc > 1 && std::strcmp(argv[1], "--list") == 0;
  if (const char *s = std::getenv("TCGEN05_PROBE_CASE"))
    selection = std::atoi(s);
  const unsigned reps = list_only ? 1 : argc > 1 ? std::atoi(argv[1]) : 3;
  const unsigned n = argc > 2 ? std::atoi(argv[2]) : 64;
  if (!reps || !n || n > 1024 || selection >= int(reps * 232)) return 1;
  std::puts(list_only ? "case,kind,tmem_a,sparse,mode,serial,iterations"
                      : "case,kind,tmem_a,sparse,mode,serial,iterations,rep,sm,"
                        "cycles,first_cycles,errors,first");
  for (unsigned rep = 0; rep < reps; ++rep)
    for (unsigned count : {n, 4 * n}) {
      sparsity<0>(count, rep);
      sparsity<1>(count, rep);
      sparsity<2>(count, rep);
      sparsity<3>(count, rep);
      sparsity<4>(count, rep);
      sparsity<5>(count, rep);
      sparsity<6>(count, rep);
      sparsity<7>(count, rep);
    }
}
