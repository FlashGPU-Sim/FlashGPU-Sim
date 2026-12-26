#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>

namespace {
// A timing regression, not a hardware latency measurement. The test compares
// register progress and the next memory endpoint against an injected delay.
template <bool Sequential, bool RegisterMma = false>
__global__ void store_fence(uint64_t *elapsed, unsigned *values, unsigned mask) {
  __shared__ unsigned data[32];
  const unsigned lane = threadIdx.x;
  const unsigned addr = unsigned(__cvta_generic_to_shared(data + lane));
  uint64_t begin, end, memory_end;
  unsigned value;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(begin) :: "memory");
  asm volatile("st.shared.u32 [%0],%1;" :: "r"(addr), "r"(lane + 42) : "memory");
  if constexpr (Sequential)
    asm volatile("fence.sc.cta;" ::: "memory");
  else
    asm volatile("fence.cta;" ::: "memory");
  if constexpr (RegisterMma) {
    float a = 0, b = 0, c = 0, d = 0;
    const unsigned ones = 0x3c003c00;
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i)
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
          "{%0,%1,%2,%3}, {%4,%4,%4,%4}, {%4,%4}, {%0,%1,%2,%3};"
          : "+f"(a), "+f"(b), "+f"(c), "+f"(d) : "r"(ones));
    // Depend on all four accumulator registers; a valid chain produces 64
    // in each. A zero timestamp also makes the elapsed-time assertion fail.
    asm volatile("{ .reg .pred p; setp.eq.f32 p,%1,0f43800000; "
                 "@!p bra bad; mov.u64 %0, %%clock64; bra done; "
                 "bad: mov.u64 %0,0; done: }"
                 : "=l"(end) : "f"(a + b + c + d) : "memory");
  } else {
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(end) :: "memory");
  }
  // The load address depends on the post-fence clock so ptxas cannot hoist
  // it ahead of that endpoint. mask is a runtime zero, not a constant fold.
  const unsigned next_addr = addr + (unsigned(end) & mask);
  asm volatile("ld.shared.u32 %0,[%1];" : "=r"(value) : "r"(next_addr) : "memory");
  // Keep the second endpoint behind a load-result-dependent branch.
  asm volatile("{ .reg .pred p; setp.eq.u32 p,%1,%2; @!p bra bad; "
               "mov.u64 %0, %%clock64; bra done; "
               "bad: mov.u64 %0,0; done: }"
               : "=l"(memory_end) : "r"(value), "r"(lane + 42) : "memory");
  elapsed[lane] = end - begin;
  elapsed[lane + 32] = memory_end - begin;
  values[lane] = value;
}

template <bool Sequential, bool RegisterMma = false>
void check() {
  unsigned delay = 0;
  std::ifstream config("gpgpusim.config");
  for (std::string line; std::getline(config, line);) {
    std::istringstream fields(line);
    std::string option;
    fields >> option;
    if (option == "-gpgpu_smem_store_visibility_latency") fields >> delay;
  }
  // A production delay (e.g. 4 cycles) is shorter than the clock/fence
  // instruction sequence itself, so it cannot isolate ALU progress. The CI
  // post-check injects exactly 512 cycles and rejects skipped tests there.
  if (delay != 512)
    GTEST_SKIP() << "Requires injected 512-cycle shared-store visibility delay";
  uint64_t *elapsed;
  unsigned *values;
  ASSERT_EQ(cudaMalloc(&elapsed, 64 * sizeof(uint64_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&values, 32 * sizeof(unsigned)), cudaSuccess);
  store_fence<Sequential, RegisterMma><<<1,32>>>(elapsed, values, 0);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint64_t clocks[64]; unsigned output[32];
  ASSERT_EQ(cudaMemcpy(clocks, elapsed, sizeof(clocks), cudaMemcpyDeviceToHost), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(output, values, sizeof(output), cudaMemcpyDeviceToHost), cudaSuccess);
  printf("shared-fence mode=%s mma=%d register_cycles=%llu memory_cycles=%llu delay=%u\n",
         Sequential ? "sc" : "default", RegisterMma,
         (unsigned long long)clocks[0], (unsigned long long)clocks[32], delay);
  for (unsigned lane = 0; lane < 32; ++lane) {
    EXPECT_EQ(output[lane], lane + 42);
    EXPECT_LT(clocks[lane], delay) << "fence blocked register-only progress";
    EXPECT_GE(clocks[lane + 32], delay)
        << "later shared load passed before store visibility";
  }
  EXPECT_EQ(cudaFree(elapsed), cudaSuccess);
  EXPECT_EQ(cudaFree(values), cudaSuccess);
}
TEST(SharedFenceVisibility, Default) { check<false>(); }
TEST(SharedFenceVisibility, Sequential) { check<true>(); }
TEST(SharedFenceVisibility, RegisterMmaDefault) { check<false, true>(); }
TEST(SharedFenceVisibility, RegisterMmaSequential) { check<true, true>(); }
} // namespace
