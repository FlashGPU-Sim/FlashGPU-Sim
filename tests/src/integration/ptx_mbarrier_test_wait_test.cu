#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>

// mbarrier.test_wait (parity and state-token forms), arrive.noComplete
// and arrive_drop (PTX ISA mbarrier), single warp, lane 0 drives:
//   barrier A (expected 2): test_wait.parity 0 is false; expect_tx 16;
//   arrive.noComplete count 2 must not complete the phase while the tx
//   is outstanding (test_wait on the returned state token is false);
//   complete_tx 16 completes it (parity and state test_wait true).
//   barrier B (expected 2): arrive_drop count 1 lowers the expected
//   count, one further arrive completes the phase.
namespace {
__device__ uint32_t mbar_addr(const void *p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ int test_wait_parity(uint32_t addr, uint32_t parity) {
  int r;
  asm volatile(
      "{\n\t.reg .pred P;\n\t"
      "mbarrier.test_wait.parity.shared.b64 P, [%1], %2;\n\t"
      "selp.s32 %0, 1, 0, P;\n\t}"
      : "=r"(r)
      : "r"(addr), "r"(parity));
  return r;
}
__device__ int try_wait_state(uint32_t addr, uint64_t state) {
  int r;
  asm volatile(
      "{\n\t.reg .pred P;\n\t"
      "mbarrier.try_wait.shared.b64 P, [%1], %2;\n\t"
      "selp.s32 %0, 1, 0, P;\n\t}"
      : "=r"(r)
      : "r"(addr), "l"(state));
  return r;
}
__device__ int try_wait_state_hint(uint32_t addr, uint64_t state,
                                   uint32_t hint) {
  int r;
  asm volatile(
      "{\n\t.reg .pred P;\n\t"
      "mbarrier.try_wait.shared::cta.b64 P, [%1], %2, %3;\n\t"
      "selp.s32 %0, 1, 0, P;\n\t}"
      : "=r"(r)
      : "r"(addr), "l"(state), "r"(hint));
  return r;
}
__device__ int try_wait_parity(uint32_t addr, uint32_t parity) {
  int r;
  asm volatile(
      "{\n\t.reg .pred P;\n\t"
      "mbarrier.try_wait.parity.shared.b64 P, [%1], %2;\n\t"
      "selp.s32 %0, 1, 0, P;\n\t}"
      : "=r"(r)
      : "r"(addr), "r"(parity));
  return r;
}
__device__ int test_wait_state(uint32_t addr, uint64_t state) {
  int r;
  asm volatile(
      "{\n\t.reg .pred P;\n\t"
      "mbarrier.test_wait.shared.b64 P, [%1], %2;\n\t"
      "selp.s32 %0, 1, 0, P;\n\t}"
      : "=r"(r)
      : "r"(addr), "l"(state));
  return r;
}

__global__ void mbarrier_test_kernel(int *out) {
  __shared__ __align__(8) uint64_t bar_a;
  __shared__ __align__(8) uint64_t bar_b;
  if (threadIdx.x == 0) {
    const uint32_t a = mbar_addr(&bar_a);
    const uint32_t b = mbar_addr(&bar_b);
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(a), "r"(2));
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(b), "r"(2));
    out[0] = test_wait_parity(a, 0);  // 0: phase 0 incomplete
    asm volatile("mbarrier.expect_tx.shared.b64 [%0], %1;" ::"r"(a),
                 "r"(16));
    uint64_t state;
    asm volatile(
        "mbarrier.arrive.noComplete.shared.b64 %0, [%1], %2;"
        : "=l"(state)
        : "r"(a), "r"(2));
    out[1] = test_wait_state(a, state);   // 0: tx outstanding
    out[2] = test_wait_parity(a, 0);      // 0
    out[8] = try_wait_state(a, state);    // 0: token form, tx outstanding
    out[9] = try_wait_state_hint(a, state, 1000);  // 0: with suspend hint
    out[10] = try_wait_parity(a, 0);      // 0: parity form regression
    asm volatile("mbarrier.complete_tx.shared.b64 [%0], %1;" ::"r"(a),
                 "r"(16));
    out[3] = test_wait_parity(a, 0);      // 1: phase 0 complete
    out[4] = test_wait_state(a, state);   // 1
    out[5] = test_wait_parity(a, 1);      // 0: phase 1 incomplete
    out[11] = try_wait_state(a, state);   // 1: token phase complete
    out[12] = try_wait_state_hint(a, state, 1000);  // 1
    out[13] = try_wait_parity(a, 0);      // 1
    // Token from the next phase's arrive: incomplete until it completes.
    uint64_t state1;
    asm volatile("mbarrier.arrive.shared.b64 %0, [%1], %2;"
                 : "=l"(state1)
                 : "r"(a), "r"(1));
    out[14] = try_wait_state(a, state1);  // 0: one arrival still owed
    asm volatile("mbarrier.arrive.shared.b64 %0, [%1], %2;"
                 : "=l"(state1)
                 : "r"(a), "r"(1));
    out[15] = try_wait_state(a, state1);  // 1

    uint64_t state_b;
    asm volatile("mbarrier.arrive_drop.shared.b64 %0, [%1], %2;"
                 : "=l"(state_b)
                 : "r"(b), "r"(1));
    out[6] = test_wait_state(b, state_b);  // 0: one arrival still owed
    asm volatile("mbarrier.arrive.shared.b64 %0, [%1], %2;"
                 : "=l"(state_b)
                 : "r"(b), "r"(1));
    out[7] = test_wait_parity(b, 0);  // 1
  }
}
}  // namespace

TEST(PtxMbarrierTestWaitTest, TestWaitNoCompleteArriveDrop) {
  int *d = nullptr;
  ASSERT_EQ(cudaMalloc(&d, 16 * sizeof(int)), cudaSuccess);
  mbarrier_test_kernel<<<1, 32>>>(d);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  int h[16] = {};
  ASSERT_EQ(cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost), cudaSuccess);
  cudaFree(d);
  const int expected[16] = {0, 0, 0, 1, 1, 0, 0, 1,
                            0, 0, 0, 1, 1, 1, 0, 1};
  for (int i = 0; i < 16; ++i) EXPECT_EQ(h[i], expected[i]) << "case " << i;
}
