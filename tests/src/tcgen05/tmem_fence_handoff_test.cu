#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <vector>

namespace {
// The producer and consumer are different lanes in the same warp. PTX permits
// CP -> MMA implicit pipelining with thread synchronization; this does not use
// a CP completion commit as a substitute for the fence handoff being tested.
template <unsigned Copies, bool CrossWarp = false>
__global__ void fence_handoff(float *output) {
  __shared__ __align__(1024) unsigned a[128 * 8], b[128 * 8];
  __shared__ unsigned base;
  __shared__ __align__(8) unsigned long long bar, producer;
  const unsigned t = threadIdx.x;
  for (unsigned i = t; i < 128 * 8; i += 128) {
    a[i] = 0x40004000;
    b[i] = 0x3c003c00;
  }
  const unsigned bp = (unsigned)__cvta_generic_to_shared(&bar);
  const unsigned pp = (unsigned)__cvta_generic_to_shared(&producer);
  if (t == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(bp) : "memory");
    if constexpr (CrossWarp)
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(pp) : "memory");
  }
  if (t < 32)
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],64;" ::
            "r"((unsigned)__cvta_generic_to_shared(&base))
        : "memory");
  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  const unsigned long long ad = ((unsigned)__cvta_generic_to_shared(a) >> 4) |
                                (128ull << 16) | (8ull << 32) | (1ull << 46);
  const unsigned long long bd = ((unsigned)__cvta_generic_to_shared(b) >> 4) |
                                (8ull << 16) | (16ull << 32) | (1ull << 46);
  if (t == 0) {
    for (unsigned i = 0; i < Copies; ++i)
      asm volatile("tcgen05.cp.cta_group::1.128x256b [%0],%1;" ::"r"(base + 32),
                   "l"(ad)
                   : "memory");
    if constexpr (CrossWarp)
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" :: "r"(pp) : "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  }
  __syncwarp();
  if (t == (CrossWarp ? 39u : 7u)) {
    // A fence alone does not complete another warp's asynchronous CP.
    if constexpr (CrossWarp)
      asm volatile("{ .reg .pred p; wait_cp: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],0; @!p bra wait_cp; }" :: "r"(pp) : "memory");
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned desc = (8u << 24) | (1u << 17) | 0x10;
    asm volatile(
        "{ .reg .pred p; mov.pred p,0; tcgen05.mma.cta_group::1.kind::f16 "
        "[%0],[%1],%2,%3,p; }" ::"r"(base),
        "r"(base + 32), "l"(bd), "r"(desc)
        : "memory");
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(bp)
        : "memory");
  }
  asm volatile(
      "{ .reg .pred p; wait_handoff: mbarrier.try_wait.parity.shared::cta.b64 "
      "p,[%0],0; @!p bra wait_handoff; }" ::"r"(bp)
      : "memory");
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  for (unsigned col = 0; col < 8; col += 4) {
    unsigned x, y, z, w;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3},[%4];"
                 : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
                 : "r"(base + col));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    const unsigned i = (blockIdx.x * 128 + t) * 8 + col;
    output[i] = __uint_as_float(x);
    output[i + 1] = __uint_as_float(y);
    output[i + 2] = __uint_as_float(z);
    output[i + 3] = __uint_as_float(w);
  }
  __syncthreads();
  if (t < 32)
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,64; "
        "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::"r"(base)
        : "memory");
}
template <unsigned Copies, bool CrossWarp = false>
void check_handoff() {
  float *device;
  std::vector<float> result(2 * 128 * 8);
  ASSERT_EQ(cudaMalloc(&device, result.size() * 4), cudaSuccess);
  fence_handoff<Copies, CrossWarp><<<2, 128>>>(device);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(result.data(), device, result.size() * 4,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
  for (unsigned i = 0; i < result.size(); ++i)
    EXPECT_EQ(result[i], 32.f) << "index=" << i;
}
TEST(Tcgen05FenceHandoff, CopyThenMmaDifferentLane) { check_handoff<1>(); }
TEST(Tcgen05FenceHandoff, CopyBurstThenMmaDifferentLane) { check_handoff<8>(); }
TEST(Tcgen05FenceHandoff, CrossWarpCopyCompletedBeforeMma) { check_handoff<1, true>(); }
TEST(Tcgen05FenceHandoff, CrossWarpBurstCompletedBeforeMma) { check_handoff<8, true>(); }
}  // namespace
