#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
// Remote=1 uses a cluster shared offset; Remote=2 uses its generic pointer.
// Both ranks issue to the opposite rank, and two clusters catch rank aliasing.
template <unsigned Group, unsigned Quarter, unsigned Column,
          unsigned Remote = 0>
__global__ void shift_commit(unsigned *out) {
  __shared__ unsigned base;
  __shared__ __align__(8) unsigned long long barrier;
  const unsigned tid = threadIdx.x;
  const unsigned bar = (unsigned)__cvta_generic_to_shared(&barrier);
  const unsigned slot = (unsigned)__cvta_generic_to_shared(&base);
  if (tid < 32) {
    if constexpr (Group == 1)
      asm volatile(
          "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],32;" ::
              "r"(slot)
          : "memory");
    else
      asm volatile(
          "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0],32;" ::
              "r"(slot)
          : "memory");
  }
  if (tid == 0)
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(bar) : "memory");
  __syncthreads();
  for (unsigned col = 0; col < 16; col += 4) {
    const unsigned v = blockIdx.x * 100000 + tid * 16 + col + 17;
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x4.b32 [%0],{%1,%2,%3,%4};" ::"r"(base +
                                                                          col),
        "r"(v), "r"(v + 1), "r"(v + 2), "r"(v + 3)
        : "memory");
  }
  asm volatile(
      "tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;" ::
          : "memory");
  __syncthreads();
  if constexpr (Group == 2 || Remote)
    asm volatile(
        "barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::
            : "memory");
  // A nonzero issuing lane checks that the single-thread instruction isn't
  // incorrectly restricted to lane 0 by either frontend.
  if (tid == 7 && (Group == 1 || blockIdx.x % 2 == 0)) {
    const unsigned address = base + (Quarter * 32u << 16) + Column;
    if constexpr (Group == 1)
      asm volatile("tcgen05.shift.cta_group::1.down [%0];" ::"r"(address)
                   : "memory");
    else
      asm volatile("tcgen05.shift.cta_group::2.down [%0];" ::"r"(address)
                   : "memory");
    if constexpr (Remote) {
      unsigned peer;
      asm volatile("mapa.shared::cluster.u32 %0,%1,%2;"
                   : "=r"(peer)
                   : "r"(bar), "r"((blockIdx.x % 2) ^ 1u));
      if constexpr (Remote == 2) {
        unsigned long long generic;
        asm volatile("{ .reg .u64 a; cvt.u64.u32 a,%1; cvta.shared.u64 %0,a; }"
                     : "=l"(generic)
                     : "r"(peer));
        asm volatile(
            "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"l"(
                generic)
            : "memory");
      } else
        asm volatile(
            "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster."
            "b64 [%0];" ::"r"(peer)
            : "memory");
    } else if constexpr (Group == 1)
      asm volatile(
          "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(
              bar)
          : "memory");
    else
      asm volatile(
          "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster."
          "multicast::cluster.b64 [%0],%1;" ::"r"(bar),
          "h"((unsigned short)3)
          : "memory");
  }
  asm volatile(
      "{ .reg .pred p; wait_shift: mbarrier.try_wait.parity.shared::cta.b64 "
      "p,[%0],0; @!p bra wait_shift; }" ::"r"(bar)
      : "memory");
  if constexpr (Remote)
    asm volatile(
        "barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::
            : "memory");
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  for (unsigned col = 0; col < 16; col += 4) {
    unsigned a, b, c, d;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3},[%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "r"(base + col));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    const unsigned i = (blockIdx.x * 128 + tid) * 16 + col;
    out[i] = a;
    out[i + 1] = b;
    out[i + 2] = c;
    out[i + 3] = d;
  }
  __syncthreads();
  if constexpr (Group == 2 || Remote)
    asm volatile(
        "barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::
            : "memory");
  if (tid < 32) {
    if constexpr (Group == 1)
      asm volatile(
          "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned; "
          "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,32;" ::"r"(base)
          : "memory");
    else
      asm volatile(
          "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned; "
          "tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0,32;" ::"r"(base)
          : "memory");
  }
}

template <unsigned Group, unsigned Quarter, unsigned Column,
          unsigned Remote = 0>
void check_shift() {
  constexpr bool cluster = Group == 2 || Remote;
  constexpr unsigned ctas = cluster ? 4 : 2;
  unsigned *device = nullptr;
  std::vector<unsigned> result(ctas * 128 * 16);
  ASSERT_EQ(cudaMalloc(&device, result.size() * 4), cudaSuccess);
  cudaLaunchConfig_t launch{};
  launch.gridDim = dim3(ctas);
  launch.blockDim = dim3(128);
  cudaLaunchAttribute attr{};
  if constexpr (cluster) {
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {2, 1, 1};
    launch.attrs = &attr;
    launch.numAttrs = 1;
  }
  ASSERT_EQ(cudaLaunchKernelEx(
                &launch, shift_commit<Group, Quarter, Column, Remote>, device),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(result.data(), device, result.size() * 4,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
  if (const char *dir = std::getenv("TCGEN05_RAW_DIR")) {
    char path[4096];
    std::snprintf(path, sizeof(path), "%s/shift-g%u-q%u-c%u-r%u.bin", dir,
                  Group, Quarter, Column, Remote);
    FILE *f = std::fopen(path, "wb");
    ASSERT_NE(f, nullptr);
    ASSERT_EQ(std::fwrite(result.data(), sizeof(unsigned), result.size(), f),
              result.size());
    ASSERT_EQ(std::fclose(f), 0);
  }
  for (unsigned cta = 0; cta < ctas; ++cta)
    for (unsigned row = 0; row < 128; ++row)
      for (unsigned col = 0; col < 16; ++col) {
        const bool selected = col >= Column && col < Column + 8;
        if (selected && row % 32 == 31)
          continue;  // Last row is retained on measured B200.
        const unsigned src = selected ? row + 1 : row;
        EXPECT_EQ(result[(cta * 128 + row) * 16 + col],
                  cta * 100000 + src * 16 + col + 17)
            << "cta=" << cta << " row=" << row << " col=" << col;
      }
}
TEST(Tcgen05Shift, FirstQuarter) { check_shift<1, 0, 0>(); }
TEST(Tcgen05Shift, LastQuarterOffsetColumns) { check_shift<1, 3, 8>(); }
TEST(Tcgen05Shift, PairedMiddleQuarter) { check_shift<2, 1, 0>(); }
TEST(Tcgen05Shift, PairedLastQuarterOffsetColumns) { check_shift<2, 3, 8>(); }
TEST(Tcgen05Shift, RemoteCommitShared) { check_shift<1, 2, 0, 1>(); }
TEST(Tcgen05Shift, RemoteCommitGeneric) { check_shift<1, 2, 8, 2>(); }
}  // namespace
