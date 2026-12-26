#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <vector>
#include "raw_dump.h"

namespace {
// Four-row copies touch one row in each 32-row partition, not four adjacent
// rows. Dump the whole image so the B200 probe also verifies untouched rows.
template <unsigned Shape, unsigned Bits, unsigned Group, unsigned Lane = 0>
__global__ void copy_formats(unsigned *output) {
  constexpr unsigned Rows = Shape == 2   ? 4
                            : Shape >= 3 ? (Shape == 5 ? 32 : 64)
                                         : 128;
  constexpr unsigned Words = Shape == 0 || Shape == 2 ? 8 : 4;
  __shared__ __align__(1024) unsigned source[128 * 8];
  __shared__ __align__(8) unsigned long long barrier;
  __shared__ unsigned tmem;
  const unsigned tid = threadIdx.x, rank = blockIdx.x;
  for (unsigned i = tid; i < 128 * 8; i += 128) source[i] = 0xdeadbeefu;
  __syncthreads();
  // Each 16-element atom includes poisoned padding, which must be ignored.
  for (unsigned row = tid; row < Rows; row += 128)
    for (unsigned atom = 0; atom < Words / 4; ++atom) {
      unsigned packed[4] = {};
      for (unsigned element = 0; element < 16; ++element) {
        const unsigned value =
            (row * 13 + atom * 17 + element * 7 + rank * 19 + 1) &
            ((1u << Bits) - 1);
        const unsigned bit = element * Bits;
        packed[bit / 32] |= value << (bit % 32);
        if (bit % 32 + Bits > 32)
          packed[bit / 32 + 1] |= value >> (32 - bit % 32);
      }
      for (unsigned word = Bits / 2; word < 4; ++word)
        packed[word] = 0xa5a5a5a5u;
      for (unsigned word = 0; word < 4; ++word)
        source[row * 4 + atom * Rows * 4 + word] = packed[word];
    }
  const unsigned bar = (unsigned)__cvta_generic_to_shared(&barrier);
  if (!tid)
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(bar) : "memory");
  if (tid < 32) {
    if constexpr (Group == 1)
      asm volatile(
          "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],32;" ::
              "r"((unsigned)__cvta_generic_to_shared(&tmem))
          : "memory");
    else
      asm volatile(
          "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0],32;" ::
              "r"((unsigned)__cvta_generic_to_shared(&tmem))
          : "memory");
  }
  __syncthreads();
  for (unsigned col = 0; col < 8; col += 4)
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x4.b32 [%0],{%1,%1,%1,%1};" ::"r"(tmem +
                                                                          col),
        "r"(0xf00dcafeu)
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
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  if (tid == 3 && (Group == 1 || !rank)) {
    const unsigned long long descriptor =
        ((unsigned)__cvta_generic_to_shared(source) >> 4) |
        (static_cast<unsigned long long>(Shape <= 2 ? Rows : 0) << 16) |
        (8ull << 32) | (1ull << 46);
    const unsigned address = tmem + (Lane << 16);
#define COPY(G, SH, FORMAT)                             \
  asm volatile("tcgen05.cp.cta_group::" G "." SH FORMAT \
               " [%0],%1;" ::"r"(address),              \
               "l"(descriptor)                          \
               : "memory")
#define FORMAT(G, SH)                \
  if constexpr (Bits == 8) {         \
    COPY(G, SH, "");                 \
  } else if constexpr (Bits == 6) {  \
    COPY(G, SH, ".b8x16.b6x16_p32"); \
  } else {                           \
    COPY(G, SH, ".b8x16.b4x16_p64"); \
  }
#define SHAPES(G)                       \
  if constexpr (Shape == 0) {           \
    FORMAT(G, "128x256b");              \
  } else if constexpr (Shape == 1) {    \
    FORMAT(G, "128x128b");              \
  } else if constexpr (Shape == 2) {    \
    FORMAT(G, "4x256b");                \
  } else if constexpr (Shape == 3) {    \
    FORMAT(G, "64x128b.warpx2::02_13"); \
  } else if constexpr (Shape == 4) {    \
    FORMAT(G, "64x128b.warpx2::01_23"); \
  } else {                              \
    FORMAT(G, "32x128b.warpx4");        \
  }
    if constexpr (Group == 1) {
      SHAPES("1");
    } else {
      SHAPES("2");
    }
#undef SHAPES
#undef FORMAT
#undef COPY
    if constexpr (Group == 1)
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
      "{ .reg .pred p; done: mbarrier.try_wait.parity.shared::cta.b64 "
      "p,[%0],0; @!p bra done; }" ::"r"(bar)
      : "memory");
  for (unsigned col = 0; col < 8; ++col) {
    unsigned value;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0},[%1];"
                 : "=r"(value)
                 : "r"(tmem + col));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    output[(rank * 128 + tid) * 8 + col] = value;
  }
  __syncthreads();
  if constexpr (Group == 2)
    asm volatile(
        "barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::
            : "memory");
  if (tid < 32) {
    if constexpr (Group == 1)
      asm volatile(
          "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,32; "
          "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::"r"(
              tmem)
          : "memory");
    else
      asm volatile(
          "tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0,32; "
          "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::"r"(
              tmem)
          : "memory");
  }
}

template <unsigned Shape, unsigned Bits, unsigned Group, unsigned Lane = 0>
void check() {
  SCOPED_TRACE(::testing::Message() << "shape=" << Shape << " bits=" << Bits
                                    << " group=" << Group << " lane=" << Lane);
  unsigned *device;
  std::vector<unsigned> output(Group * 128 * 8);
  ASSERT_EQ(cudaMalloc(&device, output.size() * 4), cudaSuccess);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {Group, 1, 1};
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(Group);
  config.blockDim = dim3(128);
  config.attrs = &attr;
  config.numAttrs = 1;
  ASSERT_EQ(cudaLaunchKernelEx(&config, copy_formats<Shape, Bits, Group, Lane>,
                               device),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(output.data(), device, output.size() * 4,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
  ASSERT_TRUE(tcgen05_dump_raw(
      "cp-shape" + std::to_string(Shape) + "-bits" + std::to_string(Bits) +
          "-group" + std::to_string(Group) + "-lane" + std::to_string(Lane),
      output));
  for (unsigned rank = 0; rank < Group; ++rank)
    for (unsigned row = 0; row < 128; ++row)
      for (unsigned col = 0; col < 8; ++col) {
        unsigned expected = 0xf00dcafeu;
        if ((Shape != 2 || row % 32 == Lane) &&
            (Shape == 0 || Shape == 2 || col < 4)) {
          const unsigned source_row = Shape == 2   ? row / 32
                                      : Shape == 3 ? row % 64
                                      : Shape == 4 ? row / 64 * 32 + row % 32
                                      : Shape == 5 ? row % 32
                                                   : row;
          expected = 0;
          for (unsigned byte = 0; byte < 4; ++byte) {
            unsigned value = (source_row * 13 + col / 4 * 17 +
                              (col % 4 * 4 + byte) * 7 + rank * 19 + 1) &
                             ((1u << Bits) - 1);
            if constexpr (Bits == 4) value <<= 2;
            expected |= value << (8 * byte);
          }
        }
        ASSERT_EQ(output[(rank * 128 + row) * 8 + col], expected)
            << "rank=" << rank << " row=" << row << " col=" << col;
      }
}
template <unsigned Shape, unsigned Group>
void formats() {
  check<Shape, 8, Group>();
  check<Shape, 6, Group>();
  check<Shape, 4, Group>();
}
template <unsigned Group>
void all_shapes() {
  formats<0, Group>();
  formats<1, Group>();
  formats<2, Group>();
  formats<3, Group>();
  formats<4, Group>();
  formats<5, Group>();
}
TEST(Tcgen05CopyFormats, SingleAllShapes) { all_shapes<1>(); }
TEST(Tcgen05CopyFormats, PairedAllShapes) { all_shapes<2>(); }
TEST(Tcgen05CopyFormats, FourRowNonzeroLane) {
  check<2, 8, 1, 31>();
  check<2, 6, 1, 16>();
  check<2, 4, 2, 7>();
}
}  // namespace
