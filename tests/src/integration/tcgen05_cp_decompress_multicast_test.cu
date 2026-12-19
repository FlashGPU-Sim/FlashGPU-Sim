#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

// tcgen05.cp decompression (.b8x16.b6x16_p32 / .b8x16.b4x16_p64) and
// multicast (.warpx2::02_13 / .warpx2::01_23 / .warpx4) functional test.
//
// Each case copies a shared-memory tile into TMEM with one tcgen05.cp,
// then drains all 128 TMEM lanes with tcgen05.ld and compares against a
// host reference computed directly from the PTX ISA description:
// sub-byte elements are packed contiguously little-endian in each
// 16-byte chunk (followed by ignored padding) and widened into byte
// containers; multicast tiles are replicated across the four 32-lane
// warp blocks, with .warpx2 splitting the 64-row tile across each warp
// pair.

namespace {

constexpr int kThreads = 128;
constexpr int kWordsPerRow = 4;  // 128b rows.
constexpr int kMaxSrcRows = 128;

enum CpMode {
  kWarpx4B4 = 0,     // 32x128b.warpx4.b8x16.b4x16_p64
  kWarpx2_02_13B6,   // 64x128b.warpx2::02_13.b8x16.b6x16_p32
  kWarpx2_01_23,     // 64x128b.warpx2::01_23 (no decompression)
  kPlain128B6,       // 128x128b.b8x16.b6x16_p32
};

int src_rows(CpMode mode) {
  switch (mode) {
    case kWarpx4B4:
      return 32;
    case kWarpx2_02_13B6:
    case kWarpx2_01_23:
      return 64;
    case kPlain128B6:
      return 128;
  }
  return 0;
}

int elem_bits(CpMode mode) {
  switch (mode) {
    case kWarpx4B4:
      return 4;
    case kWarpx2_02_13B6:
    case kPlain128B6:
      return 6;
    case kWarpx2_01_23:
      return 8;
  }
  return 0;
}

// Deterministic source element / byte values.
uint32_t src_value(CpMode mode, int row, int i) {
  if (elem_bits(mode) == 8) return (row * 31 + i * 17 + 5) & 0xffu;
  const uint32_t mask = (1u << elem_bits(mode)) - 1;
  return (row * 7 + i * 3 + 1) & mask;
}

// Build the shared-memory source tile (rows x 4 words). For decompression
// modes each row is one 16-byte chunk: 16 packed elements followed by
// padding filled with a sentinel that must be ignored.
std::vector<uint32_t> build_src_tile(CpMode mode) {
  const int rows = src_rows(mode);
  std::vector<uint32_t> tile(rows * kWordsPerRow, 0xdeadbeefu);
  if (elem_bits(mode) == 8) {
    for (int row = 0; row < rows; ++row)
      for (int i = 0; i < 16; ++i)
        tile[row * kWordsPerRow + i / 4] =
            (tile[row * kWordsPerRow + i / 4] & ~(0xffu << (8 * (i % 4)))) |
            (src_value(mode, row, i) << (8 * (i % 4)));
    return tile;
  }
  for (int row = 0; row < rows; ++row) {
    for (int bit = 0; bit < 16 * elem_bits(mode); ++bit) {
      const uint32_t value =
          (src_value(mode, row, bit / elem_bits(mode)) >>
           (bit % elem_bits(mode))) &
          1u;
      uint32_t &word = tile[row * kWordsPerRow + bit / 32];
      if (value)
        word |= 1u << (bit % 32);
      else
        word &= ~(1u << (bit % 32));
    }
  }
  return tile;
}

// Host reference: 128 TMEM lanes x 4 words after the copy.
std::vector<uint32_t> expected_tmem(CpMode mode) {
  // Decompressed (or plain) source rows as bytes.
  const int rows = src_rows(mode);
  std::vector<std::vector<uint32_t>> src_bytes(rows, std::vector<uint32_t>(16));
  for (int row = 0; row < rows; ++row)
    for (int i = 0; i < 16; ++i) src_bytes[row][i] = src_value(mode, row, i);

  // Multicast expansion to 128 lanes.
  std::vector<int> lane_src_row(128, -1);
  switch (mode) {
    case kWarpx4B4:
      for (int lane = 0; lane < 128; ++lane) lane_src_row[lane] = lane % 32;
      break;
    case kWarpx2_02_13B6:
      // Pairs (0,2),(1,3): warps 0,1 <- rows 0..31; warps 2,3 <- 32..63.
      for (int lane = 0; lane < 128; ++lane)
        lane_src_row[lane] = (lane >= 64 ? 32 : 0) + (lane % 32);
      break;
    case kWarpx2_01_23:
      // Pairs (0,1),(2,3): warps 0,2 <- rows 0..31; warps 1,3 <- 32..63.
      for (int lane = 0; lane < 128; ++lane)
        lane_src_row[lane] = ((lane / 32) % 2 ? 32 : 0) + (lane % 32);
      break;
    case kPlain128B6:
      for (int lane = 0; lane < 128; ++lane) lane_src_row[lane] = lane;
      break;
  }

  std::vector<uint32_t> expected(128 * kWordsPerRow, 0);
  for (int lane = 0; lane < 128; ++lane)
    for (int i = 0; i < 16; ++i)
      expected[lane * kWordsPerRow + i / 4] |=
          src_bytes[lane_src_row[lane]][i] << (8 * (i % 4));
  return expected;
}

__device__ uint32_t shared_u32_addr(const void *ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__global__ void tcgen05_cp_kernel(const uint32_t *src, int src_words,
                                  int mode, uint32_t *out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  __shared__ __align__(1024) uint32_t smem[kMaxSrcRows * kWordsPerRow];
  __shared__ __align__(8) uint64_t mbar;
  __shared__ uint32_t tmem_base;

  for (int i = threadIdx.x; i < src_words; i += kThreads) smem[i] = src[i];
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                 ::"r"(shared_u32_addr(&mbar)));
  }
  __syncthreads();
  asm volatile("fence.mbarrier_init.release.cluster;\n");

  if (threadIdx.x == 0) {
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 32;\n"
        ::"r"(shared_u32_addr(&tmem_base)));
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    // Matrix descriptor: start address in 16-byte units, fixed bits 001,
    // no swizzle (linearized gather, as in the rest of the simulator).
    const uint64_t desc =
        ((static_cast<uint64_t>(shared_u32_addr(smem)) >> 4) & 0x3fff) |
        (1ull << 46);
    const uint32_t taddr = tmem_base;
    switch (mode) {
      case 0:
        asm volatile(
            "tcgen05.cp.cta_group::1.32x128b.warpx4.b8x16.b4x16_p64 "
            "[%0], %1;\n" ::"r"(taddr),
            "l"(desc));
        break;
      case 1:
        asm volatile(
            "tcgen05.cp.cta_group::1.64x128b.warpx2::02_13.b8x16.b6x16_p32 "
            "[%0], %1;\n" ::"r"(taddr),
            "l"(desc));
        break;
      case 2:
        asm volatile(
            "tcgen05.cp.cta_group::1.64x128b.warpx2::01_23 [%0], %1;\n"
            ::"r"(taddr),
            "l"(desc));
        break;
      default:
        asm volatile(
            "tcgen05.cp.cta_group::1.128x128b.b8x16.b6x16_p32 [%0], %1;\n"
            ::"r"(taddr),
            "l"(desc));
        break;
    }
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 "
        "[%0];\n" ::"r"(shared_u32_addr(&mbar)));
  }

  // Wait for the commit to arrive on the mbarrier (phase 0).
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT: mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], 0;\n"
      "@!P1 bra LAB_WAIT;\n"
      "}\n" ::"r"(shared_u32_addr(&mbar)));
  asm volatile("tcgen05.fence::after_thread_sync;\n");

  // Drain this thread's TMEM lane: warp block in the lane field, the
  // simulator (like the hardware addressing) adds the thread lane.
  const uint32_t lane_addr =
      tmem_base | (static_cast<uint32_t>(threadIdx.x / 32) * 32u << 16);
  uint32_t r0, r1, r2, r3;
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(lane_addr));
  asm volatile("tcgen05.wait::ld.sync.aligned;\n");
  out[threadIdx.x * kWordsPerRow + 0] = r0;
  out[threadIdx.x * kWordsPerRow + 1] = r1;
  out[threadIdx.x * kWordsPerRow + 2] = r2;
  out[threadIdx.x * kWordsPerRow + 3] = r3;

  __syncthreads();
  if (threadIdx.x == 0) {
    asm volatile(
        "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n");
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 32;\n"
        ::"r"(tmem_base));
  }
#endif
}

void run_case(CpMode mode) {
  const std::vector<uint32_t> src = build_src_tile(mode);
  const std::vector<uint32_t> expected = expected_tmem(mode);

  uint32_t *d_src = nullptr;
  uint32_t *d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_src, src.size() * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, expected.size() * sizeof(uint32_t)),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_src, src.data(), src.size() * sizeof(uint32_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemset(d_out, 0xa5, expected.size() * sizeof(uint32_t)),
            cudaSuccess);

  tcgen05_cp_kernel<<<1, kThreads>>>(d_src, static_cast<int>(src.size()),
                                     static_cast<int>(mode), d_out);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess)
      << cudaGetErrorString(cudaGetLastError());

  std::vector<uint32_t> out(expected.size(), 0);
  ASSERT_EQ(cudaMemcpy(out.data(), d_out, out.size() * sizeof(uint32_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_src);
  cudaFree(d_out);

  for (int lane = 0; lane < 128; ++lane) {
    for (int i = 0; i < kWordsPerRow; ++i) {
      EXPECT_EQ(out[lane * kWordsPerRow + i],
                expected[lane * kWordsPerRow + i])
          << "mode=" << static_cast<int>(mode) << " lane=" << lane
          << " word=" << i;
    }
  }
}

}  // namespace

bool is_sm100() {
  int major = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) !=
      cudaSuccess)
    return false;
  return major == 10;
}

#define RUN_CASE_OR_SKIP(mode)                                     \
  do {                                                             \
    if (!is_sm100())                                               \
      GTEST_SKIP() << "tcgen05.cp requires SM100 (TMEM).";          \
    run_case(mode);                                                \
  } while (0)

TEST(Tcgen05CpDecompressMulticastTest, Warpx4B4x16P64) {
  RUN_CASE_OR_SKIP(kWarpx4B4);
}

TEST(Tcgen05CpDecompressMulticastTest, Warpx2_02_13B6x16P32) {
  RUN_CASE_OR_SKIP(kWarpx2_02_13B6);
}

TEST(Tcgen05CpDecompressMulticastTest, Warpx2_01_23Plain) {
  RUN_CASE_OR_SKIP(kWarpx2_01_23);
}

TEST(Tcgen05CpDecompressMulticastTest, Plain128B6x16P32) {
  RUN_CASE_OR_SKIP(kPlain128B6);
}
