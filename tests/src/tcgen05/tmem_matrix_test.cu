#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

#include "raw_dump.h"
#include "tmem_vectors.h"

namespace {
// The oracle below follows the PTX fragment diagrams, independently of the
// simulator. Load and store are checked separately, including untouched rows.
enum Shape { Rows32, Bits64, Bits128, Bits256, Split };

__host__ __device__ unsigned initial(unsigned row, unsigned col) {
  return (1 + row * 512 + col) | ((65000 - row * 257 - col) << 16);
}
__host__ __device__ unsigned seed(unsigned thread) {
  return (500 + thread * 128) | ((50000 - thread * 128) << 16);
}

template <Shape S, unsigned R, bool Pack>
__device__ void transfer(unsigned base, unsigned *out, unsigned value) {
  constexpr unsigned half_split = R * (Pack ? 2 : 1);
#define TRANSFER(SHAPE, REPEAT, WORDS, LD_EXTRA, ST_EXTRA, PACK, UNPACK)    \
  asm volatile(                                                             \
      "{ .reg .b32 v<128>; .reg .b64 ptr;\n"                                \
      "tcgen05.ld.sync.aligned." SHAPE ".x" #REPEAT PACK                    \
      ".b32 {" TMEM_REGS_##WORDS                                            \
      "},[%0]" LD_EXTRA                                                     \
      ";\n"                                                                 \
      "tcgen05.wait::ld.sync.aligned;\nmov.u64 ptr,%1;\n" TMEM_SAVE_##WORDS \
          TMEM_FILL_##WORDS "tcgen05.st.sync.aligned." SHAPE                \
                            ".x" #REPEAT UNPACK ".b32 [%0]," ST_EXTRA       \
                            "{" TMEM_REGS_##WORDS                           \
      "};\n"                                                                \
      "tcgen05.wait::st.sync.aligned; }" ::"r"(base),                       \
      "l"(out), "r"(value), "n"(half_split)                                 \
      : "memory")
#define FORM(ID, SHAPE, REPEAT, WORDS, LD_EXTRA, ST_EXTRA)             \
  if constexpr (S == ID && R == REPEAT) {                              \
    if constexpr (Pack) {                                              \
      TRANSFER(SHAPE, REPEAT, WORDS, LD_EXTRA, ST_EXTRA, ".pack::16b", \
               ".unpack::16b");                                        \
    } else {                                                           \
      TRANSFER(SHAPE, REPEAT, WORDS, LD_EXTRA, ST_EXTRA, "", "");      \
    }                                                                  \
  }
#define FORMS(R, TWICE, FOUR)                 \
  FORM(Rows32, "32x32b", R, R, "", "")        \
  FORM(Bits64, "16x64b", R, R, "", "")        \
  FORM(Split, "16x32bx2", R, R, ",%3", "%3,") \
  FORM(Bits128, "16x128b", R, TWICE, "", "")  \
  FORM(Bits256, "16x256b", R, FOUR, "", "")
  FORMS(1, 2, 4)
  FORMS(2, 4, 8)
  FORMS(4, 8, 16)
  FORMS(8, 16, 32)
  FORMS(16, 32, 64)
  FORMS(32, 64, 128)
  FORM(Rows32, "32x32b", 64, 64, "", "")
  FORM(Bits64, "16x64b", 64, 64, "", "")
  FORM(Split, "16x32bx2", 64, 64, ",%3", "%3,")
  FORM(Bits128, "16x128b", 64, 128, "", "")
  FORM(Rows32, "32x32b", 128, 128, "", "")
  FORM(Bits64, "16x64b", 128, 128, "", "")
  FORM(Split, "16x32bx2", 128, 128, ",%3", "%3,")
#undef FORMS
#undef FORM
#undef TRANSFER
}

template <Shape S, unsigned R, bool Pack>
struct Dimensions {
  static constexpr unsigned words = R * (S == Bits128   ? 2
                                         : S == Bits256 ? 4
                                                        : 1);
  static constexpr unsigned columns = R *
                                      (S == Rows32    ? 1
                                       : S == Bits128 ? 4
                                       : S == Bits256 ? 8
                                                      : 2) *
                                      (Pack ? 2 : 1);
  static constexpr unsigned dump_columns = (columns + 3) / 4 * 4;
};

template <Shape S, unsigned R, bool Pack>
__global__ void matrix(unsigned *loaded, unsigned *stored) {
  using D = Dimensions<S, R, Pack>;
  __shared__ unsigned base;
  const unsigned tid = threadIdx.x;
  if (tid < 32)
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],512;" ::
            "r"((unsigned)__cvta_generic_to_shared(&base))
        : "memory");
  __syncthreads();
  for (unsigned col = 0; col < D::dump_columns; col += 4) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x4.b32 [%0],{%1,%2,%3,%4};" ::"r"(base +
                                                                          col),
        "r"(initial(tid, col)), "r"(initial(tid, col + 1)),
        "r"(initial(tid, col + 2)), "r"(initial(tid, col + 3))
        : "memory");
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  transfer<S, R, Pack>(base, loaded + tid * D::words, seed(tid));
  for (unsigned col = 0; col < D::dump_columns; col += 4) {
    unsigned a, b, c, d;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3},[%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "r"(base + col));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    const unsigned offset = tid * D::dump_columns + col;
    stored[offset] = a;
    stored[offset + 1] = b;
    stored[offset + 2] = c;
    stored[offset + 3] = d;
  }
  __syncthreads();
  if (tid < 32) {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::
                     : "memory");
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,512;" ::"r"(base)
        : "memory");
  }
}

template <Shape S, unsigned R, bool Pack>
void check() {
  using D = Dimensions<S, R, Pack>;
  SCOPED_TRACE(::testing::Message()
               << "shape=" << S << " repeat=" << R << " pack=" << Pack);
  std::vector<unsigned> loaded(128 * D::words), stored(128 * D::dump_columns);
  std::vector<unsigned> expected(stored.size());
  for (unsigned row = 0; row < 128; ++row)
    for (unsigned col = 0; col < D::dump_columns; ++col)
      expected[row * D::dump_columns + col] = initial(row, col);
  unsigned *a = nullptr, *b = nullptr;
  ASSERT_EQ(cudaMalloc(&a, loaded.size() * 4), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&b, stored.size() * 4), cudaSuccess);
  matrix<S, R, Pack><<<1, 128>>>(a, b);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(loaded.data(), a, loaded.size() * 4, cudaMemcpyDeviceToHost),
      cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(stored.data(), b, stored.size() * 4, cudaMemcpyDeviceToHost),
      cudaSuccess);
  EXPECT_EQ(cudaFree(a), cudaSuccess);
  EXPECT_EQ(cudaFree(b), cudaSuccess);
  const std::string name = "transfer-shape" + std::to_string(S) + "-repeat" +
                           std::to_string(R) + "-pack" + std::to_string(Pack);
  ASSERT_TRUE(tcgen05_dump_raw(name + "-load", loaded));
  ASSERT_TRUE(tcgen05_dump_raw(name + "-store", stored));
  for (unsigned tid = 0; tid < 128; ++tid) {
    const unsigned lane = tid % 32;
    for (unsigned reg = 0; reg < D::words; ++reg) {
      unsigned row = lane, col = reg;
      if constexpr (S == Bits64) {
        row = lane / 4 + (lane % 2) * 8;
        col = (lane % 4) / 2 + reg * 2;
      }
      if constexpr (S == Bits128) {
        row = lane / 4 + (reg % 2) * 8;
        col = lane % 4 + (reg / 2) * 4;
      }
      if constexpr (S == Bits256) {
        row = lane / 4 + ((reg % 4) / 2) * 8;
        col = (lane % 4) * 2 + reg % 2 + (reg / 4) * 8;
      }
      if constexpr (S == Split) row = lane % 16;
      col *= Pack ? 2 : 1;
      if constexpr (S == Split) col += lane >= 16 ? R * (Pack ? 2 : 1) : 0;
      row += tid / 32 * 32;
      const unsigned value =
          Pack ? (initial(row, col) & 0xffff) | (initial(row, col + 1) << 16)
               : initial(row, col);
      ASSERT_EQ(loaded[tid * D::words + reg], value)
          << "load tid=" << tid << " reg=" << reg;
      const unsigned write = seed(tid) + reg;
      expected[row * D::dump_columns + col] = Pack ? write & 0xffff : write;
      if constexpr (Pack)
        expected[row * D::dump_columns + col + 1] = write >> 16;
    }
  }
  for (unsigned i = 0; i < stored.size(); ++i)
    ASSERT_EQ(stored[i], expected[i]) << "store row=" << i / D::dump_columns
                                      << " col=" << i % D::dump_columns;
}

template <Shape S, unsigned R = 1>
void repetitions() {
  check<S, R, false>();
  check<S, R, true>();
  constexpr unsigned maximum = S == Bits256 ? 32 : S == Bits128 ? 64 : 128;
  if constexpr (R < maximum) repetitions<S, R * 2>();
}

TEST(Tcgen05TransferMatrix, Rows32) { repetitions<Rows32>(); }
TEST(Tcgen05TransferMatrix, Bits64) { repetitions<Bits64>(); }
TEST(Tcgen05TransferMatrix, Bits128) { repetitions<Bits128>(); }
TEST(Tcgen05TransferMatrix, Bits256) { repetitions<Bits256>(); }
TEST(Tcgen05TransferMatrix, HalfSplit) { repetitions<Split>(); }
}  // namespace
