#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <vector>

namespace {
__global__ void mad_modifiers(const unsigned *input, unsigned *output) {
  // Runtime operands prevent ptxas from folding the arithmetic under test.
  const float a = __uint_as_float(input[0]);
  const float b = __uint_as_float(input[1]);
  const float one = __uint_as_float(input[2]);
  const float halfway = __uint_as_float(input[3]);
  const float subnormal = __uint_as_float(input[4]);
  const float minimum = __uint_as_float(input[5]);
  const float half = __uint_as_float(input[6]);
  const float negative_zero = __uint_as_float(input[7]);
  const float nan = __uint_as_float(input[8]);
  float d;
#define CHECK_MAD(index, modifiers, lhs, rhs, addend)                              \
  asm volatile("mad." modifiers ".f32 %0,%1,%2,%3;"                     \
               : "=f"(d) : "f"(lhs), "f"(rhs), "f"(addend));                    \
  output[threadIdx.x * 9 + index] = __float_as_uint(d)
  CHECK_MAD(0, "rn", a, b, -one);
  CHECK_MAD(1, "rn", one, one, halfway);
  CHECK_MAD(2, "rz", one, one, halfway);
  CHECK_MAD(3, "rp", one, one, halfway);
  CHECK_MAD(4, "rm", -one, one, -halfway);
  CHECK_MAD(5, "rn.ftz", subnormal, one, negative_zero);
  CHECK_MAD(6, "rn.ftz", minimum, half, negative_zero);
  CHECK_MAD(7, "rn", minimum, half, negative_zero);
  CHECK_MAD(8, "rn.sat", nan, one, negative_zero);
#undef CHECK_MAD
}
}  // namespace

TEST(PtxMad, FusedRoundingAndModifiers) {
  const unsigned inputs[] = {0x3f800001u, 0x3f7ffffeu, 0x3f800000u,
                             0x33800000u, 0x80000001u, 0x80800000u,
                             0x3f000000u, 0x80000000u, 0x7fc00001u};
  const unsigned expected[] = {0xa8800000u, 0x3f800000u, 0x3f800000u,
                               0x3f800001u, 0xbf800001u, 0x80000000u,
                               0x80000000u, 0x80400000u, 0u};
  unsigned *source = nullptr, *destination = nullptr;
  std::vector<unsigned> values(32 * 9);
  ASSERT_EQ(cudaMalloc(&source, sizeof(inputs)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&destination, values.size() * sizeof(unsigned)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(source, inputs, sizeof(inputs), cudaMemcpyHostToDevice),
            cudaSuccess);
  mad_modifiers<<<1, 32>>>(source, destination);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(values.data(), destination, values.size() * sizeof(unsigned),
                       cudaMemcpyDeviceToHost), cudaSuccess);
  for (unsigned i = 0; i < values.size(); ++i)
    EXPECT_EQ(values[i], expected[i % 9]) << "lane " << i / 9
                                        << ", case " << i % 9;
  EXPECT_EQ(cudaFree(source), cudaSuccess);
  EXPECT_EQ(cudaFree(destination), cudaSuccess);
}
