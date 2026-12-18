#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>

// prmt.b32 and prmt.b32.mode (PTX ISA, Data Movement and Conversion
// Instructions: prmt). The eight source bytes are numbered 0-3 in the
// first operand and 4-7 in the second, byte 0 least significant.
//
// The source operands below use eight distinct byte values. The
// first operand is negative as a signed 32-bit value and its byte
// sign bits alternate (clear, set, clear, set); the second operand's
// sign bits are the opposite pattern (set, clear, set, clear), so
// sign replication of bytes 4-7 cannot pass by reading bytes 0-3.
// A sign-extended first operand (which would force the second
// operand's byte lanes to 0xff) or a mode table that returns byte
// indices instead of byte values likewise cannot pass by accident.

namespace {

// Byte lanes: a = {0x11, 0x82, 0x33, 0xc4}, b = {0xd5, 0x16, 0xf7, 0x78}.
constexpr uint32_t kA = 0xc4338211u;
constexpr uint32_t kB = 0x78f716d5u;

struct PrmtCase {
  uint32_t a;
  uint32_t b;
  uint32_t selector;
  uint32_t expected;
};

__global__ void prmt_default_kernel(const PrmtCase *cases, uint32_t *output,
                                    unsigned count) {
  const unsigned index = threadIdx.x;
  if (index >= count) return;
  uint32_t result = 0;
  asm volatile("prmt.b32 %0, %1, %2, %3;"
               : "=r"(result)
               : "r"(cases[index].a), "r"(cases[index].b),
                 "r"(cases[index].selector));
  output[index] = result;
}

void run_cases(const PrmtCase *cases, unsigned count,
               void (*kernel)(const PrmtCase *, uint32_t *, unsigned)) {
  PrmtCase *device_cases = nullptr;
  uint32_t *device_output = nullptr;
  uint32_t output[64] = {};
  ASSERT_LE(count, 64u);
  ASSERT_EQ(cudaSuccess, cudaMalloc(&device_cases, count * sizeof(PrmtCase)));
  ASSERT_EQ(cudaSuccess, cudaMalloc(&device_output, count * sizeof(uint32_t)));
  ASSERT_EQ(cudaSuccess,
            cudaMemcpy(device_cases, cases, count * sizeof(PrmtCase),
                       cudaMemcpyHostToDevice));
  kernel<<<1, count>>>(device_cases, device_output, count);
  ASSERT_EQ(cudaSuccess, cudaGetLastError());
  ASSERT_EQ(cudaSuccess,
            cudaMemcpy(output, device_output, count * sizeof(uint32_t),
                       cudaMemcpyDeviceToHost));
  ASSERT_EQ(cudaSuccess, cudaFree(device_output));
  ASSERT_EQ(cudaSuccess, cudaFree(device_cases));
  for (unsigned i = 0; i < count; ++i)
    EXPECT_EQ(cases[i].expected, output[i]) << "case " << i;
}

}  // namespace

TEST(PtxPrmt, DefaultAllSelectorLanes) {
  // Each destination byte takes a 4-bit selection value from the low
  // 16 bits of the selector, least significant nibble first. The low
  // three bits pick a source byte; the high bit replicates that
  // byte's sign bit instead of copying the byte. Together these cases
  // cover all sixteen selection values.
  const PrmtCase cases[] = {
      // Selections 0,1,2,3: the first operand unchanged.
      {kA, kB, 0x3210u, 0xc4338211u},
      // Selections 4,5,6,7: the second operand unchanged. This is the
      // regression case for sign-extending the (negative) first
      // operand into the second operand's lanes.
      {kA, kB, 0x7654u, 0x78f716d5u},
      // Selections 8,9,10,11: sign replication of bytes 0-3
      // (0x11 -> 0x00, 0x82 -> 0xff, 0x33 -> 0x00, 0xc4 -> 0xff).
      {kA, kB, 0xba98u, 0xff00ff00u},
      // Selections 12,13,14,15: sign replication of bytes 4-7
      // (0xd5 -> 0xff, 0x16 -> 0x00, 0xf7 -> 0xff, 0x78 -> 0x00).
      // The opposite sign pattern from bytes 0-3 makes this result
      // differ from the 0xba98 case above.
      {kA, kB, 0xfedcu, 0x00ff00ffu},
      // Selector bits above the low 16 are ignored.
      {kA, kB, 0xffff3210u, 0xc4338211u},
      // Mixed copy and sign-replicate lanes with a second operand
      // pair: a = {0x80, 0x7f, 0xff, 0x01}, b = {0xfe, 0x02, 0x9a,
      // 0x40}; selections 9,6,15,2 give {0x00, 0x9a, 0x00, 0xff}.
      {0x01ff7f80u, 0x409a02feu, 0x2f69u, 0xff009a00u},
      // Reversed byte order across both operands:
      // selections 7,6,5,4.
      {kA, kB, 0x4567u, 0xd516f778u},
      // Interleaved lanes from both operands: selections 0,4,3,7.
      {kA, kB, 0x7340u, 0x78c4d511u},
  };
  run_cases(cases, sizeof(cases) / sizeof(cases[0]), prmt_default_kernel);
}

namespace {

// One case per (mode, control) pair, in the order f4e, b4e, rc8, ecl,
// ecr, rc16 with control 0-3 within each mode. The kernel picks the
// mode by case index; the selector operand carries the control value
// in its low two bits.
__global__ void prmt_mode_kernel(const PrmtCase *cases, uint32_t *output,
                                 unsigned count) {
  const unsigned index = threadIdx.x;
  if (index >= count) return;
  const uint32_t a = cases[index].a;
  const uint32_t b = cases[index].b;
  const uint32_t selector = cases[index].selector;
  uint32_t result = 0;
  switch (index / 4) {
    case 0:
      asm volatile("prmt.b32.f4e %0, %1, %2, %3;"
                   : "=r"(result)
                   : "r"(a), "r"(b), "r"(selector));
      break;
    case 1:
      asm volatile("prmt.b32.b4e %0, %1, %2, %3;"
                   : "=r"(result)
                   : "r"(a), "r"(b), "r"(selector));
      break;
    case 2:
      asm volatile("prmt.b32.rc8 %0, %1, %2, %3;"
                   : "=r"(result)
                   : "r"(a), "r"(b), "r"(selector));
      break;
    case 3:
      asm volatile("prmt.b32.ecl %0, %1, %2, %3;"
                   : "=r"(result)
                   : "r"(a), "r"(b), "r"(selector));
      break;
    case 4:
      asm volatile("prmt.b32.ecr %0, %1, %2, %3;"
                   : "=r"(result)
                   : "r"(a), "r"(b), "r"(selector));
      break;
    default:
      asm volatile("prmt.b32.rc16 %0, %1, %2, %3;"
                   : "=r"(result)
                   : "r"(a), "r"(b), "r"(selector));
      break;
  }
  output[index] = result;
}

}  // namespace

TEST(PtxPrmt, ModesAllControls) {
  // Expected destination byte lanes (least significant first) follow
  // the PTX ISA mode table applied to the byte pool
  // {0x11, 0x82, 0x33, 0xc4, 0xd5, 0x16, 0xf7, 0x78}. Modes rc8, ecl,
  // ecr, and rc16 only reference the first operand's bytes, so the
  // distinct second-operand bytes must not appear in their results.
  const PrmtCase cases[] = {
      // f4e: {0,1,2,3} {1,2,3,4} {2,3,4,5} {3,4,5,6}
      {kA, kB, 0u, 0xc4338211u},
      {kA, kB, 1u, 0xd5c43382u},
      {kA, kB, 2u, 0x16d5c433u},
      {kA, kB, 3u, 0xf716d5c4u},
      // b4e: {0,7,6,5} {1,0,7,6} {2,1,0,7} {3,2,1,0}
      {kA, kB, 0u, 0x16f77811u},
      {kA, kB, 1u, 0xf7781182u},
      {kA, kB, 2u, 0x78118233u},
      {kA, kB, 3u, 0x118233c4u},
      // rc8: byte replicated across all four lanes.
      {kA, kB, 0u, 0x11111111u},
      {kA, kB, 1u, 0x82828282u},
      {kA, kB, 2u, 0x33333333u},
      {kA, kB, 3u, 0xc4c4c4c4u},
      // ecl: {0,1,2,3} {1,1,2,3} {2,2,2,3} {3,3,3,3}
      {kA, kB, 0u, 0xc4338211u},
      {kA, kB, 1u, 0xc4338282u},
      {kA, kB, 2u, 0xc4333333u},
      {kA, kB, 3u, 0xc4c4c4c4u},
      // ecr: {0,0,0,0} {0,1,1,1} {0,1,2,2} {0,1,2,3}
      {kA, kB, 0u, 0x11111111u},
      {kA, kB, 1u, 0x82828211u},
      {kA, kB, 2u, 0x33338211u},
      {kA, kB, 3u, 0xc4338211u},
      // rc16: {0,1,0,1} {2,3,2,3} {0,1,0,1} {2,3,2,3}
      {kA, kB, 0u, 0x82118211u},
      {kA, kB, 1u, 0xc433c433u},
      {kA, kB, 2u, 0x82118211u},
      {kA, kB, 3u, 0xc433c433u},
  };
  run_cases(cases, sizeof(cases) / sizeof(cases[0]), prmt_mode_kernel);
}

TEST(PtxPrmt, ModeSelectorUsesLowTwoBits) {
  // Only the low two bits of the selector operand select the mode
  // control; the remaining bits are ignored. The first case in each
  // group of four repeats f4e control 1, b4e control 2, and rc8
  // control 3 respectively with the upper selector bits set; the
  // remaining slots in each group repeat the same control with a
  // plain selector and are checked against the same result.
  const PrmtCase cases[] = {
      {kA, kB, 0xfffffffdu, 0xd5c43382u},  // f4e, control 1
      {kA, kB, 1u, 0xd5c43382u},
      {kA, kB, 1u, 0xd5c43382u},
      {kA, kB, 1u, 0xd5c43382u},
      {kA, kB, 0xaaaaaaaau, 0x78118233u},  // b4e, control 2
      {kA, kB, 2u, 0x78118233u},
      {kA, kB, 2u, 0x78118233u},
      {kA, kB, 2u, 0x78118233u},
      {kA, kB, 0xffffffffu, 0xc4c4c4c4u},  // rc8, control 3
      {kA, kB, 3u, 0xc4c4c4c4u},
      {kA, kB, 3u, 0xc4c4c4c4u},
      {kA, kB, 3u, 0xc4c4c4c4u},
  };
  run_cases(cases, sizeof(cases) / sizeof(cases[0]), prmt_mode_kernel);
}
