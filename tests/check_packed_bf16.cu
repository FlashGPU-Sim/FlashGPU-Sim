#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

struct PackedBf16Case {
  uint32_t high_input;
  uint32_t low_input;
  uint32_t other;
  uint32_t expected_packed;
  uint32_t expected_maximum;
};

__global__ void packed_bf16_convert_and_max(const PackedBf16Case *cases,
                                            uint32_t *output) {
  const unsigned i = threadIdx.x;
  const auto &test = cases[i];
  uint32_t packed;
  uint32_t maximum;
  asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed)
               : "f"(__uint_as_float(test.high_input)),
                 "f"(__uint_as_float(test.low_input)));
  asm volatile("max.bf16x2 %0, %1, %2;" : "=r"(maximum)
               : "r"(packed), "r"(test.other));
  output[2 * i] = packed;
  output[2 * i + 1] = maximum;
}

int main() {
  // Check ties-to-even, signed zero, NaNs, infinities, negatives and subnormals.
  constexpr PackedBf16Case cases[] = {
      {0x3f808000, 0x3f818000, 0x40003f80, 0x3f803f82, 0x40003f82},
      {0x80000000, 0x00000000, 0x00008000, 0x80000000, 0x00000000},
      {0x7f800001, 0xff800000, 0x3f80bf80, 0x7fffff80, 0x3f80bf80},
      {0xbf800000, 0xc0000000, 0xc000bf80, 0xbf80c000, 0xbf80bf80},
      {0x00010000, 0x7f800000, 0x00000000, 0x00017f80, 0x00017f80},
      {0xffc00000, 0x3f800000, 0x7fff7fff, 0x7fff3f80, 0x7fff3f80},
  };
  constexpr unsigned count = sizeof(cases) / sizeof(cases[0]);
  uint32_t actual[2 * count] = {};
  PackedBf16Case *device_cases = nullptr;
  uint32_t *device_output = nullptr;
  if (cudaMalloc(&device_cases, sizeof(cases)) != cudaSuccess ||
      cudaMalloc(&device_output, sizeof(actual)) != cudaSuccess ||
      cudaMemcpy(device_cases, cases, sizeof(cases), cudaMemcpyHostToDevice) !=
          cudaSuccess) {
    std::fputs("Packed BF16 test setup failed\n", stderr);
    return 1;
  }

  packed_bf16_convert_and_max<<<1, count>>>(device_cases, device_output);
  if (cudaDeviceSynchronize() != cudaSuccess ||
      cudaMemcpy(actual, device_output, sizeof(actual),
                 cudaMemcpyDeviceToHost) != cudaSuccess) {
    std::fputs("Packed BF16 test execution failed\n", stderr);
    return 1;
  }
  cudaFree(device_output);
  cudaFree(device_cases);

  for (unsigned i = 0; i < count; ++i) {
    if (actual[2 * i] != cases[i].expected_packed ||
        actual[2 * i + 1] != cases[i].expected_maximum) {
      std::fprintf(stderr,
                   "Case %u: convert %08x (expected %08x), "
                   "max %08x (expected %08x)\n",
                   i, actual[2 * i], cases[i].expected_packed, actual[2 * i + 1],
                   cases[i].expected_maximum);
      return 1;
    }
  }
  std::puts("PACKED_BF16_PASS");
  return 0;
}
