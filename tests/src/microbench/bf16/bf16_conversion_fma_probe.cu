// Bit-level native/simulator regression, including fused-rounding ties.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct Input { uint16_t a, b, c; uint32_t f; };
struct Output {
  uint16_t scalar, rn, rz, rm, rp, reserved;
  uint32_t packed, converted_pair, widened;
};
#define CHECK(call) do { \
  cudaError_t error = (call); \
  if (error != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(error)); \
    std::exit(2); \
  } \
} while (0)
__global__ void check_bf16(const Input* input, Output* output, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  Input x = input[i], y = input[(i + 1) % n];
  uint16_t scalar, rn, rz, rm, rp;
  uint32_t packed, converted_pair;
  float widened;
  uint32_t a = (uint32_t(y.a) << 16) | x.a;
  uint32_t b = (uint32_t(y.b) << 16) | x.b;
  uint32_t c = (uint32_t(y.c) << 16) | x.c;
  float value = __uint_as_float(x.f);
  asm volatile("fma.rn.bf16 %0, %1, %2, %3;" : "=h"(scalar) : "h"(x.a), "h"(x.b), "h"(x.c));
  asm volatile("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(packed) : "r"(a), "r"(b), "r"(c));
  asm volatile("cvt.rn.bf16.f32 %0, %1;" : "=h"(rn) : "f"(value));
  asm volatile("cvt.rz.bf16.f32 %0, %1;" : "=h"(rz) : "f"(value));
  asm volatile("cvt.rm.bf16.f32 %0, %1;" : "=h"(rm) : "f"(value));
  asm volatile("cvt.rp.bf16.f32 %0, %1;" : "=h"(rp) : "f"(value));
  asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(converted_pair)
               : "f"(value), "f"(__uint_as_float(y.f)));
  asm volatile("cvt.f32.bf16 %0, %1;" : "=f"(widened) : "h"(x.a));
  output[i] = {scalar, rn, rz, rm, rp, 0, packed, converted_pair,
               __float_as_uint(widened)};
}
int main(int argc, char** argv) {
  if (argc != 2) return 1;
  constexpr int n = 4096;
  std::vector<Input> inputs(n);
  uint32_t state = 42;
  auto next = [&]() { state = state * 1664525U + 1013904223U; return state; };
  for (auto& x : inputs) x = {uint16_t(next() >> 16), uint16_t(next() >> 16), uint16_t(next() >> 16), next()};
  // Exactly halfway BF16 product plus a tiny positive/negative normal addend.
  inputs[0] = {0x3f81, 0x3fc0, 0x0d80, 0x3f808000};
  inputs[1] = {0x3f81, 0x3fc0, 0x8d80, 0x3f818000};
  inputs[2] = {0x7f80, 0, 0x3f80, 0x7fc00001};
  inputs[3] = {0x8000, 0x3f80, 0x8000, 0x80000000};
  Input* gpu_input; Output* gpu_output;
  CHECK(cudaMalloc(&gpu_input, n * sizeof(Input)));
  CHECK(cudaMalloc(&gpu_output, n * sizeof(Output)));
  CHECK(cudaMemcpy(gpu_input, inputs.data(), n * sizeof(Input), cudaMemcpyHostToDevice));
  check_bf16<<<(n + 255) / 256, 256>>>(gpu_input, gpu_output, n);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  std::vector<Output> actual(n);
  CHECK(cudaMemcpy(actual.data(), gpu_output, n * sizeof(Output), cudaMemcpyDeviceToHost));
  FILE* file = std::fopen(argv[1], "wb");
  if (!file) return 3;
  if (std::fwrite(actual.data(), sizeof(Output), n, file) != n) return 4;
  if (std::fclose(file)) return 5;
  std::printf("BF16_CASES %d OUTPUT_WRITTEN\n", n);
  CHECK(cudaFree(gpu_input));
  CHECK(cudaFree(gpu_output));
  return 0;
}
