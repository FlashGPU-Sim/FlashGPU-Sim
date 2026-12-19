// Differential tests for warp-level sparse MMA
// (mma.sp / mma.sp::ordered_metadata).
//
// Each case builds a dense 16xK matrix A whose non-zero positions
// follow a known structured-sparsity pattern, packs the stored
// non-zero elements into the sparse A fragment, and compares the
// instruction result against a dense CPU reference D = A*B + C.
// Non-contributor lanes carry an invalid (zero) metadata word, so
// reading metadata from the wrong lanes aborts instead of passing.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "../sparse_test_common.cuh"

namespace {

enum class Form {
  kF16K16,
  kF16K32,
  kBf16K16,
  kBf16K32,
  kTf32K8,
  kTf32K16,
  kFp8K64E5E4,
  kF16K32F16Accum,
  kS8U8K32,
  kS8U8K32Sat,
  kU8S8K64,
};

struct FormInfo {
  int k;
  int chunk_elems;
  int a_regs;
  int b_regs;
  bool is_int;
  bool f16_accum;
};

FormInfo info_for(Form form) {
  switch (form) {
    case Form::kF16K16: return {16, 4, 2, 2, false, false};
    case Form::kF16K32: return {32, 4, 4, 4, false, false};
    case Form::kBf16K16: return {16, 4, 2, 2, false, false};
    case Form::kBf16K32: return {32, 4, 4, 4, false, false};
    case Form::kTf32K8: return {8, 2, 2, 2, false, false};
    case Form::kTf32K16: return {16, 2, 4, 4, false, false};
    case Form::kFp8K64E5E4: return {64, 4, 4, 4, false, false};
    case Form::kF16K32F16Accum: return {32, 4, 4, 4, false, true};
    case Form::kS8U8K32: return {32, 4, 2, 2, true, false};
    case Form::kS8U8K32Sat: return {32, 4, 2, 2, true, false};
    case Form::kU8S8K64: return {64, 4, 4, 4, true, false};
  }
  return {0, 0, 0, 0, false, false};
}

__device__ __forceinline__ uint16_t encode_half(Form form, bool is_b,
                                                float value) {
  if (form == Form::kBf16K16 || form == Form::kBf16K32) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);  // exact test values
  }
  (void)is_b;
  return __half_as_ushort(__float2half(value));
}

__device__ __forceinline__ uint8_t encode_byte(Form form, bool is_b,
                                               float value) {
  // Manual encode: test values are exact small numbers, and this
  // avoids cvt.e4m3x2/e5m2x2, which the simulator does not parse.
  const bool e4m3 = is_b;  // kFp8K64E5E4
  const int scaled = static_cast<int>(value * 2.0f);  // -4..4
  const uint8_t sign = scaled < 0 ? 0x80u : 0u;
  const int magnitude = scaled < 0 ? -scaled : scaled;
  uint8_t bits = 0;
  if (e4m3) {
    bits = magnitude == 1 ? 0x30 : magnitude == 2 ? 0x38 : 0x40;
  } else {
    bits = magnitude == 1 ? 0x38 : magnitude == 2 ? 0x3C : 0x40;
  }
  return sign | bits;
}

template <int Sel>
__device__ __forceinline__ void execute_f32(Form form, bool ordered,
                                              const uint32_t *a,
                                              const uint32_t *b,
                                              const float *c, float *d,
                                              uint32_t meta) {
  switch (form) {
    case Form::kF16K16:
      if (!ordered) {
        if (Sel == 0) asm volatile("mma.sp.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 0;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 1) asm volatile("mma.sp.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 1;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 2) asm volatile("mma.sp.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 2;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 3) asm volatile("mma.sp.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 3;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
      }
      if (ordered) {
        if (Sel == 0) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 0;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 1) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 1;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 2) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 2;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 3) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 3;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
      }
      break;
    case Form::kF16K32:
      if (!ordered) {
        if (Sel == 0) asm volatile("mma.sp.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 1) asm volatile("mma.sp.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
      }
      if (ordered) {
        if (Sel == 0) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 1) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
      }
      break;
    case Form::kBf16K16:
      if (!ordered) {
        if (Sel == 0) asm volatile("mma.sp.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 0;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 1) asm volatile("mma.sp.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 1;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 2) asm volatile("mma.sp.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 2;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 3) asm volatile("mma.sp.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 3;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
      }
      if (ordered) {
        if (Sel == 0) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 0;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 1) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 1;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 2) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 2;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 3) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 3;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
      }
      break;
    case Form::kBf16K32:
      if (!ordered) {
        if (Sel == 0) asm volatile("mma.sp.sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 1) asm volatile("mma.sp.sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
      }
      if (ordered) {
        if (Sel == 0) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 1) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
      }
      break;
    case Form::kTf32K8:
      if (!ordered) {
        if (Sel == 0) asm volatile("mma.sp.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 0;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 1) asm volatile("mma.sp.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 1;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 2) asm volatile("mma.sp.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 2;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 3) asm volatile("mma.sp.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 3;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
      }
      if (ordered) {
        if (Sel == 0) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 0;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 1) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 1;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 2) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 2;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 3) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 3;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
      }
      break;
    case Form::kTf32K16:
      if (!ordered) {
        if (Sel == 0) asm volatile("mma.sp.sync.aligned.m16n8k16.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 1) asm volatile("mma.sp.sync.aligned.m16n8k16.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
      }
      if (ordered) {
        if (Sel == 0) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k16.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
        else if (Sel == 1) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k16.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
      }
      break;
    case Form::kFp8K64E5E4:
      if (!ordered) {
        if (Sel == 0) asm volatile("mma.sp.sync.aligned.m16n8k64.row.col.f32.e5m2.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
      }
      if (ordered) {
        if (Sel == 0) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.f32.e5m2.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(meta));
      }
      break;
    default: break;
  }
}

template <int Sel>
__device__ __forceinline__ void execute_int(Form form, bool ordered,
                                              const uint32_t *a,
                                              const uint32_t *b,
                                              const int32_t *c,
                                              int32_t *d, uint32_t meta) {
  switch (form) {
    case Form::kS8U8K32:
      if (!ordered) {
        if (Sel == 0) asm volatile("mma.sp.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 0;\n" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]), "r"(meta));
        else if (Sel == 1) asm volatile("mma.sp.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 1;\n" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]), "r"(meta));
      }
      if (ordered) {
        if (Sel == 0) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 0;\n" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]), "r"(meta));
        else if (Sel == 1) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 1;\n" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]), "r"(meta));
      }
      break;
    case Form::kS8U8K32Sat:
      if (!ordered) {
        if (Sel == 0) asm volatile("mma.sp.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.u8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 0;\n" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]), "r"(meta));
        else if (Sel == 1) asm volatile("mma.sp.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.u8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 1;\n" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]), "r"(meta));
      }
      if (ordered) {
        if (Sel == 0) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.u8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 0;\n" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]), "r"(meta));
        else if (Sel == 1) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.u8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 1;\n" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]), "r"(meta));
      }
      break;
    case Form::kU8S8K64:
      if (!ordered) {
        if (Sel == 0) asm volatile("mma.sp.sync.aligned.m16n8k64.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0;\n" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]), "r"(meta));
      }
      if (ordered) {
        if (Sel == 0) asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0;\n" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]), "r"(meta));
      }
      break;
    default: break;
  }
}

template <int Sel>
__global__ void sparse_mma_f32_kernel(Form form, bool ordered,
                                      const float *A, const float *B,
                                      const float *C, const uint8_t *idx,
                                      float *out) {
  const int lane = threadIdx.x;
  const int group = lane >> 2;
  const int tid = lane % 4;
  int K, chunk_elems, a_regs, b_regs;
  switch (form) {
    case Form::kF16K16: case Form::kBf16K16:
      K = 16; chunk_elems = 4; a_regs = 2; b_regs = 2; break;
    case Form::kTf32K8:
      K = 8; chunk_elems = 2; a_regs = 2; b_regs = 2; break;
    case Form::kTf32K16:
      K = 16; chunk_elems = 2; a_regs = 4; b_regs = 4; break;
    case Form::kFp8K64E5E4:
      K = 64; chunk_elems = 4; a_regs = 4; b_regs = 4; break;
    default:
      K = 32; chunk_elems = 4; a_regs = 4; b_regs = 4; break;
  }
  const int chunks = K / chunk_elems;
  const bool is_tf32 = form == Form::kTf32K8 || form == Form::kTf32K16;
  const bool is_fp8 = form == Form::kFp8K64E5E4;

  uint32_t a[4] = {0, 0, 0, 0};
  uint32_t b[4] = {0, 0, 0, 0};
  for (int reg = 0; reg < a_regs; ++reg) {
    const int row = group + (reg % 2) * 8;
    if (is_tf32) {
      const int chunk = tid + (reg / 2) * 4;
      const int k = chunk * 2 + idx[(row * chunks + chunk) * 2];
      float value = A[row * K + k];
      uint32_t bits;
      memcpy(&bits, &value, sizeof(bits));
      a[reg] = bits;
    } else if (is_fp8) {
      const int chunk_base = tid * 2 + (reg / 2) * 8;
      uint32_t packed = 0;
      for (int byte = 0; byte < 4; ++byte) {
        const int chunk = chunk_base + byte / 2;
        const int slot = byte % 2;
        const int k = chunk * 4 + idx[(row * chunks + chunk) * 2 + slot];
        packed |= static_cast<uint32_t>(
                      encode_byte(form, false, A[row * K + k]))
                  << (byte * 8);
      }
      a[reg] = packed;
    } else {
      const int chunk = tid + (reg / 2) * 4;
      uint32_t packed = 0;
      for (int slot = 0; slot < 2; ++slot) {
        const int k = chunk * 4 + idx[(row * chunks + chunk) * 2 + slot];
        packed |= static_cast<uint32_t>(
                      encode_half(form, false, A[row * K + k]))
                  << (slot * 16);
      }
      a[reg] = packed;
    }
  }
  for (int reg = 0; reg < b_regs; ++reg) {
    const int col = group;
    if (is_tf32) {
      const int k = tid + reg * 4;
      float value = B[col * K + k];
      uint32_t bits;
      memcpy(&bits, &value, sizeof(bits));
      b[reg] = bits;
    } else if (is_fp8) {
      const int k_base = tid * 4 + reg * 16;
      uint32_t packed = 0;
      for (int byte = 0; byte < 4; ++byte)
        packed |= static_cast<uint32_t>(
                      encode_byte(form, true, B[col * K + k_base + byte]))
                  << (byte * 8);
      b[reg] = packed;
    } else {
      const int k_base = tid * 2 + reg * 8;
      uint32_t packed = 0;
      for (int slot = 0; slot < 2; ++slot)
        packed |= static_cast<uint32_t>(
                      encode_half(form, true, B[col * K + k_base + slot]))
                  << (slot * 16);
      b[reg] = packed;
    }
  }

  const int rows[4] = {group, group, group + 8, group + 8};
  const int cols[4] = {tid * 2, tid * 2 + 1, tid * 2, tid * 2 + 1};
  float c[4], d[4];
  for (int i = 0; i < 4; ++i) c[i] = d[i] = C[rows[i] * 8 + cols[i]];

  const uint32_t meta =
      sparse_test::pack_metadata(idx, 0, chunks, chunk_elems, lane, Sel);
  execute_f32<Sel>(form, ordered, a, b, c, d, meta);

  for (int i = 0; i < 4; ++i) out[rows[i] * 8 + cols[i]] = d[i];
}

template <int Sel>
__global__ void sparse_mma_f16_accum_kernel(const float *A, const float *B,
                                            const float *C,
                                            const uint8_t *idx, float *out) {
  // mma.sp::ordered_metadata m16n8k32 f16 accumulator.
  const int lane = threadIdx.x;
  const int group = lane >> 2;
  const int tid = lane % 4;
  const int K = 32;
  const int chunks = 8;
  uint32_t a[4], b[4];
  for (int reg = 0; reg < 4; ++reg) {
    const int row = group + (reg % 2) * 8;
    const int chunk = tid + (reg / 2) * 4;
    uint32_t packed = 0;
    for (int slot = 0; slot < 2; ++slot) {
      const int k = chunk * 4 + idx[(row * chunks + chunk) * 2 + slot];
      packed |= static_cast<uint32_t>(
                    __half_as_ushort(__float2half(A[row * K + k])))
                << (slot * 16);
    }
    a[reg] = packed;
  }
  for (int reg = 0; reg < 4; ++reg) {
    const int col = group;
    const int k_base = tid * 2 + reg * 8;
    uint32_t packed = 0;
    for (int slot = 0; slot < 2; ++slot)
      packed |= static_cast<uint32_t>(__half_as_ushort(
                    __float2half(B[col * K + k_base + slot])))
                << (slot * 16);
    b[reg] = packed;
  }
  const int rows[4] = {group, group, group + 8, group + 8};
  const int cols[4] = {tid * 2, tid * 2 + 1, tid * 2, tid * 2 + 1};
  uint32_t c[2], d[2];
  for (int reg = 0; reg < 2; ++reg) {
    uint32_t packed = 0;
    for (int slot = 0; slot < 2; ++slot) {
      const int i = reg * 2 + slot;
      packed |= static_cast<uint32_t>(
                    __half_as_ushort(__float2half(C[rows[i] * 8 + cols[i]])))
                << (slot * 16);
    }
    c[reg] = d[reg] = packed;
  }
  const uint32_t meta =
      sparse_test::pack_metadata(idx, 0, chunks, 4, lane, Sel);
  if (Sel == 0) {
    asm volatile(
        "mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7, %8, %9}, {%10, %11}, %12, 0;\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(b[2]), "r"(b[3]), "r"(c[0]), "r"(c[1]), "r"(meta));
  } else {
    asm volatile(
        "mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7, %8, %9}, {%10, %11}, %12, 1;\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(b[2]), "r"(b[3]), "r"(c[0]), "r"(c[1]), "r"(meta));
  }
  for (int reg = 0; reg < 2; ++reg)
    for (int slot = 0; slot < 2; ++slot) {
      const int i = reg * 2 + slot;
      const uint16_t bits =
          static_cast<uint16_t>((d[reg] >> (slot * 16)) & 0xFFFFu);
      out[rows[i] * 8 + cols[i]] = __half2float(__ushort_as_half(bits));
    }
}

template <int Sel>
__global__ void sparse_mma_int_kernel(Form form, bool ordered,
                                      const int32_t *A, const int32_t *B,
                                      const int32_t *C, const uint8_t *idx,
                                      int32_t *out) {
  const int lane = threadIdx.x;
  const int group = lane >> 2;
  const int tid = lane % 4;
  const int K = form == Form::kU8S8K64 ? 64 : 32;
  const int chunks = K / 4;
  const int regs = K / 16;
  uint32_t a[4] = {0, 0, 0, 0};
  uint32_t b[4] = {0, 0, 0, 0};
  for (int reg = 0; reg < regs; ++reg) {
    const int row = group + (reg % 2) * 8;
    const int chunk_base = tid * 2 + (reg / 2) * 8;
    uint32_t packed = 0;
    for (int byte = 0; byte < 4; ++byte) {
      const int chunk = chunk_base + byte / 2;
      const int slot = byte % 2;
      const int k = chunk * 4 + idx[(row * chunks + chunk) * 2 + slot];
      packed |= (static_cast<uint32_t>(A[row * K + k]) & 0xFFu)
                << (byte * 8);
    }
    a[reg] = packed;
  }
  for (int reg = 0; reg < regs; ++reg) {
    const int col = group;
    const int k_base = tid * 4 + reg * 16;
    uint32_t packed = 0;
    for (int byte = 0; byte < 4; ++byte)
      packed |= (static_cast<uint32_t>(B[col * K + k_base + byte]) & 0xFFu)
                << (byte * 8);
    b[reg] = packed;
  }
  const int rows[4] = {group, group, group + 8, group + 8};
  const int cols[4] = {tid * 2, tid * 2 + 1, tid * 2, tid * 2 + 1};
  int32_t c[4], d[4];
  for (int i = 0; i < 4; ++i) c[i] = d[i] = C[rows[i] * 8 + cols[i]];
  const uint32_t meta =
      sparse_test::pack_metadata(idx, 0, chunks, 4, lane, Sel);
  execute_int<Sel>(form, ordered, a, b, c, d, meta);
  for (int i = 0; i < 4; ++i) out[rows[i] * 8 + cols[i]] = d[i];
}

template <typename T>
T *copy_to_device(const std::vector<T> &host) {
  T *dev = nullptr;
  EXPECT_EQ(cudaMalloc(&dev, host.size() * sizeof(T)), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(dev, host.data(), host.size() * sizeof(T),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  return dev;
}

void run_f32_case(Form form, int selector, bool ordered, uint32_t seed) {
  const FormInfo info = info_for(form);
  const int K = info.k;
  const int chunks = K / info.chunk_elems;
  std::mt19937 rng(seed);
  auto idx = sparse_test::make_pattern(16, chunks, info.chunk_elems, seed,
                                       ordered);
  std::vector<float> A(16 * K, 0.0f), B(8 * K), C(16 * 8), expected(16 * 8);
  for (int row = 0; row < 16; ++row)
    for (int chunk = 0; chunk < chunks; ++chunk) {
      const int stored = info.chunk_elems / 2;
      for (int slot = 0; slot < stored; ++slot) {
        const int k = chunk * info.chunk_elems +
                      idx[(row * chunks + chunk) * 2 + slot];
        A[row * K + k] = sparse_test::pick_value(rng);
      }
    }
  for (auto &v : B) v = sparse_test::pick_value(rng);
  for (auto &v : C) v = static_cast<float>(static_cast<int>(rng() % 5) - 2);
  for (int row = 0; row < 16; ++row)
    for (int col = 0; col < 8; ++col) {
      float sum = C[row * 8 + col];
      for (int k = 0; k < K; ++k) sum += A[row * K + k] * B[col * K + k];
      expected[row * 8 + col] = sum;
    }

  float *dA = copy_to_device(A);
  float *dB = copy_to_device(B);
  float *dC = copy_to_device(C);
  uint8_t *dIdx = copy_to_device(idx);
  float *dOut = nullptr;
  ASSERT_EQ(cudaMalloc(&dOut, expected.size() * sizeof(float)), cudaSuccess);
  if (info.f16_accum) {
    if (selector == 0)
      sparse_mma_f16_accum_kernel<0><<<1, 32>>>(dA, dB, dC, dIdx, dOut);
    else
      sparse_mma_f16_accum_kernel<1><<<1, 32>>>(dA, dB, dC, dIdx, dOut);
  } else {
    switch (selector) {
      case 0:
        sparse_mma_f32_kernel<0><<<1, 32>>>(form, ordered, dA, dB, dC, dIdx,
                                            dOut);
        break;
      case 1:
        sparse_mma_f32_kernel<1><<<1, 32>>>(form, ordered, dA, dB, dC, dIdx,
                                            dOut);
        break;
      case 2:
        sparse_mma_f32_kernel<2><<<1, 32>>>(form, ordered, dA, dB, dC, dIdx,
                                            dOut);
        break;
      default:
        sparse_mma_f32_kernel<3><<<1, 32>>>(form, ordered, dA, dB, dC, dIdx,
                                            dOut);
        break;
    }
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<float> out(expected.size());
  ASSERT_EQ(cudaMemcpy(out.data(), dOut, out.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (size_t i = 0; i < out.size(); ++i)
    EXPECT_EQ(out[i], expected[i]) << "index " << i;
  cudaFree(dA);
  cudaFree(dB);
  cudaFree(dC);
  cudaFree(dIdx);
  cudaFree(dOut);
}

void run_int_case(Form form, int selector, bool ordered, uint32_t seed,
                  bool overflow) {
  const FormInfo info = info_for(form);
  const int K = info.k;
  const int chunks = K / 4;
  std::mt19937 rng(seed);
  auto idx = sparse_test::make_pattern(16, chunks, 4, seed, ordered);
  std::vector<int32_t> A(16 * K, 0), B(8 * K), C(16 * 8), expected(16 * 8);
  const bool a_signed = form != Form::kU8S8K64;
  auto pick_a = [&]() {
    if (overflow) return a_signed ? -128 : 255;
    return a_signed ? static_cast<int32_t>(rng() % 21) - 10
                    : static_cast<int32_t>(rng() % 21);
  };
  auto pick_b = [&]() {
    if (overflow) return a_signed ? 255 : -128;
    return a_signed ? static_cast<int32_t>(rng() % 21)
                    : static_cast<int32_t>(rng() % 21) - 10;
  };
  for (int row = 0; row < 16; ++row)
    for (int chunk = 0; chunk < chunks; ++chunk)
      for (int slot = 0; slot < 2; ++slot) {
        const int k = chunk * 4 + idx[(row * chunks + chunk) * 2 + slot];
        A[row * K + k] = pick_a();
      }
  for (auto &v : B) v = pick_b();
  for (auto &v : C)
    v = overflow ? INT32_MAX - 1000
                 : static_cast<int32_t>(rng() % 201) - 100;
  const bool saturate = form == Form::kS8U8K32Sat;
  for (int row = 0; row < 16; ++row)
    for (int col = 0; col < 8; ++col) {
      int64_t sum = C[row * 8 + col];
      for (int k = 0; k < K; ++k)
        sum += static_cast<int64_t>(A[row * K + k]) * B[col * K + k];
      if (saturate) {
        if (sum > INT32_MAX) sum = INT32_MAX;
        if (sum < INT32_MIN) sum = INT32_MIN;
      }
      expected[row * 8 + col] = static_cast<int32_t>(sum);
    }

  int32_t *dA = copy_to_device(A);
  int32_t *dB = copy_to_device(B);
  int32_t *dC = copy_to_device(C);
  uint8_t *dIdx = copy_to_device(idx);
  int32_t *dOut = nullptr;
  ASSERT_EQ(cudaMalloc(&dOut, expected.size() * sizeof(int32_t)),
            cudaSuccess);
  switch (selector) {
    case 0:
      sparse_mma_int_kernel<0><<<1, 32>>>(form, ordered, dA, dB, dC, dIdx,
                                          dOut);
      break;
    case 1:
      sparse_mma_int_kernel<1><<<1, 32>>>(form, ordered, dA, dB, dC, dIdx,
                                          dOut);
      break;
    default:
      sparse_mma_int_kernel<0><<<1, 32>>>(form, ordered, dA, dB, dC, dIdx,
                                          dOut);
      break;
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<int32_t> out(expected.size());
  ASSERT_EQ(cudaMemcpy(out.data(), dOut, out.size() * sizeof(int32_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (size_t i = 0; i < out.size(); ++i)
    EXPECT_EQ(out[i], expected[i]) << "index " << i;
  cudaFree(dA);
  cudaFree(dB);
  cudaFree(dC);
  cudaFree(dIdx);
  cudaFree(dOut);
}

}  // namespace

TEST(MmaSparseTest, F16K16SingleLaneSelector2) {
  run_f32_case(Form::kF16K16, 2, false, 101);
}
TEST(MmaSparseTest, F16K16OrderedSelector0) {
  run_f32_case(Form::kF16K16, 0, true, 102);
}
TEST(MmaSparseTest, F16K32PairSelector1UnorderedIndices) {
  run_f32_case(Form::kF16K32, 1, false, 103);
}
TEST(MmaSparseTest, F16K32F16AccumulatorOrdered) {
  run_f32_case(Form::kF16K32F16Accum, 1, true, 104);
}
TEST(MmaSparseTest, Bf16K16Selector3) {
  run_f32_case(Form::kBf16K16, 3, false, 105);
}
TEST(MmaSparseTest, Bf16K32OrderedSelector0) {
  run_f32_case(Form::kBf16K32, 0, true, 106);
}
TEST(MmaSparseTest, Tf32K8Selector3) {
  run_f32_case(Form::kTf32K8, 3, false, 107);
}
TEST(MmaSparseTest, Tf32K16PairSelector1) {
  run_f32_case(Form::kTf32K16, 1, false, 108);
}
TEST(MmaSparseTest, Fp8K64MixedPlainUnordered) {
  run_f32_case(Form::kFp8K64E5E4, 0, false, 109);
}
TEST(MmaSparseTest, Fp8K64MixedAllLanes) {
  run_f32_case(Form::kFp8K64E5E4, 0, true, 110);
}
TEST(MmaSparseTest, S8U8K32PairSelector0) {
  run_int_case(Form::kS8U8K32, 0, false, 111, false);
}
TEST(MmaSparseTest, S8U8K32SatfiniteOverflow) {
  run_int_case(Form::kS8U8K32Sat, 1, true, 112, true);
}
TEST(MmaSparseTest, U8S8K64AllLanesWrapOverflow) {
  run_int_case(Form::kU8S8K64, 0, false, 113, true);
}
