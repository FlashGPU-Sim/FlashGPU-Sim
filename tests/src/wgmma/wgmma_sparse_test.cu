// Differential tests for warpgroup sparse WGMMA
// (wgmma.mma_async.sp).
//
// Each case builds a dense 64xK matrix A whose non-zero positions
// follow a known structured-sparsity pattern, feeds the packed A
// (registers or shared-memory descriptor) plus per-warp sparsity
// metadata to the instruction, and compares against a dense CPU
// reference.  Non-contributor lanes carry an invalid (zero) metadata
// word, so reading metadata from the wrong lanes aborts instead of
// passing.  Shared-memory tiles use the descriptor layout the
// simulator implements (no swizzle; K-major or MN-major).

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
  kF16RsN8,
  kF16RsN8NegA,
  kF16RsN32,
  kF16RsN16F16Accum,
  kBf16RsN8,
  kTf32RsN8,
  kFp8RsN16,
  kFp8RsN32F16Accum,
  kS8U8RsN16,
  kU8S8RsN48,
  kF16SsN16,
  kF16SsTransN8,
  kTf32SsN8,
  kS8U8SsSatN16,
};

struct FormInfo {
  int n;
  int k;
  int chunk_elems;
  int elem_bytes;
  bool is_int;
  bool f16_accum;
  bool a_ss;
  bool trans_a;
  bool trans_b;
  int scale_a;
  int scale_b;
  bool saturate;
};

FormInfo info_for(Form form) {
  switch (form) {
    case Form::kF16RsN8:
      return {8, 32, 4, 2, false, false, false, false, false, 1, 1, false};
    case Form::kF16RsN8NegA:
      return {8, 32, 4, 2, false, false, false, false, false, -1, 1, false};
    case Form::kF16RsN32:
      return {32, 32, 4, 2, false, false, false, false, false, 1, 1, false};
    case Form::kF16RsN16F16Accum:
      return {16, 32, 4, 2, false, true, false, false, false, 1, -1, false};
    case Form::kBf16RsN8:
      return {8, 32, 4, 2, false, false, false, false, false, 1, 1, false};
    case Form::kTf32RsN8:
      return {8, 16, 2, 4, false, false, false, false, false, 1, 1, false};
    case Form::kFp8RsN16:
      return {16, 64, 4, 1, false, false, false, false, false, 1, 1, false};
    case Form::kFp8RsN32F16Accum:
      return {32, 64, 4, 1, false, true, false, false, false, 1, 1, false};
    case Form::kS8U8RsN16:
      return {16, 64, 4, 1, true, false, false, false, false, 1, 1, false};
    case Form::kU8S8RsN48:
      return {48, 64, 4, 1, true, false, false, false, false, 1, 1, false};
    case Form::kF16SsN16:
      return {16, 32, 4, 2, false, false, true, false, false, 1, 1, false};
    case Form::kF16SsTransN8:
      return {8, 32, 4, 2, false, false, true, true, true, 1, 1, false};
    case Form::kTf32SsN8:
      return {8, 16, 2, 4, false, false, true, false, false, 1, 1, false};
    case Form::kS8U8SsSatN16:
      return {16, 64, 4, 1, true, false, true, false, false, 1, 1, true};
  }
  return {0, 0, 0, 0, false, false, false, false, false, 1, 1, false};
}

__device__ __forceinline__ uint32_t smem_ptr_to_uint(void const *ptr) {
  uint32_t smem_ptr;
  asm("{ .reg .u64 smem_ptr; cvta.to.shared.u64 smem_ptr, %1; "
      "cvt.u32.u64 %0, smem_ptr; }\n"
      : "=r"(smem_ptr)
      : "l"(ptr));
  return smem_ptr;
}

__device__ __forceinline__ uint64_t make_desc(void const *ptr,
                                              uint32_t leading,
                                              uint32_t stride) {
  uint32_t addr = smem_ptr_to_uint(ptr);
  uint64_t desc = 0;
  desc |= static_cast<uint64_t>((addr >> 4) & 0x3FFF);
  desc |= static_cast<uint64_t>((leading >> 4) & 0x3FFF) << 16;
  desc |= static_cast<uint64_t>((stride >> 4) & 0x3FFF) << 32;
  return desc;
}

// Descriptor layouts (no swizzle), matching the simulator's GMMA
// shared-memory addressing.
constexpr int kLeading = 1024;
constexpr int kStride = 16;
constexpr int kMnLeading = 256;
constexpr int kMnStride = 1024;

__device__ __forceinline__ int k_major_offset(int major, int minor,
                                              int elem_bytes) {
  const int contiguous = kStride / elem_bytes;
  return (minor / contiguous) * kLeading + major * kStride +
         (minor % contiguous) * elem_bytes;
}

__device__ __forceinline__ int mn_major_offset(int major, int minor,
                                               int elem_bytes) {
  const int contiguous = 16 / elem_bytes;
  return (major / contiguous) * kMnStride + (major % contiguous) * elem_bytes +
         (minor / contiguous) * kMnLeading + (minor % contiguous) * 16;
}

__device__ __forceinline__ void store_elem(uint8_t *smem, int offset,
                                           int elem_bytes, uint32_t bits) {
  if (elem_bytes == 1) {
    smem[offset] = static_cast<uint8_t>(bits);
  } else if (elem_bytes == 2) {
    *reinterpret_cast<uint16_t *>(smem + offset) =
        static_cast<uint16_t>(bits);
  } else {
    *reinterpret_cast<uint32_t *>(smem + offset) = bits;
  }
}

__device__ __forceinline__ uint32_t encode_float_elem(Form form, bool is_b,
                                                      float value) {
  switch (form) {
    case Form::kBf16RsN8: {
      uint32_t bits;
      memcpy(&bits, &value, sizeof(bits));
      return static_cast<uint16_t>(bits >> 16);  // exact test values
    }
    case Form::kTf32RsN8:
    case Form::kTf32SsN8: {
      uint32_t bits;
      memcpy(&bits, &value, sizeof(bits));
      return bits;
    }
    case Form::kFp8RsN16:
    case Form::kFp8RsN32F16Accum: {
      // Manual encode of the exact small test values; avoids
      // cvt.e4m3x2/e5m2x2, which the simulator does not parse.
      const bool e4m3 =
          (form == Form::kFp8RsN16) ? !is_b : is_b;
      const int scaled = static_cast<int>(value * 2.0f);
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
    default:
      return __half_as_ushort(__float2half(value));
  }
}

template <int Sel>
__device__ __forceinline__ void execute(Form form,
                                          const uint32_t *a,
                                          uint64_t desc_a,
                                          uint64_t desc_b,
                                          uint32_t meta, int scale_d,
                                          float *d_f, int32_t *d_i) {
  switch (form) {
    case Form::kF16RsN8:
      if (Sel == 0) asm volatile("{ .reg .pred p; setp.ne.b32 p, %10, 0; wgmma.mma_async.sp.sync.aligned.m64n8k32.f32.f16.f16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, %9, 0, p, 1, 1, 0; }\n" : "+f"(d_f[0]), "+f"(d_f[1]), "+f"(d_f[2]), "+f"(d_f[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(meta), "r"(scale_d));
      else if (Sel == 1) asm volatile("{ .reg .pred p; setp.ne.b32 p, %10, 0; wgmma.mma_async.sp.sync.aligned.m64n8k32.f32.f16.f16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, %9, 1, p, 1, 1, 0; }\n" : "+f"(d_f[0]), "+f"(d_f[1]), "+f"(d_f[2]), "+f"(d_f[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(meta), "r"(scale_d));
      break;
    case Form::kF16RsN8NegA:
      if (Sel == 0) asm volatile("{ .reg .pred p; setp.ne.b32 p, %10, 0; wgmma.mma_async.sp.sync.aligned.m64n8k32.f32.f16.f16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, %9, 0, p, -1, 1, 0; }\n" : "+f"(d_f[0]), "+f"(d_f[1]), "+f"(d_f[2]), "+f"(d_f[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(meta), "r"(scale_d));
      else if (Sel == 1) asm volatile("{ .reg .pred p; setp.ne.b32 p, %10, 0; wgmma.mma_async.sp.sync.aligned.m64n8k32.f32.f16.f16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, %9, 1, p, -1, 1, 0; }\n" : "+f"(d_f[0]), "+f"(d_f[1]), "+f"(d_f[2]), "+f"(d_f[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(meta), "r"(scale_d));
      break;
    case Form::kF16RsN32:
      if (Sel == 0) asm volatile("{ .reg .pred p; setp.ne.b32 p, %22, 0; wgmma.mma_async.sp.sync.aligned.m64n32k32.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, %21, 0, p, 1, 1, 0; }\n" : "+f"(d_f[0]), "+f"(d_f[1]), "+f"(d_f[2]), "+f"(d_f[3]), "+f"(d_f[4]), "+f"(d_f[5]), "+f"(d_f[6]), "+f"(d_f[7]), "+f"(d_f[8]), "+f"(d_f[9]), "+f"(d_f[10]), "+f"(d_f[11]), "+f"(d_f[12]), "+f"(d_f[13]), "+f"(d_f[14]), "+f"(d_f[15]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(meta), "r"(scale_d));
      else if (Sel == 1) asm volatile("{ .reg .pred p; setp.ne.b32 p, %22, 0; wgmma.mma_async.sp.sync.aligned.m64n32k32.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, %21, 1, p, 1, 1, 0; }\n" : "+f"(d_f[0]), "+f"(d_f[1]), "+f"(d_f[2]), "+f"(d_f[3]), "+f"(d_f[4]), "+f"(d_f[5]), "+f"(d_f[6]), "+f"(d_f[7]), "+f"(d_f[8]), "+f"(d_f[9]), "+f"(d_f[10]), "+f"(d_f[11]), "+f"(d_f[12]), "+f"(d_f[13]), "+f"(d_f[14]), "+f"(d_f[15]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(meta), "r"(scale_d));
      break;
    case Form::kF16RsN16F16Accum:
      if (Sel == 0) asm volatile("{ .reg .pred p; setp.ne.b32 p, %10, 0; wgmma.mma_async.sp.sync.aligned.m64n16k32.f16.f16.f16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, %9, 0, p, 1, -1, 0; }\n" : "+r"(d_i[0]), "+r"(d_i[1]), "+r"(d_i[2]), "+r"(d_i[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(meta), "r"(scale_d));
      else if (Sel == 1) asm volatile("{ .reg .pred p; setp.ne.b32 p, %10, 0; wgmma.mma_async.sp.sync.aligned.m64n16k32.f16.f16.f16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, %9, 1, p, 1, -1, 0; }\n" : "+r"(d_i[0]), "+r"(d_i[1]), "+r"(d_i[2]), "+r"(d_i[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(meta), "r"(scale_d));
      break;
    case Form::kBf16RsN8:
      if (Sel == 0) asm volatile("{ .reg .pred p; setp.ne.b32 p, %10, 0; wgmma.mma_async.sp.sync.aligned.m64n8k32.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, %9, 0, p, 1, 1, 0; }\n" : "+f"(d_f[0]), "+f"(d_f[1]), "+f"(d_f[2]), "+f"(d_f[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(meta), "r"(scale_d));
      else if (Sel == 1) asm volatile("{ .reg .pred p; setp.ne.b32 p, %10, 0; wgmma.mma_async.sp.sync.aligned.m64n8k32.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, %9, 1, p, 1, 1, 0; }\n" : "+f"(d_f[0]), "+f"(d_f[1]), "+f"(d_f[2]), "+f"(d_f[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(meta), "r"(scale_d));
      break;
    case Form::kTf32RsN8:
      if (Sel == 0) asm volatile("{ .reg .pred p; setp.ne.b32 p, %10, 0; wgmma.mma_async.sp.sync.aligned.m64n8k16.f32.tf32.tf32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, %9, 0, p, 1, 1; }\n" : "+f"(d_f[0]), "+f"(d_f[1]), "+f"(d_f[2]), "+f"(d_f[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(meta), "r"(scale_d));
      else if (Sel == 1) asm volatile("{ .reg .pred p; setp.ne.b32 p, %10, 0; wgmma.mma_async.sp.sync.aligned.m64n8k16.f32.tf32.tf32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, %9, 1, p, 1, 1; }\n" : "+f"(d_f[0]), "+f"(d_f[1]), "+f"(d_f[2]), "+f"(d_f[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(meta), "r"(scale_d));
      break;
    case Form::kFp8RsN16:
      if (Sel == 0) asm volatile("{ .reg .pred p; setp.ne.b32 p, %14, 0; wgmma.mma_async.sp.sync.aligned.m64n16k64.f32.e4m3.e5m2 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, %13, 0, p, 1, 1; }\n" : "+f"(d_f[0]), "+f"(d_f[1]), "+f"(d_f[2]), "+f"(d_f[3]), "+f"(d_f[4]), "+f"(d_f[5]), "+f"(d_f[6]), "+f"(d_f[7]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(meta), "r"(scale_d));
      break;
    case Form::kFp8RsN32F16Accum:
      if (Sel == 0) asm volatile("{ .reg .pred p; setp.ne.b32 p, %14, 0; wgmma.mma_async.sp.sync.aligned.m64n32k64.f16.e5m2.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, %13, 0, p, 1, 1; }\n" : "+r"(d_i[0]), "+r"(d_i[1]), "+r"(d_i[2]), "+r"(d_i[3]), "+r"(d_i[4]), "+r"(d_i[5]), "+r"(d_i[6]), "+r"(d_i[7]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(meta), "r"(scale_d));
      break;
    case Form::kS8U8RsN16:
      if (Sel == 0) asm volatile("{ .reg .pred p; setp.ne.b32 p, %14, 0; wgmma.mma_async.sp.sync.aligned.m64n16k64.s32.s8.u8 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, %13, 0, p; }\n" : "+r"(d_i[0]), "+r"(d_i[1]), "+r"(d_i[2]), "+r"(d_i[3]), "+r"(d_i[4]), "+r"(d_i[5]), "+r"(d_i[6]), "+r"(d_i[7]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(meta), "r"(scale_d));
      break;
    case Form::kU8S8RsN48:
      if (Sel == 0) asm volatile("{ .reg .pred p; setp.ne.b32 p, %30, 0; wgmma.mma_async.sp.sync.aligned.m64n48k64.s32.u8.s8 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, %29, 0, p; }\n" : "+r"(d_i[0]), "+r"(d_i[1]), "+r"(d_i[2]), "+r"(d_i[3]), "+r"(d_i[4]), "+r"(d_i[5]), "+r"(d_i[6]), "+r"(d_i[7]), "+r"(d_i[8]), "+r"(d_i[9]), "+r"(d_i[10]), "+r"(d_i[11]), "+r"(d_i[12]), "+r"(d_i[13]), "+r"(d_i[14]), "+r"(d_i[15]), "+r"(d_i[16]), "+r"(d_i[17]), "+r"(d_i[18]), "+r"(d_i[19]), "+r"(d_i[20]), "+r"(d_i[21]), "+r"(d_i[22]), "+r"(d_i[23]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(meta), "r"(scale_d));
      break;
    case Form::kF16SsN16:
      if (Sel == 0) asm volatile("{ .reg .pred p; setp.ne.b32 p, %11, 0; wgmma.mma_async.sp.sync.aligned.m64n16k32.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, %10, 0, p, 1, 1, 0, 0; }\n" : "+f"(d_f[0]), "+f"(d_f[1]), "+f"(d_f[2]), "+f"(d_f[3]), "+f"(d_f[4]), "+f"(d_f[5]), "+f"(d_f[6]), "+f"(d_f[7]) : "l"(desc_a), "l"(desc_b), "r"(meta), "r"(scale_d));
      else if (Sel == 1) asm volatile("{ .reg .pred p; setp.ne.b32 p, %11, 0; wgmma.mma_async.sp.sync.aligned.m64n16k32.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, %10, 1, p, 1, 1, 0, 0; }\n" : "+f"(d_f[0]), "+f"(d_f[1]), "+f"(d_f[2]), "+f"(d_f[3]), "+f"(d_f[4]), "+f"(d_f[5]), "+f"(d_f[6]), "+f"(d_f[7]) : "l"(desc_a), "l"(desc_b), "r"(meta), "r"(scale_d));
      break;
    case Form::kF16SsTransN8:
      if (Sel == 0) asm volatile("{ .reg .pred p; setp.ne.b32 p, %7, 0; wgmma.mma_async.sp.sync.aligned.m64n8k32.f32.f16.f16 {%0, %1, %2, %3}, %4, %5, %6, 0, p, 1, 1, 1, 1; }\n" : "+f"(d_f[0]), "+f"(d_f[1]), "+f"(d_f[2]), "+f"(d_f[3]) : "l"(desc_a), "l"(desc_b), "r"(meta), "r"(scale_d));
      else if (Sel == 1) asm volatile("{ .reg .pred p; setp.ne.b32 p, %7, 0; wgmma.mma_async.sp.sync.aligned.m64n8k32.f32.f16.f16 {%0, %1, %2, %3}, %4, %5, %6, 1, p, 1, 1, 1, 1; }\n" : "+f"(d_f[0]), "+f"(d_f[1]), "+f"(d_f[2]), "+f"(d_f[3]) : "l"(desc_a), "l"(desc_b), "r"(meta), "r"(scale_d));
      break;
    case Form::kTf32SsN8:
      if (Sel == 0) asm volatile("{ .reg .pred p; setp.ne.b32 p, %7, 0; wgmma.mma_async.sp.sync.aligned.m64n8k16.f32.tf32.tf32 {%0, %1, %2, %3}, %4, %5, %6, 0, p, 1, 1; }\n" : "+f"(d_f[0]), "+f"(d_f[1]), "+f"(d_f[2]), "+f"(d_f[3]) : "l"(desc_a), "l"(desc_b), "r"(meta), "r"(scale_d));
      else if (Sel == 1) asm volatile("{ .reg .pred p; setp.ne.b32 p, %7, 0; wgmma.mma_async.sp.sync.aligned.m64n8k16.f32.tf32.tf32 {%0, %1, %2, %3}, %4, %5, %6, 1, p, 1, 1; }\n" : "+f"(d_f[0]), "+f"(d_f[1]), "+f"(d_f[2]), "+f"(d_f[3]) : "l"(desc_a), "l"(desc_b), "r"(meta), "r"(scale_d));
      break;
    case Form::kS8U8SsSatN16:
      if (Sel == 0) asm volatile("{ .reg .pred p; setp.ne.b32 p, %11, 0; wgmma.mma_async.sp.sync.aligned.m64n16k64.satfinite.s32.s8.u8 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, %10, 0, p; }\n" : "+r"(d_i[0]), "+r"(d_i[1]), "+r"(d_i[2]), "+r"(d_i[3]), "+r"(d_i[4]), "+r"(d_i[5]), "+r"(d_i[6]), "+r"(d_i[7]) : "l"(desc_a), "l"(desc_b), "r"(meta), "r"(scale_d));
      break;
    default: break;
  }
}

template <int Sel, typename ValueT, bool IsInt>
__global__ void sparse_wgmma_kernel(Form form, int n, int K, int chunk_elems,
                                    int elem_bytes, bool a_ss, bool trans_a,
                                    bool trans_b, int scale_d,
                                    const ValueT *A, const ValueT *B,
                                    const ValueT *C, const uint8_t *idx,
                                    ValueT *out) {
  __shared__ __align__(1024) uint8_t smem_a[8192];
  __shared__ __align__(1024) uint8_t smem_b[8192];
  const int lane = threadIdx.x;
  const int warp = lane / 32;
  const int lane_in_warp = lane % 32;
  const int tid_col = lane_in_warp % 4;
  const int tid_row = (lane_in_warp / 4) % 8;
  const int chunks = K / chunk_elems;
  const bool is_tf32 = chunk_elems == 2;
  const bool is_byte = elem_bytes == 1;

  auto encode = [&](bool is_b, ValueT value) -> uint32_t {
    if (IsInt) {
      // int8 forms pass raw integer values.
      return static_cast<uint32_t>(static_cast<int32_t>(value)) & 0xFFu;
    }
    return encode_float_elem(form, is_b, static_cast<float>(value));
  };

  // Fill shared-memory B (dense K x N) and, for SS, packed A.
  for (int i = lane; i < n * K; i += 128) {
    const int col = i / K;
    const int k = i % K;
    const int offset = trans_b ? mn_major_offset(col, k, elem_bytes)
                               : k_major_offset(col, k, elem_bytes);
    store_elem(smem_b, offset, elem_bytes, encode(true, B[col * K + k]));
  }
  if (a_ss) {
    const int packed_k = K / 2;
    for (int i = lane; i < 64 * packed_k; i += 128) {
      const int row = i / packed_k;
      const int p = i % packed_k;
      const int stored = chunk_elems / 2;
      const int chunk = p / stored;
      const int slot = p % stored;
      const int k = chunk * chunk_elems +
                    idx[(row * chunks + chunk) * 2 + slot];
      const int offset = trans_a ? mn_major_offset(row, p, elem_bytes)
                                 : k_major_offset(row, p, elem_bytes);
      store_elem(smem_a, offset, elem_bytes, encode(false, A[row * K + k]));
    }
  }
  __syncthreads();

  uint32_t a[4] = {0, 0, 0, 0};
  if (!a_ss) {
    for (int reg = 0; reg < 4; ++reg) {
      const int row = warp * 16 + tid_row + (reg % 2) * 8;
      if (is_tf32) {
        const int chunk = tid_col + (reg / 2) * 4;
        const int k = chunk * 2 + idx[(row * chunks + chunk) * 2];
        a[reg] = encode(false, A[row * K + k]);
      } else if (is_byte) {
        const int chunk_base = tid_col * 2 + (reg / 2) * 8;
        uint32_t packed = 0;
        for (int byte = 0; byte < 4; ++byte) {
          const int chunk = chunk_base + byte / 2;
          const int slot = byte % 2;
          const int k = chunk * 4 + idx[(row * chunks + chunk) * 2 + slot];
          packed |= encode(false, A[row * K + k]) << (byte * 8);
        }
        a[reg] = packed;
      } else {
        const int chunk = tid_col + (reg / 2) * 4;
        uint32_t packed = 0;
        for (int slot = 0; slot < 2; ++slot) {
          const int k = chunk * 4 + idx[(row * chunks + chunk) * 2 + slot];
          packed |= encode(false, A[row * K + k]) << (slot * 16);
        }
        a[reg] = packed;
      }
    }
  }

  const uint64_t desc_a =
      make_desc(smem_a, trans_a ? kMnLeading : kLeading,
                trans_a ? kMnStride : kStride);
  const uint64_t desc_b =
      make_desc(smem_b, trans_b ? kMnLeading : kLeading,
                trans_b ? kMnStride : kStride);
  const uint32_t meta = sparse_test::pack_metadata(
      idx, warp * 16, chunks, chunk_elems, lane_in_warp, Sel);

  float d_f[32];
  int32_t d_i[32];
  const bool f16_accum =
      form == Form::kF16RsN16F16Accum || form == Form::kFp8RsN32F16Accum;
  if (f16_accum) {
    for (int reg = 0; reg < n / 4; ++reg) {
      const int tile = reg / 2;
      const int row = warp * 16 + tid_row + (reg % 2) * 8;
      uint32_t packed = 0;
      for (int slot = 0; slot < 2; ++slot) {
        const int col = tile * 8 + tid_col * 2 + slot;
        packed |= static_cast<uint32_t>(__half_as_ushort(
                      __float2half(static_cast<float>(C[row * n + col]))))
                  << (slot * 16);
      }
      d_i[reg] = static_cast<int32_t>(packed);
    }
  } else if (IsInt) {
    for (int reg = 0; reg < n / 2; ++reg) {
      const int tile = reg / 4;
      const int sub = reg % 4;
      const int row = warp * 16 + tid_row + (sub / 2) * 8;
      const int col = tile * 8 + tid_col * 2 + (sub % 2);
      d_i[reg] = static_cast<int32_t>(C[row * n + col]);
    }
  } else {
    for (int reg = 0; reg < n / 2; ++reg) {
      const int tile = reg / 4;
      const int sub = reg % 4;
      const int row = warp * 16 + tid_row + (sub / 2) * 8;
      const int col = tile * 8 + tid_col * 2 + (sub % 2);
      d_f[reg] = static_cast<float>(C[row * n + col]);
    }
  }

  asm volatile("wgmma.fence.sync.aligned;\n");
  execute<Sel>(form, a, desc_a, desc_b, meta, scale_d, d_f, d_i);
  asm volatile("wgmma.commit_group.sync.aligned;\n");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n");

  if (f16_accum) {
    for (int reg = 0; reg < n / 4; ++reg) {
      const int tile = reg / 2;
      const int row = warp * 16 + tid_row + (reg % 2) * 8;
      for (int slot = 0; slot < 2; ++slot) {
        const int col = tile * 8 + tid_col * 2 + slot;
        const uint16_t bits = static_cast<uint16_t>(
            (static_cast<uint32_t>(d_i[reg]) >> (slot * 16)) & 0xFFFFu);
        out[row * n + col] =
            static_cast<ValueT>(__half2float(__ushort_as_half(bits)));
      }
    }
  } else if (IsInt) {
    for (int reg = 0; reg < n / 2; ++reg) {
      const int tile = reg / 4;
      const int sub = reg % 4;
      const int row = warp * 16 + tid_row + (sub / 2) * 8;
      const int col = tile * 8 + tid_col * 2 + (sub % 2);
      out[row * n + col] = static_cast<ValueT>(d_i[reg]);
    }
  } else {
    for (int reg = 0; reg < n / 2; ++reg) {
      const int tile = reg / 4;
      const int sub = reg % 4;
      const int row = warp * 16 + tid_row + (sub / 2) * 8;
      const int col = tile * 8 + tid_col * 2 + (sub % 2);
      out[row * n + col] = static_cast<ValueT>(d_f[reg]);
    }
  }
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

void run_float_case(Form form, int selector, int scale_d, uint32_t seed) {
  const FormInfo info = info_for(form);
  const int n = info.n;
  const int K = info.k;
  const int chunks = K / info.chunk_elems;
  std::mt19937 rng(seed);
  auto idx = sparse_test::make_pattern(64, chunks, info.chunk_elems, seed);
  std::vector<float> A(64 * K, 0.0f), B(n * K), C(64 * n), expected(64 * n);
  for (int row = 0; row < 64; ++row)
    for (int chunk = 0; chunk < chunks; ++chunk)
      for (int slot = 0; slot < info.chunk_elems / 2; ++slot) {
        const int k = chunk * info.chunk_elems +
                      idx[(row * chunks + chunk) * 2 + slot];
        A[row * K + k] = sparse_test::pick_value(rng);
      }
  for (auto &v : B) v = sparse_test::pick_value(rng);
  for (auto &v : C)
    v = scale_d ? static_cast<float>(static_cast<int>(rng() % 5) - 2)
                : 1000.0f;  // garbage: must be ignored when scale_d == 0
  for (int row = 0; row < 64; ++row)
    for (int col = 0; col < n; ++col) {
      float sum = scale_d ? C[row * n + col] : 0.0f;
      for (int k = 0; k < K; ++k)
        sum += info.scale_a * info.scale_b * A[row * K + k] *
               B[col * K + k];
      expected[row * n + col] = sum;
    }

  float *dA = copy_to_device(A);
  float *dB = copy_to_device(B);
  float *dC = copy_to_device(C);
  uint8_t *dIdx = copy_to_device(idx);
  float *dOut = nullptr;
  ASSERT_EQ(cudaMalloc(&dOut, expected.size() * sizeof(float)), cudaSuccess);
  auto launch = [&](auto kernel) {
    kernel<<<1, 128>>>(form, n, K, info.chunk_elems, info.elem_bytes,
                       info.a_ss, info.trans_a, info.trans_b, scale_d, dA,
                       dB, dC, dIdx, dOut);
  };
  if (selector == 0)
    launch(sparse_wgmma_kernel<0, float, false>);
  else
    launch(sparse_wgmma_kernel<1, float, false>);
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

void run_int_case(Form form, uint32_t seed, bool overflow) {
  const FormInfo info = info_for(form);
  const int n = info.n;
  const int K = info.k;
  const int chunks = K / 4;
  std::mt19937 rng(seed);
  auto idx = sparse_test::make_pattern(64, chunks, 4, seed);
  std::vector<int32_t> A(64 * K, 0), B(n * K), C(64 * n), expected(64 * n);
  const bool a_signed = form != Form::kU8S8RsN48;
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
  for (int row = 0; row < 64; ++row)
    for (int chunk = 0; chunk < chunks; ++chunk)
      for (int slot = 0; slot < 2; ++slot) {
        const int k = chunk * 4 + idx[(row * chunks + chunk) * 2 + slot];
        A[row * K + k] = pick_a();
      }
  for (auto &v : B) v = pick_b();
  for (auto &v : C)
    v = overflow ? INT32_MAX - 1000
                 : static_cast<int32_t>(rng() % 201) - 100;
  for (int row = 0; row < 64; ++row)
    for (int col = 0; col < n; ++col) {
      int64_t sum = C[row * n + col];
      for (int k = 0; k < K; ++k)
        sum += static_cast<int64_t>(A[row * K + k]) * B[col * K + k];
      if (info.saturate) {
        if (sum > INT32_MAX) sum = INT32_MAX;
        if (sum < INT32_MIN) sum = INT32_MIN;
      }
      expected[row * n + col] = static_cast<int32_t>(sum);
    }

  int32_t *dA = copy_to_device(A);
  int32_t *dB = copy_to_device(B);
  int32_t *dC = copy_to_device(C);
  uint8_t *dIdx = copy_to_device(idx);
  int32_t *dOut = nullptr;
  ASSERT_EQ(cudaMalloc(&dOut, expected.size() * sizeof(int32_t)),
            cudaSuccess);
  sparse_wgmma_kernel<0, int32_t, true><<<1, 128>>>(
      form, n, K, info.chunk_elems, info.elem_bytes, info.a_ss,
      info.trans_a, info.trans_b, 1, dA, dB, dC, dIdx, dOut);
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

TEST(WgmmaSparseTest, F16RsN8Selector0ScaleD) {
  run_float_case(Form::kF16RsN8, 0, 1, 201);
}
TEST(WgmmaSparseTest, F16RsN8Selector1NoScaleD) {
  run_float_case(Form::kF16RsN8, 1, 0, 202);
}
TEST(WgmmaSparseTest, F16RsN8NegScaleA) {
  run_float_case(Form::kF16RsN8NegA, 0, 1, 203);
}
TEST(WgmmaSparseTest, F16RsWideN32Selector1) {
  run_float_case(Form::kF16RsN32, 1, 1, 204);
}
TEST(WgmmaSparseTest, F16RsN16F16AccumulatorNegScaleB) {
  run_float_case(Form::kF16RsN16F16Accum, 0, 1, 205);
}
TEST(WgmmaSparseTest, Bf16RsN8Selector1) {
  run_float_case(Form::kBf16RsN8, 1, 1, 206);
}
TEST(WgmmaSparseTest, Tf32RsN8Selector0) {
  run_float_case(Form::kTf32RsN8, 0, 1, 207);
}
TEST(WgmmaSparseTest, Tf32RsN8Selector1) {
  run_float_case(Form::kTf32RsN8, 1, 1, 208);
}
TEST(WgmmaSparseTest, Fp8RsN16Mixed) {
  run_float_case(Form::kFp8RsN16, 0, 1, 209);
}
TEST(WgmmaSparseTest, Fp8RsN32F16Accumulator) {
  run_float_case(Form::kFp8RsN32F16Accum, 0, 1, 210);
}
TEST(WgmmaSparseTest, S8U8RsN16) { run_int_case(Form::kS8U8RsN16, 211, false); }
TEST(WgmmaSparseTest, U8S8RsWideN48WrapOverflow) {
  run_int_case(Form::kU8S8RsN48, 212, true);
}
TEST(WgmmaSparseTest, F16SsN16Selector1) {
  run_float_case(Form::kF16SsN16, 1, 1, 213);
}
TEST(WgmmaSparseTest, F16SsTransposedATransposedB) {
  run_float_case(Form::kF16SsTransN8, 0, 1, 214);
}
TEST(WgmmaSparseTest, Tf32SsN8Selector1) {
  run_float_case(Form::kTf32SsN8, 1, 1, 215);
}
TEST(WgmmaSparseTest, S8U8SsSatfiniteOverflow) {
  run_int_case(Form::kS8U8SsSatN16, 216, true);
}
