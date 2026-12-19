// Wide-N WGMMA integration tests: m64nN for N = 8..256 across the dense
// f16/bf16/tf32/fp8/int8 families, register and descriptor A operands,
// imm-scale-a/b negation, f16/bf16 transpose (MN-major) layouts, the f16
// accumulator form, and integer .satfinite vs wraparound overflow.
//
// Inputs are small exactly-representable values in a deterministic pattern,
// so the CPU reference is exact and any layout/scale mistake shows up as a
// large mismatch. B (and descriptor A) use a no-swizzle GMMA descriptor:
// K-major stride=16B with leading = rows*16B (so the descriptor layout is
// injective for wide tiles), MN-major leading=128B/stride=256B.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <climits>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int kM = 64;
constexpr int kThreads = 128;
constexpr int kSmemBytes = 16384;

__device__ __forceinline__ uint64_t make_desc(const void *ptr, int leading,
                                              int stride) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
  uint64_t desc = (addr >> 4) & 0x3FFF;
  desc |= static_cast<uint64_t>((leading >> 4) & 0x3FFF) << 16;
  desc |= static_cast<uint64_t>((stride >> 4) & 0x3FFF) << 32;
  return desc;  // swizzle mode 0
}

// Byte offset of (row, k) in the no-swizzle descriptor layout. Must mirror
// the simulator's wgmma_gmma_{k,mn}_major_smem_addr.
template <typename T>
__device__ __forceinline__ int smem_offset(int row, int k, bool mn_major,
                                           int leading = 256) {
  if (!mn_major) {
    const int contig = 16 / static_cast<int>(sizeof(T));
    return (k / contig) * leading + row * 16 + (k % contig) * sizeof(T);
  }
  const int contig_m = 16 / static_cast<int>(sizeof(T));
  return (row / contig_m) * 256 + (row % contig_m) * sizeof(T) + (k / 8) * 128 +
         (k % 8) * 16;
}

__device__ __forceinline__ void accum_coord(int lane, int reg, int &row,
                                            int &col) {
  int col_in_tile = 2 * (lane % 4) + (reg & 1);
  row = (lane / 4) % 8 + 16 * (lane / 32) + 8 * ((reg >> 1) & 1);
  col = (reg / 4) * 8 + col_in_tile;
}

template <typename T, int K>
__device__ __forceinline__ uint32_t pack_a_reg(const T *A, int reg, int lane) {
  int tid_col = lane % 4;
  int row = (lane / 4) % 8 + 16 * (lane / 32) + 8 * (reg & 1);
  int k_block = (reg >> 1) & 1;
  if constexpr (K == 16) {
    int k0 = 2 * tid_col + 8 * k_block;
    return static_cast<uint32_t>(A[row * K + k0]) |
           (static_cast<uint32_t>(A[row * K + k0 + 1]) << 16);
  } else if constexpr (K == 8) {
    return A[row * K + tid_col + 4 * k_block];
  } else {
    int k0 = 4 * tid_col + 16 * k_block;
    uint32_t packed = 0;
    for (int b = 0; b < 4; ++b)
      packed |= static_cast<uint32_t>(A[row * K + k0 + b]) << (8 * b);
    return packed;
  }
}

template <typename Invoke, typename Storage, int N, int K, bool AFromRegs,
          bool TransA, bool TransB, bool F16Acc>
__global__ void wide_kernel(float *out, const Storage *A, const Storage *B,
                            const float *C, int32_t scale_d) {
  __shared__ __align__(128) uint8_t smem_a[kSmemBytes];
  __shared__ __align__(128) uint8_t smem_b[kSmemBytes];
  for (int i = threadIdx.x; i < kSmemBytes; i += blockDim.x) {
    smem_a[i] = 0;
    smem_b[i] = 0;
  }
  __syncthreads();
  if constexpr (!AFromRegs) {
    for (int i = threadIdx.x; i < kM * K; i += blockDim.x) {
      int row = i / K, k = i % K;
      *reinterpret_cast<Storage *>(
          smem_a + smem_offset<Storage>(row, k, TransA, kM * 16)) = A[i];
    }
  }
  for (int i = threadIdx.x; i < N * K; i += blockDim.x) {
    int col = i / K, k = i % K;
    *reinterpret_cast<Storage *>(
        smem_b + smem_offset<Storage>(col, k, TransB, N * 16)) = B[i];
  }
  __syncthreads();

  constexpr int kRegs = F16Acc ? N / 4 : N / 2;
  // Accumulator storage: float for f32, int32_t for s32, packed f16x2 in
  // uint32_t. Selected by the caller through the Invoke signature; here we
  // keep all three views in one union-free array of uint32_t and rely on
  // the Invoke constraint types matching the bit patterns.
  alignas(16) uint32_t d_bits[128];
  for (int reg = 0; reg < kRegs; ++reg) {
    int row, col;
    accum_coord(threadIdx.x, F16Acc ? (reg / 2) * 4 + (reg % 2) * 2 : reg, row,
                col);
    if constexpr (F16Acc) {
      uint16_t lo = __half_as_ushort(__float2half(C[row * N + col]));
      uint16_t hi = __half_as_ushort(__float2half(C[row * N + col + 1]));
      d_bits[reg] = lo | (static_cast<uint32_t>(hi) << 16);
    } else {
      // float and int32_t C values share the same bit-pattern slot; the
      // host passes int32 C bit-cast through the float array.
      std::memcpy(&d_bits[reg], &C[row * N + col], sizeof(float));
    }
  }
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  uint64_t desc_b = make_desc(smem_b, TransB ? 128 : N * 16, TransB ? 256 : 16);
  if constexpr (AFromRegs) {
    Invoke::call(pack_a_reg<Storage, K>(A, 0, threadIdx.x),
                 pack_a_reg<Storage, K>(A, 1, threadIdx.x),
                 pack_a_reg<Storage, K>(A, 2, threadIdx.x),
                 pack_a_reg<Storage, K>(A, 3, threadIdx.x), desc_b,
                 reinterpret_cast<typename Invoke::Acc *>(d_bits), scale_d);
  } else {
    uint64_t desc_a =
        make_desc(smem_a, TransA ? 128 : kM * 16, TransA ? 256 : 16);
    Invoke::call(desc_a, desc_b,
                 reinterpret_cast<typename Invoke::Acc *>(d_bits), scale_d);
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");

  for (int reg = 0; reg < kRegs; ++reg) {
    int row, col;
    accum_coord(threadIdx.x, F16Acc ? (reg / 2) * 4 + (reg % 2) * 2 : reg, row,
                col);
    if constexpr (F16Acc) {
      out[row * N + col] =
          __half2float(__ushort_as_half(static_cast<uint16_t>(d_bits[reg])));
      out[row * N + col + 1] = __half2float(
          __ushort_as_half(static_cast<uint16_t>(d_bits[reg] >> 16)));
    } else {
      std::memcpy(&out[row * N + col], &d_bits[reg], sizeof(float));
    }
  }
}

struct InvokeBf16RsN8 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %9, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, %8, p, %10, %11, %12;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN16 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %13, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, "
        "{%8, %9, %10, %11}, %12, p, %14, %15, %16;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN24 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %17, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11}, "
        "{%12, %13, %14, %15}, %16, p, %18, %19, %20;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN32 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %21, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15}, "
        "{%16, %17, %18, %19}, %20, p, %22, %23, %24;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN40 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %25, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19}, "
        "{%20, %21, %22, %23}, %24, p, %26, %27, %28;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN48 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %29, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23}, "
        "{%24, %25, %26, %27}, %28, p, %30, %31, %32;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN56 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %33, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27}, "
        "{%28, %29, %30, %31}, %32, p, %34, %35, %36;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN64 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31}, "
        "{%32, %33, %34, %35}, %36, p, %38, %39, %40;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN72 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %41, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35}, "
        "{%36, %37, %38, %39}, %40, p, %42, %43, %44;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN80 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %45, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39}, "
        "{%40, %41, %42, %43}, %44, p, %46, %47, %48;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN88 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %49, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43}, "
        "{%44, %45, %46, %47}, %48, p, %50, %51, %52;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN96 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %53, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47}, "
        "{%48, %49, %50, %51}, %52, p, %54, %55, %56;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN104 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %57, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51}, "
        "{%52, %53, %54, %55}, %56, p, %58, %59, %60;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN112 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %61, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55}, "
        "{%56, %57, %58, %59}, %60, p, %62, %63, %64;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),
          "+f"(d[55])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN120 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %65, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n120k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59}, "
        "{%60, %61, %62, %63}, %64, p, %66, %67, %68;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),
          "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN128 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %69, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63}, "
        "{%64, %65, %66, %67}, %68, p, %70, %71, %72;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),
          "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN136 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %73, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n136k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63, "
        "%64, %65, %66, %67}, "
        "{%68, %69, %70, %71}, %72, p, %74, %75, %76;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),
          "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
          "+f"(d[65]), "+f"(d[66]), "+f"(d[67])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN144 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %77, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63, "
        "%64, %65, %66, %67, %68, %69, %70, %71}, "
        "{%72, %73, %74, %75}, %76, p, %78, %79, %80;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),
          "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
          "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]),
          "+f"(d[70]), "+f"(d[71])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN152 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %81, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n152k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63, "
        "%64, %65, %66, %67, %68, %69, %70, %71, "
        "%72, %73, %74, %75}, "
        "{%76, %77, %78, %79}, %80, p, %82, %83, %84;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),
          "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
          "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]),
          "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]),
          "+f"(d[75])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN160 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %85, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63, "
        "%64, %65, %66, %67, %68, %69, %70, %71, "
        "%72, %73, %74, %75, %76, %77, %78, %79}, "
        "{%80, %81, %82, %83}, %84, p, %86, %87, %88;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),
          "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
          "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]),
          "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]),
          "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN168 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %89, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n168k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63, "
        "%64, %65, %66, %67, %68, %69, %70, %71, "
        "%72, %73, %74, %75, %76, %77, %78, %79, "
        "%80, %81, %82, %83}, "
        "{%84, %85, %86, %87}, %88, p, %90, %91, %92;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),
          "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
          "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]),
          "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]),
          "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
          "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN176 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %93, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63, "
        "%64, %65, %66, %67, %68, %69, %70, %71, "
        "%72, %73, %74, %75, %76, %77, %78, %79, "
        "%80, %81, %82, %83, %84, %85, %86, %87}, "
        "{%88, %89, %90, %91}, %92, p, %94, %95, %96;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),
          "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
          "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]),
          "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]),
          "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
          "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]),
          "+f"(d[85]), "+f"(d[86]), "+f"(d[87])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN184 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %97, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n184k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63, "
        "%64, %65, %66, %67, %68, %69, %70, %71, "
        "%72, %73, %74, %75, %76, %77, %78, %79, "
        "%80, %81, %82, %83, %84, %85, %86, %87, "
        "%88, %89, %90, %91}, "
        "{%92, %93, %94, %95}, %96, p, %98, %99, %100;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),
          "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
          "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]),
          "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]),
          "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
          "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]),
          "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]),
          "+f"(d[90]), "+f"(d[91])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN192 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %101, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63, "
        "%64, %65, %66, %67, %68, %69, %70, %71, "
        "%72, %73, %74, %75, %76, %77, %78, %79, "
        "%80, %81, %82, %83, %84, %85, %86, %87, "
        "%88, %89, %90, %91, %92, %93, %94, %95}, "
        "{%96, %97, %98, %99}, %100, p, %102, %103, %104;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),
          "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
          "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]),
          "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]),
          "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
          "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]),
          "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]),
          "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]),
          "+f"(d[95])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN200 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %105, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n200k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63, "
        "%64, %65, %66, %67, %68, %69, %70, %71, "
        "%72, %73, %74, %75, %76, %77, %78, %79, "
        "%80, %81, %82, %83, %84, %85, %86, %87, "
        "%88, %89, %90, %91, %92, %93, %94, %95, "
        "%96, %97, %98, %99}, "
        "{%100, %101, %102, %103}, %104, p, %106, %107, %108;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),
          "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
          "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]),
          "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]),
          "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
          "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]),
          "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]),
          "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]),
          "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN208 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %109, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n208k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63, "
        "%64, %65, %66, %67, %68, %69, %70, %71, "
        "%72, %73, %74, %75, %76, %77, %78, %79, "
        "%80, %81, %82, %83, %84, %85, %86, %87, "
        "%88, %89, %90, %91, %92, %93, %94, %95, "
        "%96, %97, %98, %99, %100, %101, %102, %103}, "
        "{%104, %105, %106, %107}, %108, p, %110, %111, %112;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),
          "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
          "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]),
          "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]),
          "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
          "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]),
          "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]),
          "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]),
          "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]),
          "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN216 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %113, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n216k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63, "
        "%64, %65, %66, %67, %68, %69, %70, %71, "
        "%72, %73, %74, %75, %76, %77, %78, %79, "
        "%80, %81, %82, %83, %84, %85, %86, %87, "
        "%88, %89, %90, %91, %92, %93, %94, %95, "
        "%96, %97, %98, %99, %100, %101, %102, %103, "
        "%104, %105, %106, %107}, "
        "{%108, %109, %110, %111}, %112, p, %114, %115, %116;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),
          "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
          "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]),
          "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]),
          "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
          "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]),
          "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]),
          "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]),
          "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]),
          "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]),
          "+f"(d[105]), "+f"(d[106]), "+f"(d[107])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN224 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %117, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63, "
        "%64, %65, %66, %67, %68, %69, %70, %71, "
        "%72, %73, %74, %75, %76, %77, %78, %79, "
        "%80, %81, %82, %83, %84, %85, %86, %87, "
        "%88, %89, %90, %91, %92, %93, %94, %95, "
        "%96, %97, %98, %99, %100, %101, %102, %103, "
        "%104, %105, %106, %107, %108, %109, %110, %111}, "
        "{%112, %113, %114, %115}, %116, p, %118, %119, %120;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),
          "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
          "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]),
          "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]),
          "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
          "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]),
          "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]),
          "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]),
          "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]),
          "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]),
          "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]),
          "+f"(d[110]), "+f"(d[111])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN232 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %121, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n232k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63, "
        "%64, %65, %66, %67, %68, %69, %70, %71, "
        "%72, %73, %74, %75, %76, %77, %78, %79, "
        "%80, %81, %82, %83, %84, %85, %86, %87, "
        "%88, %89, %90, %91, %92, %93, %94, %95, "
        "%96, %97, %98, %99, %100, %101, %102, %103, "
        "%104, %105, %106, %107, %108, %109, %110, %111, "
        "%112, %113, %114, %115}, "
        "{%116, %117, %118, %119}, %120, p, %122, %123, %124;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),
          "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
          "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]),
          "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]),
          "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
          "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]),
          "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]),
          "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]),
          "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]),
          "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]),
          "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]),
          "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]),
          "+f"(d[115])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN240 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %125, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n240k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63, "
        "%64, %65, %66, %67, %68, %69, %70, %71, "
        "%72, %73, %74, %75, %76, %77, %78, %79, "
        "%80, %81, %82, %83, %84, %85, %86, %87, "
        "%88, %89, %90, %91, %92, %93, %94, %95, "
        "%96, %97, %98, %99, %100, %101, %102, %103, "
        "%104, %105, %106, %107, %108, %109, %110, %111, "
        "%112, %113, %114, %115, %116, %117, %118, %119}, "
        "{%120, %121, %122, %123}, %124, p, %126, %127, %128;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),
          "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
          "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]),
          "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]),
          "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
          "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]),
          "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]),
          "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]),
          "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]),
          "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]),
          "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]),
          "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]),
          "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN248 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %129, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n248k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63, "
        "%64, %65, %66, %67, %68, %69, %70, %71, "
        "%72, %73, %74, %75, %76, %77, %78, %79, "
        "%80, %81, %82, %83, %84, %85, %86, %87, "
        "%88, %89, %90, %91, %92, %93, %94, %95, "
        "%96, %97, %98, %99, %100, %101, %102, %103, "
        "%104, %105, %106, %107, %108, %109, %110, %111, "
        "%112, %113, %114, %115, %116, %117, %118, %119, "
        "%120, %121, %122, %123}, "
        "{%124, %125, %126, %127}, %128, p, %130, %131, %132;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),
          "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
          "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]),
          "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]),
          "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
          "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]),
          "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]),
          "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]),
          "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]),
          "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]),
          "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]),
          "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]),
          "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),
          "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16RsN256 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %133, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63, "
        "%64, %65, %66, %67, %68, %69, %70, %71, "
        "%72, %73, %74, %75, %76, %77, %78, %79, "
        "%80, %81, %82, %83, %84, %85, %86, %87, "
        "%88, %89, %90, %91, %92, %93, %94, %95, "
        "%96, %97, %98, %99, %100, %101, %102, %103, "
        "%104, %105, %106, %107, %108, %109, %110, %111, "
        "%112, %113, %114, %115, %116, %117, %118, %119, "
        "%120, %121, %122, %123, %124, %125, %126, %127}, "
        "{%128, %129, %130, %131}, %132, p, %134, %135, %136;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),
          "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
          "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]),
          "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]),
          "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
          "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]),
          "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]),
          "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]),
          "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]),
          "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]),
          "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]),
          "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]),
          "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),
          "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]),
          "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeBf16SsTransN32 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint64_t desc_a, uint64_t desc_b,
                                              float *d, int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %18, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15}, "
        "%16, %17, p, %19, %20, %21, %22;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15])
        : "l"(desc_a), "l"(desc_b), "r"(scale_d), "n"(-1), "n"(1), "n"(1),
          "n"(1));
  }
};

struct InvokeBf16SsScaleD0N16 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint64_t desc_a, uint64_t desc_b,
                                              float *d, int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %10, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, "
        "%8, %9, p, %11, %12, %13, %14;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "l"(desc_a), "l"(desc_b), "r"(scale_d), "n"(-1), "n"(-1), "n"(0),
          "n"(0));
  }
};

struct InvokeTf32RsN8 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %9, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k8.f32.tf32.tf32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, %8, p, %10, %11;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1));
  }
};

struct InvokeTf32RsN64 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k8.f32.tf32.tf32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31}, "
        "{%32, %33, %34, %35}, %36, p, %38, %39;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d),
          "n"(-1), "n"(1));
  }
};

struct InvokeTf32RsN256 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %133, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k8.f32.tf32.tf32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63, "
        "%64, %65, %66, %67, %68, %69, %70, %71, "
        "%72, %73, %74, %75, %76, %77, %78, %79, "
        "%80, %81, %82, %83, %84, %85, %86, %87, "
        "%88, %89, %90, %91, %92, %93, %94, %95, "
        "%96, %97, %98, %99, %100, %101, %102, %103, "
        "%104, %105, %106, %107, %108, %109, %110, %111, "
        "%112, %113, %114, %115, %116, %117, %118, %119, "
        "%120, %121, %122, %123, %124, %125, %126, %127}, "
        "{%128, %129, %130, %131}, %132, p, %134, %135;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),
          "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
          "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]),
          "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]),
          "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
          "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]),
          "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]),
          "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]),
          "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]),
          "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]),
          "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]),
          "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]),
          "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),
          "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]),
          "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(1));
  }
};

struct InvokeTf32SsN32 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint64_t desc_a, uint64_t desc_b,
                                              float *d, int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %18, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k8.f32.tf32.tf32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15}, "
        "%16, %17, p, %19, %20;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15])
        : "l"(desc_a), "l"(desc_b), "r"(scale_d), "n"(-1), "n"(-1));
  }
};

struct InvokeFp8E4m3E5m2RsN8 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %9, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e5m2 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, %8, p, %10, %11;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d),
          "n"(-1), "n"(1));
  }
};

struct InvokeFp8E4m3E5m2RsN64 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e5m2 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31}, "
        "{%32, %33, %34, %35}, %36, p, %38, %39;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1));
  }
};

struct InvokeFp8E4m3E5m2RsN256 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %133, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e5m2 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63, "
        "%64, %65, %66, %67, %68, %69, %70, %71, "
        "%72, %73, %74, %75, %76, %77, %78, %79, "
        "%80, %81, %82, %83, %84, %85, %86, %87, "
        "%88, %89, %90, %91, %92, %93, %94, %95, "
        "%96, %97, %98, %99, %100, %101, %102, %103, "
        "%104, %105, %106, %107, %108, %109, %110, %111, "
        "%112, %113, %114, %115, %116, %117, %118, %119, "
        "%120, %121, %122, %123, %124, %125, %126, %127}, "
        "{%128, %129, %130, %131}, %132, p, %134, %135;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),
          "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
          "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]),
          "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]),
          "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
          "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]),
          "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]),
          "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]),
          "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]),
          "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]),
          "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]),
          "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]),
          "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),
          "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]),
          "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(1));
  }
};

struct InvokeFp8E5m2E4m3SsN32 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint64_t desc_a, uint64_t desc_b,
                                              float *d, int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %18, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k32.f32.e5m2.e4m3 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15}, "
        "%16, %17, p, %19, %20;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15])
        : "l"(desc_a), "l"(desc_b), "r"(scale_d), "n"(-1), "n"(1));
  }
};

struct InvokeS8U8RsSatN8 {
  using Acc = int32_t;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, int32_t *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %9, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k32.s32.s8.u8.satfinite "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, %8, p;\n"
        "}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d));
  }
};

struct InvokeS8U8RsSatN64 {
  using Acc = int32_t;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, int32_t *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.u8.satfinite "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31}, "
        "{%32, %33, %34, %35}, %36, p;\n"
        "}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]),
          "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]),
          "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]),
          "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]),
          "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]),
          "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]),
          "+r"(d[30]), "+r"(d[31])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d));
  }
};

struct InvokeS8U8RsSatN256 {
  using Acc = int32_t;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, int32_t *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %133, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k32.s32.s8.u8.satfinite "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63, "
        "%64, %65, %66, %67, %68, %69, %70, %71, "
        "%72, %73, %74, %75, %76, %77, %78, %79, "
        "%80, %81, %82, %83, %84, %85, %86, %87, "
        "%88, %89, %90, %91, %92, %93, %94, %95, "
        "%96, %97, %98, %99, %100, %101, %102, %103, "
        "%104, %105, %106, %107, %108, %109, %110, %111, "
        "%112, %113, %114, %115, %116, %117, %118, %119, "
        "%120, %121, %122, %123, %124, %125, %126, %127}, "
        "{%128, %129, %130, %131}, %132, p;\n"
        "}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]),
          "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]),
          "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]),
          "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]),
          "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]),
          "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]),
          "+r"(d[30]), "+r"(d[31]), "+r"(d[32]), "+r"(d[33]), "+r"(d[34]),
          "+r"(d[35]), "+r"(d[36]), "+r"(d[37]), "+r"(d[38]), "+r"(d[39]),
          "+r"(d[40]), "+r"(d[41]), "+r"(d[42]), "+r"(d[43]), "+r"(d[44]),
          "+r"(d[45]), "+r"(d[46]), "+r"(d[47]), "+r"(d[48]), "+r"(d[49]),
          "+r"(d[50]), "+r"(d[51]), "+r"(d[52]), "+r"(d[53]), "+r"(d[54]),
          "+r"(d[55]), "+r"(d[56]), "+r"(d[57]), "+r"(d[58]), "+r"(d[59]),
          "+r"(d[60]), "+r"(d[61]), "+r"(d[62]), "+r"(d[63]), "+r"(d[64]),
          "+r"(d[65]), "+r"(d[66]), "+r"(d[67]), "+r"(d[68]), "+r"(d[69]),
          "+r"(d[70]), "+r"(d[71]), "+r"(d[72]), "+r"(d[73]), "+r"(d[74]),
          "+r"(d[75]), "+r"(d[76]), "+r"(d[77]), "+r"(d[78]), "+r"(d[79]),
          "+r"(d[80]), "+r"(d[81]), "+r"(d[82]), "+r"(d[83]), "+r"(d[84]),
          "+r"(d[85]), "+r"(d[86]), "+r"(d[87]), "+r"(d[88]), "+r"(d[89]),
          "+r"(d[90]), "+r"(d[91]), "+r"(d[92]), "+r"(d[93]), "+r"(d[94]),
          "+r"(d[95]), "+r"(d[96]), "+r"(d[97]), "+r"(d[98]), "+r"(d[99]),
          "+r"(d[100]), "+r"(d[101]), "+r"(d[102]), "+r"(d[103]), "+r"(d[104]),
          "+r"(d[105]), "+r"(d[106]), "+r"(d[107]), "+r"(d[108]), "+r"(d[109]),
          "+r"(d[110]), "+r"(d[111]), "+r"(d[112]), "+r"(d[113]), "+r"(d[114]),
          "+r"(d[115]), "+r"(d[116]), "+r"(d[117]), "+r"(d[118]), "+r"(d[119]),
          "+r"(d[120]), "+r"(d[121]), "+r"(d[122]), "+r"(d[123]), "+r"(d[124]),
          "+r"(d[125]), "+r"(d[126]), "+r"(d[127])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d));
  }
};

struct InvokeU8S8SsWrapN32 {
  using Acc = int32_t;
  static __device__ __forceinline__ void call(uint64_t desc_a, uint64_t desc_b,
                                              int32_t *d, int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %18, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k32.s32.u8.s8 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15}, "
        "%16, %17, p;\n"
        "}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]),
          "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]),
          "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]),
          "+r"(d[15])
        : "l"(desc_a), "l"(desc_b), "r"(scale_d));
  }
};

struct InvokeS8S8SsSatN16 {
  using Acc = int32_t;
  static __device__ __forceinline__ void call(uint64_t desc_a, uint64_t desc_b,
                                              int32_t *d, int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %10, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k32.s32.s8.s8.satfinite "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, "
        "%8, %9, p;\n"
        "}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]),
          "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
        : "l"(desc_a), "l"(desc_b), "r"(scale_d));
  }
};

struct InvokeF16AccRsN8 {
  using Acc = uint32_t;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, uint32_t *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %7, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f16.f16.f16 "
        "{%0, %1}, "
        "{%2, %3, %4, %5}, %6, p, %8, %9, %10;\n"
        "}\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(-1), "n"(0));
  }
};

struct InvokeF16AccRsN64 {
  using Acc = uint32_t;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, uint32_t *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %21, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15}, "
        "{%16, %17, %18, %19}, %20, p, %22, %23, %24;\n"
        "}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]),
          "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]),
          "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]),
          "+r"(d[15])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d),
          "n"(-1), "n"(1), "n"(0));
  }
};

struct InvokeF16AccRsN256 {
  using Acc = uint32_t;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, uint32_t *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %69, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63}, "
        "{%64, %65, %66, %67}, %68, p, %70, %71, %72;\n"
        "}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]),
          "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]),
          "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]),
          "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]),
          "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]),
          "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]),
          "+r"(d[30]), "+r"(d[31]), "+r"(d[32]), "+r"(d[33]), "+r"(d[34]),
          "+r"(d[35]), "+r"(d[36]), "+r"(d[37]), "+r"(d[38]), "+r"(d[39]),
          "+r"(d[40]), "+r"(d[41]), "+r"(d[42]), "+r"(d[43]), "+r"(d[44]),
          "+r"(d[45]), "+r"(d[46]), "+r"(d[47]), "+r"(d[48]), "+r"(d[49]),
          "+r"(d[50]), "+r"(d[51]), "+r"(d[52]), "+r"(d[53]), "+r"(d[54]),
          "+r"(d[55]), "+r"(d[56]), "+r"(d[57]), "+r"(d[58]), "+r"(d[59]),
          "+r"(d[60]), "+r"(d[61]), "+r"(d[62]), "+r"(d[63])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(1), "n"(0));
  }
};

struct InvokeF16AccSsTransN32 {
  using Acc = uint32_t;
  static __device__ __forceinline__ void call(uint64_t desc_a, uint64_t desc_b,
                                              uint32_t *d, int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %10, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, "
        "%8, %9, p, %11, %12, %13, %14;\n"
        "}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]),
          "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
        : "l"(desc_a), "l"(desc_b), "r"(scale_d), "n"(1), "n"(-1), "n"(1),
          "n"(1));
  }
};

struct InvokeF16AccRsScaleD0N16 {
  using Acc = uint32_t;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, uint32_t *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %9, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f16.f16.f16 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, %8, p, %10, %11, %12;\n"
        "}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d), "n"(1),
          "n"(1), "n"(1));
  }
};

struct InvokeF16F32RsN256 {
  using Acc = float;
  static __device__ __forceinline__ void call(uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint64_t desc_b, float *d,
                                              int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %133, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63, "
        "%64, %65, %66, %67, %68, %69, %70, %71, "
        "%72, %73, %74, %75, %76, %77, %78, %79, "
        "%80, %81, %82, %83, %84, %85, %86, %87, "
        "%88, %89, %90, %91, %92, %93, %94, %95, "
        "%96, %97, %98, %99, %100, %101, %102, %103, "
        "%104, %105, %106, %107, %108, %109, %110, %111, "
        "%112, %113, %114, %115, %116, %117, %118, %119, "
        "%120, %121, %122, %123, %124, %125, %126, %127}, "
        "{%128, %129, %130, %131}, %132, p, %134, %135, %136;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),
          "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
          "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]),
          "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]),
          "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
          "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]),
          "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]),
          "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]),
          "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]),
          "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]),
          "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]),
          "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]),
          "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),
          "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]),
          "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d),
          "n"(-1), "n"(1), "n"(0));
  }
};

// ---- host reference ----
enum class Kind {
  kBf16,
  kF16,
  kTf32,
  kFp8AE4BE5,
  kFp8AE5BE4,
  kS8U8Sat,
  kU8S8Wrap,
  kS8S8SatBig
};

float logical_a(Kind kind, int row, int k) {
  if (kind == Kind::kU8S8Wrap) return static_cast<float>((row + k) % 6);
  if (kind == Kind::kS8U8Sat || kind == Kind::kS8S8SatBig)
    return static_cast<float>(((row * 3 + k) % 7) - 3);
  if (kind == Kind::kFp8AE4BE5 || kind == Kind::kFp8AE5BE4) {
    const float vals[8] = {-2.f, -1.f, -0.5f, 0.f, 0.5f, 1.f, 1.5f, 2.f};
    return vals[(row + 2 * k) % 8];
  }
  return static_cast<float>(((row + k) % 5) - 2);
}
float logical_b(Kind kind, int col, int k) {
  if (kind == Kind::kS8U8Sat) return static_cast<float>((col + k) % 5);
  if (kind == Kind::kU8S8Wrap || kind == Kind::kS8S8SatBig)
    return static_cast<float>(((col * 2 + k) % 7) - 3);
  if (kind == Kind::kFp8AE4BE5 || kind == Kind::kFp8AE5BE4) {
    const float vals[8] = {-2.f, -1.f, -0.5f, 0.f, 0.5f, 1.f, 1.5f, 2.f};
    return vals[(col * 3 + k) % 8];
  }
  return static_cast<float>(((col * 3 + k) % 5) - 2);
}

uint8_t fp8_encode(float v, bool e4m3) {
  // Only the exact values used above.
  struct Entry {
    float v;
    uint8_t e4;
    uint8_t e5;
  };
  const Entry table[8] = {{-2.f, 0xC0, 0xC0},  {-1.f, 0xB8, 0xBC},
                          {-0.5f, 0xB0, 0xB8}, {0.f, 0x00, 0x00},
                          {0.5f, 0x30, 0x38},  {1.f, 0x38, 0x3C},
                          {1.5f, 0x3C, 0x3E},  {2.f, 0x40, 0x40}};
  for (auto &e : table)
    if (e.v == v) return e4m3 ? e.e4 : e.e5;
  return 0;
}

template <typename Storage>
Storage encode(Kind kind, float v, bool is_a) {
  if constexpr (sizeof(Storage) == 2) {
    if (kind == Kind::kBf16) {
      uint32_t bits;
      std::memcpy(&bits, &v, 4);
      return static_cast<Storage>(bits >> 16);
    }
    return static_cast<Storage>(__half_as_ushort(__float2half(v)));
  } else if constexpr (sizeof(Storage) == 4) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    return static_cast<Storage>(bits);
  } else {
    if (kind == Kind::kFp8AE4BE5)
      return static_cast<Storage>(fp8_encode(v, is_a));
    if (kind == Kind::kFp8AE5BE4)
      return static_cast<Storage>(fp8_encode(v, !is_a));
    return static_cast<Storage>(static_cast<int8_t>(v));
  }
}

template <typename Invoke, typename Storage, int N, int K, bool AFromRegs,
          bool TransA, bool TransB, bool F16Acc>
void run_case(Kind kind, int scale_a, int scale_b, int32_t scale_d) {
  std::vector<Storage> A(kM * K), B(N * K);
  std::vector<float> C(kM * N), out(kM * N, 0.f), ref(kM * N, 0.f);
  const bool is_int = kind == Kind::kS8U8Sat || kind == Kind::kU8S8Wrap ||
                      kind == Kind::kS8S8SatBig;
  for (int r = 0; r < kM; ++r)
    for (int k = 0; k < K; ++k)
      A[r * K + k] = encode<Storage>(kind, logical_a(kind, r, k), true);
  for (int c = 0; c < N; ++c)
    for (int k = 0; k < K; ++k)
      B[c * K + k] = encode<Storage>(kind, logical_b(kind, c, k), false);
  for (int r = 0; r < kM; ++r) {
    for (int c = 0; c < N; ++c) {
      float cval;
      if (kind == Kind::kU8S8Wrap || kind == Kind::kS8S8SatBig) {
        int32_t big = INT_MAX - 10 + ((r + c) % 3);
        std::memcpy(&cval, &big, 4);
      } else if (is_int) {
        int32_t iv = ((r + c) % 5) - 2;
        std::memcpy(&cval, &iv, 4);
      } else {
        cval = static_cast<float>(((r + c) % 3) - 1);
      }
      C[r * N + c] = cval;
    }
  }
  for (int r = 0; r < kM; ++r) {
    for (int c = 0; c < N; ++c) {
      if (is_int) {
        int64_t sum = 0;
        for (int k = 0; k < K; ++k)
          sum += static_cast<int64_t>(logical_a(kind, r, k)) *
                 static_cast<int64_t>(logical_b(kind, c, k));
        int32_t cval;
        std::memcpy(&cval, &C[r * N + c], 4);
        int64_t total = sum + (scale_d ? cval : 0);
        int32_t result;
        if (kind == Kind::kU8S8Wrap) {
          result = static_cast<int32_t>(static_cast<uint32_t>(total));
        } else {
          result = total > INT_MAX   ? INT_MAX
                   : total < INT_MIN ? INT_MIN
                                     : static_cast<int32_t>(total);
        }
        std::memcpy(&ref[r * N + c], &result, 4);
      } else {
        float sum = 0.f;
        for (int k = 0; k < K; ++k)
          sum += scale_a * logical_a(kind, r, k) *
                 (scale_b * logical_b(kind, c, k));
        ref[r * N + c] = sum + (scale_d ? C[r * N + c] : 0.f);
      }
    }
  }

  Storage *d_a = nullptr, *d_b = nullptr;
  float *d_c = nullptr, *d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_a, A.size() * sizeof(Storage)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_b, B.size() * sizeof(Storage)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_c, C.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, out.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_a, A.data(), A.size() * sizeof(Storage),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_b, B.data(), B.size() * sizeof(Storage),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_c, C.data(), C.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  wide_kernel<Invoke, Storage, N, K, AFromRegs, TransA, TransB, F16Acc>
      <<<1, kThreads>>>(d_out, d_a, d_b, d_c, scale_d);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);
  cudaFree(d_out);

  for (int i = 0; i < kM * N; ++i) {
    if (is_int) {
      int32_t got, want;
      std::memcpy(&got, &out[i], 4);
      std::memcpy(&want, &ref[i], 4);
      EXPECT_EQ(got, want) << "index " << i;
    } else {
      EXPECT_NEAR(out[i], ref[i], 1e-3f) << "index " << i;
    }
  }
}

}  // namespace

// All 32 bf16 widths in one kernel launch (sequential wgmma shapes sharing
// the A registers and B descriptor) to keep simulator launch overhead low.
__global__ void bf16_all_n_kernel(float *out, const uint16_t *A,
                                  const uint16_t *B, const float *C) {
  __shared__ __align__(128) uint8_t smem_b[kSmemBytes];
  for (int i = threadIdx.x; i < kSmemBytes; i += blockDim.x) smem_b[i] = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < 256 * 16; i += blockDim.x) {
    int col = i / 16, k = i % 16;
    *reinterpret_cast<uint16_t *>(
        smem_b + smem_offset<uint16_t>(col, k, false, 256 * 16)) = B[i];
  }
  __syncthreads();
  uint64_t desc_b = make_desc(smem_b, 256 * 16, 16);
  uint32_t a0 = pack_a_reg<uint16_t, 16>(A, 0, threadIdx.x);
  uint32_t a1 = pack_a_reg<uint16_t, 16>(A, 1, threadIdx.x);
  uint32_t a2 = pack_a_reg<uint16_t, 16>(A, 2, threadIdx.x);
  uint32_t a3 = pack_a_reg<uint16_t, 16>(A, 3, threadIdx.x);
  {
    float d[4];
    for (int reg = 0; reg < 4; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN8::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 4; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(8 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[8];
    for (int reg = 0; reg < 8; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN16::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 8; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(16 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[12];
    for (int reg = 0; reg < 12; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN24::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 12; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(24 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[16];
    for (int reg = 0; reg < 16; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN32::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 16; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(32 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[20];
    for (int reg = 0; reg < 20; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN40::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 20; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(40 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[24];
    for (int reg = 0; reg < 24; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN48::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 24; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(48 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[28];
    for (int reg = 0; reg < 28; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN56::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 28; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(56 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[32];
    for (int reg = 0; reg < 32; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN64::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 32; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(64 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[36];
    for (int reg = 0; reg < 36; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN72::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 36; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(72 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[40];
    for (int reg = 0; reg < 40; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN80::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 40; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(80 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[44];
    for (int reg = 0; reg < 44; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN88::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 44; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(88 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[48];
    for (int reg = 0; reg < 48; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN96::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 48; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(96 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[52];
    for (int reg = 0; reg < 52; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN104::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 52; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(104 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[56];
    for (int reg = 0; reg < 56; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN112::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 56; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(112 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[60];
    for (int reg = 0; reg < 60; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN120::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 60; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(120 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[64];
    for (int reg = 0; reg < 64; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN128::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 64; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(128 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[68];
    for (int reg = 0; reg < 68; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN136::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 68; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(136 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[72];
    for (int reg = 0; reg < 72; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN144::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 72; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(144 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[76];
    for (int reg = 0; reg < 76; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN152::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 76; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(152 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[80];
    for (int reg = 0; reg < 80; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN160::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 80; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(160 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[84];
    for (int reg = 0; reg < 84; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN168::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 84; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(168 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[88];
    for (int reg = 0; reg < 88; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN176::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 88; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(176 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[92];
    for (int reg = 0; reg < 92; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN184::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 92; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(184 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[96];
    for (int reg = 0; reg < 96; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN192::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 96; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(192 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[100];
    for (int reg = 0; reg < 100; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN200::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 100; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(200 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[104];
    for (int reg = 0; reg < 104; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN208::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 104; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(208 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[108];
    for (int reg = 0; reg < 108; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN216::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 108; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(216 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[112];
    for (int reg = 0; reg < 112; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN224::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 112; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(224 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[116];
    for (int reg = 0; reg < 116; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN232::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 116; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(232 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[120];
    for (int reg = 0; reg < 120; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN240::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 120; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(240 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[124];
    for (int reg = 0; reg < 124; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN248::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 124; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(248 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
  {
    float d[128];
    for (int reg = 0; reg < 128; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      d[reg] = C[row * 256 + col];
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    InvokeBf16RsN256::call(a0, a1, a2, a3, desc_b, d, 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int reg = 0; reg < 128; ++reg) {
      int row, col;
      accum_coord(threadIdx.x, reg, row, col);
      out[(256 / 8 - 1) * 64 * 256 + row * 256 + col] = d[reg];
    }
  }
}

TEST(WgmmaWideN, Bf16RsAllN) {
  constexpr int kNMax = 256;
  std::vector<uint16_t> A(kM * 16), B(kNMax * 16);
  std::vector<float> C(kM * kNMax), out(32 * kM * kNMax, 0.f);
  for (int r = 0; r < kM; ++r)
    for (int k = 0; k < 16; ++k)
      A[r * 16 + k] =
          encode<uint16_t>(Kind::kBf16, logical_a(Kind::kBf16, r, k), true);
  for (int c = 0; c < kNMax; ++c)
    for (int k = 0; k < 16; ++k)
      B[c * 16 + k] =
          encode<uint16_t>(Kind::kBf16, logical_b(Kind::kBf16, c, k), false);
  for (int r = 0; r < kM; ++r)
    for (int c = 0; c < kNMax; ++c)
      C[r * kNMax + c] = static_cast<float>(((r + c) % 3) - 1);

  uint16_t *d_a = nullptr, *d_b = nullptr;
  float *d_c = nullptr, *d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_a, A.size() * sizeof(uint16_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_b, B.size() * sizeof(uint16_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_c, C.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, out.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_a, A.data(), A.size() * sizeof(uint16_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_b, B.data(), B.size() * sizeof(uint16_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_c, C.data(), C.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  bf16_all_n_kernel<<<1, kThreads>>>(d_out, d_a, d_b, d_c);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);
  cudaFree(d_out);

  // scale_a = 1, scale_b = -1, scale_d = 1 for every width.
  for (int n = 8; n <= 256; n += 8) {
    for (int r = 0; r < kM; ++r) {
      for (int c = 0; c < n; ++c) {
        float sum = 0.f;
        for (int k = 0; k < 16; ++k)
          sum -= logical_a(Kind::kBf16, r, k) * logical_b(Kind::kBf16, c, k);
        float want = sum + C[r * kNMax + c];
        float got = out[(n / 8 - 1) * kM * kNMax + r * kNMax + c];
        EXPECT_NEAR(got, want, 1e-3f) << "N=" << n << " r=" << r << " c=" << c;
      }
    }
  }
}

TEST(WgmmaWideN, Bf16SsTransN32) {
  run_case<InvokeBf16SsTransN32, uint16_t, 32, 16, false, true, true, false>(
      Kind::kBf16, -1, 1, 1);
}

TEST(WgmmaWideN, Bf16SsScaleD0N16) {
  run_case<InvokeBf16SsScaleD0N16, uint16_t, 16, 16, false, false, false,
           false>(Kind::kBf16, -1, -1, 0);
}

TEST(WgmmaWideN, Tf32RsN8) {
  run_case<InvokeTf32RsN8, uint32_t, 8, 8, true, false, false, false>(
      Kind::kTf32, 1, -1, 1);
}

TEST(WgmmaWideN, Tf32RsN64) {
  run_case<InvokeTf32RsN64, uint32_t, 64, 8, true, false, false, false>(
      Kind::kTf32, -1, 1, 1);
}

TEST(WgmmaWideN, Tf32RsN256) {
  run_case<InvokeTf32RsN256, uint32_t, 256, 8, true, false, false, false>(
      Kind::kTf32, 1, 1, 0);
}

TEST(WgmmaWideN, Tf32SsN32) {
  run_case<InvokeTf32SsN32, uint32_t, 32, 8, false, false, false, false>(
      Kind::kTf32, -1, -1, 1);
}

TEST(WgmmaWideN, Fp8E4m3E5m2RsN8) {
  run_case<InvokeFp8E4m3E5m2RsN8, uint8_t, 8, 32, true, false, false, false>(
      Kind::kFp8AE4BE5, -1, 1, 1);
}

TEST(WgmmaWideN, Fp8E4m3E5m2RsN64) {
  run_case<InvokeFp8E4m3E5m2RsN64, uint8_t, 64, 32, true, false, false, false>(
      Kind::kFp8AE4BE5, 1, -1, 1);
}

TEST(WgmmaWideN, Fp8E4m3E5m2RsN256) {
  run_case<InvokeFp8E4m3E5m2RsN256, uint8_t, 256, 32, true, false, false,
           false>(Kind::kFp8AE4BE5, 1, 1, 1);
}

TEST(WgmmaWideN, Fp8E5m2E4m3SsN32) {
  run_case<InvokeFp8E5m2E4m3SsN32, uint8_t, 32, 32, false, false, false, false>(
      Kind::kFp8AE5BE4, -1, 1, 0);
}

TEST(WgmmaWideN, S8U8RsSatN8) {
  run_case<InvokeS8U8RsSatN8, uint8_t, 8, 32, true, false, false, false>(
      Kind::kS8U8Sat, 1, 1, 1);
}

TEST(WgmmaWideN, S8U8RsSatN64) {
  run_case<InvokeS8U8RsSatN64, uint8_t, 64, 32, true, false, false, false>(
      Kind::kS8U8Sat, 1, 1, 1);
}

TEST(WgmmaWideN, S8U8RsSatN256) {
  run_case<InvokeS8U8RsSatN256, uint8_t, 256, 32, true, false, false, false>(
      Kind::kS8U8Sat, 1, 1, 1);
}

TEST(WgmmaWideN, U8S8SsWrapN32) {
  run_case<InvokeU8S8SsWrapN32, uint8_t, 32, 32, false, false, false, false>(
      Kind::kU8S8Wrap, 1, 1, 1);
}

TEST(WgmmaWideN, S8S8SsSatN16) {
  run_case<InvokeS8S8SsSatN16, uint8_t, 16, 32, false, false, false, false>(
      Kind::kS8S8SatBig, 1, 1, 1);
}

TEST(WgmmaWideN, F16AccRsN8) {
  run_case<InvokeF16AccRsN8, uint16_t, 8, 16, true, false, false, true>(
      Kind::kF16, 1, -1, 1);
}

TEST(WgmmaWideN, F16AccRsN64) {
  run_case<InvokeF16AccRsN64, uint16_t, 64, 16, true, false, false, true>(
      Kind::kF16, -1, 1, 1);
}

TEST(WgmmaWideN, F16AccRsN256) {
  run_case<InvokeF16AccRsN256, uint16_t, 256, 16, true, false, false, true>(
      Kind::kF16, 1, 1, 1);
}

TEST(WgmmaWideN, F16AccSsTransN32) {
  run_case<InvokeF16AccSsTransN32, uint16_t, 32, 16, false, true, true, true>(
      Kind::kF16, 1, -1, 1);
}

TEST(WgmmaWideN, F16AccRsScaleD0N16) {
  run_case<InvokeF16AccRsScaleD0N16, uint16_t, 16, 16, true, false, true, true>(
      Kind::kF16, 1, 1, 0);
}

TEST(WgmmaWideN, F16F32RsN256) {
  run_case<InvokeF16F32RsN256, uint16_t, 256, 16, true, false, false, false>(
      Kind::kF16, -1, 1, 1);
}
