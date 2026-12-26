// Copyright (c) 2025 University of British Columbia
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// Redistributions of source code must retain the above copyright notice, this
// list of conditions and the following disclaimer.
// Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution. Neither the name of
// The University of British Columbia nor the names of its contributors may be
// used to endorse or promote products derived from this software without
// specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#include "mma_trace.h"
#include "tensor_mma.h"

#include <cmath>
#include <cstdint>
#include <cstdio>

#include "../../../../libcuda/gpgpu_context.h"
#include "../../../abstract_hardware_model.h"
#include "../../../cuda-sim/half.hpp"
#include "../../../cuda-sim/ptx_ir.h"

namespace flash_gpgpu_sim {

// Convert an FP8 E4M3 element to float32. E4M3 has no infinity encoding:
// exponent 15 with mantissa 7 is NaN, and the remaining exponent-15 values
// are finite (up to 448).
float mma_e4m3_to_f32(uint8_t bits) {
  const int sign = (bits >> 7) & 0x1;
  const int exp = (bits >> 3) & 0xF;
  const int mant = bits & 0x7;

  float value;
  if (exp == 0) {
    value = mant == 0 ? 0.0f : std::ldexp(static_cast<float>(mant) / 8.0f, -6);
  } else if (exp == 0xF && mant == 0x7) {
    value = NAN;
  } else {
    value = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
  }
  return sign ? -value : value;
}

// Convert an FP8 E5M2 element to float32. E5M2 follows the usual IEEE-style
// encoding: exponent 31 with mantissa 0 is infinity, otherwise NaN.
float mma_e5m2_to_f32(uint8_t bits) {
  const int sign = (bits >> 7) & 0x1;
  const int exp = (bits >> 2) & 0x1F;
  const int mant = bits & 0x3;

  float value;
  if (exp == 0) {
    value = mant == 0 ? 0.0f : std::ldexp(static_cast<float>(mant) / 4.0f, -14);
  } else if (exp == 0x1F) {
    value = mant == 0 ? INFINITY : NAN;
  } else {
    value = std::ldexp(1.0f + static_cast<float>(mant) / 4.0f, exp - 15);
  }
  return sign ? -value : value;
}

namespace {

float fp8_to_f32(uint8_t bits, bool is_e4m3) {
  return is_e4m3 ? mma_e4m3_to_f32(bits) : mma_e5m2_to_f32(bits);
}

uint8_t packed_u8(const ptx_reg_t &reg, int byte_index) {
  return static_cast<uint8_t>((reg.u32 >> (byte_index * 8)) & 0xFFu);
}

} // namespace

// FP8 (E4M3/E5M2) floating-point MMA implementation for the PTX forms
//   mma.sync.aligned.m16n8k16.row.col.dtype.f8type.f8type.ctype
//   mma.sync.aligned.m16n8k32.row.col.dtype.f8type.f8type.ctype
// where each f8type is independently .e4m3 or .e5m2 and dtype/ctype are
// both .f16 or both .f32.
//
// Fragment distribution (PTX ISA, "Matrix Fragments for mma.m16n8k16 with
// integer type" and "Matrix Fragments for mma.m16n8k32"), with
// groupID = lane_id >> 2 and threadID_in_group = lane_id % 4:
//
//   A (row-major), elements a[i] packed low-to-high in .b32 registers:
//     K=16 (2 registers, i in [0,8)):
//       row = groupID if i < 4, else groupID + 8
//       col = threadID_in_group * 4 + (i & 0x3)
//     K=32 (4 registers, i in [0,16)):
//       row = groupID if i < 4 or 8 <= i < 12, else groupID + 8
//       col = threadID_in_group * 4 + (i & 0x3) + (i >= 8 ? 16 : 0)
//   B (column-major), elements b[i] packed low-to-high in .b32 registers:
//     K=16 (1 register, i in [0,4)) / K=32 (2 registers, i in [0,8)):
//       row = threadID_in_group * 4 + (i & 0x3) + (i >= 4 ? 16 : 0)
//       col = groupID
//   C/D accumulator, elements c[i] for i in [0,4):
//       row = groupID if i < 2, else groupID + 8
//       col = threadID_in_group * 2 + (i & 0x1)
//     .f32 uses four .f32 registers; .f16 packs c[0],c[1] into the low and
//     high halves of the first .b32 register and c[2],c[3] into the second.
void tensor_mma_fp8_impl(const ptx_instruction *pI, core_t *core,
                         warp_inst_t inst, int M, int N, int K, bool a_is_e4m3,
                         bool b_is_e4m3, bool acc_is_f16, unsigned tid,
                         const operand_info &dst) {
  float A_mat[M * K];
  float B_mat[N * K]; // B stored transposed: B_mat[col * K + k]
  float C_mat[M * N];
  float D_mat[M * N];

  for (int i = 0; i < M * K; i++)
    A_mat[i] = 0.0f;
  for (int i = 0; i < N * K; i++)
    B_mat[i] = 0.0f;
  for (int i = 0; i < M * N; i++)
    C_mat[i] = 0.0f;

  MMA_TRACE(core, inst, {
    mma_trace.append("GPGPU-Sim: tensor_mma_fp8_impl M=%d N=%d K=%d "
                     "a_is_e4m3=%d b_is_e4m3=%d acc_is_f16=%d\n",
                     M, N, K, a_is_e4m3, b_is_e4m3, acc_is_f16);
  });

  const operand_info &src_a = pI->operand_lookup(1);
  const operand_info &src_b = pI->operand_lookup(2);
  const operand_info &src_c = pI->operand_lookup(3);

  const int a_regs = K / 8;  // K=16: 2, K=32: 4
  const int b_regs = K / 16; // K=16: 1, K=32: 2

  for (unsigned thrd = 0; thrd < core->get_warp_size(); thrd++) {
    ptx_thread_info *thread = core->get_thread_info()[tid + thrd];
    const unsigned groupID = thrd >> 2;
    const unsigned threadID_in_group = thrd % 4;

    ptx_reg_t a_frag[4];
    thread->get_vector_operand_values(src_a, a_frag, a_regs);
    for (int i = 0; i < a_regs * 4; i++) {
      int row;
      int col = threadID_in_group * 4 + (i & 0x3);
      if (K == 16) {
        row = (i < 4) ? groupID : groupID + 8;
      } else {
        row = (i < 4 || (i >= 8 && i < 12)) ? groupID : groupID + 8;
        if (i >= 8)
          col += 16;
      }
      A_mat[row * K + col] =
          fp8_to_f32(packed_u8(a_frag[i / 4], i % 4), a_is_e4m3);
    }

    ptx_reg_t b_frag[2];
    thread->get_vector_operand_values(src_b, b_frag, b_regs);
    for (int i = 0; i < b_regs * 4; i++) {
      int row = threadID_in_group * 4 + (i & 0x3) + (i >= 4 ? 16 : 0);
      B_mat[groupID * K + row] =
          fp8_to_f32(packed_u8(b_frag[i / 4], i % 4), b_is_e4m3);
    }

    float c_vals[4];
    if (acc_is_f16) {
      ptx_reg_t c_frag[2];
      thread->get_vector_operand_values(src_c, c_frag, 2);
      for (int i = 0; i < 4; i++) {
        uint16_t half_bits = static_cast<uint16_t>(
            (c_frag[i / 2].u32 >> ((i % 2) * 16)) & 0xFFFFu);
        c_vals[i] = half_float::detail::half2float<float>(half_bits);
      }
    } else {
      ptx_reg_t c_frag[4];
      thread->get_vector_operand_values(src_c, c_frag, 4);
      for (int i = 0; i < 4; i++)
        c_vals[i] = c_frag[i].f32;
    }
    for (int i = 0; i < 4; i++) {
      int row = (i < 2) ? groupID : groupID + 8;
      int col = threadID_in_group * 2 + (i & 0x1);
      C_mat[row * N + col] = c_vals[i];
    }
  }

  for (int m = 0; m < M; m++) {
    for (int n = 0; n < N; n++) {
      float sum = 0.0f;
      for (int k = 0; k < K; k++)
        sum += A_mat[m * K + k] * B_mat[n * K + k];
      D_mat[m * N + n] = sum + C_mat[m * N + n];
    }
  }

  for (unsigned thrd = 0; thrd < core->get_warp_size(); thrd++) {
    ptx_thread_info *thread = core->get_thread_info()[tid + thrd];
    const unsigned groupID = thrd >> 2;
    const unsigned threadID_in_group = thrd % 4;

    float d_vals[4];
    for (int i = 0; i < 4; i++) {
      int row = (i < 2) ? groupID : groupID + 8;
      int col = threadID_in_group * 2 + (i & 0x1);
      d_vals[i] = D_mat[row * N + col];
    }

    if (acc_is_f16) {
      ptx_reg_t d_regs[2] = {};
      for (int i = 0; i < 2; i++) {
        uint16_t lo = half_float::detail::float2half<std::round_to_nearest>(
            d_vals[i * 2]);
        uint16_t hi = half_float::detail::float2half<std::round_to_nearest>(
            d_vals[i * 2 + 1]);
        d_regs[i].u32 =
            static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
      }
      ptx_reg_t zero;
      zero.u64 = 0;
      thread->set_vector_operand_values(dst, d_regs[0], d_regs[1], zero, zero);
    } else {
      ptx_reg_t d_regs[4] = {};
      for (int i = 0; i < 4; i++)
        d_regs[i].f32 = d_vals[i];
      thread->set_vector_operand_values(dst, d_regs[0], d_regs[1], d_regs[2],
                                        d_regs[3]);
    }
  }

  MMA_TRACE(core, inst, {
    mma_trace.append("GPGPU-Sim: tensor_mma_fp8_impl completed for "
                     "M%dN%dK%d\n",
                     M, N, K);
  });
}

} // namespace flash_gpgpu_sim
