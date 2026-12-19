#include "tensor_wgmma.h"

#include <cmath>
#include <cstdint>

#include "../../../abstract_hardware_model.h"
#include "../../../cuda-sim/ptx_ir.h"

class ptx_recognizer;
typedef void *yyscan_t;
#include "../../../trace.h"
#include "ptx.tab.h"

namespace flash_gpgpu_sim {

namespace {

uint8_t packed_u8(const ptx_reg_t &reg, int byte_index) {
  return static_cast<uint8_t>((reg.u32 >> (byte_index * 8)) & 0xFFu);
}

float e4m3_to_f32(uint8_t bits) {
  const int sign = (bits >> 7) & 0x1;
  const int exp = (bits >> 3) & 0xF;
  const int mant = bits & 0x7;

  float value = 0.0f;
  if (exp == 0) {
    value = mant == 0 ? 0.0f : std::ldexp(static_cast<float>(mant) / 8.0f, -6);
  } else if (exp == 0xF && mant == 0x7) {
    value = NAN;
  } else {
    value = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
  }

  return sign ? -value : value;
}

float e5m2_to_f32(uint8_t bits) {
  const int sign = (bits >> 7) & 0x1;
  const int exp = (bits >> 2) & 0x1F;
  const int mant = bits & 0x3;

  float value = 0.0f;
  if (exp == 0) {
    value = mant == 0 ? 0.0f : std::ldexp(static_cast<float>(mant) / 4.0f, -14);
  } else if (exp == 0x1F) {
    value = mant == 0 ? INFINITY : NAN;
  } else {
    value = std::ldexp(1.0f + static_cast<float>(mant) / 4.0f, exp - 15);
  }

  return sign ? -value : value;
}

float fp8_to_f32(uint8_t bits, bool is_e4m3) {
  return is_e4m3 ? e4m3_to_f32(bits) : e5m2_to_f32(bits);
}

} // namespace

void wgmma_m64nXk32_fp8_impl(const ptx_instruction *pI, core_t *core,
                             warp_inst_t &inst, bool a_is_e4m3,
                             bool b_is_e4m3) {
  constexpr int M = 64;
  constexpr int K = 32;
  const int N = pI->get_wgmma_shape_n();

  const operand_info &dst = pI->operand_lookup(0);
  const operand_info &src_a = pI->operand_lookup(1);
  const operand_info &src_b_desc = pI->operand_lookup(2);
  wgmma_require(dst.is_vector() &&
                    dst.get_vect_nelem() == static_cast<unsigned>(N / 2),
                "fp8 accumulator register count must be N/2");

  float A_mat[M * K];
  float B_mat[256 * K];
  for (int i = 0; i < M * K; ++i)
    A_mat[i] = 0.0f;
  for (int i = 0; i < N * K; ++i)
    B_mat[i] = 0.0f;

  unsigned thread_count = wgmma_thread_count(core, inst);
  ptx_thread_info *representative_thread = wgmma_thread(core, inst, 0);
  // fp8 has imm-scale-a/b but no transpose immediates (K-major only).
  const wgmma_imm_operands_t imm =
      wgmma_parse_imm_operands(pI, core, inst, /*has_scale=*/true,
                               /*has_trans=*/false);

  ptx_reg_t b_desc_reg = representative_thread->get_operand_value(
      src_b_desc, src_b_desc, U64_TYPE, representative_thread, 0);
  uint64_t b_desc = static_cast<uint64_t>(b_desc_reg.u64);

  for (int col = 0; col < N; ++col) {
    for (int k = 0; k < K; ++k) {
      uint8_t b_bits = 0;
      unsigned b_smem_addr =
          wgmma_gmma_k_major_smem_addr(b_desc, col, k, sizeof(uint8_t), K);
      representative_thread->m_shared_mem->read(b_smem_addr, sizeof(b_bits),
                                                &b_bits);
      B_mat[col * K + k] = imm.scale_b * fp8_to_f32(b_bits, b_is_e4m3);
    }
  }

  if (imm.a_from_register) {
    wgmma_require(src_a.get_vect_nelem() == 4,
                  "register A operand must hold 4 packed fp8x4 registers");
    for (unsigned thrd = 0; thrd < thread_count; ++thrd) {
      ptx_thread_info *thread = wgmma_thread(core, inst, thrd);
      unsigned lane = wgmma_lane(thread);
      int tid_mma_col = lane % 4;
      int tid_row = (lane / 4) % 8;
      int tid_m_block = lane / 32;

      ptx_reg_t a_regs[4];
      thread->get_vector_operand_values(src_a, a_regs, 4);

      for (int reg = 0; reg < 4; ++reg) {
        int reg_row_block = reg & 0x1;
        int reg_k_block = (reg >> 1) & 0x1;
        int row = tid_row + 16 * tid_m_block + 8 * reg_row_block;
        int k0 = 4 * tid_mma_col + 16 * reg_k_block;

        for (int byte = 0; byte < 4; ++byte)
          A_mat[row * K + k0 + byte] =
              imm.scale_a * fp8_to_f32(packed_u8(a_regs[reg], byte), a_is_e4m3);
      }
    }
  } else {
    ptx_reg_t a_desc_reg = representative_thread->get_operand_value(
        src_a, src_a, U64_TYPE, representative_thread, 0);
    uint64_t a_desc = static_cast<uint64_t>(a_desc_reg.u64);
    for (int row = 0; row < M; ++row) {
      for (int k = 0; k < K; ++k) {
        uint8_t a_bits = 0;
        unsigned a_smem_addr =
            wgmma_gmma_k_major_smem_addr(a_desc, row, k, sizeof(uint8_t), K);
        representative_thread->m_shared_mem->read(a_smem_addr, sizeof(a_bits),
                                                  &a_bits);
        A_mat[row * K + k] = imm.scale_a * fp8_to_f32(a_bits, a_is_e4m3);
      }
    }
  }

  for (unsigned thrd = 0; thrd < thread_count; ++thrd) {
    ptx_thread_info *thread = wgmma_thread(core, inst, thrd);
    unsigned lane = wgmma_lane(thread);
    bool include_c = wgmma_include_accumulator(pI, thread);

    for (unsigned reg = 0; reg < dst.get_vect_nelem(); ++reg) {
      int row = 0;
      int col = 0;
      wgmma_m64nX_accumulator_coord(lane, static_cast<int>(reg), row, col);

      float product = 0.0f;
      for (int k = 0; k < K; ++k)
        product += A_mat[row * K + k] * B_mat[col * K + k];

      ptx_reg_t d_reg;
      d_reg.f32 = product +
                  (include_c ? thread->get_reg(dst.vec_symbol(reg)).f32 : 0.0f);
      thread->set_reg(dst.vec_symbol(reg), d_reg);
    }
  }
}

} // namespace flash_gpgpu_sim
