#include "tensor_wgmma.h"

#include <cassert>
#include <cstdint>

#include "../../../abstract_hardware_model.h"
#include "../../../cuda-sim/ptx_ir.h"
#include "../mma/tensor_mma.h"

class ptx_recognizer;
typedef void *yyscan_t;
#include "../../../trace.h"
#include "ptx.tab.h"

namespace flash_gpgpu_sim {

namespace {

uint16_t packed_f16(const ptx_reg_t &reg, int half_index) {
  if (half_index == 0)
    return static_cast<uint16_t>(reg.u32 & 0xFFFFu);
  return static_cast<uint16_t>((reg.u32 >> 16) & 0xFFFFu);
}

} // namespace

void wgmma_m64nXk16_f16_impl(const ptx_instruction *pI, core_t *core,
                             warp_inst_t &inst, bool f16_accumulator) {
  constexpr int M = 64;
  constexpr int K = 16;

  const operand_info &dst = pI->operand_lookup(0);
  const operand_info &src_a = pI->operand_lookup(1);
  const operand_info &src_b_desc = pI->operand_lookup(2);
  int N = pI->get_wgmma_shape_n();
  // f32 accumulator: N/2 registers. f16 accumulator: N/4 f16x2 registers,
  // each packing the (col, col+1) pair of one m64n8 fragment row.
  wgmma_require(dst.is_vector() &&
                    dst.get_vect_nelem() ==
                        static_cast<unsigned>(f16_accumulator ? N / 4 : N / 2),
                "f16 accumulator register count must be N/2 (f32) or "
                "N/4 (f16x2)");

  float A_mat[M * K];
  float B_mat[256 * K];
  for (int i = 0; i < M * K; ++i)
    A_mat[i] = 0.0f;
  for (int i = 0; i < N * K; ++i)
    B_mat[i] = 0.0f;

  unsigned thread_count = wgmma_thread_count(core, inst);
  ptx_thread_info *representative_thread = wgmma_thread(core, inst, 0);
  const wgmma_imm_operands_t imm =
      wgmma_parse_imm_operands(pI, core, inst, /*has_scale=*/true,
                               /*has_trans=*/true);
  const bool a_from_register = imm.a_from_register;
  const int scale_a = imm.scale_a;
  const int scale_b = imm.scale_b;
  const int major_a = imm.major_a;
  const int major_b = imm.major_b;

  ptx_reg_t b_desc_reg = representative_thread->get_operand_value(
      src_b_desc, src_b_desc, U64_TYPE, representative_thread, 0);
  uint64_t b_desc = static_cast<uint64_t>(b_desc_reg.u64);

  for (int col = 0; col < N; ++col) {
    for (int k = 0; k < K; ++k) {
      uint16_t b_bits = 0;
      unsigned b_smem_addr =
          major_b == 0
              ? wgmma_gmma_k_major_smem_addr(b_desc, col, k, sizeof(uint16_t),
                                             K)
              : wgmma_gmma_mn_major_smem_addr(b_desc, col, k, sizeof(uint16_t));
      representative_thread->m_shared_mem->read(b_smem_addr, sizeof(b_bits),
                                                &b_bits);
      B_mat[col * K + k] = scale_b * mma_f16_to_f32(b_bits);
    }
  }

  if (a_from_register) {
    wgmma_require(src_a.get_vect_nelem() == 4,
                  "register A operand must hold 4 packed f16x2 registers");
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
        int k0 = 2 * tid_mma_col + 8 * reg_k_block;

        A_mat[row * K + k0] =
            scale_a * mma_f16_to_f32(packed_f16(a_regs[reg], 0));
        A_mat[row * K + k0 + 1] =
            scale_a * mma_f16_to_f32(packed_f16(a_regs[reg], 1));
      }
    }
  } else {
    ptx_reg_t a_desc_reg = representative_thread->get_operand_value(
        src_a, src_a, U64_TYPE, representative_thread, 0);
    uint64_t a_desc = static_cast<uint64_t>(a_desc_reg.u64);
    for (int row = 0; row < M; ++row) {
      for (int k = 0; k < K; ++k) {
        uint16_t a_bits = 0;
        unsigned a_smem_addr =
            major_a == 0 ? wgmma_gmma_k_major_smem_addr(a_desc, row, k,
                                                        sizeof(uint16_t), K)
                         : wgmma_gmma_mn_major_smem_addr(a_desc, row, k,
                                                         sizeof(uint16_t));
        representative_thread->m_shared_mem->read(a_smem_addr, sizeof(a_bits),
                                                  &a_bits);
        A_mat[row * K + k] = scale_a * mma_f16_to_f32(a_bits);
      }
    }
  }

  for (unsigned thrd = 0; thrd < thread_count; ++thrd) {
    ptx_thread_info *thread = wgmma_thread(core, inst, thrd);
    unsigned lane = wgmma_lane(thread);
    bool include_c = wgmma_include_accumulator(pI, thread);

    if (!f16_accumulator) {
      for (unsigned reg = 0; reg < dst.get_vect_nelem(); ++reg) {
        int row = 0;
        int col = 0;
        wgmma_m64nX_accumulator_coord(lane, static_cast<int>(reg), row, col);

        float product = 0.0f;
        for (int k = 0; k < K; ++k)
          product += A_mat[row * K + k] * B_mat[col * K + k];

        ptx_reg_t d_reg;
        d_reg.f32 =
            product +
            (include_c ? thread->get_reg(dst.vec_symbol(reg)).f32 : 0.0f);
        thread->set_reg(dst.vec_symbol(reg), d_reg);
      }
    } else {
      // Each destination register packs two adjacent columns of the same
      // fragment row: low half = even column, high half = odd column.
      for (unsigned reg = 0; reg < dst.get_vect_nelem(); ++reg) {
        ptx_reg_t c_reg = thread->get_reg(dst.vec_symbol(reg));
        uint32_t packed = 0;
        for (int half = 0; half < 2; ++half) {
          int row = 0;
          int col = 0;
          wgmma_m64nX_accumulator_coord(
              lane, static_cast<int>((reg / 2) * 4 + (reg % 2) * 2 + half), row,
              col);

          float product = 0.0f;
          for (int k = 0; k < K; ++k)
            product += A_mat[row * K + k] * B_mat[col * K + k];

          float c_value =
              include_c ? mma_f16_to_f32(packed_f16(c_reg, half)) : 0.0f;
          packed |= static_cast<uint32_t>(mma_f32_to_f16(product + c_value))
                    << (half * 16);
        }
        ptx_reg_t d_reg;
        d_reg.u32 = packed;
        thread->set_reg(dst.vec_symbol(reg), d_reg);
      }
    }
  }
}

} // namespace flash_gpgpu_sim
