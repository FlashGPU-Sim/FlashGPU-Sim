#include "tensor_wgmma.h"

#include <cstdint>
#include <cstring>

#include "../../../abstract_hardware_model.h"
#include "../../../cuda-sim/ptx_ir.h"
#include "../mma/tensor_mma.h"

class ptx_recognizer;
typedef void *yyscan_t;
#include "../../../trace.h"
#include "ptx.tab.h"

namespace flash_gpgpu_sim {

namespace {

float bits_to_f32(uint32_t bits) {
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

} // namespace

void wgmma_m64nXk8_tf32_impl(const ptx_instruction *pI, core_t *core,
                             warp_inst_t &inst) {
  constexpr int M = 64;
  constexpr int K = 8;
  const int N = pI->get_wgmma_shape_n();

  const operand_info &dst = pI->operand_lookup(0);
  const operand_info &src_a = pI->operand_lookup(1);
  const operand_info &src_b_desc = pI->operand_lookup(2);
  wgmma_require(dst.is_vector() &&
                    dst.get_vect_nelem() == static_cast<unsigned>(N / 2),
                "tf32 accumulator register count must be N/2");

  float A_mat[M * K];
  float B_mat[256 * K];
  for (int i = 0; i < M * K; ++i)
    A_mat[i] = 0.0f;
  for (int i = 0; i < N * K; ++i)
    B_mat[i] = 0.0f;

  unsigned thread_count = wgmma_thread_count(core, inst);
  ptx_thread_info *representative_thread = wgmma_thread(core, inst, 0);
  // tf32 has imm-scale-a/b but no transpose immediates (K-major only).
  const wgmma_imm_operands_t imm =
      wgmma_parse_imm_operands(pI, core, inst, /*has_scale=*/true,
                               /*has_trans=*/false);

  ptx_reg_t b_desc_reg = representative_thread->get_operand_value(
      src_b_desc, src_b_desc, U64_TYPE, representative_thread, 0);
  uint64_t b_desc = static_cast<uint64_t>(b_desc_reg.u64);

  for (int col = 0; col < N; ++col) {
    for (int k = 0; k < K; ++k) {
      uint32_t b_bits = 0;
      unsigned b_smem_addr =
          wgmma_gmma_k_major_smem_addr(b_desc, col, k, sizeof(uint32_t), K);
      representative_thread->m_shared_mem->read(b_smem_addr, sizeof(b_bits),
                                                &b_bits);
      B_mat[col * K + k] = imm.scale_b * mma_tf32_round(bits_to_f32(b_bits));
    }
  }

  if (imm.a_from_register) {
    wgmma_require(src_a.get_vect_nelem() == 4,
                  "register A operand must hold 4 tf32 registers");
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
        int k = tid_mma_col + 4 * reg_k_block;

        A_mat[row * K + k] =
            imm.scale_a * mma_tf32_round(bits_to_f32(a_regs[reg].u32));
      }
    }
  } else {
    ptx_reg_t a_desc_reg = representative_thread->get_operand_value(
        src_a, src_a, U64_TYPE, representative_thread, 0);
    uint64_t a_desc = static_cast<uint64_t>(a_desc_reg.u64);
    for (int row = 0; row < M; ++row) {
      for (int k = 0; k < K; ++k) {
        uint32_t a_bits = 0;
        unsigned a_smem_addr =
            wgmma_gmma_k_major_smem_addr(a_desc, row, k, sizeof(uint32_t), K);
        representative_thread->m_shared_mem->read(a_smem_addr, sizeof(a_bits),
                                                  &a_bits);
        A_mat[row * K + k] = imm.scale_a * mma_tf32_round(bits_to_f32(a_bits));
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
