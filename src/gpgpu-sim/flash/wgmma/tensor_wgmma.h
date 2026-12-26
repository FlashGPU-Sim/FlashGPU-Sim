// Copyright (c) 2026 University of British Columbia
// All rights reserved.

#ifndef FLASH_GPGPU_SIM_TENSOR_WGMMA_H
#define FLASH_GPGPU_SIM_TENSOR_WGMMA_H

#include <cstdint>
#include <memory>

class ptx_instruction;
class ptx_thread_info;
class core_t;
class barrier_set_t;
class shader_core_config;
struct warp_inst_t;

namespace flash_gpgpu_sim {

// WGMMA instruction decoding and register-file traffic estimation.
int wgmma_opcode(const warp_inst_t *inst);
bool is_wgmma_mma_async_opcode(int opcode);
bool is_wgmma_async_group_control_opcode(int opcode);
bool is_wgmma_warpgroup_opcode(int opcode);
unsigned wgmma_wait_group_num_from_inst(const warp_inst_t *inst);
unsigned long long
wgmma_collector_token_bytes_from_inst(const warp_inst_t *inst,
                                      const shader_core_config *config);
// Opt-in, bounded diagnostic only; cycles are cumulative SM/core cycles.
void trace_wgmma_lifecycle(const char *event, unsigned uid, unsigned sid,
                           unsigned long long cycle, unsigned compute = 0,
                           unsigned tail = 0);

// WGMMA functional entry and data-type dispatch.
void tensor_wgmma_impl(const ptx_instruction *pI, core_t *core,
                       warp_inst_t &inst);
void wgmma_m64nXk16_f16_impl(const ptx_instruction *pI, core_t *core,
                             warp_inst_t &inst, bool f16_accumulator);
void wgmma_m64nXk16_bf16_impl(const ptx_instruction *pI, core_t *core,
                              warp_inst_t &inst);
void wgmma_m64nXk8_tf32_impl(const ptx_instruction *pI, core_t *core,
                             warp_inst_t &inst);
void wgmma_m64nXk32_fp8_impl(const ptx_instruction *pI, core_t *core,
                             warp_inst_t &inst, bool a_is_e4m3, bool b_is_e4m3);
void wgmma_m64nXk32_int8_impl(const ptx_instruction *pI, core_t *core,
                              warp_inst_t &inst, bool a_is_signed,
                              bool b_is_signed);
void wgmma_m64n8k256_b1_impl(const ptx_instruction *pI, core_t *core,
                             warp_inst_t &inst);

// Shared WGMMA fragment helpers used by data-type-specific implementations.
unsigned wgmma_thread_count(core_t *core, const warp_inst_t &inst);
ptx_thread_info *wgmma_thread(core_t *core, const warp_inst_t &inst,
                              unsigned thread_idx);
unsigned wgmma_lane(const ptx_thread_info *thread);
uint64_t wgmma_gmma_desc_base(uint64_t desc);
uint64_t wgmma_gmma_desc_leading_byte_offset(uint64_t desc);
uint64_t wgmma_gmma_desc_stride_byte_offset(uint64_t desc);
unsigned wgmma_gmma_k_major_smem_addr(uint64_t desc, int col, int k,
                                      unsigned element_size,
                                      unsigned default_contiguous_k);
unsigned wgmma_gmma_mn_major_smem_addr(uint64_t desc, int row, int k,
                                       unsigned element_size);
void wgmma_m64n8_accumulator_coord(unsigned lane, int reg, int &row, int &col);
// Wide-N accumulator coordinate: registers repeat the m64n8 fragment every
// 8 columns (4 f32/s32 registers per column group).
void wgmma_m64nX_accumulator_coord(unsigned lane, int reg, int &row, int &col);

// Immediate operands trailing scale-d. Floating-point variants carry
// imm-scale-a/imm-scale-b (+/-1); only f16/bf16 carry imm-trans-a/b, and
// imm-trans-a is present only when A comes from a descriptor. Integer
// variants carry neither (only the optional .satfinite modifier).
struct wgmma_imm_operands_t {
  bool a_from_register = false;
  int scale_a = 1;
  int scale_b = 1;
  int major_a = 0; // 0 = K-major, 1 = MN-major (transposed)
  int major_b = 0;
};
wgmma_imm_operands_t wgmma_parse_imm_operands(const ptx_instruction *pI,
                                              core_t *core, warp_inst_t &inst,
                                              bool has_scale, bool has_trans);
// scale-d predicate (operand 3): true means D = A*B + D.
bool wgmma_include_accumulator(const ptx_instruction *pI,
                               ptx_thread_info *thread);
// Abort with a diagnostic when a decoded shape/operand tuple is malformed,
// rather than silently leaving the accumulator untouched.
void wgmma_require(bool condition, const char *what);

// WGMMA opcode hooks. These are wired through OP_W_DEF because WGMMA is a
// warpgroup instruction and must receive the active warp instance.
void wgmma_mma_async_impl(const ptx_instruction *pI, core_t *core,
                          warp_inst_t &inst);
void wgmma_mma_async_sp_impl(const ptx_instruction *pI, core_t *core,
                             warp_inst_t &inst);
void wgmma_fence_impl(const ptx_instruction *pI, core_t *core,
                      warp_inst_t &inst);
void wgmma_commit_group_impl(const ptx_instruction *pI, core_t *core,
                             warp_inst_t &inst);
void wgmma_wait_group_impl(const ptx_instruction *pI, core_t *core,
                           warp_inst_t &inst);
void setmaxnreg_impl(const ptx_instruction *pI, core_t *core,
                     warp_inst_t &inst);

class wgmma_unit_t {
public:
  wgmma_unit_t(barrier_set_t *barriers, const shader_core_config *config);
  ~wgmma_unit_t();

  bool issue_chain_ready(const warp_inst_t *inst,
                         unsigned long long cycle) const;
  bool admission_queue_ready(unsigned cta_id, unsigned warpgroup_id,
                             const warp_inst_t *inst) const;
  bool accumulator_queue_ready(unsigned cta_id, unsigned warpgroup_id,
                               const warp_inst_t *inst) const;
  void record_issue_chain(const warp_inst_t *inst, unsigned long long cycle);
  void add_op(unsigned cta_id, unsigned warpgroup_id, unsigned op_uid,
              unsigned compute_latency, unsigned completion_tail_latency,
              unsigned long long rf_traffic_tokens,
              int accumulator_base_register,
              unsigned accumulator_bytes_per_thread);
  bool stalls_result_dispatch(unsigned long long cycle, unsigned scheduler_id,
                              unsigned pressure_percent = 100);
  unsigned long long drain_rf_traffic(unsigned long long bytes);
  unsigned long long rf_traffic_backlog() const;
  void commit_group(unsigned cta_id, unsigned warpgroup_id);
  void wait_group(unsigned cta_id, unsigned warpgroup_id,
                  unsigned max_pending_groups, const unsigned *warp_ids,
                  unsigned count);
  void cycle(unsigned sid, unsigned long long cycle);
  void cleanup_cta(unsigned cta_id);

private:
  class impl_t;
  std::unique_ptr<impl_t> m_impl;
};

} // namespace flash_gpgpu_sim

#endif // FLASH_GPGPU_SIM_TENSOR_WGMMA_H
