// Copyright (c) 2009-2021, Tor M. Aamodt, Wilson W.L. Fung, Ali Bakhoda,
// George L. Yuan, Andrew Turner, Inderpreet Singh, Vijay Kandiah, Nikos
// Hardavellas, Mahmoud Khairy, Junrui Pan, Timothy G. Rogers The University of
// British Columbia, Northwestern University, Purdue University All rights
// reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
// this
//    list of conditions and the following disclaimer;
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution;
// 3. Neither the names of The University of British Columbia, Northwestern
//    University nor the names of their contributors may be used to
//    endorse or promote products derived from this software without specific
//    prior written permission.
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

#include "shader.h"
#include "flash/cluster_fatal.h"
#include <float.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <tuple>
#include <atomic>
#include "flash/panic.h"
#include "../../libcuda/gpgpu_context.h"
#include "../cuda-sim/cuda-sim.h"
#include "../cuda-sim/ptx-stats.h"
#include "../cuda-sim/ptx_ir.h"
#include "../cuda-sim/ptx_sim.h"
#include "ptx.tab.h"
#include "../cuda-sim/dyn_ptx_inst.h"
#include "../cuda-sim/memory.h"
#include "../statwrapper.h"
#include "addrdec.h"
#include "dram.h"
#include "flash/instruction_cache/address_mapping.h"
#include "gpu-misc.h"
#include "gpu-sim.h"
#include "flash/cluster_hang_prevent.h"
#include "icnt_wrapper.h"
#include "mem_fetch.h"
#include "mem_latency_stat.h"
#include "shader_trace.h"
#include "stat-tool.h"
#include "traffic_breakdown.h"
#include "visualizer.h"
#include "flash/frontend/execution_frontend.h"

#define PRIORITIZE_MSHR_OVER_WB 1
#define MAX(a, b) (((a) > (b)) ? (a) : (b))
#define MIN(a, b) (((a) < (b)) ? (a) : (b))

namespace {

bool is_ordinary_shared_load(const warp_inst_t *inst) {
  return inst != NULL && inst->op == LOAD_OP &&
         inst->space.get_type() == shared_space;
}

struct issue_trace_state {
  bool initialized;
  bool enabled;
  int sm;
  int warp;
  unsigned long long max_lines;
  unsigned long long lines;
  FILE *fp;

  issue_trace_state()
      : initialized(false),
        enabled(false),
        sm(-1),
        warp(-1),
        max_lines(0),
        lines(0),
        fp(NULL) {}
};

issue_trace_state &get_issue_trace_state() {
  static issue_trace_state state;
  if (state.initialized) return state;
  state.initialized = true;

  const char *path = getenv("FGSIM_ISSUE_TRACE_FILE");
  if (path == NULL || path[0] == '\0') return state;

  const char *sm = getenv("FGSIM_ISSUE_TRACE_SM");
  const char *warp = getenv("FGSIM_ISSUE_TRACE_WARP");
  const char *max_lines = getenv("FGSIM_ISSUE_TRACE_MAX");
  state.sm = sm != NULL ? atoi(sm) : -1;
  state.warp = warp != NULL ? atoi(warp) : -1;
  state.max_lines = max_lines != NULL ? strtoull(max_lines, NULL, 10) : 0;
  state.fp = fopen(path, "w");
  if (state.fp == NULL) {
    fprintf(stderr, "GPGPU-Sim: failed to open issue trace '%s': %s\n", path,
            strerror(errno));
    return state;
  }
  state.enabled = true;
  fprintf(state.fp,
          "# cycle sm sched warp dyn_warp event op pc uid stall wb rb wait "
          "producer instruction\n");
  fflush(state.fp);
  return state;
}

bool is_ordinary_shared_store(const warp_inst_t *inst) {
  return inst != NULL && inst->op == STORE_OP &&
         inst->space.get_type() == shared_space;
}

bool is_mio_instruction(const warp_inst_t *inst) {
  if (inst == NULL) return false;
  switch (inst->op) {
    case LOAD_OP:
    case STORE_OP:
    case MEMORY_BARRIER_OP:
    case TENSOR_CORE_LOAD_OP:
    case TENSOR_CORE_STORE_OP:
    case TENSOR_MEMORY_ACCELERATOR_OP:
    case ASYNC_COPY_OP:
    case TENSOR_MAP_OP:
      return true;
    default:
      break;
  }
  const ptx_instruction *ptx_inst =
      dynamic_cast<const ptx_instruction *>(inst);
  return ptx_inst != NULL && ptx_inst->get_opcode() == SHFL_OP;
}

// Classify only when the corresponding timing option is enabled, so disabled
// configurations skip the per-candidate checks entirely.
bool shared_load_recurrence_applies(const shader_core_config *config,
                                    const warp_inst_t *inst) {
  return config->gpgpu_shmem_load_issue_interval != 0 &&
         is_ordinary_shared_load(inst);
}

bool shared_store_recurrence_applies(const shader_core_config *config,
                                     const warp_inst_t *inst) {
  return config->gpgpu_shmem_store_issue_interval != 0 &&
         is_ordinary_shared_store(inst);
}

bool mio_service_applies(const shader_core_config *config,
                         const warp_inst_t *inst) {
  return config->gpgpu_mio_issue_interval != 0 && is_mio_instruction(inst);
}

const char *issue_trace_op_name(unsigned op) {
  switch (op) {
    case SP_OP:
      return "SP";
    case SFU_OP:
      return "SFU";
    case ALU_SFU_OP:
      return "ALU_SFU";
    case DP_OP:
      return "DP";
    case INTP_OP:
      return "INT";
    case ALU_OP:
      return "ALU";
    case LOAD_OP:
      return "LD";
    case STORE_OP:
      return "ST";
    case MEMORY_BARRIER_OP:
      return "MEMBAR";
    case TENSOR_CORE_LOAD_OP:
      return "LDSM";
    case TENSOR_CORE_STORE_OP:
      return "STMATRIX";
    case TENSOR_CORE_OP:
      return "MMA";
    case TENSOR_MEMORY_ACCELERATOR_OP:
      return "TMA";
    case ASYNC_COPY_OP:
      return "CP_ASYNC";
    case TENSOR_MAP_OP:
      return "TENSOR_MAP";
    default:
      return "OTHER";
  }
}

const char *issue_trace_producer_name(reg_producer_t producer) {
  switch (producer) {
    case PROD_MEM_GLOBAL:
      return "MEM_GLOBAL";
    case PROD_MEM_SHARED:
      return "MEM_SHARED";
    case PROD_TENSOR_CORE:
      return "TENSOR";
    case PROD_SP_INT:
      return "SP_INT";
    case PROD_SFU:
      return "SFU";
    case PROD_TMA:
      return "TMA";
    case PROD_TENSOR_MAP:
      return "TENSOR_MAP";
    default:
      return "OTHER";
  }
}

const char *issue_trace_mem_stall_name(mem_stage_stall_type reason) {
  switch (reason) {
    case BK_CONF:
      return "BK_CONF";
    case MSHR_RC_FAIL:
      return "MSHR_RC_FAIL";
    case ICNT_RC_FAIL:
      return "ICNT_RC_FAIL";
    case COAL_STALL:
      return "COAL_STALL";
    case DATA_PORT_STALL:
      return "DATA_PORT_STALL";
    case WB_ICNT_RC_FAIL:
      return "WB_ICNT_RC_FAIL";
    default:
      return "OTHER";
  }
}

void issue_trace_log(shader_core_ctx *shader, unsigned sched_id,
                     unsigned warp_id, unsigned dynamic_warp_id,
                     const warp_inst_t *inst, const char *event,
                     const char *producer) {
  issue_trace_state &trace = get_issue_trace_state();
  if (!trace.enabled) return;
  if (trace.max_lines != 0 && trace.lines >= trace.max_lines) return;
  if (trace.sm >= 0 && trace.sm != static_cast<int>(shader->get_sid())) return;
  if (trace.warp >= 0 && trace.warp != static_cast<int>(warp_id)) return;

  const unsigned long long cycle =
      shader->get_gpu()->gpu_sim_cycle + shader->get_gpu()->gpu_tot_sim_cycle;
  std::string inst_text;
  const char *op_name = "NONE";
  unsigned long long pc = 0;
  unsigned uid = 0;
  unsigned stall = 0;
  unsigned wb = inst_t::dependency_control_t::NO_BARRIER;
  unsigned rb = inst_t::dependency_control_t::NO_BARRIER;
  unsigned wait = 0;
  if (inst != NULL) {
    op_name = issue_trace_op_name(inst->op);
    pc = static_cast<unsigned long long>(inst->pc);
    uid = inst->get_uid();
    const inst_t::dependency_control_t &control =
        inst->get_dependency_control();
    stall = control.stall_cycles;
    wb = control.write_barrier;
    rb = control.read_barrier;
    wait = control.wait_mask;
    const exec_shader_core_ctx *execution_shader =
        dynamic_cast<const exec_shader_core_ctx *>(shader);
    if (execution_shader == NULL ||
        !execution_shader->get_frontend_instruction_text(warp_id, inst->pc,
                                                     inst_text)) {
      inst_text = shader->get_config()
                      ->gpgpu_ctx->func_sim->ptx_get_insn_str(inst->pc);
    }
  }

  flockfile(trace.fp);
  fprintf(trace.fp, "%llu sm=%u sched=%u warp=%u dyn=%u event=%s op=%s "
                    "pc=0x%llx uid=%u stall=%u wb=%u rb=%u wait=0x%x "
                    "prod=%s | %s\n",
          cycle, shader->get_sid(), sched_id, warp_id, dynamic_warp_id, event,
          op_name, pc, uid, stall, wb, rb, wait,
          producer != NULL ? producer : "-", inst_text.c_str());
  ++trace.lines;
  funlockfile(trace.fp);
}

}  // namespace

mem_fetch *shader_core_mem_fetch_allocator::alloc(
    new_addr_type addr, mem_access_type type, unsigned size, bool wr,
    unsigned long long cycle, unsigned long long streamID) const {
  mem_access_t access(type, addr, size, wr, m_memory_config->gpgpu_ctx);
  mem_fetch *mf = new mem_fetch(
      access, NULL, streamID, wr ? WRITE_PACKET_SIZE : READ_PACKET_SIZE, -1,
      m_core_id, m_cluster_id, m_memory_config, cycle);
  return mf;
}

mem_fetch *shader_core_mem_fetch_allocator::alloc(
    new_addr_type addr, mem_access_type type, const active_mask_t &active_mask,
    const mem_access_byte_mask_t &byte_mask,
    const mem_access_sector_mask_t &sector_mask, unsigned size, bool wr,
    unsigned long long cycle, unsigned wid, unsigned sid, unsigned tpc,
    mem_fetch *original_mf, unsigned long long streamID) const {
  mem_access_t access(type, addr, size, wr, active_mask, byte_mask, sector_mask,
                      m_memory_config->gpgpu_ctx);
  mem_fetch *mf = new mem_fetch(
      access, NULL, streamID, wr ? WRITE_PACKET_SIZE : READ_PACKET_SIZE, wid,
      m_core_id, m_cluster_id, m_memory_config, cycle, original_mf);
  return mf;
}
/////////////////////////////////////////////////////////////////////////////

static void ensure_ldgdepbar_group(shd_warp_t *warp, unsigned group_id) {
  assert(group_id >= warp->m_ldgdepbar_buf_base_id);
  size_t index = group_id - warp->m_ldgdepbar_buf_base_id;
  while (warp->m_ldgdepbar_buf.size() <= index) {
    warp->m_ldgdepbar_buf.push_back(std::vector<warp_inst_t>());
  }
}

static bool ldgdepbar_groups_done(const shd_warp_t *warp,
                                  unsigned end_group) {
  unsigned group_id = warp->m_ldgdepbar_buf_base_id;
  if (end_group <= group_id) return true;
  assert(end_group - group_id <= warp->m_ldgdepbar_buf.size());

  for (; group_id < end_group; ++group_id) {
    size_t index = group_id - warp->m_ldgdepbar_buf_base_id;
    for (size_t j = 0; j < warp->m_ldgdepbar_buf[index].size(); j++) {
      if (warp->m_ldgdepbar_buf[index][j].pc != (address_type)-1) {
        return false;
      }
    }
  }
  return true;
}

static void retire_ldgdepbar_groups(shd_warp_t *warp, unsigned end_group) {
  if (end_group <= warp->m_ldgdepbar_buf_base_id) return;

  size_t retire_count = end_group - warp->m_ldgdepbar_buf_base_id;
  assert(retire_count <= warp->m_ldgdepbar_buf.size());
  warp->m_ldgdepbar_buf.erase(warp->m_ldgdepbar_buf.begin(),
                              warp->m_ldgdepbar_buf.begin() + retire_count);
  warp->m_ldgdepbar_buf_base_id += retire_count;
}

static void update_ldgdepbar_wait(shd_warp_t *warp, unsigned end_group) {
  if (!ldgdepbar_groups_done(warp, end_group)) return;
  warp->m_waiting_ldgsts = false;
  retire_ldgdepbar_groups(warp, end_group);
}

std::list<unsigned> shader_core_ctx::get_regs_written(const inst_t &fvt) const {
  std::list<unsigned> result;
  for (unsigned op = 0; op < MAX_REG_OPERANDS; op++) {
    int reg_num = fvt.arch_reg.dst[op];  // this math needs to match that used
                                         // in function_info::ptx_decode_inst
    if (reg_num >= 0)                    // valid register
      result.push_back(reg_num);
  }
  return result;
}

void exec_shader_core_ctx::create_shd_warp() {
  m_warp.resize(m_config->max_warps_per_shader);
  for (unsigned k = 0; k < m_config->max_warps_per_shader; ++k) {
    m_warp[k] = new shd_warp_t(this, m_config->warp_size);
  }
}

exec_shader_core_ctx::exec_shader_core_ctx(
    gpgpu_sim *gpu, simt_core_cluster *cluster, unsigned shader_id,
    unsigned tpc_id, const shader_core_config *config,
    const memory_config *mem_config, shader_core_stats *stats)
    : shader_core_ctx(gpu, cluster, shader_id, tpc_id, config, mem_config,
                      stats),
      m_frontend(flash_gpgpu_sim::make_execution_frontend(
          *this, flash_gpgpu_sim::frontend_kind::ptx)) {
  create_front_pipeline();
  create_shd_warp();
  create_schedulers();
  create_exec_pipeline();
}

void shader_core_ctx::create_front_pipeline() {
  // pipeline_stages is the sum of normal pipeline stages and specialized_unit
  // stages * 2 (for ID and EX)
  unsigned total_pipeline_stages =
      N_PIPELINE_STAGES + m_config->m_specialized_unit.size() * 2;
  m_pipeline_reg.reserve(total_pipeline_stages);
  for (int j = 0; j < N_PIPELINE_STAGES; j++) {
    m_pipeline_reg.push_back(
        register_set(m_config->pipe_widths[j], pipeline_stage_name_decode[j]));
  }
  for (unsigned j = 0; j < m_config->m_specialized_unit.size(); j++) {
    m_pipeline_reg.push_back(
        register_set(m_config->m_specialized_unit[j].id_oc_spec_reg_width,
                     m_config->m_specialized_unit[j].name));
    m_config->m_specialized_unit[j].ID_OC_SPEC_ID = m_pipeline_reg.size() - 1;
    m_specilized_dispatch_reg.push_back(
        &m_pipeline_reg[m_pipeline_reg.size() - 1]);
  }
  for (unsigned j = 0; j < m_config->m_specialized_unit.size(); j++) {
    m_pipeline_reg.push_back(
        register_set(m_config->m_specialized_unit[j].oc_ex_spec_reg_width,
                     m_config->m_specialized_unit[j].name));
    m_config->m_specialized_unit[j].OC_EX_SPEC_ID = m_pipeline_reg.size() - 1;
  }

  if (m_config->sub_core_model) {
    // in subcore model, each scheduler should has its own issue register, so
    // ensure num scheduler = reg width
    assert(m_config->gpgpu_num_sched_per_core ==
           m_pipeline_reg[ID_OC_SP].get_size());
    assert(m_config->gpgpu_num_sched_per_core ==
           m_pipeline_reg[ID_OC_SFU].get_size());
    assert(m_config->gpgpu_num_sched_per_core ==
           m_pipeline_reg[ID_OC_MEM].get_size());
    if (m_config->gpgpu_tensor_core_avail)
      assert(m_config->gpgpu_num_sched_per_core ==
             m_pipeline_reg[ID_OC_TENSOR_CORE].get_size());
    if (m_config->gpgpu_num_dp_units > 0)
      assert(m_config->gpgpu_num_sched_per_core ==
             m_pipeline_reg[ID_OC_DP].get_size());
    if (m_config->gpgpu_num_int_units > 0)
      assert(m_config->gpgpu_num_sched_per_core ==
             m_pipeline_reg[ID_OC_INT].get_size());
    for (unsigned j = 0; j < m_config->m_specialized_unit.size(); j++) {
      if (m_config->m_specialized_unit[j].num_units > 0)
        assert(m_config->gpgpu_num_sched_per_core ==
               m_config->m_specialized_unit[j].id_oc_spec_reg_width);
    }
  }

  m_threadState = (thread_ctx_t *)calloc(sizeof(thread_ctx_t),
                                         m_config->n_thread_per_shader);

  m_not_completed = 0;
  m_active_threads.reset();
  m_n_active_cta = 0;
  for (unsigned i = 0; i < MAX_CTA_PER_SHADER; i++) m_cta_status[i] = 0;
  for (unsigned i = 0; i < MAX_CTA_PER_SHADER; i++) m_cta_smem[i] = NULL;
  for (unsigned i = 0; i < MAX_CTA_PER_SHADER; i++)
    m_cta_tb_cluster_group[i] = (unsigned)-1;
  for (unsigned i = 0; i < MAX_CTA_PER_SHADER; i++) m_cta_tb_cluster_rank[i] = 0;
  for (unsigned i = 0; i < m_config->n_thread_per_shader; i++) {
    m_thread[i] = NULL;
    m_threadState[i].m_cta_id = -1;
    m_threadState[i].m_active = false;
  }

  if (m_memory_config->SST_mode) {
    m_icnt = new sst_memory_interface(
        this, static_cast<sst_simt_core_cluster *>(m_cluster));
  } else if (m_config->gpgpu_perfect_mem) {
    m_icnt = new perfect_memory_interface(this, m_cluster);
  } else {
    m_icnt = new shader_memory_interface(this, m_cluster);
  }
  m_mem_fetch_allocator =
      new shader_core_mem_fetch_allocator(m_sid, m_tpc, m_memory_config);

  // fetch
  m_last_warp_fetched = 0;

#define STRSIZE 1024
  char name[STRSIZE];
  snprintf(name, STRSIZE, "L1I_%03d", m_sid);
  m_L1I = new flash_gpgpu_sim::instruction_cache(
      name, m_config->m_L1I_config, m_sid,
      get_shader_instruction_cache_id(), m_icnt, IN_L1I_MISS_QUEUE,
      OTHER_GPU_CACHE, m_gpu);
  m_instruction_prefetcher = new flash_gpgpu_sim::instruction_prefetcher(
      m_config->icache_prefetch_enable &&
          !m_config->perfect_instruction_cache(),
      m_config->icache_prefetch_streams, m_config->icache_prefetch_depth,
      m_config->icache_prefetch_issue_width,
      m_config->icache_gcc_preload_lines, m_config->icache_gcc_hit_latency,
      m_config->m_L1I_config.get_line_sz(), m_sid, m_tpc, m_memory_config,
      m_gpu, m_L1I);
}

void shader_core_ctx::create_schedulers() {
  m_scoreboard = new Scoreboard(m_sid, m_config->max_warps_per_shader, m_gpu);

  // scedulers
  // must currently occur after all inputs have been initialized.
  std::string sched_config = m_config->gpgpu_scheduler_string;
  const concrete_scheduler scheduler =
      sched_config.find("lrr") != std::string::npos ? CONCRETE_SCHEDULER_LRR
      : sched_config.find("two_level_active") != std::string::npos
          ? CONCRETE_SCHEDULER_TWO_LEVEL_ACTIVE
      : sched_config.find("gto") != std::string::npos ? CONCRETE_SCHEDULER_GTO
      : sched_config.find("rrr") != std::string::npos ? CONCRETE_SCHEDULER_RRR
      : sched_config.find("old") != std::string::npos
          ? CONCRETE_SCHEDULER_OLDEST_FIRST
      : sched_config.find("warp_limiting") != std::string::npos
          ? CONCRETE_SCHEDULER_WARP_LIMITING
          : NUM_CONCRETE_SCHEDULERS;
  assert(scheduler != NUM_CONCRETE_SCHEDULERS);

  for (unsigned i = 0; i < m_config->gpgpu_num_sched_per_core; i++) {
    switch (scheduler) {
      case CONCRETE_SCHEDULER_LRR:
        schedulers.push_back(new lrr_scheduler(
            m_stats, this, m_scoreboard, m_simt_stack, &m_warp,
            &m_pipeline_reg[ID_OC_SP], &m_pipeline_reg[ID_OC_DP],
            &m_pipeline_reg[ID_OC_SFU], &m_pipeline_reg[ID_OC_INT],
            &m_pipeline_reg[ID_OC_TENSOR_CORE], m_specilized_dispatch_reg,
            &m_pipeline_reg[ID_OC_MEM], &m_pipeline_reg[ID_OC_TMA],
            &m_pipeline_reg[ID_OC_CP_ASYNC],
            &m_pipeline_reg[ID_OC_TENSOR_MAP], i));
        break;
      case CONCRETE_SCHEDULER_TWO_LEVEL_ACTIVE:
        schedulers.push_back(new two_level_active_scheduler(
            m_stats, this, m_scoreboard, m_simt_stack, &m_warp,
            &m_pipeline_reg[ID_OC_SP], &m_pipeline_reg[ID_OC_DP],
            &m_pipeline_reg[ID_OC_SFU], &m_pipeline_reg[ID_OC_INT],
            &m_pipeline_reg[ID_OC_TENSOR_CORE], m_specilized_dispatch_reg,
            &m_pipeline_reg[ID_OC_MEM], &m_pipeline_reg[ID_OC_TMA],
            &m_pipeline_reg[ID_OC_CP_ASYNC],
            &m_pipeline_reg[ID_OC_TENSOR_MAP], i,
            m_config->gpgpu_scheduler_string));
        break;
      case CONCRETE_SCHEDULER_GTO:
        schedulers.push_back(new gto_scheduler(
            m_stats, this, m_scoreboard, m_simt_stack, &m_warp,
            &m_pipeline_reg[ID_OC_SP], &m_pipeline_reg[ID_OC_DP],
            &m_pipeline_reg[ID_OC_SFU], &m_pipeline_reg[ID_OC_INT],
            &m_pipeline_reg[ID_OC_TENSOR_CORE], m_specilized_dispatch_reg,
            &m_pipeline_reg[ID_OC_MEM], &m_pipeline_reg[ID_OC_TMA],
            &m_pipeline_reg[ID_OC_CP_ASYNC],
            &m_pipeline_reg[ID_OC_TENSOR_MAP], i));
        break;
      case CONCRETE_SCHEDULER_RRR:
        schedulers.push_back(new rrr_scheduler(
            m_stats, this, m_scoreboard, m_simt_stack, &m_warp,
            &m_pipeline_reg[ID_OC_SP], &m_pipeline_reg[ID_OC_DP],
            &m_pipeline_reg[ID_OC_SFU], &m_pipeline_reg[ID_OC_INT],
            &m_pipeline_reg[ID_OC_TENSOR_CORE], m_specilized_dispatch_reg,
            &m_pipeline_reg[ID_OC_MEM], &m_pipeline_reg[ID_OC_TMA],
            &m_pipeline_reg[ID_OC_CP_ASYNC],
            &m_pipeline_reg[ID_OC_TENSOR_MAP], i));
        break;
      case CONCRETE_SCHEDULER_OLDEST_FIRST:
        schedulers.push_back(new oldest_scheduler(
            m_stats, this, m_scoreboard, m_simt_stack, &m_warp,
            &m_pipeline_reg[ID_OC_SP], &m_pipeline_reg[ID_OC_DP],
            &m_pipeline_reg[ID_OC_SFU], &m_pipeline_reg[ID_OC_INT],
            &m_pipeline_reg[ID_OC_TENSOR_CORE], m_specilized_dispatch_reg,
            &m_pipeline_reg[ID_OC_MEM], &m_pipeline_reg[ID_OC_TMA],
            &m_pipeline_reg[ID_OC_CP_ASYNC],
            &m_pipeline_reg[ID_OC_TENSOR_MAP], i));
        break;
      case CONCRETE_SCHEDULER_WARP_LIMITING:
        schedulers.push_back(new swl_scheduler(
            m_stats, this, m_scoreboard, m_simt_stack, &m_warp,
            &m_pipeline_reg[ID_OC_SP], &m_pipeline_reg[ID_OC_DP],
            &m_pipeline_reg[ID_OC_SFU], &m_pipeline_reg[ID_OC_INT],
            &m_pipeline_reg[ID_OC_TENSOR_CORE], m_specilized_dispatch_reg,
            &m_pipeline_reg[ID_OC_MEM], &m_pipeline_reg[ID_OC_TMA],
            &m_pipeline_reg[ID_OC_CP_ASYNC],
            &m_pipeline_reg[ID_OC_TENSOR_MAP], i,
            m_config->gpgpu_scheduler_string));
        break;
      default:
        abort();
    };
  }

  for (unsigned i = 0; i < m_warp.size(); i++) {
    // distribute i's evenly though schedulers;
    schedulers[i % m_config->gpgpu_num_sched_per_core]->add_supervised_warp_id(
        i);
  }
  for (unsigned i = 0; i < m_config->gpgpu_num_sched_per_core; ++i) {
    schedulers[i]->done_adding_supervised_warps();
  }
}

void shader_core_ctx::create_exec_pipeline() {
  // op collector configuration
  enum { SP_CUS, DP_CUS, SFU_CUS, TENSOR_CORE_CUS, INT_CUS, MEM_CUS, GEN_CUS };

  opndcoll_rfu_t::port_vector_t in_ports;
  opndcoll_rfu_t::port_vector_t out_ports;
  opndcoll_rfu_t::uint_vector_t cu_sets;

  // configure generic collectors
  m_operand_collector.add_cu_set(
      GEN_CUS, m_config->gpgpu_operand_collector_num_units_gen,
      m_config->gpgpu_operand_collector_num_out_ports_gen);

  for (unsigned i = 0; i < m_config->gpgpu_operand_collector_num_in_ports_gen;
       i++) {
    in_ports.push_back(&m_pipeline_reg[ID_OC_SP]);
    in_ports.push_back(&m_pipeline_reg[ID_OC_SFU]);
    in_ports.push_back(&m_pipeline_reg[ID_OC_MEM]);
    out_ports.push_back(&m_pipeline_reg[OC_EX_SP]);
    out_ports.push_back(&m_pipeline_reg[OC_EX_SFU]);
    out_ports.push_back(&m_pipeline_reg[OC_EX_MEM]);
    if (m_config->gpgpu_tensor_core_avail) {
      in_ports.push_back(&m_pipeline_reg[ID_OC_TENSOR_CORE]);
      out_ports.push_back(&m_pipeline_reg[OC_EX_TENSOR_CORE]);
    }
    if (m_config->gpgpu_num_dp_units > 0) {
      in_ports.push_back(&m_pipeline_reg[ID_OC_DP]);
      out_ports.push_back(&m_pipeline_reg[OC_EX_DP]);
    }
    if (m_config->gpgpu_num_int_units > 0) {
      in_ports.push_back(&m_pipeline_reg[ID_OC_INT]);
      out_ports.push_back(&m_pipeline_reg[OC_EX_INT]);
    }
    if (m_config->gpgpu_num_tma_units > 0) {
      in_ports.push_back(&m_pipeline_reg[ID_OC_TMA]);
      out_ports.push_back(&m_pipeline_reg[OC_EX_TMA]);
    }
    if (m_config->gpgpu_num_cp_async_units > 0) {
      in_ports.push_back(&m_pipeline_reg[ID_OC_CP_ASYNC]);
      out_ports.push_back(&m_pipeline_reg[OC_EX_CP_ASYNC]);
    }
    if (m_config->gpgpu_num_tensormap_units > 0) {
      in_ports.push_back(&m_pipeline_reg[ID_OC_TENSOR_MAP]);
      out_ports.push_back(&m_pipeline_reg[OC_EX_TENSOR_MAP]);
    }
    if (m_config->m_specialized_unit.size() > 0) {
      for (unsigned j = 0; j < m_config->m_specialized_unit.size(); ++j) {
        in_ports.push_back(
            &m_pipeline_reg[m_config->m_specialized_unit[j].ID_OC_SPEC_ID]);
        out_ports.push_back(
            &m_pipeline_reg[m_config->m_specialized_unit[j].OC_EX_SPEC_ID]);
      }
    }
    cu_sets.push_back((unsigned)GEN_CUS);
    m_operand_collector.add_port(in_ports, out_ports, cu_sets);
    in_ports.clear(), out_ports.clear(), cu_sets.clear();
  }

  if (m_config->enable_specialized_operand_collector) {
    m_operand_collector.add_cu_set(
        SP_CUS, m_config->gpgpu_operand_collector_num_units_sp,
        m_config->gpgpu_operand_collector_num_out_ports_sp);
    m_operand_collector.add_cu_set(
        DP_CUS, m_config->gpgpu_operand_collector_num_units_dp,
        m_config->gpgpu_operand_collector_num_out_ports_dp);
    m_operand_collector.add_cu_set(
        TENSOR_CORE_CUS,
        m_config->gpgpu_operand_collector_num_units_tensor_core,
        m_config->gpgpu_operand_collector_num_out_ports_tensor_core);
    m_operand_collector.add_cu_set(
        SFU_CUS, m_config->gpgpu_operand_collector_num_units_sfu,
        m_config->gpgpu_operand_collector_num_out_ports_sfu);
    m_operand_collector.add_cu_set(
        MEM_CUS, m_config->gpgpu_operand_collector_num_units_mem,
        m_config->gpgpu_operand_collector_num_out_ports_mem);
    m_operand_collector.add_cu_set(
        INT_CUS, m_config->gpgpu_operand_collector_num_units_int,
        m_config->gpgpu_operand_collector_num_out_ports_int);

    for (unsigned i = 0; i < m_config->gpgpu_operand_collector_num_in_ports_sp;
         i++) {
      in_ports.push_back(&m_pipeline_reg[ID_OC_SP]);
      out_ports.push_back(&m_pipeline_reg[OC_EX_SP]);
      cu_sets.push_back((unsigned)SP_CUS);
      cu_sets.push_back((unsigned)GEN_CUS);
      m_operand_collector.add_port(in_ports, out_ports, cu_sets);
      in_ports.clear(), out_ports.clear(), cu_sets.clear();
    }

    for (unsigned i = 0; i < m_config->gpgpu_operand_collector_num_in_ports_dp;
         i++) {
      in_ports.push_back(&m_pipeline_reg[ID_OC_DP]);
      out_ports.push_back(&m_pipeline_reg[OC_EX_DP]);
      cu_sets.push_back((unsigned)DP_CUS);
      cu_sets.push_back((unsigned)GEN_CUS);
      m_operand_collector.add_port(in_ports, out_ports, cu_sets);
      in_ports.clear(), out_ports.clear(), cu_sets.clear();
    }

    for (unsigned i = 0; i < m_config->gpgpu_operand_collector_num_in_ports_sfu;
         i++) {
      in_ports.push_back(&m_pipeline_reg[ID_OC_SFU]);
      out_ports.push_back(&m_pipeline_reg[OC_EX_SFU]);
      cu_sets.push_back((unsigned)SFU_CUS);
      cu_sets.push_back((unsigned)GEN_CUS);
      m_operand_collector.add_port(in_ports, out_ports, cu_sets);
      in_ports.clear(), out_ports.clear(), cu_sets.clear();
    }

    for (unsigned i = 0;
         i < m_config->gpgpu_operand_collector_num_in_ports_tensor_core; i++) {
      in_ports.push_back(&m_pipeline_reg[ID_OC_TENSOR_CORE]);
      out_ports.push_back(&m_pipeline_reg[OC_EX_TENSOR_CORE]);
      cu_sets.push_back((unsigned)TENSOR_CORE_CUS);
      cu_sets.push_back((unsigned)GEN_CUS);
      m_operand_collector.add_port(in_ports, out_ports, cu_sets);
      in_ports.clear(), out_ports.clear(), cu_sets.clear();
    }

    for (unsigned i = 0; i < m_config->gpgpu_operand_collector_num_in_ports_mem;
         i++) {
      in_ports.push_back(&m_pipeline_reg[ID_OC_MEM]);
      out_ports.push_back(&m_pipeline_reg[OC_EX_MEM]);
      cu_sets.push_back((unsigned)MEM_CUS);
      cu_sets.push_back((unsigned)GEN_CUS);
      m_operand_collector.add_port(in_ports, out_ports, cu_sets);
      in_ports.clear(), out_ports.clear(), cu_sets.clear();
    }

    for (unsigned i = 0; i < m_config->gpgpu_operand_collector_num_in_ports_int;
         i++) {
      in_ports.push_back(&m_pipeline_reg[ID_OC_INT]);
      out_ports.push_back(&m_pipeline_reg[OC_EX_INT]);
      cu_sets.push_back((unsigned)INT_CUS);
      cu_sets.push_back((unsigned)GEN_CUS);
      m_operand_collector.add_port(in_ports, out_ports, cu_sets);
      in_ports.clear(), out_ports.clear(), cu_sets.clear();
    }
  }

  m_operand_collector.init(m_config->gpgpu_num_reg_banks, this);

  m_num_function_units =
      m_config->gpgpu_num_sp_units + m_config->gpgpu_num_dp_units +
      m_config->gpgpu_num_sfu_units + m_config->gpgpu_num_tensor_core_units +
      m_config->gpgpu_num_int_units + m_config->gpgpu_num_tma_units +
      m_config->gpgpu_num_cp_async_units +
      m_config->gpgpu_num_tensormap_units +
      m_config->m_specialized_unit_num +
      1;  // sp_unit, sfu, dp, tensor, int, tma, cp.async, tensormap, ldst_unit


  for (unsigned k = 0; k < m_config->gpgpu_num_sp_units; k++) {
    m_fu.push_back(new sp_unit(&m_pipeline_reg[EX_WB], m_config, this, k));
    m_dispatch_port.push_back(ID_OC_SP);
    m_issue_port.push_back(OC_EX_SP);
  }

  for (unsigned k = 0; k < m_config->gpgpu_num_dp_units; k++) {
    m_fu.push_back(new dp_unit(&m_pipeline_reg[EX_WB], m_config, this, k));
    m_dispatch_port.push_back(ID_OC_DP);
    m_issue_port.push_back(OC_EX_DP);
  }
  for (unsigned k = 0; k < m_config->gpgpu_num_int_units; k++) {
    m_fu.push_back(new int_unit(&m_pipeline_reg[EX_WB], m_config, this, k));
    m_dispatch_port.push_back(ID_OC_INT);
    m_issue_port.push_back(OC_EX_INT);
  }

  for (unsigned k = 0; k < m_config->gpgpu_num_sfu_units; k++) {
    m_fu.push_back(new sfu(&m_pipeline_reg[EX_WB], m_config, this, k));
    m_dispatch_port.push_back(ID_OC_SFU);
    m_issue_port.push_back(OC_EX_SFU);
  }

  for (unsigned k = 0; k < m_config->gpgpu_num_tensor_core_units; k++) {
    m_fu.push_back(new tensor_core(&m_pipeline_reg[EX_WB], m_config, this, k));
    m_dispatch_port.push_back(ID_OC_TENSOR_CORE);
    m_issue_port.push_back(OC_EX_TENSOR_CORE);
  }

  for (unsigned k = 0; k < m_config->gpgpu_num_tma_units; k++) {
    m_fu.push_back(new tma_fu(&m_pipeline_reg[EX_WB], m_config, this, k));
    m_dispatch_port.push_back(ID_OC_TMA);
    m_issue_port.push_back(OC_EX_TMA);
  }

  for (unsigned k = 0; k < m_config->gpgpu_num_cp_async_units; k++) {
    m_fu.push_back(new cp_async_fu(&m_pipeline_reg[EX_WB], m_config, this, k));
    m_dispatch_port.push_back(ID_OC_CP_ASYNC);
    m_issue_port.push_back(OC_EX_CP_ASYNC);
  }

  for (unsigned k = 0; k < m_config->gpgpu_num_tensormap_units; k++) {
    m_fu.push_back(
        new tensormap_fu(&m_pipeline_reg[EX_WB], m_config, this, k));
    m_dispatch_port.push_back(ID_OC_TENSOR_MAP);
    m_issue_port.push_back(OC_EX_TENSOR_MAP);
  }

  for (unsigned j = 0; j < m_config->m_specialized_unit.size(); j++) {
    for (unsigned k = 0; k < m_config->m_specialized_unit[j].num_units; k++) {
      m_fu.push_back(new specialized_unit(
          &m_pipeline_reg[EX_WB], m_config, this, SPEC_UNIT_START_ID + j,
          m_config->m_specialized_unit[j].name,
          m_config->m_specialized_unit[j].latency, k));
      m_dispatch_port.push_back(m_config->m_specialized_unit[j].ID_OC_SPEC_ID);
      m_issue_port.push_back(m_config->m_specialized_unit[j].OC_EX_SPEC_ID);
    }
  }

  m_ldst_unit = new ldst_unit(m_icnt, m_mem_fetch_allocator, this,
                              &m_operand_collector, m_scoreboard, m_config,
                              m_memory_config, m_stats, m_sid, m_tpc, m_gpu);
  m_fu.push_back(m_ldst_unit);
  m_dispatch_port.push_back(ID_OC_MEM);
  m_issue_port.push_back(OC_EX_MEM);

  if (m_tma) {
    delete m_tma;
  }
  m_tma = new flash_gpgpu_sim::tma_unit_t(this, &m_barriers, m_icnt, m_mem_fetch_allocator);

  assert(m_num_function_units == m_fu.size() and
         m_fu.size() == m_dispatch_port.size() and
         m_fu.size() == m_issue_port.size());

  // there are as many result buses as the width of the EX_WB stage
  num_result_bus = m_config->pipe_widths[EX_WB];
  for (unsigned i = 0; i < num_result_bus; i++) {
    this->m_result_bus.push_back(new std::bitset<MAX_ALU_LATENCY>());
  }
}

shader_core_ctx::shader_core_ctx(class gpgpu_sim *gpu,
                                 class simt_core_cluster *cluster,
                                 unsigned shader_id, unsigned tpc_id,
                                 const shader_core_config *config,
                                 const memory_config *mem_config,
                                 shader_core_stats *stats)
    : core_t(gpu, NULL, config->warp_size, config->n_thread_per_shader),
      m_barriers(this, config->max_warps_per_shader, config->max_cta_per_core,
                 config->max_barriers_per_cta, config->warp_size),
      m_wgmma(&m_barriers, config),
      m_tcgen05(flash_gpgpu_sim::tcgen05_timing_config(config)),
      m_active_warps(0),
      m_subpartition_issue_mask(0),
      m_wgmma_issued_this_cycle(false),
      m_mio_queue_occupancy(config->gpgpu_num_sched_per_core, 0),
      m_mio_queue_release_cycles(config->gpgpu_num_sched_per_core),
      m_mio_ldsm_timing(config->gpgpu_num_sched_per_core),
      m_cta_barrier_timing(),
      m_mbarrier_timing(),
      m_shared_proxy_timing(
          config->max_warps_per_shader, config->gpgpu_num_sched_per_core,
          {config->gpgpu_async_proxy_shared_store_visibility_latency,
           config->gpgpu_async_proxy_shared_store_initiation_interval}),
      m_tensor_core_admission_timing(config->gpgpu_num_sched_per_core),
      m_dynamic_warp_id(0) {
  m_cluster = cluster;
  m_config = config;
  m_memory_config = mem_config;
  m_stats = stats;
  m_shared_barrier_state.resize(config->max_warps_per_shader);
  Issue_Prio = 0;

  m_sid = shader_id;
  m_tpc = tpc_id;
  m_smem.set_budget(config->gpgpu_shmem_bytes_per_cycle);

  m_native_register_files.reserve(config->gpgpu_num_sched_per_core);
  for (unsigned scheduler = 0; scheduler < config->gpgpu_num_sched_per_core;
       ++scheduler) {
    m_native_register_files.emplace_back(
        config->gpgpu_native_rf_banks_per_subcore,
        config->gpgpu_native_rf_read_ports_per_bank,
        config->gpgpu_native_rf_read_window,
        config->gpgpu_native_rf_result_queue_depth,
        config->gpgpu_native_rf_result_queue_max_pops,
        config->gpgpu_native_rf_write_ports_per_bank);
  }

  if (get_gpu()->get_config().g_power_simulation_enabled) {
    scaling_coeffs = get_gpu()->get_scaling_coeffs();
  }

  m_last_inst_gpu_sim_cycle = 0;
  m_last_inst_gpu_tot_sim_cycle = 0;

  // Jin: for concurrent kernels on a SM
  m_occupied_n_threads = 0;
  m_occupied_shmem = 0;
  m_occupied_regs = 0;
  m_occupied_ctas = 0;
  m_occupied_hwtid.reset();
  m_occupied_cta_to_hwtid.clear();
}

void shader_core_ctx::reinit(unsigned start_thread, unsigned end_thread,
                             bool reset_not_completed) {
  if (reset_not_completed) {
    m_next_cta_admission_cycle = 0;
    reset_frontend();
    m_not_completed = 0;
    m_active_threads.reset();

    // Jin: for concurrent kernels on a SM
    m_occupied_n_threads = 0;
    m_occupied_shmem = 0;
    m_occupied_regs = 0;
    m_occupied_ctas = 0;
    m_occupied_hwtid.reset();
    m_occupied_cta_to_hwtid.clear();
    m_active_warps = 0;
    m_pending_tma_cta_releases.clear();
    m_clc_requests.clear();
    std::fill(m_mio_queue_occupancy.begin(), m_mio_queue_occupancy.end(), 0);
    for (auto &release_cycles : m_mio_queue_release_cycles)
      release_cycles.clear();
    m_mio_ldsm_timing.reset();
    m_cta_barrier_timing.reset();
    m_mbarrier_timing.reset();
    m_shared_proxy_timing.reset();
    m_tensor_core_admission_timing.reset();
    for (auto &register_file : m_native_register_files)
      register_file.reset();
  }
  for (unsigned i = start_thread; i < end_thread; i++) {
    m_threadState[i].n_insn = 0;
    m_threadState[i].m_cta_id = -1;
  }
  for (unsigned i = start_thread / m_config->warp_size;
       i < end_thread / m_config->warp_size; ++i) {
    assert(m_shared_barrier_state[i].pending_arrivals == 0);
    m_shared_barrier_state[i] = shared_barrier_state{};
    m_warp[i]->reset();
    m_simt_stack[i]->reset();
  }
}

void shader_core_ctx::init_warps(unsigned cta_id, unsigned start_thread,
                                 unsigned end_thread, unsigned ctaid,
                                 int cta_size, kernel_info_t &kernel) {
  address_type start_pc = next_pc(start_thread);
  unsigned kernel_id = kernel.get_uid();
  if (m_config->model == POST_DOMINATOR) {
    unsigned start_warp = start_thread / m_config->warp_size;
    unsigned warp_per_cta = cta_size / m_config->warp_size;
    unsigned end_warp = end_thread / m_config->warp_size +
                        ((end_thread % m_config->warp_size) ? 1 : 0);
    for (unsigned i = start_warp; i < end_warp; ++i) {
      reset_shared_proxy_warp(i);
      unsigned n_active = 0;
      simt_mask_t active_threads;
      for (unsigned t = 0; t < m_config->warp_size; t++) {
        unsigned hwtid = i * m_config->warp_size + t;
        if (hwtid < end_thread) {
          n_active++;
          assert(!m_active_threads.test(hwtid));
          m_active_threads.set(hwtid);
          active_threads.set(t);
        }
      }
      m_simt_stack[i]->launch(start_pc, active_threads);

      if (m_gpu->resume_option == 1 && kernel_id == m_gpu->resume_kernel &&
          ctaid >= m_gpu->resume_CTA && ctaid < m_gpu->checkpoint_CTA_t) {
        char fname[2048];
        snprintf(fname, 2048, "checkpoint_files/warp_%d_%d_simt.txt",
                 i % warp_per_cta, ctaid);
        unsigned pc, rpc;
        m_simt_stack[i]->resume(fname);
        m_simt_stack[i]->get_pdom_stack_top_info(&pc, &rpc);
        for (unsigned t = 0; t < m_config->warp_size; t++) {
          if (m_thread != NULL) {
            m_thread[i * m_config->warp_size + t]->set_npc(pc);
            m_thread[i * m_config->warp_size + t]->update_pc();
          }
        }
        start_pc = pc;
      }

      assert(m_shared_barrier_state[i].pending_arrivals == 0);
      assert(m_shared_barrier_state[i].pending_stores == 0);
      m_shared_barrier_state[i] = shared_barrier_state{};
      m_warp[i]->init(start_pc, cta_id, i, active_threads, m_dynamic_warp_id,
                      kernel.get_streamID());
      ++m_dynamic_warp_id;
      m_not_completed += n_active;
      ++m_active_warps;
    }
  }
}

// return the next pc of a thread
address_type shader_core_ctx::next_pc(int tid) const {
  if (tid == -1) return -1;
  ptx_thread_info *the_thread = m_thread[tid];
  if (the_thread == NULL) return -1;
  return the_thread
      ->get_pc();  // PC should already be updatd to next PC at this point (was
                   // set in shader_decode() last time thread ran)
}

void gpgpu_sim::get_pdom_stack_top_info(unsigned sid, unsigned tid,
                                        unsigned *pc, unsigned *rpc) {
  unsigned cluster_id = m_shader_config->sid_to_cluster(sid);
  m_cluster[cluster_id]->get_pdom_stack_top_info(sid, tid, pc, rpc);
}

void shader_core_ctx::get_pdom_stack_top_info(unsigned tid, unsigned *pc,
                                              unsigned *rpc) const {
  unsigned warp_id = tid / m_config->warp_size;
  m_simt_stack[warp_id]->get_pdom_stack_top_info(pc, rpc);
}

float shader_core_ctx::get_current_occupancy(unsigned long long &active,
                                             unsigned long long &total) const {
  // To match the achieved_occupancy in nvprof, only SMs that are active are
  // counted toward the occupancy.
  if (m_active_warps > 0) {
    total += m_warp.size();
    active += m_active_warps;
    return float(active) / float(total);
  } else {
    return 0;
  }
}

int shader_core_ctx::get_logical_cta_id(unsigned warp_id) const {
  unsigned hw_thread_id = warp_id * m_config->warp_size;
  if (m_thread[hw_thread_id] != nullptr) {
    dim3 logical_ctaid_3d = m_thread[hw_thread_id]->get_ctaid();
    kernel_info_t *kernel_info = m_warp[warp_id]->get_kernel_info();
    if (kernel_info != nullptr) {
      dim3 grid_dim = kernel_info->get_grid_dim();
      return logical_ctaid_3d.x +
             logical_ctaid_3d.y * grid_dim.x +
             logical_ctaid_3d.z * grid_dim.x * grid_dim.y;
    }
  }
  return -1;
}

memory_space *shader_core_ctx::get_cta_smem(unsigned hw_cta_id) const {
  assert(hw_cta_id < MAX_CTA_PER_SHADER);
  return m_cta_smem[hw_cta_id];
}

unsigned shader_core_ctx::get_cta_cluster_group(unsigned hw_cta_id) const {
  assert(hw_cta_id < MAX_CTA_PER_SHADER);
  return m_cta_tb_cluster_group[hw_cta_id];
}

bool shader_core_ctx::is_cta_slot_active(unsigned hw_cta_id) const {
  assert(hw_cta_id < MAX_CTA_PER_SHADER);
  return m_cta_status[hw_cta_id] > 0 && m_cta_smem[hw_cta_id] != NULL;
}

bool shader_core_ctx::cta_slot_has_threads(unsigned hw_cta_id) const {
  assert(hw_cta_id < MAX_CTA_PER_SHADER);
  return m_cta_status[hw_cta_id] > 0;
}

void shader_core_ctx::set_cta_cluster_group(unsigned hw_cta_id, unsigned group) {
  assert(hw_cta_id < MAX_CTA_PER_SHADER);
  m_cta_tb_cluster_group[hw_cta_id] = group;
}

unsigned shader_core_ctx::get_cta_cluster_rank(unsigned hw_cta_id) const {
  assert(hw_cta_id < MAX_CTA_PER_SHADER);
  return m_cta_tb_cluster_rank[hw_cta_id];
}

void shader_core_ctx::set_cta_cluster_rank(unsigned hw_cta_id, unsigned rank) {
  assert(hw_cta_id < MAX_CTA_PER_SHADER);
  m_cta_tb_cluster_rank[hw_cta_id] = rank;
}

void shader_core_ctx::try_complete_cluster_peer_mbarrier(
    unsigned hw_cta_id, uint32_t mbarrier_addr, uint32_t completed_tx_count) {
  if (!cta_slot_has_threads(hw_cta_id)) return;
  m_barriers.try_complete_tx_if_pending(hw_cta_id, mbarrier_addr,
                                        completed_tx_count);
}

void shader_core_ctx::remote_mbarrier_arrive(unsigned hw_cta_id,
                                             uint32_t mbarrier_addr,
                                             uint32_t arrival_count) {
  if (!is_cta_slot_active(hw_cta_id))
    return;
  m_barriers.remote_arrive(hw_cta_id, mbarrier_addr, arrival_count);
}

void shader_core_ctx::remote_mbarrier_expect_tx(unsigned hw_cta_id,
                                                uint32_t mbarrier_addr,
                                                uint32_t expected_tx_count) {
  if (!is_cta_slot_active(hw_cta_id))
    return;
  m_barriers.remote_expect_tx(hw_cta_id, mbarrier_addr, expected_tx_count);
}

bool shader_core_ctx::register_remote_mbarrier_wait(
    unsigned hw_cta_id, uint32_t mbarrier_addr, int parity, unsigned src_cid,
    unsigned src_hw_cta, unsigned src_warp_id) {
  if (!is_cta_slot_active(hw_cta_id))
    return true;
  return m_barriers.register_remote_wait(hw_cta_id, mbarrier_addr, parity,
                                         src_cid, src_hw_cta, src_warp_id);
}

void shader_core_ctx::notify_remote_mbarrier_waiters(unsigned hw_cta_id,
                                                     uint32_t mbarrier_addr) {
  if (!is_cta_slot_active(hw_cta_id))
    return;
  m_barriers.notify_remote_waiters(hw_cta_id, mbarrier_addr);
}

void shader_core_ctx::release_remote_mbarrier_waiter(unsigned warp_id) {
  m_barriers.release_remote_waiter(warp_id);
}

int shader_core_ctx::get_cta_warp_id(unsigned warp_id) const {
  unsigned hw_thread_id = warp_id * m_config->warp_size;
  if (m_thread[hw_thread_id] != NULL) {
    dim3 logical_tid_3d = m_thread[hw_thread_id]->get_tid();
    kernel_info_t *kernel_info = m_warp[warp_id]->get_kernel_info();
    if (kernel_info != NULL) {
      dim3 block_dim = kernel_info->get_cta_dim();
      unsigned thread_in_cta = logical_tid_3d.x +
                              logical_tid_3d.y * block_dim.x +
                              logical_tid_3d.z * block_dim.x * block_dim.y;
      return thread_in_cta / m_config->warp_size;
    }
  }
  return -1;
}

namespace {
template <typename T>
void merge_stat(T *dst, const T *src, int lhs, int rhs) {
  for (int i = lhs; i < rhs; ++i) {
    dst[i] = src[i];
  }
}
}

void shader_core_stats::aggregate(const shader_core_stats &other, int sm_lhs, int sm_rhs) {

#define merge(name) \
  merge_stat(name, other.name, sm_lhs, sm_rhs)

  merge(shader_cycles);
  merge(m_num_sim_insn);
  merge(m_num_sim_winsn);

  merge(m_last_num_sim_insn);
  merge(m_last_num_sim_winsn);
  merge(m_num_decoded_insn);
  merge(m_pipeline_duty_cycle);
  merge(m_num_FPdecoded_insn);
  merge(m_num_INTdecoded_insn);
  merge(m_num_storequeued_insn);
  merge(m_num_loadqueued_insn);
  merge(m_num_tex_inst);
  merge(m_num_ialu_acesses);
  merge(m_num_fp_acesses);
  merge(m_num_imul_acesses);
  merge(m_num_fpmul_acesses);
  merge(m_num_idiv_acesses);
  merge(m_num_fpdiv_acesses);
  merge(m_num_sp_acesses);
  merge(m_num_sfu_acesses);
  merge(m_num_tensor_core_acesses);
  merge(m_num_tex_acesses);
  merge(m_num_const_acesses);
  merge(m_num_dp_acesses);
  merge(m_num_dpmul_acesses);
  merge(m_num_dpdiv_acesses);
  merge(m_num_sqrt_acesses);
  merge(m_num_log_acesses);
  merge(m_num_sin_acesses);
  merge(m_num_exp_acesses);
  merge(m_num_mem_acesses);
  merge(m_num_sp_committed);
  merge(m_num_tlb_hits);
  merge(m_num_tlb_accesses);
  merge(m_num_sfu_committed);
  merge(m_num_tensor_core_committed);
  merge(m_num_mem_committed);
  merge(m_read_regfile_acesses);
  merge(m_write_regfile_acesses);
  merge(m_non_rf_operands);
  merge(m_num_imul24_acesses);
  merge(m_num_imul32_acesses);
  merge(m_active_sp_lanes);
  merge(m_active_sfu_lanes);
  merge(m_active_tensor_core_lanes);
  merge(m_active_fu_lanes);
  merge(m_active_fu_mem_lanes);
  merge(m_active_exu_threads);  // For power model
  merge(m_active_exu_warps);   // For power model
  merge(m_n_diverge);  // number of divergence occurring in this shader
  merge(m_tma_tx_completed);
  merge(m_tma_read_tx_completed);
  merge(m_tma_write_tx_completed);

#define accumulate(name) \
  name += other.name

  accumulate(gpgpu_n_load_insn);
  accumulate(gpgpu_n_store_insn);
  accumulate(gpgpu_n_shmem_insn);
  accumulate(gpgpu_n_sstarr_insn);
  accumulate(gpgpu_n_tex_insn);
  accumulate(gpgpu_n_const_insn);
  accumulate(gpgpu_n_param_insn);
  accumulate(gpgpu_n_shmem_bkconflict);
  accumulate(gpgpu_n_l1cache_bkconflict);
  accumulate(gpgpu_n_intrawarp_mshr_merge);
  accumulate(gpgpu_n_cmem_portconflict);

  for (int i = 0; i < N_MEM_STAGE_ACCESS_TYPE; ++i) {
    for (int j = 0; j < N_MEM_STAGE_STALL_TYPE; ++j) {
      gpu_stall_shd_mem_breakdown[i][j] +=
          other.gpu_stall_shd_mem_breakdown[i][j];
    }
  }

  accumulate(gpu_reg_bank_conflict_stalls);

  for (unsigned i = 0; i < m_config->warp_size + 3; ++i) {
    accumulate(shader_cycle_distro[i]);
  }

  accumulate(gpgpu_n_stall_shd_mem);
  for (unsigned i = 0; i < m_config->gpgpu_num_sched_per_core; ++i) {
    accumulate(single_issue_nums[i]);
    accumulate(dual_issue_nums[i]);
  }

  accumulate(ctas_completed);
  accumulate(gpgpu_n_mem_read_local);
  accumulate(gpgpu_n_mem_write_local);
  accumulate(gpgpu_n_mem_texture);
  accumulate(gpgpu_n_mem_const);
  accumulate(gpgpu_n_mem_read_global);
  accumulate(gpgpu_n_mem_write_global);
  accumulate(gpgpu_n_mem_read_inst);
  accumulate(gpgpu_n_mem_l2_writeback);
  accumulate(gpgpu_n_mem_l1_write_allocate);
  accumulate(gpgpu_n_mem_l2_write_allocate);
  accumulate(gpgpu_n_mem_tma);

  accumulate(made_write_mfs);
  accumulate(made_read_mfs);

  for (int i = 0; i < NUM_STALL_REASONS; i++)
    warp_stall_counts[i] += other.warp_stall_counts[i];

  accumulate(wgmma_collector_token_events);
  accumulate(wgmma_collector_tokens_added);
  accumulate(wgmma_collector_tokens_drained);
  accumulate(wgmma_collector_active_cycles);
  wgmma_collector_max_backlog =
      std::max(wgmma_collector_max_backlog,
               other.wgmma_collector_max_backlog);
  for (unsigned i = 0; i < flash_gpgpu_sim::TCGEN05_TIMING_OP_COUNT; ++i) {
    tcgen05_issued[i] += other.tcgen05_issued[i];
    tcgen05_completed[i] += other.tcgen05_completed[i];
  }
  accumulate(tcgen05_backend_busy_cycles);
  accumulate(tcgen05_recurrence_table_ops);
  accumulate(tcgen05_recurrence_fallback_ops);
  accumulate(tcgen05_shared_read_bytes);
  accumulate(tma_shared_write_bytes);
  accumulate(lsu_shared_write_denied_bytes);
  accumulate(tcgen05_shared_read_cycles);
  accumulate(tcgen05_lsu_read_denied_bytes);
  accumulate(tcgen05_queue_full_stall_cycles);
  accumulate(tcgen05_issue_interval_stall_cycles);
  accumulate(tcgen05_commit_wait_cycles);
  accumulate(tcgen05_ld_wait_cycles);
  accumulate(tcgen05_st_wait_cycles);
  tcgen05_max_queue_occupancy =
      std::max(tcgen05_max_queue_occupancy,
               other.tcgen05_max_queue_occupancy);
  accumulate(mbarrier_logical_trywait);
  accumulate(mbarrier_immediate_true);
  accumulate(mbarrier_suspended_waits);
  accumulate(mbarrier_rechecks);
  accumulate(mbarrier_true_after_suspend);
  accumulate(mbarrier_timeout_false);
  accumulate(mbarrier_phase_wakeups);
  accumulate(mbarrier_phase_wakeup_cycles);
  accumulate(mbarrier_sleep_cycles);

  accumulate(native_rf_allocate_evaluations);
  accumulate(native_rf_allocate_conflicts);
  accumulate(native_rf_instructions);
  accumulate(native_rf_physical_reads);
  accumulate(native_rf_reuse_hits);
  accumulate(native_rf_result_queue_stalls);
  accumulate(native_rf_results_enqueued);
  accumulate(native_rf_result_writeback_stall_cycles);
  accumulate(native_rf_writeback_bank_stall_cycles);
  accumulate(native_rf_physical_writes);

  merge(gpgpu_n_shmem_bank_access);
  merge(n_simt_to_mem);
  merge(n_mem_to_simt);

  m_outgoing_traffic_stats->aggregate(
      *other.m_outgoing_traffic_stats);
  m_incoming_traffic_stats->aggregate(
      *other.m_incoming_traffic_stats);

  // Counts the instructions issued for each dynamic warp.
  // No need to handle last_* as they are updated by visualizer
  merge(m_shader_dynamic_warp_issue_distro.data());
  merge(m_shader_warp_slot_issue_distro.data());

#undef merge
#undef accumulate
}

void shader_core_stats::clear_accumulator() {
#define accumulate(name) name = 0

  accumulate(gpgpu_n_store_insn);
  accumulate(gpgpu_n_shmem_insn);
  accumulate(gpgpu_n_sstarr_insn);
  accumulate(gpgpu_n_tex_insn);
  accumulate(gpgpu_n_const_insn);
  accumulate(gpgpu_n_param_insn);
  accumulate(gpgpu_n_shmem_bkconflict);
  accumulate(gpgpu_n_l1cache_bkconflict);
  accumulate(gpgpu_n_intrawarp_mshr_merge);
  accumulate(gpgpu_n_cmem_portconflict);

  for (int i = 0; i < N_MEM_STAGE_ACCESS_TYPE; ++i) {
    for (int j = 0; j < N_MEM_STAGE_STALL_TYPE; ++j) {
      gpu_stall_shd_mem_breakdown[i][j] = 0;
    }
  }

  accumulate(gpu_reg_bank_conflict_stalls);

  for (unsigned i = 0; i < m_config->warp_size + 3; ++i) {
    accumulate(shader_cycle_distro[i]);
  }

  accumulate(gpgpu_n_stall_shd_mem);
  for (unsigned i = 0; i < m_config->gpgpu_num_sched_per_core; ++i) {
    accumulate(single_issue_nums[i]);
    accumulate(dual_issue_nums[i]);
  }

  accumulate(ctas_completed);
  accumulate(gpgpu_n_mem_read_local);
  accumulate(gpgpu_n_mem_write_local);
  accumulate(gpgpu_n_mem_texture);
  accumulate(gpgpu_n_mem_const);
  accumulate(gpgpu_n_mem_read_global);
  accumulate(gpgpu_n_mem_write_global);
  accumulate(gpgpu_n_mem_read_inst);
  accumulate(gpgpu_n_mem_l2_writeback);
  accumulate(gpgpu_n_mem_l1_write_allocate);
  accumulate(gpgpu_n_mem_l2_write_allocate);
  accumulate(gpgpu_n_mem_tma);

  accumulate(made_write_mfs);
  accumulate(made_read_mfs);

  for (int i = 0; i < NUM_STALL_REASONS; i++)
    warp_stall_counts[i] = 0;

  accumulate(wgmma_collector_token_events);
  accumulate(wgmma_collector_tokens_added);
  accumulate(wgmma_collector_tokens_drained);
  accumulate(wgmma_collector_active_cycles);
  accumulate(wgmma_collector_max_backlog);
  for (unsigned i = 0; i < flash_gpgpu_sim::TCGEN05_TIMING_OP_COUNT; ++i) {
    tcgen05_issued[i] = 0;
    tcgen05_completed[i] = 0;
  }
  accumulate(tcgen05_backend_busy_cycles);
  accumulate(tcgen05_recurrence_table_ops);
  accumulate(tcgen05_recurrence_fallback_ops);
  accumulate(tcgen05_shared_read_bytes);
  accumulate(tma_shared_write_bytes);
  accumulate(lsu_shared_write_denied_bytes);
  accumulate(tcgen05_shared_read_cycles);
  accumulate(tcgen05_lsu_read_denied_bytes);
  accumulate(tcgen05_queue_full_stall_cycles);
  accumulate(tcgen05_issue_interval_stall_cycles);
  accumulate(tcgen05_commit_wait_cycles);
  accumulate(tcgen05_ld_wait_cycles);
  accumulate(tcgen05_st_wait_cycles);
  accumulate(tcgen05_max_queue_occupancy);
  accumulate(mbarrier_logical_trywait);
  accumulate(mbarrier_immediate_true);
  accumulate(mbarrier_suspended_waits);
  accumulate(mbarrier_rechecks);
  accumulate(mbarrier_true_after_suspend);
  accumulate(mbarrier_timeout_false);
  accumulate(mbarrier_phase_wakeups);
  accumulate(mbarrier_phase_wakeup_cycles);
  accumulate(mbarrier_sleep_cycles);

  accumulate(native_rf_allocate_evaluations);
  accumulate(native_rf_allocate_conflicts);
  accumulate(native_rf_instructions);
  accumulate(native_rf_physical_reads);
  accumulate(native_rf_reuse_hits);
  accumulate(native_rf_result_queue_stalls);
  accumulate(native_rf_results_enqueued);
  accumulate(native_rf_result_writeback_stall_cycles);
  accumulate(native_rf_writeback_bank_stall_cycles);
  accumulate(native_rf_physical_writes);

  m_outgoing_traffic_stats->clear();
  m_incoming_traffic_stats->clear();

#undef accumulate
}

void shader_core_stats::print(FILE *fout) const {
  unsigned long long thread_icount_uarch = 0;
  unsigned long long warp_icount_uarch = 0;

  for (unsigned i = 0; i < m_config->num_shader(); i++) {
    thread_icount_uarch += m_num_sim_insn[i];
    warp_icount_uarch += m_num_sim_winsn[i];
  }
  fprintf(fout, "gpgpu_n_tot_thrd_icount = %lld\n", thread_icount_uarch);
  fprintf(fout, "gpgpu_n_tot_w_icount = %lld\n", warp_icount_uarch);

  fprintf(fout, "gpgpu_n_stall_shd_mem = %d\n", gpgpu_n_stall_shd_mem);
  fprintf(fout, "gpgpu_n_mem_read_local = %d\n", gpgpu_n_mem_read_local);
  fprintf(fout, "gpgpu_n_mem_write_local = %d\n", gpgpu_n_mem_write_local);
  fprintf(fout, "gpgpu_n_mem_read_global = %d\n", gpgpu_n_mem_read_global);
  fprintf(fout, "gpgpu_n_mem_write_global = %d\n", gpgpu_n_mem_write_global);
  fprintf(fout, "gpgpu_n_mem_texture = %d\n", gpgpu_n_mem_texture);
  fprintf(fout, "gpgpu_n_mem_const = %d\n", gpgpu_n_mem_const);

  unsigned long long tma_tx_completed = 0;
  unsigned long long tma_read_tx_completed = 0;
  unsigned long long tma_write_tx_completed = 0;
  for (unsigned i = 0; i < m_config->num_shader(); i++) {
    tma_tx_completed += m_tma_tx_completed[i];
    tma_read_tx_completed += m_tma_read_tx_completed[i];
    tma_write_tx_completed += m_tma_write_tx_completed[i];
  }
  fprintf(fout, "gpgpu_n_tma_tx_completed = %llu\n", tma_tx_completed);
  fprintf(fout, "gpgpu_n_tma_read_tx_completed = %llu\n",
          tma_read_tx_completed);
  fprintf(fout, "gpgpu_n_tma_write_tx_completed = %llu\n",
          tma_write_tx_completed);

  fprintf(fout, "gpgpu_n_load_insn  = %d\n", gpgpu_n_load_insn);
  fprintf(fout, "gpgpu_n_store_insn = %d\n", gpgpu_n_store_insn);
  fprintf(fout, "gpgpu_n_shmem_insn = %d\n", gpgpu_n_shmem_insn);
  fprintf(fout, "gpgpu_n_sstarr_insn = %d\n", gpgpu_n_sstarr_insn);
  fprintf(fout, "gpgpu_n_tex_insn = %d\n", gpgpu_n_tex_insn);
  fprintf(fout, "gpgpu_n_const_mem_insn = %d\n", gpgpu_n_const_insn);
  fprintf(fout, "gpgpu_n_param_mem_insn = %d\n", gpgpu_n_param_insn);

  fprintf(fout, "gpgpu_n_shmem_bkconflict = %d\n", gpgpu_n_shmem_bkconflict);
  fprintf(fout, "gpgpu_n_l1cache_bkconflict = %d\n",
          gpgpu_n_l1cache_bkconflict);

  fprintf(fout, "gpgpu_n_intrawarp_mshr_merge = %d\n",
          gpgpu_n_intrawarp_mshr_merge);
  fprintf(fout, "gpgpu_n_cmem_portconflict = %d\n", gpgpu_n_cmem_portconflict);

  fprintf(fout, "gpgpu_stall_shd_mem[c_mem][resource_stall] = %d\n",
          gpu_stall_shd_mem_breakdown[C_MEM][BK_CONF]);
  fprintf(fout, "gpgpu_stall_shd_mem[s_mem][bk_conf] = %d\n",
          gpu_stall_shd_mem_breakdown[S_MEM][BK_CONF]);
  fprintf(fout, "gpgpu_stall_shd_mem[s_mem][data_port_stall] = %d\n",
          gpu_stall_shd_mem_breakdown[S_MEM][DATA_PORT_STALL]);
  fprintf(
      fout, "gpgpu_stall_shd_mem[gl_mem][resource_stall] = %d\n",
      gpu_stall_shd_mem_breakdown[G_MEM_LD][BK_CONF] +
          gpu_stall_shd_mem_breakdown[G_MEM_ST][BK_CONF] +
          gpu_stall_shd_mem_breakdown[L_MEM_LD][BK_CONF] +
          gpu_stall_shd_mem_breakdown[L_MEM_ST][BK_CONF]);  // coalescing stall
                                                            // at data cache
  fprintf(
      fout, "gpgpu_stall_shd_mem[gl_mem][coal_stall] = %d\n",
      gpu_stall_shd_mem_breakdown[G_MEM_LD][COAL_STALL] +
          gpu_stall_shd_mem_breakdown[G_MEM_ST][COAL_STALL] +
          gpu_stall_shd_mem_breakdown[L_MEM_LD][COAL_STALL] +
          gpu_stall_shd_mem_breakdown[L_MEM_ST]
                                     [COAL_STALL]);  // coalescing stall + bank
                                                     // conflict at data cache
  fprintf(fout, "gpgpu_stall_shd_mem[gl_mem][data_port_stall] = %d\n",
          gpu_stall_shd_mem_breakdown[G_MEM_LD][DATA_PORT_STALL] +
              gpu_stall_shd_mem_breakdown[G_MEM_ST][DATA_PORT_STALL] +
              gpu_stall_shd_mem_breakdown[L_MEM_LD][DATA_PORT_STALL] +
              gpu_stall_shd_mem_breakdown[L_MEM_ST]
                                         [DATA_PORT_STALL]);  // data port stall
                                                              // at data cache

  fprintf(fout, "gpu_reg_bank_conflict_stalls = %d\n",
          gpu_reg_bank_conflict_stalls);

  fprintf(fout, "Warp Occupancy Distribution:\n");
  fprintf(fout, "Stall:%d\t", shader_cycle_distro[2]);
  fprintf(fout, "W0_Idle:%d\t", shader_cycle_distro[0]);
  fprintf(fout, "W0_Scoreboard:%d", shader_cycle_distro[1]);
  for (unsigned i = 3; i < m_config->warp_size + 3; i++)
    fprintf(fout, "\tW%d:%d", i - 2, shader_cycle_distro[i]);
  fprintf(fout, "\n");
  fprintf(fout, "single_issue_nums: ");
  for (unsigned i = 0; i < m_config->gpgpu_num_sched_per_core; i++)
    fprintf(fout, "WS%d:%d\t", i, single_issue_nums[i]);
  fprintf(fout, "\n");
  fprintf(fout, "dual_issue_nums: ");
  for (unsigned i = 0; i < m_config->gpgpu_num_sched_per_core; i++)
    fprintf(fout, "WS%d:%d\t", i, dual_issue_nums[i]);
  fprintf(fout, "\n");

  fprintf(fout, "WGMMA RF Traffic:\n");
  fprintf(fout, "  token_events = %llu\n", wgmma_collector_token_events);
  fprintf(fout, "  tokens_added_bytes = %llu\n",
          wgmma_collector_tokens_added);
  fprintf(fout, "  tokens_drained_bytes = %llu\n",
          wgmma_collector_tokens_drained);
  fprintf(fout, "  max_backlog_bytes = %llu\n",
          wgmma_collector_max_backlog);
  fprintf(fout, "  active_cycles = %llu\n",
          wgmma_collector_active_cycles);

  static const char *tcgen05_op_labels[] = {"mma", "cp", "shift", "ld", "st"};
  fprintf(fout, "TCGen05 Timing:\n");
  for (unsigned i = 0; i < flash_gpgpu_sim::TCGEN05_TIMING_OP_COUNT; ++i) {
    fprintf(fout, "  %s_issued = %llu\n", tcgen05_op_labels[i],
            tcgen05_issued[i]);
    fprintf(fout, "  %s_completed = %llu\n", tcgen05_op_labels[i],
            tcgen05_completed[i]);
  }
  fprintf(fout, "  backend_busy_cycles = %llu\n", tcgen05_backend_busy_cycles);
  fprintf(fout, "  recurrence_table_ops = %llu\n",
          tcgen05_recurrence_table_ops);
  fprintf(fout, "  recurrence_fallback_ops = %llu\n",
          tcgen05_recurrence_fallback_ops);
  fprintf(fout, "  shared_read_bytes = %llu\n", tcgen05_shared_read_bytes);
  fprintf(fout, "  tma_shared_write_bytes = %llu\n", tma_shared_write_bytes);
  fprintf(fout, "  lsu_shared_write_denied_bytes = %llu\n",
          lsu_shared_write_denied_bytes);
  fprintf(fout, "  shared_read_cycles = %llu\n", tcgen05_shared_read_cycles);
  fprintf(fout, "  lsu_read_denied_bytes = %llu\n",
          tcgen05_lsu_read_denied_bytes);
  fprintf(fout, "  queue_full_stall_cycles = %llu\n",
          tcgen05_queue_full_stall_cycles);
  fprintf(fout, "  issue_interval_stall_cycles = %llu\n",
          tcgen05_issue_interval_stall_cycles);
  fprintf(fout, "  commit_wait_cycles = %llu\n", tcgen05_commit_wait_cycles);
  fprintf(fout, "  ld_wait_cycles = %llu\n", tcgen05_ld_wait_cycles);
  fprintf(fout, "  st_wait_cycles = %llu\n", tcgen05_st_wait_cycles);
  fprintf(fout, "  max_queue_occupancy = %llu\n", tcgen05_max_queue_occupancy);

  fprintf(fout, "MBarrier Try-Wait Timing:\n");
  fprintf(fout, "  logical_trywait = %llu\n", mbarrier_logical_trywait);
  fprintf(fout, "  immediate_true = %llu\n", mbarrier_immediate_true);
  fprintf(fout, "  suspended_waits = %llu\n", mbarrier_suspended_waits);
  fprintf(fout, "  rechecks = %llu\n", mbarrier_rechecks);
  fprintf(fout, "  true_after_suspend = %llu\n", mbarrier_true_after_suspend);
  fprintf(fout, "  timeout_false = %llu\n", mbarrier_timeout_false);
  fprintf(fout, "  phase_wakeups = %llu\n", mbarrier_phase_wakeups);
  fprintf(fout, "  phase_wakeup_cycles = %llu\n",
          mbarrier_phase_wakeup_cycles);
  fprintf(fout, "  sleep_cycles = %llu\n", mbarrier_sleep_cycles);
  fprintf(fout, "Native Fixed-Latency RF:\n");
  fprintf(fout, "  allocate_evaluations = %llu\n",
          native_rf_allocate_evaluations);
  fprintf(fout, "  allocate_conflicts = %llu\n",
          native_rf_allocate_conflicts);
  fprintf(fout, "  instructions = %llu\n", native_rf_instructions);
  fprintf(fout, "  physical_reads = %llu\n", native_rf_physical_reads);
  fprintf(fout, "  reuse_hits = %llu\n", native_rf_reuse_hits);
  fprintf(fout, "  result_queue_stalls = %llu\n",
          native_rf_result_queue_stalls);
  fprintf(fout, "  results_enqueued = %llu\n",
          native_rf_results_enqueued);
  fprintf(fout, "  result_writeback_stall_cycles = %llu\n",
          native_rf_result_writeback_stall_cycles);
  fprintf(fout, "  writeback_bank_stall_cycles = %llu\n",
          native_rf_writeback_bank_stall_cycles);
  fprintf(fout, "  physical_writes = %llu\n", native_rf_physical_writes);

  // NCU-style warp stall breakdown
  {
    static const char *stall_labels[NUM_STALL_REASONS] = {
        "Selected",        "NoInstruction",    "Barrier",
        "Membar",          "WaitTMA",          "WaitWGMMA",
        "WaitTCGen05",     "Atomic",           "SB_MemGlobal",
        "SB_MemShared",
        "SB_TensorCore",   "SB_SpInt",         "SB_Sfu",
        "SB_Tma",          "SB_Other",         "MathPipeThrottle",
        "MioThrottle",     "PipeStallOther",   "NotSelected",
    };
    unsigned long long total = 0;
    for (int i = 0; i < NUM_STALL_REASONS; i++)
      total += warp_stall_counts[i];
    fprintf(fout, "Warp Stall Breakdown:\n");
    for (int i = 0; i < NUM_STALL_REASONS; i++) {
      fprintf(fout, "  %-22s %12llu  %5.1f%%\n", stall_labels[i],
              warp_stall_counts[i],
              total ? 100.0 * warp_stall_counts[i] / total : 0.0);
    }
    fprintf(fout, "  Total warp-scheduler samples: %llu\n", total);
  }

  m_outgoing_traffic_stats->print(fout);
  m_incoming_traffic_stats->print(fout);
}

void shader_core_stats::event_warp_issued(unsigned s_id, unsigned warp_id,
                                          unsigned num_issued,
                                          unsigned dynamic_warp_id) {
  assert(warp_id <= m_config->max_warps_per_shader);
  for (unsigned i = 0; i < num_issued; ++i) {
    if (m_shader_dynamic_warp_issue_distro[s_id].size() <= dynamic_warp_id) {
      m_shader_dynamic_warp_issue_distro[s_id].resize(dynamic_warp_id + 1);
    }
    ++m_shader_dynamic_warp_issue_distro[s_id][dynamic_warp_id];
    if (m_shader_warp_slot_issue_distro[s_id].size() <= warp_id) {
      m_shader_warp_slot_issue_distro[s_id].resize(warp_id + 1);
    }
    ++m_shader_warp_slot_issue_distro[s_id][warp_id];
  }
}

void shader_core_stats::visualizer_print(gzFile visualizer_file) {
  // warp divergence breakdown
  gzprintf(visualizer_file, "WarpDivergenceBreakdown:");
  unsigned int total = 0;
  unsigned int cf =
      (m_config->gpgpu_warpdistro_shader == -1) ? m_config->num_shader() : 1;
  gzprintf(visualizer_file, " %d",
           (shader_cycle_distro[0] - last_shader_cycle_distro[0]) / cf);
  gzprintf(visualizer_file, " %d",
           (shader_cycle_distro[1] - last_shader_cycle_distro[1]) / cf);
  gzprintf(visualizer_file, " %d",
           (shader_cycle_distro[2] - last_shader_cycle_distro[2]) / cf);
  for (unsigned i = 0; i < m_config->warp_size + 3; i++) {
    if (i >= 3) {
      total += (shader_cycle_distro[i] - last_shader_cycle_distro[i]);
      if (((i - 3) % (m_config->warp_size / 8)) ==
          ((m_config->warp_size / 8) - 1)) {
        gzprintf(visualizer_file, " %d", total / cf);
        total = 0;
      }
    }
    last_shader_cycle_distro[i] = shader_cycle_distro[i];
  }
  gzprintf(visualizer_file, "\n");

  gzprintf(visualizer_file, "ctas_completed: %d\n", ctas_completed);
  ctas_completed = 0;
  // warp issue breakdown
  unsigned sid = m_config->gpgpu_warp_issue_shader;
  unsigned count = 0;
  unsigned warp_id_issued_sum = 0;
  gzprintf(visualizer_file, "WarpIssueSlotBreakdown:");
  if (m_shader_warp_slot_issue_distro[sid].size() > 0) {
    for (std::vector<unsigned>::const_iterator iter =
             m_shader_warp_slot_issue_distro[sid].begin();
         iter != m_shader_warp_slot_issue_distro[sid].end(); iter++, count++) {
      unsigned diff = count < m_last_shader_warp_slot_issue_distro.size()
                          ? *iter - m_last_shader_warp_slot_issue_distro[count]
                          : *iter;
      gzprintf(visualizer_file, " %d", diff);
      warp_id_issued_sum += diff;
    }
    m_last_shader_warp_slot_issue_distro = m_shader_warp_slot_issue_distro[sid];
  } else {
    gzprintf(visualizer_file, " 0");
  }
  gzprintf(visualizer_file, "\n");

#define DYNAMIC_WARP_PRINT_RESOLUTION 32
  unsigned total_issued_this_resolution = 0;
  unsigned dynamic_id_issued_sum = 0;
  count = 0;
  gzprintf(visualizer_file, "WarpIssueDynamicIdBreakdown:");
  if (m_shader_dynamic_warp_issue_distro[sid].size() > 0) {
    for (std::vector<unsigned>::const_iterator iter =
             m_shader_dynamic_warp_issue_distro[sid].begin();
         iter != m_shader_dynamic_warp_issue_distro[sid].end();
         iter++, count++) {
      unsigned diff =
          count < m_last_shader_dynamic_warp_issue_distro.size()
              ? *iter - m_last_shader_dynamic_warp_issue_distro[count]
              : *iter;
      total_issued_this_resolution += diff;
      if ((count + 1) % DYNAMIC_WARP_PRINT_RESOLUTION == 0) {
        gzprintf(visualizer_file, " %d", total_issued_this_resolution);
        dynamic_id_issued_sum += total_issued_this_resolution;
        total_issued_this_resolution = 0;
      }
    }
    if (count % DYNAMIC_WARP_PRINT_RESOLUTION != 0) {
      gzprintf(visualizer_file, " %d", total_issued_this_resolution);
      dynamic_id_issued_sum += total_issued_this_resolution;
    }
    m_last_shader_dynamic_warp_issue_distro =
        m_shader_dynamic_warp_issue_distro[sid];
    assert(warp_id_issued_sum == dynamic_id_issued_sum);
  } else {
    gzprintf(visualizer_file, " 0");
  }
  gzprintf(visualizer_file, "\n");

  // overall cache miss rates
  gzprintf(visualizer_file, "gpgpu_n_l1cache_bkconflict: %d\n",
           gpgpu_n_l1cache_bkconflict);
  gzprintf(visualizer_file, "gpgpu_n_shmem_bkconflict: %d\n",
           gpgpu_n_shmem_bkconflict);

  // instruction count per shader core
  gzprintf(visualizer_file, "shaderinsncount:  ");
  for (unsigned i = 0; i < m_config->num_shader(); i++)
    gzprintf(visualizer_file, "%u ", m_num_sim_insn[i]);
  gzprintf(visualizer_file, "\n");
  // warp instruction count per shader core
  gzprintf(visualizer_file, "shaderwarpinsncount:  ");
  for (unsigned i = 0; i < m_config->num_shader(); i++)
    gzprintf(visualizer_file, "%u ", m_num_sim_winsn[i]);
  gzprintf(visualizer_file, "\n");
  // warp divergence per shader core
  gzprintf(visualizer_file, "shaderwarpdiv: ");
  for (unsigned i = 0; i < m_config->num_shader(); i++)
    gzprintf(visualizer_file, "%u ", m_n_diverge[i]);
  gzprintf(visualizer_file, "\n");
}

#define PROGRAM_MEM_START                                      \
  0xF0000000 /* should be distinct from other memory spaces... \
                check ptx_ir.h to verify this does not overlap \
                other memory spaces */

void shader_core_ctx::decode() {
  if (m_inst_fetch_buffer.m_valid) {
    if (m_warp[m_inst_fetch_buffer.m_warp_id]->functional_done()) {
      m_inst_fetch_buffer.m_valid = false;
      return;
    }
    // decode 1 or 2 instructions and place them into ibuffer
    address_type pc = m_inst_fetch_buffer.m_pc;
    const warp_inst_t *pI1 = get_next_inst(m_inst_fetch_buffer.m_warp_id, pc);
    m_warp[m_inst_fetch_buffer.m_warp_id]->ibuffer_fill(0, pI1);
    m_warp[m_inst_fetch_buffer.m_warp_id]->inc_inst_in_pipeline();
    if (pI1) {
      m_stats->m_num_decoded_insn[m_sid]++;
      if ((pI1->oprnd_type == INT_OP) ||
          (pI1->oprnd_type == UN_OP)) {  // these counters get added up in mcPat
                                         // to compute scheduler power
        m_stats->m_num_INTdecoded_insn[m_sid]++;
      } else if (pI1->oprnd_type == FP_OP) {
        m_stats->m_num_FPdecoded_insn[m_sid]++;
      }
      const warp_inst_t *pI2 =
          get_next_inst(m_inst_fetch_buffer.m_warp_id, pc + pI1->isize);
      if (pI2) {
        m_warp[m_inst_fetch_buffer.m_warp_id]->ibuffer_fill(1, pI2);
        m_warp[m_inst_fetch_buffer.m_warp_id]->inc_inst_in_pipeline();
        m_stats->m_num_decoded_insn[m_sid]++;
        if ((pI1->oprnd_type == INT_OP) ||
            (pI1->oprnd_type == UN_OP)) {  // these counters get added up in
                                           // mcPat to compute scheduler power
          m_stats->m_num_INTdecoded_insn[m_sid]++;
        } else if (pI2->oprnd_type == FP_OP) {
          m_stats->m_num_FPdecoded_insn[m_sid]++;
        }
      }
    }
    m_inst_fetch_buffer.m_valid = false;
  }
}

void shader_core_ctx::fetch() {
  bool demand_reservation_failed = false;
  if (!m_inst_fetch_buffer.m_valid) {
    bool delivered_demand_response = false;
    while (m_L1I->access_ready() && !delivered_demand_response) {
      mem_fetch *mf = m_L1I->next_access();
      if (mf->is_instruction_prefetch()) {
        m_instruction_prefetcher->fill(mf);
        delete mf;
        continue;
      }
      m_warp[mf->get_wid()]->clear_imiss_pending();
      if (m_warp[mf->get_wid()]->functional_done()) {
        delete mf;
        continue;
      }
      const flash_gpgpu_sim::instruction_address_mapper mapper(
          m_config->icache_address_scale,
          m_config->m_L1I_config.get_line_sz());
      m_inst_fetch_buffer =
          ifetch_buffer_t(m_warp[mf->get_wid()]->get_pc(),
                          mapper.functional_bytes(mf->get_access_size()),
                          mf->get_wid());
      assert(m_warp[mf->get_wid()]->get_pc() ==
             mapper.functional_pc(mf->get_addr(), PROGRAM_MEM_START));
      m_inst_fetch_buffer.m_valid = true;
      m_warp[mf->get_wid()]->set_last_fetch(m_gpu->gpu_sim_cycle);
      delete mf;
      delivered_demand_response = true;
    }
    if (!delivered_demand_response) {
      // find an active warp with space in instruction buffer that is not
      // already waiting on a cache miss and get next 1-2 instructions from
      // i-cache...
      for (unsigned i = 0; i < m_config->max_warps_per_shader; i++) {
        unsigned warp_id =
            (m_last_warp_fetched + 1 + i) % m_config->max_warps_per_shader;

        // this code checks if this warp has finished executing and can be
        // reclaimed
        if (m_warp[warp_id]->hardware_done() &&
            !m_scoreboard->pendingWrites(warp_id) &&
            !m_warp[warp_id]->done_exit()) {
          bool did_exit = false;
          for (unsigned t = 0; t < m_config->warp_size; t++) {
            unsigned tid = warp_id * m_config->warp_size + t;
            if (m_threadState[tid].m_active == true) {
              m_threadState[tid].m_active = false;
              unsigned cta_id = m_warp[warp_id]->get_cta_id();
              if (m_thread[tid] == NULL) {
                register_cta_thread_exit(cta_id,
                                         m_warp[warp_id]->get_kernel_info());
              } else {
                register_cta_thread_exit(cta_id,
                                         &(m_thread[tid]->get_kernel()));
              }
              m_not_completed -= 1;
              m_active_threads.reset(tid);
              did_exit = true;
            }
          }
          if (did_exit) m_warp[warp_id]->set_done_exit();
          --m_active_warps;
          assert(m_active_warps >= 0);
        }

        // this code fetches instructions from the i-cache or generates memory
        if (!m_warp[warp_id]->functional_done() &&
            !m_warp[warp_id]->imiss_pending() &&
            m_warp[warp_id]->ibuffer_empty()) {
          const uint64_t fetch_cycle =
              m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle;
          if (!m_warp[warp_id]->instruction_fetch_ready(fetch_cycle))
            continue;
          address_type pc;
          pc = m_warp[warp_id]->get_pc();
          const flash_gpgpu_sim::instruction_address_mapper mapper(
              m_config->icache_address_scale,
              m_config->m_L1I_config.get_line_sz());
          const flash_gpgpu_sim::instruction_fetch_mapping fetch =
              mapper.map_fetch(pc, 16, PROGRAM_MEM_START);

          // TODO: replace with use of allocator
          // mem_fetch *mf = m_mem_fetch_allocator->alloc()
          mem_access_t acc(INST_ACC_R, fetch.cache_address, fetch.cache_bytes,
                           false, m_gpu->gpgpu_ctx);
          mem_fetch *mf = new mem_fetch(
              acc, NULL, m_warp[warp_id]->get_kernel_info()->get_streamID(),
              READ_PACKET_SIZE, warp_id, m_sid, m_tpc, m_memory_config,
              m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle);
          std::list<cache_event> events;
          enum cache_request_status status;
          if (m_config->perfect_instruction_cache()) {
            status = HIT;
            shader_cache_access_log(m_sid, INSTRUCTION, 0);
          } else {
            status = m_L1I->access(
                (new_addr_type)fetch.cache_address, mf,
                m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle, events);
          }

          if (m_instruction_prefetcher->enabled() &&
              status != RESERVATION_FAIL) {
            kernel_info_t *kernel = m_warp[warp_id]->get_kernel_info();
            m_instruction_prefetcher->observe_demand(
                kernel->get_uid(), kernel->get_streamID(),
                fetch.cache_address, status == MISS);
          }

          if (status == MISS) {
            m_last_warp_fetched = warp_id;
            m_warp[warp_id]->set_imiss_pending();
            m_warp[warp_id]->set_last_fetch(m_gpu->gpu_sim_cycle);
          } else if (status == HIT) {
            m_last_warp_fetched = warp_id;
            m_inst_fetch_buffer =
                ifetch_buffer_t(pc, fetch.functional_bytes, warp_id);
            m_warp[warp_id]->set_last_fetch(m_gpu->gpu_sim_cycle);
            delete mf;
          } else {
            m_last_warp_fetched = warp_id;
            assert(status == RESERVATION_FAIL);
            demand_reservation_failed = true;
            delete mf;
          }
          break;
        }
      }
    }
  }

  m_L1I->cycle();
  // Preserve the historical cadence: once per fetch invocation.
  m_instruction_prefetcher->cycle(demand_reservation_failed);
}

static unsigned long long scheduler_issue_mask_bit(unsigned sch_id) {
  assert(sch_id < 8 * sizeof(unsigned long long));
  return 1ULL << sch_id;
}

static unsigned long long all_scheduler_issue_mask(unsigned num_sched) {
  assert(num_sched > 0 && num_sched < 8 * sizeof(unsigned long long));
  return (1ULL << num_sched) - 1ULL;
}

bool shader_core_ctx::tcgen05_frontend_available(
    const warp_inst_t *inst, const active_mask_t &active_mask, uint64_t cycle,
    unsigned warp_id, unsigned partition) {
  const int opcode = flash_gpgpu_sim::tcgen05_opcode(inst);
  if (!flash_gpgpu_sim::is_tcgen05_timing_data_op(opcode)) return true;
  if (!active_mask.any()) return true;
  if (opcode == TCGEN05_LD_OP || opcode == TCGEN05_ST_OP) {
    const auto op = flash_gpgpu_sim::tcgen05_timing_op(inst, nullptr, m_config);
    return m_tcgen05.can_enqueue(op.kind, cycle,
                                 op.partitioned_mem ? partition : ~0u);
  }
  flash_gpgpu_sim::tcgen05_thread_stream_key_t owner;
  owner.hw_cta_id = m_warp[warp_id]->get_cta_id();
  owner.warp_id = warp_id;
  const auto *ptx = dynamic_cast<const ptx_instruction *>(inst);
  owner.cta_group = ptx ? flash_gpgpu_sim::tcgen05_cta_group(ptx)
                        : inst->tcgen05_info.cta_group;
  for (unsigned lane = 0; lane < m_config->warp_size; ++lane) {
    if (!active_mask.test(lane)) continue;
    owner.lane_id = lane;
    if (!m_tcgen05.can_enqueue(flash_gpgpu_sim::tcgen05_timing_kind(opcode),
                               cycle, ~0u, &owner))
      return false;
    if (!ptx) break;
  }
  return true;
}

static const inst_t::wgmma_static_info_t &wgmma_info(
    const warp_inst_t *inst) {
  assert(inst != NULL);
  return inst->get_wgmma_static_info();
}

static bool wgmma_collector_debug_enabled() {
  static int enabled = -1;
  if (enabled < 0)
    enabled = getenv("GPGPU_SIM_WGMMA_COLLECTOR_DEBUG") ? 1 : 0;
  return enabled != 0;
}

static bool wgmma_collector_debug_take_slot() {
  static unsigned long long prints = 0;
  if (!wgmma_collector_debug_enabled())
    return false;
  if (prints >= 128)
    return false;
  prints++;
  return true;
}

bool shader_core_ctx::can_issue_wgmma_warpgroup(
    const unsigned *warp_ids, unsigned count, register_set &pipe_reg_set,
    const warp_inst_t *inst, const char **reason) const {
  if (count != WGMMA_WARPGROUP_SIZE) {
    if (reason) *reason = "WGMMA_GROUP_SIZE";
    return false;
  }
  if (m_config->gpgpu_num_sched_per_core != WGMMA_WARPGROUP_SIZE) {
    fprintf(stderr,
            "\nGPGPU-Sim configuration error: WGMMA requires exactly %u "
            "warp schedulers per core, but -gpgpu_num_sched_per_core is %u.\n",
            WGMMA_WARPGROUP_SIZE,
            m_config->gpgpu_num_sched_per_core);
    fflush(stderr);
    abort();
  }
  if (m_wgmma_issued_this_cycle || m_subpartition_issue_mask != 0) {
    if (reason) *reason = "WGMMA_ALL_SCHED_BUSY";
    return false;
  }
  const unsigned long long now = m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle;
  if (!m_wgmma.issue_chain_ready(inst, now)) {
    if (reason) *reason = "WGMMA_INIT_INTERVAL";
    return false;
  }
  const unsigned representative_warp_id = warp_ids[0];
  const unsigned cta_id = m_warp[representative_warp_id]->get_cta_id();
  const unsigned warpgroup_id =
      wgmma_cta_warpgroup_id(representative_warp_id);
  if (!m_wgmma.admission_queue_ready(cta_id, warpgroup_id, inst)) {
    if (reason) *reason = "WGMMA_ADMISSION_QUEUE";
    return false;
  }
  if (!m_wgmma.accumulator_queue_ready(
          cta_id, warpgroup_id, inst))
    {
      if (reason) *reason = "WGMMA_ACCUM_QUEUE";
      return false;
    }

  unsigned long long participant_sched_mask = 0;
  for (unsigned i = 0; i < count; ++i) {
    unsigned participant_sched_id =
        warp_ids[i] % m_config->gpgpu_num_sched_per_core;
    unsigned long long bit = scheduler_issue_mask_bit(participant_sched_id);
    if (participant_sched_mask & bit) {
      if (reason) *reason = "WGMMA_SCHED_ALIAS";
      return false;
    }
    participant_sched_mask |= bit;
    if (!pipe_reg_set.has_free(m_config->sub_core_model, participant_sched_id)) {
      if (reason) *reason = "WGMMA_TENSOR_PIPE";
      return false;
    }
  }

  const bool all_schedulers =
      participant_sched_mask ==
      all_scheduler_issue_mask(m_config->gpgpu_num_sched_per_core);
  if (!all_schedulers && reason) *reason = "WGMMA_SCHED_MASK";
  return all_schedulers;
}

shader_core_ctx::wgmma_arrival_status_t
shader_core_ctx::register_wgmma_warp_arrival(
    unsigned warp_id, const unsigned *warp_ids, unsigned count,
    register_set &pipe_reg_set, const warp_inst_t *inst, unsigned sch_id,
    const char **reason) {
  assert(m_config->gpgpu_wgmma_warp_arrival_model);
  if (count != WGMMA_WARPGROUP_SIZE) {
    if (reason) *reason = "WGMMA_GROUP_SIZE";
    return WGMMA_ARRIVAL_STALL;
  }
  if (m_config->gpgpu_num_sched_per_core != WGMMA_WARPGROUP_SIZE) {
    fprintf(stderr,
            "\nGPGPU-Sim configuration error: the WGMMA warp-arrival model "
            "requires exactly %u warp schedulers per core, but "
            "-gpgpu_num_sched_per_core is %u.\n",
            WGMMA_WARPGROUP_SIZE,
            m_config->gpgpu_num_sched_per_core);
    fflush(stderr);
    abort();
  }

  const unsigned cta_id = m_warp[warp_id]->get_cta_id();
  const unsigned warpgroup_id = wgmma_cta_warpgroup_id(warp_id);
  const wgmma_arrival_key_t key = std::make_pair(cta_id, warpgroup_id);
  std::map<wgmma_arrival_key_t, wgmma_arrival_state_t>::iterator state_it =
      m_wgmma_warp_arrivals.find(key);
  if (state_it == m_wgmma_warp_arrivals.end()) {
    wgmma_arrival_state_t state;
    state.pc = inst->pc;
    for (unsigned i = 0; i < count; ++i) state.warp_ids[i] = warp_ids[i];
    state_it = m_wgmma_warp_arrivals.insert(std::make_pair(key, state)).first;
  }

  wgmma_arrival_state_t &state = state_it->second;
  if (state.pc != inst->pc) {
    if (reason) *reason = "WGMMA_PREVIOUS_RENDEZVOUS";
    return WGMMA_ARRIVAL_STALL;
  }

  unsigned slot = WGMMA_WARPGROUP_SIZE;
  for (unsigned i = 0; i < count; ++i) {
    if (state.warp_ids[i] != warp_ids[i]) {
      if (reason) *reason = "WGMMA_PARTICIPANT_CHANGE";
      return WGMMA_ARRIVAL_STALL;
    }
    if (warp_ids[i] == warp_id) slot = i;
  }
  assert(slot < WGMMA_WARPGROUP_SIZE);
  const unsigned bit = 1u << slot;
  if (state.arrived_mask & bit) {
    if (reason) *reason = "WGMMA_DUPLICATE_ARRIVAL";
    return WGMMA_ARRIVAL_STALL;
  }

  const unsigned full_mask = (1u << WGMMA_WARPGROUP_SIZE) - 1u;
  const unsigned prospective_mask = state.arrived_mask | bit;
  if (prospective_mask != full_mask) {
    state.arrived_mask = prospective_mask;
    state.waiting_mask |= bit;
    mark_scheduler_issued(sch_id);
    m_barriers.wait_wgmma_arrival(warp_id);
    if (reason) *reason = "WGMMA_RENDEZVOUS";
    return WGMMA_ARRIVAL_LATCHED;
  }

  // Arrival is per warp, but native evidence does not imply that dispatch is
  // a one-subcore operation.  Once all four warps have arrived, retain the
  // existing collective admission rule: all four scheduler issue slots and
  // tensor-pipe partitions must be available together.
  if (!can_issue_wgmma_warpgroup(warp_ids, count, pipe_reg_set, inst, reason))
    return WGMMA_ARRIVAL_STALL;

  state.arrived_mask = prospective_mask;
  return WGMMA_ARRIVAL_COMPLETE;
}

void shader_core_ctx::release_wgmma_warp_arrivals(unsigned cta_id,
                                                   unsigned warpgroup_id) {
  const wgmma_arrival_key_t key = std::make_pair(cta_id, warpgroup_id);
  std::map<wgmma_arrival_key_t, wgmma_arrival_state_t>::iterator state_it =
      m_wgmma_warp_arrivals.find(key);
  assert(state_it != m_wgmma_warp_arrivals.end());
  const wgmma_arrival_state_t &state = state_it->second;
  const unsigned full_mask = (1u << WGMMA_WARPGROUP_SIZE) - 1u;
  assert(state.arrived_mask == full_mask);
  for (unsigned i = 0; i < WGMMA_WARPGROUP_SIZE; ++i) {
    if (state.waiting_mask & (1u << i))
      m_barriers.release_wgmma_arrival(state.warp_ids[i]);
  }
  m_wgmma_warp_arrivals.erase(state_it);
}

void shader_core_ctx::cleanup_wgmma_warp_arrivals(unsigned cta_id) {
  for (std::map<wgmma_arrival_key_t, wgmma_arrival_state_t>::iterator it =
           m_wgmma_warp_arrivals.begin();
       it != m_wgmma_warp_arrivals.end();) {
    if (it->first.first == cta_id)
      it = m_wgmma_warp_arrivals.erase(it);
    else
      ++it;
  }
}

unsigned shader_core_ctx::wgmma_cta_warpgroup_id(unsigned warp_id) const {
  int cta_warp_id = get_cta_warp_id(warp_id);
  assert(cta_warp_id >= 0);
  return (static_cast<unsigned>(cta_warp_id) / WGMMA_WARPGROUP_SIZE) *
         WGMMA_WARPGROUP_SIZE;
}

bool shader_core_ctx::wgmma_result_dispatch_can_issue(
    const warp_inst_t *inst, unsigned long long cycle,
    unsigned scheduler_id) {
  assert(inst != NULL);
  if (inst->get_wgmma_static_info().is_warpgroup_instruction())
    return true;

  // Result-side pressure is visible to arithmetic and scheduler-control
  // instructions, but not to the independent memory, TMA, or barrier paths.
  switch (inst->op) {
    case ALU_OP:
    case TENSOR_CORE_OP:
    case DP_OP:
    case SP_OP:
    case INTP_OP:
    case BRANCH_OP:
      return !m_wgmma.stalls_result_dispatch(cycle, scheduler_id);
    case SFU_OP:
    case ALU_SFU_OP:
      return !m_wgmma.stalls_result_dispatch(
          cycle, scheduler_id,
          m_config->gpgpu_wgmma_sfu_dispatch_pressure_percent);
    default:
      return true;
  }
}

void shader_core_ctx::mark_scheduler_issued(unsigned sch_id) {
  m_subpartition_issue_mask |= scheduler_issue_mask_bit(sch_id);
}

void shader_core_ctx::mark_wgmma_issued() {
  assert(m_subpartition_issue_mask == 0);
  m_wgmma_issued_this_cycle = true;
  m_subpartition_issue_mask =
      all_scheduler_issue_mask(m_config->gpgpu_num_sched_per_core);
}

unsigned long long shader_core_ctx::wgmma_rf_traffic_tokens(
    const warp_inst_t *inst) const {
  return flash_gpgpu_sim::wgmma_collector_token_bytes_from_inst(inst, m_config);
}

void shader_core_ctx::drain_wgmma_rf_traffic() {
  if (!m_config->gpgpu_wgmma_rf_traffic_enable)
    return;

  const unsigned long long backlog = m_wgmma.rf_traffic_backlog();
  if (backlog == 0)
    return;

  unsigned long long request = backlog;
  if (m_config->gpgpu_wgmma_rf_traffic_bytes_per_cycle > 0) {
    request = std::min<unsigned long long>(
        request, m_config->gpgpu_wgmma_rf_traffic_bytes_per_cycle);
  }

  if (m_config->gpgpu_wgmma_rf_traffic_share_read_budget) {
    unsigned budget = m_operand_collector.rf_read_budget_remaining();
    if (budget == 0)
      return;
    request = std::min<unsigned long long>(request, budget);
    const unsigned granted =
        m_operand_collector.consume_rf_read_budget(
            static_cast<unsigned>(request));
    request = granted;
  }

  if (request == 0)
    return;

  const unsigned long long drained = m_wgmma.drain_rf_traffic(request);
  m_stats->wgmma_collector_active_cycles++;
  m_stats->wgmma_collector_tokens_drained += drained;
  m_stats->wgmma_collector_max_backlog =
      std::max(m_stats->wgmma_collector_max_backlog,
               m_wgmma.rf_traffic_backlog());

  if (drained > 0) {
    SHADER_GPPRINTF(WGMMA_RF_TRAFFIC,
                   "drain request=%u drain=%llu backlog=%llu\n",
                   static_cast<unsigned>(request), drained,
                   m_wgmma.rf_traffic_backlog());
  }
}

void shader_core_ctx::issue_wgmma_warpgroup(register_set &pipe_reg_set,
                                            const warp_inst_t *next_inst,
                                            const unsigned *warp_ids,
                                            unsigned count, unsigned sch_id) {
  assert(count == WGMMA_WARPGROUP_SIZE);
  if (m_config->gpgpu_wgmma_warp_arrival_model) {
    release_wgmma_warp_arrivals(
        m_warp[warp_ids[0]]->get_cta_id(),
        wgmma_cta_warpgroup_id(warp_ids[0]));
    mark_wgmma_issued();
  } else {
    mark_wgmma_issued();
  }
  const unsigned long long rf_traffic_tokens =
      wgmma_rf_traffic_tokens(next_inst);
  const unsigned long long now = m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle;
  m_wgmma.record_issue_chain(next_inst, now);
  unsigned representative_warp_id = warp_ids[0];
  const active_mask_t &representative_mask =
      get_active_mask(representative_warp_id, next_inst);

  warp_inst_t **pipe_reg =
      pipe_reg_set.get_free(m_config->sub_core_model, sch_id);
  assert(pipe_reg);

  for (unsigned i = 0; i < count; ++i)
    m_warp[warp_ids[i]]->ibuffer_free();

  assert(next_inst->valid());
  **pipe_reg = *next_inst;
  (*pipe_reg)->issue(
      representative_mask, representative_warp_id,
      m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle,
      m_warp[representative_warp_id]->get_dynamic_warp_id(), sch_id,
      m_warp[representative_warp_id]->get_streamID());
  (*pipe_reg)->set_wgmma_warpgroup_info(warp_ids, count);
  unsigned compute_latency = (*pipe_reg)->wgmma_compute_latency;
  if (compute_latency == 0) compute_latency = (*pipe_reg)->latency;
  flash_gpgpu_sim::trace_wgmma_lifecycle(
      "REGISTER", (*pipe_reg)->get_uid(), m_sid, now, std::max(1u, compute_latency),
      (*pipe_reg)->wgmma_completion_tail_latency);
  m_wgmma.add_op(m_warp[representative_warp_id]->get_cta_id(),
                 wgmma_cta_warpgroup_id(representative_warp_id),
                 (*pipe_reg)->get_uid(), compute_latency,
                 (*pipe_reg)->wgmma_completion_tail_latency,
                 rf_traffic_tokens, (*pipe_reg)->arch_reg.dst[0],
                 (*pipe_reg)->get_wgmma_static_info()
                     .accumulator_bytes_per_thread);
  if ((*pipe_reg)->get_wgmma_static_info().commit_group_after_issue)
    m_wgmma.commit_group(m_warp[representative_warp_id]->get_cta_id(),
                         wgmma_cta_warpgroup_id(representative_warp_id));
  if (rf_traffic_tokens > 0) {
    m_stats->wgmma_collector_token_events++;
    m_stats->wgmma_collector_tokens_added += rf_traffic_tokens;
    m_stats->wgmma_collector_max_backlog =
        std::max(m_stats->wgmma_collector_max_backlog,
                 m_wgmma.rf_traffic_backlog());
    SHADER_GPPRINTF(WGMMA_RF_TRAFFIC, "token add=%llu backlog=%llu\n",
                   rf_traffic_tokens, m_wgmma.rf_traffic_backlog());
  }

  m_stats->shader_cycle_distro[2 + (*pipe_reg)->active_count()]++;

  for (unsigned i = 0; i < count; ++i) {
    unsigned warp_id = warp_ids[i];
    if (warp_id == representative_warp_id) {
      func_exec_inst(**pipe_reg);
  if (m_config->gpgpu_tma_instruction_issue_hold && (*pipe_reg)->get_active_mask().any() &&
      next_inst->tma_issue_form == inst_t::tma_issue_form_t::IMPLICIT &&
      !(next_inst->tma_explicit_elected_region && (*pipe_reg)->active_count() == 1)) {
    m_warp[warp_id]->tma_instruction_issue_hold().note_issue(
        m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle,
        m_config->gpgpu_tma_ptx_issue_hold_latency
            ? m_config->gpgpu_tma_ptx_issue_hold_latency : next_inst->latency,
        m_config->gpgpu_tma_ptx_issue_hold_interval
            ? m_config->gpgpu_tma_ptx_issue_hold_interval : next_inst->initiation_interval);
  }


      updateSIMTStack(warp_id, *pipe_reg);
    } else {
      warp_inst_t participant_inst = *next_inst;
      const active_mask_t &active_mask = get_active_mask(warp_id, next_inst);
      participant_inst.issue(
          active_mask, warp_id,
          m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle,
          m_warp[warp_id]->get_dynamic_warp_id(), sch_id,
          m_warp[warp_id]->get_streamID());
      execute_collective_participant(participant_inst);
      updateSIMTStack(warp_id, &participant_inst);
    }
    m_warp[warp_id]->instruction_dependency_issue(**pipe_reg, now);
    m_warp[warp_id]->set_next_pc(next_inst->pc + next_inst->isize);
  }

  // WGMMA is asynchronous: accumulator dst registers are not held in the
  // ordinary scoreboard. wait_group models completion visibility.
}

void shader_core_ctx::issue_wgmma_warpgroup_control(
    register_set &pipe_reg_set, const warp_inst_t *next_inst,
    const unsigned *warp_ids, unsigned count, unsigned sch_id) {
  assert(count == WGMMA_WARPGROUP_SIZE);
  mark_wgmma_issued();
  unsigned representative_warp_id = warp_ids[0];
  const active_mask_t &representative_mask =
      get_active_mask(representative_warp_id, next_inst);

  warp_inst_t **pipe_reg =
      pipe_reg_set.get_free(m_config->sub_core_model, sch_id);
  assert(pipe_reg);

  for (unsigned i = 0; i < count; ++i)
    m_warp[warp_ids[i]]->ibuffer_free();

  assert(next_inst->valid());
  **pipe_reg = *next_inst;
  (*pipe_reg)->issue(
      representative_mask, representative_warp_id,
      m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle,
      m_warp[representative_warp_id]->get_dynamic_warp_id(), sch_id,
      m_warp[representative_warp_id]->get_streamID());
  (*pipe_reg)->set_wgmma_warpgroup_info(warp_ids, count);

  m_stats->shader_cycle_distro[2 + (*pipe_reg)->active_count()]++;

  for (unsigned i = 0; i < count; ++i) {
    unsigned warp_id = warp_ids[i];
    if (warp_id == representative_warp_id) {
      func_exec_inst(**pipe_reg);
      updateSIMTStack(warp_id, *pipe_reg);
    } else {
      warp_inst_t participant_inst = *next_inst;
      const active_mask_t &active_mask = get_active_mask(warp_id, next_inst);
      participant_inst.issue(
          active_mask, warp_id,
          m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle,
          m_warp[warp_id]->get_dynamic_warp_id(), sch_id,
          m_warp[warp_id]->get_streamID());
      execute_collective_participant(participant_inst);
      updateSIMTStack(warp_id, &participant_inst);
    }
    m_warp[warp_id]->instruction_dependency_issue(
        **pipe_reg, m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle);
    m_warp[warp_id]->set_next_pc(next_inst->pc + next_inst->isize);
  }

  unsigned cta_id = m_warp[representative_warp_id]->get_cta_id();
  unsigned warpgroup_id = wgmma_cta_warpgroup_id(representative_warp_id);
  const inst_t::wgmma_static_info_t &info = wgmma_info(next_inst);
  if (info.operation == inst_t::wgmma_static_info_t::WGMMA_COMMIT_GROUP) {
    m_wgmma.commit_group(cta_id, warpgroup_id);
  } else {
    assert(info.operation == inst_t::wgmma_static_info_t::WGMMA_WAIT_GROUP);
    m_wgmma.wait_group(cta_id, warpgroup_id,
                       flash_gpgpu_sim::wgmma_wait_group_num_from_inst(next_inst),
                       warp_ids, count);
  }

  // wgmma.commit_group/wait_group have no architectural register output.
}

bool shader_core_ctx::tma_frontend_available(
    const warp_inst_t *inst, const active_mask_t &active_mask) const {
  assert(inst != nullptr);
  if (!active_mask.any()) return true;

  const auto tma_type = inst->get_tma_static_info().tma_type;
  if (tma_type == inst_t::tma_static_info_t::TMA_BULK_COMMIT ||
      tma_type == inst_t::tma_static_info_t::TMA_BULK_WAIT) {
    return true;
  }

  assert(m_tma != nullptr);
  return m_tma->can_accept_transaction();
}

bool shader_core_ctx::mio_queue_can_issue(const warp_inst_t &inst,
                                          unsigned scheduler_id,
                                          unsigned long long cycle) {
  const bool is_ldsm = inst.is_mio_client() &&
                       inst.op == TENSOR_CORE_LOAD_OP && inst.is_load() &&
                       inst.space.get_type() == shared_space;
  if (is_ldsm && !m_mio_ldsm_timing.can_issue(
                     scheduler_id, cycle,
                     m_config->gpgpu_mio_ldsm_issue_interval))
    return false;
  if (!inst.is_mio_client() || m_config->gpgpu_mio_queue_depth == 0)
    return true;
  assert(scheduler_id < m_mio_queue_occupancy.size());
  std::deque<unsigned long long> &release_cycles =
      m_mio_queue_release_cycles[scheduler_id];
  while (!release_cycles.empty() && release_cycles.front() < cycle) {
    assert(m_mio_queue_occupancy[scheduler_id] > 0);
    --m_mio_queue_occupancy[scheduler_id];
    release_cycles.pop_front();
  }
  return m_mio_queue_occupancy[scheduler_id] <
         m_config->gpgpu_mio_queue_depth;
}

void shader_core_ctx::mio_queue_reserve(const warp_inst_t &inst,
                                        unsigned scheduler_id,
                                        unsigned long long cycle) {
  const bool is_ldsm = inst.is_mio_client() &&
                       inst.op == TENSOR_CORE_LOAD_OP && inst.is_load() &&
                       inst.space.get_type() == shared_space;
  assert(mio_queue_can_issue(inst, scheduler_id, cycle));
  if (is_ldsm)
    m_mio_ldsm_timing.issue(scheduler_id, cycle,
                            m_config->gpgpu_mio_ldsm_issue_interval);
  if (!inst.is_mio_client() || m_config->gpgpu_mio_queue_depth == 0)
    return;
  ++m_mio_queue_occupancy[scheduler_id];
}

void shader_core_ctx::mio_queue_begin_service(const warp_inst_t &inst,
                                              unsigned long long cycle) {
  m_warp[inst.warp_id()]->instruction_dependency_begin_service(
      inst, cycle, m_config->gpgpu_sfu_to_sp_forwarding_latency,
      inst.is_mio_client() ? m_config->gpgpu_mio_read_barrier_latency : 0);
  if (!inst.is_mio_client() || m_config->gpgpu_mio_queue_depth == 0)
    return;
  const unsigned scheduler_id = inst.get_schd_id();
  assert(scheduler_id < m_mio_queue_occupancy.size());
  assert(m_mio_queue_occupancy[scheduler_id] >
         m_mio_queue_release_cycles[scheduler_id].size());
  // The active MIO slot remains occupied for one initiation interval. Since
  // execute precedes scheduler issue in a shader cycle, the strict retirement
  // test in mio_queue_can_issue makes the released slot visible next cycle.
  m_mio_queue_release_cycles[scheduler_id].push_back(
      cycle + inst.initiation_interval);
}

void shader_core_ctx::tma_begin_service(const warp_inst_t &inst,
                                        unsigned long long cycle) {
  m_warp[inst.warp_id()]->instruction_dependency_begin_service(
      inst, cycle, 0, m_config->gpgpu_tma_read_barrier_latency);
}

bool shader_core_ctx::cta_barrier_can_issue(
    const warp_inst_t &inst, unsigned long long cycle) const {
  if (inst.op == BARRIER_OP)
    return m_cta_barrier_timing.can_issue(
        cycle, m_config->gpgpu_cta_barrier_issue_interval);
  if (inst.op == MBARRIER_OP)
    return m_mbarrier_timing.can_issue(
        cycle, m_config->gpgpu_mbarrier_issue_interval);
  return true;
}

void shader_core_ctx::cta_barrier_reserve(const warp_inst_t &inst,
                                          unsigned long long cycle) {
  if (inst.op == BARRIER_OP)
    m_cta_barrier_timing.issue(
        cycle, m_config->gpgpu_cta_barrier_issue_interval);
  else if (inst.op == MBARRIER_OP)
    m_mbarrier_timing.issue(cycle,
                            m_config->gpgpu_mbarrier_issue_interval);
}

bool shader_core_ctx::tensor_core_scheduler_can_issue(
    const warp_inst_t &inst, unsigned scheduler_id,
    unsigned long long cycle) const {
  if (!m_config->gpgpu_tensor_core_scheduler_backpressure ||
      inst.op != TENSOR_CORE_OP ||
      inst.get_wgmma_static_info().is_warpgroup_instruction())
    return true;
  return m_tensor_core_admission_timing.can_issue(
      scheduler_id, cycle, inst.initiation_interval);
}

void shader_core_ctx::tensor_core_scheduler_reserve(
    const warp_inst_t &inst, unsigned scheduler_id,
    unsigned long long cycle) {
  assert(tensor_core_scheduler_can_issue(inst, scheduler_id, cycle));
  if (!m_config->gpgpu_tensor_core_scheduler_backpressure ||
      inst.op != TENSOR_CORE_OP ||
      inst.get_wgmma_static_info().is_warpgroup_instruction())
    return;
  m_tensor_core_admission_timing.issue(scheduler_id, cycle,
                                       inst.initiation_interval);
}

namespace {

bool uses_native_fixed_latency_register_file(const warp_inst_t &inst) {
  if (!inst.has_explicit_dependency_control() ||
      inst.get_register_file_source_count() == 0)
    return false;
  switch (inst.op) {
  case ALU_OP:
  case INTP_OP:
  case SP_OP:
  case DP_OP:
  case SFU_OP:
  case ALU_SFU_OP:
  case TENSOR_CORE_OP:
    return true;
  default:
    return false;
  }
}

bool uses_native_fixed_latency_result_queue(const warp_inst_t &inst) {
  if (!inst.has_explicit_dependency_control() ||
      inst.get_register_file_destination_count() == 0)
    return false;
  switch (inst.op) {
  case ALU_OP:
  case INTP_OP:
  case SP_OP:
  case DP_OP:
  case TENSOR_CORE_OP:
    return true;
  default:
    return false;
  }
}

bool uses_native_register_writeback(const warp_inst_t &inst) {
  return inst.has_explicit_dependency_control() &&
         inst.get_register_file_destination_count() != 0;
}

std::vector<unsigned> native_register_destinations(const warp_inst_t &inst) {
  std::vector<unsigned> result;
  result.reserve(inst.get_register_file_destination_count());
  for (unsigned index = 0;
       index < inst.get_register_file_destination_count(); ++index)
    result.push_back(inst.get_register_file_destination(index).reg);
  return result;
}

std::vector<flash_gpgpu_sim::native_register_file_timing::source_t>
native_register_sources(const warp_inst_t &inst, bool reuse_cache) {
  std::vector<flash_gpgpu_sim::native_register_file_timing::source_t> result;
  result.reserve(inst.get_register_file_source_count());
  for (unsigned index = 0; index < inst.get_register_file_source_count();
       ++index) {
    const inst_t::register_file_source_t &source =
        inst.get_register_file_source(index);
    result.push_back({source.reg, source.slot, source.retain, reuse_cache});
  }
  return result;
}

} // namespace

bool shader_core_ctx::native_register_file_can_issue(
    const warp_inst_t &inst, unsigned dynamic_warp_id,
    unsigned scheduler_id) const {
  if (!m_config->gpgpu_native_fixed_latency_rf)
    return true;
  assert(scheduler_id < m_native_register_files.size());
  if (uses_native_fixed_latency_register_file(inst)) {
    const auto allocation = m_native_register_files[scheduler_id].prepare(
        native_register_sources(inst, m_config->gpgpu_native_rf_reuse_cache),
        dynamic_warp_id);
    ++m_stats->native_rf_allocate_evaluations;
    if (!allocation.ready)
      ++m_stats->native_rf_allocate_conflicts;
    if (!allocation.ready)
      return false;
  }
  if (uses_native_fixed_latency_result_queue(inst) &&
      !m_native_register_files[scheduler_id].can_enqueue_result()) {
    ++m_stats->native_rf_result_queue_stalls;
    return false;
  }
  return true;
}

void shader_core_ctx::native_register_file_allocate(warp_inst_t &inst) {
  if (!m_config->gpgpu_native_fixed_latency_rf)
    return;
  const unsigned scheduler_id = inst.get_schd_id();
  assert(scheduler_id < m_native_register_files.size());
  flash_gpgpu_sim::native_register_file_timing &register_file =
      m_native_register_files[scheduler_id];
  if (uses_native_fixed_latency_register_file(inst)) {
    const auto allocation = register_file.prepare(
        native_register_sources(inst, m_config->gpgpu_native_rf_reuse_cache),
        inst.dynamic_warp_id());
    assert(allocation.ready);
    register_file.commit(allocation);

    unsigned physical_reads = 0;
    for (unsigned reads : allocation.reads_per_bank)
      physical_reads += reads;
    ++m_stats->native_rf_instructions;
    m_stats->native_rf_physical_reads += physical_reads;
    m_stats->native_rf_reuse_hits += allocation.cache_hits;
    for (unsigned read = 0; read < physical_reads; ++read)
      incregfile_reads(inst.active_count());

    // The native Allocate stage has reserved every regular source atomically;
    // uniform and predicate sources are independently provisioned.  Leaving
    // any source in arch_reg would stack the legacy variable-latency collector
    // on top of the native path.
    for (int &source : inst.arch_reg.src)
      source = -1;
  }
  if (uses_native_fixed_latency_result_queue(inst)) {
    register_file.enqueue_result();
    ++m_stats->native_rf_results_enqueued;
  }
}

void shader_core_ctx::native_register_file_retire(const warp_inst_t &inst) {
  if (!m_config->gpgpu_native_fixed_latency_rf)
    return;
  const unsigned scheduler_id = inst.get_schd_id();
  assert(scheduler_id < m_native_register_files.size());
  flash_gpgpu_sim::native_register_file_timing &register_file =
      m_native_register_files[scheduler_id];
  if (uses_native_register_writeback(inst)) {
    m_stats->native_rf_physical_writes += register_file.write_result(
        native_register_destinations(inst));
  }
  if (uses_native_fixed_latency_result_queue(inst))
    register_file.retire_result();
}

void shader_core_ctx::native_register_file_cycle() {
  if (!m_config->gpgpu_native_fixed_latency_rf)
    return;
  for (auto &register_file : m_native_register_files)
    register_file.cycle();
}

namespace { bool shared_fence_consumer(const warp_inst_t &inst); }

void shader_core_ctx::issue_warp(register_set &pipe_reg_set,
                                 const warp_inst_t *next_inst,
                                 const active_mask_t &active_mask,
                                 unsigned warp_id, unsigned sch_id) {
  warp_inst_t **pipe_reg =
      pipe_reg_set.get_free(m_config->sub_core_model, sch_id);
  assert(pipe_reg);
  mark_scheduler_issued(sch_id);

  m_warp[warp_id]->ibuffer_free();
  assert(next_inst->valid());
  // ! zhengrong: Note here GPGPU-Sim creates a copy of next_inst.
  **pipe_reg = *next_inst;  // static instruction information
  // Qualified TMEM transfer timing is execution-pipeline latency, not a
  // scheduler-issue deadline. Both frontends use the same operand collection,
  // execution and writeback path; async waits complete at actual retirement.
  if ((m_config->gpgpu_tmem_b200_load_timing ||
       m_config->gpgpu_tmem_b200_transfer_timing ||
       m_config->gpgpu_tmem_b200_extended_timing) &&
      (flash_gpgpu_sim::tcgen05_opcode(next_inst) == TCGEN05_LD_OP ||
       flash_gpgpu_sim::tcgen05_opcode(next_inst) == TCGEN05_ST_OP)) {
    const auto timing =
        flash_gpgpu_sim::tcgen05_timing_op(next_inst, nullptr, m_config);
    if (timing.partitioned_mem) {
      (*pipe_reg)->tcgen05_info.pipeline_tmem_transfer = true;
      (*pipe_reg)->latency = timing.completion_latency;
      (*pipe_reg)->initiation_interval = timing.initiation_interval;
    }
  }
  (*pipe_reg)->issue(
      active_mask, warp_id, m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle,
      m_warp[warp_id]->get_dynamic_warp_id(), sch_id,
      m_warp[warp_id]->get_streamID());  // dynamic instruction information

  // Reset per-lane dynamic fields before functional execution.  The functional
  // model fills the dyn ptx instruction, while the pipeline register only holds
  // a copy made before execution.
  ptx_instruction *dyn_inst = nullptr;
  ptx_instruction *mbarrier_dyn_inst = nullptr;
  ptx_instruction *tcgen05_dyn_inst = nullptr;
  const ptx_instruction *next_ptx_inst =
      dynamic_cast<const ptx_instruction *>(next_inst);
  const bool is_tcgen05_commit =
      flash_gpgpu_sim::tcgen05_opcode(next_inst) == TCGEN05_COMMIT_OP;
  const bool is_tcgen05_mma =
      next_ptx_inst && next_ptx_inst->get_opcode() == TCGEN05_MMA_OP;
  if (next_ptx_inst && (next_inst->op == MBARRIER_OP || is_tcgen05_commit ||
      next_inst->m_is_cp_async_mbarrier_arrive)) {
    mbarrier_dyn_inst = const_cast<ptx_instruction *>(
        flash_gpgpu_sim::dyn_ptx_inst_manager::get_or_allocate(
            next_inst->pc, static_cast<const ptx_instruction *>(next_inst)));
    mbarrier_dyn_inst->reset_mbarrier_info();
  }
  if (is_tcgen05_mma) {
    tcgen05_dyn_inst = const_cast<ptx_instruction *>(
        flash_gpgpu_sim::dyn_ptx_inst_manager::get_or_allocate(
            next_inst->pc, static_cast<const ptx_instruction *>(next_inst)));
    tcgen05_dyn_inst->reset_tcgen05_dyn_info();
  }
  if (next_ptx_inst && next_inst->op == TENSOR_MEMORY_ACCELERATOR_OP) {
    dyn_inst = const_cast<ptx_instruction *>(
        flash_gpgpu_sim::dyn_ptx_inst_manager::get_or_allocate(
            next_inst->pc, static_cast<const ptx_instruction*>(next_inst)));
    dyn_inst->reset_tma_dyn_info();
  }

  native_register_file_allocate(**pipe_reg);
  mio_queue_reserve(**pipe_reg, sch_id,
                    m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle);
  cta_barrier_reserve(**pipe_reg,
                      m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle);

  m_stats->shader_cycle_distro[2 + (*pipe_reg)->active_count()]++;
  func_exec_inst(**pipe_reg);
  m_warp[warp_id]->instruction_dependency_issue(
      **pipe_reg, m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle);
  if ((*pipe_reg)->has_explicit_dependency_control() &&
      (*pipe_reg)->op == MBARRIER_OP &&
      (*pipe_reg)->get_mbarrier_static_info().operation ==
          inst_t::mbarrier_static_info_t::MBARRIER_TRY_WAIT &&
      m_config->gpgpu_mbarrier_trywait_predicate_latency != 0) {
    m_warp[warp_id]->instruction_dependency_hold_write_barrier_until(
        **pipe_reg,
        m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle +
            m_config->gpgpu_mbarrier_trywait_predicate_latency);
  }

  if (flash_gpgpu_sim::is_tcgen05_timing_data_op(
          flash_gpgpu_sim::tcgen05_opcode(next_inst)) &&
      (*pipe_reg)->get_active_mask().any()) {
    const int opcode = flash_gpgpu_sim::tcgen05_opcode(next_inst);
    const uint64_t now = m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle;
    const unsigned cta_id = m_warp[warp_id]->get_cta_id();
    if (opcode == TCGEN05_LD_OP || opcode == TCGEN05_ST_OP) {
      assert((*pipe_reg)->get_active_mask().count() == m_config->warp_size &&
             "TCGen05 LD/ST must be warp collective");
      flash_gpgpu_sim::tcgen05_warp_stream_key_t stream;
      stream.hw_cta_id = cta_id;
      stream.warp_id = warp_id;
      const auto op = flash_gpgpu_sim::tcgen05_timing_op(
          next_inst, *pipe_reg, m_config);
      stream.partition = sch_id;
      m_tcgen05.enqueue_warp_mem_op(
          stream, op, now, op.partitioned_mem ? (*pipe_reg)->get_uid() : 0);
      issue_trace_log(this, sch_id, warp_id,
                      m_warp[warp_id]->get_dynamic_warp_id(), *pipe_reg,
                      "TMEM_ISSUE", "-");
      if (!next_ptx_inst && !op.partitioned_mem)
        m_warp[warp_id]->instruction_dependency_hold_write_barrier_until(
            **pipe_reg, now + op.completion_latency);
    } else {
      // MMA/CP/SHIFT have single-thread semantics, unlike collective LD/ST.
      // PTX contributes one operation per active thread; a native uniform
      // instruction contributes one operation owned by its elected lane.
      for (unsigned lane = 0; lane < m_config->warp_size; ++lane) {
        if (!(*pipe_reg)->get_active_mask().test(lane)) continue;
        flash_gpgpu_sim::tcgen05_thread_stream_key_t stream;
        stream.hw_cta_id = cta_id;
        stream.warp_id = warp_id;
        stream.lane_id = lane;
        stream.cta_group = next_ptx_inst
            ? flash_gpgpu_sim::tcgen05_cta_group(next_ptx_inst)
            : next_inst->tcgen05_info.cta_group;
        const auto op = flash_gpgpu_sim::tcgen05_timing_op(
            next_inst, next_ptx_inst ? tcgen05_dyn_inst : *pipe_reg,
            m_config, next_ptx_inst ? lane : 0);
        shader_core_ctx *peer = nullptr;
        if (op.kind == flash_gpgpu_sim::TCGEN05_TIMING_MMA &&
            stream.cta_group == 2 && m_config->gpgpu_tcgen05_precision_timing) {
          flash_gpgpu_sim::tb_cluster_target_t target;
          const unsigned rank = get_cta_cluster_rank(cta_id) ^ 1u;
          if (!flash_gpgpu_sim::resolve_tb_cluster_rank(this, cta_id, rank,
                                                        &target))
            flash_gpgpu_sim::abort_tb_cluster_dead_rank(rank, m_sid, cta_id);
          peer = target.core;
          assert(peer != this && peer->get_cluster() == m_cluster);
        }
        std::function<uint64_t(uint64_t)> feed;
        if (op.kind == flash_gpgpu_sim::TCGEN05_TIMING_MMA &&
            m_config->gpgpu_tcgen05_shared_operand_model) {
          feed = [&, peer](uint64_t start) {
            uint64_t done = start;
            shader_core_ctx *cores[2] = {this, peer};
            for (unsigned r = 0; r < stream.cta_group; ++r) {
              const unsigned rank =
                  stream.cta_group == 2
                      ? r ^ (get_cta_cluster_rank(cta_id) & 1u)
                      : 0;
              const auto finish = cores[r]->m_tc_shared_calendar.reserve(
                  start,
                  {op.mma.shared_bytes[rank][0], op.mma.shared_bytes[rank][1]},
                  m_config->tcgen05_shared_bytes_per_cycle,
                  m_config->tcgen05_shared_bank_bytes_per_cycle);
              done = std::max<uint64_t>(done, finish);
            }
            if (op.mma.ws && op.mma.tmem_a)
              done += m_config->tcgen05_ws_tmem_a_service_cycles;
            return done;
          };
        }
        m_tcgen05.enqueue_thread_op(stream, op, now,
                                    peer ? &peer->m_tcgen05 : nullptr, feed);
        if (!next_ptx_inst) break;
      }
    }
  }

  if (mio_service_applies(m_config, next_inst) &&
      (*pipe_reg)->get_active_mask().any()) {
    const unsigned long long now =
        m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle;
    (*pipe_reg)->set_mio_service_cycle(m_mio_issue_timing.begin(
        now, m_config->gpgpu_mio_issue_interval,
        m_config->gpgpu_mio_issue_queue_depth));
  }

  // Add LDGSTS instructions into a buffer
  unsigned int ldgdepbar_id = m_warp[warp_id]->m_ldgdepbar_id;
  if (next_inst->m_is_ldgsts && next_inst->op != ASYNC_COPY_OP) {
    const warp_inst_t &ldgsts_inst = **pipe_reg;
    ensure_ldgdepbar_group(m_warp[warp_id], ldgdepbar_id);
    unsigned int group_idx =
        ldgdepbar_id - m_warp[warp_id]->m_ldgdepbar_buf_base_id;
    m_warp[warp_id]->m_ldgdepbar_buf[group_idx].push_back(ldgsts_inst);
    // If the mask of the instruction is all 0, then the address is also 0,
    // so that there's no need to check through the writeback
    if (ldgsts_inst.get_active_mask() == 0) {
      m_warp[warp_id]->m_ldgdepbar_buf[group_idx].back().pc = -1;
    }
  }

  // Use the post-execution mask: predication can remove every active lane.
  // The recurrences use the same static classification as the issue gate, so
  // generic accesses that resolve to shared memory neither wait nor start one.
  if (shared_load_recurrence_applies(m_config, next_inst) &&
      (*pipe_reg)->get_active_mask().any()) {
    m_warp[warp_id]->begin_shared_load_issue_interval(
        m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle,
        m_config->gpgpu_shmem_load_issue_interval);
  }

  if (shared_fence_consumer(**pipe_reg))
    m_shared_barrier_state[warp_id].fence_order.retire(
        (*pipe_reg)->get_active_mask().to_ulong());

  if ((*pipe_reg)->is_store() &&
      (*pipe_reg)->space.get_type() == shared_space &&
      (*pipe_reg)->get_active_mask().any()) {
    ++m_shared_barrier_state[warp_id].pending_stores;
    m_shared_barrier_state[warp_id].fence_order.issue_store(
        (*pipe_reg)->get_active_mask().to_ulong());
    // Barrier visibility covers every dynamic shared store. The measured STS
    // recurrence applies only to ordinary STORE_OP instructions.
    if (shared_store_recurrence_applies(m_config, next_inst)) {
      m_warp[warp_id]->begin_shared_store_issue_interval(
          m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle,
          m_config->gpgpu_shmem_store_issue_interval);
    }
  }

  // Barrier fragments are PTX reconvergence state. Native kernels own their
  // control flow in the SASS frontend and do not populate the PTX SIMT stack.
  if (next_inst->op == BARRIER_OP &&
      (m_kernel->uses_sass_frontend() ||
       m_simt_stack[warp_id]->signals_barrier())) {
    m_warp[warp_id]->store_info_of_last_inst_at_barrier(*pipe_reg);
    // Predication has already cleared the mask. An empty mask did not execute.
    if (next_inst->cluster_barrier) {
      if ((*pipe_reg)->get_active_mask().any()) {
        const unsigned local_sm = m_config->sid_to_cid(m_sid);
        const unsigned cta = m_warp[warp_id]->get_cta_id();
        if (next_inst->bar_type == ARRIVE)
          m_cluster->cluster_barrier_arrive(local_sm, cta, warp_id);
        else if (next_inst->bar_type == SYNC)
          m_cluster->cluster_barrier_wait(local_sm, cta, warp_id);
      }
    } else if ((*pipe_reg)->get_active_mask().any()) {
      if (next_inst->bar_type == ARRIVE)
        issue_named_arrival(warp_id, **pipe_reg);
      else
        m_barriers.warp_reaches_barrier(m_warp[warp_id]->get_cta_id(), warp_id,
                                        *pipe_reg);
    }
  } else if (is_tcgen05_commit) {
    const warp_inst_t *effects = next_ptx_inst ? mbarrier_dyn_inst : *pipe_reg;
    for (unsigned lane = 0; lane < m_config->warp_size; ++lane) {
      if (!(*pipe_reg)->get_active_mask().test(lane))
        continue;
      const auto &info = effects->get_mbarrier_info(lane);
      if (info.bar_id == (unsigned)-1) continue;
      flash_gpgpu_sim::tcgen05_thread_stream_key_t stream;
      stream.hw_cta_id = m_warp[warp_id]->get_cta_id();
      stream.warp_id = warp_id;
      stream.lane_id = lane;
      stream.cta_group = next_ptx_inst
                             ? flash_gpgpu_sim::tcgen05_cta_group(next_ptx_inst)
                             : next_inst->tcgen05_info.cta_group;
      m_tcgen05.commit(stream, info.bar_id, info.tcgen_multicast_mask);
    }
  } else if (flash_gpgpu_sim::tcgen05_opcode(next_inst) == TCGEN05_WAIT_OP) {
    if ((*pipe_reg)->get_active_mask().any()) {
      assert((*pipe_reg)->get_active_mask().count() == m_config->warp_size &&
             "TCGen05 wait must be warp collective");
      flash_gpgpu_sim::tcgen05_warp_stream_key_t stream;
      stream.hw_cta_id = m_warp[warp_id]->get_cta_id();
      stream.warp_id = warp_id;
      const bool load = next_ptx_inst
                            ? flash_gpgpu_sim::tcgen05_has_option(
                                  next_ptx_inst, TCGEN05_WAIT_LD_OPTION)
                            : next_inst->tcgen05_info.operation ==
                                  inst_t::tcgen05_static_info_t::WAIT_LD;
      const bool satisfied =
          load ? m_tcgen05.wait_ld(stream) : m_tcgen05.wait_st(stream);
      issue_trace_log(this, sch_id, warp_id,
                      m_warp[warp_id]->get_dynamic_warp_id(), *pipe_reg,
                      "TC_WAIT", satisfied ? "READY" : "PENDING");
      if (!satisfied) m_barriers.wait_tcgen05_warp(warp_id);
    }
  } else if (next_inst->op == MBARRIER_OP) {
    // Skip mbarrier processing if no threads are active (e.g., all predicated out)
    if ((*pipe_reg)->get_active_mask().any()) {
      m_warp[warp_id]->store_info_of_last_inst_at_barrier(*pipe_reg);
      m_barriers.warp_reaches_mbarrier(m_warp[warp_id]->get_cta_id(), warp_id,
                                       **pipe_reg,
                                       (*pipe_reg)->get_active_mask(), next_ptx_inst,
                                       m_warp[warp_id]->get_dynamic_warp_id());
    }
  } else if (next_inst->op == TENSOR_MEMORY_ACCELERATOR_OP &&
             (*pipe_reg)->get_active_mask().any()) {
    // Check if this is a bulk group operation
    const auto &tma_info = (*pipe_reg)->get_tma_static_info();
    if (tma_info.tma_type == inst_t::tma_static_info_t::TMA_BULK_COMMIT) {
      // cp.async.bulk.commit_group
      m_barriers.commit_bulk_group(m_warp[warp_id]->get_cta_id(), warp_id);
    } else if (tma_info.tma_type == inst_t::tma_static_info_t::TMA_BULK_WAIT) {
      // cp.async.bulk.wait_group[.read] N — park until at most N committed
      // bulk groups are still incomplete. .read after a tensormap publish
      // (no prior store) is an empty wait and returns immediately.
      unsigned group_num = tma_info.bulk_wait_num;
      m_warp[warp_id]->store_info_of_last_inst_at_barrier(*pipe_reg);
      m_barriers.wait_bulk_group(m_warp[warp_id]->get_cta_id(), warp_id,
                                 group_num);
    } else {
      // Regular TMA operation (load/store).
      m_tma->warp_reaches_tma(m_warp[warp_id]->get_cta_id(), warp_id,
                              *pipe_reg);
      m_warp[warp_id]->begin_tma_issue_delay(
          m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle,
          m_config->gpgpu_tma_issue_to_next_instruction_latency);
    }
  } else if (next_inst->op == TENSOR_MAP_OP &&
             (*pipe_reg)->get_active_mask().test(0)) {
    // Descriptor operations lower to long SM120 helper/control sequences.
    // Their PTX latency therefore also occupies the issuing warp; it is not
    // merely a writeback latency on the otherwise output-less instruction.
    // Charge the leader-containing fragment: SIMT reconvergence can split a
    // warp-collective copy/fence into lane 0 and lanes 1..31 around the
    // lane-0-only replace sequence, but native SASS runs one warp helper path.
    m_warp[warp_id]->begin_tensormap_issue_delay(
        m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle, next_inst->latency);
  } else if (next_inst->op == ASYNC_COPY_OP) {
    unsigned cta_id = m_warp[warp_id]->get_cta_id();
    assert(static_cast<unsigned>(next_inst->m_is_ldgsts) +
               static_cast<unsigned>(next_inst->m_is_ldgdepbar) +
               static_cast<unsigned>(next_inst->m_is_depbar) +
               static_cast<unsigned>(
                   next_inst->m_is_cp_async_mbarrier_arrive) ==
           1);
    if (next_inst->m_is_cp_async_mbarrier_arrive) {
      if ((*pipe_reg)->get_active_mask().any()) {
        m_tma->warp_reaches_cp_async_mbarrier_arrive(
            cta_id, warp_id, **pipe_reg);
      }
    } else if (next_inst->m_is_ldgsts) {
      if ((*pipe_reg)->get_active_mask().any()) {
        m_tma->warp_reaches_cp_async(cta_id, warp_id, **pipe_reg);
      }
    } else if (next_inst->m_is_ldgdepbar) {
      m_tma->commit_cp_async_group(cta_id, warp_id);
    } else if (next_inst->m_is_depbar) {
      m_warp[warp_id]->store_info_of_last_inst_at_barrier(*pipe_reg);
      // Only instructions explicitly decoded as sharing a bulk scoreboard
      // may select that queue. PTX cp.async.wait_group always names ordinary
      // copies, even when the same warp has an outstanding TMA store.
      if (next_inst->get_async_copy_static_info().shares_bulk_wait_scoreboard &&
          m_barriers.has_pending_bulk_group(cta_id, warp_id)) {
        m_barriers.wait_bulk_group(cta_id, warp_id,
                                   next_inst->m_depbar_group_no);
      } else {
        m_tma->wait_cp_async_group(cta_id, warp_id,
                                   next_inst->m_depbar_group_no);
      }
    }
  } else if (next_inst->op == MEMORY_BARRIER_OP &&
             (*pipe_reg)->get_active_mask().any()) {
    m_shared_barrier_state[warp_id].fence_order.fence(
        (*pipe_reg)->get_active_mask().to_ulong(),
        next_inst->is_async_proxy_fence());
    m_warp[warp_id]->set_membar();
  } else if (next_inst->m_is_ldgdepbar) {  // Add for LDGDEPBAR
    ensure_ldgdepbar_group(m_warp[warp_id], ldgdepbar_id);
    m_warp[warp_id]->m_ldgdepbar_id++;
  } else if (next_inst->m_is_depbar) {  // Add for DEPBAR
    // Set to true immediately when a DEPBAR instruction is met
    m_warp[warp_id]->m_waiting_ldgsts = true;
    m_warp[warp_id]->m_depbar_group =
        next_inst->m_depbar_group_no;  // set in trace_driven.cc

    // Record the last group that's possbily being monitored by this DEPBAR
    // instr
    m_warp[warp_id]->m_depbar_start_id = m_warp[warp_id]->m_ldgdepbar_id - 1;

    // Record the last group that's actually being monitored by this DEPBAR
    // instr
    assert(m_warp[warp_id]->m_ldgdepbar_id >=
           m_warp[warp_id]->m_depbar_group);
    unsigned int end_group =
        m_warp[warp_id]->m_ldgdepbar_id - m_warp[warp_id]->m_depbar_group;

    // Check for the case that the LDGSTSs monitored have finished when
    // encountering the DEPBAR instruction
    update_ldgdepbar_wait(m_warp[warp_id], end_group);
  }

  updateSIMTStack(warp_id, *pipe_reg);

  if (!(*pipe_reg)->has_explicit_dependency_control())
    m_scoreboard->reserveRegisters(*pipe_reg);
  m_warp[warp_id]->set_next_pc(next_inst->pc + next_inst->isize);
}

void shader_core_ctx::issue() {
  m_subpartition_issue_mask = 0;
  m_wgmma_issued_this_cycle = false;

  // Ensure fair round robin issu between schedulers
  unsigned j;
  for (unsigned i = 0; i < schedulers.size(); i++) {
    j = (Issue_Prio + i) % schedulers.size();
    schedulers[j]->cycle();
    if (m_wgmma_issued_this_cycle) break;
  }
  Issue_Prio = (Issue_Prio + 1) % schedulers.size();

}

shd_warp_t &scheduler_unit::warp(int i) { return *((*m_warp)[i]); }

bool scheduler_unit::is_wgmma_mma_async(const warp_inst_t *inst) const {
  if (inst == NULL || inst->op != TENSOR_CORE_OP) return false;
  return wgmma_info(inst).is_mma_async();
}

bool scheduler_unit::is_wgmma_async_group_control(
    const warp_inst_t *inst) const {
  if (inst == NULL) return false;
  return wgmma_info(inst).is_group_control();
}

bool scheduler_unit::is_wgmma_warpgroup_instruction(
    const warp_inst_t *inst) const {
  if (inst == NULL) return false;
  return wgmma_info(inst).is_warpgroup_instruction();
}

bool scheduler_unit::get_wgmma_warpgroup(unsigned warp_id,
                                         const warp_inst_t *inst,
                                         unsigned *warp_ids,
                                         unsigned *count) {
  if (!is_wgmma_warpgroup_instruction(inst)) return false;

  int cta_warp_id = m_shader->get_cta_warp_id(warp_id);
  if (cta_warp_id < 0) return false;

  unsigned cta_id = warp(warp_id).get_cta_id();
  unsigned cta_warpgroup_base =
      (static_cast<unsigned>(cta_warp_id) / WGMMA_WARPGROUP_SIZE) *
      WGMMA_WARPGROUP_SIZE;

  for (unsigned slot = 0; slot < WGMMA_WARPGROUP_SIZE; ++slot) {
    bool found = false;
    unsigned target_cta_warp_id = cta_warpgroup_base + slot;
    for (unsigned candidate = 0; candidate < m_warp->size(); ++candidate) {
      shd_warp_t *candidate_warp = (*m_warp)[candidate];
      if (candidate_warp == NULL || candidate_warp->done_exit()) continue;
      if (candidate_warp->get_cta_id() != cta_id) continue;
      if (m_shader->get_cta_warp_id(candidate) !=
          static_cast<int>(target_cta_warp_id))
        continue;

      warp_ids[slot] = candidate;
      found = true;
      break;
    }
    if (!found) return false;
  }

  *count = WGMMA_WARPGROUP_SIZE;
  return true;
}

bool scheduler_unit::wgmma_warpgroup_ready(const unsigned *warp_ids,
                                           unsigned count,
                                           const warp_inst_t *inst,
                                           const char **reason) {
  if (count != WGMMA_WARPGROUP_SIZE ||
      !is_wgmma_warpgroup_instruction(inst)) {
    if (reason) *reason = "WGMMA_GROUP_SIZE";
    return false;
  }

  const inst_t::wgmma_static_info_t::operation_t ref_operation =
      wgmma_info(inst).operation;
  address_type ref_pc = inst->pc;

  for (unsigned i = 0; i < count; ++i) {
    unsigned warp_id = warp_ids[i];
    if (warp(warp_id).done_exit() || warp(warp_id).waiting() ||
        warp(warp_id).ibuffer_empty() || !warp(warp_id).inst_in_pipeline()) {
      if (reason) *reason = "WGMMA_WAIT_PARTICIPANT";
      return false;
    }

    const warp_inst_t *participant_inst = warp(warp_id).ibuffer_next_inst();
    if (!warp(warp_id).ibuffer_next_valid() || participant_inst == NULL) {
      if (reason) *reason = "WGMMA_WAIT_PARTICIPANT";
      return false;
    }
    if (!is_wgmma_warpgroup_instruction(participant_inst) ||
        participant_inst->pc != ref_pc) {
      if (reason) *reason = "WGMMA_RENDEZVOUS";
      return false;
    }

    if (!m_shader->shared_fence_issue_ready(warp_id, participant_inst)) {
      if (reason) *reason = "WGMMA_PARTICIPANT_MEMBAR";
      return false;
    }

    if (wgmma_info(participant_inst).operation != ref_operation) {
      if (reason) *reason = "WGMMA_RENDEZVOUS";
      return false;
    }

    unsigned pc = 0;
    unsigned rpc = 0;
    m_shader->get_pdom_stack_top_info(warp_id, participant_inst, &pc, &rpc);
    if (pc != participant_inst->pc) {
      if (reason) *reason = "WGMMA_PARTICIPANT_CONTROL";
      return false;
    }
    if (!participant_inst->has_explicit_dependency_control() &&
        m_scoreboard->checkCollision(warp_id, participant_inst)) {
      if (reason) *reason = "WGMMA_PARTICIPANT_SCOREBOARD";
      return false;
    }
  }

  return true;
}

unsigned scheduler_unit::get_wgmma_wait_group_num(
    const warp_inst_t *inst) const {
  return flash_gpgpu_sim::wgmma_wait_group_num_from_inst(inst);
}

/**
 * A general function to order things in a Loose Round Robin way. The simplist
 * use of this function would be to implement a loose RR scheduler between all
 * the warps assigned to this core. A more sophisticated usage would be to order
 * a set of "fetch groups" in a RR fashion. In the first case, the templated
 * class variable would be a simple unsigned int representing the warp_id.  In
 * the 2lvl case, T could be a struct or a list representing a set of warp_ids.
 * @param result_list: The resultant list the caller wants returned.  This list
 * is cleared and then populated in a loose round robin way
 * @param input_list: The list of things that should be put into the
 * result_list. For a simple scheduler this can simply be the m_supervised_warps
 * list.
 * @param last_issued_from_input:  An iterator pointing the last member in the
 * input_list that issued. Since this function orders in a RR fashion, the
 * object pointed to by this iterator will be last in the prioritization list
 * @param num_warps_to_add: The number of warps you want the scheudler to pick
 * between this cycle. Normally, this will be all the warps availible on the
 * core, i.e. m_supervised_warps.size(). However, a more sophisticated scheduler
 * may wish to limit this number. If the number if < m_supervised_warps.size(),
 * then only the warps with highest RR priority will be placed in the
 * result_list.
 */
template <class T>
void scheduler_unit::order_lrr(
    std::vector<T> &result_list, const typename std::vector<T> &input_list,
    const typename std::vector<T>::const_iterator &last_issued_from_input,
    unsigned num_warps_to_add) {
  assert(num_warps_to_add <= input_list.size());
  result_list.clear();
  typename std::vector<T>::const_iterator iter =
      (last_issued_from_input == input_list.end()) ? input_list.begin()
                                                   : last_issued_from_input + 1;

  for (unsigned count = 0; count < num_warps_to_add; ++iter, ++count) {
    if (iter == input_list.end()) {
      iter = input_list.begin();
    }
    result_list.push_back(*iter);
  }
}

template <class T>
void scheduler_unit::order_rrr(
    std::vector<T> &result_list, const typename std::vector<T> &input_list,
    const typename std::vector<T>::const_iterator &last_issued_from_input,
    unsigned num_warps_to_add) {
  result_list.clear();

  if (m_num_issued_last_cycle > 0 || warp(m_current_turn_warp).done_exit() ||
      warp(m_current_turn_warp).waiting()) {
    std::vector<shd_warp_t *>::const_iterator iter =
        (last_issued_from_input == input_list.end())
            ? input_list.begin()
            : last_issued_from_input + 1;
    for (unsigned count = 0; count < num_warps_to_add; ++iter, ++count) {
      if (iter == input_list.end()) {
        iter = input_list.begin();
      }
      unsigned warp_id = (*iter)->get_warp_id();
      if (!(*iter)->done_exit() && !(*iter)->waiting()) {
        result_list.push_back(*iter);
        m_current_turn_warp = warp_id;
        break;
      }
    }
  } else {
    result_list.push_back(&warp(m_current_turn_warp));
  }
}
/**
 * A general function to order things in an priority-based way.
 * The core usage of the function is similar to order_lrr.
 * The explanation of the additional parameters (beyond order_lrr) explains the
 * further extensions.
 * @param ordering: An enum that determines how the age function will be treated
 * in prioritization see the definition of OrderingType.
 * @param priority_function: This function is used to sort the input_list.  It
 * is passed to stl::sort as the sorting fucntion. So, if you wanted to sort a
 * list of integer warp_ids with the oldest warps having the most priority, then
 * the priority_function would compare the age of the two warps.
 */
template <class T>
void scheduler_unit::order_by_priority(
    std::vector<T> &result_list, const typename std::vector<T> &input_list,
    const typename std::vector<T>::const_iterator &last_issued_from_input,
    unsigned num_warps_to_add, OrderingType ordering,
    bool (*priority_func)(T lhs, T rhs)) {
  assert(num_warps_to_add <= input_list.size());
  result_list.clear();
  typename std::vector<T> temp = input_list;

  if (ORDERING_GREEDY_THEN_PRIORITY_FUNC == ordering) {
    T greedy_value = *last_issued_from_input;
    result_list.push_back(greedy_value);

    std::sort(temp.begin(), temp.end(), priority_func);
    typename std::vector<T>::iterator iter = temp.begin();
    for (unsigned count = 0; count < num_warps_to_add; ++count, ++iter) {
      if (*iter != greedy_value) {
        result_list.push_back(*iter);
      }
    }
  } else if (ORDERED_PRIORITY_FUNC_ONLY == ordering) {
    std::sort(temp.begin(), temp.end(), priority_func);
    typename std::vector<T>::iterator iter = temp.begin();
    for (unsigned count = 0; count < num_warps_to_add; ++count, ++iter) {
      result_list.push_back(*iter);
    }
  } else {
    fprintf(stderr, "Unknown ordering - %d\n", ordering);
    abort();
  }
}

void scheduler_unit::cycle() {
  SCHED_GPPRINTF("scheduler_unit::cycle()\n");
  bool valid_inst =
      false;  // there was one warp with a valid instruction to issue (didn't
              // require flush due to control hazard)
  bool ready_inst = false;   // of the valid instructions, there was one not
                             // waiting for pending register writes
  bool issued_inst = false;  // of these we issued one
  unsigned issued_warp_id = (unsigned)-1;  // warp that was issued

  order_warps();
  for (std::vector<shd_warp_t *>::const_iterator iter =
           m_next_cycle_prioritized_warps.begin();
       iter != m_next_cycle_prioritized_warps.end(); iter++) {
    // Don't consider warps that are not yet valid
    if ((*iter) == NULL || (*iter)->done_exit()) {
      continue;
    }
    SCHED_GPPRINTF("Testing (warp_id %u, dynamic_warp_id %u)\n",
                  (*iter)->get_warp_id(), (*iter)->get_dynamic_warp_id());
    unsigned warp_id = (*iter)->get_warp_id();
    const unsigned long long now =
        m_shader->m_gpu->gpu_tot_sim_cycle + m_shader->m_gpu->gpu_sim_cycle;
    const bool tma_issue_hold = !warp(warp_id).tma_issue_ready(now);
    const bool tensormap_issue_hold =
        !warp(warp_id).tensormap_issue_ready(now);
    unsigned checked = 0;
    unsigned issued = 0;
    bool wgmma_arrival_latched = false;
    exec_unit_type_t previous_issued_inst_exec_type = exec_unit_type_t::NONE;
    unsigned max_issue = m_shader->m_config->gpgpu_max_insn_issue_per_warp;
    bool diff_exec_units =
        m_shader->m_config
            ->gpgpu_dual_issue_diff_exec_units;  // In tis mode, we only allow
                                                 // dual issue to diff execution
                                                 // units (as in Maxwell and
                                                 // Pascal)

    if (warp(warp_id).ibuffer_empty())
      SCHED_GPPRINTF(
          "Warp (warp_id %u, dynamic_warp_id %u) fails as ibuffer_empty\n",
          (*iter)->get_warp_id(), (*iter)->get_dynamic_warp_id());

    if (warp(warp_id).waiting())
      SCHED_GPPRINTF(
          "Warp (warp_id %u, dynamic_warp_id %u) fails as waiting for "
          "barrier\n",
          (*iter)->get_warp_id(), (*iter)->get_dynamic_warp_id());

    if (tma_issue_hold)
      SCHED_GPPRINTF(
          "Warp (warp_id %u, dynamic_warp_id %u) waits for TMA issue-side "
          "dispatch\n",
          (*iter)->get_warp_id(), (*iter)->get_dynamic_warp_id());

    if (tensormap_issue_hold)
      SCHED_GPPRINTF(
          "Warp (warp_id %u, dynamic_warp_id %u) waits for tensormap "
          "descriptor dispatch\n",
          (*iter)->get_warp_id(), (*iter)->get_dynamic_warp_id());

    while (!warp(warp_id).waiting() && warp(warp_id).tma_issue_ready(now) &&
           warp(warp_id).tensormap_issue_ready(now) &&
           !warp(warp_id).ibuffer_empty() &&
           (checked < max_issue) && (checked <= issued) &&
           (issued < max_issue)) {
      const warp_inst_t *pI = warp(warp_id).ibuffer_next_inst();
      // Jin: handle cdp latency;
      if (pI && pI->m_is_cdp && warp(warp_id).m_cdp_latency > 0) {
        assert(warp(warp_id).m_cdp_dummy);
        warp(warp_id).m_cdp_latency--;
        break;
      }

      bool valid = warp(warp_id).ibuffer_next_valid();
      bool warp_inst_issued = false;
      bool warpgroup_inst_issued = false;
      const char *ready_no_issue_reason = "ISSUE_POLICY";
      unsigned issued_warpgroup_ids[WGMMA_WARPGROUP_SIZE] = {
          (unsigned)-1, (unsigned)-1, (unsigned)-1, (unsigned)-1};
      unsigned issued_warpgroup_count = 0;
      unsigned pc, rpc;
      m_shader->get_pdom_stack_top_info(warp_id, pI, &pc, &rpc);
      SCHED_GPPRINTF(
          "Warp (warp_id %u, dynamic_warp_id %u) has valid instruction (%s)\n",
          (*iter)->get_warp_id(), (*iter)->get_dynamic_warp_id(),
          m_shader->m_config->gpgpu_ctx->func_sim->ptx_get_insn_str(pc)
              .c_str());
      if (pI) {
        assert(valid);
        if (pc != pI->pc) {
          SCHED_GPPRINTF("Warp (warp_id %u, dynamic_warp_id %u) control hazard "
                        "inst flush current pc %llx != next_pc %x\n",
                        (*iter)->get_warp_id(), (*iter)->get_dynamic_warp_id(),
                        (unsigned long long)pI->pc, pc);
          // control hazard
          warp(warp_id).set_next_pc(pc);
          warp(warp_id).ibuffer_flush();
        } else {
          valid_inst = true;
          if (pI->op == ASYNC_COPY_OP &&
              m_shader->m_config->gpgpu_num_cp_async_units == 0) {
            fprintf(
                stderr,
                "\nGPGPU-Sim configuration error: shader %u warp %u "
                "encountered ordinary cp.async at PC 0x%llx, but "
                "-gpgpu_num_cp_async_units is 0. Enable at least one "
                "cp.async issue unit and provide the ID_OC_CP_ASYNC and "
                "OC_EX_CP_ASYNC pipeline widths.\n",
                m_shader->get_sid(), warp_id,
                static_cast<unsigned long long>(pI->pc));
            fflush(stderr);
            abort();
          }
          const auto &active_mask = m_shader->get_active_mask(warp_id, pI);
          if (m_shader->m_config->gpgpu_tma_instruction_issue_hold &&
              !pI->has_explicit_dependency_control() &&
              !(pI->tma_explicit_elected_region && active_mask.count() == 1) &&
              warp(warp_id).tma_instruction_issue_hold().stalls(
                  now, pI->tma_issue_form != inst_t::tma_issue_form_t::NONE)) {
            issue_trace_log(m_shader, m_id, warp_id,
                            (*iter)->get_dynamic_warp_id(), pI,
                            "STALL_TMA_ISSUE_HOLD", "TMA");
            break;
          }
          const bool shared_store_issue_ready =
              !shared_store_recurrence_applies(m_shader->m_config, pI) ||
              !m_shader->get_active_mask(warp_id, pI).any() ||
              warp(warp_id).shared_store_issue_ready(now);
          const bool shared_load_issue_ready =
              !shared_load_recurrence_applies(m_shader->m_config, pI) ||
              !m_shader->get_active_mask(warp_id, pI).any() ||
              warp(warp_id).shared_load_issue_ready(now);
          const bool mio_issue_ready =
              !mio_service_applies(m_shader->m_config, pI) ||
              !m_shader->get_active_mask(warp_id, pI).any() ||
              m_shader->mio_issue_ready(now);
          const uint64_t issue_cycle =
              m_shader->m_gpu->gpu_tot_sim_cycle +
              m_shader->m_gpu->gpu_sim_cycle;
          const bool release_memory_ready =
              !pI->is_release_memory() ||
              !m_shader->get_active_mask(warp_id, pI).any() ||
              m_shader->prior_memory_complete(warp_id);
          const bool dependency_ready =
              warp(warp_id).instruction_dependency_ready(*pI, issue_cycle);
          const bool scoreboard_ready =
              pI->has_explicit_dependency_control() ||
              !m_scoreboard->checkCollision(warp_id, pI);
          const bool frontend_ready =
              !dependency_ready || !scoreboard_ready ||
              m_shader->frontend_instruction_can_issue(warp_id);
          const bool native_register_file_ready =
              !dependency_ready || !scoreboard_ready || !frontend_ready ||
              m_shader->native_register_file_can_issue(
                  *pI, (*iter)->get_dynamic_warp_id(), m_id);
          const bool wgmma_result_dispatch_ready =
              !dependency_ready || !scoreboard_ready ||
              !frontend_ready || !native_register_file_ready ||
              m_shader->wgmma_result_dispatch_can_issue(pI, issue_cycle,
                                                        m_id);
          if (dependency_ready && release_memory_ready && scoreboard_ready &&
              frontend_ready && native_register_file_ready &&
              wgmma_result_dispatch_ready && shared_load_issue_ready &&
              shared_store_issue_ready && mio_issue_ready &&
              m_shader->shared_fence_issue_ready(warp_id, pI) &&
              (pI->op != BARRIER_OP || m_shader->named_barrier_issue_ready(warp_id))) {
            SCHED_GPPRINTF(
                "Warp (warp_id %u, dynamic_warp_id %u) passes scoreboard\n",
                (*iter)->get_warp_id(), (*iter)->get_dynamic_warp_id());
            ready_inst = true;

            const active_mask_t &active_mask =
                m_shader->get_active_mask(warp_id, pI);

            assert(warp(warp_id).inst_in_pipeline());

            if (is_wgmma_async_group_control(pI)) {
              unsigned wgmma_warp_ids[WGMMA_WARPGROUP_SIZE] = {
                  (unsigned)-1, (unsigned)-1, (unsigned)-1, (unsigned)-1};
              unsigned wgmma_warp_count = 0;
              bool wgmma_can_issue =
                  get_wgmma_warpgroup(warp_id, pI, wgmma_warp_ids,
                                      &wgmma_warp_count);
              if (!wgmma_can_issue)
                ready_no_issue_reason = "WGMMA_GROUP_LOOKUP";
              if (wgmma_can_issue)
                wgmma_can_issue = wgmma_warpgroup_ready(
                    wgmma_warp_ids, wgmma_warp_count, pI,
                    &ready_no_issue_reason);
              if (wgmma_can_issue)
                wgmma_can_issue = m_shader->can_issue_wgmma_warpgroup(
                    wgmma_warp_ids, wgmma_warp_count, *m_sp_out, pI,
                    &ready_no_issue_reason);
              if (wgmma_can_issue) {
                m_shader->issue_wgmma_warpgroup_control(
                    *m_sp_out, pI, wgmma_warp_ids, wgmma_warp_count, m_id);
                for (unsigned i = 0; i < wgmma_warp_count; ++i)
                  issued_warpgroup_ids[i] = wgmma_warp_ids[i];
                issued_warpgroup_count = wgmma_warp_count;
                issued++;
                issued_inst = true;
                warp_inst_issued = true;
                warpgroup_inst_issued = true;
                previous_issued_inst_exec_type = exec_unit_type_t::SP;
              }
            } else if ((pI->op == LOAD_OP) || (pI->op == STORE_OP) ||
                (pI->op == MEMORY_BARRIER_OP) ||
                (pI->op == TENSOR_CORE_LOAD_OP) ||
                (pI->op == TENSOR_CORE_STORE_OP)) {
              const bool mem_pipe_avail = m_mem_out->has_free(
                  m_shader->m_config->sub_core_model, m_id);
              const bool mio_queue_avail = m_shader->mio_queue_can_issue(
                  *pI, m_id, issue_cycle);
              if (!mem_pipe_avail)
                ready_no_issue_reason = "MEM_PIPE";
              else if (!mio_queue_avail)
                ready_no_issue_reason = "MIO_QUEUE";
              if (mem_pipe_avail && mio_queue_avail &&
                  (!diff_exec_units ||
                   previous_issued_inst_exec_type != exec_unit_type_t::MEM)) {
                m_shader->issue_warp(*m_mem_out, pI, active_mask, warp_id,
                                     m_id);
                issued++;
                issued_inst = true;
                warp_inst_issued = true;
                previous_issued_inst_exec_type = exec_unit_type_t::MEM;
              }
            } else {
              // This code need to be refactored
              if (pI->op != TENSOR_CORE_OP &&
                  pI->op != TENSOR_MEMORY_ACCELERATOR_OP &&
                  pI->op != SFU_OP &&
                  pI->op != DP_OP &&
                  pI->op != TENSOR_MEMORY_ACCELERATOR_OP &&
                  pI->op != ASYNC_COPY_OP &&
                  !(pI->op == TENSOR_MAP_OP &&
                    m_shader->m_config->gpgpu_num_tensormap_units > 0) &&
                  !(pI->op >= SPEC_UNIT_START_ID)) {
                bool execute_on_SP = false;
                bool execute_on_INT = false;
                const bool cta_barrier_available =
                    m_shader->cta_barrier_can_issue(*pI, issue_cycle);
                if (!cta_barrier_available)
                  ready_no_issue_reason = "CTA_BARRIER";

                bool sp_pipe_avail =
                    (m_shader->m_config->gpgpu_num_sp_units > 0) &&
                    m_sp_out->has_free(m_shader->m_config->sub_core_model,
                                       m_id);
                bool int_pipe_avail =
                    (m_shader->m_config->gpgpu_num_int_units > 0) &&
                    m_int_out->has_free(m_shader->m_config->sub_core_model,
                                        m_id);

                if (cta_barrier_available &&
                    m_shader->m_config->gpgpu_num_int_units > 0 &&
                    !int_pipe_avail && pI->op != SP_OP)
                  ready_no_issue_reason = "INT_PIPE";

                // if INT unit pipline exist, then execute ALU and INT
                // operations on INT unit and SP-FPU on SP unit (like in Volta)
                // if INT unit pipline does not exist, then execute all ALU, INT
                // and SP operations on SP unit (as in Fermi, Pascal GPUs)
                if (cta_barrier_available &&
                    m_shader->m_config->gpgpu_num_int_units > 0 &&
                    int_pipe_avail && pI->op != SP_OP &&
                    !(diff_exec_units &&
                      previous_issued_inst_exec_type == exec_unit_type_t::INT))
                  execute_on_INT = true;
                else if (cta_barrier_available && sp_pipe_avail &&
                         (m_shader->m_config->gpgpu_num_int_units == 0 ||
                          (m_shader->m_config->gpgpu_num_int_units > 0 &&
                           pI->op == SP_OP)) &&
                         !(diff_exec_units && previous_issued_inst_exec_type ==
                                                  exec_unit_type_t::SP))
                  execute_on_SP = true;

                if (execute_on_INT || execute_on_SP) {
                  // Jin: special for CDP api
                  if (pI->m_is_cdp && !warp(warp_id).m_cdp_dummy) {
                    assert(warp(warp_id).m_cdp_latency == 0);

                    if (pI->m_is_cdp == 1)
                      warp(warp_id).m_cdp_latency =
                          m_shader->m_config->gpgpu_ctx->func_sim
                              ->cdp_latency[pI->m_is_cdp - 1];
                    else  // cudaLaunchDeviceV2 and cudaGetParameterBufferV2
                      warp(warp_id).m_cdp_latency =
                          m_shader->m_config->gpgpu_ctx->func_sim
                              ->cdp_latency[pI->m_is_cdp - 1] +
                          m_shader->m_config->gpgpu_ctx->func_sim
                                  ->cdp_latency[pI->m_is_cdp] *
                              active_mask.count();
                    warp(warp_id).m_cdp_dummy = true;
                    break;
                  } else if (pI->m_is_cdp && warp(warp_id).m_cdp_dummy) {
                    assert(warp(warp_id).m_cdp_latency == 0);
                    warp(warp_id).m_cdp_dummy = false;
                  }
                }

                if (execute_on_SP) {
                  m_shader->issue_warp(*m_sp_out, pI, active_mask, warp_id,
                                       m_id);
                  issued++;
                  issued_inst = true;
                  warp_inst_issued = true;
                  previous_issued_inst_exec_type = exec_unit_type_t::SP;
                } else if (execute_on_INT) {
                  m_shader->issue_warp(*m_int_out, pI, active_mask, warp_id,
                                       m_id);
                  issued++;
                  issued_inst = true;
                  warp_inst_issued = true;
                  previous_issued_inst_exec_type = exec_unit_type_t::INT;
                }
              } else if ((m_shader->m_config->gpgpu_num_dp_units > 0) &&
                         (pI->op == DP_OP) &&
                         !(diff_exec_units && previous_issued_inst_exec_type ==
                                                  exec_unit_type_t::DP)) {
                bool dp_pipe_avail =
                    (m_shader->m_config->gpgpu_num_dp_units > 0) &&
                    m_dp_out->has_free(m_shader->m_config->sub_core_model,
                                       m_id);

                if (dp_pipe_avail) {
                  m_shader->issue_warp(*m_dp_out, pI, active_mask, warp_id,
                                       m_id);
                  issued++;
                  issued_inst = true;
                  warp_inst_issued = true;
                  previous_issued_inst_exec_type = exec_unit_type_t::DP;
                }
              }  // If the DP units = 0 (like in Fermi archi), then execute DP
                 // inst on SFU unit
              else if (((m_shader->m_config->gpgpu_num_dp_units == 0 &&
                         pI->op == DP_OP) ||
                        (pI->op == SFU_OP) || (pI->op == ALU_SFU_OP)) &&
                       !(diff_exec_units && previous_issued_inst_exec_type ==
                                                exec_unit_type_t::SFU)) {
                bool sfu_pipe_avail =
                    (m_shader->m_config->gpgpu_num_sfu_units > 0) &&
                    m_sfu_out->has_free(m_shader->m_config->sub_core_model,
                                        m_id);
                const bool mio_queue_avail = m_shader->mio_queue_can_issue(
                    *pI, m_id, issue_cycle);
                if (!sfu_pipe_avail)
                  ready_no_issue_reason = "SFU_PIPE";
                else if (!mio_queue_avail)
                  ready_no_issue_reason = "MIO_QUEUE";

                if (sfu_pipe_avail && mio_queue_avail) {
                  m_shader->issue_warp(*m_sfu_out, pI, active_mask, warp_id,
                                       m_id);
                  issued++;
                  issued_inst = true;
                  warp_inst_issued = true;
                  previous_issued_inst_exec_type = exec_unit_type_t::SFU;
                }
              } else if ((pI->op == TENSOR_CORE_OP) &&
                         !(diff_exec_units && previous_issued_inst_exec_type ==
                                                  exec_unit_type_t::TENSOR)) {
                const bool is_wgmma = is_wgmma_mma_async(pI);
                if (is_wgmma &&
                    m_shader->m_config->gpgpu_wgmma_warp_arrival_model) {
                  unsigned wgmma_warp_ids[WGMMA_WARPGROUP_SIZE] = {
                      (unsigned)-1, (unsigned)-1, (unsigned)-1,
                      (unsigned)-1};
                  unsigned wgmma_warp_count = 0;
                  bool found = get_wgmma_warpgroup(
                      warp_id, pI, wgmma_warp_ids, &wgmma_warp_count);
                  if (!found) {
                    ready_no_issue_reason = "WGMMA_GROUP_LOOKUP";
                  } else {
                    shader_core_ctx::wgmma_arrival_status_t status =
                        m_shader->register_wgmma_warp_arrival(
                            warp_id, wgmma_warp_ids, wgmma_warp_count,
                            *m_tensor_core_out, pI, m_id,
                            &ready_no_issue_reason);
                    if (status == shader_core_ctx::WGMMA_ARRIVAL_LATCHED) {
                      wgmma_arrival_latched = true;
                    } else if (status ==
                               shader_core_ctx::WGMMA_ARRIVAL_COMPLETE) {
                      m_shader->issue_wgmma_warpgroup(
                          *m_tensor_core_out, pI, wgmma_warp_ids,
                          wgmma_warp_count, m_id);
                      for (unsigned i = 0; i < wgmma_warp_count; ++i)
                        issued_warpgroup_ids[i] = wgmma_warp_ids[i];
                      issued_warpgroup_count = wgmma_warp_count;
                      issued++;
                      issued_inst = true;
                      warp_inst_issued = true;
                      warpgroup_inst_issued = true;
                      previous_issued_inst_exec_type =
                          exec_unit_type_t::TENSOR;
                    }
                  }
                } else {
                  bool tensor_core_pipe_avail =
                      (m_shader->m_config->gpgpu_num_tensor_core_units > 0) &&
                      m_tensor_core_out->has_free(
                          m_shader->m_config->sub_core_model, m_id) &&
                      m_shader->tcgen05_frontend_available(
                          pI, active_mask, issue_cycle, warp_id, m_id);
                  const bool tensor_scheduler_avail =
                      m_shader->tensor_core_scheduler_can_issue(*pI, m_id,
                                                                issue_cycle);
                  if (!tensor_core_pipe_avail)
                    ready_no_issue_reason = "TENSOR_PIPE";
                  else if (!tensor_scheduler_avail)
                    ready_no_issue_reason = "TENSOR_ADMISSION";
                  if (tensor_core_pipe_avail && tensor_scheduler_avail &&
                      is_wgmma) {
                    unsigned wgmma_warp_ids[WGMMA_WARPGROUP_SIZE] = {
                        (unsigned)-1, (unsigned)-1, (unsigned)-1,
                        (unsigned)-1};
                    unsigned wgmma_warp_count = 0;
                    bool wgmma_can_issue = get_wgmma_warpgroup(
                        warp_id, pI, wgmma_warp_ids, &wgmma_warp_count);
                    if (!wgmma_can_issue)
                      ready_no_issue_reason = "WGMMA_GROUP_LOOKUP";
                    if (wgmma_can_issue)
                      wgmma_can_issue = wgmma_warpgroup_ready(
                          wgmma_warp_ids, wgmma_warp_count, pI,
                          &ready_no_issue_reason);
                    if (wgmma_can_issue)
                      wgmma_can_issue =
                          m_shader->can_issue_wgmma_warpgroup(
                              wgmma_warp_ids, wgmma_warp_count,
                              *m_tensor_core_out, pI,
                              &ready_no_issue_reason);
                    if (wgmma_can_issue) {
                      m_shader->issue_wgmma_warpgroup(
                          *m_tensor_core_out, pI, wgmma_warp_ids,
                          wgmma_warp_count, m_id);
                      for (unsigned i = 0; i < wgmma_warp_count; ++i)
                        issued_warpgroup_ids[i] = wgmma_warp_ids[i];
                      issued_warpgroup_count = wgmma_warp_count;
                      issued++;
                      issued_inst = true;
                      warp_inst_issued = true;
                      warpgroup_inst_issued = true;
                      previous_issued_inst_exec_type =
                          exec_unit_type_t::TENSOR;
                    }
                  } else if (tensor_core_pipe_avail &&
                             tensor_scheduler_avail && !is_wgmma) {
                    m_shader->tensor_core_scheduler_reserve(*pI, m_id,
                                                            issue_cycle);
                    m_shader->issue_warp(*m_tensor_core_out, pI, active_mask,
                                         warp_id, m_id);
                    issued++;
                    issued_inst = true;
                    warp_inst_issued = true;
                    previous_issued_inst_exec_type = exec_unit_type_t::TENSOR;
                  }
                }
              } else if ((pI->op == TENSOR_MEMORY_ACCELERATOR_OP) &&
                         !(diff_exec_units && previous_issued_inst_exec_type ==
                                                  exec_unit_type_t::TMA_UNIT)) {
                bool tma_pipe_avail =
                    (m_shader->m_config->gpgpu_num_tma_units > 0) &&
                    m_tma_out->has_free(m_shader->m_config->sub_core_model,
                                        m_id) &&
                    m_shader->tma_frontend_available(pI, active_mask);

                if (tma_pipe_avail) {
                  m_shader->issue_warp(*m_tma_out, pI, active_mask, warp_id,
                                       m_id);
                  issued++;
                  issued_inst = true;
                  warp_inst_issued = true;
                  previous_issued_inst_exec_type = exec_unit_type_t::TMA_UNIT;
                }
              } else if ((pI->op == ASYNC_COPY_OP) &&
                         !(diff_exec_units && previous_issued_inst_exec_type ==
                                                  exec_unit_type_t::
                                                      CP_ASYNC_UNIT)) {
                bool cp_async_pipe_avail =
                    (m_shader->m_config->gpgpu_num_cp_async_units > 0) &&
                    m_cp_async_out->has_free(
                        m_shader->m_config->sub_core_model, m_id);

                if (cp_async_pipe_avail) {
                  m_shader->issue_warp(*m_cp_async_out, pI, active_mask,
                                       warp_id, m_id);
                  issued++;
                  issued_inst = true;
                  warp_inst_issued = true;
                  previous_issued_inst_exec_type =
                      exec_unit_type_t::CP_ASYNC_UNIT;
                }
              } else if ((pI->op == TENSOR_MAP_OP) &&
                         !(diff_exec_units && previous_issued_inst_exec_type ==
                                                  exec_unit_type_t::
                                                      TENSOR_MAP_UNIT)) {
                bool tensormap_pipe_avail =
                    (m_shader->m_config->gpgpu_num_tensormap_units > 0) &&
                    m_tensormap_out->has_free(
                        m_shader->m_config->sub_core_model, m_id);

                if (tensormap_pipe_avail) {
                  m_shader->issue_warp(*m_tensormap_out, pI, active_mask,
                                       warp_id, m_id);
                  issued++;
                  issued_inst = true;
                  warp_inst_issued = true;
                  previous_issued_inst_exec_type =
                      exec_unit_type_t::TENSOR_MAP_UNIT;
                }
              } else if ((pI->op >= SPEC_UNIT_START_ID) &&
                         !(diff_exec_units &&
                           previous_issued_inst_exec_type ==
                               exec_unit_type_t::SPECIALIZED)) {
                unsigned spec_id = pI->op - SPEC_UNIT_START_ID;
                assert(spec_id < m_shader->m_config->m_specialized_unit.size());
                register_set *spec_reg_set = m_spec_cores_out[spec_id];
                bool spec_pipe_avail =
                    (m_shader->m_config->m_specialized_unit[spec_id].num_units >
                     0) &&
                    spec_reg_set->has_free(m_shader->m_config->sub_core_model,
                                           m_id);

                if (spec_pipe_avail) {
                  m_shader->issue_warp(*spec_reg_set, pI, active_mask, warp_id,
                                       m_id);
                  issued++;
                  issued_inst = true;
                  warp_inst_issued = true;
                  previous_issued_inst_exec_type =
                      exec_unit_type_t::SPECIALIZED;
                }
              }

            }  // end of else
          } else {
            if (!dependency_ready) {
              SCHED_GPPRINTF(
                  "Warp (warp_id %u, dynamic_warp_id %u) fails native "
                  "dependency control\n",
                  (*iter)->get_warp_id(), (*iter)->get_dynamic_warp_id());
              const uint64_t issue_cycle =
                  m_shader->m_gpu->gpu_tot_sim_cycle +
                  m_shader->m_gpu->gpu_sim_cycle;
              const uint8_t pending_wait_mask =
                  warp(warp_id).instruction_pending_wait_mask(*pI,
                                                              issue_cycle);
              char dependency_reason[32];
              if (pending_wait_mask != 0) {
                snprintf(dependency_reason, sizeof(dependency_reason),
                         "BARRIER_0x%x", pending_wait_mask);
              } else {
                snprintf(dependency_reason, sizeof(dependency_reason), "%s",
                         warp(warp_id).instruction_control_delay_ready(
                             issue_cycle)
                             ? "DEPENDENCY_OTHER"
                             : "CONTROL_DELAY");
              }
              issue_trace_log(m_shader, m_id, warp_id,
                              (*iter)->get_dynamic_warp_id(), pI,
                              "STALL_NATIVE_DEPENDENCY", dependency_reason);
            } else if (!scoreboard_ready) {
              SCHED_GPPRINTF(
                  "Warp (warp_id %u, dynamic_warp_id %u) fails scoreboard\n",
                  (*iter)->get_warp_id(), (*iter)->get_dynamic_warp_id());
              const reg_producer_t producer =
                  m_scoreboard->getCollisionType(warp_id, pI);
              issue_trace_log(m_shader, m_id, warp_id,
                              (*iter)->get_dynamic_warp_id(), pI,
                              "STALL_SCOREBOARD",
                              issue_trace_producer_name(producer));
            } else if (!frontend_ready) {
              ready_inst = true;
              ready_no_issue_reason = "DEFERRED_CTA_BARRIER";
              issue_trace_log(m_shader, m_id, warp_id,
                              (*iter)->get_dynamic_warp_id(), pI,
                              "STALL_DEFERRED_BARRIER", "CTA_BARRIER");
            } else if (!wgmma_result_dispatch_ready) {
              ready_inst = true;
              ready_no_issue_reason = "WGMMA_RESULT_DISPATCH";
              issue_trace_log(m_shader, m_id, warp_id,
                              (*iter)->get_dynamic_warp_id(), pI,
                              "STALL_WGMMA_DISPATCH", "RESULT_SIDE");
            } else {
              ready_inst = true;
              ready_no_issue_reason = "RF_ALLOCATE";
              issue_trace_log(m_shader, m_id, warp_id,
                              (*iter)->get_dynamic_warp_id(), pI,
                              "STALL_NATIVE_RF", "READ_PORTS");
            }
          }
        }
      } else if (valid) {
        // this case can happen after a return instruction in diverged warp
        SCHED_GPPRINTF(
            "Warp (warp_id %u, dynamic_warp_id %u) return from diverged warp "
            "flush\n",
            (*iter)->get_warp_id(), (*iter)->get_dynamic_warp_id());
        warp(warp_id).set_next_pc(pc);
        warp(warp_id).ibuffer_flush();
      }
      // A control-hazard flush leaves the local pI non-null. Do not inspect
      // its operands for tracing unless it still matches the SIMT PC.
      const bool current_inst = pI != NULL && valid && pc == pI->pc;
      if (warp_inst_issued) {
        SCHED_ISSUE_TRACE(pI, warp_id, (*iter)->get_dynamic_warp_id(),
                          "ISSUE", "-");
        SCHED_GPPRINTF(
            "Warp (warp_id %u, dynamic_warp_id %u) issued %u instructions\n",
            (*iter)->get_warp_id(), (*iter)->get_dynamic_warp_id(), issued);
        if (warpgroup_inst_issued)
          do_on_warpgroup_issued(issued_warpgroup_ids,
                                 issued_warpgroup_count, issued, iter);
        else
          do_on_warp_issued(warp_id, issued, iter);
        if (warpgroup_inst_issued) break;
      } else if (current_inst &&
                 warp(warp_id).instruction_dependency_ready(
                     *pI, m_shader->m_gpu->gpu_tot_sim_cycle +
                              m_shader->m_gpu->gpu_sim_cycle) &&
                 (pI->has_explicit_dependency_control() ||
                  !m_scoreboard->checkCollision(warp_id, pI))) {
        issue_trace_log(m_shader, m_id, warp_id, (*iter)->get_dynamic_warp_id(),
                        pI, "STALL_READY_NO_ISSUE", ready_no_issue_reason);
      }
      checked++;
    }
    if (wgmma_arrival_latched) break;
    if (issued) {
      issued_warp_id = warp_id;
      // This might be a bit inefficient, but we need to maintain
      // two ordered list for proper scheduler execution.
      // We could remove the need for this loop by associating a
      // supervised_is index with each entry in the
      // m_next_cycle_prioritized_warps vector. For now, just run through until
      // you find the right warp_id
      for (std::vector<shd_warp_t *>::const_iterator supervised_iter =
               m_supervised_warps.begin();
           supervised_iter != m_supervised_warps.end(); ++supervised_iter) {
        if (*iter == *supervised_iter) {
          m_last_supervised_issued = supervised_iter;
        }
      }
      m_num_issued_last_cycle = issued;
      if (issued == 1)
        m_stats->single_issue_nums[m_id]++;
      else if (issued > 1)
        m_stats->dual_issue_nums[m_id]++;
      else
        abort();  // issued should be > 0

      break;
    }
  }

  // issue stall statistics:
  if (!valid_inst)
    m_stats->shader_cycle_distro[0]++;  // idle or control hazard
  else if (!ready_inst)
    m_stats->shader_cycle_distro[1]++;  // waiting for RAW hazards (possibly due
                                        // to memory)
  else if (!issued_inst)
    m_stats->shader_cycle_distro[2]++;  // pipeline stalled

  // NCU-style per-warp stall classification
  for (auto it = m_supervised_warps.begin(); it != m_supervised_warps.end();
       ++it) {
    if (*it == NULL || (*it)->done_exit()) continue;

    unsigned wid = (*it)->get_warp_id();
    warp_stall_reason_t reason;

    if (issued_inst && wid == issued_warp_id) {
      reason = STALL_SELECTED;
    } else if (warp(wid).waiting()) {
      if (!m_shader->named_arrive_warp_ready(wid)) {
        reason = STALL_BARRIER;
      } else if (m_shader->warp_waiting_at_barrier(wid)) {
        auto btype = m_shader->get_warp_barrier_type(wid);
        if (btype == BARRIER_WAIT_MBARRIER ||
            btype == BARRIER_WAIT_BULK_GROUP ||
            btype == BARRIER_WAIT_CP_ASYNC_GROUP)
          reason = STALL_WAIT_TMA;
        else if (btype == BARRIER_WAIT_WGMMA_GROUP ||
                 btype == BARRIER_WAIT_WGMMA_ARRIVAL)
          reason = STALL_WAIT_WGMMA;
        else if (btype == BARRIER_WAIT_TCGEN05)
          reason = STALL_WAIT_TCGEN05;
        else
          reason = STALL_BARRIER;
      } else if (m_shader->warp_waiting_at_mem_barrier(wid))
        reason = STALL_MEMBAR;
      else if (warp(wid).is_waiting_ldgsts())
        reason = STALL_WAIT_TMA;
      else if (warp(wid).blocking_atomics() > 0)
        reason = STALL_ATOMIC;
      else if (warp(wid).functional_done())
        reason = STALL_NO_INSTRUCTION;  // all threads done, draining pipeline
      else
        reason = STALL_BARRIER;  // other waiting
    } else if (!warp(wid).tma_issue_ready(
                   m_shader->m_gpu->gpu_tot_sim_cycle +
                   m_shader->m_gpu->gpu_sim_cycle)) {
      reason = STALL_MIO_THROTTLE;
    } else if (!warp(wid).tensormap_issue_ready(
                   m_shader->m_gpu->gpu_tot_sim_cycle +
                   m_shader->m_gpu->gpu_sim_cycle)) {
      reason = STALL_MIO_THROTTLE;
    } else if (warp(wid).ibuffer_empty()) {
      reason = STALL_NO_INSTRUCTION;
    } else {
      const warp_inst_t *pI = warp(wid).ibuffer_next_inst();
      bool valid = warp(wid).ibuffer_next_valid();
      unsigned pc = 0;
      unsigned rpc = 0;
      bool current_inst = valid && pI != NULL;
      if (current_inst) {
        m_shader->get_pdom_stack_top_info(wid, pI, &pc, &rpc);
        current_inst = (pc == pI->pc);
      }
      // Mirror the issue-path control-hazard gate without mutating the ibuffer
      // from this statistics-only pass.
      if (!current_inst) {
        reason = STALL_NO_INSTRUCTION;
      } else if (shared_load_recurrence_applies(m_shader->m_config, pI) &&
                 m_shader->get_active_mask(wid, pI).any() &&
                 !warp(wid).shared_load_issue_ready(
                     m_shader->m_gpu->gpu_tot_sim_cycle +
                     m_shader->m_gpu->gpu_sim_cycle)) {
        reason = STALL_MIO_THROTTLE;
      } else if (shared_store_recurrence_applies(m_shader->m_config, pI) &&
                 m_shader->get_active_mask(wid, pI).any() &&
                 !warp(wid).shared_store_issue_ready(
                     m_shader->m_gpu->gpu_tot_sim_cycle +
                     m_shader->m_gpu->gpu_sim_cycle)) {
        reason = STALL_MIO_THROTTLE;
      } else if (mio_service_applies(m_shader->m_config, pI) &&
                 m_shader->get_active_mask(wid, pI).any() &&
                 !m_shader->mio_issue_ready(
                     m_shader->m_gpu->gpu_tot_sim_cycle +
                     m_shader->m_gpu->gpu_sim_cycle)) {
        reason = STALL_MIO_THROTTLE;
      } else if (!m_shader->shared_fence_issue_ready(wid, pI) ||
                 (pI->is_release_memory() &&
                  !m_shader->prior_memory_complete(wid))) {
        reason = STALL_MEMBAR;
      } else if (pI->op == BARRIER_OP &&
                 !m_shader->named_barrier_issue_ready(wid)) {
        reason = STALL_BARRIER;
      } else if (!warp(wid).instruction_dependency_ready(
                     *pI, m_shader->m_gpu->gpu_tot_sim_cycle +
                              m_shader->m_gpu->gpu_sim_cycle)) {
        reason = STALL_SCOREBOARD_OTHER;
      } else if (!pI->has_explicit_dependency_control() &&
                 m_scoreboard->checkCollision(wid, pI)) {
        // Scoreboard stall — classify by producer type
        reg_producer_t prod = m_scoreboard->getCollisionType(wid, pI);
        switch (prod) {
          case PROD_MEM_GLOBAL:  reason = STALL_SCOREBOARD_MEM_GLOBAL; break;
          case PROD_MEM_SHARED:  reason = STALL_SCOREBOARD_MEM_SHARED; break;
          case PROD_TENSOR_CORE: reason = STALL_SCOREBOARD_TENSOR_CORE; break;
          case PROD_SP_INT:      reason = STALL_SCOREBOARD_SP_INT; break;
          case PROD_SFU:         reason = STALL_SCOREBOARD_SFU; break;
          case PROD_TMA:         reason = STALL_SCOREBOARD_TMA; break;
          default:               reason = STALL_SCOREBOARD_OTHER; break;
        }
      } else {
        // No scoreboard collision — check if FU is available
        unsigned op = pI->op;
        bool fu_full = false;
        bool is_mio = false;

        if (op == LOAD_OP || op == STORE_OP ||
            op == TENSOR_CORE_LOAD_OP || op == TENSOR_CORE_STORE_OP ||
            op == MEMORY_BARRIER_OP || op == TENSOR_MEMORY_ACCELERATOR_OP ||
            op == ASYNC_COPY_OP ||
            (op == TENSOR_MAP_OP &&
             m_shader->m_config->gpgpu_num_tensormap_units > 0)) {
          is_mio = true;
          if (op == TENSOR_MEMORY_ACCELERATOR_OP) {
            const active_mask_t &tma_active_mask =
                m_shader->get_active_mask(wid, pI);
            fu_full = !m_tma_out->has_free(m_shader->m_config->sub_core_model, m_id);
            fu_full = fu_full ||
                      !m_shader->tma_frontend_available(pI, tma_active_mask);
          } else if (op == ASYNC_COPY_OP)
            fu_full = m_shader->m_config->gpgpu_num_cp_async_units == 0 ||
                      !m_cp_async_out->has_free(
                m_shader->m_config->sub_core_model, m_id);
          else if (op == TENSOR_MAP_OP)
            fu_full = !m_tensormap_out->has_free(
                m_shader->m_config->sub_core_model, m_id);
          else
            fu_full =
                !m_mem_out->has_free(m_shader->m_config->sub_core_model,
                                     m_id) ||
                !m_shader->mio_queue_can_issue(
                    *pI, m_id,
                    m_shader->m_gpu->gpu_tot_sim_cycle +
                        m_shader->m_gpu->gpu_sim_cycle);
        } else if (op == TENSOR_CORE_OP) {
          fu_full = !m_tensor_core_out->has_free(m_shader->m_config->sub_core_model, m_id);
        } else if (op == SFU_OP || op == ALU_SFU_OP ||
                   (op == DP_OP && m_shader->m_config->gpgpu_num_dp_units == 0)) {
          is_mio = pI->is_mio_client();
          fu_full = !m_sfu_out->has_free(m_shader->m_config->sub_core_model,
                                         m_id) ||
                    !m_shader->mio_queue_can_issue(
                        *pI, m_id,
                        m_shader->m_gpu->gpu_tot_sim_cycle +
                            m_shader->m_gpu->gpu_sim_cycle);
        } else if (op == DP_OP) {
          fu_full = !m_dp_out->has_free(m_shader->m_config->sub_core_model, m_id);
        } else if (op == SP_OP || op == INTP_OP || op == ALU_OP) {
          if (m_shader->m_config->gpgpu_num_int_units > 0 && op != SP_OP)
            fu_full = !m_int_out->has_free(m_shader->m_config->sub_core_model, m_id);
          else
            fu_full = !m_sp_out->has_free(m_shader->m_config->sub_core_model, m_id);
        }

        if (fu_full) {
          reason = is_mio ? STALL_MIO_THROTTLE : STALL_MATH_PIPE_THROTTLE;
        } else if (issued_inst) {
          reason = STALL_NOT_SELECTED;
        } else {
          reason = STALL_PIPE_STALL_OTHER;
        }
      }
    }
    m_stats->warp_stall_counts[reason]++;
  }
}

void scheduler_unit::do_on_warp_issued(
    unsigned warp_id, unsigned num_issued,
    const std::vector<shd_warp_t *>::const_iterator &prioritized_iter) {
  m_stats->event_warp_issued(m_shader->get_sid(), warp_id, num_issued,
                             warp(warp_id).get_dynamic_warp_id());
  warp(warp_id).ibuffer_step();
}

void scheduler_unit::do_on_warpgroup_issued(
    const unsigned *warp_ids, unsigned count, unsigned num_issued,
    const std::vector<shd_warp_t *>::const_iterator &prioritized_iter) {
  (void)prioritized_iter;
  for (unsigned i = 0; i < count; ++i) {
    unsigned warp_id = warp_ids[i];
    m_stats->event_warp_issued(m_shader->get_sid(), warp_id, num_issued,
                               warp(warp_id).get_dynamic_warp_id());
    warp(warp_id).ibuffer_step();
  }
}

bool scheduler_unit::sort_warps_by_oldest_dynamic_id(shd_warp_t *lhs,
                                                     shd_warp_t *rhs) {
  if (rhs && lhs) {
    if (lhs->done_exit() || lhs->waiting()) {
      return false;
    } else if (rhs->done_exit() || rhs->waiting()) {
      return true;
    } else {
      return lhs->get_dynamic_warp_id() < rhs->get_dynamic_warp_id();
    }
  } else {
    return lhs < rhs;
  }
}

void lrr_scheduler::order_warps() {
  order_lrr(m_next_cycle_prioritized_warps, m_supervised_warps,
            m_last_supervised_issued, m_supervised_warps.size());
}
void rrr_scheduler::order_warps() {
  order_rrr(m_next_cycle_prioritized_warps, m_supervised_warps,
            m_last_supervised_issued, m_supervised_warps.size());
}

void gto_scheduler::order_warps() {
  order_by_priority(m_next_cycle_prioritized_warps, m_supervised_warps,
                    m_last_supervised_issued, m_supervised_warps.size(),
                    ORDERING_GREEDY_THEN_PRIORITY_FUNC,
                    scheduler_unit::sort_warps_by_oldest_dynamic_id);
}

void oldest_scheduler::order_warps() {
  order_by_priority(m_next_cycle_prioritized_warps, m_supervised_warps,
                    m_last_supervised_issued, m_supervised_warps.size(),
                    ORDERED_PRIORITY_FUNC_ONLY,
                    scheduler_unit::sort_warps_by_oldest_dynamic_id);
}

void two_level_active_scheduler::do_on_warp_issued(
    unsigned warp_id, unsigned num_issued,
    const std::vector<shd_warp_t *>::const_iterator &prioritized_iter) {
  scheduler_unit::do_on_warp_issued(warp_id, num_issued, prioritized_iter);
  if (SCHEDULER_PRIORITIZATION_LRR == m_inner_level_prioritization) {
    std::vector<shd_warp_t *> new_active;
    order_lrr(new_active, m_next_cycle_prioritized_warps, prioritized_iter,
              m_next_cycle_prioritized_warps.size());
    m_next_cycle_prioritized_warps = new_active;
  } else {
    fprintf(stderr, "Unimplemented m_inner_level_prioritization: %d\n",
            m_inner_level_prioritization);
    abort();
  }
}

void two_level_active_scheduler::order_warps() {
  // Move waiting warps to m_pending_warps
  unsigned num_demoted = 0;
  for (std::vector<shd_warp_t *>::iterator iter =
           m_next_cycle_prioritized_warps.begin();
       iter != m_next_cycle_prioritized_warps.end();) {
    bool waiting = (*iter)->waiting();
    for (int i = 0; i < MAX_INPUT_VALUES; i++) {
      const warp_inst_t *inst = (*iter)->ibuffer_next_inst();
      // Is the instruction waiting on a long operation?
      if (inst && inst->in[i] > 0 &&
          this->m_scoreboard->islongop((*iter)->get_warp_id(), inst->in[i])) {
        waiting = true;
      }
    }

    if (waiting) {
      m_pending_warps.push_back(*iter);
      iter = m_next_cycle_prioritized_warps.erase(iter);
      SCHED_GPPRINTF("DEMOTED warp_id=%d, dynamic_warp_id=%d\n",
                    (*iter)->get_warp_id(), (*iter)->get_dynamic_warp_id());
      ++num_demoted;
    } else {
      ++iter;
    }
  }

  // If there is space in m_next_cycle_prioritized_warps, promote the next
  // m_pending_warps
  unsigned num_promoted = 0;
  if (SCHEDULER_PRIORITIZATION_SRR == m_outer_level_prioritization) {
    while (m_next_cycle_prioritized_warps.size() < m_max_active_warps) {
      m_next_cycle_prioritized_warps.push_back(m_pending_warps.front());
      m_pending_warps.pop_front();
      SCHED_GPPRINTF(
          "PROMOTED warp_id=%d, dynamic_warp_id=%d\n",
          (m_next_cycle_prioritized_warps.back())->get_warp_id(),
          (m_next_cycle_prioritized_warps.back())->get_dynamic_warp_id());
      ++num_promoted;
    }
  } else {
    fprintf(stderr, "Unimplemented m_outer_level_prioritization: %d\n",
            m_outer_level_prioritization);
    abort();
  }
  assert(num_promoted == num_demoted);
}

swl_scheduler::swl_scheduler(shader_core_stats *stats, shader_core_ctx *shader,
                             Scoreboard *scoreboard, simt_stack **simt,
                             std::vector<shd_warp_t *> *warp,
                             register_set *sp_out, register_set *dp_out,
                             register_set *sfu_out, register_set *int_out,
                             register_set *tensor_core_out,
                             std::vector<register_set *> &spec_cores_out,
                             register_set *mem_out, register_set *tma_out,
                             register_set *cp_async_out,
                             register_set *tensormap_out, int id,
                             char *config_string)
    : scheduler_unit(stats, shader, scoreboard, simt, warp, sp_out, dp_out,
                     sfu_out, int_out, tensor_core_out, spec_cores_out, mem_out,
                     tma_out, cp_async_out, tensormap_out, id) {
  unsigned m_prioritization_readin;
  int ret = sscanf(config_string, "warp_limiting:%d:%d",
                   &m_prioritization_readin, &m_num_warps_to_limit);
  assert(2 == ret);
  m_prioritization = (scheduler_prioritization_type)m_prioritization_readin;
  // Currently only GTO is implemented
  assert(m_prioritization == SCHEDULER_PRIORITIZATION_GTO);
  assert(m_num_warps_to_limit <= shader->get_config()->max_warps_per_shader);
}

void swl_scheduler::order_warps() {
  if (SCHEDULER_PRIORITIZATION_GTO == m_prioritization) {
    order_by_priority(m_next_cycle_prioritized_warps, m_supervised_warps,
                      m_last_supervised_issued,
                      MIN(m_num_warps_to_limit, m_supervised_warps.size()),
                      ORDERING_GREEDY_THEN_PRIORITY_FUNC,
                      scheduler_unit::sort_warps_by_oldest_dynamic_id);
  } else {
    fprintf(stderr, "swl_scheduler m_prioritization = %d\n", m_prioritization);
    abort();
  }
}

void shader_core_ctx::read_operands() {
  m_operand_collector.begin_cycle();
  // Keep public PTX arbitration by default. Native calibration can explicitly
  // select ordinary reads first without changing the shared backend's default.
  if (!m_config->gpgpu_wgmma_rf_ordinary_read_priority)
    drain_wgmma_rf_traffic();
  for (unsigned int i = 0; i < m_config->reg_file_port_throughput; ++i)
    m_operand_collector.step();
  // Ordinary warp operand reads win arbitration over asynchronous WGMMA
  // accumulator traffic. Native cross-warpgroup measurements show that a
  // sustained consumer leaves almost the entire pre-existing WGMMA wait tail
  // outstanding, so draining WGMMA first gives the async path the opposite
  // priority from hardware.
  if (m_config->gpgpu_wgmma_rf_ordinary_read_priority)
    drain_wgmma_rf_traffic();
}

address_type coalesced_segment(address_type addr,
                               unsigned segment_size_lg2bytes) {
  return (addr >> segment_size_lg2bytes);
}

// Returns numbers of addresses in translated_addrs, each addr points to a 4B
// (32-bit) word
unsigned shader_core_ctx::translate_local_memaddr(
    address_type localaddr, unsigned tid, unsigned num_shader,
    unsigned datasize, new_addr_type *translated_addrs) {
  // During functional execution, each thread sees its own memory space for
  // local memory, but these need to be mapped to a shared address space for
  // timing simulation.  We do that mapping here.

  address_type thread_base = 0;
  unsigned max_concurrent_threads = 0;
  if (m_config->gpgpu_local_mem_map) {
    // Dnew = D*N + T%nTpC + nTpC*C
    // N = nTpC*nCpS*nS (max concurent threads)
    // C = nS*K + S (hw cta number per gpu)
    // K = T/nTpC   (hw cta number per core)
    // D = data index
    // T = thread
    // nTpC = number of threads per CTA
    // nCpS = number of CTA per shader
    //
    // for a given local memory address threads in a CTA map to contiguous
    // addresses, then distribute across memory space by CTAs from successive
    // shader cores first, then by successive CTA in same shader core
    thread_base =
        4 * (kernel_padded_threads_per_cta *
                 (m_sid + num_shader * (tid / kernel_padded_threads_per_cta)) +
             tid % kernel_padded_threads_per_cta);
    max_concurrent_threads =
        kernel_padded_threads_per_cta * kernel_max_cta_per_shader * num_shader;
  } else {
    // legacy mapping that maps the same address in the local memory space of
    // all threads to a single contiguous address region
    thread_base = 4 * (m_config->n_thread_per_shader * m_sid + tid);
    max_concurrent_threads = num_shader * m_config->n_thread_per_shader;
  }
  assert(thread_base < 4 /*word size*/ * max_concurrent_threads);

  // If requested datasize > 4B, split into multiple 4B accesses
  // otherwise do one sub-4 byte memory access
  unsigned num_accesses = 0;

  if (datasize >= 4) {
    // >4B access, split into 4B chunks
    assert(datasize % 4 == 0);  // Must be a multiple of 4B
    num_accesses = datasize / 4;
    assert(num_accesses <= MAX_ACCESSES_PER_INSN_PER_THREAD);  // max 32B
    assert(
        localaddr % 4 ==
        0);  // Address must be 4B aligned - required if accessing 4B per
             // request, otherwise access will overflow into next thread's space
    for (unsigned i = 0; i < num_accesses; i++) {
      address_type local_word = localaddr / 4 + i;
      address_type linear_address = local_word * max_concurrent_threads * 4 +
                                    thread_base + LOCAL_GENERIC_START;
      translated_addrs[i] = linear_address;
    }
  } else {
    // Sub-4B access, do only one access
    assert(datasize > 0);
    num_accesses = 1;
    address_type local_word = localaddr / 4;
    address_type local_word_offset = localaddr % 4;
    assert((localaddr + datasize - 1) / 4 ==
           local_word);  // Make sure access doesn't overflow into next 4B chunk
    address_type linear_address = local_word * max_concurrent_threads * 4 +
                                  local_word_offset + thread_base +
                                  LOCAL_GENERIC_START;
    translated_addrs[0] = linear_address;
  }
  return num_accesses;
}

/////////////////////////////////////////////////////////////////////////////////////////
int shader_core_ctx::test_res_bus(int latency) {
  for (unsigned i = 0; i < num_result_bus; i++) {
    if (!m_result_bus[i]->test(latency)) {
      return i;
    }
  }
  return -1;
}

void shader_core_ctx::execute() {
  for (unsigned i = 0; i < num_result_bus; i++) {
    *(m_result_bus[i]) >>= 1;
  }
  for (unsigned n = 0; n < m_num_function_units; n++) {
    unsigned multiplier = m_fu[n]->clock_multiplier();
    for (unsigned c = 0; c < multiplier; c++) m_fu[n]->cycle();
    m_fu[n]->active_lanes_in_pipeline();
    unsigned issue_port = m_issue_port[n];
    register_set &issue_inst = m_pipeline_reg[issue_port];
    unsigned reg_id;
    bool partition_issue =
        m_config->sub_core_model && m_fu[n]->is_issue_partitioned();
    if (partition_issue) {
      reg_id = m_fu[n]->get_issue_reg_id();
    }
    warp_inst_t **ready_reg = issue_inst.get_ready(partition_issue, reg_id);
    if (issue_inst.has_ready(partition_issue, reg_id) &&
        m_fu[n]->can_issue(**ready_reg)) {
      bool schedule_wb_now = !m_fu[n]->stallable();
      int resbus = -1;
      if (schedule_wb_now &&
          (resbus = test_res_bus((*ready_reg)->latency)) != -1) {
        assert((*ready_reg)->latency < MAX_ALU_LATENCY);
        m_result_bus[resbus]->set((*ready_reg)->latency);
        m_fu[n]->issue(issue_inst);
      } else if (!schedule_wb_now) {
        m_fu[n]->issue(issue_inst);
      } else {
        // stall issue (cannot reserve result bus)
      }
    }
  }
  m_wgmma.cycle(m_sid, m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
  const uint64_t tcgen05_now = m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle;
  m_tcgen05.cycle(tcgen05_now);
  const flash_gpgpu_sim::tcgen05_timing_stats_t &tcgen05_stats =
      m_tcgen05.stats();
  for (unsigned i = 0; i < flash_gpgpu_sim::TCGEN05_TIMING_OP_COUNT; ++i) {
    m_stats->tcgen05_issued[i] +=
        tcgen05_stats.issued[i] - m_tcgen05_last_stats.issued[i];
    m_stats->tcgen05_completed[i] +=
        tcgen05_stats.completed[i] - m_tcgen05_last_stats.completed[i];
  }
#define ACCUMULATE_TCGEN05_STAT(name) \
  m_stats->tcgen05_##name += tcgen05_stats.name - m_tcgen05_last_stats.name
  ACCUMULATE_TCGEN05_STAT(backend_busy_cycles);
  ACCUMULATE_TCGEN05_STAT(recurrence_table_ops);
  ACCUMULATE_TCGEN05_STAT(recurrence_fallback_ops);
  ACCUMULATE_TCGEN05_STAT(queue_full_stall_cycles);
  ACCUMULATE_TCGEN05_STAT(issue_interval_stall_cycles);
  ACCUMULATE_TCGEN05_STAT(commit_wait_cycles);
  ACCUMULATE_TCGEN05_STAT(ld_wait_cycles);
  ACCUMULATE_TCGEN05_STAT(st_wait_cycles);
#undef ACCUMULATE_TCGEN05_STAT
  m_stats->tcgen05_max_queue_occupancy = std::max<unsigned long long>(
      m_stats->tcgen05_max_queue_occupancy, tcgen05_stats.max_queue_occupancy);
  m_tcgen05_last_stats = tcgen05_stats;
  const std::vector<flash_gpgpu_sim::tcgen05_completion_event_t> events =
      m_tcgen05.take_completion_events();
  for (std::vector<flash_gpgpu_sim::tcgen05_completion_event_t>::const_iterator
           it = events.begin();
       it != events.end(); ++it) {
    if (it->kind ==
        flash_gpgpu_sim::tcgen05_completion_event_t::MBARRIER_ARRIVAL) {
      if (it->multicast_mask) {
        for (unsigned rank = 0; rank < 16; ++rank) {
          if (!(it->multicast_mask & (1u << rank))) continue;
          flash_gpgpu_sim::tb_cluster_target_t target;
          if (!flash_gpgpu_sim::resolve_tb_cluster_rank(this, it->hw_cta_id,
                                                        rank, &target))
            flash_gpgpu_sim::abort_tb_cluster_dead_rank(rank, m_sid,
                                                        it->hw_cta_id);
          const auto warps = target.core->active_warp_mask(target.cta_slot);
          unsigned peer_warp = 0;
          while (peer_warp < warps.size() && !warps.test(peer_warp))
            ++peer_warp;
          assert(peer_warp < warps.size());
          target.core->m_barriers.arrive_mbarrier_async(
              target.cta_slot, peer_warp, it->mbarrier_addr);
        }
      } else {
        m_barriers.arrive_mbarrier_async(it->hw_cta_id, it->warp_id,
                                         it->mbarrier_addr);
      }
    } else {
      issue_trace_log(
          this, static_cast<unsigned>(-1), it->warp_id,
          m_warp[it->warp_id]->get_dynamic_warp_id(), nullptr,
          "TC_WAIT_DRAINED",
          it->kind ==
                  flash_gpgpu_sim::tcgen05_completion_event_t::RELEASE_LD_WAIT
              ? "LD"
              : "ST");
      m_barriers.release_tcgen05_warp(it->warp_id);
    }
  }
  m_tma->cycle();
  release_pending_tma_ctas();
  m_barriers.cycle();
}

void ldst_unit::print_cache_stats(FILE *fp, unsigned &dl1_accesses,
                                  unsigned &dl1_misses) {
  if (m_L1D) {
    m_L1D->print(fp, dl1_accesses, dl1_misses);
  }
}

void ldst_unit::get_cache_stats(cache_stats &cs) {
  // Adds stats to 'cs' from each cache
  if (m_L1D) cs += m_L1D->get_stats();
  if (m_L1C) cs += m_L1C->get_stats();
  if (m_L1T) cs += m_L1T->get_stats();
}

void ldst_unit::get_L1D_sub_stats(struct cache_sub_stats &css) const {
  if (m_L1D) m_L1D->get_sub_stats(css);
}
void ldst_unit::get_L1C_sub_stats(struct cache_sub_stats &css) const {
  if (m_L1C) m_L1C->get_sub_stats(css);
}
void ldst_unit::get_L1T_sub_stats(struct cache_sub_stats &css) const {
  if (m_L1T) m_L1T->get_sub_stats(css);
}

// Add this function to unset depbar
void shader_core_ctx::unset_depbar(const warp_inst_t &inst) {
  shd_warp_t *warp = m_warp[inst.warp_id()];
  unsigned int end_group =
      warp->m_depbar_start_id == 0
          ? warp->m_ldgdepbar_buf_base_id + warp->m_ldgdepbar_buf.size()
          : (warp->m_depbar_start_id - warp->m_depbar_group + 1);

  if (inst.m_is_ldgsts) {
    for (size_t i = 0; i < warp->m_ldgdepbar_buf.size(); i++) {
      for (size_t j = 0; j < warp->m_ldgdepbar_buf[i].size(); j++) {
        if (warp->m_ldgdepbar_buf[i][j].pc == inst.pc &&
            warp->m_ldgdepbar_buf[i][j].get_addr(0) == inst.get_addr(0)) {
          warp->m_ldgdepbar_buf[i][j].pc = (address_type)-1;
        }
      }
    }

    if (warp->m_waiting_ldgsts) {
      update_ldgdepbar_wait(warp, end_group);
    }
  }
}

void shader_core_ctx::warp_inst_complete(const warp_inst_t &inst) {
#if 0
      printf("[warp_inst_complete] uid=%u core=%u warp=%u pc=%#x @ time=%llu \n",
             inst.get_uid(), m_sid, inst.warp_id(), inst.pc,  m_gpu->gpu_tot_sim_cycle +  m_gpu->gpu_sim_cycle);
#endif
  issue_trace_log(this, static_cast<unsigned>(-1), inst.warp_id(),
                  m_warp[inst.warp_id()]->get_dynamic_warp_id(), &inst,
                  "COMPLETE", "-");
  const uint64_t complete_cycle =
      m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle;
  if (inst.active_count() && inst.tcgen05_info.pipeline_tmem_transfer)
    m_tcgen05.complete_warp_mem_op(inst.get_uid(), complete_cycle);
  if (inst.is_wgmma_warpgroup()) {
    for (unsigned i = 0; i < inst.wgmma_warpgroup_size(); ++i)
      m_warp[inst.wgmma_warpgroup_warp_id(i)]
          ->instruction_dependency_complete(inst, complete_cycle);
  } else {
    m_warp[inst.warp_id()]->instruction_dependency_complete(inst,
                                                            complete_cycle);
  }
  if (inst.op_pipe == SP__OP)
    m_stats->m_num_sp_committed[m_sid]++;
  else if (inst.op_pipe == SFU__OP)
    m_stats->m_num_sfu_committed[m_sid]++;
  else if (inst.op_pipe == MEM__OP)
    m_stats->m_num_mem_committed[m_sid]++;

  if (m_config->gpgpu_clock_gated_lanes == false)
    m_stats->m_num_sim_insn[m_sid] += m_config->warp_size;
  else
    m_stats->m_num_sim_insn[m_sid] += inst.active_count();

  m_stats->m_num_sim_winsn[m_sid]++;
#ifdef FLASH_GPGPU_SIM_OMP
  __atomic_fetch_add(&m_gpu->gpu_sim_insn, inst.active_count(),
                     __ATOMIC_RELAXED);
#else
  m_gpu->gpu_sim_insn += inst.active_count();
#endif
  inst.completed(m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle);
}

void shader_core_ctx::warp_inst_operands_read(const warp_inst_t &inst) {
  issue_trace_log(this, static_cast<unsigned>(-1), inst.warp_id(),
                  m_warp[inst.warp_id()]->get_dynamic_warp_id(), &inst,
                  "OPERANDS_READ", "-");
  m_warp[inst.warp_id()]->instruction_dependency_operands_read(
      inst, m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle,
      (inst.is_mio_client() &&
       m_config->gpgpu_mio_read_barrier_latency != 0) ||
          (inst.op == TENSOR_MEMORY_ACCELERATOR_OP &&
           m_config->gpgpu_tma_read_barrier_latency != 0));
}

void shader_core_ctx::complete_inst_without_writeback(warp_inst_t *inst) {
  unsigned warp_id = inst->warp_id();
  if (inst->is_wgmma_warpgroup()) {
    for (unsigned i = 0; i < inst->wgmma_warpgroup_size(); ++i) {
      unsigned participant_warp_id = inst->wgmma_warpgroup_warp_id(i);
      m_scoreboard->releaseRegistersForWarp(inst, participant_warp_id);
      m_warp[participant_warp_id]->dec_inst_in_pipeline();
    }
  } else {
    m_scoreboard->releaseRegisters(inst);
    m_warp[warp_id]->dec_inst_in_pipeline();
  }
  warp_inst_complete(*inst);
  m_gpu->gpu_sim_insn_last_update_sid = m_sid;
  m_gpu->gpu_sim_insn_last_update = m_gpu->gpu_sim_cycle;
  m_last_inst_gpu_sim_cycle = m_gpu->gpu_sim_cycle;
  m_last_inst_gpu_tot_sim_cycle = m_gpu->gpu_tot_sim_cycle;
  inst->clear();
}

void shader_core_ctx::writeback() {
  unsigned max_committed_thread_instructions =
      m_config->warp_size *
      (m_config->pipe_widths[EX_WB]);  // from the functional units
  m_stats->m_pipeline_duty_cycle[m_sid] =
      ((float)(m_stats->m_num_sim_insn[m_sid] -
               m_stats->m_last_num_sim_insn[m_sid])) /
      max_committed_thread_instructions;

  m_stats->m_last_num_sim_insn[m_sid] = m_stats->m_num_sim_insn[m_sid];
  m_stats->m_last_num_sim_winsn[m_sid] = m_stats->m_num_sim_winsn[m_sid];

  const auto writeback_allowed = [this](const warp_inst_t &inst) {
    if (!m_config->gpgpu_native_fixed_latency_rf)
      return true;
    const unsigned scheduler_id = inst.get_schd_id();
    assert(scheduler_id < m_native_register_files.size());
    const flash_gpgpu_sim::native_register_file_timing &register_file =
        m_native_register_files[scheduler_id];
    if (uses_native_fixed_latency_result_queue(inst) &&
        !register_file.can_pop_result())
      return false;
    return !uses_native_register_writeback(inst) ||
           register_file.can_write_result(native_register_destinations(inst));
  };
  warp_inst_t **preg = m_pipeline_reg[EX_WB].get_ready_if(writeback_allowed);
  warp_inst_t *pipe_reg = (preg == NULL) ? NULL : *preg;
  while (preg and !pipe_reg->empty()) {
    /*
     * Right now, the writeback stage drains all waiting instructions
     * assuming there are enough ports in the register file or the
     * conflicts are resolved at issue.
     */
    /*
     * The operand collector writeback can generally generate a stall
     * However, here, the pipelines should be un-stallable. This is
     * guaranteed because this is the first time the writeback function
     * is called after the operand collector's step function, which
     * resets the allocations. There is one case which could result in
     * the writeback function returning false (stall), which is when
     * an instruction tries to modify two registers (GPR and predicate)
     * To handle this case, we ignore the return value (thus allowing
     * no stalling).
     */

    m_operand_collector.writeback(*pipe_reg);
    native_register_file_retire(*pipe_reg);
    unsigned warp_id = pipe_reg->warp_id();
    if (pipe_reg->is_wgmma_warpgroup()) {
      for (unsigned i = 0; i < pipe_reg->wgmma_warpgroup_size(); ++i) {
        unsigned participant_warp_id = pipe_reg->wgmma_warpgroup_warp_id(i);
        m_scoreboard->releaseRegistersForWarp(pipe_reg, participant_warp_id);
        m_warp[participant_warp_id]->dec_inst_in_pipeline();
      }
    } else {
      m_scoreboard->releaseRegisters(pipe_reg);
      m_warp[warp_id]->dec_inst_in_pipeline();
    }
    warp_inst_complete(*pipe_reg);
    m_gpu->gpu_sim_insn_last_update_sid = m_sid;
    m_gpu->gpu_sim_insn_last_update = m_gpu->gpu_sim_cycle;
    m_last_inst_gpu_sim_cycle = m_gpu->gpu_sim_cycle;
    m_last_inst_gpu_tot_sim_cycle = m_gpu->gpu_tot_sim_cycle;
    pipe_reg->clear();
    preg = m_pipeline_reg[EX_WB].get_ready_if(writeback_allowed);
    pipe_reg = (preg == NULL) ? NULL : *preg;
  }
  if (m_config->gpgpu_native_fixed_latency_rf &&
      m_pipeline_reg[EX_WB].has_ready())
    ++m_stats->native_rf_result_writeback_stall_cycles;
  if (m_config->gpgpu_native_fixed_latency_rf &&
      m_pipeline_reg[EX_WB].get_ready_if([this](const warp_inst_t &inst) {
        if (!uses_native_register_writeback(inst))
          return false;
        const unsigned scheduler_id = inst.get_schd_id();
        assert(scheduler_id < m_native_register_files.size());
        return !m_native_register_files[scheduler_id].can_write_result(
            native_register_destinations(inst));
      }) != NULL)
    ++m_stats->native_rf_writeback_bank_stall_cycles;
}

bool ldst_unit::shared_cycle(warp_inst_t &inst, mem_stage_stall_type &rc_fail,
                             mem_stage_access_type &fail_type) {
  const unsigned long long cycle = m_core->get_gpu()->gpu_sim_cycle +
                                   m_core->get_gpu()->gpu_tot_sim_cycle;
  if (!inst.empty() && inst.is_async_proxy_fence() &&
      !m_core->async_proxy_fence_ready(inst.warp_id(), cycle)) {
    fail_type = S_MEM;
    rc_fail = DATA_PORT_STALL;
    return false;
  }

  if (inst.space.get_type() != shared_space) return true;

  if (inst.active_count() == 0) return true;

  if (inst.has_dispatch_delay()) {
    m_stats->gpgpu_n_shmem_bank_access[m_sid]++;
  }

  const bool tc_ports =
      ((m_core->get_config()->gpgpu_tcgen05_shared_operand_model && inst.is_load()) ||
       (m_core->get_config()->gpgpu_shared_region_write_model &&
        (inst.is_load() || inst.is_store()))) &&
      !inst.isatomic() && !inst.is_dsm_remote();
  bool stall = tc_ports ? false : inst.dispatch_delay();
  if (!stall && !inst.empty() && inst.is_dsm_remote() &&
      m_core->get_config()->gpgpu_dsm_enable && m_core->get_cluster() &&
      m_core->get_cluster()->dsm_warp_busy(m_core->get_sid(), inst.warp_id()))
    stall = true;
  if (!stall && !inst.empty() && !inst.is_dsm_remote()) {
    unsigned bytes =
        inst.active_count() * (inst.data_size ? inst.data_size : 4u);
    if (!bytes) bytes = 4;
    if (tc_ports) {
      if (!m_shared_region_demand_valid) {
        m_shared_region_demand = inst.shared_region_bytes(128 * 1024);
        m_shared_region_demand_valid = true;
      }
      const auto &regions = m_shared_region_demand;
      unsigned granted = 0;
      for (unsigned half = 0; half < 2; ++half) {
        const unsigned need = regions[half] - inst.m_smem_region_got[half];
        const unsigned part = inst.is_store()
            ? m_core->consume_region_shared_write(half, need)
            : m_core->consume_tc_shared_read(half, need);
        inst.m_smem_region_got[half] += part;
        granted += part;
        if (inst.m_smem_region_got[half] < regions[half]) stall = true;
      }
      // Bank/data dispatch and byte supply describe the same transfer.
      // Do not charge wide LDS/STS wavefronts a second time after dispatch.
      // A fully denied transfer cannot advance a data-service cycle.
      if (granted || !stall) {
        const bool dispatch_pending = inst.dispatch_delay();
        stall = stall || dispatch_pending;
      }
    } else {
      auto &svc = m_core->smem_service();
      if (!inst.m_smem_exposed) {
        svc.expose(shared_memory_service_t::LSU, bytes);
        inst.m_smem_exposed = true;
        stall = true;
      } else {
        unsigned need = bytes - inst.m_smem_got;
        inst.m_smem_got += svc.take(shared_memory_service_t::LSU, need);
        if (inst.m_smem_got < bytes) {
          svc.expose(shared_memory_service_t::LSU, bytes - inst.m_smem_got);
          stall = true;
        }
      }
    }
  }
  if (stall) {
    fail_type = S_MEM;
    if (inst.shared_dispatch_delay_is_bank_conflict()) {
      rc_fail = BK_CONF;
      m_stats->gpgpu_n_shmem_bkconflict++;
    } else {
      rc_fail = DATA_PORT_STALL;
    }
  } else
    rc_fail = NO_RC_FAIL;
  return !stall;
}

mem_stage_stall_type ldst_unit::process_cache_access(
    cache_t *cache, new_addr_type address, warp_inst_t &inst,
    std::list<cache_event> &events, mem_fetch *mf,
    enum cache_request_status status) {
  mem_stage_stall_type result = NO_RC_FAIL;
  bool write_sent = was_write_sent(events);
  bool read_sent = was_read_sent(events);
  if (write_sent) {
    unsigned inc_ack = (m_config->m_L1D_config.get_mshr_type() == SECTOR_ASSOC)
                           ? (mf->get_data_size() / SECTOR_SIZE)
                           : 1;

    for (unsigned i = 0; i < inc_ack; ++i)
      m_core->inc_store_req(inst.warp_id());
  }
  if (status == HIT) {
    assert(!read_sent);
    inst.accessq_pop_back();
    if (inst.is_load()) {
      for (unsigned r = 0; r < MAX_OUTPUT_VALUES; r++)
        if (inst.out[r] > 0) m_pending_writes[inst.warp_id()][inst.out[r]]--;

      if (uses_cached_load_completion(inst) &&
          m_cached_load_responses.retire(inst.get_uid()))
        m_core->warp_inst_complete(inst);

      // release LDGSTS
      if (inst.m_is_ldgsts) {
        if (dec_pending_ldgsts(inst) == 0) {
          m_core->unset_depbar(inst);
        }
      }
    }
    if (!write_sent) delete mf;
  } else if (status == RESERVATION_FAIL) {
    result = BK_CONF;
    assert(!read_sent);
    assert(!write_sent);
    delete mf;
  } else {
    assert(status == MISS || status == HIT_RESERVED);
    inst.accessq_pop_back();
  }
  if (!inst.accessq_empty() && result == NO_RC_FAIL) result = COAL_STALL;
  return result;
}

unsigned ldst_unit::dec_pending_ldgsts(const warp_inst_t &inst) {
  auto warp_it = m_pending_ldgsts.find(inst.warp_id());
  assert(warp_it != m_pending_ldgsts.end());
  auto pc_it = warp_it->second.find(inst.pc);
  assert(pc_it != warp_it->second.end());
  auto addr_it = pc_it->second.find(inst.get_addr(0));
  assert(addr_it != pc_it->second.end());
  assert(addr_it->second > 0);

  unsigned remaining = --addr_it->second;
  if (remaining == 0) {
    pc_it->second.erase(addr_it);
    if (pc_it->second.empty()) {
      warp_it->second.erase(pc_it);
      if (warp_it->second.empty()) {
        m_pending_ldgsts.erase(warp_it);
      }
    }
  }
  return remaining;
}

unsigned ldst_unit::pending_ldgsts_count(const warp_inst_t &inst) const {
  auto warp_it = m_pending_ldgsts.find(inst.warp_id());
  if (warp_it == m_pending_ldgsts.end()) return 0;
  auto pc_it = warp_it->second.find(inst.pc);
  if (pc_it == warp_it->second.end()) return 0;
  auto addr_it = pc_it->second.find(inst.get_addr(0));
  if (addr_it == pc_it->second.end()) return 0;
  return addr_it->second;
}

mem_stage_stall_type ldst_unit::process_memory_access_queue(cache_t *cache,
                                                            warp_inst_t &inst) {
  mem_stage_stall_type result = NO_RC_FAIL;
  if (inst.accessq_empty()) return result;

  if (!cache->data_port_free()) return DATA_PORT_STALL;
  mem_fetch *mf = m_mf_allocator->alloc(
      inst, inst.accessq_back(),
      m_core->get_gpu()->gpu_sim_cycle + m_core->get_gpu()->gpu_tot_sim_cycle);
  std::list<cache_event> events;
  enum cache_request_status status = cache->access(
      mf->get_addr(), mf,
      m_core->get_gpu()->gpu_sim_cycle + m_core->get_gpu()->gpu_tot_sim_cycle,
      events);
  return process_cache_access(cache, mf->get_addr(), inst, events, mf, status);
}

mem_stage_stall_type ldst_unit::process_memory_access_queue_l1cache(
    l1_cache *cache, warp_inst_t &inst) {
  mem_stage_stall_type result = NO_RC_FAIL;
  if (inst.accessq_empty()) return result;

  if (m_config->m_L1D_config.l1_latency > 0) {
    for (unsigned int j = 0; j < m_config->m_L1D_config.l1_banks;
         j++) {  // We can handle at max l1_banks reqs per cycle

      if (inst.accessq_empty()) return result;

      mem_fetch *mf =
          m_mf_allocator->alloc(inst, inst.accessq_back(),
                                m_core->get_gpu()->gpu_sim_cycle +
                                    m_core->get_gpu()->gpu_tot_sim_cycle);
      unsigned bank_id = m_config->m_L1D_config.set_bank(mf->get_addr());
      assert(bank_id < m_config->m_L1D_config.l1_banks);

      if ((l1_latency_queue[bank_id][m_config->m_L1D_config.l1_latency - 1]) ==
          NULL) {
        l1_latency_queue[bank_id][m_config->m_L1D_config.l1_latency - 1] = mf;

        if (mf->get_inst().is_store()) {
          unsigned inc_ack =
              (m_config->m_L1D_config.get_mshr_type() == SECTOR_ASSOC)
                  ? (mf->get_data_size() / SECTOR_SIZE)
                  : 1;

          for (unsigned i = 0; i < inc_ack; ++i)
            m_core->inc_store_req(inst.warp_id());
        }

        inst.accessq_pop_back();
      } else {
        result = BK_CONF;
        m_stats->gpgpu_n_l1cache_bkconflict++;
        delete mf;
        break;  // do not try again, just break from the loop and try the next
                // cycle
      }
    }
    if (!inst.accessq_empty() && result != BK_CONF) result = COAL_STALL;

    return result;
  } else {
    mem_fetch *mf =
        m_mf_allocator->alloc(inst, inst.accessq_back(),
                              m_core->get_gpu()->gpu_sim_cycle +
                                  m_core->get_gpu()->gpu_tot_sim_cycle);
    std::list<cache_event> events;
    enum cache_request_status status = cache->access(
        mf->get_addr(), mf,
        m_core->get_gpu()->gpu_sim_cycle + m_core->get_gpu()->gpu_tot_sim_cycle,
        events);
    return process_cache_access(cache, mf->get_addr(), inst, events, mf,
                                status);
  }
}

void ldst_unit::L1_latency_queue_cycle() {
  for (unsigned int j = 0; j < m_config->m_L1D_config.l1_banks; j++) {
    if ((l1_latency_queue[j][0]) != NULL) {
      mem_fetch *mf_next = l1_latency_queue[j][0];
      std::list<cache_event> events;
      enum cache_request_status status =
          m_L1D->access(mf_next->get_addr(), mf_next,
                        m_core->get_gpu()->gpu_sim_cycle +
                            m_core->get_gpu()->gpu_tot_sim_cycle,
                        events);

      bool write_sent = was_write_sent(events);
      bool read_sent = was_read_sent(events);

      if (status == HIT) {
        assert(!read_sent);
        l1_latency_queue[j][0] = NULL;
        if (mf_next->get_inst().is_load()) {
          for (unsigned r = 0; r < MAX_OUTPUT_VALUES; r++)
            if (mf_next->get_inst().out[r] > 0) {
              assert(m_pending_writes[mf_next->get_inst().warp_id()]
                                     [mf_next->get_inst().out[r]] > 0);
              unsigned still_pending =
                  --m_pending_writes[mf_next->get_inst().warp_id()]
                                    [mf_next->get_inst().out[r]];
              if (!still_pending) {
                m_pending_writes[mf_next->get_inst().warp_id()].erase(
                    mf_next->get_inst().out[r]);
                m_scoreboard->releaseRegister(mf_next->get_inst().warp_id(),
                                              mf_next->get_inst().out[r]);
                if (!uses_cached_load_completion(mf_next->get_inst()))
                  m_core->warp_inst_complete(mf_next->get_inst());
              }
            }

          if (uses_cached_load_completion(mf_next->get_inst()) &&
              m_cached_load_responses.retire(mf_next->get_inst().get_uid()))
            m_core->warp_inst_complete(mf_next->get_inst());

          // release LDGSTS
          if (mf_next->get_inst().m_is_ldgsts) {
            if (dec_pending_ldgsts(mf_next->get_inst()) == 0) {
              m_core->unset_depbar(mf_next->get_inst());
            }
          }
        }

        // For write hit in WB policy
        if (mf_next->get_inst().is_store() && !write_sent) {
          unsigned dec_ack =
              (m_config->m_L1D_config.get_mshr_type() == SECTOR_ASSOC)
                  ? (mf_next->get_data_size() / SECTOR_SIZE)
                  : 1;

          mf_next->set_reply();

          for (unsigned i = 0; i < dec_ack; ++i) m_core->store_ack(mf_next);
        }

        if (!write_sent) delete mf_next;

      } else if (status == RESERVATION_FAIL) {
        assert(!read_sent);
        assert(!write_sent);
      } else {
        assert(status == MISS || status == HIT_RESERVED);
        l1_latency_queue[j][0] = NULL;
        if (m_config->m_L1D_config.get_write_policy() != WRITE_THROUGH &&
            mf_next->get_inst().is_store() &&
            (m_config->m_L1D_config.get_write_allocate_policy() ==
                 FETCH_ON_WRITE ||
             m_config->m_L1D_config.get_write_allocate_policy() ==
                 LAZY_FETCH_ON_READ) &&
            !was_writeallocate_sent(events)) {
          unsigned dec_ack =
              (m_config->m_L1D_config.get_mshr_type() == SECTOR_ASSOC)
                  ? (mf_next->get_data_size() / SECTOR_SIZE)
                  : 1;
          mf_next->set_reply();
          for (unsigned i = 0; i < dec_ack; ++i) m_core->store_ack(mf_next);
          if (!write_sent && !read_sent) delete mf_next;
        }
      }
    }

    for (unsigned stage = 0; stage < m_config->m_L1D_config.l1_latency - 1;
         ++stage)
      if (l1_latency_queue[j][stage] == NULL) {
        l1_latency_queue[j][stage] = l1_latency_queue[j][stage + 1];
        l1_latency_queue[j][stage + 1] = NULL;
      }
  }
}

bool ldst_unit::constant_cycle(warp_inst_t &inst, mem_stage_stall_type &rc_fail,
                               mem_stage_access_type &fail_type) {
  if (inst.empty() || ((inst.space.get_type() != const_space) &&
                       (inst.space.get_type() != param_space_kernel)))
    return true;
  if (inst.active_count() == 0) return true;

  mem_stage_stall_type fail;
  if (m_config->perfect_inst_const_cache) {
    fail = NO_RC_FAIL;
    unsigned access_count = inst.accessq_count();
    while (inst.accessq_count() > 0) inst.accessq_pop_back();
    if (inst.is_load()) {
      for (unsigned r = 0; r < MAX_OUTPUT_VALUES; r++)
        if (inst.out[r] > 0)
          m_pending_writes[inst.warp_id()][inst.out[r]] -= access_count;
    }
  } else {
    fail = process_memory_access_queue(m_L1C, inst);
  }

  if (fail != NO_RC_FAIL) {
    rc_fail = fail;  // keep other fails if this didn't fail.
    fail_type = C_MEM;
    if (rc_fail == BK_CONF or rc_fail == COAL_STALL) {
      m_stats->gpgpu_n_cmem_portconflict++;  // coal stalls aren't really a bank
                                             // conflict, but this maintains
                                             // previous behavior.
    }
  }
  return inst.accessq_empty();  // done if empty.
}

bool ldst_unit::texture_cycle(warp_inst_t &inst, mem_stage_stall_type &rc_fail,
                              mem_stage_access_type &fail_type) {
  if (inst.empty() || inst.space.get_type() != tex_space) return true;
  if (inst.active_count() == 0) return true;
  mem_stage_stall_type fail = process_memory_access_queue(m_L1T, inst);
  if (fail != NO_RC_FAIL) {
    rc_fail = fail;  // keep other fails if this didn't fail.
    fail_type = T_MEM;
  }
  return inst.accessq_empty();  // done if empty.
}

bool ldst_unit::memory_cycle(warp_inst_t &inst,
                             mem_stage_stall_type &stall_reason,
                             mem_stage_access_type &access_type) {
  if (inst.empty() || ((inst.space.get_type() != global_space) &&
                       (inst.space.get_type() != local_space) &&
                       (inst.space.get_type() != param_space_local)))
    return true;
  if (inst.active_count() == 0) return true;
  if (inst.accessq_empty()) return true;

  mem_stage_stall_type stall_cond = NO_RC_FAIL;

  bool bypassL1D = false;
  if (CACHE_GLOBAL == inst.cache_op || (m_L1D == NULL)) {
    bypassL1D = true;
  } else if (inst.space.is_global()) {  // global memory access
    // skip L1 cache if the option is enabled
    if (m_core->get_config()->gmem_skip_L1D && (CACHE_L1 != inst.cache_op))
      bypassL1D = true;
  }
  if (bypassL1D) {
    // Only LD/ST requests which already bypass L1D are widened here. The
    // shared/constant/texture/L1D/response/writeback paths retain their legacy
    // cadence.
    const unsigned request_width = m_config->gpgpu_ldst_request_width;

    auto downstream_full = [&]() {
      const mem_access_t &access = inst.accessq_back();
      if (request_width > 1) {
        // SM100's coalesce_arch=100 creates one 32-byte sector child per
        // accessq entry. Refuse ambiguous widening if another architecture
        // produces a larger coalesced entry.
        assert(access.get_size() == SECTOR_SIZE);
      }
      const unsigned control_size =
          inst.is_store() ? WRITE_PACKET_SIZE : READ_PACKET_SIZE;
      const unsigned size = access.get_size() + control_size;
      if (m_memory_config->SST_mode) {
        return static_cast<sst_memory_interface *>(m_icnt)->full(
            size, inst.is_store() || inst.isatomic(), access.get_type());
      }
      return m_icnt->full(size, inst.is_store() || inst.isatomic());
    };

    auto inject_one = [&]() -> unsigned {
      const mem_access_t &access = inst.accessq_back();
      const unsigned data_sectors =
          memory_transport_data_sectors(READ_REQUEST, access.get_size());
      if (m_config->gpgpu_ldst_response_sectors_per_cycle != 0 &&
          inst.is_load() &&
          !m_global_response_retirement.has_pending_responses(
              inst.get_uid())) {
        // This is the first successfully injected request for an uncached
        // dynamic load.  All remaining accesses bypass L1D and therefore
        // return through the explicit-width ordinary-response retirement
        // path.
        m_global_response_retirement.expect_responses(
            inst.get_uid(), inst.accessq_count(), inst);
      }
      mem_fetch *mf =
          m_mf_allocator->alloc(inst, access,
                                m_core->get_gpu()->gpu_sim_cycle +
                                m_core->get_gpu()->gpu_tot_sim_cycle);
      m_icnt->push(mf);
      inst.accessq_pop_back();
      if (inst.is_load()) {
        for (unsigned r = 0; r < MAX_OUTPUT_VALUES; r++)
          if (inst.out[r] > 0)
            assert(m_pending_writes[inst.warp_id()][inst.out[r]] > 0);
      } else if (inst.is_store())
        m_core->inc_store_req(inst.warp_id());

      return data_sectors;
    };

    if (request_width == 0) {
      // Preserve the original one-head action per ldst_unit::cycle() call.
      // If an existing configuration repeats the complete LD/ST cycle through
      // mem_unit_ports, every repeated call retains that same legacy action.
      if (downstream_full()) {
        stall_cond = ICNT_RC_FAIL;
        m_ldst_legacy_request_downstream_full = true;
      } else {
        const unsigned sectors = inject_one();
        m_ldst_request_stats.record_accept(sectors);
        m_ldst_legacy_request_service_slots +=
            memory_transport_service_slots(sectors);
      }
    } else {
      if (!m_ldst_request_budget_active) {
        m_ldst_request_budget.begin_tick(request_width);
        m_ldst_request_budget_active = true;
      }
      const ldst_request_issue_result issue_result =
          memory_transport_issue_ldst_sector_children(
              &m_ldst_request_budget, &m_ldst_request_stats,
              [&]() { return inst.accessq_count(); }, downstream_full,
              inject_one);
      if (issue_result.reason == LDST_REQUEST_DOWNSTREAM_FULL) {
        stall_cond = ICNT_RC_FAIL;
      } else if (issue_result.reason == LDST_REQUEST_WIDTH_LIMITED) {
        stall_cond = COAL_STALL;
      }
    }
  } else {
    assert(CACHE_UNDEFINED != inst.cache_op);
    stall_cond = process_memory_access_queue_l1cache(m_L1D, inst);
  }
  if (!inst.accessq_empty() && stall_cond == NO_RC_FAIL)
    stall_cond = COAL_STALL;
  if (stall_cond != NO_RC_FAIL) {
    stall_reason = stall_cond;
    bool iswrite = inst.is_store();
    if (inst.space.is_local())
      access_type = (iswrite) ? L_MEM_ST : L_MEM_LD;
    else
      access_type = (iswrite) ? G_MEM_ST : G_MEM_LD;
  }
  return inst.accessq_empty();
}

bool ldst_unit::response_buffer_full() const {
  return m_response_fifo.size() >= m_config->ldst_unit_response_queue_size;
}

void ldst_unit::fill(mem_fetch *mf) {
  mf->set_status(
      IN_SHADER_LDST_RESPONSE_FIFO,
      m_core->get_gpu()->gpu_sim_cycle + m_core->get_gpu()->gpu_tot_sim_cycle);
  m_response_fifo.push_back(mf);
}

void ldst_unit::flush() {
  // Flush L1D cache
  m_L1D->flush();
}

void ldst_unit::invalidate() {
  // Flush L1D cache
  m_L1D->invalidate();
}

simd_function_unit::simd_function_unit(const shader_core_config *config) {
  m_config = config;
  m_dispatch_reg = new warp_inst_t(config);
}

void simd_function_unit::issue(register_set &source_reg) {
  bool partition_issue =
      m_config->sub_core_model && this->is_issue_partitioned();
  source_reg.move_out_to(partition_issue, this->get_issue_reg_id(),
                         m_dispatch_reg);
  occupied.set(m_dispatch_reg->latency);
}

sfu::sfu(register_set *result_port, const shader_core_config *config,
         shader_core_ctx *core, unsigned issue_reg_id)
    : pipelined_simd_unit(result_port, config, config->max_sfu_latency, core,
                          issue_reg_id) {
  m_name = "SFU";
}

tensor_core::tensor_core(register_set *result_port,
                         const shader_core_config *config,
                         shader_core_ctx *core, unsigned issue_reg_id)
    : pipelined_simd_unit(result_port, config, config->max_tensor_core_latency,
                          core, issue_reg_id) {
  m_name = "TENSOR_CORE";
}

bool tensor_core::issue_queue_enabled_for(const warp_inst_t &inst) const {
  if (m_config->gpgpu_tensor_core_issue_queue_depth == 0) return false;
  if (inst.op != TENSOR_CORE_OP || inst.tcgen05_info.pipeline_tmem_transfer)
    return false;

  // The queue idealizes classic warp-level MMA. WGMMA has separate warpgroup
  // ordering and completion machinery, so leave it on the existing path.
  return !inst.get_wgmma_static_info().is_warpgroup_instruction();
}

bool tensor_core::can_issue(const warp_inst_t &inst) const {
  if (inst.op != TENSOR_CORE_OP) return false;
  if (issue_queue_enabled_for(inst)) {
    return m_issue_queue.size() <
           m_config->gpgpu_tensor_core_issue_queue_depth;
  }
  return pipelined_simd_unit::can_issue(inst);
}

bool tensor_core::stallable() const {
  return m_config->gpgpu_tensor_core_skip_writeback;
}

void tensor_core::cycle() {
  if (!m_pipeline_reg[0]->empty()) {
    if (m_config->gpgpu_tensor_core_skip_writeback &&
        m_pipeline_reg[0]->op == TENSOR_CORE_OP) {
      m_core->complete_inst_without_writeback(m_pipeline_reg[0]);
      assert(active_insts_in_pipeline > 0);
      active_insts_in_pipeline--;
    } else if (!m_result_port->has_free()) {
      occupied >>= 1;
      return;
    } else {
      m_result_port->move_in(m_pipeline_reg[0]);
      assert(active_insts_in_pipeline > 0);
      active_insts_in_pipeline--;
    }
  }
  if (active_insts_in_pipeline) {
    for (unsigned stage = 0; (stage + 1) < m_pipeline_depth; stage++)
      move_warp(m_pipeline_reg[stage], m_pipeline_reg[stage + 1]);
  }
  if (!m_dispatch_reg->empty()) {
    if (!m_dispatch_reg->dispatch_delay()) {
      int start_stage =
          m_dispatch_reg->latency - m_dispatch_reg->initiation_interval;
      if (m_pipeline_reg[start_stage]->empty()) {
        move_warp(m_pipeline_reg[start_stage], m_dispatch_reg);
        active_insts_in_pipeline++;
      }
    }
  }
  occupied >>= 1;

  if (m_config->gpgpu_tensor_core_issue_queue_depth == 0) return;
  if (!m_dispatch_reg->empty() || m_issue_queue.empty()) return;

  const warp_inst_t &next_inst = m_issue_queue.front();
  if (occupied.test(next_inst.latency)) return;

  *m_dispatch_reg = next_inst;
  m_issue_queue.pop_front();
  occupied.set(m_dispatch_reg->latency);
}

unsigned tensor_core::get_issue_reg_id() {
  unsigned units_per_subpartition =
      m_config->gpgpu_tensor_core_units_per_sub_partition;
  if (m_config->sub_core_model && units_per_subpartition > 1) {
    assert(m_config->gpgpu_num_sched_per_core > 0);
    assert(m_config->gpgpu_num_tensor_core_units ==
           m_config->gpgpu_num_sched_per_core * units_per_subpartition);
    return m_issue_reg_id / units_per_subpartition;
  }
  return m_issue_reg_id;
}

tma_fu::tma_fu(register_set *result_port, const shader_core_config *config,
               shader_core_ctx *core, unsigned issue_reg_id)
    : pipelined_simd_unit(result_port, config, config->max_tma_latency, core,
                          issue_reg_id) {
  m_name = "TMA";
}

cp_async_fu::cp_async_fu(register_set *result_port,
                         const shader_core_config *config,
                         shader_core_ctx *core, unsigned issue_reg_id)
    : pipelined_simd_unit(result_port, config, config->max_cp_async_latency,
                          core, issue_reg_id) {
  m_name = "CP_ASYNC";
}

bool cp_async_fu::is_issue_partitioned() {
  return m_config->sub_core_model &&
         m_config->gpgpu_num_cp_async_units >=
             m_config->gpgpu_num_sched_per_core;
}

tensormap_fu::tensormap_fu(register_set *result_port,
                           const shader_core_config *config,
                           shader_core_ctx *core, unsigned issue_reg_id)
    : pipelined_simd_unit(result_port, config,
                          config->max_tensormap_latency, core, issue_reg_id) {
  m_name = "TENSOR_MAP";
}

void sfu::issue(register_set &source_reg) {
  warp_inst_t **ready_reg =
      source_reg.get_ready(m_config->sub_core_model, m_issue_reg_id);

  issue_trace_log(m_core, (*ready_reg)->get_schd_id(),
                  (*ready_reg)->warp_id(), (*ready_reg)->dynamic_warp_id(),
                  *ready_reg, "FU_ISSUE", "SFU");
  m_core->mio_queue_begin_service(
      **ready_reg,
      m_core->get_gpu()->gpu_tot_sim_cycle + m_core->get_gpu()->gpu_sim_cycle);

  (*ready_reg)->op_pipe = SFU__OP;
  m_core->incsfu_stat(m_core->get_config()->warp_size, (*ready_reg)->latency);
  pipelined_simd_unit::issue(source_reg);
}

void tensor_core::issue(register_set &source_reg) {
  bool partition_issue =
      m_config->sub_core_model && this->is_issue_partitioned();
  unsigned issue_reg_id = this->get_issue_reg_id();
  warp_inst_t **ready_reg =
      source_reg.get_ready(partition_issue, issue_reg_id);

  if ((*ready_reg)->tcgen05_info.pipeline_tmem_transfer)
    issue_trace_log(m_core, (*ready_reg)->get_schd_id(),
                    (*ready_reg)->warp_id(), (*ready_reg)->dynamic_warp_id(),
                    *ready_reg, "FU_ISSUE", "TMEM");
  (*ready_reg)->op_pipe = TENSOR_CORE__OP;
  m_core->incsfu_stat(m_core->get_config()->warp_size, (*ready_reg)->latency);
  if (issue_queue_enabled_for(**ready_reg)) {
    assert(m_issue_queue.size() <
           m_config->gpgpu_tensor_core_issue_queue_depth);
    m_core->incexecstat((*ready_reg));
    m_issue_queue.push_back(**ready_reg);
    (*ready_reg)->clear();
    return;
  }
  // WGMMA bypasses the classic-MMA issue queue above. This is actual FU
  // admission to the dispatch register, not the later pipeline start stage.
  if ((*ready_reg)->is_wgmma_warpgroup() &&
      (*ready_reg)->op == TENSOR_CORE_OP) {
    flash_gpgpu_sim::trace_wgmma_lifecycle(
        "FU_ADMIT", (*ready_reg)->get_uid(), m_core->get_sid(),
        m_core->get_gpu()->gpu_sim_cycle + m_core->get_gpu()->gpu_tot_sim_cycle);
  }
  pipelined_simd_unit::issue(source_reg);
}

void tma_fu::issue(register_set &source_reg) {
  warp_inst_t **ready_reg = source_reg.get_ready(false, m_issue_reg_id);
  issue_trace_log(m_core, (*ready_reg)->get_schd_id(),
                  (*ready_reg)->warp_id(), (*ready_reg)->dynamic_warp_id(),
                  *ready_reg, "FU_ISSUE", "TMA");
  m_core->tma_begin_service(
      **ready_reg,
      m_core->get_gpu()->gpu_tot_sim_cycle + m_core->get_gpu()->gpu_sim_cycle);
  pipelined_simd_unit::issue(source_reg);
}

void cp_async_fu::issue(register_set &source_reg) {
  bool partition_issue =
      m_config->sub_core_model && this->is_issue_partitioned();
  warp_inst_t **ready_reg =
      source_reg.get_ready(partition_issue, m_issue_reg_id);
  (*ready_reg)->op_pipe = CP_ASYNC__OP;
  m_core->incmem_stat(m_core->get_config()->warp_size, (*ready_reg)->latency);
  pipelined_simd_unit::issue(source_reg);
}

void tensormap_fu::issue(register_set &source_reg) {
  bool partition_issue =
      m_config->sub_core_model && this->is_issue_partitioned();
  warp_inst_t **ready_reg =
      source_reg.get_ready(partition_issue, m_issue_reg_id);
  (*ready_reg)->op_pipe = TENSOR_MAP__OP;
  m_core->incsp_stat(m_core->get_config()->warp_size, (*ready_reg)->latency);
  pipelined_simd_unit::issue(source_reg);
}

unsigned pipelined_simd_unit::get_active_lanes_in_pipeline() {
  active_mask_t active_lanes;
  active_lanes.reset();
  if (m_core->get_gpu()->get_config().g_power_simulation_enabled) {
    for (unsigned stage = 0; (stage + 1) < m_pipeline_depth; stage++) {
      if (!m_pipeline_reg[stage]->empty())
        active_lanes |= m_pipeline_reg[stage]->get_active_mask();
    }
  }
  return active_lanes.count();
}

void ldst_unit::active_lanes_in_pipeline() {
  unsigned active_count = pipelined_simd_unit::get_active_lanes_in_pipeline();
  assert(active_count <= m_core->get_config()->warp_size);
  m_core->incfumemactivelanes_stat(active_count);
}

void sp_unit::active_lanes_in_pipeline() {
  unsigned active_count = pipelined_simd_unit::get_active_lanes_in_pipeline();
  assert(active_count <= m_core->get_config()->warp_size);
  m_core->incspactivelanes_stat(active_count);
  m_core->incfuactivelanes_stat(active_count);
  m_core->incfumemactivelanes_stat(active_count);
}
void dp_unit::active_lanes_in_pipeline() {
  unsigned active_count = pipelined_simd_unit::get_active_lanes_in_pipeline();
  assert(active_count <= m_core->get_config()->warp_size);
  m_core->incfuactivelanes_stat(active_count);
  m_core->incfumemactivelanes_stat(active_count);
}
void specialized_unit::active_lanes_in_pipeline() {
  unsigned active_count = pipelined_simd_unit::get_active_lanes_in_pipeline();
  assert(active_count <= m_core->get_config()->warp_size);
  m_core->incspactivelanes_stat(active_count);
  m_core->incfuactivelanes_stat(active_count);
  m_core->incfumemactivelanes_stat(active_count);
}

void int_unit::active_lanes_in_pipeline() {
  unsigned active_count = pipelined_simd_unit::get_active_lanes_in_pipeline();
  assert(active_count <= m_core->get_config()->warp_size);
  m_core->incspactivelanes_stat(active_count);
  m_core->incfuactivelanes_stat(active_count);
  m_core->incfumemactivelanes_stat(active_count);
}
void sfu::active_lanes_in_pipeline() {
  unsigned active_count = pipelined_simd_unit::get_active_lanes_in_pipeline();
  assert(active_count <= m_core->get_config()->warp_size);
  m_core->incsfuactivelanes_stat(active_count);
  m_core->incfuactivelanes_stat(active_count);
  m_core->incfumemactivelanes_stat(active_count);
}

void tensor_core::active_lanes_in_pipeline() {
  unsigned active_count = pipelined_simd_unit::get_active_lanes_in_pipeline();
  assert(active_count <= m_core->get_config()->warp_size);
  m_core->incsfuactivelanes_stat(active_count);
  m_core->incfuactivelanes_stat(active_count);
  m_core->incfumemactivelanes_stat(active_count);
}

void tma_fu::active_lanes_in_pipeline() {
  unsigned active_count = pipelined_simd_unit::get_active_lanes_in_pipeline();
  assert(active_count <= m_core->get_config()->warp_size);
}

void cp_async_fu::active_lanes_in_pipeline() {
  unsigned active_count = pipelined_simd_unit::get_active_lanes_in_pipeline();
  assert(active_count <= m_core->get_config()->warp_size);
}

void tensormap_fu::active_lanes_in_pipeline() {
  unsigned active_count = pipelined_simd_unit::get_active_lanes_in_pipeline();
  assert(active_count <= m_core->get_config()->warp_size);
}

sp_unit::sp_unit(register_set *result_port, const shader_core_config *config,
                 shader_core_ctx *core, unsigned issue_reg_id)
    : pipelined_simd_unit(result_port, config, config->max_sp_latency, core,
                          issue_reg_id) {
  m_name = "SP ";
}

specialized_unit::specialized_unit(register_set *result_port,
                                   const shader_core_config *config,
                                   shader_core_ctx *core, int supported_op,
                                   char *unit_name, unsigned latency,
                                   unsigned issue_reg_id)
    : pipelined_simd_unit(result_port, config, latency, core, issue_reg_id) {
  m_name = unit_name;
  m_supported_op = supported_op;
}

dp_unit::dp_unit(register_set *result_port, const shader_core_config *config,
                 shader_core_ctx *core, unsigned issue_reg_id)
    : pipelined_simd_unit(result_port, config, config->max_dp_latency, core,
                          issue_reg_id) {
  m_name = "DP ";
}

int_unit::int_unit(register_set *result_port, const shader_core_config *config,
                   shader_core_ctx *core, unsigned issue_reg_id)
    : pipelined_simd_unit(result_port, config, config->max_int_latency, core,
                          issue_reg_id) {
  m_name = "INT ";
}

void sp_unit ::issue(register_set &source_reg) {
  warp_inst_t **ready_reg =
      source_reg.get_ready(m_config->sub_core_model, m_issue_reg_id);
  (*ready_reg)->op_pipe = SP__OP;
  m_core->incsp_stat(m_core->get_config()->warp_size, (*ready_reg)->latency);
  pipelined_simd_unit::issue(source_reg);
}

void dp_unit ::issue(register_set &source_reg) {
  warp_inst_t **ready_reg =
      source_reg.get_ready(m_config->sub_core_model, m_issue_reg_id);
  (*ready_reg)->op_pipe = DP__OP;
  m_core->incsp_stat(m_core->get_config()->warp_size, (*ready_reg)->latency);
  pipelined_simd_unit::issue(source_reg);
}

void specialized_unit ::issue(register_set &source_reg) {
  warp_inst_t **ready_reg =
      source_reg.get_ready(m_config->sub_core_model, m_issue_reg_id);
  (*ready_reg)->op_pipe = SPECIALIZED__OP;
  m_core->incsp_stat(m_core->get_config()->warp_size, (*ready_reg)->latency);
  pipelined_simd_unit::issue(source_reg);
}

void int_unit ::issue(register_set &source_reg) {
  warp_inst_t **ready_reg =
      source_reg.get_ready(m_config->sub_core_model, m_issue_reg_id);
  (*ready_reg)->op_pipe = INTP__OP;
  m_core->incsp_stat(m_core->get_config()->warp_size, (*ready_reg)->latency);
  pipelined_simd_unit::issue(source_reg);
}

pipelined_simd_unit::pipelined_simd_unit(register_set *result_port,
                                         const shader_core_config *config,
                                         unsigned max_latency,
                                         shader_core_ctx *core,
                                         unsigned issue_reg_id)
    : simd_function_unit(config) {
  m_result_port = result_port;
  m_pipeline_depth = max_latency;
  m_pipeline_reg = new warp_inst_t *[m_pipeline_depth];
  for (unsigned i = 0; i < m_pipeline_depth; i++)
    m_pipeline_reg[i] = new warp_inst_t(config);
  m_core = core;
  m_issue_reg_id = issue_reg_id;
  active_insts_in_pipeline = 0;
}

// Units that forward here wait for the instruction's assigned MIO service
// cycle. ldst_unit overrides can_issue without forwarding: LSU instructions
// still occupy MIO queue entries, but their backend timing comes from the
// shared-memory dispatch model.
bool pipelined_simd_unit::can_issue(const warp_inst_t &inst) const {
  const unsigned long long now =
      m_core->get_gpu()->gpu_tot_sim_cycle +
      m_core->get_gpu()->gpu_sim_cycle;
  return now >= inst.get_mio_service_cycle() &&
         simd_function_unit::can_issue(inst);
}

void pipelined_simd_unit::cycle() {
  if (!m_pipeline_reg[0]->empty()) {
    // Stallable units do not reserve a result bus when they issue.  Their
    // completion can therefore coincide with enough reserved completions to
    // fill EX_WB.  Keep the completed instruction in the final pipeline stage
    // until writeback makes room instead of overflowing the register set.
    if (!m_result_port->has_free()) {
      assert(stallable() &&
             "unstallable execution unit overflowed its result port");
      occupied >>= 1;
      return;
    }
    m_result_port->move_in(m_pipeline_reg[0]);
    assert(active_insts_in_pipeline > 0);
    active_insts_in_pipeline--;
  }
  if (active_insts_in_pipeline) {
    for (unsigned stage = 0; (stage + 1) < m_pipeline_depth; stage++)
      move_warp(m_pipeline_reg[stage], m_pipeline_reg[stage + 1]);
  }
  if (!m_dispatch_reg->empty()) {
    if (!m_dispatch_reg->dispatch_delay()) {
      int start_stage =
          m_dispatch_reg->latency - m_dispatch_reg->initiation_interval;
      if (m_pipeline_reg[start_stage]->empty()) {
        move_warp(m_pipeline_reg[start_stage], m_dispatch_reg);
        active_insts_in_pipeline++;
      }
    }
  }
  occupied >>= 1;
}

void pipelined_simd_unit::issue(register_set &source_reg) {
  bool partition_issue =
      m_config->sub_core_model && this->is_issue_partitioned();
  unsigned issue_reg_id = this->get_issue_reg_id();
  warp_inst_t **ready_reg =
      source_reg.get_ready(partition_issue, issue_reg_id);
  m_core->begin_alu_scoreboard_forwarding(**ready_reg);
  m_core->incexecstat((*ready_reg));
  simd_function_unit::issue(source_reg);
}



void ldst_unit::init(mem_fetch_interface *icnt,
                     shader_core_mem_fetch_allocator *mf_allocator,
                     shader_core_ctx *core, opndcoll_rfu_t *operand_collector,
                     Scoreboard *scoreboard, const shader_core_config *config,
                     const memory_config *mem_config, shader_core_stats *stats,
                     unsigned sid, unsigned tpc) {
  m_memory_config = mem_config;
  m_icnt = icnt;
  m_mf_allocator = mf_allocator;
  m_core = core;
  m_operand_collector = operand_collector;
  m_scoreboard = scoreboard;
  m_stats = stats;
  m_sid = sid;
  m_tpc = tpc;
#define STRSIZE 1024
  char L1T_name[STRSIZE];
  char L1C_name[STRSIZE];
  snprintf(L1T_name, STRSIZE, "L1T_%03d", m_sid);
  snprintf(L1C_name, STRSIZE, "L1C_%03d", m_sid);
  m_L1T = new tex_cache(L1T_name, m_config->m_L1T_config, m_sid,
                        get_shader_texture_cache_id(), icnt, IN_L1T_MISS_QUEUE,
                        IN_SHADER_L1T_ROB);
  m_L1C = new read_only_cache(L1C_name, m_config->m_L1C_config, m_sid,
                              get_shader_constant_cache_id(), icnt,
                              IN_L1C_MISS_QUEUE, OTHER_GPU_CACHE, m_gpu);
  m_L1D = NULL;
  m_mem_rc = NO_RC_FAIL;
  m_num_writeback_clients =
      5;  // = shared memory, global/local (uncached), L1D, L1T, L1C
  m_writeback_arb = 0;
  m_next_global = NULL;
  m_next_wb_is_retired_global_response = false;
  m_ldst_request_budget_active = false;
  m_ldst_legacy_request_service_slots = 0;
  m_ldst_legacy_request_downstream_full = false;
  m_ldst_response_budget_active = false;
  m_ldst_legacy_response_service_slots = 0;
  m_ldst_legacy_response_downstream_full = false;
  m_last_inst_gpu_sim_cycle = 0;
  m_last_inst_gpu_tot_sim_cycle = 0;
}

ldst_unit::ldst_unit(mem_fetch_interface *icnt,
                     shader_core_mem_fetch_allocator *mf_allocator,
                     shader_core_ctx *core, opndcoll_rfu_t *operand_collector,
                     Scoreboard *scoreboard, const shader_core_config *config,
                     const memory_config *mem_config, shader_core_stats *stats,
                     unsigned sid, unsigned tpc, gpgpu_sim *gpu)
    : pipelined_simd_unit(NULL, config, config->smem_latency, core, 0),
      m_next_wb(config),
      m_gpu(gpu) {
  assert(config->smem_latency > 1);
  init(icnt, mf_allocator, core, operand_collector, scoreboard, config,
       mem_config, stats, sid, tpc);
  if (!m_config->m_L1D_config.disabled()) {
    char L1D_name[STRSIZE];
    snprintf(L1D_name, STRSIZE, "L1D_%03d", m_sid);
    m_L1D = new l1_cache(L1D_name, m_config->m_L1D_config, m_sid,
                         get_shader_normal_cache_id(), m_icnt, m_mf_allocator,
                         IN_L1D_MISS_QUEUE, core->get_gpu(), L1_GPU_CACHE);

    l1_latency_queue.resize(m_config->m_L1D_config.l1_banks);
    assert(m_config->m_L1D_config.l1_latency > 0);

    for (unsigned j = 0; j < m_config->m_L1D_config.l1_banks; j++)
      l1_latency_queue[j].resize(m_config->m_L1D_config.l1_latency,
                                 (mem_fetch *)NULL);
  }
  m_name = "MEM ";
}

bool ldst_unit::ldsm_queue_enabled_for(const warp_inst_t &inst) const {
  return m_config->gpgpu_mio_ldsm_queue_depth > 0 &&
         inst.is_mio_client() && inst.op == TENSOR_CORE_LOAD_OP &&
         inst.is_load() &&
         inst.space.get_type() == shared_space;
}

bool ldst_unit::can_issue(const warp_inst_t &inst) const {
  switch (inst.op) {
    case LOAD_OP:
    case TENSOR_CORE_LOAD_OP:
    case STORE_OP:
    case TENSOR_CORE_STORE_OP:
    case MEMORY_BARRIER_OP:
      break;
    default:
      return false;
  }
  const bool service_path_idle =
      m_dispatch_reg->empty() && m_ldsm_issue_queue.empty();
  if (ldsm_queue_enabled_for(inst)) {
    return service_path_idle ||
           m_ldsm_issue_queue.size() < m_config->gpgpu_mio_ldsm_queue_depth;
  }
  // Do not allow another memory operation to bypass an older LDSM that is
  // waiting for the shared-data service path.
  return service_path_idle;
}

ldst_unit::ldst_unit(mem_fetch_interface *icnt,
                     shader_core_mem_fetch_allocator *mf_allocator,
                     shader_core_ctx *core, opndcoll_rfu_t *operand_collector,
                     Scoreboard *scoreboard, const shader_core_config *config,
                     const memory_config *mem_config, shader_core_stats *stats,
                     unsigned sid, unsigned tpc, l1_cache *new_l1d_cache)
    : pipelined_simd_unit(NULL, config, 3, core, 0),
      m_L1D(new_l1d_cache),
      m_next_wb(config) {
  init(icnt, mf_allocator, core, operand_collector, scoreboard, config,
       mem_config, stats, sid, tpc);
}

bool ldst_unit::uses_cached_load_completion(const warp_inst_t &inst) const {
  if (!inst.is_load() || inst.isatomic() || inst.m_is_ldgsts ||
      inst.active_count() == 0 || !m_L1D || inst.cache_op == CACHE_GLOBAL)
    return false;
  if (inst.space.get_type() != global_space &&
      inst.space.get_type() != local_space &&
      inst.space.get_type() != param_space_local) return false;
  if (inst.space.is_global() && m_core->get_config()->gmem_skip_L1D &&
      inst.cache_op != CACHE_L1) return false;
  for (unsigned r=0;r<MAX_OUTPUT_VALUES;++r)
    if (inst.out[r]>0) return true;
  return false;
}

void ldst_unit::issue(register_set &reg_set) {
  warp_inst_t *inst = *(reg_set.get_ready());

  if (inst->is_mio_client())
    m_core->mio_queue_begin_service(
        *inst, m_core->get_gpu()->gpu_tot_sim_cycle +
                   m_core->get_gpu()->gpu_sim_cycle);

  char access_count[32];
  snprintf(access_count, sizeof(access_count), "accesses=%u",
           inst->accessq_count());
  issue_trace_log(m_core, inst->get_schd_id(), inst->warp_id(),
                  inst->dynamic_warp_id(), inst, "LDST_ISSUE", access_count);

  // record how many pending register writes/memory accesses there are for this
  // instruction
  assert(inst->empty() == false);
  if (inst->is_load() and inst->space.get_type() != shared_space) {
    unsigned warp_id = inst->warp_id();
    unsigned n_accesses = inst->accessq_count();
    if (uses_cached_load_completion(*inst))
      m_cached_load_responses.expect(inst->get_uid(), n_accesses);
    for (unsigned r = 0; r < MAX_OUTPUT_VALUES; r++) {
      unsigned reg_id = inst->out[r];
      if (reg_id > 0) {
        m_pending_writes[warp_id][reg_id] += n_accesses;
      }
    }
    if (inst->m_is_ldgsts && n_accesses > 0) {
      m_pending_ldgsts[warp_id][inst->pc][inst->get_addr(0)] += n_accesses;
    }
  }

  inst->op_pipe = MEM__OP;
  // stat collection
  m_core->mem_instruction_stats(*inst);
  m_core->incmem_stat(m_core->get_config()->warp_size, 1);
  if (ldsm_queue_enabled_for(*inst) &&
      (!m_dispatch_reg->empty() || !m_ldsm_issue_queue.empty())) {
    assert(m_ldsm_issue_queue.size() < m_config->gpgpu_mio_ldsm_queue_depth);
    m_ldsm_issue_queue.push_back(*inst);
    inst->clear();
    return;
  }
  pipelined_simd_unit::issue(reg_set);
}

void ldst_unit::retire_bypass_response(mem_fetch *mf) {
  const warp_inst_t &inst = mf->get_inst();
  const unsigned warp_id = inst.warp_id();
  bool has_output = false;
  bool all_outputs_ready = true;

  for (unsigned r = 0; r < MAX_OUTPUT_VALUES; ++r) {
    const unsigned reg_id = inst.out[r];
    if (reg_id == 0) continue;
    has_output = true;
    std::map<unsigned, std::map<unsigned, unsigned>>::iterator warp_pending =
        m_pending_writes.find(warp_id);
    assert(warp_pending != m_pending_writes.end());
    std::map<unsigned, unsigned>::iterator reg_pending =
        warp_pending->second.find(reg_id);
    assert(reg_pending != warp_pending->second.end());
    assert(reg_pending->second != 0);
    if (--reg_pending->second == 0) {
      warp_pending->second.erase(reg_pending);
    } else {
      all_outputs_ready = false;
    }
  }

  bool ldgsts_ready = false;
  if (inst.m_is_ldgsts) {
    if (inst.active_count() == 0) {
      ldgsts_ready = true;
    } else {
      ldgsts_ready = dec_pending_ldgsts(inst) == 0;
    }
  }

  const bool instruction_ready =
      m_global_response_retirement.retire_response(inst.get_uid());
  if (has_output) assert(all_outputs_ready == instruction_ready);
  if (inst.m_is_ldgsts) assert(ldgsts_ready == instruction_ready);

  if (mf->isatomic()) {
    m_core->decrement_atomic_count(mf->get_wid(),
                                   mf->get_access_warp_mask().count(),
                                   mf->get_inst().is_async_reduction());
  }
  delete mf;
}

void ldst_unit::writeback() {
  // process next instruction that is going to writeback
  if (!m_next_wb.empty()) {
    if (m_operand_collector->writeback(m_next_wb)) {
      if (m_core->get_cluster() && m_next_wb.is_dsm_remote() &&
          (m_next_wb.is_load() || m_next_wb.isatomic()))
        m_core->get_cluster()->dsm_commit_loads(m_core->get_sid(),
                                                m_next_wb.warp_id(),
                                                &m_next_wb);
      bool insn_completed = false;
      if (m_next_wb_is_retired_global_response) {
        // The response packets and their per-access pending counts were
        // retired at transport width.  The final response generated this one
        // instruction-level RF/scoreboard completion.
        for (unsigned r = 0; r < MAX_OUTPUT_VALUES; ++r) {
          if (m_next_wb.out[r] > 0) {
            m_scoreboard->releaseRegister(m_next_wb.warp_id(),
                                          m_next_wb.out[r]);
          }
        }
        insn_completed = true;
      } else {
        for (unsigned r = 0; r < MAX_OUTPUT_VALUES; r++) {
          if (m_next_wb.out[r] > 0) {
            if (m_next_wb.space.get_type() != shared_space) {
              assert(m_pending_writes[m_next_wb.warp_id()][m_next_wb.out[r]] >
                     0);
              unsigned still_pending =
                  --m_pending_writes[m_next_wb.warp_id()][m_next_wb.out[r]];
              if (!still_pending) {
                m_pending_writes[m_next_wb.warp_id()].erase(m_next_wb.out[r]);
                m_scoreboard->releaseRegister(m_next_wb.warp_id(),
                                              m_next_wb.out[r]);
                insn_completed = true;
              }
            } else {  // shared
              m_scoreboard->releaseRegister(m_next_wb.warp_id(),
                                            m_next_wb.out[r]);
              insn_completed = true;
            }
          } else if (m_next_wb.m_is_ldgsts) {
            // LDGSTS has no output register.  The explicit-width global path
            // already retired this count; legacy/cache clients retire it here.
            if (m_next_wb.active_count() == 0) {
              insn_completed = true;
            } else {
              if (dec_pending_ldgsts(m_next_wb) == 0) {
                insn_completed = true;
              }
            }
            break;
          }
        }
      }
      if (uses_cached_load_completion(m_next_wb))
        insn_completed = m_cached_load_responses.retire(m_next_wb.get_uid());
      if (insn_completed) {
        m_core->warp_inst_complete(m_next_wb);
        if (m_next_wb.m_is_ldgsts && m_next_wb.active_count() > 0) {
          m_core->unset_depbar(m_next_wb);
        }
      }

      m_next_wb.clear();
      m_next_wb_is_retired_global_response = false;
      m_last_inst_gpu_sim_cycle = m_core->get_gpu()->gpu_sim_cycle;
      m_last_inst_gpu_tot_sim_cycle = m_core->get_gpu()->gpu_tot_sim_cycle;
    }
  }

  unsigned serviced_client = -1;
  for (unsigned c = 0; m_next_wb.empty() && (c < m_num_writeback_clients);
       c++) {
    unsigned next_client = (c + m_writeback_arb) % m_num_writeback_clients;
    switch (next_client) {
      case 0:  // shared memory
        if (!m_pipeline_reg[0]->empty()) {
          m_next_wb = *m_pipeline_reg[0];
      m_next_wb_is_retired_global_response = false;
          if (m_next_wb.executes_atomic_callback()) {
            m_next_wb.do_atomic();
            m_core->decrement_atomic_count(m_next_wb.warp_id(),
                                           m_next_wb.active_count(),
                                           m_next_wb.is_async_reduction());
          }
          m_core->dec_inst_in_pipeline(m_pipeline_reg[0]->warp_id());
          m_pipeline_reg[0]->clear();
          serviced_client = next_client;
        }
        break;
      case 1:  // texture response
        if (m_L1T->access_ready()) {
          mem_fetch *mf = m_L1T->next_access();
          m_next_wb = mf->get_inst();
          m_next_wb_is_retired_global_response = false;
          delete mf;
          serviced_client = next_client;
        }
        break;
      case 2:  // const cache response
        if (m_L1C->access_ready()) {
          mem_fetch *mf = m_L1C->next_access();
          m_next_wb = mf->get_inst();
          m_next_wb_is_retired_global_response = false;
          delete mf;
          serviced_client = next_client;
        }
        break;
      case 3:  // global/local
        if (m_global_response_retirement.completion_ready()) {
          m_next_wb = m_global_response_retirement.next_completion();
          m_global_response_retirement.pop_completion();
          m_next_wb_is_retired_global_response = true;
          serviced_client = next_client;
        } else if (m_next_global) {
          m_next_wb = m_next_global->get_inst();
      m_next_wb_is_retired_global_response = false;
          // SASS atomics apply their RMW at functional issue, so no PTX
          // callback is needed. Their outstanding timing request still retires
          // here, exactly like a PTX atomic response.
          if (m_next_global->isatomic()) {
            m_core->decrement_atomic_count(
                m_next_global->get_wid(),
                m_next_global->get_access_warp_mask().count(),
                m_next_global->get_inst().is_async_reduction());
          }
          delete m_next_global;
          m_next_global = NULL;
          serviced_client = next_client;
        }
        break;
      case 4:
        if (m_L1D && m_L1D->access_ready()) {
          mem_fetch *mf = m_L1D->next_access();
          m_next_wb = mf->get_inst();
          m_next_wb_is_retired_global_response = false;
          delete mf;
          serviced_client = next_client;
        }
        break;
      default:
        abort();
    }
  }
  // update arbitration priority only if:
  // 1. the writeback buffer was available
  // 2. a client was serviced
  if (serviced_client != (unsigned)-1) {
    m_writeback_arb = (serviced_client + 1) % m_num_writeback_clients;
  }
}

unsigned ldst_unit::clock_multiplier() const {
  // to model multiple read port, we give multiple cycles for the memory units
  if (m_config->mem_unit_ports)
    return m_config->mem_unit_ports;
  else
    return m_config->mem_warp_parts;
}

void ldst_unit::cycle() {
  writeback();

  for (unsigned stage = 0; (stage + 1) < m_pipeline_depth; stage++)
    if (m_pipeline_reg[stage]->empty() && !m_pipeline_reg[stage + 1]->empty())
      move_warp(m_pipeline_reg[stage], m_pipeline_reg[stage + 1]);

  const unsigned response_width =
      m_config->gpgpu_ldst_response_sectors_per_cycle;

  auto response_bypasses_l1d = [&](mem_fetch *mf) {
    if (CACHE_GLOBAL == mf->get_inst().cache_op || m_L1D == NULL) return true;
    return (mf->get_access_type() == GLOBAL_ACC_R ||
            mf->get_access_type() == GLOBAL_ACC_W) &&
           m_core->get_config()->gmem_skip_L1D;
  };

  auto response_uses_explicit_width = [&](mem_fetch *mf) {
    if (mf->get_access_type() == TEXTURE_ACC_R ||
        mf->get_access_type() == CONST_ACC_R)
      return false;
    if (mf->get_type() == WRITE_ACK ||
        ((m_config->gpgpu_perfect_mem || m_memory_config->SST_mode) &&
         mf->get_is_write()))
      return true;
    return response_bypasses_l1d(mf);
  };

  auto response_head_ready = [&]() {
    if (m_response_fifo.empty()) return false;
    mem_fetch *mf = m_response_fifo.front();
    if (mf->get_access_type() == TEXTURE_ACC_R) return m_L1T->fill_port_free();
    if (mf->get_access_type() == CONST_ACC_R) return m_L1C->fill_port_free();
    if (mf->get_type() == WRITE_ACK ||
        ((m_config->gpgpu_perfect_mem || m_memory_config->SST_mode) &&
         mf->get_is_write()))
      return true;

    assert(!mf->get_is_write());  // L1 cache only allocates on load misses.
    if (!response_bypasses_l1d(mf)) return m_L1D->fill_port_free();
    return response_width != 0 || m_next_global == NULL;
  };

  auto advance_response_head = [&]() {
    assert(!m_response_fifo.empty());
    mem_fetch *mf = m_response_fifo.front();
    if (mf->get_access_type() == TEXTURE_ACC_R) {
      m_L1T->fill(mf, m_core->get_gpu()->gpu_sim_cycle +
                          m_core->get_gpu()->gpu_tot_sim_cycle);
      m_response_fifo.pop_front();
    } else if (mf->get_access_type() == CONST_ACC_R) {
      mf->set_status(IN_SHADER_FETCHED,
                     m_core->get_gpu()->gpu_sim_cycle +
                         m_core->get_gpu()->gpu_tot_sim_cycle);
      m_L1C->fill(mf, m_core->get_gpu()->gpu_sim_cycle +
                          m_core->get_gpu()->gpu_tot_sim_cycle);
      m_response_fifo.pop_front();
    } else if (mf->get_type() == WRITE_ACK ||
               ((m_config->gpgpu_perfect_mem || m_memory_config->SST_mode) &&
                mf->get_is_write())) {
      // SST memory is handled by SST mem hierarchy; perfect-memory writes use
      // the same acknowledgement path.
      m_core->store_ack(mf);
      m_response_fifo.pop_front();
      delete mf;
    } else if (response_bypasses_l1d(mf)) {
      mf->set_status(IN_SHADER_FETCHED,
                     m_core->get_gpu()->gpu_sim_cycle +
                         m_core->get_gpu()->gpu_tot_sim_cycle);
      m_response_fifo.pop_front();
      if (response_width == 0) {
        assert(m_next_global == NULL);
        m_next_global = mf;
      } else {
        retire_bypass_response(mf);
      }
    } else {
      m_L1D->fill(mf, m_core->get_gpu()->gpu_sim_cycle +
                          m_core->get_gpu()->gpu_tot_sim_cycle);
      m_response_fifo.pop_front();
    }
  };

  if (response_width == 0) {
    if (!m_response_fifo.empty()) {
      mem_fetch *mf = m_response_fifo.front();
      const bool ordinary_response = response_uses_explicit_width(mf);
      const unsigned sectors = memory_transport_data_sectors(mf);
      if (response_head_ready()) {
        advance_response_head();
        if (ordinary_response) {
          m_ldst_response_stats.record_accept(sectors);
          m_ldst_legacy_response_service_slots +=
              memory_transport_service_slots(sectors);
        }
      } else if (ordinary_response) {
        m_ldst_legacy_response_downstream_full = true;
      }
    }
  } else if (!m_response_fifo.empty() &&
             !response_uses_explicit_width(m_response_fifo.front())) {
    // This option widens only ordinary bypass replies and acknowledgements.
    // Cached L1D, texture, and constant fills keep the pre-existing one-head
    // service path; in particular, a sector-cache fill which does not occupy
    // the fill port must not make the loop consume another cached response.
    if (response_head_ready()) {
      advance_response_head();
    }
  } else if (!m_response_fifo.empty()) {
    if (!m_ldst_response_budget_active) {
      m_ldst_response_budget.begin_tick(response_width);
      m_ldst_response_budget_active = true;
    }
    while (!m_response_fifo.empty() &&
           response_uses_explicit_width(m_response_fifo.front())) {
      const unsigned sectors =
          memory_transport_data_sectors(m_response_fifo.front());
      if (!response_head_ready()) {
        m_ldst_response_budget.note_downstream_full();
        break;
      }
      if (!m_ldst_response_budget.can_accept(sectors)) {
        m_ldst_response_budget.note_width_limited(sectors);
        break;
      }
      advance_response_head();
      m_ldst_response_budget.consume(sectors);
      m_ldst_response_stats.record_accept(sectors);
    }
  }

  m_L1T->cycle();
  m_L1C->cycle();
  if (m_L1D) {
    m_L1D->cycle();
    if (m_config->m_L1D_config.l1_latency > 0) L1_latency_queue_cycle();
  }

  warp_inst_t &pipe_reg = *m_dispatch_reg;
  enum mem_stage_stall_type rc_fail = NO_RC_FAIL;
  mem_stage_access_type type;
  bool done = true;
  done &= shared_cycle(pipe_reg, rc_fail, type);
  done &= constant_cycle(pipe_reg, rc_fail, type);
  done &= texture_cycle(pipe_reg, rc_fail, type);
  done &= memory_cycle(pipe_reg, rc_fail, type);
  m_mem_rc = rc_fail;

  if (!done) {  // log stall types and return
    assert(rc_fail != NO_RC_FAIL);
    issue_trace_log(m_core, pipe_reg.get_schd_id(), pipe_reg.warp_id(),
                    pipe_reg.dynamic_warp_id(), &pipe_reg, "LDST_STALL",
                    issue_trace_mem_stall_name(rc_fail));
    m_stats->gpgpu_n_stall_shd_mem++;
    m_stats->gpu_stall_shd_mem_breakdown[type][rc_fail]++;
    return;
  }

  if (!pipe_reg.empty()) {
    unsigned warp_id = pipe_reg.warp_id();
    if (pipe_reg.is_load()) {
      if (pipe_reg.space.get_type() == shared_space) {
        if (m_pipeline_reg[m_config->smem_latency - 1]->empty()) {
          move_warp(m_pipeline_reg[m_config->smem_latency - 1], m_dispatch_reg);
          m_dispatch_reg->clear();
        }
      } else {

        bool pending_requests = false;
        for (unsigned r = 0; r < MAX_OUTPUT_VALUES; r++) {
          unsigned reg_id = pipe_reg.out[r];
          if (reg_id > 0) {
            if (m_pending_writes[warp_id].find(reg_id) !=
                m_pending_writes[warp_id].end()) {
              if (m_pending_writes[warp_id][reg_id] > 0) {
                pending_requests = true;
                break;
              } else {
                // this instruction is done already
                m_pending_writes[warp_id].erase(reg_id);
              }
            }
          }
        }
        if (!pending_requests) {
          if (!uses_cached_load_completion(*m_dispatch_reg))
            m_core->warp_inst_complete(*m_dispatch_reg);
          m_scoreboard->releaseRegisters(m_dispatch_reg);

          // release LDGSTS
          if (m_dispatch_reg->m_is_ldgsts) {
            if (pending_ldgsts_count(*m_dispatch_reg) == 0) {
              m_core->unset_depbar(*m_dispatch_reg);
            }
          }
        }
        m_core->dec_inst_in_pipeline(warp_id);
        m_dispatch_reg->clear();
      }
    } else {
      // stores exit pipeline here
      if (pipe_reg.is_store() && pipe_reg.space.get_type() == shared_space &&
          pipe_reg.get_active_mask().any())
        m_core->complete_shared_store(warp_id, pipe_reg.get_active_mask());
      if (pipe_reg.op == TENSOR_CORE_STORE_OP &&
          pipe_reg.space.get_type() == shared_space &&
          pipe_reg.active_count() != 0) {
        const unsigned long long cycle = m_core->get_gpu()->gpu_sim_cycle +
                                         m_core->get_gpu()->gpu_tot_sim_cycle;
        m_core->record_matrix_store_proxy_visibility(
            warp_id, pipe_reg.get_schd_id(), cycle);
      }
      m_core->dec_inst_in_pipeline(warp_id);
      m_core->warp_inst_complete(*m_dispatch_reg);
      m_dispatch_reg->clear();
    }
  }

  // Invalidate only when dispatch has actually retired, not when another
  // LDSM is enqueued while the current instruction is still being serviced.
  if (m_dispatch_reg->empty()) m_shared_region_demand_valid = false;
  if (m_dispatch_reg->empty() && !m_ldsm_issue_queue.empty()) {
    *m_dispatch_reg = m_ldsm_issue_queue.front();
    m_ldsm_issue_queue.pop_front();
  }
}

void ldst_unit::end_memory_transport_cycle() {
  if (m_config->gpgpu_ldst_request_width == 0) {
    if (m_ldst_legacy_request_downstream_full)
      ++m_ldst_request_stats.downstream_full_ticks;
    m_ldst_request_stats.record_tick_service(
        m_ldst_legacy_request_service_slots);
    m_ldst_legacy_request_service_slots = 0;
    m_ldst_legacy_request_downstream_full = false;
  } else if (m_ldst_request_budget_active) {
    m_ldst_request_budget.end_tick(&m_ldst_request_stats);
    m_ldst_request_budget_active = false;
  }

  if (m_config->gpgpu_ldst_response_sectors_per_cycle == 0) {
    if (m_ldst_legacy_response_downstream_full)
      ++m_ldst_response_stats.downstream_full_ticks;
    m_ldst_response_stats.record_tick_service(
        m_ldst_legacy_response_service_slots);
    m_ldst_legacy_response_service_slots = 0;
    m_ldst_legacy_response_downstream_full = false;
  } else if (m_ldst_response_budget_active) {
    m_ldst_response_budget.end_tick(&m_ldst_response_stats);
    m_ldst_response_budget_active = false;
  }
}

void shader_core_ctx::release_finished_cta(unsigned cta_num,
                                           kernel_info_t *kernel) {
  assert(m_cta_status[cta_num] == 0);
  assert(m_pending_tma_cta_releases.find(cta_num) ==
         m_pending_tma_cta_releases.end());
  cta_lifecycle_state_t &lifecycle = m_cta_lifecycle[cta_num];
  assert(lifecycle.active);
  assert(lifecycle.kernel_uid == kernel->get_uid());
  const unsigned long long release_cycle =
      m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle;
  const unsigned long long replacement_ready_cycle =
      release_cycle + m_config->gpgpu_cta_replacement_latency;
  assert(release_cycle >= lifecycle.admit_cycle);
  assert(lifecycle.threads_exited);
  assert(release_cycle >= lifecycle.threads_exit_cycle);
  SHADER_GPPRINTF(LIVENESS,
                  "CTA_LIFECYCLE event=release kernel_uid=%u sid=%u hw_cta=%u "
                  "logical_cta=%u generation=%u cycle=%llu active_cycles=%llu "
                  "threads_exit=%llu exit_to_release=%llu pending_tma=%u "
                  "replacement_ready=%llu replacement_latency=%u\n",
                  lifecycle.kernel_uid, m_sid, cta_num,
                  lifecycle.logical_cta_id, lifecycle.generation, release_cycle,
                  release_cycle - lifecycle.admit_cycle,
                  lifecycle.threads_exit_cycle,
                  release_cycle - lifecycle.threads_exit_cycle,
                  lifecycle.pending_tma ? 1 : 0, replacement_ready_cycle,
                  m_config->gpgpu_cta_replacement_latency);
  lifecycle.active = false;
  lifecycle.last_release_cycle = release_cycle;
  lifecycle.replacement_ready_cycle = replacement_ready_cycle;

  // Increment the completed CTAs
  m_stats->ctas_completed++;
  m_gpu->inc_completed_cta();
  m_n_active_cta--;
  m_barriers.deallocate_barrier(cta_num);
  m_barriers.cleanup_cta_mbarriers(cta_num);  // Clean up mbarriers for this hw_cta_id
  m_barriers.cleanup_cta_bulk_groups(cta_num);
  if (m_tma != nullptr) m_tma->cleanup_cta(cta_num);
  m_wgmma.cleanup_cta(cta_num);
  m_tcgen05.cleanup_cta(cta_num);
  m_gpu->get_tcgen05_tmem_manager().clear_cta(m_sid, cta_num);
  // Drop in-flight DSM fabric traffic targeting this CTA.
  if (m_cluster) {
    const unsigned cid = m_config->sid_to_cid(m_sid);
    if (m_cluster->get_dsm_endpoint())
      m_cluster->get_dsm_endpoint()->bump_cta_gen(cid, cta_num);
  }
  m_cta_smem[cta_num] = NULL;
  m_cta_tb_cluster_group[cta_num] = (unsigned)-1;
  m_cta_tb_cluster_rank[cta_num] = 0;
  cleanup_wgmma_warp_arrivals(cta_num);
  release_frontend_cta(cta_num);
  shader_CTA_count_unlog(m_sid, 1);

  SHADER_GPPRINTF(
      LIVENESS,
      "GPGPU-Sim uArch: Finished CTA #%u (%lld,%lld), %u CTAs running\n",
      cta_num, m_gpu->gpu_sim_cycle, m_gpu->gpu_tot_sim_cycle,
      m_n_active_cta);

  if (m_n_active_cta == 0) {
    SHADER_GPPRINTF(
        LIVENESS,
        "GPGPU-Sim uArch: Empty (last released kernel %u \'%s\').\n",
        kernel->get_uid(), kernel->name().c_str());
    fflush(stdout);

    // Shader can only be empty when no more cta are dispatched
    if (kernel != m_kernel) {
      assert(m_kernel == NULL || !m_gpu->kernel_more_cta_left(m_kernel));
    }
    m_kernel = NULL;
  }

  // Jin: for concurrent kernels on sm
  release_shader_resource_1block(cta_num, *kernel);
  const bool last_running_core = kernel->dec_running();
  if (!m_gpu->kernel_more_cta_left(kernel)) {
    if (last_running_core) {
      SHADER_GPPRINTF(LIVENESS,
                     "GPGPU-Sim uArch: GPU detected kernel %u \'%s\' "
                     "finished on shader %u.\n",
                     kernel->get_uid(), kernel->name().c_str(), m_sid);

      if (m_kernel == kernel) m_kernel = NULL;
      m_gpu->set_kernel_done(kernel);
    }
  }
}

void shader_core_ctx::release_pending_tma_ctas() {
  if (m_pending_tma_cta_releases.empty())
    return;

  std::vector<std::pair<unsigned, kernel_info_t *>> ready;
  for (const auto &entry : m_pending_tma_cta_releases) {
    const bool tma_busy =
        m_tma != nullptr && m_tma->has_pending_for_cta(entry.first);
    const bool dsm_busy =
        m_cluster && m_cluster->dsm_cta_busy(m_sid, entry.first);
    const bool cluster_peer_busy =
        m_cluster && m_cluster->tb_cluster_group_has_live_threads(
                         m_config->sid_to_cid(m_sid), entry.first);
    if (!tma_busy && !dsm_busy && !cluster_peer_busy &&
        !clc_pending_for_cta(entry.first))
      ready.push_back(entry);
  }

  for (const auto &entry : ready) {
    m_pending_tma_cta_releases.erase(entry.first);
    release_finished_cta(entry.first, entry.second);
  }
}

void shader_core_ctx::register_cta_thread_exit(unsigned cta_num,
                                               kernel_info_t *kernel) {
  assert(m_cta_status[cta_num] > 0);
  m_cta_status[cta_num]--;
  if (!m_cta_status[cta_num]) {
    cta_lifecycle_state_t &lifecycle = m_cta_lifecycle[cta_num];
    assert(lifecycle.active);
    assert(lifecycle.kernel_uid == kernel->get_uid());
    lifecycle.threads_exited = true;
    lifecycle.threads_exit_cycle =
        m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle;
    lifecycle.pending_tma =
        clc_pending_for_cta(cta_num) ||
        (m_tma != nullptr && m_tma->has_pending_for_cta(cta_num)) ||
        (m_cluster && m_cluster->dsm_cta_busy(m_sid, cta_num)) ||
        (m_cluster && m_cluster->tb_cluster_group_has_live_threads(
                          m_config->sid_to_cid(m_sid), cta_num));
    SHADER_GPPRINTF(
        LIVENESS,
        "CTA_LIFECYCLE event=threads_exit kernel_uid=%u sid=%u hw_cta=%u "
        "logical_cta=%u generation=%u cycle=%llu pending_tma=%u\n",
        lifecycle.kernel_uid, m_sid, cta_num, lifecycle.logical_cta_id,
        lifecycle.generation, lifecycle.threads_exit_cycle,
        lifecycle.pending_tma ? 1 : 0);
    if (lifecycle.pending_tma) {
      bool inserted = m_pending_tma_cta_releases.emplace(cta_num, kernel).second;
      assert(inserted && "CTA already pending TMA/DSM release");
      SHADER_GPPRINTF(
          LIVENESS,
          "GPGPU-Sim uArch: CTA #%u threads exited with pending TMA/cp.async "
          "or DSM, delaying resource release.\n",
          cta_num);
      if (m_cluster) m_cluster->release_ready_cluster_barriers();
      return;
    }

    release_finished_cta(cta_num, kernel);
    if (m_cluster) m_cluster->release_ready_cluster_barriers();
  }
}

void gpgpu_sim::shader_print_runtime_stat(FILE *fout) {

}

void gpgpu_sim::shader_print_scheduler_stat(FILE *fout,
                                            bool print_dynamic_info) const {
  fprintf(fout, "ctas_completed %d, ", m_shader_stats->ctas_completed);
  // Print out the stats from the sampling shader core
  const unsigned scheduler_sampling_core =
      m_shader_config->gpgpu_warp_issue_shader;
#define STR_SIZE 55
  char name_buff[STR_SIZE];
  name_buff[STR_SIZE - 1] = '\0';
  const std::vector<unsigned> &distro =
      print_dynamic_info
          ? m_shader_stats->get_dynamic_warp_issue()[scheduler_sampling_core]
          : m_shader_stats->get_warp_slot_issue()[scheduler_sampling_core];
  if (print_dynamic_info) {
    snprintf(name_buff, STR_SIZE - 1, "dynamic_warp_id");
  } else {
    snprintf(name_buff, STR_SIZE - 1, "warp_id");
  }
  fprintf(fout, "Shader %d %s issue ditsribution:\n", scheduler_sampling_core,
          name_buff);
  const unsigned num_warp_ids = distro.size();
  // First print out the warp ids
  fprintf(fout, "%s:\n", name_buff);
  for (unsigned warp_id = 0; warp_id < num_warp_ids; ++warp_id) {
    fprintf(fout, "%d, ", warp_id);
  }

  fprintf(fout, "\ndistro:\n");
  // Then print out the distribution of instuctions issued
  for (std::vector<unsigned>::const_iterator iter = distro.begin();
       iter != distro.end(); iter++) {
    fprintf(fout, "%d, ", *iter);
  }
  fprintf(fout, "\n");
}

void gpgpu_sim::shader_print_cache_stats(FILE *fout) const {
  // L1I
  struct cache_sub_stats total_css;
  struct cache_sub_stats css;

  if (!m_shader_config->m_L1I_config.disabled()) {
    total_css.clear();
    css.clear();
    fprintf(fout, "\n========= Core cache stats =========\n");
    fprintf(fout, "L1I_cache:\n");
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; ++i) {
      m_cluster[i]->get_L1I_sub_stats(css);
      total_css += css;
    }
    fprintf(fout, "\tL1I_total_cache_accesses = %llu\n", total_css.accesses);
    fprintf(fout, "\tL1I_total_cache_misses = %llu\n", total_css.misses);
    if (total_css.accesses > 0) {
      fprintf(fout, "\tL1I_total_cache_miss_rate = %.4lf\n",
              (double)total_css.misses / (double)total_css.accesses);
    }
    fprintf(fout, "\tL1I_total_cache_pending_hits = %llu\n",
            total_css.pending_hits);
    fprintf(fout, "\tL1I_total_cache_reservation_fails = %llu\n",
            total_css.res_fails);
    flash_gpgpu_sim::instruction_stream_buffer_stats prefetch_stats;
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; ++i) {
      m_cluster[i]->get_instruction_prefetch_stats(prefetch_stats);
    }
    fprintf(fout, "\tL1I_prefetch_streams_started = %llu\n",
            static_cast<unsigned long long>(prefetch_stats.streams_started));
    fprintf(fout, "\tL1I_prefetch_streams_replaced = %llu\n",
            static_cast<unsigned long long>(prefetch_stats.streams_replaced));
    fprintf(fout, "\tL1I_prefetch_requests_issued = %llu\n",
            static_cast<unsigned long long>(prefetch_stats.requests_issued));
    fprintf(fout, "\tL1I_prefetch_useful = %llu\n",
            static_cast<unsigned long long>(prefetch_stats.useful));
    fprintf(fout, "\tL1I_prefetch_late = %llu\n",
            static_cast<unsigned long long>(prefetch_stats.late));
    fprintf(fout, "\tL1I_prefetch_resident = %llu\n",
            static_cast<unsigned long long>(prefetch_stats.resident));
    fprintf(fout, "\tL1I_prefetch_retries = %llu\n",
            static_cast<unsigned long long>(prefetch_stats.retries));
    fprintf(fout, "\tL1I_prefetch_stale_fills = %llu\n",
            static_cast<unsigned long long>(prefetch_stats.stale_fills));
    fprintf(fout, "\tL1I_prefetch_canceled_entries = %llu\n",
            static_cast<unsigned long long>(prefetch_stats.canceled_entries));
    fprintf(fout, "\tL1I_gcc_preload_hits = %llu\n",
            static_cast<unsigned long long>(prefetch_stats.gcc_preload_hits));
    fprintf(fout, "\tL1I_gcc_preload_misses = %llu\n",
            static_cast<unsigned long long>(prefetch_stats.gcc_preload_misses));
  }

  // L1D
  if (!m_shader_config->m_L1D_config.disabled()) {
    total_css.clear();
    css.clear();
    fprintf(fout, "L1D_cache:\n");
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
      m_cluster[i]->get_L1D_sub_stats(css);

      fprintf(stdout,
              "\tL1D_cache_core[%d]: Access = %llu, Miss = %llu, Miss_rate = "
              "%.3lf, Pending_hits = %llu, Reservation_fails = %llu\n",
              i, css.accesses, css.misses,
              (double)css.misses / (double)css.accesses, css.pending_hits,
              css.res_fails);

      total_css += css;
    }
    fprintf(fout, "\tL1D_total_cache_accesses = %llu\n", total_css.accesses);
    fprintf(fout, "\tL1D_total_cache_misses = %llu\n", total_css.misses);
    if (total_css.accesses > 0) {
      fprintf(fout, "\tL1D_total_cache_miss_rate = %.4lf\n",
              (double)total_css.misses / (double)total_css.accesses);
    }
    fprintf(fout, "\tL1D_total_cache_pending_hits = %llu\n",
            total_css.pending_hits);
    fprintf(fout, "\tL1D_total_cache_reservation_fails = %llu\n",
            total_css.res_fails);
    total_css.print_port_stats(fout, "\tL1D_cache");
  }

  // L1C
  if (!m_shader_config->m_L1C_config.disabled()) {
    total_css.clear();
    css.clear();
    fprintf(fout, "L1C_cache:\n");
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; ++i) {
      m_cluster[i]->get_L1C_sub_stats(css);
      total_css += css;
    }
    fprintf(fout, "\tL1C_total_cache_accesses = %llu\n", total_css.accesses);
    fprintf(fout, "\tL1C_total_cache_misses = %llu\n", total_css.misses);
    if (total_css.accesses > 0) {
      fprintf(fout, "\tL1C_total_cache_miss_rate = %.4lf\n",
              (double)total_css.misses / (double)total_css.accesses);
    }
    fprintf(fout, "\tL1C_total_cache_pending_hits = %llu\n",
            total_css.pending_hits);
    fprintf(fout, "\tL1C_total_cache_reservation_fails = %llu\n",
            total_css.res_fails);
  }

  // L1T
  if (!m_shader_config->m_L1T_config.disabled()) {
    total_css.clear();
    css.clear();
    fprintf(fout, "L1T_cache:\n");
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; ++i) {
      m_cluster[i]->get_L1T_sub_stats(css);
      total_css += css;
    }
    fprintf(fout, "\tL1T_total_cache_accesses = %llu\n", total_css.accesses);
    fprintf(fout, "\tL1T_total_cache_misses = %llu\n", total_css.misses);
    if (total_css.accesses > 0) {
      fprintf(fout, "\tL1T_total_cache_miss_rate = %.4lf\n",
              (double)total_css.misses / (double)total_css.accesses);
    }
    fprintf(fout, "\tL1T_total_cache_pending_hits = %llu\n",
            total_css.pending_hits);
    fprintf(fout, "\tL1T_total_cache_reservation_fails = %llu\n",
            total_css.res_fails);
  }
}

void gpgpu_sim::shader_print_l1_miss_stat(FILE *fout) const {
  unsigned total_d1_misses = 0, total_d1_accesses = 0;
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; ++i) {
    unsigned custer_d1_misses = 0, cluster_d1_accesses = 0;
    m_cluster[i]->print_cache_stats(fout, cluster_d1_accesses,
                                    custer_d1_misses);
    total_d1_misses += custer_d1_misses;
    total_d1_accesses += cluster_d1_accesses;
  }
  fprintf(fout, "total_dl1_misses=%d\n", total_d1_misses);
  fprintf(fout, "total_dl1_accesses=%d\n", total_d1_accesses);
  fprintf(fout, "total_dl1_miss_rate= %f\n",
          (float)total_d1_misses / (float)total_d1_accesses);

}

void warp_inst_t::print(FILE *fout) const {
  if (empty()) {
    fprintf(fout, "bubble\n");
    return;
  } else
    fprintf(fout, "0x%04llx ", pc);
  fprintf(fout, "w%02d[", m_warp_id);
  for (unsigned j = 0; j < m_config->warp_size; j++)
    fprintf(fout, "%c", (active(j) ? '1' : '0'));
  fprintf(fout, "]: ");
  m_config->gpgpu_ctx->func_sim->ptx_print_insn(pc, fout);
  fprintf(fout, "\n");
}
void shader_core_ctx::incexecstat(warp_inst_t *&inst) {
  // Latency numbers for next operations are used to scale the power values
  // for special operations, according observations from microbenchmarking
  // TODO: put these numbers in the xml configuration
  if (get_gpu()->get_config().g_power_simulation_enabled) {
    switch (inst->sp_op) {
      case INT__OP:
        incialu_stat(inst->active_count(), scaling_coeffs->int_coeff);
        break;
      case INT_MUL_OP:
        incimul_stat(inst->active_count(), scaling_coeffs->int_mul_coeff);
        break;
      case INT_MUL24_OP:
        incimul24_stat(inst->active_count(), scaling_coeffs->int_mul24_coeff);
        break;
      case INT_MUL32_OP:
        incimul32_stat(inst->active_count(), scaling_coeffs->int_mul32_coeff);
        break;
      case INT_DIV_OP:
        incidiv_stat(inst->active_count(), scaling_coeffs->int_div_coeff);
        break;
      case FP__OP:
        incfpalu_stat(inst->active_count(), scaling_coeffs->fp_coeff);
        break;
      case FP_MUL_OP:
        incfpmul_stat(inst->active_count(), scaling_coeffs->fp_mul_coeff);
        break;
      case FP_DIV_OP:
        incfpdiv_stat(inst->active_count(), scaling_coeffs->fp_div_coeff);
        break;
      case DP___OP:
        incdpalu_stat(inst->active_count(), scaling_coeffs->dp_coeff);
        break;
      case DP_MUL_OP:
        incdpmul_stat(inst->active_count(), scaling_coeffs->dp_mul_coeff);
        break;
      case DP_DIV_OP:
        incdpdiv_stat(inst->active_count(), scaling_coeffs->dp_div_coeff);
        break;
      case FP_SQRT_OP:
        incsqrt_stat(inst->active_count(), scaling_coeffs->sqrt_coeff);
        break;
      case FP_LG_OP:
        inclog_stat(inst->active_count(), scaling_coeffs->log_coeff);
        break;
      case FP_SIN_OP:
        incsin_stat(inst->active_count(), scaling_coeffs->sin_coeff);
        break;
      case FP_EXP_OP:
        incexp_stat(inst->active_count(), scaling_coeffs->exp_coeff);
        break;
      case TENSOR__OP:
        inctensor_stat(inst->active_count(), scaling_coeffs->tensor_coeff);
        break;
      case TEX__OP:
        inctex_stat(inst->active_count(), scaling_coeffs->tex_coeff);
        break;
      default:
        break;
    }
    if (inst->const_cache_operand)  // warp has const address space load as one
                                    // operand
      inc_const_accesses(1);
  }
}
void shader_core_ctx::print_stage(unsigned int stage, FILE *fout) const {
  m_pipeline_reg[stage].print(fout);
}

void shader_core_ctx::display_simt_state(FILE *fout, int mask) const {
  if ((mask & 4) && m_config->model == POST_DOMINATOR) {
    fprintf(fout, "per warp SIMT control-flow state:\n");
    unsigned n = m_config->n_thread_per_shader / m_config->warp_size;
    for (unsigned i = 0; i < n; i++) {
      unsigned nactive = 0;
      for (unsigned j = 0; j < m_config->warp_size; j++) {
        unsigned tid = i * m_config->warp_size + j;
        int done = ptx_thread_done(tid);
        nactive += (ptx_thread_done(tid) ? 0 : 1);
        if (done && (mask & 8) && m_thread[tid] != nullptr) {
          unsigned done_cycle = m_thread[tid]->donecycle();
          if (done_cycle) {
            printf("\n w%02u:t%03u: done @ cycle %u", i, tid, done_cycle);
          }
        }
      }
      if (nactive == 0) {
        continue;
      }
      m_simt_stack[i]->print(fout);
    }
    fprintf(fout, "\n");
  }
}

void ldst_unit::print(FILE *fout) const {
  fprintf(fout, "LD/ST unit  = ");
  m_dispatch_reg->print(fout);
  if (m_mem_rc != NO_RC_FAIL) {
    fprintf(fout, "              LD/ST stall condition: ");
    switch (m_mem_rc) {
      case BK_CONF:
        fprintf(fout, "BK_CONF");
        break;
      case MSHR_RC_FAIL:
        fprintf(fout, "MSHR_RC_FAIL");
        break;
      case ICNT_RC_FAIL:
        fprintf(fout, "ICNT_RC_FAIL");
        break;
      case COAL_STALL:
        fprintf(fout, "COAL_STALL");
        break;
      case DATA_PORT_STALL:
        fprintf(fout, "DATA_PORT_STALL");
        break;
      case WB_ICNT_RC_FAIL:
        fprintf(fout, "WB_ICNT_RC_FAIL");
        break;
      case WB_CACHE_RSRV_FAIL:
        fprintf(fout, "WB_CACHE_RSRV_FAIL");
        break;
      case N_MEM_STAGE_STALL_TYPE:
        fprintf(fout, "N_MEM_STAGE_STALL_TYPE");
        break;
      default:
        abort();
    }
    fprintf(fout, "\n");
  }
  fprintf(fout, "LD/ST wb    = ");
  m_next_wb.print(fout);
  fprintf(
      fout,
      "Last LD/ST writeback @ %llu + %llu (gpu_sim_cycle+gpu_tot_sim_cycle)\n",
      m_last_inst_gpu_sim_cycle, m_last_inst_gpu_tot_sim_cycle);
  fprintf(fout, "Pending register writes:\n");
  std::map<unsigned /*warp_id*/,
           std::map<unsigned /*regnum*/, unsigned /*count*/> >::const_iterator
      w;
  for (w = m_pending_writes.begin(); w != m_pending_writes.end(); w++) {
    unsigned warp_id = w->first;
    const std::map<unsigned /*regnum*/, unsigned /*count*/> &warp_info =
        w->second;
    if (warp_info.empty()) continue;
    fprintf(fout, "  w%2u : ", warp_id);
    std::map<unsigned /*regnum*/, unsigned /*count*/>::const_iterator r;
    for (r = warp_info.begin(); r != warp_info.end(); ++r) {
      fprintf(fout, "  %u(%u)", r->first, r->second);
    }
    fprintf(fout, "\n");
  }
  m_L1C->display_state(fout);
  m_L1T->display_state(fout);
  if (!m_config->m_L1D_config.disabled()) m_L1D->display_state(fout);
  fprintf(fout, "LD/ST response FIFO (occupancy = %zu):\n",
          m_response_fifo.size());
  for (std::list<mem_fetch *>::const_iterator i = m_response_fifo.begin();
       i != m_response_fifo.end(); i++) {
    const mem_fetch *mf = *i;
    mf->print(fout);
  }
}

void ldst_unit::accumulate_memory_transport_stats(
    memory_transport_service_stats &request_stats,
    memory_transport_service_stats &response_stats) const {
  request_stats.add(m_ldst_request_stats);
  response_stats.add(m_ldst_response_stats);
}

void shader_core_ctx::display_pipeline(FILE *fout, int print_mem,
                                       int mask) const {
  fprintf(fout, "=================================================\n");
  fprintf(fout, "shader %u at cycle %Lu+%Lu (%u threads running)\n", m_sid,
          m_gpu->gpu_tot_sim_cycle, m_gpu->gpu_sim_cycle, m_not_completed);
  fprintf(fout, "=================================================\n");

  dump_warp_state(fout);
  fprintf(fout, "\n");

  m_L1I->display_state(fout);

  fprintf(fout, "IF/ID       = ");
  if (!m_inst_fetch_buffer.m_valid)
    fprintf(fout, "bubble\n");
  else {
    fprintf(fout, "w%2u : pc = 0x%llx, nbytes = %u\n",
            m_inst_fetch_buffer.m_warp_id, m_inst_fetch_buffer.m_pc,
            m_inst_fetch_buffer.m_nbytes);
  }
  fprintf(fout, "\nibuffer status:\n");
  for (unsigned i = 0; i < m_config->max_warps_per_shader; i++) {
    if (!m_warp[i]->ibuffer_empty()) m_warp[i]->print_ibuffer(fout);
  }
  fprintf(fout, "\n");
  display_simt_state(fout, mask);
  fprintf(fout, "-------------------------- Scoreboard\n");
  m_scoreboard->printContents();

  fprintf(fout, "-------------------------- OP COL\n");
  m_operand_collector.dump(fout);

  fprintf(fout, "-------------------------- Pipe Regs\n");

  for (unsigned i = 0; i < N_PIPELINE_STAGES; i++) {
    fprintf(fout, "--- %s ---\n", pipeline_stage_name_decode[i]);
    print_stage(i, fout);
    fprintf(fout, "\n");
  }

  fprintf(fout, "-------------------------- Fu\n");
  for (unsigned n = 0; n < m_num_function_units; n++) {
    m_fu[n]->print(fout);
    fprintf(fout, "---------------\n");
  }
  fprintf(fout, "-------------------------- other:\n");

  for (unsigned i = 0; i < num_result_bus; i++) {
    std::string bits = m_result_bus[i]->to_string();
    fprintf(fout, "EX/WB sched[%d]= %s\n", i, bits.c_str());
  }
  fprintf(fout, "EX/WB      = ");
  print_stage(EX_WB, fout);
  fprintf(fout, "\n");
  fprintf(
      fout,
      "Last EX/WB writeback @ %llu + %llu (gpu_sim_cycle+gpu_tot_sim_cycle)\n",
      m_last_inst_gpu_sim_cycle, m_last_inst_gpu_tot_sim_cycle);
  fprintf(fout, "-------------------------- Barrier Set\n");
  m_barriers.dump();

  if (m_active_threads.count() <= 2 * m_config->warp_size) {
    fprintf(fout, "Active Threads : ");
    unsigned last_warp_id = -1;
    for (unsigned tid = 0; tid < m_active_threads.size(); tid++) {
      unsigned warp_id = tid / m_config->warp_size;
      if (m_active_threads.test(tid)) {
        if (warp_id != last_warp_id) {
          fprintf(fout, "\n  warp %u : ", warp_id);
          last_warp_id = warp_id;
        }
        fprintf(fout, "%u ", tid);
      }
    }
  }
}

unsigned int shader_core_config::max_cta(const kernel_info_t &k) const {
  unsigned threads_per_cta = k.threads_per_cta();
  unsigned int padded_cta_size = threads_per_cta;
  if (padded_cta_size % warp_size)
    padded_cta_size = ((padded_cta_size / warp_size) + 1) * (warp_size);

  // Limit by n_threads/shader
  unsigned int result_thread = n_thread_per_shader / padded_cta_size;

  const unsigned static_smem = k.static_shared_memory();
  const unsigned registers = k.registers_per_thread();

  // Limit by shmem/shader (account for dynamic smem set at launch)
  unsigned int result_shmem = (unsigned)-1;
  unsigned int block_smem = static_smem + k.get_dynamic_smem();
  if (block_smem > 0)
    result_shmem = gpgpu_shmem_size / block_smem;

  // Limit by register count, rounded up to multiple of 4.
  unsigned int result_regs = (unsigned)-1;
  if (registers > 0)
    result_regs = gpgpu_shader_registers /
                  (padded_cta_size * ((registers + 3) & ~3));

  // Limit by CTA
  unsigned int result_cta = max_cta_per_core;

  unsigned result = result_thread;
  result = gs_min2(result, result_shmem);
  result = gs_min2(result, result_regs);
  result = gs_min2(result, result_cta);

  static unsigned last_kernel_uid = 0;
  if (last_kernel_uid != k.get_uid()) {
    last_kernel_uid = k.get_uid();
    printf("GPGPU-Sim uArch: CTA/core = %u, limited by:", result);
    if (result == result_thread) printf(" threads");
    if (result == result_shmem) printf(" shmem");
    if (result == result_regs) printf(" regs");
    if (result == result_cta) printf(" cta_limit");
    printf("\n");
  }

  // gpu_max_cta_per_shader is limited by number of CTAs if not enough to keep
  // all cores busy
  if (k.num_blocks() < result * num_shader()) {
    result = k.num_blocks() / num_shader();
    if (k.num_blocks() % num_shader()) result++;
  }

  assert(result <= MAX_CTA_PER_SHADER);
  if (result < 1) {
    printf(
        "GPGPU-Sim uArch: ERROR ** Kernel requires more resources than shader "
        "has.\n");
    if (gpgpu_ignore_resources_limitation) {
      printf(
          "GPGPU-Sim uArch: gpgpu_ignore_resources_limitation is set, ignore "
          "the ERROR!\n");
      return 1;
    }
    abort();
  }

  if (adaptive_cache_config && !k.cache_config_set) {
    // For more info about adaptive cache, see
    // https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#shared-memory-7-x
    unsigned total_shmem = block_smem * result;
    assert(total_shmem >= 0 && total_shmem <= shmem_opt_list.back());

    // Unified cache config is in KB. Converting to B
    unsigned total_unified = m_L1D_config.m_unified_cache_size * 1024;

    bool l1d_configured = false;
    unsigned max_assoc = m_L1D_config.get_max_assoc();

    for (std::vector<unsigned>::const_iterator it = shmem_opt_list.begin();
         it < shmem_opt_list.end(); it++) {
      if (total_shmem <= *it) {
        float l1_ratio = 1 - ((float)*(it) / total_unified);
        // make sure the ratio is between 0 and 1
        assert(0 <= l1_ratio && l1_ratio <= 1);
        // round to nearest instead of round down
        m_L1D_config.set_assoc(max_assoc * l1_ratio + 0.5f);
        l1d_configured = true;
        break;
      }
    }

    assert(l1d_configured && "no shared memory option found");

    if (m_L1D_config.is_streaming()) {
      // for streaming cache, if the whole memory is allocated
      // to the L1 cache, then make the allocation to be on_MISS
      // otherwise, make it ON_FILL to eliminate line allocation fails
      // i.e. MSHR throughput is the same, independent on the L1 cache
      // size/associativity
      if (total_shmem == 0) {
        m_L1D_config.set_allocation_policy(ON_MISS);
        printf("GPGPU-Sim: Reconfigure L1 allocation to ON_MISS\n");
      } else {
        m_L1D_config.set_allocation_policy(ON_FILL);
        printf("GPGPU-Sim: Reconfigure L1 allocation to ON_FILL\n");
      }
    }
    printf("GPGPU-Sim: Reconfigure L1 cache to %uKB\n",
           m_L1D_config.get_total_size_inKB());

    k.cache_config_set = true;
  }

  return result;
}

void shader_core_config::set_pipeline_latency() {
  // calculate the max latency  based on the input

  unsigned int_latency[6];
  unsigned fp_latency[5];
  unsigned dp_latency[5];
  unsigned sfu_latency;
  unsigned tensor_latency[7];
  unsigned tensor_latency_max = 1;
  unsigned wgmma_latency[4];
  unsigned wgmma_latency_max = 1;
  unsigned tma_latency;
  unsigned cp_async_latency;
  unsigned cp_async_commit_latency;
  unsigned cp_async_wait_latency;
  unsigned tensormap_latency[3];

  /*
   * [0] ADD,SUB
   * [1] MAX,Min
   * [2] MUL
   * [3] MAD
   * [4] DIV
   * [5] SHFL
   */
  sscanf(gpgpu_ctx->instruction_timing.opcode_latency_int, "%u,%u,%u,%u,%u,%u",
         &int_latency[0], &int_latency[1], &int_latency[2], &int_latency[3],
         &int_latency[4], &int_latency[5]);
  sscanf(gpgpu_ctx->instruction_timing.opcode_latency_fp, "%u,%u,%u,%u,%u",
         &fp_latency[0], &fp_latency[1], &fp_latency[2], &fp_latency[3],
         &fp_latency[4]);
  sscanf(gpgpu_ctx->instruction_timing.opcode_latency_dp, "%u,%u,%u,%u,%u",
         &dp_latency[0], &dp_latency[1], &dp_latency[2], &dp_latency[3],
         &dp_latency[4]);
  sscanf(gpgpu_ctx->instruction_timing.opcode_latency_sfu, "%u", &sfu_latency);
  int nret = sscanf(gpgpu_ctx->instruction_timing.opcode_latency_tensor,
                    "%u,%u,%u,%u,%u,%u,%u", &tensor_latency[0],
                    &tensor_latency[1], &tensor_latency[2],
                    &tensor_latency[3], &tensor_latency[4],
                    &tensor_latency[5], &tensor_latency[6]);
  if (nret == 7) {
    for (unsigned i = 0; i < 7; ++i)
      tensor_latency_max = std::max(tensor_latency_max, tensor_latency[i]);
  } else {
    sscanf(gpgpu_ctx->instruction_timing.opcode_latency_tensor, "%u",
           &tensor_latency_max);
  }
  if (sscanf(gpgpu_ctx->instruction_timing.opcode_latency_wgmma_ss, "%u,%u,%u,%u",
             &wgmma_latency[0], &wgmma_latency[1], &wgmma_latency[2],
             &wgmma_latency[3]) == 4) {
    for (unsigned i = 0; i < 4; ++i)
      wgmma_latency_max = std::max(wgmma_latency_max, wgmma_latency[i]);
    wgmma_latency_max = std::max(wgmma_latency_max, 4 * wgmma_latency[3]);
  }
  if (sscanf(gpgpu_ctx->instruction_timing.opcode_latency_wgmma_rs, "%u,%u,%u,%u",
             &wgmma_latency[0], &wgmma_latency[1], &wgmma_latency[2],
             &wgmma_latency[3]) == 4) {
    for (unsigned i = 0; i < 4; ++i)
      wgmma_latency_max = std::max(wgmma_latency_max, wgmma_latency[i]);
    wgmma_latency_max = std::max(wgmma_latency_max, 4 * wgmma_latency[3]);
  }
  if (gpgpu_ctx->instruction_timing.opcode_latency_tma)
    sscanf(gpgpu_ctx->instruction_timing.opcode_latency_tma, "%u", &tma_latency);
  else
    tma_latency = 1;
  if (gpgpu_ctx->instruction_timing.opcode_latency_cp_async)
    sscanf(gpgpu_ctx->instruction_timing.opcode_latency_cp_async, "%u",
           &cp_async_latency);
  else
    cp_async_latency = 1;
  if (gpgpu_ctx->instruction_timing.opcode_latency_cp_async_commit)
    sscanf(gpgpu_ctx->instruction_timing.opcode_latency_cp_async_commit, "%u",
           &cp_async_commit_latency);
  else
    cp_async_commit_latency = cp_async_latency;
  if (gpgpu_ctx->instruction_timing.opcode_latency_cp_async_wait)
    sscanf(gpgpu_ctx->instruction_timing.opcode_latency_cp_async_wait, "%u",
           &cp_async_wait_latency);
  else
    cp_async_wait_latency = cp_async_latency;
  if (gpgpu_ctx->instruction_timing.opcode_latency_tensormap)
    sscanf(gpgpu_ctx->instruction_timing.opcode_latency_tensormap, "%u,%u,%u",
           &tensormap_latency[0], &tensormap_latency[1],
           &tensormap_latency[2]);
  else
    tensormap_latency[0] = tensormap_latency[1] = tensormap_latency[2] = 1;

  // all div operation are executed on sfu
  // assume that the max latency are dp div or normal sfu_latency
  max_sfu_latency = std::max(dp_latency[4], sfu_latency);
  max_sfu_latency = std::max(max_sfu_latency,
                            gpgpu_ctx->instruction_timing.opcode_latency_ex2);
  // Packed arithmetic can inherit any of the first four scalar FP latencies.
  max_sp_latency = fp_latency[1];
  for (unsigned i = 0; i < 4; ++i)
    max_sp_latency = std::max(max_sp_latency, fp_latency[i]);
  max_int_latency = std::max(int_latency[1], int_latency[5]);
  max_int_latency = std::max(max_int_latency,
                            gpgpu_ctx->instruction_timing.opcode_latency_predicate);
  max_int_latency = std::max(max_int_latency,
                            gpgpu_ctx->instruction_timing.opcode_latency_int_logic);
  if (gpgpu_ctx->instruction_timing.opcode_f32_minmax_use_int)
    max_int_latency = std::max(max_int_latency, fp_latency[1]);
  // Predicate ALU instructions fall back to SP when there is no INT unit.
  max_sp_latency = std::max(max_sp_latency,
                           gpgpu_ctx->instruction_timing.opcode_latency_predicate);
  max_sp_latency = std::max(max_sp_latency,
                           gpgpu_ctx->instruction_timing.opcode_latency_f32x2);
  // Packed CVT keeps the ALU route: INT when available, SP otherwise.
  max_sp_latency = std::max(max_sp_latency,
                           gpgpu_ctx->instruction_timing.opcode_latency_cvt_f16x2_f32);
  max_int_latency = std::max(max_int_latency,
                            gpgpu_ctx->instruction_timing.opcode_latency_cvt_f16x2_f32);
  // Without a dedicated INT pipeline, integer and shuffle instructions use
  // SP as well. Size that pipeline for their latency before dispatching them.
  if (gpgpu_num_int_units == 0)
    max_sp_latency = std::max(max_sp_latency, max_int_latency);
  max_int_latency = std::max(
      max_int_latency,
      int_latency[0] *
          std::max(1u, gpgpu_ctx->instruction_timing.int64_add_lowering_factor));
  max_dp_latency = dp_latency[1];
  max_tensor_core_latency = std::max(tensor_latency_max, wgmma_latency_max);
  max_tma_latency = tma_latency;
  max_cp_async_latency = std::max(cp_async_latency, cp_async_commit_latency);
  max_cp_async_latency = std::max(max_cp_async_latency, cp_async_wait_latency);
  max_tensormap_latency = std::max(tensormap_latency[0], tensormap_latency[1]);
  max_tensormap_latency = std::max(max_tensormap_latency, tensormap_latency[2]);
}

void shader_core_ctx::cycle() {
  if (!isactive() && get_not_completed() == 0) return;

  m_stats->shader_cycles[m_sid]++;
  writeback();
  execute();
  process_alu_scoreboard_forwarding(m_gpu->gpu_tot_sim_cycle +
                                   m_gpu->gpu_sim_cycle);
  process_named_arrivals(m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle);
  m_ldst_unit->end_memory_transport_cycle();
  read_operands();
  native_register_file_cycle();
  issue();
  for (unsigned int i = 0; i < m_config->inst_fetch_throughput; ++i) {
    decode();
    fetch();
  }
  m_barriers.poll_hang_preventers();
}

void shader_core_ctx::begin_alu_scoreboard_forwarding(const warp_inst_t &inst) {
  if (!m_config->gpgpu_alu_scoreboard_forwarding) return;
  if (inst.op != SP_OP && inst.op != INTP_OP && inst.op != ALU_OP &&
      inst.op != SFU_OP && inst.op != ALU_SFU_OP && inst.op != DP_OP)
    return;
  bool has_output = false;
  alu_forward_event_t event;
  event.warp_id = inst.warp_id();
  event.inst_uid = inst.get_uid();
  for (unsigned r = 0; r < MAX_OUTPUT_VALUES; ++r) {
    event.outputs[r] = inst.out[r];
    has_output |= inst.out[r] != 0;
  }
  if (!has_output) return;
  const auto cycle = m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle;
  m_alu_forward_events.emplace(
      scoreboard_forward_ready_cycle(inst.get_issue_cycle(), cycle, inst.latency),
      event);
}

void shader_core_ctx::process_alu_scoreboard_forwarding(
    unsigned long long cycle) {
  while (!m_alu_forward_events.empty() &&
         m_alu_forward_events.begin()->first <= cycle) {
    const auto &event = m_alu_forward_events.begin()->second;
    m_scoreboard->markRegistersReadyForWarp(event.warp_id, event.inst_uid,
                                          event.outputs);
    m_alu_forward_events.erase(m_alu_forward_events.begin());
  }
}

// Flushes all content of the cache to memory
void shader_core_ctx::cache_flush() { m_ldst_unit->flush(); }

void shader_core_ctx::cache_invalidate() {
  m_ldst_unit->invalidate();
  if (m_instruction_prefetcher) m_instruction_prefetcher->reset();
}

// modifiers
std::list<opndcoll_rfu_t::op_t> opndcoll_rfu_t::arbiter_t::allocate_reads(
    unsigned max_grants) {
  std::list<op_t>
      result;  // a list of registers that (a) are in different register banks,
               // (b) do not go to the same operand collector

  int input;
  int output;
  int _inputs = m_num_banks;
  int _outputs = m_num_collectors;
  int _square = (_inputs > _outputs) ? _inputs : _outputs;
  assert(_square > 0);
  int _pri = (int)m_last_cu;

  // Clear matching
  for (int i = 0; i < _inputs; ++i) _inmatch[i] = -1;
  for (int j = 0; j < _outputs; ++j) _outmatch[j] = -1;

  for (unsigned i = 0; i < m_num_banks; i++) {
    for (unsigned j = 0; j < m_num_collectors; j++) {
      assert(i < (unsigned)_inputs);
      assert(j < (unsigned)_outputs);
      _request[i][j] = 0;
    }
    if (!m_queue[i].empty()) {
      const op_t &op = m_queue[i].front();
      int oc_id = op.get_oc_id();
      assert(i < (unsigned)_inputs);
      assert(oc_id < _outputs);
      _request[i][oc_id] = 1;
    }
    if (m_allocated_bank[i].is_write()) {
      assert(i < (unsigned)_inputs);
      _inmatch[i] = 0;  // write gets priority
    }
  }

  ///// wavefront allocator from booksim... --->

  // Loop through diagonals of request matrix

  for (int p = 0; p < _square; ++p) {
    output = (_pri + p) % _outputs;

    // Step through the current diagonal
    for (input = 0; input < _inputs; ++input) {
      assert(input < _inputs);
      assert(output < _outputs);
      if ((output < _outputs) && (_inmatch[input] == -1) &&
          // Allow a collector to read multiple register banks in one cycle.
          (_request[input][output])) {
        // Grant!
        _inmatch[input] = output;
        _outmatch[output] = input;
      }

      output = (output + 1) % _outputs;
    }
  }

  // Round-robin the priority diagonal
  _pri = (_pri + 1) % _outputs;

  /// <--- end code from booksim

  m_last_cu = _pri;
  unsigned grants = 0;
  for (unsigned i = 0; i < m_num_banks; i++) {
    if (_inmatch[i] != -1) {
      if (!m_allocated_bank[i].is_write()) {
        if (grants >= max_grants) continue;
        unsigned bank = (unsigned)i;
        op_t &op = m_queue[bank].front();
        result.push_back(op);
        m_queue[bank].pop_front();
        grants++;
      }
    }
  }

  return result;
}

barrier_set_t::barrier_set_t(shader_core_ctx *shader,
                             unsigned max_warps_per_core,
                             unsigned max_cta_per_core,
                             unsigned max_barriers_per_cta,
                             unsigned warp_size) {
  m_max_warps_per_core = max_warps_per_core;
  m_max_cta_per_core = max_cta_per_core;
  m_max_barriers_per_cta = max_barriers_per_cta;
  m_warp_size = warp_size;
  m_shader = shader;
  if (max_warps_per_core > WARP_PER_CTA_MAX) {
    printf(
        "ERROR ** increase WARP_PER_CTA_MAX in shader.h from %u to >= %u or "
        "warps per cta in gpgpusim.config\n",
        WARP_PER_CTA_MAX, max_warps_per_core);
    exit(1);
  }
  if (max_barriers_per_cta > MAX_BARRIERS_PER_CTA) {
    printf(
        "ERROR ** increase MAX_BARRIERS_PER_CTA in abstract_hardware_model.h "
        "from %u to >= %u or barriers per cta in gpgpusim.config\n",
        MAX_BARRIERS_PER_CTA, max_barriers_per_cta);
    exit(1);
  }
  m_warp_active.reset();
  m_warp_at_barrier.reset();
  m_warp_barrier_type.resize(max_warps_per_core, BARRIER_WAIT_BAR_SYNC);
  m_warp_named_barrier_id.resize(max_warps_per_core, (unsigned)-1);
  m_warp_named_barrier_release_latency.resize(max_warps_per_core, 0);
  m_mbar_trywait_inst.assign(max_warps_per_core, nullptr);
  m_mbar_trywait_mask.assign(max_warps_per_core, active_mask_t());
  m_mbar_partial_wait.assign(max_warps_per_core, false);
  m_hang_saw_peer.assign(max_warps_per_core, false);
  m_hang_peer_address.assign(max_warps_per_core, 0);
  m_hang_quiet_cycles.assign(max_warps_per_core, 0);
  m_hang_watch_cycles.assign(max_warps_per_core, 0);
  m_hang_pc_n.assign(max_warps_per_core, 0);
  m_hang_pc_hist.assign(max_warps_per_core * flash_gpgpu_sim::kHangPcHist, 0);
  m_hang_mix_cycles.assign(max_cta_per_core, 0);
  for (unsigned i = 0; i < max_barriers_per_cta; i++) {
    m_bar_id_to_warps[i].reset();
  }
}

// during cta allocation
void barrier_set_t::allocate_barrier(unsigned cta_id, warp_set_t warps) {
  assert(cta_id < m_max_cta_per_core);
  cta_to_warp_t::iterator w = m_cta_to_warps.find(cta_id);
  assert(w == m_cta_to_warps.end());  // cta should not already be active or
                                      // allocated barrier resources
  m_cta_to_warps[cta_id] = warps;
  assert(m_cta_to_warps.size() <=
         m_max_cta_per_core);  // catch cta's that were not properly deallocated

  m_warp_active |= warps;
  m_warp_at_barrier &= ~warps;
  if (cta_id < m_hang_mix_cycles.size())
    m_hang_mix_cycles[cta_id] = 0;
  for (unsigned warp_id = 0; warp_id < m_max_warps_per_core; warp_id++) {
    if (!warps.test(warp_id))
      continue;
    m_hang_saw_peer[warp_id] = false;
    m_hang_quiet_cycles[warp_id] = 0;
    m_hang_watch_cycles[warp_id] = 0;
    m_hang_pc_n[warp_id] = 0;
    m_mbar_partial_wait[warp_id] = false;
  }
  for (unsigned warp_id = 0; warp_id < m_max_warps_per_core; warp_id++) {
    if (warps.test(warp_id)) {
      m_warp_named_barrier_id[warp_id] = (unsigned)-1;
    }
  }
  for (unsigned i = 0; i < m_max_barriers_per_cta; i++) {
    m_bar_id_to_warps[i] &= ~warps;
  }
  for (auto it = m_bar_id_to_count.begin(); it != m_bar_id_to_count.end();) {
    if (it->first.first == cta_id)
      it = m_bar_id_to_count.erase(it);
    else
      ++it;
  }
}

void barrier_set_t::reset_mbarrier() {
  std::vector<unsigned> warp_ids;
  for (const auto &entry : m_pending_mbarrier_waits) {
    warp_ids.push_back(entry.first);
  }
  for (unsigned warp_id : warp_ids) {
    cancel_mbarrier_wait(warp_id, "mbarrier reset", true);
  }
  m_mbarrier_manager.reset();
}

void barrier_set_t::note_peer_smem_access(unsigned warp_id,
                                       unsigned long long address) {
  if (warp_id >= m_hang_saw_peer.size())
    return;
  // A finite stream can revisit the same few PCs for many cycles. Advancing
  // addresses is progress; polling the same location must still time out.
  if (!m_hang_saw_peer[warp_id] || m_hang_peer_address[warp_id] != address)
    m_hang_watch_cycles[warp_id] = 0;
  m_hang_peer_address[warp_id] = address;
  m_hang_saw_peer[warp_id] = true;
  m_hang_quiet_cycles[warp_id] = 0;
}

void barrier_set_t::poll_hang_preventers() {
  using namespace flash_gpgpu_sim;
  const auto *hang_cfg = m_shader->get_config();
  const unsigned thresh = hang_watchdog_threshold(
      hang_cfg->gpgpu_cluster_hang_watchdog,
      hang_cfg->gpgpu_dsm_enable || hang_cfg->gpgpu_mbarrier_cluster_enable);
  const bool enabled = thresh > 0;
  if (!enabled)
    return;

  for (unsigned w = 0; w < m_max_warps_per_core; w++) {
    if (!m_warp_active.test(w))
      continue;
    shd_warp_t *warp = m_shader->get_shd_warp(w);
    if (!warp || warp->hardware_done() || warp->functional_done())
      continue;

    const bool at_wait = m_warp_at_barrier.test(w);
    const bool at_dsm_scoreboard_wait =
        m_shader->get_cluster() &&
        m_shader->get_cluster()->dsm_warp_busy(m_shader->get_sid(), w);
    const bool at_recognized_wait = at_wait || at_dsm_scoreboard_wait;
    const bool mbar_interest =
        at_wait && m_warp_barrier_type[w] == BARRIER_WAIT_MBARRIER;
    const unsigned long long pc = (unsigned long long)warp->get_pc();
    unsigned &n = m_hang_pc_n[w];
    if (n < kHangPcHist) {
      m_hang_pc_hist[w * kHangPcHist + n] = pc;
      n++;
    } else {
      for (unsigned i = 1; i < kHangPcHist; i++)
        m_hang_pc_hist[w * kHangPcHist + i - 1] =
            m_hang_pc_hist[w * kHangPcHist + i];
      m_hang_pc_hist[w * kHangPcHist + kHangPcHist - 1] = pc;
    }
    const unsigned unique = unique_pc_count(&m_hang_pc_hist[w * kHangPcHist], n);
    const auto *cfg = m_shader->get_config();
    unsigned fabric_rtt = 0;
    bool fabric_out = false;
    if (m_shader->get_cluster()) {
      fabric_out = m_shader->get_cluster()->dsm_endpoint_busy();
      fabric_rtt = m_shader->get_cluster()->dsm_max_tx_age(
          m_shader->get_gpu()->gpu_sim_cycle +
          m_shader->get_gpu()->gpu_tot_sim_cycle);
    }
    const unsigned quiet_limit = peer_arm_quiet_limit(
        cfg->gpgpu_dsm_base_latency_cycles, cfg->gpgpu_tma_multicast_latency,
        cfg->gpgpu_mbarrier_trywait_latency, fabric_rtt);
    if (at_wait)
      m_hang_saw_peer[w] = false;
    else if (m_hang_saw_peer[w]) {
      if (fabric_out)
        m_hang_quiet_cycles[w] = 0;
      else
        m_hang_quiet_cycles[w]++;
    }
    const bool peer_armed = peer_access_still_armed(
        m_hang_saw_peer[w], at_wait, m_hang_quiet_cycles[w],
        quiet_limit, fabric_out);
    if (!at_dsm_scoreboard_wait && !peer_armed)
      m_hang_saw_peer[w] = false;
    if (at_wait || mbar_interest || !peer_armed ||
        unique > kHangTightLoopPcs)
      m_hang_watch_cycles[w] = 0;
    else if (at_dsm_scoreboard_wait)
      continue;
    else
      m_hang_watch_cycles[w]++;
    if (spin_watchdog_should_trip(enabled, thresh, at_recognized_wait,
                                  mbar_interest, peer_armed, unique,
                                  m_hang_watch_cycles[w])) {
      char message[512];
      snprintf(message, sizeof(message),
               "GPGPU-Sim ERROR: warp %u sat in a tight loop for %u cycles "
               "after a peer DSM/TMA access with no mbarrier wait registered "
               "(rule 1). "
               "Coordinate with mbarrier, not a bare spin.\n",
               w, m_hang_watch_cycles[w]);
      printf("%s", message);
      fflush(stdout);
      fprintf(stderr, "%s", message);
      fflush(stderr);
      if (flash_gpgpu_sim::observe_cluster_fatal(message)) {
        // abort() would kill the process. Retire this warp so the launch can
        // return the message to the test.
        m_shader->stop_warp_after_fatal(w);
        return;
      }
      abort();
    }
  }

  for (cta_to_warp_t::const_iterator it = m_cta_to_warps.begin();
       it != m_cta_to_warps.end(); ++it) {
    const unsigned cta = it->first;
    if (cta >= m_hang_mix_cycles.size())
      continue;
    bool partial_trywait = false;
    bool sibling_bar_sync = false;
    bool running_sibling = false;
    for (unsigned w = 0; w < m_max_warps_per_core; w++) {
      if (!it->second.test(w))
        continue;
      if (m_mbar_partial_wait[w])
        partial_trywait = true;
      if (!m_warp_at_barrier.test(w)) {
        const auto *warp = m_shader->get_shd_warp(w);
        if (!m_mbar_partial_wait[w] && warp &&
            !warp->hardware_done() && !warp->functional_done())
          running_sibling = true;
        continue;
      }
      if (m_warp_barrier_type[w] == BARRIER_WAIT_BAR_SYNC)
        sibling_bar_sync = true;
    }
    // A producer can still be doing useful work while early-finished warps
    // wait at the final bar.sync and consumers wait on their mbarriers.
    if (partial_trywait && sibling_bar_sync && !running_sibling)
      m_hang_mix_cycles[cta]++;
    else
      m_hang_mix_cycles[cta] = 0;
    if (mixed_bar_trywait_should_trip(enabled, thresh, partial_trywait,
                                      sibling_bar_sync,
                                      m_hang_mix_cycles[cta])) {
      char message[512];
      snprintf(message, sizeof(message),
               "GPGPU-Sim ERROR: CTA %u mixed bar.sync / __syncthreads with a "
               "single-thread mbarrier.try_wait for %u cycles "
               "(rule 2).\n",
               cta, m_hang_mix_cycles[cta]);
      printf("%s", message);
      fflush(stdout);
      fprintf(stderr, "%s", message);
      fflush(stderr);
      if (flash_gpgpu_sim::observe_cluster_fatal(message)) {
        // Retire the CTA. abort() here kills the CI process, and freeing the
        // kernel while these warps are still issued use-after-frees.
        const warp_set_t stuck = it->second;
        m_warp_at_barrier &= ~stuck;
        m_warp_active &= ~stuck;
        for (unsigned bar = 0; bar < m_max_barriers_per_cta; ++bar)
          m_bar_id_to_warps[bar] &= ~stuck;
        for (unsigned w = 0; w < m_max_warps_per_core; ++w) {
          if (!stuck.test(w))
            continue;
          m_warp_named_barrier_id[w] = (unsigned)-1;
          cancel_mbarrier_wait(w, "hang prevent", false);
          m_shader->abandon_warp(w);
        }
        m_hang_mix_cycles[cta] = 0;
        return;
      }
      abort();
    }
  }
}

// during cta deallocation
void barrier_set_t::deallocate_barrier(unsigned cta_id) {
  cta_to_warp_t::iterator w = m_cta_to_warps.find(cta_id);
  if (w == m_cta_to_warps.end()) return;
  cleanup_cta_pending_mbarrier_waits(cta_id);
  warp_set_t warps = w->second;
  warp_set_t at_barrier = warps & m_warp_at_barrier;
  assert(at_barrier.any() == false);  // no warps stuck at barrier
  warp_set_t active = warps & m_warp_active;
  assert(active.any() == false);  // no warps in CTA still running
  m_warp_active &= ~warps;
  m_warp_at_barrier &= ~warps;
  for (unsigned warp_id = 0; warp_id < m_max_warps_per_core; warp_id++) {
    if (warps.test(warp_id)) {
      m_warp_named_barrier_id[warp_id] = (unsigned)-1;
    }
  }

  for (unsigned i = 0; i < m_max_barriers_per_cta; i++) {
    m_bar_id_to_warps[i] &= ~warps;
  }
  for (auto it = m_bar_id_to_count.begin(); it != m_bar_id_to_count.end();) {
    if (it->first.first == cta_id)
      it = m_bar_id_to_count.erase(it);
    else
      ++it;
  }
  m_cta_to_warps.erase(w);
}

void barrier_set_t::cleanup_cta_mbarriers(unsigned cta_id) {
  // Clean up all mbarriers for this CTA to prevent collisions when
  // the hw_cta_id gets recycled for a new CTA
  cleanup_cta_pending_mbarrier_waits(cta_id);
  m_mbarrier_manager.cleanup_cta(cta_id);
}

warp_set_t barrier_set_t::named_barrier_waiters(
    unsigned bar_id, const warp_set_t &participants) const {
  warp_set_t waiters;
  for (unsigned warp_id = 0; warp_id < m_max_warps_per_core; warp_id++) {
    if (participants.test(warp_id) && m_warp_at_barrier.test(warp_id) &&
        m_warp_barrier_type[warp_id] == BARRIER_WAIT_BAR_SYNC &&
        m_warp_named_barrier_id[warp_id] == bar_id) {
      waiters.set(warp_id);
    }
  }
  return waiters;
}

void barrier_set_t::release_named_barrier_waiters(
    const warp_set_t &waiters) {
  for (unsigned warp_id = 0; warp_id < m_max_warps_per_core; warp_id++) {
    if (!waiters.test(warp_id)) continue;
    const unsigned latency = m_warp_named_barrier_release_latency[warp_id];
    if (latency != 0)
      m_pending_warp_releases.push_back(
          {latency, static_cast<int>(warp_id), BARRIER_WAIT_BAR_SYNC});
    else
      clear_warp_waiting(warp_id, BARRIER_WAIT_BAR_SYNC,
                         "named barrier release");
  }
}

// individual warp hits barrier
void barrier_set_t::warp_reaches_barrier(unsigned cta_id, unsigned warp_id,
                                         warp_inst_t *inst) {
  barrier_type bar_type = inst->bar_type;
  unsigned bar_id = inst->bar_id;
  unsigned bar_count = inst->bar_count;
  assert(bar_id != (unsigned)-1);
  cta_to_warp_t::iterator w = m_cta_to_warps.find(cta_id);

  if (w == m_cta_to_warps.end()) {  // cta is active
    printf(
        "ERROR ** cta_id %u not found in barrier set on cycle %llu+%llu...\n",
        cta_id, m_shader->get_gpu()->gpu_tot_sim_cycle,
        m_shader->get_gpu()->gpu_sim_cycle);
    dump();
    abort();
  }
  assert(w->second.test(warp_id) == true);  // warp is in cta

  const bool trace_barrier = GPTRACE_CORE(NAMED_BARRIER, m_shader->get_sid());
  auto count_key = std::make_pair(cta_id, bar_id);
  unsigned count_before = 0;
  auto count_it = m_bar_id_to_count.find(count_key);
  if (count_it != m_bar_id_to_count.end()) count_before = count_it->second;

  m_bar_id_to_warps[bar_id].set(warp_id);
  if (bar_count != (unsigned)-1) {
    m_bar_id_to_count[count_key] += m_warp_size;
  }
  if (bar_type == SYNC || bar_type == RED) {
    m_mbar_partial_wait[warp_id] = false;
    m_warp_at_barrier.set(warp_id);
    m_warp_barrier_type[warp_id] = BARRIER_WAIT_BAR_SYNC;
    m_warp_named_barrier_id[warp_id] = bar_id;
    // Remember the issuing instruction's model, including when another warp
    // exits and satisfies this barrier without an instruction of its own.
    m_warp_named_barrier_release_latency[warp_id] =
        inst->has_explicit_dependency_control()
            ? m_shader->get_config()->gpgpu_cta_barrier_release_latency
            : m_shader->get_config()->gpgpu_barrier_release_latency;
  }
  warp_set_t warps_in_cta = w->second;
  warp_set_t at_barrier = warps_in_cta & m_bar_id_to_warps[bar_id];
  warp_set_t active = warps_in_cta & m_warp_active;
  if (trace_barrier) {
    unsigned count_after = 0;
    auto after_it = m_bar_id_to_count.find(count_key);
    if (after_it != m_bar_id_to_count.end()) count_after = after_it->second;
    GPPRINTF_GPU_CORE(
        m_shader->get_gpu(), m_shader->get_sid(), NAMED_BARRIER,
        "CTA %u Warp %u %s bar_id=%u "
        "bar_count=%u count_before=%u count_after=%u at=%s active=%s "
        "wait=%s\n",
        cta_id, warp_id, Trace::named_barrier_type_name(bar_type), bar_id,
        bar_count, count_before, count_after, at_barrier.to_string().c_str(),
        active.to_string().c_str(),
        (bar_type == SYNC || bar_type == RED) ? "yes" : "no");
  }
  if (bar_count == (unsigned)-1) {
    if (at_barrier == active) {
      warp_set_t waiters = named_barrier_waiters(bar_id, at_barrier);
      if (trace_barrier) {
        GPPRINTF_GPU_CORE(
            m_shader->get_gpu(), m_shader->get_sid(), NAMED_BARRIER,
            "CTA %u release bar_id=%u "
            "reason=all_active at=%s active=%s waiters=%s\n",
            cta_id, bar_id, at_barrier.to_string().c_str(),
            active.to_string().c_str(), waiters.to_string().c_str());
      }
      // all warps have reached barrier, so release waiting warps...
      m_bar_id_to_warps[bar_id] &= ~at_barrier;
      release_named_barrier_waiters(waiters);
      m_bar_id_to_count.erase(count_key);
      if (bar_type == RED) {
        m_shader->broadcast_barrier_reduction(cta_id, bar_id, at_barrier);
      }
    }
  } else {
    // TODO: check on the hardware if the count should include warp that exited
    if (m_bar_id_to_count[count_key] >= bar_count) {
      warp_set_t waiters = named_barrier_waiters(bar_id, at_barrier);
      if (trace_barrier) {
        GPPRINTF_GPU_CORE(
            m_shader->get_gpu(), m_shader->get_sid(), NAMED_BARRIER,
            "CTA %u release bar_id=%u "
            "reason=count count=%u threshold=%u at=%s active=%s "
            "waiters=%s\n",
            cta_id, bar_id, m_bar_id_to_count[count_key], bar_count,
            at_barrier.to_string().c_str(), active.to_string().c_str(),
            waiters.to_string().c_str());
      }
      // required number of warps have reached barrier, so release waiting
      // warps...
      m_bar_id_to_warps[bar_id] &= ~at_barrier;
      release_named_barrier_waiters(waiters);
      m_bar_id_to_count.erase(count_key);
      if (bar_type == RED) {
        m_shader->broadcast_barrier_reduction(cta_id, bar_id, at_barrier);
      }
    }
  }
}

// warp reaches exit
void barrier_set_t::warp_exit(unsigned warp_id) {
  // caller needs to verify all threads in warp are done, e.g., by checking PDOM
  // stack to see it has only one entry during exit_impl()
  cancel_mbarrier_wait(warp_id, "mbarrier warp exit", true);
  m_warp_active.reset(warp_id);
  m_warp_named_barrier_id[warp_id] = (unsigned)-1;

  // test for barrier release
  cta_to_warp_t::iterator w = m_cta_to_warps.begin();
  for (; w != m_cta_to_warps.end(); ++w) {
    if (w->second.test(warp_id) == true) break;
  }
  warp_set_t warps_in_cta = w->second;
  warp_set_t active = warps_in_cta & m_warp_active;

  for (unsigned i = 0; i < m_max_barriers_per_cta; i++) {
    warp_set_t at_a_specific_barrier = warps_in_cta & m_bar_id_to_warps[i];
    if (at_a_specific_barrier == active) {
      warp_set_t waiters = named_barrier_waiters(i, at_a_specific_barrier);
      // all warps have reached barrier, so release waiting warps...
      m_bar_id_to_warps[i] &= ~at_a_specific_barrier;
      release_named_barrier_waiters(waiters);
      m_bar_id_to_count.erase(std::make_pair(w->first, i));
    }
  }
}

// assertions
bool barrier_set_t::warp_waiting_at_barrier(unsigned warp_id) const {
  return m_warp_at_barrier.test(warp_id);
}

barrier_wait_type_t barrier_set_t::get_warp_barrier_type(
    unsigned warp_id) const {
  return m_warp_barrier_type[warp_id];
}

void barrier_set_t::wait_cp_async_group(unsigned warp_id) {
  if (m_warp_at_barrier.test(warp_id)) {
    printf("GPGPU-Sim ERROR: warp %u reached cp.async wait while already "
           "waiting. warp_at_barrier=%s type=%d\n",
           warp_id, m_warp_at_barrier.to_string().c_str(),
           (int)m_warp_barrier_type[warp_id]);
    assert(false && "warp reached cp.async wait while already waiting");
  }
  m_warp_at_barrier.set(warp_id);
  m_warp_barrier_type[warp_id] = BARRIER_WAIT_CP_ASYNC_GROUP;
  m_warp_named_barrier_id[warp_id] = (unsigned)-1;
}

void barrier_set_t::wait_tcgen05_warp(unsigned warp_id) {
  assert(!m_warp_at_barrier.test(warp_id));
  m_warp_at_barrier.set(warp_id);
  m_warp_barrier_type[warp_id] = BARRIER_WAIT_TCGEN05;
  m_warp_named_barrier_id[warp_id] = (unsigned)-1;
}

void barrier_set_t::release_tcgen05_warp(unsigned warp_id) {
  clear_warp_waiting(warp_id, BARRIER_WAIT_TCGEN05, "TCGen05 wait release");
}

void barrier_set_t::release_cp_async_warp(unsigned warp_id) {
  unsigned release_latency =
      m_shader->get_config()->gpgpu_cp_async_wait_release_latency;
  if (release_latency > 0) {
    assert_warp_waiting(warp_id, BARRIER_WAIT_CP_ASYNC_GROUP,
                        "cp.async wait_group release");
    m_pending_warp_releases.push_back(
        {release_latency, static_cast<int>(warp_id),
         BARRIER_WAIT_CP_ASYNC_GROUP});
    return;
  }
  clear_warp_waiting(warp_id, BARRIER_WAIT_CP_ASYNC_GROUP,
                     "cp.async wait_group release");
}

void barrier_set_t::wait_cluster_barrier(unsigned warp_id) {
  assert(!m_warp_at_barrier.test(warp_id));
  m_warp_at_barrier.set(warp_id);
  m_warp_barrier_type[warp_id] = BARRIER_WAIT_CLUSTER;
  m_warp_named_barrier_id[warp_id] = (unsigned)-1;
}

void barrier_set_t::release_cluster_barrier(unsigned warp_id) {
  clear_warp_waiting(warp_id, BARRIER_WAIT_CLUSTER,
                     "cluster barrier release");
}

unsigned barrier_set_t::active_warps_in_cta(unsigned cta_id) const {
  auto it = m_cta_to_warps.find(cta_id);
  if (it == m_cta_to_warps.end()) return 0;
  return (it->second & m_warp_active).count();
}

void barrier_set_t::wait_wgmma_arrival(unsigned warp_id) {
  if (m_warp_at_barrier.test(warp_id)) {
    printf("GPGPU-Sim ERROR: warp %u reached a WGMMA rendezvous while "
           "already waiting. warp_at_barrier=%s type=%d\n",
           warp_id, m_warp_at_barrier.to_string().c_str(),
           (int)m_warp_barrier_type[warp_id]);
    assert(false && "warp reached WGMMA rendezvous while already waiting");
  }
  m_warp_at_barrier.set(warp_id);
  m_warp_barrier_type[warp_id] = BARRIER_WAIT_WGMMA_ARRIVAL;
  m_warp_named_barrier_id[warp_id] = (unsigned)-1;
}

void barrier_set_t::release_wgmma_arrival(unsigned warp_id) {
  clear_warp_waiting(warp_id, BARRIER_WAIT_WGMMA_ARRIVAL,
                     "WGMMA rendezvous release");
}

void barrier_set_t::dump() const {
  printf("barrier set information\n");
  printf("  m_max_cta_per_core = %u\n", m_max_cta_per_core);
  printf("  m_max_warps_per_core = %u\n", m_max_warps_per_core);
  printf(" m_max_barriers_per_cta =%u\n", m_max_barriers_per_cta);
  printf("  cta_to_warps:\n");

  cta_to_warp_t::const_iterator i;
  for (i = m_cta_to_warps.begin(); i != m_cta_to_warps.end(); i++) {
    unsigned cta_id = i->first;
    warp_set_t warps = i->second;
    printf("    cta_id %u : %s\n", cta_id, warps.to_string().c_str());
  }
  printf("  warp_active: %s\n", m_warp_active.to_string().c_str());
  printf("  warp_at_barrier: %s\n", m_warp_at_barrier.to_string().c_str());
  printf("  waiting_warp_types:");
  for (unsigned warp_id = 0; warp_id < m_max_warps_per_core; warp_id++) {
    if (m_warp_at_barrier.test(warp_id)) {
      printf(" {warp=%u,type=%s", warp_id,
             barrier_wait_type_name(m_warp_barrier_type[warp_id]));
      if (m_warp_barrier_type[warp_id] == BARRIER_WAIT_BAR_SYNC) {
        printf(",bar_id=%u", m_warp_named_barrier_id[warp_id]);
      }
      printf("}");
    }
  }
  printf("\n");
  printf("  pending_delayed_releases: %zu", m_pending_warp_releases.size());
  for (const auto &entry : m_pending_warp_releases) {
    printf(" {warp=%d, remaining=%u}", entry.warp_id, entry.remaining);
  }
  printf("\n");
  printf("  pending_mbarrier_waits: %zu", m_pending_mbarrier_waits.size());
  for (const auto &entry : m_pending_mbarrier_waits) {
    printf(" {warp=%u,dynamic=%u,next=%llu,lanes=[", entry.first,
           entry.second.dynamic_warp_id,
           (unsigned long long)entry.second.next_recheck_cycle);
    for (unsigned lane = 0; lane < m_warp_size; ++lane) {
      const auto &lane_wait = entry.second.lanes[lane];
      if (!lane_wait.active) continue;
      printf("%u:0x%llx/%u/%s@%llu,", lane,
             (unsigned long long)lane_wait.addr, (unsigned)lane_wait.parity,
             lane_wait.resolved ? (lane_wait.result ? "true" : "false")
                                : "pending",
             (unsigned long long)lane_wait.deadline_cycle);
    }
    printf("]}");
  }
  printf("\n");
  m_mbarrier_manager.dump();
  for (unsigned i = 0; i < m_max_barriers_per_cta; i++) {
    warp_set_t warps_reached_barrier;
    auto it = m_bar_id_to_warps.find(i);
    if (it != m_bar_id_to_warps.end())
      warps_reached_barrier = it->second;
    printf("  warp_at_barrier %u: %s\n", i,
           warps_reached_barrier.to_string().c_str());
  }
  printf("  named_barrier_counts:");
  for (const auto &entry : m_bar_id_to_count) {
    printf(" {cta=%u,id=%u,count=%u}", entry.first.first,
           entry.first.second, entry.second);
  }
  printf("\n");
  fflush(stdout);
}

namespace {
bool shared_fence_consumer(const warp_inst_t &inst) {
  return inst.is_load() || inst.is_store() || inst.isatomic() ||
         inst.op == ASYNC_COPY_OP || inst.op == TENSOR_MEMORY_ACCELERATOR_OP ||
         (inst.op == TENSOR_CORE_OP && !inst.tensor_register_only) ||
         inst.op == TENSOR_MAP_OP ||
         inst.op == BARRIER_OP || inst.op == MBARRIER_OP;
}
} // namespace

bool shader_core_ctx::shared_fence_issue_ready(unsigned warp_id,
                                               const warp_inst_t *inst) {
  if (!shared_fence_consumer(*inst)) return true;
  const auto mask = get_active_mask(warp_id, inst).to_ulong();
  const auto cycle = m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle;
  return m_shared_barrier_state[warp_id].fence_order.ready(
      mask, cycle, async_proxy_fence_ready(warp_id, cycle));
}

void shader_core_ctx::complete_shared_store(unsigned warp_id,
                                             const active_mask_t &mask) {
  auto &state = m_shared_barrier_state[warp_id];
  assert(state.pending_stores > 0);
  --state.pending_stores;
  state.stores_visible = std::max(
      state.stores_visible, m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle +
                                m_config->gpgpu_smem_store_visibility_latency);
  state.fence_order.complete_store(mask.to_ulong(), state.stores_visible);
}

bool shader_core_ctx::named_barrier_issue_ready(unsigned warp_id) const {
  const auto &state = m_shared_barrier_state[warp_id];
  // Preserve barrier order while ordinary instructions may resume before
  // a previous nonblocking arrive becomes visible.
  return state.pending_arrivals == 0 &&
         state.stores_ready(m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle);
}

bool shader_core_ctx::named_arrive_warp_ready(unsigned warp_id) const {
  return m_shared_barrier_state[warp_id].arrive_ready <=
         m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle;
}

void shader_core_ctx::issue_named_arrival(unsigned warp_id,
                                          const warp_inst_t &inst) {
  const auto now = m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle;
  auto &state = m_shared_barrier_state[warp_id];
  state.arrive_ready = now + m_config->gpgpu_named_barrier_arrive_latency;
  const unsigned cta_id = m_warp[warp_id]->get_cta_id();
  const unsigned delay =
      m_config->gpgpu_named_barrier_arrive_visibility_latency;
  if (delay == 0) {
    m_barriers.warp_reaches_barrier(cta_id, warp_id,
                                    const_cast<warp_inst_t *>(&inst));
    return;
  }
  m_named_arrivals.emplace(
      now + delay, named_arrival_event{cta_id, warp_id,
                                       m_warp[warp_id]->get_dynamic_warp_id(),
                                       inst.bar_id, inst.bar_count, inst.pc});
  ++state.pending_arrivals;
  // Retain resource lifetime until delivery without holding instruction issue.
  m_warp[warp_id]->inc_inst_in_pipeline();
}

void shader_core_ctx::process_named_arrivals(unsigned long long cycle) {
  while (!m_named_arrivals.empty() &&
         m_named_arrivals.begin()->first <= cycle) {
    const auto event = m_named_arrivals.begin()->second;
    m_named_arrivals.erase(m_named_arrivals.begin());
    auto &state = m_shared_barrier_state[event.warp_id];
    assert(state.pending_arrivals > 0);
    assert(m_warp[event.warp_id]->get_dynamic_warp_id() ==
           event.dynamic_warp_id);
    assert(m_warp[event.warp_id]->get_cta_id() == event.cta_id);
    warp_inst_t arrival;
    arrival.bar_type = ARRIVE;
    arrival.bar_id = event.bar_id;
    arrival.bar_count = event.bar_count;
    arrival.pc = event.pc;
    m_barriers.warp_reaches_barrier(event.cta_id, event.warp_id, &arrival);
    --state.pending_arrivals;
    m_warp[event.warp_id]->dec_inst_in_pipeline();
    if (state.pending_arrivals == 0 && m_warp[event.warp_id]->functional_done())
      warp_exit(event.warp_id);
  }
}

void shader_core_ctx::abandon_warp(unsigned warp_id) {
  shd_warp_t *warp = m_warp[warp_id];
  if (warp && !warp->hardware_done()) {
    warp->abandon();
    if (m_inst_fetch_buffer.m_valid &&
        m_inst_fetch_buffer.m_warp_id == warp_id)
      m_inst_fetch_buffer.m_valid = false;
    m_scoreboard->clearWarp(warp_id);
    ptx_thread_info **threads = get_thread_info();
    const unsigned base = warp_id * m_config->warp_size;
    // set_done alone leaves the functional CTA occupied. The next kernel
    // aborts when this SM slot is reused.
    for (unsigned lane = 0; lane < m_config->warp_size; ++lane) {
      ptx_thread_info *thread = threads[base + lane];
      if (!thread || thread->is_done())
        continue;
      thread->set_done();
      thread->registerExit();
    }
  }
  // Rule 2 clears the live mask before this call. Drop the phase too, or the
  // next CTA on this warp slot waits for a generation its peers never reach.
  if (m_cluster)
    m_cluster->cluster_barrier_warp_exit(m_config->sid_to_cid(m_sid),
                                         warp_id);
}

void shader_core_ctx::stop_warp_after_fatal(unsigned warp_id) {
  shd_warp_t *warp = m_warp[warp_id];
  if (warp && !warp->functional_done()) {
    warp->stop_issuing();
    // Leave the live mask before the phase erase rechecks waiters.
    m_barriers.warp_exit(warp_id);
    if (m_inst_fetch_buffer.m_valid && m_inst_fetch_buffer.m_warp_id == warp_id)
      m_inst_fetch_buffer.m_valid = false;
    ptx_thread_info **threads = get_thread_info();
    const unsigned base = warp_id * m_config->warp_size;
    for (unsigned lane = 0; lane < m_config->warp_size; ++lane) {
      ptx_thread_info *thread = threads[base + lane];
      if (!thread || thread->is_done()) continue;
      thread->set_done();
      thread->registerExit();
    }
  }
  if (m_cluster)
    m_cluster->cluster_barrier_warp_exit(m_config->sid_to_cid(m_sid),
                                         warp_id);
}

void shader_core_ctx::warp_exit(unsigned warp_id) {
  bool done = true;
  for (unsigned i = warp_id * get_config()->warp_size;
       i < (warp_id + 1) * get_config()->warp_size; i++) {

    if (m_thread[i] && !m_thread[i]->is_done()) done = false;
  }
  // An issued arrive must reach the barrier before the warp is removed from
  // its participants. Pending events also retain the warp's pipeline lifetime.
  if (done && m_shared_barrier_state[warp_id].pending_arrivals == 0) {
    m_barriers.warp_exit(warp_id);
    if (m_cluster)
      m_cluster->cluster_barrier_warp_exit(m_config->sid_to_cid(m_sid),
                                           warp_id);
  }
}

bool shader_core_ctx::check_if_non_released_reduction_barrier(
    warp_inst_t &inst) {
  unsigned warp_id = inst.warp_id();
  bool bar_red_op = (inst.op == BARRIER_OP) && (inst.bar_type == RED);
  bool non_released_barrier_reduction = false;
  bool warp_stucked_at_barrier = warp_waiting_at_barrier(warp_id);
  bool single_inst_in_pipeline =
      (m_warp[warp_id]->num_issued_inst_in_pipeline() == 1);
  non_released_barrier_reduction =
      single_inst_in_pipeline and warp_stucked_at_barrier and bar_red_op;
  printf("non_released_barrier_reduction=%u\n", non_released_barrier_reduction);
  return non_released_barrier_reduction;
}

bool shader_core_ctx::warp_waiting_at_barrier(unsigned warp_id) const {
  return m_barriers.warp_waiting_at_barrier(warp_id);
}

barrier_wait_type_t shader_core_ctx::get_warp_barrier_type(
    unsigned warp_id) const {
  return m_barriers.get_warp_barrier_type(warp_id);
}

bool shader_core_ctx::prior_memory_complete(unsigned warp_id) const {
  return !m_scoreboard->pendingWrites(warp_id) &&
         m_warp[warp_id]->stores_done() && !m_warp[warp_id]->get_n_atomic() &&
         m_shared_barrier_state[warp_id].stores_ready(m_gpu->gpu_tot_sim_cycle +
                                                      m_gpu->gpu_sim_cycle) &&
         (!m_cluster || !m_cluster->dsm_warp_busy(m_sid, warp_id));
}

bool shader_core_ctx::warp_waiting_at_mem_barrier(unsigned warp_id) {
  if (!m_warp[warp_id]->get_membar()) return false;
  if (!m_scoreboard->pendingWrites(warp_id) &&
      !m_warp[warp_id]->get_n_atomic() && m_warp[warp_id]->stores_done() &&
      (!m_cluster || !m_cluster->dsm_warp_busy(m_sid, warp_id))) {
    m_warp[warp_id]->clear_membar();
    if (m_gpu->get_config().flush_l1()) {
      // Mahmoud fixed this on Nov 2019
      // Invalidate L1 cache
      // Based on Nvidia Doc, at MEM barrier, we have to
      //(1) wait for all pending writes till they are acked
      //(2) invalidate L1 cache to ensure coherence and avoid reading stall data
      cache_invalidate();
      // TO DO: you need to stall the SM for 5k cycles.
    }
    return false;
  }
  return true;
}

void shader_core_ctx::set_max_cta(const kernel_info_t &kernel) {
  // calculate the max cta count and cta size for local memory address mapping
  kernel_max_cta_per_shader = m_config->max_cta(kernel);
  unsigned int gpu_cta_size = kernel.threads_per_cta();
  kernel_padded_threads_per_cta =
      (gpu_cta_size % m_config->warp_size)
          ? m_config->warp_size * ((gpu_cta_size / m_config->warp_size) + 1)
          : gpu_cta_size;
}

void shader_core_ctx::decrement_atomic_count(unsigned wid, unsigned n,
                                             bool async) {
  assert(m_warp[wid]->get_n_atomic() >= n);
  m_warp[wid]->dec_n_atomic(n, async);
}

void shader_core_ctx::broadcast_barrier_reduction(unsigned cta_id,
                                                  unsigned bar_id,
                                                  warp_set_t warps) {
  for (unsigned i = 0; i < m_config->max_warps_per_shader; i++) {
    if (warps.test(i)) {
      const warp_inst_t *inst =
          m_warp[i]->restore_info_of_last_inst_at_barrier();
      const_cast<warp_inst_t *>(inst)->broadcast_barrier_reduction(
          inst->get_active_mask());
    }
  }
  // All waiting lanes have consumed this generation before a new one begins.
  reset_reduction(cta_id, bar_id);
}

bool shader_core_ctx::tma_response_buffer_full() const {
  return m_tma->response_buffer_full();
}

void shader_core_ctx::accept_tma_response(mem_fetch *mf) {
  m_tma->fill(mf);
}

bool shader_core_ctx::fetch_unit_response_buffer_full() const { return false; }

void shader_core_ctx::accept_fetch_response(mem_fetch *mf) {
  mf->set_status(IN_SHADER_FETCHED,
                 m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
  m_L1I->fill(mf, m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
  // Sector fills consume mf. Inspect the completed original requests instead.
  if (get_not_completed() == 0) {
    while (m_L1I->access_ready() &&
           m_L1I->peek_next_access()->is_instruction_prefetch()) {
      mem_fetch *ready = m_L1I->next_access();
      m_instruction_prefetcher->fill(ready);
      delete ready;
    }
  }
}

bool shader_core_ctx::ldst_unit_response_buffer_full() const {
  return m_ldst_unit->response_buffer_full();
}

void shader_core_ctx::accept_ldst_unit_response(mem_fetch *mf) {
  m_ldst_unit->fill(mf);
}

void shader_core_ctx::accumulate_ldst_transport_stats(
    memory_transport_service_stats &ldst_request,
    memory_transport_service_stats &ldst_response) const {
  m_ldst_unit->accumulate_memory_transport_stats(ldst_request, ldst_response);
}

void shader_core_ctx::store_ack(class mem_fetch *mf) {
  assert(mf->get_type() == WRITE_ACK ||
         ((m_config->gpgpu_perfect_mem || m_memory_config->SST_mode) &&
          mf->get_is_write()));
  unsigned warp_id = mf->get_wid();
  m_warp[warp_id]->dec_store_req();
}

void shader_core_ctx::print_cache_stats(FILE *fp, unsigned &dl1_accesses,
                                        unsigned &dl1_misses) {
  m_ldst_unit->print_cache_stats(fp, dl1_accesses, dl1_misses);
}

void shader_core_ctx::get_cache_stats(cache_stats &cs) {
  // Adds stats from each cache to 'cs'
  cs += m_L1I->get_stats();          // Get L1I stats
  m_ldst_unit->get_cache_stats(cs);  // Get L1D, L1C, L1T stats
}

void shader_core_ctx::get_L1I_sub_stats(struct cache_sub_stats &css) const {
  if (m_L1I) m_L1I->get_sub_stats(css);
}
void shader_core_ctx::get_instruction_prefetch_stats(
    flash_gpgpu_sim::instruction_stream_buffer_stats &stats) const {
  if (m_instruction_prefetcher) stats += m_instruction_prefetcher->stats();
}
void shader_core_ctx::get_L1D_sub_stats(struct cache_sub_stats &css) const {
  m_ldst_unit->get_L1D_sub_stats(css);
}
void shader_core_ctx::get_L1C_sub_stats(struct cache_sub_stats &css) const {
  m_ldst_unit->get_L1C_sub_stats(css);
}
void shader_core_ctx::get_L1T_sub_stats(struct cache_sub_stats &css) const {
  m_ldst_unit->get_L1T_sub_stats(css);
}

void shader_core_ctx::get_icnt_power_stats(long &n_simt_to_mem,
                                           long &n_mem_to_simt) const {
  n_simt_to_mem += m_stats->n_simt_to_mem[m_sid];
  n_mem_to_simt += m_stats->n_mem_to_simt[m_sid];
}

kernel_info_t *shd_warp_t::get_kernel_info() const {
  return m_shader->get_kernel_info();
}

bool shd_warp_t::functional_done() const {
  return get_n_completed() == m_warp_size;
}

bool shd_warp_t::hardware_done() const {
  return functional_done() && stores_done() && !inst_in_pipeline() &&
         !m_n_atomic;
}

bool shd_warp_t::waiting() {
  if (functional_done()) {
    // waiting to be initialized with a kernel
    return true;
  } else if (!m_shader->named_arrive_warp_ready(m_warp_id)) {
    return true;
  } else if (m_shader->warp_waiting_at_barrier(m_warp_id)) {
    // waiting for other warps in CTA to reach barrier
    return true;
  } else if (m_shader->warp_waiting_at_mem_barrier(m_warp_id)) {
    // waiting for memory barrier
    return true;
  } else if (blocking_atomics() > 0) {
    // waiting for atomic operation to complete at memory:
    // this stall is not required for accurate timing model, but rather we
    // stall here since if a call/return instruction occurs in the meantime
    // the functional execution of the atomic when it hits DRAM can cause
    // the wrong register to be read.
    return true;
  } else if (m_waiting_ldgsts) {  // Waiting for LDGSTS to finish
    return true;
  }
  return false;
}

void shd_warp_t::print(FILE *fout) const {
  if (!done_exit()) {
    fprintf(fout,
            "w%02u npc: 0x%04llx, done:%c%c%c%c:%2u i:%u s:%u a:%u (done: ",
            m_warp_id, m_next_pc, (functional_done() ? 'f' : ' '),
            (stores_done() ? 's' : ' '), (inst_in_pipeline() ? ' ' : 'i'),
            (done_exit() ? 'e' : ' '), n_completed, m_inst_in_pipeline,
            m_stores_outstanding, m_n_atomic);
    for (unsigned i = m_warp_id * m_warp_size;
         i < (m_warp_id + 1) * m_warp_size; i++) {
      if (m_shader->ptx_thread_done(i))
        fprintf(fout, "1");
      else
        fprintf(fout, "0");
      if ((((i + 1) % 4) == 0) && (i + 1) < (m_warp_id + 1) * m_warp_size)
        fprintf(fout, ",");
    }
    fprintf(fout, ") ");
    fprintf(fout, " active=%s", m_active_threads.to_string().c_str());
    fprintf(fout, " last fetched @ %5llu", m_last_fetch);
    if (m_imiss_pending) fprintf(fout, " i-miss pending");
    fprintf(fout, "\n");
  }
}

void shd_warp_t::print_ibuffer(FILE *fout) const {
  fprintf(fout, "  ibuffer[%2u] : ", m_warp_id);
  for (unsigned i = 0; i < IBUFFER_SIZE; i++) {
    const inst_t *inst = m_ibuffer[i].m_inst;
    if (inst)
      inst->print_insn(fout);
    else if (m_ibuffer[i].m_valid)
      fprintf(fout, " <invalid instruction> ");
    else
      fprintf(fout, " <empty> ");
  }
  fprintf(fout, "\n");
}

void opndcoll_rfu_t::add_cu_set(unsigned set_id, unsigned num_cu,
                                unsigned num_dispatch) {
  m_cus[set_id].reserve(num_cu);  // this is necessary to stop pointers in m_cu
                                  // from being invalid do to a resize;
  for (unsigned i = 0; i < num_cu; i++) {
    m_cus[set_id].push_back(collector_unit_t());
    m_cu.push_back(&m_cus[set_id].back());
  }
  // for now each collector set gets dedicated dispatch units.
  for (unsigned i = 0; i < num_dispatch; i++) {
    m_dispatch_units.push_back(dispatch_unit_t(&m_cus[set_id]));
  }
}

void opndcoll_rfu_t::add_port(port_vector_t &input, port_vector_t &output,
                              uint_vector_t cu_sets) {
  m_in_ports.push_back(input_port_t(input, output, cu_sets));
}

void opndcoll_rfu_t::init(unsigned num_banks, shader_core_ctx *shader) {
  m_shader = shader;
  m_arbiter.init(m_cu.size(), num_banks);
  m_num_banks = num_banks;
  m_warp_size = shader->get_config()->warp_size;

  sub_core_model = shader->get_config()->sub_core_model;
  m_num_warp_scheds = shader->get_config()->gpgpu_num_sched_per_core;
  if (sub_core_model) {
    assert(num_banks % shader->get_config()->gpgpu_num_sched_per_core == 0);
    assert(m_num_warp_scheds <= m_cu.size() &&
           m_cu.size() % m_num_warp_scheds == 0);
  }
  m_num_banks_per_sched =
      num_banks / shader->get_config()->gpgpu_num_sched_per_core;

  init_collector_units(shader->get_config());
  for (unsigned j = 0; j < m_dispatch_units.size(); j++) {
    m_dispatch_units[j].init(sub_core_model, m_num_warp_scheds);
  }
  m_initialized = true;
}

// Allocation and dispatch partition each collector SET independently. Keep
// initialization consistent even when generic and specialized sets differ in
// size; the flattened vector defines arbiter IDs, not scheduler ownership.
void opndcoll_rfu_t::init_collector_units(const core_config *config) {
  for (auto &entry : m_cus) {
    auto &set = entry.second;
    if (set.empty()) continue;
    assert(!sub_core_model ||
           (m_num_warp_scheds && set.size() % m_num_warp_scheds == 0 &&
            set.size() >= m_num_warp_scheds));
    const unsigned per_scheduler = sub_core_model
        ? set.size() / m_num_warp_scheds : set.size();
    for (unsigned local = 0; local < set.size(); ++local) {
      const auto global = std::find(m_cu.begin(), m_cu.end(), &set[local]);
      assert(global != m_cu.end());
      set[local].init(global - m_cu.begin(), m_num_banks, config, this,
                      sub_core_model, sub_core_model ? local / per_scheduler : 0,
                      m_num_banks_per_sched);
    }
  }
}

unsigned register_bank(int regnum, int wid, unsigned num_banks,
                       bool sub_core_model, unsigned banks_per_sched,
                       unsigned sched_id) {
  int bank = regnum;
  bank += wid;
  if (sub_core_model) {
    unsigned bank_num = (bank % banks_per_sched) + (sched_id * banks_per_sched);
    assert(bank_num < num_banks);
    return bank_num;
  } else
    return bank % num_banks;
}

bool opndcoll_rfu_t::writeback(warp_inst_t &inst) {
  assert(!inst.empty());

  std::list<unsigned> regs = m_shader->get_regs_written(inst);
  for (unsigned op = 0; op < MAX_REG_OPERANDS; op++) {
    int reg_num = inst.arch_reg.dst[op];  // this math needs to match that used
                                          // in function_info::ptx_decode_inst
    if (reg_num >= 0) {                   // valid register
      unsigned bank =
          register_bank(reg_num, inst.warp_id(), m_num_banks, sub_core_model,
                        m_num_banks_per_sched, inst.get_schd_id());
      if (m_arbiter.bank_idle(bank)) {
        m_arbiter.allocate_bank_for_write(
            bank, op_t(&inst, reg_num, m_num_banks, sub_core_model,
                       m_num_banks_per_sched, inst.get_schd_id()));
        inst.arch_reg.dst[op] = -1;
      } else {
        return false;
      }
    }
  }
  for (unsigned i = 0; i < (unsigned)regs.size(); i++) {
    if (m_shader->get_config()->gpgpu_clock_gated_reg_file) {
      unsigned active_count = 0;
      for (unsigned i = 0; i < m_shader->get_config()->warp_size;
           i = i + m_shader->get_config()->n_regfile_gating_group) {
        for (unsigned j = 0; j < m_shader->get_config()->n_regfile_gating_group;
             j++) {
          if (inst.get_active_mask().test(i + j)) {
            active_count += m_shader->get_config()->n_regfile_gating_group;
            break;
          }
        }
      }
      m_shader->incregfile_writes(active_count);
    } else {
      m_shader->incregfile_writes(
          m_shader->get_config()->warp_size);  // inst.active_count());
    }
  }
  return true;
}

void opndcoll_rfu_t::dispatch_ready_cu() {
  for (unsigned p = 0; p < m_dispatch_units.size(); ++p) {
    dispatch_unit_t &du = m_dispatch_units[p];
    collector_unit_t *cu = du.find_ready();
    if (cu) {
      for (unsigned i = 0; i < (cu->get_num_operands() - cu->get_num_regs());
           i++) {
        if (m_shader->get_config()->gpgpu_clock_gated_reg_file) {
          unsigned active_count = 0;
          for (unsigned i = 0; i < m_shader->get_config()->warp_size;
               i = i + m_shader->get_config()->n_regfile_gating_group) {
            for (unsigned j = 0;
                 j < m_shader->get_config()->n_regfile_gating_group; j++) {
              if (cu->get_active_mask().test(i + j)) {
                active_count += m_shader->get_config()->n_regfile_gating_group;
                break;
              }
            }
          }
          m_shader->incnon_rf_operands(active_count);
        } else {
          m_shader->incnon_rf_operands(
              m_shader->get_config()->warp_size);  // cu->get_active_count());
        }
      }
      cu->dispatch();
    }
  }
}

void opndcoll_rfu_t::allocate_cu(unsigned port_num) {
  input_port_t &inp = m_in_ports[port_num];
  for (unsigned i = 0; i < inp.m_in.size(); i++) {
    if (sub_core_model) {
      // Collectors belong to individual schedulers. A full collector slice
      // must not block another scheduler's ready instruction at this port.
      collector_unit_t *selected_cu = NULL;
      warp_inst_t **selected_inst = NULL;
      for (unsigned j = 0; j < inp.m_cu_sets.size(); ++j) {
        std::vector<collector_unit_t> &cu_set = m_cus[inp.m_cu_sets[j]];
        assert(cu_set.size() % m_num_warp_scheds == 0 &&
               cu_set.size() >= m_num_warp_scheds);
        const unsigned cus_per_sched = cu_set.size() / m_num_warp_scheds;
        for (unsigned sid = 0; sid < m_num_warp_scheds; ++sid) {
          warp_inst_t **candidate = inp.m_in[i]->get_ready(true, sid);
          if (candidate == NULL || (*candidate)->empty()) continue;

          collector_unit_t *available_cu = NULL;
          for (unsigned k = sid * cus_per_sched;
               k < (sid + 1) * cus_per_sched; ++k) {
            if (cu_set[k].is_free()) {
              available_cu = &cu_set[k];
              break;
            }
          }
          if (available_cu != NULL &&
              (selected_inst == NULL ||
               (*candidate)->get_uid() < (*selected_inst)->get_uid())) {
            selected_cu = available_cu;
            selected_inst = candidate;
          }
        }
        // Keep the input port's collector-set preference unchanged.
        if (selected_cu != NULL) break;
      }
      if (selected_cu != NULL) {
        const bool allocated = selected_cu->allocate(inp.m_in[i], inp.m_out[i]);
        assert(allocated);
        m_arbiter.add_read_requests(selected_cu);
      }
      continue;
    }
    if ((*inp.m_in[i]).has_ready()) {
      // find a free cu
      for (unsigned j = 0; j < inp.m_cu_sets.size(); j++) {
        std::vector<collector_unit_t> &cu_set = m_cus[inp.m_cu_sets[j]];
        bool allocated = false;
        unsigned cuLowerBound = 0;
        unsigned cuUpperBound = cu_set.size();
        for (unsigned k = cuLowerBound; k < cuUpperBound; k++) {
          if (cu_set[k].is_free()) {
            collector_unit_t *cu = &cu_set[k];
            allocated = cu->allocate(inp.m_in[i], inp.m_out[i]);
            m_arbiter.add_read_requests(cu);
            break;
          }
        }
        if (allocated) {
          break;  // cu has been allocated, no need to search more.
        }
      }
    }
  }
}

void opndcoll_rfu_t::begin_cycle() {
  m_rf_read_bytes_remaining =
      m_shader->get_config()->gpgpu_reg_file_read_bytes_per_cycle;
}

unsigned opndcoll_rfu_t::rf_read_budget_remaining() const {
  const unsigned read_limit =
      m_shader->get_config()->gpgpu_reg_file_read_bytes_per_cycle;
  if (read_limit == 0)
    return static_cast<unsigned>(-1);
  return m_rf_read_bytes_remaining;
}

unsigned opndcoll_rfu_t::consume_rf_read_budget(unsigned bytes) {
  if (bytes == 0)
    return 0;

  const unsigned read_limit =
      m_shader->get_config()->gpgpu_reg_file_read_bytes_per_cycle;
  if (read_limit == 0)
    return bytes;

  const unsigned consumed = std::min(bytes, m_rf_read_bytes_remaining);
  m_rf_read_bytes_remaining -= consumed;
  return consumed;
}

void opndcoll_rfu_t::allocate_reads() {
  // process read requests that do not have conflicts
  unsigned max_grants = static_cast<unsigned>(-1);
  const unsigned read_limit =
      m_shader->get_config()->gpgpu_reg_file_read_bytes_per_cycle;
  const unsigned bytes_per_operand =
      m_shader->get_config()->warp_size * sizeof(unsigned);
  if (read_limit > 0) {
    max_grants = m_rf_read_bytes_remaining / bytes_per_operand;
    if (max_grants == 0) return;
  }

  std::list<op_t> allocated = m_arbiter.allocate_reads(max_grants);
  std::map<unsigned, op_t> read_ops;
  for (std::list<op_t>::iterator r = allocated.begin(); r != allocated.end();
       r++) {
    const op_t &rr = *r;
    unsigned reg = rr.get_reg();
    unsigned wid = rr.get_wid();
    unsigned bank = register_bank(reg, wid, m_num_banks, sub_core_model,
                                  m_num_banks_per_sched, rr.get_sid());
    m_arbiter.allocate_for_read(bank, rr);
    read_ops[bank] = rr;
  }
  std::map<unsigned, op_t>::iterator r;
  for (r = read_ops.begin(); r != read_ops.end(); ++r) {
    op_t &op = r->second;
    unsigned cu = op.get_oc_id();
    unsigned operand = op.get_operand();
    m_cu[cu]->collect_operand(operand);
    if (m_cu[cu]->operands_ready()) {
      const warp_inst_t &inst = m_cu[cu]->get_warp_inst();
      issue_trace_log(m_shader, inst.get_schd_id(), inst.warp_id(),
                      inst.dynamic_warp_id(), &inst, "OPERANDS_COLLECTED", "-");
    }
    if (read_limit > 0) {
      assert(m_rf_read_bytes_remaining >= bytes_per_operand);
      m_rf_read_bytes_remaining -= bytes_per_operand;
    }
    if (m_shader->get_config()->gpgpu_clock_gated_reg_file) {
      unsigned active_count = 0;
      for (unsigned i = 0; i < m_shader->get_config()->warp_size;
           i = i + m_shader->get_config()->n_regfile_gating_group) {
        for (unsigned j = 0; j < m_shader->get_config()->n_regfile_gating_group;
             j++) {
          if (op.get_active_mask().test(i + j)) {
            active_count += m_shader->get_config()->n_regfile_gating_group;
            break;
          }
        }
      }
      m_shader->incregfile_reads(active_count);
    } else {
      m_shader->incregfile_reads(
          m_shader->get_config()->warp_size);  // op.get_active_count());
    }
  }
}

bool opndcoll_rfu_t::collector_unit_t::ready() const {
  return (!m_free) && m_not_ready.none() &&
         (*m_output_register).has_free(m_sub_core_model, m_reg_id);
}

void opndcoll_rfu_t::collector_unit_t::dump(
    FILE *fp, const shader_core_ctx *shader) const {
  if (m_free) {
    fprintf(fp, "    <free>\n");
  } else {
    m_warp->print(fp);
    for (unsigned i = 0; i < MAX_REG_OPERANDS * 2; i++) {
      if (m_not_ready.test(i)) {
        std::string r = m_src_op[i].get_reg_string();
        fprintf(fp, "    '%s' not ready\n", r.c_str());
      }
    }
  }
}

void opndcoll_rfu_t::collector_unit_t::init(unsigned n, unsigned num_banks,
                                            const core_config *config,
                                            opndcoll_rfu_t *rfu,
                                            bool sub_core_model,
                                            unsigned reg_id,
                                            unsigned banks_per_sched) {
  m_rfu = rfu;
  m_cuid = n;
  m_num_banks = num_banks;
  assert(m_warp == NULL);
  m_warp = new warp_inst_t(config);
  m_sub_core_model = sub_core_model;
  m_reg_id = reg_id;
  m_num_banks_per_sched = banks_per_sched;
}

bool opndcoll_rfu_t::collector_unit_t::allocate(register_set *pipeline_reg_set,
                                                register_set *output_reg_set) {
  assert(m_free);
  assert(m_not_ready.none());
  m_free = false;
  m_output_register = output_reg_set;
  warp_inst_t **pipeline_reg =
      pipeline_reg_set->get_ready(m_sub_core_model, m_reg_id);
  if ((pipeline_reg) and !((*pipeline_reg)->empty())) {
    assert(!m_sub_core_model || (*pipeline_reg)->get_schd_id() == m_reg_id);
    m_warp_id = (*pipeline_reg)->warp_id();
    std::vector<int> prev_regs;  // remove duplicate regs within same instr
    for (unsigned op = 0; op < MAX_REG_OPERANDS; op++) {
      int reg_num =
          (*pipeline_reg)
              ->arch_reg.src[op];  // this math needs to match that used in
                                   // function_info::ptx_decode_inst
      bool new_reg = true;
      for (auto r : prev_regs) {
        if (r == reg_num) new_reg = false;
      }
      if (reg_num >= 0 && new_reg) {  // valid register
        prev_regs.push_back(reg_num);
        m_src_op[op] =
            op_t(this, op, reg_num, m_num_banks, m_sub_core_model,
                 m_num_banks_per_sched, (*pipeline_reg)->get_schd_id());
        m_not_ready.set(op);
      } else
        m_src_op[op] = op_t();
    }
    pipeline_reg_set->move_out_to(m_sub_core_model, m_reg_id, m_warp);
    return true;
  }
  return false;
}

void opndcoll_rfu_t::collector_unit_t::dispatch() {
  assert(m_not_ready.none());
  if (m_warp->is_wgmma_warpgroup() && m_warp->op == TENSOR_CORE_OP) {
    auto *shader = m_rfu->shader_core();
    flash_gpgpu_sim::trace_wgmma_lifecycle(
        "OC_DISPATCH", m_warp->get_uid(), shader->get_sid(),
        shader->get_gpu()->gpu_sim_cycle + shader->get_gpu()->gpu_tot_sim_cycle);
  }
  m_rfu->shader_core()->warp_inst_operands_read(*m_warp);
  m_output_register->move_in(m_sub_core_model, m_reg_id, m_warp);
  m_free = true;
  m_output_register = NULL;
  for (unsigned i = 0; i < MAX_REG_OPERANDS * 2; i++) m_src_op[i].reset();
}

void exec_simt_core_cluster::create_shader_core_ctx() {
  // Only enabled local SMs get a shader_core_ctx. PG'd CPC slots do not.
  const unsigned n = num_cores();
  m_core = new shader_core_ctx *[n];
  for (unsigned i = 0; i < n; i++) {
    unsigned sid = m_config->cid_to_sid(i, m_cluster_id);
    m_core[i] = new exec_shader_core_ctx(m_gpu, this, sid, m_cluster_id,
                                         m_config, m_mem_config, m_stats);
    m_core_sim_order.push_back(i);
  }
}

simt_core_cluster::simt_core_cluster(class gpgpu_sim *gpu, unsigned cluster_id,
                                     const shader_core_config *config,
                                     const memory_config *mem_config,
                                     shader_core_stats *stats,
                                     class memory_stats_manager_t *mstats) {
  m_config = config;
  m_cluster_id = cluster_id;
  m_cta_issue_next_core = num_cores() - 1;  // first launch uses hw cta 0
  m_next_tb_cluster_group_id = 0;
  m_pending_issue_cluster_group = (unsigned)-1;
  m_pending_issue_group_size = 0;
  m_gpu = gpu;
#ifdef FLASH_GPGPU_SIM_OMP
  m_stats = new shader_core_stats(config);
  m_aggregate_stats = stats;
#else
  m_stats = stats;
#endif
  m_mem_stats = mstats;
  m_mem_config = mem_config;
  m_response_ingress_budgets.resize(m_config->n_simt_cores_per_cluster);
  m_response_dispatch_budgets.resize(m_config->n_simt_cores_per_cluster);
  m_response_ingress_stats.resize(m_config->n_simt_cores_per_cluster);
  m_response_dispatch_stats.resize(m_config->n_simt_cores_per_cluster);
  m_response_tick_state.resize(m_config->n_simt_cores_per_cluster);
  m_response_fifo.init(num_cores(), m_config->n_simt_ejection_buffer_size);
  dsm_fabric_config_t fcfg;
  fcfg.cpcs = config->dsm_cpcs_per_gpc;
  fcfg.lanes_per_cpc = config->gpgpu_dsm_lanes_per_cpc;
  fcfg.gx_planes = config->gpgpu_dsm_gx_planes;
  fcfg.flit_payload_bytes = config->gpgpu_dsm_flit_payload_bytes;
  fcfg.shaper_period = config->gpgpu_dsm_shaper_period;
  fcfg.request_vc_flits = config->gpgpu_dsm_request_vc_flits;
  fcfg.response_vc_flits = config->gpgpu_dsm_response_vc_flits;
  fcfg.ejection_vc_flits = config->gpgpu_dsm_ejection_vc_flits;
  fcfg.route_seed = config->gpgpu_dsm_route_seed;
  fcfg.shaper = config->gpgpu_dsm_shaper;
  fcfg.shaper_index = config->gpgpu_dsm_shaper_index;
  fcfg.vc_arbiter = config->gpgpu_dsm_vc_arbiter;
  fcfg.base_latency_cycles = config->gpgpu_dsm_base_latency_cycles;
  fcfg.store_visibility_latency_cycles =
      config->gpgpu_dsm_store_visibility_latency_cycles;
  m_dsm_fabric = std::make_unique<dsm_fabric_t>(config->m_topology, cluster_id,
                                                fcfg);
  dsm_endpoint_config_t ecfg;
  ecfg.max_outstanding_per_sm = config->gpgpu_dsm_max_outstanding_per_sm;
  ecfg.ack_coalesce_threshold = config->gpgpu_dsm_ack_coalesce_threshold;
  ecfg.ack_timeout_cycles = config->gpgpu_dsm_ack_timeout_cycles;
  m_dsm_endpoint = std::make_unique<dsm_endpoint_protocol_t>(m_dsm_fabric.get(),
                                                             ecfg);
  m_dsm_endpoint->set_sram(
      this,
      [](void *ctx, unsigned local_sm, unsigned cta, uint64_t addr,
         uint8_t *bytes, unsigned n) {
        auto *cl = static_cast<simt_core_cluster *>(ctx);
        if (local_sm >= cl->num_cores() || !bytes || !n) return;
        auto *core = cl->get_core(local_sm);
        if (!core || !core->is_cta_slot_active(cta)) return;
        memory_space *smem = core->get_cta_smem(cta);
        if (smem) smem->write((mem_addr_t)addr, n, bytes, nullptr, nullptr);
      },
      [](void *ctx, unsigned local_sm, unsigned cta, uint64_t addr,
         uint8_t *bytes, unsigned n) {
        auto *cl = static_cast<simt_core_cluster *>(ctx);
        if (local_sm >= cl->num_cores() || !bytes || !n) return;
        auto *core = cl->get_core(local_sm);
        if (!core || !core->is_cta_slot_active(cta)) return;
        memory_space *smem = core->get_cta_smem(cta);
        if (smem) smem->read((mem_addr_t)addr, n, bytes);
      });
  m_dsm_endpoint->set_sram_flow(
      this,
      [](void *ctx, unsigned local_sm, unsigned bytes) {
        auto *cl = static_cast<simt_core_cluster *>(ctx);
        if (local_sm >= cl->num_cores()) return;
        auto *core = cl->get_core(local_sm);
        if (core)
          core->smem_service().expose(shared_memory_service_t::DSM, bytes);
      },
      [](void *ctx, unsigned local_sm, unsigned bytes) -> unsigned {
        auto *cl = static_cast<simt_core_cluster *>(ctx);
        if (local_sm >= cl->num_cores()) return 0;
        auto *core = cl->get_core(local_sm);
        if (!core) return 0;
        return core->smem_service().take(shared_memory_service_t::DSM, bytes);
      });
  m_dsm_endpoint->set_on_tx_done(this, [](void *ctx, unsigned txid) {
    static_cast<simt_core_cluster *>(ctx)->dsm_on_tx_done(txid);
  });
  m_dsm_endpoint->set_on_load_data(
      this, [](void *ctx, unsigned txid, const uint8_t *p, unsigned n) {
        static_cast<simt_core_cluster *>(ctx)->dsm_on_load_data(txid, p, n);
      });
  m_dsm_endpoint->set_on_tma_mbar(
      this, [](void *ctx, unsigned local_sm, unsigned cta, unsigned mbar_addr,
               unsigned mbar_bytes) {
        static_cast<simt_core_cluster *>(ctx)->dsm_on_tma_mbar(
            local_sm, cta, mbar_addr, mbar_bytes);
      });
  m_dsm_endpoint->set_on_mbar(
      this,
      [](void *ctx, unsigned local_sm, unsigned cta, unsigned src,
         unsigned mbar_addr, unsigned op, unsigned count, unsigned req_cta,
         unsigned req_warp, int parity) {
        return static_cast<simt_core_cluster *>(ctx)->dsm_on_mbar_req(
            local_sm, cta, src, mbar_addr, op, count, req_cta, req_warp,
            parity);
      },
      [](void *ctx, unsigned local_sm, unsigned req_warp) {
        static_cast<simt_core_cluster *>(ctx)->dsm_on_mbar_done(local_sm,
                                                               req_warp);
      });
}

void simt_core_cluster::aggregate_stats() {
#ifdef FLASH_GPGPU_SIM_OMP
  auto sm_lhs = m_config->cid_to_sid(0, m_cluster_id);
  auto sm_rhs = m_config->cid_to_sid(num_cores(),
                                      m_cluster_id);
  m_aggregate_stats->aggregate(*m_stats, sm_lhs, sm_rhs);
#endif
}

void shader_core_ctx::smem_cycle() {
  m_smem.cycle();
  m_tc_shared_ports.reset();
  if (m_config->gpgpu_tcgen05_shared_operand_model) {
    const auto bytes = m_tc_shared_calendar.take(m_gpu->gpu_tot_sim_cycle +
                                                 m_gpu->gpu_sim_cycle);
    m_stats->tcgen05_shared_read_bytes += bytes[0] + bytes[1];
    m_stats->tcgen05_shared_read_cycles += bool(bytes[0] || bytes[1]);
    const bool ok = m_tc_shared_ports.consume(
        flash_gpgpu_sim::shared_bandwidth_t::TC, false, bytes,
        m_config->tcgen05_shared_bytes_per_cycle,
        m_config->tcgen05_shared_bank_bytes_per_cycle);
    assert(ok);
  }
  if (m_config->gpgpu_shared_region_write_model) {
    const auto bytes = m_tma_shared_write_calendar.take(
        m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle);
    m_stats->tma_shared_write_bytes += bytes[0] + bytes[1];
    const bool ok = m_tc_shared_ports.consume(
        flash_gpgpu_sim::shared_bandwidth_t::TMA, true, bytes,
        m_config->gpgpu_shmem_bytes_per_cycle,
        m_config->tcgen05_shared_bank_bytes_per_cycle);
    assert(ok);
  }
}
uint64_t shader_core_ctx::reserve_tma_shared_write(
    uint64_t start, flash_gpgpu_sim::shared_bandwidth_t::bytes_t bytes) {
  return m_tma_shared_write_calendar.reserve(
      start, bytes, m_config->gpgpu_shmem_bytes_per_cycle,
      m_config->tcgen05_shared_bank_bytes_per_cycle);
}
unsigned shader_core_ctx::consume_region_shared_write(unsigned half,
                                                       unsigned bytes) {
  using budget = flash_gpgpu_sim::shared_bandwidth_t;
  const unsigned path_cap = m_config->gpgpu_shmem_bytes_per_cycle;
  const unsigned bank_cap = m_config->tcgen05_shared_bank_bytes_per_cycle;
  const unsigned grant = m_tc_shared_ports.consume_up_to(
      budget::LSU, true, half, bytes, path_cap, bank_cap);
  m_stats->lsu_shared_write_denied_bytes += bytes - grant;
  return grant;
}
unsigned shader_core_ctx::consume_tc_shared_read(unsigned half,
                                                 unsigned bytes) {
  using budget = flash_gpgpu_sim::shared_bandwidth_t;
  const unsigned path_cap = m_config->gpgpu_shmem_bytes_per_cycle;
  const unsigned bank_cap = m_config->tcgen05_shared_bank_bytes_per_cycle;
  const unsigned without_port_limit = std::min(
      bytes, std::min(budget::remaining(path_cap,
                                        m_tc_shared_ports.paths[budget::LSU]),
                      bank_cap ? bank_cap : ~0u));
  const unsigned grant = m_tc_shared_ports.consume_up_to(
      budget::LSU, false, half, bytes, path_cap, bank_cap);
  // Per-attempt service lost to the shared read-port limit, not unique
  // payload bytes. Includes earlier LSU use as well as TC reservations.
  m_stats->tcgen05_lsu_read_denied_bytes += without_port_limit - grant;
  return grant;
}

void simt_core_cluster::core_cycle() {
  flash_gpgpu_sim::functional_effect_queue::scope effects(m_functional_effects);
  for (std::list<unsigned>::iterator it = m_core_sim_order.begin();
       it != m_core_sim_order.end(); ++it) {
    m_core[*it]->smem_cycle();
  }
  for (std::list<unsigned>::iterator it = m_core_sim_order.begin();
       it != m_core_sim_order.end(); ++it) {
    m_core[*it]->cycle();
  }

  if (m_config->simt_core_sim_order == 1) {
    m_core_sim_order.splice(m_core_sim_order.end(), m_core_sim_order,
                            m_core_sim_order.begin());
  }
}

void simt_core_cluster::dsm_cycle() {
  const unsigned long long now =
      m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle;
  if (m_dsm_endpoint) {
    m_dsm_endpoint->cycle(now);
    dsm_retry_issues();
    dsm_retry_tma_mbar();
  } else if (m_dsm_fabric) {
    m_dsm_fabric->cycle(now);
  }
}

static unsigned dsm_warp_key(unsigned sid, unsigned warp) {
  return (sid << 16) | (warp & 0xffff);
}

static unsigned dsm_cta_key(unsigned sid, unsigned cta) {
  return (sid << 8) | (cta & 0xff);
}

void simt_core_cluster::dsm_note_warp_issue(unsigned sid, unsigned warp,
                                            unsigned n) {
  if (!n) return;
  m_dsm_warp_pending[dsm_warp_key(sid, warp)] += n;
}

void simt_core_cluster::dsm_note_warp_complete(unsigned sid, unsigned warp) {
  auto it = m_dsm_warp_pending.find(dsm_warp_key(sid, warp));
  if (it == m_dsm_warp_pending.end()) return;
  if (it->second > 0) it->second--;
  if (!it->second) m_dsm_warp_pending.erase(it);
}

bool simt_core_cluster::dsm_warp_busy(unsigned sid, unsigned warp) const {
  auto it = m_dsm_warp_pending.find(dsm_warp_key(sid, warp));
  return it != m_dsm_warp_pending.end() && it->second > 0;
}

void simt_core_cluster::dsm_note_cta_issue(unsigned sid, unsigned cta,
                                           unsigned n) {
  if (!n) return;
  m_dsm_cta_pending[dsm_cta_key(sid, cta)] += n;
}

void simt_core_cluster::dsm_note_cta_complete(unsigned sid, unsigned cta) {
  auto it = m_dsm_cta_pending.find(dsm_cta_key(sid, cta));
  if (it == m_dsm_cta_pending.end()) return;
  if (it->second > 0) it->second--;
  if (!it->second) m_dsm_cta_pending.erase(it);
}

bool simt_core_cluster::dsm_cta_busy(unsigned sid, unsigned cta) const {
  auto it = m_dsm_cta_pending.find(dsm_cta_key(sid, cta));
  return it != m_dsm_cta_pending.end() && it->second > 0;
}

void simt_core_cluster::dsm_register_load(unsigned txid, unsigned sid,
                                          unsigned warp,
                                          ptx_thread_info *thread,
                                          const ptx_instruction *pI) {
  dsm_load_wait_t w;
  w.sid = sid;
  w.warp = warp;
  w.thread = thread;
  w.pI = pI;
  m_dsm_loads[txid] = w;
}

unsigned simt_core_cluster::dsm_cta_gen(unsigned local_sm, unsigned cta) const {
  return m_dsm_endpoint ? m_dsm_endpoint->cta_gen(local_sm, cta) : 0;
}

void simt_core_cluster::dsm_on_tx_done(unsigned txid) {
  auto it = m_dsm_tx_warp.find(txid);
  if (it != m_dsm_tx_warp.end()) {
    dsm_note_warp_complete(it->second.sid, it->second.warp);
    dsm_note_cta_complete(it->second.sid, it->second.cta);
    m_dsm_tx_warp.erase(it);
    release_ready_cluster_barriers();
  }
}

void simt_core_cluster::dsm_on_load_data(unsigned txid, const uint8_t *p,
                                         unsigned n) {
  auto it = m_dsm_loads.find(txid);
  if (it == m_dsm_loads.end() || !p) return;
  it->second.data.assign(p, p + n);
  it->second.ready = true;
  if (it->second.pI && it->second.pI->get_opcode() == ATOM_OP)
    dsm_commit_loads(it->second.sid, it->second.warp, it->second.pI);
}

// Defined in instructions.cc. S16/S32 into a wider register, same as ld_exec.
void sign_extend(ptx_reg_t &data, unsigned src_size, const operand_info &dst);

void simt_core_cluster::dsm_commit_loads(unsigned sid, unsigned warp,
                                         const warp_inst_t *inst) {
  for (auto it = m_dsm_loads.begin(); it != m_dsm_loads.end();) {
    if (it->second.sid != sid || it->second.warp != warp || !it->second.ready) {
      ++it;
      continue;
    }
    if (inst && it->second.pI && it->second.pI->pc != inst->pc) {
      ++it;
      continue;
    }
    const dsm_load_wait_t &w = it->second;
    if (w.thread && w.pI && !w.data.empty()) {
      const ptx_instruction *pI = w.pI;
      ptx_thread_info *thread = w.thread;
      const uint8_t *p = w.data.data();
      unsigned n = (unsigned)w.data.size();
      size_t size = 0;
      int t = 0;
      type_info_key::type_decode(pI->get_type(), size, t);
      const unsigned elem = (unsigned)(size / 8);
      auto take = [&](unsigned i) {
        ptx_reg_t r;
        r.u64 = 0;
        const unsigned off = i * elem;
        if (elem && off < n)
          memcpy(&r.s64, p + off, elem < (n - off) ? elem : (n - off));
        return r;
      };
      if (!pI->get_vector()) {
        ptx_reg_t data = take(0);
        const unsigned ld_type = pI->get_type();
        // Same rule as ld_exec. Vector loads do not sign-extend locally.
        if (ld_type == S16_TYPE || ld_type == S32_TYPE) {
          size_t bits = 0;
          int decoded = 0;
          type_info_key::type_decode(ld_type, bits, decoded);
          sign_extend(data, (unsigned)bits, pI->dst());
        }
        thread->set_operand_value(pI->dst(), data, ld_type, thread, pI);
      } else {
        ptx_reg_t d1 = take(0), d2 = take(1), d3 = take(2), d4 = take(3);
        thread->set_vector_operand_values(pI->dst(), d1, d2, d3, d4);
      }
    }
    it = m_dsm_loads.erase(it);
  }
}

bool simt_core_cluster::dsm_try_issue(unsigned src,
                                      const flash_gpgpu_sim::dsm_lane_op_t &op,
                                      unsigned sid, unsigned warp,
                                      unsigned cta) {
  if (!m_dsm_endpoint) return false;
  if (src == op.dst_local) {
    shader_core_ctx *core = (src < num_cores()) ? get_core(src) : nullptr;
    if (!core) return false;
    unsigned need = op.bytes ? op.bytes : 4;
    unsigned got = core->smem_service().take(shared_memory_service_t::DSM, need);
    if (got < need) {
      core->smem_service().expose(shared_memory_service_t::DSM, need - got);
      return false;
    }
    memory_space *smem =
        core->is_cta_slot_active(op.cta_slot) ? core->get_cta_smem(op.cta_slot)
                                              : nullptr;
    if (op.kind == flash_gpgpu_sim::dsm_op_kind::store) {
      if (smem && !op.data.empty())
        smem->write((mem_addr_t)op.offset, op.bytes, op.data.data(), nullptr,
                    nullptr);
    } else if (smem && op.bytes) {
      std::vector<uint8_t> buf(op.bytes);
      smem->read((mem_addr_t)op.offset, op.bytes, buf.data());
      if (op.kind == flash_gpgpu_sim::dsm_op_kind::atom_add &&
          !op.data.empty()) {
        if (op.bytes == 4) {
          uint32_t old = 0, add = 0;
          memcpy(&old, buf.data(), 4);
          memcpy(&add, op.data.data(), 4);
          uint32_t neu = old + add;
          smem->write((mem_addr_t)op.offset, 4, &neu, nullptr, nullptr);
          memcpy(buf.data(), &old, 4);
        } else if (op.bytes == 8) {
          uint64_t old = 0, add = 0;
          memcpy(&old, buf.data(), 8);
          memcpy(&add, op.data.data(), 8);
          uint64_t neu = old + add;
          smem->write((mem_addr_t)op.offset, 8, &neu, nullptr, nullptr);
          memcpy(buf.data(), &old, 8);
        }
      }
      if (op.thread && op.pI) {
        static unsigned local_txid = 0x80000000u;
        unsigned txid = ++local_txid;
        dsm_register_load(txid, sid, warp, op.thread, op.pI);
        dsm_on_load_data(txid, buf.data(), (unsigned)buf.size());
      }
    }
    dsm_note_warp_complete(sid, warp);
    dsm_note_cta_complete(sid, cta);
    return true;
  }
  bool ok = false;
  if (op.kind == flash_gpgpu_sim::dsm_op_kind::store)
    ok = m_dsm_endpoint->issue_store(src, op.dst_local, op.bytes, op.offset,
                                     op.cta_slot, op.cta_gen,
                                     op.data.empty() ? nullptr : op.data.data());
  else if (op.kind == flash_gpgpu_sim::dsm_op_kind::load)
    ok = m_dsm_endpoint->issue_load(src, op.dst_local, op.bytes, op.offset,
                                    op.cta_slot, op.cta_gen);
  else
    ok = m_dsm_endpoint->issue_atom(src, op.dst_local, op.bytes, op.offset,
                                    op.cta_slot, op.cta_gen,
                                    op.data.empty() ? nullptr : op.data.data());
  if (!ok) return false;
  const unsigned txid = m_dsm_endpoint->last_txid();
  m_dsm_tx_warp[txid] = {sid, warp, cta};
  if (op.kind != flash_gpgpu_sim::dsm_op_kind::store)
    dsm_register_load(txid, sid, warp, op.thread, op.pI);
  return true;
}

void simt_core_cluster::dsm_retry_issues() {
  std::deque<dsm_retry_t> keep;
  while (!m_dsm_retry.empty()) {
    dsm_retry_t r = std::move(m_dsm_retry.front());
    m_dsm_retry.pop_front();
    if (!dsm_try_issue(r.src, r.op, r.sid, r.warp, r.cta))
      keep.push_back(std::move(r));
  }
  m_dsm_retry.swap(keep);
}

void shader_core_ctx::dsm_note_lane_op(flash_gpgpu_sim::dsm_lane_op_t op) {
  m_dsm_lane_ops.push_back(std::move(op));
}

void shader_core_ctx::dsm_issue_lane_ops(warp_inst_t &inst) {
  if (m_dsm_lane_ops.empty() || !m_cluster || inst.empty()) return;
  std::stable_sort(m_dsm_lane_ops.begin(), m_dsm_lane_ops.end(),
                   [](const flash_gpgpu_sim::dsm_lane_op_t &a,
                      const flash_gpgpu_sim::dsm_lane_op_t &b) {
                     return std::tie(a.dst_local, a.cta_slot) <
                            std::tie(b.dst_local, b.cta_slot);
                   });
  const unsigned src = m_config->sid_to_cid(m_sid);
  const unsigned n = (unsigned)m_dsm_lane_ops.size();
  const unsigned cta = m_warp[inst.warp_id()]->get_cta_id();
  m_cluster->dsm_note_warp_issue(m_sid, inst.warp_id(), n);
  m_cluster->dsm_note_cta_issue(m_sid, cta, n);
  for (auto &op : m_dsm_lane_ops) {
    // Mark before the op is moved into the retry queue. A later do_atomic
    // must skip this lane whether the endpoint accepted it or not.
    if (op.kind == flash_gpgpu_sim::dsm_op_kind::atom_add)
      inst.note_dsm_atomic_lane(op.lane);
    if (!m_cluster->dsm_try_issue(src, op, m_sid, inst.warp_id(), cta))
      m_cluster->dsm_queue_retry(src, std::move(op), m_sid, inst.warp_id(),
                                 cta);
  }
  m_dsm_lane_ops.clear();
}

bool simt_core_cluster::dsm_endpoint_busy() const {
  if (m_dsm_endpoint && m_dsm_endpoint->busy()) return true;
  return !m_tma_retry.empty() || !m_mbar_retry.empty();
}

unsigned simt_core_cluster::dsm_max_tx_age(unsigned long long now) const {
  return m_dsm_endpoint ? m_dsm_endpoint->max_tx_age(now) : 0;
}

bool simt_core_cluster::dsm_issue_tma(unsigned src, unsigned dst,
                                      unsigned bytes, uint64_t addr,
                                      unsigned cta_slot, unsigned cta_gen,
                                      const void *data, unsigned mbar_addr,
                                      unsigned mbar_bytes,
                                      uint64_t multicast_group) {
  if (!m_dsm_endpoint) return false;
  // Fabric endpoints refuse src==dst. Two CTAs of one TB cluster can share an
  // SM (leftover 17th SM, or cluster size > SM count); apply locally.
  if (src == dst) {
    (void)multicast_group;
    if (src >= num_cores()) return false;
    if (cta_slot < 32 && cta_gen != dsm_cta_gen(src, cta_slot))
      return true;
    shader_core_ctx *core = get_core(src);
    if (!core) return false;
    if (data && bytes) {
      memory_space *smem =
          core->is_cta_slot_active(cta_slot) ? core->get_cta_smem(cta_slot)
                                             : nullptr;
      if (smem)
        smem->write((mem_addr_t)addr, bytes, data, nullptr, nullptr);
    }
    if (mbar_addr || mbar_bytes)
      dsm_on_tma_mbar(src, cta_slot, mbar_addr, mbar_bytes);
    return true;
  }
  return m_dsm_endpoint->issue_tma(src, dst, bytes, addr, cta_slot, cta_gen,
                                   data, mbar_addr, mbar_bytes,
                                   multicast_group);
}

bool simt_core_cluster::dsm_issue_mbar(unsigned src, unsigned dst,
                                       unsigned cta_slot, unsigned cta_gen,
                                       unsigned mbar_addr, unsigned op,
                                       unsigned count, unsigned req_cta,
                                       unsigned req_warp, int parity) {
  if (!m_dsm_endpoint) return false;
  return m_dsm_endpoint->issue_mbar(src, dst, cta_slot, cta_gen, mbar_addr, op,
                                    count, req_cta, req_warp, parity);
}

void simt_core_cluster::dsm_queue_tma_retry(
    unsigned src, unsigned dst, unsigned bytes, uint64_t addr,
    unsigned cta_slot, unsigned cta_gen, const void *data, unsigned n,
    unsigned mbar_addr, unsigned mbar_bytes, uint64_t multicast_group) {
  dsm_tma_retry_t r;
  r.src = src;
  r.dst = dst;
  r.bytes = bytes;
  r.addr = addr;
  r.cta_slot = cta_slot;
  r.cta_gen = cta_gen;
  r.mbar_addr = mbar_addr;
  r.mbar_bytes = mbar_bytes;
  r.multicast_group = multicast_group;
  if (data && n)
    r.data.assign((const uint8_t *)data, (const uint8_t *)data + n);
  m_tma_retry.push_back(std::move(r));
}

void simt_core_cluster::dsm_queue_mbar_retry(
    unsigned src, unsigned dst, unsigned cta_slot, unsigned cta_gen,
    unsigned mbar_addr, unsigned op, unsigned count, unsigned req_cta,
    unsigned req_warp, int parity) {
  dsm_mbar_retry_t r;
  r.src = src;
  r.dst = dst;
  r.cta_slot = cta_slot;
  r.cta_gen = cta_gen;
  r.mbar_addr = mbar_addr;
  r.op = op;
  r.count = count;
  r.req_cta = req_cta;
  r.req_warp = req_warp;
  r.parity = parity;
  m_mbar_retry.push_back(r);
}

void simt_core_cluster::dsm_retry_tma_mbar() {
  std::deque<dsm_tma_retry_t> tkeep;
  while (!m_tma_retry.empty()) {
    dsm_tma_retry_t r = std::move(m_tma_retry.front());
    m_tma_retry.pop_front();
    if (!dsm_issue_tma(r.src, r.dst, r.bytes, r.addr, r.cta_slot, r.cta_gen,
                       r.data.empty() ? nullptr : r.data.data(), r.mbar_addr,
                       r.mbar_bytes, r.multicast_group))
      tkeep.push_back(std::move(r));
  }
  m_tma_retry.swap(tkeep);
  std::deque<dsm_mbar_retry_t> mkeep;
  while (!m_mbar_retry.empty()) {
    dsm_mbar_retry_t r = m_mbar_retry.front();
    m_mbar_retry.pop_front();
    if (!dsm_issue_mbar(r.src, r.dst, r.cta_slot, r.cta_gen, r.mbar_addr, r.op,
                        r.count, r.req_cta, r.req_warp, r.parity))
      mkeep.push_back(r);
  }
  m_mbar_retry.swap(mkeep);
}

void simt_core_cluster::dsm_on_tma_mbar(unsigned local_sm, unsigned cta,
                                        unsigned mbar_addr,
                                        unsigned mbar_bytes) {
  if (local_sm >= num_cores()) return;
  shader_core_ctx *core = get_core(local_sm);
  if (core)
    core->try_complete_cluster_peer_mbarrier(cta, mbar_addr, mbar_bytes);
}

static unsigned long long cluster_bar_key(unsigned local_sm, unsigned warp) {
  return (static_cast<unsigned long long>(local_sm) << 32) | warp;
}

void simt_core_cluster::cluster_barrier_arrive(unsigned local_sm, unsigned cta,
                                               unsigned warp) {
  (void)cta;
  auto &phase = m_cluster_bar_phase[cluster_bar_key(local_sm, warp)];
  // A second arrive before this phase's wait completes does not bump.
  if (phase.arrived == phase.completed)
    phase.arrived = phase.completed + 1;
  release_ready_cluster_barriers();
}

void simt_core_cluster::cluster_barrier_warp_exit(unsigned local_sm,
                                                  unsigned warp) {
  m_cluster_bar_phase.erase(cluster_bar_key(local_sm, warp));
  for (auto it = m_cluster_barrier_waiters.begin();
       it != m_cluster_barrier_waiters.end();) {
    auto &waiters = it->second;
    std::vector<cluster_barrier_waiter_t> keep;
    keep.reserve(waiters.size());
    for (const auto &waiter : waiters) {
      if (waiter.local_sm == local_sm && waiter.warp == warp) continue;
      keep.push_back(waiter);
    }
    if (keep.empty())
      it = m_cluster_barrier_waiters.erase(it);
    else {
      waiters.swap(keep);
      ++it;
    }
  }
  release_ready_cluster_barriers();
}

void simt_core_cluster::cluster_barrier_wait(unsigned local_sm, unsigned cta,
                                             unsigned warp) {
  assert(local_sm < num_cores());
  shader_core_ctx *source = get_core(local_sm);
  assert(source && source->is_cta_slot_active(cta));
  const unsigned group = source->get_cta_cluster_group(cta);
  auto &waiters = m_cluster_barrier_waiters[group];
  for (const auto &waiter : waiters) {
    if (waiter.local_sm == local_sm && waiter.warp == warp) return;
  }
  source->wait_at_cluster_barrier(warp);
  waiters.push_back({local_sm, cta, warp});

  release_ready_cluster_barriers();
}

void simt_core_cluster::release_ready_cluster_barriers() {
  for (auto it = m_cluster_barrier_waiters.begin();
       it != m_cluster_barrier_waiters.end();) {
    const unsigned group = it->first;
    auto &waiters = it->second;
    struct live_warp_t {
      unsigned sm;
      unsigned warp;
    };
    std::vector<live_warp_t> live_warps;
    unsigned live_ctas = 0;
    for (unsigned sm = 0; sm < num_cores(); sm++) {
      shader_core_ctx *core = get_core(sm);
      if (!core) continue;
      for (unsigned slot = 0; slot < MAX_CTA_PER_SHADER; slot++) {
        if (!core->is_cta_slot_active(slot)) continue;
        if (core->get_cta_cluster_group(slot) != group) continue;
        live_ctas++;
        const warp_set_t mask = core->active_warp_mask(slot);
        for (unsigned w = 0; w < mask.size(); w++) {
          if (mask.test(w)) live_warps.push_back({sm, w});
        }
      }
    }
    unsigned expected = (unsigned)live_warps.size();
    auto group_size = m_tb_cluster_group_sizes.find(group);
    auto issued_it = m_tb_cluster_group_issued.find(group);
    if (group_size != m_tb_cluster_group_sizes.end() && !waiters.empty()) {
      const unsigned issued =
          issued_it != m_tb_cluster_group_issued.end() ? issued_it->second
                                                       : live_ctas;
      // Not-yet-issued partners must still arrive. Partners that already
      // exited are not in live_warps and must not inflate expected.
      if (issued < group_size->second) {
        shader_core_ctx *source = get_core(waiters.front().local_sm);
        const unsigned source_warps =
            source ? source->active_warps_in_cta(waiters.front().cta) : 0;
        expected = (unsigned)live_warps.size() +
                   (group_size->second - issued) * source_warps;
      }
    }
    bool dsm_busy = false;
    if (expected && !waiters.empty()) {
      for (const auto &waiter : waiters) {
        shader_core_ctx *core = get_core(waiter.local_sm);
        if (core && dsm_cta_busy(core->get_sid(), waiter.cta)) {
          dsm_busy = true;
          break;
        }
      }
    }
    auto phase_of = [this](unsigned sm, unsigned warp) {
      auto found = m_cluster_bar_phase.find(cluster_bar_key(sm, warp));
      return found == m_cluster_bar_phase.end() ? nullptr : &found->second;
    };
    struct ready_waiter_t {
      cluster_barrier_waiter_t waiter;
      unsigned required;
    };
    std::vector<ready_waiter_t> ready;
    if (expected && !dsm_busy) {
      for (const auto &waiter : waiters) {
        const auto *phase = phase_of(waiter.local_sm, waiter.warp);
        const unsigned required = (phase ? phase->completed : 0u) + 1u;
        unsigned satisfied = 0;
        for (const auto &lw : live_warps) {
          const auto *lp = phase_of(lw.sm, lw.warp);
          if (lp && lp->arrived >= required) satisfied++;
        }
        // A wait without a prior arrive never releases: this warp's arrived
        // is still behind required, so satisfied cannot cover every live warp.
        if (satisfied >= expected) ready.push_back({waiter, required});
      }
    }
    for (const auto &done : ready) {
      // Advance only the warp that is leaving this phase. A peer that has
      // arrived but not yet waited must keep its completed generation, or
      // its own wait would ask for the next phase.
      auto found = m_cluster_bar_phase.find(
          cluster_bar_key(done.waiter.local_sm, done.waiter.warp));
      if (found != m_cluster_bar_phase.end() &&
          found->second.arrived >= done.required &&
          found->second.completed < done.required)
        found->second.completed = done.required;
      shader_core_ctx *core = get_core(done.waiter.local_sm);
      if (core) core->release_from_cluster_barrier(done.waiter.warp);
    }
    if (!ready.empty()) {
      std::vector<cluster_barrier_waiter_t> keep;
      for (const auto &waiter : waiters) {
        bool drop = false;
        for (const auto &done : ready) {
          if (done.waiter.local_sm == waiter.local_sm &&
              done.waiter.warp == waiter.warp) {
            drop = true;
            break;
          }
        }
        if (!drop) keep.push_back(waiter);
      }
      if (keep.empty()) {
        it = m_cluster_barrier_waiters.erase(it);
        continue;
      }
      waiters.swap(keep);
    }
    ++it;
  }
}

bool simt_core_cluster::dsm_on_mbar_req(unsigned local_sm, unsigned cta,
                                        unsigned src, unsigned mbar_addr,
                                        unsigned op, unsigned count,
                                        unsigned req_cta, unsigned req_warp,
                                        int parity) {
  if (local_sm >= num_cores()) return false;
  shader_core_ctx *core = get_core(local_sm);
  if (!core) return false;
  using flash_gpgpu_sim::cluster_mbar_op;
  switch (static_cast<cluster_mbar_op>(op)) {
    case cluster_mbar_op::TRY_COMPLETE_TX:
    case cluster_mbar_op::COMPLETE_TX:
      core->try_complete_cluster_peer_mbarrier(cta, mbar_addr, count);
      core->notify_remote_mbarrier_waiters(cta, mbar_addr);
      return false;
    case cluster_mbar_op::ARRIVE:
      core->remote_mbarrier_arrive(cta, mbar_addr, count);
      core->notify_remote_mbarrier_waiters(cta, mbar_addr);
      return false;
    case cluster_mbar_op::EXPECT_TX:
      core->remote_mbarrier_expect_tx(cta, mbar_addr, count);
      return false;
    case cluster_mbar_op::WAIT_REG:
      return core->register_remote_mbarrier_wait(cta, mbar_addr, parity, src,
                                                 req_cta, req_warp);
    case cluster_mbar_op::WAIT_DONE:
      return false;
    default:
      return false;
  }
}

void simt_core_cluster::dsm_on_mbar_done(unsigned local_sm,
                                         unsigned req_warp) {
  if (local_sm >= num_cores()) return;
  shader_core_ctx *core = get_core(local_sm);
  if (core) core->release_remote_mbarrier_waiter(req_warp);
}

void simt_core_cluster::dsm_queue_retry(unsigned src,
                                        flash_gpgpu_sim::dsm_lane_op_t op,
                                        unsigned sid, unsigned warp,
                                        unsigned cta) {
  dsm_retry_t r;
  r.op = std::move(op);
  r.src = src;
  r.sid = sid;
  r.warp = warp;
  r.cta = cta;
  m_dsm_retry.push_back(std::move(r));
}

void simt_core_cluster::reinit() {
  for (unsigned i = 0; i < num_cores(); i++)
    m_core[i]->reinit(0, m_config->n_thread_per_shader, true);
}

unsigned simt_core_cluster::max_cta(const kernel_info_t &kernel) {
  return num_cores() * m_config->max_cta(kernel);
}

unsigned simt_core_cluster::get_not_completed() const {
  unsigned not_completed = 0;
  for (unsigned i = 0; i < num_cores(); i++)
    not_completed += m_core[i]->get_not_completed();
  return not_completed;
}

void simt_core_cluster::print_not_completed(FILE *fp) const {
  for (unsigned i = 0; i < num_cores(); i++) {
    unsigned not_completed = m_core[i]->get_not_completed();
    unsigned sid = m_config->cid_to_sid(i, m_cluster_id);
    fprintf(fp, "%u(%u) ", sid, not_completed);
  }
}

float simt_core_cluster::get_current_occupancy(
    unsigned long long &active, unsigned long long &total) const {
  float aggregate = 0.f;
  for (unsigned i = 0; i < num_cores(); i++) {
    aggregate += m_core[i]->get_current_occupancy(active, total);
  }
  return aggregate / num_cores();
}

unsigned simt_core_cluster::get_n_active_cta() const {
  unsigned n = 0;
  for (unsigned i = 0; i < num_cores(); i++)
    n += m_core[i]->get_n_active_cta();
  return n;
}

unsigned simt_core_cluster::get_n_active_sms() const {
  unsigned n = 0;
  for (unsigned i = 0; i < num_cores(); i++)
    n += m_core[i]->isactive();
  return n;
}

bool simt_core_cluster::tb_cluster_group_has_live_threads(
    unsigned local_sm, unsigned cta_slot) const {
  if (local_sm >= num_cores() || cta_slot >= MAX_CTA_PER_SHADER) return false;
  shader_core_ctx *requester = get_core(local_sm);
  if (!requester) return false;
  const unsigned group = requester->get_cta_cluster_group(cta_slot);
  if (m_tb_cluster_group_sizes.find(group) == m_tb_cluster_group_sizes.end())
    return false;
  for (unsigned sm = 0; sm < num_cores(); sm++) {
    shader_core_ctx *core = get_core(sm);
    if (!core) continue;
    for (unsigned slot = 0; slot < MAX_CTA_PER_SHADER; slot++) {
      if (sm == local_sm && slot == cta_slot) continue;
      if (core->get_cta_cluster_group(slot) != group) continue;
      if (core->cta_slot_has_threads(slot)) return true;
    }
  }
  return false;
}

unsigned simt_core_cluster::allocate_cta_cluster_group(unsigned group_size,
                                                       unsigned force_group) {
  if (force_group != (unsigned)-1) {
    m_tb_cluster_group_issued[force_group]++;
    return force_group;
  }
  // group_size > 0: reserve a unique group id for an entire TB cluster
  // (one id per TB cluster, independent of per-CTA issue count).
  if (group_size > 0) {
    unsigned group = m_next_tb_cluster_group_id;
    m_next_tb_cluster_group_id++;
    m_tb_cluster_group_sizes[group] = group_size;
    m_tb_cluster_group_issued[group] = 0;
    return group;
  }
  // Ordinary (non-cluster) launches: each CTA gets its own group so
  // .shared::cluster peer multicast / peer try_complete do not couple
  // independent multi-issuer CTAs that happen to share a physical
  // simt_core_cluster. True co-residency + peer matching requires a
  // Thread Block Cluster launch (group_size / force_group path above).
  // Previously grouped consecutive CTAs by n_cores_per_cluster, which
  // caused false peers on m>1 configs (mbarrier complete after inval,
  // tile clobber for distinct per-block loads).
  unsigned group = m_next_tb_cluster_group_id;
  m_next_tb_cluster_group_id++;
  return group;
}

unsigned shader_core_ctx::count_free_cta_slots(kernel_info_t &kernel) const {
  if (m_config->gpgpu_concurrent_kernel_sm) {
    if (m_config->max_cta(kernel) < 1) return 0;
    return 1;
  }
  unsigned max_cta = m_config->max_cta(kernel);
  unsigned used = get_n_active_cta();
  return used < max_cta ? max_cta - used : 0;
}

void shader_core_ctx::dump_live_cta_waits(FILE *fp) {
  const unsigned gpc = m_config->sid_to_cluster(m_sid);
  const unsigned local = m_config->sid_to_cid(m_sid);
  for (unsigned slot = 0; slot < MAX_CTA_PER_SHADER; slot++) {
    if (m_cta_status[slot] == 0) continue;
    fprintf(fp,
            "  stuck-cta sid=%u gpc=%u local_sm=%u slot=%u group=%u rank=%u "
            "threads=%u\n",
            m_sid, gpc, local, slot, get_cta_cluster_group(slot),
            get_cta_cluster_rank(slot), m_cta_status[slot]);
    for (unsigned w = 0; w < m_config->max_warps_per_shader; w++) {
      shd_warp_t *warp = m_warp[w];
      if (!warp || warp->get_cta_id() != slot) continue;
      if (warp->functional_done() && warp->hardware_done()) continue;
      const char *kind = "running";
      if (warp_waiting_at_barrier(w))
        kind = barrier_wait_type_name(get_warp_barrier_type(w));
      else if (m_cluster && m_cluster->dsm_warp_busy(m_sid, w))
        kind = "dsm_scoreboard";
      else if (warp->get_membar())
        kind = "membar";
      else if (warp->is_waiting_ldgsts())
        kind = "ldgsts";
      else if (m_scoreboard && m_scoreboard->pendingWrites(w))
        kind = "scoreboard";
      fprintf(fp, "    warp %u wait=%s pc=%llu\n", w, kind,
              (unsigned long long)warp->get_pc());
    }
  }
  if (m_sid == 0)
    m_barriers.dump();
}

unsigned simt_core_cluster::count_free_cta_slots(kernel_info_t &kernel) const {
  unsigned free_slots = 0;
  for (unsigned i = 0; i < num_cores(); i++)
    free_slots += m_core[i]->count_free_cta_slots(kernel);
  return free_slots;
}

void simt_core_cluster::dump_live_cta_waits(FILE *fp) {
  for (unsigned i = 0; i < num_cores(); i++)
    m_core[i]->dump_live_cta_waits(fp);
  for (const auto &entry : m_cluster_barrier_waiters) {
    fprintf(fp, "  cluster-barrier group=%u waiters=%zu group_size=%u issued=%u\n",
            entry.first, entry.second.size(),
            m_tb_cluster_group_sizes.count(entry.first)
                ? m_tb_cluster_group_sizes.at(entry.first)
                : 0u,
            m_tb_cluster_group_issued.count(entry.first)
                ? m_tb_cluster_group_issued.at(entry.first)
                : 0u);
  }
}

unsigned simt_core_cluster::issue_block2core_for_kernel(
    kernel_info_t *kernel, unsigned force_group) {
  if (!kernel || !m_gpu->kernel_more_cta_left(kernel)) return 0;

  unsigned num_blocks_issued = 0;
  const unsigned n = num_cores();
  const unsigned rr_start = m_cta_issue_next_core;
  for (unsigned i = 0; i < n; i++) {
    unsigned core = gpc_cta_issue_visit(i, rr_start, n);

    // Bind kernel to the core if needed (non-concurrent path).
    if (!m_config->gpgpu_concurrent_kernel_sm) {
      kernel_info_t *core_k = m_core[core]->get_kernel();
      if (!m_gpu->kernel_more_cta_left(core_k)) {
        if (m_core[core]->get_not_completed() == 0) {
          m_core[core]->set_kernel(kernel);
        } else {
          continue;
        }
      } else if (core_k && core_k != kernel) {
        continue;  // core busy with another kernel
      }
    }

    if (m_core[core]->can_issue_1block(*kernel)) {
      if (m_config->gpgpu_cta_load_balance && !kernel->is_cluster_launch()) {
        unsigned n_cores = m_config->num_shader();
        unsigned total_ctas = kernel->num_blocks();
        unsigned max_ctas_per_core = (total_ctas + n_cores - 1) / n_cores;
        if (m_core[core]->get_total_ctas_issued() >= max_ctas_per_core) {
          continue;
        }
      }
      // Stash force group for issue_block2core via a thread-local/side channel:
      // set pending group on the cluster, consumed in shader_core_ctx::issue_block2core.
      m_pending_issue_cluster_group = force_group;
      m_pending_issue_group_size =
          kernel->is_cluster_launch() ? kernel->get_ctas_per_cluster() : 0;
      m_core[core]->issue_block2core(*kernel);
      m_pending_issue_cluster_group = (unsigned)-1;
      m_pending_issue_group_size = 0;
      num_blocks_issued++;
      m_cta_issue_next_core = core;
      break;
    }
  }
  return num_blocks_issued;
}

unsigned simt_core_cluster::issue_block2core(unsigned max_admissions) {
  unsigned num_blocks_issued = 0;
  const unsigned n = num_cores();
  const unsigned rr_start = m_cta_issue_next_core;
  for (unsigned i = 0; i < n && num_blocks_issued < max_admissions; i++) {
    unsigned core = gpc_cta_issue_visit(i, rr_start, n);

    kernel_info_t *kernel;
    // Jin: fetch kernel according to concurrent kernel setting
    if (m_config->gpgpu_concurrent_kernel_sm) {  // concurrent kernel on sm
      // always select latest issued kernel
      kernel_info_t *k = m_gpu->select_kernel();
      kernel = k;
    } else {
      // first select core kernel, if no more cta, get a new kernel
      // only when core completes
      kernel = m_core[core]->get_kernel();
      if (!m_gpu->kernel_more_cta_left(kernel)) {
        // wait till current kernel finishes
        if (m_core[core]->get_not_completed() == 0) {
          kernel_info_t *k = m_gpu->select_kernel();
          if (k) m_core[core]->set_kernel(k);
          kernel = k;
        }
      }
    }

    // TB-cluster launches are issued via gpgpu_sim::issue_block2core's
    // co-residency path, not per-SM RR here.
    if (kernel && kernel->is_cluster_launch()) {
      continue;
    }

    if (m_gpu->kernel_more_cta_left(kernel) &&
        m_core[core]->can_issue_1block(*kernel)) {
      if (m_config->gpgpu_cta_load_balance) {
        unsigned n_cores = m_config->num_shader();
        unsigned total_ctas = kernel->num_blocks();
        unsigned max_ctas_per_core = (total_ctas + n_cores - 1) / n_cores;
        if (m_core[core]->get_total_ctas_issued() >= max_ctas_per_core) {
          continue;
        }
      }
      m_pending_issue_cluster_group = (unsigned)-1;
      m_pending_issue_group_size = 0;
      m_core[core]->issue_block2core(*kernel);
      num_blocks_issued++;
      m_cta_issue_next_core = core;
    }
  }
  return num_blocks_issued;
}

void simt_core_cluster::cache_flush() {
  for (unsigned i = 0; i < num_cores(); i++)
    m_core[i]->cache_flush();
}

void simt_core_cluster::cache_invalidate() {
  for (unsigned i = 0; i < num_cores(); i++)
    m_core[i]->cache_invalidate();
}

bool simt_core_cluster::icnt_injection_buffer_full(unsigned sm_id, unsigned size,
                                                   bool write) {
  unsigned request_size = size;
  if (!write) request_size = READ_PACKET_SIZE;
  return !::icnt_has_buffer(m_config->topology().global_sm_node_id(sm_id),
                            request_size);
}

bool sst_simt_core_cluster::SST_injection_buffer_full(unsigned sid, unsigned size,
                                                      bool write,
                                                      mem_access_type type) {
  switch (type) {
    case CONST_ACC_R:
    case INST_ACC_R: {
      return response_queue_full(sid);
      break;
    }
    default: {
      // SST still indexes one shader port per GPC. Unsupported until a
      // per-SM adapter exists.
      return ::is_SST_buffer_full(m_cluster_id);
      break;
    }
  }
}

void simt_core_cluster::icnt_inject_request_packet(class mem_fetch *mf) {
  // Update stats based on mf type
  update_icnt_stats(mf);

  // The packet size varies depending on the type of request:
  // - For write request and atomic request, the packet contains the data
  // - For read request (i.e. not write nor atomic), the packet only has control
  // metadata
  unsigned int packet_size = mf->size();
  if (!mf->get_is_write() && !mf->isatomic()) {
    packet_size = mf->get_ctrl_size();
  }
  m_stats->m_outgoing_traffic_stats->record_traffic(mf, packet_size);
  unsigned destination = mf->get_sub_partition_id();
  unsigned src = m_config->topology().global_sm_node_id(mf->get_requester_sm_id());
  mf->set_status(IN_ICNT_TO_MEM,
                 m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
  if (!mf->get_is_write() && !mf->isatomic())
    ::icnt_push(src, m_config->mem2device(destination), (void *)mf,
                mf->get_ctrl_size());
  else
    ::icnt_push(src, m_config->mem2device(destination), (void *)mf, mf->size());
}

void simt_core_cluster::update_icnt_stats(class mem_fetch *mf) {
  // stats
  if (mf->get_is_write())
    m_stats->made_write_mfs++;
  else
    m_stats->made_read_mfs++;
  switch (mf->get_access_type()) {
    case CONST_ACC_R:
      m_stats->gpgpu_n_mem_const++;
      break;
    case TEXTURE_ACC_R:
      m_stats->gpgpu_n_mem_texture++;
      break;
    case GLOBAL_ACC_R:
      m_stats->gpgpu_n_mem_read_global++;
      break;
    case GLOBAL_ACC_W:
      m_stats->gpgpu_n_mem_write_global++;
      break;
    case LOCAL_ACC_R:
      m_stats->gpgpu_n_mem_read_local++;
      break;
    case LOCAL_ACC_W:
      m_stats->gpgpu_n_mem_write_local++;
      break;
    case INST_ACC_R:
      m_stats->gpgpu_n_mem_read_inst++;
      break;
    case L1_WRBK_ACC:
      m_stats->gpgpu_n_mem_write_global++;
      break;
    case L2_WRBK_ACC:
      m_stats->gpgpu_n_mem_l2_writeback++;
      break;
    case L1_WR_ALLOC_R:
      m_stats->gpgpu_n_mem_l1_write_allocate++;
      break;
    case L2_WR_ALLOC_R:
      m_stats->gpgpu_n_mem_l2_write_allocate++;
      break;
    case TMA_ACC_R:
    case TMA_ACC_W:
      m_stats->gpgpu_n_mem_tma++;
      break;
    case CP_ASYNC_ACC_R:
      m_stats->gpgpu_n_mem_read_global++;
      break;
    default:
      assert(0);
  }
}

void sst_simt_core_cluster::icnt_inject_request_packet_to_SST(
    class mem_fetch *mf) {
  // Update stats
  update_icnt_stats(mf);

  // The packet size varies depending on the type of request:
  // - For write request and atomic request, the packet contains the data
  // - For read request (i.e. not write nor atomic), the packet only has control
  // metadata
  unsigned int packet_size = mf->size();
  if (!mf->get_is_write() && !mf->isatomic()) {
    packet_size = mf->get_ctrl_size();
  }
  m_stats->m_outgoing_traffic_stats->record_traffic(mf, packet_size);
  mf->set_status(IN_ICNT_TO_MEM,
                 m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
  switch (mf->get_access_type()) {
    case CONST_ACC_R:
    case INST_ACC_R: {
      push_response_fifo(mf);
      break;
    }
    default: {
      // SST still indexes one shader port per GPC. Unsupported until a
      // per-SM adapter exists.
      if (!mf->get_is_write() && !mf->isatomic())
        ::send_read_request_SST(m_cluster_id, mf->get_addr(),
                                mf->get_data_size(), (void *)mf);
      else
        ::send_write_request_SST(m_cluster_id, mf->get_addr(),
                                 mf->get_data_size(), (void *)mf);

      break;
    }
  }
}

void simt_core_cluster::icnt_cycle() {
  for (unsigned cid = 0; cid < m_config->n_simt_cores_per_cluster; ++cid)
    m_response_tick_state[cid].reset();

  unsigned tma_response_width =
      m_config->gpgpu_tma_response_width ? m_config->gpgpu_tma_response_width : 1;
  unsigned cp_async_response_width =
      m_config->gpgpu_cp_async_response_width
          ? m_config->gpgpu_cp_async_response_width
          : 1;
  const unsigned n = num_cores();
  const unsigned dispatch_width =
      m_config->gpgpu_cluster_response_dispatch_sectors_per_cycle;
  const unsigned ingress_width =
      m_config->gpgpu_cluster_response_ingress_sectors_per_cycle;
  if (dispatch_width != 0) {
    for (unsigned cid = 0; cid < n; ++cid)
      m_response_dispatch_budgets[cid].begin_tick(dispatch_width);
  }

  for (unsigned cid = 0; cid < n; cid++) {
    unsigned tma_responses_accepted = 0;
    unsigned cp_async_responses_accepted = 0;
    auto &budget = m_response_dispatch_budgets[cid];
    auto *core = m_core[cid];
    while (!m_response_fifo.empty(cid)) {
      mem_fetch *mf = m_response_fifo.front(cid);
      const auto type = mf->get_access_type();
      const bool is_cp_async = type == CP_ASYNC_ACC_R;
      const bool is_async =
          is_cp_async || type == TMA_ACC_R || type == TMA_ACC_W;
      const bool is_instruction = type == INST_ACC_R;
      unsigned &async_accepted =
          is_cp_async ? cp_async_responses_accepted : tma_responses_accepted;
      const unsigned async_width =
          is_cp_async ? cp_async_response_width : tma_response_width;

      const bool downstream_full = is_async ? core->tma_response_buffer_full()
                                   : is_instruction
                                       ? core->fetch_unit_response_buffer_full()
                                       : core->ldst_unit_response_buffer_full();
      // A reply can only earn credit on ticks when its consumer could accept
      // it.
      if (downstream_full) {
        if (dispatch_width != 0) budget.note_downstream_full();
        break;
      }
      if (is_async && async_accepted >= async_width) break;

      const unsigned sectors = memory_transport_data_sectors(mf);
      if (dispatch_width != 0 && !budget.can_accept(sectors)) {
        budget.note_width_limited(sectors);
        break;
      }

      m_response_fifo.pop(cid);
      if (is_async) {
        core->accept_tma_response(mf);
        ++async_accepted;
      } else if (is_instruction) {
        core->accept_fetch_response(mf);
      } else {
        m_mem_stats->get_stats()->memlatstat_read_done(mf);
        core->accept_ldst_unit_response(mf);
      }
      if (dispatch_width != 0) {
        budget.consume(sectors);
        m_response_dispatch_stats[cid].record_accept(sectors);
      }
      // Keep one instruction fill per tick and the legacy LSU dispatch limit.
      if (is_instruction || (!is_async && dispatch_width == 0)) break;
    }
  }
  if (dispatch_width != 0) {
    for (unsigned cid = 0; cid < n; ++cid)
      m_response_dispatch_budgets[cid].end_tick(
          &m_response_dispatch_stats[cid]);
  }

  if (ingress_width != 0) {
    for (unsigned cid = 0; cid < n; ++cid)
      m_response_ingress_budgets[cid].begin_tick(ingress_width);
  }
  for (unsigned cid = 0; cid < n; cid++) {
    unsigned sm_id = m_config->cid_to_sid(cid, m_cluster_id);
    unsigned node = m_config->topology().global_sm_node_id(sm_id);
    unsigned tma_responses_popped = 0;
    unsigned cp_async_responses_popped = 0;
    while (!m_response_fifo.full(cid)) {
      mem_fetch *mf = (mem_fetch *)::icnt_top(node);
      if (!mf) break;
      const unsigned sectors = memory_transport_data_sectors(mf);
      if (ingress_width != 0 &&
          !m_response_ingress_budgets[cid].can_accept(sectors)) {
        m_response_ingress_budgets[cid].note_width_limited(sectors);
        break;
      }
      mf = (mem_fetch *)::icnt_pop(node);
      if (!mf) break;
      assert(m_config->sid_to_cluster(mf->get_sid()) == m_cluster_id);
      assert(m_config->sid_to_cid(mf->get_sid()) == cid);
      assert(mf->get_type() == READ_REPLY || mf->get_type() == WRITE_ACK);
      unsigned int packet_size =
          (mf->get_is_write()) ? mf->get_ctrl_size() : mf->size();
      m_stats->m_incoming_traffic_stats->record_traffic(mf, packet_size);
      mf->set_status(IN_CLUSTER_TO_SHADER_QUEUE,
                     m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
      m_response_fifo.push(cid, mf);
      m_stats->n_mem_to_simt[sm_id] += mf->get_num_flits(false);
      if (ingress_width != 0) {
        m_response_ingress_budgets[cid].consume(sectors);
        m_response_ingress_stats[cid].record_accept(sectors);
        // This is the transport budget. TMA/cp.async consumer limits remain
        // enforced at dispatch; legacy ingress packet caps apply only at 0.
        continue;
      }
      if (mf->get_access_type() == TMA_ACC_R ||
          mf->get_access_type() == TMA_ACC_W ||
          mf->get_access_type() == CP_ASYNC_ACC_R) {
        bool is_cp_async = mf->get_access_type() == CP_ASYNC_ACC_R;
        unsigned &popped =
            is_cp_async ? cp_async_responses_popped : tma_responses_popped;
        unsigned width =
            is_cp_async ? cp_async_response_width : tma_response_width;
        popped++;
        if (popped < width) continue;
      }
      break;
    }
  }
  if (ingress_width != 0) {
    for (unsigned cid = 0; cid < n; ++cid)
      m_response_ingress_budgets[cid].end_tick(&m_response_ingress_stats[cid]);
  } else {
    for (unsigned cid = 0; cid < n; ++cid)
      m_response_ingress_stats[cid].record_tick_service(0);
  }
}

void sst_simt_core_cluster::icnt_cycle_SST() {
  // SST still indexes one shader port per GPC. Unsupported until a per-SM
  // adapter exists. Dispatch uses the packet's local SM FIFO.
  const unsigned n = num_cores();
  for (unsigned cid = 0; cid < n; cid++) {
    if (m_response_fifo.empty(cid)) continue;
    mem_fetch *mf = m_response_fifo.front(cid);
    if (mf->get_access_type() == TMA_ACC_R ||
        mf->get_access_type() == TMA_ACC_W ||
        mf->get_access_type() == CP_ASYNC_ACC_R) {
      if (!m_core[cid]->tma_response_buffer_full()) {
        m_response_fifo.pop(cid);
        m_core[cid]->accept_tma_response(mf);
      }
    } else if (mf->get_access_type() == INST_ACC_R) {
      if (!m_core[cid]->fetch_unit_response_buffer_full()) {
        m_response_fifo.pop(cid);
        m_core[cid]->accept_fetch_response(mf);
      }
    } else {
      if (!m_core[cid]->ldst_unit_response_buffer_full()) {
        m_response_fifo.pop(cid);
        m_mem_stats->get_stats()->memlatstat_read_done(mf);
        m_core[cid]->accept_ldst_unit_response(mf);
      }
    }
  }

  // pop from SST buffers (GPC-indexed port; unsupported per-SM adapter)
  if (!m_response_fifo.full(0)) {
    mem_fetch *mf = (mem_fetch *)(static_cast<sst_gpgpu_sim *>(get_gpu())
                                      ->SST_pop_mem_reply(m_cluster_id));
    if (!mf) return;
    unsigned cid = m_config->sid_to_cid(mf->get_sid());
    assert(m_config->sid_to_cluster(mf->get_sid()) == m_cluster_id);

    if (mf && mf->isatomic()) mf->do_atomic();

    unsigned int packet_size =
        (mf->get_is_write()) ? mf->get_ctrl_size() : mf->size();
    m_stats->m_incoming_traffic_stats->record_traffic(mf, packet_size);
    mf->set_status(IN_CLUSTER_TO_SHADER_QUEUE,
                   m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
    m_response_fifo.push(cid, mf);
    m_stats->n_mem_to_simt[mf->get_sid()] += mf->get_num_flits(false);
  }
}

void simt_core_cluster::get_pdom_stack_top_info(unsigned sid, unsigned tid,
                                                unsigned *pc,
                                                unsigned *rpc) const {
  unsigned cid = m_config->sid_to_cid(sid);
  m_core[cid]->get_pdom_stack_top_info(tid, pc, rpc);
}

void simt_core_cluster::display_pipeline(unsigned sid, FILE *fout,
                                         int print_mem, int mask) {
  m_core[m_config->sid_to_cid(sid)]->display_pipeline(fout, print_mem, mask);

  fprintf(fout, "\n");
  fprintf(fout, "Cluster %u pipeline state\n", m_cluster_id);
  for (unsigned cid = 0; cid < num_cores(); cid++) {
    fprintf(fout, "SM %u response FIFO (occupancy = %zu):\n",
            m_config->cid_to_sid(cid, m_cluster_id), m_response_fifo.size(cid));
    for (std::list<mem_fetch *>::const_iterator i =
             m_response_fifo.at(cid).begin();
         i != m_response_fifo.at(cid).end(); i++) {
      (*i)->print(fout);
    }
  }
}

void simt_core_cluster::print_cache_stats(FILE *fp, unsigned &dl1_accesses,
                                          unsigned &dl1_misses) const {
  for (unsigned i = 0; i < num_cores(); ++i) {
    m_core[i]->print_cache_stats(fp, dl1_accesses, dl1_misses);
  }
}

void simt_core_cluster::get_icnt_stats(long &n_simt_to_mem,
                                       long &n_mem_to_simt) const {
  long simt_to_mem = 0;
  long mem_to_simt = 0;
  for (unsigned i = 0; i < num_cores(); ++i) {
    m_core[i]->get_icnt_power_stats(simt_to_mem, mem_to_simt);
  }
  n_simt_to_mem = simt_to_mem;
  n_mem_to_simt = mem_to_simt;
}

void simt_core_cluster::accumulate_response_transport_stats(
    memory_transport_service_stats &response_ingress,
    memory_transport_service_stats &response_dispatch) const {
  for (unsigned cid = 0; cid < m_config->n_simt_cores_per_cluster; ++cid) {
    response_ingress.add(m_response_ingress_stats[cid]);
    response_dispatch.add(m_response_dispatch_stats[cid]);
  }
}

void simt_core_cluster::accumulate_ldst_transport_stats(
    memory_transport_service_stats &ldst_request,
    memory_transport_service_stats &ldst_response) const {
  // Power-gated CPC slots have no shader_core_ctx. n_simt_cores_per_cluster
  // is the widest GPC, so a hetero GPC must stop at num_cores().
  for (unsigned cid = 0; cid < num_cores(); ++cid) {
    m_core[cid]->accumulate_ldst_transport_stats(ldst_request, ldst_response);
  }
}

void simt_core_cluster::get_cache_stats(cache_stats &cs) const {
  for (unsigned i = 0; i < num_cores(); ++i) {
    m_core[i]->get_cache_stats(cs);
  }
}

void simt_core_cluster::get_L1I_sub_stats(struct cache_sub_stats &css) const {
  struct cache_sub_stats temp_css;
  struct cache_sub_stats total_css;
  temp_css.clear();
  total_css.clear();
  for (unsigned i = 0; i < num_cores(); ++i) {
    m_core[i]->get_L1I_sub_stats(temp_css);
    total_css += temp_css;
  }
  css = total_css;
}
void simt_core_cluster::get_instruction_prefetch_stats(
    flash_gpgpu_sim::instruction_stream_buffer_stats &stats) const {
  for (unsigned i = 0; i < num_cores(); ++i) {
    m_core[i]->get_instruction_prefetch_stats(stats);
  }
}
void simt_core_cluster::get_L1D_sub_stats(struct cache_sub_stats &css) const {
  struct cache_sub_stats temp_css;
  struct cache_sub_stats total_css;
  temp_css.clear();
  total_css.clear();
  for (unsigned i = 0; i < num_cores(); ++i) {
    m_core[i]->get_L1D_sub_stats(temp_css);
    total_css += temp_css;
  }
  css = total_css;
}
void simt_core_cluster::get_L1C_sub_stats(struct cache_sub_stats &css) const {
  struct cache_sub_stats temp_css;
  struct cache_sub_stats total_css;
  temp_css.clear();
  total_css.clear();
  for (unsigned i = 0; i < num_cores(); ++i) {
    m_core[i]->get_L1C_sub_stats(temp_css);
    total_css += temp_css;
  }
  css = total_css;
}
void simt_core_cluster::get_L1T_sub_stats(struct cache_sub_stats &css) const {
  struct cache_sub_stats temp_css;
  struct cache_sub_stats total_css;
  temp_css.clear();
  total_css.clear();
  for (unsigned i = 0; i < num_cores(); ++i) {
    m_core[i]->get_L1T_sub_stats(temp_css);
    total_css += temp_css;
  }
  css = total_css;
}
