// Copyright (c) 2009-2021, Tor M. Aamodt, Wilson W.L. Fung, Andrew Turner,
// Ali Bakhoda, Vijay Kandiah, Nikos Hardavellas,
// Mahmoud Khairy, Junrui Pan, Timothy G. Rogers
// The University of British Columbia, Northwestern University, Purdue
// University All rights reserved.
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

#ifndef SHADER_H
#define SHADER_H

#include "flash/shared_fence_ordering.h"
#include "flash/functional_effects.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <bitset>
#include <deque>
#include <list>
#include <map>
#include <memory>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>
#include "flash/clc.h"
#include "flash/shared_bandwidth.h"

// Complete type required for std::unique_ptr destructor of dsm_fabric_t /
// dsm_endpoint_protocol_t.
#include "dsm_endpoint.h"
#include "dsm_fabric.h"
#include "flash/tb_cluster.h"
#include "gpu_topology.h"
#include "smem_service.h"

// #include "../cuda-sim/ptx.tab.h"

#include "../abstract_hardware_model.h"
#include "delayqueue.h"
#include "dram.h"
#include "gpu-cache.h"
#include "mem_fetch.h"
#include "mem_transport_budget.h"
#include "scoreboard.h"
#include "stack.h"
#include "stats.h"
#include "traffic_breakdown.h"
#include "flash/shared_store_timing.h"
#include "flash/tma_issue_timing.h"
#include "flash/mbarrier.h"
#include "flash/bulk_group.h"
#include "flash/tcgen05/timing.h"
#include "flash/instruction_cache/prefetcher.h"
#include "flash/instruction_cache/instruction_cache.h"
#include "flash/cta_barrier_timing.h"
#include "flash/instruction_dependency_tracker.h"
#include "flash/load_response_counter.h"
#include "flash/mio_ldsm_timing.h"
#include "flash/native_register_file_timing.h"
#include "flash/shared_proxy_timing.h"
#include "flash/tensor_core_admission_timing.h"
#include "flash/tma.h"
#include "flash/wgmma/tensor_wgmma.h"
#include "flash/tma.h"

#define NO_OP_FLAG 0xFF

/* READ_PACKET_SIZE:
   bytes: 6 address (flit can specify chanel so this gives up to ~2GB/channel,
   so good for now), 2 bytes   [shaderid + mshrid](14 bits) + req_size(0-2 bits
   if req_size variable) - so up to 2^14 = 16384 mshr total
 */

#define READ_PACKET_SIZE 8

// WRITE_PACKET_SIZE: bytes: 6 address, 2 miscelaneous.
#define WRITE_PACKET_SIZE 8

#define WRITE_MASK_SIZE 8

class gpgpu_context;
class memory_stats_manager_t;
class memory_space;
namespace flash_gpgpu_sim {
class execution_frontend;
class ptx_shader_frontend;
namespace sass {
class shader_frontend;
}
} // namespace flash_gpgpu_sim

enum exec_unit_type_t {
  NONE = 0,
  SP = 1,
  SFU = 2,
  MEM = 3,
  DP = 4,
  INT = 5,
  TENSOR = 6,
  SPECIALIZED = 7,
  TMA_UNIT = 8,
  CP_ASYNC_UNIT = 9,
  TENSOR_MAP_UNIT = 10
};

class thread_ctx_t {
 public:
  unsigned m_cta_id;  // hardware CTA this thread belongs

  // per thread stats (ac stands for accumulative).
  unsigned n_insn;
  unsigned n_insn_ac;
  unsigned n_l1_mis_ac;
  unsigned n_l1_mrghit_ac;
  unsigned n_l1_access_ac;

  bool m_active;
};

class shd_warp_t {
 public:
  shd_warp_t(class shader_core_ctx *shader, unsigned warp_size)
      : m_shader(shader), m_warp_size(warp_size) {
    m_stores_outstanding = 0;
    m_inst_in_pipeline = 0;
    reset();
  }
  void reset() {
    assert(m_stores_outstanding == 0);
    assert(m_inst_in_pipeline == 0);
    m_imiss_pending = false;
    m_warp_id = (unsigned)-1;
    m_dynamic_warp_id = (unsigned)-1;
    n_completed = m_warp_size;
    m_n_atomic = 0;
    m_n_async_atomic = 0;
    m_membar = false;
    m_done_exit = true;
    m_last_fetch = 0;
    m_tma_issue_timing.reset();
    m_tma_instruction_issue_hold.reset();
    m_tensormap_issue_timing.reset();
    m_shared_load_issue_timing.reset();
    m_shared_store_issue_timing.reset();
    m_instruction_fetch_ready_cycle = 0;
    m_next = 0;
    m_streamID = (unsigned long long)-1;

    // Jin: cdp support
    m_cdp_latency = 0;
    m_cdp_dummy = false;

    // Ni: Initialize ldgdepbar_id
    m_ldgdepbar_id = 0;
    m_ldgdepbar_buf_base_id = 0;
    m_depbar_start_id = 0;
    m_depbar_group = 0;

    // Ni: Set waiting to false
    m_waiting_ldgsts = false;
    m_instruction_dependencies.reset();
    m_instruction_fetch_ready_cycle = 0;

    // Ni: Clear m_ldgdepbar_buf
    for (unsigned i = 0; i < m_ldgdepbar_buf.size(); i++) {
      m_ldgdepbar_buf[i].clear();
    }
    m_ldgdepbar_buf.clear();
  }
  void init(address_type start_pc, unsigned cta_id, unsigned wid,
            const std::bitset<MAX_WARP_SIZE> &active, unsigned dynamic_warp_id,
            unsigned long long streamID) {
    m_streamID = streamID;
    m_cta_id = cta_id;
    m_warp_id = wid;
    m_dynamic_warp_id = dynamic_warp_id;
    m_next_pc = start_pc;
    assert(n_completed >= active.count());
    assert(n_completed <= m_warp_size);
    n_completed -= active.count();  // active threads are not yet completed
    m_active_threads = active;
    m_done_exit = false;
    m_tma_issue_timing.reset();
    m_tma_instruction_issue_hold.reset();
    m_tensormap_issue_timing.reset();
    m_shared_load_issue_timing.reset();
    m_shared_store_issue_timing.reset();

    // Jin: cdp support
    m_cdp_latency = 0;
    m_cdp_dummy = false;

    // Ni: Initialize ldgdepbar_id
    m_ldgdepbar_id = 0;
    m_ldgdepbar_buf_base_id = 0;
    m_depbar_start_id = 0;
    m_depbar_group = 0;

    // Ni: Set waiting to false
    m_waiting_ldgsts = false;
    m_instruction_dependencies.reset();

    // Ni: Clear m_ldgdepbar_buf
    for (unsigned i = 0; i < m_ldgdepbar_buf.size(); i++) {
      m_ldgdepbar_buf[i].clear();
    }
    m_ldgdepbar_buf.clear();
  }

  bool functional_done() const;
  bool waiting();  // not const due to membar
  bool hardware_done() const;

  bool done_exit() const { return m_done_exit; }
  void set_done_exit() { m_done_exit = true; }

  void print(FILE *fout) const;
  void print_ibuffer(FILE *fout) const;

  unsigned get_n_completed() const { return n_completed; }
  void set_completed(unsigned lane) {
    assert(m_active_threads.test(lane));
    m_active_threads.reset(lane);
    n_completed++;
  }

  void set_last_fetch(unsigned long long sim_cycle) {
    m_last_fetch = sim_cycle;
  }
  bool instruction_fetch_ready(uint64_t cycle) const {
    return cycle >= m_instruction_fetch_ready_cycle;
  }
  void delay_instruction_fetch(uint64_t cycle, unsigned delay) {
    m_instruction_fetch_ready_cycle =
        std::max(m_instruction_fetch_ready_cycle, cycle + delay);
  }

  unsigned get_n_atomic() const { return m_n_atomic; }
  bool is_waiting_ldgsts() const { return m_waiting_ldgsts; }
  unsigned blocking_atomics() const { return m_n_atomic - m_n_async_atomic; }
  void inc_n_atomic(bool async = false) {
    ++m_n_atomic;
    if (async) ++m_n_async_atomic;
  }
  void dec_n_atomic(unsigned n, bool async = false) {
    assert(m_n_atomic >= n);
    m_n_atomic -= n;
    if (async) {
      assert(m_n_async_atomic >= n);
      m_n_async_atomic -= n;
    }
  }

  void set_membar() { m_membar = true; }
  void clear_membar() { m_membar = false; }
  bool get_membar() const { return m_membar; }
  virtual address_type get_pc() const { return m_next_pc; }
  virtual kernel_info_t *get_kernel_info() const;
  void set_next_pc(address_type pc) { m_next_pc = pc; }
  flash_gpgpu_sim::tma_instruction_issue_hold_t &tma_instruction_issue_hold() {
    return m_tma_instruction_issue_hold;
  }
  void begin_tma_issue_delay(unsigned long long issue_cycle,
                             unsigned latency) {
    m_tma_issue_timing.begin(issue_cycle, latency);
  }
  bool tma_issue_ready(unsigned long long cycle) const {
    return m_tma_issue_timing.ready(cycle);
  }
  void begin_tensormap_issue_delay(unsigned long long issue_cycle,
                                   unsigned latency) {
    m_tensormap_issue_timing.begin(issue_cycle, latency);
  }
  bool tensormap_issue_ready(unsigned long long cycle) const {
    return m_tensormap_issue_timing.ready(cycle);
  }
  void begin_shared_load_issue_interval(unsigned long long issue_cycle,
                                        unsigned issue_interval) {
    m_shared_load_issue_timing.begin(issue_cycle, issue_interval);
  }
  bool shared_load_issue_ready(unsigned long long cycle) const {
    return m_shared_load_issue_timing.ready(cycle);
  }
  void begin_shared_store_issue_interval(unsigned long long issue_cycle,
                                         unsigned issue_interval) {
    m_shared_store_issue_timing.begin(issue_cycle, issue_interval);
  }
  bool shared_store_issue_ready(unsigned long long cycle) const {
    return m_shared_store_issue_timing.ready(cycle);
  }

  void store_info_of_last_inst_at_barrier(const warp_inst_t *pI) {
    m_inst_at_barrier = *pI;
  }
  warp_inst_t *restore_info_of_last_inst_at_barrier() {
    return &m_inst_at_barrier;
  }

  void ibuffer_fill(unsigned slot, const warp_inst_t *pI) {
    assert(slot < IBUFFER_SIZE);
    m_ibuffer[slot].m_inst = pI;
    m_ibuffer[slot].m_valid = true;
    m_next = 0;
  }
  bool ibuffer_empty() const {
    for (unsigned i = 0; i < IBUFFER_SIZE; i++)
      if (m_ibuffer[i].m_valid) return false;
    return true;
  }
  void ibuffer_flush() {
    for (unsigned i = 0; i < IBUFFER_SIZE; i++) {
      if (m_ibuffer[i].m_valid) dec_inst_in_pipeline();
      m_ibuffer[i].m_inst = NULL;
      m_ibuffer[i].m_valid = false;
    }
  }
  const warp_inst_t *ibuffer_next_inst() { return m_ibuffer[m_next].m_inst; }
  bool ibuffer_next_valid() { return m_ibuffer[m_next].m_valid; }
  void ibuffer_free() {
    m_ibuffer[m_next].m_inst = NULL;
    m_ibuffer[m_next].m_valid = false;
  }
  void ibuffer_step() { m_next = (m_next + 1) % IBUFFER_SIZE; }

  bool imiss_pending() const { return m_imiss_pending; }
  void set_imiss_pending() { m_imiss_pending = true; }
  void clear_imiss_pending() { m_imiss_pending = false; }

  bool stores_done() const { return m_stores_outstanding == 0; }
  // Mark the warp finished. In-flight ops still retire and decrement
  // m_inst_in_pipeline; clearing that count asserts when this SM is reused.
  void abandon() {
    m_active_threads.reset();
    n_completed = m_warp_size;
    ibuffer_flush();
    clear_imiss_pending();
  }
  // Same as abandon, but leave the pipeline count for an in-flight load.
  void stop_issuing() {
    m_active_threads.reset();
    n_completed = m_warp_size;
    clear_imiss_pending();
    for (unsigned i = 0; i < IBUFFER_SIZE; i++) {
      if (m_ibuffer[i].m_valid && m_inst_in_pipeline > 0)
        dec_inst_in_pipeline();
      m_ibuffer[i].m_inst = NULL;
      m_ibuffer[i].m_valid = false;
    }
  }
  void inc_store_req() { m_stores_outstanding++; }
  void dec_store_req() {
    assert(m_stores_outstanding > 0);
    m_stores_outstanding--;
  }

  unsigned num_inst_in_buffer() const {
    unsigned count = 0;
    for (unsigned i = 0; i < IBUFFER_SIZE; i++) {
      if (m_ibuffer[i].m_valid) count++;
    }
    return count;
  }
  unsigned num_inst_in_pipeline() const { return m_inst_in_pipeline; }
  unsigned num_issued_inst_in_pipeline() const {
    return (num_inst_in_pipeline() - num_inst_in_buffer());
  }
  bool inst_in_pipeline() const { return m_inst_in_pipeline > 0; }
  void inc_inst_in_pipeline() { m_inst_in_pipeline++; }
  void dec_inst_in_pipeline() {
    assert(m_inst_in_pipeline > 0);
    m_inst_in_pipeline--;
  }

  unsigned long long get_streamID() const { return m_streamID; }
  unsigned get_cta_id() const { return m_cta_id; }

  unsigned get_dynamic_warp_id() const { return m_dynamic_warp_id; }
  unsigned get_warp_id() const { return m_warp_id; }

  bool instruction_dependency_ready(const inst_t &inst,
                                    uint64_t cycle) {
    return m_instruction_dependencies.register_results_ready(inst, cycle) &&
           m_instruction_dependencies.ready(inst.get_dependency_control(),
                                            cycle, inst.op);
  }
  bool instruction_control_delay_ready(uint64_t cycle) const {
    return m_instruction_dependencies.control_delay_ready(cycle);
  }
  uint8_t instruction_pending_wait_mask(const inst_t &inst,
                                        uint64_t cycle) {
    return m_instruction_dependencies.pending_wait_mask(
        inst.get_dependency_control(), cycle, inst.op);
  }
  void instruction_dependency_issue(const warp_inst_t &inst,
                                    uint64_t cycle) {
    m_instruction_dependencies.issue_register_results(
        inst, inst.get_active_mask().any(), cycle);
    m_instruction_dependencies.issue(inst.get_dependency_control(),
                                     inst.get_uid(),
                                     inst.get_active_mask().any(), cycle);
  }
  void instruction_dependency_hold_write_barrier_until(
      const warp_inst_t &inst, uint64_t visible_cycle) {
    m_instruction_dependencies.hold_write_barrier_until(
        inst.get_dependency_control(), inst.get_uid(), visible_cycle);
  }
  void instruction_dependency_begin_service(
      const warp_inst_t &inst, uint64_t cycle,
      unsigned sfu_to_sp_forwarding_latency,
      unsigned variable_read_barrier_latency) {
    m_instruction_dependencies.begin_service(
        inst.get_dependency_control(), inst.get_uid(), inst.op, cycle,
        sfu_to_sp_forwarding_latency, variable_read_barrier_latency);
  }
  void instruction_dependency_operands_read(const warp_inst_t &inst,
                                            uint64_t cycle,
                                            bool defer_read_barrier) {
    m_instruction_dependencies.operands_read(inst.get_dependency_control(),
                                             inst.get_uid(), cycle,
                                             defer_read_barrier);
  }
  void instruction_dependency_complete(const warp_inst_t &inst,
                                       uint64_t cycle) {
    m_instruction_dependencies.complete(inst.get_dependency_control(),
                                        inst.get_uid(), cycle);
  }

  class shader_core_ctx *get_shader() { return m_shader; }

 private:
  static const unsigned IBUFFER_SIZE = 2;
  class shader_core_ctx *m_shader;
  unsigned long long m_streamID;
  unsigned m_cta_id;
  unsigned m_warp_id;
  unsigned m_warp_size;
  unsigned m_dynamic_warp_id;

  address_type m_next_pc;
  unsigned n_completed;  // number of threads in warp completed
  std::bitset<MAX_WARP_SIZE> m_active_threads;

  bool m_imiss_pending;

  struct ibuffer_entry {
    ibuffer_entry() {
      m_valid = false;
      m_inst = NULL;
    }
    const warp_inst_t *m_inst;
    bool m_valid;
  };

  warp_inst_t m_inst_at_barrier;
  ibuffer_entry m_ibuffer[IBUFFER_SIZE];
  unsigned m_next;

  unsigned m_n_async_atomic;
  unsigned m_n_atomic;  // number of outstanding atomic operations
  bool m_membar;        // if true, warp is waiting at memory barrier

  bool m_done_exit;  // true once thread exit has been registered for threads in
                     // this warp

  unsigned long long m_last_fetch;
  uint64_t m_instruction_fetch_ready_cycle;

  flash_gpgpu_sim::tma_instruction_issue_hold_t m_tma_instruction_issue_hold;
  flash_gpgpu_sim::tma_issue_timing_t m_tma_issue_timing;
  flash_gpgpu_sim::tma_issue_timing_t m_tensormap_issue_timing;
  flash_gpgpu_sim::shared_load_issue_timing_t m_shared_load_issue_timing;
  flash_gpgpu_sim::shared_store_issue_timing_t m_shared_store_issue_timing;

  unsigned m_stores_outstanding;  // number of store requests sent but not yet
                                  // acknowledged
  unsigned m_inst_in_pipeline;
  flash_gpgpu_sim::instruction_dependency_tracker m_instruction_dependencies;

  // Jin: cdp support
 public:
  unsigned int m_cdp_latency;
  bool m_cdp_dummy;

  // Ni: LDGDEPBAR barrier support
 public:
  unsigned int m_ldgdepbar_id;  // LDGDEPBAR barrier ID
  unsigned int m_ldgdepbar_buf_base_id;
  std::vector<std::vector<warp_inst_t>>
      m_ldgdepbar_buf;  // LDGDEPBAR barrier buffer
  unsigned int m_depbar_start_id;
  unsigned int m_depbar_group;
  bool m_waiting_ldgsts;  // Ni: Whether the warp is waiting for the LDGSTS
                          // instrs to finish
};

inline unsigned hw_tid_from_wid(unsigned wid, unsigned warp_size, unsigned i) {
  return wid * warp_size + i;
};
inline unsigned wid_from_hw_tid(unsigned tid, unsigned warp_size) {
  return tid / warp_size;
};

const unsigned WARP_PER_CTA_MAX = 64;
#define WGMMA_WARPGROUP_SIZE 4
typedef std::bitset<WARP_PER_CTA_MAX> warp_set_t;

unsigned register_bank(int regnum, int wid, unsigned num_banks,
                       bool sub_core_model, unsigned banks_per_sched,
                       unsigned sched_id);

class shader_core_ctx;
class shader_core_config;
class shader_core_stats;

enum scheduler_prioritization_type {
  SCHEDULER_PRIORITIZATION_LRR = 0,   // Loose Round Robin
  SCHEDULER_PRIORITIZATION_SRR,       // Strict Round Robin
  SCHEDULER_PRIORITIZATION_GTO,       // Greedy Then Oldest
  SCHEDULER_PRIORITIZATION_GTLRR,     // Greedy Then Loose Round Robin
  SCHEDULER_PRIORITIZATION_GTY,       // Greedy Then Youngest
  SCHEDULER_PRIORITIZATION_OLDEST,    // Oldest First
  SCHEDULER_PRIORITIZATION_YOUNGEST,  // Youngest First
};

// Each of these corresponds to a string value in the gpgpsim.config file
// For example - to specify the LRR scheudler the config must contain lrr
enum concrete_scheduler {
  CONCRETE_SCHEDULER_LRR = 0,
  CONCRETE_SCHEDULER_GTO,
  CONCRETE_SCHEDULER_TWO_LEVEL_ACTIVE,
  CONCRETE_SCHEDULER_RRR,
  CONCRETE_SCHEDULER_WARP_LIMITING,
  CONCRETE_SCHEDULER_OLDEST_FIRST,
  NUM_CONCRETE_SCHEDULERS
};

class scheduler_unit {  // this can be copied freely, so can be used in std
                        // containers.
 public:
  scheduler_unit(shader_core_stats *stats, shader_core_ctx *shader,
                 Scoreboard *scoreboard, simt_stack **simt,
                 std::vector<shd_warp_t *> *warp, register_set *sp_out,
                 register_set *dp_out, register_set *sfu_out,
                 register_set *int_out, register_set *tensor_core_out,
                 std::vector<register_set *> &spec_cores_out,
                 register_set *mem_out, register_set *tma_out,
                 register_set *cp_async_out, register_set *tensormap_out,
                 int id)
      : m_supervised_warps(),
        m_stats(stats),
        m_shader(shader),
        m_scoreboard(scoreboard),
        m_simt_stack(simt),
        /*m_pipeline_reg(pipe_regs),*/ m_warp(warp),
        m_sp_out(sp_out),
        m_dp_out(dp_out),
        m_sfu_out(sfu_out),
        m_int_out(int_out),
        m_tensor_core_out(tensor_core_out),
        m_tma_out(tma_out),
        m_cp_async_out(cp_async_out),
        m_tensormap_out(tensormap_out),
        m_mem_out(mem_out),
        m_spec_cores_out(spec_cores_out),
        m_id(id) {}
  virtual ~scheduler_unit() {}
  virtual void add_supervised_warp_id(int i) {
    m_supervised_warps.push_back(&warp(i));
  }
  virtual void done_adding_supervised_warps() {
    m_last_supervised_issued = m_supervised_warps.end();
  }

  // The core scheduler cycle method is meant to be common between
  // all the derived schedulers.  The scheduler's behaviour can be
  // modified by changing the contents of the m_next_cycle_prioritized_warps
  // list.
  void cycle();

  // These are some common ordering fucntions that the
  // higher order schedulers can take advantage of
  template <typename T>
  void order_lrr(
      typename std::vector<T> &result_list,
      const typename std::vector<T> &input_list,
      const typename std::vector<T>::const_iterator &last_issued_from_input,
      unsigned num_warps_to_add);
  template <typename T>
  void order_rrr(
      typename std::vector<T> &result_list,
      const typename std::vector<T> &input_list,
      const typename std::vector<T>::const_iterator &last_issued_from_input,
      unsigned num_warps_to_add);

  enum OrderingType {
    // The item that issued last is prioritized first then the sorted result
    // of the priority_function
    ORDERING_GREEDY_THEN_PRIORITY_FUNC = 0,
    // No greedy scheduling based on last to issue. Only the priority function
    // determines priority
    ORDERED_PRIORITY_FUNC_ONLY,
    NUM_ORDERING,
  };
  template <typename U>
  void order_by_priority(
      std::vector<U> &result_list, const typename std::vector<U> &input_list,
      const typename std::vector<U>::const_iterator &last_issued_from_input,
      unsigned num_warps_to_add, OrderingType age_ordering,
      bool (*priority_func)(U lhs, U rhs));
  static bool sort_warps_by_oldest_dynamic_id(shd_warp_t *lhs, shd_warp_t *rhs);

  // Derived classes can override this function to populate
  // m_supervised_warps with their scheduling policies
  virtual void order_warps() = 0;

  int get_schd_id() const { return m_id; }

 protected:
  virtual void do_on_warp_issued(
      unsigned warp_id, unsigned num_issued,
      const std::vector<shd_warp_t *>::const_iterator &prioritized_iter);
  void do_on_warpgroup_issued(
      const unsigned *warp_ids, unsigned count, unsigned num_issued,
      const std::vector<shd_warp_t *>::const_iterator &prioritized_iter);
  bool is_wgmma_mma_async(const warp_inst_t *inst) const;
  bool is_wgmma_async_group_control(const warp_inst_t *inst) const;
  bool is_wgmma_warpgroup_instruction(const warp_inst_t *inst) const;
  bool get_wgmma_warpgroup(unsigned warp_id, const warp_inst_t *inst,
                           unsigned *warp_ids, unsigned *count);
  bool wgmma_warpgroup_ready(const unsigned *warp_ids, unsigned count,
                              const warp_inst_t *inst,
                              const char **reason = NULL);
  unsigned get_wgmma_wait_group_num(const warp_inst_t *inst) const;
  inline int get_sid() const;

 protected:
  shd_warp_t &warp(int i);

  // This is the prioritized warp list that is looped over each cycle to
  // determine which warp gets to issue.
  std::vector<shd_warp_t *> m_next_cycle_prioritized_warps;
  // The m_supervised_warps list is all the warps this scheduler is supposed to
  // arbitrate between.  This is useful in systems where there is more than
  // one warp scheduler. In a single scheduler system, this is simply all
  // the warps assigned to this core.
  std::vector<shd_warp_t *> m_supervised_warps;
  // This is the iterator pointer to the last supervised warp you issued
  std::vector<shd_warp_t *>::const_iterator m_last_supervised_issued;
  shader_core_stats *m_stats;
  shader_core_ctx *m_shader;
  // these things should become accessors: but would need a bigger rearchitect
  // of how shader_core_ctx interacts with its parts.
  Scoreboard *m_scoreboard;
  simt_stack **m_simt_stack;
  // warp_inst_t** m_pipeline_reg;
  std::vector<shd_warp_t *> *m_warp;
  register_set *m_sp_out;
  register_set *m_dp_out;
  register_set *m_sfu_out;
  register_set *m_int_out;
  register_set *m_tensor_core_out;
  register_set *m_tma_out;
  register_set *m_cp_async_out;
  register_set *m_tensormap_out;
  register_set *m_mem_out;
  std::vector<register_set *> &m_spec_cores_out;
  unsigned m_num_issued_last_cycle;
  unsigned m_current_turn_warp;

  int m_id;
};

class lrr_scheduler : public scheduler_unit {
 public:
  lrr_scheduler(shader_core_stats *stats, shader_core_ctx *shader,
                Scoreboard *scoreboard, simt_stack **simt,
                std::vector<shd_warp_t *> *warp, register_set *sp_out,
                register_set *dp_out, register_set *sfu_out,
                register_set *int_out, register_set *tensor_core_out,
                std::vector<register_set *> &spec_cores_out,
                register_set *mem_out, register_set *tma_out,
                register_set *cp_async_out, register_set *tensormap_out,
                int id)
      : scheduler_unit(stats, shader, scoreboard, simt, warp, sp_out, dp_out,
                       sfu_out, int_out, tensor_core_out, spec_cores_out,
                       mem_out, tma_out, cp_async_out, tensormap_out, id) {}
  virtual ~lrr_scheduler() {}
  virtual void order_warps();
  virtual void done_adding_supervised_warps() {
    m_last_supervised_issued = m_supervised_warps.end();
  }
};

class rrr_scheduler : public scheduler_unit {
 public:
  rrr_scheduler(shader_core_stats *stats, shader_core_ctx *shader,
                Scoreboard *scoreboard, simt_stack **simt,
                std::vector<shd_warp_t *> *warp, register_set *sp_out,
                register_set *dp_out, register_set *sfu_out,
                register_set *int_out, register_set *tensor_core_out,
                std::vector<register_set *> &spec_cores_out,
                register_set *mem_out, register_set *tma_out,
                register_set *cp_async_out, register_set *tensormap_out,
                int id)
      : scheduler_unit(stats, shader, scoreboard, simt, warp, sp_out, dp_out,
                       sfu_out, int_out, tensor_core_out, spec_cores_out,
                       mem_out, tma_out, cp_async_out, tensormap_out, id) {}
  virtual ~rrr_scheduler() {}
  virtual void order_warps();
  virtual void done_adding_supervised_warps() {
    m_last_supervised_issued = m_supervised_warps.end();
  }
};

class gto_scheduler : public scheduler_unit {
 public:
  gto_scheduler(shader_core_stats *stats, shader_core_ctx *shader,
                Scoreboard *scoreboard, simt_stack **simt,
                std::vector<shd_warp_t *> *warp, register_set *sp_out,
                register_set *dp_out, register_set *sfu_out,
                register_set *int_out, register_set *tensor_core_out,
                std::vector<register_set *> &spec_cores_out,
                register_set *mem_out, register_set *tma_out,
                register_set *cp_async_out, register_set *tensormap_out,
                int id)
      : scheduler_unit(stats, shader, scoreboard, simt, warp, sp_out, dp_out,
                       sfu_out, int_out, tensor_core_out, spec_cores_out,
                       mem_out, tma_out, cp_async_out, tensormap_out, id) {}
  virtual ~gto_scheduler() {}
  virtual void order_warps();
  virtual void done_adding_supervised_warps() {
    m_last_supervised_issued = m_supervised_warps.begin();
  }
};

class oldest_scheduler : public scheduler_unit {
 public:
  oldest_scheduler(shader_core_stats *stats, shader_core_ctx *shader,
                   Scoreboard *scoreboard, simt_stack **simt,
                   std::vector<shd_warp_t *> *warp, register_set *sp_out,
                   register_set *dp_out, register_set *sfu_out,
                   register_set *int_out, register_set *tensor_core_out,
                   std::vector<register_set *> &spec_cores_out,
                   register_set *mem_out, register_set *tma_out,
                   register_set *cp_async_out, register_set *tensormap_out,
                   int id)
      : scheduler_unit(stats, shader, scoreboard, simt, warp, sp_out, dp_out,
                       sfu_out, int_out, tensor_core_out, spec_cores_out,
                       mem_out, tma_out, cp_async_out, tensormap_out, id) {}
  virtual ~oldest_scheduler() {}
  virtual void order_warps();
  virtual void done_adding_supervised_warps() {
    m_last_supervised_issued = m_supervised_warps.begin();
  }
};

class two_level_active_scheduler : public scheduler_unit {
 public:
  two_level_active_scheduler(shader_core_stats *stats, shader_core_ctx *shader,
                             Scoreboard *scoreboard, simt_stack **simt,
                             std::vector<shd_warp_t *> *warp,
                             register_set *sp_out, register_set *dp_out,
                             register_set *sfu_out, register_set *int_out,
                             register_set *tensor_core_out,
                             std::vector<register_set *> &spec_cores_out,
                             register_set *mem_out, register_set *tma_out,
                             register_set *cp_async_out,
                             register_set *tensormap_out, int id,
                             char *config_str)
      : scheduler_unit(stats, shader, scoreboard, simt, warp, sp_out, dp_out,
                       sfu_out, int_out, tensor_core_out, spec_cores_out,
                       mem_out, tma_out, cp_async_out, tensormap_out, id),
        m_pending_warps() {
    unsigned inner_level_readin;
    unsigned outer_level_readin;
    int ret =
        sscanf(config_str, "two_level_active:%d:%d:%d", &m_max_active_warps,
               &inner_level_readin, &outer_level_readin);
    assert(3 == ret);
    m_inner_level_prioritization =
        (scheduler_prioritization_type)inner_level_readin;
    m_outer_level_prioritization =
        (scheduler_prioritization_type)outer_level_readin;
  }
  virtual ~two_level_active_scheduler() {}
  virtual void order_warps();
  void add_supervised_warp_id(int i) {
    if (m_next_cycle_prioritized_warps.size() < m_max_active_warps) {
      m_next_cycle_prioritized_warps.push_back(&warp(i));
    } else {
      m_pending_warps.push_back(&warp(i));
    }
  }
  virtual void done_adding_supervised_warps() {
    m_last_supervised_issued = m_supervised_warps.begin();
  }

 protected:
  virtual void do_on_warp_issued(
      unsigned warp_id, unsigned num_issued,
      const std::vector<shd_warp_t *>::const_iterator &prioritized_iter);

 private:
  std::deque<shd_warp_t *> m_pending_warps;
  scheduler_prioritization_type m_inner_level_prioritization;
  scheduler_prioritization_type m_outer_level_prioritization;
  unsigned m_max_active_warps;
};

// Static Warp Limiting Scheduler
class swl_scheduler : public scheduler_unit {
 public:
  swl_scheduler(shader_core_stats *stats, shader_core_ctx *shader,
                Scoreboard *scoreboard, simt_stack **simt,
                std::vector<shd_warp_t *> *warp, register_set *sp_out,
                register_set *dp_out, register_set *sfu_out,
                register_set *int_out, register_set *tensor_core_out,
                std::vector<register_set *> &spec_cores_out,
                register_set *mem_out, register_set *tma_out,
                register_set *cp_async_out, register_set *tensormap_out,
                int id, char *config_string);
  virtual ~swl_scheduler() {}
  virtual void order_warps();
  virtual void done_adding_supervised_warps() {
    m_last_supervised_issued = m_supervised_warps.begin();
  }

 protected:
  scheduler_prioritization_type m_prioritization;
  unsigned m_num_warps_to_limit;
};

class opndcoll_rfu_t {  // operand collector based register file unit
  friend class OperandCollectorAllocationTest;
 public:
  // constructors
  opndcoll_rfu_t() {
    m_num_banks = 0;
    m_shader = NULL;
    m_initialized = false;
    m_rf_read_bytes_remaining = 0;
  }
  void add_cu_set(unsigned cu_set, unsigned num_cu, unsigned num_dispatch);
  typedef std::vector<register_set *> port_vector_t;
  typedef std::vector<unsigned int> uint_vector_t;
  void add_port(port_vector_t &input, port_vector_t &ouput,
                uint_vector_t cu_sets);
  void init(unsigned num_banks, shader_core_ctx *shader);

  // modifiers
  bool writeback(warp_inst_t &warp);
  void begin_cycle();
  unsigned rf_read_budget_remaining() const;
  unsigned consume_rf_read_budget(unsigned bytes);

  void step() {
    dispatch_ready_cu();
    allocate_reads();
    for (unsigned p = 0; p < m_in_ports.size(); p++) allocate_cu(p);
    process_banks();
  }

  void dump(FILE *fp) const {
    fprintf(fp, "\n");
    fprintf(fp, "Operand Collector State:\n");
    for (unsigned n = 0; n < m_cu.size(); n++) {
      fprintf(fp, "   CU-%2u: ", n);
      m_cu[n]->dump(fp, m_shader);
    }
    m_arbiter.dump(fp);
  }

  shader_core_ctx *shader_core() { return m_shader; }

 private:
  void process_banks() { m_arbiter.reset_alloction(); }

  void init_collector_units(const core_config *config);
  void dispatch_ready_cu();
  void allocate_cu(unsigned port);
  void allocate_reads();

  // types

  class collector_unit_t;

  class op_t {
   public:
    op_t() { m_valid = false; }
    op_t(collector_unit_t *cu, unsigned op, unsigned reg, unsigned num_banks,
         bool sub_core_model, unsigned banks_per_sched, unsigned sched_id) {
      m_valid = true;
      m_warp = NULL;
      m_cu = cu;
      m_operand = op;
      m_register = reg;
      m_shced_id = sched_id;
      m_bank = register_bank(reg, cu->get_warp_id(), num_banks, sub_core_model,
                             banks_per_sched, sched_id);
    }
    op_t(const warp_inst_t *warp, unsigned reg, unsigned num_banks,
         bool sub_core_model, unsigned banks_per_sched, unsigned sched_id) {
      m_valid = true;
      m_warp = warp;
      m_register = reg;
      m_cu = NULL;
      m_operand = -1;
      m_shced_id = sched_id;
      m_bank = register_bank(reg, warp->warp_id(), num_banks, sub_core_model,
                             banks_per_sched, sched_id);
    }

    // accessors
    bool valid() const { return m_valid; }
    unsigned get_reg() const {
      assert(m_valid);
      return m_register;
    }
    unsigned get_wid() const {
      if (m_warp)
        return m_warp->warp_id();
      else if (m_cu)
        return m_cu->get_warp_id();
      else
        abort();
    }
    unsigned get_sid() const { return m_shced_id; }
    unsigned get_active_count() const {
      if (m_warp)
        return m_warp->active_count();
      else if (m_cu)
        return m_cu->get_active_count();
      else
        abort();
    }
    const active_mask_t &get_active_mask() {
      if (m_warp)
        return m_warp->get_active_mask();
      else if (m_cu)
        return m_cu->get_active_mask();
      else
        abort();
    }
    unsigned get_sp_op() const {
      if (m_warp)
        return m_warp->sp_op;
      else if (m_cu)
        return m_cu->get_sp_op();
      else
        abort();
    }
    unsigned get_oc_id() const { return m_cu->get_id(); }
    unsigned get_bank() const { return m_bank; }
    unsigned get_operand() const { return m_operand; }
    void dump(FILE *fp) const {
      if (m_cu)
        fprintf(fp, " <R%u, CU:%u, w:%02u> ", m_register, m_cu->get_id(),
                m_cu->get_warp_id());
      else if (!m_warp->empty())
        fprintf(fp, " <R%u, wid:%02u> ", m_register, m_warp->warp_id());
    }
    std::string get_reg_string() const {
      char buffer[64];
      snprintf(buffer, 64, "R%u", m_register);
      return std::string(buffer);
    }

    // modifiers
    void reset() { m_valid = false; }

   private:
    bool m_valid;
    collector_unit_t *m_cu;
    const warp_inst_t *m_warp;
    unsigned m_operand;  // operand offset in instruction. e.g., add r1,r2,r3;
                         // r2 is oprd 0, r3 is 1 (r1 is dst)
    unsigned m_register;
    unsigned m_bank;
    unsigned m_shced_id;  // scheduler id that has issued this inst
  };

  enum alloc_t {
    NO_ALLOC,
    READ_ALLOC,
    WRITE_ALLOC,
  };

  class allocation_t {
   public:
    allocation_t() { m_allocation = NO_ALLOC; }
    bool is_read() const { return m_allocation == READ_ALLOC; }
    bool is_write() const { return m_allocation == WRITE_ALLOC; }
    bool is_free() const { return m_allocation == NO_ALLOC; }
    void dump(FILE *fp) const {
      if (m_allocation == NO_ALLOC) {
        fprintf(fp, "<free>");
      } else if (m_allocation == READ_ALLOC) {
        fprintf(fp, "rd: ");
        m_op.dump(fp);
      } else if (m_allocation == WRITE_ALLOC) {
        fprintf(fp, "wr: ");
        m_op.dump(fp);
      }
      fprintf(fp, "\n");
    }
    void alloc_read(const op_t &op) {
      assert(is_free());
      m_allocation = READ_ALLOC;
      m_op = op;
    }
    void alloc_write(const op_t &op) {
      assert(is_free());
      m_allocation = WRITE_ALLOC;
      m_op = op;
    }
    void reset() { m_allocation = NO_ALLOC; }

   private:
    enum alloc_t m_allocation;
    op_t m_op;
  };

  class arbiter_t {
   public:
    // constructors
    arbiter_t() {
      m_queue = NULL;
      m_allocated_bank = NULL;
      m_allocator_rr_head = NULL;
      _inmatch = NULL;
      _outmatch = NULL;
      _request = NULL;
      m_last_cu = 0;
    }
    void init(unsigned num_cu, unsigned num_banks) {
      assert(num_cu > 0);
      assert(num_banks > 0);
      m_num_collectors = num_cu;
      m_num_banks = num_banks;
      _inmatch = new int[m_num_banks];
      _outmatch = new int[m_num_collectors];
      _request = new int *[m_num_banks];
      for (unsigned i = 0; i < m_num_banks; i++)
        _request[i] = new int[m_num_collectors];
      m_queue = new std::list<op_t>[num_banks];
      m_allocated_bank = new allocation_t[num_banks];
      m_allocator_rr_head = new unsigned[num_cu];
      for (unsigned n = 0; n < num_cu; n++)
        m_allocator_rr_head[n] = n % num_banks;
      reset_alloction();
    }

    // accessors
    void dump(FILE *fp) const {
      fprintf(fp, "\n");
      fprintf(fp, "  Arbiter State:\n");
      fprintf(fp, "  requests:\n");
      for (unsigned b = 0; b < m_num_banks; b++) {
        fprintf(fp, "    bank %u : ", b);
        std::list<op_t>::const_iterator o = m_queue[b].begin();
        for (; o != m_queue[b].end(); o++) {
          o->dump(fp);
        }
        fprintf(fp, "\n");
      }
      fprintf(fp, "  grants:\n");
      for (unsigned b = 0; b < m_num_banks; b++) {
        fprintf(fp, "    bank %u : ", b);
        m_allocated_bank[b].dump(fp);
      }
      fprintf(fp, "\n");
    }

    // modifiers
    std::list<op_t> allocate_reads(unsigned max_grants);

    void add_read_requests(collector_unit_t *cu) {
      const op_t *src = cu->get_operands();
      for (unsigned i = 0; i < MAX_REG_OPERANDS * 2; i++) {
        const op_t &op = src[i];
        if (op.valid()) {
          unsigned bank = op.get_bank();
          m_queue[bank].push_back(op);
        }
      }
    }
    bool bank_idle(unsigned bank) const {
      return m_allocated_bank[bank].is_free();
    }
    void allocate_bank_for_write(unsigned bank, const op_t &op) {
      assert(bank < m_num_banks);
      m_allocated_bank[bank].alloc_write(op);
    }
    void allocate_for_read(unsigned bank, const op_t &op) {
      assert(bank < m_num_banks);
      m_allocated_bank[bank].alloc_read(op);
    }
    void reset_alloction() {
      for (unsigned b = 0; b < m_num_banks; b++) m_allocated_bank[b].reset();
    }

   private:
    unsigned m_num_banks;
    unsigned m_num_collectors;

    allocation_t *m_allocated_bank;  // bank # -> register that wins
    std::list<op_t> *m_queue;

    unsigned *
        m_allocator_rr_head;  // cu # -> next bank to check for request (rr-arb)
    unsigned m_last_cu;       // first cu to check while arb-ing banks (rr)

    int *_inmatch;
    int *_outmatch;
    int **_request;
  };

  class input_port_t {
   public:
    input_port_t(port_vector_t &input, port_vector_t &output,
                 uint_vector_t cu_sets)
        : m_in(input), m_out(output), m_cu_sets(cu_sets) {
      assert(input.size() == output.size());
      assert(not m_cu_sets.empty());
    }
    // private:
    port_vector_t m_in, m_out;
    uint_vector_t m_cu_sets;
  };

  class collector_unit_t {
   public:
    // constructors
    collector_unit_t() {
      m_free = true;
      m_warp = NULL;
      m_output_register = NULL;
      m_src_op = new op_t[MAX_REG_OPERANDS * 2];
      m_not_ready.reset();
      m_warp_id = -1;
      m_num_banks = 0;
    }
    // accessors
    bool ready() const;
    const op_t *get_operands() const { return m_src_op; }
    void dump(FILE *fp, const shader_core_ctx *shader) const;

    unsigned get_warp_id() const { return m_warp_id; }
    unsigned get_active_count() const { return m_warp->active_count(); }
    const active_mask_t &get_active_mask() const {
      return m_warp->get_active_mask();
    }
    const warp_inst_t &get_warp_inst() const { return *m_warp; }
    bool operands_ready() const { return m_not_ready.none(); }
    unsigned get_sp_op() const { return m_warp->sp_op; }
    unsigned get_id() const { return m_cuid; }  // returns CU hw id
    unsigned get_reg_id() const { return m_reg_id; }

    // modifiers
    void init(unsigned n, unsigned num_banks, const core_config *config,
              opndcoll_rfu_t *rfu, bool m_sub_core_model, unsigned reg_id,
              unsigned num_banks_per_sched);
    bool allocate(register_set *pipeline_reg, register_set *output_reg);

    void collect_operand(unsigned op) { m_not_ready.reset(op); }
    unsigned get_num_operands() const { return m_warp->get_num_operands(); }
    unsigned get_num_regs() const { return m_warp->get_num_regs(); }
    void dispatch();
    bool is_free() { return m_free; }

   private:
    bool m_free;
    unsigned m_cuid;  // collector unit hw id
    unsigned m_warp_id;
    warp_inst_t *m_warp;
    register_set
        *m_output_register;  // pipeline register to issue to when ready
    op_t *m_src_op;
    std::bitset<MAX_REG_OPERANDS * 2> m_not_ready;
    unsigned m_num_banks;
    opndcoll_rfu_t *m_rfu;

    unsigned m_num_banks_per_sched;
    bool m_sub_core_model;
    unsigned m_reg_id;  // if sub_core_model enabled, limit regs this cu can r/w
  };

  class dispatch_unit_t {
   public:
    dispatch_unit_t(std::vector<collector_unit_t> *cus) {
      m_last_cu = 0;
      m_collector_units = cus;
      m_num_collectors = (*cus).size();
      m_next_cu = 0;
    }
    void init(bool sub_core_model, unsigned num_warp_scheds) {
      m_sub_core_model = sub_core_model;
      m_num_warp_scheds = num_warp_scheds;
      if (m_sub_core_model) {
        assert(num_warp_scheds && m_num_collectors >= num_warp_scheds &&
               m_num_collectors % num_warp_scheds == 0);
        m_next_local_cu.assign(num_warp_scheds, 0);
      }
    }

    collector_unit_t *find_ready() {
      if (m_sub_core_model) {
        // Rotate both between subcores and within each subcore. Restarting
        // each partition at its first slot can starve continuously ready
        // higher slots when the low slot is repeatedly replenished.
        const unsigned width = m_num_collectors / m_num_warp_scheds;
        const unsigned first_partition = (m_last_cu / width + 1) % m_num_warp_scheds;
        for (unsigned p = 0; p < m_num_warp_scheds; ++p) {
          const unsigned partition = (first_partition + p) % m_num_warp_scheds;
          for (unsigned n = 0; n < width; ++n) {
            const unsigned local = (m_next_local_cu[partition] + n) % width;
            const unsigned c = partition * width + local;
            if ((*m_collector_units)[c].ready()) {
              m_last_cu = c;
              m_next_local_cu[partition] = (local + 1) % width;
              return &((*m_collector_units)[c]);
            }
          }
        }
      } else {
        // Preserve the non-partitioned round-robin order.
        for (unsigned n = 0; n < m_num_collectors; ++n) {
          const unsigned c = (m_last_cu + n + 1) % m_num_collectors;
          if ((*m_collector_units)[c].ready()) {
            m_last_cu = c;
            return &((*m_collector_units)[c]);
          }
        }
      }
      return NULL;
    }

   private:
    unsigned m_num_collectors;
    std::vector<collector_unit_t> *m_collector_units;
    unsigned m_last_cu;  // dispatch ready cu's rr
    unsigned m_next_cu;  // for initialization
    bool m_sub_core_model;
    unsigned m_num_warp_scheds;
    std::vector<unsigned> m_next_local_cu;
  };

  // opndcoll_rfu_t data members
  bool m_initialized;

  unsigned m_num_collector_sets;
  // unsigned m_num_collectors;
  unsigned m_num_banks;
  unsigned m_warp_size;
  std::vector<collector_unit_t *> m_cu;
  arbiter_t m_arbiter;

  unsigned m_num_banks_per_sched;
  unsigned m_num_warp_scheds;
  bool sub_core_model;
  unsigned m_rf_read_bytes_remaining;

  // unsigned m_num_ports;
  // std::vector<warp_inst_t**> m_input;
  // std::vector<warp_inst_t**> m_output;
  // std::vector<unsigned> m_num_collector_units;
  // warp_inst_t **m_alu_port;

  std::vector<input_port_t> m_in_ports;
  typedef std::map<unsigned /* collector set */,
                   std::vector<collector_unit_t> /*collector sets*/>
      cu_sets_t;
  cu_sets_t m_cus;
  std::vector<dispatch_unit_t> m_dispatch_units;

  // typedef std::map<warp_inst_t**/*port*/,dispatch_unit_t> port_to_du_t;
  // port_to_du_t                     m_dispatch_units;
  // std::map<warp_inst_t**,std::list<collector_unit_t*> > m_free_cu;
  shader_core_ctx *m_shader;
};

enum barrier_wait_type_t {
  BARRIER_WAIT_BAR_SYNC,     // regular bar.sync / bar.red
  BARRIER_WAIT_MBARRIER,     // mbarrier.try_wait (TMA)
  BARRIER_WAIT_BULK_GROUP,   // cp.async.bulk.wait_group (TMA)
  BARRIER_WAIT_CP_ASYNC_GROUP,  // cp.async.wait_group
  BARRIER_WAIT_WGMMA_GROUP,  // wgmma.wait_group
  BARRIER_WAIT_TCGEN05,       // tcgen05.wait::ld/st
  BARRIER_WAIT_CLUSTER,       // barrier.cluster.wait
  BARRIER_WAIT_WGMMA_ARRIVAL,  // warp arrived before its WGMMA peers
};

static inline const char *barrier_wait_type_name(barrier_wait_type_t type) {
  switch (type) {
  case BARRIER_WAIT_BAR_SYNC:
    return "bar_sync";
  case BARRIER_WAIT_MBARRIER:
    return "mbarrier";
  case BARRIER_WAIT_BULK_GROUP:
    return "bulk_group";
  case BARRIER_WAIT_CP_ASYNC_GROUP:
    return "cp_async_group";
  case BARRIER_WAIT_WGMMA_GROUP:
    return "wgmma_group";
  case BARRIER_WAIT_TCGEN05:
    return "tcgen05";
  case BARRIER_WAIT_CLUSTER:
    return "cluster";
  case BARRIER_WAIT_WGMMA_ARRIVAL:
    return "wgmma_arrival";
  }
  return "unknown";
}

class barrier_set_t {
 public:
  barrier_set_t(shader_core_ctx *shader, unsigned max_warps_per_core,
                unsigned max_cta_per_core, unsigned max_barriers_per_cta,
                unsigned warp_size);

  // during cta allocation
  void allocate_barrier(unsigned cta_id, warp_set_t warps);

  // during cta deallocation
  void deallocate_barrier(unsigned cta_id);

  // cleanup mbarriers for a CTA when it completes
  void cleanup_cta_mbarriers(unsigned cta_id);

  void initialize_native_stored_barrier(unsigned cta_id, unsigned warp_id,
                                        unsigned address, unsigned count,
                                        bool parity);
  void reset_mbarrier();

  typedef std::map<unsigned, warp_set_t> cta_to_warp_t;
  typedef std::map<unsigned, warp_set_t>
      bar_id_to_warp_t; /*set of warps reached a specific barrier id*/
  typedef std::map<std::pair<unsigned, unsigned>, unsigned>
      bar_id_to_count_t; /*arrived thread count keyed by (cta_id, bar_id)*/

  // individual warp hits barrier
  void warp_reaches_barrier(unsigned cta_id, unsigned warp_id,
                            warp_inst_t *inst);

  // individual warp hits mbarrier
  void warp_reaches_mbarrier_ptx(unsigned cta_id, unsigned warp_id,
                                 const ptx_instruction *static_inst,
                                 const warp_inst_t *dynamic_inst,
                                 const active_mask_t &active_mask,
                                 unsigned dynamic_warp_id);
  void warp_reaches_mbarrier(unsigned cta_id, unsigned warp_id,
                             const warp_inst_t &inst,
                             const active_mask_t &active_mask,
                             const ptx_instruction *static_inst = nullptr,
                             unsigned dynamic_warp_id = 0);
  // complete_tx for TMA usages
  void complete_tx(unsigned cta_id, unsigned warp_id, uint32_t mbarrier_addr,
                   uint32_t completed_tx_count);

  void prepare_mbarrier_async_arrival(unsigned cta_id, unsigned warp_id,
                                      uint32_t mbarrier_addr,
                                      bool increment_pending);
  void arrive_mbarrier_async(unsigned cta_id, unsigned warp_id,
                             uint32_t mbarrier_addr);

  // Peer-side complete for TMA .shared::cluster: no-op only if the CTA has
  // no mbarrier at addr; retain completions that precede expect_tx.
  void try_complete_tx_if_pending(unsigned cta_id, uint32_t mbarrier_addr,
                                  uint32_t completed_tx_count);

  // Remote arrive / expect_tx applied on the owner CTA (DSM fabric path).
  void remote_arrive(unsigned cta_id, uint32_t mbarrier_addr,
                     uint32_t arrival_count);
  void remote_expect_tx(unsigned cta_id, uint32_t mbarrier_addr,
                        uint32_t expected_tx_count);
  // Remote try_wait interest list; returns true if already satisfied.
  bool register_remote_wait(unsigned cta_id, uint32_t mbarrier_addr, int parity,
                            unsigned src_cid, unsigned src_hw_cta,
                            unsigned src_warp_id);
  // After phase advance: inject WAIT_DONE to satisfied remote waiters.
  void notify_remote_waiters(unsigned cta_id, uint32_t mbarrier_addr);
  // Release a local warp that was blocked on remote try_wait.
  void release_remote_waiter(unsigned warp_id);

  // Process pending behavioral waits and delayed releases.
  void cycle();

  // Park warp for `latency` cycles (mbarrier.arrive issue, TMA bulk issue).
  void hold_warp(unsigned warp_id, unsigned latency, barrier_wait_type_t type);

  // Bulk group methods for TMA write operations
  void add_bulk_tx(unsigned cta_id, unsigned warp_id, unsigned tx_uid);
  void complete_bulk_tx(unsigned cta_id, unsigned warp_id, unsigned tx_uid);
  void wait_bulk_group(unsigned cta_id, unsigned warp_id, unsigned latest_group_num);
  void commit_bulk_group(unsigned cta_id, unsigned warp_id);
  bool has_pending_bulk_group(unsigned cta_id, unsigned warp_id) const;
  void cleanup_cta_bulk_groups(unsigned cta_id);
  bool is_bulk_tx_committed(unsigned cta_id, unsigned warp_id,
                            unsigned tx_uid) const;

  void note_peer_smem_access(unsigned warp_id, unsigned long long address);
  void poll_hang_preventers();

  // Ordinary cp.async wait_group uses this only as a scheduler wait state.
  void wait_cp_async_group(unsigned warp_id);
  void release_cp_async_warp(unsigned warp_id);

  // WGMMA wait_group uses the barrier bitset only as a scheduler wait state.
  void set_wgmma_waiting_warps(const unsigned *warp_ids, unsigned count);
  void release_wgmma_warps(const std::vector<unsigned> &released_warps);
  void wait_cluster_barrier(unsigned warp_id);
  void release_cluster_barrier(unsigned warp_id);
  unsigned active_warps_in_cta(unsigned cta_id) const;
  warp_set_t active_warp_mask(unsigned cta_id) const {
    cta_to_warp_t::const_iterator it = m_cta_to_warps.find(cta_id);
    if (it == m_cta_to_warps.end()) return warp_set_t();
    return it->second & m_warp_active;
  }

  void wait_tcgen05_warp(unsigned warp_id);
  void release_tcgen05_warp(unsigned warp_id);

  // HGMMA is a warpgroup rendezvous, but the four constituent warps arrive
  // through their own schedulers. Keep early arrivals dormant without
  // advancing their architectural PC until the fourth warp arrives.
  void wait_wgmma_arrival(unsigned warp_id);
  void release_wgmma_arrival(unsigned warp_id);

  // warp reaches exit
  void warp_exit(unsigned warp_id);

  // assertions
  bool warp_waiting_at_barrier(unsigned warp_id) const;
  barrier_wait_type_t get_warp_barrier_type(unsigned warp_id) const;

  // debug
  void dump() const;

 private:
  unsigned m_max_cta_per_core;
  unsigned m_max_warps_per_core;
  unsigned m_max_barriers_per_cta;
  unsigned m_warp_size;
  cta_to_warp_t m_cta_to_warps;
  bar_id_to_warp_t m_bar_id_to_warps;
  bar_id_to_count_t m_bar_id_to_count;
  warp_set_t m_warp_active;
  warp_set_t m_warp_at_barrier;
  std::vector<barrier_wait_type_t> m_warp_barrier_type;
  std::vector<unsigned> m_warp_named_barrier_id;
  std::vector<unsigned> m_warp_named_barrier_release_latency;
  warp_set_t named_barrier_waiters(unsigned bar_id,
                                   const warp_set_t &participants) const;
  void release_named_barrier_waiters(const warp_set_t &waiters);
  void assert_warp_waiting(unsigned warp_id, barrier_wait_type_t expected_type,
                           const char *reason) const {
    bool valid = warp_id < m_warp_barrier_type.size();
    bool matches = valid && m_warp_at_barrier.test(warp_id) &&
                   m_warp_barrier_type[warp_id] == expected_type;
    if (!matches) {
      printf("GPGPU-Sim ERROR: %s reached warp %u, expected wait type %s. "
             "warp_at_barrier=%s actual_type=%s\n",
             reason, warp_id, barrier_wait_type_name(expected_type),
             m_warp_at_barrier.to_string().c_str(),
             valid ? barrier_wait_type_name(m_warp_barrier_type[warp_id])
                   : "invalid");
      assert(false && "barrier release target has wrong wait type");
    }
  }
  void clear_warp_waiting(unsigned warp_id, barrier_wait_type_t expected_type,
                          const char *reason) {
    assert_warp_waiting(warp_id, expected_type, reason);
    m_warp_at_barrier.reset(warp_id);
    m_warp_named_barrier_id[warp_id] = (unsigned)-1;
  }
  // A phase update makes the pending wait eligible for an authoritative
  // recheck. The recheck, rather than the notification, owns predicate commit.
  void release_warps(const std::set<int> &released_warps);
  void notify_mbarrier_phase_change(const std::set<int> &notified_warps);
  // Local parity queries share phase/deadline handling. Only destination
  // register writes differ between PTX (static_inst) and native SASS (null).
  void begin_local_mbarrier_wait(unsigned cta_id, unsigned warp_id,
                                 const warp_inst_t &inst,
                                 const active_mask_t &active_mask,
                                 const ptx_instruction *static_inst,
                                 unsigned dynamic_warp_id);
  void finish_mbarrier_wait(unsigned warp_id, const char *reason);
  void cancel_mbarrier_wait(unsigned warp_id, const char *reason,
                            bool clear_wait_bit);
  void cleanup_cta_pending_mbarrier_waits(unsigned hw_cta_id);

  shader_core_ctx *m_shader;
  flash_gpgpu_sim::mbarrier_manager_t m_mbarrier_manager;
  flash_gpgpu_sim::bulk_group_manager_t m_bulk_group_manager;

  struct pending_mbarrier_wait_t {
    struct lane_wait_t {
      bool active = false;
      bool resolved = false;
      bool result = false;
      uint64_t addr = 0;
      bool parity = false;
      bool has_time_hint = false;
      uint32_t time_hint_ns = 0;
      uint64_t deadline_cycle = 0;
    };

    unsigned hw_cta_id = 0;
    int sw_cta_id = 0;
    unsigned hw_warp_id = 0;
    int sw_warp_id = 0;
    unsigned dynamic_warp_id = 0;
    address_type pc = 0;
    active_mask_t active_mask;
    uint64_t issue_cycle = 0;
    uint64_t next_recheck_cycle = 0;
    bool phase_notification_pending = false;
    bool result_ready_delay_pending = false;
    bool has_no_hint = false;
    bool suspended = false;
    const ptx_instruction *static_inst = nullptr;
    lane_wait_t lanes[MAX_WARP_SIZE];
  };
  std::map<unsigned, pending_mbarrier_wait_t> m_pending_mbarrier_waits;

  // Delayed warp release queue for cp.async wait_group and CTA barriers.
  struct pending_warp_release_t {
    unsigned remaining;
    int warp_id;
    barrier_wait_type_t type;
  };
  std::vector<pending_warp_release_t> m_pending_warp_releases;

  void apply_trywait_pred(unsigned warp_id, bool phase_complete);

  std::vector<bool> m_mbar_partial_wait;
  std::vector<bool> m_hang_saw_peer;
  std::vector<unsigned long long> m_hang_peer_address;
  std::vector<unsigned> m_hang_quiet_cycles;
  std::vector<unsigned> m_hang_watch_cycles;
  std::vector<unsigned> m_hang_pc_n;
  std::vector<unsigned long long> m_hang_pc_hist; // 8 slots per warp
  std::vector<unsigned> m_hang_mix_cycles;
  std::vector<const ptx_instruction *> m_mbar_trywait_inst;
  std::vector<active_mask_t> m_mbar_trywait_mask;
};

struct insn_latency_info {
  unsigned pc;
  unsigned long latency;
};

struct ifetch_buffer_t {
  ifetch_buffer_t() { m_valid = false; }

  ifetch_buffer_t(address_type pc, unsigned nbytes, unsigned warp_id) {
    m_valid = true;
    m_pc = pc;
    m_nbytes = nbytes;
    m_warp_id = warp_id;
  }

  bool m_valid;
  address_type m_pc;
  unsigned m_nbytes;
  unsigned m_warp_id;
};

class shader_core_config;

class simd_function_unit {
 public:
  static const unsigned MAX_ALU_LATENCY = 512;
  simd_function_unit(const shader_core_config *config);
  ~simd_function_unit() { delete m_dispatch_reg; }

  // modifiers
  virtual void issue(register_set &source_reg);
  virtual void cycle() = 0;
  virtual void active_lanes_in_pipeline() = 0;

  // accessors
  virtual unsigned clock_multiplier() const { return 1; }
  virtual bool can_issue(const warp_inst_t &inst) const {
    return m_dispatch_reg->empty() && !occupied.test(inst.latency);
  }
  virtual bool is_issue_partitioned() = 0;
  virtual unsigned get_issue_reg_id() = 0;
  virtual bool stallable() const = 0;
  virtual void print(FILE *fp) const {
    fprintf(fp, "%s dispatch= ", m_name.c_str());
    m_dispatch_reg->print(fp);
  }
  const char *get_name() { return m_name.c_str(); }

 protected:
  std::string m_name;
  const shader_core_config *m_config;
  warp_inst_t *m_dispatch_reg;
  std::bitset<MAX_ALU_LATENCY> occupied;
};

class pipelined_simd_unit : public simd_function_unit {
 public:
  pipelined_simd_unit(register_set *result_port,
                      const shader_core_config *config, unsigned max_latency,
                      shader_core_ctx *core, unsigned issue_reg_id);

  // modifiers
  virtual void cycle();
  virtual void issue(register_set &source_reg);
  virtual unsigned get_active_lanes_in_pipeline();

  virtual void active_lanes_in_pipeline() = 0;
  /*
      virtual void issue( register_set& source_reg )
      {
          //move_warp(m_dispatch_reg,source_reg);
          //source_reg.move_out_to(m_dispatch_reg);
          simd_function_unit::issue(source_reg);
      }
  */
  // accessors
  virtual bool stallable() const { return false; }
  virtual bool can_issue(const warp_inst_t &inst) const;
  virtual bool is_issue_partitioned() = 0;
  unsigned get_issue_reg_id() { return m_issue_reg_id; }
  virtual void print(FILE *fp) const {
    simd_function_unit::print(fp);
    for (int s = m_pipeline_depth - 1; s >= 0; s--) {
      if (!m_pipeline_reg[s]->empty()) {
        fprintf(fp, "      %s[%2d] ", m_name.c_str(), s);
        m_pipeline_reg[s]->print(fp);
      }
    }
  }

 protected:
  unsigned m_pipeline_depth;
  warp_inst_t **m_pipeline_reg;
  register_set *m_result_port;
  class shader_core_ctx *m_core;
  unsigned m_issue_reg_id;  // if sub_core_model is enabled we can only issue
                            // from a subset of operand collectors

  unsigned active_insts_in_pipeline;
};

class sfu : public pipelined_simd_unit {
 public:
  sfu(register_set *result_port, const shader_core_config *config,
      shader_core_ctx *core, unsigned issue_reg_id);
  virtual bool can_issue(const warp_inst_t &inst) const {
    switch (inst.op) {
      case SFU_OP:
        break;
      case ALU_SFU_OP:
        break;
      case DP_OP:
        break;  // for compute <= 29 (i..e Fermi and GT200)
      default:
        return false;
    }
    return pipelined_simd_unit::can_issue(inst);
  }
  virtual void active_lanes_in_pipeline();
  virtual void issue(register_set &source_reg);
  bool is_issue_partitioned() { return true; }
};

class dp_unit : public pipelined_simd_unit {
 public:
  dp_unit(register_set *result_port, const shader_core_config *config,
          shader_core_ctx *core, unsigned issue_reg_id);
  virtual bool can_issue(const warp_inst_t &inst) const {
    switch (inst.op) {
      case DP_OP:
        break;
      default:
        return false;
    }
    return pipelined_simd_unit::can_issue(inst);
  }
  virtual void active_lanes_in_pipeline();
  virtual void issue(register_set &source_reg);
  bool is_issue_partitioned() { return true; }
};

class tensor_core : public pipelined_simd_unit {
 public:
  tensor_core(register_set *result_port, const shader_core_config *config,
              shader_core_ctx *core, unsigned issue_reg_id);
  virtual bool can_issue(const warp_inst_t &inst) const;
  virtual void cycle();
  virtual void active_lanes_in_pipeline();
  virtual void issue(register_set &source_reg);
  virtual bool stallable() const;
  unsigned get_issue_reg_id();
  bool is_issue_partitioned() { return true; }

 private:
  bool issue_queue_enabled_for(const warp_inst_t &inst) const;
  std::deque<warp_inst_t> m_issue_queue;
};

class tma_fu : public pipelined_simd_unit {
 public:
  tma_fu(register_set *result_port, const shader_core_config *config,
         shader_core_ctx *core, unsigned issue_reg_id);
  virtual bool can_issue(const warp_inst_t &inst) const {
    if (inst.op != TENSOR_MEMORY_ACCELERATOR_OP) return false;
    return pipelined_simd_unit::can_issue(inst);
  }
  virtual void active_lanes_in_pipeline();
  virtual void issue(register_set &source_reg);
  bool is_issue_partitioned() { return false; }
};

class cp_async_fu : public pipelined_simd_unit {
 public:
  cp_async_fu(register_set *result_port, const shader_core_config *config,
              shader_core_ctx *core, unsigned issue_reg_id);
  virtual bool can_issue(const warp_inst_t &inst) const {
    if (inst.op != ASYNC_COPY_OP) return false;
    return pipelined_simd_unit::can_issue(inst);
  }
  virtual void active_lanes_in_pipeline();
  virtual void issue(register_set &source_reg);
  bool is_issue_partitioned();
};

class tensormap_fu : public pipelined_simd_unit {
 public:
  tensormap_fu(register_set *result_port, const shader_core_config *config,
               shader_core_ctx *core, unsigned issue_reg_id);
  virtual bool can_issue(const warp_inst_t &inst) const {
    if (inst.op != TENSOR_MAP_OP) return false;
    return pipelined_simd_unit::can_issue(inst);
  }
  virtual void active_lanes_in_pipeline();
  virtual void issue(register_set &source_reg);
  virtual bool stallable() const { return true; }
  bool is_issue_partitioned() { return false; }
};

class int_unit : public pipelined_simd_unit {
 public:
  int_unit(register_set *result_port, const shader_core_config *config,
           shader_core_ctx *core, unsigned issue_reg_id);
  virtual bool can_issue(const warp_inst_t &inst) const {
    switch (inst.op) {
      case SFU_OP:
        return false;
      case LOAD_OP:
        return false;
      case TENSOR_CORE_LOAD_OP:
        return false;
      case STORE_OP:
        return false;
      case TENSOR_CORE_STORE_OP:
        return false;
      case MEMORY_BARRIER_OP:
        return false;
      case ASYNC_COPY_OP:
        return false;
      case SP_OP:
        return false;
      case DP_OP:
        return false;
      default:
        break;
    }
    return pipelined_simd_unit::can_issue(inst);
  }
  virtual void active_lanes_in_pipeline();
  virtual void issue(register_set &source_reg);
  bool is_issue_partitioned() { return true; }
};

class sp_unit : public pipelined_simd_unit {
 public:
  sp_unit(register_set *result_port, const shader_core_config *config,
          shader_core_ctx *core, unsigned issue_reg_id);
  virtual bool can_issue(const warp_inst_t &inst) const {
    switch (inst.op) {
      case SFU_OP:
        return false;
      case LOAD_OP:
        return false;
      case TENSOR_CORE_LOAD_OP:
        return false;
      case STORE_OP:
        return false;
      case TENSOR_CORE_STORE_OP:
        return false;
      case MEMORY_BARRIER_OP:
        return false;
      case ASYNC_COPY_OP:
        return false;
      case DP_OP:
        return false;
      default:
        break;
    }
    return pipelined_simd_unit::can_issue(inst);
  }
  virtual void active_lanes_in_pipeline();
  virtual void issue(register_set &source_reg);
  bool is_issue_partitioned() { return true; }
};

class specialized_unit : public pipelined_simd_unit {
 public:
  specialized_unit(register_set *result_port, const shader_core_config *config,
                   shader_core_ctx *core, int supported_op, char *unit_name,
                   unsigned latency, unsigned issue_reg_id);
  virtual bool can_issue(const warp_inst_t &inst) const {
    if (inst.op != m_supported_op) {
      return false;
    }
    return pipelined_simd_unit::can_issue(inst);
  }
  virtual void active_lanes_in_pipeline();
  virtual void issue(register_set &source_reg);
  bool is_issue_partitioned() { return true; }

 private:
  int m_supported_op;
};

class simt_core_cluster;
class shader_memory_interface;
class shader_core_mem_fetch_allocator;
class cache_t;

// LD/ST request issue and response retirement are shader-pipeline
// concerns, even though they consume the shared memory-transport budget.
enum ldst_request_issue_stop_reason {
  LDST_REQUEST_DRAINED,
  LDST_REQUEST_WIDTH_LIMITED,
  LDST_REQUEST_DOWNSTREAM_FULL
};

struct ldst_request_issue_result {
  ldst_request_issue_result(ldst_request_issue_stop_reason stop_reason,
                            unsigned issued_children)
      : reason(stop_reason), issued(issued_children) {}

  ldst_request_issue_stop_reason reason;
  unsigned issued;
};

// Drain global/local coalescer children into the request injection
// path.  On sector-coalescing architectures each queue element is one internal
// 32-byte sector child; this helper deliberately does not claim that each child
// is a distinct physical L2 request.  The callbacks keep the helper independent
// of warp, ICNT, and cache implementation details while the before/after count
// assertion guarantees exactly one queue element is consumed per successful
// injection.
template <typename PendingCount, typename DownstreamFull, typename IssueOne>
ldst_request_issue_result memory_transport_issue_ldst_sector_children(
    memory_transport_service_budget *budget,
    memory_transport_service_stats *stats, PendingCount pending_count,
    DownstreamFull downstream_full, IssueOne issue_one) {
  assert(budget);
  assert(stats);
  assert(budget->active());

  unsigned issued = 0;
  while (pending_count() != 0) {
    if (!budget->can_accept(/*data_sectors=*/1)) {
      budget->note_width_limited(/*data_sectors=*/1);
      return ldst_request_issue_result(LDST_REQUEST_WIDTH_LIMITED, issued);
    }
    if (downstream_full()) {
      budget->note_downstream_full();
      return ldst_request_issue_result(LDST_REQUEST_DOWNSTREAM_FULL, issued);
    }

    const unsigned before = pending_count();
    const unsigned data_sectors = issue_one();
    assert(pending_count() + 1 == before);
    budget->consume(/*data_sectors=*/1);
    stats->record_accept(data_sectors);
    ++issued;
  }

  return ldst_request_issue_result(LDST_REQUEST_DRAINED, issued);
}

// Track the response packets belonging to each dynamic instruction separately
// from instruction/RF writeback.  Every response can retire at the configured
// transport width; only the final response produces one instruction-level
// completion for the ordinary writeback arbiter.
template <typename Key, typename T>
class memory_transport_response_retirement_queue {
 public:
  memory_transport_response_retirement_queue() : m_retired_responses(0) {}

  void expect_responses(const Key &key, unsigned count, const T &completion) {
    assert(count != 0);
    assert(m_pending.find(key) == m_pending.end());
    m_pending.insert(
        std::make_pair(key, pending_instruction(count, completion)));
  }

  bool has_pending_responses(const Key &key) const {
    return m_pending.find(key) != m_pending.end();
  }

  unsigned pending_responses(const Key &key) const {
    typename std::map<Key, pending_instruction>::const_iterator found =
        m_pending.find(key);
    assert(found != m_pending.end());
    return found->second.remaining;
  }

  bool retire_response(const Key &key) {
    typename std::map<Key, pending_instruction>::iterator found =
        m_pending.find(key);
    assert(found != m_pending.end());
    assert(found->second.remaining != 0);
    --found->second.remaining;
    ++m_retired_responses;
    if (found->second.remaining != 0) return false;

    m_completions.push_back(found->second.completion);
    m_pending.erase(found);
    return true;
  }

  bool completion_ready() const { return !m_completions.empty(); }
  size_t completion_count() const { return m_completions.size(); }
  size_t pending_instruction_count() const { return m_pending.size(); }
  unsigned long long retired_response_count() const {
    return m_retired_responses;
  }

  const T &next_completion() const {
    assert(completion_ready());
    return m_completions.front();
  }

  void pop_completion() {
    assert(completion_ready());
    m_completions.pop_front();
  }

 private:
  struct pending_instruction {
    pending_instruction(unsigned response_count, const T &value)
        : remaining(response_count), completion(value) {}

    unsigned remaining;
    T completion;
  };

  std::map<Key, pending_instruction> m_pending;
  std::deque<T> m_completions;
  unsigned long long m_retired_responses;
};

class ldst_unit : public pipelined_simd_unit {
 public:
  ldst_unit(mem_fetch_interface *icnt,
            shader_core_mem_fetch_allocator *mf_allocator,
            shader_core_ctx *core, opndcoll_rfu_t *operand_collector,
            Scoreboard *scoreboard, const shader_core_config *config,
            const memory_config *mem_config, class shader_core_stats *stats,
            unsigned sid, unsigned tpc, gpgpu_sim *gpu);

  // Add a structure to record the LDGSTS instructions,
  // similar to m_pending_writes, but since LDGSTS does not have a output
  // register to write to, so a new structure needs to be added
  /* A multi-level map: unsigned (warp_id) -> unsigned (pc) -> unsigned (addr)
   * -> unsigned (count)
   */
  std::map<unsigned /*warp_id*/,
           std::map<unsigned /*pc*/,
                    std::map<new_addr_type /*addr*/, unsigned /*count*/>>>
      m_pending_ldgsts;
  // modifiers
  virtual void issue(register_set &inst);
  bool is_issue_partitioned() { return false; }
  virtual void cycle();
  void end_memory_transport_cycle();

  void fill(mem_fetch *mf);
  void flush();
  void invalidate();
  void writeback();

  // accessors
  virtual unsigned clock_multiplier() const;

  virtual bool can_issue(const warp_inst_t &inst) const;

  virtual void active_lanes_in_pipeline();
  virtual bool stallable() const { return true; }
  bool response_buffer_full() const;
  void print(FILE *fout) const;
  void accumulate_memory_transport_stats(
      memory_transport_service_stats &request_stats,
      memory_transport_service_stats &response_stats) const;
  void print_cache_stats(FILE *fp, unsigned &dl1_accesses,
                         unsigned &dl1_misses);
  void get_cache_stats(unsigned &read_accesses, unsigned &write_accesses,
                       unsigned &read_misses, unsigned &write_misses,
                       unsigned cache_type);
  void get_cache_stats(cache_stats &cs);

  void get_L1D_sub_stats(struct cache_sub_stats &css) const;
  void get_L1C_sub_stats(struct cache_sub_stats &css) const;
  void get_L1T_sub_stats(struct cache_sub_stats &css) const;

 protected:
  ldst_unit(mem_fetch_interface *icnt,
            shader_core_mem_fetch_allocator *mf_allocator,
            shader_core_ctx *core, opndcoll_rfu_t *operand_collector,
            Scoreboard *scoreboard, const shader_core_config *config,
            const memory_config *mem_config, shader_core_stats *stats,
            unsigned sid, unsigned tpc, l1_cache *new_l1d_cache);
  void init(mem_fetch_interface *icnt,
            shader_core_mem_fetch_allocator *mf_allocator,
            shader_core_ctx *core, opndcoll_rfu_t *operand_collector,
            Scoreboard *scoreboard, const shader_core_config *config,
            const memory_config *mem_config, shader_core_stats *stats,
            unsigned sid, unsigned tpc);

 protected:
  bool ldsm_queue_enabled_for(const warp_inst_t &inst) const;

  // The dispatch instruction's addresses/widths are immutable during service.
  // Cache here, rather than growing every in-flight warp instruction.
  std::array<unsigned, 2> m_shared_region_demand{};
  bool m_shared_region_demand_valid = false;

  bool shared_cycle(warp_inst_t &inst, mem_stage_stall_type &rc_fail,
                    mem_stage_access_type &fail_type);
  bool constant_cycle(warp_inst_t &inst, mem_stage_stall_type &rc_fail,
                      mem_stage_access_type &fail_type);
  bool texture_cycle(warp_inst_t &inst, mem_stage_stall_type &rc_fail,
                     mem_stage_access_type &fail_type);
  bool memory_cycle(warp_inst_t &inst, mem_stage_stall_type &rc_fail,
                    mem_stage_access_type &fail_type);

  virtual mem_stage_stall_type process_cache_access(
      cache_t *cache, new_addr_type address, warp_inst_t &inst,
      std::list<cache_event> &events, mem_fetch *mf,
      enum cache_request_status status);
  unsigned dec_pending_ldgsts(const warp_inst_t &inst);
  unsigned pending_ldgsts_count(const warp_inst_t &inst) const;
  void retire_bypass_response(mem_fetch *mf);
  mem_stage_stall_type process_memory_access_queue(cache_t *cache,
                                                   warp_inst_t &inst);
  mem_stage_stall_type process_memory_access_queue_l1cache(l1_cache *cache,
                                                           warp_inst_t &inst);
  const memory_config *m_memory_config;
  class mem_fetch_interface *m_icnt;
  shader_core_mem_fetch_allocator *m_mf_allocator;
  class shader_core_ctx *m_core;
  unsigned m_sid;
  unsigned m_tpc;

  tex_cache *m_L1T;        // texture cache
  read_only_cache *m_L1C;  // constant cache
  l1_cache *m_L1D;         // data cache
  std::map<unsigned /*warp_id*/,
           std::map<unsigned /*regnum*/, unsigned /*count*/>>
      m_pending_writes;
  // Completion tokens belong to dynamic instructions, not destination registers.
  bool uses_cached_load_completion(const warp_inst_t &inst) const;
  flash_gpgpu_sim::load_response_counter m_cached_load_responses;
  std::list<mem_fetch *> m_response_fifo;
  opndcoll_rfu_t *m_operand_collector;
  Scoreboard *m_scoreboard;

  mem_fetch *m_next_global;
  memory_transport_response_retirement_queue<unsigned, warp_inst_t>
      m_global_response_retirement;
  warp_inst_t m_next_wb;
  bool m_next_wb_is_retired_global_response;
  memory_transport_service_budget m_ldst_request_budget;
  memory_transport_service_stats m_ldst_request_stats;
  bool m_ldst_request_budget_active;
  unsigned m_ldst_legacy_request_service_slots;
  bool m_ldst_legacy_request_downstream_full;
  memory_transport_service_budget m_ldst_response_budget;
  memory_transport_service_stats m_ldst_response_stats;
  bool m_ldst_response_budget_active;
  unsigned m_ldst_legacy_response_service_slots;
  bool m_ldst_legacy_response_downstream_full;
  gpgpu_sim *m_gpu;
  unsigned m_writeback_arb;  // round-robin arbiter for writeback contention
                             // between L1T, L1C, shared
  unsigned m_num_writeback_clients;

  enum mem_stage_stall_type m_mem_rc;

  shader_core_stats *m_stats;
  std::deque<warp_inst_t> m_ldsm_issue_queue;

  // for debugging
  unsigned long long m_last_inst_gpu_sim_cycle;
  unsigned long long m_last_inst_gpu_tot_sim_cycle;

  std::vector<std::deque<mem_fetch *>> l1_latency_queue;
  void L1_latency_queue_cycle();
};

enum pipeline_stage_name_t {
  ID_OC_SP = 0,
  ID_OC_DP,
  ID_OC_INT,
  ID_OC_SFU,
  ID_OC_MEM,
  OC_EX_SP,
  OC_EX_DP,
  OC_EX_INT,
  OC_EX_SFU,
  OC_EX_MEM,
  EX_WB,
  ID_OC_TENSOR_CORE,
  OC_EX_TENSOR_CORE,
  ID_OC_TMA,
  OC_EX_TMA,
  ID_OC_CP_ASYNC,
  OC_EX_CP_ASYNC,
  ID_OC_TENSOR_MAP,
  OC_EX_TENSOR_MAP,
  N_PIPELINE_STAGES
};

const char *const pipeline_stage_name_decode[] = {
    "ID_OC_SP",          "ID_OC_DP",         "ID_OC_INT", "ID_OC_SFU",
    "ID_OC_MEM",         "OC_EX_SP",         "OC_EX_DP",  "OC_EX_INT",
    "OC_EX_SFU",         "OC_EX_MEM",        "EX_WB",     "ID_OC_TENSOR_CORE",
    "OC_EX_TENSOR_CORE", "ID_OC_TMA",        "OC_EX_TMA",
    "ID_OC_CP_ASYNC",    "OC_EX_CP_ASYNC",   "ID_OC_TENSOR_MAP",
    "OC_EX_TENSOR_MAP",  "N_PIPELINE_STAGES"};

struct specialized_unit_params {
  unsigned latency;
  unsigned initiation;
  unsigned num_units;
  unsigned id_oc_spec_reg_width;
  unsigned oc_ex_spec_reg_width;
  char name[20];
  unsigned ID_OC_SPEC_ID;
  unsigned OC_EX_SPEC_ID;
};

class shader_core_config : public core_config {
 public:
  shader_core_config(gpgpu_context *ctx) : core_config(ctx) {
    pipeline_widths_string = NULL;
    gpgpu_ctx = ctx;
    m_opp = NULL;
    num_gpcs_alias = 0;
    num_sms_per_gpc_alias = 0;
    dsm_cpcs_per_gpc = 3;
    gpgpu_dsm_enable = false;
    gpgpu_dsm_flit_payload_bytes = 32;
    gpgpu_dsm_lanes_per_cpc = 4;
    gpgpu_dsm_gx_planes = 2;
    gpgpu_dsm_shaper = NULL;
    gpgpu_dsm_shaper_period = 3;
    gpgpu_dsm_shaper_index = NULL;
    gpgpu_dsm_request_vc_flits = 64;
    gpgpu_dsm_response_vc_flits = 64;
    gpgpu_dsm_ejection_vc_flits = 64;
    gpgpu_dsm_vc_arbiter = NULL;
    gpgpu_dsm_route_policy = NULL;
    gpgpu_dsm_route_seed = 0;
    gpgpu_dsm_max_outstanding_per_sm = 16;
    gpgpu_dsm_ack_coalesce_threshold = 4;
    gpgpu_dsm_ack_timeout_cycles = 64;
    gpgpu_dsm_base_latency_cycles = 0;
    gpgpu_dsm_store_visibility_latency_cycles = 0;
    gpgpu_tma_multicast_latency = 0;
    gpgpu_tma_load_completion_base_cycles = 0;
    gpgpu_tma_load_completion_cycles_per_kib = 0;
    gpgpu_tma_cluster_load_completion_base_cycles = 0;
    gpgpu_tma_cluster_load_completion_cycles_per_kib = 0;
    gpgpu_shmem_bytes_per_cycle = 0;
  }

  void apply_gpc_knob_aliases();

  void init() {
    apply_gpc_knob_aliases();
    int ntok = sscanf(gpgpu_shader_core_pipeline_opt, "%d:%d",
                      &n_thread_per_shader, &warp_size);
    if (ntok != 2) {
      printf(
          "GPGPU-Sim uArch: error while parsing configuration string "
          "gpgpu_shader_core_pipeline_opt\n");
      abort();
    }

    char *toks = new char[100];
    char *tokd = toks;
    strcpy(toks, pipeline_widths_string);

    toks = strtok(toks, ",");

    /*	Removing the tensorcore pipeline while reading the config files if the
       tensor core is not available. If we won't remove it, old regression will
       be broken. So to support the legacy config files it's best to handle in
       this way.
     */
    int num_config_to_read = N_PIPELINE_STAGES - 2 * (!gpgpu_tensor_core_avail) -
                             2 * (!gpgpu_num_tma_units) -
                             2 * (!gpgpu_num_cp_async_units) -
                             2 * (!gpgpu_num_tensormap_units);

    for (int i = 0; i < num_config_to_read; i++) {
      assert(toks);
      ntok = sscanf(toks, "%d", &pipe_widths[i]);
      assert(ntok == 1);
      toks = strtok(NULL, ",");
    }

    delete[] tokd;

    if (n_thread_per_shader > MAX_THREAD_PER_SM) {
      printf(
          "GPGPU-Sim uArch: Error ** increase MAX_THREAD_PER_SM in "
          "abstract_hardware_model.h from %u to %u\n",
          MAX_THREAD_PER_SM, n_thread_per_shader);
      abort();
    }
    max_warps_per_shader = n_thread_per_shader / warp_size;
    assert(!(n_thread_per_shader % warp_size));

    set_pipeline_latency();
    int ss_chain_ntok = sscanf(gpgpu_wgmma_issue_chain_ss, "%u,%u,%u,%u,%u",
                               &gpgpu_wgmma_issue_chain_ss_config[0],
                               &gpgpu_wgmma_issue_chain_ss_config[1],
                               &gpgpu_wgmma_issue_chain_ss_config[2],
                               &gpgpu_wgmma_issue_chain_ss_config[3],
                               &gpgpu_wgmma_issue_chain_ss_config[4]);
    int rs_chain_ntok = sscanf(gpgpu_wgmma_issue_chain_rs, "%u,%u,%u,%u,%u",
                               &gpgpu_wgmma_issue_chain_rs_config[0],
                               &gpgpu_wgmma_issue_chain_rs_config[1],
                               &gpgpu_wgmma_issue_chain_rs_config[2],
                               &gpgpu_wgmma_issue_chain_rs_config[3],
                               &gpgpu_wgmma_issue_chain_rs_config[4]);
    if (ss_chain_ntok != 5 || rs_chain_ntok != 5) {
      printf("GPGPU-Sim uArch: error while parsing WGMMA issue chain "
             "configuration, expected "
             "<depth,startup_gap,fast_gap,slow_gap,reset_gap>\n");
      abort();
    }
    if (gpgpu_tcgen05_shared_operand_model && !gpgpu_tcgen05_precision_timing) {
      fprintf(stderr,
              "TCGen05 shared operand timing requires precision timing\n");
      abort();
    }
    int tcgen05_cp_latency_ntok = sscanf(
        ptx_opcode_tcgen05_cp_completion_latency, "%u,%u,%u,%u,%u",
        &tcgen05_cp_completion_latency[0], &tcgen05_cp_completion_latency[1],
        &tcgen05_cp_completion_latency[2], &tcgen05_cp_completion_latency[3],
        &tcgen05_cp_completion_latency[4]);
    int tcgen05_cp_ii_ntok = sscanf(
        ptx_opcode_tcgen05_cp_initiation_interval, "%u,%u,%u,%u,%u",
        &tcgen05_cp_initiation_interval[0], &tcgen05_cp_initiation_interval[1],
        &tcgen05_cp_initiation_interval[2], &tcgen05_cp_initiation_interval[3],
        &tcgen05_cp_initiation_interval[4]);
    int tcgen05_ld_latency_ntok = sscanf(
        ptx_opcode_tcgen05_ld_completion_latency, "%u,%u,%u,%u,%u,%u,%u,%u",
        &tcgen05_ld_completion_latency[0], &tcgen05_ld_completion_latency[1],
        &tcgen05_ld_completion_latency[2], &tcgen05_ld_completion_latency[3],
        &tcgen05_ld_completion_latency[4], &tcgen05_ld_completion_latency[5],
        &tcgen05_ld_completion_latency[6], &tcgen05_ld_completion_latency[7]);
    int tcgen05_ld_ii_ntok = sscanf(
        ptx_opcode_tcgen05_ld_initiation_interval, "%u,%u,%u,%u,%u,%u,%u,%u",
        &tcgen05_ld_initiation_interval[0], &tcgen05_ld_initiation_interval[1],
        &tcgen05_ld_initiation_interval[2], &tcgen05_ld_initiation_interval[3],
        &tcgen05_ld_initiation_interval[4], &tcgen05_ld_initiation_interval[5],
        &tcgen05_ld_initiation_interval[6], &tcgen05_ld_initiation_interval[7]);
    int tcgen05_st_latency_ntok = sscanf(
        ptx_opcode_tcgen05_st_completion_latency, "%u,%u,%u,%u,%u,%u,%u,%u",
        &tcgen05_st_completion_latency[0], &tcgen05_st_completion_latency[1],
        &tcgen05_st_completion_latency[2], &tcgen05_st_completion_latency[3],
        &tcgen05_st_completion_latency[4], &tcgen05_st_completion_latency[5],
        &tcgen05_st_completion_latency[6], &tcgen05_st_completion_latency[7]);
    int tcgen05_st_ii_ntok = sscanf(
        ptx_opcode_tcgen05_st_initiation_interval, "%u,%u,%u,%u,%u,%u,%u,%u",
        &tcgen05_st_initiation_interval[0], &tcgen05_st_initiation_interval[1],
        &tcgen05_st_initiation_interval[2], &tcgen05_st_initiation_interval[3],
        &tcgen05_st_initiation_interval[4], &tcgen05_st_initiation_interval[5],
        &tcgen05_st_initiation_interval[6], &tcgen05_st_initiation_interval[7]);
    if (tcgen05_cp_latency_ntok != 5 || tcgen05_cp_ii_ntok != 5 ||
        tcgen05_ld_latency_ntok != 8 || tcgen05_ld_ii_ntok != 8 ||
        tcgen05_st_latency_ntok != 8 || tcgen05_st_ii_ntok != 8 ||
        ptx_opcode_tcgen05_mma_issue_interval == 0 ||
        ptx_opcode_tcgen05_mma_f16_flops_per_cycle == 0 ||
        ptx_opcode_tcgen05_shift_latency == 0) {
      printf("GPGPU-Sim uArch: invalid TCGen05 timing configuration; "
             "CP tables require 5 positive entries, LD/ST tables require 8 "
             "positive entries, and MMA II/FLOP rate and shift latency must "
             "be nonzero\n");
      abort();
    }
    for (unsigned i = 0; i < 5; ++i) {
      if (tcgen05_cp_completion_latency[i] == 0 ||
          tcgen05_cp_initiation_interval[i] == 0)
        abort();
    }
    for (unsigned i = 0; i < 8; ++i) {
      if (tcgen05_ld_completion_latency[i] == 0 ||
          tcgen05_ld_initiation_interval[i] == 0 ||
          tcgen05_st_completion_latency[i] == 0 ||
          tcgen05_st_initiation_interval[i] == 0)
        abort();
      if (gpgpu_tmem_b200_load_timing) {
        if (tcgen05_ld_initiation_interval[i] >
                tcgen05_ld_completion_latency[i] ||
            tcgen05_ld_completion_latency[i] >= 512) {
          fprintf(stderr,
                  "Invalid TMEM pipeline timing: require 0 < II <= latency < "
                  "512\n");
          abort();
        }
        max_tensor_core_latency =
            std::max(max_tensor_core_latency, tcgen05_ld_completion_latency[i]);
      }
    }

    if (gpgpu_tmem_b200_transfer_timing || gpgpu_tmem_b200_extended_timing)
      max_tensor_core_latency = std::max(max_tensor_core_latency, 270u);

    // CRITICAL: Validate number of SMs against MAX_STREAMING_MULTIPROCESSORS
    // This check prevents address space overflow in generic addressing mode.
    // With GLOBAL_HEAP_START = 0xC00000000, exceeding MAX_STREAMING_MULTIPROCESSORS
    // will cause SHARED_GENERIC_START calculation to overflow and corrupt memory.
    // See docs/addressing_mode.md for details.
    unsigned total_num_sms = n_simt_clusters * n_simt_cores_per_cluster;
    if (gpgpu_gpc_sms && gpgpu_gpc_sms[0]) {
      std::vector<unsigned> counts;
      char perr[256];
      perr[0] = 0;
      if (!gpu_topology_t::parse_gpc_sms(gpgpu_gpc_sms, n_simt_clusters,
                                         &counts, perr, sizeof(perr))) {
        fprintf(stderr, "%s", perr);
        abort();
      }
      unsigned mx = 0, sum = 0;
      for (unsigned c : counts) {
        sum += c;
        if (c > mx) mx = c;
      }
      total_num_sms = sum;
      if (option_parser_was_set(m_opp, "-gpgpu_num_sms_per_gpc") ||
          option_parser_was_set(m_opp, "-gpgpu_n_cores_per_cluster")) {
        if (n_simt_cores_per_cluster != mx) {
          fprintf(stderr,
                  "GPGPU-Sim ** ERROR: -gpgpu_gpc_sms max=%u but "
                  "num_sms_per_gpc/n_cores_per_cluster=%u (set the scalar to "
                  "the max or omit it).\n",
                  mx, n_simt_cores_per_cluster);
          abort();
        }
      }
      n_simt_cores_per_cluster = mx;
      m_topology.build(n_simt_clusters, counts, dsm_cpcs_per_gpc);
    } else {
      m_topology.build(n_simt_clusters, n_simt_cores_per_cluster,
                       dsm_cpcs_per_gpc);
    }
    if (total_num_sms > MAX_STREAMING_MULTIPROCESSORS) {
      fprintf(stderr, "\n");
      fprintf(stderr, "================================================================================\n");
      fprintf(stderr, "GPGPU-Sim Config ERROR: Too many SMs configured\n");
      fprintf(stderr, "================================================================================\n");
      fprintf(stderr, "\n");
      fprintf(stderr, "Configured number of SMs: %u\n", total_num_sms);
      fprintf(stderr, "  (n_simt_clusters=%u * n_simt_cores_per_cluster=%u)\n",
              n_simt_clusters, n_simt_cores_per_cluster);
      fprintf(stderr, "\n");
      fprintf(stderr, "Maximum supported: %u (MAX_STREAMING_MULTIPROCESSORS)\n",
              MAX_STREAMING_MULTIPROCESSORS);
      fprintf(stderr, "  Defined in: src/abstract_hardware_model.h\n");
      fprintf(stderr, "\n");
      fprintf(stderr, "Impact:\n");
      fprintf(stderr, "  This will cause address space overflow and memory corruption in\n");
      fprintf(stderr, "  generic addressing mode, as the shared memory window will exceed\n");
      fprintf(stderr, "  GLOBAL_HEAP_START and overlap with the global heap region.\n");
      fprintf(stderr, "\n");
      fprintf(stderr, "To fix:\n");
      fprintf(stderr, "  Option 1: Reduce SM count in your config file\n");
      fprintf(stderr, "    -gpgpu_n_clusters <clusters> -gpgpu_n_cores_per_cluster <cores>\n");
      fprintf(stderr, "    such that clusters * cores <= %u\n", MAX_STREAMING_MULTIPROCESSORS);
      fprintf(stderr, "\n");
      fprintf(stderr, "  Option 2: If you need more than %u SMs:\n", MAX_STREAMING_MULTIPROCESSORS);
      fprintf(stderr, "    1. Increase MAX_STREAMING_MULTIPROCESSORS in src/abstract_hardware_model.h\n");
      fprintf(stderr, "    2. Increase GLOBAL_HEAP_START to accommodate larger address space\n");
      fprintf(stderr, "       (ensure GLOBAL_HEAP_START > SHARED_GENERIC_START)\n");
      fprintf(stderr, "    3. Rebuild GPGPU-Sim: make clean && make FLASH=1 -j\n");
      fprintf(stderr, "\n");
      fprintf(stderr, "See docs/addressing_mode.md for detailed explanation.\n");
      fprintf(stderr, "================================================================================\n");
      fflush(stderr);
      abort();
    }

    m_topology.set_live();

    m_L1I_config.init(m_L1I_config.m_config_string, FuncCachePreferNone);
    if (icache_address_scale == 0 ||
        m_L1I_config.get_line_sz() % icache_address_scale != 0) {
      fprintf(stderr,
              "GPGPU-Sim Config ERROR: instruction-cache address scale %u "
              "must be a nonzero divisor of line size %u\n",
              icache_address_scale, m_L1I_config.get_line_sz());
      abort();
    }
    m_L1T_config.init(m_L1T_config.m_config_string, FuncCachePreferNone);
    m_L1C_config.init(m_L1C_config.m_config_string, FuncCachePreferNone);
    m_L1D_config.init(m_L1D_config.m_config_string, FuncCachePreferNone);
    gpgpu_cache_texl1_linesize = m_L1T_config.get_line_sz();
    gpgpu_cache_constl1_linesize = m_L1C_config.get_line_sz();
    m_valid = true;

    m_specialized_unit_num = 0;
    // parse the specialized units
    for (unsigned i = 0; i < SPECIALIZED_UNIT_NUM; ++i) {
      unsigned enabled;
      specialized_unit_params sparam;
      int parsed = sscanf(specialized_unit_string[i],
                          "%u,%u,%u,%u,%u,%u,%19s", &enabled,
                          &sparam.num_units, &sparam.latency,
                          &sparam.initiation, &sparam.id_oc_spec_reg_width,
                          &sparam.oc_ex_spec_reg_width, sparam.name);
      if (parsed != 7) {
        // Legacy records did not expose an initiation interval.
        sparam.initiation = 1;
        parsed = sscanf(specialized_unit_string[i], "%u,%u,%u,%u,%u,%19s",
                        &enabled, &sparam.num_units, &sparam.latency,
                        &sparam.id_oc_spec_reg_width,
                        &sparam.oc_ex_spec_reg_width, sparam.name);
      }
      if (parsed != 6 && parsed != 7) {
        fprintf(stderr,
                "GPGPU-Sim uArch: invalid specialized-unit configuration: "
                "%s\n",
                specialized_unit_string[i]);
        abort();
      }

      if (enabled) {
        m_specialized_unit.push_back(sparam);
        strncpy(m_specialized_unit.back().name, sparam.name,
                sizeof(m_specialized_unit.back().name));
        m_specialized_unit_num += sparam.num_units;
      } else
        break;  // we only accept continuous specialized_units, i.e., 1,2,3,4
    }

    // parse gpgpu_shmem_option for adpative cache config
    if (adaptive_cache_config) {
      std::stringstream ss(gpgpu_shmem_option);
      while (ss.good()) {
        std::string option;
        std::getline(ss, option, ',');
        shmem_opt_list.push_back((unsigned)std::stoi(option) * 1024);
      }
      std::sort(shmem_opt_list.begin(), shmem_opt_list.end());
    }
  }
  void reg_options(class OptionParser *opp);
  unsigned max_cta(const kernel_info_t &k) const;
  unsigned num_shader() const {
    if (m_topology.num_sms() > 0) return m_topology.num_sms();
    return n_simt_clusters * n_simt_cores_per_cluster;
  }
  const gpu_topology_t &topology() const { return m_topology; }
  // Deprecated: GPC of SM. Use topology().gpc_id_of_sm().
  unsigned sid_to_cluster(unsigned sid) const {
    return m_topology.gpc_id_of_sm(sid);
  }
  // Deprecated: enabled local SM in the GPC. Use topology().local_sm_of_sm().
  unsigned sid_to_cid(unsigned sid) const {
    return m_topology.local_sm_of_sm(sid);
  }
  // Deprecated: SM id from GPC + local SM. Use topology().sm_id_at().
  unsigned cid_to_sid(unsigned cid, unsigned cluster_id) const {
    return m_topology.sm_id_at(cluster_id, cid);
  }
  void set_pipeline_latency();

  // backward pointer
  class gpgpu_context *gpgpu_ctx;
  // data
  char *gpgpu_shader_core_pipeline_opt;
  bool gpgpu_perfect_mem;
  bool gpgpu_clock_gated_reg_file;
  bool gpgpu_clock_gated_lanes;
  unsigned gpgpu_reg_file_read_bytes_per_cycle;
  bool gpgpu_native_fixed_latency_rf;
  bool gpgpu_native_rf_reuse_cache;
  unsigned gpgpu_native_rf_banks_per_subcore;
  unsigned gpgpu_native_rf_read_ports_per_bank;
  unsigned gpgpu_native_rf_write_ports_per_bank;
  unsigned gpgpu_native_rf_read_window;
  unsigned gpgpu_native_rf_result_queue_depth;
  unsigned gpgpu_native_rf_result_queue_max_pops;
  enum divergence_support_t model;
  unsigned n_thread_per_shader;
  unsigned n_regfile_gating_group;
  unsigned max_warps_per_shader;
  unsigned
      max_cta_per_core;  // Limit on number of concurrent CTAs in shader core
  unsigned max_barriers_per_cta;
  char *gpgpu_scheduler_string;
  unsigned gpgpu_shmem_per_block;
  unsigned gpgpu_shmem_per_block_optin;
  unsigned gpgpu_registers_per_block;
  char *pipeline_widths_string;
  int pipe_widths[N_PIPELINE_STAGES];

  mutable cache_config m_L1I_config;
  mutable cache_config m_L1T_config;
  mutable cache_config m_L1C_config;
  mutable l1d_cache_config m_L1D_config;

  bool gpgpu_dwf_reg_bankconflict;

  unsigned gpgpu_num_sched_per_core;
  int gpgpu_max_insn_issue_per_warp;
  bool gpgpu_dual_issue_diff_exec_units;

  // op collector
  bool enable_specialized_operand_collector;
  int gpgpu_operand_collector_num_units_sp;
  int gpgpu_operand_collector_num_units_dp;
  int gpgpu_operand_collector_num_units_sfu;
  int gpgpu_operand_collector_num_units_tensor_core;
  int gpgpu_operand_collector_num_units_mem;
  int gpgpu_operand_collector_num_units_gen;
  int gpgpu_operand_collector_num_units_int;

  unsigned int gpgpu_operand_collector_num_in_ports_sp;
  unsigned int gpgpu_operand_collector_num_in_ports_dp;
  unsigned int gpgpu_operand_collector_num_in_ports_sfu;
  unsigned int gpgpu_operand_collector_num_in_ports_tensor_core;
  unsigned int gpgpu_operand_collector_num_in_ports_mem;
  unsigned int gpgpu_operand_collector_num_in_ports_gen;
  unsigned int gpgpu_operand_collector_num_in_ports_int;

  unsigned int gpgpu_operand_collector_num_out_ports_sp;
  unsigned int gpgpu_operand_collector_num_out_ports_dp;
  unsigned int gpgpu_operand_collector_num_out_ports_sfu;
  unsigned int gpgpu_operand_collector_num_out_ports_tensor_core;
  unsigned int gpgpu_operand_collector_num_out_ports_mem;
  unsigned int gpgpu_operand_collector_num_out_ports_gen;
  unsigned int gpgpu_operand_collector_num_out_ports_int;

  unsigned int gpgpu_num_sp_units;
  unsigned int gpgpu_tensor_core_avail;
  unsigned int gpgpu_tensor_core_units_per_sub_partition;
  unsigned int gpgpu_tensor_core_issue_queue_depth;
  bool gpgpu_tensor_core_scheduler_backpressure;
  unsigned int gpgpu_mio_queue_depth;
  unsigned int gpgpu_mio_ldsm_queue_depth;
  unsigned int gpgpu_mio_ldsm_issue_interval;
  unsigned int gpgpu_mio_read_barrier_latency;
  unsigned int gpgpu_tma_read_barrier_latency;
  unsigned int gpgpu_cta_barrier_issue_interval;
  unsigned int gpgpu_cta_barrier_release_latency;
  unsigned int gpgpu_mbarrier_issue_interval;
  unsigned int gpgpu_async_proxy_fence_extra_stall;
  unsigned int gpgpu_sass_yield_resume_delay;
  unsigned int gpgpu_async_proxy_fence_dirty_extra_stall;
  unsigned int gpgpu_async_proxy_fence_initiation_stall;
  unsigned int gpgpu_async_proxy_fence_dirty_initiation_stall;
  unsigned int gpgpu_async_proxy_shared_store_visibility_latency;
  unsigned int gpgpu_async_proxy_shared_store_initiation_interval;
  unsigned int gpgpu_sfu_to_sp_forwarding_latency;
  unsigned int gpgpu_instruction_backedge_redirect_latency;
  unsigned int gpgpu_instruction_loop_buffer_bytes;
  unsigned int gpgpu_instruction_loop_refill_granularity;
  unsigned int gpgpu_instruction_loop_refill_latency;
  unsigned int gpgpu_instruction_loop_refill_max_latency;
  bool gpgpu_tensor_core_skip_writeback;
  bool gpgpu_alu_scoreboard_forwarding;
  unsigned int gpgpu_num_dp_units;
  unsigned int gpgpu_num_sfu_units;
  unsigned int gpgpu_num_tensor_core_units;
  unsigned int gpgpu_num_mem_units;
  unsigned int gpgpu_num_int_units;
  unsigned int gpgpu_num_tma_units;
  unsigned int gpgpu_num_cp_async_units;
  unsigned int gpgpu_num_tensormap_units;
  unsigned int gpgpu_tma_transaction_slots;
  unsigned int gpgpu_tma_max_inflight;
  unsigned int gpgpu_tma_max_inflight_bytes;
  unsigned int gpgpu_tma_tx_quota;
  unsigned int gpgpu_tma_tx_quota_bytes;
  unsigned int gpgpu_tma_quota_segment_bytes;
  unsigned int gpgpu_tma_response_width;
  unsigned int gpgpu_tma_request_granularity;
  unsigned int gpgpu_tma_request_width;
  unsigned int gpgpu_tma_request_bytes_per_cycle;
  // Minimum issue-to-next-instruction latency for an active regular TMA copy.
  // This issue-side warp occupancy is independent of data completion.
  bool gpgpu_tma_instruction_issue_hold = false;
  unsigned gpgpu_tma_ptx_issue_hold_latency = 0;
  unsigned gpgpu_tma_ptx_issue_hold_interval = 0;
  unsigned int gpgpu_tma_issue_to_next_instruction_latency;
  // Minimum issue-to-issue recurrence for ordinary shared loads/stores from
  // one warp. Aggregate cross-warp service is modeled by the shared dispatcher.
  unsigned int gpgpu_shmem_load_issue_interval;
  unsigned int gpgpu_shmem_store_issue_interval;
  // Minimum issue-to-issue recurrence for MIO-routed instructions across the
  // entire SM.
  unsigned int gpgpu_mio_issue_interval;
  // Number of recurrent backend dispatches that the MIO frontend may queue.
  // Zero preserves a strict frontend issue gate.
  unsigned int gpgpu_mio_issue_queue_depth;
  unsigned int gpgpu_tma_store_source_bytes_per_cycle;
  unsigned int gpgpu_tma_store_source_fixed_latency;
  unsigned int gpgpu_cp_async_max_inflight;
  unsigned int gpgpu_cp_async_request_width;
  unsigned int gpgpu_cp_async_response_width;
  unsigned int gpgpu_cp_async_request_granularity;
  unsigned int gpgpu_cp_async_idealized_memory;
  unsigned int gpgpu_cp_async_wait_release_latency;
  bool gpgpu_cta_load_balance;
  unsigned int gpgpu_cta_replacement_latency;
  unsigned gpgpu_cta_dispatch_width = 0;
  unsigned gpgpu_cta_dispatch_per_gpc = 0;
  unsigned gpgpu_cta_dispatch_interval = 0;
  bool gpgpu_native_imad_on_sp = false;
  bool gpgpu_native_fp32_aux_paths = false;
  unsigned gpgpu_native_imad_wide_initiation = 0;
  unsigned gpgpu_native_imad_wide_min_issue_interval = 0;
  unsigned gpgpu_native_imad_wide_result_latency = 0;
  unsigned int gpgpu_tma_idealized_memory;
  bool gpgpu_tma_oob_l2_traffic;
  unsigned int gpgpu_mbarrier_arrive_latency;
  unsigned gpgpu_clc_latency = 0;
  // Maximum modeled suspension for a no-hint mbarrier.try_wait. The optional
  // PTX suspendTimeHint overrides this bound after ns-to-core-cycle conversion.
  unsigned int gpgpu_mbarrier_trywait_latency;
  // Minimum issue-to-predicate-ready latency for a no-hint
  // mbarrier.try_wait. Zero preserves the legacy immediate-result behavior.
  unsigned int gpgpu_mbarrier_predicate_latency;
  // Additional delay after a phase-triggered recheck resolves every active
  // lane of a suspended mbarrier.try_wait true.
  unsigned int gpgpu_mbarrier_phase_wakeup_latency;

  // Fixed completion delay only; multicast does not use an on-chip network.
  unsigned int gpgpu_tma_multicast_latency;
  bool gpgpu_mbarrier_cluster_enable;
  // 0 = off. Default is well above hop / try_wait latencies.
  unsigned int gpgpu_cluster_hang_watchdog;
  // Intra-GPC DSM fabric (docs/cluster_noc/README.md). When set, cluster
  // ld/st/atom and remote mbarrier use fabric packets.
  bool gpgpu_dsm_enable;
  unsigned int gpgpu_dsm_flit_payload_bytes;
  unsigned int gpgpu_dsm_lanes_per_cpc;
  unsigned int gpgpu_dsm_gx_planes;
  char *gpgpu_dsm_shaper;
  unsigned int gpgpu_dsm_shaper_period;
  char *gpgpu_dsm_shaper_index;
  unsigned int gpgpu_dsm_request_vc_flits;
  unsigned int gpgpu_dsm_response_vc_flits;
  unsigned int gpgpu_dsm_ejection_vc_flits;
  char *gpgpu_dsm_vc_arbiter;
  char *gpgpu_dsm_route_policy;
  unsigned int gpgpu_dsm_route_seed;
  unsigned int gpgpu_dsm_max_outstanding_per_sm;
  unsigned int gpgpu_dsm_ack_coalesce_threshold;
  unsigned int gpgpu_dsm_ack_timeout_cycles;
  unsigned int gpgpu_dsm_base_latency_cycles;
  unsigned int gpgpu_dsm_store_visibility_latency_cycles;
  unsigned int gpgpu_tma_load_completion_base_cycles;
  unsigned int gpgpu_tma_load_completion_cycles_per_kib;
  unsigned int gpgpu_tma_cluster_load_completion_base_cycles;
  unsigned int gpgpu_tma_cluster_load_completion_cycles_per_kib;
  unsigned int gpgpu_shmem_bytes_per_cycle;
  unsigned int gpgpu_mbarrier_trywait_predicate_latency;
  char *gpgpu_wgmma_issue_chain_ss;
  char *gpgpu_wgmma_issue_chain_rs;
  unsigned gpgpu_wgmma_issue_chain_ss_config[5];
  unsigned gpgpu_wgmma_issue_chain_rs_config[5];
  unsigned int gpgpu_wgmma_admission_queue_depth_ss;
  unsigned int gpgpu_wgmma_admission_queue_depth_rs;
  unsigned int gpgpu_wgmma_accumulator_queue_depth;
  bool gpgpu_wgmma_warp_arrival_model;
  unsigned int gpgpu_wgmma_dispatch_pressure_period;
  unsigned int gpgpu_wgmma_dispatch_pressure_tail_multiplier;
  unsigned int gpgpu_wgmma_sfu_dispatch_pressure_percent;
  bool gpgpu_wgmma_rf_traffic_enable;
  unsigned int gpgpu_wgmma_rf_traffic_bytes_per_cycle;
  bool gpgpu_wgmma_rf_traffic_share_read_budget;
  bool gpgpu_wgmma_rf_ordinary_read_priority = false;
  bool gpgpu_wgmma_rf_traffic_assume_accumulate;
  bool gpgpu_wgmma_rf_traffic_include_rs_a;
  bool gpgpu_tcgen05_precision_timing, gpgpu_tcgen05_recurrence_b200;
  bool gpgpu_tcgen05_shared_operand_model, gpgpu_tmem_b200_load_timing;
  bool gpgpu_tmem_b200_transfer_timing;
  bool gpgpu_tmem_b200_extended_timing;
  bool gpgpu_shared_region_write_model;
  unsigned tcgen05_mma_rates[5];
  unsigned tcgen05_owner_recurrence[2], tcgen05_owner_startup[2];
  unsigned tcgen05_owner_issue_interval, tcgen05_owner_queue_depth[2];
  unsigned tcgen05_shared_bytes_per_cycle, tcgen05_shared_bank_bytes_per_cycle;
  unsigned tcgen05_ws_tmem_a_service_cycles;
  unsigned int ptx_opcode_tcgen05_mma_issue_interval;
  unsigned int ptx_opcode_tcgen05_mma_completion_tail_latency;
  unsigned int ptx_opcode_tcgen05_mma_f16_flops_per_cycle;
  unsigned int gpgpu_tcgen05_async_queue_depth;
  char *ptx_opcode_tcgen05_cp_completion_latency;
  char *ptx_opcode_tcgen05_cp_initiation_interval;
  unsigned int tcgen05_cp_completion_latency[5];
  unsigned int tcgen05_cp_initiation_interval[5];
  char *ptx_opcode_tcgen05_ld_completion_latency;
  char *ptx_opcode_tcgen05_ld_initiation_interval;
  unsigned int tcgen05_ld_completion_latency[8];
  unsigned int tcgen05_ld_initiation_interval[8];
  char *ptx_opcode_tcgen05_st_completion_latency;
  char *ptx_opcode_tcgen05_st_initiation_interval;
  unsigned int tcgen05_st_completion_latency[8];
  unsigned int tcgen05_st_initiation_interval[8];
  unsigned int ptx_opcode_tcgen05_shift_latency;

  // Shader core resources
  unsigned gpgpu_shader_registers;
  int gpgpu_warpdistro_shader;
  int gpgpu_warp_issue_shader;
  unsigned gpgpu_num_reg_banks;
  bool gpgpu_reg_bank_use_warp_id;
  bool gpgpu_local_mem_map;
  bool gpgpu_ignore_resources_limitation;
  bool sub_core_model;

  unsigned max_sp_latency;
  unsigned max_int_latency;
  unsigned max_sfu_latency;
  unsigned max_dp_latency;
  unsigned max_tensor_core_latency;
  unsigned max_tma_latency;
  unsigned max_cp_async_latency;
  unsigned max_tensormap_latency;

  unsigned n_simt_cores_per_cluster;  // enabled SMs per GPC (max if hetero)
  unsigned n_simt_clusters;           // GPC count
  unsigned num_gpcs_alias;            // -gpgpu_num_gpcs
  unsigned num_sms_per_gpc_alias;     // -gpgpu_num_sms_per_gpc
  char *gpgpu_gpc_sms = nullptr;      // per-GPC counts, e.g. 16,16,16,16,16,16,18,18
  unsigned dsm_cpcs_per_gpc;          // default 3; each CPC is 6 slots
  gpu_topology_t m_topology;
  class OptionParser *m_opp;
  unsigned n_simt_ejection_buffer_size;
  unsigned ldst_unit_response_queue_size;
  unsigned gpgpu_cluster_response_ingress_sectors_per_cycle;
  unsigned gpgpu_cluster_response_dispatch_sectors_per_cycle;
  unsigned gpgpu_ldst_request_width;
  unsigned gpgpu_ldst_response_sectors_per_cycle;

  int simt_core_sim_order;

  unsigned smem_latency;
  unsigned gpgpu_smem_store_visibility_latency;
  unsigned gpgpu_barrier_release_latency;
  unsigned gpgpu_named_barrier_arrive_latency;
  unsigned gpgpu_named_barrier_arrive_visibility_latency;

  unsigned mem2device(unsigned memid) const { return memid + num_shader(); }

  // Jin: concurrent kernel on sm
  bool gpgpu_concurrent_kernel_sm;

  bool perfect_inst_const_cache;
  int perfect_inst_cache_override;
  bool perfect_instruction_cache() const {
    return perfect_inst_cache_override < 0
               ? perfect_inst_const_cache
               : perfect_inst_cache_override != 0;
  }
  unsigned inst_fetch_throughput;
  unsigned icache_address_scale;
  bool icache_prefetch_enable;
  unsigned icache_prefetch_streams;
  unsigned icache_prefetch_depth;
  unsigned icache_prefetch_issue_width;
  unsigned icache_gcc_preload_lines;
  unsigned icache_gcc_hit_latency;
  unsigned reg_file_port_throughput;

  // specialized unit config strings
  char *specialized_unit_string[SPECIALIZED_UNIT_NUM];
  mutable std::vector<specialized_unit_params> m_specialized_unit;
  unsigned m_specialized_unit_num;
};

// NCU-style warp stall reason classification
enum warp_stall_reason_t {
  STALL_SELECTED = 0,           // warp issued an instruction
  STALL_NO_INSTRUCTION,         // ibuffer empty or control hazard
  STALL_BARRIER,                // at CTA barrier (bar.sync / mbarrier.try_wait)
  STALL_MEMBAR,                 // at memory barrier
  STALL_WAIT_TMA,               // waiting for LDGSTS / TMA bulk wait
  STALL_WAIT_WGMMA,             // waiting for WGMMA async group
  STALL_WAIT_TCGEN05,           // waiting for TCGen05 LD/ST completion
  STALL_ATOMIC,                 // waiting for atomic completion
  STALL_SCOREBOARD_MEM_GLOBAL,  // RAW hazard on global/local mem load
  STALL_SCOREBOARD_MEM_SHARED,  // RAW hazard on shared mem op
  STALL_SCOREBOARD_TENSOR_CORE, // RAW hazard on tensor core result
  STALL_SCOREBOARD_SP_INT,      // RAW hazard on SP/INT/ALU result
  STALL_SCOREBOARD_SFU,         // RAW hazard on SFU/DP result
  STALL_SCOREBOARD_TMA,         // RAW hazard on TMA result
  STALL_SCOREBOARD_OTHER,       // RAW hazard, other producer
  STALL_MATH_PIPE_THROTTLE,     // ready but tensor core / SP / SFU FU full
  STALL_MIO_THROTTLE,           // ready but MEM FU full
  STALL_PIPE_STALL_OTHER,       // ready but other FU full
  STALL_NOT_SELECTED,           // eligible but another warp was issued
  NUM_STALL_REASONS,
};

struct shader_core_stats_pod {
  void *
      shader_core_stats_pod_start[0];  // DO NOT MOVE FROM THE TOP - spaceless
                                       // pointer to the start of this structure
  unsigned long long *shader_cycles;
  unsigned *m_num_sim_insn;   // number of scalar thread instructions committed
                              // by this shader core
  unsigned *m_num_sim_winsn;  // number of warp instructions committed by this
                              // shader core
  unsigned *m_last_num_sim_insn;
  unsigned *m_last_num_sim_winsn;
  unsigned *m_num_decoded_insn;  // number of instructions decoded by this shader core
  float *m_pipeline_duty_cycle;
  unsigned *m_num_FPdecoded_insn;
  unsigned *m_num_INTdecoded_insn;
  unsigned *m_num_storequeued_insn;
  unsigned *m_num_loadqueued_insn;
  unsigned *m_num_tex_inst;
  double *m_num_ialu_acesses;
  double *m_num_fp_acesses;
  double *m_num_imul_acesses;
  double *m_num_fpmul_acesses;
  double *m_num_idiv_acesses;
  double *m_num_fpdiv_acesses;
  double *m_num_sp_acesses;
  double *m_num_sfu_acesses;
  double *m_num_tensor_core_acesses;
  double *m_num_tex_acesses;
  double *m_num_const_acesses;
  double *m_num_dp_acesses;
  double *m_num_dpmul_acesses;
  double *m_num_dpdiv_acesses;
  double *m_num_sqrt_acesses;
  double *m_num_log_acesses;
  double *m_num_sin_acesses;
  double *m_num_exp_acesses;
  double *m_num_mem_acesses;
  unsigned *m_num_sp_committed;
  unsigned *m_num_tlb_hits;
  unsigned *m_num_tlb_accesses;
  unsigned *m_num_sfu_committed;
  unsigned *m_num_tensor_core_committed;
  unsigned *m_num_mem_committed;
  unsigned *m_read_regfile_acesses;
  unsigned *m_write_regfile_acesses;
  unsigned *m_non_rf_operands;
  double *m_num_imul24_acesses;
  double *m_num_imul32_acesses;
  unsigned *m_active_sp_lanes;
  unsigned *m_active_sfu_lanes;
  unsigned *m_active_tensor_core_lanes;
  unsigned *m_active_fu_lanes;
  unsigned *m_active_fu_mem_lanes;
  double *m_active_exu_threads;  // For power model
  double *m_active_exu_warps;    // For power model
  unsigned *m_n_diverge;  // number of divergence occurring in this shader
  unsigned gpgpu_n_load_insn;
  unsigned gpgpu_n_store_insn;
  unsigned gpgpu_n_shmem_insn;
  unsigned gpgpu_n_sstarr_insn;
  unsigned gpgpu_n_tex_insn;
  unsigned gpgpu_n_const_insn;
  unsigned gpgpu_n_param_insn;
  unsigned gpgpu_n_shmem_bkconflict;
  unsigned gpgpu_n_l1cache_bkconflict;
  int gpgpu_n_intrawarp_mshr_merge;
  unsigned gpgpu_n_cmem_portconflict;
  unsigned gpu_stall_shd_mem_breakdown[N_MEM_STAGE_ACCESS_TYPE]
                                      [N_MEM_STAGE_STALL_TYPE];
  unsigned gpu_reg_bank_conflict_stalls;
  unsigned *shader_cycle_distro;
  unsigned *last_shader_cycle_distro;
  unsigned *num_warps_issuable;
  unsigned gpgpu_n_stall_shd_mem;
  unsigned *single_issue_nums;
  unsigned *dual_issue_nums;

  unsigned ctas_completed;
  // memory access classification
  int gpgpu_n_mem_read_local;
  int gpgpu_n_mem_write_local;
  int gpgpu_n_mem_texture;
  int gpgpu_n_mem_const;
  int gpgpu_n_mem_read_global;
  int gpgpu_n_mem_write_global;
  int gpgpu_n_mem_read_inst;

  int gpgpu_n_mem_l2_writeback;
  int gpgpu_n_mem_l1_write_allocate;
  int gpgpu_n_mem_l2_write_allocate;

  int gpgpu_n_mem_tma;
  unsigned long long *m_tma_tx_completed;
  unsigned long long *m_tma_read_tx_completed;
  unsigned long long *m_tma_write_tx_completed;

  unsigned made_write_mfs;
  unsigned made_read_mfs;

  unsigned *gpgpu_n_shmem_bank_access;
  long *n_simt_to_mem;  // Interconnect power stats
  long *n_mem_to_simt;

  // NCU-style warp stall breakdown (accumulated across all SMs and schedulers)
  unsigned long long warp_stall_counts[NUM_STALL_REASONS];

  // WGMMA register-file traffic model counters.
  unsigned long long wgmma_collector_token_events;
  unsigned long long wgmma_collector_tokens_added;
  unsigned long long wgmma_collector_tokens_drained;
  unsigned long long wgmma_collector_active_cycles;
  unsigned long long wgmma_collector_max_backlog;

  unsigned long long tcgen05_issued[flash_gpgpu_sim::TCGEN05_TIMING_OP_COUNT];
  unsigned long long tcgen05_completed[flash_gpgpu_sim::TCGEN05_TIMING_OP_COUNT];
  unsigned long long tcgen05_backend_busy_cycles;
  unsigned long long tcgen05_recurrence_table_ops;
  unsigned long long tcgen05_recurrence_fallback_ops;
  unsigned long long tcgen05_shared_read_bytes;
  unsigned long long tma_shared_write_bytes;
  unsigned long long lsu_shared_write_denied_bytes;
  unsigned long long tcgen05_shared_read_cycles;
  unsigned long long tcgen05_lsu_read_denied_bytes;
  unsigned long long tcgen05_queue_full_stall_cycles;
  unsigned long long tcgen05_issue_interval_stall_cycles;
  unsigned long long tcgen05_commit_wait_cycles;
  unsigned long long tcgen05_ld_wait_cycles;
  unsigned long long tcgen05_st_wait_cycles;
  unsigned long long tcgen05_max_queue_occupancy;

  // Warp-instruction-level behavioral mbarrier.try_wait counters.
  unsigned long long mbarrier_logical_trywait;
  unsigned long long mbarrier_immediate_true;
  unsigned long long mbarrier_suspended_waits;
  unsigned long long mbarrier_rechecks;
  unsigned long long mbarrier_true_after_suspend;
  unsigned long long mbarrier_timeout_false;
  unsigned long long mbarrier_phase_wakeups;
  unsigned long long mbarrier_phase_wakeup_cycles;
  unsigned long long mbarrier_sleep_cycles;
  // Native fixed-latency register-file Allocate-stage counters.  Reads are
  // warp-wide physical register reads, not scalar lane accesses.
  unsigned long long native_rf_allocate_evaluations;
  unsigned long long native_rf_allocate_conflicts;
  unsigned long long native_rf_instructions;
  unsigned long long native_rf_physical_reads;
  unsigned long long native_rf_reuse_hits;
  unsigned long long native_rf_result_queue_stalls;
  unsigned long long native_rf_results_enqueued;
  unsigned long long native_rf_result_writeback_stall_cycles;
  unsigned long long native_rf_writeback_bank_stall_cycles;
  unsigned long long native_rf_physical_writes;
};

class shader_core_stats : public shader_core_stats_pod {
 public:
  shader_core_stats(const shader_core_config *config) {
    m_config = config;
    shader_core_stats_pod *pod = reinterpret_cast<shader_core_stats_pod *>(
        this->shader_core_stats_pod_start);
    memset(pod, 0, sizeof(shader_core_stats_pod));
    shader_cycles = (unsigned long long *)calloc(config->num_shader(),
                                                 sizeof(unsigned long long));
    m_num_sim_insn = (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_sim_winsn =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_last_num_sim_winsn =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_last_num_sim_insn =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_pipeline_duty_cycle =
        (float *)calloc(config->num_shader(), sizeof(float));
    m_num_decoded_insn =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_FPdecoded_insn =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_storequeued_insn =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_loadqueued_insn =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_tex_inst = (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_INTdecoded_insn =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_ialu_acesses = (double *)calloc(config->num_shader(), sizeof(double));
    m_num_fp_acesses = (double *)calloc(config->num_shader(), sizeof(double));
    m_num_imul_acesses = (double *)calloc(config->num_shader(), sizeof(double));
    m_num_imul24_acesses =
        (double *)calloc(config->num_shader(), sizeof(double));
    m_num_imul32_acesses =
        (double *)calloc(config->num_shader(), sizeof(double));
    m_num_fpmul_acesses =
        (double *)calloc(config->num_shader(), sizeof(double));
    m_num_idiv_acesses = (double *)calloc(config->num_shader(), sizeof(double));
    m_num_fpdiv_acesses =
        (double *)calloc(config->num_shader(), sizeof(double));
    m_num_dp_acesses = (double *)calloc(config->num_shader(), sizeof(double));
    m_num_dpmul_acesses =
        (double *)calloc(config->num_shader(), sizeof(double));
    m_num_dpdiv_acesses =
        (double *)calloc(config->num_shader(), sizeof(double));
    m_num_sp_acesses = (double *)calloc(config->num_shader(), sizeof(double));
    m_num_sfu_acesses = (double *)calloc(config->num_shader(), sizeof(double));
    m_num_tensor_core_acesses =
        (double *)calloc(config->num_shader(), sizeof(double));
    m_num_const_acesses =
        (double *)calloc(config->num_shader(), sizeof(double));
    m_num_tex_acesses = (double *)calloc(config->num_shader(), sizeof(double));
    m_num_sqrt_acesses = (double *)calloc(config->num_shader(), sizeof(double));
    m_num_log_acesses = (double *)calloc(config->num_shader(), sizeof(double));
    m_num_sin_acesses = (double *)calloc(config->num_shader(), sizeof(double));
    m_num_exp_acesses = (double *)calloc(config->num_shader(), sizeof(double));
    m_num_mem_acesses = (double *)calloc(config->num_shader(), sizeof(double));
    m_num_sp_committed =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_tlb_hits = (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_tlb_accesses =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_active_sp_lanes =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_active_sfu_lanes =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_active_tensor_core_lanes =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_active_fu_lanes =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_active_exu_threads =
        (double *)calloc(config->num_shader(), sizeof(double));
    m_active_exu_warps = (double *)calloc(config->num_shader(), sizeof(double));
    m_active_fu_mem_lanes =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_sfu_committed =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_tensor_core_committed =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_mem_committed =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_read_regfile_acesses =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_write_regfile_acesses =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_non_rf_operands =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_n_diverge = (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    shader_cycle_distro =
        (unsigned *)calloc(config->warp_size + 3, sizeof(unsigned));
    last_shader_cycle_distro =
        (unsigned *)calloc(m_config->warp_size + 3, sizeof(unsigned));
    single_issue_nums =
        (unsigned *)calloc(config->gpgpu_num_sched_per_core, sizeof(unsigned));
    dual_issue_nums =
        (unsigned *)calloc(config->gpgpu_num_sched_per_core, sizeof(unsigned));

    ctas_completed = 0;
    n_simt_to_mem = (long *)calloc(config->num_shader(), sizeof(long));
    n_mem_to_simt = (long *)calloc(config->num_shader(), sizeof(long));
    m_tma_tx_completed =
        (unsigned long long *)calloc(config->num_shader(),
                                     sizeof(unsigned long long));
    m_tma_read_tx_completed =
        (unsigned long long *)calloc(config->num_shader(),
                                     sizeof(unsigned long long));
    m_tma_write_tx_completed =
        (unsigned long long *)calloc(config->num_shader(),
                                     sizeof(unsigned long long));

    m_outgoing_traffic_stats = new traffic_breakdown("coretomem");
    m_incoming_traffic_stats = new traffic_breakdown("memtocore");

    gpgpu_n_shmem_bank_access =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));

    m_shader_dynamic_warp_issue_distro.resize(config->num_shader());
    m_shader_warp_slot_issue_distro.resize(config->num_shader());
  }

  ~shader_core_stats() {
    delete m_outgoing_traffic_stats;
    delete m_incoming_traffic_stats;
    free(m_num_sim_insn);
    free(m_num_sim_winsn);
    free(m_num_FPdecoded_insn);
    free(m_num_INTdecoded_insn);
    free(m_num_storequeued_insn);
    free(m_num_loadqueued_insn);
    free(m_num_ialu_acesses);
    free(m_num_fp_acesses);
    free(m_num_imul_acesses);
    free(m_num_tex_inst);
    free(m_num_fpmul_acesses);
    free(m_num_idiv_acesses);
    free(m_num_fpdiv_acesses);
    free(m_num_sp_acesses);
    free(m_num_sfu_acesses);
    free(m_num_tensor_core_acesses);
    free(m_num_tex_acesses);
    free(m_num_const_acesses);
    free(m_num_dp_acesses);
    free(m_num_dpmul_acesses);
    free(m_num_dpdiv_acesses);
    free(m_num_sqrt_acesses);
    free(m_num_log_acesses);
    free(m_num_sin_acesses);
    free(m_num_exp_acesses);
    free(m_num_mem_acesses);
    free(m_num_sp_committed);
    free(m_num_tlb_hits);
    free(m_num_tlb_accesses);
    free(m_num_sfu_committed);
    free(m_num_tensor_core_committed);
    free(m_num_mem_committed);
    free(m_read_regfile_acesses);
    free(m_write_regfile_acesses);
    free(m_non_rf_operands);
    free(m_num_imul24_acesses);
    free(m_num_imul32_acesses);
    free(m_active_sp_lanes);
    free(m_active_sfu_lanes);
    free(m_active_tensor_core_lanes);
    free(m_active_fu_lanes);
    free(m_active_exu_threads);
    free(m_active_exu_warps);
    free(m_active_fu_mem_lanes);
    free(m_n_diverge);
    free(shader_cycle_distro);
    free(last_shader_cycle_distro);
    free(m_tma_tx_completed);
    free(m_tma_read_tx_completed);
    free(m_tma_write_tx_completed);
  }

  void aggregate(const shader_core_stats &other, int sm_lhs, int sm_rhs);
  void clear_accumulator();

  void new_grid() {}

  void event_warp_issued(unsigned s_id, unsigned warp_id, unsigned num_issued,
                         unsigned dynamic_warp_id);

  void visualizer_print(gzFile visualizer_file);

  void print(FILE *fout) const;

  const std::vector<std::vector<unsigned>> &get_dynamic_warp_issue() const {
    return m_shader_dynamic_warp_issue_distro;
  }

  const std::vector<std::vector<unsigned>> &get_warp_slot_issue() const {
    return m_shader_warp_slot_issue_distro;
  }

 private:
  const shader_core_config *m_config;

  traffic_breakdown *m_outgoing_traffic_stats;  // core to memory partitions
  traffic_breakdown *m_incoming_traffic_stats;  // memory partition to core

  // Counts the instructions issued for each dynamic warp.
  std::vector<std::vector<unsigned>> m_shader_dynamic_warp_issue_distro;
  std::vector<unsigned> m_last_shader_dynamic_warp_issue_distro;
  std::vector<std::vector<unsigned>> m_shader_warp_slot_issue_distro;
  std::vector<unsigned> m_last_shader_warp_slot_issue_distro;

  friend class power_stat_t;
  friend class shader_core_ctx;
  friend class ldst_unit;
  friend class simt_core_cluster;
  friend class sst_simt_core_cluster;
  friend class scheduler_unit;
  friend class TwoLevelScheduler;
  friend class LooseRoundRobbinScheduler;
};

class memory_config;
class shader_core_mem_fetch_allocator : public mem_fetch_allocator {
 public:
  shader_core_mem_fetch_allocator(unsigned core_id, unsigned cluster_id,
                                  const memory_config *config) {
    m_core_id = core_id;
    m_cluster_id = cluster_id;
    m_memory_config = config;
  }
  mem_fetch *alloc(new_addr_type addr, mem_access_type type, unsigned size,
                   bool wr, unsigned long long cycle,
                   unsigned long long streamID) const;
  mem_fetch *alloc(new_addr_type addr, mem_access_type type,
                   const active_mask_t &active_mask,
                   const mem_access_byte_mask_t &byte_mask,
                   const mem_access_sector_mask_t &sector_mask, unsigned size,
                   bool wr, unsigned long long cycle, unsigned wid,
                   unsigned sid, unsigned tpc, mem_fetch *original_mf,
                   unsigned long long streamID) const;
  mem_fetch *alloc(const warp_inst_t &inst, const mem_access_t &access,
                   unsigned long long cycle) const {
    warp_inst_t inst_copy = inst;
    mem_fetch *mf = new mem_fetch(
        access, &inst_copy, inst.get_streamID(),
        access.is_write() ? WRITE_PACKET_SIZE : READ_PACKET_SIZE,
        inst.warp_id(), m_core_id, m_cluster_id, m_memory_config, cycle);
    return mf;
  }

  mem_fetch *alloc(const mem_access_t &access, unsigned long long cycle,
                   unsigned long long streamID) const {
    mem_fetch *mf = new mem_fetch(access, nullptr, streamID, READ_PACKET_SIZE, -1, 
                                  m_core_id, m_cluster_id, m_memory_config, cycle);
    return mf;
  }

 private:
  unsigned m_core_id;
  unsigned m_cluster_id;
  const memory_config *m_memory_config;
};

class shader_core_ctx : public core_t {
 public:
  // creator:
  shader_core_ctx(class gpgpu_sim *gpu, class simt_core_cluster *cluster,
                  unsigned shader_id, unsigned tpc_id,
                  const shader_core_config *config,
                  const memory_config *mem_config, shader_core_stats *stats);

  // used by simt_core_cluster:
  // modifiers
  void cycle();
  shd_warp_t *get_shd_warp(unsigned warp_id) { return m_warp[warp_id]; }
  void abandon_warp(unsigned warp_id);
  void stop_warp_after_fatal(unsigned warp_id);
  void note_peer_smem_access(unsigned warp_id, unsigned long long address) {
    m_barriers.note_peer_smem_access(warp_id, address);
  }
  void reinit(unsigned start_thread, unsigned end_thread,
              bool reset_not_completed);
  void issue_block2core(class kernel_info_t &kernel);
  void release_finished_cta(unsigned cta_num, kernel_info_t *kernel);
  void release_pending_tma_ctas();
  void enqueue_clc(unsigned warp, uint32_t response, uint32_t barrier,
                   bool broadcast);
  void arbitrate_clc(uint64_t now);
  void deliver_clc(uint64_t now);
  bool clc_pending_for_cta(unsigned cta) const;
  virtual void complete_clc_architectural(unsigned cta, uint32_t barrier) {}

  void cache_flush();
  void cache_invalidate();
  void accept_tma_response(mem_fetch *mf);
  void accept_fetch_response(mem_fetch *mf);
  void accept_ldst_unit_response(class mem_fetch *mf);
  void accumulate_ldst_transport_stats(
      memory_transport_service_stats &ldst_request,
      memory_transport_service_stats &ldst_response) const;
  void broadcast_barrier_reduction(unsigned cta_id, unsigned bar_id,
                                   warp_set_t warps);
  void set_kernel(kernel_info_t *k) {
    assert(k);
    m_kernel = k;
    //        k->inc_running();
    printf("GPGPU-Sim uArch: Shader %d bind to kernel %u \'%s\'\n", m_sid,
           m_kernel->get_uid(), m_kernel->name().c_str());
    // Reset per-kernel state when a new kernel is assigned
    m_barriers.reset_mbarrier();
    m_total_ctas_issued = 0;
  }
  PowerscalingCoefficients *scaling_coeffs;
  // accessors
  bool tma_response_buffer_full() const;
  unsigned get_total_ctas_issued() const { return m_total_ctas_issued; }
  bool fetch_unit_response_buffer_full() const;
  bool ldst_unit_response_buffer_full() const;
  unsigned get_not_completed() const {
    return m_not_completed + (m_pending_tma_cta_releases.empty() ? 0 : 1);
  }
  unsigned get_n_active_cta() const { return m_n_active_cta; }
  void record_matrix_store_proxy_visibility(unsigned warp_id,
                                            unsigned scheduler_id,
                                            unsigned long long cycle) {
    m_shared_proxy_timing.record_matrix_store(warp_id, scheduler_id, cycle);
  }
  bool async_proxy_fence_ready(unsigned warp_id,
                               unsigned long long cycle) const {
    return m_shared_proxy_timing.fence_ready(warp_id, cycle);
  }
  void reset_shared_proxy_warp(unsigned warp_id) {
    m_shared_proxy_timing.reset_warp(warp_id);
  }
  unsigned isactive() const {
    if (m_n_active_cta > 0)
      return 1;
    else
      return 0;
  }
 kernel_info_t *get_kernel() { return m_kernel; }
  void clear_kernel_binding(const kernel_info_t *kernel) {
    if (m_kernel == kernel) m_kernel = nullptr;
  }
 unsigned get_sid() const { return m_sid; }
  class simt_core_cluster *get_cluster() const { return m_cluster; }

  // Get logical CTA ID and logical Warp ID from hardware warp ID
  virtual int get_logical_cta_id(unsigned warp_id) const;
  virtual int get_cta_warp_id(unsigned warp_id) const;
  // Native SASS barrier queries receive results from the shared timing state.
  // A zero queried mask denotes the legacy completed suspending wait; otherwise
  // only queried lanes are updated from completed_mask. PTX owns its predicate
  // state separately and therefore uses this default no-op.
  virtual void complete_mbarrier_try_wait(
      unsigned warp_id, uint32_t queried_mask = 0, uint32_t completed_mask = 0) {
    (void)warp_id;
    (void)queried_mask;
    (void)completed_mask;
  }

  // used by functional simulation:
  // modifiers
  virtual void warp_exit(unsigned warp_id);

  // Ni: Unset ldgdepbar
  void unset_depbar(const warp_inst_t &inst);

  // accessors
  virtual bool warp_waiting_at_barrier(unsigned warp_id) const;
  barrier_wait_type_t get_warp_barrier_type(unsigned warp_id) const;
  void get_pdom_stack_top_info(unsigned tid, unsigned *pc, unsigned *rpc) const;
  float get_current_occupancy(unsigned long long &active,
                              unsigned long long &total) const;

  // used by pipeline timing model components:
  // modifiers
  void mem_instruction_stats(const warp_inst_t &inst);
  void decrement_atomic_count(unsigned wid, unsigned n, bool async = false);
  void inc_store_req(unsigned warp_id) { m_warp[warp_id]->inc_store_req(); }
  void dec_inst_in_pipeline(unsigned warp_id) {
    m_warp[warp_id]->dec_inst_in_pipeline();
  }  // also used in writeback()
  void store_ack(class mem_fetch *mf);
  bool warp_waiting_at_mem_barrier(unsigned warp_id);
  bool prior_memory_complete(unsigned warp_id) const;
  void set_max_cta(const kernel_info_t &kernel);
  void warp_inst_complete(const warp_inst_t &inst);
  void warp_inst_operands_read(const warp_inst_t &inst);
  void complete_inst_without_writeback(warp_inst_t *inst);
  void begin_alu_scoreboard_forwarding(const warp_inst_t &inst);
  void complete_shared_store(unsigned warp_id, const active_mask_t &mask);
  bool shared_fence_issue_ready(unsigned warp_id, const warp_inst_t *inst);
  bool named_barrier_issue_ready(unsigned warp_id) const;
  bool named_arrive_warp_ready(unsigned warp_id) const;
  bool mio_queue_can_issue(const warp_inst_t &inst, unsigned scheduler_id,
                           unsigned long long cycle);
  void mio_queue_reserve(const warp_inst_t &inst, unsigned scheduler_id,
                         unsigned long long cycle);
  void mio_queue_begin_service(const warp_inst_t &inst,
                               unsigned long long cycle);
  void tma_begin_service(const warp_inst_t &inst, unsigned long long cycle);
  bool cta_barrier_can_issue(const warp_inst_t &inst,
                             unsigned long long cycle) const;
  void cta_barrier_reserve(const warp_inst_t &inst,
                           unsigned long long cycle);
  bool tensor_core_scheduler_can_issue(const warp_inst_t &inst,
                                       unsigned scheduler_id,
                                       unsigned long long cycle) const;
  void tensor_core_scheduler_reserve(const warp_inst_t &inst,
                                     unsigned scheduler_id,
                                     unsigned long long cycle);
  bool native_register_file_can_issue(const warp_inst_t &inst,
                                      unsigned dynamic_warp_id,
                                      unsigned scheduler_id) const;

 // accessors
 std::list<unsigned> get_regs_written(const inst_t &fvt) const;
 const shader_core_config *get_config() const { return m_config; }

  // Cluster TMA multicast: return shared memory of a CTA running on this SM.
  // Returns nullptr if the CTA slot is not currently occupied.
  class memory_space *get_cta_smem(unsigned hw_cta_id) const;
  void bind_frontend_shared_memory(unsigned cta_id, memory_space *memory) {
    assert(cta_id < MAX_CTA_PER_SHADER && memory);
    assert(!m_cta_smem[cta_id] || m_cta_smem[cta_id] == memory);
    m_cta_smem[cta_id] = memory;
  }
  void initialize_stored_mbarrier(unsigned cta, unsigned warp, unsigned address,
                                  unsigned count, bool parity) {
    m_barriers.initialize_native_stored_barrier(cta, warp, address, count,
                                                parity);
  }

  // Cluster membership for TMA multicast peer matching (issue-order group
  // within this simt_core_cluster; size = n_cores_per_cluster CTAs per group).
  unsigned get_cta_cluster_group(unsigned hw_cta_id) const;
  bool is_cta_slot_active(unsigned hw_cta_id) const;
  bool cta_slot_has_threads(unsigned hw_cta_id) const;
  void set_cta_cluster_group(unsigned hw_cta_id, unsigned group);
  // TB-cluster relative rank (%cluster_ctarank); used by ctaMask filtering.
  unsigned get_cta_cluster_rank(unsigned hw_cta_id) const;
  void set_cta_cluster_rank(unsigned hw_cta_id, unsigned rank);
  unsigned count_free_cta_slots(kernel_info_t &kernel) const;
  void dump_live_cta_waits(FILE *fp);
  void wait_at_cluster_barrier(unsigned warp_id) {
    m_barriers.wait_cluster_barrier(warp_id);
  }
  void release_from_cluster_barrier(unsigned warp_id) {
    m_barriers.release_cluster_barrier(warp_id);
  }
  unsigned active_warps_in_cta(unsigned hw_cta_id) const {
    return m_barriers.active_warps_in_cta(hw_cta_id);
  }
  warp_set_t active_warp_mask(unsigned hw_cta_id) const {
    return m_barriers.active_warp_mask(hw_cta_id);
  }

  void dsm_note_lane_op(flash_gpgpu_sim::dsm_lane_op_t op);
  void dsm_issue_lane_ops(warp_inst_t &inst);
  shared_memory_service_t &smem_service() { return m_smem; }
  void smem_cycle();
  unsigned consume_tc_shared_read(unsigned half, unsigned bytes);
  unsigned consume_region_shared_write(unsigned half, unsigned bytes);
  uint64_t reserve_tma_shared_write(uint64_t start,
      flash_gpgpu_sim::shared_bandwidth_t::bytes_t bytes);

  // Complete pending mbarrier tx on this SM's CTA if armed (cluster peer path).
  void try_complete_cluster_peer_mbarrier(unsigned hw_cta_id,
                                          uint32_t mbarrier_addr,
                                          uint32_t completed_tx_count);
  // Remote mbarrier ops delivered via the DSM fabric (owner CTA is local).
  void remote_mbarrier_arrive(unsigned hw_cta_id, uint32_t mbarrier_addr,
                              uint32_t arrival_count);
  void remote_mbarrier_expect_tx(unsigned hw_cta_id, uint32_t mbarrier_addr,
                                 uint32_t expected_tx_count);
  bool register_remote_mbarrier_wait(unsigned hw_cta_id, uint32_t mbarrier_addr,
                                     int parity, unsigned src_cid,
                                     unsigned src_hw_cta, unsigned src_warp_id);
  void notify_remote_mbarrier_waiters(unsigned hw_cta_id,
                                      uint32_t mbarrier_addr);
  void release_remote_mbarrier_waiter(unsigned warp_id);

 void print_cache_stats(FILE *fp, unsigned &dl1_accesses,
                        unsigned &dl1_misses);

  void get_cache_stats(cache_stats &cs);
  void get_L1I_sub_stats(struct cache_sub_stats &css) const;
  void get_instruction_prefetch_stats(
      flash_gpgpu_sim::instruction_stream_buffer_stats &stats) const;
  void get_L1D_sub_stats(struct cache_sub_stats &css) const;
  void get_L1C_sub_stats(struct cache_sub_stats &css) const;
  void get_L1T_sub_stats(struct cache_sub_stats &css) const;

  void get_icnt_power_stats(long &n_simt_to_mem, long &n_mem_to_simt) const;

  // debug:
  void display_simt_state(FILE *fout, int mask) const;
  void display_pipeline(FILE *fout, int print_mem, int mask3bit) const;

  void incload_stat() { m_stats->m_num_loadqueued_insn[m_sid]++; }
  void incstore_stat() { m_stats->m_num_storequeued_insn[m_sid]++; }
  void inc_tma_tx_completed(bool is_write) {
    m_stats->m_tma_tx_completed[m_sid]++;
    if (is_write) {
      m_stats->m_tma_write_tx_completed[m_sid]++;
    } else {
      m_stats->m_tma_read_tx_completed[m_sid]++;
    }
  }
  void incialu_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_ialu_acesses[m_sid] =
          m_stats->m_num_ialu_acesses[m_sid] + (double)active_count * latency +
          inactive_lanes_accesses_nonsfu(active_count, latency);
    } else {
      m_stats->m_num_ialu_acesses[m_sid] =
          m_stats->m_num_ialu_acesses[m_sid] + (double)active_count * latency;
    }
    m_stats->m_active_exu_threads[m_sid] += active_count;
    m_stats->m_active_exu_warps[m_sid]++;
  }
  void incimul_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_imul_acesses[m_sid] =
          m_stats->m_num_imul_acesses[m_sid] + (double)active_count * latency +
          inactive_lanes_accesses_nonsfu(active_count, latency);
    } else {
      m_stats->m_num_imul_acesses[m_sid] =
          m_stats->m_num_imul_acesses[m_sid] + (double)active_count * latency;
    }
    m_stats->m_active_exu_threads[m_sid] += active_count;
    m_stats->m_active_exu_warps[m_sid]++;
  }
  void incimul24_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_imul24_acesses[m_sid] =
          m_stats->m_num_imul24_acesses[m_sid] +
          (double)active_count * latency +
          inactive_lanes_accesses_nonsfu(active_count, latency);
    } else {
      m_stats->m_num_imul24_acesses[m_sid] =
          m_stats->m_num_imul24_acesses[m_sid] + (double)active_count * latency;
    }
    m_stats->m_active_exu_threads[m_sid] += active_count;
    m_stats->m_active_exu_warps[m_sid]++;
  }
  void incimul32_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_imul32_acesses[m_sid] =
          m_stats->m_num_imul32_acesses[m_sid] +
          (double)active_count * latency +
          inactive_lanes_accesses_sfu(active_count, latency);
    } else {
      m_stats->m_num_imul32_acesses[m_sid] =
          m_stats->m_num_imul32_acesses[m_sid] + (double)active_count * latency;
    }
    m_stats->m_active_exu_threads[m_sid] += active_count;
    m_stats->m_active_exu_warps[m_sid]++;
  }
  void incidiv_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_idiv_acesses[m_sid] =
          m_stats->m_num_idiv_acesses[m_sid] + (double)active_count * latency +
          inactive_lanes_accesses_sfu(active_count, latency);
    } else {
      m_stats->m_num_idiv_acesses[m_sid] =
          m_stats->m_num_idiv_acesses[m_sid] + (double)active_count * latency;
    }
    m_stats->m_active_exu_threads[m_sid] += active_count;
    m_stats->m_active_exu_warps[m_sid]++;
  }
  void incfpalu_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_fp_acesses[m_sid] =
          m_stats->m_num_fp_acesses[m_sid] + (double)active_count * latency +
          inactive_lanes_accesses_nonsfu(active_count, latency);
    } else {
      m_stats->m_num_fp_acesses[m_sid] =
          m_stats->m_num_fp_acesses[m_sid] + (double)active_count * latency;
    }
    m_stats->m_active_exu_threads[m_sid] += active_count;
    m_stats->m_active_exu_warps[m_sid]++;
  }
  void incfpmul_stat(unsigned active_count, double latency) {
    // printf("FP MUL stat increament\n");
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_fpmul_acesses[m_sid] =
          m_stats->m_num_fpmul_acesses[m_sid] + (double)active_count * latency +
          inactive_lanes_accesses_nonsfu(active_count, latency);
    } else {
      m_stats->m_num_fpmul_acesses[m_sid] =
          m_stats->m_num_fpmul_acesses[m_sid] + (double)active_count * latency;
    }
    m_stats->m_active_exu_threads[m_sid] += active_count;
    m_stats->m_active_exu_warps[m_sid]++;
  }
  void incfpdiv_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_fpdiv_acesses[m_sid] =
          m_stats->m_num_fpdiv_acesses[m_sid] + (double)active_count * latency +
          inactive_lanes_accesses_sfu(active_count, latency);
    } else {
      m_stats->m_num_fpdiv_acesses[m_sid] =
          m_stats->m_num_fpdiv_acesses[m_sid] + (double)active_count * latency;
    }
    m_stats->m_active_exu_threads[m_sid] += active_count;
    m_stats->m_active_exu_warps[m_sid]++;
  }
  void incdpalu_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_dp_acesses[m_sid] =
          m_stats->m_num_dp_acesses[m_sid] + (double)active_count * latency +
          inactive_lanes_accesses_nonsfu(active_count, latency);
    } else {
      m_stats->m_num_dp_acesses[m_sid] =
          m_stats->m_num_dp_acesses[m_sid] + (double)active_count * latency;
    }
    m_stats->m_active_exu_threads[m_sid] += active_count;
    m_stats->m_active_exu_warps[m_sid]++;
  }
  void incdpmul_stat(unsigned active_count, double latency) {
    // printf("FP MUL stat increament\n");
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_dpmul_acesses[m_sid] =
          m_stats->m_num_dpmul_acesses[m_sid] + (double)active_count * latency +
          inactive_lanes_accesses_nonsfu(active_count, latency);
    } else {
      m_stats->m_num_dpmul_acesses[m_sid] =
          m_stats->m_num_dpmul_acesses[m_sid] + (double)active_count * latency;
    }
    m_stats->m_active_exu_threads[m_sid] += active_count;
    m_stats->m_active_exu_warps[m_sid]++;
  }
  void incdpdiv_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_dpdiv_acesses[m_sid] =
          m_stats->m_num_dpdiv_acesses[m_sid] + (double)active_count * latency +
          inactive_lanes_accesses_sfu(active_count, latency);
    } else {
      m_stats->m_num_dpdiv_acesses[m_sid] =
          m_stats->m_num_dpdiv_acesses[m_sid] + (double)active_count * latency;
    }
    m_stats->m_active_exu_threads[m_sid] += active_count;
    m_stats->m_active_exu_warps[m_sid]++;
  }

  void incsqrt_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_sqrt_acesses[m_sid] =
          m_stats->m_num_sqrt_acesses[m_sid] + (double)active_count * latency +
          inactive_lanes_accesses_sfu(active_count, latency);
    } else {
      m_stats->m_num_sqrt_acesses[m_sid] =
          m_stats->m_num_sqrt_acesses[m_sid] + (double)active_count * latency;
    }
    m_stats->m_active_exu_threads[m_sid] += active_count;
    m_stats->m_active_exu_warps[m_sid]++;
  }

  void inclog_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_log_acesses[m_sid] =
          m_stats->m_num_log_acesses[m_sid] + (double)active_count * latency +
          inactive_lanes_accesses_sfu(active_count, latency);
    } else {
      m_stats->m_num_log_acesses[m_sid] =
          m_stats->m_num_log_acesses[m_sid] + (double)active_count * latency;
    }
    m_stats->m_active_exu_threads[m_sid] += active_count;
    m_stats->m_active_exu_warps[m_sid]++;
  }

  void incexp_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_exp_acesses[m_sid] =
          m_stats->m_num_exp_acesses[m_sid] + (double)active_count * latency +
          inactive_lanes_accesses_sfu(active_count, latency);
    } else {
      m_stats->m_num_exp_acesses[m_sid] =
          m_stats->m_num_exp_acesses[m_sid] + (double)active_count * latency;
    }
    m_stats->m_active_exu_threads[m_sid] += active_count;
    m_stats->m_active_exu_warps[m_sid]++;
  }

  void incsin_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_sin_acesses[m_sid] =
          m_stats->m_num_sin_acesses[m_sid] + (double)active_count * latency +
          inactive_lanes_accesses_sfu(active_count, latency);
    } else {
      m_stats->m_num_sin_acesses[m_sid] =
          m_stats->m_num_sin_acesses[m_sid] + (double)active_count * latency;
    }
    m_stats->m_active_exu_threads[m_sid] += active_count;
    m_stats->m_active_exu_warps[m_sid]++;
  }

  void inctensor_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_tensor_core_acesses[m_sid] =
          m_stats->m_num_tensor_core_acesses[m_sid] +
          (double)active_count * latency +
          inactive_lanes_accesses_sfu(active_count, latency);
    } else {
      m_stats->m_num_tensor_core_acesses[m_sid] =
          m_stats->m_num_tensor_core_acesses[m_sid] +
          (double)active_count * latency;
    }
    m_stats->m_active_exu_threads[m_sid] += active_count;
    m_stats->m_active_exu_warps[m_sid]++;
  }

  void inctex_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_tex_acesses[m_sid] =
          m_stats->m_num_tex_acesses[m_sid] + (double)active_count * latency +
          inactive_lanes_accesses_sfu(active_count, latency);
    } else {
      m_stats->m_num_tex_acesses[m_sid] =
          m_stats->m_num_tex_acesses[m_sid] + (double)active_count * latency;
    }
    m_stats->m_active_exu_threads[m_sid] += active_count;
    m_stats->m_active_exu_warps[m_sid]++;
  }

  void inc_const_accesses(unsigned active_count) {
    m_stats->m_num_const_acesses[m_sid] =
        m_stats->m_num_const_acesses[m_sid] + active_count;
  }

  void incsfu_stat(unsigned active_count, double latency) {
    m_stats->m_num_sfu_acesses[m_sid] =
        m_stats->m_num_sfu_acesses[m_sid] + (double)active_count * latency;
  }
  void incsp_stat(unsigned active_count, double latency) {
    m_stats->m_num_sp_acesses[m_sid] =
        m_stats->m_num_sp_acesses[m_sid] + (double)active_count * latency;
  }
  void incmem_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_mem_acesses[m_sid] =
          m_stats->m_num_mem_acesses[m_sid] + (double)active_count * latency +
          inactive_lanes_accesses_nonsfu(active_count, latency);
    } else {
      m_stats->m_num_mem_acesses[m_sid] =
          m_stats->m_num_mem_acesses[m_sid] + (double)active_count * latency;
    }
  }
  void incexecstat(warp_inst_t *&inst);

  void incregfile_reads(unsigned active_count) {
    m_stats->m_read_regfile_acesses[m_sid] =
        m_stats->m_read_regfile_acesses[m_sid] + active_count;
  }
  void incregfile_writes(unsigned active_count) {
    m_stats->m_write_regfile_acesses[m_sid] =
        m_stats->m_write_regfile_acesses[m_sid] + active_count;
  }
  void incnon_rf_operands(unsigned active_count) {
    m_stats->m_non_rf_operands[m_sid] =
        m_stats->m_non_rf_operands[m_sid] + active_count;
  }

  void incspactivelanes_stat(unsigned active_count) {
    m_stats->m_active_sp_lanes[m_sid] =
        m_stats->m_active_sp_lanes[m_sid] + active_count;
  }
  void incsfuactivelanes_stat(unsigned active_count) {
    m_stats->m_active_sfu_lanes[m_sid] =
        m_stats->m_active_sfu_lanes[m_sid] + active_count;
  }
  void incfuactivelanes_stat(unsigned active_count) {
    m_stats->m_active_fu_lanes[m_sid] =
        m_stats->m_active_fu_lanes[m_sid] + active_count;
  }
  void incfumemactivelanes_stat(unsigned active_count) {
    m_stats->m_active_fu_mem_lanes[m_sid] =
        m_stats->m_active_fu_mem_lanes[m_sid] + active_count;
  }

  void inc_simt_to_mem(unsigned n_flits) {
    m_stats->n_simt_to_mem[m_sid] += n_flits;
  }
  bool check_if_non_released_reduction_barrier(warp_inst_t &inst);

 protected:
  unsigned inactive_lanes_accesses_sfu(unsigned active_count, double latency) {
    return (((32 - active_count) >> 1) * latency) +
           (((32 - active_count) >> 3) * latency) +
           (((32 - active_count) >> 3) * latency);
  }
  unsigned inactive_lanes_accesses_nonsfu(unsigned active_count,
                                          double latency) {
    return (((32 - active_count) >> 1) * latency);
  }

  int test_res_bus(int latency);
  address_type next_pc(int tid) const;
  void fetch();
  void register_cta_thread_exit(unsigned cta_num, kernel_info_t *kernel);

  void decode();

  void issue();
  friend class scheduler_unit;  // this is needed to use private issue warp.
  friend class barrier_set_t;
  friend class TwoLevelScheduler;
  friend class LooseRoundRobbinScheduler;
  bool can_issue_wgmma_warpgroup(const unsigned *warp_ids, unsigned count,
                                 register_set &pipe_reg_set,
                                 const warp_inst_t *inst,
                                 const char **reason = NULL) const;
  enum wgmma_arrival_status_t {
    WGMMA_ARRIVAL_STALL,
    WGMMA_ARRIVAL_LATCHED,
    WGMMA_ARRIVAL_COMPLETE,
  };
  wgmma_arrival_status_t register_wgmma_warp_arrival(
      unsigned warp_id, const unsigned *warp_ids, unsigned count,
      register_set &pipe_reg_set, const warp_inst_t *inst, unsigned sch_id,
      const char **reason = NULL);
  void release_wgmma_warp_arrivals(unsigned cta_id, unsigned warpgroup_id);
  void cleanup_wgmma_warp_arrivals(unsigned cta_id);
  bool wgmma_result_dispatch_can_issue(const warp_inst_t *inst,
                                       unsigned long long cycle,
                                       unsigned scheduler_id);
  bool tma_frontend_available(const warp_inst_t *inst,
                              const active_mask_t &active_mask) const;
  bool mio_issue_ready(unsigned long long cycle) {
    return m_mio_issue_timing.ready(
        cycle, m_config->gpgpu_mio_issue_interval,
        m_config->gpgpu_mio_issue_queue_depth);
  }
  bool tcgen05_frontend_available(const warp_inst_t *inst,
                                  const active_mask_t &active_mask,
                                  uint64_t cycle, unsigned warp_id,
                                  unsigned partition);
  unsigned wgmma_cta_warpgroup_id(unsigned warp_id) const;
  bool wgmma_issued_this_cycle() const { return m_wgmma_issued_this_cycle; }
  void mark_scheduler_issued(unsigned sch_id);
  void native_register_file_allocate(warp_inst_t &inst);
  void native_register_file_retire(const warp_inst_t &inst);
  void native_register_file_cycle();
  void mark_wgmma_issued();
  unsigned long long wgmma_rf_traffic_tokens(const warp_inst_t *inst) const;
  void drain_wgmma_rf_traffic();
  virtual void issue_warp(register_set &warp, const warp_inst_t *pI,
                          const active_mask_t &active_mask, unsigned warp_id,
                          unsigned sch_id);
  virtual void issue_wgmma_warpgroup(register_set &warp, const warp_inst_t *pI,
                                     const unsigned *warp_ids, unsigned count,
                                     unsigned sch_id);
  virtual void issue_wgmma_warpgroup_control(register_set &warp,
                                             const warp_inst_t *pI,
                                             const unsigned *warp_ids,
                                             unsigned count, unsigned sch_id);

  void create_front_pipeline();
  void create_schedulers();
  void create_exec_pipeline();

  // pure virtual methods implemented based on the current execution mode
  // (execution-driven vs trace-driven)
  virtual void init_warps(unsigned cta_id, unsigned start_thread,
                          unsigned end_thread, unsigned ctaid, int cta_size,
                          kernel_info_t &kernel);
  virtual void release_frontend_cta(unsigned cta_id) {}
  virtual void reset_frontend() {}
  virtual void checkExecutionStatusAndUpdate(warp_inst_t &inst, unsigned t,
                                             unsigned tid) = 0;
  virtual void func_exec_inst(warp_inst_t &inst) = 0;
  // Apply an already-issued collective to a non-representative participant.
  // This updates architectural state but must not issue another timing op.
  // PTX has already evaluated the group and only advances participant PCs;
  // native frontends may still need to evaluate each participant's semantics.
  virtual void execute_collective_participant(warp_inst_t &inst) = 0;

  virtual unsigned initialize_frontend_thread(kernel_info_t &kernel,
                                               unsigned tid,
                                               unsigned threads_left,
                                               unsigned hardware_cta) = 0;

  virtual void create_shd_warp() = 0;

  virtual const warp_inst_t *get_next_inst(unsigned warp_id,
                                           address_type pc) = 0;
  virtual void get_pdom_stack_top_info(unsigned warp_id, const warp_inst_t *pI,
                                       unsigned *pc, unsigned *rpc) = 0;
  virtual const active_mask_t &get_active_mask(unsigned warp_id,
                                               const warp_inst_t *pI) = 0;
  virtual bool frontend_instruction_can_issue(unsigned warp_id) {
    return true;
  }

  // Returns numbers of addresses in translated_addrs
  unsigned translate_local_memaddr(address_type localaddr, unsigned tid,
                                   unsigned num_shader, unsigned datasize,
                                   new_addr_type *translated_addrs);

  void read_operands();

  void execute();

  void writeback();

  // used in display_pipeline():
  void dump_warp_state(FILE *fout) const;
  void print_stage(unsigned int stage, FILE *fout) const;

  unsigned long long m_last_inst_gpu_sim_cycle;
  unsigned long long m_last_inst_gpu_tot_sim_cycle;

  // general information
  unsigned m_sid;  // shader id
  unsigned m_tpc;  // texture processor cluster id (aka, node id when using
                   // interconnect concentration)
  unsigned m_total_ctas_issued = 0;  // CTAs issued for current kernel
  unsigned long long m_next_cta_admission_cycle = 0;
  const shader_core_config *m_config;
  const memory_config *m_memory_config;
  class simt_core_cluster *m_cluster;

  // statistics
  shader_core_stats *m_stats;

  // CTA scheduling / hardware thread allocation
  struct cta_lifecycle_state_t {
    bool active = false;
    bool ever_used = false;
    bool threads_exited = false;
    bool pending_tma = false;
    unsigned kernel_uid = 0;
    unsigned logical_cta_id = 0;
    unsigned generation = 0;
    unsigned long long admit_cycle = 0;
    unsigned long long threads_exit_cycle = 0;
    unsigned long long last_release_cycle = 0;
    unsigned long long replacement_ready_cycle = 0;
  };

  unsigned m_n_active_cta;  // number of Cooperative Thread Arrays (blocks)
                            // currently running on this shader.
  unsigned m_cta_status[MAX_CTA_PER_SHADER];  // CTAs status
  cta_lifecycle_state_t m_cta_lifecycle[MAX_CTA_PER_SHADER];
  std::map<unsigned, kernel_info_t *> m_pending_tma_cta_releases;
  std::vector<flash_gpgpu_sim::clc_request> m_clc_requests;
  unsigned m_not_completed;  // number of threads to be completed (==0 when all
                             // thread on this core completed)
  std::bitset<MAX_THREAD_PER_SM> m_active_threads;

  // thread contexts
  thread_ctx_t *m_threadState;

  // interconnect interface
  mem_fetch_interface *m_icnt;
  shader_core_mem_fetch_allocator *m_mem_fetch_allocator;

  // fetch
  flash_gpgpu_sim::instruction_cache *m_L1I;
  flash_gpgpu_sim::instruction_prefetcher *m_instruction_prefetcher;
  int m_last_warp_fetched;

  // decode/dispatch
  std::vector<shd_warp_t *> m_warp;  // per warp information array
  barrier_set_t m_barriers;
  flash_gpgpu_sim::wgmma_unit_t m_wgmma;
  flash_gpgpu_sim::tcgen05_unit_t m_tcgen05;
  flash_gpgpu_sim::tcgen05_timing_stats_t m_tcgen05_last_stats;
  ifetch_buffer_t m_inst_fetch_buffer;
  std::vector<register_set> m_pipeline_reg;
  Scoreboard *m_scoreboard;
  opndcoll_rfu_t m_operand_collector;
  std::vector<flash_gpgpu_sim::native_register_file_timing>
      m_native_register_files;
  int m_active_warps;
  std::vector<register_set *> m_specilized_dispatch_reg;

  // schedule
  std::vector<scheduler_unit *> schedulers;

  // issue
  unsigned int Issue_Prio;
  struct alu_forward_event_t {
    unsigned warp_id;
    unsigned inst_uid;
    unsigned outputs[MAX_OUTPUT_VALUES];
  };
  std::multimap<unsigned long long, alu_forward_event_t> m_alu_forward_events;
  void process_alu_scoreboard_forwarding(unsigned long long cycle);
  // Aggregate per-SM service model for instruction classes assigned to the
  // simulator's MIO path. This is a calibration abstraction; it does not
  // claim a physical queue topology or measured queue depth.
  flash_gpgpu_sim::issue_service_queue_timing_t m_mio_issue_timing;
  struct shared_barrier_state {
    flash_gpgpu_sim::shared_fence_ordering fence_order;
    unsigned pending_stores = 0;
    unsigned pending_arrivals = 0;
    unsigned long long stores_visible = 0;
    unsigned long long arrive_ready = 0;
    bool stores_ready(unsigned long long cycle) const {
      return pending_stores == 0 && stores_visible <= cycle;
    }
  };
  std::vector<shared_barrier_state> m_shared_barrier_state;
  struct named_arrival_event {
    unsigned cta_id, warp_id, dynamic_warp_id, bar_id, bar_count;
    address_type pc;
  };
  std::multimap<unsigned long long, named_arrival_event> m_named_arrivals;
  void issue_named_arrival(unsigned warp_id, const warp_inst_t &inst);
  void process_named_arrivals(unsigned long long cycle);
  unsigned long long m_subpartition_issue_mask;
  bool m_wgmma_issued_this_cycle;
  struct wgmma_arrival_state_t {
    address_type pc = 0;
    unsigned warp_ids[WGMMA_WARPGROUP_SIZE] = {
        (unsigned)-1, (unsigned)-1, (unsigned)-1, (unsigned)-1};
    unsigned arrived_mask = 0;
    unsigned waiting_mask = 0;
  };
  typedef std::pair<unsigned, unsigned> wgmma_arrival_key_t;
  std::map<wgmma_arrival_key_t, wgmma_arrival_state_t>
      m_wgmma_warp_arrivals;
  std::vector<unsigned> m_mio_queue_occupancy;
  std::vector<std::deque<unsigned long long>> m_mio_queue_release_cycles;
  flash_gpgpu_sim::mio_ldsm_timing m_mio_ldsm_timing;
  flash_gpgpu_sim::cta_barrier_timing m_cta_barrier_timing;
  flash_gpgpu_sim::cta_barrier_timing m_mbarrier_timing;
  flash_gpgpu_sim::shared_proxy_timing m_shared_proxy_timing;
  flash_gpgpu_sim::tensor_core_admission_timing
      m_tensor_core_admission_timing;

  // execute
  unsigned m_num_function_units;
  std::vector<unsigned> m_dispatch_port;
  std::vector<unsigned> m_issue_port;
  std::vector<simd_function_unit *>
      m_fu;  // stallable pipelines should be last in this array
  ldst_unit *m_ldst_unit;
  static const unsigned MAX_ALU_LATENCY = 512;
  unsigned num_result_bus;
  std::vector<std::bitset<MAX_ALU_LATENCY> *> m_result_bus;

  // TMA support.
  flash_gpgpu_sim::tma_unit_t *m_tma = nullptr;
  flash_gpgpu_sim::shared_bandwidth_t m_tc_shared_ports;
  flash_gpgpu_sim::tc_shared_calendar_t m_tc_shared_calendar;
  flash_gpgpu_sim::tc_shared_calendar_t m_tma_shared_write_calendar;
  shared_memory_service_t m_smem;

  // used for local address mapping with single kernel launch
  unsigned kernel_max_cta_per_shader;
  unsigned kernel_padded_threads_per_cta;
  // Used for handing out dynamic warp_ids to new warps.
  // the differnece between a warp_id and a dynamic_warp_id
  // is that the dynamic_warp_id is a running number unique to every warp
  // run on this shader, where the warp_id is the static warp slot.
  unsigned m_dynamic_warp_id;

  // Jin: concurrent kernels on a sm
 public:
  bool can_issue_1block(kernel_info_t &kernel);
  bool occupy_shader_resource_1block(kernel_info_t &kernel, bool occupy);
  void release_shader_resource_1block(unsigned hw_ctaid, kernel_info_t &kernel);
  int find_available_hwtid(unsigned int cta_size, bool occupy);

 private:
  bool cta_context_ready(unsigned hw_cta_id) const;
  unsigned int m_occupied_n_threads;
  unsigned int m_occupied_shmem;
  unsigned int m_occupied_regs;
  unsigned int m_occupied_ctas;
  std::bitset<MAX_THREAD_PER_SM> m_occupied_hwtid;
  std::map<unsigned int, unsigned int> m_occupied_cta_to_hwtid;

  // Per-CTA shared memory pointer, indexed by hardware CTA slot.
  // Used by TMA cluster multicast to write data to other SMs' CTAs.
  class memory_space *m_cta_smem[MAX_CTA_PER_SHADER];

  // Per-CTA TB-cluster group id assigned at issue time for multicast peer match.
  // UINT_MAX means the slot is empty / unassigned.
  unsigned m_cta_tb_cluster_group[MAX_CTA_PER_SHADER];
  // Per-CTA TB-cluster relative rank (for .multicast::cluster ctaMask bits).
  unsigned m_cta_tb_cluster_rank[MAX_CTA_PER_SHADER];

  std::vector<flash_gpgpu_sim::dsm_lane_op_t> m_dsm_lane_ops;
};

class exec_shader_core_ctx : public shader_core_ctx {
 public:
  exec_shader_core_ctx(class gpgpu_sim *gpu, class simt_core_cluster *cluster,
                       unsigned shader_id, unsigned tpc_id,
                       const shader_core_config *config,
                       const memory_config *mem_config,
                       shader_core_stats *stats);
  ~exec_shader_core_ctx() override;

  virtual void checkExecutionStatusAndUpdate(warp_inst_t &inst, unsigned t,
                                             unsigned tid);
  virtual void func_exec_inst(warp_inst_t &inst);
  virtual void execute_collective_participant(warp_inst_t &inst);
  unsigned initialize_frontend_thread(kernel_info_t &kernel, unsigned tid,
                                      unsigned threads_left,
                                      unsigned hardware_cta) override;
  virtual void create_shd_warp();
  virtual void init_warps(unsigned cta_id, unsigned start_thread,
                          unsigned end_thread, unsigned ctaid, int cta_size,
                          kernel_info_t &kernel);
  virtual void release_frontend_cta(unsigned cta_id);
  virtual void reset_frontend();
  virtual void updateSIMTStack(unsigned warp_id, warp_inst_t *inst);
  virtual const warp_inst_t *get_next_inst(unsigned warp_id, address_type pc);
  virtual void get_pdom_stack_top_info(unsigned warp_id, const warp_inst_t *pI,
                                       unsigned *pc, unsigned *rpc);
  virtual const active_mask_t &get_active_mask(unsigned warp_id,
                                               const warp_inst_t *pI);
  bool frontend_instruction_can_issue(unsigned warp_id) override;
  bool get_frontend_instruction_text(unsigned warp_id, address_type pc,
                                 std::string &text) const;
  int get_logical_cta_id(unsigned warp_id) const override;
  int get_cta_warp_id(unsigned warp_id) const override;
  void complete_mbarrier_try_wait(unsigned warp_id, uint32_t queried_mask = 0,
                                  uint32_t completed_mask = 0) override;
  void complete_clc_architectural(unsigned cta, uint32_t barrier) override;

 private:
  // The adapters alone bridge legacy architectural state to this SIMT core.
  friend class flash_gpgpu_sim::ptx_shader_frontend;
  friend class flash_gpgpu_sim::sass::shader_frontend;
  void select_frontend(const kernel_info_t &kernel);
  std::unique_ptr<flash_gpgpu_sim::execution_frontend> m_frontend;
};

class simt_core_cluster {
  flash_gpgpu_sim::functional_effect_queue m_functional_effects;
 public:
  simt_core_cluster(class gpgpu_sim *gpu, unsigned cluster_id,
                    const shader_core_config *config,
                    const memory_config *mem_config, shader_core_stats *stats,
                    memory_stats_manager_t *mstats);

  void core_cycle();
  void commit_functional_effects() { m_functional_effects.commit(); }
  void icnt_cycle();
  // Advance intra-GPC DSM fabric. Call after core_cycle.
  void dsm_cycle();

  void reinit();
  unsigned issue_block2core(unsigned max_admissions = ~0u);
  void cache_flush();
  void cache_invalidate();
  bool icnt_injection_buffer_full(unsigned sm_id, unsigned size, bool write);
  void icnt_inject_request_packet(class mem_fetch *mf);
  void update_icnt_stats(class mem_fetch *mf);

  class dsm_fabric_t *get_dsm_fabric() const { return m_dsm_fabric.get(); }
  class dsm_endpoint_protocol_t *get_dsm_endpoint() const {
    return m_dsm_endpoint.get();
  }
  void dsm_note_warp_issue(unsigned sid, unsigned warp, unsigned n);
  void dsm_note_warp_complete(unsigned sid, unsigned warp);
  bool dsm_warp_busy(unsigned sid, unsigned warp) const;
  void dsm_register_load(unsigned txid, unsigned sid, unsigned warp,
                         ptx_thread_info *thread, const ptx_instruction *pI);
  bool dsm_try_issue(unsigned src, const flash_gpgpu_sim::dsm_lane_op_t &op,
                     unsigned sid, unsigned warp, unsigned cta);
  void dsm_queue_retry(unsigned src, flash_gpgpu_sim::dsm_lane_op_t op,
                       unsigned sid, unsigned warp, unsigned cta);
  void dsm_retry_issues();
  unsigned dsm_cta_gen(unsigned local_sm, unsigned cta) const;
  void dsm_on_tx_done(unsigned txid);
  void dsm_on_load_data(unsigned txid, const uint8_t *p, unsigned n);
  void dsm_commit_loads(unsigned sid, unsigned warp,
                        const warp_inst_t *inst = nullptr);
  bool dsm_cta_busy(unsigned sid, unsigned cta) const;
  void dsm_note_cta_issue(unsigned sid, unsigned cta, unsigned n);
  void dsm_note_cta_complete(unsigned sid, unsigned cta);
  bool dsm_endpoint_busy() const;
  unsigned dsm_max_tx_age(unsigned long long now) const;
  bool dsm_issue_tma(unsigned src, unsigned dst, unsigned bytes, uint64_t addr,
                     unsigned cta_slot, unsigned cta_gen, const void *data,
                     unsigned mbar_addr, unsigned mbar_bytes,
                     uint64_t multicast_group = 0);
  bool dsm_issue_mbar(unsigned src, unsigned dst, unsigned cta_slot,
                      unsigned cta_gen, unsigned mbar_addr, unsigned op,
                      unsigned count, unsigned req_cta, unsigned req_warp,
                      int parity);
  void dsm_queue_tma_retry(unsigned src, unsigned dst, unsigned bytes,
                           uint64_t addr, unsigned cta_slot, unsigned cta_gen,
                           const void *data, unsigned n, unsigned mbar_addr,
                           unsigned mbar_bytes, uint64_t multicast_group = 0);
  void dsm_queue_mbar_retry(unsigned src, unsigned dst, unsigned cta_slot,
                            unsigned cta_gen, unsigned mbar_addr, unsigned op,
                            unsigned count, unsigned req_cta, unsigned req_warp,
                            int parity);
  void dsm_retry_tma_mbar();
  void release_ready_cluster_barriers();
  void dsm_on_tma_mbar(unsigned local_sm, unsigned cta, unsigned mbar_addr,
                       unsigned mbar_bytes);
  bool dsm_on_mbar_req(unsigned local_sm, unsigned cta, unsigned src,
                       unsigned mbar_addr, unsigned op, unsigned count,
                       unsigned req_cta, unsigned req_warp, int parity);
  void dsm_on_mbar_done(unsigned local_sm, unsigned req_warp);
  void cluster_barrier_arrive(unsigned local_sm, unsigned cta, unsigned warp);
  void cluster_barrier_wait(unsigned local_sm, unsigned cta, unsigned warp);
  void cluster_barrier_warp_exit(unsigned local_sm, unsigned warp);

  // for perfect memory interface (per-SM ejection buffer)
  bool response_queue_full(unsigned sid) const {
    return m_response_fifo.full(m_config->sid_to_cid(sid));
  }
  void push_response_fifo(class mem_fetch *mf) {
    m_response_fifo.push(m_config->sid_to_cid(mf->get_sid()), mf);
  }

  void get_pdom_stack_top_info(unsigned sid, unsigned tid, unsigned *pc,
                               unsigned *rpc) const;
  unsigned max_cta(const kernel_info_t &kernel);
  unsigned get_not_completed() const;
  void print_not_completed(FILE *fp) const;
  unsigned get_n_active_cta() const;
  unsigned get_n_active_sms() const;
  gpgpu_sim *get_gpu() { return m_gpu; }

  void display_pipeline(unsigned sid, FILE *fout, int print_mem, int mask);
  void print_cache_stats(FILE *fp, unsigned &dl1_accesses,
                         unsigned &dl1_misses) const;

  void get_cache_stats(cache_stats &cs) const;
  void get_L1I_sub_stats(struct cache_sub_stats &css) const;
  void get_instruction_prefetch_stats(
      flash_gpgpu_sim::instruction_stream_buffer_stats &stats) const;
  void get_L1D_sub_stats(struct cache_sub_stats &css) const;
  void get_L1C_sub_stats(struct cache_sub_stats &css) const;
  void get_L1T_sub_stats(struct cache_sub_stats &css) const;

  void get_icnt_stats(long &n_simt_to_mem, long &n_mem_to_simt) const;
  float get_current_occupancy(unsigned long long &active,
                              unsigned long long &total) const;
  virtual void create_shader_core_ctx() = 0;

  void aggregate_stats();
  void accumulate_response_transport_stats(
      memory_transport_service_stats &response_ingress,
      memory_transport_service_stats &response_dispatch) const;
  void accumulate_ldst_transport_stats(
      memory_transport_service_stats &ldst_request,
      memory_transport_service_stats &ldst_response) const;

  // Cluster accessors for TMA multicast and distributed shared memory.
  // cid is the enabled local SM in this GPC (PG'd CPC slots have no core).
  shader_core_ctx *get_core(unsigned cid) const {
    assert(cid < num_cores());
    return m_core[cid];
  }
  unsigned num_cores() const {
    return m_config->topology().num_sms_in_gpc(m_cluster_id);
  }

  // Assign the next issue-order cluster group for a newly launched CTA on
  // this physical cluster. Groups have size num_cores() by default (legacy
  // proxy for non-cluster launches). When group_size > 0, use that size
  // (explicit TB cluster). When force_group != (unsigned)-1, return that
  // group id and count the CTA as issued (remaining CTAs of an open TB
  // cluster).
  unsigned allocate_cta_cluster_group(unsigned group_size = 0,
                                      unsigned force_group = (unsigned)-1);
  unsigned tb_cluster_group_size(unsigned group) const {
    auto it = m_tb_cluster_group_sizes.find(group);
    return it == m_tb_cluster_group_sizes.end() ? 1u : it->second;
  }

  // Count free CTA contexts across all SMs in this physical cluster that can
  // accept a block of the given kernel (for TB-cluster co-residency checks).
  // This is the number of additional CTAs that fit, not the number of SMs
  // that can take at least one CTA.
  unsigned count_free_cta_slots(kernel_info_t &kernel) const;
  void dump_live_cta_waits(FILE *fp);

  // Issue up to one CTA of kernel onto this physical cluster. When
  // force_group is set, assign that cluster_group to the issued CTA.
  // Returns number of CTAs issued (0 or 1).
  unsigned issue_block2core_for_kernel(kernel_info_t *kernel,
                                       unsigned force_group = (unsigned)-1);

 protected:
  struct response_transport_tick_state {
    response_transport_tick_state() { reset(); }

    void reset() {
      tma_dispatches = 0;
      cp_async_dispatches = 0;
      instruction_dispatches = 0;
      dispatch_service_slots = 0;
      ingress_service_slots = 0;
    }

    unsigned tma_dispatches;
    unsigned cp_async_dispatches;
    unsigned instruction_dispatches;
    unsigned dispatch_service_slots;
    unsigned ingress_service_slots;
  };

  unsigned m_cluster_id;
  gpgpu_sim *m_gpu;
  const shader_core_config *m_config;
  shader_core_stats *m_stats;
  shader_core_stats *m_aggregate_stats;
  memory_stats_manager_t *m_mem_stats;
  shader_core_ctx **m_core;
  const memory_config *m_mem_config;

  unsigned m_cta_issue_next_core;
  // Monotonic CTA issue counter for TB-cluster group assignment.
  unsigned m_next_tb_cluster_group_id;
  // Transient state while issuing a CTA: force group id / group size for
  // allocate_cta_cluster_group (consumed by shader_core_ctx::issue_block2core).
  unsigned m_pending_issue_cluster_group;
  unsigned m_pending_issue_group_size;
  std::list<unsigned> m_core_sim_order;
  gpc_sm_response_fifos_t m_response_fifo;
  std::vector<memory_transport_service_budget> m_response_ingress_budgets;
  std::vector<memory_transport_service_budget> m_response_dispatch_budgets;
  std::vector<memory_transport_service_stats> m_response_ingress_stats;
  std::vector<memory_transport_service_stats> m_response_dispatch_stats;
  std::vector<response_transport_tick_state> m_response_tick_state;
  std::unique_ptr<dsm_fabric_t> m_dsm_fabric;
  std::unique_ptr<dsm_endpoint_protocol_t> m_dsm_endpoint;
  struct dsm_retry_t {
    flash_gpgpu_sim::dsm_lane_op_t op;
    unsigned src = 0;
    unsigned sid = 0;
    unsigned warp = 0;
    unsigned cta = 0;
  };
  struct dsm_load_wait_t {
    unsigned sid = 0;
    unsigned warp = 0;
    ptx_thread_info *thread = nullptr;
    const ptx_instruction *pI = nullptr;
    std::vector<uint8_t> data;
    bool ready = false;
  };
  struct dsm_tx_src_t {
    unsigned sid = 0;
    unsigned warp = 0;
    unsigned cta = 0;
  };
  std::deque<dsm_retry_t> m_dsm_retry;
  struct dsm_tma_retry_t {
    unsigned src = 0, dst = 0, bytes = 0, cta_slot = 0, cta_gen = 0;
    uint64_t addr = 0;
    unsigned mbar_addr = 0, mbar_bytes = 0;
    uint64_t multicast_group = 0;
    std::vector<uint8_t> data;
  };
  struct dsm_mbar_retry_t {
    unsigned src = 0, dst = 0, cta_slot = 0, cta_gen = 0;
    unsigned mbar_addr = 0, op = 0, count = 0, req_cta = 0, req_warp = 0;
    int parity = 0;
  };
  std::deque<dsm_tma_retry_t> m_tma_retry;
  std::deque<dsm_mbar_retry_t> m_mbar_retry;
  struct cluster_barrier_waiter_t {
    unsigned local_sm = 0;
    unsigned cta = 0;
    unsigned warp = 0;
  };
  std::unordered_map<unsigned, std::vector<cluster_barrier_waiter_t>>
      m_cluster_barrier_waiters;
  // Per issued warp. arrived advances once per phase; completed advances
  // when that phase's wait releases. Key is (local_sm << 32) | warp.
  struct cluster_bar_phase_t {
    unsigned arrived = 0;
    unsigned completed = 0;
  };
  std::unordered_map<unsigned long long, cluster_bar_phase_t>
      m_cluster_bar_phase;
  std::unordered_map<unsigned, unsigned> m_tb_cluster_group_sizes;
  std::unordered_map<unsigned, unsigned> m_tb_cluster_group_issued;
  std::unordered_map<unsigned, unsigned> m_dsm_warp_pending;
  std::unordered_map<unsigned, dsm_tx_src_t> m_dsm_tx_warp;
  std::unordered_map<unsigned, dsm_load_wait_t> m_dsm_loads;
  std::unordered_map<unsigned, unsigned> m_dsm_cta_pending;

 public:
  unsigned pending_issue_cluster_group() const {
    return m_pending_issue_cluster_group;
  }
  unsigned pending_issue_group_size() const {
    return m_pending_issue_group_size;
  }
  bool tb_cluster_group_has_live_threads(unsigned local_sm,
                                         unsigned cta_slot) const;
};

typedef simt_core_cluster gpc_t;

class exec_simt_core_cluster : public simt_core_cluster {
 public:
  exec_simt_core_cluster(class gpgpu_sim *gpu, unsigned cluster_id,
                         const shader_core_config *config,
                         const memory_config *mem_config,
                         class shader_core_stats *stats,
                         memory_stats_manager_t *mstats)
      : simt_core_cluster(gpu, cluster_id, config, mem_config, stats, mstats) {
    create_shader_core_ctx();
  }

  virtual void create_shader_core_ctx();
};

/**
 * @brief SST cluster class
 *
 */
class sst_simt_core_cluster : public exec_simt_core_cluster {
 public:
  sst_simt_core_cluster(class gpgpu_sim *gpu, unsigned cluster_id,
                        const shader_core_config *config,
                        const memory_config *mem_config,
                        class shader_core_stats *stats,
                        memory_stats_manager_t *mstats)
      : exec_simt_core_cluster(gpu, cluster_id, config, mem_config, stats,
                               mstats) {}

  /**
   * @brief Check if SST memory request injection
   *        buffer is full by using extern
   *        function is_SST_buffer_full()
   *        defined in Balar
   *
   * @param size
   * @param write
   * @param type
   * @return true
   * @return false
   */
  bool SST_injection_buffer_full(unsigned sid, unsigned size, bool write,
                                 mem_access_type type);

  /**
   * @brief Send memory request packets to SST
   *        memory
   *
   * @param mf
   */
  void icnt_inject_request_packet_to_SST(class mem_fetch *mf);

  /**
   * @brief Advance ICNT between core and SST
   *
   */
  void icnt_cycle_SST();
};

class shader_memory_interface : public mem_fetch_interface {
 public:
  shader_memory_interface(shader_core_ctx *core, simt_core_cluster *cluster) {
    m_core = core;
    m_cluster = cluster;
  }
  virtual bool full(unsigned size, bool write) const {
    return m_cluster->icnt_injection_buffer_full(m_core->get_sid(), size,
                                                 write);
  }
  virtual void push(mem_fetch *mf) {
    m_core->inc_simt_to_mem(mf->get_num_flits(true));
    m_cluster->icnt_inject_request_packet(mf);
  }

 private:
  shader_core_ctx *m_core;
  simt_core_cluster *m_cluster;
};

class perfect_memory_interface : public mem_fetch_interface {
 public:
  perfect_memory_interface(shader_core_ctx *core, simt_core_cluster *cluster) {
    m_core = core;
    m_cluster = cluster;
  }
  virtual bool full(unsigned size, bool write) const {
    return m_cluster->response_queue_full(m_core->get_sid());
  }
  virtual void push(mem_fetch *mf) {
    if (mf && mf->isatomic())
      mf->do_atomic();  // execute atomic inside the "memory subsystem"
    m_core->inc_simt_to_mem(mf->get_num_flits(true));
    m_cluster->push_response_fifo(mf);
  }

 private:
  shader_core_ctx *m_core;
  simt_core_cluster *m_cluster;
};

/**
 * @brief SST memory interface
 *
 */
class sst_memory_interface : public mem_fetch_interface {
 public:
  sst_memory_interface(shader_core_ctx *core, sst_simt_core_cluster *cluster) {
    m_core = core;
    m_cluster = cluster;
  }
  /**
   * @brief For constant, inst, tex cache access
   *
   * @param size
   * @param write
   * @return true
   * @return false
   */
  virtual bool full(unsigned size, bool write) const {
    assert(false && "Use the full() method with access type instead!");
    return true;
  }

  /**
   * @brief With SST, the core will direct all mem access except for
   *        constant, tex, and inst reads to SST mem system
   *        (i.e. not modeling constant mem right now), thus
   *        requiring the mem_access_type information to be passed in
   *
   * @param size
   * @param write
   * @param type
   * @return true
   * @return false
   */
  bool full(unsigned size, bool write, mem_access_type type) const {
    return m_cluster->SST_injection_buffer_full(m_core->get_sid(), size, write,
                                                type);
  }

  /**
   * @brief Push memory request to SST memory system and
   *        update stats
   *
   * @param mf
   */
  virtual void push(mem_fetch *mf) {
    m_core->inc_simt_to_mem(mf->get_num_flits(true));
    m_cluster->icnt_inject_request_packet_to_SST(mf);
  }

 private:
  shader_core_ctx *m_core;
  sst_simt_core_cluster *m_cluster;
};

inline int scheduler_unit::get_sid() const { return m_shader->get_sid(); }

#endif /* SHADER_H */
