// Copyright (c) 2009-2021, Tor M. Aamodt, Wilson W.L. Fung, Ali Bakhoda,
// Jimmy Kwa, George L. Yuan, Vijay Kandiah, Nikos Hardavellas,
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

#include "tcgen05.h"
#include "panic.h"
#include "tcgen05/copy.h"
#include "tcgen05/ptx_internal.h"
#include "tcgen05/transfer_timing.h"

#include "../../cuda-sim/ptx_ir.h"
#include "../../cuda-sim/ptx_sim.h"
#include "../../trace.h"
#include "../gpu-sim.h"
#include "../shader.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <vector>

class ptx_recognizer;
typedef void *yyscan_t;
#include "ptx.tab.h"

namespace flash_gpgpu_sim {

unsigned tcgen05_cta_group(const ptx_instruction *pI) {
  std::list<int> options = pI->get_options();
  for (std::list<int>::const_iterator i = options.begin(); i != options.end();
       ++i) {
    if (*i == TCGEN05_CTA_GROUP_1_OPTION)
      return 1;
    if (*i == TCGEN05_CTA_GROUP_2_OPTION)
      return 2;
  }
  return 1;
}

void tcgen05_assert_cta_group1(const ptx_instruction *pI) {
  assert(tcgen05_cta_group(pI) == 1 &&
         "TCGen05 cta_group::2 is parsed but not implemented");
}

bool tcgen05_has_option(const ptx_instruction *pI, int option) {
  std::list<int> options = pI->get_options();
  for (std::list<int>::const_iterator i = options.begin(); i != options.end();
       ++i) {
    if (*i == option)
      return true;
  }
  return false;
}

bool tcgen05_is_warp_leader(const ptx_thread_info *thread) {
  return thread->get_laneid() == 0;
}

flash_gpgpu_sim::tcgen05_tmem_scope_t
tcgen05_tmem_scope(const ptx_instruction *pI, const ptx_thread_info *thread) {
  unsigned sm_id = thread->get_hw_sid();
  if (sm_id == (unsigned)-1)
    sm_id = 0;

  unsigned cta_id = thread->get_hw_ctaid();
  if (cta_id == (unsigned)-1)
    cta_id = thread->get_flat_ctaid();

  return flash_gpgpu_sim::tcgen05_tmem_scope_t{sm_id, cta_id,
                                               tcgen05_cta_group(pI)};
}

// Peer ownership comes from the common cluster scheduler, never an inferred
// SM number or an address alias. Both CTAs must already be co-resident.
std::vector<tb_cluster_target_t>
tcgen05_ptx_targets(const ptx_instruction *inst, ptx_thread_info *thread) {
  const unsigned group = tcgen05_cta_group(inst);
  if (group == 1) {
    tb_cluster_target_t local;
    local.sm_id = thread->get_hw_sid();
    local.cta_slot = thread->get_hw_ctaid();
    local.smem = thread->m_shared_mem;
    return {local};
  }
  auto *core = dynamic_cast<shader_core_ctx *>(thread->get_core());
  assert(core && "TCGen05 CTA pairs require the cluster timing runtime");
  const unsigned first =
      group == 2 ? core->get_cta_cluster_rank(thread->get_hw_ctaid()) & ~1u
                 : core->get_cta_cluster_rank(thread->get_hw_ctaid());
  std::vector<tb_cluster_target_t> targets(group);
  for (unsigned rank = 0; rank < group; ++rank)
    if (!resolve_tb_cluster_rank(core, thread->get_hw_ctaid(), first + rank,
                                 &targets[rank]))
      abort_tb_cluster_dead_rank(first + rank, core->get_sid(),
                                 thread->get_hw_ctaid());
  return targets;
}

static uint32_t tcgen05_register_address(const ptx_instruction *inst,
                                         uint32_t base, ptx_thread_info *thread,
                                         unsigned reg) {
  unsigned lane = thread->get_laneid();
  const auto tid = thread->get_tid(), ntid = thread->get_ntid();
  const unsigned warp = (tid.x + ntid.x * (tid.y + ntid.y * tid.z)) / 32;
  base = tcgen05_tmem_warp_base(base, warp);
  unsigned lanes = 32, bits = 32;
  if (tcgen05_has_option(inst, TCGEN05_16X256B_OPTION)) {
    lanes = 16;
    bits = 256;
  } else if (tcgen05_has_option(inst, TCGEN05_16X128B_OPTION)) {
    lanes = 16;
    bits = 128;
  } else if (tcgen05_has_option(inst, TCGEN05_16X64B_OPTION)) {
    lanes = 16;
    bits = 64;
  } else if (tcgen05_has_option(inst, TCGEN05_16X32BX2_OPTION)) {
    assert(inst->get_num_operands() == 3);
    const operand_info &offset =
        inst->operand_lookup(inst->get_opcode() == TCGEN05_ST_OP ? 1 : 2);
    assert(offset.is_literal());
    const unsigned split =
        thread->get_operand_value(offset, offset, B32_TYPE, thread, 1).u32;
    if (lane >= 16)
      base += split;
    lane %= 16;
    lanes = 16;
  } else {
    assert(tcgen05_has_option(inst, TCGEN05_32X32B_OPTION));
  }
  return tcgen05_tmem_register_address(
      base, lane, lanes, bits, reg,
      tcgen05_has_option(inst, TCGEN05_PACK_16B_OPTION) ||
          tcgen05_has_option(inst, TCGEN05_UNPACK_16B_OPTION));
}

ptx_reg_t tcgen05_read_operand(const ptx_instruction *pI,
                               ptx_thread_info *thread,
                               unsigned operand_index) {
  assert(operand_index < pI->get_num_operands());
  const operand_info &op = pI->operand_lookup(operand_index);
  return thread->get_operand_value(op, op, B32_TYPE, thread, 1);
}

ptx_reg_t tcgen05_read_u64_operand(const ptx_instruction *pI,
                                   ptx_thread_info *thread,
                                   unsigned operand_index) {
  assert(operand_index < pI->get_num_operands());
  const operand_info &op = pI->operand_lookup(operand_index);
  return thread->get_operand_value(op, op, B64_TYPE, thread, 1);
}

mem_addr_t tcgen05_eval_address(const operand_info &op,
                                ptx_thread_info *thread) {
  ptx_reg_t addr = thread->get_operand_value(op, op, B32_TYPE, thread, 0);
  return addr.u32;
}

static enum _memory_space_t tcgen05_effective_space(const operand_info &op) {
  if (op.get_addr_space() != undefined_space)
    return op.get_addr_space();
  if (op.is_shared())
    return shared_space;
  if (op.is_memory_operand() || op.get_type() == address_t ||
      op.get_type() == symbolic_t) {
    const symbol *sym = op.get_symbol();
    if (sym->is_global())
      return global_space;
    if (sym->is_local())
      return local_space;
  }
  return undefined_space;
}

static void tcgen05_write_u32_destination(
    const ptx_instruction *pI, ptx_thread_info *thread, const operand_info &dst,
    uint32_t value, enum _memory_space_t default_space = undefined_space) {
  ptx_reg_t data;
  data.u32 = value;

  if (dst.is_reg()) {
    thread->set_operand_value(dst, data, B32_TYPE, thread, pI);
    return;
  }

  enum _memory_space_t space = tcgen05_effective_space(dst);
  if (space == undefined_space && default_space != undefined_space) {
    space = default_space;
  }
  mem_addr_t addr = tcgen05_eval_address(dst, thread);
  switch (space) {
  case shared_space:
    addr = shared_cluster_offset(addr);
    assert(addr < SHARED_MEM_SIZE_MAX &&
           "TCGen05 allocation destination must be local shared memory");
    thread->m_shared_mem->write(addr, sizeof(uint32_t), &data.u128, thread, pI);
    thread->m_last_effective_address = addr;
    thread->m_last_memory_space = shared_space;
    return;
  case global_space:
    thread->get_global_memory()->write(addr, sizeof(uint32_t), &data.u128,
                                       thread, pI);
    thread->m_last_effective_address = addr;
    thread->m_last_memory_space = global_space;
    return;
  case local_space:
    thread->m_local_mem->write(addr, sizeof(uint32_t), &data.u128, thread, pI);
    thread->m_last_effective_address = addr;
    thread->m_last_memory_space = local_space;
    return;
  default:
    printf("GPGPU-Sim PTX: ERROR ** tcgen05.alloc destination is not a "
           "supported b32 register or memory operand: %s\n",
           dst.name().c_str());
    abort();
  }
}

std::vector<uint32_t> tcgen05_read_vector_words(const operand_info &src,
                                                ptx_thread_info *thread) {
  assert(src.is_vector());
  unsigned nelem = src.get_vect_nelem();
  std::vector<uint32_t> values(nelem, 0);
  for (unsigned i = 0; i < nelem; ++i) {
    const symbol *sym = src.vec_symbol(i);
    if (sym && strcmp(sym->name().c_str(), "_") != 0) {
      values[i] = thread->get_reg(sym).u32;
    }
  }
  return values;
}

static void tcgen05_write_vector_words(const operand_info &dst,
                                       ptx_thread_info *thread,
                                       const std::vector<uint32_t> &values) {
  assert(dst.is_vector());
  assert(dst.get_vect_nelem() == values.size());
  for (unsigned i = 0; i < values.size(); ++i) {
    const symbol *sym = dst.vec_symbol(i);
    if (sym && strcmp(sym->name().c_str(), "_") != 0) {
      ptx_reg_t value;
      value.u32 = values[i];
      thread->set_reg(sym, value);
      if (i == 0)
        thread->m_last_set_operand_value = value;
    }
  }
}

static tcgen05_tmem_scope_t allocation_peer(const ptx_instruction *inst,
                                            ptx_thread_info *thread) {
  const auto targets = tcgen05_ptx_targets(inst, thread);
  for (const auto &target : targets)
    if (target.sm_id != thread->get_hw_sid() ||
        target.cta_slot != thread->get_hw_ctaid())
      return {target.sm_id, target.cta_slot, 2};
  assert(false && "Paired allocation requires peer");
  return {};
}

bool tcgen05_allocation_ready(const ptx_instruction *inst,
                              ptx_thread_info *thread) {
  const auto opcode = inst->get_opcode();
  if ((opcode != TCGEN05_ALLOC_OP && opcode != TCGEN05_DEALLOC_OP) ||
      !thread->predicate_allows(*inst))
    return true;
  const auto scope = tcgen05_tmem_scope(inst, thread);
  const auto peer =
      scope.cta_group == 2 ? allocation_peer(inst, thread) : scope;
  auto &manager = thread->get_gpu()->get_tcgen05_tmem_manager();
  const auto ncols = tcgen05_read_operand(inst, thread, 1).u32;
  if (opcode == TCGEN05_DEALLOC_OP)
    return scope.cta_group == 1 ||
           manager.prepare_dealloc(
               scope, tcgen05_read_operand(inst, thread, 0).u32, ncols, peer);
  return manager.prepare_alloc(scope, ncols,
                               scope.cta_group == 2 ? &peer : nullptr);
}

void handle_tcgen05_alloc_inst(const ptx_instruction *pI,
                               ptx_thread_info *thread) {
  if (!tcgen05_is_warp_leader(thread))
    return;
  if (tcgen05_cta_group(pI) == 2)
    (void)tcgen05_ptx_targets(pI, thread);
  assert(pI->get_num_operands() >= 2);

  const operand_info &dst = pI->operand_lookup(0);
  uint32_t ncols = tcgen05_read_operand(pI, thread, 1).u32;
  flash_gpgpu_sim::tcgen05_tmem_manager_t &manager =
      thread->get_gpu()->get_tcgen05_tmem_manager();
  flash_gpgpu_sim::tcgen05_tmem_scope_t scope = tcgen05_tmem_scope(pI, thread);
  const auto peer = scope.cta_group == 2 ? allocation_peer(pI, thread) : scope;
  uint32_t base =
      manager.alloc(scope, ncols, scope.cta_group == 2 ? &peer : nullptr);
  if (GPTRACE_CORE(TCGEN05, thread->get_hw_sid())) {
    GPPRINTF_GPU_CORE(thread->get_gpu(), thread->get_hw_sid(), TCGEN05,
                      "alloc line=%u tid=%u lane=%u scope=(%u,%u,%u) "
                      "base=%u ncols=%u\n",
                      pI->source_line(), thread->get_tid().x,
                      thread->get_laneid(), scope.sm_id, scope.cta_id,
                      scope.cta_group, base, ncols);
  }
  tcgen05_write_u32_destination(pI, thread, dst, base, shared_space);
}

void handle_tcgen05_dealloc_inst(const ptx_instruction *pI,
                                 ptx_thread_info *thread) {
  if (!tcgen05_is_warp_leader(thread))
    return;
  if (tcgen05_cta_group(pI) == 2)
    (void)tcgen05_ptx_targets(pI, thread);
  assert(pI->get_num_operands() >= 2);

  uint32_t base = tcgen05_read_operand(pI, thread, 0).u32;
  uint32_t ncols = tcgen05_read_operand(pI, thread, 1).u32;
  flash_gpgpu_sim::tcgen05_tmem_manager_t &manager =
      thread->get_gpu()->get_tcgen05_tmem_manager();
  flash_gpgpu_sim::tcgen05_tmem_scope_t scope = tcgen05_tmem_scope(pI, thread);
  if (GPTRACE_CORE(TCGEN05, thread->get_hw_sid())) {
    GPPRINTF_GPU_CORE(thread->get_gpu(), thread->get_hw_sid(), TCGEN05,
                      "dealloc line=%u tid=%u lane=%u scope=(%u,%u,%u) "
                      "base=%u ncols=%u\n",
                      pI->source_line(), thread->get_tid().x,
                      thread->get_laneid(), scope.sm_id, scope.cta_id,
                      scope.cta_group, base, ncols);
  }
  manager.dealloc(scope, base, ncols);
}

void handle_tcgen05_relinq_inst(const ptx_instruction *pI,
                                ptx_thread_info *thread) {
  if (!tcgen05_is_warp_leader(thread))
    return;
  if (tcgen05_cta_group(pI) == 2)
    (void)tcgen05_ptx_targets(pI, thread);
  flash_gpgpu_sim::tcgen05_tmem_manager_t &manager =
      thread->get_gpu()->get_tcgen05_tmem_manager();
  manager.relinquish_alloc_permit(tcgen05_tmem_scope(pI, thread));
}

void handle_tcgen05_commit_inst(const ptx_instruction *pI,
                                ptx_thread_info *thread) {
  assert(tcgen05_has_option(pI, TCGEN05_MBARRIER_ARRIVE_ONE_OPTION));
  const bool multicast = tcgen05_has_option(pI, MULTICAST_CLUSTER_OPTION);
  assert(pI->get_num_operands() == (multicast ? 2 : 1));
  // Static PTX metadata is reused by multiple warps/CTAs. Reset this
  // issuing thread before publishing its own commit contribution.
  const_cast<ptx_instruction *>(pI)->set_mbarrier_info(
      thread->get_laneid(), inst_t::mbarrier_info_t{});
  if (tcgen05_cta_group(pI) == 2)
    (void)tcgen05_ptx_targets(pI, thread);
  inst_t::mbarrier_info_t info;
  const auto &operand = pI->operand_lookup(0);
  uint64_t address =
      thread->get_operand_value(operand, operand, B64_TYPE, thread, 0).u64;
  // Shared offsets are frequently held in .b32/.u32 registers. Their unused
  // union high bits must not be interpreted as a generic shared pointer.
  if (operand.get_symbol() && operand.get_symbol()->is_reg()) {
    const int type = operand.get_symbol()->type()->get_key().scalar_type();
    if (type == B32_TYPE || type == U32_TYPE || type == S32_TYPE)
      address = static_cast<uint32_t>(address);
  }
  auto *core = dynamic_cast<shader_core_ctx *>(thread->get_core());
  unsigned owner_sm = 0;
  addr_t offset = 0;
  unsigned destination_rank =
      core ? core->get_cta_cluster_rank(thread->get_hw_ctaid()) : 0;
  if (decode_shared_generic(address, &owner_sm, &offset)) {
    if (!multicast && owner_sm != thread->get_hw_sid()) {
      tb_cluster_target_t target;
      if (!resolve_tb_cluster_owner_sm(core, thread->get_hw_ctaid(), owner_sm,
                                       &target))
        panic("TCGen05 commit target is not resident in the cluster");
      destination_rank = target.core->get_cta_cluster_rank(target.cta_slot);
      info.tcgen_multicast_mask = 1u << destination_rank;
    }
  } else {
    if (address >> 32)
      panic("TCGen05 commit requires a shared-memory address");
    const unsigned rank = shared_cluster_rank(address);
    if (!multicast && rank != destination_rank) {
      tb_cluster_target_t target;
      if (!resolve_tb_cluster_rank(core, thread->get_hw_ctaid(), rank, &target))
        panic("TCGen05 commit target is not resident in the cluster");
      info.tcgen_multicast_mask = 1u << rank;
    }
    offset = shared_cluster_offset(address);
  }
  info.bar_id = offset;
  info.bar_count = 1;
  assert(info.bar_id < SHARED_MEM_SIZE_MAX && !(info.bar_id % 8) &&
         "TCGen05 commit currently requires a local shared offset");
  if (multicast) {
    const unsigned mask = tcgen05_read_operand(pI, thread, 1).u32;
    assert(mask && !(mask >> 16) &&
           "TCGen05 multicast requires a nonempty mask");
    auto *core = dynamic_cast<shader_core_ctx *>(thread->get_core());
    for (unsigned rank = 0; rank < 16; ++rank) {
      if (!(mask & (1u << rank)))
        continue;
      tb_cluster_target_t target;
      assert(
          resolve_tb_cluster_rank(core, thread->get_hw_ctaid(), rank, &target));
    }
    info.tcgen_multicast_mask = mask;
  }
  const_cast<ptx_instruction *>(pI)->set_mbarrier_info(thread->get_laneid(),
                                                       info);
}

void handle_tcgen05_ld_inst(const ptx_instruction *pI,
                            ptx_thread_info *thread) {
  tcgen05_assert_cta_group1(pI);
  assert(pI->get_num_operands() >= 2);

  assert(
      !tcgen05_has_option(pI, RED_OPTION) &&
      "TMEM packed/reduction loads are not qualified by this implementation");
  const operand_info &dst = pI->operand_lookup(0);
  const operand_info &addr = pI->operand_lookup(1);
  assert(dst.is_vector());

  flash_gpgpu_sim::tcgen05_tmem_manager_t &manager =
      thread->get_gpu()->get_tcgen05_tmem_manager();
  flash_gpgpu_sim::tcgen05_tmem_scope_t scope = tcgen05_tmem_scope(pI, thread);
  uint32_t raw_address = tcgen05_eval_address(addr, thread);
  uint32_t address = tcgen05_register_address(pI, raw_address, thread, 0);
  if (GPTRACE_CORE(TCGEN05, thread->get_hw_sid())) {
    GPPRINTF_GPU_CORE(thread->get_gpu(), thread->get_hw_sid(), TCGEN05,
                      "ld line=%u tid=%u lane=%u scope=(%u,%u,%u) "
                      "raw=%u addr=%u n=%u\n",
                      pI->source_line(), thread->get_tid().x,
                      thread->get_laneid(), scope.sm_id, scope.cta_id,
                      scope.cta_group, raw_address, address,
                      dst.get_vect_nelem());
  }
  std::vector<uint32_t> values(dst.get_vect_nelem());
  const bool packed = tcgen05_has_option(pI, TCGEN05_PACK_16B_OPTION);
  for (unsigned i = 0; i < values.size(); ++i) {
    const auto words = manager.read_words(
        scope, tcgen05_register_address(pI, raw_address, thread, i),
        packed ? 2 : 1);
    values[i] = packed ? (words[0] & 0xffffu) | (words[1] << 16) : words[0];
  }
  tcgen05_write_vector_words(dst, thread, values);
}

void handle_tcgen05_st_inst(const ptx_instruction *pI,
                            ptx_thread_info *thread) {
  tcgen05_assert_cta_group1(pI);
  assert(pI->get_num_operands() >= 2);

  const operand_info &addr = pI->operand_lookup(0);
  const operand_info &src = pI->operand_lookup(
      tcgen05_has_option(pI, TCGEN05_16X32BX2_OPTION) ? 2 : 1);
  assert(src.is_vector());

  flash_gpgpu_sim::tcgen05_tmem_manager_t &manager =
      thread->get_gpu()->get_tcgen05_tmem_manager();
  flash_gpgpu_sim::tcgen05_tmem_scope_t scope = tcgen05_tmem_scope(pI, thread);
  uint32_t raw_address = tcgen05_eval_address(addr, thread);
  uint32_t address = tcgen05_register_address(pI, raw_address, thread, 0);
  if (GPTRACE_CORE(TCGEN05, thread->get_hw_sid())) {
    GPPRINTF_GPU_CORE(thread->get_gpu(), thread->get_hw_sid(), TCGEN05,
                      "st line=%u tid=%u lane=%u scope=(%u,%u,%u) "
                      "raw=%u addr=%u n=%u\n",
                      pI->source_line(), thread->get_tid().x,
                      thread->get_laneid(), scope.sm_id, scope.cta_id,
                      scope.cta_group, raw_address, address,
                      src.get_vect_nelem());
  }
  const auto values = tcgen05_read_vector_words(src, thread);
  const bool unpacked = tcgen05_has_option(pI, TCGEN05_UNPACK_16B_OPTION);
  for (unsigned i = 0; i < values.size(); ++i)
    manager.write_words(
        scope, tcgen05_register_address(pI, raw_address, thread, i),
        unpacked ? std::vector<uint32_t>{values[i] & 0xffffu, values[i] >> 16}
                 : std::vector<uint32_t>{values[i]});
}

void handle_tcgen05_wait_inst(const ptx_instruction *pI,
                              ptx_thread_info *thread) {
  tcgen05_assert_cta_group1(pI);
  (void)pI;
  (void)thread;
}

void handle_tcgen05_cp_inst(const ptx_instruction *pI,
                            ptx_thread_info *thread) {
  assert(pI->get_num_operands() == 2);
  const bool fp4 = tcgen05_has_option(pI, TCGEN05_B4X16_P64_OPTION);
  const bool fp6 = tcgen05_has_option(pI, TCGEN05_B6X16_P32_OPTION);
  const bool expanded = tcgen05_has_option(pI, TCGEN05_B8X16_OPTION);
  if ((fp4 && fp6) || expanded != (fp4 || fp6))
    panic("TCGen05 CP requires one matched decompression format pair");
  const unsigned bits = fp4 ? 4 : fp6 ? 6 : 8;
  tcgen05_copy_shape shape;
  if (tcgen05_has_option(pI, TCGEN05_4X256B_OPTION))
    shape = tcgen05_copy_shape::rows4_bits256;
  else if (tcgen05_has_option(pI, TCGEN05_128X256B_OPTION))
    shape = tcgen05_copy_shape::rows128_bits256;
  else if (tcgen05_has_option(pI, TCGEN05_128X128B_OPTION))
    shape = tcgen05_copy_shape::rows128_bits128;
  else if (tcgen05_has_option(pI, TCGEN05_64X128B_OPTION) &&
           tcgen05_has_option(pI, TCGEN05_WARPX2_02_13_OPTION))
    shape = tcgen05_copy_shape::warpx2_02_13;
  else if (tcgen05_has_option(pI, TCGEN05_64X128B_OPTION) &&
           tcgen05_has_option(pI, TCGEN05_WARPX2_01_23_OPTION))
    shape = tcgen05_copy_shape::warpx2_01_23;
  else {
    assert(tcgen05_has_option(pI, TCGEN05_32X128B_OPTION) &&
           tcgen05_has_option(pI, TCGEN05_WARPX4_OPTION));
    shape = tcgen05_copy_shape::warpx4;
  }
  std::vector<uint32_t> addresses;
  const uint64_t descriptor = tcgen05_read_u64_operand(pI, thread, 1).u64;
  const bool valid = tcgen05_copy_addresses(descriptor, shape, addresses);
  if (!valid) {
    fprintf(stderr, "TCGen05 CP: invalid descriptor 0x%016llx at PTX line %u\n",
            static_cast<unsigned long long>(descriptor), pI->source_line());
    panic("unsupported TMEM copy descriptor");
  }
  const auto targets = tcgen05_ptx_targets(pI, thread);
  const unsigned base = tcgen05_eval_address(pI->operand_lookup(0), thread);
  if (!tcgen05_copy_destination_valid(base, shape))
    panic("TCGen05 CP invalid destination geometry");
  const unsigned rows = tcgen05_copy_rows(shape),
                 width = tcgen05_copy_words(shape);
  auto &manager = thread->get_gpu()->get_tcgen05_tmem_manager();
  for (const auto &target : targets)
    for (unsigned row = 0; row < rows; ++row)
      if (!manager.contains_range({target.sm_id, target.cta_slot},
                                  tcgen05_copy_row_address(base, shape, row),
                                  width))
        panic("TCGen05 CP exceeds a live allocation");
  std::vector<std::vector<uint32_t>> images(targets.size());
  for (unsigned rank = 0; rank < targets.size(); ++rank) {
    images[rank].resize(addresses.size());
    for (unsigned i = 0; i < addresses.size(); ++i)
      targets[rank].smem->read(addresses[i], 4, &images[rank][i]);
    if (!tcgen05_copy_decompress(images[rank], bits))
      panic("TCGen05 CP malformed decompression atom");
  }
  for (unsigned rank = 0; rank < targets.size(); ++rank)
    tcgen05_write_copy(manager, {targets[rank].sm_id, targets[rank].cta_slot},
                       base, shape, images[rank]);
}

void handle_tcgen05_shift_inst(const ptx_instruction *pI,
                               ptx_thread_info *thread) {
  assert(pI->get_num_operands() == 1);
  const uint32_t address = tcgen05_eval_address(pI->operand_lookup(0), thread);
  auto &manager = thread->get_gpu()->get_tcgen05_tmem_manager();
  const auto targets = tcgen05_ptx_targets(pI, thread);
  const auto decoded = tcgen05_decode_tmem_address(address);
  if (decoded.lane >= 128 || decoded.lane % 32)
    panic("TCGen05 SHIFT requires a 32-row aligned TMEM address");
  for (const auto &target : targets)
    if (!manager.contains_range({target.sm_id, target.cta_slot}, address, 8))
      panic("TCGen05 SHIFT exceeds TMEM allocation");
  for (const auto &target : targets)
    if (!manager.shift_down({target.sm_id, target.cta_slot}, address))
      panic("TCGen05 SHIFT invalid TMEM target");
}

void handle_tcgen05_fence_inst(const ptx_instruction *pI,
                               ptx_thread_info *thread) {
  (void)pI;
  (void)thread;
}

tcgen05_timing_config_t
tcgen05_timing_config(const shader_core_config *config) {
  tcgen05_timing_config_t result;
  result.mma_issue_interval = config->ptx_opcode_tcgen05_mma_issue_interval;
  result.mma_completion_tail_latency =
      config->ptx_opcode_tcgen05_mma_completion_tail_latency;
  result.mma_f16_flops_per_cycle =
      config->ptx_opcode_tcgen05_mma_f16_flops_per_cycle;
  result.async_queue_depth = config->gpgpu_tcgen05_async_queue_depth;
  result.mma_precision_timing = config->gpgpu_tcgen05_precision_timing;
  result.b200_recurrence = config->gpgpu_tcgen05_recurrence_b200;
  // Preserve the five-field configuration syntax. I8 has no measured rate
  // override yet and retains the zero-initialized legacy fallback.
  std::copy(config->tcgen05_mma_rates, config->tcgen05_mma_rates + 5,
            result.mma_rates);
  std::copy(config->tcgen05_owner_recurrence,
            config->tcgen05_owner_recurrence + 2, result.owner_recurrence);
  std::copy(config->tcgen05_owner_startup, config->tcgen05_owner_startup + 2,
            result.owner_startup);
  std::copy(config->tcgen05_owner_queue_depth,
            config->tcgen05_owner_queue_depth + 2, result.owner_queue_depth);
  result.owner_issue_interval = config->tcgen05_owner_issue_interval;
  return result;
}

int tcgen05_opcode(const warp_inst_t *inst) {
  const ptx_instruction *ptx_inst = dynamic_cast<const ptx_instruction *>(inst);
  if (ptx_inst)
    return ptx_inst->get_opcode();
  using info = inst_t::tcgen05_static_info_t;
  switch (inst->tcgen05_info.operation) {
  case info::MMA:
    return TCGEN05_MMA_OP;
  case info::COPY:
    return TCGEN05_CP_OP;
  case info::SHIFT:
    return TCGEN05_SHIFT_OP;
  case info::LOAD:
    return TCGEN05_LD_OP;
  case info::STORE:
    return TCGEN05_ST_OP;
  case info::COMMIT:
    return TCGEN05_COMMIT_OP;
  case info::WAIT_LD:
  case info::WAIT_ST:
    return TCGEN05_WAIT_OP;
  default:
    return -1;
  }
}

tcgen05_op_kind_t tcgen05_timing_kind(int opcode) {
  switch (opcode) {
  case TCGEN05_MMA_OP:
    return TCGEN05_TIMING_MMA;
  case TCGEN05_CP_OP:
    return TCGEN05_TIMING_CP;
  case TCGEN05_SHIFT_OP:
    return TCGEN05_TIMING_SHIFT;
  case TCGEN05_LD_OP:
    return TCGEN05_TIMING_LD;
  case TCGEN05_ST_OP:
    return TCGEN05_TIMING_ST;
  default:
    abort();
  }
}

bool is_tcgen05_timing_data_op(int opcode) {
  return opcode == TCGEN05_MMA_OP || opcode == TCGEN05_CP_OP ||
         opcode == TCGEN05_SHIFT_OP || opcode == TCGEN05_LD_OP ||
         opcode == TCGEN05_ST_OP;
}

static unsigned tcgen05_cp_shape_index(const ptx_instruction *inst) {
  if (tcgen05_has_option(inst, TCGEN05_128X256B_OPTION))
    return 0;
  if (tcgen05_has_option(inst, TCGEN05_128X128B_OPTION))
    return 1;
  if (tcgen05_has_option(inst, TCGEN05_64X128B_OPTION))
    return 2;
  if (tcgen05_has_option(inst, TCGEN05_32X128B_OPTION))
    return 3;
  if (tcgen05_has_option(inst, TCGEN05_4X256B_OPTION))
    return 4;
  fprintf(stderr, "GPGPU-Sim: unsupported TCGen05 CP timing shape: %s\n",
          inst->to_string().c_str());
  abort();
}

static unsigned tcgen05_vector_width_index(unsigned width) {
  unsigned index = 0;
  unsigned value = 1;
  while (value < width && index < 7) {
    value <<= 1;
    ++index;
  }
  if (value != width) {
    fprintf(stderr, "GPGPU-Sim: unsupported TCGen05 vector width x%u\n", width);
    abort();
  }
  return index;
}

tcgen05_op_t tcgen05_timing_op(const warp_inst_t *inst,
                               const warp_inst_t *dynamic_inst,
                               const shader_core_config *config,
                               unsigned lane) {
  tcgen05_op_t op;
  const auto *ptx = dynamic_cast<const ptx_instruction *>(inst);
  const int opcode = tcgen05_opcode(inst);
  op.kind = tcgen05_timing_kind(opcode);
  if (opcode == TCGEN05_MMA_OP) {
    assert(dynamic_inst != NULL);
    op.work = dynamic_inst->get_tcgen05_dyn_info(lane).mma_work;
    op.mma = dynamic_inst->get_tcgen05_dyn_info(lane).mma;
    assert(op.work != 0);
  } else if (opcode == TCGEN05_CP_OP) {
    const unsigned index =
        ptx ? tcgen05_cp_shape_index(ptx) : inst->tcgen05_info.timing_index;
    assert(index < 5);
    op.completion_latency = config->tcgen05_cp_completion_latency[index];
    op.initiation_interval = config->tcgen05_cp_initiation_interval[index];
  } else if (opcode == TCGEN05_LD_OP || opcode == TCGEN05_ST_OP) {
    unsigned index = inst->tcgen05_info.timing_index;
    if (ptx) {
      const unsigned operand_index =
          opcode == TCGEN05_LD_OP                            ? 0
          : tcgen05_has_option(ptx, TCGEN05_16X32BX2_OPTION) ? 2
                                                             : 1;
      const auto &vector_operand = ptx->operand_lookup(operand_index);
      assert(vector_operand.is_vector());
      index = tcgen05_vector_width_index(vector_operand.get_vect_nelem());
    }
    assert(index < 8);
    if (opcode == TCGEN05_LD_OP) {
      op.completion_latency = config->tcgen05_ld_completion_latency[index];
      op.initiation_interval = config->tcgen05_ld_initiation_interval[index];
      if (config->gpgpu_tmem_b200_load_timing) {
        const bool ordinary =
            ptx ? tcgen05_has_option(ptx, TCGEN05_32X32B_OPTION) &&
                      !tcgen05_has_option(ptx, TCGEN05_PACK_16B_OPTION)
                : inst->tcgen05_info.ordinary_tmem_load;
        op.partitioned_mem = ordinary;
        if (!ordinary)
          op.completion_latency = op.initiation_interval = 1;
      }
    } else {
      op.completion_latency = config->tcgen05_st_completion_latency[index];
      op.initiation_interval = config->tcgen05_st_initiation_interval[index];
    }
    using info = inst_t::tcgen05_static_info_t;
    auto shape = inst->tcgen05_info.transfer_shape;
    bool packed = inst->tcgen05_info.packed_transfer;
    if (ptx) {
      if (tcgen05_has_option(ptx, TCGEN05_32X32B_OPTION))
        shape = info::ROWS32;
      else if (tcgen05_has_option(ptx, TCGEN05_16X64B_OPTION))
        shape = info::ROWS16_64B;
      else if (tcgen05_has_option(ptx, TCGEN05_16X128B_OPTION))
        shape = info::ROWS16_128B;
      else if (tcgen05_has_option(ptx, TCGEN05_16X256B_OPTION))
        shape = info::ROWS16_256B;
      else if (tcgen05_has_option(ptx, TCGEN05_16X32BX2_OPTION))
        shape = info::ROWS16_32BX2;
      packed = tcgen05_has_option(ptx, TCGEN05_PACK_16B_OPTION) ||
               tcgen05_has_option(ptx, TCGEN05_UNPACK_16B_OPTION);
    }
    const unsigned words = 1u << index;
    if (config->gpgpu_tmem_b200_extended_timing && shape != info::UNQUALIFIED) {
      const unsigned bits = shape == info::ROWS16_256B   ? 256
                            : shape == info::ROWS16_128B ? 128
                            : shape == info::ROWS16_64B  ? 64
                                                         : 32;
      const auto service = tcgen05_b200_extended_transfer(
          words, shape == info::ROWS32 ? 32 : 16, bits, packed,
          shape == info::ROWS16_32BX2, opcode == TCGEN05_ST_OP);
      if (service.latency) {
        op.partitioned_mem = true;
        op.completion_latency = service.latency;
        op.initiation_interval = service.interval;
        return op;
      }
    }
    // Preserve the legacy path when the extension is disabled or unqualified.
    if (packed || shape == info::ROWS16_32B || shape == info::ROWS16_32BX2)
      shape = info::UNQUALIFIED;
    // Effective execution-stage timing after operand collection, not a raw
    // SRAM latency. Qualified on B200 using matched 1/4-warp, burst/drain and
    // dependent roundtrip probes (2026-11-26). Keep packed/half-split forms on
    // the legacy path: functional support does not imply timing qualification.
    if (config->gpgpu_tmem_b200_transfer_timing) {
      if (shape == info::ROWS32 && opcode == TCGEN05_ST_OP) {
        op.partitioned_mem = true;
        op.initiation_interval =
            words >= 16 ? words / 2 - 4 : std::max(1u, words / 2);
        op.completion_latency = std::max(6u, op.initiation_interval);
        // The four operand-collection cycles above are not a discount on
        // sustained service. B200 native x8/x16/x32 bursts require 4/8/16
        // scheduler cycles per transfer (2026-12-28). Keep isolated completion
        // timing separate; wider forms retain their unqualified legacy path.
        if (words <= 32)
          op.frontend_initiation_interval = std::max(1u, words / 2);
      } else if (shape != info::UNQUALIFIED && shape != info::ROWS32) {
        op.partitioned_mem = true;
        op.initiation_interval = words * (shape == info::ROWS16_256B ? 2 : 1);
        op.completion_latency =
            (opcode == TCGEN05_ST_OP ? 10 : 6) + op.initiation_interval;
        if (opcode == TCGEN05_ST_OP)
          op.initiation_interval = op.completion_latency;
      }
    }
  } else {
    assert(opcode == TCGEN05_SHIFT_OP);
    op.completion_latency = config->ptx_opcode_tcgen05_shift_latency;
    op.initiation_interval = config->ptx_opcode_tcgen05_mma_issue_interval;
  }
  return op;
}

} // namespace flash_gpgpu_sim
