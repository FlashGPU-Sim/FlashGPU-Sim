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

#include "../../cuda-sim/ptx_ir.h"
#include "../../cuda-sim/ptx_sim.h"
#include "../../trace.h"
#include "../gpu-sim.h"
#include "../shader.h"
#include "tb_cluster.h"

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

static unsigned tcgen05_cta_group(const ptx_instruction *pI) {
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

[[noreturn]] static void tcgen05_fail(const char *message) {
  fprintf(stderr, "GPGPU-Sim ERROR: %s\n", message);
  abort();
}

// The peer CTA of a cta_group::2 operation: the cluster CTA whose
// %cluster_ctarank differs in the last bit only (PTX ISA "CTA Pair").
struct tcgen05_peer_t {
  unsigned rank = 0;
  tcgen05_tmem_scope_t scope{0, 0, 1};
  memory_space *smem = nullptr;
};

static tcgen05_peer_t tcgen05_resolve_peer(ptx_thread_info *thread,
                                           unsigned *issuer_rank) {
  auto *core = dynamic_cast<shader_core_ctx *>(thread->get_core());
  if (!core)
    tcgen05_fail("tcgen05 cta_group::2 requires a cluster CTA pair, but "
                 "the issuing thread has no shader core");
  unsigned rank = core->get_cta_cluster_rank(thread->get_hw_ctaid());
  if (issuer_rank)
    *issuer_rank = rank;
  tb_cluster_target_t target;
  if (!resolve_tb_cluster_rank(core, thread->get_hw_ctaid(), rank ^ 1u,
                               &target)) {
    fprintf(stderr,
            "GPGPU-Sim ERROR: tcgen05 cta_group::2 peer CTA (cluster "
            "rank %u) is not an active CTA in the cluster\n",
            rank ^ 1u);
    abort();
  }
  tcgen05_peer_t peer;
  peer.rank = rank ^ 1u;
  peer.scope = tcgen05_tmem_scope_t{target.sm_id, target.cta_slot, 1};
  peer.smem = target.smem;
  return peer;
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

static bool tcgen05_is_warp_leader(const ptx_thread_info *thread) {
  return thread->get_laneid() == 0;
}

static flash_gpgpu_sim::tcgen05_tmem_scope_t
tcgen05_tmem_scope(const ptx_instruction *pI, const ptx_thread_info *thread) {
  unsigned sm_id = thread->get_hw_sid();
  if (sm_id == (unsigned)-1)
    sm_id = 0;

  unsigned cta_id = thread->get_hw_ctaid();
  if (cta_id == (unsigned)-1)
    cta_id = thread->get_flat_ctaid();

  (void)pI;
  return flash_gpgpu_sim::tcgen05_tmem_scope_t{sm_id, cta_id, 1};
}

static uint32_t tcgen05_apply_thread_lane(uint32_t address,
                                          const ptx_thread_info *thread) {
  flash_gpgpu_sim::tcgen05_tmem_address_t decoded =
      flash_gpgpu_sim::tcgen05_decode_tmem_address(address);
  return flash_gpgpu_sim::tcgen05_encode_tmem_address(
      decoded.lane + thread->get_laneid(), decoded.column);
}

static ptx_reg_t tcgen05_read_operand(const ptx_instruction *pI,
                                      ptx_thread_info *thread,
                                      unsigned operand_index) {
  assert(operand_index < pI->get_num_operands());
  const operand_info &op = pI->operand_lookup(operand_index);
  return thread->get_operand_value(op, op, B32_TYPE, thread, 1);
}

static ptx_reg_t tcgen05_read_u64_operand(const ptx_instruction *pI,
                                          ptx_thread_info *thread,
                                          unsigned operand_index) {
  assert(operand_index < pI->get_num_operands());
  const operand_info &op = pI->operand_lookup(operand_index);
  return thread->get_operand_value(op, op, B64_TYPE, thread, 1);
}

static mem_addr_t tcgen05_eval_address(const operand_info &op,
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

static std::vector<uint32_t>
tcgen05_read_vector_words(const operand_info &src, ptx_thread_info *thread) {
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

static void tcgen05_set_commit_mbarrier_info(const ptx_instruction *pI,
                                             ptx_thread_info *thread,
                                             uint32_t addr) {
  inst_t::mbarrier_info_t info;
  if (tcgen05_is_warp_leader(thread)) {
    info.bar_id = addr;
    info.bar_count = 1;
  }
  const_cast<ptx_instruction *>(pI)->set_mbarrier_info(thread->get_laneid(),
                                                       info);
}

static bool tcgen05_read_enable_input_d(const operand_info &op,
                                        ptx_thread_info *thread) {
  if (op.is_reg() && op.get_symbol() &&
      op.get_symbol()->type()->get_key().scalar_type() == PRED_TYPE) {
    ptx_reg_t predicate =
        thread->get_operand_value(op, op, PRED_TYPE, thread, 1);
    // PTX: D = A*B + D when enable-input-d is true, D = A*B when false.
    return (predicate.pred & 0x1) != 0;
  }

  ptx_reg_t value = thread->get_operand_value(op, op, B32_TYPE, thread, 1);
  return value.u32 != 0;
}

template <typename T>
static std::vector<T> tcgen05_read_shared_linearized(
    const flash_gpgpu_sim::tcgen05_shared_descriptor_t &desc, uint32_t nelem,
    memory_space *smem, ptx_thread_info *thread) {
  if (desc.leading_dimension_absolute)
    tcgen05_fail("tcgen05 MMA absolute leading-dimension mode is not "
                 "implemented");
  if (GPTRACE_CORE(TCGEN05, thread->get_hw_sid()) && desc.swizzle_mode != 0) {
    GPPRINTF_GPU_CORE(thread->get_gpu(), thread->get_hw_sid(), TCGEN05,
                      "shared_desc swizzle=%u linearized start=%u "
                      "nelem=%u\n",
                      desc.swizzle_mode, desc.start_address, nelem);
  }
  std::vector<T> values(nelem, 0);
  for (uint32_t i = 0; i < nelem; ++i) {
    smem->read(desc.start_address + i * sizeof(T), sizeof(T), &values[i]);
  }
  return values;
}

static std::vector<uint32_t> tcgen05_read_shared_words_linearized(
    const flash_gpgpu_sim::tcgen05_shared_descriptor_t &desc, uint32_t rows,
    uint32_t words_per_row, ptx_thread_info *thread) {
  assert(!desc.leading_dimension_absolute &&
         "TCGen05 CP absolute leading-dimension mode is not implemented");

  if (GPTRACE_CORE(TCGEN05, thread->get_hw_sid()) && desc.swizzle_mode != 0) {
    GPPRINTF_GPU_CORE(thread->get_gpu(), thread->get_hw_sid(), TCGEN05,
                      "cp shared_desc swizzle=%u linearized start=%u "
                      "rows=%u row_words=%u\n",
                      desc.swizzle_mode, desc.start_address, rows,
                      words_per_row);
  }

  std::vector<uint32_t> values(rows * words_per_row, 0);
  for (uint32_t i = 0; i < values.size(); ++i) {
    thread->m_shared_mem->read(desc.start_address + i * sizeof(uint32_t),
                               sizeof(uint32_t), &values[i]);
  }
  return values;
}

static bool tcgen05_cp_shape_words(const ptx_instruction *pI, uint32_t *rows,
                                   uint32_t *words_per_row) {
  if (tcgen05_has_option(pI, TCGEN05_128X256B_OPTION)) {
    *rows = 128;
    *words_per_row = 8;
    return true;
  }
  if (tcgen05_has_option(pI, TCGEN05_128X128B_OPTION)) {
    *rows = 128;
    *words_per_row = 4;
    return true;
  }
  if (tcgen05_has_option(pI, TCGEN05_64X128B_OPTION)) {
    *rows = 64;
    *words_per_row = 4;
    return true;
  }
  if (tcgen05_has_option(pI, TCGEN05_32X128B_OPTION)) {
    *rows = 32;
    *words_per_row = 4;
    return true;
  }
  if (tcgen05_has_option(pI, TCGEN05_4X256B_OPTION)) {
    *rows = 4;
    *words_per_row = 8;
    return true;
  }
  return false;
}

static std::vector<uint32_t>
tcgen05_read_disable_output_lane(const operand_info &op,
                                 ptx_thread_info *thread, unsigned cta_group) {
  assert(op.is_vector());
  const unsigned expected = cta_group == 2 ? 8 : 4;
  if (op.get_vect_nelem() != expected)
    tcgen05_fail("tcgen05.mma disable-output-lane vector must have 4 "
                 "elements for cta_group::1 and 8 for cta_group::2");
  return tcgen05_read_vector_words(op, thread);
}

void handle_tcgen05_alloc_inst(const ptx_instruction *pI,
                               ptx_thread_info *thread) {
  if (!tcgen05_is_warp_leader(thread))
    return;
  if (tcgen05_cta_group(pI) == 2)
    tcgen05_resolve_peer(thread, nullptr);
  assert(pI->get_num_operands() >= 2);

  const operand_info &dst = pI->operand_lookup(0);
  uint32_t ncols = tcgen05_read_operand(pI, thread, 1).u32;
  flash_gpgpu_sim::tcgen05_tmem_manager_t &manager =
      thread->get_gpu()->get_tcgen05_tmem_manager();
  flash_gpgpu_sim::tcgen05_tmem_scope_t scope = tcgen05_tmem_scope(pI, thread);
  uint32_t base = manager.alloc(scope, ncols);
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
  flash_gpgpu_sim::tcgen05_tmem_manager_t &manager =
      thread->get_gpu()->get_tcgen05_tmem_manager();
  manager.relinquish_alloc_permit(tcgen05_tmem_scope(pI, thread));
}


static void tcgen05_assert_cta_group1(const ptx_instruction *pI) {
  assert(tcgen05_cta_group(pI) == 1 &&
         "TCGen05 narrow dense cta_group::2 is not implemented");
}

static void tcgen05_check_disable_output_lane_zero(const operand_info &op,
                                                   ptx_thread_info *thread) {
  assert(op.is_vector());
  assert(op.get_vect_nelem() == 4 &&
         "Only TCGen05 cta_group::1 disable-output-lane vectors are supported");
  std::vector<uint32_t> lanes = tcgen05_read_vector_words(op, thread);
  for (unsigned i = 0; i < lanes.size(); ++i) {
    assert(lanes[i] == 0 &&
           "TCGen05 narrow dense disable-output-lane masks are not "
           "implemented");
  }
}

static flash_gpgpu_sim::tcgen05_mma_kind_t
tcgen05_mma_kind(const ptx_instruction *pI) {
  if (tcgen05_has_option(pI, TCGEN05_KIND_F16_OPTION))
    return flash_gpgpu_sim::TCGEN05_MMA_KIND_F16;
  if (tcgen05_has_option(pI, TCGEN05_KIND_F8F6F4_OPTION))
    return flash_gpgpu_sim::TCGEN05_MMA_KIND_F8F6F4;
  if (tcgen05_has_option(pI, TCGEN05_KIND_I8_OPTION))
    return flash_gpgpu_sim::TCGEN05_MMA_KIND_I8;
  if (tcgen05_has_option(pI, TCGEN05_KIND_MXF8F6F4_OPTION))
    return flash_gpgpu_sim::TCGEN05_MMA_KIND_MXF8F6F4;
  if (tcgen05_has_option(pI, TCGEN05_KIND_MXF4NVF4_OPTION))
    return flash_gpgpu_sim::TCGEN05_MMA_KIND_MXF4NVF4;
  if (tcgen05_has_option(pI, TCGEN05_KIND_MXF4_OPTION))
    return flash_gpgpu_sim::TCGEN05_MMA_KIND_MXF4;
  assert(false &&
         "TCGen05 MMA kind is missing or unsupported (tf32/sparse/.ws)");
  return flash_gpgpu_sim::TCGEN05_MMA_KIND_F16;
}

static bool tcgen05_is_block_scaled(flash_gpgpu_sim::tcgen05_mma_kind_t kind) {
  return kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_MXF8F6F4 ||
         kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_MXF4 ||
         kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_MXF4NVF4;
}

// Number of scale factors per operand row from the qualifiers.
// .block16 is the .scale_vec::4X form at K=64 and .block32 is
// .scale_vec::1X at K=32 / .scale_vec::2X at K=64; the descriptor
// decode validates the combination against kind and scale type.
static uint32_t tcgen05_scale_vec(const ptx_instruction *pI,
                                  flash_gpgpu_sim::tcgen05_mma_kind_t kind) {
  if (tcgen05_has_option(pI, TCGEN05_SCALE_VEC_1X_OPTION))
    return 1;
  if (tcgen05_has_option(pI, TCGEN05_SCALE_VEC_2X_OPTION))
    return 2;
  if (tcgen05_has_option(pI, TCGEN05_SCALE_VEC_4X_OPTION))
    return 4;
  if (tcgen05_has_option(pI, TCGEN05_BLOCK16_OPTION))
    return 4;
  if (tcgen05_has_option(pI, TCGEN05_BLOCK32_OPTION))
    return kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_MXF8F6F4 ? 1 : 2;
  assert(false && "TCGen05 block-scaled MMA requires .scale_vec/.block16/"
                  ".block32 qualifier");
  return 0;
}

// Gather one K-major narrow operand from shared memory into logical
// row-major element order (rows x k).  Element packing follows PTX:
// 8-bit formats are one byte per element; 6/4-bit formats in
// f8f6f4/mxf8f6f4 occupy padded containers (16 elements per 16B for
// f4, 16 elements per 32B pair of chunks for f6), while mxf4 kinds
// pack two E2M1 elements per byte, low nibble first.
static std::vector<uint32_t> tcgen05_read_shared_narrow_k_major(
    const flash_gpgpu_sim::tcgen05_shared_descriptor_t &desc,
    flash_gpgpu_sim::tcgen05_mma_kind_t kind, uint8_t format, uint32_t rows,
    uint32_t k, ptx_thread_info *thread) {
  const bool mxf4 = kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_MXF4 ||
                    kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_MXF4NVF4;
  const uint32_t bits =
      mxf4 ? 4 : (kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_I8
                      ? 8
                      : flash_gpgpu_sim::tcgen05_narrow_format_bits(format));
  // Packed bytes per row in the descriptor's K extent.
  uint32_t row_bytes;
  if (mxf4)
    row_bytes = k / 2;
  else if (bits == 8)
    row_bytes = k;
  else if (bits == 4)
    row_bytes = k; // padded: one byte container per element group slot
  else
    row_bytes = k * 2; // f6 padded containers

  std::vector<uint32_t> values(rows * k, 0);
  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t kk = 0; kk < k; ++kk) {
      uint32_t byte_offset;
      uint32_t bit_offset;
      if (mxf4) {
        byte_offset = kk / 2;
        bit_offset = (kk % 2) * 4;
      } else if (bits == 8) {
        byte_offset = kk;
        bit_offset = 0;
      } else if (bits == 4) {
        // 16 elements padded to 16 bytes: element kk sits in byte
        // (kk/16)*16 + (kk%16)/2 with its nibble in the low half of
        // the container pair slot; containers are 1 byte per pair.
        byte_offset = (kk / 16) * 16 + (kk % 16) / 2;
        bit_offset = ((kk % 16) % 2) * 4;
      } else {
        byte_offset = (kk / 16) * 32 + ((kk % 16) * 6) / 8;
        bit_offset = ((kk % 16) * 6) % 8;
      }
      const uint32_t chunk_byte = (byte_offset / 16) * 16;
      const uint32_t chunk_addr =
          flash_gpgpu_sim::tcgen05_shared_k_major_chunk_address(
              desc, row, chunk_byte, row_bytes);
      uint8_t byte = 0;
      thread->m_shared_mem->read(chunk_addr + (byte_offset % 16), 1, &byte);
      uint32_t element = byte >> bit_offset;
      if (bits == 6 && bit_offset > 2) {
        uint8_t next = 0;
        const uint32_t next_offset = byte_offset + 1;
        const uint32_t next_chunk = (next_offset / 16) * 16;
        const uint32_t next_addr =
            flash_gpgpu_sim::tcgen05_shared_k_major_chunk_address(
                desc, row, next_chunk, row_bytes);
        thread->m_shared_mem->read(next_addr + (next_offset % 16), 1, &next);
        element |= static_cast<uint32_t>(next) << (8 - bit_offset);
      }
      values[row * k + kk] = element & ((1u << bits) - 1);
    }
  }
  return values;
}

static void tcgen05_mma_narrow_dense_inst(const ptx_instruction *pI,
                                          ptx_thread_info *thread) {
  if (!tcgen05_is_warp_leader(thread))
    return;
  tcgen05_assert_cta_group1(pI);
  assert(pI->get_num_operands() >= 5);
  const flash_gpgpu_sim::tcgen05_mma_kind_t kind = tcgen05_mma_kind(pI);
  const bool block_scaled = tcgen05_is_block_scaled(kind);
  if (block_scaled) {
    assert(tcgen05_has_option(pI, TCGEN05_BLOCK_SCALE_OPTION) &&
           "TCGen05 mx kinds require the .block_scale qualifier");
  } else {
    assert(!tcgen05_has_option(pI, TCGEN05_BLOCK_SCALE_OPTION) &&
           "TCGen05 .block_scale requires an mx kind");
  }

  const operand_info &d_tmem = pI->operand_lookup(0);
  const operand_info &a_desc_op = pI->operand_lookup(1);
  unsigned enable_input_d_operand = 4;
  if (block_scaled) {
    // [d], a, b, idesc, [scale-A], [scale-B], enable-input-d
    assert(pI->get_num_operands() >= 7);
    enable_input_d_operand = 6;
  } else if (pI->operand_lookup(4).is_vector()) {
    assert(pI->get_num_operands() >= 6);
    tcgen05_check_disable_output_lane_zero(pI->operand_lookup(4), thread);
    enable_input_d_operand = 5;
  }
  const operand_info &enable_input_d_op =
      pI->operand_lookup(enable_input_d_operand);

  uint32_t d_address = tcgen05_eval_address(d_tmem, thread);
  uint32_t a_tmem_address =
      a_desc_op.is_memory_operand()
          ? static_cast<uint32_t>(tcgen05_eval_address(a_desc_op, thread))
          : 0;
  flash_gpgpu_sim::tcgen05_tmem_scope_t scope = tcgen05_tmem_scope(pI, thread);
  flash_gpgpu_sim::tcgen05_tmem_manager_t &manager =
      thread->get_gpu()->get_tcgen05_tmem_manager();
  if (GPTRACE_CORE(TCGEN05, thread->get_hw_sid())) {
    GPPRINTF_GPU_CORE(thread->get_gpu(), thread->get_hw_sid(), TCGEN05,
                      "mma line=%u tid=%u lane=%u scope=(%u,%u,%u) "
                      "d=%u a_mem=%u kind=%u\n",
                      pI->source_line(), thread->get_tid().x,
                      thread->get_laneid(), scope.sm_id, scope.cta_id,
                      scope.cta_group, d_address,
                      a_desc_op.is_memory_operand() ? 1 : 0,
                      static_cast<unsigned>(kind));
  }
  const uint32_t idesc = tcgen05_read_operand(pI, thread, 3).u32;
  uint32_t scale_vec = 0;
  flash_gpgpu_sim::tcgen05_mma_descriptor_t mma_desc;
  if (kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_F16) {
    mma_desc = flash_gpgpu_sim::tcgen05_decode_f16_mma_descriptor(
        idesc, tcgen05_cta_group(pI));
  } else if (block_scaled) {
    scale_vec = tcgen05_scale_vec(pI, kind);
    mma_desc = flash_gpgpu_sim::tcgen05_decode_block_scaled_mma_descriptor(
        idesc, tcgen05_cta_group(pI), kind, scale_vec);
  } else {
    mma_desc = flash_gpgpu_sim::tcgen05_decode_narrow_mma_descriptor(
        idesc, tcgen05_cta_group(pI), kind);
  }
  assert((!mma_desc.transpose_a && !mma_desc.transpose_b) ||
         kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_F16);
  inst_t::tcgen05_dyn_info_t perf_info;
  perf_info.mma_work = 2ULL * mma_desc.m * mma_desc.n * mma_desc.k;
  const_cast<ptx_instruction *>(pI)->set_tcgen05_dyn_info(thread->get_laneid(),
                                                          perf_info);
  uint64_t a_desc_value = 0;
  if (!a_desc_op.is_memory_operand()) {
    a_desc_value = tcgen05_read_u64_operand(pI, thread, 1).u64;
  }
  uint64_t b_desc_value = tcgen05_read_u64_operand(pI, thread, 2).u64;
  if (GPTRACE_CORE(TCGEN05, thread->get_hw_sid())) {
    GPPRINTF_GPU_CORE(
        thread->get_gpu(), thread->get_hw_sid(), TCGEN05,
        "mma_desc line=%u a=0x%016llx a_tmem=%u "
        "b=0x%016llx idesc=0x%08x\n",
        pI->source_line(), static_cast<unsigned long long>(a_desc_value),
        a_tmem_address, static_cast<unsigned long long>(b_desc_value), idesc);
  }
  flash_gpgpu_sim::tcgen05_shared_descriptor_t b_desc =
      flash_gpgpu_sim::tcgen05_decode_shared_descriptor(b_desc_value);
  bool enable_input_d = tcgen05_read_enable_input_d(enable_input_d_op, thread);

  std::vector<uint32_t> input_d;
  if (enable_input_d) {
    input_d =
        manager.read_matrix_words(scope, d_address, mma_desc.m, mma_desc.n);
  }

  std::vector<uint32_t> output;
  if (kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_F16) {
    std::vector<uint16_t> a_values;
    if (a_desc_op.is_memory_operand()) {
      a_values = manager.read_matrix_packed_u16(scope, a_tmem_address,
                                                mma_desc.m, mma_desc.k);
    } else {
      flash_gpgpu_sim::tcgen05_shared_descriptor_t a_desc =
          flash_gpgpu_sim::tcgen05_decode_shared_descriptor(a_desc_value);
      a_values = tcgen05_read_shared_linearized<uint16_t>(
          a_desc, mma_desc.m * mma_desc.k, thread->m_shared_mem, thread);
    }
    std::vector<uint16_t> b_values = tcgen05_read_shared_linearized<uint16_t>(
        b_desc, mma_desc.k * mma_desc.n, thread->m_shared_mem, thread);
    output = flash_gpgpu_sim::tcgen05_mma_f16_compute_words(
        mma_desc, a_values, b_values, input_d, enable_input_d);
  } else {
    assert(!a_desc_op.is_memory_operand() &&
           "TCGen05 narrow MMA with A in TMEM is not implemented");
    assert(!mma_desc.transpose_a && !mma_desc.transpose_b &&
           "TCGen05 narrow MMA transpose (MN-major) is not implemented; "
           "operands must be K-major");
    flash_gpgpu_sim::tcgen05_shared_descriptor_t a_desc =
        flash_gpgpu_sim::tcgen05_decode_shared_descriptor(a_desc_value);
    std::vector<uint32_t> a_values = tcgen05_read_shared_narrow_k_major(
        a_desc, kind, mma_desc.a_type, mma_desc.m, mma_desc.k, thread);
    std::vector<uint32_t> b_values = tcgen05_read_shared_narrow_k_major(
        b_desc, kind, mma_desc.b_type, mma_desc.n, mma_desc.k, thread);
    // B was gathered as n rows of k; compute expects k x n logical.
    std::vector<uint32_t> b_logical(mma_desc.k * mma_desc.n, 0);
    for (uint32_t col = 0; col < mma_desc.n; ++col)
      for (uint32_t kk = 0; kk < mma_desc.k; ++kk)
        b_logical[kk * mma_desc.n + col] = b_values[col * mma_desc.k + kk];

    if (kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_F8F6F4) {
      output = flash_gpgpu_sim::tcgen05_mma_f8f6f4_compute_words(
          mma_desc, a_values, b_logical, input_d, enable_input_d);
    } else if (kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_I8) {
      output = flash_gpgpu_sim::tcgen05_mma_i8_compute_words(
          mma_desc, a_values, b_logical, input_d, enable_input_d);
    } else {
      const uint32_t scale_a_address =
          tcgen05_eval_address(pI->operand_lookup(4), thread);
      const uint32_t scale_b_address =
          tcgen05_eval_address(pI->operand_lookup(5), thread);
      std::vector<uint8_t> scale_a = manager.read_scale_matrix(
          scope, scale_a_address, mma_desc.m, scale_vec,
          mma_desc.a_scale_factor_id);
      std::vector<uint8_t> scale_b_rows = manager.read_scale_matrix(
          scope, scale_b_address, mma_desc.n, scale_vec,
          mma_desc.b_scale_factor_id);
      // Compute expects scale_b as scale_vec x n.
      std::vector<uint8_t> scale_b(scale_vec * mma_desc.n, 0);
      for (uint32_t col = 0; col < mma_desc.n; ++col)
        for (uint32_t chunk = 0; chunk < scale_vec; ++chunk)
          scale_b[chunk * mma_desc.n + col] =
              scale_b_rows[col * scale_vec + chunk];
      output = flash_gpgpu_sim::tcgen05_mma_block_scaled_compute_words(
          mma_desc, scale_vec, a_values, b_logical, scale_a, scale_b,
          input_d, enable_input_d);
    }
  }
  manager.write_matrix_words(scope, d_address, output, mma_desc.m, mma_desc.n);
}

void handle_tcgen05_mma_inst(const ptx_instruction *pI,
                             ptx_thread_info *thread) {
  if (!tcgen05_is_warp_leader(thread))
    return;

  // Narrow / block-scaled kinds (dense, cta_group::1) come from the
  // narrow-kinds change; f16/tf32 dense+sparse cta_group::1/::2 from
  // the sparse change.  Sparse narrow/block-scaled is not executed
  // by either dependency and fails closed here.
  if (tcgen05_has_option(pI, TCGEN05_KIND_F8F6F4_OPTION) ||
      tcgen05_has_option(pI, TCGEN05_KIND_I8_OPTION) ||
      tcgen05_has_option(pI, TCGEN05_KIND_MXF8F6F4_OPTION) ||
      tcgen05_has_option(pI, TCGEN05_KIND_MXF4_OPTION) ||
      tcgen05_has_option(pI, TCGEN05_KIND_MXF4NVF4_OPTION)) {
    if (tcgen05_has_option(pI, TCGEN05_SP_OPTION))
      tcgen05_fail("tcgen05.mma.sp narrow/block-scaled kinds are not "
                   "executed by the dependency changes");
    if (tcgen05_has_option(pI, TCGEN05_WS_OPTION) ||
        tcgen05_has_option(pI, TCGEN05_COLLECTOR_OPTION) ||
        tcgen05_has_option(pI, TCGEN05_ASHIFT_OPTION))
      tcgen05_fail("tcgen05.mma.ws/collector/.ashift is not executed");
    tcgen05_mma_narrow_dense_inst(pI, thread);
    return;
  }
  // Kinds executed here: f16 and tf32, dense and sparse, cta_group
  // ::1 and ::2. Everything else fails closed with a named message
  // instead of asserting (or, in release builds, silently executing
  // as dense f16).
  tcgen05_mma_kind_t kind;
  if (tcgen05_has_option(pI, TCGEN05_KIND_F16_OPTION)) {
    kind = TCGEN05_MMA_KIND_F16;
  } else if (tcgen05_has_option(pI, TCGEN05_KIND_TF32_OPTION)) {
    kind = TCGEN05_MMA_KIND_TF32;
  } else if (tcgen05_has_option(pI, TCGEN05_KIND_TI16_OPTION)) {
    tcgen05_fail("tcgen05.mma kind::ti16 is sm_107-family only and is "
                 "not supported on sm_100");
  } else {
    tcgen05_fail("tcgen05.mma kind is missing or unsupported");
  }
  if (tcgen05_has_option(pI, TCGEN05_WS_OPTION))
    tcgen05_fail("tcgen05.mma.ws is not executed by this change (see "
                 "the standalone .ws/collector tcgen05 change)");
  if (tcgen05_has_option(pI, TCGEN05_COLLECTOR_OPTION))
    tcgen05_fail("tcgen05.mma collector buffers are not executed by "
                 "this change (see the standalone .ws/collector "
                 "tcgen05 change)");
  if (tcgen05_has_option(pI, TCGEN05_ASHIFT_OPTION))
    tcgen05_fail("tcgen05.mma .ashift is not implemented");
  if (tcgen05_has_option(pI, TCGEN05_BLOCK_SCALE_OPTION) ||
      tcgen05_has_option(pI, TCGEN05_SCALE_VEC_1X_OPTION) ||
      tcgen05_has_option(pI, TCGEN05_SCALE_VEC_2X_OPTION) ||
      tcgen05_has_option(pI, TCGEN05_SCALE_VEC_4X_OPTION) ||
      tcgen05_has_option(pI, TCGEN05_BLOCK16_OPTION) ||
      tcgen05_has_option(pI, TCGEN05_BLOCK32_OPTION))
    tcgen05_fail("tcgen05.mma .block_scale requires an mx kind");

  const unsigned cta_group = tcgen05_cta_group(pI);
  const bool sparse = tcgen05_has_option(pI, TCGEN05_SP_OPTION);
  const unsigned idesc_operand = sparse ? 4 : 3;
  if (pI->get_num_operands() < idesc_operand + 2)
    tcgen05_fail("tcgen05.mma has too few operands");

  const operand_info &d_tmem = pI->operand_lookup(0);
  const operand_info &a_operand = pI->operand_lookup(1);
  const bool a_in_tmem = a_operand.is_memory_operand();
  uint32_t next_operand = idesc_operand + 1;
  std::vector<uint32_t> disable_lane_mask;
  if (next_operand < pI->get_num_operands() &&
      pI->operand_lookup(next_operand).is_vector()) {
    disable_lane_mask = tcgen05_read_disable_output_lane(
        pI->operand_lookup(next_operand), thread, cta_group);
    ++next_operand;
  }
  if (next_operand >= pI->get_num_operands())
    tcgen05_fail("tcgen05.mma is missing the enable-input-d operand");
  const operand_info &enable_input_d_op = pI->operand_lookup(next_operand++);
  uint32_t scale_input_d = 0;
  if (next_operand < pI->get_num_operands())
    scale_input_d = tcgen05_read_operand(pI, thread, next_operand++).u32;
  if (next_operand != pI->get_num_operands())
    tcgen05_fail("tcgen05.mma has unexpected extra operands");

  const uint32_t idesc = tcgen05_read_operand(pI, thread, idesc_operand).u32;
  tcgen05_mma_descriptor_t desc =
      tcgen05_decode_mma_descriptor(idesc, kind, cta_group, sparse);
  const tcgen05_layout_t layout = tcgen05_mma_layout(desc);
  const uint32_t rows_per_cta = tcgen05_rows_per_cta(desc);
  const uint32_t k_packed = sparse ? desc.k / 2 : desc.k;

  const uint32_t d_address = tcgen05_eval_address(d_tmem, thread);
  const tcgen05_tmem_address_t d_decoded =
      tcgen05_decode_tmem_address(d_address);
  const uint32_t lane_alignment = d_decoded.lane;
  if (tcgen05_layout_half_datapath(layout)) {
    if (lane_alignment != 0 && lane_alignment != 16)
      tcgen05_fail("tcgen05.mma half-datapath layout (M=64 cta_group::1 "
                   "or M=128 cta_group::2 sparse) requires a d-tmem "
                   "lane alignment of 0 or 16");
  } else if (lane_alignment != 0) {
    tcgen05_fail("tcgen05.mma d-tmem lane alignment must be 0 for this "
                 "datapath layout");
  }
  uint32_t a_tmem_address = 0;
  if (a_in_tmem) {
    a_tmem_address =
        static_cast<uint32_t>(tcgen05_eval_address(a_operand, thread));
    if (tcgen05_decode_tmem_address(a_tmem_address).lane != lane_alignment)
      tcgen05_fail("tcgen05.mma a-tmem lane alignment must match d-tmem");
    if (desc.transpose_a)
      tcgen05_fail("tcgen05.mma transpose-A with A in Tensor Memory is "
                   "not implemented");
  }
  uint32_t sp_meta_address = 0;
  if (sparse) {
    sp_meta_address = static_cast<uint32_t>(
        tcgen05_eval_address(pI->operand_lookup(3), thread));
    if (tcgen05_decode_tmem_address(sp_meta_address).lane != lane_alignment)
      tcgen05_fail("tcgen05.mma.sp sp-meta-tmem lane alignment must "
                   "match d-tmem");
  }

  inst_t::tcgen05_dyn_info_t perf_info;
  perf_info.mma_work = 2ULL * desc.m * desc.n * desc.k;
  const_cast<ptx_instruction *>(pI)->set_tcgen05_dyn_info(thread->get_laneid(),
                                                          perf_info);

  tcgen05_tmem_manager_t &manager =
      thread->get_gpu()->get_tcgen05_tmem_manager();
  const tcgen05_tmem_scope_t local_scope = tcgen05_tmem_scope(pI, thread);

  // CTA-pair halves, indexed by pair position (0 = even rank,
  // 1 = odd rank). For cta_group::2 each CTA holds half the A rows
  // (and sparsity metadata / D rows) in its own TMEM/SMEM and half
  // the B columns in its own SMEM, at the same descriptor offsets.
  struct cta_half_t {
    tcgen05_tmem_scope_t scope;
    memory_space *smem;
  };
  std::vector<cta_half_t> halves;
  if (cta_group == 1) {
    halves.push_back(cta_half_t{local_scope, thread->m_shared_mem});
  } else {
    unsigned issuer_rank = 0;
    tcgen05_peer_t peer = tcgen05_resolve_peer(thread, &issuer_rank);
    cta_half_t local{local_scope, thread->m_shared_mem};
    cta_half_t remote{peer.scope, peer.smem};
    if ((issuer_rank & 1u) == 0) {
      halves.push_back(local);
      halves.push_back(remote);
    } else {
      halves.push_back(remote);
      halves.push_back(local);
    }
  }

  const uint64_t a_desc_value =
      a_in_tmem ? 0 : tcgen05_read_u64_operand(pI, thread, 1).u64;
  const uint64_t b_desc_value = tcgen05_read_u64_operand(pI, thread, 2).u64;
  const tcgen05_shared_descriptor_t b_desc =
      tcgen05_decode_shared_descriptor(b_desc_value);
  const bool enable_input_d =
      tcgen05_read_enable_input_d(enable_input_d_op, thread);
  const uint32_t n_per_cta = desc.n / cta_group;

  // Gather the full logical A (m x k, sparse-expanded) and B (k x n).
  // Element type is uint16_t for kind::f16, uint32_t for kind::tf32;
  // the two instantiations share the gather logic.
  auto gather_and_compute = [&](auto element_tag) {
    using element_t = decltype(element_tag);
    std::vector<element_t> a_full(static_cast<size_t>(desc.m) * desc.k, 0);
    std::vector<element_t> b_full(static_cast<size_t>(desc.k) * desc.n, 0);
    std::vector<uint32_t> input_d;
    if (enable_input_d)
      input_d.assign(static_cast<size_t>(desc.m) * desc.n, 0);

    for (uint32_t cta = 0; cta < cta_group; ++cta) {
      const cta_half_t &half = halves[cta];
      // --- A half (rows_per_cta x k_packed, logical order) ---
      std::vector<element_t> a_packed(
          static_cast<size_t>(rows_per_cta) * k_packed, 0);
      if (a_in_tmem) {
        const tcgen05_tmem_address_t a_decoded =
            tcgen05_decode_tmem_address(a_tmem_address);
        const uint32_t words_per_row =
            kind == TCGEN05_MMA_KIND_F16 ? k_packed / 2 : k_packed;
        std::vector<uint32_t> addresses;
        for (uint32_t row = 0; row < rows_per_cta; ++row)
          for (uint32_t word = 0; word < words_per_row; ++word)
            addresses.push_back(tcgen05_encode_tmem_address(
                tcgen05_a_tmem_lane(layout, lane_alignment, row),
                a_decoded.column + word));
        std::vector<uint32_t> words = manager.read_cells(half.scope, addresses);
        for (uint32_t row = 0; row < rows_per_cta; ++row) {
          for (uint32_t j = 0; j < k_packed; ++j) {
            if (kind == TCGEN05_MMA_KIND_F16) {
              uint32_t word = words[row * words_per_row + j / 2];
              a_packed[row * k_packed + j] = static_cast<element_t>(
                  (j & 1) ? (word >> 16) : (word & 0xffff));
            } else {
              a_packed[row * k_packed + j] =
                  static_cast<element_t>(words[row * words_per_row + j]);
            }
          }
        }
      } else {
        tcgen05_shared_descriptor_t a_desc =
            tcgen05_decode_shared_descriptor(a_desc_value);
        std::vector<element_t> storage =
            tcgen05_read_shared_linearized<element_t>(
                a_desc, rows_per_cta * k_packed, half.smem, thread);
        for (uint32_t row = 0; row < rows_per_cta; ++row)
          for (uint32_t j = 0; j < k_packed; ++j)
            a_packed[row * k_packed + j] = desc.transpose_a
                                               ? storage[j * rows_per_cta + row]
                                               : storage[row * k_packed + j];
      }
      // --- sparsity metadata + expansion ---
      std::vector<element_t> a_dense;
      if (sparse) {
        const tcgen05_tmem_address_t meta_decoded =
            tcgen05_decode_tmem_address(sp_meta_address);
        std::vector<uint32_t> addresses;
        std::vector<tcgen05_sparse_meta_cell_t> cells;
        for (uint32_t row = 0; row < rows_per_cta; ++row)
          for (uint32_t chunk = 0; chunk < 8; ++chunk) {
            tcgen05_sparse_meta_cell_t cell = tcgen05_sparse_meta_cell(
                layout, lane_alignment, desc.sparsity_selector, row, chunk);
            cells.push_back(cell);
            addresses.push_back(tcgen05_encode_tmem_address(
                cell.lane, meta_decoded.column + cell.column));
          }
        std::vector<uint32_t> words = manager.read_cells(half.scope, addresses);
        std::vector<uint32_t> meta_indices(cells.size(), 0);
        for (size_t i = 0; i < cells.size(); ++i)
          meta_indices[i] = (words[i] >> cells[i].bit_offset) & 0xf;
        tcgen05_mma_descriptor_t half_desc = desc;
        half_desc.m = rows_per_cta;
        if (kind == TCGEN05_MMA_KIND_F16) {
          std::vector<uint16_t> packed(a_packed.begin(), a_packed.end());
          std::vector<uint16_t> expanded =
              tcgen05_expand_sparse_a_f16(half_desc, packed, meta_indices);
          a_dense.assign(expanded.begin(), expanded.end());
        } else {
          std::vector<uint32_t> packed(a_packed.begin(), a_packed.end());
          std::vector<uint32_t> expanded =
              tcgen05_expand_sparse_a_tf32(half_desc, packed, meta_indices);
          a_dense.assign(expanded.begin(), expanded.end());
        }
      } else {
        a_dense = a_packed;
      }
      for (uint32_t row = 0; row < rows_per_cta; ++row)
        for (uint32_t k = 0; k < desc.k; ++k)
          a_full[(cta * rows_per_cta + row) * desc.k + k] =
              a_dense[row * desc.k + k];

      // --- B half (k x n_per_cta in this CTA's shared memory) ---
      std::vector<element_t> b_storage =
          tcgen05_read_shared_linearized<element_t>(b_desc, desc.k * n_per_cta,
                                                    half.smem, thread);
      for (uint32_t k = 0; k < desc.k; ++k)
        for (uint32_t col = 0; col < n_per_cta; ++col)
          b_full[k * desc.n + cta * n_per_cta + col] =
              desc.transpose_b ? b_storage[col * desc.k + k]
                               : b_storage[k * n_per_cta + col];

      // --- D input half ---
      if (enable_input_d) {
        std::vector<uint32_t> addresses;
        for (uint32_t row = 0; row < rows_per_cta; ++row)
          for (uint32_t col = 0; col < desc.n; ++col) {
            tcgen05_tmem_cell_t cell =
                tcgen05_d_cell(layout, desc.n, lane_alignment, row, col);
            addresses.push_back(tcgen05_encode_tmem_address(
                cell.lane, d_decoded.column + cell.column));
          }
        std::vector<uint32_t> words = manager.read_cells(half.scope, addresses);
        for (uint32_t row = 0; row < rows_per_cta; ++row)
          for (uint32_t col = 0; col < desc.n; ++col)
            input_d[(cta * rows_per_cta + row) * desc.n + col] =
                words[row * desc.n + col];
      }
    }

    tcgen05_mma_descriptor_t compute_desc = desc;
    compute_desc.transpose_a = false;
    compute_desc.transpose_b = false;
    std::vector<uint32_t> output;
    if (kind == TCGEN05_MMA_KIND_F16) {
      std::vector<uint16_t> a(a_full.begin(), a_full.end());
      std::vector<uint16_t> b(b_full.begin(), b_full.end());
      output = tcgen05_mma_f16_compute_words(compute_desc, a, b, input_d,
                                             enable_input_d, scale_input_d);
    } else {
      std::vector<uint32_t> a(a_full.begin(), a_full.end());
      std::vector<uint32_t> b(b_full.begin(), b_full.end());
      output = tcgen05_mma_tf32_compute_words(compute_desc, a, b, input_d,
                                              enable_input_d, scale_input_d);
    }

    // --- D output halves, honoring disable-output-lane ---
    for (uint32_t cta = 0; cta < cta_group; ++cta) {
      std::vector<uint32_t> addresses;
      std::vector<uint32_t> values;
      for (uint32_t row = 0; row < rows_per_cta; ++row) {
        for (uint32_t col = 0; col < desc.n; ++col) {
          tcgen05_tmem_cell_t cell =
              tcgen05_d_cell(layout, desc.n, lane_alignment, row, col);
          const uint32_t global_lane = cta * 128 + cell.lane;
          if (!disable_lane_mask.empty() &&
              ((disable_lane_mask[global_lane / 32] >> (global_lane % 32)) &
               1u))
            continue;
          addresses.push_back(tcgen05_encode_tmem_address(
              cell.lane, d_decoded.column + cell.column));
          values.push_back(output[(cta * rows_per_cta + row) * desc.n + col]);
        }
      }
      if (!addresses.empty())
        manager.write_cells(halves[cta].scope, addresses, values);
    }
  };

  if (kind == TCGEN05_MMA_KIND_F16)
    gather_and_compute(uint16_t{});
  else
    gather_and_compute(uint32_t{});
}

void handle_tcgen05_commit_inst(const ptx_instruction *pI,
                                ptx_thread_info *thread) {
  assert(pI->get_num_operands() >= 1);
  assert(tcgen05_has_option(pI, TCGEN05_MBARRIER_ARRIVE_ONE_OPTION));

  const operand_info &bar = pI->operand_lookup(0);
  tcgen05_set_commit_mbarrier_info(pI, thread,
                                   tcgen05_eval_address(bar, thread));
}

void handle_tcgen05_ld_inst(const ptx_instruction *pI,
                            ptx_thread_info *thread) {
  if (tcgen05_has_option(pI, TCGEN05_LD_RED_OPTION))
    tcgen05_fail("tcgen05.ld.red is sm_101a/sm_103a only and is not "
                 "supported on sm_100");
  assert(pI->get_num_operands() >= 2);

  const operand_info &dst = pI->operand_lookup(0);
  const operand_info &addr = pI->operand_lookup(1);
  assert(dst.is_vector());

  flash_gpgpu_sim::tcgen05_tmem_manager_t &manager =
      thread->get_gpu()->get_tcgen05_tmem_manager();
  flash_gpgpu_sim::tcgen05_tmem_scope_t scope = tcgen05_tmem_scope(pI, thread);
  uint32_t raw_address = tcgen05_eval_address(addr, thread);
  uint32_t address = tcgen05_apply_thread_lane(raw_address, thread);
  if (GPTRACE_CORE(TCGEN05, thread->get_hw_sid())) {
    GPPRINTF_GPU_CORE(thread->get_gpu(), thread->get_hw_sid(), TCGEN05,
                      "ld line=%u tid=%u lane=%u scope=(%u,%u,%u) "
                      "raw=%u addr=%u n=%u\n",
                      pI->source_line(), thread->get_tid().x,
                      thread->get_laneid(), scope.sm_id, scope.cta_id,
                      scope.cta_group, raw_address, address,
                      dst.get_vect_nelem());
  }
  std::vector<uint32_t> values =
      manager.read_words(scope, address, dst.get_vect_nelem());
  tcgen05_write_vector_words(dst, thread, values);
}

void handle_tcgen05_st_inst(const ptx_instruction *pI,
                            ptx_thread_info *thread) {
  assert(pI->get_num_operands() >= 2);

  const operand_info &addr = pI->operand_lookup(0);
  const operand_info &src = pI->operand_lookup(1);
  assert(src.is_vector());

  flash_gpgpu_sim::tcgen05_tmem_manager_t &manager =
      thread->get_gpu()->get_tcgen05_tmem_manager();
  flash_gpgpu_sim::tcgen05_tmem_scope_t scope = tcgen05_tmem_scope(pI, thread);
  uint32_t raw_address = tcgen05_eval_address(addr, thread);
  uint32_t address = tcgen05_apply_thread_lane(raw_address, thread);
  if (GPTRACE_CORE(TCGEN05, thread->get_hw_sid())) {
    GPPRINTF_GPU_CORE(thread->get_gpu(), thread->get_hw_sid(), TCGEN05,
                      "st line=%u tid=%u lane=%u scope=(%u,%u,%u) "
                      "raw=%u addr=%u n=%u\n",
                      pI->source_line(), thread->get_tid().x,
                      thread->get_laneid(), scope.sm_id, scope.cta_id,
                      scope.cta_group, raw_address, address,
                      src.get_vect_nelem());
  }
  manager.write_words(scope, address, tcgen05_read_vector_words(src, thread));
}

void handle_tcgen05_wait_inst(const ptx_instruction *pI,
                              ptx_thread_info *thread) {
  (void)pI;
  (void)thread;
}

void handle_tcgen05_cp_inst(const ptx_instruction *pI,
                            ptx_thread_info *thread) {
  if (!tcgen05_is_warp_leader(thread))
    return;
  assert(pI->get_num_operands() >= 2);

  uint32_t rows = 0;
  uint32_t words_per_row = 0;
  assert(tcgen05_cp_shape_words(pI, &rows, &words_per_row) &&
         "Unsupported TCGen05 CP tile shape");

  const operand_info &dst_tmem = pI->operand_lookup(0);
  uint32_t dst_address =
      static_cast<uint32_t>(tcgen05_eval_address(dst_tmem, thread));
  uint64_t src_desc_value = tcgen05_read_u64_operand(pI, thread, 1).u64;
  flash_gpgpu_sim::tcgen05_shared_descriptor_t src_desc =
      flash_gpgpu_sim::tcgen05_decode_shared_descriptor(src_desc_value);
  std::vector<uint32_t> values = tcgen05_read_shared_words_linearized(
      src_desc, rows, words_per_row, thread);

  flash_gpgpu_sim::tcgen05_tmem_manager_t &manager =
      thread->get_gpu()->get_tcgen05_tmem_manager();
  flash_gpgpu_sim::tcgen05_tmem_scope_t scope = tcgen05_tmem_scope(pI, thread);
  if (GPTRACE_CORE(TCGEN05, thread->get_hw_sid())) {
    GPPRINTF_GPU_CORE(thread->get_gpu(), thread->get_hw_sid(), TCGEN05,
                      "cp line=%u tid=%u lane=%u scope=(%u,%u,%u) "
                      "dst=%u rows=%u row_words=%u\n",
                      pI->source_line(), thread->get_tid().x,
                      thread->get_laneid(), scope.sm_id, scope.cta_id,
                      scope.cta_group, dst_address, rows, words_per_row);
  }
  manager.write_matrix_words(scope, dst_address, values, rows, words_per_row);
  if (tcgen05_cta_group(pI) == 2) {
    tcgen05_peer_t peer = tcgen05_resolve_peer(thread, nullptr);
    manager.write_matrix_words(peer.scope, dst_address, values, rows,
                               words_per_row);
  }
}

void handle_tcgen05_shift_inst(const ptx_instruction *pI,
                               ptx_thread_info *thread) {
  if (!tcgen05_is_warp_leader(thread))
    return;
  assert(pI->get_num_operands() >= 1);
  // tcgen05.shift.down: 32-byte row elements shift down one lane in
  // the 32-lane block at taddr; cta_group::2 shifts both CTAs' TMEM.
  uint32_t address = static_cast<uint32_t>(
      tcgen05_eval_address(pI->operand_lookup(0), thread));
  tcgen05_tmem_manager_t &manager =
      thread->get_gpu()->get_tcgen05_tmem_manager();
  manager.shift_down(tcgen05_tmem_scope(pI, thread), address);
  if (tcgen05_cta_group(pI) == 2) {
    tcgen05_peer_t peer = tcgen05_resolve_peer(thread, nullptr);
    manager.shift_down(peer.scope, address);
  }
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
  return result;
}

int tcgen05_opcode(const warp_inst_t *inst) {
  const ptx_instruction *ptx_inst = dynamic_cast<const ptx_instruction *>(inst);
  return ptx_inst == NULL ? -1 : ptx_inst->get_opcode();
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

tcgen05_op_t tcgen05_timing_op(const ptx_instruction *inst,
                               const ptx_instruction *dynamic_inst,
                               const shader_core_config *config) {
  tcgen05_op_t op;
  const int opcode = inst->get_opcode();
  op.kind = tcgen05_timing_kind(opcode);
  if (opcode == TCGEN05_MMA_OP) {
    assert(dynamic_inst != NULL);
    op.work = dynamic_inst->get_tcgen05_dyn_info(0).mma_work;
    assert(op.work != 0);
  } else if (opcode == TCGEN05_CP_OP) {
    const unsigned index = tcgen05_cp_shape_index(inst);
    op.completion_latency = config->tcgen05_cp_completion_latency[index];
    op.initiation_interval = config->tcgen05_cp_initiation_interval[index];
  } else if (opcode == TCGEN05_LD_OP || opcode == TCGEN05_ST_OP) {
    const unsigned operand_index = opcode == TCGEN05_LD_OP ? 0 : 1;
    const operand_info &vector_operand = inst->operand_lookup(operand_index);
    assert(vector_operand.is_vector());
    const unsigned index =
        tcgen05_vector_width_index(vector_operand.get_vect_nelem());
    if (opcode == TCGEN05_LD_OP) {
      op.completion_latency = config->tcgen05_ld_completion_latency[index];
      op.initiation_interval = config->tcgen05_ld_initiation_interval[index];
    } else {
      op.completion_latency = config->tcgen05_st_completion_latency[index];
      op.initiation_interval = config->tcgen05_st_initiation_interval[index];
    }
  } else {
    assert(opcode == TCGEN05_SHIFT_OP);
    op.completion_latency = config->ptx_opcode_tcgen05_shift_latency;
    op.initiation_interval = config->ptx_opcode_tcgen05_mma_issue_interval;
  }
  return op;
}

} // namespace flash_gpgpu_sim
