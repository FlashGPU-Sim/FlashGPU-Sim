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
#include <map>
#include <mutex>
#include <tuple>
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

// Collector-buffer state for tcgen05.mma / tcgen05.mma.ws.  PTX
// syntax: non-.ws uses the unnumbered .collector::a::{fill,use,
// lastuse,discard} (the numbered .collector::b0..b3 forms are .ws
// only; unnumbered .collector::b:: is sm_107-family and fails
// closed here).  ::fill loads the buffer from memory, ::use /
// ::lastuse read the matrix from the buffer without dereferencing
// the descriptor operand, ::discard (also the default) invalidates
// it.  Entries carry kind/shape/type metadata and a fill whose
// metadata does not match the use fails closed instead of being
// reinterpreted.  Collector A entries are per-CTA-half packed A
// tiles; collector B (.ws) entries are the logical B after the
// fill's zero-column-mask shift/mask have been applied, and a use
// must present the same shift/mask.  Entries are keyed by TMEM
// scope and cleared on alloc/dealloc.
struct tcgen05_collector_entry_t {
  flash_gpgpu_sim::tcgen05_mma_kind_t kind;
  uint32_t rows;
  uint32_t cols;
  uint8_t a_type;
  uint8_t b_type;
  uint32_t column_shift;
  std::vector<uint8_t> mask;
  std::vector<uint32_t> elems;
};
struct tcgen05_collector_key_t {
  unsigned sm_id;
  unsigned cta_id;
  unsigned cta_group;
  bool is_b;
  unsigned buffer;
  bool operator<(const tcgen05_collector_key_t &o) const {
    return std::tie(sm_id, cta_id, cta_group, is_b, buffer) <
           std::tie(o.sm_id, o.cta_id, o.cta_group, o.is_b, o.buffer);
  }
};
static std::map<tcgen05_collector_key_t, tcgen05_collector_entry_t>
    g_tcgen05_collectors;
static std::mutex g_tcgen05_collector_mutex;

static void
tcgen05_clear_collectors(const flash_gpgpu_sim::tcgen05_tmem_scope_t &scope) {
  std::lock_guard<std::mutex> lock(g_tcgen05_collector_mutex);
  for (auto it = g_tcgen05_collectors.begin();
       it != g_tcgen05_collectors.end();) {
    if (it->first.sm_id == scope.sm_id && it->first.cta_id == scope.cta_id &&
        it->first.cta_group == scope.cta_group)
      it = g_tcgen05_collectors.erase(it);
    else
      ++it;
  }
}

enum tcgen05_collector_op_t {
  TCGEN05_COLLECTOR_FILL = 0,
  TCGEN05_COLLECTOR_USE = 1,
  TCGEN05_COLLECTOR_LASTUSE = 2,
  TCGEN05_COLLECTOR_DISCARD = 3,
};

struct tcgen05_collector_qual_t {
  bool present = false;
  bool is_b = false;
  bool numbered = false; // .collector::bN (only legal with .ws)
  unsigned buffer = 0;
  unsigned op = TCGEN05_COLLECTOR_DISCARD;
};

// Lexer encoding: 10000 + 16*is_b + 4*buffer + op for the numbered
// .ws B buffers and the unnumbered A form (buffer 0); 10032 + op for
// the unnumbered .collector::b:: form.
static tcgen05_collector_qual_t
tcgen05_collector_qualifier(const ptx_instruction *pI) {
  tcgen05_collector_qual_t result;
  for (int option : pI->get_options()) {
    if (option < 10000 || option >= 10036)
      continue;
    if (result.present)
      tcgen05_fail("tcgen05.mma has duplicate .collector qualifiers");
    result.present = true;
    if (option >= 10032) {
      result.is_b = true;
      result.numbered = false;
      result.buffer = 0;
      result.op = static_cast<unsigned>(option - 10032);
    } else {
      int code = option - 10000;
      result.is_b = code >= 16;
      result.numbered = result.is_b;
      result.buffer = (code % 16) / 4;
      result.op = code % 4;
    }
  }
  return result;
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


// Exactly one .kind qualifier; .kind::ti16 is sm_107-family only.
static flash_gpgpu_sim::tcgen05_mma_kind_t
tcgen05_mma_kind(const ptx_instruction *pI) {
  if (tcgen05_has_option(pI, TCGEN05_KIND_TI16_OPTION))
    tcgen05_fail("tcgen05.mma kind::ti16 is sm_107-family only and is "
                 "not supported on sm_100");
  struct kind_option_t {
    int option;
    flash_gpgpu_sim::tcgen05_mma_kind_t kind;
  };
  const kind_option_t kinds[] = {
      {TCGEN05_KIND_F16_OPTION, flash_gpgpu_sim::TCGEN05_MMA_KIND_F16},
      {TCGEN05_KIND_TF32_OPTION, flash_gpgpu_sim::TCGEN05_MMA_KIND_TF32},
      {TCGEN05_KIND_F8F6F4_OPTION, flash_gpgpu_sim::TCGEN05_MMA_KIND_F8F6F4},
      {TCGEN05_KIND_I8_OPTION, flash_gpgpu_sim::TCGEN05_MMA_KIND_I8},
      {TCGEN05_KIND_MXF8F6F4_OPTION,
       flash_gpgpu_sim::TCGEN05_MMA_KIND_MXF8F6F4},
      {TCGEN05_KIND_MXF4_OPTION, flash_gpgpu_sim::TCGEN05_MMA_KIND_MXF4},
      {TCGEN05_KIND_MXF4NVF4_OPTION,
       flash_gpgpu_sim::TCGEN05_MMA_KIND_MXF4NVF4},
  };
  unsigned found = 0;
  flash_gpgpu_sim::tcgen05_mma_kind_t result =
      flash_gpgpu_sim::TCGEN05_MMA_KIND_F16;
  for (const kind_option_t &entry : kinds) {
    if (tcgen05_has_option(pI, entry.option)) {
      ++found;
      result = entry.kind;
    }
  }
  if (found != 1)
    tcgen05_fail("tcgen05.mma requires exactly one .kind qualifier");
  return result;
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
  unsigned found = 0;
  uint32_t result = 0;
  if (tcgen05_has_option(pI, TCGEN05_SCALE_VEC_1X_OPTION)) {
    ++found;
    result = 1;
  }
  if (tcgen05_has_option(pI, TCGEN05_SCALE_VEC_2X_OPTION)) {
    ++found;
    result = 2;
  }
  if (tcgen05_has_option(pI, TCGEN05_SCALE_VEC_4X_OPTION)) {
    ++found;
    result = 4;
  }
  if (tcgen05_has_option(pI, TCGEN05_BLOCK16_OPTION)) {
    ++found;
    result = 4;
  }
  if (tcgen05_has_option(pI, TCGEN05_BLOCK32_OPTION)) {
    ++found;
    result = kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_MXF8F6F4 ? 1 : 2;
  }
  if (found != 1)
    tcgen05_fail("tcgen05 block-scaled MMA requires exactly one "
                 ".scale_vec/.block16/.block32 qualifier");
  return result;
}

static bool tcgen05_has_scale_qualifier(const ptx_instruction *pI) {
  return tcgen05_has_option(pI, TCGEN05_SCALE_VEC_1X_OPTION) ||
         tcgen05_has_option(pI, TCGEN05_SCALE_VEC_2X_OPTION) ||
         tcgen05_has_option(pI, TCGEN05_SCALE_VEC_4X_OPTION) ||
         tcgen05_has_option(pI, TCGEN05_BLOCK16_OPTION) ||
         tcgen05_has_option(pI, TCGEN05_BLOCK32_OPTION);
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
    uint32_t k, memory_space *smem) {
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
      smem->read(chunk_addr + (byte_offset % 16), 1, &byte);
      uint32_t element = byte >> bit_offset;
      if (bits == 6 && bit_offset > 2) {
        uint8_t next = 0;
        const uint32_t next_offset = byte_offset + 1;
        const uint32_t next_chunk = (next_offset / 16) * 16;
        const uint32_t next_addr =
            flash_gpgpu_sim::tcgen05_shared_k_major_chunk_address(
                desc, row, next_chunk, row_bytes);
        smem->read(next_addr + (next_offset % 16), 1, &next);
        element |= static_cast<uint32_t>(next) << (8 - bit_offset);
      }
      values[row * k + kk] = element & ((1u << bits) - 1);
    }
  }
  return values;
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
  tcgen05_clear_collectors(scope);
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
  tcgen05_clear_collectors(scope);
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

// Unified tcgen05.mma execution: dense/sparse, cta_group::1/::2,
// kinds f16/tf32/f8f6f4/i8 plus dense cta_group::1 block-scaled
// kinds, .ws/.ws.sp with collector B and zero-column-mask, and
// .ashift.  Illegal combinations fail closed with named messages.
// Sparse/cta_group::2 block-scaled forms and MN-major (transposed)
// narrow operands remain unimplemented and fail closed.
void handle_tcgen05_mma_inst(const ptx_instruction *pI,
                             ptx_thread_info *thread) {
  using namespace flash_gpgpu_sim;
  if (!tcgen05_is_warp_leader(thread))
    return;
  const tcgen05_mma_kind_t kind = tcgen05_mma_kind(pI);
  const bool block_scaled = tcgen05_is_block_scaled(kind);
  const bool is_ws = tcgen05_has_option(pI, TCGEN05_WS_OPTION);
  const bool sparse = tcgen05_has_option(pI, TCGEN05_SP_OPTION);
  const bool ashift = tcgen05_has_option(pI, TCGEN05_ASHIFT_OPTION);
  const unsigned cta_group = tcgen05_cta_group(pI);
  const tcgen05_collector_qual_t collector = tcgen05_collector_qualifier(pI);

  if (block_scaled != tcgen05_has_option(pI, TCGEN05_BLOCK_SCALE_OPTION))
    tcgen05_fail("tcgen05.mma .block_scale qualifier must match an mx kind");
  if (!block_scaled && tcgen05_has_scale_qualifier(pI))
    tcgen05_fail("tcgen05.mma .scale_vec/.block16/.block32 requires a "
                 "block-scaled kind");
  if (is_ws && block_scaled)
    tcgen05_fail("tcgen05.mma.ws has no block-scaled form");
  if (is_ws && cta_group != 1)
    tcgen05_fail("tcgen05.mma.ws requires cta_group::1");
  if (ashift && is_ws)
    tcgen05_fail("tcgen05.mma .ashift is only legal on the convolution "
                 "mma/mma.sp forms, not .ws");
  if (ashift && block_scaled)
    tcgen05_fail("tcgen05.mma .ashift has no block-scaled form");
  if (block_scaled && (sparse || cta_group != 1))
    tcgen05_fail("tcgen05.mma sparse/cta_group::2 block-scaled kinds are "
                 "not implemented");
  if (collector.present && block_scaled)
    tcgen05_fail("tcgen05.mma collector with block-scaled kinds is not "
                 "implemented");
  if (is_ws) {
    if (collector.present && !(collector.is_b && collector.numbered))
      tcgen05_fail("tcgen05.mma.ws collector must be "
                   ".collector::b0..b3::{fill,use,lastuse,discard}");
  } else if (collector.present && collector.is_b) {
    tcgen05_fail(collector.numbered
                     ? "tcgen05.mma numbered .collector::b0..b3 is only "
                       "legal with .ws"
                     : "tcgen05.mma .collector::b:: is sm_107-family only "
                       "and is not supported on sm_100");
  }
  const unsigned collector_op =
      collector.present ? collector.op : TCGEN05_COLLECTOR_DISCARD;
  const unsigned collector_buffer = collector.present ? collector.buffer : 0;
  if (ashift && (collector_op == TCGEN05_COLLECTOR_USE ||
                 collector_op == TCGEN05_COLLECTOR_FILL))
    tcgen05_fail("tcgen05.mma .ashift is illegal with "
                 ".collector::a::use/.collector::a::fill");
  const bool collector_use =
      collector_op == TCGEN05_COLLECTOR_USE ||
      collector_op == TCGEN05_COLLECTOR_LASTUSE;

  // Operand layout by form.  The operand after enable-input-d is the
  // zero-column-mask descriptor for .ws, and scale-input-d for
  // non-.ws f16/tf32; anything else there is illegal.
  const unsigned idesc_operand = sparse ? 4 : 3;
  if (pI->get_num_operands() < idesc_operand + 2)
    tcgen05_fail("tcgen05.mma has too few operands");
  const operand_info &a_operand = pI->operand_lookup(1);
  const bool a_in_tmem = a_operand.is_memory_operand();
  if (ashift && !a_in_tmem)
    tcgen05_fail("tcgen05.mma .ashift requires A in Tensor Memory");
  unsigned next_operand = idesc_operand + 1;
  std::vector<uint32_t> disable_lane_mask;
  unsigned scale_a_operand = 0, scale_b_operand = 0;
  if (block_scaled) {
    if (pI->get_num_operands() < next_operand + 3)
      tcgen05_fail("tcgen05.mma block-scaled form requires [scale-A], "
                   "[scale-B] and enable-input-d operands");
    scale_a_operand = next_operand++;
    scale_b_operand = next_operand++;
  } else if (!is_ws && next_operand < pI->get_num_operands() &&
             pI->operand_lookup(next_operand).is_vector()) {
    disable_lane_mask = tcgen05_read_disable_output_lane(
        pI->operand_lookup(next_operand), thread, cta_group);
    ++next_operand;
  }
  if (next_operand >= pI->get_num_operands() ||
      pI->operand_lookup(next_operand).is_vector())
    tcgen05_fail("tcgen05.mma is missing the enable-input-d operand");
  const operand_info &enable_input_d_op = pI->operand_lookup(next_operand++);
  uint32_t scale_input_d = 0;
  uint64_t zcm_desc = 0;
  bool has_zcm = false;
  if (next_operand < pI->get_num_operands()) {
    if (is_ws) {
      zcm_desc = tcgen05_read_u64_operand(pI, thread, next_operand++).u64;
      has_zcm = true;
    } else if (kind == TCGEN05_MMA_KIND_F16 ||
               kind == TCGEN05_MMA_KIND_TF32) {
      scale_input_d = tcgen05_read_operand(pI, thread, next_operand++).u32;
    } else {
      tcgen05_fail("tcgen05.mma has an unexpected operand after "
                   "enable-input-d (scale-input-d is f16/tf32 only, "
                   "zero-column-mask is .ws only)");
    }
  }
  if (next_operand != pI->get_num_operands())
    tcgen05_fail("tcgen05.mma has unexpected extra operands");

  const uint32_t idesc = tcgen05_read_operand(pI, thread, idesc_operand).u32;
  uint32_t scale_vec = 0;
  tcgen05_mma_descriptor_t desc;
  if (block_scaled) {
    scale_vec = tcgen05_scale_vec(pI, kind);
    desc = tcgen05_decode_block_scaled_mma_descriptor(idesc, cta_group, kind,
                                                      scale_vec);
  } else if (kind == TCGEN05_MMA_KIND_F16 || kind == TCGEN05_MMA_KIND_TF32) {
    desc = tcgen05_decode_mma_descriptor(idesc, kind, cta_group, sparse,
                                         is_ws);
  } else {
    desc = tcgen05_decode_narrow_mma_descriptor(idesc, cta_group, kind,
                                                sparse, is_ws);
  }
  if (ashift && desc.m != 128 && desc.m != 256)
    tcgen05_fail("tcgen05.mma .ashift requires M=128 or M=256");
  if ((desc.transpose_a || desc.transpose_b) &&
      kind != TCGEN05_MMA_KIND_F16 && kind != TCGEN05_MMA_KIND_TF32)
    tcgen05_fail("tcgen05.mma MN-major (transposed) narrow/block-scaled "
                 "operands are not implemented; operands must be K-major");
  if (a_in_tmem && desc.transpose_a)
    tcgen05_fail("tcgen05.mma transpose-A with A in Tensor Memory is "
                 "not implemented");

  const tcgen05_layout_t layout = tcgen05_mma_layout(desc);
  const uint32_t rows_per_cta = tcgen05_rows_per_cta(desc);
  const uint32_t k_packed = sparse ? desc.k / 2 : desc.k;
  const uint32_t d_address =
      static_cast<uint32_t>(tcgen05_eval_address(pI->operand_lookup(0), thread));
  const tcgen05_tmem_address_t d_decoded =
      tcgen05_decode_tmem_address(d_address);
  const uint32_t lane_alignment = d_decoded.lane;
  if (tcgen05_layout_half_datapath(layout)) {
    if (lane_alignment != 0 && lane_alignment != 16)
      tcgen05_fail("tcgen05.mma half-datapath layout requires a d-tmem "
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
  }
  uint32_t sp_meta_address = 0;
  if (sparse) {
    sp_meta_address = static_cast<uint32_t>(
        tcgen05_eval_address(pI->operand_lookup(3), thread));
    if (tcgen05_decode_tmem_address(sp_meta_address).lane != lane_alignment)
      tcgen05_fail("tcgen05.mma.sp sp-meta-tmem lane alignment must "
                   "match d-tmem");
  }

  tcgen05_zero_column_mask_t zcm;
  zcm.mask.assign(desc.n, 0);
  if (has_zcm)
    zcm = tcgen05_decode_zero_column_mask(zcm_desc, desc.m, desc.n);
  if (is_ws && collector_use && zcm.column_shift > desc.max_b_reuse_shift)
    tcgen05_fail("tcgen05.mma.ws collector B reuse column shift exceeds "
                 "the idesc maximum B-reuse shift");

  inst_t::tcgen05_dyn_info_t perf_info;
  perf_info.mma_work = 2ULL * desc.m * desc.n * desc.k;
  const_cast<ptx_instruction *>(pI)->set_tcgen05_dyn_info(thread->get_laneid(),
                                                          perf_info);

  tcgen05_tmem_manager_t &manager =
      thread->get_gpu()->get_tcgen05_tmem_manager();
  const tcgen05_tmem_scope_t local_scope = tcgen05_tmem_scope(pI, thread);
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
  const bool enable_input_d =
      tcgen05_read_enable_input_d(enable_input_d_op, thread);

  // .ws segments: layout E (M=64) stacks N halves, layout G (M=32)
  // stacks N quarters; each segment has its own A tile when A is in
  // TMEM and its own sparsity metadata, while A in shared memory is
  // shared by all segments.
  const uint32_t segments =
      is_ws ? (desc.m == 128 ? 1 : (desc.m == 64 ? 2 : 4)) : 1;
  const uint32_t seg_n = desc.n / segments;
  const uint32_t a_tiles = is_ws ? segments : cta_group;
  const uint32_t a_tile_rows = is_ws ? desc.m : rows_per_cta;

  auto collector_resolve = [&](const tcgen05_tmem_scope_t &scope, bool is_b,
                               uint32_t rows, uint32_t cols,
                               const std::vector<uint32_t> &from_memory,
                               bool have_from_memory) {
    tcgen05_collector_key_t key{scope.sm_id, scope.cta_id, scope.cta_group,
                                is_b, collector_buffer};
    std::lock_guard<std::mutex> lock(g_tcgen05_collector_mutex);
    if (collector_op == TCGEN05_COLLECTOR_FILL) {
      if (!have_from_memory)
        tcgen05_fail("tcgen05.mma collector::fill without a memory operand");
      tcgen05_collector_entry_t entry{kind, rows, cols, desc.a_type,
                                      desc.b_type, zcm.column_shift, zcm.mask,
                                      from_memory};
      g_tcgen05_collectors[key] = entry;
      return from_memory;
    }
    if (collector_use) {
      auto it = g_tcgen05_collectors.find(key);
      if (it == g_tcgen05_collectors.end() || it->second.kind != kind ||
          it->second.rows != rows || it->second.cols != cols ||
          it->second.a_type != desc.a_type ||
          it->second.b_type != desc.b_type ||
          it->second.elems.size() != static_cast<size_t>(rows) * cols)
        tcgen05_fail("tcgen05.mma collector use/lastuse without a valid "
                     "prior fill of matching kind/shape");
      if (is_b && (it->second.column_shift != zcm.column_shift ||
                   it->second.mask != zcm.mask))
        tcgen05_fail("tcgen05.mma.ws collector B use/lastuse "
                     "zero-column-mask does not match the fill");
      std::vector<uint32_t> values = it->second.elems;
      if (collector_op == TCGEN05_COLLECTOR_LASTUSE)
        g_tcgen05_collectors.erase(it);
      return values;
    }
    g_tcgen05_collectors.erase(key); // discard (also the default)
    if (!have_from_memory)
      tcgen05_fail("tcgen05.mma collector::discard without a memory operand");
    return from_memory;
  };

  // ---- Gather A tiles (packed, sparse-expanded below) ----
  std::vector<std::vector<uint32_t>> a_dense_tiles;
  for (uint32_t tile = 0; tile < a_tiles; ++tile) {
    const cta_half_t &half = halves[is_ws ? 0 : tile];
    std::vector<uint32_t> a_packed;
    const bool use_collector_a = !is_ws && !block_scaled && collector_use;
    if (use_collector_a) {
      a_packed = collector_resolve(half.scope, false, a_tile_rows, k_packed,
                                   a_packed, false);
    } else {
      if (a_in_tmem) {
        // TMEM packing: f16 two per word, tf32 one per word, narrow
        // byte containers four per word (f6/f4 included).
        const uint32_t elems_per_word =
            kind == TCGEN05_MMA_KIND_F16 ? 2
            : kind == TCGEN05_MMA_KIND_TF32 ? 1 : 4;
        const uint32_t words_per_row =
            (k_packed + elems_per_word - 1) / elems_per_word;
        const tcgen05_tmem_address_t a_decoded =
            tcgen05_decode_tmem_address(a_tmem_address);
        std::vector<uint32_t> addresses;
        for (uint32_t row = 0; row < a_tile_rows; ++row) {
          uint32_t lane;
          if (is_ws)
            lane = tile * (128 / segments) + row;
          else
            lane = tcgen05_a_tmem_lane(layout, lane_alignment, row);
          for (uint32_t word = 0; word < words_per_row; ++word)
            addresses.push_back(tcgen05_encode_tmem_address(
                lane, a_decoded.column + word));
        }
        std::vector<uint32_t> words = manager.read_cells(half.scope, addresses);
        a_packed.assign(static_cast<size_t>(a_tile_rows) * k_packed, 0);
        const uint32_t elem_bits = 32 / elems_per_word;
        const uint32_t elem_mask =
            elem_bits == 32 ? 0xffffffffu : ((1u << elem_bits) - 1);
        for (uint32_t row = 0; row < a_tile_rows; ++row)
          for (uint32_t j = 0; j < k_packed; ++j) {
            uint32_t word =
                words[row * words_per_row + j / elems_per_word];
            a_packed[row * k_packed + j] =
                (word >> ((j % elems_per_word) * elem_bits)) & elem_mask;
          }
      } else if (kind == TCGEN05_MMA_KIND_F16) {
        tcgen05_shared_descriptor_t a_desc =
            tcgen05_decode_shared_descriptor(a_desc_value);
        std::vector<uint16_t> storage = tcgen05_read_shared_linearized<uint16_t>(
            a_desc, a_tile_rows * k_packed, half.smem, thread);
        a_packed.assign(storage.begin(), storage.end());
        if (desc.transpose_a) {
          std::vector<uint32_t> logical(a_packed.size(), 0);
          for (uint32_t row = 0; row < a_tile_rows; ++row)
            for (uint32_t j = 0; j < k_packed; ++j)
              logical[row * k_packed + j] =
                  a_packed[j * a_tile_rows + row];
          a_packed = logical;
        }
      } else if (kind == TCGEN05_MMA_KIND_TF32) {
        tcgen05_shared_descriptor_t a_desc =
            tcgen05_decode_shared_descriptor(a_desc_value);
        a_packed = tcgen05_read_shared_linearized<uint32_t>(
            a_desc, a_tile_rows * k_packed, half.smem, thread);
        if (desc.transpose_a) {
          std::vector<uint32_t> logical(a_packed.size(), 0);
          for (uint32_t row = 0; row < a_tile_rows; ++row)
            for (uint32_t j = 0; j < k_packed; ++j)
              logical[row * k_packed + j] =
                  a_packed[j * a_tile_rows + row];
          a_packed = logical;
        }
      } else {
        tcgen05_shared_descriptor_t a_desc =
            tcgen05_decode_shared_descriptor(a_desc_value);
        a_packed = tcgen05_read_shared_narrow_k_major(
            a_desc, kind, desc.a_type, a_tile_rows, k_packed, half.smem);
      }
      if (!is_ws && !block_scaled)
        a_packed = collector_resolve(half.scope, false, a_tile_rows, k_packed,
                                     a_packed, true);
    }
    if (ashift)
      tcgen05_ashift_a_rows(&a_packed, a_tile_rows, k_packed);

    std::vector<uint32_t> a_dense;
    if (sparse) {
      const uint32_t chunks =
          kind == TCGEN05_MMA_KIND_TF32 ? 8 : desc.k / 4;
      const tcgen05_tmem_address_t meta_decoded =
          tcgen05_decode_tmem_address(sp_meta_address);
      // .ws metadata is modeled segment-locally: the segment's lane
      // block holds its rows' metadata with the M=128 (layout D) or
      // M=64/32 (layout F) cell pattern folded into the block.  This
      // mapping is a documented assumption, not PTX-verified.
      const tcgen05_layout_t meta_layout =
          is_ws ? (desc.m == 128 ? TCGEN05_LAYOUT_D : TCGEN05_LAYOUT_F)
                : layout;
      std::vector<uint32_t> addresses;
      std::vector<tcgen05_sparse_meta_cell_t> cells;
      for (uint32_t row = 0; row < a_tile_rows; ++row)
        for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
          tcgen05_sparse_meta_cell_t cell = tcgen05_sparse_meta_cell(
              meta_layout, lane_alignment, desc.sparsity_selector, row, chunk);
          if (is_ws && segments > 1) {
            const uint32_t seg_lanes = 128 / segments;
            cell.column += cell.lane / seg_lanes;
            cell.lane = tile * seg_lanes + (cell.lane % seg_lanes);
          }
          cells.push_back(cell);
          addresses.push_back(tcgen05_encode_tmem_address(
              cell.lane, meta_decoded.column + cell.column));
        }
      std::vector<uint32_t> words = manager.read_cells(half.scope, addresses);
      std::vector<uint32_t> meta_indices(cells.size(), 0);
      for (size_t i = 0; i < cells.size(); ++i)
        meta_indices[i] = (words[i] >> cells[i].bit_offset) & 0xf;
      tcgen05_mma_descriptor_t tile_desc = desc;
      tile_desc.m = a_tile_rows;
      if (kind == TCGEN05_MMA_KIND_F16) {
        std::vector<uint16_t> packed(a_packed.begin(), a_packed.end());
        std::vector<uint16_t> expanded =
            tcgen05_expand_sparse_a_f16(tile_desc, packed, meta_indices);
        a_dense.assign(expanded.begin(), expanded.end());
      } else if (kind == TCGEN05_MMA_KIND_TF32) {
        a_dense = tcgen05_expand_sparse_a_tf32(tile_desc, a_packed,
                                               meta_indices);
      } else {
        a_dense = tcgen05_expand_sparse_a_u32(tile_desc, a_packed,
                                              meta_indices);
      }
    } else {
      a_dense = a_packed;
    }
    a_dense_tiles.push_back(a_dense);
  }

  // ---- Gather logical B (k x n), applying column shift + mask ----
  std::vector<uint32_t> b_full;
  if (is_ws && collector_use) {
    b_full = collector_resolve(local_scope, true, desc.k, desc.n, b_full,
                               false);
  } else {
    const uint32_t n_phys = desc.n + zcm.column_shift;
    const uint32_t n_per_cta = n_phys / cta_group;
    std::vector<uint32_t> b_phys(static_cast<size_t>(desc.k) * n_phys, 0);
    tcgen05_shared_descriptor_t b_desc =
        tcgen05_decode_shared_descriptor(b_desc_value);
    for (uint32_t cta = 0; cta < cta_group; ++cta) {
      const cta_half_t &half = halves[cta];
      std::vector<uint32_t> b_half(static_cast<size_t>(desc.k) * n_per_cta, 0);
      if (kind == TCGEN05_MMA_KIND_F16) {
        std::vector<uint16_t> storage =
            tcgen05_read_shared_linearized<uint16_t>(
                b_desc, desc.k * n_per_cta, half.smem, thread);
        b_half.assign(storage.begin(), storage.end());
      } else if (kind == TCGEN05_MMA_KIND_TF32) {
        b_half = tcgen05_read_shared_linearized<uint32_t>(
            b_desc, desc.k * n_per_cta, half.smem, thread);
      } else {
        std::vector<uint32_t> rows = tcgen05_read_shared_narrow_k_major(
            b_desc, kind, desc.b_type, n_per_cta, desc.k, half.smem);
        for (uint32_t col = 0; col < n_per_cta; ++col)
          for (uint32_t kk = 0; kk < desc.k; ++kk)
            b_half[kk * n_per_cta + col] = rows[col * desc.k + kk];
      }
      if (desc.transpose_b &&
          (kind == TCGEN05_MMA_KIND_F16 || kind == TCGEN05_MMA_KIND_TF32)) {
        std::vector<uint32_t> logical(b_half.size(), 0);
        for (uint32_t kk = 0; kk < desc.k; ++kk)
          for (uint32_t col = 0; col < n_per_cta; ++col)
            logical[kk * n_per_cta + col] = b_half[col * desc.k + kk];
        b_half = logical;
      }
      for (uint32_t kk = 0; kk < desc.k; ++kk)
        for (uint32_t col = 0; col < n_per_cta; ++col)
          b_phys[kk * n_phys + cta * n_per_cta + col] =
              b_half[kk * n_per_cta + col];
    }
    b_full.assign(static_cast<size_t>(desc.k) * desc.n, 0);
    for (uint32_t kk = 0; kk < desc.k; ++kk)
      for (uint32_t col = 0; col < desc.n; ++col)
        b_full[kk * desc.n + col] =
            zcm.mask[col] ? 0 : b_phys[kk * n_phys + col + zcm.column_shift];
    if (is_ws)
      b_full = collector_resolve(local_scope, true, desc.k, desc.n, b_full,
                                 true);
  }

  // ---- D input ----
  std::vector<uint32_t> input_d;
  if (enable_input_d) {
    input_d.assign(static_cast<size_t>(desc.m) * desc.n, 0);
    for (uint32_t cta = 0; cta < cta_group; ++cta) {
      std::vector<uint32_t> addresses;
      for (uint32_t row = 0; row < rows_per_cta; ++row)
        for (uint32_t col = 0; col < desc.n; ++col) {
          tcgen05_tmem_cell_t cell =
              tcgen05_d_cell(layout, desc.n, lane_alignment, row, col);
          addresses.push_back(tcgen05_encode_tmem_address(
              cell.lane, d_decoded.column + cell.column));
        }
      std::vector<uint32_t> words =
          manager.read_cells(halves[cta].scope, addresses);
      for (uint32_t row = 0; row < rows_per_cta; ++row)
        for (uint32_t col = 0; col < desc.n; ++col)
          input_d[(cta * rows_per_cta + row) * desc.n + col] =
              words[row * desc.n + col];
    }
  }

  // ---- Compute ----
  std::vector<uint32_t> output(static_cast<size_t>(desc.m) * desc.n, 0);
  auto compute_tile = [&](const tcgen05_mma_descriptor_t &tile_desc,
                          const std::vector<uint32_t> &a,
                          const std::vector<uint32_t> &b,
                          const std::vector<uint32_t> &d_in) {
    tcgen05_mma_descriptor_t compute_desc = tile_desc;
    compute_desc.transpose_a = false;
    compute_desc.transpose_b = false;
    if (kind == TCGEN05_MMA_KIND_F16) {
      std::vector<uint16_t> a16(a.begin(), a.end());
      std::vector<uint16_t> b16(b.begin(), b.end());
      return tcgen05_mma_f16_compute_words(compute_desc, a16, b16, d_in,
                                           enable_input_d, scale_input_d);
    }
    if (kind == TCGEN05_MMA_KIND_TF32)
      return tcgen05_mma_tf32_compute_words(compute_desc, a, b, d_in,
                                            enable_input_d, scale_input_d);
    if (kind == TCGEN05_MMA_KIND_F8F6F4)
      return tcgen05_mma_f8f6f4_compute_words(compute_desc, a, b, d_in,
                                              enable_input_d);
    return tcgen05_mma_i8_compute_words(compute_desc, a, b, d_in,
                                        enable_input_d);
  };

  if (block_scaled) {
    const uint32_t scale_a_address = static_cast<uint32_t>(
        tcgen05_eval_address(pI->operand_lookup(scale_a_operand), thread));
    const uint32_t scale_b_address = static_cast<uint32_t>(
        tcgen05_eval_address(pI->operand_lookup(scale_b_operand), thread));
    std::vector<uint8_t> scale_a = manager.read_scale_matrix(
        local_scope, scale_a_address, desc.m, scale_vec,
        desc.a_scale_factor_id);
    std::vector<uint8_t> scale_b_rows = manager.read_scale_matrix(
        local_scope, scale_b_address, desc.n, scale_vec,
        desc.b_scale_factor_id);
    std::vector<uint8_t> scale_b(scale_vec * desc.n, 0);
    for (uint32_t col = 0; col < desc.n; ++col)
      for (uint32_t chunk = 0; chunk < scale_vec; ++chunk)
        scale_b[chunk * desc.n + col] = scale_b_rows[col * scale_vec + chunk];
    tcgen05_mma_descriptor_t compute_desc = desc;
    compute_desc.transpose_a = false;
    compute_desc.transpose_b = false;
    output = tcgen05_mma_block_scaled_compute_words(
        compute_desc, scale_vec, a_dense_tiles[0], b_full, scale_a, scale_b,
        input_d, enable_input_d);
  } else if (is_ws) {
    for (uint32_t seg = 0; seg < segments; ++seg) {
      std::vector<uint32_t> b_seg(static_cast<size_t>(desc.k) * seg_n, 0);
      for (uint32_t kk = 0; kk < desc.k; ++kk)
        for (uint32_t col = 0; col < seg_n; ++col)
          b_seg[kk * seg_n + col] = b_full[kk * desc.n + seg * seg_n + col];
      std::vector<uint32_t> d_seg;
      if (enable_input_d) {
        d_seg.assign(static_cast<size_t>(desc.m) * seg_n, 0);
        for (uint32_t row = 0; row < desc.m; ++row)
          for (uint32_t col = 0; col < seg_n; ++col)
            d_seg[row * seg_n + col] =
                input_d[row * desc.n + seg * seg_n + col];
      }
      // A in shared memory is shared by segments (each tile gathered
      // from the same descriptor); A in TMEM gives each segment its
      // own tile.
      tcgen05_mma_descriptor_t tile_desc = desc;
      tile_desc.n = seg_n;
      std::vector<uint32_t> out_seg =
          compute_tile(tile_desc, a_dense_tiles[seg], b_seg, d_seg);
      for (uint32_t row = 0; row < desc.m; ++row)
        for (uint32_t col = 0; col < seg_n; ++col)
          output[row * desc.n + seg * seg_n + col] =
              out_seg[row * seg_n + col];
    }
  } else {
    std::vector<uint32_t> a_full(static_cast<size_t>(desc.m) * desc.k, 0);
    for (uint32_t cta = 0; cta < cta_group; ++cta)
      for (uint32_t row = 0; row < rows_per_cta; ++row)
        for (uint32_t kk = 0; kk < desc.k; ++kk)
          a_full[(cta * rows_per_cta + row) * desc.k + kk] =
              a_dense_tiles[cta][row * desc.k + kk];
    output = compute_tile(desc, a_full, b_full, input_d);
  }

  // ---- D output, honoring disable-output-lane ----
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
