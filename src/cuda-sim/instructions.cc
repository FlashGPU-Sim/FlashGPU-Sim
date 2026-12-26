#include "../gpgpu-sim/flash/funnel_shift.h"
#include "../gpgpu-sim/flash/bit_scan.h"
#include "../gpgpu-sim/flash/fp32_fma.h"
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

#include "instructions.h"
#include "../gpgpu-sim/flash/mma/mma_trace.h"
#include "../gpgpu-sim/flash/mma/tensor_mma.h"
#include "half.h"
#include "half.hpp"
#include "opcodes.h"
#include "ptx_ir.h"
#include "ptx_sim.h"
typedef void *yyscan_t;
class ptx_recognizer;
#include <assert.h>
#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cmath>
#include <map>
#include <sstream>
#include <string>
#include "../abstract_hardware_model.h"
#include "../gpgpu-sim/gpu-sim.h"
#include "../gpgpu-sim/shader.h"
#include "../gpgpu-sim/flash/elect.h"
#include "../gpgpu-sim/flash/mbarrier.h"
#include "../gpgpu-sim/flash/ld_st_matrix.h"
#include "../gpgpu-sim/flash/tcgen05.h"
#include "../gpgpu-sim/flash/tma.h"
#include "../gpgpu-sim/flash/tb_cluster.h"

#include "../gpgpu-sim/flash/tb_cluster.h"
#include "../trace.h"
#include "cuda-math.h"
#include "cuda_device_printf.h"
#include "ptx.tab.h"
#include "ptx_loader.h"

// Jin: include device runtime for CDP
#include "cuda_device_runtime.h"

#include <stdarg.h>
#include "../../libcuda/gpgpu_context.h"

using half_float::half;

static void normalize_scoped_shared_space(memory_space_t &space,
                                          const ptx_instruction *pI) {
  if (space != generic_space) return;
  const auto &options = pI->get_options();
  if (std::find(options.begin(), options.end(), CTA_OPTION) != options.end() ||
      std::find(options.begin(), options.end(), CLUSTER_OPTION) !=
          options.end())
    space = shared_space;
}

static bool dsm_note_fabric(ptx_thread_info *thread, const ptx_instruction *pI,
                            flash_gpgpu_sim::dsm_op_kind kind, const void *bytes,
                            size_t nbytes) {
  auto *core = dynamic_cast<shader_core_ctx *>(thread->get_core());
  if (!thread->m_dsm_remote || !flash_gpgpu_sim::dsm_fabric_enabled(core))
    return false;
  flash_gpgpu_sim::dsm_lane_op_t op;
  op.kind = kind;
  op.dst_local = thread->m_dsm_dst_cid;
  op.cta_slot = thread->m_dsm_dst_hw_cta;
  op.cta_gen = core->get_cluster()->dsm_cta_gen(op.dst_local, op.cta_slot);
  op.offset = thread->m_dsm_offset;
  op.bytes = (unsigned)nbytes;
  if (bytes && nbytes)
    op.data.assign((const uint8_t *)bytes, (const uint8_t *)bytes + nbytes);
  op.thread = thread;
  op.pI = pI;
  op.type = pI->get_type();
  const unsigned warp_size =
      core->get_config() ? core->get_config()->warp_size : 32;
  op.lane = warp_size ? thread->get_hw_tid() % warp_size : 0;
  core->dsm_note_lane_op(std::move(op));
  return true;
}

const char *g_opcode_string[NUM_OPCODES] = {
#define OP_DEF(OP, FUNC, STR, DST, CLASSIFICATION) STR,
#define OP_W_DEF(OP, FUNC, STR, DST, CLASSIFICATION) STR,
#include "opcodes.def"
#undef OP_DEF
#undef OP_W_DEF
};
// Using profiled information::check the TensorCoreMatrixArrangement.xls for
// details
unsigned thread_group_offset(int thread, unsigned wmma_type,
                             unsigned wmma_layout, unsigned type, int stride) {
  unsigned offset;
  unsigned load_a_row[8] = {0, 128, 0, 128, 64, 192, 64, 192};
  unsigned load_a_col[8] = {0, 8, 0, 8, 4, 12, 4, 12};
  unsigned load_b_row[8] = {0, 8, 0, 8, 4, 12, 4, 12};
  unsigned load_b_col[8] = {0, 128, 0, 128, 64, 192, 64, 192};
  unsigned load_c_float_row[8] = {0, 128, 8, 136, 64, 192, 72, 200};
  unsigned load_c_float_col[8] = {0, 8, 128, 136, 4, 12, 132, 140};
  unsigned load_c_half_row[8] = {0, 128, 8, 136, 64, 192, 72, 200};
  unsigned load_c_half_col[8] = {0, 8, 128, 136, 4, 12, 132, 140};
  unsigned thread_group = thread / 4;
  unsigned in_tg_index = thread % 4;

  switch (wmma_type) {
    case LOAD_A:
      if (wmma_layout == ROW)
        offset = load_a_row[thread_group] + 16 * in_tg_index;
      else
        offset = load_a_col[thread_group] + 16 * in_tg_index;
      break;

    case LOAD_B:
      if (wmma_layout == ROW)
        offset = load_b_row[thread_group] + 16 * in_tg_index;
      else
        offset = load_b_col[thread_group] + 16 * in_tg_index;
      break;

    case LOAD_C:
    case STORE_D:
      if (type == F16_TYPE) {
        if (wmma_layout == ROW)
          offset = load_c_half_row[thread_group] + 16 * in_tg_index;
        else
          offset = load_c_half_col[thread_group] + in_tg_index;
      } else {
        if (wmma_layout == ROW)
          offset = load_c_float_row[thread_group];
        else
          offset = load_c_float_col[thread_group];

        switch (in_tg_index) {
          case 0:
            break;
          case 1:
            if (wmma_layout == ROW)
              offset += 16;
            else
              offset += 1;
            break;
          case 2:
            if (wmma_layout == ROW)
              offset += 2;
            else
              offset += 32;
            break;
          case 3:
            if (wmma_layout == ROW)
              offset += 18;
            else
              offset += 33;
            break;
          default:
            abort();
        }
      }
      break;

    default:
      abort();
  }
  offset = (offset / 16) * stride + offset % 16;
  return offset;
}

int acc_float_offset(int index, int wmma_layout, int stride) {
  int c_row_offset[] = {0, 1, 32, 33, 4, 5, 36, 37};
  int c_col_offset[] = {0, 16, 2, 18, 64, 80, 66, 82};
  int offset;

  if (wmma_layout == ROW)
    offset = c_row_offset[index];
  else if (wmma_layout == COL)
    offset = c_col_offset[index];
  else {
    printf("wrong layout");
    abort();
  }
  offset = (offset / 16) * stride + offset % 16;
  return offset;
}

void inst_not_implemented(const ptx_instruction *pI);
void decode_space(memory_space_t &space, ptx_thread_info *thread,
                  const operand_info &op, memory_space *&mem, addr_t &addr);
ptx_reg_t srcOperandModifiers(ptx_reg_t opData, operand_info opInfo,
                              operand_info dstInfo, unsigned type,
                              ptx_thread_info *thread);

void video_mem_instruction(const ptx_instruction *pI, ptx_thread_info *thread,
                           int op_code);

void sign_extend(ptx_reg_t &data, unsigned src_size, const operand_info &dst);

static inline float f32_from_bits(uint32_t bits) {
  float value;
  memcpy(&value, &bits, sizeof(value));
  return value;
}

static inline uint32_t bits_from_f32(float value) {
  uint32_t bits;
  memcpy(&bits, &value, sizeof(bits));
  return bits;
}

static inline uint16_t f16_bits_from_f32(float value, unsigned rounding_mode) {
  switch (rounding_mode) {
    case RZ_OPTION:
    case RZI_OPTION:
      return half_float::detail::float2half<std::round_toward_zero>(value);
    case RM_OPTION:
    case RMI_OPTION:
      return half_float::detail::float2half<std::round_toward_neg_infinity>(value);
    case RP_OPTION:
    case RPI_OPTION:
      return half_float::detail::float2half<std::round_toward_infinity>(value);
    case RN_OPTION:
    case RNI_OPTION:
    default:
      return half_float::detail::float2half<std::round_to_nearest>(value);
  }
}

static inline void set_fenv_rounding_mode(unsigned rounding_mode) {
  switch (rounding_mode) {
    case RN_OPTION:
    case RNI_OPTION:
      fesetround(FE_TONEAREST);
      break;
    case RZ_OPTION:
    case RZI_OPTION:
      fesetround(FE_TOWARDZERO);
      break;
    case RM_OPTION:
    case RMI_OPTION:
      fesetround(FE_DOWNWARD);
      break;
    case RP_OPTION:
    case RPI_OPTION:
      fesetround(FE_UPWARD);
      break;
    default:
      assert(0);
      break;
  }
}

static inline float f32_from_f16_bits(uint16_t bits) {
  return half_float::detail::half2float<float>(bits);
}

void ptx_thread_info::set_reg(const symbol *reg, const ptx_reg_t &value) {
  assert(reg != NULL);
  if (reg->name() == "_") return;
  assert(!m_regs.empty());

  const symbol *pack_low = NULL;
  const symbol *pack_high = NULL;
  if (m_func_info != NULL &&
      m_func_info->get_compiler_register_pack(reg, &pack_low, &pack_high)) {
    assert(pack_low != NULL && pack_high != NULL && pack_low != reg &&
           pack_high != reg);
    ptx_reg_t low_value;
    low_value.u64 = 0;
    low_value.u32 = static_cast<unsigned>(value.u64);
    ptx_reg_t high_value;
    high_value.u64 = 0;
    high_value.u32 = static_cast<unsigned>(value.u64 >> 32);
    set_reg(pack_low, low_value);
    set_reg(pack_high, high_value);
    m_last_set_operand_value = value;
    return;
  }

  const symbol *view_source = NULL;
  unsigned view_lane = 0;
  if (m_func_info != NULL &&
      m_func_info->get_compiler_register_view(reg, &view_source, &view_lane)) {
    assert(view_source != NULL && view_source != reg && view_lane < 2);
    if (view_source->get_size_in_bytes() <= 4) {
      set_reg(view_source, value);
    } else {
      ptx_reg_t combined = get_reg(view_source);
      const unsigned long long mask = 0xffffffffull << (32 * view_lane);
      combined.u64 = (combined.u64 & ~mask) |
                     ((static_cast<unsigned long long>(value.u32) <<
                       (32 * view_lane)) &
                      mask);
      set_reg(view_source, combined);
    }
    m_last_set_operand_value = value;
    return;
  }

  const symbol *mapped_reg = canonicalize_reg(reg);
  assert(mapped_reg->uid() > 0);
  // Arithmetic may compute an extra carry bit in the backing union. It is
  // not part of a narrow PTX register and must not leak into address reads.
  ptx_reg_t stored = value;
  const unsigned bytes = reg->get_size_in_bytes();
  if (bytes > 0 && bytes < 8)
    stored.u64 &= (1ULL << (8 * bytes)) - 1;
  m_regs.back()[mapped_reg] = stored;
  if (m_enable_debug_trace)
    m_debug_trace_regs_modified.back()[mapped_reg] = stored;
  m_last_set_operand_value = stored;
}

void ptx_thread_info::print_reg_thread(char *fname) {
  FILE *fp = fopen(fname, "w");
  assert(fp != NULL);

  int size = m_regs.size();

  if (size > 0) {
    reg_map_t reg = m_regs.back();

    reg_map_t::const_iterator it;
    for (it = reg.begin(); it != reg.end(); ++it) {
      const std::string &name = it->first->name();
      const std::string &dec = it->first->decl_location();
      unsigned size = it->first->get_size_in_bytes();
      fprintf(fp, "%s %llu %s %d\n", name.c_str(), it->second.u64, dec.c_str(),
              size);
    }
  }
  fclose(fp);
}

void ptx_thread_info::resume_reg_thread(char *fname, symbol_table *symtab) {
  FILE *fp2 = fopen(fname, "r");
  assert(fp2 != NULL);
  char line[200];
  while (fgets(line, sizeof line, fp2) != NULL) {
    symbol *reg;
    char *pch;
    pch = strtok(line, " ");
    char *name = pch;
    reg = symtab->lookup(name);
    ptx_reg_t data;
    pch = strtok(NULL, " ");
    data = atoi(pch);
    pch = strtok(NULL, " ");
    pch = strtok(NULL, " ");
    set_reg(reg, data);
  }
  fclose(fp2);
}

ptx_reg_t ptx_thread_info::get_reg(const symbol *reg) {
  static bool unfound_register_warned = false;
  assert(reg != NULL);
  assert(!m_regs.empty());

  const symbol *pack_low = NULL;
  const symbol *pack_high = NULL;
  if (m_func_info != NULL &&
      m_func_info->get_compiler_register_pack(reg, &pack_low, &pack_high)) {
    assert(pack_low != NULL && pack_high != NULL && pack_low != reg &&
           pack_high != reg);
    const ptx_reg_t low_value = get_reg(pack_low);
    const ptx_reg_t high_value = get_reg(pack_high);
    ptx_reg_t packed_value;
    packed_value.u64 = static_cast<unsigned long long>(low_value.u32) |
                       (static_cast<unsigned long long>(high_value.u32) << 32);
    if (m_enable_debug_trace)
      m_debug_trace_regs_read.back()[reg] = packed_value;
    return packed_value;
  }

  const symbol *view_source = NULL;
  unsigned view_lane = 0;
  if (m_func_info != NULL &&
      m_func_info->get_compiler_register_view(reg, &view_source, &view_lane)) {
    assert(view_source != NULL && view_source != reg && view_lane < 2);
    const ptx_reg_t source_value = get_reg(view_source);
    ptx_reg_t view_value;
    view_value.u64 = 0;
    view_value.u32 = view_source->get_size_in_bytes() <= 4
                         ? source_value.u32
                         : static_cast<unsigned>(source_value.u64 >>
                                                 (32 * view_lane));
    if (m_enable_debug_trace)
      m_debug_trace_regs_read.back()[reg] = view_value;
    return view_value;
  }

  const symbol *logical_reg = reg;
  const symbol *mapped_reg = canonicalize_reg(reg);
  reg_map_t::iterator regs_iter = m_regs.back().find(mapped_reg);
  if (regs_iter == m_regs.back().end()) {
    assert(logical_reg->type()->get_key().is_reg());
    const std::string &name = logical_reg->name();
    unsigned call_uid = m_callstack.back().m_call_uid;
    ptx_reg_t uninit_reg;
    uninit_reg.u32 = 0x0;
    set_reg(logical_reg,
            uninit_reg);  // give it a value since we are going to warn the
                          // user anyway
    std::string file_loc = get_location();
    if (!unfound_register_warned) {
      printf(
          "GPGPU-Sim PTX: WARNING (%s) ** reading undefined register \'%s\' "
          "(cuid:%u). Setting to 0X00000000. This is okay if you are "
          "simulating the native ISA"
          "\n",
          file_loc.c_str(), name.c_str(), call_uid);
      unfound_register_warned = true;
    }
    regs_iter = m_regs.back().find(mapped_reg);
  }
  if (m_enable_debug_trace)
    m_debug_trace_regs_read.back()[mapped_reg] = regs_iter->second;
  return regs_iter->second;
}

ptx_reg_t ptx_thread_info::get_operand_value(const operand_info &op,
                                             operand_info dstInfo,
                                             unsigned opType,
                                             ptx_thread_info *thread,
                                             int derefFlag) {
  ptx_reg_t result, tmp;

  if (op.get_double_operand_type() == 0) {
    if (((opType != BB128_TYPE) && (opType != BB64_TYPE) &&
         (opType != FF64_TYPE)) ||
        (op.get_addr_space() != undefined_space)) {
      if (op.is_reg()) {
        result = get_reg(op.get_symbol());
      } else if (op.is_builtin()) {
        // Check if this is a 64-bit special register (e.g., %clock64).
        int builtin_id = op.get_int();
        if ((builtin_id & 0xFFFF) == CLOCK64_REG ||
            (builtin_id & 0xFFFF) == GLOBALTIMER_REG) {
          result.u64 = get_builtin_u64(builtin_id, op.get_addr_offset());
        } else {
          result.u32 = get_builtin(builtin_id, op.get_addr_offset());
        }
      } else if (op.is_immediate_address()) {
        result.u64 = op.get_addr_offset();
      } else if (op.is_memory_operand()) {
        // a few options here...
        const symbol *sym = op.get_symbol();
        const type_info *type = sym->type();
        const type_info_key &info = type->get_key();

        if (info.is_reg()) {
          const symbol *name = op.get_symbol();
          result.u64 = get_reg(name).u64 + op.get_addr_offset();
        } else if (info.is_param_kernel()) {
          result.u64 = sym->get_address() + op.get_addr_offset();
        } else if (info.is_param_local()) {
          result.u64 = sym->get_address() + op.get_addr_offset();
        } else if (info.is_global()) {
          assert(op.get_addr_offset() == 0);
          result.u64 = sym->get_address();
        } else if (info.is_local()) {
          result.u64 = sym->get_address() + op.get_addr_offset();
        } else if (info.is_const()) {
          result.u64 = sym->get_address() + op.get_addr_offset();
        } else if (op.is_shared()) {
          const symbol *name = op.get_symbol();
          if (name->is_reg())
            result.u64 = get_reg(name).u64 + op.get_addr_offset();
          else
            result.u64 = name->get_address() + op.get_addr_offset();
        } else if (op.is_sstarr()) {
          const symbol *name = op.get_symbol();
          if (name->is_reg())
            result.u64 = get_reg(name).u64 + op.get_addr_offset();
          else
            result.u64 = name->get_address() + op.get_addr_offset();
        } else {
          const char *name = op.name().c_str();
          printf(
              "GPGPU-Sim PTX: ERROR ** get_operand_value : unknown memory "
              "operand type for %s\n",
              name);
          abort();
        }

      } else if (op.get_type() == address_t && op.get_symbol()->is_reg()) {
        const symbol *name = op.get_symbol();
        result.u64 = get_reg(name).u64 + op.get_addr_offset();
      } else if (op.is_literal()) {
        result = op.get_literal_value();
      } else if (op.is_label()) {
        result.u64 = op.get_symbol()->get_address();
      } else if (op.is_shared()) {
        const symbol *name = op.get_symbol();
        result.u64 = name->is_reg() ? get_reg(name).u64 : name->get_address();
      } else if (op.is_sstarr()) {
        const symbol *name = op.get_symbol();
        result.u64 = name->is_reg() ? get_reg(name).u64 : name->get_address();
      } else if (op.is_const()) {
        const symbol *name = op.get_symbol();
        result.u64 = name->is_reg() ? get_reg(name).u64 : name->get_address();
      } else if (op.is_global()) {
        const symbol *name = op.get_symbol();
        result.u64 = name->is_reg() ? get_reg(name).u64 : name->get_address();
      } else if (op.is_local()) {
        const symbol *name = op.get_symbol();
        result.u64 = name->is_reg() ? get_reg(name).u64 : name->get_address();
      } else if (op.is_function_address()) {
        result.u64 = (size_t)op.get_symbol()->get_pc();
      } else if (op.is_param_kernel()) {
        result.u64 = op.get_symbol()->get_address();
      } else {
        const char *name = op.name().c_str();
        const symbol *sym2 = op.get_symbol();
        const type_info *type2 = sym2->type();
        const type_info_key &info2 = type2->get_key();
        if (info2.is_param_kernel()) {
          result.u64 = sym2->get_address() + op.get_addr_offset();
        } else {
          printf(
              "GPGPU-Sim PTX: ERROR ** get_operand_value : unknown operand "
              "type for %s\n",
              name);
          assert(0);
        }
      }

      if (op.get_operand_lohi() == 1)
        result.u64 = result.u64 & 0xFFFF;
      else if (op.get_operand_lohi() == 2)
        result.u64 = (result.u64 >> 16) & 0xFFFF;
    } else if (opType == BB128_TYPE) {
      // b128
      result.u128.lowest = get_reg(op.vec_symbol(0)).u32;
      result.u128.low = get_reg(op.vec_symbol(1)).u32;
      result.u128.high = get_reg(op.vec_symbol(2)).u32;
      result.u128.highest = get_reg(op.vec_symbol(3)).u32;
    } else {
      // bb64 or ff64
      result.bits.ls = get_reg(op.vec_symbol(0)).u32;
      result.bits.ms = get_reg(op.vec_symbol(1)).u32;
    }
  } else if (op.get_double_operand_type() == 1) {
    ptx_reg_t firstHalf, secondHalf;
    firstHalf.u64 = get_reg(op.vec_symbol(0)).u64;
    secondHalf.u64 = get_reg(op.vec_symbol(1)).u64;
    if (op.get_operand_lohi() == 1)
      secondHalf.u64 = secondHalf.u64 & 0xFFFF;
    else if (op.get_operand_lohi() == 2)
      secondHalf.u64 = (secondHalf.u64 >> 16) & 0xFFFF;
    result.u64 = firstHalf.u64 + secondHalf.u64;
  } else if (op.get_double_operand_type() == 2) {
    // s[reg1 += reg2]
    // reg1 is incremented after value is returned: the value returned is
    // s[reg1]
    ptx_reg_t firstHalf, secondHalf;
    firstHalf.u64 = get_reg(op.vec_symbol(0)).u64;
    secondHalf.u64 = get_reg(op.vec_symbol(1)).u64;
    if (op.get_operand_lohi() == 1)
      secondHalf.u64 = secondHalf.u64 & 0xFFFF;
    else if (op.get_operand_lohi() == 2)
      secondHalf.u64 = (secondHalf.u64 >> 16) & 0xFFFF;
    result.u64 = firstHalf.u64;
    firstHalf.u64 = firstHalf.u64 + secondHalf.u64;
    set_reg(op.vec_symbol(0), firstHalf);
  } else if (op.get_double_operand_type() == 3) {
    // s[reg += immediate]
    // reg is incremented after value is returned: the value returned is s[reg]
    ptx_reg_t firstHalf;
    firstHalf.u64 = get_reg(op.get_symbol()).u64;
    result.u64 = firstHalf.u64;
    firstHalf.u64 = firstHalf.u64 + op.get_addr_offset();
    set_reg(op.get_symbol(), firstHalf);
  }

  ptx_reg_t finalResult;
  memory_space *mem = NULL;
  size_t size = 0;
  int t = 0;
  finalResult.u64 = 0;

  // complete other cases for reading from memory, such as reading from other
  // const memory
  if ((op.get_addr_space() == global_space) && (derefFlag)) {
    // global memory - g[4], g[$r0]
    mem = thread->get_global_memory();
    type_info_key::type_decode(opType, size, t);
    mem->read(result.u32, size / 8, &finalResult.u128);
    thread->m_last_effective_address = result.u32;
    thread->m_last_memory_space = global_space;

    if (opType == S16_TYPE || opType == S32_TYPE)
      sign_extend(finalResult, size, dstInfo);
  } else if ((op.get_addr_space() == shared_space) && (derefFlag)) {
    // shared memory - s[4], s[$r0]
    mem = thread->m_shared_mem;
    type_info_key::type_decode(opType, size, t);
    mem->read(result.u32, size / 8, &finalResult.u128);
    thread->m_last_effective_address = result.u32;
    thread->m_last_memory_space = shared_space;

    if (opType == S16_TYPE || opType == S32_TYPE)
      sign_extend(finalResult, size, dstInfo);
  } else if ((op.get_addr_space() == const_space) && (derefFlag)) {
    // const memory - ce0c1[4], ce0c1[$r0]
    mem = thread->get_global_memory();
    type_info_key::type_decode(opType, size, t);
    mem->read((result.u32 + op.get_const_mem_offset()), size / 8,
              &finalResult.u128);
    thread->m_last_effective_address = result.u32;
    thread->m_last_memory_space = const_space;
    if (opType == S16_TYPE || opType == S32_TYPE)
      sign_extend(finalResult, size, dstInfo);
  } else if ((op.get_addr_space() == local_space) && (derefFlag)) {
    // local memory - l0[4], l0[$r0]
    mem = thread->m_local_mem;
    type_info_key::type_decode(opType, size, t);
    mem->read(result.u32, size / 8, &finalResult.u128);
    thread->m_last_effective_address = result.u32;
    thread->m_last_memory_space = local_space;
    if (opType == S16_TYPE || opType == S32_TYPE)
      sign_extend(finalResult, size, dstInfo);
  } else {
    finalResult = result;
  }

  if ((op.get_operand_neg() == true) && (derefFlag)) {
    switch (opType) {
      // Default to f32 for now, need to add support for others
      case S8_TYPE:
      case U8_TYPE:
      case B8_TYPE:
        finalResult.s8 = -finalResult.s8;
        break;
      case S16_TYPE:
      case U16_TYPE:
      case B16_TYPE:
        finalResult.s16 = -finalResult.s16;
        break;
      case S32_TYPE:
      case U32_TYPE:
      case B32_TYPE:
        finalResult.s32 = -finalResult.s32;
        break;
      case S64_TYPE:
      case U64_TYPE:
      case B64_TYPE:
        finalResult.s64 = -finalResult.s64;
        break;
      case F16_TYPE:
        finalResult.f16 = -finalResult.f16;
        break;
      case F32_TYPE:
        finalResult.f32 = -finalResult.f32;
        break;
      case F64_TYPE:
      case FF64_TYPE:
        finalResult.f64 = -finalResult.f64;
        break;
      default:
        assert(0);
    }
  }

  return finalResult;
}

unsigned get_operand_nbits(const operand_info &op) {
  if (op.is_reg()) {
    const symbol *sym = op.get_symbol();
    const type_info *typ = sym->type();
    type_info_key t = typ->get_key();
    switch (t.scalar_type()) {
      case PRED_TYPE:
        return 1;
      case B8_TYPE:
      case S8_TYPE:
      case U8_TYPE:
        return 8;
      case S16_TYPE:
      case U16_TYPE:
      case F16_TYPE:
      case B16_TYPE:
        return 16;
      case S32_TYPE:
      case U32_TYPE:
      case F32_TYPE:
      case B32_TYPE:
        return 32;
      case S64_TYPE:
      case U64_TYPE:
      case F64_TYPE:
      case B64_TYPE:
        return 64;
      default:
        printf("ERROR: unknown register type\n");
        fflush(stdout);
        abort();
    }
  } else {
    printf(
        "ERROR: Need to implement get_operand_nbits() for currently "
        "unsupported operand_info type\n");
    fflush(stdout);
    abort();
  }

  return 0;
}

void ptx_thread_info::get_vector_operand_values(const operand_info &op,
                                                ptx_reg_t *ptx_regs,
                                                unsigned num_elements) {
  assert(op.is_vector());
  assert(num_elements <= 8);

  for (int idx = num_elements - 1; idx >= 0; --idx) {
    if (op.vec_is_literal(idx)) {
      ptx_regs[idx] = op.vec_literal_value(idx);
      continue;
    }
    const symbol *sym = op.vec_symbol(idx);
    if (strcmp(sym->name().c_str(), "_") != 0) {
      ptx_regs[idx] = get_reg(sym);
    }
  }
}

void sign_extend(ptx_reg_t &data, unsigned src_size, const operand_info &dst) {
  if (!dst.is_reg()) return;
  unsigned dst_size = get_operand_nbits(dst);
  if (src_size >= dst_size) return;
  // src_size < dst_size
  unsigned long long mask = 1;
  mask <<= (src_size - 1);
  if ((mask & data.u64) == 0) {
    // no need to sign extend
    return;
  }
  // need to sign extend
  mask = 1;
  mask <<= dst_size - src_size;
  mask -= 1;
  mask <<= src_size;
  data.u64 |= mask;
}

void ptx_thread_info::set_operand_value(const operand_info &dst,
                                        const ptx_reg_t &data, unsigned type,
                                        ptx_thread_info *thread,
                                        const ptx_instruction *pI, int overflow,
                                        int carry) {
  thread->set_operand_value(dst, data, type, thread, pI);

  if (dst.get_double_operand_type() == -2) {
    ptx_reg_t predValue;

    const symbol *sym = dst.vec_symbol(0);
    predValue.u64 = get_reg(sym).u64 & ~(0x0C);
    predValue.u64 |= ((overflow & 0x01) << 3);
    predValue.u64 |= ((carry & 0x01) << 2);

    set_reg(sym, predValue);
  } else if (dst.get_double_operand_type() == 0) {
    // intentionally do nothing
  } else {
    printf("Unexpected double destination\n");
    assert(0);
  }
}

void ptx_thread_info::set_operand_value(const operand_info &dst,
                                        const ptx_reg_t &data, unsigned type,
                                        ptx_thread_info *thread,
                                        const ptx_instruction *pI) {
  ptx_reg_t dstData;
  memory_space *mem = NULL;
  size_t size;
  int t;

  type_info_key::type_decode(type, size, t);

  /*complete this section for other cases*/
  if (dst.get_addr_space() == undefined_space) {
    ptx_reg_t setValue;
    setValue.u64 = data.u64;

    // Double destination in set instruction ($p0|$p1) - second is negation of
    // first
    if (dst.get_double_operand_type() == -1) {
      ptx_reg_t setValue2;
      const symbol *name1 = dst.vec_symbol(0);
      const symbol *name2 = dst.vec_symbol(1);

      if ((type == F16_TYPE) || (type == F32_TYPE) || (type == F64_TYPE) ||
          (type == FF64_TYPE)) {
        setValue2.f32 = (setValue.u64 == 0) ? 1.0f : 0.0f;
      } else {
        setValue2.u32 = (setValue.u64 == 0) ? 0xFFFFFFFF : 0;
      }

      set_reg(name1, setValue);
      set_reg(name2, setValue2);
    }

    // Double destination in cvt,shr,mul,etc. instruction ($p0|$r4) - second
    // register operand receives data, first predicate operand is set as
    // $p0=($r4!=0) Also for Double destination in set instruction ($p0/$r1)
    else if ((dst.get_double_operand_type() == -2) ||
             (dst.get_double_operand_type() == -3)) {
      ptx_reg_t predValue;
      const symbol *predName = dst.vec_symbol(0);
      const symbol *regName = dst.vec_symbol(1);
      predValue.u64 = 0;

      switch (type) {
        case S8_TYPE:
          if ((setValue.s8 & 0x7F) == 0) predValue.u64 |= 1;
          break;
        case S16_TYPE:
          if ((setValue.s16 & 0x7FFF) == 0) predValue.u64 |= 1;
          break;
        case S32_TYPE:
          if ((setValue.s32 & 0x7FFFFFFF) == 0) predValue.u64 |= 1;
          break;
        case S64_TYPE:
          if ((setValue.s64 & 0x7FFFFFFFFFFFFFFF) == 0) predValue.u64 |= 1;
          break;
        case U8_TYPE:
        case B8_TYPE:
          if (setValue.u8 == 0) predValue.u64 |= 1;
          break;
        case U16_TYPE:
        case B16_TYPE:
          if (setValue.u16 == 0) predValue.u64 |= 1;
          break;
        case U32_TYPE:
        case B32_TYPE:
          if (setValue.u32 == 0) predValue.u64 |= 1;
          break;
        case U64_TYPE:
        case B64_TYPE:
          if (setValue.u64 == 0) predValue.u64 |= 1;
          break;
        case F16_TYPE:
          if (setValue.f16 == 0) predValue.u64 |= 1;
          break;
        case F32_TYPE:
          if (setValue.f32 == 0) predValue.u64 |= 1;
          break;
        case F64_TYPE:
        case FF64_TYPE:
          if (setValue.f64 == 0) predValue.u64 |= 1;
          break;
        default:
          assert(0);
          break;
      }

      if ((type == S8_TYPE) || (type == S16_TYPE) || (type == S32_TYPE) ||
          (type == S64_TYPE) || (type == U8_TYPE) || (type == U16_TYPE) ||
          (type == U32_TYPE) || (type == U64_TYPE) || (type == B8_TYPE) ||
          (type == B16_TYPE) || (type == B32_TYPE) || (type == B64_TYPE)) {
        if ((setValue.u32 & (1 << (size - 1))) != 0) predValue.u64 |= 1 << 1;
      }
      if (type == F32_TYPE) {
        if (setValue.f32 < 0) predValue.u64 |= 1 << 1;
      }

      if (dst.get_operand_lohi() == 1) {
        setValue.u64 =
            (get_reg(regName).u64 & (~(0xFFFF))) + (data.u64 & 0xFFFF);
      } else if (dst.get_operand_lohi() == 2) {
        setValue.u64 = (get_reg(regName).u64 & (~(0xFFFF0000))) +
                       ((data.u64 << 16) & 0xFFFF0000);
      }

      set_reg(predName, predValue);
      set_reg(regName, setValue);
    } else if (type == BB128_TYPE) {
      // b128 stuff here.
      ptx_reg_t setValue2, setValue3, setValue4;
      setValue.u64 = 0;
      setValue2.u64 = 0;
      setValue3.u64 = 0;
      setValue4.u64 = 0;
      setValue.u32 = data.u128.lowest;
      setValue2.u32 = data.u128.low;
      setValue3.u32 = data.u128.high;
      setValue4.u32 = data.u128.highest;

      const symbol *name1, *name2, *name3, *name4 = NULL;

      name1 = dst.vec_symbol(0);
      name2 = dst.vec_symbol(1);
      name3 = dst.vec_symbol(2);
      name4 = dst.vec_symbol(3);

      set_reg(name1, setValue);
      set_reg(name2, setValue2);
      set_reg(name3, setValue3);
      set_reg(name4, setValue4);
    } else if (type == BB64_TYPE || type == FF64_TYPE) {
      // ptxplus version of storing 64 bit values to registers stores to two
      // adjacent registers
      ptx_reg_t setValue2;
      setValue.u32 = 0;
      setValue2.u32 = 0;

      setValue.u32 = data.bits.ls;
      setValue2.u32 = data.bits.ms;

      const symbol *name1, *name2 = NULL;

      name1 = dst.vec_symbol(0);
      name2 = dst.vec_symbol(1);

      set_reg(name1, setValue);
      set_reg(name2, setValue2);
    } else {
      if (dst.get_operand_lohi() == 1) {
        setValue.u64 = (get_reg(dst.get_symbol()).u64 & (~(0xFFFF))) +
                       (data.u64 & 0xFFFF);
      } else if (dst.get_operand_lohi() == 2) {
        setValue.u64 =
            (get_reg(dst.get_symbol()).u64 & (~(0xFFFF0000))) +
            ((data.u64 << 16) & 0xFFFF0000);
      }
      set_reg(dst.get_symbol(), setValue);
    }
  }

  // global memory - g[4], g[$r0]
  else if (dst.get_addr_space() == global_space) {
    dstData = thread->get_operand_value(dst, dst, type, thread, 0);
    mem = thread->get_global_memory();
    type_info_key::type_decode(type, size, t);

    mem->write(dstData.u32, size / 8, &data.u128, thread, pI);
    thread->m_last_effective_address = dstData.u32;
    thread->m_last_memory_space = global_space;
  }

  // shared memory - s[4], s[$r0]
  else if (dst.get_addr_space() == shared_space) {
    dstData = thread->get_operand_value(dst, dst, type, thread, 0);
    mem = thread->m_shared_mem;
    type_info_key::type_decode(type, size, t);

    mem->write(dstData.u32, size / 8, &data.u128, thread, pI);
    thread->m_last_effective_address = dstData.u32;
    thread->m_last_memory_space = shared_space;
  }

  // local memory - l0[4], l0[$r0]
  else if (dst.get_addr_space() == local_space) {
    dstData = thread->get_operand_value(dst, dst, type, thread, 0);
    mem = thread->m_local_mem;
    type_info_key::type_decode(type, size, t);

    mem->write(dstData.u32, size / 8, &data.u128, thread, pI);
    thread->m_last_effective_address = dstData.u32;
    thread->m_last_memory_space = local_space;
  }

  else {
    printf("Destination stores to unknown location.");
    assert(0);
  }
}

void ptx_thread_info::set_vector_operand_values(const operand_info &dst,
                                                const ptx_reg_t *values,
                                                unsigned num_elements) {
  assert(dst.is_vector());
  assert(num_elements == dst.get_vect_nelem());
  assert(num_elements > 0 && num_elements <= 8);
  for (unsigned i = 0; i < num_elements; ++i) {
    set_reg(dst.vec_symbol(i), values[i]);
  }
  m_last_set_operand_value = values[0];
}

void ptx_thread_info::set_vector_operand_values(const operand_info &dst,
                                                const ptx_reg_t &data1,
                                                const ptx_reg_t &data2,
                                                const ptx_reg_t &data3,
                                                const ptx_reg_t &data4) {
  assert(dst.get_vect_nelem() <= 4);
  const ptx_reg_t values[] = {data1, data2, data3, data4};
  set_vector_operand_values(dst, values, dst.get_vect_nelem());
}
void ptx_thread_info::set_wmma_vector_operand_values(
    const operand_info &dst, const ptx_reg_t &data1, const ptx_reg_t &data2,
    const ptx_reg_t &data3, const ptx_reg_t &data4, const ptx_reg_t &data5,
    const ptx_reg_t &data6, const ptx_reg_t &data7, const ptx_reg_t &data8) {
  const ptx_reg_t values[] = {data1, data2, data3, data4,
                              data5, data6, data7, data8};
  set_vector_operand_values(dst, values, 8);
  m_last_set_operand_value = data8;
}

#define my_abs(a) (((a) < 0) ? (-a) : (a))

#define MY_MAX_I(a, b) (a > b) ? a : b
#define MY_MAX_F(a, b) isNaN(a) ? b : isNaN(b) ? a : (a > b) ? a : b

#define MY_MIN_I(a, b) (a < b) ? a : b
#define MY_MIN_F(a, b) isNaN(a) ? b : isNaN(b) ? a : (a < b) ? a : b

#define MY_INC_I(a, b) (a >= b) ? 0 : a + 1
#define MY_DEC_I(a, b) ((a == 0) || (a > b)) ? b : a - 1

#define MY_CAS_I(a, b, c) (a == b) ? c : a

#define MY_EXCH(a, b) b

void abs_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);

  switch (i_type) {
    case S16_TYPE:
      d.s16 = my_abs(a.s16);
      break;
    case S32_TYPE:
      d.s32 = my_abs(a.s32);
      break;
    case S64_TYPE:
      d.s64 = my_abs(a.s64);
      break;
    case U16_TYPE:
      d.s16 = my_abs(a.u16);
      break;
    case U32_TYPE:
      d.s32 = my_abs(a.u32);
      break;
    case U64_TYPE:
      d.s64 = my_abs(a.u64);
      break;
    case F32_TYPE:
      d.f32 = my_abs(a.f32);
      break;
    case F64_TYPE:
    case FF64_TYPE:
      d.f64 = my_abs(a.f64);
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void addp_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // PTXPlus add instruction with carry (carry is kept in a predicate) register
  ptx_reg_t src1_data, src2_data, src3_data, data;
  int overflow = 0;
  int carry = 0;

  const operand_info &dst =
      pI->dst();  // get operand info of sources and destination
  const operand_info &src1 =
      pI->src1();  // use them to determine that they are of type 'register'
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);
  src3_data = thread->get_operand_value(src3, dst, i_type, thread, 1);

  unsigned rounding_mode = pI->rounding_mode();
  int orig_rm = fegetround();
  set_fenv_rounding_mode(rounding_mode);

  // performs addition. Sets carry and overflow if needed.
  // src3_data.pred&0x4 is the carry flag
  switch (i_type) {
    case S8_TYPE:
      data.s64 = (src1_data.s64 & 0x0000000FF) + (src2_data.s64 & 0x0000000FF) +
                 (src3_data.pred & 0x4);
      if (((src1_data.s64 & 0x80) - (src2_data.s64 & 0x80)) == 0) {
        overflow = ((src1_data.s64 & 0x80) - (data.s64 & 0x80)) == 0 ? 0 : 1;
      }
      carry = (data.u64 & 0x000000100) >> 8;
      break;
    case S16_TYPE:
      data.s64 = (src1_data.s64 & 0x00000FFFF) + (src2_data.s64 & 0x00000FFFF) +
                 (src3_data.pred & 0x4);
      if (((src1_data.s64 & 0x8000) - (src2_data.s64 & 0x8000)) == 0) {
        overflow =
            ((src1_data.s64 & 0x8000) - (data.s64 & 0x8000)) == 0 ? 0 : 1;
      }
      carry = (data.u64 & 0x000010000) >> 16;
      break;
    case S32_TYPE:
      data.s64 = (src1_data.s64 & 0x0FFFFFFFF) + (src2_data.s64 & 0x0FFFFFFFF) +
                 (src3_data.pred & 0x4);
      if (((src1_data.s64 & 0x80000000) - (src2_data.s64 & 0x80000000)) == 0) {
        overflow = ((src1_data.s64 & 0x80000000) - (data.s64 & 0x80000000)) == 0
                       ? 0
                       : 1;
      }
      carry = (data.u64 & 0x100000000) >> 32;
      break;
    case S64_TYPE:
      data.s64 = src1_data.s64 + src2_data.s64 + (src3_data.pred & 0x4);
      break;
    case U8_TYPE:
      data.u64 = (src1_data.u64 & 0xFF) + (src2_data.u64 & 0xFF) +
                 (src3_data.pred & 0x4);
      carry = (data.u64 & 0x100) >> 8;
      break;
    case U16_TYPE:
      data.u64 = (src1_data.u64 & 0xFFFF) + (src2_data.u64 & 0xFFFF) +
                 (src3_data.pred & 0x4);
      carry = (data.u64 & 0x10000) >> 16;
      break;
    case U32_TYPE:
      data.u64 = (src1_data.u64 & 0xFFFFFFFF) + (src2_data.u64 & 0xFFFFFFFF) +
                 (src3_data.pred & 0x4);
      carry = (data.u64 & 0x100000000) >> 32;
      break;
    case U64_TYPE:
      data.s64 = src1_data.s64 + src2_data.s64 + (src3_data.pred & 0x4);
      break;
    case F16_TYPE:
      data.f16 = src1_data.f16 + src2_data.f16;
      break;  // assert(0); break;
    case F32_TYPE:
      data.f32 = src1_data.f32 + src2_data.f32;
      break;
    case F64_TYPE:
    case FF64_TYPE:
      data.f64 = src1_data.f64 + src2_data.f64;
      break;
    default:
      assert(0);
      break;
  }
  fesetround(orig_rm);

  thread->set_operand_value(dst, data, i_type, thread, pI, overflow, carry);
}

void add_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;
  int overflow = 0;
  int carry = 0;

  const operand_info &dst =
      pI->dst();  // get operand info of sources and destination
  const operand_info &src1 =
      pI->src1();  // use them to determine that they are of type 'register'
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);

  unsigned rounding_mode = pI->rounding_mode();
  int orig_rm = fegetround();
  set_fenv_rounding_mode(rounding_mode);

  // performs addition. Sets carry and overflow if needed.
  switch (i_type) {
    case S8_TYPE:
      data.s64 = (src1_data.s64 & 0x0000000FF) + (src2_data.s64 & 0x0000000FF);
      if (((src1_data.s64 & 0x80) - (src2_data.s64 & 0x80)) == 0) {
        overflow = ((src1_data.s64 & 0x80) - (data.s64 & 0x80)) == 0 ? 0 : 1;
      }
      carry = (data.u64 & 0x000000100) >> 8;
      break;
    case S16_TYPE:
      data.s64 = (src1_data.s64 & 0x00000FFFF) + (src2_data.s64 & 0x00000FFFF);
      if (((src1_data.s64 & 0x8000) - (src2_data.s64 & 0x8000)) == 0) {
        overflow =
            ((src1_data.s64 & 0x8000) - (data.s64 & 0x8000)) == 0 ? 0 : 1;
      }
      carry = (data.u64 & 0x000010000) >> 16;
      break;
    case S32_TYPE:
      data.s64 = (src1_data.s64 & 0x0FFFFFFFF) + (src2_data.s64 & 0x0FFFFFFFF);
      if (((src1_data.s64 & 0x80000000) - (src2_data.s64 & 0x80000000)) == 0) {
        overflow = ((src1_data.s64 & 0x80000000) - (data.s64 & 0x80000000)) == 0
                       ? 0
                       : 1;
      }
      carry = (data.u64 & 0x100000000) >> 32;
      break;
    case S64_TYPE:
      data.s64 = src1_data.s64 + src2_data.s64;
      break;
    case U8_TYPE:
      data.u64 = (src1_data.u64 & 0xFF) + (src2_data.u64 & 0xFF);
      carry = (data.u64 & 0x100) >> 8;
      break;
    case U16_TYPE:
      data.u64 = (src1_data.u64 & 0xFFFF) + (src2_data.u64 & 0xFFFF);
      carry = (data.u64 & 0x10000) >> 16;
      break;
    case U32_TYPE:
      data.u64 = (src1_data.u64 & 0xFFFFFFFF) + (src2_data.u64 & 0xFFFFFFFF);
      carry = (data.u64 & 0x100000000) >> 32;
      break;
    case U64_TYPE:
      data.u64 = src1_data.u64 + src2_data.u64;
      break;
    case F16_TYPE:
      data.f16 = src1_data.f16 + src2_data.f16;
      break;  // assert(0); break;
    case F16X2_TYPE: {
      uint16_t s1lo = static_cast<uint16_t>(src1_data.u32 & 0xFFFFu);
      uint16_t s1hi = static_cast<uint16_t>((src1_data.u32 >> 16) & 0xFFFFu);
      uint16_t s2lo = static_cast<uint16_t>(src2_data.u32 & 0xFFFFu);
      uint16_t s2hi = static_cast<uint16_t>((src2_data.u32 >> 16) & 0xFFFFu);
      float rlo = f32_from_f16_bits(s1lo) + f32_from_f16_bits(s2lo);
      float rhi = f32_from_f16_bits(s1hi) + f32_from_f16_bits(s2hi);
      if (pI->saturation_mode()) {
        rlo = (rlo < 0.0f) ? 0.0f : (rlo > 1.0f) ? 1.0f : rlo;
        rhi = (rhi < 0.0f) ? 0.0f : (rhi > 1.0f) ? 1.0f : rhi;
      }
      uint16_t dlo = f16_bits_from_f32(rlo, rounding_mode);
      uint16_t dhi = f16_bits_from_f32(rhi, rounding_mode);
      data.u32 = (static_cast<uint32_t>(dhi) << 16) | static_cast<uint32_t>(dlo);
      break;
    }
    case F32X2_TYPE: {
      // packed dual-f32: lo=bits[31:0], hi=bits[63:32]
      uint32_t s1lo = (uint32_t)(src1_data.u64 & 0xFFFFFFFFu);
      uint32_t s1hi = (uint32_t)(src1_data.u64 >> 32);
      uint32_t s2lo = (uint32_t)(src2_data.u64 & 0xFFFFFFFFu);
      uint32_t s2hi = (uint32_t)(src2_data.u64 >> 32);
      float f1lo = f32_from_bits(s1lo);
      float f1hi = f32_from_bits(s1hi);
      float f2lo = f32_from_bits(s2lo);
      float f2hi = f32_from_bits(s2hi);
      float rlo, rhi;
      rlo = f1lo + f2lo; rhi = f1hi + f2hi;
      uint32_t rlo_b = bits_from_f32(rlo);
      uint32_t rhi_b = bits_from_f32(rhi);
      data.u64 = ((uint64_t)rhi_b << 32) | (uint64_t)rlo_b;
      break;
    }
    case F32_TYPE: {
      const auto &options = pI->get_options();
      const bool ftz = std::find(options.begin(), options.end(), FTZ_OPTION) != options.end();
      const auto flush = [ftz](float x) { return ftz && std::fpclassify(x) == FP_SUBNORMAL ? std::copysign(0.0f,x) : x; };
      data.f32 = flush(flash_gpgpu_sim::rounded_f32_fma(flush(src1_data.f32), 1.0f,
                        flush(src2_data.f32), fegetround(), pI->saturation_mode()));
      break;
    }
    case F64_TYPE:
    case FF64_TYPE:
      data.f64 = src1_data.f64 + src2_data.f64;
      break;
    default:
      assert(0);
      break;
  }
  fesetround(orig_rm);

  thread->set_operand_value(dst, data, i_type, thread, pI, overflow, carry);
}

void addc_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  inst_not_implemented(pI);
}

void and_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);

  // the way ptxplus handles predicates: 1 = false and 0 = true
  if (i_type == PRED_TYPE)
    data.pred = ~(~(src1_data.pred) & ~(src2_data.pred));
  else
    data.u64 = src1_data.u64 & src2_data.u64;

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void andn_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);

  switch (i_type) {
    case B16_TYPE:
      src2_data.u16 = ~src2_data.u16;
      break;
    case B32_TYPE:
      src2_data.u32 = ~src2_data.u32;
      break;
    case B64_TYPE:
      src2_data.u64 = ~src2_data.u64;
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  data.u64 = src1_data.u64 & src2_data.u64;

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void bar_callback(const inst_t *inst, ptx_thread_info *thread) {
  unsigned ctaid = thread->get_hw_ctaid();
  unsigned barid = inst->bar_id;
  unsigned value = thread->get_reduction_value(ctaid, barid);
  const ptx_instruction *pI = dynamic_cast<const ptx_instruction *>(inst);
  const operand_info &dst = pI->dst();
  ptx_reg_t data;
  // PTX predicate registers encode true as a cleared low bit.
  if (pI->get_type() == PRED_TYPE) data.pred = !value;
  else data.u32 = value;
  thread->set_operand_value(dst, data, pI->get_type(), thread, pI);
}

void atom_callback(const inst_t *inst, ptx_thread_info *thread) {
  const ptx_instruction *pI = dynamic_cast<const ptx_instruction *>(inst);

  // "Decode" the output type
  unsigned to_type = pI->get_type();
  size_t size;
  int t;
  type_info_key::type_decode(to_type, size, t);

  // Set up operand variables
  ptx_reg_t data;       // d
  ptx_reg_t src1_data;  // a
  ptx_reg_t src2_data;  // b
  ptx_reg_t op_result;  // temp variable to hold operation result

  bool data_ready = false;

  // Get operand info of sources and destination
  const operand_info &dst = pI->dst();    // d
  const operand_info &src1 = pI->src1();  // a
  const operand_info &src2 = pI->src2();  // b

  // Get operand values
  src1_data = thread->get_operand_value(src1, src1, to_type, thread, 1);  // a
  if (dst.get_symbol()->type()) {
    src2_data = thread->get_operand_value(src2, dst, to_type, thread, 1);  // b
  } else {
    // This is the case whent he first argument (dest) is '_'
    src2_data = thread->get_operand_value(src2, src1, to_type, thread, 1);  // b
  }

  // Generic atom.add (CUDA atomicAdd on a mapa'd pointer) must use the
  // same shared-window decode as remote ld/st: owner SM smem, not the
  // issuer's local smid.
  addr_t effective_address = src1_data.u64;
  memory_space_t space = pI->get_space();
  normalize_scoped_shared_space(space, pI);
  if (space == undefined_space)
    space = generic_space;
  if (space == shared_space && effective_address < SHARED_GENERIC_START)
    effective_address &= 0x00000000FFFFFFFFULL;
  memory_space *mem = NULL;
  decode_space(space, thread, src1, mem, effective_address);
  assert(mem);
  assert(space == global_space || space == shared_space);

  // Copy value pointed to in operand 'a' into register 'd'
  // (i.e. copy src1_data to dst)
  mem->read(effective_address, size / 8, &data.s64);
  if (dst.get_symbol()->type()) {
    thread->set_operand_value(dst, data, to_type, thread,
                              pI);  // Write value into register 'd'
  }

  // Get the atomic operation to be performed
  unsigned m_atomic_spec = pI->get_atomic();

  switch (m_atomic_spec) {
    // AND
    case ATOMIC_AND: {
      switch (to_type) {
        case B32_TYPE:
        case U32_TYPE:
          op_result.u32 = data.u32 & src2_data.u32;
          data_ready = true;
          break;
        case S32_TYPE:
          op_result.s32 = data.s32 & src2_data.s32;
          data_ready = true;
          break;
        default:
          printf(
              "Execution error: type mismatch (%x) with instruction\natom.AND "
              "only accepts b32\n",
              to_type);
          assert(0);
          break;
      }

      break;
    }
      // OR
    case ATOMIC_OR: {
      switch (to_type) {
        case B32_TYPE:
        case U32_TYPE:
          op_result.u32 = data.u32 | src2_data.u32;
          data_ready = true;
          break;
        case S32_TYPE:
          op_result.s32 = data.s32 | src2_data.s32;
          data_ready = true;
          break;
        default:
          printf(
              "Execution error: type mismatch (%x) with instruction\natom.OR "
              "only accepts b32\n",
              to_type);
          assert(0);
          break;
      }

      break;
    }
      // XOR
    case ATOMIC_XOR: {
      switch (to_type) {
        case B32_TYPE:
        case U32_TYPE:
          op_result.u32 = data.u32 ^ src2_data.u32;
          data_ready = true;
          break;
        case S32_TYPE:
          op_result.s32 = data.s32 ^ src2_data.s32;
          data_ready = true;
          break;
        default:
          printf(
              "Execution error: type mismatch (%x) with instruction\natom.XOR "
              "only accepts b32\n",
              to_type);
          assert(0);
          break;
      }

      break;
    }
      // CAS
    case ATOMIC_CAS: {
      ptx_reg_t src3_data;
      const operand_info &src3 = pI->src3();
      src3_data = thread->get_operand_value(src3, dst, to_type, thread, 1);

      switch (to_type) {
        case B32_TYPE:
        case U32_TYPE:
          op_result.u32 = MY_CAS_I(data.u32, src2_data.u32, src3_data.u32);
          data_ready = true;
          break;
        case B64_TYPE:
        case U64_TYPE:
          op_result.u64 = MY_CAS_I(data.u64, src2_data.u64, src3_data.u64);
          data_ready = true;
          break;
        case S32_TYPE:
          op_result.s32 = MY_CAS_I(data.s32, src2_data.s32, src3_data.s32);
          data_ready = true;
          break;
        default:
          printf(
              "Execution error: type mismatch (%x) with instruction\natom.CAS "
              "only accepts b32 and b64\n",
              to_type);
          assert(0);
          break;
      }

      break;
    }
      // EXCH
    case ATOMIC_EXCH: {
      switch (to_type) {
        case B32_TYPE:
        case U32_TYPE:
          op_result.u32 = MY_EXCH(data.u32, src2_data.u32);
          data_ready = true;
          break;
        case B64_TYPE:
        case U64_TYPE:
          op_result.u64 = MY_EXCH(data.u64, src2_data.u64);
          data_ready = true;
          break;
        case S32_TYPE:
          op_result.s32 = MY_EXCH(data.s32, src2_data.s32);
          data_ready = true;
          break;
        default:
          printf(
              "Execution error: type mismatch (%x) with instruction\natom.EXCH "
              "only accepts b32\n",
              to_type);
          assert(0);
          break;
      }

      break;
    }
      // ADD
    case ATOMIC_ADD: {
      switch (to_type) {
        case U32_TYPE:
          op_result.u32 = data.u32 + src2_data.u32;
          data_ready = true;
          break;
        case S32_TYPE:
          op_result.s32 = data.s32 + src2_data.s32;
          data_ready = true;
          break;
        case U64_TYPE:
          op_result.u64 = data.u64 + src2_data.u64;
          data_ready = true;
          break;
        case F32_TYPE:
          op_result.f32 = data.f32 + src2_data.f32;
          data_ready = true;
          break;
        default:
          printf(
              "Execution error: type mismatch with instruction\natom.ADD only "
              "accepts u32, s32, u64, and f32\n");
          assert(0);
          break;
      }

      break;
    }
      // INC
    case ATOMIC_INC: {
      switch (to_type) {
        case U32_TYPE:
          op_result.u32 = MY_INC_I(data.u32, src2_data.u32);
          data_ready = true;
          break;
        default:
          printf(
              "Execution error: type mismatch with instruction\natom.INC only "
              "accepts u32 and s32\n");
          assert(0);
          break;
      }

      break;
    }
      // DEC
    case ATOMIC_DEC: {
      switch (to_type) {
        case U32_TYPE:
          op_result.u32 = MY_DEC_I(data.u32, src2_data.u32);
          data_ready = true;
          break;
        default:
          printf(
              "Execution error: type mismatch with instruction\natom.DEC only "
              "accepts u32 and s32\n");
          assert(0);
          break;
      }

      break;
    }
      // MIN
    case ATOMIC_MIN: {
      switch (to_type) {
        case U32_TYPE:
          op_result.u32 = MY_MIN_I(data.u32, src2_data.u32);
          data_ready = true;
          break;
        case U64_TYPE:
          op_result.u64 = MY_MIN_I(data.u64, src2_data.u64);
          data_ready = true;
          break;
        case S32_TYPE:
          op_result.s32 = MY_MIN_I(data.s32, src2_data.s32);
          data_ready = true;
          break;
        case S64_TYPE:
          op_result.s64 = MY_MIN_I(data.s64, src2_data.s64);
          data_ready = true;
          break;
        default:
          printf(
              "Execution error: type mismatch with instruction\natom.MIN only "
              "accepts u32, u64, s32, and s64\n");
          assert(0);
          break;
      }

      break;
    }
      // MAX
    case ATOMIC_MAX: {
      switch (to_type) {
        case U32_TYPE:
          op_result.u32 = MY_MAX_I(data.u32, src2_data.u32);
          data_ready = true;
          break;
        case U64_TYPE:
          op_result.u64 = MY_MAX_I(data.u64, src2_data.u64);
          data_ready = true;
          break;
        case S32_TYPE:
          op_result.s32 = MY_MAX_I(data.s32, src2_data.s32);
          data_ready = true;
          break;
        case S64_TYPE:
          op_result.s64 = MY_MAX_I(data.s64, src2_data.s64);
          data_ready = true;
          break;
        default:
          printf(
              "Execution error: type mismatch with instruction\natom.MAX only "
              "accepts u32, u64, s32, and s64\n");
          assert(0);
          break;
      }

      break;
    }
      // DEFAULT
    default: {
      assert(0);
      break;
    }
  }

  // Write operation result into  memory
  // (i.e. copy src1_data to dst)
  if (data_ready) {
    mem->write(effective_address, size / 8, &op_result.s64, thread, pI);
  } else {
    printf("Execution error: data_ready not set\n");
    assert(0);
  }
}

// atom_impl will now result in a callback being called in mem_ctrl_pop
// (gpu-sim.c)
void atom_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // SYNTAX
  // atom.space.operation.type d, a, b[, c]; (now read in callback)

  // obtain memory space of the operation
  memory_space_t space = pI->get_space();
  normalize_scoped_shared_space(space, pI);

  // get the memory address
  const operand_info &src1 = pI->src1();
  // calculation
  unsigned i_type = pI->get_type();
  ptx_reg_t src1_data;
  src1_data = thread->get_operand_value(src1, src1, i_type, thread, 1);
  addr_t effective_address = src1_data.u64;

  // Same decode as the atom callback / remote ld/st: a generic shared
  // window may belong to a peer CTA. Explicit shared offsets stay 32-bit.
  if (space == undefined_space)
    space = generic_space;
  if (space == shared_space && effective_address < SHARED_GENERIC_START)
    effective_address &= 0x00000000FFFFFFFFULL;
  memory_space *mem = NULL;
  decode_space(space, thread, src1, mem, effective_address);
  (void)mem;
  assert(space == global_space || space == shared_space);

  if (thread->m_dsm_remote) thread->m_dsm_offset = effective_address;
  auto *atom_core = dynamic_cast<shader_core_ctx *>(thread->get_core());
  if (thread->m_dsm_remote) {
    if (!flash_gpgpu_sim::dsm_fabric_enabled(atom_core)) {
      flash_gpgpu_sim::abort_dsm_disabled("atom.add", thread->get_hw_sid(),
                                          effective_address);
    }
    const unsigned atom_op = pI->get_atomic();
    const bool integer_add =
        atom_op == ATOMIC_ADD &&
        (i_type == U32_TYPE || i_type == S32_TYPE || i_type == B32_TYPE ||
         i_type == U64_TYPE || i_type == S64_TYPE || i_type == B64_TYPE);
    if (!integer_add) {
      const char *op_name = "other";
      if (atom_op == ATOMIC_ADD) op_name = "add";
      else if (atom_op == ATOMIC_EXCH) op_name = "exch";
      else if (atom_op == ATOMIC_CAS) op_name = "cas";
      const char *type_name = "other";
      if (i_type == F32_TYPE) type_name = "f32";
      else if (i_type == F64_TYPE) type_name = "f64";
      else if (i_type == B32_TYPE) type_name = "b32";
      else if (i_type == B64_TYPE) type_name = "b64";
      else if (i_type == U32_TYPE || i_type == S32_TYPE) type_name = "32";
      else if (i_type == U64_TYPE || i_type == S64_TYPE) type_name = "64";
      else if (i_type == S16_TYPE || i_type == U16_TYPE) type_name = "16";
      char message[256];
      snprintf(message, sizeof(message),
               "GPGPU-Sim ERROR: remote DSM atomic %s type %s is not "
               "supported (only 32/64-bit integer atom.add).\n",
               op_name, type_name);
      printf("%s", message);
      fprintf(stderr, "%s", message);
      fflush(stdout);
      fflush(stderr);
      if (!flash_gpgpu_sim::observe_cluster_fatal(message)) abort();
      thread->m_last_dram_callback.function = NULL;
      thread->m_last_dram_callback.instruction = NULL;
      return;
    }
    size_t at_size;
    int at_t;
    type_info_key::type_decode(i_type, at_size, at_t);
    const operand_info &src2 = pI->src2();
    ptx_reg_t addend =
        thread->get_operand_value(src2, src2, i_type, thread, 1);
    dsm_note_fabric(thread, pI, flash_gpgpu_sim::dsm_op_kind::atom_add,
                    &addend.s64, at_size / 8);
  }

  thread->m_last_effective_address = effective_address;
  thread->m_last_memory_space = space;
  thread->m_last_dram_callback.function = atom_callback;
  thread->m_last_dram_callback.instruction = pI;
}

std::pair<unsigned, unsigned> ptx_thread_info::cta_barrier_operands(
    const ptx_instruction &inst) {
  const auto &id = inst.dst();
  const unsigned barrier = get_operand_value(id, id, U32_TYPE, this, 1).u32;
  if (inst.get_num_operands() == 1) return {barrier, (unsigned)-1};
  const auto &count = inst.src1();
  return {barrier, get_operand_value(count, count, U32_TYPE, this, 1).u32};
}

void bar_impl(const ptx_instruction *pIin, ptx_thread_info *thread) {
  ptx_instruction *pI = const_cast<ptx_instruction *>(pIin);
  const auto &options = pI->get_options();
  if (std::find(options.begin(), options.end(), CLUSTER_OPTION) !=
      options.end()) {
    thread->m_last_dram_callback.function = bar_callback;
    thread->m_last_dram_callback.instruction = pIin;
    return;
  }
  unsigned bar_op = pI->barrier_op();
  unsigned red_op = pI->get_atomic();
  unsigned ctaid = thread->get_hw_ctaid();

  switch (bar_op) {
    case SYNC_OPTION: {
      const auto [id, count] = thread->cta_barrier_operands(*pI);
      pI->set_bar_id(id);
      pI->set_bar_count(count);
      break;
    }
    case ARRIVE_OPTION: {
      const operand_info &op0 = pI->dst();
      const operand_info &op1 = pI->src1();
      ptx_reg_t op0_data;
      ptx_reg_t op1_data;
      op0_data = thread->get_operand_value(op0, op0, U32_TYPE, thread, 1);
      op1_data = thread->get_operand_value(op1, op1, U32_TYPE, thread, 1);
      pI->set_bar_id(op0_data.u32);
      pI->set_bar_count(op1_data.u32);
      break;
    }
    case RED_OPTION: {
      if (pI->get_num_operands() > 3) {
        const operand_info &op1 = pI->src1();
        const operand_info &op2 = pI->src2();
        const operand_info &op3 = pI->src3();
        ptx_reg_t op1_data;
        ptx_reg_t op2_data;
        ptx_reg_t op3_data;
        op1_data = thread->get_operand_value(op1, op1, U32_TYPE, thread, 1);
        op2_data = thread->get_operand_value(op2, op2, U32_TYPE, thread, 1);
        op3_data = thread->get_operand_value(op3, op3, PRED_TYPE, thread, 1);
        op3_data.u32 = (!(op3_data.pred & 0x0001)) ^ op3.is_neg_pred();
        pI->set_bar_id(op1_data.u32);
        pI->set_bar_count(op2_data.u32);
        switch (red_op) {
          case ATOMIC_POPC:
            thread->popc_reduction(ctaid, op1_data.u32, op3_data.u32);
            break;
          case ATOMIC_AND:
            thread->and_reduction(ctaid, op1_data.u32, op3_data.u32);
            break;
          case ATOMIC_OR:
            thread->or_reduction(ctaid, op1_data.u32, op3_data.u32);
            break;
          default:
            abort();
            break;
        }
      } else {
        const operand_info &op1 = pI->src1();
        const operand_info &op2 = pI->src2();
        ptx_reg_t op1_data;
        ptx_reg_t op2_data;
        op1_data = thread->get_operand_value(op1, op1, U32_TYPE, thread, 1);
        op2_data = thread->get_operand_value(op2, op2, PRED_TYPE, thread, 1);
        op2_data.u32 = (!(op2_data.pred & 0x0001)) ^ op2.is_neg_pred();
        pI->set_bar_id(op1_data.u32);
        pI->set_bar_count(thread->get_ntid().x * thread->get_ntid().y *
                          thread->get_ntid().z);
        switch (red_op) {
          case ATOMIC_POPC:
            thread->popc_reduction(ctaid, op1_data.u32, op2_data.u32);
            break;
          case ATOMIC_AND:
            thread->and_reduction(ctaid, op1_data.u32, op2_data.u32);
            break;
          case ATOMIC_OR:
            thread->or_reduction(ctaid, op1_data.u32, op2_data.u32);
            break;
          default:
            abort();
            break;
        }
      }
      break;
    }
    default:
      abort();
      break;
  }

  thread->m_last_dram_callback.function = bar_callback;
  thread->m_last_dram_callback.instruction = pIin;
}

void mbarrier_impl(const ptx_instruction *pIin, ptx_thread_info *thread) {
  handle_mbarrier_inst(pIin, thread);
}

void tma_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  handle_tma_inst(pI, thread);
}

void tensormap_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  handle_tensormap_inst(pI, thread);
}

void fence_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // fence.sc.* ordering is enforced by the timing memory-barrier path.
  // Proxy/tensormap fences retain their separate timing classification.
}

void griddepcontrol_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  (void)pI;
  (void)thread;
}

void elect_impl(const ptx_instruction *pI, core_t *core, warp_inst_t &inst) {
  handle_elect_inst(pI, core, inst);
}

void ldmatrix_impl(const ptx_instruction *pI, core_t *core, warp_inst_t &inst) {
  handle_ldmatrix_inst(pI, core, inst);
}

void stmatrix_impl(const ptx_instruction *pI, core_t *core, warp_inst_t &inst) {
  handle_stmatrix_inst(pI, core, inst);
}

void tcgen05_alloc_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  flash_gpgpu_sim::handle_tcgen05_alloc_inst(pI, thread);
}

void tcgen05_dealloc_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  flash_gpgpu_sim::handle_tcgen05_dealloc_inst(pI, thread);
}

void tcgen05_relinq_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  flash_gpgpu_sim::handle_tcgen05_relinq_inst(pI, thread);
}

void tcgen05_mma_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  flash_gpgpu_sim::handle_tcgen05_mma_inst(pI, thread);
}

void tcgen05_commit_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  flash_gpgpu_sim::handle_tcgen05_commit_inst(pI, thread);
}

void tcgen05_ld_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  flash_gpgpu_sim::handle_tcgen05_ld_inst(pI, thread);
}

void tcgen05_st_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  flash_gpgpu_sim::handle_tcgen05_st_inst(pI, thread);
}

void tcgen05_wait_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  flash_gpgpu_sim::handle_tcgen05_wait_inst(pI, thread);
}

void tcgen05_cp_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  flash_gpgpu_sim::handle_tcgen05_cp_inst(pI, thread);
}

void tcgen05_shift_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  flash_gpgpu_sim::handle_tcgen05_shift_inst(pI, thread);
}

void tcgen05_fence_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  flash_gpgpu_sim::handle_tcgen05_fence_inst(pI, thread);
}

void cp_async_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const int opcode = pI->get_opcode();
  if (opcode == CP_ASYNC_MBARRIER_ARRIVE_OP) {
    assert(pI->get_num_operands() == 1);
    assert(pI->membar_level() == CTA_OPTION);
    assert(pI->get_type() == B64_TYPE);
    const operand_info &addr_op = pI->operand_lookup(0);
    const uint32_t addr =
        thread->get_operand_value(addr_op, addr_op, U32_TYPE, thread, 0).u32;
    inst_t::mbarrier_info_t info;
    info.bar_id = addr;
    const_cast<ptx_instruction *>(pI)->set_mbarrier_info(
        thread->get_laneid(), info);
    return;
  }

  if (opcode == CP_ASYNC_COMMIT_OP || opcode == CP_ASYNC_WAIT_OP) return;

  for (int opt : pI->get_options()) {
    if (opt == COMMIT_GROUP_OPTION || opt == WAIT_GROUP_OPTION) return;
  }

  const operand_info &dst = pI->dst();
  const operand_info &src = pI->src1();

  addr_t smem_addr =
      thread->get_operand_value(dst, dst, U64_TYPE, thread, 1).u64;
  addr_t gmem_addr =
      thread->get_operand_value(src, dst, U64_TYPE, thread, 1).u64;
  smem_addr &= 0x00000000FFFFFFFFULL;

  unsigned cp_size = 16;
  const operand_info &cp_size_op = pI->src2();
  if (cp_size_op.is_literal()) {
    cp_size = (unsigned)cp_size_op.get_literal_value().u64;
  }
  assert((cp_size == 4 || cp_size == 8 || cp_size == 16) &&
         "cp.async cp-size must be 4, 8, or 16 bytes");

  unsigned source_bytes = cp_size;
  if (const operand_info *source_size_op =
          pI->cp_async_source_control_operand()) {
    bool is_ignore_src = false;
    if (source_size_op->is_reg()) {
      const type_info_key &type =
          source_size_op->get_symbol()->type()->get_key();
      is_ignore_src = type.scalar_type() == PRED_TYPE;
    }

    if (is_ignore_src) {
      const ptx_reg_t value = thread->get_operand_value(
          *source_size_op, *source_size_op, PRED_TYPE, thread, 0);
      // Predicate bit 0 is the inverted zero flag: zero represents true.
      source_bytes = (value.pred & 0x1) ? cp_size : 0;
    } else {
      source_bytes = thread
                         ->get_operand_value(*source_size_op, *source_size_op,
                                             U32_TYPE, thread, 0)
                         .u32;
    }
  }
  if (source_bytes > cp_size) {
    fprintf(stderr,
            "GPGPU-Sim PTX: cp.async source size %u exceeds copy size %u\n",
            source_bytes, cp_size);
    abort();
  }

  memory_space *gmem = thread->get_global_memory();
  memory_space *smem = thread->m_shared_mem;

  unsigned char buf[16] = {0};
  if (source_bytes > 0) gmem->read(gmem_addr, source_bytes, buf);
  smem->write(smem_addr, cp_size, buf, thread, pI);

  thread->m_last_effective_address = gmem_addr;
  thread->m_last_memory_space = global_space;
  thread->m_last_memory_access_size = source_bytes;
}

void bfe_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  unsigned i_type = pI->get_type();
  unsigned msb = (i_type == U32_TYPE || i_type == S32_TYPE) ? 31 : 63;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();
  ptx_reg_t src = thread->get_operand_value(src1, dst, i_type, thread, 1);
  ptx_reg_t b = thread->get_operand_value(src2, dst, i_type, thread, 1);
  ptx_reg_t c = thread->get_operand_value(src3, dst, i_type, thread, 1);
  ptx_reg_t data;
  unsigned pos = b.u32 & 0xFF;
  unsigned len = c.u32 & 0xFF;
  switch (i_type) {
    case U32_TYPE: {
      unsigned mask;
      data.u32 = src.u32 >> pos;
      mask = 0xFFFFFFFF >> (32 - len);
      data.u32 &= mask;
      break;
    }
    case U64_TYPE: {
      unsigned long mask;
      data.u64 = src.u64 >> pos;
      mask = 0xFFFFFFFFFFFFFFFF >> (64 - len);
      data.u64 &= mask;
      break;
    }
    case S32_TYPE: {
      unsigned mask;
      unsigned min = MY_MIN_I(pos + len - 1, msb);
      unsigned sbit = len == 0 ? 0 : (src.s32 >> min) & 0x1;
      data.s32 = src.s32 >> pos;
      if (sbit > 0) {
        mask = 0xFFFFFFFF << len;
        data.s32 |= mask;
      } else {
        mask = 0xFFFFFFFF >> (32 - len);
        data.s32 &= mask;
      }
      break;
    }
    case S64_TYPE: {
      unsigned long mask;
      unsigned min = MY_MIN_I(pos + len - 1, msb);
      unsigned sbit = len == 0 ? 0 : (src.s64 >> min) & 0x1;
      data.s64 = src.s64 >> pos;
      if (sbit > 0) {
        mask = 0xFFFFFFFFFFFFFFFF << len;
        data.s64 |= mask;
      } else {
        mask = 0xFFFFFFFFFFFFFFFF >> (64 - len);
        data.s64 &= mask;
      }
      break;
    }
    default:
      printf("Operand type not supported for BFE instruction.\n");
      abort();
      return;
  }
  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void bfi_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  int i, max;
  ptx_reg_t src1_data, src2_data;
  ptx_reg_t src3_data, src4_data, data;

  const operand_info &dst =
      pI->dst();  // get operand info of sources and destination
  const operand_info &src1 =
      pI->src1();  // use them to determine that they are of type 'register'
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();
  const operand_info &src4 = pI->src4();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);
  src3_data = thread->get_operand_value(src3, dst, i_type, thread, 1);
  src4_data = thread->get_operand_value(src4, dst, i_type, thread, 1);

  switch (i_type) {
    case B32_TYPE:
      max = 32;
      break;
    case B64_TYPE:
      max = 64;
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }
  data = src2_data;
  unsigned pos = src3_data.u32 & 0xFF;
  unsigned len = src4_data.u32 & 0xFF;
  for (i = 0; i < len && pos + i < max; i++) {
    data.u32 = (~((0x00000001) << (pos + i))) & data.u32;
    data.u32 = data.u32 | ((src1_data.u32 & ((0x00000001) << (i))) << (pos));
  }
  thread->set_operand_value(dst, data, i_type, thread, pI);
}
void bfind_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const unsigned i_type = pI->get_type();

  const ptx_reg_t src1_data =
      thread->get_operand_value(src1, dst, i_type, thread, 1);
  const unsigned bits = (i_type == U32_TYPE || i_type == S32_TYPE) ? 32 : 64;
  assert(i_type == U32_TYPE || i_type == S32_TYPE || i_type == U64_TYPE ||
         i_type == S64_TYPE);
  const uint64_t value = bits == 32 ? src1_data.u32 : src1_data.u64;
  const uint32_t d_data = flash_gpgpu_sim::find_non_sign_bit(
      value, bits, i_type == S32_TYPE || i_type == S64_TYPE, false);

  // store d
  thread->set_operand_value(dst, d_data, U32_TYPE, thread, pI);
}

void bra_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &target = pI->dst();
  ptx_reg_t target_pc =
      thread->get_operand_value(target, target, U32_TYPE, thread, 1);

  thread->m_branch_taken = true;
  thread->set_npc(target_pc);
}

void brx_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &target = pI->dst();
  ptx_reg_t target_pc =
      thread->get_operand_value(target, target, U32_TYPE, thread, 1);

  thread->m_branch_taken = true;
  thread->set_npc(target_pc);
}

void break_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &target = thread->pop_breakaddr();
  ptx_reg_t target_pc =
      thread->get_operand_value(target, target, U32_TYPE, thread, 1);

  thread->m_branch_taken = true;
  thread->set_npc(target_pc);
}

void breakaddr_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &target = pI->dst();
  thread->push_breakaddr(target);
  assert(
      pI->has_pred() ==
      false);  // pdom analysis cannot handle if this instruction is predicated
}

void brev_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, data;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);

  unsigned msb;
  switch (i_type) {
    case B32_TYPE:
      msb = 31;
      for (unsigned i = 0; i <= msb; i++) {
        if ((src1_data.u32 & (1 << i))) data.u32 |= 1 << (msb - i);
      }
      break;
    case B64_TYPE:
      msb = 63;
      for (unsigned i = 0; i <= msb; i++) {
        if ((src1_data.u64 & (1 << i))) data.u64 |= 1 << (msb - i);
      }
      break;
    default:
      assert(0);
  }
  thread->set_operand_value(dst, data, i_type, thread, pI);
}
void brkpt_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  inst_not_implemented(pI);
}

unsigned trunc(unsigned num, unsigned precision) {
  int mask = 1, latest_one = -1;
  unsigned data = num;
  for (unsigned j = 0; j < sizeof(unsigned) * 8; j++) {
    int bit = data & mask;
    if (bit == 1) latest_one = j;
    data >>= 1;
  }
  if (latest_one >= precision) {
    num >>= (latest_one - precision + 1);
  }
  return num;
}
void mapping(int thread, int wmma_type, int wmma_layout, int type, int index,
             int stride, int &row, int &col, int &assg_offset) {
  int offset;
  int c_row_offset[] = {0, 8, 0, 8, 4, 12, 4, 12};
  int c_col_offset[] = {0, 0, 8, 8, 0, 0, 8, 8};
  int c_tg_inside_row_offset[] = {0, 1, 0, 1};
  int c_tg_inside_col_offset[] = {0, 0, 2, 2};
  int c_inside_row_offset[] = {0, 0, 2, 2, 0, 0, 2, 2};
  int c_inside_col_offset[] = {0, 1, 0, 1, 4, 5, 4, 5};

  offset = thread_group_offset(thread, wmma_type, wmma_layout, type, stride);

  if (wmma_type == LOAD_A) {
    if (wmma_layout == ROW) {
      offset += index + 8 * ((thread % 16) / 8);
    } else {
      offset += 64 * (index / 4) + index % 4 + 128 * ((thread % 16) / 8);
    }
    offset = (offset / 16) * stride + offset % 16;
    assg_offset = index + 8 * ((thread % 16) / 8);
  } else if (wmma_type == LOAD_B) {
    if (wmma_layout == ROW) {
      offset += 64 * (index / 4) + index % 4 + 128 * ((thread % 16) / 8);
    } else {
      offset += index + 8 * ((thread % 16) / 8);
    }
    offset = (offset / 16) * stride + offset % 16;
    assg_offset = index + 8 * ((thread % 16) / 8);
  } else if (wmma_type == LOAD_C) {
    if (type == F16_TYPE) {
      row = c_row_offset[thread / 4] + thread % 4;
      col = c_col_offset[thread / 4] + index;
    } else {
      row = c_row_offset[thread / 4] + c_tg_inside_row_offset[thread % 4] +
            c_inside_row_offset[index];
      col = c_col_offset[thread / 4] + c_tg_inside_col_offset[thread % 4] +
            c_inside_col_offset[index];
    }
    assg_offset = index;
  }

  if (wmma_type == LOAD_A || wmma_type == LOAD_B) {
    if (wmma_layout == ROW) {
      row = offset / 16;
      col = offset % 16;
    } else {
      col = offset / 16;
      row = offset % 16;
    }
  }
}

void mma_impl(const ptx_instruction *pI, core_t *core, warp_inst_t inst) {
  int i, j, k, thrd;
  int row, col, offset;
  ptx_reg_t matrix_a[16][16];
  ptx_reg_t matrix_b[16][16];
  ptx_reg_t matrix_c[16][16];
  ptx_reg_t matrix_d[16][16];
  ptx_reg_t src_data;
  ptx_thread_info *thread;

  unsigned a_layout = pI->get_wmma_layout(0);
  unsigned b_layout = pI->get_wmma_layout(1);
  unsigned type = pI->get_type();
  unsigned type2 = pI->get_type2();
  int tid;
  const operand_info &dst = pI->operand_lookup(0);

  if (core->get_gpu()->is_functional_sim())
    tid = inst.warp_id_func() * core->get_warp_size();
  else
    tid = inst.warp_id() * core->get_warp_size();
  float temp;
  half temp2;

  for (thrd = 0; thrd < core->get_warp_size(); thrd++) {
    thread = core->get_thread_info()[tid + thrd];
    MMA_TRACE_LANE(core, inst, thrd, { mma_trace.append("lane=%d\n", thrd); });
    for (int operand_num = 1; operand_num <= 3; operand_num++) {
      const operand_info &src_a = pI->operand_lookup(operand_num);
      unsigned nelem = src_a.get_vect_nelem();
      ptx_reg_t v[8];
      thread->get_vector_operand_values(src_a, v, nelem);
      MMA_TRACE_LANE(core, inst, thrd, {
        mma_trace.append("lane=%d operand=%d values: ", thrd, operand_num);
        for (k = 0; k < nelem; k++) {
          mma_trace.append("%llx ", v[k].u64);
        }
        mma_trace.append("\n");
      });
      ptx_reg_t nw_v[16];
      int hex_val;

      if (!((operand_num == 3) && (type2 == F32_TYPE))) {
        for (k = 0; k < 2 * nelem; k++) {
          if (k % 2 == 1)
            hex_val = (v[k / 2].s64 & 0xffff);
          else
            hex_val = ((v[k / 2].s64 & 0xffff0000) >> 16);
          nw_v[k].f16 = *(reinterpret_cast<half *>(hex_val));
        }
      }
      if (!((operand_num == 3) && (type2 == F32_TYPE))) {
        MMA_TRACE_LANE(core, inst, thrd, {
          mma_trace.append("lane=%d operand=%d unpacked: ", thrd, operand_num);
          for (k = 0; k < 2 * nelem; k++) {
            mma_trace.append("%.2f ", static_cast<float>(nw_v[k].f16));
          }
          mma_trace.append("\n");
        });
      } else {
        MMA_TRACE_LANE(core, inst, thrd, {
          mma_trace.append("lane=%d operand=%d unpacked: ", thrd, operand_num);
          for (k = 0; k < 8; k++) {
            mma_trace.append("%.2f ", v[k].f32);
          }
          mma_trace.append("\n");
        });
      }
      switch (operand_num) {
        case 1:  // operand 1
          for (k = 0; k < 8; k++) {
            mapping(thrd, LOAD_A, a_layout, F16_TYPE, k, 16, row, col, offset);
            MMA_TRACE_LANE(core, inst, thrd, {
              mma_trace.append("A:thread=%d,row=%d,col=%d,offset=%d\n", thrd,
                               row, col, offset);
            });
            matrix_a[row][col] = nw_v[offset];
          }
          break;
        case 2:  // operand 2
          for (k = 0; k < 8; k++) {
            mapping(thrd, LOAD_B, b_layout, F16_TYPE, k, 16, row, col, offset);
            MMA_TRACE_LANE(core, inst, thrd, {
              mma_trace.append("B:thread=%d,row=%d,col=%d,offset=%d\n", thrd,
                               row, col, offset);
            });
            matrix_b[row][col] = nw_v[offset];
          }
          break;
        case 3:  // operand 3
          for (k = 0; k < 8; k++) {
            mapping(thrd, LOAD_C, ROW, type2, k, 16, row, col, offset);
            MMA_TRACE_LANE(core, inst, thrd, {
              mma_trace.append("C:thread=%d,row=%d,col=%d,offset=%d\n", thrd,
                               row, col, offset);
            });
            if (type2 != F16_TYPE) {
              matrix_c[row][col] = v[offset];
            } else {
              matrix_c[row][col] = nw_v[offset];
            }
          }
          break;
        default:
          printf("Invalid Operand Index\n");
      }
    }
  }
  MMA_TRACE(core, inst, {
    mma_trace.append("MATRIX_A\n");
    for (i = 0; i < 16; i++) {
      for (j = 0; j < 16; j++) {
        temp = matrix_a[i][j].f16;
        mma_trace.append("%.2f ", temp);
      }
      mma_trace.append("\n");
    }
    mma_trace.append("MATRIX_B\n");
    for (i = 0; i < 16; i++) {
      for (j = 0; j < 16; j++) {
        temp = matrix_b[i][j].f16;
        mma_trace.append("%.2f ", temp);
      }
      mma_trace.append("\n");
    }
    mma_trace.append("MATRIX_C\n");
    for (i = 0; i < 16; i++) {
      for (j = 0; j < 16; j++) {
        if (type2 == F16_TYPE) {
          temp = matrix_c[i][j].f16;
          mma_trace.append("%.2f ", temp);
        } else
          mma_trace.append("%.2f ", matrix_c[i][j].f32);
      }
      mma_trace.append("\n");
    }
  });
  for (i = 0; i < 16; i++) {
    for (j = 0; j < 16; j++) {
      matrix_d[i][j].f16 = 0;
    }
  }

  for (i = 0; i < 16; i++) {
    for (j = 0; j < 16; j++) {
      for (k = 0; k < 16; k++) {
        matrix_d[i][j].f16 =
            matrix_d[i][j].f16 + matrix_a[i][k].f16 * matrix_b[k][j].f16;
      }
      if ((type == F16_TYPE) && (type2 == F16_TYPE))
        matrix_d[i][j].f16 += matrix_c[i][j].f16;
      else if ((type == F32_TYPE) && (type2 == F16_TYPE)) {
        temp2 = matrix_d[i][j].f16 + matrix_c[i][j].f16;
        temp = temp2;
        matrix_d[i][j].f32 = temp;
      } else if ((type == F16_TYPE) && (type2 == F32_TYPE)) {
        temp = matrix_d[i][j].f16;
        temp += matrix_c[i][j].f32;
        matrix_d[i][j].f16 = half(temp);
      } else {
        temp = matrix_d[i][j].f16;
        temp += matrix_c[i][j].f32;
        matrix_d[i][j].f32 = temp;
      }
    }
  }
  MMA_TRACE(core, inst, {
    mma_trace.append("MATRIX_D\n");
    for (i = 0; i < 16; i++) {
      for (j = 0; j < 16; j++) {
        if (type == F16_TYPE) {
          temp = matrix_d[i][j].f16;
          mma_trace.append("%.2f ", temp);
        } else
          mma_trace.append("%.2f ", matrix_d[i][j].f32);
      }
      mma_trace.append("\n");
    }
  });
  for (thrd = 0; thrd < core->get_warp_size(); thrd++) {
    int row_t[8];
    int col_t[8];
    for (k = 0; k < 8; k++) {
      mapping(thrd, LOAD_C, ROW, type, k, 16, row_t[k], col_t[k], offset);
      MMA_TRACE_LANE(core, inst, thrd, {
        mma_trace.append("mma:store:row:%d,col%d\n", row_t[k], col_t[k]);
      });
    }
    thread = core->get_thread_info()[tid + thrd];

    if (type == F32_TYPE) {
      thread->set_wmma_vector_operand_values(
          dst, matrix_d[row_t[0]][col_t[0]], matrix_d[row_t[1]][col_t[1]],
          matrix_d[row_t[2]][col_t[2]], matrix_d[row_t[3]][col_t[3]],
          matrix_d[row_t[4]][col_t[4]], matrix_d[row_t[5]][col_t[5]],
          matrix_d[row_t[6]][col_t[6]], matrix_d[row_t[7]][col_t[7]]);

      MMA_TRACE_LANE(core, inst, thrd, {
        mma_trace.append("thread%d:", thrd);
        for (k = 0; k < 8; k++) {
          mma_trace.append("%.2f ", matrix_d[row_t[k]][col_t[k]].f32);
        }
        mma_trace.append("\n");
      });
    } else if (type == F16_TYPE) {
      MMA_TRACE_LANE(core, inst, thrd, {
        mma_trace.append("thread%d:", thrd);
        for (k = 0; k < 8; k++) {
          temp = matrix_d[row_t[k]][col_t[k]].f16;
          mma_trace.append("%.2f ", temp);
        }
        mma_trace.append("\n");

        mma_trace.append("thread%d:", thrd);
        for (k = 0; k < 8; k++) {
          mma_trace.append("%x ",
                           (unsigned int)matrix_d[row_t[k]][col_t[k]].f16);
        }
        mma_trace.append("\n");
      });
      ptx_reg_t nw_data1, nw_data2, nw_data3, nw_data4;
      nw_data1.s64 = ((matrix_d[row_t[0]][col_t[0]].s64 & 0xffff)) |
                     ((matrix_d[row_t[1]][col_t[1]].s64 & 0xffff) << 16);
      nw_data2.s64 = ((matrix_d[row_t[2]][col_t[2]].s64 & 0xffff)) |
                     ((matrix_d[row_t[3]][col_t[3]].s64 & 0xffff) << 16);
      nw_data3.s64 = ((matrix_d[row_t[4]][col_t[4]].s64 & 0xffff)) |
                     ((matrix_d[row_t[5]][col_t[5]].s64 & 0xffff) << 16);
      nw_data4.s64 = ((matrix_d[row_t[6]][col_t[6]].s64 & 0xffff)) |
                     ((matrix_d[row_t[7]][col_t[7]].s64 & 0xffff) << 16);
      thread->set_vector_operand_values(dst, nw_data1, nw_data2, nw_data3,
                                        nw_data4);
      MMA_TRACE_LANE(core, inst, thrd, {
        mma_trace.append("thread%d=%llx,%llx,%llx,%llx", thrd, nw_data1.s64,
                         nw_data2.s64, nw_data3.s64, nw_data4.s64);
      });

    } else {
      printf("wmma:mma:wrong type\n");
      abort();
    }
  }
}

void call_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  static unsigned call_uid_next = 1;

  const operand_info &target = pI->func_addr();
  assert(target.is_function_address());
  const symbol *func_addr = target.get_symbol();
  function_info *target_func = func_addr->get_pc();
  if (target_func->is_pdom_set()) {
    printf("GPGPU-Sim PTX: PDOM analysis already done for %s \n",
           target_func->get_name().c_str());
  } else {
    printf("GPGPU-Sim PTX: finding reconvergence points for \'%s\'...\n",
           target_func->get_name().c_str());
    /*
     * Some of the instructions like printf() gives the gpgpusim the wrong
     * impression that it is a function call. As printf() doesnt have a body
     * like functions do, doing pdom analysis for printf() causes a crash.
     */
    if (target_func->get_function_size() > 0) target_func->do_pdom();
    target_func->set_pdom();
  }

  // check that number of args and return match function requirements
  if (pI->has_return() ^ target_func->has_return()) {
    printf(
        "GPGPU-Sim PTX: Execution error - mismatch in number of return values "
        "between\n"
        "               call instruction and function declaration\n");
    abort();
  }
  unsigned n_return = target_func->has_return();
  unsigned n_args = target_func->num_args();
  unsigned n_operands = pI->get_num_operands();

  if (n_operands != (n_return + 1 + n_args)) {
    printf(
        "GPGPU-Sim PTX: Execution error - mismatch in number of arguements "
        "between\n"
        "               call instruction and function declaration\n");
    abort();
  }

  // handle intrinsic functions
  std::string fname = target_func->get_name();
  if (fname == "vprintf") {
    gpgpusim_cuda_vprintf(pI, thread, target_func);
    return;
  }
#if (CUDART_VERSION >= 5000)
  // Jin: handle device runtime apis for CDP
  else if (fname == "cudaGetParameterBufferV2") {
    target_func->gpgpu_ctx->device_runtime->gpgpusim_cuda_getParameterBufferV2(
        pI, thread, target_func);
    return;
  } else if (fname == "cudaLaunchDeviceV2") {
    target_func->gpgpu_ctx->device_runtime->gpgpusim_cuda_launchDeviceV2(
        pI, thread, target_func);
    return;
  } else if (fname == "cudaStreamCreateWithFlags") {
    target_func->gpgpu_ctx->device_runtime->gpgpusim_cuda_streamCreateWithFlags(
        pI, thread, target_func);
    return;
  }
#endif

  // read source arguements into register specified in declaration of function
  arg_buffer_list_t arg_values;
  copy_args_into_buffer_list(pI, thread, target_func, arg_values);

  // record local for return value (we only support a single return value)
  const symbol *return_var_src = NULL;
  const symbol *return_var_dst = NULL;
  if (target_func->has_return()) {
    return_var_dst = pI->dst().get_symbol();
    return_var_src = target_func->get_return_var();
  }

  gpgpu_sim *gpu = thread->get_gpu();
  unsigned callee_pc = 0, callee_rpc = 0;
  if (gpu->simd_model() == POST_DOMINATOR) {
    thread->get_core()->get_pdom_stack_top_info(thread->get_hw_wid(),
                                                &callee_pc, &callee_rpc);
    assert(callee_pc == thread->get_pc());
  }

  thread->callstack_push(callee_pc + pI->inst_size(), callee_rpc,
                         return_var_src, return_var_dst, call_uid_next++);

  copy_buffer_list_into_frame(thread, arg_values);

  thread->set_npc(target_func);
}

// Ptxplus version of call instruction. Jumps to a label not a different Kernel.
void callp_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  static unsigned call_uid_next = 1;

  const operand_info &target = pI->dst();
  ptx_reg_t target_pc =
      thread->get_operand_value(target, target, U32_TYPE, thread, 1);

  const symbol *return_var_src = NULL;
  const symbol *return_var_dst = NULL;

  gpgpu_sim *gpu = thread->get_gpu();
  unsigned callee_pc = 0, callee_rpc = 0;
  if (gpu->simd_model() == POST_DOMINATOR) {
    thread->get_core()->get_pdom_stack_top_info(thread->get_hw_wid(),
                                                &callee_pc, &callee_rpc);
    assert(callee_pc == thread->get_pc());
  }

  thread->callstack_push_plus(callee_pc + pI->inst_size(), callee_rpc,
                              return_var_src, return_var_dst, call_uid_next++);
  thread->set_npc(target_pc);
}

void clz_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);

  int max;
  unsigned long long mask;
  d.u64 = 0;

  switch (i_type) {
    case B32_TYPE:
      max = 32;
      mask = 0x80000000;
      break;
    case B64_TYPE:
      max = 64;
      mask = 0x8000000000000000;
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  while ((d.u32 < max) && ((a.u64 & mask) == 0)) {
    d.u32++;
    a.u64 = a.u64 << 1;
  }

  thread->set_operand_value(dst, d, B32_TYPE, thread, pI);
}

void cnot_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, b, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);

  switch (i_type) {
    case PRED_TYPE:
      d.pred = ((a.pred & 0x0001) == 0) ? 1 : 0;
      break;
    case B16_TYPE:
      d.u16 = (a.u16 == 0) ? 1 : 0;
      break;
    case B32_TYPE:
      d.u32 = (a.u32 == 0) ? 1 : 0;
      break;
    case B64_TYPE:
      d.u64 = (a.u64 == 0) ? 1 : 0;
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void cos_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);

  switch (i_type) {
    case F32_TYPE:
      d.f32 = cos(a.f32);
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

ptx_reg_t chop(ptx_reg_t x, unsigned from_width, unsigned to_width, int to_sign,
               int rounding_mode, int saturation_mode) {
  switch (to_width) {
    case 8:
      x.mask_and(0, 0xFF);
      break;
    case 16:
      x.mask_and(0, 0xFFFF);
      break;
    case 32:
      x.mask_and(0, 0xFFFFFFFF);
      break;
    case 64:
      break;
    default:
      assert(0);
  }
  return x;
}

ptx_reg_t sext(ptx_reg_t x, unsigned from_width, unsigned to_width, int to_sign,
               int rounding_mode, int saturation_mode) {
  x = chop(x, 0, from_width, 0, rounding_mode, saturation_mode);
  switch (from_width) {
    case 8:
      if (x.get_bit(7)) x.mask_or(0xFFFFFFFF, 0xFFFFFF00);
      break;
    case 16:
      if (x.get_bit(15)) x.mask_or(0xFFFFFFFF, 0xFFFF0000);
      break;
    case 32:
      if (x.get_bit(31)) x.mask_or(0xFFFFFFFF, 0x00000000);
      break;
    case 64:
      break;
    default:
      assert(0);
  }
  return x;
}

// sign extend depending on the destination register size - hack to get
// SobelFilter working in CUDA 4.2
ptx_reg_t sexd(ptx_reg_t x, unsigned from_width, unsigned to_width, int to_sign,
               int rounding_mode, int saturation_mode) {
  x = chop(x, 0, from_width, 0, rounding_mode, saturation_mode);
  switch (to_width) {
    case 8:
      if (x.get_bit(7)) x.mask_or(0xFFFFFFFF, 0xFFFFFF00);
      break;
    case 16:
      if (x.get_bit(15)) x.mask_or(0xFFFFFFFF, 0xFFFF0000);
      break;
    case 32:
      if (x.get_bit(31)) x.mask_or(0xFFFFFFFF, 0x00000000);
      break;
    case 64:
      break;
    default:
      assert(0);
  }
  return x;
}

ptx_reg_t zext(ptx_reg_t x, unsigned from_width, unsigned to_width, int to_sign,
               int rounding_mode, int saturation_mode) {
  return chop(x, 0, from_width, 0, rounding_mode, saturation_mode);
}

int saturatei(int a, int max, int min) {
  if (a > max)
    a = max;
  else if (a < min)
    a = min;
  return a;
}

unsigned int saturatei(unsigned int a, unsigned int max) {
  if (a > max) a = max;
  return a;
}

ptx_reg_t f2x(ptx_reg_t x, unsigned from_width, unsigned to_width, int to_sign,
              int rounding_mode, int saturation_mode) {
  half mytemp;
  half_float::half tmp_h;

  enum cudaRoundMode mode = cudaRoundZero;
  switch (rounding_mode) {
    case RZI_OPTION:
      mode = cudaRoundZero;
      break;
    case RNI_OPTION:
      mode = cudaRoundNearest;
      break;
    case RMI_OPTION:
      mode = cudaRoundMinInf;
      break;
    case RPI_OPTION:
      mode = cudaRoundPosInf;
      break;
    default:
      break;
  }

  ptx_reg_t y;
  if (to_sign == 1) {  // convert to 64-bit number first?
    int tmp = cuda_math::float2int(x.f32, mode);
    if ((x.u32 & 0x7f800000) == 0) tmp = 0;  // round denorm. FP to 0
    if (saturation_mode && to_width < 32) {
      tmp = saturatei(tmp, (1 << to_width) - 1, -(1 << to_width));
    }
    switch (to_width) {
      case 8:
        y.s8 = (char)tmp;
        break;
      case 16:
        y.s16 = (short)tmp;
        break;
      case 32:
        y.s32 = (int)tmp;
        break;
      case 64:
        y.s64 = (long long)tmp;
        break;
      default:
        assert(0);
        break;
    }
  } else if (to_sign == 0) {
    unsigned int tmp = cuda_math::float2uint(x.f32, mode);
    if ((x.u32 & 0x7f800000) == 0) tmp = 0;  // round denorm. FP to 0
    if (saturation_mode && to_width < 32) {
      tmp = saturatei(tmp, (1 << to_width) - 1);
    }
    switch (to_width) {
      case 8:
        y.u8 = (unsigned char)tmp;
        break;
      case 16:
        y.u16 = (unsigned short)tmp;
        break;
      case 32:
        y.u32 = (unsigned int)tmp;
        break;
      case 64:
        y.u64 = (unsigned long long)tmp;
        break;
      default:
        assert(0);
        break;
    }
  } else {
    switch (to_width) {
      case 16:
        y.f16 = half_float::half_cast<half,
                                      std::numeric_limits<float>::round_style>(
            x.f32);  // mytemp;
        break;
      case 32:
        y.f32 = float(x.f16);
        break;  // handled by f2f
      case 64:
        y.f64 = x.f32;
        break;
      default:
        assert(0);
        break;
    }
  }
  return y;
}

double saturated2i(double a, double max, double min) {
  if (a > max)
    a = max;
  else if (a < min)
    a = min;
  return a;
}

ptx_reg_t d2x(ptx_reg_t x, unsigned from_width, unsigned to_width, int to_sign,
              int rounding_mode, int saturation_mode) {
  assert(from_width == 64);

  double tmp;
  switch (rounding_mode) {
    case RZI_OPTION:
      tmp = trunc(x.f64);
      break;
    case RNI_OPTION:
      tmp = nearbyint(x.f64);
      break;
    case RMI_OPTION:
      tmp = floor(x.f64);
      break;
    case RPI_OPTION:
      tmp = ceil(x.f64);
      break;
    default:
      tmp = x.f64;
      break;
  }

  ptx_reg_t y;
  if (to_sign == 1) {
    tmp = saturated2i(tmp, ((1 << (to_width - 1)) - 1), (1 << (to_width - 1)));
    switch (to_width) {
      case 8:
        y.s8 = (char)tmp;
        break;
      case 16:
        y.s16 = (short)tmp;
        break;
      case 32:
        y.s32 = (int)tmp;
        break;
      case 64:
        y.s64 = (long long)tmp;
        break;
      default:
        assert(0);
        break;
    }
  } else if (to_sign == 0) {
    tmp = saturated2i(tmp, ((1 << (to_width - 1)) - 1), 0);
    switch (to_width) {
      case 8:
        y.u8 = (unsigned char)tmp;
        break;
      case 16:
        y.u16 = (unsigned short)tmp;
        break;
      case 32:
        y.u32 = (unsigned int)tmp;
        break;
      case 64:
        y.u64 = (unsigned long long)tmp;
        break;
      default:
        assert(0);
        break;
    }
  } else {
    switch (to_width) {
      case 16:
        assert(0);
        break;
      case 32:
        y.f32 = x.f64;
        break;
      case 64:
        y.f64 = x.f64;  // should be handled by d2d
        break;
      default:
        assert(0);
        break;
    }
  }
  return y;
}

ptx_reg_t s2f(ptx_reg_t x, unsigned from_width, unsigned to_width, int to_sign,
              int rounding_mode, int saturation_mode) {
  ptx_reg_t y;

  if (from_width < 64) {  // 32-bit conversion
    y = sext(x, from_width, 32, 0, rounding_mode, saturation_mode);

    switch (to_width) {
      case 16:
        assert(0);
        break;
      case 32:
        switch (rounding_mode) {
          case RZ_OPTION:
            y.f32 = cuda_math::__int2float_rz(y.s32);
            break;
          case RN_OPTION:
            y.f32 = cuda_math::__int2float_rn(y.s32);
            break;
          case RM_OPTION:
            y.f32 = cuda_math::__int2float_rd(y.s32);
            break;
          case RP_OPTION:
            y.f32 = cuda_math::__int2float_ru(y.s32);
            break;
          default:
            break;
        }
        break;
      case 64:
        y.f64 = y.s32;
        break;  // no rounding needed
      default:
        assert(0);
        break;
    }
  } else {
    switch (to_width) {
      case 16:
        assert(0);
        break;
      case 32:
        switch (rounding_mode) {
          case RZ_OPTION:
            y.f32 = cuda_math::__ll2float_rz(y.s64);
            break;
          case RN_OPTION:
            y.f32 = cuda_math::__ll2float_rn(y.s64);
            break;
          case RM_OPTION:
            y.f32 = cuda_math::__ll2float_rd(y.s64);
            break;
          case RP_OPTION:
            y.f32 = cuda_math::__ll2float_ru(y.s64);
            break;
          default:
            break;
        }
        break;
      case 64:
        y.f64 = y.s64;
        break;  // no internal implementation found
      default:
        assert(0);
        break;
    }
  }

  // saturating an integer to 1 or 0?
  return y;
}

ptx_reg_t u2f(ptx_reg_t x, unsigned from_width, unsigned to_width, int to_sign,
              int rounding_mode, int saturation_mode) {
  ptx_reg_t y;

  if (from_width < 64) {  // 32-bit conversion
    y = zext(x, from_width, 32, 0, rounding_mode, saturation_mode);

    switch (to_width) {
      case 16:
        assert(0);
        break;
      case 32:
        switch (rounding_mode) {
          case RZ_OPTION:
            y.f32 = cuda_math::__uint2float_rz(y.u32);
            break;
          case RN_OPTION:
            y.f32 = cuda_math::__uint2float_rn(y.u32);
            break;
          case RM_OPTION:
            y.f32 = cuda_math::__uint2float_rd(y.u32);
            break;
          case RP_OPTION:
            y.f32 = cuda_math::__uint2float_ru(y.u32);
            break;
          default:
            break;
        }
        break;
      case 64:
        y.f64 = y.u32;
        break;  // no rounding needed
      default:
        assert(0);
        break;
    }
  } else {
    switch (to_width) {
      case 16:
        assert(0);
        break;
      case 32:
        switch (rounding_mode) {
          case RZ_OPTION:
            y.f32 = cuda_math::__ull2float_rn(y.u64);
            break;
          case RN_OPTION:
            y.f32 = cuda_math::__ull2float_rn(y.u64);
            break;
          case RM_OPTION:
            y.f32 = cuda_math::__ull2float_rn(y.u64);
            break;
          case RP_OPTION:
            y.f32 = cuda_math::__ull2float_rn(y.u64);
            break;
          default:
            break;
        }
        break;
      case 64:
        y.f64 = y.u64;
        break;  // no internal implementation found
      default:
        assert(0);
        break;
    }
  }

  // saturating an integer to 1 or 0?
  return y;
}

ptx_reg_t f2f(ptx_reg_t x, unsigned from_width, unsigned to_width, int to_sign,
              int rounding_mode, int saturation_mode) {
  ptx_reg_t y;
  if (from_width == 16) {
    half_float::detail::uint16 val = x.u16;
    y.f32 = half_float::detail::half2float<float>(val);
  } else {
    switch (rounding_mode) {
      case RZI_OPTION:
        y.f32 = truncf(x.f32);
        break;
      case RNI_OPTION:
#if CUDART_VERSION >= 3000
        y.f32 = nearbyintf(x.f32);
#else
        y.f32 = cuda_math::__internal_nearbyintf(x.f32);
#endif
        break;
      case RMI_OPTION:
        if ((x.u32 & 0x7f800000) == 0) {
          y.u32 = x.u32 & 0x80000000;  // round denorm. FP to 0, keeping sign
        } else {
          y.f32 = floorf(x.f32);
        }
        break;
      case RPI_OPTION:
        if ((x.u32 & 0x7f800000) == 0) {
          y.u32 = x.u32 & 0x80000000;  // round denorm. FP to 0, keeping sign
        } else {
          y.f32 = ceilf(x.f32);
        }
        break;
      default:
        if ((x.u32 & 0x7f800000) == 0) {
          y.u32 = x.u32 & 0x80000000;  // round denorm. FP to 0, keeping sign
        } else {
          y.f32 = x.f32;
        }
        break;
    }
#if CUDART_VERSION >= 3000
    if (isnanf(y.f32))
#else
    if (cuda_math::__cuda___isnanf(y.f32))
#endif
    {
      y.u32 = 0x7fffffff;
    } else if (saturation_mode) {
      y.f32 = cuda_math::__saturatef(y.f32);
    }
  }

  return y;
}

ptx_reg_t d2d(ptx_reg_t x, unsigned from_width, unsigned to_width, int to_sign,
              int rounding_mode, int saturation_mode) {
  ptx_reg_t y;
  switch (rounding_mode) {
    case RZI_OPTION:
      y.f64 = trunc(x.f64);
      break;
    case RNI_OPTION:
#if CUDART_VERSION >= 3000
      y.f64 = nearbyint(x.f64);
#else
      y.f64 = cuda_math::__internal_nearbyintf(x.f64);
#endif
      break;
    case RMI_OPTION:
      y.f64 = floor(x.f64);
      break;
    case RPI_OPTION:
      y.f64 = ceil(x.f64);
      break;
    default:
      y.f64 = x.f64;
      break;
  }
  if (std::isnan(y.f64)) {
    y.u64 = 0xfff8000000000000ull;
  } else if (saturation_mode) {
    y.f64 = cuda_math::__saturatef(y.f64);
  }
  return y;
}

ptx_reg_t (*g_cvt_fn[11][11])(ptx_reg_t x, unsigned from_width,
                              unsigned to_width, int to_sign, int rounding_mode,
                              int saturation_mode) = {
    {NULL, sext, sext, sext, NULL, sext, sext, sext, s2f, s2f, s2f},
    {chop, NULL, sext, sext, chop, NULL, sext, sext, s2f, s2f, s2f},
    {chop, sexd, NULL, sext, chop, chop, NULL, sext, s2f, s2f, s2f},
    {chop, chop, chop, NULL, chop, chop, chop, NULL, s2f, s2f, s2f},
    {NULL, zext, zext, zext, NULL, zext, zext, zext, u2f, u2f, u2f},
    {chop, NULL, zext, zext, chop, NULL, zext, zext, u2f, u2f, u2f},
    {chop, chop, NULL, zext, chop, chop, NULL, zext, u2f, u2f, u2f},
    {chop, chop, chop, NULL, chop, chop, chop, NULL, u2f, u2f, u2f},
    {f2x, f2x, f2x, f2x, f2x, f2x, f2x, f2x, NULL, f2f, f2x},
    {f2x, f2x, f2x, f2x, f2x, f2x, f2x, f2x, f2x, f2f, f2x},
    {d2x, d2x, d2x, d2x, d2x, d2x, d2x, d2x, d2x, d2x, d2d}};

void ptx_round(ptx_reg_t &data, int rounding_mode, int type) {
  if (rounding_mode == RN_OPTION) {
    return;
  }
  switch (rounding_mode) {
    case RZI_OPTION:
      switch (type) {
        case S8_TYPE:
        case S16_TYPE:
        case S32_TYPE:
        case S64_TYPE:
        case U8_TYPE:
        case U16_TYPE:
        case U32_TYPE:
        case U64_TYPE:
          printf("Trying to round an integer??\n");
          assert(0);
          break;
        case F16_TYPE:
          data.f16 = truncf(data.f16);
          break;  // assert(0); break;
        case F32_TYPE:
          data.f32 = truncf(data.f32);
          break;
        case F64_TYPE:
        case FF64_TYPE:
          if (data.f64 < 0)
            data.f64 = ceil(data.f64);  // negative
          else
            data.f64 = floor(data.f64);  // positive
          break;
        default:
          assert(0);
          break;
      }
      break;
    case RNI_OPTION:
      switch (type) {
        case S8_TYPE:
        case S16_TYPE:
        case S32_TYPE:
        case S64_TYPE:
        case U8_TYPE:
        case U16_TYPE:
        case U32_TYPE:
        case U64_TYPE:
          printf("Trying to round an integer??\n");
          assert(0);
          break;
        case F16_TYPE:  // assert(0); break;
#if CUDART_VERSION >= 3000
          data.f16 = nearbyintf(data.f16);
#else
          data.f16 = cuda_math::__cuda_nearbyintf(data.f16);
#endif
          break;
        case F32_TYPE:
#if CUDART_VERSION >= 3000
          data.f32 = nearbyintf(data.f32);
#else
          data.f32 = cuda_math::__cuda_nearbyintf(data.f32);
#endif
          break;
        case F64_TYPE:
        case FF64_TYPE:
          data.f64 = round(data.f64);
          break;
        default:
          assert(0);
          break;
      }
      break;
    case RMI_OPTION:
      switch (type) {
        case S8_TYPE:
        case S16_TYPE:
        case S32_TYPE:
        case S64_TYPE:
        case U8_TYPE:
        case U16_TYPE:
        case U32_TYPE:
        case U64_TYPE:
          printf("Trying to round an integer??\n");
          assert(0);
          break;
        case F16_TYPE:
          data.f16 = floorf(data.f16);
          break;  // assert(0); break;
        case F32_TYPE:
          data.f32 = floorf(data.f32);
          break;
        case F64_TYPE:
        case FF64_TYPE:
          data.f64 = floor(data.f64);
          break;
        default:
          assert(0);
          break;
      }
      break;
    case RPI_OPTION:
      switch (type) {
        case S8_TYPE:
        case S16_TYPE:
        case S32_TYPE:
        case S64_TYPE:
        case U8_TYPE:
        case U16_TYPE:
        case U32_TYPE:
        case U64_TYPE:
          printf("Trying to round an integer??\n");
          assert(0);
          break;
        case F16_TYPE:
          data.f16 = ceilf(data.f16);
          break;  // assert(0); break;
        case F32_TYPE:
          data.f32 = ceilf(data.f32);
          break;
        case F64_TYPE:
        case FF64_TYPE:
          data.f64 = ceil(data.f64);
          break;
        default:
          assert(0);
          break;
      }
      break;
    default:
      break;
  }

  if (type == F32_TYPE) {
#if CUDART_VERSION >= 3000
    if (isnanf(data.f32))
#else
    if (cuda_math::__cuda___isnanf(data.f32))
#endif
    {
      data.u32 = 0x7fffffff;
    }
  }
  if ((type == F64_TYPE) || (type == FF64_TYPE)) {
    if (std::isnan(data.f64)) {
      data.u64 = 0xfff8000000000000ull;
    }
  }
}

void ptx_saturate(ptx_reg_t &data, int saturation_mode, int type) {
  if (!saturation_mode) {
    return;
  }
  switch (type) {
    case S8_TYPE:
    case S16_TYPE:
    case S32_TYPE:
    case S64_TYPE:
    case U8_TYPE:
    case U16_TYPE:
    case U32_TYPE:
    case U64_TYPE:
      printf("Trying to clamp an integer to 1??\n");
      assert(0);
      break;
    case F16_TYPE:                           // assert(0); break;
      if (data.f16 > 1.0f) data.f16 = 1.0f;  // negative
      if (data.f16 < 0.0f) data.f16 = 0.0f;  // positive
      break;
    case F32_TYPE:
      if (data.f32 > 1.0f) data.f32 = 1.0f;  // negative
      if (data.f32 < 0.0f) data.f32 = 0.0f;  // positive
      break;
    case F64_TYPE:
    case FF64_TYPE:
      if (data.f64 > 1.0f) data.f64 = 1.0f;  // negative
      if (data.f64 < 0.0f) data.f64 = 0.0f;  // positive
      break;
    default:
      assert(0);
      break;
  }
}

void cvt_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  unsigned to_type = pI->get_type();
  unsigned from_type = pI->get_type2();
  unsigned rounding_mode = pI->rounding_mode();
  unsigned saturation_mode = pI->saturation_mode();


  int to_sign, from_sign;
  size_t from_width, to_width;
  unsigned src_fmt =
      type_info_key::type_decode(from_type, from_width, from_sign);
  unsigned dst_fmt = type_info_key::type_decode(to_type, to_width, to_sign);

  // Special handling for cvt.f16x2.f32: convert two f32 sources to one f16x2 destination
  if (to_type == F16X2_TYPE && from_type == F32_TYPE) {

    // Get both source operands
    assert(pI->get_num_operands() >= 3 &&
          "cvt.rn.f16x2.f32 requires 3 operands (dst, src1, src2).");
    const std::vector<operand_info> &operands = pI->get_operands();
    const operand_info &src2 = operands[2];  // dst=0, src1=1, src2=2
    ptx_reg_t src1_data = thread->get_operand_value(src1, dst, from_type, thread, 1);
    ptx_reg_t src2_data = thread->get_operand_value(src2, dst, from_type, thread, 1);


    // Convert each f32 to f16 using the specified rounding mode
    half_float::detail::uint16 f16_low, f16_high;
    switch (rounding_mode) {
      case RZI_OPTION:
        f16_low = half_float::detail::float2half<std::round_toward_zero>(src2_data.f32);
        f16_high = half_float::detail::float2half<std::round_toward_zero>(src1_data.f32);
        break;
      case RMI_OPTION:
        f16_low = half_float::detail::float2half<std::round_toward_neg_infinity>(src2_data.f32);
        f16_high = half_float::detail::float2half<std::round_toward_neg_infinity>(src1_data.f32);
        break;
      case RPI_OPTION:
        f16_low = half_float::detail::float2half<std::round_toward_infinity>(src2_data.f32);
        f16_high = half_float::detail::float2half<std::round_toward_infinity>(src1_data.f32);
        break;
      case RNI_OPTION:
      case RN_OPTION:
      default:
        f16_low = half_float::detail::float2half<std::round_to_nearest>(src2_data.f32);
        f16_high = half_float::detail::float2half<std::round_to_nearest>(src1_data.f32);
        break;
    }

    // Pack two f16 values into one 32-bit register
    // Low 16 bits: second f16 (from src2)
    // High 16 bits: first f16 (from src1)
    ptx_reg_t result;
    result.u32 = (static_cast<uint32_t>(f16_high) << 16) | static_cast<uint32_t>(f16_low);

    thread->set_operand_value(dst, result, to_type, thread, pI);
    return;
  }

  // Abort for other unimplemented conversions involving F16X2_TYPE
  if (to_type == F16X2_TYPE || from_type == F16X2_TYPE) {
    printf("GPGPU-Sim PTX: ERROR ** Unsupported cvt conversion involving f16x2\n");
    printf("  Instruction: %s\n", pI->to_string().c_str());
    printf("  From type: %s, To type: %s\n",
           decode_token(from_type), decode_token(to_type));
    printf("  Only cvt.f16x2.f32 is currently supported\n");
    abort();
  }

  ptx_reg_t data = thread->get_operand_value(src1, dst, from_type, thread, 1);

  if (pI->is_neg()) {
    switch (from_type) {
      // Default to f32 for now, need to add support for others
      case S8_TYPE:
      case U8_TYPE:
      case B8_TYPE:
        data.s8 = -data.s8;
        break;
      case S16_TYPE:
      case U16_TYPE:
      case B16_TYPE:
        data.s16 = -data.s16;
        break;
      case S32_TYPE:
      case U32_TYPE:
      case B32_TYPE:
        data.s32 = -data.s32;
        break;
      case S64_TYPE:
      case U64_TYPE:
      case B64_TYPE:
        data.s64 = -data.s64;
        break;
      case F16_TYPE:
        data.f16 = -data.f16;
        break;
      case F32_TYPE:
        data.f32 = -data.f32;
        break;
      case F64_TYPE:
      case FF64_TYPE:
        data.f64 = -data.f64;
        break;
      default:
        assert(0);
    }
  }

  if (g_cvt_fn[src_fmt][dst_fmt] != NULL) {
    ptx_reg_t result = g_cvt_fn[src_fmt][dst_fmt](
        data, from_width, to_width, to_sign, rounding_mode, saturation_mode);
    data = result;
  }


  thread->set_operand_value(dst, data, to_type, thread, pI);
}

void cvta_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  memory_space_t space = pI->get_space();
  bool to_non_generic = pI->is_to();

  unsigned i_type = pI->get_type();
  ptx_reg_t from_addr = thread->get_operand_value(src1, dst, i_type, thread, 1);
  addr_t from_addr_hw = (addr_t)from_addr.u64;
  addr_t to_addr_hw = 0;
  unsigned smid = thread->get_hw_sid();
  unsigned hwtid = thread->get_hw_tid();

  if (to_non_generic) {
    switch (space.get_type()) {
      case shared_space: {
        unsigned owner_smid = 0;
        addr_t offset = 0;
        if (flash_gpgpu_sim::decode_shared_generic(from_addr_hw, &owner_smid,
                                                   &offset)) {
          // PTX shared addresses are opaque values.  Keep the owner SM in the
          // high part of that value so a mapa-produced peer address survives
          // cvta.to.shared and can be decoded by ld/st.shared::cluster.
          to_addr_hw = owner_smid == smid
                           ? offset
                           : (owner_smid + 1) * SHARED_MEM_SIZE_MAX + offset;
        } else {
          to_addr_hw = generic_to_shared(smid, from_addr_hw);
        }
        break;
      }
      case local_space:
        to_addr_hw = generic_to_local(smid, hwtid, from_addr_hw);
        break;
      case global_space:
        to_addr_hw = generic_to_global(from_addr_hw);
        break;
      case param_space_unclassified:
      case param_space_kernel:
        to_addr_hw = from_addr_hw;
        break;
      default:
        abort();
    }
  } else {
    switch (space.get_type()) {
      case shared_space:
        to_addr_hw = shared_to_generic(smid, from_addr_hw);
        break;
      case local_space:
        to_addr_hw = local_to_generic(smid, hwtid, from_addr_hw) +
                     thread->get_local_mem_stack_pointer();
        break;  // add stack ptr here so that it can be passed as a pointer at
                // function call
      case global_space:
        to_addr_hw = global_to_generic(from_addr_hw);
        break;
      case param_space_unclassified:
      case param_space_kernel:
        to_addr_hw = from_addr_hw;
        break;
      default:
        abort();
    }
  }

  ptx_reg_t to_addr;
  to_addr.u64 = to_addr_hw;
  thread->set_reg(dst.get_symbol(), to_addr);
  GPPRINTF_INST_EXEC(PTX_INST_EXEC,
                      "cvta_impl: from_addr 0x%llx to_addr 0x%llx inst %s\n",
                      from_addr.u64, to_addr.u64, pI->to_string().c_str());
}

void div_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();

  ptx_reg_t src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  ptx_reg_t src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);

  switch (i_type) {
    case S8_TYPE:
      data.s8 = src1_data.s8 / src2_data.s8;
      break;
    case S16_TYPE:
      data.s16 = src1_data.s16 / src2_data.s16;
      break;
    case S32_TYPE:
      data.s32 = src1_data.s32 / src2_data.s32;
      break;
    case S64_TYPE:
      data.s64 = src1_data.s64 / src2_data.s64;
      break;
    case U8_TYPE:
      data.u8 = src1_data.u8 / src2_data.u8;
      break;
    case U16_TYPE:
      data.u16 = src1_data.u16 / src2_data.u16;
      break;
    case U32_TYPE:
      data.u32 = src1_data.u32 / src2_data.u32;
      break;
    case U64_TYPE:
      data.u64 = src1_data.u64 / src2_data.u64;
      break;
    case B8_TYPE:
      data.u8 = src1_data.u8 / src2_data.u8;
      break;
    case B16_TYPE:
      data.u16 = src1_data.u16 / src2_data.u16;
      break;
    case B32_TYPE:
      data.u32 = src1_data.u32 / src2_data.u32;
      break;
    case B64_TYPE:
      data.u64 = src1_data.u64 / src2_data.u64;
      break;
    case F16_TYPE:
      data.f16 = src1_data.f16 / src2_data.f16;
      break;  // assert(0); break;
    case F32_TYPE:
      data.f32 = src1_data.f32 / src2_data.f32;
      break;
    case F64_TYPE:
    case FF64_TYPE:
      data.f64 = src1_data.f64 / src2_data.f64;
      break;
    default:
      assert(0);
      break;
  }
  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void dp4a_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  printf("DP4A instruction not implemented yet");
  assert(0);
}

void ex2_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();

  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);

  switch (i_type) {
    case F32_TYPE:
      data.f32 = cuda_math::__powf(2.0, src1_data.f32);
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void exit_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  thread->set_done();
  thread->exitCore();
  thread->registerExit();
}

void mad_def(const ptx_instruction *pI, ptx_thread_info *thread,
             bool use_carry = false);

void fma_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const auto types = pI->get_scalar_type();
  const unsigned type = pI->get_type();
  if (types.size() == 1 && (type == F32_TYPE || type == F32X2_TYPE)) {
    bool ftz = false;
    for (int option : pI->get_options()) ftz |= option == FTZ_OPTION;
    const auto flush = [ftz](float value) {
      return ftz && std::fpclassify(value) == FP_SUBNORMAL
                 ? std::copysign(0.0f, value) : value;
    };
    const auto a = thread->get_operand_value(pI->src1(), pI->dst(), type, thread, 1);
    const auto b = thread->get_operand_value(pI->src2(), pI->dst(), type, thread, 1);
    const auto c = thread->get_operand_value(pI->src3(), pI->dst(), type, thread, 1);
    const unsigned mode = pI->rounding_mode();
    const int rounding = mode == RZ_OPTION ? FE_TOWARDZERO :
        mode == RM_OPTION ? FE_DOWNWARD : mode == RP_OPTION ? FE_UPWARD : FE_TONEAREST;
    const auto evaluate = [&](float x, float y, float z) {
      return flush(flash_gpgpu_sim::rounded_f32_fma(
          flush(x), flush(y), flush(z), rounding, pI->saturation_mode()));
    };
    ptx_reg_t result;
    if (type == F32_TYPE) {
      result.f32 = evaluate(a.f32, b.f32, c.f32);
    } else {
      result.u64 = 0;
      for (unsigned shift : {0u, 32u}) {
        ptx_reg_t x, y, z, lane;
        x.u32 = static_cast<uint32_t>(a.u64 >> shift);
        y.u32 = static_cast<uint32_t>(b.u64 >> shift);
        z.u32 = static_cast<uint32_t>(c.u64 >> shift);
        lane.f32 = evaluate(x.f32, y.f32, z.f32);
        result.u64 |= static_cast<uint64_t>(lane.u32) << shift;
      }
    }
    thread->set_operand_value(pI->dst(), result, type, thread, pI);
    return;
  }

  mad_def(pI, thread);
}

void isspacep_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a;
  bool t = false;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  memory_space_t space = pI->get_space();

  a = thread->get_reg(src1.get_symbol());
  addr_t addr = (addr_t)a.u64;
  unsigned smid = thread->get_hw_sid();
  unsigned hwtid = thread->get_hw_tid();

  switch (space.get_type()) {
    case shared_space:
      t = isspace_shared(smid, addr);
    case local_space:
      t = isspace_local(smid, hwtid, addr);
    case global_space:
      t = isspace_global(addr);
    default:
      abort();
  }

  ptx_reg_t p;
  p.pred = t ? 1 : 0;

  thread->set_reg(dst.get_symbol(), p);
}

namespace {

// A latched dead-owner access must not touch the issuer CTA's smem. The
// latch stays set for the kernel, so only this instruction uses the sink.
struct dsm_refused_mem : memory_space {
  void write(mem_addr_t, size_t, const void *, ptx_thread_info *,
             const ptx_instruction *) override {}
  void write_only(mem_addr_t, mem_addr_t, size_t, const void *) override {}
  void read(mem_addr_t, size_t length, void *data) const override {
    if (data && length) memset(data, 0, length);
  }
  void print(const char *, FILE *) const override {}
  void set_watch(addr_t, unsigned) override {}
};

memory_space *dsm_refused_space() {
  static dsm_refused_mem space;
  return &space;
}

}  // namespace

void decode_space(memory_space_t &space, ptx_thread_info *thread,
                  const operand_info &op, memory_space *&mem, addr_t &addr) {
  unsigned smid = thread->get_hw_sid();
  unsigned hwtid = thread->get_hw_tid();
  // Each decode starts local; remote generic shared sets this again below.
  thread->m_dsm_remote = false;

  if (space == param_space_unclassified) {
    // need to op to determine whether it refers to a kernel param or local
    // param
    const symbol *s = op.get_symbol();
    const type_info *t = s->type();
    type_info_key ti = t->get_key();
    if (ti.is_param_kernel())
      space = param_space_kernel;
    else if (ti.is_param_local()) {
      space = param_space_local;
    }
    // mov r1, param-label
    else if (ti.is_reg()) {
      space = param_space_kernel;
    } else {
      printf("GPGPU-Sim PTX: ERROR ** cannot resolve .param space for '%s'\n",
             s->name().c_str());
      abort();
    }
  }
  switch (space.get_type()) {
    case global_space:
      mem = thread->get_global_memory();
      break;
    case param_space_local:
    case local_space:
      mem = thread->m_local_mem;
      addr += thread->get_local_mem_stack_pointer();
      break;
    case tex_space:
      mem = thread->get_tex_memory();
      break;
    case surf_space:
      mem = thread->get_surf_memory();
      break;
    case param_space_kernel:
      mem = thread->get_param_memory();
      break;
    case shared_space: {
      // Explicit shared offsets are 32-bit. Compact cluster addresses
      // (mapa) also fit in 32 bits; bits above that are carry garbage.
      if (addr < SHARED_GENERIC_START)
        addr &= 0x00000000FFFFFFFFULL;
      const bool mapped_cluster_address = addr >= SHARED_MEM_SIZE_MAX;
      const unsigned owner_smid = mapped_cluster_address
                                      ? addr / SHARED_MEM_SIZE_MAX - 1
                                      : smid;
      const addr_t offset = addr % SHARED_MEM_SIZE_MAX;
      if (owner_smid == smid) {
        mem = thread->m_shared_mem;
        addr = offset;
        break;
      }
      auto *core = dynamic_cast<shader_core_ctx *>(thread->get_core());
      flash_gpgpu_sim::tb_cluster_target_t tgt;
      if (!core || !flash_gpgpu_sim::resolve_tb_cluster_owner_sm(
                       core, thread->get_hw_ctaid(), owner_smid, &tgt)) {
        flash_gpgpu_sim::abort_tb_cluster_dead_owner(
            owner_smid, thread->get_hw_sid(), thread->get_hw_ctaid(), addr);
        if (flash_gpgpu_sim::cluster_fatal_latched()) {
          mem = dsm_refused_space();
          addr = 0;
          break;
        }
      }
      mem = tgt.smem;
      addr = offset;
      thread->m_dsm_remote = true;
      thread->m_dsm_owner_smid = owner_smid;
      thread->m_dsm_dst_cid = tgt.local_sm;
      thread->m_dsm_dst_hw_cta = tgt.cta_slot;
      thread->m_dsm_offset = offset;
      break;
    }
    case sstarr_space:
      mem = thread->m_sstarr_mem;
      break;
    case const_space:
      mem = thread->get_global_memory();
      break;
    case generic_space:
      if (thread->get_ptx_version().ver() >= 2.0) {
        // convert generic address to memory space address
        space = whichspace(addr);
        switch (space.get_type()) {
          case global_space:
            mem = thread->get_global_memory();
            addr = generic_to_global(addr);
            break;
          case local_space:
            mem = thread->m_local_mem;
            addr = generic_to_local(smid, hwtid, addr);
            break;
          case shared_space: {
            // Local or remote (DSM via mapa) shared window.
            thread->m_dsm_remote = false;
            unsigned owner_smid = smid;
            addr_t offset = 0;
            if (flash_gpgpu_sim::decode_shared_generic(addr, &owner_smid,
                                                      &offset)) {
              if (owner_smid == smid) {
                mem = thread->m_shared_mem;
                addr = offset;
              } else {
                mem = nullptr;
                auto *core =
                    dynamic_cast<shader_core_ctx *>(thread->get_core());
                flash_gpgpu_sim::tb_cluster_target_t tgt;
                if (!core ||
                    !flash_gpgpu_sim::resolve_tb_cluster_owner_sm(
                        core, thread->get_hw_ctaid(), owner_smid, &tgt)) {
                  flash_gpgpu_sim::abort_tb_cluster_dead_owner(
                      owner_smid, thread->get_hw_sid(), thread->get_hw_ctaid(),
                      addr);
                  if (flash_gpgpu_sim::cluster_fatal_latched()) {
                    mem = dsm_refused_space();
                    addr = 0;
                    break;
                  }
                }
                mem = tgt.smem;
                thread->m_dsm_remote = true;
                thread->m_dsm_owner_smid = owner_smid;
                thread->m_dsm_dst_cid = tgt.local_sm;
                thread->m_dsm_dst_hw_cta = tgt.cta_slot;
                thread->m_dsm_offset = offset;
                addr = offset;
              }
            } else {
              mem = thread->m_shared_mem;
              addr = generic_to_shared(smid, addr);
            }
            break;
          }
          default:
            abort();
        }
      } else {
        abort();
      }
      break;
    case param_space_unclassified:
    case undefined_space:
    default:
      abort();
  }
}

void ld_exec(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned type = pI->get_type();

  ptx_reg_t src1_data = thread->get_operand_value(src1, dst, type, thread, 1);
  ptx_reg_t data;
  memory_space_t space = pI->get_space();
  normalize_scoped_shared_space(space, pI);
  unsigned vector_spec = pI->get_vector();

  memory_space *mem = NULL;
  // CRITICAL: Use 64-bit address (u64) instead of 32-bit (u32)
  // With GLOBAL_HEAP_START=0xC00000000 and modern GPUs (e.g., RTX 5090 with
  // 170 SMs), generic addresses can exceed 32-bit range. Using u32 here would
  // truncate addresses and cause incorrect memory accesses.
  addr_t addr = src1_data.u64;

  decode_space(space, thread, src1, mem, addr);

  size_t size;
  int t;
  data.u64 = 0;
  type_info_key::type_decode(type, size, t);
  unsigned nbytes = (unsigned)(size / 8);
  if (vector_spec == V2_TYPE) nbytes *= 2;
  else if (vector_spec == V3_TYPE) nbytes *= 3;
  else if (vector_spec == V4_TYPE) nbytes *= 4;
  else if (vector_spec == V8_TYPE) nbytes *= 8;
  if (dsm_note_fabric(thread, pI, flash_gpgpu_sim::dsm_op_kind::load, nullptr,
                      nbytes)) {
    thread->m_last_effective_address = addr;
    thread->m_last_memory_space = space;
    return;
  }
  if (thread->m_dsm_remote)
    flash_gpgpu_sim::abort_dsm_disabled("load", thread->get_hw_sid(), addr);
  if (!vector_spec) {
    mem->read(addr, size / 8, &data.s64);
    if (type == S8_TYPE || type == S16_TYPE || type == S32_TYPE)
      sign_extend(data, size, dst);
    thread->set_operand_value(dst, data, type, thread, pI);

    if (type == F32_TYPE) {
      GPPRINTF_INST_EXEC(
          PTX_INST_EXEC, "ld: space %p type %s addr %llx val %.3f inst %s\n",
          mem, decode_token(type), (unsigned long long)addr, data.f32, pI->to_string().c_str());
    } else {
      GPPRINTF_INST_EXEC(
          PTX_INST_EXEC, "ld: space %p type %s addr %llx val %llu inst %s\n",
          mem, decode_token(type), (unsigned long long)addr, data.u64, pI->to_string().c_str());
    }

  } else {
    unsigned vector_width = 0;
    if (vector_spec == V2_TYPE) vector_width = 2;
    if (vector_spec == V3_TYPE) vector_width = 3;
    if (vector_spec == V4_TYPE) vector_width = 4;
    if (vector_spec == V8_TYPE) vector_width = 8;
    assert(vector_width == dst.get_vect_nelem());

    ptx_reg_t values[8] = {};
    const size_t element_bytes = size / 8;
    for (unsigned i = 0; i < vector_width; ++i) {
      if (dst.vector_element_is_sink(i)) continue;
      mem->read(addr + i * element_bytes, element_bytes, &values[i].s64);
    }
    thread->set_vector_operand_values(dst, values, vector_width);
  }
  thread->m_last_effective_address = addr;
  thread->m_last_memory_space = space;
}

void ld_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ld_exec(pI, thread);
}
void ldu_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ld_exec(pI, thread);
}

void mma_st_impl(const ptx_instruction *pI, core_t *core, warp_inst_t &inst) {
  size_t size;
  unsigned smid;
  int t;
  int thrd, k;
  ptx_thread_info *thread;

  const operand_info &src = pI->operand_lookup(1);
  const operand_info &src1 = pI->operand_lookup(0);
  const operand_info &src2 = pI->operand_lookup(2);
  int tid;
  unsigned type = pI->get_type();
  unsigned wmma_type = pI->get_wmma_type();
  unsigned wmma_layout = pI->get_wmma_layout(0);
  int stride;

  if (core->get_gpu()->is_functional_sim())
    tid = inst.warp_id_func() * core->get_warp_size();
  else
    tid = inst.warp_id() * core->get_warp_size();

  _memory_op_t insn_memory_op =
      pI->has_memory_read() ? memory_load : memory_store;
  for (thrd = 0; thrd < core->get_warp_size(); thrd++) {
    thread = core->get_thread_info()[tid + thrd];
    ptx_reg_t addr_reg = thread->get_operand_value(src1, src, type, thread, 1);
    ptx_reg_t src2_data = thread->get_operand_value(src2, src, type, thread, 1);
    const operand_info &src_a = pI->operand_lookup(1);
    unsigned nelem = src_a.get_vect_nelem();
    ptx_reg_t *v = new ptx_reg_t[8];
    thread->get_vector_operand_values(src_a, v, nelem);
    stride = src2_data.u32;

    memory_space_t space = pI->get_space();

    memory_space *mem = NULL;
    // CRITICAL: Use 64-bit address (u64) for MMA store operations
    // MMA instructions can access shared memory with generic addressing, and
    // with large SM counts (e.g., 170 SMs), the generic address window exceeds
    // 32-bit.
    addr_t addr = addr_reg.u64;

    new_addr_type mem_txn_addr[MAX_ACCESSES_PER_INSN_PER_THREAD];
    int num_mem_txn = 0;

    smid = thread->get_hw_sid();
    if (whichspace(addr) == shared_space) {
      addr = generic_to_shared(smid, addr);
      space = shared_space;
    }
    decode_space(space, thread, src1, mem, addr);

    type_info_key::type_decode(type, size, t);
    MMA_TRACE_LANE(core, inst, thrd, {
      mma_trace.append("mma_st: thrd=%d, addr=%x, fp(size=%zu), stride=%d\n",
                       thrd, addr_reg.u32, size, src2_data.u32);
    });
    addr_t new_addr =
        addr + thread_group_offset(thrd, wmma_type, wmma_layout, type, stride) *
                   size / 8;
    addr_t push_addr;

    ptx_reg_t nw_v[8];
    for (k = 0; k < 8; k++) {
      if (k % 2 == 0)
        nw_v[k].s64 = (v[k / 2].s64 & 0xffff);
      else
        nw_v[k].s64 = ((v[k / 2].s64 & 0xffff0000) >> 16);
    }

    for (k = 0; k < 8; k++) {
      if (type == F32_TYPE) {
        push_addr = new_addr + 4 * acc_float_offset(k, wmma_layout, stride);
        mem->write(push_addr, size / 8, &v[k].s64, thread, pI);
        mem_txn_addr[num_mem_txn++] = push_addr;

        MMA_TRACE_LANE(core, inst, thrd, {
          mma_trace.append(
              "wmma:store:thread%d=%llx,%llx,%llx,%llx,%llx,%llx,%llx,%llx\n",
              thrd, v[0].s64, v[1].s64, v[2].s64, v[3].s64, v[4].s64, v[5].s64,
              v[6].s64, v[7].s64);
          float temp;
          int l;
          mma_trace.append("thread=%d:", thrd);
          for (l = 0; l < 8; l++) {
            temp = v[l].f32;
            mma_trace.append("%.2f", temp);
          }
          mma_trace.append("\n");
        });
      } else if (type == F16_TYPE) {
        if (wmma_layout == ROW) {
          push_addr = new_addr + k * 2;
          mem->write(push_addr, size / 8, &nw_v[k].s64, thread, pI);
          if (k % 2 == 0) mem_txn_addr[num_mem_txn++] = push_addr;
        } else if (wmma_layout == COL) {
          push_addr = new_addr + k * 2 * stride;
          mem->write(push_addr, size / 8, &nw_v[k].s64, thread, pI);
          mem_txn_addr[num_mem_txn++] = push_addr;
        }

        MMA_TRACE_LANE(core, inst, thrd, {
          mma_trace.append(
              "wmma:store:thread%d=%llx,%llx,%llx,%llx,%llx,%llx,%llx,%llx\n",
              thrd, nw_v[0].s64, nw_v[1].s64, nw_v[2].s64, nw_v[3].s64,
              nw_v[4].s64, nw_v[5].s64, nw_v[6].s64, nw_v[7].s64);
        });
      }
    }

    delete[] v;
    inst.space = space;
    inst.set_addr(thrd, (new_addr_type *)mem_txn_addr, num_mem_txn);

    if ((type == F16_TYPE) &&
        (wmma_layout == COL))  // check the profiling xls for details
      inst.data_size = 2;      // 2 byte transaction
    else
      inst.data_size = 4;  // 4 byte transaction

    assert(inst.memory_op == insn_memory_op);
  }
}

void mma_ld_impl(const ptx_instruction *pI, core_t *core, warp_inst_t &inst) {
  size_t size;
  int t, i;
  unsigned smid;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned type = pI->get_type();
  unsigned wmma_type = pI->get_wmma_type();
  unsigned wmma_layout = pI->get_wmma_layout(0);
  int tid;
  int thrd, stride;
  ptx_thread_info *thread;

  if (core->get_gpu()->is_functional_sim())
    tid = inst.warp_id_func() * core->get_warp_size();
  else
    tid = inst.warp_id() * core->get_warp_size();

  _memory_op_t insn_memory_op =
      pI->has_memory_read() ? memory_load : memory_store;

  for (thrd = 0; thrd < core->get_warp_size(); thrd++) {
    thread = core->get_thread_info()[tid + thrd];
    ptx_reg_t src1_data =
        thread->get_operand_value(src1, dst, U32_TYPE, thread, 1);
    ptx_reg_t src2_data =
        thread->get_operand_value(src2, dst, U32_TYPE, thread, 1);
    stride = src2_data.u32;
    memory_space_t space = pI->get_space();

    memory_space *mem = NULL;
    // CRITICAL: Use 64-bit address (u64) for MMA load operations
    // MMA instructions can access shared memory with generic addressing, and
    // with large SM counts (e.g., 170 SMs), the generic address window exceeds
    // 32-bit.
    addr_t addr = src1_data.u64;
    smid = thread->get_hw_sid();
    if (whichspace(addr) == shared_space) {
      addr = generic_to_shared(smid, addr);
      space = shared_space;
    }

    decode_space(space, thread, src1, mem, addr);
    type_info_key::type_decode(type, size, t);

    ptx_reg_t data[16];
    MMA_TRACE_LANE(core, inst, thrd, {
      mma_trace.append("mma_ld: thrd=%d,addr=%x, fpsize=%zu, stride=%d\n", thrd,
                       src1_data.u32, size, src2_data.u32);
    });

    addr_t new_addr =
        addr + thread_group_offset(thrd, wmma_type, wmma_layout, type, stride) *
                   size / 8;
    addr_t fetch_addr;
    new_addr_type mem_txn_addr[MAX_ACCESSES_PER_INSN_PER_THREAD];
    int num_mem_txn = 0;

    if (wmma_type == LOAD_A) {
      for (i = 0; i < 16; i++) {
        if (wmma_layout == ROW) {
          fetch_addr = new_addr + 2 * i;
          mem->read(fetch_addr, size / 8, &data[i].s64);
        } else if (wmma_layout == COL) {
          fetch_addr = new_addr + 2 * (i % 4) + 2 * stride * 4 * (i / 4);
          mem->read(fetch_addr, size / 8, &data[i].s64);
        } else {
          printf("mma_ld:wrong_layout_type\n");
          abort();
        }
        if (i % 2 == 0) mem_txn_addr[num_mem_txn++] = fetch_addr;
      }
    } else if (wmma_type == LOAD_B) {
      for (i = 0; i < 16; i++) {
        if (wmma_layout == COL) {
          fetch_addr = new_addr + 2 * i;
          mem->read(fetch_addr, size / 8, &data[i].s64);
        } else if (wmma_layout == ROW) {
          fetch_addr = new_addr + 2 * (i % 4) + 2 * stride * 4 * (i / 4);
          mem->read(fetch_addr, size / 8, &data[i].s64);
        } else {
          printf("mma_ld:wrong_layout_type\n");
          abort();
        }
        if (i % 2 == 0) mem_txn_addr[num_mem_txn++] = fetch_addr;
      }
    } else if (wmma_type == LOAD_C) {
      for (i = 0; i < 8; i++) {
        if (type == F16_TYPE) {
          if (wmma_layout == ROW) {
            fetch_addr = new_addr + 2 * i;
            mem->read(fetch_addr, size / 8, &data[i].s64);
            if (i % 2 == 0) mem_txn_addr[num_mem_txn++] = fetch_addr;
          } else if (wmma_layout == COL) {
            fetch_addr = new_addr + 2 * stride * i;
            mem->read(fetch_addr, size / 8, &data[i].s64);
            mem_txn_addr[num_mem_txn++] = fetch_addr;
          } else {
            printf("mma_ld:wrong_type\n");
            abort();
          }
        } else if (type == F32_TYPE) {
          fetch_addr = new_addr + 4 * acc_float_offset(i, wmma_layout, stride);
          mem->read(fetch_addr, size / 8, &data[i].s64);
          mem_txn_addr[num_mem_txn++] = fetch_addr;
        } else {
          printf("wrong type");
          abort();
        }
      }
    } else {
      printf("wrong wmma type\n");
      ;
      abort();
    }
    // generate timing memory request
    inst.space = space;
    inst.set_addr(thrd, (new_addr_type *)mem_txn_addr, num_mem_txn);

    if ((wmma_type == LOAD_C) && (type == F16_TYPE) &&
        (wmma_layout == COL))  // memory address is scattered, check the
                               // profiling xls for more detail.
      inst.data_size = 2;      // 2 byte transaction
    else
      inst.data_size = 4;  // 4 byte transaction
    assert(inst.memory_op == insn_memory_op);

    MMA_TRACE_LANE(core, inst, thrd, {
      if (type == F16_TYPE) {
        mma_trace.append("\nmma_ld:thread%d= ", thrd);
        for (i = 0; i < 16; i++) {
          mma_trace.append("%llx ", data[i].u64);
        }
        mma_trace.append("\n");

        mma_trace.append("\nmma_ld:thread%d= ", thrd);
        float temp;
        for (i = 0; i < 16; i++) {
          temp = data[i].f16;
          mma_trace.append("%.2f ", temp);
        }
        mma_trace.append("\n");
      } else {
        mma_trace.append("\nmma_ld:thread%d= ", thrd);
        for (i = 0; i < 8; i++) {
          mma_trace.append("%.2f ", data[i].f32);
        }
        mma_trace.append("\n");
        mma_trace.append("\nmma_ld:thread%d= ", thrd);
        for (i = 0; i < 8; i++) {
          mma_trace.append("%llx ", data[i].u64);
        }
        mma_trace.append("\n");
      }
    });

    if ((wmma_type == LOAD_C) && (type == F32_TYPE)) {
      thread->set_wmma_vector_operand_values(dst, data[0], data[1], data[2],
                                             data[3], data[4], data[5], data[6],
                                             data[7]);
    } else {
      ptx_reg_t nw_data[8];
      int num_reg;

      if (wmma_type == LOAD_C)
        num_reg = 4;
      else
        num_reg = 8;

      for (i = 0; i < num_reg; i++) {
        nw_data[i].s64 = ((data[2 * i].s64 & 0xffff) << 16) |
                         ((data[2 * i + 1].s64 & 0xffff));
      }

      if (wmma_type == LOAD_C)
        thread->set_vector_operand_values(dst, nw_data[0], nw_data[1],
                                          nw_data[2], nw_data[3]);
      else
        thread->set_wmma_vector_operand_values(
            dst, nw_data[0], nw_data[1], nw_data[2], nw_data[3], nw_data[4],
            nw_data[5], nw_data[6], nw_data[7]);
      MMA_TRACE_LANE(core, inst, thrd, {
        mma_trace.append(
            "mma_ld:data[0].s64=%llx,data[1].s64=%llx,new_data[0].s64=%llx\n",
            data[0].u64, data[1].u64, nw_data[0].u64);
        mma_trace.append(
            "mma_ld:data[2].s64=%llx,data[3].s64=%llx,new_data[1].s64=%llx\n",
            data[2].u64, data[3].u64, nw_data[1].u64);
        mma_trace.append(
            "mma_ld:data[4].s64=%llx,data[5].s64=%llx,new_data[2].s64=%llx\n",
            data[4].u64, data[5].u64, nw_data[2].u64);
        mma_trace.append(
            "mma_ld:data[6].s64=%llx,data[7].s64=%llx,new_data[3].s64=%llx\n",
            data[6].u64, data[7].u64, nw_data[3].u64);
        if (wmma_type != LOAD_C) {
          mma_trace.append(
              "mma_ld:data[8].s64=%llx,data[9].s64=%llx,new_data[4].s64=%llx\n",
              data[8].u64, data[9].u64, nw_data[4].s64);
          mma_trace.append(
              "mma_ld:data[10].s64=%llx,data[11].s64=%llx,new_data[5].s64=%"
              "llx\n",
              data[10].u64, data[11].u64, nw_data[5].u64);
          mma_trace.append(
              "mma_ld:data[12].s64=%llx,data[13].s64=%llx,new_data[6].s64=%"
              "llx\n",
              data[12].u64, data[13].u64, nw_data[6].u64);
          mma_trace.append(
              "mma_ld:data[14].s64=%llx,data[15].s64=%llx,new_data[7].s64=%"
              "llx\n",
              data[14].u64, data[15].u64, nw_data[7].u64);
        }
      });
    }

  }
}

void lg2_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();

  a = thread->get_operand_value(src1, dst, i_type, thread, 1);

  switch (i_type) {
    case F32_TYPE:
      d.f32 = log(a.f32) / log(2);
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void mad24_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();
  ptx_reg_t d, t;

  unsigned i_type = pI->get_type();
  ptx_reg_t a = thread->get_operand_value(src1, dst, i_type, thread, 1);
  ptx_reg_t b = thread->get_operand_value(src2, dst, i_type, thread, 1);
  ptx_reg_t c = thread->get_operand_value(src3, dst, i_type, thread, 1);

  unsigned sat_mode = pI->saturation_mode();

  assert(!pI->is_wide());

  switch (i_type) {
    case S32_TYPE:
      t.s64 = a.s32 * b.s32;
      if (pI->is_hi()) {
        d.s64 = (t.s64 >> 16) + c.s32;
        if (sat_mode) {
          if (d.s64 > (int)0x7FFFFFFF)
            d.s64 = (int)0x7FFFFFFF;
          else if (d.s64 < (int)0x80000000)
            d.s64 = (int)0x80000000;
        }
      } else if (pI->is_lo())
        d.s64 = t.s32 + c.s32;
      else
        assert(0);
      break;
    case U32_TYPE:
      t.u64 = a.u32 * b.u32;
      if (pI->is_hi())
        d.u64 = (t.u64 >> 16) + c.u32;
      else if (pI->is_lo())
        d.u64 = t.u32 + c.u32;
      else
        assert(0);
      break;
    default:
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void mad_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // PTX defines mad.f32 as fma.f32 for SM20+ targets. Keep the legacy,
  // integer and other-type paths separate.
  if (pI->get_scalar_type().size() == 1 && pI->get_type() == F32_TYPE &&
      thread->get_ptx_version().target() >= 20) {
    fma_impl(pI, thread);
    return;
  }
  mad_def(pI, thread, false);
}

void madp_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  mad_def(pI, thread, true);
}

void madc_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  mad_def(pI, thread, true);
}

void mapa_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // mapa{.shared::cluster}.type d, a, b
  // Map shared address `a` into the CTA of cluster rank `b`.
  // Destination is a generic shared address in the target SM's window so
  // subsequent ld/st.generic can resolve remote DSM.
  // If no active CTA has the requested rank, abort (do not alias local smem).
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  unsigned i_type = pI->get_type();

  ptx_reg_t a = thread->get_operand_value(src1, dst, i_type, thread, 1);
  ptx_reg_t b = thread->get_operand_value(src2, dst, U32_TYPE, thread, 1);
  const unsigned target_rank = b.u32;
  const unsigned local_smid = thread->get_hw_sid();

  // Resolve local shared offset from operand a.
  addr_t local_offset = 0;
  addr_t a_addr = (i_type == U64_TYPE || i_type == B64_TYPE) ? a.u64 : a.u32;
  unsigned owner = 0;
  addr_t off = 0;
  if (flash_gpgpu_sim::decode_shared_generic(a_addr, &owner, &off) &&
      owner == local_smid) {
    local_offset = off;
  } else if (a_addr < SHARED_MEM_SIZE_MAX) {
    // Shared-relative address (mapa.shared::cluster.u32 form).
    local_offset = a_addr;
  } else {
    // Treat as local shared offset truncated (legacy).
    local_offset = a_addr & (SHARED_MEM_SIZE_MAX - 1);
  }

  auto *core = dynamic_cast<shader_core_ctx *>(thread->get_core());
  flash_gpgpu_sim::tb_cluster_target_t tgt;
  unsigned found_sid = local_smid;
  if (!flash_gpgpu_sim::resolve_tb_cluster_rank(
          core, thread->get_hw_ctaid(), target_rank, &tgt)) {
    flash_gpgpu_sim::abort_tb_cluster_dead_rank(target_rank, local_smid,
                                               thread->get_hw_ctaid());
    if (flash_gpgpu_sim::cluster_fatal_latched()) {
      ptx_reg_t result;
      result.u64 = 0;
      thread->set_operand_value(dst, result, i_type, thread, pI);
      return;
    }
  }
  found_sid = tgt.sm_id;

  ptx_reg_t result;
  if (i_type == U32_TYPE || i_type == B32_TYPE) {
    // Use the same compact owner/offset encoding as cvta.to.shared, not a
    // truncated generic pointer whose owner bits live above bit 31.
    result.u64 = (static_cast<uint64_t>(found_sid) + 1) *
                     SHARED_MEM_SIZE_MAX + local_offset;
    assert(result.u64 <= UINT32_MAX);
  } else {
    result.u64 = shared_to_generic(found_sid, local_offset);
  }
  thread->set_operand_value(dst, result, i_type, thread, pI);
}

void mad_def(const ptx_instruction *pI, ptx_thread_info *thread,
             bool use_carry) {
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();
  ptx_reg_t d, t;

  int carry = 0;
  int overflow = 0;

  unsigned i_type = pI->get_type();
  unsigned mul_type = i_type;
  const std::list<int> scalar_type = pI->get_scalar_type();
  if (pI->get_opcode() == FMA_OP && scalar_type.size() == 2) {
    mul_type = scalar_type.back();
  }

  ptx_reg_t a = thread->get_operand_value(src1, dst, mul_type, thread, 1);
  ptx_reg_t b = thread->get_operand_value(src2, dst, mul_type, thread, 1);
  ptx_reg_t c = thread->get_operand_value(src3, dst, i_type, thread, 1);

  // take the carry bit, it should be the 4th operand
  ptx_reg_t carry_bit;
  carry_bit.u64 = 0;
  if (use_carry) {
    const operand_info &carry = pI->operand_lookup(4);
    carry_bit = thread->get_operand_value(carry, dst, PRED_TYPE, thread, 0);
    carry_bit.pred &= 0x4;
    carry_bit.pred >>= 2;
  }

  unsigned rounding_mode = pI->rounding_mode();

  switch (i_type) {
    case S16_TYPE:
      t.s32 = a.s16 * b.s16;
      if (pI->is_wide())
        d.s32 = t.s32 + c.s32 + carry_bit.pred;
      else if (pI->is_hi())
        d.s16 = (t.s32 >> 16) + c.s16 + carry_bit.pred;
      else if (pI->is_lo())
        d.s16 = t.s16 + c.s16 + carry_bit.pred;
      else
        assert(0);
      carry =
          ((long long int)(t.s32 + c.s32 + carry_bit.pred) & 0x100000000) >> 32;
      break;
    case S32_TYPE:
      t.s64 = a.s32 * b.s32;
      if (pI->is_wide())
        d.s64 = t.s64 + c.s64 + carry_bit.pred;
      else if (pI->is_hi())
        d.s32 = (t.s64 >> 32) + c.s32 + carry_bit.pred;
      else if (pI->is_lo())
        d.s32 = t.s32 + c.s32 + carry_bit.pred;
      else
        assert(0);
      break;
    case S64_TYPE:
      t.s64 = a.s64 * b.s64;
      assert(!pI->is_wide());
      assert(!pI->is_hi());
      assert(use_carry == false);
      if (pI->is_lo())
        d.s64 = t.s64 + c.s64 + carry_bit.pred;
      else
        assert(0);
      break;
    case U16_TYPE:
      t.u32 = a.u16 * b.u16;
      if (pI->is_wide())
        d.u32 = t.u32 + c.u32 + carry_bit.pred;
      else if (pI->is_hi())
        d.u16 = (t.u32 + c.u16 + carry_bit.pred) >> 16;
      else if (pI->is_lo())
        d.u16 = t.u16 + c.u16 + carry_bit.pred;
      else
        assert(0);
      carry = ((long long int)((long long int)t.u32 + c.u32 + carry_bit.pred) &
               0x100000000) >>
              32;
      break;
    case U32_TYPE:
      t.u64 = a.u32 * b.u32;
      if (pI->is_wide())
        d.u64 = t.u64 + c.u64 + carry_bit.pred;
      else if (pI->is_hi())
        d.u32 = (t.u64 + c.u32 + carry_bit.pred) >> 32;
      else if (pI->is_lo())
        d.u32 = t.u32 + c.u32 + carry_bit.pred;
      else
        assert(0);
      break;
    case U64_TYPE:
      t.u64 = a.u64 * b.u64;
      assert(!pI->is_wide());
      assert(!pI->is_hi());
      assert(use_carry == false);
      if (pI->is_lo())
        d.u64 = t.u64 + c.u64 + carry_bit.pred;
      else
        assert(0);
      break;
    case F16_TYPE: {
      assert(use_carry == false);
      int orig_rm = fegetround();
      switch (rounding_mode) {
        case RN_OPTION:
          break;
        case RZ_OPTION:
          fesetround(FE_TOWARDZERO);
          break;
        default:
          assert(0);
          break;
      }
      d.f16 = a.f16 * b.f16 + c.f16;
      if (pI->saturation_mode()) {
        if (d.f16 < 0)
          d.f16 = 0;
        else if (d.f16 > 1.0f)
          d.f16 = 1.0f;
      }
      fesetround(orig_rm);
      break;
    }
    case F32_TYPE: {
      assert(use_carry == false);
      int orig_rm = fegetround();
      switch (rounding_mode) {
        case RN_OPTION:
          break;
        case RZ_OPTION:
          fesetround(FE_TOWARDZERO);
          break;
        default:
          break;
      }
      if (mul_type == F16_TYPE) {
        d.f32 = static_cast<float>(a.f16) * static_cast<float>(b.f16) + c.f32;
      } else {
        d.f32 = a.f32 * b.f32 + c.f32;
      }
      if (pI->saturation_mode()) {
        if (d.f32 < 0)
          d.f32 = 0;
        else if (d.f32 > 1.0f)
          d.f32 = 1.0f;
      }
      fesetround(orig_rm);
      break;
    }
    case F64_TYPE:
    case FF64_TYPE: {
      assert(use_carry == false);
      int orig_rm = fegetround();
      switch (rounding_mode) {
        case RN_OPTION:
          break;
        case RZ_OPTION:
          fesetround(FE_TOWARDZERO);
          break;
        default:
          assert(0);
          break;
      }
      d.f64 = a.f64 * b.f64 + c.f64;
      if (pI->saturation_mode()) {
        if (d.f64 < 0)
          d.f64 = 0;
        else if (d.f64 > 1.0f)
          d.f64 = 1.0;
      }
      fesetround(orig_rm);
      break;
    }
    case F32X2_TYPE: {
      // packed dual-f32 FMA: lo=bits[31:0], hi=bits[63:32]
      assert(use_carry == false);
      int orig_rm = fegetround();
      switch (rounding_mode) {
        case RN_OPTION:
          break;
        case RZ_OPTION:
          fesetround(FE_TOWARDZERO);
          break;
        default:
          break;
      }
      uint32_t alo = (uint32_t)(a.u64 & 0xFFFFFFFFu);
      uint32_t ahi = (uint32_t)(a.u64 >> 32);
      uint32_t blo = (uint32_t)(b.u64 & 0xFFFFFFFFu);
      uint32_t bhi = (uint32_t)(b.u64 >> 32);
      uint32_t clo = (uint32_t)(c.u64 & 0xFFFFFFFFu);
      uint32_t chi = (uint32_t)(c.u64 >> 32);
      float fa_lo, fa_hi, fb_lo, fb_hi, fc_lo, fc_hi;
      memcpy(&fa_lo, &alo, 4); memcpy(&fa_hi, &ahi, 4);
      memcpy(&fb_lo, &blo, 4); memcpy(&fb_hi, &bhi, 4);
      memcpy(&fc_lo, &clo, 4); memcpy(&fc_hi, &chi, 4);
      float rlo = pI->get_opcode() == FMA_OP ? std::fma(fa_lo, fb_lo, fc_lo) : fa_lo * fb_lo + fc_lo;
      float rhi = pI->get_opcode() == FMA_OP ? std::fma(fa_hi, fb_hi, fc_hi) : fa_hi * fb_hi + fc_hi;
      if (pI->saturation_mode()) {
        rlo = (rlo < 0) ? 0 : (rlo > 1.0f) ? 1.0f : rlo;
        rhi = (rhi < 0) ? 0 : (rhi > 1.0f) ? 1.0f : rhi;
      }
      uint32_t rlo_b, rhi_b;
      memcpy(&rlo_b, &rlo, 4); memcpy(&rhi_b, &rhi, 4);
      d.u64 = ((uint64_t)rhi_b << 32) | (uint64_t)rlo_b;
      fesetround(orig_rm);
      break;
    }
    default:
      assert(0);
      break;
  }
  thread->set_operand_value(dst, d, i_type, thread, pI, overflow, carry);
}

bool isNaN(float x) { return std::isnan(x); }

bool isNaN(double x) { return std::isnan(x); }

static ptx_reg_t minmax_f32_pair(ptx_reg_t a, ptx_reg_t b, bool maximum) {
  // PTX orders +0 above -0, independently of operand order.
  if (a.f32 == 0.0f && b.f32 == 0.0f) {
    a.u32 = maximum ? (a.u32 & b.u32) : (a.u32 | b.u32);
  } else {
    a.f32 = maximum ? (MY_MAX_F(a.f32, b.f32))
                    : (MY_MIN_F(a.f32, b.f32));
  }
  return a;
}

void max_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, b, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);
  b = thread->get_operand_value(src2, dst, i_type, thread, 1);

  switch (i_type) {
    case U16_TYPE:
      d.u16 = MY_MAX_I(a.u16, b.u16);
      break;
    case U32_TYPE:
      d.u32 = MY_MAX_I(a.u32, b.u32);
      break;
    case U64_TYPE:
      d.u64 = MY_MAX_I(a.u64, b.u64);
      break;
    case S16_TYPE:
      d.s16 = MY_MAX_I(a.s16, b.s16);
      break;
    case S32_TYPE:
      d.s32 = MY_MAX_I(a.s32, b.s32);
      break;
    case S64_TYPE:
      d.s64 = MY_MAX_I(a.s64, b.s64);
      break;
    case F32_TYPE:
      d.f32 = MY_MAX_F(a.f32, b.f32);
      if (pI->get_num_operands() == 4) {
        const ptx_reg_t c =
            thread->get_operand_value(pI->src3(), dst, i_type, thread, 1);
        d = minmax_f32_pair(minmax_f32_pair(a, b, true), c, true);
      }
      break;
    case F64_TYPE:
    case FF64_TYPE:
      d.f64 = MY_MAX_F(a.f64, b.f64);
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void membar_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // handled by timing simulator
}

void min_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, b, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);
  b = thread->get_operand_value(src2, dst, i_type, thread, 1);

  switch (i_type) {
    case U16_TYPE:
      d.u16 = MY_MIN_I(a.u16, b.u16);
      break;
    case U32_TYPE:
      d.u32 = MY_MIN_I(a.u32, b.u32);
      break;
    case U64_TYPE:
      d.u64 = MY_MIN_I(a.u64, b.u64);
      break;
    case S16_TYPE:
      d.s16 = MY_MIN_I(a.s16, b.s16);
      break;
    case S32_TYPE:
      d.s32 = MY_MIN_I(a.s32, b.s32);
      break;
    case S64_TYPE:
      d.s64 = MY_MIN_I(a.s64, b.s64);
      break;
    case F32_TYPE:
      d.f32 = MY_MIN_F(a.f32, b.f32);
      if (pI->get_num_operands() == 4) {
        const ptx_reg_t c =
            thread->get_operand_value(pI->src3(), dst, i_type, thread, 1);
        d = minmax_f32_pair(minmax_f32_pair(a, b, false), c, false);
      }
      break;
    case F64_TYPE:
    case FF64_TYPE:
      d.f64 = MY_MIN_F(a.f64, b.f64);
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void mov_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  unsigned i_type = pI->get_type();
  assert(src1.is_param_local() == 0);

  if (i_type == B64_TYPE && pI->get_num_operands() == 3 &&
      !src1.is_vector() && pI->src2().is_literal()) {
    ptx_reg_t lo = thread->get_operand_value(src1, dst, B32_TYPE, thread, 1);
    ptx_reg_t hi = pI->src2().get_literal_value();
    data.u64 = (lo.u32 & 0xffffffffull) | ((hi.u64 & 0xffffffffull) << 32);
    thread->set_operand_value(dst, data, i_type, thread, pI);
    return;
  }

  if ((src1.is_vector() || dst.is_vector()) && (i_type != BB64_TYPE) &&
      (i_type != BB128_TYPE) && (i_type != FF64_TYPE)) {
    // pack or unpack operation
    unsigned nbits_to_move;
    ptx_reg_t tmp_bits;

    switch (pI->get_type()) {
      case B16_TYPE:
        nbits_to_move = 16;
        break;
      case B32_TYPE:
        nbits_to_move = 32;
        break;
      case B64_TYPE:
        nbits_to_move = 64;
        break;
      default:
        printf(
            "Execution error: mov pack/unpack with unsupported type "
            "qualifier\n");
        assert(0);
        break;
    }

    if (src1.is_vector()) {
      unsigned nelem = src1.get_vect_nelem();
      ptx_reg_t v[4];
      thread->get_vector_operand_values(src1, v, nelem);

      unsigned bits_per_src_elem = nbits_to_move / nelem;
      for (unsigned i = 0; i < nelem; i++) {
        switch (bits_per_src_elem) {
          case 8:
            tmp_bits.u64 |= ((unsigned long long)(v[i].u8) << (8 * i));
            break;
          case 16:
            tmp_bits.u64 |= ((unsigned long long)(v[i].u16) << (16 * i));
            break;
          case 32:
            tmp_bits.u64 |= ((unsigned long long)(v[i].u32) << (32 * i));
            break;
          default:
            printf(
                "Execution error: mov pack/unpack with unsupported source/dst "
                "size ratio (src)\n");
            assert(0);
            break;
        }
      }
    } else {
      data = thread->get_operand_value(src1, dst, i_type, thread, 1);

      switch (pI->get_type()) {
        case B16_TYPE:
          tmp_bits.u16 = data.u16;
          break;
        case B32_TYPE:
          tmp_bits.u32 = data.u32;
          break;
        case B64_TYPE:
          tmp_bits.u64 = data.u64;
          break;
        default:
          assert(0);
          break;
      }
    }

    if (dst.is_vector()) {
      unsigned nelem = dst.get_vect_nelem();
      ptx_reg_t v[4];
      unsigned bits_per_dst_elem = nbits_to_move / nelem;
      for (unsigned i = 0; i < nelem; i++) {
        switch (bits_per_dst_elem) {
          case 8:
            v[i].u8 = (tmp_bits.u64 >> (8 * i)) & ((unsigned long long)0xFF);
            break;
          case 16:
            v[i].u16 =
                (tmp_bits.u64 >> (16 * i)) & ((unsigned long long)0xFFFF);
            break;
          case 32:
            v[i].u32 =
                (tmp_bits.u64 >> (32 * i)) & ((unsigned long long)0xFFFFFFFF);
            break;
          default:
            printf(
                "Execution error: mov pack/unpack with unsupported source/dst "
                "size ratio (dst)\n");
            assert(0);
            break;
        }
      }
      thread->set_vector_operand_values(dst, v[0], v[1], v[2], v[3]);
    } else {
      thread->set_operand_value(dst, tmp_bits, i_type, thread, pI);
    }
  } else if (i_type == PRED_TYPE and src1.is_literal() == true) {
    // in ptx, literal input translate to predicate as 0 = false and 1 = true
    // we have adopted the opposite to simplify implementation of zero flags in
    // ptxplus
    data = thread->get_operand_value(src1, dst, i_type, thread, 1);

    ptx_reg_t finaldata;
    finaldata.pred = (data.u32 == 0) ? 1 : 0;  // setting zero-flag in predicate
    thread->set_operand_value(dst, finaldata, i_type, thread, pI);
  } else {
    data = thread->get_operand_value(src1, dst, i_type, thread, 1);

    thread->set_operand_value(dst, data, i_type, thread, pI);
  }
}

void mul24_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);


  src1_data.mask_and(0, 0x00FFFFFF);
  src2_data.mask_and(0, 0x00FFFFFF);

  switch (i_type) {
    case S32_TYPE:
      if (src1_data.get_bit(23)) src1_data.mask_or(0xFFFFFFFF, 0xFF000000);
      if (src2_data.get_bit(23)) src2_data.mask_or(0xFFFFFFFF, 0xFF000000);
      data.s64 = src1_data.s64 * src2_data.s64;
      break;
    case U32_TYPE:
      data.u64 = src1_data.u64 * src2_data.u64;
      break;
    default:
      printf(
          "GPGPU-Sim PTX: Execution error - type mismatch with instruction\n");
      assert(0);
      break;
  }

  if (pI->is_hi()) {
    data.u64 = data.u64 >> 16;
    data.mask_and(0, 0xFFFFFFFF);
  } else if (pI->is_lo()) {
    data.mask_and(0, 0xFFFFFFFF);
  }

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void mul_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  ptx_reg_t d, t;

  unsigned i_type = pI->get_type();
  ptx_reg_t a = thread->get_operand_value(src1, dst, i_type, thread, 1);
  ptx_reg_t b = thread->get_operand_value(src2, dst, i_type, thread, 1);

  unsigned rounding_mode = pI->rounding_mode();

  switch (i_type) {
    case S16_TYPE:
      t.s32 = ((int)a.s16) * ((int)b.s16);
      if (pI->is_wide())
        d.s32 = t.s32;
      else if (pI->is_hi())
        d.s16 = (t.s32 >> 16);
      else if (pI->is_lo())
        d.s16 = t.s16;
      else
        assert(0);
      break;
    case S32_TYPE:
      t.s64 = ((long long)a.s32) * ((long long)b.s32);
      if (pI->is_wide())
        d.s64 = t.s64;
      else if (pI->is_hi())
        d.s32 = (t.s64 >> 32);
      else if (pI->is_lo())
        d.s32 = t.s32;
      else
        assert(0);
      break;
    case S64_TYPE:
      assert(!pI->is_wide());
      if (pI->is_hi()) {
        const __int128 product = static_cast<__int128>(a.s64) * b.s64;
        d.u64 = static_cast<unsigned __int128>(product) >> 64;
      } else if (pI->is_lo()) {
        // Low bits are identical for signed and unsigned multiplication;
        // unsigned arithmetic also avoids host signed-overflow UB.
        d.u64 = a.u64 * b.u64;
      } else {
        assert(0);
      }
      break;
    case U16_TYPE:
      t.u32 = ((unsigned)a.u16) * ((unsigned)b.u16);
      if (pI->is_wide())
        d.u32 = t.u32;
      else if (pI->is_lo())
        d.u16 = t.u16;
      else if (pI->is_hi())
        d.u16 = (t.u32 >> 16);
      else
        assert(0);
      break;
    case U32_TYPE:
      t.u64 = ((unsigned long long)a.u32) * ((unsigned long long)b.u32);
      if (pI->is_wide())
        d.u64 = t.u64;
      else if (pI->is_lo())
        d.u32 = t.u32;
      else if (pI->is_hi())
        d.u32 = (t.u64 >> 32);
      else
        assert(0);
      break;
    case U64_TYPE:
      assert(!pI->is_wide());
      if (pI->is_hi())
        d.u64 = (static_cast<unsigned __int128>(a.u64) * b.u64) >> 64;
      else if (pI->is_lo())
        d.u64 = a.u64 * b.u64;
      else
        assert(0);
      break;
    case F16_TYPE: {
      int orig_rm = fegetround();
      switch (rounding_mode) {
        case RN_OPTION:
          break;
        case RZ_OPTION:
          fesetround(FE_TOWARDZERO);
          break;
        default:
          assert(0);
          break;
      }

      d.f16 = a.f16 * b.f16;

      if (pI->saturation_mode()) {
        if (d.f16 < 0)
          d.f16 = 0;
        else if (d.f16 > 1.0f)
          d.f16 = 1.0f;
      }
      fesetround(orig_rm);
      break;
    }
    case F32_TYPE: {
      const auto &options = pI->get_options();
      const bool ftz = std::find(options.begin(), options.end(), FTZ_OPTION) != options.end();
      const auto flush = [ftz](float x) { return ftz && std::fpclassify(x) == FP_SUBNORMAL ? std::copysign(0.0f,x) : x; };
      const int rounding = rounding_mode == RM_OPTION ? FE_DOWNWARD : rounding_mode == RP_OPTION ? FE_UPWARD : rounding_mode == RZ_OPTION ? FE_TOWARDZERO : FE_TONEAREST;
      const float x=flush(a.f32), y=flush(b.f32);
      d.f32=flush(flash_gpgpu_sim::rounded_f32_fma(x,y,std::copysign(0.0f,x*y),rounding,false));
      // Preserve the compiler's explicit +0 subtraction, including signed zero.
      if (pI->is_compiler_negated_mul()) d.f32 = 0.0f - d.f32;
      if (pI->saturation_mode()) d.f32=!(d.f32>0.0f)?0.0f:std::min(d.f32,1.0f);
      break;
    }
    case F32X2_TYPE: {
      int orig_rm = fegetround();
      switch (rounding_mode) {
        case RN_OPTION:
          break;
        case RZ_OPTION:
          fesetround(FE_TOWARDZERO);
          break;
        default:
          break;
      }

      uint32_t alo = static_cast<uint32_t>(a.u64 & 0xFFFFFFFFu);
      uint32_t ahi = static_cast<uint32_t>(a.u64 >> 32);
      uint32_t blo = static_cast<uint32_t>(b.u64 & 0xFFFFFFFFu);
      uint32_t bhi = static_cast<uint32_t>(b.u64 >> 32);
      float rlo = f32_from_bits(alo) * f32_from_bits(blo);
      float rhi = f32_from_bits(ahi) * f32_from_bits(bhi);
      if (pI->saturation_mode()) {
        rlo = (rlo < 0.0f) ? 0.0f : (rlo > 1.0f) ? 1.0f : rlo;
        rhi = (rhi < 0.0f) ? 0.0f : (rhi > 1.0f) ? 1.0f : rhi;
      }
      d.u64 = (static_cast<uint64_t>(bits_from_f32(rhi)) << 32) |
              static_cast<uint64_t>(bits_from_f32(rlo));
      fesetround(orig_rm);
      break;
    }
    case F64_TYPE:
    case FF64_TYPE: {
      int orig_rm = fegetround();
      switch (rounding_mode) {
        case RN_OPTION:
          break;
        case RZ_OPTION:
          fesetround(FE_TOWARDZERO);
          break;
        default:
          assert(0);
          break;
      }
      d.f64 = a.f64 * b.f64;
      if (pI->saturation_mode()) {
        if (d.f64 < 0)
          d.f64 = 0;
        else if (d.f64 > 1.0f)
          d.f64 = 1.0;
      }
      fesetround(orig_rm);
      break;
    }
    default:
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void neg_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned to_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, to_type, thread, 1);

  switch (to_type) {
    case S8_TYPE:
    case S16_TYPE:
    case S32_TYPE:
    case S64_TYPE:
      data.s64 = 0 - src1_data.s64;
      break;  // seems buggy, but not (just ignore higher bits)
    case U8_TYPE:
    case U16_TYPE:
    case U32_TYPE:
    case U64_TYPE:
      assert(0);
      break;
    case F16_TYPE:
      data.f16 = 0.0f - src1_data.f16;
      break;  // assert(0); break;
    case F32_TYPE:
      data.f32 = 0.0f - src1_data.f32;
      break;
    case F64_TYPE:
    case FF64_TYPE:
      data.f64 = 0.0f - src1_data.f64;
      break;
    default:
      assert(0);
      break;
  }

  thread->set_operand_value(dst, data, to_type, thread, pI);
}

// nandn bitwise negates second operand then bitwise nands with the first
// operand
void nandn_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);

  // the way ptxplus handles predicates: 1 = false and 0 = true
  if (i_type == PRED_TYPE)
    data.pred = (~src1_data.pred & src2_data.pred);
  else
    data.u64 = ~(src1_data.u64 & ~src2_data.u64);

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

// norn bitwise negates first operand then bitwise ands with the second operand
void norn_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);

  // the way ptxplus handles predicates: 1 = false and 0 = true
  if (i_type == PRED_TYPE)
    data.pred = ~(src1_data.pred & ~(src2_data.pred));
  else
    data.u64 = ~(src1_data.u64) & src2_data.u64;

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void not_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, b, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);

  switch (i_type) {
    case PRED_TYPE:
      d.pred = (~(a.pred) & 0x000F);
      break;
    case B16_TYPE:
      d.u16 = ~a.u16;
      break;
    case B32_TYPE:
      d.u32 = ~a.u32;
      break;
    case B64_TYPE:
      d.u64 = ~a.u64;
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void or_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);

  // the way ptxplus handles predicates: 1 = false and 0 = true
  if (i_type == PRED_TYPE)
    data.pred = ~(~(src1_data.pred) | ~(src2_data.pred));
  else
    data.u64 = src1_data.u64 | src2_data.u64;

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void orn_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);

  // the way ptxplus handles predicates: 1 = false and 0 = true
  if (i_type == PRED_TYPE)
    data.pred = ~(~(src1_data.pred) | (src2_data.pred));
  else
    data.u64 = src1_data.u64 | ~src2_data.u64;

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void pmevent_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  inst_not_implemented(pI);
}
void popc_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src_data, data;
  const operand_info &dst = pI->dst();
  const operand_info &src = pI->src1();

  unsigned i_type = pI->get_type();
  src_data = thread->get_operand_value(src, dst, i_type, thread, 1);

  switch (i_type) {
    case B32_TYPE: {
      std::bitset<32> mask(src_data.u32);
      data.u32 = mask.count();
    } break;
    case B64_TYPE: {
      std::bitset<64> mask(src_data.u64);
      data.u32 = mask.count();
    } break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, data, i_type, thread, pI);
}
void prefetch_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // Functional no-op. Prefetch instructions are cache hints; the simulator
  // handles the actual data movement through the load/store/TMA instructions.
}
void prefetchu_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // Functional no-op. See prefetch_impl.
}

int prmt_mode_present(int mode) {
  int returnval = 0;
  switch (mode) {
    case PRMT_F4E_MODE:
    case PRMT_B4E_MODE:
    case PRMT_RC8_MODE:
    case PRMT_RC16_MODE:
    case PRMT_ECL_MODE:
    case PRMT_ECR_MODE:
      returnval = 1;
      break;
    default:
      break;
  }
  return returnval;
}
int read_byte(int mode, int control, int d_sel_index, signed long long value) {
  int returnval = 0;
  int prmt_f4e_mode[4][4] = {
      {0, 1, 2, 3}, {1, 2, 3, 4}, {2, 3, 4, 5}, {3, 4, 5, 6}};
  int prmt_b4e_mode[4][4] = {
      {0, 7, 6, 5}, {1, 0, 7, 6}, {2, 1, 0, 7}, {3, 2, 1, 0}};
  int prmt_rc8_mode[4][4] = {
      {0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}};
  int prmt_ecl_mode[4][4] = {
      {0, 1, 2, 3}, {1, 1, 2, 3}, {2, 2, 2, 3}, {3, 3, 3, 3}};
  int prmt_ecr_mode[4][4] = {
      {0, 0, 0, 0}, {0, 1, 1, 1}, {0, 1, 2, 2}, {0, 1, 2, 3}};
  int prmt_rc16_mode[4][4] = {
      {0, 1, 0, 1}, {2, 3, 2, 3}, {0, 1, 0, 1}, {2, 3, 2, 3}};

  if (!prmt_mode_present(mode)) {
    if (control & 0x8) {
      returnval = 0xff;
    } else {
      returnval = (value >> (8 * control)) & 0xff;
    }
  } else {
    switch (mode) {
      case PRMT_F4E_MODE:
        returnval = prmt_f4e_mode[control][d_sel_index];
        break;
      case PRMT_B4E_MODE:
        returnval = prmt_b4e_mode[control][d_sel_index];
        break;
      case PRMT_RC8_MODE:
        returnval = prmt_rc8_mode[control][d_sel_index];
        break;
      case PRMT_ECL_MODE:
        returnval = prmt_ecl_mode[control][d_sel_index];
        break;
      case PRMT_ECR_MODE:
        returnval = prmt_ecr_mode[control][d_sel_index];
        break;
      case PRMT_RC16_MODE:
        returnval = prmt_rc16_mode[control][d_sel_index];
        break;
        // Change the default from printing "ERROR" to just asserting
      default:
        assert(false);
    }
  }
  return (returnval << 8 * d_sel_index);
}

void prmt_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, src3_data, tmpdata, data;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();

  unsigned mode = pI->prmt_op();
  unsigned i_type = pI->get_type();

  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);
  src3_data = thread->get_operand_value(src3, dst, i_type, thread, 1);

  tmpdata.s64 = src1_data.s32 | (src2_data.s64 << 32);
  int ctl[4];

  if (!prmt_mode_present(mode)) {
    ctl[0] = (src3_data.s32 >> 0) & 0xf;
    ctl[1] = (src3_data.s32 >> 4) & 0xf;
    ctl[2] = (src3_data.s32 >> 8) & 0xf;
    ctl[3] = (src3_data.s32 >> 12) & 0xf;
  } else {
    ctl[0] = ctl[1] = ctl[2] = ctl[3] = (src3_data.s32 >> 0) & 0x3;
  }

  data.s32 = 0;
  data.s32 = data.s32 | read_byte(mode, ctl[0], 0, tmpdata.s64);  // First
                                                                  // byte-0
  data.s32 =
      data.s32 | read_byte(mode, ctl[1], 1, tmpdata.s64);  // Second byte-1
  data.s32 = data.s32 | read_byte(mode, ctl[2], 2, tmpdata.s64);  // Third
                                                                  // byte-2
  data.s32 =
      data.s32 | read_byte(mode, ctl[3], 3, tmpdata.s64);  // Fourth byte-3

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void rcp_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);

  switch (i_type) {
    case F32_TYPE:
      data.f32 = 1.0f / src1_data.f32;
      break;
    case F64_TYPE:
    case FF64_TYPE:
      data.f64 = 1.0f / src1_data.f64;
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void red_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  inst_not_implemented(pI);
}

void rem_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);

  switch (i_type) {
    case S32_TYPE:
      data.s32 = src1_data.s32 % src2_data.s32;
      break;
    case S64_TYPE:
      data.s64 = src1_data.s64 % src2_data.s64;
      break;
    case U32_TYPE:
      data.u32 = src1_data.u32 % src2_data.u32;
      break;
    case U64_TYPE:
      data.u64 = src1_data.u64 % src2_data.u64;
      break;
    default:
      assert(0);
      break;
  }

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void ret_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  bool empty = thread->callstack_pop();
  if (empty) {
    thread->set_done();
    thread->exitCore();
    thread->registerExit();
  }
}

// Ptxplus version of ret instruction.
void retp_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  bool empty = thread->callstack_pop_plus();
  if (empty) {
    thread->set_done();
    thread->exitCore();
    thread->registerExit();
  }
}

void rsqrt_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);

  switch (i_type) {
    case F32_TYPE:
      if (a.f32 < 0) {
        d.u64 = 0;
        d.u64 = 0x7fc00000;  // NaN
      } else if (a.f32 == 0) {
        d.u64 = 0;
        d.u32 = 0x7f800000;  // Inf
      } else
        d.f32 = cuda_math::__internal_accurate_fdividef(1.0f, sqrtf(a.f32));
      break;
    case F64_TYPE:
    case FF64_TYPE:
      if (a.f32 < 0) {
        d.u64 = 0;
        d.u32 = 0x7fc00000;  // NaN
        float x = d.f32;
        d.f64 = (double)x;
      } else if (a.f32 == 0) {
        d.u64 = 0;
        d.u32 = 0x7f800000;  // Inf
        float x = d.f32;
        d.f64 = (double)x;
      } else
        d.f64 = 1.0 / sqrt(a.f64);
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

#define SAD(d, a, b, c) d = c + ((a < b) ? (b - a) : (a - b))

void sad_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, b, c, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);
  b = thread->get_operand_value(src2, dst, i_type, thread, 1);
  c = thread->get_operand_value(src3, dst, i_type, thread, 1);

  switch (i_type) {
    case U16_TYPE:
      SAD(d.u16, a.u16, b.u16, c.u16);
      break;
    case U32_TYPE:
      SAD(d.u32, a.u32, b.u32, c.u32);
      break;
    case U64_TYPE:
      SAD(d.u64, a.u64, b.u64, c.u64);
      break;
    case S16_TYPE:
      SAD(d.s16, a.s16, b.s16, c.s16);
      break;
    case S32_TYPE:
      SAD(d.s32, a.s32, b.s32, c.s32);
      break;
    case S64_TYPE:
      SAD(d.s64, a.s64, b.s64, c.s64);
      break;
    case F32_TYPE:
      SAD(d.f32, a.f32, b.f32, c.f32);
      break;
    case F64_TYPE:
    case FF64_TYPE:
      SAD(d.f64, a.f64, b.f64, c.f64);
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void selp_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();

  ptx_reg_t a, b, c, d;

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);
  b = thread->get_operand_value(src2, dst, i_type, thread, 1);
  c = thread->get_operand_value(src3, dst, i_type, thread, 1);

  // predicate value was changed so the lowest bit being set means the zero flag
  // is set. As a result, the value of c.pred must be inverted to get proper
  // behavior
  d = (!(c.pred & 0x0001)) ? a : b;

  thread->set_operand_value(dst, d, PRED_TYPE, thread, pI);
}

bool isFloat(int type) {
  switch (type) {
    case F16_TYPE:
    case F32_TYPE:
    case F64_TYPE:
    case FF64_TYPE:
      return true;
    default:
      return false;
  }
}

bool CmpOp(int type, ptx_reg_t a, ptx_reg_t b, unsigned cmpop) {
  bool t = false;

  switch (type) {
    case B16_TYPE:
      switch (cmpop) {
        case EQ_OPTION:
          t = (a.u16 == b.u16);
          break;
        case NE_OPTION:
          t = (a.u16 != b.u16);
          break;
        default:
          assert(0);
      }
      break;

    case B32_TYPE:
      switch (cmpop) {
        case EQ_OPTION:
          t = (a.u32 == b.u32);
          break;
        case NE_OPTION:
          t = (a.u32 != b.u32);
          break;
        default:
          assert(0);
      }
      break;
    case B64_TYPE:
      switch (cmpop) {
        case EQ_OPTION:
          t = (a.u64 == b.u64);
          break;
        case NE_OPTION:
          t = (a.u64 != b.u64);
          break;
        default:
          assert(0);
      }
      break;
    case S8_TYPE:
    case S16_TYPE:
      switch (cmpop) {
        case EQ_OPTION:
          t = (a.s16 == b.s16);
          break;
        case NE_OPTION:
          t = (a.s16 != b.s16);
          break;
        case LT_OPTION:
          t = (a.s16 < b.s16);
          break;
        case LE_OPTION:
          t = (a.s16 <= b.s16);
          break;
        case GT_OPTION:
          t = (a.s16 > b.s16);
          break;
        case GE_OPTION:
          t = (a.s16 >= b.s16);
          break;
        default:
          assert(0);
      }
      break;
    case S32_TYPE:
      switch (cmpop) {
        case EQ_OPTION:
          t = (a.s32 == b.s32);
          break;
        case NE_OPTION:
          t = (a.s32 != b.s32);
          break;
        case LT_OPTION:
          t = (a.s32 < b.s32);
          break;
        case LE_OPTION:
          t = (a.s32 <= b.s32);
          break;
        case GT_OPTION:
          t = (a.s32 > b.s32);
          break;
        case GE_OPTION:
          t = (a.s32 >= b.s32);
          break;
        default:
          assert(0);
      }
      break;
    case S64_TYPE:
      switch (cmpop) {
        case EQ_OPTION:
          t = (a.s64 == b.s64);
          break;
        case NE_OPTION:
          t = (a.s64 != b.s64);
          break;
        case LT_OPTION:
          t = (a.s64 < b.s64);
          break;
        case LE_OPTION:
          t = (a.s64 <= b.s64);
          break;
        case GT_OPTION:
          t = (a.s64 > b.s64);
          break;
        case GE_OPTION:
          t = (a.s64 >= b.s64);
          break;
        default:
          assert(0);
      }
      break;
    case U8_TYPE:
    case U16_TYPE:
      switch (cmpop) {
        case EQ_OPTION:
          t = (a.u16 == b.u16);
          break;
        case NE_OPTION:
          t = (a.u16 != b.u16);
          break;
        case LT_OPTION:
          t = (a.u16 < b.u16);
          break;
        case LE_OPTION:
          t = (a.u16 <= b.u16);
          break;
        case GT_OPTION:
          t = (a.u16 > b.u16);
          break;
        case GE_OPTION:
          t = (a.u16 >= b.u16);
          break;
        case LO_OPTION:
          t = (a.u16 < b.u16);
          break;
        case LS_OPTION:
          t = (a.u16 <= b.u16);
          break;
        case HI_OPTION:
          t = (a.u16 > b.u16);
          break;
        case HS_OPTION:
          t = (a.u16 >= b.u16);
          break;
        default:
          assert(0);
      }
      break;
    case U32_TYPE:
      switch (cmpop) {
        case EQ_OPTION:
          t = (a.u32 == b.u32);
          break;
        case NE_OPTION:
          t = (a.u32 != b.u32);
          break;
        case LT_OPTION:
          t = (a.u32 < b.u32);
          break;
        case LE_OPTION:
          t = (a.u32 <= b.u32);
          break;
        case GT_OPTION:
          t = (a.u32 > b.u32);
          break;
        case GE_OPTION:
          t = (a.u32 >= b.u32);
          break;
        case LO_OPTION:
          t = (a.u32 < b.u32);
          break;
        case LS_OPTION:
          t = (a.u32 <= b.u32);
          break;
        case HI_OPTION:
          t = (a.u32 > b.u32);
          break;
        case HS_OPTION:
          t = (a.u32 >= b.u32);
          break;
        default:
          assert(0);
      }
      break;
    case U64_TYPE:
      switch (cmpop) {
        case EQ_OPTION:
          t = (a.u64 == b.u64);
          break;
        case NE_OPTION:
          t = (a.u64 != b.u64);
          break;
        case LT_OPTION:
          t = (a.u64 < b.u64);
          break;
        case LE_OPTION:
          t = (a.u64 <= b.u64);
          break;
        case GT_OPTION:
          t = (a.u64 > b.u64);
          break;
        case GE_OPTION:
          t = (a.u64 >= b.u64);
          break;
        case LO_OPTION:
          t = (a.u64 < b.u64);
          break;
        case LS_OPTION:
          t = (a.u64 <= b.u64);
          break;
        case HI_OPTION:
          t = (a.u64 > b.u64);
          break;
        case HS_OPTION:
          t = (a.u64 >= b.u64);
          break;
        default:
          assert(0);
      }
      break;
    case F16_TYPE:
      assert(0);
      break;
    case F32_TYPE:
      switch (cmpop) {
        case EQ_OPTION:
          t = (a.f32 == b.f32) && !isNaN(a.f32) && !isNaN(b.f32);
          break;
        case NE_OPTION:
          t = (a.f32 != b.f32) && !isNaN(a.f32) && !isNaN(b.f32);
          break;
        case LT_OPTION:
          t = (a.f32 < b.f32) && !isNaN(a.f32) && !isNaN(b.f32);
          break;
        case LE_OPTION:
          t = (a.f32 <= b.f32) && !isNaN(a.f32) && !isNaN(b.f32);
          break;
        case GT_OPTION:
          t = (a.f32 > b.f32) && !isNaN(a.f32) && !isNaN(b.f32);
          break;
        case GE_OPTION:
          t = (a.f32 >= b.f32) && !isNaN(a.f32) && !isNaN(b.f32);
          break;
        case EQU_OPTION:
          t = (a.f32 == b.f32) || isNaN(a.f32) || isNaN(b.f32);
          break;
        case NEU_OPTION:
          t = (a.f32 != b.f32) || isNaN(a.f32) || isNaN(b.f32);
          break;
        case LTU_OPTION:
          t = (a.f32 < b.f32) || isNaN(a.f32) || isNaN(b.f32);
          break;
        case LEU_OPTION:
          t = (a.f32 <= b.f32) || isNaN(a.f32) || isNaN(b.f32);
          break;
        case GTU_OPTION:
          t = (a.f32 > b.f32) || isNaN(a.f32) || isNaN(b.f32);
          break;
        case GEU_OPTION:
          t = (a.f32 >= b.f32) || isNaN(a.f32) || isNaN(b.f32);
          break;
        case NUM_OPTION:
          t = !isNaN(a.f32) && !isNaN(b.f32);
          break;
        case NAN_OPTION:
          t = isNaN(a.f32) || isNaN(b.f32);
          break;
        default:
          assert(0);
      }
      break;
    case F64_TYPE:
    case FF64_TYPE:
      switch (cmpop) {
        case EQ_OPTION:
          t = (a.f64 == b.f64) && !isNaN(a.f64) && !isNaN(b.f64);
          break;
        case NE_OPTION:
          t = (a.f64 != b.f64) && !isNaN(a.f64) && !isNaN(b.f64);
          break;
        case LT_OPTION:
          t = (a.f64 < b.f64) && !isNaN(a.f64) && !isNaN(b.f64);
          break;
        case LE_OPTION:
          t = (a.f64 <= b.f64) && !isNaN(a.f64) && !isNaN(b.f64);
          break;
        case GT_OPTION:
          t = (a.f64 > b.f64) && !isNaN(a.f64) && !isNaN(b.f64);
          break;
        case GE_OPTION:
          t = (a.f64 >= b.f64) && !isNaN(a.f64) && !isNaN(b.f64);
          break;
        case EQU_OPTION:
          t = (a.f64 == b.f64) || isNaN(a.f64) || isNaN(b.f64);
          break;
        case NEU_OPTION:
          t = (a.f64 != b.f64) || isNaN(a.f64) || isNaN(b.f64);
          break;
        case LTU_OPTION:
          t = (a.f64 < b.f64) || isNaN(a.f64) || isNaN(b.f64);
          break;
        case LEU_OPTION:
          t = (a.f64 <= b.f64) || isNaN(a.f64) || isNaN(b.f64);
          break;
        case GTU_OPTION:
          t = (a.f64 > b.f64) || isNaN(a.f64) || isNaN(b.f64);
          break;
        case GEU_OPTION:
          t = (a.f64 >= b.f64) || isNaN(a.f64) || isNaN(b.f64);
          break;
        case NUM_OPTION:
          t = !isNaN(a.f64) && !isNaN(b.f64);
          break;
        case NAN_OPTION:
          t = isNaN(a.f64) || isNaN(b.f64);
          break;
        default:
          assert(0);
      }
      break;
    default:
      assert(0);
      break;
  }

  return t;
}

void setp_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, b;

  int t = 0;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  if (pI->is_compiler_predicate_byte_extract()) {
    assert(dst.is_vector() && dst.get_vect_nelem() == 7);
    assert(src1.is_reg() && src2.is_vector() &&
           src2.get_vect_nelem() == dst.get_vect_nelem());
    const ptx_reg_t source = thread->get_reg(src1.get_symbol());
    for (unsigned i = 0; i < dst.get_vect_nelem(); ++i) {
      assert(src2.vec_is_literal(i));
      const unsigned long long encoded = src2.vec_literal_value(i).u64;
      const unsigned mask = static_cast<unsigned>(encoded);
      const bool compare_equal_to_zero = (encoded & (1ULL << 32)) != 0;
      const bool bit_is_set = (source.u32 & mask) != 0;
      const bool predicate_true =
          compare_equal_to_zero ? !bit_is_set : bit_is_set;
      ptx_reg_t data;
      data.u64 = 0;
      data.pred = predicate_true ? 0 : 1;
      thread->set_reg(dst.vec_symbol(i), data);
    }
    return;
  }

  assert(pI->get_num_operands() <
         4);  // or need to deal with "c" operand / boolOp

  unsigned type = pI->get_type();
  unsigned cmpop = pI->get_cmpop();
  a = thread->get_operand_value(src1, dst, type, thread, 1);
  b = thread->get_operand_value(src2, dst, type, thread, 1);

  t = CmpOp(type, a, b, cmpop);

  ptx_reg_t data;

  // the way ptxplus handles the zero flag, 1 = false and 0 = true
  data.pred =
      (t ==
       0);  // inverting predicate since ptxplus uses "1" for a set zero flag

  thread->set_operand_value(dst, data, PRED_TYPE, thread, pI);
}

void set_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, b;

  int t = 0;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  assert(pI->get_num_operands() <
         4);  // or need to deal with "c" operand / boolOp

  unsigned src_type = pI->get_type2();
  unsigned cmpop = pI->get_cmpop();

  a = thread->get_operand_value(src1, dst, src_type, thread, 1);
  b = thread->get_operand_value(src2, dst, src_type, thread, 1);

  // Take abs of first operand if needed
  if (pI->is_abs()) {
    switch (src_type) {
      case S16_TYPE:
        a.s16 = my_abs(a.s16);
        break;
      case S32_TYPE:
        a.s32 = my_abs(a.s32);
        break;
      case S64_TYPE:
        a.s64 = my_abs(a.s64);
        break;
      case U16_TYPE:
        a.u16 = a.u16;
        break;
      case U32_TYPE:
        a.u32 = my_abs(a.u32);
        break;
      case U64_TYPE:
        a.u64 = my_abs(a.u64);
        break;
      case F32_TYPE:
        a.f32 = my_abs(a.f32);
        break;
      case F64_TYPE:
      case FF64_TYPE:
        a.f64 = my_abs(a.f64);
        break;
      default:
        printf("Execution error: type mismatch with instruction\n");
        assert(0);
        break;
    }
  }

  t = CmpOp(src_type, a, b, cmpop);

  ptx_reg_t data;
  if (isFloat(pI->get_type())) {
    data.f32 = (t != 0) ? 1.0f : 0.0f;
  } else {
    data.u32 = (t != 0) ? 0xFFFFFFFF : 0;
  }

  thread->set_operand_value(dst, data, pI->get_type(), thread, pI);
}

void shfl_impl(const ptx_instruction *pI, core_t *core, warp_inst_t inst) {
  unsigned i_type = pI->get_type();
  int tid;

  if (core->get_gpu()->is_functional_sim())
    tid = inst.warp_id_func() * core->get_warp_size();
  else
    tid = inst.warp_id() * core->get_warp_size();

  // Snapshot once, before any lane writes the aliased destination. Each lane
  // still writes its own result in the original dispatch order; predicates,
  // instruction accounting, PC advancement and timing are unchanged.
  if (!core->shuffle_sources_valid()) {
    for (unsigned source_lane = 0; source_lane < core->get_warp_size(); ++source_lane) {
      core->shuffle_sources()[source_lane] = 0;
      if (!inst.active(source_lane)) continue;
      auto *source = core->get_thread_info()[tid + source_lane];
      // Later lanes have not passed ptx_exec_inst's predicate check yet.
      // Do not read an operand belonging to a nonparticipating lane.
      if (!source->predicate_allows(*pI)) continue;
      core->shuffle_sources()[source_lane] =
          source->get_operand_value(pI->src1(), pI->dst(), i_type, source, 1).u32;
    }
    core->mark_shuffle_sources_valid();
  }

  int lane = inst.current_lane();
  ptx_thread_info *thread = core->get_thread_info()[tid + lane];

  const operand_info &dst = pI->dst();
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();
  int bval = (thread->get_operand_value(src2, dst, i_type, thread, 1)).u32;
  int cval = (thread->get_operand_value(src3, dst, i_type, thread, 1)).u32;
  int mask = cval >> 8;
  bval &= 0x1F;
  cval &= 0x1F;

  int maxLane = (lane & mask) | (cval & ~mask);
  int minLane = lane & mask;

  int src_idx;
  unsigned p;
  switch (pI->shfl_op()) {
    case UP_OPTION:
      src_idx = lane - bval;
      p = (src_idx >= maxLane);
      break;
    case DOWN_OPTION:
      src_idx = lane + bval;
      p = (src_idx <= maxLane);
      break;
    case BFLY_OPTION:
      src_idx = lane ^ bval;
      p = (src_idx <= maxLane);
      break;
    case IDX_OPTION:
      src_idx = minLane | (bval & ~mask);
      p = (src_idx <= maxLane);
      break;
    default:
      printf("GPGPU-Sim PTX: ERROR: Invalid shfl option\n");
      assert(0);
      break;
  }
  // copy from own lane
  if (!p) src_idx = lane;

  // copy input from lane src_idx
  ptx_reg_t data;
  if (inst.active(src_idx)) {
    data.u32 = core->shuffle_sources()[src_idx];
  } else {
    printf(
        "GPGPU-Sim PTX: WARNING: shfl input value unpredictable for inactive "
        "threads in a warp\n");
    data.u32 = 0;
  }
  if (dst.is_vector()) {
    ptx_reg_t pred;
    pred.pred = p ? 0 : 1;  // PTXPlus predicate convention: 0=true, 1=false.
    thread->set_reg(dst.vec_symbol(0), data);
    thread->set_reg(dst.vec_symbol(1), pred);
  } else {
    thread->set_operand_value(dst, data, i_type, thread, pI);
  }

  /*
  TODO: deal with predicates appropriately using the following pseudocode:
  if (!isGuardPredicateTrue(src_idx)) {
          printf("GPGPU-Sim PTX: WARNING: shfl input value unpredictable for
  predicated-off threads in a warp\n");
  }
  if (dest predicate selected) data.pred = p;
  */

}

void shf_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, b, c, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();

  // Only b32 is allowed
  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);
  b = thread->get_operand_value(src2, dst, i_type, thread, 1);
  c = thread->get_operand_value(src3, dst, i_type, thread, 1);

  if (i_type != B32_TYPE)
    printf("Only the b32 data_type is allowed per the ISA\n");

  d.u32 = flash_gpgpu_sim::funnel_shift32(a.u32, b.u32, c.u32,
                                        pI->left_mode(), !pI->clamp_mode());

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void shl_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, b, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);
  b = thread->get_operand_value(src2, dst, i_type, thread, 1);

  switch (i_type) {
    case B16_TYPE:
    case U16_TYPE:
      if (b.u16 >= 16)
        d.u16 = 0;
      else
        d.u16 = (unsigned short)((a.u16 << b.u16) & 0xFFFF);
      break;
    case B32_TYPE:
    case U32_TYPE:
      if (b.u32 >= 32)
        d.u32 = 0;
      else
        d.u32 = (unsigned)((a.u32 << b.u32) & 0xFFFFFFFF);
      break;
    case B64_TYPE:
    case U64_TYPE:
      if (b.u32 >= 64)
        d.u64 = 0;
      else
        d.u64 = (a.u64 << b.u64);
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void shr_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, b, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);
  b = thread->get_operand_value(src2, dst, i_type, thread, 1);

  switch (i_type) {
    case U16_TYPE:
    case B16_TYPE:
      if (b.u16 < 16)
        d.u16 = (unsigned short)((a.u16 >> b.u16) & 0xFFFF);
      else
        d.u16 = 0;
      break;
    case U32_TYPE:
    case B32_TYPE:
      if (b.u32 < 32)
        d.u32 = (unsigned)((a.u32 >> b.u32) & 0xFFFFFFFF);
      else
        d.u32 = 0;
      break;
    case U64_TYPE:
    case B64_TYPE:
      if (b.u32 < 64)
        d.u64 = (a.u64 >> b.u64);
      else
        d.u64 = 0;
      break;
    case S16_TYPE:
      if (b.u16 < 16)
        d.s64 = (a.s16 >> b.s16);
      else {
        if (a.s16 < 0) {
          d.s64 = -1;
        } else {
          d.s64 = 0;
        }
      }
      break;
    case S32_TYPE:
      if (b.u32 < 32)
        d.s64 = (a.s32 >> b.s32);
      else {
        if (a.s32 < 0) {
          d.s64 = -1;
        } else {
          d.s64 = 0;
        }
      }
      break;
    case S64_TYPE:
      if (b.u64 < 64)
        d.s64 = (a.s64 >> b.u64);
      else {
        if (a.s64 < 0) {
          if (b.s32 < 0) {
            d.u64 = -1;
            d.s32 = 0;
          } else {
            d.s64 = -1;
          }
        } else {
          d.s64 = 0;
        }
      }
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void sin_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);

  switch (i_type) {
    case F32_TYPE:
      d.f32 = sin(a.f32);
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void tanh_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);

  switch (i_type) {
    case F32_TYPE:
      d.f32 = tanhf(a.f32);
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void slct_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();

  ptx_reg_t a, b, c, d;

  unsigned i_type = pI->get_type();
  unsigned c_type = pI->get_type2();
  bool t = false;
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);
  b = thread->get_operand_value(src2, dst, i_type, thread, 1);
  c = thread->get_operand_value(src3, dst, c_type, thread, 1);

  switch (c_type) {
    case S32_TYPE:
      t = c.s32 >= 0;
      break;
    case F32_TYPE:
      t = c.f32 >= 0;
      break;
    default:
      assert(0);
  }

  switch (i_type) {
    case B16_TYPE:
    case S16_TYPE:
    case U16_TYPE:
      d.u16 = t ? a.u16 : b.u16;
      break;
    case F32_TYPE:
    case B32_TYPE:
    case S32_TYPE:
    case U32_TYPE:
      d.u32 = t ? a.u32 : b.u32;
      break;
    case F64_TYPE:
    case FF64_TYPE:
    case B64_TYPE:
    case S64_TYPE:
    case U64_TYPE:
      d.u64 = t ? a.u64 : b.u64;
      break;
    default:
      assert(0);
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void sqrt_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);

  switch (i_type) {
    case F32_TYPE:
      if (a.f32 < 0)
        d.f32 = nanf("");
      else
        d.f32 = sqrt(a.f32);
      break;
    case F64_TYPE:
    case FF64_TYPE:
      if (a.f64 < 0)
        d.f64 = nan("");
      else
        d.f64 = sqrt(a.f64);
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void sst_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_instruction *cpI = const_cast<ptx_instruction *>(pI);  // constant
  const operand_info &dst = cpI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();
  unsigned type = pI->get_type();
  ptx_reg_t dst_data = thread->get_operand_value(dst, dst, type, thread, 1);
  ptx_reg_t src1_data = thread->get_operand_value(src1, src1, type, thread, 1);
  ptx_reg_t src2_data = thread->get_operand_value(src2, src1, type, thread, 1);
  ptx_reg_t src3_data = thread->get_operand_value(src3, src1, type, thread, 1);
  memory_space_t space = pI->get_space();
  memory_space *mem = NULL;
  addr_t addr =
      src2_data.u32 * 4;  // this assumes sstarr memory starts at address 0
  ptx_cta_info *cta_info = thread->m_cta_info;

  decode_space(space, thread, src1, mem, addr);

  size_t size;
  int t;
  type_info_key::type_decode(type, size, t);

  // store data in sstarr memory
  mem->write(addr, size / 8, &src3_data.s64, thread, pI);

  // sync threads
  cpI->set_bar_id(16);  // use 16 for sst because bar uses an int from 0-15

  thread->m_last_effective_address = addr;
  thread->m_last_memory_space = space;
  thread->m_last_dram_callback.function = bar_callback;
  thread->m_last_dram_callback.instruction = cpI;

  // the last thread that executes loads all of the data back from sstarr memory
  int NUM_THREADS = cta_info->num_threads();
  cta_info->inc_bar_threads();
  if (NUM_THREADS == cta_info->get_bar_threads()) {
    unsigned offset = 0;
    addr = 0;
    ptx_reg_t data;
    float sstarr_fdata[NUM_THREADS];
    signed long long sstarr_ldata[NUM_THREADS];
    // loop through all of the threads
    for (int tid = 0; tid < NUM_THREADS; tid++) {
      data.u64 = 0;
      mem->read(addr + (tid * 4), size / 8, &data.s64);
      sstarr_fdata[tid] = data.f32;
      sstarr_ldata[tid] = data.s64;
    }

    // squeeze the zeros out of the array and store data back into original
    // array
    mem = NULL;
    addr = src1_data.u32;
    space.set_type(global_space);
    decode_space(space, thread, src1, mem, addr);
    // store nonzero entries and indices
    for (int tid = 0; tid < NUM_THREADS; tid++) {
      if (sstarr_fdata[tid] != 0) {
        float ftid = (float)tid;
        mem->write(addr + (offset * 4), size / 8, &sstarr_ldata[tid], thread,
                   pI);
        mem->write(addr + ((NUM_THREADS + offset) * 4), size / 8, &ftid, thread,
                   pI);
        offset++;
      }
    }
    // store the number of nonzero elements in the array
    data = thread->get_operand_value(src1, dst, type, thread, 1);
    data.s64 += 4 * (offset - 1);
    thread->set_operand_value(dst, data, type, thread, pI);

    // fill the rest of the array with zeros (dst should always have a 0 in it)
    while (offset < NUM_THREADS) {
      mem->write(addr + (offset * 4), size / 8, &dst_data.s64, thread, pI);
      offset++;
    }

    cta_info->reset_bar_threads();
    thread->m_last_effective_address = addr + (NUM_THREADS - 1) * 4;
    thread->m_last_memory_space = space;
  }
}

void ssy_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // TODO: add implementation
}

void st_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();  // may be scalar or vector of regs
  unsigned type = pI->get_type();
  ptx_reg_t addr_reg = thread->get_operand_value(dst, dst, type, thread, 1);
  ptx_reg_t data;
  memory_space_t space = pI->get_space();
  normalize_scoped_shared_space(space, pI);
  unsigned vector_spec = pI->get_vector();

  memory_space *mem = NULL;
  // CRITICAL: Use 64-bit address (u64) instead of 32-bit (u32)
  // With GLOBAL_HEAP_START=0xC00000000 and modern GPUs (e.g., RTX 5090 with
  // 170 SMs), generic addresses can exceed 32-bit range. Using u32 here would
  // truncate addresses and cause incorrect memory accesses.
  addr_t addr = addr_reg.u64;

  decode_space(space, thread, dst, mem, addr);

  size_t size;
  int t;
  type_info_key::type_decode(type, size, t);

  // mask to shared memory address range
  if (space == shared_space) {
    addr &= 0x00000000FFFFFFFF;
  }
  if (thread->m_dsm_remote) thread->m_dsm_offset = addr;

  auto try_dsm_store = [&](const void *bytes, size_t nbytes) -> bool {
    if (dsm_note_fabric(thread, pI, flash_gpgpu_sim::dsm_op_kind::store, bytes,
                        nbytes))
      return true;
    if (thread->m_dsm_remote && nbytes > 0)
      flash_gpgpu_sim::abort_dsm_disabled("store", thread->get_hw_sid(), addr);
    return false;
  };
  
  if (!vector_spec) {
    if (src1.is_vector() && src1.get_vect_nelem() == 1) {
      thread->get_vector_operand_values(src1, &data, 1);
    } else {
      data = thread->get_operand_value(src1, dst, type, thread, 1);
    }
    if (!try_dsm_store(&data.s64, size / 8)) {
      mem->write(addr, size / 8, &data.s64, thread, pI);
    }

    if (type == F32_TYPE) {
      GPPRINTF_INST_EXEC(
          PTX_INST_EXEC, "st: space %p type %s addr %llx data %.3f inst %s\n",
          mem, decode_token(type), addr, data.f32, pI->to_string().c_str());
    } else {
      GPPRINTF_INST_EXEC(
          PTX_INST_EXEC, "st: space %p type %s addr %llx data %llu inst %s\n",
          mem, decode_token(type), addr, data.u64, pI->to_string().c_str());
    }

  } else {
    unsigned vector_width = 0;
    if (vector_spec == V2_TYPE) vector_width = 2;
    if (vector_spec == V3_TYPE) vector_width = 3;
    if (vector_spec == V4_TYPE) vector_width = 4;
    if (vector_spec == V8_TYPE) vector_width = 8;
    assert(vector_width == src1.get_vect_nelem());

    ptx_reg_t values[8] = {};
    thread->get_vector_operand_values(src1, values, vector_width);
    const size_t element_bytes = size / 8;
    // Preserve the upstream DSM transaction for valid contiguous shared
    // vectors. Sink operands are a global-memory form in PTX 8.8.
    uint8_t buffer[8 * sizeof(uint64_t)] = {};
    for (unsigned i = 0; i < vector_width; ++i)
      memcpy(buffer + i * element_bytes, &values[i].s64, element_bytes);
    if (!try_dsm_store(buffer, vector_width * element_bytes)) {
      for (unsigned i = 0; i < vector_width; ++i) {
        if (src1.vector_element_is_sink(i)) continue;
        mem->write(addr + i * element_bytes, element_bytes, &values[i].s64,
                   thread, pI);
      }
    }
  }
  thread->m_last_effective_address = addr;
  thread->m_last_memory_space = space;
}

void sub_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t data;
  int overflow = 0;
  int carry = 0;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  ptx_reg_t src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  ptx_reg_t src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);

  // performs addition. Sets carry and overflow if needed.
  // the constant is added in during subtraction so the carry bit is set
  // properly.
  switch (i_type) {
    case S8_TYPE:
      data.s64 = (src1_data.s64 & 0xFF) - (src2_data.s64 & 0xFF) + 0x100;
      if (((src1_data.s64 & 0x80) - (src2_data.s64 & 0x80)) != 0) {
        overflow = ((src1_data.s64 & 0x80) - (data.s64 & 0x80)) == 0 ? 0 : 1;
      }
      carry = (data.s32 & 0x100) >> 8;
      break;
    case S16_TYPE:
      data.s64 = (src1_data.s64 & 0xFFFF) - (src2_data.s64 & 0xFFFF) + 0x10000;
      if (((src1_data.s64 & 0x8000) - (src2_data.s64 & 0x8000)) != 0) {
        overflow =
            ((src1_data.s64 & 0x8000) - (data.s64 & 0x8000)) == 0 ? 0 : 1;
      }
      carry = (data.s32 & 0x10000) >> 16;
      break;
    case S32_TYPE:
      data.s64 = (src1_data.s64 & 0xFFFFFFFF) - (src2_data.s64 & 0xFFFFFFFF) +
                 0x100000000;
      if (((src1_data.s64 & 0x80000000) - (src2_data.s64 & 0x80000000)) != 0) {
        overflow = ((src1_data.s64 & 0x80000000) - (data.s64 & 0x80000000)) == 0
                       ? 0
                       : 1;
      }
      carry = ((data.u64) >> 32) & 0x0001;
      break;
    case S64_TYPE:
      data.s64 = src1_data.s64 - src2_data.s64;
      break;
    case B8_TYPE:
    case U8_TYPE:
      data.u64 = (src1_data.u64 & 0xFF) - (src2_data.u64 & 0xFF) + 0x100;
      carry = (data.u64 & 0x100) >> 8;
      break;
    case B16_TYPE:
    case U16_TYPE:
      data.u64 = (src1_data.u64 & 0xFFFF) - (src2_data.u64 & 0xFFFF) + 0x10000;
      carry = (data.u64 & 0x10000) >> 16;
      break;
    case B32_TYPE:
    case U32_TYPE:
      data.u64 = (src1_data.u64 & 0xFFFFFFFF) - (src2_data.u64 & 0xFFFFFFFF) +
                 0x100000000;
      carry = (data.u64 & 0x100000000) >> 32;
      break;
    case B64_TYPE:
    case U64_TYPE:
      data.u64 = src1_data.u64 - src2_data.u64;
      break;
    case F16_TYPE:
      data.f16 = src1_data.f16 - src2_data.f16;
      break;  // assert(0); break;
    case F32X2_TYPE: {
      uint32_t s1lo = static_cast<uint32_t>(src1_data.u64 & 0xFFFFFFFFu);
      uint32_t s1hi = static_cast<uint32_t>(src1_data.u64 >> 32);
      uint32_t s2lo = static_cast<uint32_t>(src2_data.u64 & 0xFFFFFFFFu);
      uint32_t s2hi = static_cast<uint32_t>(src2_data.u64 >> 32);
      uint32_t rlo_b = bits_from_f32(f32_from_bits(s1lo) - f32_from_bits(s2lo));
      uint32_t rhi_b = bits_from_f32(f32_from_bits(s1hi) - f32_from_bits(s2hi));
      data.u64 = (static_cast<uint64_t>(rhi_b) << 32) | static_cast<uint64_t>(rlo_b);
      break;
    }
    case F32_TYPE:
      data.f32 = src1_data.f32 - src2_data.f32;
      break;
    case F64_TYPE:
    case FF64_TYPE:
      data.f64 = src1_data.f64 - src2_data.f64;
      break;
    default:
      assert(0);
      break;
  }

  thread->set_operand_value(dst, data, i_type, thread, pI, overflow, carry);
}

void nop_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // Do nothing
}

void subc_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  inst_not_implemented(pI);
}
// ---------------------------------------------------------------------------
// Texture and surface objects / references.
//
// PTX surface instructions (suld/sust/sured/suq), texture fetch
// (tex/tld4) and texture query (txq) resolve their first operand
// through the gpgpu_t registry: a register operand holds an opaque
// cudaTextureObject_t/cudaSurfaceObject_t handle created by
// cudaCreateTextureObject/cudaCreateSurfaceObject (or the driver
// equivalents), while a named operand is a legacy .texref/.surfref
// binding.  Backing storage is the cudaArray's device allocation in
// global memory (linear/pitch2D resources synthesize an array view
// over the caller's allocation), so surface stores are visible to
// later texture fetches, plain loads and cudaMemcpyFromArray.
// ---------------------------------------------------------------------------
namespace {

struct ts_view {
  const tex_surf_object *obj;
  const struct cudaArray *array;
  cudaChannelFormatDesc desc;
  int width, height, depth;
  size_t pitch;       // bytes per row
  int texel_bytes;
  int channels;
  addr_t base;
};

int ts_channel_count(const cudaChannelFormatDesc &d) {
  return (d.x ? 1 : 0) + (d.y ? 1 : 0) + (d.z ? 1 : 0) + (d.w ? 1 : 0);
}

// Resource-view formats override the array channel descriptor.
bool ts_view_desc(int format, cudaChannelFormatDesc *desc) {
  struct F { int ch, bits, kind; };
  // cudaResourceViewFormat order; kind: 0 unsigned, 1 signed, 2 float.
  static const F kFormats[] = {
      {0, 0, 0}, {1, 8, 0},  {2, 8, 0},  {4, 8, 0},  {1, 8, 1},
      {2, 8, 1}, {4, 8, 1},  {1, 16, 0}, {2, 16, 0}, {4, 16, 0},
      {1, 16, 1}, {2, 16, 1}, {4, 16, 1}, {1, 32, 0}, {2, 32, 0},
      {4, 32, 0}, {1, 32, 1}, {2, 32, 1}, {4, 32, 1}, {1, 16, 2},
      {2, 16, 2}, {4, 16, 2}, {1, 32, 2}, {2, 32, 2}, {4, 32, 2},
  };
  if (format <= 0 || format >= (int)(sizeof(kFormats) / sizeof(kFormats[0])))
    return false;  // none or block-compressed: keep array descriptor
  const F &f = kFormats[format];
  desc->x = f.bits;
  desc->y = f.ch > 1 ? f.bits : 0;
  desc->z = f.ch > 2 ? f.bits : 0;
  desc->w = f.ch > 3 ? f.bits : 0;
  desc->f = f.kind == 0 ? cudaChannelFormatKindUnsigned
            : f.kind == 1 ? cudaChannelFormatKindSigned
                          : cudaChannelFormatKindFloat;
  return true;
}

const tex_surf_object *ts_resolve(const ptx_instruction *pI,
                                  ptx_thread_info *thread,
                                  const operand_info &op, bool is_surface) {
  gpgpu_t *gpu = thread->get_gpu();
  const tex_surf_object *obj = NULL;
  // Query instructions spell the object as [%rd], which the parser
  // records as a memory operand over the handle register; the other
  // forms carry the handle as a plain register operand.
  if (op.is_reg() ||
      (op.is_memory_operand() && op.get_symbol() &&
       op.get_symbol()->is_reg())) {
    ptx_reg_t v = thread->get_operand_value(op, pI->dst(), B64_TYPE, thread, 1);
    obj = gpu->lookup_tex_surf_object(v.u64);
    if (!obj) {
      // Legacy indirect reference: the register holds the address of
      // the .texref/.surfref symbol.
      symbol *sym = thread->get_symbol_table()->lookup_by_addr(v.u64);
      if (sym) obj = gpu->get_named_tex_surf_object(sym->name());
    }
  } else {
    obj = gpu->get_named_tex_surf_object(op.name());
  }
  if (!obj || !obj->array) {
    printf(
        "GPGPU-Sim PTX: ERROR: %s operand is not a bound %s object or "
        "reference\n",
        g_opcode_string[pI->get_opcode()], is_surface ? "surface" : "texture");
    fflush(stdout);
    abort();
  }
  return obj;
}

ts_view ts_make_view(const tex_surf_object *obj, int level) {
  ts_view v;
  v.obj = obj;
  const struct cudaArray *array = obj->array;
  if (array->levels && array->num_levels > 0) {
    int lv = level;
    if (lv < 0) lv = 0;
    if (lv >= (int)array->num_levels) lv = (int)array->num_levels - 1;
    array = array->levels[lv];
  }
  v.array = array;
  v.desc = array->desc;
  ts_view_desc(obj->view_format, &v.desc);
  v.width = obj->view_width ? (int)obj->view_width : array->width;
  v.height = obj->view_height ? (int)obj->view_height : array->height;
  v.depth = obj->view_depth ? (int)obj->view_depth : array->depth;
  if (v.height <= 0) v.height = 1;
  if (v.depth <= 0) v.depth = 1;
  v.texel_bytes = (v.desc.x + v.desc.y + v.desc.z + v.desc.w) / 8;
  if (v.texel_bytes <= 0) v.texel_bytes = 4;
  v.channels = ts_channel_count(v.desc);
  v.pitch = array->pitch ? array->pitch : (size_t)v.width * v.texel_bytes;
  v.base = array->devPtr ? (addr_t)(size_t)array->devPtr
                         : (addr_t)(unsigned)array->devPtr32;
  return v;
}

int ts_type_bytes(int type) {
  switch (type) {
    case B8_TYPE: case U8_TYPE: case S8_TYPE: return 1;
    case B16_TYPE: case U16_TYPE: case S16_TYPE: case F16_TYPE: return 2;
    case B64_TYPE: case U64_TYPE: case S64_TYPE: case F64_TYPE:
    case FF64_TYPE: return 8;
    default: return 4;
  }
}

// Surface coordinate decode.  x_scale converts the lowest-dimension
// coordinate to bytes: 1 for .b (byte addressing), the texel size
// for formatted .p loads/stores (sample addressing), and the
// reduction type size for sured.p (PTX scales its sample coordinate
// by the .ctype size).  Returns false when the access is out of
// bounds under .zero; aborts on an out-of-bounds .trap, matching a
// hardware trap with no handler.  No surface instruction reports
// bounds through a predicate destination.
bool ts_surface_addr(const ptx_instruction *pI, const ts_view &v,
                     const int32_t coords[4], int access_bytes,
                     int x_scale, addr_t *addr) {
  unsigned geom = pI->dimension();
  // PTX array geometries put the layer first: a1d {layer, x},
  // a2d {layer, x, y}, acube {layer, x, y, face}; cube is {x, y, face}.
  int xi = (geom == GEOM_MODIFIER_A1D || geom == GEOM_MODIFIER_A2D ||
            geom == GEOM_MODIFIER_ACUBE)
               ? 1
               : 0;
  int64_t x_bytes = (int64_t)coords[xi] * x_scale;
  int64_t y = 0, layer = 0;
  switch (geom) {
    case GEOM_MODIFIER_1D: break;
    case GEOM_MODIFIER_2D: y = coords[1]; break;
    case GEOM_MODIFIER_3D: y = coords[1]; layer = coords[2]; break;
    case GEOM_MODIFIER_A1D: layer = coords[0]; break;
    case GEOM_MODIFIER_A2D: layer = coords[0]; y = coords[2]; break;
    case GEOM_MODIFIER_CUBE: y = coords[1]; layer = coords[2]; break;
    case GEOM_MODIFIER_ACUBE:
      layer = coords[3] + 6LL * coords[0];
      y = coords[2];
      break;
    default: y = coords[1]; break;  // no geom modifier: 2D
  }
  int64_t width_bytes = (int64_t)v.width * v.texel_bytes;
  bool oob = x_bytes < 0 || x_bytes + access_bytes > width_bytes || y < 0 ||
             y >= v.height || layer < 0 || layer >= v.depth;
  if (oob) {
    if (pI->boundary_mode() == 1) {  // clamp
      if (x_bytes < 0) x_bytes = 0;
      if (x_bytes + access_bytes > width_bytes)
        x_bytes = width_bytes - access_bytes;
      if (x_bytes < 0) x_bytes = 0;
      y = y < 0 ? 0 : (y >= v.height ? v.height - 1 : y);
      layer = layer < 0 ? 0 : (layer >= v.depth ? v.depth - 1 : layer);
    } else if (pI->boundary_mode() == 2) {
      return false;  // .zero: loads return zero, stores are dropped
    } else {
      printf(
          "GPGPU-Sim PTX: ERROR: surface access out of bounds "
          "(x=%lld y=%lld layer=%lld, extent %dx%dx%d) with .trap "
          "boundary mode\n",
          (long long)x_bytes, (long long)y, (long long)layer, v.width,
          v.height, v.depth);
      fflush(stdout);
      abort();
    }
  }
  *addr = v.base + (addr_t)((layer * v.height + y) * (int64_t)v.pitch +
                            x_bytes);
  return true;
}

void ts_read_coords(const ptx_instruction *pI, ptx_thread_info *thread,
                    const operand_info &op, ptx_reg_t regs[4]) {
  for (int i = 0; i < 4; i++) regs[i].u64 = 0;
  if (op.is_vector()) {
    unsigned n = op.get_vect_nelem();
    if (n > 4) n = 4;
    thread->get_vector_operand_values(op, regs, n);
  } else {
    regs[0] = thread->get_operand_value(op, pI->dst(), S32_TYPE, thread, 1);
  }
}

void ts_write_dst(const ptx_instruction *pI, ptx_thread_info *thread,
                  const operand_info &dst, const ptx_reg_t *values,
                  unsigned nelem) {
  if (dst.is_vector()) {
    thread->set_vector_operand_values(dst, values, nelem);
  } else {
    thread->set_operand_value(dst, values[0], pI->get_type(), thread, pI);
  }
}

unsigned ts_dst_nelem(const operand_info &dst) {
  if (!dst.is_vector()) return 1;
  unsigned n = dst.get_vect_nelem();
  return n > 4 ? 4 : n;
}

// Formatted (.p) surface access converts between 32-bit register
// values and the surface sample format.  The register interpretation
// follows the format kind: f32 for float/normalized formats, u32 for
// unsigned integer, s32 for signed integer.  (Plain unsigned/signed
// channel descriptors are integer formats; normalized formats carry
// their own descriptor kinds.)
bool ts_unsigned_normalized(const ts_view &v) {
  return v.desc.f >= cudaChannelFormatKindUnsignedNormalized8X1 &&
         v.desc.f <= cudaChannelFormatKindUnsignedNormalized16X4;
}

bool ts_signed_normalized(const ts_view &v) {
  return v.desc.f >= cudaChannelFormatKindSignedNormalized8X1 &&
         v.desc.f <= cudaChannelFormatKindSignedNormalized16X4;
}

uint64_t ts_formatted_to_channel(const ts_view &v, int bits,
                                 const ptx_reg_t &value) {
  if (v.desc.f == cudaChannelFormatKindFloat) {
    if (bits == 16) return f16_bits_from_f32(value.f32, RN_OPTION);
    if (bits == 64) {
      double d = value.f32;
      uint64_t raw;
      memcpy(&raw, &d, 8);
      return raw;
    }
    return value.u32;
  }
  if (ts_unsigned_normalized(v)) {
    double f = value.f32;
    if (!(f > 0.0)) f = 0.0;  // also maps NaN to 0
    if (f > 1.0) f = 1.0;
    return (uint64_t)llround(f * (double)((1ULL << bits) - 1));
  }
  if (ts_signed_normalized(v)) {
    double f = value.f32;
    if (!(f >= -1.0)) f = -1.0;
    if (f > 1.0) f = 1.0;
    int64_t scale = (1LL << (bits - 1)) - 1;
    return (uint64_t)(llround(f * (double)scale) &
                      (int64_t)((1ULL << bits) - 1));
  }
  if (v.desc.f == cudaChannelFormatKindSigned) {
    int64_t lo = -(1LL << (bits - 1));
    int64_t hi = (1LL << (bits - 1)) - 1;
    int64_t s = value.s32;
    if (s < lo) s = lo;
    if (s > hi) s = hi;
    return (uint64_t)s & ((1ULL << bits) - 1);
  }
  uint64_t hi = bits >= 32 ? 0xffffffffULL : ((1ULL << bits) - 1);
  return value.u32 > hi ? hi : value.u32;
}

// Inverse conversion for a formatted load.  The destination type
// selects the register interpretation; .b32 takes the format's
// natural interpretation (f32 bits for float/normalized, s32 for
// signed, u32 otherwise).
ptx_reg_t ts_channel_to_formatted(const ts_view &v, int bits, uint64_t raw,
                                  int type) {
  ptx_reg_t result;
  result.u64 = 0;
  double as_float;
  int64_t as_signed;
  uint64_t as_unsigned;
  if (v.desc.f == cudaChannelFormatKindFloat) {
    if (bits == 16) {
      as_float = (double)f32_from_f16_bits((uint16_t)raw);
    } else if (bits == 64) {
      memcpy(&as_float, &raw, 8);
    } else {
      uint32_t u = (uint32_t)raw;
      float f;
      memcpy(&f, &u, 4);
      as_float = f;
    }
    as_signed = (int64_t)as_float;
    as_unsigned = as_float > 0.0 ? (uint64_t)as_float : 0;
  } else if (ts_unsigned_normalized(v)) {
    as_unsigned = raw;
    as_signed = (int64_t)raw;
    as_float = (double)raw / (double)((1ULL << bits) - 1);
  } else if (ts_signed_normalized(v) ||
             v.desc.f == cudaChannelFormatKindSigned) {
    as_signed = bits == 8 ? (int8_t)raw
                : bits == 16 ? (int16_t)raw
                             : (int32_t)raw;
    as_unsigned = (uint64_t)(uint32_t)as_signed;
    as_float = ts_signed_normalized(v)
                   ? std::max(-1.0, (double)as_signed /
                                         (double)((1LL << (bits - 1)) - 1))
                   : (double)as_signed;
  } else {
    as_unsigned = raw;
    as_signed = (int64_t)raw;
    as_float = (double)raw;
  }
  bool float_result =
      type == F32_TYPE ||
      (type == B32_TYPE &&
       (v.desc.f == cudaChannelFormatKindFloat ||
        ts_unsigned_normalized(v) || ts_signed_normalized(v)));
  if (float_result) {
    result.f32 = (float)as_float;
  } else if (type == S32_TYPE ||
             (type == B32_TYPE &&
              v.desc.f == cudaChannelFormatKindSigned)) {
    result.s32 = (int32_t)as_signed;
  } else {
    result.u32 = (uint32_t)as_unsigned;
  }
  return result;
}

}  // namespace

void suld_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &dst = pI->dst();
  const tex_surf_object *obj = ts_resolve(pI, thread, pI->src1(), true);
  ts_view v = ts_make_view(obj, 0);
  ptx_reg_t coords[4];
  ts_read_coords(pI, thread, pI->src2(), coords);
  int32_t c[4] = {coords[0].s32, coords[1].s32, coords[2].s32, coords[3].s32};
  unsigned nelem = ts_dst_nelem(dst);
  int elem_bytes = ts_type_bytes(pI->get_type());
  ptx_reg_t values[4];
  for (int i = 0; i < 4; i++) values[i].u64 = 0;
  addr_t addr = v.base;
  if (pI->sample_coord()) {
    // Legacy formatted load (suld.p.geom.v4.dtype): modern PTX only
    // has the unformatted suld.b form, but PTX written for older
    // targets still reaches the simulator's own PTX parser.  The x
    // coordinate is a sample offset; each present channel is
    // converted to the destination type and destination elements
    // for absent channels are left unwritten.
    if (dst.is_vector())
      thread->get_vector_operand_values(dst, values, nelem);
    bool in_bounds =
        ts_surface_addr(pI, v, c, v.texel_bytes, v.texel_bytes, &addr);
    if (in_bounds) {
      memory_space *mem = thread->get_global_memory();
      int bits[4] = {v.desc.x, v.desc.y, v.desc.z, v.desc.w};
      size_t offset = 0;
      for (unsigned ch = 0; ch < nelem && ch < 4; ch++) {
        if (!bits[ch]) continue;
        uint64_t raw = 0;
        mem->read(addr + offset, bits[ch] / 8, &raw);
        offset += bits[ch] / 8;
        values[ch] =
            ts_channel_to_formatted(v, bits[ch], raw, pI->get_type());
      }
    } else {
      // .zero boundary: present channels read as zero.
      int bits[4] = {v.desc.x, v.desc.y, v.desc.z, v.desc.w};
      for (unsigned ch = 0; ch < nelem && ch < 4; ch++)
        if (bits[ch]) values[ch].u64 = 0;
    }
  } else {
    // suld.b: unformatted load, x is a byte offset.
    bool in_bounds =
        ts_surface_addr(pI, v, c, (int)nelem * elem_bytes, 1, &addr);
    if (in_bounds) {
      memory_space *mem = thread->get_global_memory();
      for (unsigned i = 0; i < nelem; i++)
        mem->read(addr + i * elem_bytes, elem_bytes, &values[i].u64);
    }
  }
  thread->m_last_effective_address = addr;
  thread->m_last_memory_space = surf_space;
  ts_write_dst(pI, thread, dst, values, nelem);
}

void sust_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const tex_surf_object *obj = ts_resolve(pI, thread, pI->dst(), true);
  ts_view v = ts_make_view(obj, 0);
  ptx_reg_t coords[4];
  ts_read_coords(pI, thread, pI->src1(), coords);
  int32_t c[4] = {coords[0].s32, coords[1].s32, coords[2].s32, coords[3].s32};
  const operand_info &src = pI->src2();
  unsigned nelem = src.is_vector() ? src.get_vect_nelem() : 1;
  if (nelem > 4) nelem = 4;
  int elem_bytes = ts_type_bytes(pI->get_type());
  ptx_reg_t values[4];
  for (int i = 0; i < 4; i++) values[i].u64 = 0;
  if (src.is_vector())
    thread->get_vector_operand_values(src, values, nelem);
  else
    values[0] =
        thread->get_operand_value(src, src, pI->get_type(), thread, 1);
  addr_t addr = v.base;
  if (pI->sample_coord()) {
    // sust.p.geom.vec.b32: formatted store, x is a sample offset.
    // Source elements map to R,G,B,A; elements with no matching
    // surface channel are ignored and each written channel is
    // converted to the surface format.
    bool in_bounds =
        ts_surface_addr(pI, v, c, v.texel_bytes, v.texel_bytes, &addr);
    if (in_bounds) {
      memory_space *mem = thread->get_global_memory();
      int bits[4] = {v.desc.x, v.desc.y, v.desc.z, v.desc.w};
      size_t offset = 0;
      for (unsigned ch = 0; ch < nelem && ch < 4; ch++) {
        if (!bits[ch]) continue;
        uint64_t raw = ts_formatted_to_channel(v, bits[ch], values[ch]);
        mem->write(addr + offset, bits[ch] / 8, &raw, thread, pI);
        offset += bits[ch] / 8;
      }
    }
  } else {
    // sust.b: unformatted store, x is a byte offset.
    bool in_bounds =
        ts_surface_addr(pI, v, c, (int)nelem * elem_bytes, 1, &addr);
    if (in_bounds) {
      memory_space *mem = thread->get_global_memory();
      for (unsigned i = 0; i < nelem; i++)
        mem->write(addr + i * elem_bytes, elem_bytes, &values[i].u64,
                   thread, pI);
    }
  }
  thread->m_last_effective_address = addr;
  thread->m_last_memory_space = surf_space;
}

void sured_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const tex_surf_object *obj = ts_resolve(pI, thread, pI->dst(), true);
  ts_view v = ts_make_view(obj, 0);
  ptx_reg_t coords[4];
  ts_read_coords(pI, thread, pI->src1(), coords);
  int32_t c[4] = {coords[0].s32, coords[1].s32, coords[2].s32, coords[3].s32};
  int type = pI->get_type();
  int elem_bytes = ts_type_bytes(type);
  ptx_reg_t operand =
      thread->get_operand_value(pI->src2(), pI->src2(), type, thread, 1);
  addr_t addr = v.base;
  // sured.b takes a byte x coordinate; sured.p takes a sample x
  // coordinate scaled by the reduction type size (.b32/.b64).
  int x_scale = pI->sample_coord() ? elem_bytes : 1;
  bool in_bounds = ts_surface_addr(pI, v, c, elem_bytes, x_scale, &addr);
  thread->m_last_effective_address = addr;
  thread->m_last_memory_space = surf_space;
  if (!in_bounds) return;
  memory_space *mem = thread->get_global_memory();
  ptx_reg_t old;
  old.u64 = 0;
  mem->read(addr, elem_bytes, &old.u64);
  ptx_reg_t result = old;
  unsigned op = pI->get_atomic();
  // PTX sured types are integer/bit types only (add/min/max on
  // .u32/.s32/.u64/.s64, and/or on .b32); there is no float sured.
  // The float branch below only serves hand-written PTX that the
  // simulator's parser accepts anyway.
  bool is_float = type == F32_TYPE || type == F64_TYPE || type == FF64_TYPE;
  // sured.p's .b32/.b64 data is interpreted as signed or unsigned
  // according to the surface format (SINT vs UINT).
  bool is_signed = type == S32_TYPE || type == S64_TYPE || type == S16_TYPE ||
                   type == S8_TYPE ||
                   (pI->sample_coord() &&
                    v.desc.f == cudaChannelFormatKindSigned);
  if (is_float) {
    double a = type == F32_TYPE ? old.f32 : old.f64;
    double b = type == F32_TYPE ? operand.f32 : operand.f64;
    double r = a;
    switch (op) {
      case ATOMIC_ADD: r = a + b; break;
      case ATOMIC_MIN: r = a < b ? a : b; break;
      case ATOMIC_MAX: r = a > b ? a : b; break;
      case ATOMIC_EXCH: r = b; break;
      default:
        printf("GPGPU-Sim PTX: ERROR: unsupported sured float op\n");
        abort();
    }
    if (type == F32_TYPE) result.f32 = (float)r; else result.f64 = r;
  } else if (elem_bytes == 8) {
    uint64_t a = old.u64, b = operand.u64, r = a;
    switch (op) {
      case ATOMIC_ADD: r = a + b; break;
      case ATOMIC_AND: r = a & b; break;
      case ATOMIC_OR: r = a | b; break;
      case ATOMIC_XOR: r = a ^ b; break;
      case ATOMIC_EXCH: r = b; break;
      case ATOMIC_MIN:
        r = is_signed ? (uint64_t)std::min((int64_t)a, (int64_t)b)
                      : std::min(a, b);
        break;
      case ATOMIC_MAX:
        r = is_signed ? (uint64_t)std::max((int64_t)a, (int64_t)b)
                      : std::max(a, b);
        break;
      case ATOMIC_INC: r = a + 1; break;
      case ATOMIC_DEC: r = a - 1; break;
      default:
        printf("GPGPU-Sim PTX: ERROR: unsupported sured op\n");
        abort();
    }
    result.u64 = r;
  } else {
    uint32_t mask = elem_bytes == 4 ? 0xffffffffu
                    : elem_bytes == 2 ? 0xffffu : 0xffu;
    uint32_t a = old.u32 & mask, b = operand.u32 & mask, r = a;
    auto sign_extend = [&](uint32_t x) -> int32_t {
      if (elem_bytes == 4) return (int32_t)x;
      if (elem_bytes == 2) return (int16_t)x;
      return (int8_t)x;
    };
    switch (op) {
      case ATOMIC_ADD: r = a + b; break;
      case ATOMIC_AND: r = a & b; break;
      case ATOMIC_OR: r = a | b; break;
      case ATOMIC_XOR: r = a ^ b; break;
      case ATOMIC_EXCH: r = b; break;
      case ATOMIC_MIN:
        r = is_signed ? (uint32_t)std::min(sign_extend(a), sign_extend(b))
                      : std::min(a, b);
        break;
      case ATOMIC_MAX:
        r = is_signed ? (uint32_t)std::max(sign_extend(a), sign_extend(b))
                      : std::max(a, b);
        break;
      case ATOMIC_INC: r = a + 1; break;
      case ATOMIC_DEC: r = a - 1; break;
      default:
        printf("GPGPU-Sim PTX: ERROR: unsupported sured op\n");
        abort();
    }
    result.u64 = r & mask;
  }
  mem->write(addr, elem_bytes, &result.u64, thread, pI);
}

namespace {

void ts_query(const ptx_instruction *pI, ptx_thread_info *thread,
                   bool is_surface) {
  const operand_info &dst = pI->dst();
  const tex_surf_object *obj = ts_resolve(pI, thread, pI->src1(), is_surface);
  ts_view v = ts_make_view(obj, 0);
  ptx_reg_t data;
  data.u64 = 0;
  bool is_float = false;
  switch (pI->query_kind()) {
    case QUERY_WIDTH_OPTION: data.u32 = (unsigned)v.width; break;
    case QUERY_HEIGHT_OPTION: data.u32 = (unsigned)v.height; break;
    case QUERY_DEPTH_OPTION: data.u32 = (unsigned)v.depth; break;
    case QUERY_CHANNEL_DATA_TYPE_OPTION:
      // PTX: 0 = unsigned, 1 = signed, 2 = float.
      data.u32 = v.desc.f == cudaChannelFormatKindUnsigned ? 0
                 : v.desc.f == cudaChannelFormatKindSigned ? 1 : 2;
      break;
    case QUERY_CHANNEL_ORDER_OPTION:
      // PTX: 0 = one channel, 1 = two channels, 2 = four channels.
      data.u32 = v.channels <= 1 ? 0 : v.channels == 2 ? 1 : 2;
      break;
    case QUERY_NORMALIZED_COORDS_OPTION:
      data.u32 = obj->normalized_coords ? 1 : 0;
      break;
    case QUERY_FILTER_MODE_OPTION: data.u32 = (unsigned)obj->filter_mode; break;
    case QUERY_ADDRESS_MODE_0_OPTION:
      data.u32 = (unsigned)obj->address_mode[0];
      break;
    case QUERY_ADDRESS_MODE_1_OPTION:
      data.u32 = (unsigned)obj->address_mode[1];
      break;
    case QUERY_ADDRESS_MODE_2_OPTION:
      data.u32 = (unsigned)obj->address_mode[2];
      break;
    case QUERY_MIPMAP_FILTER_MODE_OPTION:
      data.u32 = (unsigned)obj->mipmap_filter_mode;
      break;
    case QUERY_MAX_ANISOTROPY_OPTION: data.u32 = obj->max_anisotropy; break;
    case QUERY_MIPMAP_LEVEL_CLAMP_OPTION:
    case QUERY_MIN_MIPMAP_LEVEL_CLAMP_OPTION:
      data.f32 = obj->min_mipmap_level_clamp;
      is_float = true;
      break;
    case QUERY_MAX_MIPMAP_LEVEL_CLAMP_OPTION:
      data.f32 = obj->max_mipmap_level_clamp;
      is_float = true;
      break;
    case QUERY_FORCE_UNNORMALIZED_OPTION: data.u32 = 0; break;
    default: data.u32 = 0; break;
  }
  (void)is_float;
  thread->m_last_effective_address = v.base;
  thread->m_last_memory_space = is_surface ? surf_space : tex_space;
  thread->set_operand_value(dst, data, pI->get_type(), thread, pI);
}

}  // namespace

void suq_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ts_query(pI, thread, true);
}

union intfloat {
  int a;
  float b;
};

float reduce_precision(float x, unsigned bits) {
  intfloat tmp;
  tmp.b = x;
  int v = tmp.a;
  int man = v & ((1 << 23) - 1);
  int mask = ((1 << bits) - 1) << (23 - bits);
  int nv = (v & ((-1) - ((1 << 23) - 1))) | (mask & man);
  tmp.a = nv;
  float result = tmp.b;
  return result;
}

unsigned wrap(unsigned x, unsigned y, unsigned mx, unsigned my,
              size_t elem_size) {
  unsigned nx = (mx + x) % mx;
  unsigned ny = (my + y) % my;
  return nx + mx * ny;
}

unsigned clamp(unsigned x, unsigned y, unsigned mx, unsigned my,
               size_t elem_size) {
  unsigned nx = x;
  while (nx >= mx) nx -= elem_size;
  unsigned ny = (y >= my) ? my - 1 : y;
  return nx + mx * ny;
}

typedef unsigned (*texAddr_t)(unsigned x, unsigned y, unsigned mx, unsigned my,
                              size_t elem_size);
float tex_linf_sampling(memory_space *mem, unsigned tex_array_base, int x,
                        int y, unsigned int width, unsigned int height,
                        size_t elem_size, float alpha, float beta,
                        texAddr_t b_lim) {
  float Tij;
  float Ti1j;
  float Tij1;
  float Ti1j1;

  mem->read(tex_array_base + b_lim(x, y, width, height, elem_size), 4, &Tij);
  mem->read(tex_array_base + b_lim(x + elem_size, y, width, height, elem_size),
            4, &Ti1j);
  mem->read(tex_array_base + b_lim(x, y + 1, width, height, elem_size), 4,
            &Tij1);
  mem->read(
      tex_array_base + b_lim(x + elem_size, y + 1, width, height, elem_size), 4,
      &Ti1j1);

  float sample = (1 - alpha) * (1 - beta) * Tij + alpha * (1 - beta) * Ti1j +
                 (1 - alpha) * beta * Tij1 + alpha * beta * Ti1j1;

  return sample;
}

float textureNormalizeElementSigned(int element, int bits) {
  if (bits) {
    int maxN = (1 << bits) - 1;
    // removing upper bits
    element &= maxN;
    // normalizing the number to [-1.0,1.0]
    maxN >>= 1;
    float output = (float)element / maxN;
    if (output < -1.0f) output = -1.0f;
    return output;
  } else {
    return 0.0f;
  }
}

float textureNormalizeElementUnsigned(unsigned int element, int bits) {
  if (bits) {
    unsigned int maxN = (1 << bits) - 1;
    // removing upper bits and normalizing the number to [0.0,1.0]
    return (float)(element & maxN) / maxN;
  } else {
    return 0.0f;
  }
}

void textureNormalizeOutput(const struct cudaChannelFormatDesc &desc,
                            ptx_reg_t &datax, ptx_reg_t &datay,
                            ptx_reg_t &dataz, ptx_reg_t &dataw) {
  if (desc.f == cudaChannelFormatKindSigned) {
    datax.f32 = textureNormalizeElementSigned(datax.s32, desc.x);
    datay.f32 = textureNormalizeElementSigned(datay.s32, desc.y);
    dataz.f32 = textureNormalizeElementSigned(dataz.s32, desc.z);
    dataw.f32 = textureNormalizeElementSigned(dataw.s32, desc.w);
  } else if (desc.f == cudaChannelFormatKindUnsigned) {
    datax.f32 = textureNormalizeElementUnsigned(datax.u32, desc.x);
    datay.f32 = textureNormalizeElementUnsigned(datay.u32, desc.y);
    dataz.f32 = textureNormalizeElementUnsigned(dataz.u32, desc.z);
    dataw.f32 = textureNormalizeElementUnsigned(dataw.u32, desc.w);
  } else {
    assert(0 &&
           "Undefined texture read mode: cudaReadModeNormalizedFloat expect "
           "integer elements");
  }
}

namespace {

// Fetch one texel as raw channel values plus float conversion.
// Returns false for a border-addressed texel (border color applies).
bool ts_fetch_texel(ptx_thread_info *thread, const ts_view &v, int x, int y,
                    int layer, uint64_t raw[4], double flt[4]) {
  for (int i = 0; i < 4; i++) { raw[i] = 0; flt[i] = 0.0; }
  if (x < 0 || x >= v.width || y < 0 || y >= v.height || layer < 0 ||
      layer >= v.depth)
    return false;
  addr_t addr = v.base + (addr_t)(((int64_t)layer * v.height + y) *
                                      (int64_t)v.pitch +
                                  (int64_t)x * v.texel_bytes);
  memory_space *mem = thread->get_global_memory();
  int bits[4] = {v.desc.x, v.desc.y, v.desc.z, v.desc.w};
  size_t offset = 0;
  for (int ch = 0; ch < 4; ch++) {
    if (!bits[ch]) continue;
    int bytes = bits[ch] / 8;
    uint64_t value = 0;
    mem->read(addr + offset, bytes, &value);
    offset += bytes;
    raw[ch] = value;
    if (v.desc.f == cudaChannelFormatKindFloat) {
      if (bits[ch] == 16) {
        uint16_t h = (uint16_t)value;
        flt[ch] = (double)half_float::half(h);
      } else if (bits[ch] == 32) {
        uint32_t u = (uint32_t)value;
        float f;
        memcpy(&f, &u, 4);
        flt[ch] = f;
      } else {
        double d;
        memcpy(&d, &value, 8);
        flt[ch] = d;
      }
    } else if (v.obj->read_mode == 1) {
      // cudaReadModeNormalizedFloat
      if (v.desc.f == cudaChannelFormatKindSigned) {
        int64_t sv = bits[ch] == 8 ? (int8_t)value
                     : bits[ch] == 16 ? (int16_t)value
                                      : (int32_t)value;
        double denom = (double)((1LL << (bits[ch] - 1)) - 1);
        flt[ch] = sv / denom;
        if (flt[ch] < -1.0) flt[ch] = -1.0;
      } else {
        flt[ch] = (double)value / (double)((1ULL << bits[ch]) - 1);
      }
      if (v.obj->sRGB && ch < 3) {
        double c = flt[ch];
        flt[ch] = c <= 0.04045 ? c / 12.92
                               : pow((c + 0.055) / 1.055, 2.4);
      }
    } else {
      flt[ch] = v.desc.f == cudaChannelFormatKindSigned
                    ? (double)(bits[ch] == 8 ? (int8_t)value
                               : bits[ch] == 16 ? (int16_t)value
                                                : (int32_t)value)
                    : (double)value;
    }
  }
  // Missing channels read as 0, except alpha which reads as 1 for
  // normalized-float textures (CUDA texture fetch semantics).
  if (v.obj->read_mode == 1 && !v.desc.w) flt[3] = 1.0;
  return true;
}

// Address-mode transform for one axis.  Returns -1 for border.
int ts_address(int coord, int extent, int mode) {
  if (extent <= 0) return -1;
  switch (mode) {
    case 0: {  // wrap
      int r = coord % extent;
      return r < 0 ? r + extent : r;
    }
    case 2: {  // mirror
      int period = 2 * extent;
      int r = coord % period;
      if (r < 0) r += period;
      return r < extent ? r : period - 1 - r;
    }
    case 3:  // border
      return (coord < 0 || coord >= extent) ? -1 : coord;
    default:  // clamp
      return coord < 0 ? 0 : (coord >= extent ? extent - 1 : coord);
  }
}

void ts_sample_point(ptx_thread_info *thread, const ts_view &v, int x, int y,
                     int layer, uint64_t raw[4], double flt[4]) {
  int ax = ts_address(x, v.width, v.obj->address_mode[0]);
  int ay = ts_address(y, v.height, v.obj->address_mode[1]);
  int az = layer;
  if (v.depth > 1 && layer >= v.depth) az = v.depth - 1;
  if (az < 0) az = 0;
  if (ax < 0 || ay < 0 ||
      !ts_fetch_texel(thread, v, ax, ay, az, raw, flt)) {
    for (int i = 0; i < 4; i++) {
      raw[i] = 0;
      flt[i] = v.obj->border_color[i];
    }
  }
}

// Bilinear (or linear/trilinear handled by caller across levels)
// sample at texel-space coordinates (already denormalized).
void ts_sample_linear(ptx_thread_info *thread, const ts_view &v, double u,
                      double w, int layer, double flt[4]) {
  double fx = u - 0.5, fy = w - 0.5;
  int x0 = (int)floor(fx), y0 = (int)floor(fy);
  double ax = fx - x0, ay = fy - y0;
  if (v.height <= 1) { y0 = 0; ay = 0.0; }
  double acc[4] = {0, 0, 0, 0};
  for (int dy = 0; dy < 2; dy++) {
    for (int dx = 0; dx < 2; dx++) {
      double weight = (dx ? ax : 1.0 - ax) * (dy ? ay : 1.0 - ay);
      if (weight == 0.0) continue;
      uint64_t raw[4];
      double f[4];
      ts_sample_point(thread, v, x0 + dx, y0 + dy, layer, raw, f);
      for (int ch = 0; ch < 4; ch++) acc[ch] += weight * f[ch];
    }
  }
  for (int ch = 0; ch < 4; ch++) flt[ch] = acc[ch];
}

}  // namespace

void tex_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &dst = pI->dst();
  // Operand layout: dst, tex [, sampler], {coords} [, level/bias |
  // {gradx}, {grady}].  A sampler operand (separate sampler state)
  // is accepted; sampling state comes from the texture object, which
  // is where cudaCreateTextureObject recorded it.
  unsigned nops = pI->get_num_operands();
  unsigned coord_idx = 2;
  if (nops > 3 && !pI->operand_lookup(2).is_vector() &&
      pI->operand_lookup(3).is_vector())
    coord_idx = 3;
  const tex_surf_object *obj = ts_resolve(pI, thread, pI->src1(), false);
  ptx_reg_t coords[4];
  ts_read_coords(pI, thread, pI->operand_lookup(coord_idx), coords);

  unsigned geom = pI->dimension();
  int layer = 0;
  double u = 0, w = 0, z = 0;
  bool int_coords = false;
  {
    std::list<int> types = pI->get_scalar_type();
    int coord_type = types.size() > 1 ? types.back() : F32_TYPE;
    int_coords = coord_type == S32_TYPE || coord_type == U32_TYPE;
  }
  auto coord_f = [&](int i) {
    return int_coords ? (double)coords[i].s32 : (double)coords[i].f32;
  };
  switch (geom) {
    case GEOM_MODIFIER_1D: u = coord_f(0); break;
    case GEOM_MODIFIER_A1D: layer = coords[0].s32; u = coord_f(1); break;
    case GEOM_MODIFIER_3D:
      u = coord_f(0); w = coord_f(1); z = coord_f(2);
      break;
    case GEOM_MODIFIER_A2D:  // {layer, u, v}
      layer = coords[0].s32; u = coord_f(1); w = coord_f(2);
      break;
    case GEOM_MODIFIER_CUBE:
      u = coord_f(0); w = coord_f(1); z = coord_f(2);
      break;
    case GEOM_MODIFIER_ACUBE:  // {layer, dx, dy, dz}
      layer = coords[0].s32;
      u = coord_f(1); w = coord_f(2); z = coord_f(3);
      break;
    default:  // 2D
      u = coord_f(0); w = coord_f(1);
      break;
  }

  // Mipmap level from tex.level / tex.bias / tex.grad.  Bias and
  // gradients have no screen-space derivatives in the functional
  // model; bias shifts the base level and gradient magnitude gives
  // the level directly, both clamped to the object's mip range.
  double level = 0.0;
  ts_view base_view = ts_make_view(obj, 0);
  if (pI->tex_mode() == TEX_LEVEL_OPTION ||
      pI->tex_mode() == TEX_LEVEL_CLAMP_OPTION) {
    if (nops > coord_idx + 1) {
      ptx_reg_t lv = thread->get_operand_value(
          pI->operand_lookup(coord_idx + 1), dst, F32_TYPE, thread, 1);
      level = lv.f32;
    }
  } else if (pI->tex_mode() == TEX_BIAS_OPTION) {
    if (nops > coord_idx + 1) {
      ptx_reg_t lv = thread->get_operand_value(
          pI->operand_lookup(coord_idx + 1), dst, F32_TYPE, thread, 1);
      level = lv.f32 + obj->mipmap_level_bias;
    }
  } else if (pI->tex_mode() == TEX_GRAD_OPTION) {
    double rho = 0.0;
    for (unsigned gi = coord_idx + 1; gi < nops && gi <= coord_idx + 2;
         gi++) {
      ptx_reg_t g[4];
      ts_read_coords(pI, thread, pI->operand_lookup(gi), g);
      double gx = g[0].f32 * (obj->normalized_coords ? base_view.width : 1);
      double gy = g[1].f32 * (obj->normalized_coords ? base_view.height : 1);
      rho = std::max(rho, sqrt(gx * gx + gy * gy));
    }
    level = rho > 1.0 ? log2(rho) : 0.0;
    level += obj->mipmap_level_bias;
  }
  int max_level = obj->array->num_levels ? (int)obj->array->num_levels - 1 : 0;
  double level_lo = obj->min_mipmap_level_clamp;
  double level_hi = obj->max_mipmap_level_clamp > 0
                        ? obj->max_mipmap_level_clamp
                        : (double)max_level;
  if (level < level_lo) level = level_lo;
  if (level > level_hi) level = level_hi;
  if (level > max_level) level = max_level;
  if (level < 0) level = 0;

  auto sample_at_level = [&](int lv, uint64_t raw[4], double flt[4]) {
    ts_view v = ts_make_view(obj, lv);
    double su = u, sw = w, sz = z;
    int slayer = layer;
    if (geom == GEOM_MODIFIER_CUBE || geom == GEOM_MODIFIER_ACUBE) {
      // Direction vector -> face + uv (OpenGL cube map convention,
      // which CUDA cubemap textures follow).
      double ax = fabs(su), ay = fabs(sw), az = fabs(sz);
      double ma, sc, tc;
      int face;
      if (ax >= ay && ax >= az) {
        ma = ax;
        if (su >= 0) { face = 0; sc = -sz; tc = -sw; }
        else { face = 1; sc = sz; tc = -sw; }
      } else if (ay >= az) {
        ma = ay;
        if (sw >= 0) { face = 2; sc = su; tc = sz; }
        else { face = 3; sc = su; tc = -sz; }
      } else {
        ma = az;
        if (sz >= 0) { face = 4; sc = su; tc = -sw; }
        else { face = 5; sc = -su; tc = -sw; }
      }
      if (ma == 0) ma = 1;
      su = 0.5 * (sc / ma + 1.0);
      sw = 0.5 * (tc / ma + 1.0);
      slayer = face + 6 * layer;
      // Cube coordinates are always normalized.
      su *= v.width;
      sw *= v.height;
    } else if (obj->normalized_coords && !int_coords) {
      su *= v.width;
      sw *= v.height;
      sz *= v.depth;
    }
    bool linear = obj->filter_mode == 1 && !int_coords;
    if (linear && geom != GEOM_MODIFIER_3D) {
      double sample_w =
          geom == GEOM_MODIFIER_1D || geom == GEOM_MODIFIER_A1D ? 0.5 : sw;
      ts_sample_linear(thread, v, su, sample_w, slayer, flt);
      // Raw values are not meaningful under filtering; mirror the
      // nearest texel for integer destinations.
      double nearest[4];
      ts_sample_point(thread, v, (int)floor(su), (int)floor(sw), slayer,
                      raw, nearest);
    } else if (linear && geom == GEOM_MODIFIER_3D) {
      double fz = sz - 0.5;
      int z0 = (int)floor(fz);
      double az = fz - z0;
      double f0[4], f1[4];
      uint64_t r0[4];
      ts_sample_linear(thread, v, su, sw, z0, f0);
      ts_sample_linear(thread, v, su, sw, z0 + 1, f1);
      for (int ch = 0; ch < 4; ch++)
        flt[ch] = (1.0 - az) * f0[ch] + az * f1[ch];
      ts_sample_point(thread, v, (int)floor(su), (int)floor(sw),
                      (int)floor(sz), r0, f0);
      for (int ch = 0; ch < 4; ch++) raw[ch] = r0[ch];
    } else {
      int ix = (int)floor(su), iy = (int)floor(sw);
      int iz = geom == GEOM_MODIFIER_3D ? (int)floor(sz) : slayer;
      ts_sample_point(thread, v, ix, iy, iz, raw, flt);
    }
    thread->m_last_effective_address = v.base;
  };

  uint64_t raw[4];
  double flt[4];
  if (obj->mipmap_filter_mode == 1 && max_level > 0 &&
      level != floor(level)) {
    int l0 = (int)floor(level), l1 = l0 + 1;
    if (l1 > max_level) l1 = max_level;
    double f0[4], f1[4];
    uint64_t r0[4], r1[4];
    sample_at_level(l0, r0, f0);
    sample_at_level(l1, r1, f1);
    double t = level - l0;
    for (int ch = 0; ch < 4; ch++) {
      flt[ch] = (1.0 - t) * f0[ch] + t * f1[ch];
      raw[ch] = r0[ch];
    }
  } else {
    int lv = obj->mipmap_filter_mode == 1 ? (int)floor(level)
                                          : (int)floor(level + 0.5);
    sample_at_level(lv, raw, flt);
  }
  thread->m_last_memory_space = tex_space;

  unsigned nelem = dst.is_vector() ? dst.get_vect_nelem() : 1;
  if (nelem > 4) nelem = 4;
  int dst_type = pI->get_type();
  ptx_reg_t values[4];
  for (unsigned i = 0; i < 4; i++) {
    values[i].u64 = 0;
    if (dst_type == F32_TYPE) {
      values[i].f32 = (float)flt[i];
    } else if (dst_type == F16_TYPE) {
      values[i].f16 = (float)flt[i];
    } else if (dst_type == F64_TYPE || dst_type == FF64_TYPE) {
      values[i].f64 = flt[i];
    } else if (dst_type == S8_TYPE || dst_type == S16_TYPE ||
               dst_type == S32_TYPE || dst_type == S64_TYPE) {
      int bits = base_view.desc.x;
      int64_t sv = bits == 8 ? (int8_t)raw[i]
                   : bits == 16 ? (int16_t)raw[i]
                                : (int32_t)raw[i];
      values[i].s64 = sv;
    } else {
      values[i].u64 = raw[i];
    }
  }
  if (dst.is_vector())
    thread->set_vector_operand_values(dst, values, nelem);
  else
    thread->set_operand_value(dst, values[0], dst_type, thread, pI);
}

void tld4_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // Texture gather: the four texels around (u, v), one channel.
  const operand_info &dst = pI->dst();
  unsigned nops = pI->get_num_operands();
  unsigned coord_idx = 2;
  if (nops > 3 && !pI->operand_lookup(2).is_vector() &&
      pI->operand_lookup(3).is_vector())
    coord_idx = 3;
  const tex_surf_object *obj = ts_resolve(pI, thread, pI->src1(), false);
  ts_view v = ts_make_view(obj, 0);
  ptx_reg_t coords[4];
  ts_read_coords(pI, thread, pI->operand_lookup(coord_idx), coords);
  double u = coords[0].f32, w = coords[1].f32;
  if (obj->normalized_coords) {
    u *= v.width;
    w *= v.height;
  }
  int layer = pI->dimension() == GEOM_MODIFIER_A2D ? coords[2].s32 : 0;
  int x0 = (int)floor(u - 0.5), y0 = (int)floor(w - 0.5);
  // Gather footprint order: (0,1), (1,1), (1,0), (0,0) offsets.
  static const int kOffsets[4][2] = {{0, 1}, {1, 1}, {1, 0}, {0, 0}};
  int channel = pI->channel();
  ptx_reg_t values[4];
  for (int i = 0; i < 4; i++) {
    uint64_t raw[4];
    double flt[4];
    ts_sample_point(thread, v, x0 + kOffsets[i][0], y0 + kOffsets[i][1],
                    layer, raw, flt);
    values[i].u64 = 0;
    if (pI->get_type() == F32_TYPE)
      values[i].f32 = (float)flt[channel];
    else if (pI->get_type() == F16_TYPE)
      values[i].f16 = (float)flt[channel];
    else
      values[i].u64 = raw[channel];
  }
  thread->m_last_effective_address = v.base;
  thread->m_last_memory_space = tex_space;
  unsigned nelem = dst.is_vector() ? dst.get_vect_nelem() : 1;
  if (nelem > 4) nelem = 4;
  if (dst.is_vector())
    thread->set_vector_operand_values(dst, values, nelem);
  else
    thread->set_operand_value(dst, values[0], pI->get_type(), thread, pI);
}

void txq_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ts_query(pI, thread, false);
}

void trap_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  inst_not_implemented(pI);
}
void vabsdiff_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  inst_not_implemented(pI);
}
void vadd_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  inst_not_implemented(pI);
}
void vmad_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  inst_not_implemented(pI);
}

#define VMAX 0
#define VMIN 1

void vmax_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_mem_instruction(pI, thread, VMAX);
}
void vmin_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_mem_instruction(pI, thread, VMIN);
}
void vset_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  inst_not_implemented(pI);
}
void vshl_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  inst_not_implemented(pI);
}
void vshr_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  inst_not_implemented(pI);
}
void vsub_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  inst_not_implemented(pI);
}

void vote_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // Shader clusters execute concurrently when FLASH_GPGPU_SIM_OMP is
  // enabled.  Each host thread visits a warp's lanes serially, but function
  // statics were shared by all host threads and corrupted the cross-lane
  // accumulator (including the std::list) when two clusters voted at once.
  static thread_local bool first_in_warp = true;
  static thread_local bool and_all;
  static thread_local bool or_all;
  static thread_local unsigned int ballot_result;
  static thread_local std::list<ptx_thread_info *> threads_in_warp;
  static thread_local unsigned last_tid;

  if (first_in_warp) {
    first_in_warp = false;
    threads_in_warp.clear();
    and_all = true;
    or_all = false;
    ballot_result = 0;
    int offset = 31;
    while ((offset >= 0) && !pI->active(offset)) offset--;
    assert(offset >= 0);
    last_tid =
        (thread->get_hw_tid() - (thread->get_hw_tid() % pI->warp_size())) +
        offset;
  }

  ptx_reg_t src1_data;
  const operand_info &src1 = pI->src1();
  src1_data = thread->get_operand_value(src1, pI->dst(), PRED_TYPE, thread, 1);

  // predicate value was changed so the lowest bit being set means the zero flag
  // is set. As a result, the value of src1_data.pred must be inverted to get
  // proper behavior
  bool pred_value = !(src1_data.pred & 0x0001);
  bool invert = src1.is_neg_pred();

  threads_in_warp.push_back(thread);
  and_all &= (invert ^ pred_value);
  or_all |= (invert ^ pred_value);

  // vote.ballot
  if (invert ^ pred_value) {
    int lane_id = thread->get_hw_tid() % pI->warp_size();
    ballot_result |= (1 << lane_id);
  }

  if (thread->get_hw_tid() == last_tid) {
    if (pI->vote_mode() == ptx_instruction::vote_ballot) {
      ptx_reg_t data = ballot_result;
      for (std::list<ptx_thread_info *>::iterator t = threads_in_warp.begin();
           t != threads_in_warp.end(); ++t) {
        const operand_info &dst = pI->dst();
        (*t)->set_operand_value(dst, data, pI->get_type(), (*t), pI);
      }
    } else {
      bool pred_value = false;

      switch (pI->vote_mode()) {
        case ptx_instruction::vote_any:
          pred_value = or_all;
          break;
        case ptx_instruction::vote_all:
          pred_value = and_all;
          break;
        case ptx_instruction::vote_uni:
          pred_value = (or_all ^ and_all);
          break;
        default:
          abort();
      }
      ptx_reg_t data;
      data.pred = pred_value ? 0 : 1;  // the way ptxplus handles the zero flag,
                                       // 1 = false and 0 = true

      for (std::list<ptx_thread_info *>::iterator t = threads_in_warp.begin();
           t != threads_in_warp.end(); ++t) {
        const operand_info &dst = pI->dst();
        (*t)->set_operand_value(dst, data, PRED_TYPE, (*t), pI);
      }
    }
    first_in_warp = true;
  }
}

void activemask_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  active_mask_t l_activemask_bitset = pI->get_warp_active_mask();
  uint32_t l_activemask_uint =
      static_cast<uint32_t>(l_activemask_bitset.to_ulong());

  const operand_info &dst = pI->dst();
  thread->set_operand_value(dst, l_activemask_uint, U32_TYPE, thread, pI);
}

void xor_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);

  // the way ptxplus handles predicates: 1 = false and 0 = true
  if (i_type == PRED_TYPE)
    data.pred = ~(~(src1_data.pred) ^ ~(src2_data.pred));
  else
    data.u64 = src1_data.u64 ^ src2_data.u64;

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void inst_not_implemented(const ptx_instruction *pI) {
  printf(
      "GPGPU-Sim PTX: ERROR (%s:%u) instruction \"%s\" not (yet) implemented\n",
      pI->source_file(), pI->source_line(), pI->get_opcode_cstr());
  abort();
}

ptx_reg_t srcOperandModifiers(ptx_reg_t opData, operand_info opInfo,
                              operand_info dstInfo, unsigned type,
                              ptx_thread_info *thread) {
  ptx_reg_t result;
  memory_space *mem = NULL;
  size_t size;
  int t;
  result.u64 = 0;

  // complete other cases for reading from memory, such as reading from other
  // const memory
  if (opInfo.get_addr_space() == global_space) {
    mem = thread->get_global_memory();
    type_info_key::type_decode(type, size, t);
    mem->read(opData.u32, size / 8, &result.u64);
    if (type == S16_TYPE || type == S32_TYPE)
      sign_extend(result, size, dstInfo);
  } else if (opInfo.get_addr_space() == shared_space) {
    mem = thread->m_shared_mem;
    type_info_key::type_decode(type, size, t);
    mem->read(opData.u32, size / 8, &result.u64);

    if (type == S16_TYPE || type == S32_TYPE)
      sign_extend(result, size, dstInfo);

  } else if (opInfo.get_addr_space() == const_space) {
    mem = thread->get_global_memory();
    type_info_key::type_decode(type, size, t);

    mem->read((opData.u32 + opInfo.get_const_mem_offset()), size / 8,
              &result.u64);

    if (type == S16_TYPE || type == S32_TYPE)
      sign_extend(result, size, dstInfo);
  } else {
    result = opData;
  }

  if (opInfo.get_operand_lohi() == 1) {
    result.u64 = result.u64 & 0xFFFF;
  } else if (opInfo.get_operand_lohi() == 2) {
    result.u64 = (result.u64 >> 16) & 0xFFFF;
  }

  if (opInfo.get_operand_neg() == true) {
    result.f32 = -result.f32;
  }

  return result;
}

void video_mem_instruction(const ptx_instruction *pI, ptx_thread_info *thread,
                           int op_code) {
  const operand_info &dst = pI->dst();    // d
  const operand_info &src1 = pI->src1();  // a
  const operand_info &src2 = pI->src2();  // b
  const operand_info &src3 = pI->src3();  // c

  const unsigned i_type = pI->get_type();

  std::list<int> scalar_type;
  std::list<int> options;

  ptx_reg_t a, b, ta, tb, c, data;

  a = thread->get_operand_value(src1, dst, i_type, thread, 1);
  b = thread->get_operand_value(src2, dst, i_type, thread, 1);
  c = thread->get_operand_value(src3, dst, i_type, thread, 1);

  // TODO: implement this
  ta = a;
  tb = b;

  options = pI->get_options();
  assert(options.size() == 1);

  auto option = options.begin();
  assert(*option == ATOMIC_MAX || *option == ATOMIC_MIN);

  switch (i_type) {
    case S32_TYPE: {
      // assert all operands are S32_TYPE:
      scalar_type = pI->get_scalar_type();
      for (std::list<int>::iterator scalar = scalar_type.begin();
           scalar != scalar_type.end(); scalar++) {
        assert(*scalar == S32_TYPE);
      }
      assert(scalar_type.size() == 3);
      scalar_type.clear();

      switch (op_code) {
        case VMAX:
          data.s32 = MY_MAX_I(ta.s32, tb.s32);
          break;
        case VMIN:
          data.s32 = MY_MIN_I(ta.s32, tb.s32);
          break;
        default:
          assert(0);
      }

      switch (*option) {
        case ATOMIC_MAX:
          data.s32 = MY_MAX_I(data.s32, c.s32);
          break;
        case ATOMIC_MIN:
          data.s32 = MY_MIN_I(data.s32, c.s32);
          break;
        default:
          assert(0);  // not yet implemented
      }
      break;
    }
    default:
      assert(0);  // not yet implemented
  }

  thread->set_operand_value(dst, data, i_type, thread, pI);

  return;
}
