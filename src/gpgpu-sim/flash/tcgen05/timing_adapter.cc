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

#include "../tcgen05.h"
#include "transfer_timing.h"

#include "../../../cuda-sim/ptx_ir.h"
#include "../../shader.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>

class ptx_recognizer;
typedef void *yyscan_t;
#include "ptx.tab.h"

namespace flash_gpgpu_sim {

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
