// Copyright (c) 2009-2011, Tor M. Aamodt, Ali Bakhoda
// The University of British Columbia
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// Redistributions of source code must retain the above copyright notice, this
// list of conditions and the following disclaimer.
// Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution. Neither the name of
// The University of British Columbia nor the names of its contributors may be
// used to endorse or promote products derived from this software without
// specific prior written permission.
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

#ifndef opcodes_h_included
#define opcodes_h_included

enum opcode_t {
#define OP_DEF(OP, FUNC, STR, DST, CLASSIFICATION) OP,
#define OP_W_DEF(OP, FUNC, STR, DST, CLASSIFICATION) OP,
#include "opcodes.def"
  NUM_OPCODES
#undef OP_DEF
#undef OP_W_DEF
};

enum special_regs {
  CLOCK_REG,
  HALFCLOCK_ID,
  CLOCK64_REG,
  GLOBALTIMER_REG,
  CTAID_REG,
  ENVREG_REG,
  GRIDID_REG,
  LANEID_REG,
  LANEMASK_EQ_REG,
  LANEMASK_LE_REG,
  LANEMASK_LT_REG,
  LANEMASK_GE_REG,
  LANEMASK_GT_REG,
  NCTAID_REG,
  NTID_REG,
  NSMID_REG,
  NWARPID_REG,
  PM_REG,
  SMID_REG,
  TID_REG,
  WARPID_REG,
  WARPSZ_REG,
  // SM90+ Thread Block Cluster specials (PTX ISA 7.8+)
  // CLUSTER_CTA_RANK_REG is the flash name for %cluster_ctarank.
  CLUSTER_CTAID_REG,
  CLUSTER_NCTAID_REG,
  CLUSTER_CTA_RANK_REG,
  CLUSTER_NCTARANK_REG,
  CLUSTERID_REG,
  NCLUSTERID_REG,
  IS_EXPLICIT_CLUSTER_REG,
  CLOCK_HI_REG,
  PM64_REG,
  RESERVED_SMEM_OFFSET_REG,
  CURRENT_GRAPH_EXEC_REG,
  PERCTA_MEMORY_OFFSET_REG,
  PERCTA_MEMORY_SIZE_REG,
  LOCALITY_DOMAIN_ID_REG,
  LOCALITY_DOMAIN_SUPPLEMENTAL_SM_REG
};
enum wmma_type {
  LOAD_A,
  LOAD_B,
  LOAD_C,
  STORE_D,
  MMA,
  ROW,
  COL,
  M16N16K16,
  M32N8K16,
  M8N32K16

};

// MMA instruction shape identifiers (for lexer/parser token values)
// These are separate from flash_gpgpu_sim::mma_shape_type to avoid enum value conflicts
// Values start at 100 to avoid conflicts with wmma_type enum (which ends at ~10)
enum {
  MMA_M16N8K8 = 100,
  MMA_M16N8K4 = 101,
  MMA_M16N8K16 = 102,
  MMA_M16N8K32 = 103,
  MMA_M16N8K64 = 104,
  MMA_M8N8K4 = 105,
  MMA_M8N8K16 = 106
};

// MMA layout mode identifiers
enum {
  MMA_ROW_COL = 200,
  MMA_ROW_ROW = 201,
  MMA_COL_ROW = 202,
  MMA_COL_COL = 203
};

// WGMMA shape option encoding. The PTX shape is always .m64nNkK; N and K are
// encoded into one parser option so the lexer can accept the full WGMMA shape
// family without enumerating every N/K pair.
enum {
  WGMMA_SHAPE_BASE = 100000,
  WGMMA_SHAPE_N_STRIDE = 512,
  WGMMA_SHAPE_LIMIT = WGMMA_SHAPE_BASE + WGMMA_SHAPE_N_STRIDE * 257
};

static inline int make_wgmma_shape_option(int n, int k) {
  return WGMMA_SHAPE_BASE + n * WGMMA_SHAPE_N_STRIDE + k;
}

static inline bool is_wgmma_shape_option(int option) {
  return option >= WGMMA_SHAPE_BASE && option < WGMMA_SHAPE_LIMIT;
}

static inline int wgmma_shape_n(int option) {
  return (option - WGMMA_SHAPE_BASE) / WGMMA_SHAPE_N_STRIDE;
}

static inline int wgmma_shape_k(int option) {
  return (option - WGMMA_SHAPE_BASE) % WGMMA_SHAPE_N_STRIDE;
}

#endif
