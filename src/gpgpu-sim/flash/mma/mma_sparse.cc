// Copyright (c) 2026 University of British Columbia
// All rights reserved.
//
// Functional model of the warp-level sparse matrix multiply-accumulate
// instructions mma.sp.sync.aligned and
// mma.sp::ordered_metadata.sync.aligned.
//
// Matrix A is structured sparse: only the non-zero elements are stored,
// in the same register-fragment layout a dense mma of half the K extent
// would use, and the sparsity metadata operand says where each stored
// element sits inside its chunk of the dense row (2:4 chunks for
// f16/bf16/fp8/int8, 1:2 chunks for tf32).  Matrix B and the
// accumulators use the dense fragment layouts for the full shape.
// See sparse_metadata.h for the metadata contributor/field layout.
//
// Supported forms (all .row.col, the only layout PTX defines for
// mma.sp):
//   f16   m16n8k16, m16n8k32   dtype/ctype f16 or f32
//   bf16  m16n8k16, m16n8k32   f32 accumulator
//   tf32  m16n8k8,  m16n8k16   f32 accumulator
//   fp8   m16n8k64             e4m3/e5m2 in any combination, f32 acc.
//   int8  m16n8k32, m16n8k64   s8/u8 in any combination, s32 acc.,
//                              optional .satfinite
// Everything else (s4/u4 pair-wise sparsity, .kind::f8f6f4 and
// block-scaled forms, f64, ...) aborts with an explicit diagnostic
// instead of being silently approximated.

#include "tensor_mma.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <list>

#include "../../../../libcuda/gpgpu_context.h"
#include "../../../abstract_hardware_model.h"
#include "../../../cuda-sim/ptx_ir.h"
#include "../../gpu-sim.h"
#include "../sparse_metadata.h"

class ptx_recognizer;
typedef void *yyscan_t;
#include "../../../trace.h"
#include "ptx.tab.h"

namespace flash_gpgpu_sim {
namespace {

constexpr const char *kInst = "mma.sp";

enum class sparse_elem_kind { f16, bf16, tf32, fp8, int8 };

struct sparse_form_t {
  sparse_elem_kind kind;
  int k;                 // dense K extent
  int a_regs;            // .b32 registers in the A fragment
  int b_regs;            // .b32 registers in the B fragment
  int chunk_elems;       // dense elements per sparsity chunk
  int stored_per_chunk;  // non-zero elements stored per chunk
  sparse_contributor_mode contributors;
  bool int_accum;
  bool f16_accum;
};

float fp8_to_f32(uint8_t bits, bool e4m3) {
  const int sign = (bits >> 7) & 0x1;
  float value;
  if (e4m3) {
    const int exp = (bits >> 3) & 0xF;
    const int mant = bits & 0x7;
    if (exp == 0)
      value = std::ldexp(static_cast<float>(mant) / 8.0f, -6);
    else if (exp == 0xF && mant == 0x7)
      value = NAN;
    else
      value = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
  } else {
    const int exp = (bits >> 2) & 0x1F;
    const int mant = bits & 0x3;
    if (exp == 0)
      value = std::ldexp(static_cast<float>(mant) / 4.0f, -14);
    else if (exp == 0x1F)
      value = mant == 0 ? INFINITY : NAN;
    else
      value = std::ldexp(1.0f + static_cast<float>(mant) / 4.0f, exp - 15);
  }
  return sign ? -value : value;
}

// Round-to-nearest-even f32 -> f16, for .f16 accumulators.
uint16_t f32_to_f16_rn(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
  uint32_t mant = bits & 0x7FFFFFu;
  if (exp == 128)  // Inf or NaN
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
  if (exp >= 16) return static_cast<uint16_t>(sign | 0x7C00u);
  if (exp < -24) return static_cast<uint16_t>(sign);
  if (exp < -14) {
    // Subnormal f16: restore the implicit bit and shift into place.
    mant |= 0x800000u;
    const int shift = -14 - exp;
    uint32_t half_mant = mant >> (13 + shift);
    const uint32_t rest = mant & ((1u << (13 + shift)) - 1u);
    const uint32_t halfway = 1u << (12 + shift);
    if (rest > halfway || (rest == halfway && (half_mant & 1u))) ++half_mant;
    return static_cast<uint16_t>(sign | half_mant);
  }
  uint32_t half = sign | (static_cast<uint32_t>(exp + 15) << 10) | (mant >> 13);
  const uint32_t rest = mant & 0x1FFFu;
  if (rest > 0x1000u || (rest == 0x1000u && (half & 1u))) ++half;
  return static_cast<uint16_t>(half);
}

int scalar_type_at(const std::list<int> &types, unsigned index) {
  if (types.size() <= index) return -1;
  std::list<int>::const_iterator it = types.begin();
  for (unsigned i = 0; i < index; ++i) ++it;
  return *it;
}

sparse_form_t decode_form(const ptx_instruction *pI) {
  mma_layout_mode layout_a, layout_b;
  pI->get_mma_layout(layout_a, layout_b);
  if (layout_a != MMA_ROW_COL)
    sparse_fail(kInst, "only the .row.col layout is defined for mma.sp");

  const std::list<int> types = pI->get_scalar_type();
  const int dtype = scalar_type_at(types, 0);
  const int atype = scalar_type_at(types, 1);
  const int btype = scalar_type_at(types, 2);
  const int ctype = scalar_type_at(types, 3);
  if (types.size() != 4)
    sparse_fail(kInst, "expected .dtype.atype.btype.ctype type qualifiers");

  int k = 0;
  switch (pI->get_mma_shape()) {
    case MMA_M16N8K8:
      k = 8;
      break;
    case MMA_M16N8K16:
      k = 16;
      break;
    case MMA_M16N8K32:
      k = 32;
      break;
    case MMA_M16N8K64:
      k = 64;
      break;
    case MMA_M16N8K128:
      sparse_fail(kInst,
                  "m16n8k128 sparse forms (s4/u4 and block-scaled "
                  "fp4) are not supported");
    default:
      sparse_fail(kInst, "unsupported mma.sp shape");
  }

  sparse_form_t form{};
  form.k = k;
  form.int_accum = false;
  form.f16_accum = false;

  const bool a_fp8 = atype == E4M3_TYPE || atype == E5M2_TYPE;
  const bool b_fp8 = btype == E4M3_TYPE || btype == E5M2_TYPE;
  const bool a_int8 = atype == S8_TYPE || atype == U8_TYPE;
  const bool b_int8 = btype == S8_TYPE || btype == U8_TYPE;

  if (atype == F16_TYPE && btype == F16_TYPE) {
    form.kind = sparse_elem_kind::f16;
    if (k != 16 && k != 32)
      sparse_fail(kInst, "f16 mma.sp requires m16n8k16 or m16n8k32");
    if (dtype != ctype || (dtype != F16_TYPE && dtype != F32_TYPE))
      sparse_fail(kInst,
                  "f16 mma.sp requires matching .f16 or .f32 "
                  "dtype/ctype");
    form.f16_accum = dtype == F16_TYPE;
  } else if (atype == BF16_TYPE && btype == BF16_TYPE) {
    form.kind = sparse_elem_kind::bf16;
    if (k != 16 && k != 32)
      sparse_fail(kInst, "bf16 mma.sp requires m16n8k16 or m16n8k32");
    if (dtype != F32_TYPE || ctype != F32_TYPE)
      sparse_fail(kInst, "bf16 mma.sp requires .f32 dtype/ctype");
  } else if (atype == TF32_TYPE && btype == TF32_TYPE) {
    form.kind = sparse_elem_kind::tf32;
    if (k != 8 && k != 16)
      sparse_fail(kInst, "tf32 mma.sp requires m16n8k8 or m16n8k16");
    if (dtype != F32_TYPE || ctype != F32_TYPE)
      sparse_fail(kInst, "tf32 mma.sp requires .f32 dtype/ctype");
  } else if (a_fp8 && b_fp8) {
    form.kind = sparse_elem_kind::fp8;
    if (k != 64) sparse_fail(kInst, "fp8 mma.sp requires m16n8k64");
    if (dtype != F32_TYPE || ctype != F32_TYPE)
      sparse_fail(kInst,
                  "fp8 mma.sp requires .f32 dtype/ctype (the "
                  ".kind::f8f6f4 .f16-accumulator form is not "
                  "supported)");
  } else if (a_int8 && b_int8) {
    form.kind = sparse_elem_kind::int8;
    if (k != 32 && k != 64)
      sparse_fail(kInst, "int8 mma.sp requires m16n8k32 or m16n8k64");
    if (dtype != S32_TYPE || ctype != S32_TYPE)
      sparse_fail(kInst, "int8 mma.sp requires .s32 dtype/ctype");
    form.int_accum = true;
  } else if (atype == S4_TYPE || atype == U4_TYPE || btype == S4_TYPE ||
             btype == U4_TYPE) {
    sparse_fail(kInst, "s4/u4 pair-wise sparse mma.sp is not supported");
  } else if (atype == B1_TYPE || btype == B1_TYPE) {
    sparse_fail(kInst, "there is no sparse b1 mma form");
  } else {
    sparse_fail(kInst, "unsupported mma.sp element type combination");
  }

  if (form.kind == sparse_elem_kind::tf32) {
    form.chunk_elems = 2;
    form.stored_per_chunk = 1;
  } else {
    form.chunk_elems = 4;
    form.stored_per_chunk = 2;
  }

  const int chunks_per_row = k / form.chunk_elems;
  if (chunks_per_row == 4)
    form.contributors = sparse_contributor_mode::single_lane;
  else if (chunks_per_row == 8)
    form.contributors = sparse_contributor_mode::lane_pair;
  else if (chunks_per_row == 16)
    form.contributors = sparse_contributor_mode::all_lanes;
  else
    sparse_fail(kInst, "unsupported mma.sp K extent");

  // Register counts: A holds the compressed (K/2-wide) fragment, B the
  // dense fragment.  Both follow the dense fragment packing for their
  // element size.
  switch (form.kind) {
    case sparse_elem_kind::f16:
    case sparse_elem_kind::bf16:
      form.a_regs = k / 8;  // 2 stored f16 per register, 16 rows
      form.b_regs = k / 8;
      break;
    case sparse_elem_kind::tf32:
      form.a_regs = k / 4;
      form.b_regs = k / 4;
      break;
    case sparse_elem_kind::fp8:
    case sparse_elem_kind::int8:
      form.a_regs = k / 16;  // 4 stored bytes per register
      form.b_regs = k / 16;
      break;
  }
  return form;
}

void require_vector_regs(const operand_info &op, int expected,
                         const char *what) {
  if (!op.is_vector() ||
      op.get_vect_nelem() != static_cast<unsigned>(expected)) {
    std::fprintf(stderr,
                 "GPGPU-Sim ERROR: mma.sp: %s operand must be a vector "
                 "of %d registers\n",
                 what, expected);
    std::fflush(stderr);
    std::abort();
  }
}

}  // namespace

void tensor_mma_sp_impl(const ptx_instruction *pI, core_t *core,
                        warp_inst_t inst) {
  const bool ordered = pI->get_opcode() == TENSOR_MMA_SP_ORDERED_METADATA_OP;
  const sparse_form_t form = decode_form(pI);
  const int K = form.k;
  const int chunks_per_row = K / form.chunk_elems;

  if (pI->get_num_operands() != 6)
    sparse_fail(kInst, "expected operands d, a, b, c, metadata, selector");
  const operand_info &dst = pI->operand_lookup(0);
  const operand_info &src_a = pI->operand_lookup(1);
  const operand_info &src_b = pI->operand_lookup(2);
  const operand_info &src_c = pI->operand_lookup(3);
  const operand_info &src_meta = pI->operand_lookup(4);
  const operand_info &src_sel = pI->operand_lookup(5);

  const int accum_regs = form.f16_accum ? 2 : 4;
  require_vector_regs(dst, accum_regs, "destination");
  require_vector_regs(src_a, form.a_regs, "A");
  require_vector_regs(src_b, form.b_regs, "B");
  require_vector_regs(src_c, accum_regs, "C");
  if (!src_sel.is_literal())
    sparse_fail(kInst, "sparsity selector must be an integer constant");
  const int selector = static_cast<int>(src_sel.get_literal_value().s64);

  const std::list<int> types = pI->get_scalar_type();
  const int atype = scalar_type_at(types, 1);
  const int btype = scalar_type_at(types, 2);

  unsigned tid;
  if (core->get_gpu()->is_functional_sim())
    tid = inst.warp_id_func() * core->get_warp_size();
  else
    tid = inst.warp_id() * core->get_warp_size();
  if (core->get_warp_size() != 32)
    sparse_fail(kInst, "mma.sp requires a 32-lane warp");

  ptx_thread_info *threads[32];
  uint32_t meta_by_lane[32];
  for (int lane = 0; lane < 32; ++lane) {
    threads[lane] = core->get_thread_info()[tid + lane];
    ptx_reg_t meta = threads[lane]->get_operand_value(
        src_meta, src_meta, U32_TYPE, threads[lane], 0);
    meta_by_lane[lane] = meta.u32;
  }
  const sparse_metadata_t metadata = decode_sparse_metadata(
      ordered ? "mma.sp::ordered_metadata" : kInst, meta_by_lane, selector,
      form.contributors, chunks_per_row, form.kind == sparse_elem_kind::tf32,
      ordered);

  // Dense A (16xK) and B (Kx8, stored [col][k]) reconstructed from the
  // fragments.  Integer forms accumulate exactly in int64; floating
  // forms in float, matching the dense implementations.
  float a_mat[16 * 64] = {};
  float b_mat[8 * 64] = {};
  int64_t a_mat_i[16 * 64] = {};
  int64_t b_mat_i[8 * 64] = {};

  auto store_a = [&](int row, int chunk, int slot, float fval, int64_t ival) {
    const int k = chunk * form.chunk_elems + metadata.index[row][chunk][slot];
    if (form.int_accum)
      a_mat_i[row * K + k] = ival;
    else
      a_mat[row * K + k] = fval;
  };

  for (int lane = 0; lane < 32; ++lane) {
    const int group = lane >> 2;
    const int tid_in_group = lane % 4;
    ptx_reg_t a_regs[4];
    ptx_reg_t b_regs[4];
    threads[lane]->get_vector_operand_values(src_a, a_regs, form.a_regs);
    threads[lane]->get_vector_operand_values(src_b, b_regs, form.b_regs);

    for (int reg = 0; reg < form.a_regs; ++reg) {
      const int row = group + (reg % 2) * 8;
      switch (form.kind) {
        case sparse_elem_kind::f16:
        case sparse_elem_kind::bf16: {
          const int chunk = tid_in_group + (reg / 2) * 4;
          for (int slot = 0; slot < 2; ++slot) {
            const uint16_t bits = static_cast<uint16_t>(
                (a_regs[reg].u32 >> (slot * 16)) & 0xFFFFu);
            store_a(row, chunk, slot,
                    form.kind == sparse_elem_kind::f16 ? mma_f16_to_f32(bits)
                                                       : mma_bf16_to_f32(bits),
                    0);
          }
          break;
        }
        case sparse_elem_kind::tf32: {
          const int chunk = tid_in_group + (reg / 2) * 4;
          store_a(row, chunk, 0, mma_tf32_round(a_regs[reg].f32), 0);
          break;
        }
        case sparse_elem_kind::fp8:
        case sparse_elem_kind::int8: {
          const int chunk_base = tid_in_group * 2 + (reg / 2) * 8;
          for (int byte = 0; byte < 4; ++byte) {
            const uint8_t bits =
                static_cast<uint8_t>((a_regs[reg].u32 >> (byte * 8)) & 0xFFu);
            const int chunk = chunk_base + byte / 2;
            const int slot = byte % 2;
            if (form.kind == sparse_elem_kind::fp8) {
              store_a(row, chunk, slot, fp8_to_f32(bits, atype == E4M3_TYPE),
                      0);
            } else {
              const int64_t value =
                  atype == S8_TYPE
                      ? static_cast<int64_t>(static_cast<int8_t>(bits))
                      : static_cast<int64_t>(bits);
              store_a(row, chunk, slot, 0.0f, value);
            }
          }
          break;
        }
      }
    }

    const int b_col = group;
    for (int reg = 0; reg < form.b_regs; ++reg) {
      switch (form.kind) {
        case sparse_elem_kind::f16:
        case sparse_elem_kind::bf16: {
          const int k_base = tid_in_group * 2 + reg * 8;
          for (int slot = 0; slot < 2; ++slot) {
            const uint16_t bits = static_cast<uint16_t>(
                (b_regs[reg].u32 >> (slot * 16)) & 0xFFFFu);
            b_mat[b_col * K + k_base + slot] =
                form.kind == sparse_elem_kind::f16 ? mma_f16_to_f32(bits)
                                                   : mma_bf16_to_f32(bits);
          }
          break;
        }
        case sparse_elem_kind::tf32: {
          const int k = tid_in_group + reg * 4;
          b_mat[b_col * K + k] = mma_tf32_round(b_regs[reg].f32);
          break;
        }
        case sparse_elem_kind::fp8:
        case sparse_elem_kind::int8: {
          const int k_base = tid_in_group * 4 + reg * 16;
          for (int byte = 0; byte < 4; ++byte) {
            const uint8_t bits =
                static_cast<uint8_t>((b_regs[reg].u32 >> (byte * 8)) & 0xFFu);
            if (form.kind == sparse_elem_kind::fp8) {
              b_mat[b_col * K + k_base + byte] =
                  fp8_to_f32(bits, btype == E4M3_TYPE);
            } else {
              b_mat_i[b_col * K + k_base + byte] =
                  btype == S8_TYPE
                      ? static_cast<int64_t>(static_cast<int8_t>(bits))
                      : static_cast<int64_t>(bits);
            }
          }
          break;
        }
      }
    }
  }

  const bool saturate = pI->get_mma_saturate();
  for (int lane = 0; lane < 32; ++lane) {
    const int group = lane >> 2;
    const int tid_in_group = lane % 4;
    ptx_reg_t c_regs[4];
    threads[lane]->get_vector_operand_values(src_c, c_regs, accum_regs);

    // Accumulator fragment: (row, col) for each of the four elements.
    const int rows[4] = {group, group, group + 8, group + 8};
    const int cols[4] = {tid_in_group * 2, tid_in_group * 2 + 1,
                         tid_in_group * 2, tid_in_group * 2 + 1};

    float d_f[4];
    int32_t d_i[4];
    for (int elem = 0; elem < 4; ++elem) {
      if (form.int_accum) {
        int64_t sum = c_regs[elem].s32;
        for (int k = 0; k < K; ++k)
          sum += a_mat_i[rows[elem] * K + k] * b_mat_i[cols[elem] * K + k];
        if (saturate) {
          if (sum > INT32_MAX) sum = INT32_MAX;
          if (sum < INT32_MIN) sum = INT32_MIN;
        }
        d_i[elem] = static_cast<int32_t>(sum);
      } else {
        float c;
        if (form.f16_accum) {
          const uint16_t bits = static_cast<uint16_t>(
              (c_regs[elem / 2].u32 >> ((elem % 2) * 16)) & 0xFFFFu);
          c = mma_f16_to_f32(bits);
        } else {
          c = c_regs[elem].f32;
        }
        float sum = c;
        for (int k = 0; k < K; ++k)
          sum += a_mat[rows[elem] * K + k] * b_mat[cols[elem] * K + k];
        d_f[elem] = sum;
      }
    }

    ptx_reg_t d_regs[4];
    if (form.int_accum) {
      for (int elem = 0; elem < 4; ++elem) d_regs[elem].s32 = d_i[elem];
    } else if (form.f16_accum) {
      for (int reg = 0; reg < 2; ++reg) {
        d_regs[reg].u32 =
            static_cast<uint32_t>(f32_to_f16_rn(d_f[reg * 2])) |
            (static_cast<uint32_t>(f32_to_f16_rn(d_f[reg * 2 + 1])) << 16);
      }
    } else {
      for (int elem = 0; elem < 4; ++elem) d_regs[elem].f32 = d_f[elem];
    }
    if (accum_regs == 2) {
      ptx_reg_t zero{};
      zero.u64 = 0;
      threads[lane]->set_vector_operand_values(dst, d_regs[0], d_regs[1], zero,
                                               zero);
    } else {
      threads[lane]->set_vector_operand_values(dst, d_regs[0], d_regs[1],
                                               d_regs[2], d_regs[3]);
    }
  }
}

}  // namespace flash_gpgpu_sim
