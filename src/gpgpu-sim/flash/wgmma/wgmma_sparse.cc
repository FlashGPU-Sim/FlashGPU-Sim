// Copyright (c) 2026 University of British Columbia
// All rights reserved.
//
// Functional model of wgmma.mma_async.sp.sync.aligned, the sparse-A
// warpgroup matrix multiply-accumulate.
//
// Matrix A is structured sparse and stored packed at half the dense K
// extent, either in registers (the same four-register fragment a dense
// wgmma of half the K extent uses) or in shared memory through a GMMA
// descriptor describing the packed 64x(K/2) matrix.  The sp-meta
// register of each warp describes that warp's 16 rows of A; see
// sparse_metadata.h for the contributor/field layout.  Matrix B is
// dense and always comes from shared memory through a descriptor.
//
// Supported forms:
//   f16   m64nNk32  dtype f16/f32, RS and SS, imm-scale-a/b,
//                    imm-trans-a (SS) / imm-trans-b
//   bf16  m64nNk32  dtype f32,     RS and SS, imm-scale-a/b,
//                    imm-trans-a (SS) / imm-trans-b
//   tf32  m64nNk16  dtype f32,     RS and SS, imm-scale-a/b
//   fp8   m64nNk64  dtype f16/f32, e4m3/e5m2 in any combination,
//                    RS and SS, imm-scale-a/b
//   int8  m64nNk64  s32, s8/u8 in any combination, RS and SS,
//                    optional .satfinite, N in the PTX integer shape set
// with N = 8..256 in steps of 8 (integer shapes step by 16 above 32).
// There is no sparse b1 form in PTX; it and every other unsupported
// combination abort with an explicit diagnostic.

#include "tensor_wgmma.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <list>
#include <vector>

#include "../../../abstract_hardware_model.h"
#include "../../../cuda-sim/ptx_ir.h"
#include "../mma/tensor_mma.h"
#include "../sparse_metadata.h"

class ptx_recognizer;
typedef void *yyscan_t;
#include "../../../trace.h"
#include "ptx.tab.h"

namespace flash_gpgpu_sim {
namespace {

constexpr const char *kInst = "wgmma.mma_async.sp";

enum class sparse_elem_kind { f16, bf16, tf32, fp8, int8 };

struct sparse_form_t {
  sparse_elem_kind kind;
  int n;
  int k;  // dense K extent
  int chunk_elems;
  sparse_contributor_mode contributors;
  bool int_accum;
  bool f16_accum;
  bool has_scale_ab;  // floating-point forms
  bool has_trans;     // f16/bf16 forms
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
  if (exp == 128)
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
  if (exp >= 16) return static_cast<uint16_t>(sign | 0x7C00u);
  if (exp < -24) return static_cast<uint16_t>(sign);
  if (exp < -14) {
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

int scalar_type_at(const ptx_instruction *pI, unsigned index) {
  const std::list<int> &types = pI->get_scalar_type();
  if (types.size() <= index) return -1;
  std::list<int>::const_iterator it = types.begin();
  for (unsigned i = 0; i < index; ++i) ++it;
  return *it;
}

sparse_form_t decode_form(const ptx_instruction *pI) {
  sparse_form_t form{};
  form.n = pI->get_wgmma_shape_n();
  form.k = pI->get_wgmma_shape_k();
  form.int_accum = false;
  form.f16_accum = false;
  form.has_scale_ab = false;
  form.has_trans = false;

  if (form.n < 8 || form.n > 256 || (form.n % 8) != 0)
    sparse_fail(kInst, "shape must be .m64nNkK with N in 8..256 step 8");

  const int dtype = scalar_type_at(pI, 0);
  const int atype = scalar_type_at(pI, 1);
  const int btype = scalar_type_at(pI, 2);
  if (pI->get_scalar_type().size() != 3)
    sparse_fail(kInst, "expected .dtype.atype.btype type qualifiers");

  const bool a_fp8 = atype == E4M3_TYPE || atype == E5M2_TYPE;
  const bool b_fp8 = btype == E4M3_TYPE || btype == E5M2_TYPE;
  const bool a_int8 = atype == S8_TYPE || atype == U8_TYPE;
  const bool b_int8 = btype == S8_TYPE || btype == U8_TYPE;

  if (atype == B1_TYPE || btype == B1_TYPE)
    sparse_fail(kInst, "there is no sparse b1 wgmma form in PTX");

  if (atype == F16_TYPE && btype == F16_TYPE) {
    form.kind = sparse_elem_kind::f16;
    if (form.k != 32) sparse_fail(kInst, "f16 sparse wgmma requires .m64nNk32");
    if (dtype != F16_TYPE && dtype != F32_TYPE)
      sparse_fail(kInst, "f16 sparse wgmma requires .f16 or .f32 dtype");
    form.f16_accum = dtype == F16_TYPE;
    form.has_scale_ab = true;
    form.has_trans = true;
  } else if (atype == BF16_TYPE && btype == BF16_TYPE) {
    form.kind = sparse_elem_kind::bf16;
    if (form.k != 32)
      sparse_fail(kInst, "bf16 sparse wgmma requires .m64nNk32");
    if (dtype != F32_TYPE)
      sparse_fail(kInst, "bf16 sparse wgmma requires .f32 dtype");
    form.has_scale_ab = true;
    form.has_trans = true;
  } else if (atype == TF32_TYPE && btype == TF32_TYPE) {
    form.kind = sparse_elem_kind::tf32;
    if (form.k != 16)
      sparse_fail(kInst, "tf32 sparse wgmma requires .m64nNk16");
    if (dtype != F32_TYPE)
      sparse_fail(kInst, "tf32 sparse wgmma requires .f32 dtype");
    form.has_scale_ab = true;
  } else if (a_fp8 && b_fp8) {
    form.kind = sparse_elem_kind::fp8;
    if (form.k != 64) sparse_fail(kInst, "fp8 sparse wgmma requires .m64nNk64");
    if (dtype != F16_TYPE && dtype != F32_TYPE)
      sparse_fail(kInst, "fp8 sparse wgmma requires .f16 or .f32 dtype");
    form.f16_accum = dtype == F16_TYPE;
    form.has_scale_ab = true;
  } else if (a_int8 && b_int8) {
    form.kind = sparse_elem_kind::int8;
    if (form.k != 64)
      sparse_fail(kInst, "int8 sparse wgmma requires .m64nNk64");
    if (dtype != S32_TYPE)
      sparse_fail(kInst, "int8 sparse wgmma requires .s32 dtype");
    // PTX integer shapes: 8, 16, 24, 32, then multiples of 16.
    if (form.n > 32 && (form.n % 16) != 0)
      sparse_fail(kInst,
                  "int8 sparse wgmma N must be 8, 16, 24, 32 or "
                  "a multiple of 16 up to 256");
    form.int_accum = true;
  } else {
    sparse_fail(kInst, "unsupported sparse wgmma element type combination");
  }

  form.chunk_elems = form.kind == sparse_elem_kind::tf32 ? 2 : 4;
  const int chunks_per_row = form.k / form.chunk_elems;
  if (chunks_per_row == 8)
    form.contributors = sparse_contributor_mode::lane_pair;
  else if (chunks_per_row == 16)
    form.contributors = sparse_contributor_mode::all_lanes;
  else
    sparse_fail(kInst, "unsupported sparse wgmma K extent");
  return form;
}

int literal_operand(const ptx_instruction *pI, unsigned index,
                    const char *what) {
  const operand_info &op = pI->operand_lookup(index);
  if (!op.is_literal()) {
    std::fprintf(stderr,
                 "GPGPU-Sim ERROR: wgmma.mma_async.sp: %s must be an "
                 "integer constant\n",
                 what);
    std::fflush(stderr);
    std::abort();
  }
  return static_cast<int>(op.get_literal_value().s64);
}

unsigned elem_size(sparse_elem_kind kind) {
  switch (kind) {
    case sparse_elem_kind::f16:
    case sparse_elem_kind::bf16:
      return 2;
    case sparse_elem_kind::tf32:
      return 4;
    case sparse_elem_kind::fp8:
    case sparse_elem_kind::int8:
      return 1;
  }
  return 1;
}

}  // namespace

void wgmma_mma_async_sp_impl(const ptx_instruction *pI, core_t *core,
                             warp_inst_t &inst) {
  const sparse_form_t form = decode_form(pI);
  const int N = form.n;
  const int K = form.k;
  const int chunks_per_row = K / form.chunk_elems;
  const int atype = scalar_type_at(pI, 1);
  const int btype = scalar_type_at(pI, 2);

  // Operands: d, a-or-a-desc, b-desc, sp-meta, sp-sel, scale-d,
  // [imm-scale-a, imm-scale-b, [imm-trans-a,] imm-trans-b].
  if (pI->get_num_operands() < 6)
    sparse_fail(kInst,
                "expected at least d, a, b-desc, sp-meta, sp-sel, "
                "scale-d operands");
  const operand_info &dst = pI->operand_lookup(0);
  const operand_info &src_a = pI->operand_lookup(1);
  const operand_info &src_b_desc = pI->operand_lookup(2);
  const operand_info &src_meta = pI->operand_lookup(3);
  const bool a_from_register = src_a.is_vector();

  const unsigned expected_operands =
      6 + (form.has_scale_ab ? 2 : 0) +
      (form.has_trans ? (a_from_register ? 1 : 2) : 0);
  if (pI->get_num_operands() != expected_operands)
    sparse_fail(kInst,
                "unexpected operand count for this sparse wgmma "
                "form");

  const int selector = literal_operand(pI, 4, "sp-sel");
  int scale_a = 1;
  int scale_b = 1;
  int trans_a = 0;
  int trans_b = 0;
  if (form.has_scale_ab) {
    scale_a = literal_operand(pI, 6, "imm-scale-a");
    scale_b = literal_operand(pI, 7, "imm-scale-b");
    if ((scale_a != 1 && scale_a != -1) || (scale_b != 1 && scale_b != -1))
      sparse_fail(kInst, "imm-scale-a/imm-scale-b must be 1 or -1");
  }
  if (form.has_trans) {
    if (a_from_register) {
      trans_b = literal_operand(pI, 8, "imm-trans-b");
    } else {
      trans_a = literal_operand(pI, 8, "imm-trans-a");
      trans_b = literal_operand(pI, 9, "imm-trans-b");
    }
    if ((trans_a != 0 && trans_a != 1) || (trans_b != 0 && trans_b != 1))
      sparse_fail(kInst, "imm-trans-a/imm-trans-b must be 0 or 1");
  }

  const unsigned accum_regs = form.f16_accum ? static_cast<unsigned>(N / 4)
                                             : static_cast<unsigned>(N / 2);
  if (!dst.is_vector() || dst.get_vect_nelem() != accum_regs)
    sparse_fail(kInst,
                "destination register count does not match the "
                "shape/dtype");
  if (a_from_register && src_a.get_vect_nelem() != 4)
    sparse_fail(kInst, "register A operand must contain four registers");

  const unsigned thread_count = wgmma_thread_count(core, inst);
  if (thread_count != 128)
    sparse_fail(kInst, "sparse wgmma requires a 128-thread warpgroup");
  ptx_thread_info *representative = wgmma_thread(core, inst, 0);

  // Metadata, decoded per warp: warp w covers rows 16w..16w+15.
  sparse_metadata_t metadata[4];
  for (int warp = 0; warp < 4; ++warp) {
    uint32_t meta_by_lane[32];
    for (int lane = 0; lane < 32; ++lane) {
      ptx_thread_info *thread = wgmma_thread(core, inst, warp * 32 + lane);
      if (wgmma_lane(thread) != static_cast<unsigned>(warp * 32 + lane))
        sparse_fail(kInst, "warpgroup lanes are not in warpgroup order");
      ptx_reg_t meta =
          thread->get_operand_value(src_meta, src_meta, U32_TYPE, thread, 0);
      meta_by_lane[lane] = meta.u32;
    }
    metadata[warp] = decode_sparse_metadata(
        kInst, meta_by_lane, selector, form.contributors, chunks_per_row,
        form.kind == sparse_elem_kind::tf32, /*ordered_metadata=*/false);
  }
  auto meta_index = [&](int row, int chunk, int slot) {
    return metadata[row / 16].index[row % 16][chunk][slot];
  };

  // Dense A (64xK) and B (N x K, stored [col][k]).
  std::vector<float> a_mat(64 * K, 0.0f);
  std::vector<float> b_mat(N * K, 0.0f);
  std::vector<int64_t> a_mat_i(64 * K, 0);
  std::vector<int64_t> b_mat_i(N * K, 0);

  auto convert_a = [&](uint32_t raw_bits) -> float {
    switch (form.kind) {
      case sparse_elem_kind::f16:
        return scale_a *
               mma_f16_to_f32(static_cast<uint16_t>(raw_bits & 0xFFFFu));
      case sparse_elem_kind::bf16:
        return scale_a *
               mma_bf16_to_f32(static_cast<uint16_t>(raw_bits & 0xFFFFu));
      case sparse_elem_kind::tf32: {
        float value;
        std::memcpy(&value, &raw_bits, sizeof(value));
        return scale_a * mma_tf32_round(value);
      }
      case sparse_elem_kind::fp8:
        return scale_a * fp8_to_f32(static_cast<uint8_t>(raw_bits & 0xFFu),
                                    atype == E4M3_TYPE);
      case sparse_elem_kind::int8:
        return 0.0f;
    }
    return 0.0f;
  };
  auto convert_a_int = [&](uint32_t raw_bits) -> int64_t {
    const uint8_t bits = static_cast<uint8_t>(raw_bits & 0xFFu);
    return atype == S8_TYPE ? static_cast<int64_t>(static_cast<int8_t>(bits))
                            : static_cast<int64_t>(bits);
  };
  auto store_a = [&](int row, int chunk, int slot, uint32_t raw_bits) {
    const int k = chunk * form.chunk_elems + meta_index(row, chunk, slot);
    if (form.int_accum)
      a_mat_i[row * K + k] = convert_a_int(raw_bits);
    else
      a_mat[row * K + k] = convert_a(raw_bits);
  };

  if (a_from_register) {
    for (unsigned thrd = 0; thrd < thread_count; ++thrd) {
      ptx_thread_info *thread = wgmma_thread(core, inst, thrd);
      const unsigned lane = wgmma_lane(thread);
      const int tid_mma_col = static_cast<int>(lane % 4);
      const int tid_row = static_cast<int>((lane / 4) % 8);
      const int warp = static_cast<int>(lane / 32);
      ptx_reg_t a_regs[4];
      thread->get_vector_operand_values(src_a, a_regs, 4);
      for (int reg = 0; reg < 4; ++reg) {
        const int row = warp * 16 + tid_row + (reg % 2) * 8;
        switch (form.kind) {
          case sparse_elem_kind::f16:
          case sparse_elem_kind::bf16: {
            const int chunk = tid_mma_col + (reg / 2) * 4;
            store_a(row, chunk, 0, a_regs[reg].u32 & 0xFFFFu);
            store_a(row, chunk, 1, (a_regs[reg].u32 >> 16) & 0xFFFFu);
            break;
          }
          case sparse_elem_kind::tf32: {
            const int chunk = tid_mma_col + (reg / 2) * 4;
            store_a(row, chunk, 0, a_regs[reg].u32);
            break;
          }
          case sparse_elem_kind::fp8:
          case sparse_elem_kind::int8: {
            const int chunk_base = tid_mma_col * 2 + (reg / 2) * 8;
            for (int byte = 0; byte < 4; ++byte)
              store_a(row, chunk_base + byte / 2, byte % 2,
                      (a_regs[reg].u32 >> (byte * 8)) & 0xFFu);
            break;
          }
        }
      }
    }
  } else {
    ptx_reg_t a_desc_reg = representative->get_operand_value(
        src_a, src_a, U64_TYPE, representative, 0);
    const uint64_t a_desc = a_desc_reg.u64;
    const unsigned esize = elem_size(form.kind);
    const int packed_k = K / 2;
    const int stored_per_chunk = form.chunk_elems / 2;
    for (int row = 0; row < 64; ++row) {
      for (int packed = 0; packed < packed_k; ++packed) {
        uint32_t raw = 0;
        const unsigned addr =
            trans_a == 0
                ? wgmma_gmma_k_major_smem_addr(a_desc, row, packed, esize,
                                               packed_k)
                : wgmma_gmma_mn_major_smem_addr(a_desc, row, packed, esize);
        representative->m_shared_mem->read(addr, esize, &raw);
        store_a(row, packed / stored_per_chunk, packed % stored_per_chunk, raw);
      }
    }
  }

  {
    ptx_reg_t b_desc_reg = representative->get_operand_value(
        src_b_desc, src_b_desc, U64_TYPE, representative, 0);
    const uint64_t b_desc = b_desc_reg.u64;
    const unsigned esize = elem_size(form.kind);
    for (int col = 0; col < N; ++col) {
      for (int k = 0; k < K; ++k) {
        uint32_t raw = 0;
        const unsigned addr =
            trans_b == 0
                ? wgmma_gmma_k_major_smem_addr(b_desc, col, k, esize, K)
                : wgmma_gmma_mn_major_smem_addr(b_desc, col, k, esize);
        representative->m_shared_mem->read(addr, esize, &raw);
        if (form.int_accum) {
          const uint8_t bits = static_cast<uint8_t>(raw & 0xFFu);
          b_mat_i[col * K + k] =
              btype == S8_TYPE ? static_cast<int64_t>(static_cast<int8_t>(bits))
                               : static_cast<int64_t>(bits);
        } else {
          float value;
          switch (form.kind) {
            case sparse_elem_kind::f16:
              value = mma_f16_to_f32(static_cast<uint16_t>(raw & 0xFFFFu));
              break;
            case sparse_elem_kind::bf16:
              value = mma_bf16_to_f32(static_cast<uint16_t>(raw & 0xFFFFu));
              break;
            case sparse_elem_kind::tf32: {
              float f;
              std::memcpy(&f, &raw, sizeof(f));
              value = mma_tf32_round(f);
              break;
            }
            case sparse_elem_kind::fp8:
              value = fp8_to_f32(static_cast<uint8_t>(raw & 0xFFu),
                                 btype == E4M3_TYPE);
              break;
            case sparse_elem_kind::int8:
              value = 0.0f;
              break;
          }
          b_mat[col * K + k] = scale_b * value;
        }
      }
    }
  }

  const operand_info &scale_d_op = pI->operand_lookup(5);
  const bool saturate = pI->get_wgmma_saturate();

  for (unsigned thrd = 0; thrd < thread_count; ++thrd) {
    ptx_thread_info *thread = wgmma_thread(core, inst, thrd);
    const unsigned lane = wgmma_lane(thread);

    bool include_d;
    if (scale_d_op.is_literal()) {
      include_d = scale_d_op.get_literal_value().s64 != 0;
    } else {
      // Simulator predicate encoding: bit 0 clear means true.
      ptx_reg_t pred = thread->get_operand_value(scale_d_op, scale_d_op,
                                                 PRED_TYPE, thread, 0);
      include_d = ((pred.pred & 0x1u) == 0) != scale_d_op.is_neg_pred();
    }

    if (form.f16_accum) {
      const int tid_mma_col = static_cast<int>(lane % 4);
      const int tid_row = static_cast<int>((lane / 4) % 8);
      const int warp = static_cast<int>(lane / 32);
      for (unsigned reg = 0; reg < accum_regs; ++reg) {
        const int tile = static_cast<int>(reg / 2);
        const int row = warp * 16 + tid_row + static_cast<int>(reg % 2) * 8;
        const int col = tile * 8 + tid_mma_col * 2;
        const ptx_reg_t c_reg = thread->get_reg(dst.vec_symbol(reg));
        float d[2];
        for (int slot = 0; slot < 2; ++slot) {
          float sum = 0.0f;
          for (int k = 0; k < K; ++k)
            sum += a_mat[row * K + k] * b_mat[(col + slot) * K + k];
          if (include_d) {
            const uint16_t bits =
                static_cast<uint16_t>((c_reg.u32 >> (slot * 16)) & 0xFFFFu);
            sum += mma_f16_to_f32(bits);
          }
          d[slot] = sum;
        }
        ptx_reg_t d_reg;
        d_reg.u32 = static_cast<uint32_t>(f32_to_f16_rn(d[0])) |
                    (static_cast<uint32_t>(f32_to_f16_rn(d[1])) << 16);
        thread->set_reg(dst.vec_symbol(reg), d_reg);
      }
      continue;
    }

    for (unsigned reg = 0; reg < accum_regs; ++reg) {
      int row = 0;
      int col_in_tile = 0;
      wgmma_m64n8_accumulator_coord(lane, static_cast<int>(reg % 4), row,
                                    col_in_tile);
      const int col = static_cast<int>(reg / 4) * 8 + col_in_tile;
      const ptx_reg_t c_reg = thread->get_reg(dst.vec_symbol(reg));
      ptx_reg_t d_reg;
      if (form.int_accum) {
        int64_t sum = include_d ? c_reg.s32 : 0;
        for (int k = 0; k < K; ++k)
          sum += a_mat_i[row * K + k] * b_mat_i[col * K + k];
        if (saturate) {
          if (sum > INT32_MAX) sum = INT32_MAX;
          if (sum < INT32_MIN) sum = INT32_MIN;
        }
        d_reg.s32 = static_cast<int32_t>(sum);
      } else {
        float sum = include_d ? c_reg.f32 : 0.0f;
        for (int k = 0; k < K; ++k)
          sum += a_mat[row * K + k] * b_mat[col * K + k];
        d_reg.f32 = sum;
      }
      thread->set_reg(dst.vec_symbol(reg), d_reg);
    }
  }
}

}  // namespace flash_gpgpu_sim
