#include "../../../trace.h"
#include "../../gpu-sim.h"
#include "a_collector.h"
#include "ptx_internal.h"
#include "scaled_mma.h"
#include "ws_mask.h"
class ptx_recognizer;
typedef void *yyscan_t;
#include "ptx.tab.h"
namespace flash_gpgpu_sim {
tcgen05_collector_op tcgen05_a_collector_ptx(const ptx_instruction *inst) {
  constexpr int first = TCGEN05_COLLECTOR_A_DISCARD_OPTION;
  constexpr int last = TCGEN05_COLLECTOR_A_LASTUSE_OPTION;
  static_assert(last - first == 3);
  static const tcgen05_collector_op ops[] = {
      tcgen05_collector_op::discard, tcgen05_collector_op::fill,
      tcgen05_collector_op::use, tcgen05_collector_op::lastuse};
  unsigned count = 0;
  auto result = tcgen05_collector_op::discard;
  for (int option : inst->get_options())
    if (option >= first && option <= last) {
      ++count;
      result = ops[option - first];
    }
  assert(count <= 1 && "Only one A collector modifier is permitted");
  assert((!count || !tcgen05_has_option(inst, TCGEN05_WS_OPTION)) &&
         "WS MMA uses numbered B collectors, not A collectors");
  return result;
}

tcgen05_ws_collector_control
tcgen05_ws_collector_control_ptx(const ptx_instruction *inst) {
  constexpr int first = TCGEN05_COLLECTOR_B0_DISCARD_OPTION;
  constexpr int last = TCGEN05_COLLECTOR_B3_LASTUSE_OPTION;
  static_assert(last - first == 15, "WS parser options must stay contiguous");
  static const tcgen05_collector_op operations[] = {
      tcgen05_collector_op::discard, tcgen05_collector_op::fill,
      tcgen05_collector_op::use, tcgen05_collector_op::lastuse};
  tcgen05_ws_collector_control result;
  unsigned count = 0;
  for (int option : inst->get_options()) {
    if (option >= first && option <= last) {
      ++count;
      const unsigned index = option - first;
      result = {index / 4, operations[index % 4]};
    }
  }
  assert(count <= 1 && "Only one WS collector modifier is permitted");
  assert((!count || tcgen05_has_option(inst, TCGEN05_WS_OPTION)) &&
         "Numbered B collectors require WS MMA");
  return result;
}

bool tcgen05_read_enable_input_d(const operand_info &op,
                                 ptx_thread_info *thread) {
  if (op.is_reg() && op.get_symbol() &&
      op.get_symbol()->type()->get_key().scalar_type() == PRED_TYPE) {
    ptx_reg_t predicate =
        thread->get_operand_value(op, op, PRED_TYPE, thread, 1);
    return ((predicate.pred & 0x1) == 0) != op.is_neg_pred();
  }

  ptx_reg_t value = thread->get_operand_value(op, op, B32_TYPE, thread, 1);
  return value.u32 != 0;
}

std::vector<uint32_t> tcgen05_read_disable_output_lanes(const operand_info &op,
                                                        ptx_thread_info *thread,
                                                        unsigned group) {
  assert(op.is_vector());
  assert(op.get_vect_nelem() == 4 * group &&
         "Disable-output-lane vector size must match the CTA group");
  return tcgen05_read_vector_words(op, thread);
}

// Optional immediate after enable-input-d; never a register or a WS mask.
unsigned tcgen05_read_scale_input_d(const ptx_instruction *inst,
                                    ptx_thread_info *thread, unsigned enable) {
  assert(inst->get_num_operands() == enable + 1 ||
         inst->get_num_operands() == enable + 2);
  if (inst->get_num_operands() == enable + 1)
    return 0;
  assert(inst->operand_lookup(enable + 1).is_literal());
  const auto shift = tcgen05_read_operand(inst, thread, enable + 1).u32;
  assert(shift <= 15 && "MMA scale-input-d must be an immediate in [0,15]");
  return shift;
}

static void tcgen05_mma_scaled_ptx(const ptx_instruction *inst,
                                   ptx_thread_info *thread, bool compact) {
  assert(!tcgen05_has_option(inst, TCGEN05_ASHIFT_OPTION) &&
         "SM100 block-scaled MMA has no fused A shift");
  tcgen05_shared_reads shared_reads;
  const auto a_control = tcgen05_a_collector_ptx(inst);
  const bool a_reuse = tcgen05_collector_reuses(a_control);
  const bool sparse = tcgen05_has_option(inst, TCGEN05_SP_OPTION);
  const unsigned descriptor_operand = sparse ? 4 : 3;
  assert(inst->get_num_operands() == (sparse ? 8 : 7));
  assert(tcgen05_has_option(inst, TCGEN05_BLOCK_SCALE_OPTION));
  unsigned scale_options = 0;
  for (int option : {TCGEN05_BLOCK16_OPTION, TCGEN05_BLOCK32_OPTION,
                     TCGEN05_SCALE_VEC_1X_OPTION, TCGEN05_SCALE_VEC_2X_OPTION,
                     TCGEN05_SCALE_VEC_4X_OPTION})
    scale_options += tcgen05_has_option(inst, option);
  assert(scale_options <= 1 && "Use one scale-vector size or its block alias");
  const bool nvfp4 = tcgen05_has_option(inst, TCGEN05_KIND_MXF4NVF4_OPTION);
  const unsigned block_size =
      tcgen05_has_option(inst, TCGEN05_BLOCK16_OPTION) ||
              tcgen05_has_option(inst, TCGEN05_SCALE_VEC_4X_OPTION)
          ? 16
          : 32;
  assert((block_size != 16 || nvfp4) && "block16 requires mxf4nvf4");
  assert(!nvfp4 || block_size == 16 ||
         tcgen05_has_option(inst, TCGEN05_BLOCK32_OPTION) ||
         tcgen05_has_option(inst, TCGEN05_SCALE_VEC_2X_OPTION));
  assert(!tcgen05_has_option(inst, compact ? TCGEN05_SCALE_VEC_1X_OPTION
                                           : TCGEN05_SCALE_VEC_2X_OPTION));
  const bool tmem_a = inst->operand_lookup(1).is_memory_operand();
  const unsigned group = tcgen05_cta_group(inst);
  const auto targets = tcgen05_ptx_targets(inst, thread);
  const auto desc = tcgen05_decode_scaled_descriptor(
      tcgen05_read_operand(inst, thread, descriptor_operand).u32, group,
      compact, block_size, sparse);
  const unsigned local_m = desc.m / group;
  const bool folded = group == 2 && desc.m == 128;
  assert(tcgen05_mma_transpose_shape_supported(desc, group, 1));
  auto scope = [&](unsigned rank) {
    return tcgen05_tmem_scope_t{targets[rank].sm_id, targets[rank].cta_slot,
                                group};
  };
  auto &manager = thread->get_gpu()->get_tcgen05_tmem_manager();
  const uint32_t destination =
      tcgen05_eval_address(inst->operand_lookup(0), thread);
  const uint32_t sfa = tcgen05_eval_address(
      inst->operand_lookup(descriptor_operand + 1), thread);
  const uint32_t sfb = tcgen05_eval_address(
      inst->operand_lookup(descriptor_operand + 2), thread);
  assert(!(destination >> 16) && !(sfa >> 16) && !(sfb >> 16));
  const uint32_t aptr =
      tmem_a ? tcgen05_eval_address(inst->operand_lookup(1), thread) : 0;
  assert(tcgen05_mma_tmem_alignment_supported(local_m, folded, destination,
                                              tmem_a, aptr));
  assert(!tmem_a || !desc.transpose_a);
  const bool accumulate = tcgen05_read_enable_input_d(
      inst->operand_lookup(descriptor_operand + 3), thread);
  auto read_input = [&](unsigned operand, unsigned rows, uint8_t format) {
    shared_reads.begin_operand();
    const bool transpose = operand == 1 ? desc.transpose_a : desc.transpose_b;
    const auto sd = tcgen05_decode_mma_shared_descriptor(
        tcgen05_read_u64_operand(inst, thread, operand).u64, transpose);
    std::vector<uint8_t> values;
    const bool ok = tcgen05_gather_scaled(
        sd, rows, sparse && operand == 1 ? desc.k / 2 : desc.k, group, format,
        compact, values,
        [&](unsigned rank, uint32_t address, void *dst, unsigned bytes) {
          shared_reads.add(address, bytes, rank);
          targets[rank].smem->read(address, bytes, dst);
          return true;
        },
        transpose);
    assert(ok);
    return values;
  };
  const auto a = (tmem_a || a_reuse) ? std::vector<uint8_t>{}
                                     : read_input(1, desc.m, desc.a_type);
  const auto b = read_input(2, desc.n, desc.b_type);
  std::vector<uint8_t> sa;
  std::vector<uint32_t> input;
  for (unsigned rank = 0; rank < group; ++rank) {
    const auto sp = manager.read_mxf4_scale_matrix(
        scope(rank), sfa, local_m, desc.k / tcgen05_scale_k_span(desc),
        desc.a_scale_factor_id);
    sa.insert(sa.end(), sp.begin(), sp.end());
    if (accumulate) {
      const auto dp = manager.read_accumulator(scope(rank), destination,
                                               local_m, desc.n, folded);
      input.insert(input.end(), dp.begin(), dp.end());
    }
  }
  const auto sb = tcgen05_read_b_scales(
      desc, group,
      [&](unsigned rank, unsigned rows, unsigned blocks, unsigned selector) {
        return manager.read_mxf4_scale_matrix(scope(rank), sfb, rows, blocks,
                                              selector);
      });
  std::vector<std::vector<uint8_t>> physical;
  if (tmem_a && !a_reuse) {
    physical.resize(group);
    const unsigned a_k = sparse ? desc.k / 2 : desc.k;
    for (unsigned rank = 0; rank < group; ++rank)
      physical[rank] = tcgen05_unpack_scaled_a(
          manager.read_matrix_words(scope(rank), aptr, 128,
                                    a_k / (compact ? 8 : 4)),
          desc.a_type, compact);
  }
  const unsigned owner =
      thread->get_tid().x +
      thread->get_ntid().x *
          (thread->get_tid().y + thread->get_ntid().y * thread->get_tid().z);
  const bool cached = tcgen05_collect_a(
      desc, group, folded, 0, false, compact, a_control, a, physical,
      [&](tcgen05_a_signature signature, std::vector<uint8_t> &values) {
        return manager.a_collector(scope(0), owner, a_control, signature,
                                   values);
      });
  assert(cached && "A reuse requires a compatible prior fill");
  auto compute_desc = desc;
  if (sparse) {
    const uint32_t meta = tcgen05_eval_address(inst->operand_lookup(3), thread);
    assert(!(meta >> 16));
    std::vector<std::vector<uint32_t>> metadata(group);
    for (unsigned rank = 0; rank < group; ++rank)
      metadata[rank] = manager.read_matrix_words(scope(rank), meta, 128, 2);
    std::vector<std::vector<uint8_t>> expanded;
    const bool valid = tcgen05_expand_sparse_a(desc, a, physical, metadata,
                                               folded, 0, expanded, compact);
    assert(valid && "Invalid sparse block-scaled MMA metadata indices");
    physical = std::move(expanded);
  }
  std::vector<uint32_t> output;
  if (!physical.empty()) {
    compute_desc.transpose_a = false;
    output = tcgen05_scaled_tmem_compute(compute_desc, compact, physical, b, sa,
                                         sb, input, accumulate, folded);
  } else {
    output = tcgen05_scaled_cta_compute(desc, compact, a, b, sa, sb, input,
                                        accumulate);
  }
  for (unsigned rank = 0; rank < group; ++rank) {
    const auto begin = output.begin() + rank * local_m * desc.n;
    manager.write_accumulator(
        scope(rank), destination,
        std::vector<uint32_t>(begin, begin + local_m * desc.n), local_m, desc.n,
        folded);
  }
  inst_t::tcgen05_dyn_info_t timing;
  timing.mma_work = 2ull * desc.m * desc.n * desc.k / (sparse ? 2 : 1);
  timing.mma = tcgen05_metadata(compact ? tcgen05_mma_kind::fp4
                                        : tcgen05_mma_kind::mixed,
                                desc, group, tmem_a, false, a_reuse);
  timing.mma.a_reuse = a_reuse;
  tcgen05_account_shared(timing.mma, shared_reads.reads);
  const_cast<ptx_instruction *>(inst)->set_tcgen05_dyn_info(
      thread->get_laneid(), timing);
}

void handle_tcgen05_mma_inst(const ptx_instruction *pI,
                             ptx_thread_info *thread) {
  assert(pI->get_num_operands() >= 5);
  const bool ws = tcgen05_has_option(pI, TCGEN05_WS_OPTION);
  if (ws) {
    tcgen05_mma_unscaled_ptx(pI, thread);
    return;
  }
  if (tcgen05_has_option(pI, TCGEN05_SP_OPTION)) {
    assert(!ws && "Sparse WS has a separate collector/layout contract");
    if (tcgen05_has_option(pI, TCGEN05_BLOCK_SCALE_OPTION))
      tcgen05_mma_scaled_ptx(
          pI, thread, !tcgen05_has_option(pI, TCGEN05_KIND_MXF8F6F4_OPTION));
    else
      tcgen05_mma_unscaled_ptx(pI, thread);
    return;
  }
  if (tcgen05_has_option(pI, TCGEN05_KIND_F8F6F4_OPTION) ||
      tcgen05_has_option(pI, TCGEN05_KIND_I8_OPTION)) {
    tcgen05_mma_unscaled_ptx(pI, thread);
    return;
  }
  if (tcgen05_has_option(pI, TCGEN05_KIND_MXF8F6F4_OPTION)) {
    tcgen05_mma_scaled_ptx(pI, thread, false);
    return;
  }
  if (tcgen05_has_option(pI, TCGEN05_KIND_TF32_OPTION)) {
    tcgen05_mma_unscaled_ptx(pI, thread);
    return;
  }
  if (tcgen05_has_option(pI, TCGEN05_KIND_MXF4_OPTION) ||
      tcgen05_has_option(pI, TCGEN05_KIND_MXF4NVF4_OPTION)) {
    tcgen05_mma_scaled_ptx(pI, thread, true);
    return;
  }
  assert(tcgen05_has_option(pI, TCGEN05_KIND_F16_OPTION));
  tcgen05_mma_unscaled_ptx(pI, thread);
}
} // namespace flash_gpgpu_sim
