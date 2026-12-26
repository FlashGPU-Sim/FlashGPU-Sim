#include "../../../trace.h"
#include "../../gpu-sim.h"
#include "ptx_internal.h"
#include "scaled_mma.h"
#include "ws_mask.h"
class ptx_recognizer;
typedef void *yyscan_t;
#include "ptx.tab.h"
namespace flash_gpgpu_sim {
static tcgen05_ws_collector_control
ws_collector_control(const ptx_instruction *inst) {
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
  tcgen05_shared_reads shared_reads;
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
  const auto a =
      tmem_a ? std::vector<uint8_t>{} : read_input(1, desc.m, desc.a_type);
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
  // SFB is a replicated full-N image, not a concatenation of two N/2 prefixes.
  const auto sb = manager.read_mxf4_scale_matrix(
      scope(0), sfb, desc.n, desc.k / tcgen05_scale_k_span(desc),
      desc.b_scale_factor_id);
  std::vector<uint32_t> output;
  if (sparse || tmem_a) {
    std::vector<std::vector<uint8_t>> physical(tmem_a ? group : 0);
    const unsigned a_k = sparse ? desc.k / 2 : desc.k;
    for (unsigned rank = 0; tmem_a && rank < group; ++rank)
      physical[rank] = tcgen05_unpack_scaled_a(
          manager.read_matrix_words(scope(rank), aptr, 128,
                                    a_k / (compact ? 8 : 4)),
          desc.a_type, compact);
    auto expanded_desc = desc;
    if (sparse) {
      const uint32_t meta =
          tcgen05_eval_address(inst->operand_lookup(3), thread);
      assert(!(meta >> 16));
      std::vector<std::vector<uint32_t>> metadata(group);
      for (unsigned rank = 0; rank < group; ++rank)
        metadata[rank] = manager.read_matrix_words(scope(rank), meta, 128, 2);
      std::vector<std::vector<uint8_t>> expanded;
      const bool valid = tcgen05_expand_sparse_a(desc, a, physical, metadata,
                                                 folded, 0, expanded, compact);
      assert(valid && "Invalid sparse block-scaled MMA metadata indices");
      physical = std::move(expanded);
      expanded_desc.transpose_a = false;
    }
    output = tcgen05_scaled_tmem_compute(expanded_desc, compact, physical, b,
                                         sa, sb, input, accumulate, folded);
  } else {
    output =
        tcgen05_scaled_compute(desc, compact, a, b, sa, sb, input, accumulate);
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
                                desc, group, tmem_a);
  tcgen05_account_shared(timing.mma, shared_reads.reads);
  const_cast<ptx_instruction *>(inst)->set_tcgen05_dyn_info(
      thread->get_laneid(), timing);
}

void handle_tcgen05_mma_inst(const ptx_instruction *pI,
                             ptx_thread_info *thread) {
  assert(pI->get_num_operands() >= 5);
  const bool ws = tcgen05_has_option(pI, TCGEN05_WS_OPTION);
  if (tcgen05_has_option(pI, TCGEN05_SP_OPTION)) {
    assert(!ws && "Sparse WS has a separate collector/layout contract");
    if (tcgen05_has_option(pI, TCGEN05_BLOCK_SCALE_OPTION))
      tcgen05_mma_scaled_ptx(
          pI, thread, !tcgen05_has_option(pI, TCGEN05_KIND_MXF8F6F4_OPTION));
    else
      tcgen05_mma_unscaled_ptx(pI, thread);
    return;
  }
  const auto collector = ws_collector_control(pI);
  assert((!ws || tcgen05_has_option(pI, TCGEN05_KIND_F16_OPTION)) &&
         "Only F16/BF16 WS MMA has been qualified");
  if (ws)
    assert(pI->get_num_operands() == 5 || pI->get_num_operands() == 6);
  const uint64_t ws_mask = ws && pI->get_num_operands() == 6
                               ? tcgen05_read_u64_operand(pI, thread, 5).u64
                               : 0;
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
  const unsigned group = tcgen05_cta_group(pI);
  const auto targets = tcgen05_ptx_targets(pI, thread);

  const operand_info &d_tmem = pI->operand_lookup(0);
  const operand_info &a_desc_op = pI->operand_lookup(1);
  unsigned enable_input_d_operand = 4;
  std::vector<uint32_t> disable_lanes(4 * group, 0);
  if (pI->operand_lookup(4).is_vector()) {
    assert(!ws && "WS uses a zero-column mask, not output-lane masks");
    disable_lanes =
        tcgen05_read_disable_output_lanes(pI->operand_lookup(4), thread, group);
    enable_input_d_operand = 5;
  }
  const unsigned scale_input_d =
      ws ? 0 : tcgen05_read_scale_input_d(pI, thread, enable_input_d_operand);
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
                      "d=%u a_mem=%u\n",
                      pI->source_line(), thread->get_tid().x,
                      thread->get_laneid(), scope.sm_id, scope.cta_id,
                      scope.cta_group, d_address,
                      a_desc_op.is_memory_operand() ? 1 : 0);
  }
  flash_gpgpu_sim::tcgen05_mma_descriptor_t mma_desc =
      flash_gpgpu_sim::tcgen05_decode_f16_mma_descriptor(
          tcgen05_read_operand(pI, thread, 3).u32, tcgen05_cta_group(pI), ws);
  const unsigned max_shift =
      ws ? tcgen05_ws_max_shift(tcgen05_read_operand(pI, thread, 3).u32) : 0;
  assert((!ws || tcgen05_ws_mask_supported(ws_mask, mma_desc.m, mma_desc.n,
                                           max_shift)) &&
         "Invalid WS B zero-column descriptor");
  tcgen05_shared_reads shared_reads;
  inst_t::tcgen05_dyn_info_t perf_info;
  perf_info.mma_work = 2ULL * mma_desc.m * mma_desc.n * mma_desc.k;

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
        a_tmem_address, static_cast<unsigned long long>(b_desc_value),
        tcgen05_read_operand(pI, thread, 3).u32);
  }
  flash_gpgpu_sim::tcgen05_shared_descriptor_t b_desc =
      flash_gpgpu_sim::tcgen05_decode_mma_shared_descriptor(
          b_desc_value, mma_desc.transpose_b);
  bool enable_input_d = tcgen05_read_enable_input_d(enable_input_d_op, thread);

  const unsigned local_m = mma_desc.m / group;
  const bool folded =
      (group == 2 && mma_desc.m == 128) || (ws && mma_desc.m < 128);
  assert(tcgen05_mma_tmem_alignment_supported(local_m, folded, d_address,
                                              a_desc_op.is_memory_operand(),
                                              a_tmem_address));
  if (a_desc_op.is_memory_operand())
    assert(!mma_desc.transpose_a && (!folded || mma_desc.n % 32 == 0));
  auto target_scope = [&](unsigned rank) {
    return tcgen05_tmem_scope_t{targets[rank].sm_id, targets[rank].cta_slot,
                                group};
  };
  auto gather_shared = [&](const tcgen05_shared_descriptor_t &sd, unsigned rows,
                           bool transpose) {
    shared_reads.begin_operand();
    std::vector<uint16_t> values;
    const bool ok = tcgen05_gather_shared(
        sd, rows, mma_desc.k, group, transpose, values,
        [&](unsigned rank, uint32_t address, void *dst, unsigned bytes) {
          shared_reads.add(address, bytes, rank);
          targets[rank].smem->read(address, bytes, dst);
          return true;
        });
    assert(ok);
    return values;
  };
  std::vector<uint16_t> a_values;
  if (!a_desc_op.is_memory_operand()) {
    const auto a_desc = tcgen05_decode_mma_shared_descriptor(
        a_desc_value, mma_desc.transpose_a);
    a_values = gather_shared(a_desc, mma_desc.m, mma_desc.transpose_a);
  }
  std::vector<uint16_t> b_values;
  if (!ws || !collector.reuses())
    b_values =
        gather_shared(b_desc, mma_desc.n + max_shift, mma_desc.transpose_b);
  if (ws) {
    const bool valid = manager.ws_half_b(
        scope,
        thread->get_tid().x +
            thread->get_ntid().x * (thread->get_tid().y +
                                    thread->get_ntid().y * thread->get_tid().z),
        collector,
        {mma_desc.n, mma_desc.k, mma_desc.b_type, mma_desc.transpose_b,
         max_shift},
        b_values);
    assert(valid && "WS B reuse requires a compatible prior fill");
    const bool selected =
        tcgen05_ws_select_b(ws_mask, mma_desc.m, mma_desc.n, mma_desc.k,
                            max_shift, mma_desc.transpose_b, b_values);
    assert(selected);
  }
  std::vector<uint32_t> input_d;
  if (enable_input_d) {
    for (unsigned rank = 0; rank < group; ++rank) {
      const auto part = manager.read_accumulator(target_scope(rank), d_address,
                                                 local_m, mma_desc.n, folded);
      input_d.insert(input_d.end(), part.begin(), part.end());
    }
  }
  std::vector<uint32_t> output;
  if (a_desc_op.is_memory_operand()) {
    std::vector<std::vector<uint16_t>> physical_a(group);
    for (unsigned rank = 0; rank < group; ++rank)
      physical_a[rank] = manager.read_matrix_packed_u16(
          target_scope(rank), a_tmem_address & 0xffff, 128, mma_desc.k);
    output = tcgen05_mma_f16_tmem_a_compute_words(
        mma_desc, physical_a, b_values, input_d, enable_input_d, folded,
        a_tmem_address >> 16, scale_input_d);
  } else {
    output = tcgen05_mma_f16_compute_words(
        mma_desc, a_values, b_values, input_d, enable_input_d, scale_input_d);
  }
  for (unsigned rank = 0; rank < group; ++rank) {
    const auto begin = output.begin() + rank * local_m * mma_desc.n;
    manager.write_accumulator(
        target_scope(rank), d_address,
        std::vector<uint32_t>(begin, begin + local_m * mma_desc.n), local_m,
        mma_desc.n, folded, disable_lanes.data() + rank * 4);
  }
  perf_info.mma =
      tcgen05_metadata(tcgen05_mma_kind::half, mma_desc, group,
                       a_desc_op.is_memory_operand(), ws, collector.reuses());
  tcgen05_account_shared(perf_info.mma, shared_reads.reads);
  const_cast<ptx_instruction *>(pI)->set_tcgen05_dyn_info(thread->get_laneid(),
                                                          perf_info);
}

} // namespace flash_gpgpu_sim
