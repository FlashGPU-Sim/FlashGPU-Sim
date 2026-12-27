#include "../../gpu-sim.h"
#include "a_collector.h"
#include "operands.h"
#include "ptx_internal.h"
#include "ws_mma.h"
class ptx_recognizer;
typedef void *yyscan_t;
#include "ptx.tab.h"

namespace flash_gpgpu_sim {
template <typename T>
static void dense_unscaled_mma_ptx(const ptx_instruction *inst,
                                   ptx_thread_info *thread) {
  tcgen05_shared_reads shared_reads;
  const unsigned group = tcgen05_cta_group(inst);
  const auto targets = tcgen05_ptx_targets(inst, thread);
  const bool tmem_a = inst->operand_lookup(1).is_memory_operand();
  constexpr bool tf32 = std::is_same_v<T, uint32_t>;
  const bool integer = tcgen05_has_option(inst, TCGEN05_KIND_I8_OPTION);
  const bool ws = tcgen05_has_option(inst, TCGEN05_WS_OPTION);
  const auto a_control = tcgen05_a_collector_ptx(inst);
  const bool ashift = tcgen05_has_option(inst, TCGEN05_ASHIFT_OPTION);
  const bool a_reuse = tcgen05_collector_reuses(a_control);
  const auto collector = tcgen05_ws_collector_control_ptx(inst);
  const bool sparse = tcgen05_has_option(inst, TCGEN05_SP_OPTION);
  constexpr bool half = std::is_same_v<T, uint16_t>;
  const unsigned descriptor_operand = sparse ? 4 : 3;
  const auto raw = tcgen05_read_operand(inst, thread, descriptor_operand).u32;
  const auto desc =
      ws ? tcgen05_decode_ws_descriptor<T>(raw, group, integer)
      : sparse
          ? tcgen05_decode_sparse_unscaled_descriptor<T>(raw, group, integer)
      : half    ? tcgen05_decode_f16_mma_descriptor(raw, group)
      : integer ? tcgen05_decode_i8_mma_descriptor(raw, group)
      : tf32    ? tcgen05_decode_tf32_mma_descriptor(raw, group)
                : tcgen05_decode_fp8_mma_descriptor(raw, group);
  const auto m = desc.m, n = desc.n, local_m = m / group;
  assert(tcgen05_mma_transpose_shape_supported(desc, group, sizeof(T)));
  assert(!ashift || tcgen05_ashift_supported(m, tmem_a, ws, false, a_control,
                                             group, sparse));
  // PTX Layout C: sparse M128/CTA2 uses half of each datapath,
  // whereas dense M128/CTA2 folds the N halves (Layout B).
  const bool folded = (group == 2 && m == 128 && !sparse) || (ws && m < 128);
  unsigned enable = descriptor_operand + 1;
  std::vector<uint32_t> disable_lanes(4 * group, 0);
  if (inst->operand_lookup(enable).is_vector()) {
    assert(!ws);
    disable_lanes = tcgen05_read_disable_output_lanes(
        inst->operand_lookup(enable), thread, group);
    ++enable;
  }
  assert(ws || tf32 || half || inst->get_num_operands() == enable + 1);
  assert(!ws || inst->get_num_operands() == enable + 1 ||
         inst->get_num_operands() == enable + 2);
  const unsigned max_shift = ws ? tcgen05_ws_max_shift(raw) : 0;
  const uint64_t ws_mask =
      ws && inst->get_num_operands() == enable + 2
          ? tcgen05_read_u64_operand(inst, thread, enable + 1).u64
          : 0;
  assert(!ws || tcgen05_ws_mask_supported(ws_mask, m, n, max_shift));
  const unsigned scale_input_d =
      ws ? 0 : tcgen05_read_scale_input_d(inst, thread, enable);
  const bool accumulate =
      tcgen05_read_enable_input_d(inst->operand_lookup(enable), thread);
  auto scope = [&](unsigned rank) {
    return tcgen05_tmem_scope_t{targets[rank].sm_id, targets[rank].cta_slot,
                                group};
  };
  auto &tm = thread->get_gpu()->get_tcgen05_tmem_manager();
  const uint32_t dst = tcgen05_eval_address(inst->operand_lookup(0), thread);
  const uint32_t aptr =
      tmem_a ? tcgen05_eval_address(inst->operand_lookup(1), thread) : 0;
  assert(
      tcgen05_mma_tmem_alignment_supported(local_m, folded, dst, tmem_a, aptr));
  assert(!tmem_a || !desc.transpose_a);
  auto gather = [&](unsigned operand, unsigned rows) {
    const bool transpose = operand == 1 ? desc.transpose_a : desc.transpose_b;
    const auto format = operand == 1 ? desc.a_type : desc.b_type;
    const auto sd = tcgen05_decode_mma_shared_descriptor(
        tcgen05_read_u64_operand(inst, thread, operand).u64, transpose);
    shared_reads.begin_operand();
    std::vector<T> values;
    const bool ok = tcgen05_gather_unscaled(
        sd, rows, sparse && operand == 1 ? desc.k / 2 : desc.k, group, format,
        transpose, values,
        [&](unsigned rank, uint32_t address, void *value, unsigned bytes) {
          shared_reads.add(address, bytes, rank);
          targets[rank].smem->read(address, bytes, value);
          return true;
        });
    assert(ok);
    return values;
  };
  std::vector<T> b;
  if (!ws || !collector.reuses())
    b = gather(2, n + max_shift);
  if (ws) {
    const unsigned owner =
        thread->get_tid().x +
        thread->get_ntid().x *
            (thread->get_tid().y + thread->get_ntid().y * thread->get_tid().z);
    const bool valid = tm.ws_b(
        scope(0), owner, collector,
        {n, desc.k, desc.b_type, desc.transpose_b, max_shift, integer}, b);
    assert(valid && "WS B reuse requires a compatible prior fill");
    const bool selected = tcgen05_ws_select_b(ws_mask, m, n, desc.k, max_shift,
                                              desc.transpose_b, b);
    assert(selected);
  }
  std::vector<uint32_t> input;
  if (accumulate)
    for (unsigned rank = 0; rank < group; ++rank) {
      const auto part =
          tm.read_accumulator(scope(rank), dst, local_m, n, folded);
      input.insert(input.end(), part.begin(), part.end());
    }
  std::vector<T> a;
  std::vector<std::vector<T>> physical;
  if (!a_reuse) {
    if (tmem_a) {
      physical.resize(group);
      for (unsigned rank = 0; rank < group; ++rank)
        physical[rank] = tcgen05_unpack_dense_a<T>(
            tm.read_matrix_words(scope(rank), aptr & 0xffff, 128,
                                 desc.k * sizeof(T) / (sparse ? 8 : 4)),
            desc.a_type);
    } else
      a = gather(1, m);
  }
  if (!ws) {
    const unsigned owner =
        thread->get_tid().x +
        thread->get_ntid().x *
            (thread->get_tid().y + thread->get_ntid().y * thread->get_tid().z);
    const bool valid = tcgen05_collect_a(
        desc, group, folded, dst >> 16, integer, false, a_control, a, physical,
        [&](tcgen05_a_signature signature, std::vector<T> &values) {
          return tm.a_collector(scope(0), owner, a_control, signature, values);
        });
    assert(valid && "A reuse requires a compatible prior fill");
  }
  auto compute_desc = desc;
  if (sparse) {
    const uint32_t meta = tcgen05_eval_address(inst->operand_lookup(3), thread);
    assert((meta >> 16) == (dst >> 16));
    std::vector<std::vector<uint32_t>> metadata(group);
    for (unsigned rank = 0; rank < group; ++rank)
      metadata[rank] = tm.read_matrix_words(scope(rank), meta & 0xffff, 128, 2);
    std::vector<std::vector<T>> expanded;
    const bool valid = tcgen05_expand_sparse_a(desc, a, physical, metadata,
                                               folded, dst >> 16, expanded);
    assert(valid && "Invalid sparse MMA metadata indices");
    physical = std::move(expanded);
  }
  std::vector<uint32_t> output;
  if (!physical.empty()) {
    compute_desc.transpose_a = false;
    output = tcgen05_dense_unscaled_tmem_compute(compute_desc, physical, b,
                                                 input, accumulate, folded,
                                                 dst >> 16, scale_input_d);
  } else {
    output = tcgen05_dense_unscaled_compute(desc, a, b, input, accumulate,
                                            scale_input_d);
  }
  // The multiply reads the original A image; shift changes backing TMEM for
  // subsequent instructions. New fused-shift native probes qualify this order.
  if (ashift)
    for (unsigned rank = 0; rank < group; ++rank) {
      const bool shifted = tm.shift_down(scope(rank), aptr);
      assert(shifted);
    }
  for (unsigned rank = 0; rank < group; ++rank) {
    const auto begin = output.begin() + rank * local_m * n;
    tm.write_accumulator(scope(rank), dst,
                         std::vector<uint32_t>(begin, begin + local_m * n),
                         local_m, n, folded, disable_lanes.data() + rank * 4);
  }
  inst_t::tcgen05_dyn_info_t timing;
  timing.mma_work = 2ull * m * n * desc.k / (sparse ? 2 : 1);
  timing.mma = tcgen05_metadata(half      ? tcgen05_mma_kind::half
                                : integer ? tcgen05_mma_kind::i8
                                : tf32    ? tcgen05_mma_kind::tf32
                                          : tcgen05_mma_kind::fp8,
                                desc, group, tmem_a, ws,
                                collector.reuses() || a_reuse || ashift);
  timing.mma.a_reuse = a_reuse;
  timing.mma.a_shift = ashift;
  tcgen05_account_shared(timing.mma, shared_reads.reads);
  const_cast<ptx_instruction *>(inst)->set_tcgen05_dyn_info(
      thread->get_laneid(), timing);
}
void tcgen05_mma_unscaled_ptx(const ptx_instruction *inst,
                              ptx_thread_info *thread) {
  if (tcgen05_has_option(inst, TCGEN05_KIND_F16_OPTION))
    dense_unscaled_mma_ptx<uint16_t>(inst, thread);
  else if (tcgen05_has_option(inst, TCGEN05_KIND_TF32_OPTION))
    dense_unscaled_mma_ptx<uint32_t>(inst, thread);
  else
    dense_unscaled_mma_ptx<uint8_t>(inst, thread);
}
} // namespace flash_gpgpu_sim
