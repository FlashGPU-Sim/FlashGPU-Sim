#include "../../gpu-sim.h"
#include "dense_unscaled.h"
#include "operands.h"
#include "ptx_internal.h"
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
  const auto raw = tcgen05_read_operand(inst, thread, 3).u32;
  const auto desc = integer ? tcgen05_decode_i8_mma_descriptor(raw, group)
                    : tf32  ? tcgen05_decode_tf32_mma_descriptor(raw, group)
                            : tcgen05_decode_fp8_mma_descriptor(raw, group);
  const auto m = desc.m, n = desc.n, local_m = m / group;
  const bool folded = group == 2 && m == 128;
  unsigned enable = 4;
  std::vector<uint32_t> disable_lanes(4 * group, 0);
  if (inst->operand_lookup(4).is_vector()) {
    disable_lanes = tcgen05_read_disable_output_lanes(inst->operand_lookup(4),
                                                      thread, group);
    enable = 5;
  }
  assert(tf32 || inst->get_num_operands() == enable + 1);
  const unsigned scale_input_d =
      tcgen05_read_scale_input_d(inst, thread, enable);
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
        sd, rows, desc.k, group, format, transpose, values,
        [&](unsigned rank, uint32_t address, void *value, unsigned bytes) {
          shared_reads.add(address, bytes, rank);
          targets[rank].smem->read(address, bytes, value);
          return true;
        });
    assert(ok);
    return values;
  };
  const auto b = gather(2, n);
  std::vector<uint32_t> input;
  if (accumulate)
    for (unsigned rank = 0; rank < group; ++rank) {
      const auto part =
          tm.read_accumulator(scope(rank), dst, local_m, n, folded);
      input.insert(input.end(), part.begin(), part.end());
    }
  std::vector<uint32_t> output;
  if (tmem_a) {
    std::vector<std::vector<T>> physical(group);
    for (unsigned rank = 0; rank < group; ++rank)
      physical[rank] = tcgen05_unpack_dense_a<T>(
          tm.read_matrix_words(scope(rank), aptr & 0xffff, 128,
                               desc.k * sizeof(T) / 4),
          desc.a_type);
    output = tcgen05_dense_unscaled_tmem_compute(desc, physical, b, input,
                                                 accumulate, folded, aptr >> 16,
                                                 scale_input_d);
  } else {
    output = tcgen05_dense_unscaled_compute(desc, gather(1, m), b, input,
                                            accumulate, scale_input_d);
  }
  for (unsigned rank = 0; rank < group; ++rank) {
    const auto begin = output.begin() + rank * local_m * n;
    tm.write_accumulator(scope(rank), dst,
                         std::vector<uint32_t>(begin, begin + local_m * n),
                         local_m, n, folded, disable_lanes.data() + rank * 4);
  }
  inst_t::tcgen05_dyn_info_t timing;
  timing.mma_work = 2ull * m * n * desc.k;
  timing.mma = tcgen05_metadata(integer ? tcgen05_mma_kind::i8
                                : tf32  ? tcgen05_mma_kind::tf32
                                        : tcgen05_mma_kind::fp8,
                                desc, group, tmem_a);
  tcgen05_account_shared(timing.mma, shared_reads.reads);
  const_cast<ptx_instruction *>(inst)->set_tcgen05_dyn_info(
      thread->get_laneid(), timing);
}
void tcgen05_mma_unscaled_ptx(const ptx_instruction *inst,
                              ptx_thread_info *thread) {
  if (tcgen05_has_option(inst, TCGEN05_KIND_TF32_OPTION))
    dense_unscaled_mma_ptx<uint32_t>(inst, thread);
  else
    dense_unscaled_mma_ptx<uint8_t>(inst, thread);
}
} // namespace flash_gpgpu_sim
