#include "../../gpu-sim.h"
#include "operands.h"
#include "ptx_internal.h"

namespace flash_gpgpu_sim {
void tcgen05_mma_tf32_ptx(const ptx_instruction *inst,
                          ptx_thread_info *thread) {
  tcgen05_shared_reads shared_reads;
  const unsigned group = tcgen05_cta_group(inst);
  const auto targets = tcgen05_ptx_targets(inst, thread);
  const bool tmem_a = inst->operand_lookup(1).is_memory_operand();
  const auto desc = tcgen05_decode_tf32_mma_descriptor(
      tcgen05_read_operand(inst, thread, 3).u32, group);
  const auto m = desc.m, n = desc.n, local_m = m / group;
  const bool folded = group == 2 && m == 128;
  unsigned enable = 4;
  std::vector<uint32_t> disable_lanes(4 * group, 0);
  if (inst->operand_lookup(4).is_vector()) {
    disable_lanes = tcgen05_read_disable_output_lanes(inst->operand_lookup(4),
                                                      thread, group);
    enable = 5;
  }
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
  auto gather = [&](unsigned operand, unsigned rows) {
    const auto sd = tcgen05_decode_mma_shared_descriptor(
        tcgen05_read_u64_operand(inst, thread, operand).u64);
    shared_reads.begin_operand();
    std::vector<uint32_t> values;
    const bool ok = tcgen05_gather_shared(
        sd, rows, desc.k, group, false, values,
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
    std::vector<std::vector<uint32_t>> physical(group);
    for (unsigned rank = 0; rank < group; ++rank)
      physical[rank] =
          tm.read_matrix_words(scope(rank), aptr & 0xffff, 128, desc.k);
    output = tcgen05_mma_tf32_tmem_a_compute_words(desc, physical, b, input,
                                                   accumulate, folded,
                                                   aptr >> 16, scale_input_d);
  } else {
    output = tcgen05_mma_tf32_compute_words(m, n, gather(1, m), b, input,
                                            accumulate, desc.negate_a,
                                            desc.negate_b, scale_input_d);
  }
  for (unsigned rank = 0; rank < group; ++rank) {
    const auto begin = output.begin() + rank * local_m * n;
    tm.write_accumulator(scope(rank), dst,
                         std::vector<uint32_t>(begin, begin + local_m * n),
                         local_m, n, folded, disable_lanes.data() + rank * 4);
  }
  inst_t::tcgen05_dyn_info_t timing;
  timing.mma_work = 2ull * m * n * desc.k;
  timing.mma = tcgen05_metadata(tcgen05_mma_kind::tf32, desc, group, tmem_a);
  tcgen05_account_shared(timing.mma, shared_reads.reads);
  const_cast<ptx_instruction *>(inst)->set_tcgen05_dyn_info(
      thread->get_laneid(), timing);
}
} // namespace flash_gpgpu_sim
