#include "tcgen_mma_internal.h"
namespace flash_gpgpu_sim {
namespace sass {
namespace functional_detail {
step_result tf32_mma(const instruction &inst, warp_state &state,
                     execution_context &context, uint32_t idesc, bool tmem_a,
                     uint32_t a_address, uint32_t destination,
                     const operand &ar, const operand &br,
                     const uint32_t *disable_lanes, unsigned scale_input_d) {
  const unsigned group = inst.opcode == "UTCHMMA.2CTA" ? 2 : 1;
  if ((inst.opcode != "UTCHMMA" && inst.opcode != "UTCHMMA.2CTA") ||
      !tcgen05_tf32_descriptor_supported(idesc, group))
    return unsupported(inst, "unqualified TF32 descriptor");
  const auto desc = tcgen05_decode_tf32_mma_descriptor(idesc, group);
  const auto m = desc.m, n = desc.n, local_m = m / group;
  const bool folded = group == 2 && m == 128;
  if (!tcgen05_mma_tmem_alignment_supported(local_m, folded, destination,
                                            tmem_a, a_address))
    return unsupported(inst, "unqualified TF32 TMEM alignment");
  tcgen05_shared_descriptor_t ad, bd;
  if ((!tmem_a &&
       !shared_descriptor(read_uniform_register_pair(state, ar.index), ad,
                          context)) ||
      !shared_descriptor(read_uniform_register_pair(state, br.index), bd,
                         context))
    return unsupported(inst, "unqualified TF32 shared descriptor");
  functional_tcgen_state *tmem[2] = {};
  functional_memory *memories[2] = {};
  for (unsigned rank = 0; rank < group; ++rank) {
    auto *cta = group == 2
                    ? context.cluster->ctas[(context.cga_cta_id & ~1u) + rank]
                    : context.cta;
    memories[rank] =
        group == 2
            ? context.cluster->memories[(context.cga_cta_id & ~1u) + rank]
            : context.memory;
    if (!cta || !cta->tcgen || !memories[rank])
      return unsupported(inst, "TF32 MMA requires live peer storage");
    tmem[rank] = cta->tcgen.get();
    for (unsigned row = 0; row < (folded ? 128u : local_m); ++row) {
      const unsigned physical_row =
          !folded && local_m == 64 ? (row / 16) * 32 + row % 16 : row;
      if (!tmem[rank]->contains(destination + (physical_row << 16),
                                folded ? n / 2 : n))
        return unsupported(inst, "TF32 MMA destination exceeds allocation");
    }
    if (tmem_a)
      for (unsigned row = 0; row < 128; ++row)
        if (!tmem[rank]->contains((a_address & 0xffff) + (row << 16), desc.k))
          return unsupported(inst, "TF32 MMA A exceeds allocation");
  }
  mma_shared_reads shared_reads;
  auto gather = [&](const tcgen05_shared_descriptor_t &sd, unsigned rows,
                    std::vector<uint32_t> &values) {
    shared_reads.begin_operand();
    return tcgen05_gather_shared(
        sd, rows, desc.k, group, false, values,
        [&](unsigned rank, uint32_t address, void *dst, unsigned bytes) {
          shared_reads.add(address, bytes, rank);
          return memories[rank]->read(memory_space::kShared, address, dst,
                                      bytes);
        });
  };
  std::vector<uint32_t> a, b;
  if ((!tmem_a && !gather(ad, m, a)) || !gather(bd, n, b))
    return unsupported(inst, "TF32 input outside mapped shared memory");
  const auto &predicate = inst.operands.back();
  const bool accumulate =
      state.read_uniform_predicate(predicate.index) != predicate.negated;
  std::vector<uint32_t> input;
  if (accumulate)
    for (unsigned rank = 0; rank < group; ++rank) {
      const auto part =
          read_accumulator(*tmem[rank], destination, local_m, n, folded);
      input.insert(input.end(), part.begin(), part.end());
    }
  std::vector<uint32_t> output;
  if (tmem_a) {
    std::vector<std::vector<uint32_t>> physical(group);
    for (unsigned rank = 0; rank < group; ++rank)
      physical[rank] = tmem[rank]->memory.read_matrix_words(
          {0, 0}, a_address & 0xffff, 128, desc.k);
    output = tcgen05_mma_tf32_tmem_a_compute_words(
        desc, physical, b, input, accumulate, folded, a_address >> 16,
        scale_input_d);
  } else {
    output = tcgen05_mma_tf32_compute_words(m, n, a, b, input, accumulate,
                                            desc.negate_a, desc.negate_b,
                                            scale_input_d);
  }
  // Read all A/D partitions before writing; they may alias across N halves.
  for (unsigned rank = 0; rank < group; ++rank) {
    const auto begin = output.begin() + rank * local_m * n;
    write_accumulator(*tmem[rank], destination,
                      std::vector<uint32_t>(begin, begin + local_m * n),
                      local_m, n, folded, disable_lanes + rank * 4);
  }
  context.tcgen_mma_effect = {true, false, m, n, desc.k, group};
  context.tcgen_mma_effect.timing =
      tcgen05_metadata(tcgen05_mma_kind::tf32, desc, group, tmem_a);
  context.tcgen_mma_effect.tmem_a = tmem_a;
  context.tcgen_mma_effect.shared_reads = std::move(shared_reads.reads);
  advance(inst, state);
  return {step_status::kAdvanced, {}};
}
} // namespace functional_detail
} // namespace sass
} // namespace flash_gpgpu_sim
