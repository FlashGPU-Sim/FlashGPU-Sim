#include "../../tcgen05/a_collector.h"
#include "../../tcgen05/scaled_mma.h"
#include "../decode/tcgen_collector.h"
#include "../tcgen_owner.h"
#include "tcgen_mma_internal.h"
namespace flash_gpgpu_sim {
namespace sass {
namespace functional_detail {
static step_result scaled_mma(const instruction &inst, warp_state &state,
                              execution_context &context, bool compact) {
  const unsigned group = inst.opcode.find(".2CTA") != std::string::npos ? 2 : 1;
  const unsigned block_size =
      inst.opcode.find(".4X") != std::string::npos ? 16 : 32;
  if (inst.operands.size() != 7 || !context.cta || !context.memory)
    return unsupported(inst,
                       "scaled MMA requires seven operands and CTA memory");
  if (!any_lane_executes(inst, state)) {
    advance(inst, state);
    return {step_status::kAdvanced, {}};
  }
  if (group == 2 &&
      (!context.cluster ||
       context.cluster->ctas.size() < (context.cga_cta_id & ~1u) + 2 ||
       context.cluster->memories.size() < (context.cga_cta_id & ~1u) + 2))
    return unsupported(inst, "paired scaled MMA requires two resident CTAs");
  operand ar, br, dr, sr, metadata;
  auto a_operand = inst.operands[0];
  tcgen05_collector_op a_control;
  if (!decode_a_collector_operand(a_operand.text, a_control))
    return unsupported(inst, "invalid scaled A collector control");
  const bool a_reuse = tcgen05_collector_reuses(a_control);
  uint32_t destination = 0, a_address = 0;
  const bool tmem_a = tmem_address(a_operand, state, a_address);
  if ((!tmem_a && !wrapped_uniform(a_operand, "gdesc", ar)) ||
      !wrapped_uniform(inst.operands[1], "gdesc", br) ||
      !tmem_address(inst.operands[2], state, destination) ||
      !wrapped_uniform(inst.operands[3], "tmem", metadata) ||
      !wrapped_uniform(inst.operands[4], "idesc", dr) ||
      !wrapped_uniform(inst.operands[5], "tmem", sr) ||
      (!tmem_a && ar.index >= kZeroUniformRegister - 1) ||
      br.index >= kZeroUniformRegister - 1 ||
      sr.index >= kZeroUniformRegister - 1 ||
      inst.operands[6].kind != operand_kind::kUniformPredicate)
    return unsupported(inst, "unqualified block-scaled MMA operand layout");
  const uint32_t idesc = state.read_uniform_register(dr.index);
  const bool sparse = idesc & 4;
  const uint32_t meta = state.read_uniform_register(metadata.index);
  if ((!sparse && meta) || (sparse && (meta >> 16)))
    return unsupported(inst, "unqualified block-scaled metadata address");
  if (!tcgen05_scaled_descriptor_supported(idesc, group, compact, block_size,
                                           sparse))
    return unsupported(inst, "unqualified block-scaled descriptor");
  const auto desc = tcgen05_decode_scaled_descriptor(idesc, group, compact,
                                                     block_size, sparse);
  const unsigned m = desc.m, n = desc.n, mma_k = desc.k;
  if (!tcgen05_mma_transpose_shape_supported(desc, group, 1))
    return unsupported(inst, "invalid transposed block-scaled MMA N extent");
  const unsigned a_k = sparse ? mma_k / 2 : mma_k;
  const unsigned scale_blocks = mma_k / tcgen05_scale_k_span(desc);
  tcgen05_shared_descriptor_t ad, bd;
  if ((!tmem_a &&
       !shared_descriptor(read_uniform_register_pair(state, ar.index), ad,
                          context, desc.transpose_a)) ||
      !shared_descriptor(read_uniform_register_pair(state, br.index), bd,
                         context, desc.transpose_b))
    return unsupported(inst, "unqualified scaled MMA shared descriptor");
  const uint32_t sfa = state.read_uniform_register(sr.index);
  // Native SASS prints only the first register of this address pair.
  const uint32_t sfb = state.read_uniform_register(sr.index + 1);
  functional_tcgen_state *tmem[2] = {nullptr, nullptr};
  functional_memory *memories[2] = {nullptr, nullptr};
  const unsigned local_m = m / group;
  const bool folded = group == 2 && m == 128;
  if (!tcgen05_mma_tmem_alignment_supported(local_m, folded, destination,
                                            tmem_a, a_address) ||
      (tmem_a && desc.transpose_a) || destination >> 16 || sfa >> 16 ||
      sfb >> 16)
    return unsupported(inst, "unqualified scaled MMA TMEM row base");
  for (unsigned rank = 0; rank < group; ++rank) {
    auto *cta = group == 2
                    ? context.cluster->ctas[(context.cga_cta_id & ~1u) + rank]
                    : context.cta;
    memories[rank] =
        group == 2
            ? context.cluster->memories[(context.cga_cta_id & ~1u) + rank]
            : context.memory;
    if (!cta || !cta->tcgen || !memories[rank])
      return unsupported(inst, "scaled MMA requires allocated peer storage");
    tmem[rank] = cta->tcgen.get();
    for (unsigned r = 0; r < (folded ? 128u : local_m); ++r)
      if (!tmem[rank]->contains(destination + (r << 16), folded ? n / 2 : n))
        return unsupported(inst, "scaled MMA destination exceeds allocation");
    for (unsigned r = 0; r < 32; ++r)
      if (!tmem[rank]->contains(sfa + (r << 16), (local_m + 31) / 32) ||
          !tmem[rank]->contains(sfb + (r << 16), (n + 31) / 32))
        return unsupported(inst, "scaled MMA scales exceed allocation");
    if (sparse)
      for (unsigned r = 0; r < 128; ++r)
        if (!tmem[rank]->contains(meta + (r << 16), 2))
          return unsupported(inst, "scaled MMA metadata exceeds allocation");
    if (tmem_a)
      for (unsigned r = 0; r < 128; ++r)
        if (!tmem[rank]->contains(a_address + (r << 16),
                                  a_k / (compact ? 8 : 4)))
          return unsupported(inst, "scaled MMA A exceeds allocation");
  }
  mma_shared_reads shared_reads;
  std::vector<uint8_t> a, b;
  auto read_input = [&](const tcgen05_shared_descriptor_t &sd, unsigned rows,
                        unsigned k, uint8_t format, bool transpose,
                        std::vector<uint8_t> &values) {
    shared_reads.begin_operand();
    return tcgen05_gather_scaled(
        sd, rows, k, group, format, compact, values,
        [&](unsigned owner, uint32_t address, void *dst, unsigned bytes) {
          shared_reads.add(address, bytes, owner);
          return memories[owner]->read(memory_space::kShared, address, dst,
                                       bytes);
        },
        transpose);
  };
  if ((!tmem_a && !a_reuse &&
       !read_input(ad, m, a_k, desc.a_type, desc.transpose_a, a)) ||
      !read_input(bd, n, mma_k, desc.b_type, desc.transpose_b, b))
    return unsupported(inst, "scaled MMA inputs outside mapped shared memory");
  std::vector<uint8_t> sa;
  for (unsigned rank = 0; rank < group; ++rank) {
    const auto part = tmem[rank]->memory.read_mxf4_scale_matrix(
        {0, 0}, sfa, local_m, scale_blocks, desc.a_scale_factor_id);
    sa.insert(sa.end(), part.begin(), part.end());
  }
  const auto sb = tcgen05_read_b_scales(
      desc, group,
      [&](unsigned rank, unsigned rows, unsigned blocks, unsigned selector) {
        return tmem[rank]->memory.read_mxf4_scale_matrix({0, 0}, sfb, rows,
                                                         blocks, selector);
      });

  const auto &predicate = inst.operands[6];
  const bool accumulate =
      state.read_uniform_predicate(predicate.index) != predicate.negated;
  std::vector<uint32_t> input;
  if (accumulate)
    for (unsigned rank = 0; rank < group; ++rank) {
      const auto part =
          read_accumulator(*tmem[rank], destination, local_m, n, folded);
      input.insert(input.end(), part.begin(), part.end());
    }
  std::vector<std::vector<uint8_t>> physical;
  if (tmem_a && !a_reuse) {
    physical.resize(group);
    for (unsigned rank = 0; rank < group; ++rank)
      physical[rank] = tcgen05_unpack_scaled_a(
          tmem[rank]->memory.read_matrix_words({0, 0}, a_address, 128,
                                               a_k / (compact ? 8 : 4)),
          desc.a_type, compact);
  }
  const unsigned owner =
      context.warp_id * kWarpLanes + tcgen05_owner_lane(inst, state);
  if (!tcgen05_collect_a(
          desc, group, folded, 0, false, compact, a_control, a, physical,
          [&](tcgen05_a_signature signature, std::vector<uint8_t> &values) {
            return tmem[0]->memory.a_collector({0, 0}, owner, a_control,
                                               signature, values);
          }))
    return unsupported(inst, "A reuse requires a compatible prior fill");
  auto compute_desc = desc;
  if (sparse) {
    std::vector<std::vector<uint32_t>> metadata_words(group);
    for (unsigned rank = 0; rank < group; ++rank)
      metadata_words[rank] =
          tmem[rank]->memory.read_matrix_words({0, 0}, meta, 128, 2);
    std::vector<std::vector<uint8_t>> expanded;
    if (!tcgen05_expand_sparse_a(desc, a, physical, metadata_words, folded, 0,
                                 expanded, compact))
      return unsupported(inst, "invalid sparse block-scaled metadata indices");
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
    const auto begin = output.begin() + rank * local_m * n;
    write_accumulator(*tmem[rank], destination,
                      std::vector<uint32_t>(begin, begin + local_m * n),
                      local_m, n, folded);
  }
  context.tcgen_mma_effect = {true,   true,  desc.m, desc.n,
                              desc.k, group, compact};
  context.tcgen_mma_effect.timing = tcgen05_metadata(
      compact ? tcgen05_mma_kind::fp4 : tcgen05_mma_kind::mixed, desc, group,
      tmem_a, false, a_reuse);
  context.tcgen_mma_effect.timing.a_reuse = a_reuse;
  context.tcgen_mma_effect.tmem_a = tmem_a;
  context.tcgen_mma_effect.shared_reads = std::move(shared_reads.reads);
  advance(inst, state);
  return {step_status::kAdvanced, {}};
}

step_result fp4_mma(const instruction &inst, warp_state &state,
                    execution_context &context) {
  return scaled_mma(inst, state, context, true);
}
step_result mixed_mma(const instruction &inst, warp_state &state,
                      execution_context &context) {
  // Dense masks are bare register groups; block scales are tmem[...] pairs.
  if (inst.operands.size() == 6 ||
      (inst.operands.size() == 7 &&
       inst.operands[5].kind == operand_kind::kUniformRegister))
    return half_mma(inst, state, context);
  return scaled_mma(inst, state, context, false);
}

} // namespace functional_detail
} // namespace sass
} // namespace flash_gpgpu_sim
