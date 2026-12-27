#include "../../tcgen05/a_collector.h"
#include "../../tcgen05/ws_mma.h"
#include "../tcgen_owner.h"
#include "tcgen_mma_internal.h"
namespace flash_gpgpu_sim {
namespace sass {
namespace functional_detail {
template <typename T>
static step_result dense_unscaled_mma(
    const instruction &inst, warp_state &state, execution_context &context,
    uint32_t idesc, bool tmem_a, uint32_t a_address, uint32_t destination,
    const operand &ar, const operand &br, const uint32_t *disable_lanes,
    unsigned scale_input_d, tcgen05_ws_collector_control collector,
    uint64_t ws_mask, tcgen05_collector_op a_control, bool ashift) {
  constexpr bool half = std::is_same_v<T, uint16_t>;
  constexpr bool tf32 = std::is_same_v<T, uint32_t>;
  const bool integer = inst.opcode == "UTCIMMA" ||
                       inst.opcode == "UTCIMMA.2CTA" ||
                       inst.opcode == "UTCIMMA.WS";
  const unsigned group =
      (inst.opcode == "UTCHMMA.2CTA" || inst.opcode == "UTCQMMA.2CTA" ||
       inst.opcode == "UTCIMMA.2CTA")
          ? 2
          : 1;
  const bool ws = inst.opcode == "UTCHMMA.WS" || inst.opcode == "UTCQMMA.WS" ||
                  inst.opcode == "UTCIMMA.WS";
  const bool a_reuse = tcgen05_collector_reuses(a_control);
  const bool sparse = idesc & 4;
  if (!(ws       ? tcgen05_ws_descriptor_supported<T>(idesc, group, integer)
        : sparse ? tcgen05_sparse_unscaled_descriptor_supported<T>(idesc, group,
                                                                   integer)
        : half   ? tcgen05_f16_descriptor_supported(idesc, group)
        : integer ? tcgen05_i8_descriptor_supported(idesc, group)
        : tf32    ? tcgen05_tf32_descriptor_supported(idesc, group)
                  : tcgen05_fp8_descriptor_supported(idesc, group)))
    return unsupported(inst, "unqualified unscaled MMA descriptor");
  const auto desc =
      ws ? tcgen05_decode_ws_descriptor<T>(idesc, group, integer)
      : sparse
          ? tcgen05_decode_sparse_unscaled_descriptor<T>(idesc, group, integer)
      : half    ? tcgen05_decode_f16_mma_descriptor(idesc, group)
      : integer ? tcgen05_decode_i8_mma_descriptor(idesc, group)
      : tf32    ? tcgen05_decode_tf32_mma_descriptor(idesc, group)
                : tcgen05_decode_fp8_mma_descriptor(idesc, group);
  const auto m = desc.m, n = desc.n, local_m = m / group;
  if (!tcgen05_mma_transpose_shape_supported(desc, group, sizeof(T)))
    return unsupported(inst, "invalid transposed byte MMA N extent");
  if (ashift &&
      !tcgen05_ashift_supported(m, tmem_a, ws, false, a_control, group, sparse))
    return unsupported(inst, "invalid fused A shift operands or collector");
  // PTX Layout C: sparse M128/CTA2 uses half of each datapath,
  // whereas dense M128/CTA2 folds the N halves (Layout B).
  const bool folded = (group == 2 && m == 128 && !sparse) || (ws && m < 128);
  const unsigned max_shift = ws ? tcgen05_ws_max_shift(idesc) : 0;
  if (ws && !tcgen05_ws_mask_supported(ws_mask, m, n, max_shift))
    return unsupported(inst, "invalid WS B zero-column descriptor");
  if (!tcgen05_mma_tmem_alignment_supported(local_m, folded, destination,
                                            tmem_a, a_address) ||
      (tmem_a && desc.transpose_a))
    return unsupported(inst, "unqualified unscaled TMEM alignment");
  tcgen05_shared_descriptor_t ad, bd;
  if ((!tmem_a &&
       !shared_descriptor(read_uniform_register_pair(state, ar.index), ad,
                          context, desc.transpose_a)) ||
      !shared_descriptor(read_uniform_register_pair(state, br.index), bd,
                         context, desc.transpose_b))
    return unsupported(inst, "unqualified unscaled shared descriptor");
  uint32_t metadata_address = 0;
  if (sparse && (!tmem_address(inst.operands[3], state, metadata_address) ||
                 (metadata_address >> 16) != (destination >> 16)))
    return unsupported(inst,
                       "sparse metadata and destination alignment differ");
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
      return unsupported(inst, "unscaled MMA requires live peer storage");
    tmem[rank] = cta->tcgen.get();
    for (unsigned row = 0; row < (folded ? 128u : local_m); ++row) {
      const unsigned physical_row =
          !folded && local_m == 64 ? (row / 16) * 32 + row % 16 : row;
      if (!tmem[rank]->contains(destination + (physical_row << 16),
                                folded ? n / (128 / local_m) : n))
        return unsupported(inst, "unscaled MMA destination exceeds allocation");
    }
    if (sparse)
      for (unsigned row = 0; row < 128; ++row)
        if (!tmem[rank]->contains((metadata_address & 0xffff) + (row << 16), 2))
          return unsupported(inst, "sparse metadata exceeds allocation");
    if (tmem_a)
      for (unsigned row = 0; row < 128; ++row)
        if (!tmem[rank]->contains((a_address & 0xffff) + (row << 16),
                                  desc.k * sizeof(T) / (sparse ? 8 : 4)))
          return unsupported(inst, "unscaled MMA A exceeds allocation");
  }
  mma_shared_reads shared_reads;
  auto gather = [&](const tcgen05_shared_descriptor_t &sd, unsigned rows,
                    unsigned k, uint8_t format, bool transpose,
                    std::vector<T> &values) {
    shared_reads.begin_operand();
    return tcgen05_gather_unscaled(
        sd, rows, k, group, format, transpose, values,
        [&](unsigned rank, uint32_t address, void *dst, unsigned bytes) {
          shared_reads.add(address, bytes, rank);
          return memories[rank]->read(memory_space::kShared, address, dst,
                                      bytes);
        });
  };
  std::vector<T> a, b;
  if ((!tmem_a && !a_reuse &&
       !gather(ad, m, sparse ? desc.k / 2 : desc.k, desc.a_type,
               desc.transpose_a, a)) ||
      ((!ws || !collector.reuses()) &&
       !gather(bd, n + max_shift, desc.k, desc.b_type, desc.transpose_b, b)))
    return unsupported(inst, "unscaled input outside mapped shared memory");
  if (ws) {
    const unsigned owner =
        context.warp_id * kWarpLanes + tcgen05_owner_lane(inst, state);
    if (!tmem[0]->memory.ws_b(
            {0, 0}, owner, collector,
            {n, desc.k, desc.b_type, desc.transpose_b, max_shift, integer}, b))
      return unsupported(inst, "WS B reuse requires a compatible prior fill");
    if (!tcgen05_ws_select_b(ws_mask, m, n, desc.k, max_shift, desc.transpose_b,
                             b))
      return unsupported(inst, "invalid WS B collector window");
  }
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
  std::vector<std::vector<T>> physical;
  if (tmem_a && !a_reuse) {
    physical.resize(group);
    for (unsigned rank = 0; rank < group; ++rank)
      physical[rank] =
          tcgen05_unpack_dense_a<T>(tmem[rank]->memory.read_matrix_words(
                                        {0, 0}, a_address & 0xffff, 128,
                                        desc.k * sizeof(T) / (sparse ? 8 : 4)),
                                    desc.a_type);
  }
  if (!ws) {
    const unsigned owner =
        context.warp_id * kWarpLanes + tcgen05_owner_lane(inst, state);
    if (!tcgen05_collect_a(
            desc, group, folded, destination >> 16, integer, false, a_control,
            a, physical,
            [&](tcgen05_a_signature signature, std::vector<T> &values) {
              return tmem[0]->memory.a_collector({0, 0}, owner, a_control,
                                                 signature, values);
            }))
      return unsupported(inst, "A reuse requires a compatible prior fill");
  }
  auto compute_desc = desc;
  if (sparse) {
    std::vector<std::vector<uint32_t>> metadata(group);
    for (unsigned rank = 0; rank < group; ++rank)
      metadata[rank] = tmem[rank]->memory.read_matrix_words(
          {0, 0}, metadata_address & 0xffff, 128, 2);
    std::vector<std::vector<T>> expanded;
    if (!tcgen05_expand_sparse_a(desc, a, physical, metadata, folded,
                                 destination >> 16, expanded))
      return unsupported(inst, "invalid sparse MMA metadata indices");
    physical = std::move(expanded);
  }
  std::vector<uint32_t> output;
  if (!physical.empty()) {
    compute_desc.transpose_a = false;
    output = tcgen05_dense_unscaled_tmem_compute(
        compute_desc, physical, b, input, accumulate, folded, destination >> 16,
        scale_input_d);
  } else {
    output = tcgen05_dense_unscaled_compute(desc, a, b, input, accumulate,
                                            scale_input_d);
  }
  if (ashift)
    for (unsigned rank = 0; rank < group; ++rank) {
      const bool shifted = tmem[rank]->memory.shift_down({0, 0}, a_address);
      assert(shifted); // all eight source columns were checked before execution
    }
  // Read all A/D partitions before writing; they may alias across N halves.
  for (unsigned rank = 0; rank < group; ++rank) {
    const auto begin = output.begin() + rank * local_m * n;
    write_accumulator(*tmem[rank], destination,
                      std::vector<uint32_t>(begin, begin + local_m * n),
                      local_m, n, folded, disable_lanes + rank * 4);
  }
  context.tcgen_mma_effect = {true, !tf32 && !half, m, n, desc.k, group};
  context.tcgen_mma_effect.timing = tcgen05_metadata(
      half      ? tcgen05_mma_kind::half
      : integer ? tcgen05_mma_kind::i8
      : tf32    ? tcgen05_mma_kind::tf32
                : tcgen05_mma_kind::fp8,
      desc, group, tmem_a, ws, collector.reuses() || a_reuse || ashift);
  context.tcgen_mma_effect.timing.a_reuse = a_reuse;
  context.tcgen_mma_effect.timing.a_shift = ashift;
  context.tcgen_mma_effect.ws = ws;
  context.tcgen_mma_effect.tmem_a = tmem_a;
  context.tcgen_mma_effect.shared_reads = std::move(shared_reads.reads);
  advance(inst, state);
  return {step_status::kAdvanced, {}};
}
step_result unscaled_mma(const instruction &inst, warp_state &state,
                         execution_context &context, uint32_t idesc,
                         bool tmem_a, uint32_t a_address, uint32_t destination,
                         const operand &ar, const operand &br,
                         const uint32_t *disable_lanes, unsigned scale_input_d,
                         tcgen05_ws_collector_control collector,
                         uint64_t ws_mask, tcgen05_collector_op a_control,
                         bool ashift) {
  if (inst.opcode == "UTCQMMA" || inst.opcode == "UTCQMMA.2CTA" ||
      inst.opcode == "UTCIMMA" || inst.opcode == "UTCIMMA.2CTA" ||
      inst.opcode == "UTCQMMA.WS" || inst.opcode == "UTCIMMA.WS")
    return dense_unscaled_mma<uint8_t>(
        inst, state, context, idesc, tmem_a, a_address, destination, ar, br,
        disable_lanes, scale_input_d, collector, ws_mask, a_control, ashift);
  if (((idesc >> 7) & 7) != 2 && ((idesc >> 10) & 7) != 2)
    return dense_unscaled_mma<uint16_t>(
        inst, state, context, idesc, tmem_a, a_address, destination, ar, br,
        disable_lanes, scale_input_d, collector, ws_mask, a_control, ashift);
  return dense_unscaled_mma<uint32_t>(
      inst, state, context, idesc, tmem_a, a_address, destination, ar, br,
      disable_lanes, scale_input_d, collector, ws_mask, a_control, ashift);
}
} // namespace functional_detail
} // namespace sass
} // namespace flash_gpgpu_sim
