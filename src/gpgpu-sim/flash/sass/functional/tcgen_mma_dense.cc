#include "../../tcgen05/ws_mask.h"
#include "../decode/tcgen_collector.h"
#include "tcgen_mma_internal.h"
namespace flash_gpgpu_sim {
namespace sass {
namespace functional_detail {
static step_result half_mma_scaled(const instruction &inst, warp_state &state,
                                   execution_context &context,
                                   unsigned scale_input_d, bool ashift) {
  const bool ws = inst.opcode == "UTCHMMA.WS" || inst.opcode == "UTCQMMA.WS" ||
                  inst.opcode == "UTCIMMA.WS";
  const unsigned group =
      (inst.opcode == "UTCHMMA.2CTA" || inst.opcode == "UTCQMMA.2CTA" ||
       inst.opcode == "UTCIMMA.2CTA")
          ? 2
          : 1;
  if ((inst.operands.size() != 6 && inst.operands.size() != 7) ||
      !context.cta || !context.memory)
    return unsupported(inst,
                       "half MMA requires six/seven operands and CTA memory");
  if (!any_lane_executes(inst, state)) {
    advance(inst, state);
    return {step_status::kAdvanced, {}};
  }
  if (group == 2 &&
      (!context.cluster ||
       context.cluster->ctas.size() < (context.cga_cta_id & ~1u) + 2 ||
       context.cluster->memories.size() < (context.cga_cta_id & ~1u) + 2))
    return unsupported(inst, "paired half MMA requires two resident CTAs");
  operand ar, br, dr, metadata;
  operand a_operand = inst.operands[0];
  tcgen05_collector_op a_control;
  if (!decode_a_collector_operand(a_operand.text, a_control) ||
      (ws && a_control != tcgen05_collector_op::discard))
    return unsupported(inst, "invalid A collector control");
  operand b_operand = inst.operands[1];
  tcgen05_ws_collector_control collector;
  if (ws && !decode_ws_collector_operand(b_operand.text, collector))
    return unsupported(inst, "invalid WS B collector control");
  uint32_t destination = 0, a_address = 0;
  const bool tmem_a = tmem_address(a_operand, state, a_address);
  if ((!tmem_a && !wrapped_uniform(a_operand, "gdesc", ar)) ||
      !wrapped_uniform(b_operand, "gdesc", br) ||
      !tmem_address(inst.operands[2], state, destination) ||
      !wrapped_uniform(inst.operands[3], "tmem", metadata) ||
      !wrapped_uniform(inst.operands[4], "idesc", dr) ||
      (!tmem_a && ar.index >= kZeroUniformRegister - 1) ||
      br.index >= kZeroUniformRegister - 1 ||
      inst.operands.back().kind != operand_kind::kUniformPredicate)
    return unsupported(inst, "unqualified UTCHMMA operand layout");
  const uint32_t idesc = state.read_uniform_register(dr.index);
  const bool sparse = idesc & 4;
  if (!sparse && state.read_uniform_register(metadata.index) != 0)
    return unsupported(inst, "dense MMA requires a zero metadata operand");
  std::vector<uint32_t> disable_lanes(4 * group, 0);
  uint64_t ws_mask = 0;
  if (inst.operands.size() == 7) {
    const auto &mask = inst.operands[5];
    const unsigned words = ws ? 2 : disable_lanes.size();
    if (mask.kind != operand_kind::kUniformRegister ||
        (mask.index != kZeroUniformRegister &&
         mask.index + words > kZeroUniformRegister))
      return unsupported(inst, "invalid MMA mask register group");
    if (ws) {
      ws_mask = read_uniform_register_pair(state, mask.index);
    } else if (!read_output_lane_mask(mask, state, disable_lanes)) {
      return unsupported(inst, "invalid MMA output-lane mask");
    }
  }
  return unscaled_mma(inst, state, context, idesc, tmem_a, a_address,
                      destination, ar, br, disable_lanes.data(), scale_input_d,
                      collector, ws_mask, a_control, ashift);
}

step_result half_mma(const instruction &inst, warp_state &state,
                     execution_context &context) {
  const auto suffix = inst.opcode.find(".ASHIFT");
  if (suffix != std::string::npos) {
    if (suffix + 7 != inst.opcode.size())
      return unsupported(inst, "invalid fused A shift opcode");
    auto normalized = inst;
    normalized.opcode.erase(suffix);
    unsigned scale = 0;
    if (!normalized.operands.empty() &&
        normalized.operands.back().kind == operand_kind::kImmediate) {
      const auto value = normalized.operands.back().immediate;
      if ((normalized.opcode != "UTCHMMA" &&
           normalized.opcode != "UTCHMMA.2CTA") ||
          value < 0 || value > 15)
        return unsupported(inst, "invalid shifted MMA scale-input-d");
      scale = unsigned(value);
      normalized.operands.pop_back();
    }
    return half_mma_scaled(normalized, state, context, scale, true);
  }
  if (!inst.operands.empty() &&
      inst.operands.back().kind == operand_kind::kImmediate) {
    const auto shift = inst.operands.back().immediate;
    if ((inst.opcode != "UTCHMMA" && inst.opcode != "UTCHMMA.2CTA") ||
        shift < 0 || shift > 15 ||
        (inst.operands.size() != 7 && inst.operands.size() != 8) ||
        inst.operands[inst.operands.size() - 2].kind !=
            operand_kind::kUniformPredicate)
      return unsupported(inst, "invalid MMA scale-input-d immediate");
    auto normalized = inst;
    normalized.operands.pop_back();
    return half_mma_scaled(normalized, state, context, unsigned(shift), false);
  }
  return half_mma_scaled(inst, state, context, 0, false);
}
} // namespace functional_detail
} // namespace sass
} // namespace flash_gpgpu_sim
