#include "internal.h"

#include <array>
#include <cstdint>

namespace flash_gpgpu_sim {
namespace sass {
namespace functional_detail {
namespace {

// UGETNEXTWORKID is the SASS form of PTX
// clusterlaunchcontrol.try_cancel: .SELFCAST for the plain form and
// .BROADCAST for .multicast::cluster::all.  Both operands are uniform
// registers holding shared-memory addresses: [response], [mbarrier].
// The query side (is_canceled / get_first_ctaid) has no dedicated SASS
// opcode; ptxas lowers it to ordinary ALU on the response words, which
// fixes the response layout implemented here:
//   word0 = first_ctaid.x
//   word1 = (first_ctaid.z << 16) | (first_ctaid.y & 0xffff)
//   word2 = canceled ? 1 : 0
//   word3 = 0
// Completion is a 16-byte mbarrier complete-tx, matching the PTX form.
//
// .BROADCAST additionally replicates the response and completion to
// every CTA in the cluster on hardware.  The functional frontend owns
// only the issuing CTA's memory and mbarrier state, and cluster peers
// may live in other runtime instances, so peer replication is not
// performed here: the claim, local response, and local completion are
// exact, the effect records the broadcast, and peer delivery remains
// an explicit gap (see COVERAGE.md).
step_result execute_ugetnextworkid(const instruction &inst, warp_state &state,
                                   execution_context &context) {
  const bool broadcast = inst.opcode == "UGETNEXTWORKID.BROADCAST";
  if (!broadcast && inst.opcode != "UGETNEXTWORKID.SELFCAST")
    return unsupported(inst, "unsupported UGETNEXTWORKID form");

  const operand *response_operand =
      get_operand(inst, 0, operand_kind::kMemoryAddress);
  const operand *mbarrier_operand =
      get_operand(inst, 1, operand_kind::kMemoryAddress);
  if (!has_typed_operands(inst, 2) || response_operand == nullptr ||
      mbarrier_operand == nullptr || response_operand->has_prefix ||
      mbarrier_operand->has_prefix ||
      response_operand->address_groups.size() != 1 ||
      mbarrier_operand->address_groups.size() != 1)
    return unsupported(inst, "expected [URresponse], [URmbarrier] operands");

  auto uniform_address = [&](const operand &address, uint64_t &value) {
    const address_expression &group = address.address_groups[0];
    if (group.terms.size() != 1)
      return false;
    const address_term &term = group.terms[0];
    if (term.kind != address_term_kind::kUniformRegister || term.wide ||
        term.negated)
      return false;
    value = state.read_uniform_register(term.index);
    return true;
  };
  uint64_t response_address = 0;
  uint64_t mbarrier_address = 0;
  if (!uniform_address(*response_operand, response_address) ||
      !uniform_address(*mbarrier_operand, mbarrier_address))
    return unsupported(
        inst, "UGETNEXTWORKID addresses must each be one uniform register");
  if (response_address % 16 != 0 || mbarrier_address % 8 != 0)
    return unsupported(
        inst, "UGETNEXTWORKID response/mbarrier addresses are misaligned");

  if (!any_lane_executes(inst, state)) {
    advance(inst, state);
    return {step_status::kAdvanced, {}};
  }
  if (context.memory == nullptr || context.cta == nullptr)
    return unsupported(inst, "UGETNEXTWORKID requires CTA memory and state");
  if (!context.cluster_launch_control)
    return unsupported(
        inst, "UGETNEXTWORKID requires a launch cursor in this context");
  if (!ensure_mbarrier_imported(mbarrier_address, context))
    return unsupported(inst,
                       "UGETNEXTWORKID references uninitialized mbarrier");

  std::array<uint32_t, 3> first_ctaid{};
  const bool canceled = context.cluster_launch_control(broadcast, first_ctaid);
  const std::array<uint32_t, 4> response{
      canceled ? first_ctaid[0] : 0,
      canceled ? ((first_ctaid[2] << 16) | (first_ctaid[1] & 0xffffu)) : 0,
      canceled ? 1u : 0u, 0};
  if (!context.memory->write(memory_space::kShared, response_address,
                             response.data(), sizeof(response)))
    return memory_fault(inst, memory_space::kShared, response_address,
                        sizeof(response));
  context.record_memory_access(0, memory_space::kShared, response_address,
                               sizeof(response), true);
  if (!context.cta->complete_mbarrier_transaction(mbarrier_address, 16, true))
    return unsupported(inst, "UGETNEXTWORKID mbarrier completion failed");

  functional_mbarrier_effect mbarrier_effect;
  mbarrier_effect.valid = true;
  mbarrier_effect.address = static_cast<uint32_t>(mbarrier_address);
  mbarrier_effect.count = 16;
  context.record_mbarrier_effect(0, mbarrier_effect);

  functional_clc_effect effect;
  effect.valid = true;
  effect.broadcast = broadcast;
  effect.canceled = canceled;
  effect.response_address = static_cast<uint32_t>(response_address);
  effect.mbarrier_address = static_cast<uint32_t>(mbarrier_address);
  effect.first_ctaid = first_ctaid;
  context.clc_effect = effect;

  advance(inst, state);
  return {step_status::kAdvanced, {}};
}

} // namespace

void register_cluster_launch_control_semantics(frontend &target) {
  target.register_semantics("UGETNEXTWORKID.SELFCAST", execute_ugetnextworkid);
  target.register_semantics("UGETNEXTWORKID.BROADCAST", execute_ugetnextworkid);
}

} // namespace functional_detail
} // namespace sass
} // namespace flash_gpgpu_sim
