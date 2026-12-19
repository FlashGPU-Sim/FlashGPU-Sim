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
// .BROADCAST additionally replicates the same response and the same
// 16-byte completion to every other CTA in the issuing cluster, at
// the same shared offsets in each peer (the PTX
// .multicast::cluster::all semantics).  The adapter installs the
// shared cluster_broadcast_state for the issuing cluster in the
// execution context; resident peers are written immediately and
// peers that have not become resident yet receive the copy when
// they register.  A broadcast whose peer set is unknown, or with a
// peer that already departed, fails closed before any claim is made,
// so a canceled cluster is never claimed without its response being
// deliverable to the whole issuing cluster.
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

  // A predicated-off UGETNEXTWORKID claims nothing and validates no
  // addresses, matching guarded-off execution of other uniform ops.
  if (!any_lane_executes(inst, state)) {
    advance(inst, state);
    return {step_status::kAdvanced, {}};
  }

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
  // The 16-byte response must not overwrite the 8-byte mbarrier it
  // completes (in this CTA or, for .BROADCAST, in any peer).
  if (response_address < mbarrier_address + 8 &&
      mbarrier_address < response_address + 16)
    return unsupported(
        inst, "UGETNEXTWORKID response overlaps its mbarrier");

  if (context.memory == nullptr || context.cta == nullptr)
    return unsupported(inst, "UGETNEXTWORKID requires CTA memory and state");
  if (!context.cluster_launch_control)
    return unsupported(
        inst, "UGETNEXTWORKID requires a launch cursor in this context");
  if (!ensure_mbarrier_imported(mbarrier_address, context))
    return unsupported(inst,
                       "UGETNEXTWORKID references uninitialized mbarrier");
  if (broadcast &&
      (!context.clc_cluster ||
       !context.clc_cluster->can_broadcast(context.clc_cluster_rank,
                                           context.memory, context.cta)))
    return unsupported(
        inst, "UGETNEXTWORKID.BROADCAST requires the issuing cluster peer "
              "set with no departed peer in this context");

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

  uint32_t peer_deliveries = 0;
  uint32_t peers_expected = 0;
  if (broadcast) {
    peers_expected = context.clc_cluster->cluster_size() - 1;
    if (!context.clc_cluster->broadcast(context.clc_cluster_rank,
                                        response_address, mbarrier_address,
                                        response, &peer_deliveries) ||
        peer_deliveries != peers_expected)
      return unsupported(
          inst, "UGETNEXTWORKID.BROADCAST peer delivery failed");
  }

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
  effect.peer_deliveries = peer_deliveries;
  effect.peers_expected = peers_expected;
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
