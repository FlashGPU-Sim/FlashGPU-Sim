#pragma once

#include "internal.h"

namespace flash_gpgpu_sim {
namespace sass {
namespace functional_detail {

// Restore only arm-local frames: common ancestors may have acquired arrivals
// while this arm was suspended and must not be overwritten by a snapshot.
inline bool resume_saved_path(warp_state &state,
                              std::vector<collective_return_path> &paths) {
  for (auto it = paths.begin(); it != paths.end(); ++it) {
    if (it->common_stack != state.reconvergence_stack)
      continue;
    bool available = true;
    for (const auto &entry : it->local_frames)
      available &= !state.reconvergence[entry.first].valid;
    if (!available)
      continue;
    for (auto entry = it->local_frames.rbegin();
         entry != it->local_frames.rend(); ++entry) {
      state.reconvergence[entry->first] = std::move(entry->second);
      state.reconvergence_stack.push_back(entry->first);
    }
    state.pc = it->pc;
    state.active_mask = it->active_mask;
    paths.erase(it);
    return true;
  }
  return false;
}

inline step_result yield_to_sibling(const instruction &inst,
                                    warp_state &state) {
  bool participates = false;
  for (unsigned lane = 0; lane < kWarpLanes; ++lane)
    participates |=
        (state.active_mask & (1u << lane)) && lane_executes(inst, state, lane);
  // YIELD is a scheduling hint, not a fence or an implicit collective. Never
  // split a currently executing collective marker's merged lane set.
  if (!participates || state.collective_executing_mask) {
    advance(inst, state);
    return {step_status::kAdvanced, {}};
  }
  for (size_t depth = state.reconvergence_stack.size(); depth > 0; --depth) {
    auto &frame = state.reconvergence[state.reconvergence_stack[depth - 1]];
    const std::vector<unsigned> common(state.reconvergence_stack.begin(),
                                       state.reconvergence_stack.begin() +
                                           depth);
    const bool saved_sibling =
        std::any_of(state.yielded_paths.begin(), state.yielded_paths.end(),
                    [&](const collective_return_path &p) {
                      return p.common_stack == common;
                    });
    if (frame.pending_paths.empty() && !saved_sibling)
      continue;
    collective_return_path current;
    current.pc = inst.pc + kInstructionBytes;
    current.active_mask = state.active_mask;
    current.common_stack = common;
    while (state.reconvergence_stack.size() > depth) {
      const auto id = state.reconvergence_stack.back();
      current.local_frames.emplace_back(id, std::move(state.reconvergence[id]));
      state.reconvergence[id] = reconvergence_state{};
      state.reconvergence_stack.pop_back();
    }
    if (!frame.pending_paths.empty()) {
      const auto next = frame.pending_paths.back();
      frame.pending_paths.pop_back();
      state.pc = next.pc;
      state.active_mask = next.active_mask;
    } else if (!resume_saved_path(state, state.yielded_paths)) {
      return unsupported(inst, "YIELD cannot restore sibling frames");
    }
    state.yielded_paths.push_back(std::move(current));
    return {step_status::kAdvanced, {}};
  }
  // Implicit WARPSYNC frames and unstructured independent paths have no
  // arm-local BSSY frames to suspend when the explicit stack is empty.
  if (state.reconvergence_stack.empty()) {
    auto &paths = state.warp_sync_stack.empty()
                      ? state.independent_paths
                      : state.warp_sync_stack.back().pending_paths;
    if (!paths.empty()) {
      const auto next = paths.back();
      paths.pop_back();
      paths.insert(paths.begin(),
                   {inst.pc + kInstructionBytes, state.active_mask});
      state.pc = next.pc;
      state.active_mask = next.active_mask;
      return {step_status::kAdvanced, {}};
    }
  }
  advance(inst, state);
  return {step_status::kAdvanced, {}};
}

inline step_result execute_yield(const instruction &inst, warp_state &state,
                                 execution_context &) {
  if (!has_typed_operands(inst, 0))
    return unsupported(inst, "YIELD must not have operands");
  return yield_to_sibling(inst, state);
}

} // namespace functional_detail
} // namespace sass
} // namespace flash_gpgpu_sim
