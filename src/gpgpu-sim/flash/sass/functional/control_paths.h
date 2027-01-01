#pragma once

#include "internal.h"

#include <iterator>

namespace flash_gpgpu_sim {
namespace sass {
namespace functional_detail {

// Restore only arm-local frames: common ancestors may have acquired arrivals
// while this arm was suspended and must not be overwritten by a snapshot.
// A rendezvous can merge a context-free arm into one with extra local frames.
inline bool restore_path_frames(warp_state &state, collective_return_path &path,
                                bool merging = false) {
  if ((!merging && path.common_stack != state.reconvergence_stack) ||
      path.common_stack.size() > state.reconvergence_stack.size() ||
      !std::equal(path.common_stack.begin(), path.common_stack.end(),
                  state.reconvergence_stack.begin()))
    return false;
  for (const auto &entry : path.local_frames)
    if (state.reconvergence[entry.first].valid)
      return false;
  for (auto entry = path.local_frames.rbegin();
       entry != path.local_frames.rend(); ++entry) {
    state.reconvergence[entry->first] = std::move(entry->second);
    state.reconvergence_stack.push_back(entry->first);
  }
  return true;
}

inline bool resume_saved_path(warp_state &state,
                              std::vector<collective_return_path> &paths,
                              uint32_t participants = 0xffffffffu) {
  for (auto it = paths.begin(); it != paths.end(); ++it) {
    if ((it->active_mask & ~participants) || !restore_path_frames(state, *it))
      continue;
    state.pc = it->pc;
    state.active_mask = it->active_mask;
    paths.erase(it);
    return true;
  }
  return false;
}

// Save an arm's control context down to the selected common ancestor. The
// same operation applies when the sibling is outside every active BSSY.
inline collective_return_path suspend_path(warp_state &state, uint64_t pc,
                                           size_t common_depth) {
  collective_return_path path;
  path.pc = pc;
  path.active_mask = state.active_mask;
  path.common_stack.assign(state.reconvergence_stack.begin(),
                           state.reconvergence_stack.begin() + common_depth);
  while (state.reconvergence_stack.size() > common_depth) {
    const auto id = state.reconvergence_stack.back();
    path.local_frames.emplace_back(id, std::move(state.reconvergence[id]));
    state.reconvergence[id] = reconvergence_state{};
    state.reconvergence_stack.pop_back();
  }
  return path;
}

// WARPSYNC can park a BSSY sibling in this queue. EXIT must consult it before
// declaring an enclosing frame incomplete, but must not borrow an unrelated
// arm.
inline bool resume_independent_path(warp_state &state,
                                    uint32_t participants = 0xffffffffu) {
  for (auto it = state.independent_paths.rbegin();
       it != state.independent_paths.rend(); ++it) {
    if (it->active_mask & ~participants)
      continue;
    state.pc = it->pc;
    state.active_mask = it->active_mask;
    state.independent_paths.erase(std::next(it).base());
    return true;
  }
  return false;
}

// Retiring a path can make a parked WARPSYNC runnable. Consult every ordinary
// sibling queue before declaring its enclosing convergence scope incomplete.
// Keep scope membership and saved BSSY compatibility checks in the same path
// restoration helpers used by rendezvous; never resume unrelated outer lanes.
inline bool resume_surviving_sibling(warp_state &state,
                                     uint32_t participants = 0xffffffffu) {
  return resume_saved_path(state, state.yielded_paths, participants) ||
         resume_saved_path(state, state.warp_sync_waiting, participants) ||
         resume_independent_path(state, participants);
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
    auto current = suspend_path(state, inst.pc + kInstructionBytes, depth);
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
  // An independent sibling may live outside a path-local BSSY. Suspend the
  // whole local stack, rather than letting that scope hide runnable siblings.
  auto &paths = state.warp_sync_stack.empty()
                    ? state.independent_paths
                    : state.warp_sync_stack.back().pending_paths;
  const uint32_t participants =
      state.warp_sync_stack.empty()
          ? 0xffffffffu
          : state.warp_sync_stack.back().participating_mask;
  const bool saved_root = std::any_of(
      state.yielded_paths.begin(), state.yielded_paths.end(),
      [&](const collective_return_path &p) {
        return p.common_stack.empty() && !(p.active_mask & ~participants);
      });
  if (!paths.empty() || saved_root) {
    auto current = suspend_path(state, inst.pc + kInstructionBytes, 0);
    if (!paths.empty()) {
      const auto next = paths.back();
      paths.pop_back();
      state.pc = next.pc;
      state.active_mask = next.active_mask;
    } else if (!resume_saved_path(state, state.yielded_paths, participants)) {
      return unsupported(inst, "YIELD cannot restore independent sibling");
    }
    state.yielded_paths.push_back(std::move(current));
    return {step_status::kAdvanced, {}};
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
