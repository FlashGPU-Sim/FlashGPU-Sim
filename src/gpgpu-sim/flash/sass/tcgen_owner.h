#pragma once
#include "frontend.h"

namespace flash_gpgpu_sim {
namespace sass {
inline bool tcgen05_single_thread_instruction(const instruction &inst) {
  const auto base = inst.opcode.substr(0, inst.opcode.find('.'));
  return base == "UTCHMMA" || base == "UTCQMMA" || base == "UTCIMMA" ||
         base == "UTCOMMA" || base == "UTCCP" || base == "UTCSHIFT" ||
         base == "UTCBAR";
}
// Recognize the adjacent ELECT/UTC* lowering only. An old election must not
// silently redirect an unrelated instruction, nor alter collective LD/ST.
inline uint32_t tcgen05_elected_mask(const instruction &inst,
                                     const warp_state &warp,
                                     uint32_t executing) {
  if (tcgen05_single_thread_instruction(inst) &&
      warp.last_elect_pc != UINT64_MAX &&
      warp.last_elect_pc + kInstructionBytes == inst.pc &&
      warp.last_elect_lane < kWarpLanes &&
      (executing & (1u << warp.last_elect_lane)))
    return 1u << warp.last_elect_lane;
  return executing;
}
inline unsigned tcgen05_owner_lane(const instruction &inst,
                                   const warp_state &warp) {
  uint32_t executing = warp.active_mask;
  if (inst.has_guard)
    for (unsigned lane = 0; lane < kWarpLanes; ++lane) {
      const bool predicate = inst.guard.kind == operand_kind::kUniformPredicate
                                 ? warp.read_uniform_predicate(inst.guard.index)
                                 : warp.read_predicate(lane, inst.guard.index);
      if (predicate == inst.guard.negated)
        executing &= ~(1u << lane);
    }
  executing = tcgen05_elected_mask(inst, warp, executing);
  return executing ? unsigned(__builtin_ctz(executing)) : kWarpLanes;
}
} // namespace sass
} // namespace flash_gpgpu_sim
