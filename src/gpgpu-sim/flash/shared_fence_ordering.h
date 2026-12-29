#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>

namespace flash_gpgpu_sim {

// Shared fences order memory operations of participating lanes. They are not
// execution barriers for register-only instructions or for sibling paths.
// Completion is in issue order for each lane on the shared LSU service path.
class shared_fence_ordering {
public:
  void issue_store(uint32_t mask) {
    each(mask, [&](unsigned i) { ++lanes_[i].issued; });
  }
  void complete_store(uint32_t mask, uint64_t visible) {
    each(mask, [&](unsigned i) {
      auto &lane = lanes_[i];
      assert(lane.completed < lane.issued);
      ++lane.completed;
      lane.visible = std::max(lane.visible, visible);
    });
  }
  void fence(uint32_t mask, bool proxy) {
    each(mask, [&](unsigned i) { lanes_[i].target = lanes_[i].issued; });
    fenced_ |= mask;
    if (proxy)
      proxy_ |= mask;
  }
  bool ready(uint32_t mask, uint64_t cycle, bool proxy_ready) const {
    mask &= fenced_;
    if ((mask & proxy_) && !proxy_ready)
      return false;
    bool result = true;
    each(mask, [&](unsigned i) {
      const auto &lane = lanes_[i];
      result &= lane.completed >= lane.target &&
                (!lane.target || cycle >= lane.visible);
    });
    return result;
  }
  // Consume an ordering obligation before the next memory operation issues;
  // otherwise a newer store's deadline could extend an already satisfied fence.
  void retire(uint32_t mask) {
    fenced_ &= ~mask;
    proxy_ &= ~mask;
  }

private:
  struct lane_state {
    uint64_t issued = 0, completed = 0, target = 0, visible = 0;
  };
  template <typename F> static void each(uint32_t mask, F f) {
    while (mask) {
      const unsigned lane = __builtin_ctz(mask);
      mask &= mask - 1;
      f(lane);
    }
  }
  std::array<lane_state, 32> lanes_{};
  uint32_t fenced_ = 0, proxy_ = 0;
};
} // namespace flash_gpgpu_sim
