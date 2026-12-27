#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace flash_gpgpu_sim {

// Per-lane issue eligibility, independent of memory completion and barriers.
// A suspended divergent arm must not delay a disjoint sibling arm. Deadlines
// run concurrently with already-issued memory/compute work.
class lane_issue_delay {
public:
  void suspend(uint32_t mask, uint64_t cycle, unsigned delay) {
    if (!delay)
      return;
    if (mask)
      latest_ready_ = std::max(latest_ready_, cycle + delay);
    for (unsigned lane = 0; lane < 32; ++lane)
      if (mask & (uint32_t{1} << lane))
        ready_[lane] = std::max(ready_[lane], cycle + delay);
  }

  bool ready(uint32_t mask, uint64_t cycle) const {
    if (cycle >= latest_ready_)
      return true;
    for (unsigned lane = 0; lane < 32; ++lane)
      if ((mask & (uint32_t{1} << lane)) && cycle < ready_[lane])
        return false;
    return true;
  }

private:
  std::array<uint64_t, 32> ready_{};
  uint64_t latest_ready_ = 0;
};

} // namespace flash_gpgpu_sim
