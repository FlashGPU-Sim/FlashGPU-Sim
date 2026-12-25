#ifndef FLASH_GPGPU_SIM_FUNCTIONAL_EFFECTS_H_
#define FLASH_GPGPU_SIM_FUNCTIONAL_EFFECTS_H_

#include <cassert>
#include <functional>
#include <utility>
#include <vector>

namespace flash_gpgpu_sim {

// Each simulated cluster owns one queue. Workers append in actual core/warp/
// lane issue order; the simulator drains clusters in index order after ALL
// workers finish the cycle, before any worker can consume a returned value.
// This is functional tie breaking, not an extra simulated pipeline latency.
class functional_effect_queue {
public:
  class scope {
  public:
    explicit scope(functional_effect_queue &queue) : previous_(current_) {
      current_ = &queue;
    }
    ~scope() { current_ = previous_; }
    scope(const scope &) = delete;
    scope &operator=(const scope &) = delete;

  private:
    functional_effect_queue *previous_;
  };

  static bool defer(std::function<void()> effect) {
    if (!current_)
      return false;
    current_->effects_.push_back(std::move(effect));
    return true;
  }

  void commit() {
    assert(current_ == nullptr);
    for (auto &effect : effects_)
      effect();
    effects_.clear();
  }

  bool empty() const { return effects_.empty(); }

private:
  inline static thread_local functional_effect_queue *current_ = nullptr;
  std::vector<std::function<void()>> effects_;
};

} // namespace flash_gpgpu_sim
#endif
