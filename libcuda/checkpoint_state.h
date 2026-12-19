#pragma once

// Process checkpoint state machine for the CUDA checkpoint driver APIs.
//
// The simulator runs in the application process and its device memory lives
// in host-side simulator structures, so a checkpoint of the calling process
// is a state transition (after quiescing submitted work) rather than a copy:
// memory contents are exactly where restore needs them.  Anything this model
// cannot honour -- another process, custom storage, GPU remapping, reserved
// argument bits -- is rejected by the API layer instead of being silently
// ignored.  State values match CUprocessState.

#include <cstdint>
#include <mutex>

namespace flash_gpgpu_sim {

enum class checkpoint_state : int {
  running = 0,       // CU_PROCESS_STATE_RUNNING
  locked = 1,        // CU_PROCESS_STATE_LOCKED
  checkpointed = 2,  // CU_PROCESS_STATE_CHECKPOINTED
};

enum class checkpoint_transition {
  lock,
  checkpoint,
  restore,
  unlock,
};

// Pure transition table, kept separate so it is unit-testable without the
// simulator.  Returns false and leaves *next untouched for every transition
// outside running -> locked -> checkpointed -> locked -> running.
inline bool checkpoint_next_state(checkpoint_state state,
                                  checkpoint_transition transition,
                                  checkpoint_state *next) {
  if (next == nullptr) return false;
  switch (transition) {
    case checkpoint_transition::lock:
      if (state != checkpoint_state::running) return false;
      *next = checkpoint_state::locked;
      return true;
    case checkpoint_transition::checkpoint:
      if (state != checkpoint_state::locked) return false;
      *next = checkpoint_state::checkpointed;
      return true;
    case checkpoint_transition::restore:
      if (state != checkpoint_state::checkpointed) return false;
      *next = checkpoint_state::locked;
      return true;
    case checkpoint_transition::unlock:
      if (state != checkpoint_state::locked) return false;
      *next = checkpoint_state::running;
      return true;
  }
  return false;
}

class checkpoint_process_state {
 public:
  checkpoint_state state() const {
    std::lock_guard<std::mutex> guard(mutex_);
    return state_;
  }

  // New device work is only accepted while running; a locked or
  // checkpointed process must reject launches instead of racing a restore.
  bool accepts_new_work() const {
    return state() == checkpoint_state::running;
  }

  bool apply(checkpoint_transition transition) {
    std::lock_guard<std::mutex> guard(mutex_);
    checkpoint_state next = state_;
    if (!checkpoint_next_state(state_, transition, &next)) return false;
    state_ = next;
    return true;
  }

 private:
  mutable std::mutex mutex_;
  checkpoint_state state_ = checkpoint_state::running;
};

// Argument validation for the 64-byte optional-argument blocks.  The blocks
// are inspected as words so this header does not depend on a toolkit version
// that declares the checkpoint argument structs.  Reserved words must be
// zero, exactly as the driver API requires.
inline bool checkpoint_args_reserved_zero(const void *args, unsigned first_word,
                                          unsigned word_count) {
  if (args == nullptr) return true;  // Args are optional.
  const auto *words = static_cast<const uint64_t *>(args);
  for (unsigned i = first_word; i < word_count; ++i) {
    if (words[i] != 0) return false;
  }
  return true;
}

}  // namespace flash_gpgpu_sim
