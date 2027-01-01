#pragma once

#include <algorithm>

namespace flash_gpgpu_sim {

struct tcgen05_transfer_service {
  unsigned latency = 0;
  unsigned interval = 0;
};

// B200 supplement 2026-12-27: packing halves the register footprint, not
// the TMEM traffic. The 16dp path serializes twice as much work, with one
// additional serialization factor for 256bit transfers. These are SMSP-local
// service cycles, shared by PTX and SASS, not whole-loop measured latencies.
// Restrict the new model to the measured register-footprint range. Wider
// instructions retain their old, explicitly unqualified timing.
inline tcgen05_transfer_service
tcgen05_b200_extended_transfer(unsigned words, unsigned lanes, unsigned bits,
                               bool packed, bool split_pair, bool store) {
  if (!words || words > 32 || (lanes != 16 && lanes != 32) ||
      (bits != 32 && bits != 64 && bits != 128 && bits != 256) ||
      (!packed && !(lanes == 16 && bits == 32)))
    return {};

  unsigned service = std::max(1u, words / 2);
  if (packed)
    service = words;
  if (lanes == 16 && bits >= 64)
    service *= bits == 256 ? 4 : 2;
  if (split_pair)
    service *= 2; // PTX 16x32bx2 lowers to two native half-warp operations.

  if (!store)
    return {6 + service, service};
  // Store completion is pipelined: a whole-loop intercept must not be
  // charged once per instruction as a non-overlappable initiation cost.
  return {std::max(6u, service), service};
}

} // namespace flash_gpgpu_sim
