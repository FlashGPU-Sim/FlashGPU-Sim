#ifndef FLASH_GPGPU_SIM_SASS_LAUNCH_GEOMETRY_H_
#define FLASH_GPGPU_SIM_SASS_LAUNCH_GEOMETRY_H_

#include <algorithm>
#include <cstdint>
#include <array>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>

#include "../frontend.h"

namespace flash_gpgpu_sim {
namespace sass {
namespace runtime_detail {

// Simulator-local address layout shared by functional and timing launches.
constexpr uint64_t kLocalThreadStride = 0x10000;

inline uint32_t active_mask_for_warp(uint64_t threads, unsigned warp_id) {
  const uint64_t first_thread = uint64_t{warp_id} * kWarpLanes;
  if (first_thread >= threads)
    return 0;
  const unsigned remaining = static_cast<unsigned>(
      std::min<uint64_t>(kWarpLanes, threads - first_thread));
  return remaining == kWarpLanes ? std::numeric_limits<uint32_t>::max()
                                 : (uint32_t{1} << remaining) - 1;
}

// Cluster geometry for one CTA: the origin (first CTA id) of its
// thread-block cluster, its rank inside the cluster (x fastest, the
// %cluster_ctarank order), and the cluster size.  A non-cluster
// launch is a cluster of one containing only itself, so
// UGETNEXTWORKID.BROADCAST degenerates to local delivery.  size is
// zero when the cluster dimensions are implausibly large, which
// callers must treat as unsupported rather than wrapping.
struct cluster_geometry {
  std::array<uint32_t, 3> origin{};
  uint32_t rank = 0;
  uint32_t size = 1;
};

inline cluster_geometry cluster_geometry_for(
    const std::array<uint32_t, 3> &cta_id,
    const std::array<uint32_t, 3> &cluster_dim, bool cluster_launch) {
  cluster_geometry result;
  result.origin = cta_id;
  if (!cluster_launch)
    return result;
  std::array<uint32_t, 3> dim{};
  uint64_t size = 1;
  for (unsigned axis = 0; axis < 3; ++axis) {
    dim[axis] = cluster_dim[axis] ? cluster_dim[axis] : 1;
    size *= dim[axis];
    result.origin[axis] = cta_id[axis] - (cta_id[axis] % dim[axis]);
  }
  // Hardware clusters hold at most a few dozen CTAs; anything near
  // this bound is a launch-metadata error, not a real cluster.
  if (size == 0 || size > (uint64_t{1} << 20)) {
    result.size = 0;
    return result;
  }
  result.size = static_cast<uint32_t>(size);
  const uint32_t rx = cta_id[0] - result.origin[0];
  const uint32_t ry = cta_id[1] - result.origin[1];
  const uint32_t rz = cta_id[2] - result.origin[2];
  result.rank = rx + dim[0] * (ry + dim[1] * rz);
  return result;
}

// Process-wide registry of per-cluster broadcast states for adapters
// whose cluster CTAs live in separate runtime instances (the timing
// runtime has one instance per SM).  Keyed by launch uid and cluster
// origin; the registry holds the state until every CTA of the
// cluster has registered and departed, so a broadcast queued for a
// not-yet-resident peer survives the issuer departing.  Entries for
// clusters whose CTAs never all start (canceled clusters never
// create an entry; an aborted launch may leave one) are pruned when
// a later acquire observes them complete.
inline std::shared_ptr<cluster_broadcast_state>
acquire_cluster_broadcast_state(uint64_t launch_uid,
                                const std::array<uint32_t, 3> &origin,
                                uint32_t cluster_size) {
  using key_type = std::tuple<uint64_t, uint32_t, uint32_t, uint32_t>;
  static std::mutex mutex;
  static std::map<key_type, std::shared_ptr<cluster_broadcast_state>> states;
  std::lock_guard<std::mutex> lock(mutex);
  // Prune completed clusters amortized: scanning on every CTA start
  // would make grid launch quadratic in the number of clusters.
  if (states.size() > 1024) {
    for (auto it = states.begin(); it != states.end();) {
      if (it->second->complete())
        it = states.erase(it);
      else
        ++it;
    }
  }
  const key_type key{launch_uid, origin[0], origin[1], origin[2]};
  const auto found = states.find(key);
  if (found != states.end()) {
    if (found->second->cluster_size() != cluster_size)
      return nullptr;
    return found->second;
  }
  auto state = std::make_shared<cluster_broadcast_state>(cluster_size);
  states.emplace(key, state);
  return state;
}

} // namespace runtime_detail
} // namespace sass
} // namespace flash_gpgpu_sim

#endif
