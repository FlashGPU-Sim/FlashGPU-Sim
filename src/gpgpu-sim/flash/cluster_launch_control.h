#ifndef FLASH_GPGPU_SIM_CLUSTER_LAUNCH_CONTROL_H
#define FLASH_GPGPU_SIM_CLUSTER_LAUNCH_CONTROL_H

#include <cstdint>

class ptx_instruction;
class ptx_thread_info;

namespace flash_gpgpu_sim {

// Cluster Launch Control (CLC) response: an opaque 16-byte record written
// to shared memory by clusterlaunchcontrol.try_cancel and decoded only by
// clusterlaunchcontrol.query_cancel. The layout is simulator-private; PTX
// programs must not interpret the bytes directly.
struct clc_response_t {
  uint32_t first_ctaid_x = 0;
  uint32_t first_ctaid_y = 0;
  uint32_t first_ctaid_z = 0;
  uint32_t tag = 0;
};

inline constexpr uint32_t kClcCanceledTag = 0xC1C00001u;
inline constexpr uint32_t kClcNotCanceledTag = 0xC1C00000u;
inline constexpr uint32_t kClcResponseBytes = 16;

inline clc_response_t clc_make_response(bool canceled, uint32_t x, uint32_t y,
                                        uint32_t z) {
  clc_response_t response;
  response.first_ctaid_x = canceled ? x : 0;
  response.first_ctaid_y = canceled ? y : 0;
  response.first_ctaid_z = canceled ? z : 0;
  response.tag = canceled ? kClcCanceledTag : kClcNotCanceledTag;
  return response;
}

inline bool clc_response_is_canceled(const clc_response_t &response) {
  return response.tag == kClcCanceledTag;
}

} // namespace flash_gpgpu_sim

// clusterlaunchcontrol.try_cancel.async[.shared::cta]
//   .mbarrier::complete_tx::bytes[.multicast::cluster::all].b128
//   [response], [mbarrier];
void handle_clc_try_cancel_inst(const ptx_instruction *pI,
                                ptx_thread_info *thread);

// clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 pred, response;
void handle_clc_query_is_canceled_inst(const ptx_instruction *pI,
                                       ptx_thread_info *thread);

// clusterlaunchcontrol.query_cancel.get_first_ctaid[.v4.b32|::x|::y|::z]
//   .b32.b128 dst, response;
void handle_clc_query_get_first_ctaid_inst(const ptx_instruction *pI,
                                           ptx_thread_info *thread);

#endif
