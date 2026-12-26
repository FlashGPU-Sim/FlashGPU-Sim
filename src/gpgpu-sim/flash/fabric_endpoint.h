#ifndef FLASH_GPGPU_SIM_FABRIC_ENDPOINT_H
#define FLASH_GPGPU_SIM_FABRIC_ENDPOINT_H

#include <cstdint>
#include <vector>

class ptx_instruction;
class ptx_thread_info;

namespace flash_gpgpu_sim {

// PTX fabric endpoint model.  Hardware fabric endpoints are created by
// the host runtime; this simulator has no fabric transport, so endpoints
// are registered explicitly as global-memory byte ranges and fabric
// operations execute synchronously against them.  A unicast endpoint has
// one member range; a multicast endpoint has several, and put/red apply
// to every member.  Operations naming an unregistered endpoint, the
// wrong endpoint kind, or a range outside a member do not move data:
// they record a payload report on the layout::v1 mbarrier (codes below)
// and complete the primary phase without advancing the conditional
// phase, matching the PTX report mechanism.  Report values are
// model-defined; hardware values are opaque.
enum fabric_report_t : uint8_t {
  FABRIC_REPORT_OK = 0,
  FABRIC_REPORT_UNKNOWN_ENDPOINT = 1,
  FABRIC_REPORT_WRONG_KIND = 2,
  FABRIC_REPORT_DATA_RANGE = 3,
  FABRIC_REPORT_COUNTER_RANGE = 4,
};

struct fabric_member_t {
  uint64_t base;  // global-memory byte address
  uint64_t len;   // bytes
};

struct fabric_endpoint_t {
  uint64_t id;
  bool multicast;
  bool counted;
  std::vector<fabric_member_t> members;
};

// Register (or replace) a fabric endpoint.  Host/test setup API.
void fabric_register_endpoint(const fabric_endpoint_t &endpoint);
void fabric_clear_endpoints();

void handle_fabric_inst(const ptx_instruction *pI, ptx_thread_info *thread);

}  // namespace flash_gpgpu_sim

#endif
