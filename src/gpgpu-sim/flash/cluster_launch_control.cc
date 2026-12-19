#include "cluster_launch_control.h"
#include "tb_cluster.h"

#include "../../cuda-sim/ptx_ir.h"
#include "../../cuda-sim/ptx_sim.h"
#include "../../kernel_info.h"
#include "../shader.h"

#include <cstdio>
#include <cstdlib>

class ptx_recognizer;
typedef void *yyscan_t;
#include "ptx.tab.h"

namespace {

using flash_gpgpu_sim::clc_make_response;
using flash_gpgpu_sim::clc_response_is_canceled;
using flash_gpgpu_sim::clc_response_t;
using flash_gpgpu_sim::kClcResponseBytes;

[[noreturn]] void clc_fatal(const char *message) {
  fprintf(stderr, "GPGPU-Sim ERROR: clusterlaunchcontrol: %s\n", message);
  fflush(stderr);
  abort();
}

bool has_option(const ptx_instruction *pI, int option) {
  for (int opt : pI->get_options()) {
    if (opt == option)
      return true;
  }
  return false;
}

// Resolve a response/mbarrier address operand to a CTA-shared offset.
// Accepted forms mirror the mbarrier operand forms: a shared::cta offset
// (32-bit, or a 64-bit register holding the offset), a generic shared
// pointer into the requesting CTA, or a compact mapa encoding of the
// requesting CTA. PTX requires both operands to name shared::cta memory
// of the requesting CTA (the multicast form replicates the same offsets
// to every CTA in the cluster), so a peer address is rejected.
uint32_t resolve_shared_cta_offset(ptx_thread_info *thread,
                                   const operand_info &op, const char *what) {
  const uint64_t raw =
      thread->get_operand_value(op, op, U64_TYPE, thread, 0).u64;
  uint64_t offset = raw;
  unsigned owner = thread->get_hw_sid();
  addr_t generic_offset = 0;
  if (flash_gpgpu_sim::decode_shared_generic(raw, &owner, &generic_offset)) {
    offset = generic_offset;
  } else if (raw >= SHARED_MEM_SIZE_MAX) {
    // Compact mapa encoding: (owner_sm + 1) * SHARED_MEM_SIZE_MAX + offset.
    owner = static_cast<unsigned>(raw / SHARED_MEM_SIZE_MAX) - 1;
    offset = raw % SHARED_MEM_SIZE_MAX;
  }
  if (owner != thread->get_hw_sid()) {
    char message[160];
    snprintf(message, sizeof(message),
             "%s address 0x%llx names shared memory of SM %u, not the "
             "requesting CTA on SM %u",
             what, (unsigned long long)raw, owner, thread->get_hw_sid());
    clc_fatal(message);
  }
  if (offset >= SHARED_MEM_SIZE_MAX) {
    char message[160];
    snprintf(message, sizeof(message),
             "%s shared offset 0x%llx is out of range", what,
             (unsigned long long)offset);
    clc_fatal(message);
  }
  return static_cast<uint32_t>(offset);
}

clc_response_t response_from_register(const ptx_reg_t &reg) {
  clc_response_t response;
  response.first_ctaid_x = reg.u128.lowest;
  response.first_ctaid_y = reg.u128.low;
  response.first_ctaid_z = reg.u128.high;
  response.tag = reg.u128.highest;
  return response;
}

clc_response_t read_response_operand(const ptx_instruction *pI,
                                     ptx_thread_info *thread) {
  const operand_info &src = pI->src1();
  ptx_reg_t reg =
      thread->get_operand_value(src, pI->dst(), BB128_TYPE, thread, 1);
  return response_from_register(reg);
}

} // namespace

void handle_clc_try_cancel_inst(const ptx_instruction *pI,
                                ptx_thread_info *thread) {
  if (pI->get_num_operands() != 2) {
    clc_fatal("try_cancel expects [response], [mbarrier] operands");
  }
  if (!has_option(pI, ASYNC_OPTION) ||
      !has_option(pI, TMA_MBAR_COMPLETE_BYTES)) {
    clc_fatal("only try_cancel.async.mbarrier::complete_tx::bytes forms are "
              "supported");
  }
  const bool multicast = has_option(pI, CLC_MULTICAST_ALL_OPTION);

  const uint32_t response_offset =
      resolve_shared_cta_offset(thread, pI->dst(), "response");
  const uint32_t mbarrier_offset =
      resolve_shared_cta_offset(thread, pI->src1(), "mbarrier");
  if ((response_offset % 16) != 0) {
    clc_fatal("response address must be 16-byte aligned");
  }
  if ((mbarrier_offset % 8) != 0) {
    clc_fatal("mbarrier address must be 8-byte aligned");
  }

  // Atomically claim the next not-yet-issued CTA cluster of this grid.
  // Canceled CTAs are skipped by the issue cursor, so they never run;
  // the requesting CTA takes over their work. When nothing remains to
  // cancel the request fails, which is the persistent-kernel exit signal.
  dim3 first_ctaid(0, 0, 0);
  const bool canceled =
      thread->get_kernel().try_cancel_next_cluster(&first_ctaid);
  const clc_response_t response =
      clc_make_response(canceled, first_ctaid.x, first_ctaid.y, first_ctaid.z);

  auto *core = dynamic_cast<shader_core_ctx *>(thread->get_core());
  if (!core) {
    clc_fatal("try_cancel requires a shader core context");
  }

  // Deliver the response and complete 16 transaction bytes on the
  // mbarrier. Completion is modeled at issue: the mbarrier phase is the
  // only ordering a program may rely on, and a completion that precedes
  // the matching arrive.expect_tx is retained as negative tx-count by
  // the mbarrier model. The multicast form writes the same response at
  // the same offsets in every CTA of the requesting cluster and
  // completes each CTA's own mbarrier.
  auto deliver = [&](shader_core_ctx *dst_core, unsigned dst_hw_cta,
                     memory_space *dst_smem) {
    if (!dst_smem)
      return;
    dst_smem->write(response_offset, kClcResponseBytes, &response, thread, pI);
    dst_core->try_complete_cluster_peer_mbarrier(dst_hw_cta, mbarrier_offset,
                                                 kClcResponseBytes);
  };

  if (!multicast) {
    deliver(core, thread->get_hw_ctaid(), thread->m_shared_mem);
    return;
  }

  bool delivered_to_issuer = false;
  flash_gpgpu_sim::for_each_tb_cluster_peer(
      core, thread->get_hw_ctaid(),
      [&](shader_core_ctx *peer_core, unsigned peer_slot) {
        if (peer_core == core && peer_slot == thread->get_hw_ctaid()) {
          delivered_to_issuer = true;
        }
        deliver(peer_core, peer_slot, peer_core->get_cta_smem(peer_slot));
      },
      /*include_issuer=*/true);
  if (!delivered_to_issuer) {
    // Ordinary (non-cluster) launch: the requesting CTA is a 1-CTA
    // cluster, so multicast delivery is local delivery.
    deliver(core, thread->get_hw_ctaid(), thread->m_shared_mem);
  }
}

void handle_clc_query_is_canceled_inst(const ptx_instruction *pI,
                                       ptx_thread_info *thread) {
  if (pI->get_num_operands() != 2) {
    clc_fatal("query_cancel.is_canceled expects pred, response operands");
  }
  const clc_response_t response = read_response_operand(pI, thread);
  ptx_reg_t pred;
  // PTXPlus predicate convention: 0 = true, 1 = false.
  pred.pred = clc_response_is_canceled(response) ? 0 : 1;
  thread->set_operand_value(pI->dst(), pred, PRED_TYPE, thread, pI);
}

void handle_clc_query_get_first_ctaid_inst(const ptx_instruction *pI,
                                           ptx_thread_info *thread) {
  if (pI->get_num_operands() != 2) {
    clc_fatal("query_cancel.get_first_ctaid expects dst, response operands");
  }
  const clc_response_t response = read_response_operand(pI, thread);
  // Coordinates are meaningful only for a canceled cluster; querying a
  // failed response is undefined in PTX, and the model returns zeros.
  const bool canceled = clc_response_is_canceled(response);
  const uint32_t coords[3] = {
      canceled ? response.first_ctaid_x : 0,
      canceled ? response.first_ctaid_y : 0,
      canceled ? response.first_ctaid_z : 0,
  };

  const operand_info &dst = pI->dst();
  if (dst.is_vector()) {
    if (dst.get_vect_nelem() != 4) {
      clc_fatal("query_cancel.get_first_ctaid vector form expects v4 dst");
    }
    ptx_reg_t values[4];
    for (int i = 0; i < 3; i++)
      values[i].u32 = coords[i];
    values[3].u32 = 0; // Fourth component is unspecified in PTX.
    thread->set_vector_operand_values(dst, values, 4);
    return;
  }

  int dim = -1;
  if (has_option(pI, CLC_DIM_X_OPTION))
    dim = 0;
  if (has_option(pI, CLC_DIM_Y_OPTION))
    dim = 1;
  if (has_option(pI, CLC_DIM_Z_OPTION))
    dim = 2;
  if (dim < 0) {
    clc_fatal(
        "query_cancel.get_first_ctaid scalar form expects ::x, ::y, or ::z");
  }
  ptx_reg_t value;
  value.u32 = coords[dim];
  thread->set_operand_value(dst, value, B32_TYPE, thread, pI);
}
