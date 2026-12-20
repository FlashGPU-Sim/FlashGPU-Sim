#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <string>

#include "libcuda/gpgpu_context.h"
#include "cuda-sim/ptx_sim.h"
#include "kernel_info.h"

extern CUctx_st *GPGPUSim_Context(gpgpu_context *);
extern void mov_impl(const ptx_instruction *, ptx_thread_info *);

namespace {
void CheckSregs() {
  auto *ctx = GPGPU_Context();
  GPGPUSim_Context(ctx);
  ctx->ptx_reorder_enabled = ctx->ptx_reorder_sass_guided = false;
  unsetenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
  const std::string ptx =
      ".version 8.0\n.target sm_90\n.address_size 64\n"
      ".entry sreg_kernel() { .reg .b32 r; .reg .b64 rd; "
      "mov.u64 rd, %clock64; mov.u32 r, %clock_hi; "
      "mov.u32 r, %pm4; mov.u32 r, %pm7; "
      "mov.u64 rd, %pm0_64; mov.u64 rd, %pm7_64; "
      "mov.u32 r, %reserved_smem_offset_begin; "
      "mov.u32 r, %reserved_smem_offset_end; "
      "mov.u32 r, %reserved_smem_offset_cap; "
      "mov.u32 r, %reserved_smem_offset_0; "
      "mov.u32 r, %reserved_smem_offset_1; "
      "mov.u64 rd, %current_graph_exec; "
      "mov.u64 rd, %perctamemoryoffset; "
      "mov.u32 r, %perctamemorysize; "
      "mov.u32 r, %locality_domain_id; "
      "mov.u32 r, %locality_domain_supplemental_sm; ret; }\n";
  auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(ptx.c_str(), 98773);
  auto *entry = symbols->lookup_function("sreg_kernel");
  ASSERT_NE(entry, nullptr);
  kernel_info_t kernel(dim3(1), dim3(32), entry, 0);
  ptx_thread_info thread(kernel);
  thread.init(GPGPU_Context()->the_gpgpusim->g_the_gpu, nullptr, 0, 0, 0, 0,
              true);
  thread.set_info(entry);
  thread.set_valid();

  unsigned pc = entry->get_start_PC();
  uint64_t clock64 = 0;
  for (unsigned i = 0; i < 16; i++) {
    const auto *inst = entry->get_dyn_inst(pc);
    ASSERT_NE(inst, nullptr) << i;
    mov_impl(inst, &thread);
    uint64_t value = thread.get_reg(inst->dst().get_symbol()).u64;
    if (i == 0) {
      clock64 = value;
    } else if (i == 1) {
      // %clock_hi is the high half of the same counter %clock64 reads;
      // allow the counter to have advanced between the two reads only
      // in the low half, so compare against both samples' high halves.
      EXPECT_TRUE(value == (clock64 >> 32) ||
                  value == ((clock64 + (1ULL << 32)) >> 32))
          << "clock_hi=" << value << " clock64=" << clock64;
    } else {
      EXPECT_EQ(value, 0u) << "inst=" << inst->to_string();
    }
    pc += inst->inst_size();
  }
  std::exit(testing::Test::HasFailure() ? 1 : 0);
}
}  // namespace

TEST(PtxSpecialRegisters, ClockHiPmReservedGraphPerctaLocality) {
  ASSERT_EXIT(CheckSregs(), testing::ExitedWithCode(0), "");
}
