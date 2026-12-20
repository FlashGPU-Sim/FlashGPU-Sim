#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "libcuda/gpgpu_context.h"
#include "cuda-sim/ptx_sim.h"
#include "kernel_info.h"

extern CUctx_st *GPGPUSim_Context(gpgpu_context *);
extern void add_impl(const ptx_instruction *, ptx_thread_info *);
extern void min_impl(const ptx_instruction *, ptx_thread_info *);
extern void max_impl(const ptx_instruction *, ptx_thread_info *);

namespace {
uint32_t Pack(int lo, int hi) {
  return (static_cast<uint32_t>(hi) & 0xFFFFu) << 16 |
         (static_cast<uint32_t>(lo) & 0xFFFFu);
}

void CheckPacked() {
  auto *ctx = GPGPU_Context();
  GPGPUSim_Context(ctx);
  ctx->ptx_reorder_enabled = ctx->ptx_reorder_sass_guided = false;
  unsetenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
  const std::string ptx =
      ".version 8.0\n.target sm_90\n.address_size 64\n"
      ".entry packed_kernel() { .reg .b32 a,b,d; "
      "add.u16x2 d,a,b; add.s16x2 d,a,b; "
      "min.u16x2 d,a,b; max.u16x2 d,a,b; "
      "min.s16x2 d,a,b; max.s16x2 d,a,b; "
      "min.relu.s16x2 d,a,b; max.s16x2.relu d,a,b; ret; }\n";
  auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(ptx.c_str(), 98772);
  auto *entry = symbols->lookup_function("packed_kernel");
  ASSERT_NE(entry, nullptr);
  kernel_info_t kernel(dim3(1), dim3(32), entry, 0);
  ptx_thread_info thread(kernel);
  thread.init(GPGPU_Context()->the_gpgpusim->g_the_gpu, nullptr, 0, 0, 0, 0,
              true);
  thread.set_info(entry);

  using Impl = void (*)(const ptx_instruction *, ptx_thread_info *);
  struct Case {
    Impl impl;
    uint32_t a, b, expected;
  };
  // Lane independence: low-lane carry must not leak into the high lane,
  // and signed lanes compare as s16, not as one 32-bit value.
  const std::vector<Case> cases = {
      {add_impl, Pack(0xFFFF, 1), Pack(1, 1), Pack(0, 2)},
      {add_impl, Pack(-1, -2), Pack(1, 2), Pack(0, 0)},
      {min_impl, Pack(5, 0xFFFF), Pack(7, 0), Pack(5, 0)},
      {max_impl, Pack(5, 0xFFFF), Pack(7, 0), Pack(7, 0xFFFF)},
      {min_impl, Pack(-5, 3), Pack(2, -1), Pack(-5, -1)},
      {max_impl, Pack(-5, 3), Pack(2, -1), Pack(2, 3)},
      {min_impl, Pack(-5, 3), Pack(2, -1), Pack(0, 0)},
      {max_impl, Pack(-5, -3), Pack(-2, -1), Pack(0, 0)},
  };
  unsigned pc = entry->get_start_PC();
  for (const auto &c : cases) {
    const auto *inst = entry->get_dyn_inst(pc);
    ASSERT_NE(inst, nullptr);
    ptx_reg_t va, vb;
    va.u32 = c.a;
    vb.u32 = c.b;
    thread.set_reg(inst->src1().get_symbol(), va);
    thread.set_reg(inst->src2().get_symbol(), vb);
    c.impl(inst, &thread);
    EXPECT_EQ(thread.get_reg(inst->dst().get_symbol()).u32, c.expected)
        << "inst=" << inst->to_string();
    pc += inst->inst_size();
  }
  std::exit(testing::Test::HasFailure() ? 1 : 0);
}
}  // namespace

TEST(PtxPacked16x2, AddMinMaxReluLaneIndependent) {
  ASSERT_EXIT(CheckPacked(), testing::ExitedWithCode(0), "");
}
