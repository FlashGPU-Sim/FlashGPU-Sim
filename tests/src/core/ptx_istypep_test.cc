#include <gtest/gtest.h>

#include <cstdlib>
#include <string>

#include "libcuda/gpgpu_context.h"
#include "cuda-sim/ptx_sim.h"
#include "kernel_info.h"

extern CUctx_st *GPGPUSim_Context(gpgpu_context *);
extern void istypep_impl(const ptx_instruction *, ptx_thread_info *);
extern void isspacep_impl(const ptx_instruction *, ptx_thread_info *);
extern void applypriority_impl(const ptx_instruction *, ptx_thread_info *);
extern void mov_impl(const ptx_instruction *, ptx_thread_info *);

namespace {
void CheckQueryAndHint() {
  auto *ctx = GPGPU_Context();
  GPGPUSim_Context(ctx);
  ctx->ptx_reorder_enabled = ctx->ptx_reorder_sass_guided = false;
  unsetenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
  const std::string ptx =
      ".version 8.0\n.target sm_90\n.address_size 64\n"
      ".global .texref tex1;\n"
      ".global .surfref surf1;\n"
      ".global .samplerref samp1;\n"
      ".visible .entry query_kernel() { "
      ".reg .b64 rd; .reg .pred p; "
      "mov.u64 rd, tex1; istypep.texref p, rd; "
      "istypep.surfref p, rd; "
      "mov.u64 rd, surf1; istypep.surfref p, rd; "
      "mov.u64 rd, samp1; istypep.samplerref p, rd; "
      "mov.u64 rd, 4096; istypep.texref p, rd; "
      "isspacep.global p, rd; "
      "applypriority.global.L2::evict_normal [rd], 128; "
      "applypriority.L2::evict_normal [rd], 128; "
      "ret; }\n";
  auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(ptx.c_str(), 98776);
  auto *entry = symbols->lookup_function("query_kernel");
  ASSERT_NE(entry, nullptr);
  kernel_info_t kernel(dim3(1), dim3(32), entry, 0);
  ptx_thread_info thread(kernel);
  thread.init(GPGPU_Context()->the_gpgpusim->g_the_gpu, nullptr, 0, 0, 0, 0,
              true);
  thread.set_info(entry);
  thread.set_valid();

  unsigned pc = entry->get_start_PC();
  auto next = [&]() {
    const auto *inst = entry->get_dyn_inst(pc);
    EXPECT_NE(inst, nullptr);
    pc += inst->inst_size();
    return inst;
  };
  auto pred_is = [&](const ptx_instruction *inst, bool expected) {
    // Predicate registers store true as 0.
    EXPECT_EQ(thread.get_reg(inst->dst().get_symbol()).pred,
              expected ? 0u : 1u)
        << inst->to_string();
  };

  mov_impl(next(), &thread);
  const auto *i1 = next();
  istypep_impl(i1, &thread);
  pred_is(i1, true);
  const auto *i2 = next();
  istypep_impl(i2, &thread);
  pred_is(i2, false);
  mov_impl(next(), &thread);
  const auto *i3 = next();
  istypep_impl(i3, &thread);
  pred_is(i3, true);
  mov_impl(next(), &thread);
  const auto *i4 = next();
  istypep_impl(i4, &thread);
  pred_is(i4, true);
  mov_impl(next(), &thread);
  const auto *i5 = next();
  istypep_impl(i5, &thread);
  pred_is(i5, false);
  const auto *i6 = next();
  isspacep_impl(i6, &thread);
  pred_is(i6, true);  // 4096 is in the static global range
  applypriority_impl(next(), &thread);
  applypriority_impl(next(), &thread);
  std::exit(testing::Test::HasFailure() ? 1 : 0);
}
}  // namespace

TEST(PtxIstypepApplypriority, OpaqueTypeQueryAndCacheHint) {
  ASSERT_EXIT(CheckQueryAndHint(), testing::ExitedWithCode(0), "");
}
