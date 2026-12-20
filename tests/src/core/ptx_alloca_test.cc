#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <string>

#include "libcuda/gpgpu_context.h"
#include "cuda-sim/ptx_sim.h"
#include "kernel_info.h"
#include "gpgpu-sim/gpu-sim.h"
#include "gpgpu-sim/shader.h"

extern CUctx_st *GPGPUSim_Context(gpgpu_context *);
extern void alloca_impl(const ptx_instruction *, ptx_thread_info *);
extern void stacksave_impl(const ptx_instruction *, ptx_thread_info *);
extern void stackrestore_impl(const ptx_instruction *, ptx_thread_info *);
extern void ld_impl(const ptx_instruction *, ptx_thread_info *);
extern void st_impl(const ptx_instruction *, ptx_thread_info *);

namespace {
// GPPRINTF_INST_EXEC dereferences the thread's core unconditionally,
// so handler tests that drive ld/st need a real core attached.
struct GpuAccess : exec_gpgpu_sim {
  core_t *core0() { return m_cluster[0]->get_core(0); }
};

void CheckAlloca() {
  auto *ctx = GPGPU_Context();
  GPGPUSim_Context(ctx);
  ctx->ptx_reorder_enabled = ctx->ptx_reorder_sass_guided = false;
  unsetenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
  const std::string ptx =
      ".version 8.0\n.target sm_90\n.address_size 64\n"
      ".visible .entry alloca_kernel() { "
      ".reg .b64 p,q,saved; .reg .b32 w; "
      "stacksave.u64 saved; "
      "alloca.u64 p, 64, 16; "
      "st.local.u32 [p], 305419896; "
      "ld.local.u32 w, [p]; "
      "alloca.u64 q, 8; "
      "stackrestore.u64 saved; "
      "alloca.u64 q, 64, 16; "
      "ret; }\n";
  auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(ptx.c_str(), 98775);
  auto *entry = symbols->lookup_function("alloca_kernel");
  ASSERT_NE(entry, nullptr);
  kernel_info_t kernel(dim3(1), dim3(32), entry, 0);
  ptx_thread_info thread(kernel);
  auto *gpu = GPGPU_Context()->the_gpgpusim->g_the_gpu;
  thread.init(gpu, static_cast<GpuAccess *>(gpu)->core0(), 0, 0, 0, 0, true);
  thread.set_info(entry);
  thread.set_valid();
  // Any real memory_space works as the local window here.
  thread.m_local_mem = thread.get_global_memory();
  thread.m_dsm_remote = false;

  unsigned pc = entry->get_start_PC();
  auto next = [&]() {
    const auto *inst = entry->get_dyn_inst(pc);
    EXPECT_NE(inst, nullptr);
    pc += inst->inst_size();
    return inst;
  };
  const auto *save = next();
  stacksave_impl(save, &thread);
  uint64_t saved = thread.get_reg(save->dst().get_symbol()).u64;

  const auto *alloc1 = next();
  alloca_impl(alloc1, &thread);
  uint64_t p = thread.get_reg(alloc1->dst().get_symbol()).u64;
  EXPECT_EQ(p % 16, 0u) << "alloca result must honor immAlign";
  EXPECT_GE(p, saved);

  st_impl(next(), &thread);
  const auto *load = next();
  ld_impl(load, &thread);
  EXPECT_EQ(thread.get_reg(load->dst().get_symbol()).u32, 305419896u);

  const auto *alloc2 = next();
  alloca_impl(alloc2, &thread);
  uint64_t q = thread.get_reg(alloc2->dst().get_symbol()).u64;
  EXPECT_GE(q, p + 64) << "second alloca must not overlap the first";

  // A call must place the callee frame past the live alloca region and
  // restore the caller's dynamic end on return.
  unsigned base = thread.get_local_mem_stack_pointer();
  thread.callstack_push(pc, -1, nullptr, nullptr, 1);
  EXPECT_GE(thread.get_local_mem_stack_pointer(), base + q + 8);
  EXPECT_FALSE(thread.callstack_pop());  // initial entry remains
  EXPECT_EQ(thread.get_local_mem_stack_pointer(), base);

  stackrestore_impl(next(), &thread);
  const auto *alloc3 = next();
  alloca_impl(alloc3, &thread);
  EXPECT_EQ(thread.get_reg(alloc3->dst().get_symbol()).u64, p)
      << "allocation after stackrestore must reuse the freed region";
  std::exit(testing::Test::HasFailure() ? 1 : 0);
}
}  // namespace

TEST(PtxAlloca, SaveAllocStoreLoadRestoreReuse) {
  ASSERT_EXIT(CheckAlloca(), testing::ExitedWithCode(0), "");
}
