#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "libcuda/gpgpu_context.h"
#include "cuda-sim/cuda-sim.h"
#include "cuda-sim/ptx_ir.h"
#include "cuda-sim/memory.h"
#include "cuda-sim/ptx_sim.h"
#include "kernel_info.h"

extern CUctx_st *GPGPUSim_Context(gpgpu_context *);
extern void bar_warp_impl(const ptx_instruction *, ptx_thread_info *);

namespace {

// Run one 32-thread CTA functionally and return each lane's %r9.
// The kernels below split the warp into divergent fragments that each
// store to shared memory, synchronize with bar.warp.sync, and then read
// the partner lane's store. If bar.warp.sync were a NOP (its old
// mapping), the fragment scheduled first would read the partner slot
// before the other fragment stored to it.
std::vector<uint32_t> RunKernel(const std::string &name,
                                const std::string &body, unsigned load_id) {
  auto *ctx = GPGPU_Context();
  GPGPUSim_Context(ctx);
  ctx->ptx_reorder_enabled = ctx->ptx_reorder_sass_guided = false;
  unsetenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
  const std::string ptx =
      ".version 8.0\n.target sm_90\n.address_size 64\n"
      ".shared .align 4 .b32 buf[32];\n"
      ".shared .align 4 .b32 out[32];\n"
      ".visible .entry " +
      name +
      "() {\n"
      ".reg .b32 %r<10>;\n"
      ".reg .pred %p<4>;\n" +
      body +
      // Register state is popped on return, so publish %r9 to shared.
      "mov.u32 %r3, out;\n"
      "shl.b32 %r4, %r1, 2;\n"
      "add.u32 %r3, %r3, %r4;\n"
      "st.shared.u32 [%r3], %r9;\n"
      "ret;\n}\n";
  auto *symbols =
      ctx->gpgpu_ptx_sim_load_ptx_from_string(ptx.c_str(), load_id);
  auto *entry = symbols->lookup_function(name);
  EXPECT_NE(entry, nullptr);
  if (!entry) return {};
  entry->do_pdom();
  kernel_info_t kernel(dim3(1), dim3(32), entry, 0);
  auto *gpu = GPGPU_Context()->the_gpgpusim->g_the_gpu;
  functionalCoreSim core(&kernel, gpu, 32);
  core.execute(0, 0);
  const auto *out = symbols->lookup("out");
  EXPECT_NE(out, nullptr);
  std::vector<uint32_t> values;
  for (unsigned lane = 0; lane < 32; ++lane) {
    auto *thread = core.get_thread_info()[lane];
    EXPECT_NE(thread, nullptr);
    uint32_t value = 0;
    if (thread && out)
      thread->m_shared_mem->read(out->get_address() + lane * 4, 4, &value);
    values.push_back(value);
  }
  return values;
}

// Store lane+base to buf[lane], bar.warp.sync mask, load buf[lane^1]
// into %r9. Assumes %r1 holds the lane id.
std::string StoreSyncLoadPartner(unsigned base, const char *mask) {
  return "mov.u32 %r3, buf;\n"
         "shl.b32 %r4, %r1, 2;\n"
         "add.u32 %r3, %r3, %r4;\n"
         "add.u32 %r5, %r1, " +
         std::to_string(base) +
         ";\n"
         "st.shared.u32 [%r3], %r5;\n"
         "bar.warp.sync " +
         mask +
         ";\n"
         "xor.b32 %r6, %r1, 1;\n"
         "mov.u32 %r3, buf;\n"
         "shl.b32 %r4, %r6, 2;\n"
         "add.u32 %r3, %r3, %r4;\n"
         "ld.shared.u32 %r9, [%r3];\n";
}

void CheckBarWarp() {
  // Full membermask, divergent even/odd fragments.
  const std::string full_body =
      "mov.u32 %r1, %tid.x;\n"
      "and.b32 %r2, %r1, 1;\n"
      "setp.eq.u32 %p1, %r2, 0;\n"
      "@%p1 bra EVEN;\n" +
      StoreSyncLoadPartner(100, "-1") +
      "bra JOIN;\n"
      "EVEN:\n" +
      StoreSyncLoadPartner(100, "-1") + "JOIN:\n";
  const auto full = RunKernel("bar_warp_full", full_body, 98778);
  ASSERT_EQ(full.size(), 32u);
  for (unsigned lane = 0; lane < 32; ++lane)
    EXPECT_EQ(full[lane], (lane ^ 1u) + 100u) << "lane=" << lane;

  // Subset membermask: lanes 16..31 are outside the mask and must not
  // be required to arrive; lanes 0..15 still split even/odd.
  const std::string subset_body =
      "mov.u32 %r1, %tid.x;\n"
      "setp.lt.u32 %p1, %r1, 16;\n"
      "@%p1 bra IN;\n"
      "mov.u32 %r9, 777;\n"
      "bra JOIN;\n"
      "IN:\n"
      "and.b32 %r2, %r1, 1;\n"
      "setp.eq.u32 %p2, %r2, 0;\n"
      "@%p2 bra EVEN;\n" +
      StoreSyncLoadPartner(200, "65535") +
      "bra JOIN;\n"
      "EVEN:\n" +
      StoreSyncLoadPartner(200, "65535") + "JOIN:\n";
  const auto subset = RunKernel("bar_warp_subset", subset_body, 98779);
  ASSERT_EQ(subset.size(), 32u);
  for (unsigned lane = 0; lane < 32; ++lane) {
    const uint32_t expected = lane < 16 ? (lane ^ 1u) + 200u : 777u;
    EXPECT_EQ(subset[lane], expected) << "lane=" << lane;
  }

  std::exit(testing::Test::HasFailure() ? 1 : 0);
}
}  // namespace

TEST(PtxBarWarp, DivergentFragmentsSynchronizeOnMembermask) {
  ASSERT_EXIT(CheckBarWarp(), testing::ExitedWithCode(0), "");
}

TEST(PtxBarWarp, ExecutingLaneOutsideMembermaskFailsClosed) {
// Executing lane outside the membermask is undefined in PTX and must
// fail closed in the handler rather than pass silently.
auto *ctx = GPGPU_Context();
GPGPUSim_Context(ctx);
ctx->ptx_reorder_enabled = ctx->ptx_reorder_sass_guided = false;
unsetenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
const std::string ptx =
    ".version 8.0\n.target sm_90\n.address_size 64\n"
    ".visible .entry bar_warp_bad() { bar.warp.sync 2; ret; }\n";
auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(ptx.c_str(), 98780);
auto *entry = symbols->lookup_function("bar_warp_bad");
ASSERT_NE(entry, nullptr);
kernel_info_t kernel(dim3(1), dim3(32), entry, 0);
ptx_thread_info thread(kernel);
thread.init(GPGPU_Context()->the_gpgpusim->g_the_gpu, nullptr, 0, 0, 0, 0,
            true);
thread.set_info(entry);
thread.set_valid();
const auto *inst = entry->get_dyn_inst(entry->get_start_PC());
ASSERT_NE(inst, nullptr);
EXPECT_DEATH(bar_warp_impl(inst, &thread), "not in membermask");
}
