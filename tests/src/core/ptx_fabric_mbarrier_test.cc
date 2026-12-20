#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "libcuda/gpgpu_context.h"
#include "cuda-sim/cuda-sim.h"
#include "cuda-sim/ptx_ir.h"
#include "cuda-sim/memory.h"
#include "cuda-sim/ptx_sim.h"
#include "kernel_info.h"
#include "gpgpu-sim/flash/fabric_endpoint.h"
#include "gpgpu-sim/flash/mbarrier.h"

extern CUctx_st *GPGPUSim_Context(gpgpu_context *);

namespace {

// Run one 32-thread CTA; lane i publishes %r9 to out[i].  The body must
// leave the lane id in %r1 and the result bits in %r9.
std::vector<uint32_t> RunKernel(const std::string &name,
                                const std::string &body, unsigned load_id) {
  auto *ctx = GPGPU_Context();
  GPGPUSim_Context(ctx);
  ctx->ptx_reorder_enabled = ctx->ptx_reorder_sass_guided = false;
  unsetenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
  const std::string ptx =
      ".version 8.0\n.target sm_90\n.address_size 64\n"
      ".global .align 16 .b32 gbuf[64];\n"
      ".shared .align 4 .b32 out[32];\n"
      ".shared .align 16 .b8 srcbuf[64];\n"
      ".shared .align 16 .b8 dstbuf[64];\n"
      ".shared .align 8 .b64 mbar;\n"
      ".visible .entry " +
      name +
      "() {\n"
      ".reg .b32 %r<16>;\n"
      ".reg .b64 %rd<4>;\n"
      ".reg .f32 %f<8>;\n"
      ".reg .pred %p<4>;\n"
      "mov.u32 %r1, %tid.x;\n" +
      body +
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
  const auto *gbuf = symbols->lookup("gbuf");
  if (gbuf) {
    flash_gpgpu_sim::fabric_endpoint_t ep;
    ep.id = 7;
    ep.multicast = false;
    ep.counted = false;
    ep.members.push_back({gbuf->get_address(), 256});
    flash_gpgpu_sim::fabric_register_endpoint(ep);
  }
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
    uint32_t value = 0;
    if (thread && out)
      thread->m_shared_mem->read(out->get_address() + lane * 4, 4, &value);
    values.push_back(value);
  }
  return values;
}


void CheckFabric() {
  const std::string body =
      "mov.u32 %r5, srcbuf;\n"
      "mov.u32 %r6, dstbuf;\n"
      "mov.u32 %r7, mbar;\n"
      "setp.eq.u32 %p1, %r1, 0;\n"
      "@%p1 mbarrier.init.layout::v1.shared::cta.b64 [%r7], 1;\n"
      "@%p1 mbarrier.check_layout.layout::v1.shared::cta.b64 %p2, [%r7];\n"
      "mov.u32 %r9, 0;\n"
      "@%p2 add.u32 %r9, %r9, 1;\n"
      // srcbuf[0..16) = 0xA0..0xAF pattern words
      "mov.u32 %r8, 0xA3A2A1A0;\n"
      "@%p1 st.shared.u32 [%r5], %r8;\n"
      "mov.u64 %rd1, 7;\n"   // endpoint id
      "mov.u64 %rd2, 0;\n"   // data offset
      "mov.u32 %r10, 16;\n"  // size
      "@%p1 fabric.try_put.async.shared::cta.mbarrier::complete_tx::16B"
      ".mbarrier::report::fabric.relaxed.sys.b128 [%rd1, %rd2], [%r5], "
      "%r10, [%r7];\n"
      "fabric.submit;\n"
      "fabric.submit.commit_group;\n"
      "fabric.wait.sync_restrict::read 0;\n"
      "fabric.wait.sync_restrict::reads;\n"
      "fabric.wait;\n"
      "@%p1 fabric.try_get.async.shared::cta.mbarrier::complete_tx::bytes"
      ".mbarrier::report::fabric.relaxed.sys.b128 [%r6], [%rd1, %rd2], "
      "%r10, [%r7];\n"
      "ld.shared.u32 %r11, [%r6];\n"
      "setp.eq.u32 %p3, %r11, 0xA3A2A1A0;\n"
      "@%p3 add.u32 %r9, %r9, 2;\n"
      // Unknown endpoint: report recorded, no data moved (dst unchanged
      // is checked by the value above staying; here just completion).
      "mov.u64 %rd1, 99;\n"
      "@%p1 fabric.try_get.async.shared::cta.mbarrier::complete_tx::bytes"
      ".mbarrier::report::fabric.relaxed.sys.b128 [%r6], [%rd1, %rd2], "
      "%r10, [%r7];\n"
      "ld.shared.u32 %r11, [%r6];\n"
      "setp.eq.u32 %p3, %r11, 0xA3A2A1A0;\n"
      "@%p3 add.u32 %r9, %r9, 4;\n";
  const auto values = RunKernel("fabric_test", body, 98861);
  ASSERT_EQ(values.size(), 32u);
  for (unsigned lane = 0; lane < 32; ++lane)
    EXPECT_EQ(values[lane], 7u) << "lane " << lane;
  std::exit(testing::Test::HasFailure() ? 1 : 0);
}

}  // namespace

TEST(PtxFabricMbarrier, LayoutReportConditional) {
  using namespace flash_gpgpu_sim;
  mbarrier_manager_t mgr;
  mbarrier_manager_t::thread_index_t idx{0, 0, 0, 0, 0};
  mgr.init(nullptr, idx, 0x100, 1, false, true);
  EXPECT_TRUE(mgr.check_layout(idx, 0x100, true));
  EXPECT_FALSE(mgr.check_layout(idx, 0x100, false));
  // Phase 0 completes with a report: primary advances, conditional not.
  mgr.set_report(idx, 0x100, FABRIC_REPORT_UNKNOWN_ENDPOINT);
  mgr.arrive(nullptr, idx, 0x100, 1);
  uint8_t report = 0;
  EXPECT_TRUE(mgr.test_wait_phase(nullptr, idx, 0x100, 0, false, &report));
  EXPECT_EQ(report, FABRIC_REPORT_UNKNOWN_ENDPOINT);
  EXPECT_FALSE(mgr.test_wait_phase(nullptr, idx, 0x100, 0, true, nullptr));
  // Phase 1 completes clean: conditional catches up to parity 0... the
  // conditional phase is still 0, primary is 2 after this arrive, and
  // conditional advances to 2 (parity 0 complete for parity 1 wait).
  mgr.arrive(nullptr, idx, 0x100, 1);
  EXPECT_TRUE(mgr.test_wait_phase(nullptr, idx, 0x100, 1, false, &report));
  EXPECT_EQ(report, 0);
  EXPECT_TRUE(mgr.test_wait_phase(nullptr, idx, 0x100, 1, true, nullptr));
}

TEST(PtxFabricMbarrier, TryPutGetSubmitWait) {
  ASSERT_EXIT(CheckFabric(), ::testing::ExitedWithCode(0), ".*");
}
