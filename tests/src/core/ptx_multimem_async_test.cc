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
      ".shared .align 16 .b8 sbuf[64];\n"
      ".shared .align 8 .b64 mbar;\n"
      ".visible .entry " +
      name +
      "() {\n"
      ".reg .b32 %r<16>;\n"
      ".reg .b64 %rd<8>;\n"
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
  entry->do_pdom();
  kernel_info_t kernel(dim3(1), dim3(32), entry, 0);
  auto *gpu = GPGPU_Context()->the_gpgpusim->g_the_gpu;
  functionalCoreSim core(&kernel, gpu, 32);
  core.execute(0, 0);
  const auto *out = symbols->lookup("out");
  EXPECT_NE(out, nullptr);
  std::vector<uint32_t> values;
  for (unsigned lane = 0; lane < 32; ++lane) {
    uint32_t v = 0;
    auto *thread = core.get_thread_info()[lane];
    if (thread && out)
      thread->m_shared_mem->read(out->get_address() + 4 * lane, 4, &v);
    values.push_back(v);
  }
  return values;
}

void CheckAsyncForms() {
  // Lane 0 drives; every lane publishes the same result bits.
  // bit0: multimem.cp.async.bulk copy lands in gbuf
  // bit1: multimem.cp.reduce.async.bulk add accumulates
  // bit2: multimem.st.async / multimem.red.async
  // bit3: st.async release + ld.mmio readback
  // bit4: st.bulk zeroes shared
  // bit5: red.async release add
  const std::string body =
      "mov.u32 %r9, 0;\n"
      "setp.eq.u32 %p1, %r1, 0;\n"
      "mov.u32 %r5, sbuf;\n"
      "mov.u64 %rd1, gbuf;\n"
      "@%p1 st.shared.u32 [%r5], 305419896;\n"       // 0x12345678
      "@%p1 multimem.cp.async.bulk.global.shared::cta.bulk_group "
      "[%rd1], [%r5], 16;\n"
      "ld.global.u32 %r6, [%rd1];\n"
      "setp.eq.u32 %p2, %r6, 305419896;\n"
      "@%p2 or.b32 %r9, %r9, 1;\n"
      "@%p1 multimem.cp.reduce.async.bulk.global.shared::cta.bulk_group"
      ".add.u32 [%rd1], [%r5], 16;\n"
      "ld.global.u32 %r6, [%rd1];\n"
      "setp.eq.u32 %p2, %r6, 610839792;\n"           // 2 * 0x12345678
      "@%p2 or.b32 %r9, %r9, 2;\n"
      "@%p1 multimem.st.async.release.sys.global.u32 [%rd1], 7;\n"
      "@%p1 multimem.red.async.release.sys.global.add.u32 [%rd1], 5;\n"
      "ld.global.u32 %r6, [%rd1];\n"
      "setp.eq.u32 %p2, %r6, 12;\n"
      "@%p2 or.b32 %r9, %r9, 4;\n"
      "@%p1 st.async.release.sys.global.u32 [%rd1], 99;\n"
      "ld.global.mmio.relaxed.sys.u32 %r6, [%rd1];\n"
      "setp.eq.u32 %p2, %r6, 99;\n"
      "@%p2 or.b32 %r9, %r9, 8;\n"
      "@%p1 st.bulk.shared::cta [%r5], 16, 0;\n"
      "ld.shared.u32 %r6, [%r5];\n"
      "setp.eq.u32 %p2, %r6, 0;\n"
      "@%p2 or.b32 %r9, %r9, 16;\n"
      "@%p1 red.async.release.sys.global.add.u32 [%rd1], 1;\n"
      "ld.global.u32 %r6, [%rd1];\n"
      "setp.eq.u32 %p2, %r6, 100;\n"
      "@%p2 or.b32 %r9, %r9, 32;\n";
  auto values = RunKernel("multimem_async_test", body, 98871);
  ASSERT_EQ(values.size(), 32u);
  for (uint32_t v : values) EXPECT_EQ(v, 63u) << "bits=" << v;
  std::exit(testing::Test::HasFailure() ? 1 : 0);



}

}  // namespace

TEST(PtxMultimemAsync, BulkStRedMmioForms) {
  ASSERT_EXIT(CheckAsyncForms(), testing::ExitedWithCode(0), ".*");
}

TEST(PtxMultimemAsync, MisuseFailsClosed) {
  // st.bulk with nonzero initval.
  EXPECT_DEATH(
      RunKernel("st_bulk_bad",
                "mov.u32 %r5, sbuf;\n"
                "setp.eq.u32 %p1, %r1, 0;\n"
                "@%p1 st.bulk.shared::cta [%r5], 16, 1;\n"
                "mov.u32 %r9, 0;\n",
                98881),
      ".*");
  // multimem.red.async with a non-add operation.
  EXPECT_DEATH(
      RunKernel("multimem_red_bad",
                "mov.u64 %rd1, gbuf;\n"
                "setp.eq.u32 %p1, %r1, 0;\n"
                "@%p1 multimem.red.async.release.sys.global.min.u32 "
                "[%rd1], 5;\n"
                "mov.u32 %r9, 0;\n",
                98882),
      ".*");
}
