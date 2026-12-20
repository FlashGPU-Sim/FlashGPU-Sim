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
      ".global .align 4 .b32 gval;\n"
      ".shared .align 4 .b32 out[32];\n"
      ".shared .align 128 .b8 tmap[128];\n"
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

float AsFloat(uint32_t bits) {
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}


void CheckTensormapAlloc() {
  // Lane 0 drives the descriptor; every lane queries and publishes.
  const std::string body =
      "mov.u32 %r5, tmap;\n"
      "setp.eq.u32 %p1, %r1, 0;\n"
      // Zero the descriptor (lane 0, 32 words).
      "mov.u32 %r6, 0;\n"
      "mov.u32 %r7, 0;\n"
      "zero_loop:\n"
      "@%p1 st.shared.u32 [%r5], %r7;\n"
      "add.u32 %r5, %r5, 4;\n"
      "add.u32 %r6, %r6, 1;\n"
      "setp.lt.u32 %p2, %r6, 32;\n"
      "@%p2 bra zero_loop;\n"
      "mov.u32 %r5, tmap;\n"
      "mov.u32 %r9, 0;\n"
      // Fresh descriptor: alloc class small.
      "tensormap.query.alloc_class_large.shared::cta.b1024 %p3, [%r5];\n"
      "@%p3 add.u32 %r9, %r9, 1;\n"
      // alloc_large-only replace.
      "@%p1 tensormap.replace.tile.alloc_large.shared::cta.b1024 [%r5];\n"
      "tensormap.query.alloc_class_large.shared::cta.b1024 %p3, [%r5];\n"
      "@%p3 add.u32 %r9, %r9, 2;\n"
      // Bare global_address replace resets to small.
      "mov.u64 %rd1, 4096;\n"
      "@%p1 tensormap.replace.tile.global_address.shared::cta.b1024.b64 "
      "[%r5], %rd1;\n"
      "tensormap.query.alloc_class_large.shared::cta.b1024 %p3, [%r5];\n"
      "@%p3 add.u32 %r9, %r9, 4;\n"
      // global_address.alloc_large sets large.
      "@%p1 tensormap.replace.tile.global_address.alloc_large.shared::cta"
      ".b1024.b64 [%r5], %rd1;\n"
      "tensormap.query.alloc_class_large.shared::cta.b1024 %p3, [%r5];\n"
      "@%p3 add.u32 %r9, %r9, 8;\n"
      // global_address.alloc_same preserves large.
      "@%p1 tensormap.replace.tile.global_address.alloc_same.shared::cta"
      ".b1024.b64 [%r5], %rd1;\n"
      "tensormap.query.alloc_class_large.shared::cta.b1024 %p3, [%r5];\n"
      "@%p3 add.u32 %r9, %r9, 16;\n"
      // alloc_small-only replace clears it.
      "@%p1 tensormap.replace.tile.alloc_small.shared::cta.b1024 [%r5];\n"
      "tensormap.query.alloc_class_large.shared::cta.b1024 %p3, [%r5];\n"
      "@%p3 add.u32 %r9, %r9, 32;\n";
  const auto values = RunKernel("tmap_alloc", body, 98851);
  ASSERT_EQ(values.size(), 32u);
  for (unsigned lane = 0; lane < 32; ++lane)
    EXPECT_EQ(values[lane], 2u + 8u + 16u) << "lane " << lane;
  std::exit(testing::Test::HasFailure() ? 1 : 0);
}

}  // namespace

TEST(PtxTensormapAlloc, QueryAndReplace) {
  ASSERT_EXIT(CheckTensormapAlloc(), ::testing::ExitedWithCode(0), ".*");
}
