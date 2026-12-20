#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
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

namespace {

std::vector<uint32_t> RunKernel(const std::string &name,
                                const std::string &body, unsigned load_id) {
  auto *ctx = GPGPU_Context();
  GPGPUSim_Context(ctx);
  ctx->ptx_reorder_enabled = ctx->ptx_reorder_sass_guided = false;
  unsetenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
  const std::string ptx =
      ".version 8.0\n.target sm_90\n.address_size 64\n"
      ".shared .align 4 .b32 out[32];\n"
      ".visible .entry " +
      name +
      "() {\n"
      ".reg .b32 %r<24>;\n"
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

void CheckPacked() {
  // Lanes are independent: no carry/borrow/comparison crosses a byte.
  // add.u8x4: {250,1,255,0}+{10,2,1,7} = {4,3,0,7} wrapping per lane.
  // add.sat.u8x4 clamps 250+10 to 255 instead of wrapping to 4.
  // sub.s8x4: {-128,127,0,-1}-{1,-1,1,1} = {127,-128,-1,-2} wrapping.
  // min.s8x4 / max.relu.s8x4 / neg.s8x4 lane-wise.
  const std::string body =
      "mov.u32 %r5, 0x00FF01FA;\n"  // lanes 250,1,255,0
      "mov.u32 %r6, 0x0701020A;\n"  // lanes 10,2,1,7
      "add.u8x4 %r7, %r5, %r6;\n"
      "add.sat.u8x4 %r8, %r5, %r6;\n"
      "mov.u32 %r10, 0xFF007F80;\n"  // lanes -128,127,0,-1
      "mov.u32 %r11, 0x0101FF01;\n"  // lanes 1,-1,1,1
      "sub.s8x4 %r12, %r10, %r11;\n"
      "min.s8x4 %r13, %r10, %r11;\n"
      "max.relu.s8x4 %r14, %r10, %r11;\n"
      "neg.s8x4 %r15, %r10;\n"
      "mov.u32 %r9, 0;\n"
      "mov.u32 %r17, 0x07000304;\n"
      "setp.eq.u32 %p1, %r7, %r17;\n"
      "selp.u32 %r16, 1, 0, %p1;\n"
      "add.u32 %r9, %r9, %r16;\n"
      "mov.u32 %r17, 0x07FF03FF;\n"
      "setp.eq.u32 %p1, %r8, %r17;\n"
      "selp.u32 %r16, 2, 0, %p1;\n"
      "add.u32 %r9, %r9, %r16;\n"
      "mov.u32 %r17, 0xFEFF807F;\n"
      "setp.eq.u32 %p1, %r12, %r17;\n"
      "selp.u32 %r16, 4, 0, %p1;\n"
      "add.u32 %r9, %r9, %r16;\n"
      "mov.u32 %r17, 0xFF00FF80;\n"
      "setp.eq.u32 %p1, %r13, %r17;\n"
      "selp.u32 %r16, 8, 0, %p1;\n"
      "add.u32 %r9, %r9, %r16;\n"
      "mov.u32 %r17, 0x01017F01;\n"
      "setp.eq.u32 %p1, %r14, %r17;\n"
      "selp.u32 %r16, 16, 0, %p1;\n"
      "add.u32 %r9, %r9, %r16;\n"
      "mov.u32 %r17, 0x01008180;\n"
      "setp.eq.u32 %p1, %r15, %r17;\n"
      "selp.u32 %r16, 32, 0, %p1;\n"
      "add.u32 %r9, %r9, %r16;\n";
  const auto v = RunKernel("packed8x4", body, 98821);
  EXPECT_EQ(v.size(), 32u);
  for (uint32_t x : v) { if (x != 63u) fprintf(stderr, "packed8x4 bits=%u\n", x); EXPECT_EQ(x, 63u); }

  // s2f6x2: value = s8/64.  1.5 -> 96, -0.5 -> -32, packed a upper.
  // Overflow clamps to 127 / -128; NaN -> +127.  Round trip through
  // bf16x2: {96,-32} -> bf16 {1.5,-0.5} = 0x3FC0BF00.
  const std::string cvt =
      "mov.f32 %f1, 0f3FC00000;\n"  // 1.5
      "mov.f32 %f2, 0fBF000000;\n"  // -0.5
      "cvt.rn.satfinite.s2f6x2.f32 %r5, %f1, %f2;\n"
      "mov.f32 %f3, 0f40A00000;\n"  // 5.0, clamps to 127
      "mov.b32 %f4, 0x7FC00000;\n"  // NaN -> 127
      "cvt.rz.satfinite.s2f6x2.f32 %r6, %f3, %f4;\n"
      "cvt.rn.bf16x2.s2f6x2 %r7, %r5;\n"
      "mov.u32 %r9, 0;\n"
      "mov.u32 %r17, 0x60E0;\n"
      "setp.eq.u32 %p1, %r5, %r17;\n"
      "selp.u32 %r16, 1, 0, %p1;\n"
      "add.u32 %r9, %r9, %r16;\n"
      "mov.u32 %r17, 0x7F7F;\n"
      "setp.eq.u32 %p1, %r6, %r17;\n"
      "selp.u32 %r16, 2, 0, %p1;\n"
      "add.u32 %r9, %r9, %r16;\n"
      "mov.u32 %r17, 0x3FC0BF00;\n"
      "setp.eq.u32 %p1, %r7, %r17;\n"
      "selp.u32 %r16, 4, 0, %p1;\n"
      "add.u32 %r9, %r9, %r16;\n";
  const auto c = RunKernel("packed_s2f6x2", cvt, 98822);
  EXPECT_EQ(c.size(), 32u);
  for (uint32_t x : c) { if (x != 7u) fprintf(stderr, "s2f6 bits=%u\n", x); EXPECT_EQ(x, 7u); }

  std::exit(testing::Test::HasFailure() ? 1 : 0);
}

void LoadOnly(const std::string &body, unsigned load_id) {
  auto *ctx = GPGPU_Context();
  GPGPUSim_Context(ctx);
  ctx->ptx_reorder_enabled = ctx->ptx_reorder_sass_guided = false;
  unsetenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
  const std::string ptx =
      ".version 8.0\n.target sm_90\n.address_size 64\n"
      ".visible .entry packed_bad() {\n"
      ".reg .b32 %r<8>;\n.reg .f32 %f<4>;\n" +
      body + "ret;\n}\n";
  ctx->gpgpu_ptx_sim_load_ptx_from_string(ptx.c_str(), load_id);
  std::exit(0);
}
}  // namespace

TEST(PtxPackedTypes, S8x4U8x4S2f6x2) {
  ASSERT_EXIT(CheckPacked(), testing::ExitedWithCode(0), "");
}

TEST(PtxPackedTypes, MisuseFailsClosed) {
  EXPECT_DEATH(LoadOnly("neg.u8x4 %r1, %r2;\n", 98831), ".*");
  EXPECT_DEATH(LoadOnly("add.s2f6x2 %r1, %r2, %r3;\n", 98832), ".*");
  EXPECT_DEATH(LoadOnly("mul.u8x4 %r1, %r2, %r3;\n", 98833), ".*");
}
