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

void CheckSmallModifiers() {
  // sin.approx.2pi.ftz: input in cycles.  0.25 cycles -> 1, 0.5 -> ~0.
  // cos.approx.2pi.ftz: 0.5 cycles -> -1, 0 -> 1.
  const std::string trig =
      "mov.f32 %f1, 0f3E800000;\n"  // 0.25
      "sin.approx.2pi.ftz.f32 %f2, %f1;\n"
      "mov.b32 %r9, %f2;\n";
  const auto sin_quarter = RunKernel("small_sin_2pi", trig, 98801);
  ASSERT_EQ(sin_quarter.size(), 32u);
  for (uint32_t v : sin_quarter) EXPECT_NEAR(AsFloat(v), 1.0f, 1e-6f);

  const std::string cos_half =
      "mov.f32 %f1, 0f3F000000;\n"  // 0.5
      "cos.approx.2pi.ftz.f32 %f2, %f1;\n"
      "mov.b32 %r9, %f2;\n";
  const auto cosv = RunKernel("small_cos_2pi", cos_half, 98802);
  ASSERT_EQ(cosv.size(), 32u);
  for (uint32_t v : cosv) EXPECT_NEAR(AsFloat(v), -1.0f, 1e-6f);

  // cvt.rna.tf32.f32 ties away from zero: 1 + 2^-11 is exactly halfway
  // between tf32 1.0 and 1 + 2^-10; .rna picks the larger magnitude
  // (0x3F802000), where .rn would keep 1.0.  The negative tie mirrors.
  const std::string rna =
      "mov.b32 %f1, 0x3F801000;\n"
      "cvt.rna.tf32.f32 %r5, %f1;\n"
      "mov.b32 %f2, 0xBF801000;\n"
      "cvt.rna.satfinite.tf32.f32 %r6, %f2;\n"
      "mov.b32 %f3, 0x7F800000;\n"  // +inf
      "cvt.rna.satfinite.tf32.f32 %r7, %f3;\n"
      "setp.eq.u32 %p1, %r5, 0x3F802000;\n"
      "selp.u32 %r9, 1, 0, %p1;\n"
      "setp.eq.u32 %p1, %r6, 0xBF802000;\n"
      "selp.u32 %r8, 2, 0, %p1;\n"
      "add.u32 %r9, %r9, %r8;\n"
      "setp.eq.u32 %p1, %r7, 0x7F7FE000;\n"
      "selp.u32 %r8, 4, 0, %p1;\n"
      "add.u32 %r9, %r9, %r8;\n";
  const auto rnav = RunKernel("small_cvt_rna", rna, 98803);
  ASSERT_EQ(rnav.size(), 32u);
  for (uint32_t v : rnav) EXPECT_EQ(v, 7u);

  // ld.proxy::readonly reads global memory; prefetch.L1::32B.valid_addr
  // is a hint with no architectural effect.
  const std::string mem =
      "mov.u64 %rd1, gval;\n"
      "mov.u32 %r5, 424242;\n"
      "st.global.u32 [%rd1], %r5;\n"
      "prefetch.global.L1::32B.valid_addr [%rd1];\n"
      "ld.global.u32.proxy::readonly %r9, [%rd1];\n";
  const auto memv = RunKernel("small_proxy_prefetch", mem, 98804);
  ASSERT_EQ(memv.size(), 32u);
  for (uint32_t v : memv) EXPECT_EQ(v, 424242u);

  std::exit(testing::Test::HasFailure() ? 1 : 0);
}

void LoadOnly(const std::string &body, unsigned load_id) {
  auto *ctx = GPGPU_Context();
  GPGPUSim_Context(ctx);
  ctx->ptx_reorder_enabled = ctx->ptx_reorder_sass_guided = false;
  unsetenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
  const std::string ptx =
      ".version 8.0\n.target sm_90\n.address_size 64\n"
      ".visible .entry small_bad() {\n"
      ".reg .b32 %r<8>;\n.reg .b64 %rd<4>;\n.reg .f32 %f<4>;\n" +
      body + "ret;\n}\n";
  ctx->gpgpu_ptx_sim_load_ptx_from_string(ptx.c_str(), load_id);
  std::exit(0);
}
}  // namespace

TEST(PtxSmallModifiers, TwoPiRnaProxyReadonlyValidAddr) {
  ASSERT_EXIT(CheckSmallModifiers(), testing::ExitedWithCode(0), "");
}

TEST(PtxSmallModifiers, MisuseFailsClosed) {
  // .2pi without .ftz
  EXPECT_DEATH(LoadOnly("sin.approx.2pi.f32 %f1, %f2;\n", 98811), ".*");
  // .rna outside cvt tf32.f32
  EXPECT_DEATH(LoadOnly("cvt.rna.f32.f32 %f1, %f2;\n", 98812), ".*");
  // .proxy::readonly on a store
  EXPECT_DEATH(
      LoadOnly("st.global.u32.proxy::readonly [%rd1], %r1;\n", 98813), ".*");
  // .L1::32B without .valid_addr
  EXPECT_DEATH(LoadOnly("prefetch.global.L1::32B [%rd1];\n", 98814), ".*");
}
