#include <gtest/gtest.h>

#include <cfenv>
#include <cstdlib>

#include "libcuda/gpgpu_context.h"
#include "cuda-sim/ptx_sim.h"
#include "kernel_info.h"

extern CUctx_st *GPGPUSim_Context(gpgpu_context *);
extern void fma_impl(const ptx_instruction *, ptx_thread_info *);

namespace {
void CheckPackedRoundingState() {
  auto *ctx = GPGPU_Context();
  GPGPUSim_Context(ctx);
  ctx->ptx_reorder_enabled = ctx->ptx_reorder_sass_guided = false;
  unsetenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
  auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(
      ".version 8.7\n.target sm_100\n.address_size 64\n"
      ".entry packed_rounding_state() { .reg .b64 a,b,c,d;\n"
      "fma.rn.f32x2 d,a,b,c; fma.rz.f32x2 d,a,b,c;\n"
      "fma.rm.f32x2 d,a,b,c; fma.rp.f32x2 d,a,b,c; ret; }\n", 98769);
  ASSERT_NE(symbols, nullptr);
  auto *entry = symbols->lookup_function("packed_rounding_state");
  ASSERT_NE(entry, nullptr);
  kernel_info_t kernel(dim3(1), dim3(32), entry, 0);
  ptx_thread_info thread(kernel);
  thread.init(ctx->the_gpgpusim->g_the_gpu, nullptr, 0, 0, 0, 0, true);
  thread.set_info(entry);
  const unsigned long long expected[] = {
      0xbf8000003f800000ull, 0xbf8000003f800000ull,
      0xbf8000013f800000ull, 0xbf8000003f800001ull};
  const int saved = std::fegetround();
  for (int caller : {FE_TONEAREST, FE_TOWARDZERO, FE_DOWNWARD, FE_UPWARD}) {
    unsigned pc = entry->get_start_PC();
    for (unsigned mode = 0; mode < 4; ++mode) {
      const auto *inst = entry->get_dyn_inst(pc);
      ASSERT_NE(inst, nullptr);
      ptx_reg_t a, b, c;
      a.u64 = 0xbf8000003f800000ull;
      b.u64 = 0x3f8000003f800000ull;
      c.u64 = 0xb380000033800000ull;
      thread.set_reg(inst->src1().get_symbol(), a);
      thread.set_reg(inst->src2().get_symbol(), b);
      thread.set_reg(inst->src3().get_symbol(), c);
      ASSERT_EQ(std::fesetround(caller), 0);
      // Call the production handler on parsed operands in this host thread so
      // caller rounding and its restoration are directly observable.
      fma_impl(inst, &thread);
      EXPECT_EQ(std::fegetround(), caller);
      EXPECT_EQ(thread.get_reg(inst->dst().get_symbol()).u64, expected[mode])
          << "caller=" << caller << ", instruction mode=" << mode;
      pc += inst->inst_size();
    }
  }
  std::fesetround(saved);
  std::exit(testing::Test::HasFailure() ? 1 : 0);
}
}  // namespace

TEST(PackedFmaRounding, IgnoresAndRestoresCallerRoundingMode) {
  ASSERT_EXIT(CheckPackedRoundingState(), testing::ExitedWithCode(0), "");
}

extern void add_impl(const ptx_instruction *, ptx_thread_info *);
TEST(PackedFmaRounding, ReviewScalarAddRnIgnoresCallerRounding) {
  ASSERT_EXIT(([] {
    auto *ctx = GPGPU_Context(); GPGPUSim_Context(ctx);
    ctx->ptx_reorder_enabled = ctx->ptx_reorder_sass_guided = false;
    auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(
        ".version 8.7\n.target sm_100\n.address_size 64\n"
        ".entry scalar_add_rounding() { .reg .f32 a,b,d; "
        "add.rn.f32 d,a,b; ret; }\n", 98770);
    ASSERT_NE(symbols, nullptr);
    auto *entry = symbols->lookup_function("scalar_add_rounding");
    kernel_info_t kernel(dim3(1), dim3(32), entry, 0);
    ptx_thread_info thread(kernel);
    thread.init(ctx->the_gpgpusim->g_the_gpu, nullptr, 0, 0, 0, 0, true);
    thread.set_info(entry);
    const auto *inst = entry->get_dyn_inst(entry->get_start_PC());
    ptx_reg_t a, b; a.u32 = 0x3f800000; b.u32 = 0x33800000;
    thread.set_reg(inst->src1().get_symbol(), a);
    thread.set_reg(inst->src2().get_symbol(), b);
    const int saved = std::fegetround();
    for (int mode : {FE_TONEAREST, FE_TOWARDZERO, FE_DOWNWARD, FE_UPWARD}) {
      std::fesetround(mode);
      add_impl(inst, &thread);
      EXPECT_EQ(thread.get_reg(inst->dst().get_symbol()).u32, 0x3f800000u);
      EXPECT_EQ(std::fegetround(), mode);
    }
    std::fesetround(saved);
    std::exit(testing::Test::HasFailure() ? 1 : 0);
  }()), testing::ExitedWithCode(0), "");
}
