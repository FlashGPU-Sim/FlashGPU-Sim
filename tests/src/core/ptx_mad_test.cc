#include <gtest/gtest.h>

#include <cfenv>
#include <cstdlib>
#include <string>
#include <utility>

#include "libcuda/gpgpu_context.h"
#include "cuda-sim/ptx_sim.h"
#include "kernel_info.h"

extern CUctx_st *GPGPUSim_Context(gpgpu_context *);
extern void mad_impl(const ptx_instruction *, ptx_thread_info *);

namespace {
function_info *LoadMad(unsigned target, const std::string &name,
                       const std::string &instructions) {
  auto *ctx = GPGPU_Context();
  GPGPUSim_Context(ctx);
  ctx->ptx_reorder_enabled = ctx->ptx_reorder_sass_guided = false;
  unsetenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
  const std::string version = target < 20 ? "1.4" : target < 90 ? "2.3" : "8.0";
  const std::string ptx = ".version " + version + "\n.target sm_" +
      std::to_string(target) + "\n" +
      (target < 20 ? "" : ".address_size 64\n") + ".entry " + name +
      "() { .reg .b32 a,b,c,d; " + instructions + " ret; }\n";
  auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(ptx.c_str(), 98770);
  auto *entry = symbols->lookup_function(name);
  EXPECT_EQ(entry->get_sm_target(), target);
  return entry;
}

void CheckModernRounding() {
  const unsigned expected[2][4] = {
      {0x3f800000u, 0x3f800000u, 0x3f800000u, 0x3f800001u},
      {0xbf800000u, 0xbf800000u, 0xbf800001u, 0xbf800000u}};
  for (unsigned target : {20u, 90u}) {
    auto *entry = LoadMad(target, "modern_mad_" + std::to_string(target),
        "mad.rn.f32 d,a,b,c; mad.rz.f32 d,a,b,c; "
        "mad.rm.f32 d,a,b,c; mad.rp.f32 d,a,b,c;");
    ASSERT_NE(entry, nullptr);
    kernel_info_t kernel(dim3(1), dim3(32), entry, 0);
    ptx_thread_info thread(kernel);
    thread.init(GPGPU_Context()->the_gpgpusim->g_the_gpu,
                nullptr, 0, 0, 0, 0, true);
    thread.set_info(entry);
    const int saved = std::fegetround();
    for (int caller : {FE_TONEAREST, FE_TOWARDZERO, FE_DOWNWARD, FE_UPWARD}) {
      for (unsigned sign : {0u, 1u}) {
        unsigned pc = entry->get_start_PC();
        for (unsigned mode = 0; mode < 4; ++mode) {
          const auto *inst = entry->get_dyn_inst(pc);
          ASSERT_NE(inst, nullptr);
          ptx_reg_t a, b, c;
          a.u32 = 0x3f800000u | (sign << 31);
          b.u32 = 0x3f800000u;
          c.u32 = 0x33800000u | (sign << 31);
          thread.set_reg(inst->src1().get_symbol(), a);
          thread.set_reg(inst->src2().get_symbol(), b);
          thread.set_reg(inst->src3().get_symbol(), c);
          ASSERT_EQ(std::fesetround(caller), 0);
          mad_impl(inst, &thread);
          EXPECT_EQ(std::fegetround(), caller);
          EXPECT_EQ(thread.get_reg(inst->dst().get_symbol()).u32,
                    expected[sign][mode])
              << "target=" << target << ", caller=" << caller
              << ", mode=" << mode << ", sign=" << sign;
          pc += inst->inst_size();
        }
      }
    }
    std::fesetround(saved);
  }
  std::exit(testing::Test::HasFailure() ? 1 : 0);
}

void CheckUnchangedPath(bool legacy_float) {
  auto *entry = LoadMad(legacy_float ? 13 : 90, "unchanged_mad",
      legacy_float ? "mad.f32 d,a,b,c;" : "mad.lo.s32 d,a,b,c;");
  ASSERT_NE(entry, nullptr);
  kernel_info_t kernel(dim3(1), dim3(32), entry, 0);
  ptx_thread_info thread(kernel);
  thread.init(GPGPU_Context()->the_gpgpusim->g_the_gpu,
              nullptr, 0, 0, 0, 0, true);
  thread.set_info(entry);
  const auto *inst = entry->get_dyn_inst(entry->get_start_PC());
  ASSERT_NE(inst, nullptr);
  ptx_reg_t a, b, c;
  a.u32 = legacy_float ? 0x3f800001u : 6u;
  b.u32 = legacy_float ? 0x3f7ffffeu : 7u;
  c.u32 = legacy_float ? 0xbf800000u : 1u;
  thread.set_reg(inst->src1().get_symbol(), a);
  thread.set_reg(inst->src2().get_symbol(), b);
  thread.set_reg(inst->src3().get_symbol(), c);
  mad_impl(inst, &thread);
  // The legacy case pins existing behavior, not full SM1x ISA conformance.
  EXPECT_EQ(thread.get_reg(inst->dst().get_symbol()).u32,
            legacy_float ? 0u : 43u);
  std::exit(testing::Test::HasFailure() ? 1 : 0);
}
}  // namespace

TEST(PtxMadHandler, ModernTargetsHonorAndRestoreRounding) {
  ASSERT_EXIT(CheckModernRounding(), testing::ExitedWithCode(0), "");
}
TEST(PtxMadHandler, LegacyTargetKeepsExistingPath) {
  ASSERT_EXIT(CheckUnchangedPath(true), testing::ExitedWithCode(0), "");
}
TEST(PtxMadHandler, IntegerMadKeepsExistingPath) {
  ASSERT_EXIT(CheckUnchangedPath(false), testing::ExitedWithCode(0), "");
}

TEST(PtxMadTargetMetadata, NumericAndArchitectureSpecificTargets) {
  for (const auto &item : {std::pair<const char *, unsigned>{"sm_13", 13},
                           {"sm_20", 20}, {"sm_90", 90},
                           {"sm_100a", 100}, {"sm_120a", 120}}) {
    ptx_version version(8.0f, 0);
    version.set_target(item.first, nullptr, nullptr);
    EXPECT_EQ(version.target(), item.second) << item.first;
  }
}
TEST(PtxMadTargetMetadataDeathTest, RejectsMissingTargetNumber) {
  ASSERT_DEATH({
    ptx_version version(8.0f, 0);
    version.set_target("sm_invalid", nullptr, nullptr);
  }, "invalid target");
}
