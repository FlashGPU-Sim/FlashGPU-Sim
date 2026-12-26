#include <gtest/gtest.h>

#include <cstdlib>
#include <string>

#include "libcuda/gpgpu_context.h"
#include "cuda-sim/ptx_sim.h"
#include "kernel_info.h"

extern CUctx_st *GPGPUSim_Context(gpgpu_context *);

namespace {
void CheckDirectives() {
  auto *ctx = GPGPU_Context();
  GPGPUSim_Context(ctx);
  ctx->ptx_reorder_enabled = ctx->ptx_reorder_sass_guided = false;
  unsetenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
  const std::string ptx =
      ".version 8.0\n.target sm_90\n.address_size 64\n"
      ".common.global.u32 gbl;\n"
      ".metadata_section { .metadata_domain 1 "
      ".metadata 4 { \"associate\", .b32 7, .metadata_index 4, "
      ".metadata_label \"lbl\" } }\n"
      ".func helper() .noreturn .abi_preserve 8 .abi_preserve_control 14 "
      ".language \"ptx\", 7 { ret; }\n"
      ".visible .entry dir_kernel() .maxclusterrank 8 .maxnreg 64 "
      ".minperctamemory 2048 .language \"cuda c++\" {\n"
      "  .reg .b32 r;\n"
      "  .loc 1 2 3\n"
      "  mov.u32 r, r;\n"
      "  .loc_intermediate 1 2 5\n"
      "  mov.u32 r, r;\n"
      "  ret;\n"
      "}\n"
      ".visible .entry cluster_kernel() .reqntid 32, 1, 1 "
      ".reqnctapercluster 2, 1, 1 .blocksareclusters { ret; }\n";
  auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(ptx.c_str(), 98774);
  auto *entry = symbols->lookup_function("dir_kernel");
  ASSERT_NE(entry, nullptr);
  EXPECT_EQ(entry->get_max_cluster_rank(), 8u);
  EXPECT_EQ(entry->get_maxnreg(), 64u);
  EXPECT_EQ(entry->get_min_per_cta_memory(), 2048u);
  EXPECT_FALSE(entry->blocks_are_clusters());
  EXPECT_FALSE(entry->is_noreturn());

  auto *helper = symbols->lookup_function("helper");
  ASSERT_NE(helper, nullptr);
  EXPECT_TRUE(helper->is_noreturn());
  EXPECT_EQ(helper->get_abi_preserve(), 8);
  EXPECT_EQ(helper->get_abi_preserve_control(), 14);

  auto *cluster = symbols->lookup_function("cluster_kernel");
  ASSERT_NE(cluster, nullptr);
  EXPECT_TRUE(cluster->blocks_are_clusters());
  std::exit(testing::Test::HasFailure() ? 1 : 0);
}
}  // namespace

TEST(PtxDirectives, EntryFunctionAndModuleDirectivesParse) {
  ASSERT_EXIT(CheckDirectives(), testing::ExitedWithCode(0), "");
}
