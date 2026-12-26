#include <gtest/gtest.h>
#include "parser_context.h"

TEST(PtxSharedAlignment, ExplicitAlignmentSurvivesPrefixAndSmallObject) {
  auto *ctx = host_parser_test::context();
  const char *text = R"(.version 8.6
.target sm_100
.address_size 64
.entry shared_alignment_probe() {
  .shared .align 8 .b8 prefix[8];
  .shared .align 1024 .b8 small[4];
  .shared .align 1024 .b8 tile[4096];
  .shared .align 16 .b8 tail[16];
  ret;
})";
  auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(text, 99186);
  ASSERT_NE(symbols, nullptr);
  auto *entry = symbols->lookup_function("shared_alignment_probe");
  ASSERT_NE(entry, nullptr);
  auto *scope = entry->get_symtab();
  const auto small = scope->lookup("small")->get_address();
  const auto tile = scope->lookup("tile")->get_address();
  const auto tail = scope->lookup("tail")->get_address();
  EXPECT_EQ(small % 1024, 0u);
  EXPECT_EQ(tile % 1024, 0u);
  EXPECT_GE(small, 8u);
  EXPECT_GE(tile, small + 4);
  EXPECT_GE(tail, tile + 4096);
  EXPECT_EQ(tail % 16, 0u);
}
