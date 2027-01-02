#include <gtest/gtest.h>

#include <string>

#include "parser_context.h"

namespace {
void parse_wmma(const std::string &instruction) {
  auto *ctx = host_parser_test::context();
  // Exercise the simulator's own diagnostic before scheduling or assembly.
  ctx->ptx_reorder_enabled = false;
  ctx->ptx_reorder_sass_guided = false;
  const std::string ptx =
      ".version 8.0\n.target sm_80\n.address_size 64\n"
      ".entry wmma_shape() {\n.reg .b64 p;\n.reg .b32 r<20>;\n" +
      instruction + "\nret;\n}\n";
  ctx->gpgpu_ptx_sim_load_ptx_from_string(ptx.c_str(), 99251);
}

TEST(PtxWmmaDeathTest, RejectsRectangularShapesAtParseTime) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  for (const std::string shape : {"m32n8k16", "m8n32k16"}) {
    const std::string diagnostic = "unsupported WMMA shape " + shape;
    EXPECT_EXIT(parse_wmma("wmma.load.c.sync.aligned.row." + shape +
                           ".global.f16 {r0,r1,r2,r3}, [p], 32;"),
                testing::ExitedWithCode(1), diagnostic);
    EXPECT_EXIT(parse_wmma("wmma.store.d.sync.aligned.row." + shape +
                           ".shared.f16 [p], {r0,r1,r2,r3}, 32;"),
                testing::ExitedWithCode(1), diagnostic);
    EXPECT_EXIT(parse_wmma("wmma.mma.sync.aligned.row.row." + shape +
                           ".f16.f16 {r0,r1,r2,r3}, {r4,r5,r6,r7,r8,r9,r10,r11}, "
                           "{r12,r13,r14,r15,r16,r17,r18,r19}, {r0,r1,r2,r3};"),
                testing::ExitedWithCode(1), diagnostic);
  }
}
}  // namespace
