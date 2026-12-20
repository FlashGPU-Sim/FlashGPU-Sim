#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>

#include "libcuda/gpgpu_context.h"
#include "cuda-sim/ptx_ir.h"
#include "cuda-sim/ptx_sim.h"
#include "gpgpu-sim/flash/tcgen05/descriptor.h"
#include "kernel_info.h"

class ptx_recognizer;
typedef void *yyscan_t;
#include "ptx.tab.h"

extern CUctx_st *GPGPUSim_Context(gpgpu_context *);

namespace {
bool HasOption(const ptx_instruction *inst, int option) {
  const auto options = inst->get_options();
  return std::find(options.begin(), options.end(), option) != options.end();
}

void CheckParse() {
  auto *ctx = GPGPU_Context();
  GPGPUSim_Context(ctx);
  ctx->ptx_reorder_enabled = ctx->ptx_reorder_sass_guided = false;
  unsetenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
  // Documented PTX spells BF16 tcgen05 inputs as .kind::f16 with BF16
  // A/B types in idesc. .kind::bf16 is accepted as an alias for that
  // form; both spellings must parse and record distinct options.
  const std::string ptx =
      ".version 8.0\n.target sm_100a\n.address_size 64\n"
      ".visible .entry kind_bf16_kernel() {\n"
      ".reg .b32 d, idesc;\n"
      ".reg .b64 adesc, bdesc;\n"
      ".reg .pred p;\n"
      "tcgen05.mma.cta_group::1.kind::bf16 [d], adesc, bdesc, idesc, p;\n"
      "tcgen05.mma.cta_group::1.kind::f16 [d], adesc, bdesc, idesc, p;\n"
      "ret;\n}\n";
  auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(ptx.c_str(), 98781);
  auto *entry = symbols->lookup_function("kind_bf16_kernel");
  ASSERT_NE(entry, nullptr);
  unsigned pc = entry->get_start_PC();
  const auto *bf16 = entry->get_dyn_inst(pc);
  ASSERT_NE(bf16, nullptr);
  EXPECT_TRUE(HasOption(bf16, TCGEN05_KIND_BF16_OPTION));
  EXPECT_FALSE(HasOption(bf16, TCGEN05_KIND_F16_OPTION));
  pc += bf16->inst_size();
  const auto *f16 = entry->get_dyn_inst(pc);
  ASSERT_NE(f16, nullptr);
  EXPECT_TRUE(HasOption(f16, TCGEN05_KIND_F16_OPTION));
  EXPECT_FALSE(HasOption(f16, TCGEN05_KIND_BF16_OPTION));
  std::exit(testing::Test::HasFailure() ? 1 : 0);
}

uint32_t Idesc(uint32_t a_type, uint32_t b_type) {
  // d_type=f32 (1), N=8, M=64.
  return (1u << 4) | (a_type << 7) | (b_type << 10) | (1u << 17) |
         (4u << 24);
}
}  // namespace

TEST(PtxTcgen05KindBf16, ParsesAsDistinctOption) {
  ASSERT_EXIT(CheckParse(), testing::ExitedWithCode(0), "");
}

TEST(PtxTcgen05KindBf16, RequiresBf16IdescTypes) {
  using namespace flash_gpgpu_sim;
  const auto bf16 = tcgen05_decode_f16_mma_descriptor(Idesc(1, 1), 1);
  tcgen05_validate_kind_bf16_descriptor(bf16);
  const auto f16 = tcgen05_decode_f16_mma_descriptor(Idesc(0, 0), 1);
  EXPECT_DEATH(tcgen05_validate_kind_bf16_descriptor(f16),
               "requires BF16 A and B");
  const auto mixed = tcgen05_decode_f16_mma_descriptor(Idesc(1, 0), 1);
  EXPECT_DEATH(tcgen05_validate_kind_bf16_descriptor(mixed),
               "requires BF16 A and B");
}
