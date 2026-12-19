// Parser coverage for PTX forms the installed ptxas cannot assemble yet
// (createpolicy.range.fabric and cp.async.bulk.tensor im2col_no_offs::w
// are PTX 9.4), plus the im2col operand layouts the functional path
// depends on: im2colInfo sits between the mbarrier and the multicast
// ctaMask, and a trailing cache-policy operand follows both.
#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "../../../libcuda/gpgpu_context.h"
#include "cuda-sim/opcodes.h"

CUctx_st *GPGPUSim_Context(gpgpu_context *ctx);

namespace {

struct ParsedInst {
  unsigned opcode;
  size_t options;
  size_t operands;
  int src1_double_type;
};

std::vector<ParsedInst> parse_kernel(const std::string &name,
                                     const std::string &body) {
  auto *ctx = GPGPU_Context();
  GPGPUSim_Context(ctx);
  const bool reorder = ctx->ptx_reorder_enabled;
  const bool guided = ctx->ptx_reorder_sass_guided;
  ctx->ptx_reorder_enabled = false;
  ctx->ptx_reorder_sass_guided = false;
  const std::string path = name + ".ptx";
  {
    std::ofstream f(path);
    f << ".version 9.4\n.target sm_100a\n.address_size 64\n"
      << ".visible .entry " << name << "() {\n"
      << ".reg .b64 %rd<8>;\n.reg .b32 %r<16>;\n.reg .b16 %rs<8>;\n"
      << ".reg .f32 %f<4>;\n"
      << body << "ret;\n}\n";
    EXPECT_TRUE(f.good());
  }
  auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_filename(path.c_str());
  ctx->ptx_reorder_enabled = reorder;
  ctx->ptx_reorder_sass_guided = guided;
  std::remove(path.c_str());
  EXPECT_NE(symbols, nullptr);
  if (!symbols) return {};
  auto *func = symbols->lookup_function(name);
  EXPECT_NE(func, nullptr);
  if (!func) return {};
  func->do_pdom();
  std::vector<ParsedInst> insts;
  unsigned pc = func->get_start_PC();
  while (true) {
    const auto *inst = func->get_dyn_inst(pc);
    if (!inst || inst->get_opcode() == RET_OP) break;
    ParsedInst parsed;
    parsed.opcode = inst->get_opcode();
    parsed.options = inst->get_options().size();
    parsed.operands = inst->get_operands().size();
    parsed.src1_double_type =
        parsed.operands > 1 ? inst->src1().get_double_operand_type() : 0;
    insts.push_back(parsed);
    pc += inst->inst_size();
  }
  return insts;
}

TEST(PtxCreatepolicyIm2colParse, CreatepolicyForms) {
  const auto insts = parse_kernel(
      "createpolicy_forms",
      "createpolicy.fractional.L2::evict_last.L2::evict_first.b64 %rd0, "
      "0.5;\n"
      "createpolicy.fractional.L2::evict_normal.b64 %rd1;\n"
      "createpolicy.range.global.L2::evict_last.b64 %rd2, [%rd3], 64, 256;\n"
      "createpolicy.range.fabric.L2::evict_first.L2::evict_unchanged.b64 "
      "%rd4, [%rd5, %rd6], 64, 256;\n"
      "createpolicy.cvt.L2.b64 %rd7, %rd0;\n");
  ASSERT_EQ(insts.size(), 5u);
  for (const auto &inst : insts) EXPECT_EQ(inst.opcode, CREATEPOLICY_OP);
  EXPECT_EQ(insts[0].options, 3u);  // fractional + two priorities
  EXPECT_EQ(insts[0].operands, 2u);
  EXPECT_EQ(insts[1].operands, 1u);
  EXPECT_EQ(insts[2].options, 2u);  // range + priority (.global is a space)
  EXPECT_EQ(insts[2].operands, 4u);
  EXPECT_EQ(insts[3].options, 4u);  // range + fabric + two priorities
  EXPECT_EQ(insts[3].operands, 4u);
  // [aLe, aOff] is the fabric pair double operand (type 4).
  EXPECT_EQ(insts[3].src1_double_type, 4);
  EXPECT_EQ(insts[4].options, 2u);  // cvt + L2
}

TEST(PtxCreatepolicyIm2colParse, Im2colOperandLayouts) {
  const auto insts = parse_kernel(
      "im2col_forms",
      // Plain im2col load: dst, tmap+coords, mbar, im2colInfo.
      "cp.async.bulk.tensor.4d.shared::cta.global.im2col"
      ".mbarrier::complete_tx::bytes [%r0], [%rd0, {%r1, %r2, %r3, %r4}], "
      "[%r5], {%rs0, %rs1};\n"
      // Multicast im2col::w load: im2colInfo precedes ctaMask, and the
      // cache policy trails both.
      "cp.async.bulk.tensor.4d.shared::cluster.global.im2col::w"
      ".mbarrier::complete_tx::bytes.multicast::cluster"
      ".L2::cache_hint [%r0], [%rd0, {%r1, %r2, %r3, %r4}], [%r5], "
      "{%rs0, %rs1}, %r6, %rd1;\n"
      // im2col::w::128 load.
      "cp.async.bulk.tensor.3d.shared::cta.global.im2col::w::128"
      ".mbarrier::complete_tx::bytes [%r0], [%rd0, {%r1, %r2, %r3}], [%r5], "
      "{%rs0, %rs1};\n"
      // Stores: no im2colInfo operand.
      "cp.async.bulk.tensor.4d.global.shared::cta.im2col_no_offs"
      ".bulk_group [%rd0, {%r1, %r2, %r3, %r4}], [%r0];\n"
      "cp.async.bulk.tensor.4d.global.shared::cta.im2col_no_offs::w"
      ".bulk_group [%rd0, {%r1, %r2, %r3, %r4}], [%r0];\n"
      // Prefetch with im2colInfo.
      "cp.async.bulk.prefetch.tensor.4d.L2.global.im2col [%rd0, "
      "{%r1, %r2, %r3, %r4}], {%rs0, %rs1};\n");
  ASSERT_EQ(insts.size(), 6u);
  EXPECT_GT(insts[0].options, 0u);
  EXPECT_EQ(insts[0].operands, 5u);
  EXPECT_GT(insts[1].options, insts[0].options);
  // dst, tmap, coords, mbar, im2colInfo, ctaMask, cache policy.
  EXPECT_EQ(insts[1].operands, 7u);

  EXPECT_EQ(insts[2].operands, 5u);

  EXPECT_EQ(insts[3].operands, 3u);

  EXPECT_EQ(insts[4].operands, 3u);
  EXPECT_EQ(insts[5].opcode, TMA_PREFETCH_OP);

}

}  // namespace
