#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>

// Exercise the production parser and scheduler with an explicit synthetic guide.
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "libcuda/gpgpu_context.h"
#include "ptx.tab.h"
#include "gpgpu-sim/flash/ptx_sched/ptx_scheduler.h"
#include "gpgpu-sim/scoreboard.h"

namespace {

using flash_gpgpu_sim::detail::ptx_schedule_priority_precedes;
using flash_gpgpu_sim::detail::ptx_schedule_priority_t;

TEST(PtxSchedulerPriorityTest, EarlierIssueWinsOverLongerRemainingPath) {
  const ptx_schedule_priority_t ready_now = {12, 8, 20};
  const ptx_schedule_priority_t stalled_critical_path = {28, 200, 4};

  EXPECT_TRUE(
      ptx_schedule_priority_precedes(ready_now, stalled_critical_path));
  EXPECT_FALSE(
      ptx_schedule_priority_precedes(stalled_critical_path, ready_now));
}

TEST(PtxSchedulerPriorityTest, LongerRemainingPathBreaksIssueTimeTie) {
  const ptx_schedule_priority_t longer_path = {12, 40, 20};
  const ptx_schedule_priority_t shorter_path = {12, 8, 4};

  EXPECT_TRUE(ptx_schedule_priority_precedes(longer_path, shorter_path));
  EXPECT_FALSE(ptx_schedule_priority_precedes(shorter_path, longer_path));
}

TEST(PtxSchedulerPriorityTest, SourceOrderBreaksEquivalentTie) {
  const ptx_schedule_priority_t earlier_source = {12, 40, 4};
  const ptx_schedule_priority_t later_source = {12, 40, 20};

  EXPECT_TRUE(ptx_schedule_priority_precedes(earlier_source, later_source));
  EXPECT_FALSE(ptx_schedule_priority_precedes(later_source, earlier_source));
}

}  // namespace

CUctx_st *GPGPUSim_Context(gpgpu_context *ctx);

namespace {
class PtxSchedulerGuidedTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ctx = GPGPU_Context();
    GPGPUSim_Context(ctx);
    enabled = ctx->ptx_reorder_enabled;
    guided = ctx->ptx_reorder_sass_guided;
    guide_path = ctx->ptx_reorder_sass_ptxline_file;
    const char *explicit_guide = getenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
    had_override = explicit_guide != nullptr;
    if (explicit_guide) previous_override = explicit_guide;
    cwd = std::filesystem::current_path();
    char dir[] = "/tmp/ptx-guided-test-XXXXXX";
    ASSERT_NE(mkdtemp(dir), nullptr);
    work = dir;
    std::filesystem::current_path(work);
    ctx->ptx_reorder_enabled = true;
    ctx->ptx_reorder_sass_guided = true;
    ctx->ptx_reorder_sass_ptxline_file = (work / "guide.sass").string();
    setenv("GPGPUSIM_SASS_PTXLINE_GUIDE",
           ctx->ptx_reorder_sass_ptxline_file.c_str(), 1);
    rules_path = work.filename().string() + ".rules";
    std::ofstream(rules_path) <<
        "[primary_opcode]\nadd.u32 = IADD3\n"
        "mbarrier.arrive.release.cta.shared::cta.b64 = SYNCS.ARRIVE\n"
        "[policy]\nduplicate_identical_primary_candidates = plain\n"
        "fallback = disabled\n";
  }
  void TearDown() override {
    if (had_override)
      setenv("GPGPUSIM_SASS_PTXLINE_GUIDE", previous_override.c_str(), 1);
    else
      unsetenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
    ctx->ptx_reorder_enabled = enabled;
    ctx->ptx_reorder_sass_guided = guided;
    ctx->ptx_reorder_sass_ptxline_file = guide_path;
    std::filesystem::current_path(cwd);
    if (!work.empty()) std::filesystem::remove_all(work);
  }
  std::vector<unsigned> schedule(const std::string &name,
                                 const std::string &body,
                                 const std::vector<unsigned> &guide_order,
                                 const std::vector<std::string> &guide_opcodes =
                                     std::vector<std::string>()) {
    if (!guide_opcodes.empty() &&
        guide_opcodes.size() != guide_order.size()) {
      ADD_FAILURE() << "guide opcode count must match guide line count";
      return {};
    }
    // Body starts at physical PTX line 8.
    std::ofstream("input.ptx") <<
        ".version 8.0\n.target sm_90\n.address_size 64\n.visible .entry " << name <<
        "() {\n.reg .b32 %a, %b, %c;\n.reg .b64 %state;\n"
        ".shared .align 8 .b64 mb;\n" << body << "ret;\n}\n";
    {
      std::ofstream guide("guide.sass");
      guide << ".section .text." << name << ",\"ax\",@progbits\n";
      unsigned offset = 0;
      for (unsigned i = 0; i < guide_order.size(); ++i) {
        const unsigned line = guide_order[i];
        guide << "//## File \"input.ptx\", line " << line << "\n/*"
              << std::hex << offset << std::dec << "*/ ";
        if (!guide_opcodes.empty())
          guide << guide_opcodes[i] << ";\n";
        else
          guide << (line == 9 ? "SYNCS.ARRIVE;" : "IADD3 R0, R1, R2;")
                << "\n";
        offset += 16;
      }
    }
    auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_filename("input.ptx");
    if (!symbols) { ADD_FAILURE() << "PTX load failed"; return {}; }
    auto *func = symbols->lookup_function(name.c_str());
    if (!func) { ADD_FAILURE() << "function missing"; return {}; }
    func->do_pdom();
    std::vector<unsigned> lines;
    for (unsigned pc = func->get_start_PC(); lines.size() < 16;) {
      const auto *inst = func->get_dyn_inst(pc);
      if (!inst || inst->get_opcode() == RET_OP) break;
      lines.push_back(inst->source_line());
      pc += inst->inst_size();
    }
    return lines;
  }
  std::vector<const ptx_instruction *> fusion(const std::string &name,
                                              const std::string &body) {
    ctx->ptx_reorder_sass_guided = false;
    unsetenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
    std::ofstream("fusion.ptx") <<
        ".version 8.0\n.target sm_90\n.address_size 64\n.visible .entry " <<
        name << "() {\n.reg .f32 a,b,product,zero,result;\n"
        ".reg .pred source,inverted;\n.reg .b32 value;\n" <<
        body << "ret;\n}\n";
    auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_filename("fusion.ptx");
    if (!symbols) { ADD_FAILURE(); return {}; }
    auto *func = symbols->lookup_function(name.c_str());
    if (!func) { ADD_FAILURE(); return {}; }
    func->do_pdom();
    std::vector<const ptx_instruction *> result;
    for (unsigned pc = func->get_start_PC(); result.size() < 32;) {
      const auto *inst = func->get_dyn_inst(pc);
      if (!inst || inst->get_opcode() == RET_OP) break;
      result.push_back(inst);
      pc += inst->inst_size();
    }
    return result;
  }
  gpgpu_context *ctx = nullptr;
  bool enabled = false, guided = false;
  std::string guide_path, previous_override, rules_path;
  bool had_override = false;
  std::filesystem::path cwd, work;
};

TEST_F(PtxSchedulerGuidedTest, WideTmemOperandsKeepTailDependencies) {
  ctx->ptx_reorder_enabled = false;
  for (unsigned width : {16u, 32u}) {
    std::string operands;
    for (unsigned i = 0; i < width; ++i) {
      if (i) operands += ",";
      operands += "%v" + std::to_string(i);
    }
    const std::string tail = "%v" + std::to_string(width - 1);
    auto insts = fusion(
        "wide_tmem_dependencies_" + std::to_string(width),
        ".reg .b32 %v<32>, %addr, %sink;\n"
        "tcgen05.ld.sync.aligned.32x32b.x" + std::to_string(width) +
        ".b32 {" + operands + "}, [%addr];\n"
        "add.u32 %sink, " + tail + ", 1;\n"
        "tcgen05.st.sync.aligned.32x32b.x" + std::to_string(width) +
        ".b32 [%addr], {" + operands + "};\n");
    ASSERT_EQ(insts.size(), 3u);
    warp_inst_t load;
    static_cast<inst_t &>(load) = *insts[0];
    Scoreboard scoreboard(0, 1, nullptr);
    scoreboard.reserveRegistersForWarp(&load, 0);
    EXPECT_TRUE(scoreboard.checkCollision(0, insts[1]));
    EXPECT_EQ(scoreboard.getCollisionType(0, insts[1]), PROD_TENSOR_CORE);

    // A write to the last vector component must also wait for the load.
    warp_inst_t writer;
    for (auto &reg : writer.out) reg = 0;
    for (auto &reg : writer.in) reg = 0;
    writer.out[0] = insts[1]->in[0];
    writer.outcount = 1;
    writer.incount = 0;
    writer.pred = writer.ar1 = writer.ar2 = 0;
    writer.op = SP_OP;
    EXPECT_TRUE(scoreboard.checkCollision(0, &writer));
    scoreboard.releaseRegistersForWarp(&load, 0);
    EXPECT_FALSE(scoreboard.pendingWrites(0));
    EXPECT_FALSE(scoreboard.checkCollision(0, insts[1]));

    scoreboard.reserveRegistersForWarp(&writer, 0);
    EXPECT_TRUE(scoreboard.checkCollision(0, insts[2]));
    EXPECT_EQ(scoreboard.getCollisionType(0, insts[2]), PROD_SP_INT);
    scoreboard.releaseRegistersForWarp(&writer, 0);
    EXPECT_FALSE(scoreboard.checkCollision(0, insts[2]));
  }
}

TEST_F(PtxSchedulerGuidedTest, NegatedMultiplyOnlyFusesPlainRoundNearest) {
  unsigned index = 0;
  for (const auto &options : std::vector<std::pair<std::string, std::string>>{
           {"", ""}, {".rn", ".rn"}, {".sat", ""}, {"", ".sat"},
           {".rz", ""}, {"", ".rm"}, {".ftz", ""}, {"", ".ftz"}}) {
    const auto insts = fusion("negated_mul_" + std::to_string(index),
        "mul" + options.first + ".f32 product,a,b;\n"
        "mov.b32 zero,0f00000000;\nsub" + options.second +
        ".f32 result,zero,product;\n");
    ASSERT_FALSE(insts.empty());
    unsigned fused = 0, subtracts = 0;
    for (const auto *inst : insts) {
      fused += inst->is_compiler_negated_mul();
      subtracts += inst->get_opcode() == SUB_OP;
    }
    EXPECT_EQ(fused, index < 2 ? 1u : 0u);
    EXPECT_EQ(subtracts, index < 2 ? 0u : 1u);
    ++index;
  }
}

TEST_F(PtxSchedulerGuidedTest, PredicateGuardFusionPreservesDataOperandUses) {
  for (bool data_use : {false, true}) {
    const auto insts = fusion(data_use ? "guard_data_use" : "guard_only",
        std::string("setp.eq.u32 source,0,1;\nnot.pred inverted,source;\n") +
        (data_use ? "@inverted selp.u32 value,7,9,inverted;\n"
                  : "@inverted mov.u32 value,7;\n"));
    ASSERT_FALSE(insts.empty());
    unsigned inversions = 0;
    for (const auto *inst : insts) inversions += inst->get_opcode() == NOT_OP;
    EXPECT_EQ(inversions, data_use ? 1u : 0u);
  }
}

TEST_F(PtxSchedulerGuidedTest, MovesIndependentWorkOnlyForwardAcrossAnchor) {
  EXPECT_EQ(schedule("guided_forward",
      "add.u32 %a, %b, 1;\n"
      "mbarrier.arrive.release.cta.shared::cta.b64 %state, [mb];\n"
      "add.u32 %c, %b, 2;\n", {10, 9, 8}),
      (std::vector<unsigned>{9, 10, 8}));
}

TEST_F(PtxSchedulerGuidedTest, RegisterDependencyPreventsGuideRequestedCrossing) {
  EXPECT_EQ(schedule("guided_dependency",
      "add.u32 %a, %b, 1;\n"
      "mbarrier.arrive.release.cta.shared::cta.b64 %state, [%a];\n", {9, 8}),
      (std::vector<unsigned>{8, 9}));
}

TEST_F(PtxSchedulerGuidedTest, WorkWithoutGuideEvidenceStaysBeforeAnchor) {
  EXPECT_EQ(schedule("guided_no_evidence",
      "add.u32 %a, %b, 1;\n"
      "mbarrier.arrive.release.cta.shared::cta.b64 %state, [mb];\n", {9}),
      (std::vector<unsigned>{8, 9}));
}

TEST_F(PtxSchedulerGuidedTest,
       DuplicateIdenticalPrimaryCandidatesStayUnanchored) {
  EXPECT_EQ(schedule("guided_duplicate_primary",
      "add.u32 %a, %b, 1;\n"
      "mbarrier.arrive.release.cta.shared::cta.b64 %state, [mb];\n",
      {8, 8, 9}),
      (std::vector<unsigned>{8, 9}));
}

TEST_F(PtxSchedulerGuidedTest, DifferentPrimaryCandidatesRemainFatal) {
  std::ofstream(rules_path) <<
      "[primary_opcode]\nadd.u32 = IADD3, LEA\n"
      "[policy]\nduplicate_identical_primary_candidates = plain\n"
      "fallback = disabled\n";
  EXPECT_DEATH(
      (void)schedule("guided_distinct_primary",
                     "add.u32 %a, %b, 1;\n", {8, 8},
                     {"IADD3 R0, R1, R2", "LEA R0, R1, R2"}),
      "multiple primary SASS candidates: 0x0:IADD3,0x10:LEA");
}

TEST_F(PtxSchedulerGuidedTest,
       CompilerLocalDeviceFunctionMatchesByUniqueSuffix) {
  std::ofstream("input.ptx") <<
      ".version 8.0\n.target sm_90\n.address_size 64\n"
      ".func helper() {\n.reg .b32 %a, %b;\n"
      "add.u32 %a, %b, 1;\nret;\n}\n"
      ".visible .entry parent() {\n.reg .b32 %a, %b;\n"
      "add.u32 %a, %b, 1;\nret;\n}\n";
  std::ofstream("guide.sass") <<
      ".section .text.parent,\"ax\",@progbits\n"
      ".type parent,@function\n"
      "//## File \"input.ptx\", line 11\n/*0*/ IADD3 R0, R1, 1;\n"
      ".type $parent$helper,@function\n"
      "//## File \"input.ptx\", line 6\n/*10*/ IADD3 R0, R1, 1;\n";

  auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_filename("input.ptx");
  ASSERT_NE(symbols, nullptr);
  auto *helper = symbols->lookup_function("helper");
  ASSERT_NE(helper, nullptr);
  EXPECT_FALSE(helper->is_entry_point());
  helper->do_pdom();
  const auto *first = helper->get_dyn_inst(helper->get_start_PC());
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(first->source_line(), 6u);
}

namespace {
// Body lines: 8 add, 9 mbarrier.arrive, 10 add. A guide ordering the
// lines 10, 9, 8 moves line 10 across the anchor (see
// MovesIndependentWorkOnlyForwardAcrossAnchor); plain reorder keeps
// 8, 9, 10.
const char *kHelperPtx =
    ".version 8.0\n.target sm_90\n.address_size 64\n"
    ".shared .align 8 .b64 mb;\n"
    ".func helper() {\n.reg .b32 %a, %b, %c;\n.reg .b64 %state;\n"
    "add.u32 %a, %b, 1;\n"
    "mbarrier.arrive.release.cta.shared::cta.b64 %state, [mb];\n"
    "add.u32 %c, %b, 2;\nret;\n}\n";

std::string local_copy_guide(const char *caller,
                             const std::vector<unsigned> &order,
                             unsigned base_offset) {
  std::string guide = std::string(".section .text.") + caller +
                      ",\"ax\",@progbits\n.type $" + caller +
                      "$helper,@function\n";
  unsigned offset = base_offset;
  for (unsigned line : order) {
    guide += "//## File \"input.ptx\", line " + std::to_string(line) +
             "\n/*" + std::to_string(offset) + "*/ " +
             (line == 9 ? "SYNCS.ARRIVE;" : "IADD3 R0, R1, R2;") + "\n";
    offset += 16;
  }
  return guide;
}
}  // namespace

TEST_F(PtxSchedulerGuidedTest, IdenticalCompilerLocalCopiesGuideReorder) {
  std::ofstream("input.ptx") << kHelperPtx;
  std::ofstream("guide.sass") << local_copy_guide("first", {10, 9, 8}, 0)
                              << local_copy_guide("second", {10, 9, 8}, 0x100);

  auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_filename("input.ptx");
  ASSERT_NE(symbols, nullptr);
  auto *helper = symbols->lookup_function("helper");
  ASSERT_NE(helper, nullptr);
  helper->do_pdom();
  std::vector<unsigned> lines;
  for (unsigned pc = helper->get_start_PC(); lines.size() < 16;) {
    const auto *inst = helper->get_dyn_inst(pc);
    if (!inst || inst->get_opcode() == RET_OP) break;
    lines.push_back(inst->source_line());
    pc += inst->inst_size();
  }
  EXPECT_EQ(lines, (std::vector<unsigned>{9, 10, 8}));
}

TEST_F(PtxSchedulerGuidedTest, DifferingCompilerLocalCopiesUsePlainReorder) {
  std::ofstream("input.ptx") << kHelperPtx;
  std::ofstream("guide.sass") << local_copy_guide("first", {10, 9, 8}, 0)
                              << local_copy_guide("second", {8, 9, 10}, 0x100);

  auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_filename("input.ptx");
  ASSERT_NE(symbols, nullptr);
  auto *helper = symbols->lookup_function("helper");
  ASSERT_NE(helper, nullptr);
  helper->do_pdom();
  std::vector<unsigned> lines;
  for (unsigned pc = helper->get_start_PC(); lines.size() < 16;) {
    const auto *inst = helper->get_dyn_inst(pc);
    if (!inst || inst->get_opcode() == RET_OP) break;
    lines.push_back(inst->source_line());
    pc += inst->inst_size();
  }
  EXPECT_EQ(lines, (std::vector<unsigned>{8, 9, 10}));
}

TEST_F(PtxSchedulerGuidedTest, PlainFallbackWhenFunctionHasNoCoveredAnchor) {
  std::ofstream(rules_path) <<
      "[primary_opcode]\nex2.approx.ftz.f32 = MUFU.EX2\n"
      "[policy]\nzero_primary_candidate = plain\nfallback = disabled\n";
  EXPECT_EQ(schedule("guided_not_applicable",
                     "mov.u32 %a, %b;\n", {8}),
            (std::vector<unsigned>{8}));
}

TEST_F(PtxSchedulerGuidedTest, MissingCoveredPtxLineMappingIsFatal) {
  EXPECT_DEATH(
      (void)schedule("guided_missing_covered_line",
                     "add.u32 %a, %b, 1;\n", {7}),
      "rule-covered PTX line 8 opcode 'add.u32' has no SASS PTX-line "
      "mapping");
}

TEST(PtxSchedulerGuideGeneratorTest, LineMappingAndDisassemblyParsing) {
  const char *root = getenv("GPGPUSIM_ROOT");
  ASSERT_NE(root, nullptr);
  const std::string script = std::string(root) +
      "/tests/src/unit/test_generate_sass_ptxline_guide.py";
  const pid_t pid = fork();
  ASSERT_GE(pid, 0);
  if (pid == 0) {
    execlp("python3", "python3", script.c_str(), static_cast<char *>(nullptr));
    _exit(127);
  }
  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

// Actual ptxas/nvdisasm generation exercises the shared loader boundary,
// independent of any frontend or application-binary extraction.
TEST_F(PtxSchedulerGuidedTest, GeneratesDistinctGuidesForFileAndStringModules) {
  unsetenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
  std::ofstream(rules_path) <<
      "[primary_opcode]\nex2.approx.ftz.f32 = MUFU.EX2\n"
      "[policy]\nfallback = disabled\n";
  std::string previous;
  for (bool from_string : {false, true}) {
    const std::string name = from_string ? "auto_string" : "auto_file";
    std::string source =
        ".version 8.0\n.target sm_80\n.address_size 64\n.visible .entry " + name +
        "(.param .u64 param_out, .param .f32 param_in) {\n"
        ".reg .b64 %rd;\n.reg .f32 %x, %y;\n"
        "ld.param.u64 %rd, [param_out];\n"
        "ld.param.f32 %x, [param_in];\n"
        "ex2.approx.ftz.f32 %y, %x;\n"
        "st.global.f32 [%rd], %y;\nret;\n}\n";
    if (from_string) {
      // Keep the module directives on separate lines, but compact the body.
      const auto body = source.find(".visible");
      for (size_t i = body; i < source.size(); ++i)
        if (source[i] == '\n') source[i] = ' ';
    } else {
      const auto operand = source.find("%y, %x;");
      source.insert(operand, "\n  ");
    }
    symbol_table *symbols;
    if (from_string) {
      symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(source.c_str(), 9001);
    } else {
      std::ofstream("auto.ptx") << source;
      symbols = ctx->gpgpu_ptx_sim_load_ptx_from_filename("auto.ptx");
    }
    ASSERT_NE(symbols, nullptr);
    ASSERT_NE(symbols->lookup_function(name.c_str()), nullptr);
    const std::string path = ctx->ptx_reorder_sass_ptxline_file;
    EXPECT_NE(path, previous);
    ASSERT_TRUE(std::filesystem::is_regular_file(path));
    std::ifstream guide(path);
    const std::string text((std::istreambuf_iterator<char>(guide)), {});
    EXPECT_NE(text.find(name), std::string::npos);
    EXPECT_NE(text.find("MUFU.EX2"), std::string::npos);
    previous = path;
  }
}
}  // namespace

namespace {
class ScopedPlainPtx {
 public:
  explicit ScopedPlainPtx(gpgpu_context *ctx)
      : ctx_(ctx), enabled_(ctx->ptx_reorder_enabled),
        guided_(ctx->ptx_reorder_sass_guided) {
    ctx_->ptx_reorder_enabled = ctx_->ptx_reorder_sass_guided = false;
  }
  ~ScopedPlainPtx() {
    ctx_->ptx_reorder_enabled = enabled_;
    ctx_->ptx_reorder_sass_guided = guided_;
  }
  ScopedPlainPtx(const ScopedPlainPtx &) = delete;
  ScopedPlainPtx &operator=(const ScopedPlainPtx &) = delete;

 private:
  gpgpu_context *ctx_;
  bool enabled_, guided_;
};

void FailWhilePlainPtxIsScoped() {
  auto *ctx = GPGPU_Context();
  ScopedPlainPtx plain(ctx);
  EXPECT_FALSE(ctx->ptx_reorder_enabled);
  EXPECT_FALSE(ctx->ptx_reorder_sass_guided);
  ASSERT_TRUE(false) << "intentional assertion exit";
}
TEST(PtxFenceTiming, AssertionExitRestoresReorderingConfiguration) {
  auto *ctx = GPGPU_Context();
  GPGPUSim_Context(ctx);
  ScopedPlainPtx restore_original(ctx);
  for (bool enabled : {false, true}) {
    for (bool guided : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "enabled=" << enabled
                                      << " guided=" << guided);
      ctx->ptx_reorder_enabled = enabled;
      ctx->ptx_reorder_sass_guided = guided;
      EXPECT_FATAL_FAILURE(FailWhilePlainPtxIsScoped(),
                           "intentional assertion exit");
      EXPECT_EQ(ctx->ptx_reorder_enabled, enabled);
      EXPECT_EQ(ctx->ptx_reorder_sass_guided, guided);
    }
  }
}

TEST(PtxFenceTiming, DefaultAndScUseMemoryOrderingPath) {
  auto *ctx = GPGPU_Context();
  GPGPUSim_Context(ctx);
  ScopedPlainPtx plain(ctx);
  auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(
      ".version 8.0\n.target sm_90\n.address_size 64\n"
      ".entry ordinary_fences() { fence.cta; fence.gpu; fence.sys; "
      "fence.sc.cta; fence.sc.gpu; fence.sc.sys; ret; }\n", 98769);
  ASSERT_NE(symbols, nullptr);
  auto *func = symbols->lookup_function("ordinary_fences");
  ASSERT_NE(func, nullptr);
  func->do_pdom();
  func->set_pdom();
  unsigned pc = func->get_start_PC();
  for (unsigned i = 0; i < 6; ++i) {
    const auto *inst = func->get_dyn_inst(pc);
    ASSERT_NE(inst, nullptr);
    ASSERT_EQ(inst->get_opcode(), FENCE_OP);
    EXPECT_EQ(inst->op, MEMORY_BARRIER_OP) << inst->to_string();
    pc += inst->inst_size();
  }
}

TEST(PtxFenceTiming, ProxyAndTensormapKeepDistinctClassification) {
  auto *ctx = GPGPU_Context();
  GPGPUSim_Context(ctx);
  ScopedPlainPtx plain(ctx);
  auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(
      ".version 8.0\n.target sm_90\n.address_size 64\n"
      ".entry fence_classification_boundaries() {\n"
      ".reg .b64 descriptor;\n"
      "fence.proxy.async;\n"
      "fence.proxy.async.shared::cta;\n"
      "fence.proxy.tensormap::generic.release.gpu;\n"
      "fence.proxy.tensormap::generic.acquire.gpu [descriptor], 128;\n"
      "ret; }\n", 98768);
  ASSERT_NE(symbols, nullptr);
  auto *func = symbols->lookup_function("fence_classification_boundaries");
  ASSERT_NE(func, nullptr);
  func->do_pdom();
  func->set_pdom();
  unsigned pc = func->get_start_PC();
  for (unsigned i = 0; i < 4; ++i) {
    const auto *inst = func->get_dyn_inst(pc);
    ASSERT_NE(inst, nullptr);
    ASSERT_EQ(inst->get_opcode(), FENCE_OP);
    if (i < 2) {
      EXPECT_EQ(inst->op, ALU_OP) << inst->to_string();
    } else {
      EXPECT_EQ(inst->op, TENSOR_MAP_OP) << inst->to_string();
    }
    pc += inst->inst_size();
  }
}
}  // namespace

TEST_F(PtxSchedulerGuidedTest, NestedAndSiblingRegistersHaveDistinctSymbols) {
  ctx->ptx_reorder_enabled = false;
  const auto insts = fusion("register_shadowing", R"ptx(
.reg .b32 r;
.reg .pred p;
mov.b32 r, 1;
setp.eq.u32 p, 1, 1;
{
  .reg .b32 r;
  .reg .pred p;
  mov.b32 r, 2;
  setp.eq.u32 p, 1, 0;
  {
    .reg .b64 r;
    .reg .pred p;
    mov.b64 r, 3;
    setp.eq.u32 p, 0, 0;
  }
  mov.b32 r, 4;
  setp.eq.u32 p, 0, 1;
}
{
  .reg .b32 r;
  .reg .pred p;
  mov.b32 r, 5;
  setp.eq.u32 p, 1, 1;
}
mov.b32 r, 6;
setp.eq.u32 p, 1, 0;
)ptx");
  ASSERT_EQ(insts.size(), 12u);
  // Leaving a scope restores the enclosing declaration.
  for (unsigned offset : {0u, 1u}) {
    EXPECT_EQ(insts[offset]->dst().get_symbol(),
              insts[10 + offset]->dst().get_symbol());
    EXPECT_EQ(insts[2 + offset]->dst().get_symbol(),
              insts[6 + offset]->dst().get_symbol());
    // Outer, inner, nested and sibling declarations are distinct, including
    // their timing-register IDs, even though they share the same PTX name.
    for (unsigned i : {0u, 2u, 4u, 8u}) {
      for (unsigned j : {0u, 2u, 4u, 8u}) {
        if (i >= j) continue;
        const auto *a = insts[i + offset]->dst().get_symbol();
        const auto *b = insts[j + offset]->dst().get_symbol();
        EXPECT_NE(a, b);
        EXPECT_NE(a->reg_num(), b->reg_num());
      }
    }
  }
  EXPECT_EQ(insts[0]->dst().get_symbol()->get_size_in_bytes(), 4u);
  EXPECT_EQ(insts[4]->dst().get_symbol()->get_size_in_bytes(), 8u);
}

// Real nvcc-generated DeepGEMM PTX uses the one-dimensional .maxntid form.
// File and embedded-string loading must both reject partially parsed modules.
namespace {
class PtxModuleLoadingTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ctx = GPGPU_Context();
    GPGPUSim_Context(ctx);
    error_detected = ctx->ptx_parser->g_error_detected;
    guided = ctx->ptx_reorder_sass_guided;
    ctx->ptx_reorder_sass_guided = false;
    const char *value = getenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
    had_override = value != nullptr;
    if (value) override_value = value;
    unsetenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
    cwd = std::filesystem::current_path();
    char dir[] = "/tmp/ptx-module-test-XXXXXX";
    ASSERT_NE(mkdtemp(dir), nullptr);
    work = dir;
    std::filesystem::current_path(work);
  }
  void TearDown() override {
    ctx->ptx_parser->g_error_detected = error_detected;
    ctx->ptx_reorder_sass_guided = guided;
    if (had_override)
      setenv("GPGPUSIM_SASS_PTXLINE_GUIDE", override_value.c_str(), 1);
    std::filesystem::current_path(cwd);
    std::filesystem::remove_all(work);
  }
  gpgpu_context *ctx = nullptr;
  int error_detected = 0;
  bool guided = false, had_override = false;
  std::string override_value;
  std::filesystem::path cwd, work;
};

TEST_F(PtxModuleLoadingTest, MaxntidOneTwoAndThreeDimensions) {
  const struct {
    const char *suffix;
    const char *directives;
    unsigned threads;
  } cases[] = {{"1d", ".maxntid 512 .minnctapersm 1", 512},
               {"2d", ".maxntid 32, 4", 128},
               {"3d", ".maxntid 16, 4, 2", 128}};
  for (bool embedded : {false, true}) {
    SCOPED_TRACE(embedded ? "embedded" : "file");
    const std::string prefix = embedded ? "embedded_bounds_" : "file_bounds_";
    std::string input = ".version 8.0\n.target sm_90\n.address_size 64\n";
    for (const auto &test : cases) {
      input += ".entry " + prefix + test.suffix + "() " + test.directives +
               " { ret; }\n";
    }
    symbol_table *symbols = nullptr;
    if (embedded) {
      symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(input.c_str(), 98766);
    } else {
      std::ofstream("bounds.ptx") << input;
      symbols = ctx->gpgpu_ptx_sim_load_ptx_from_filename("bounds.ptx");
    }
    ASSERT_NE(symbols, nullptr);
    for (const auto &test : cases) {
      SCOPED_TRACE(test.suffix);
      auto *entry = symbols->lookup_function((prefix + test.suffix).c_str());
      ASSERT_NE(entry, nullptr);
      EXPECT_EQ(entry->get_maxnt_id(), test.threads);
    }
  }
}

TEST_F(PtxModuleLoadingTest, FileSyntaxErrorCannotReturnPartialEntry) {
  std::ofstream("invalid.ptx") <<
      ".version 8.0\n.target sm_90\n.address_size 64\n"
      ".entry partial_entry() .maxntid 32, { ret; }\n";
  EXPECT_DEATH(ctx->gpgpu_ptx_sim_load_ptx_from_filename("invalid.ptx"),
               "refusing partial module");
}

TEST_F(PtxModuleLoadingTest, FileLexerErrorCannotReturnModule) {
  // '?' is rejected by the scanner, but discarding it leaves valid grammar.
  std::ofstream("lexer-invalid.ptx") <<
      ".version 8.0\n.target sm_90\n.address_size 64\n?\n"
      ".entry file_lexer_error() { ret; }\n";
  EXPECT_DEATH(ctx->gpgpu_ptx_sim_load_ptx_from_filename("lexer-invalid.ptx"),
               "refusing partial module");
}

TEST_F(PtxModuleLoadingTest, EmbeddedLexerErrorCannotReturnModule) {
  EXPECT_DEATH(ctx->gpgpu_ptx_sim_load_ptx_from_string(
                   ".version 8.0\n.target sm_90\n.address_size 64\n?\n"
                   ".entry embedded_lexer_error() { ret; }\n", 98100),
               "parser error detected");
}

TEST_F(PtxModuleLoadingTest, AlternatingLoadsResetErrorState) {
  for (bool stale_error : {false, true}) {
    for (unsigned i = 0; i < 4; ++i) {
      SCOPED_TRACE(::testing::Message() << "stale=" << stale_error << " load=" << i);
      const unsigned id = 98200 + 10 * stale_error + i;
      const std::string name = "repeated_lexer_state_" + std::to_string(id);
      const std::string text =
          ".version 8.0\n.target sm_90\n.address_size 64\n.entry " + name +
          "() .maxntid 32 { ret; }\n";
      // Public loaders abort on invalid input. Seed the recognizer's error
      // latch to exercise the next-load reset without relying on recovery.
      ctx->ptx_parser->g_error_detected = stale_error ? 1 : 0;
      symbol_table *symbols = nullptr;
      if (i % 2 == 0) {
        std::ofstream("repeat.ptx") << text;
        symbols = ctx->gpgpu_ptx_sim_load_ptx_from_filename("repeat.ptx");
      } else {
        symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(text.c_str(), id);
      }
      ASSERT_NE(symbols, nullptr);
      auto *function = symbols->lookup_function(name.c_str());
      ASSERT_NE(function, nullptr);
      EXPECT_EQ(function->get_maxnt_id(), 32u);
      EXPECT_EQ(ctx->ptx_parser->g_error_detected, 0);
    }
  }
}

TEST_F(PtxModuleLoadingTest, MissingFileIsNotAnEmptyModule) {
  EXPECT_DEATH(ctx->gpgpu_ptx_sim_load_ptx_from_filename("absent.ptx"),
               "cannot open PTX file");
}

TEST_F(PtxModuleLoadingTest, EmbeddedInputDoesNotParseStaleSyntheticFile) {
  std::ofstream("_98765.ptx") << "invalid stale data";
  auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(
      ".version 8.0\n.target sm_90\n.address_size 64\n"
      ".entry embedded_only() .maxntid 32 { ret; }\n", 98765);
  ASSERT_NE(symbols, nullptr);
  ASSERT_NE(symbols->lookup_function("embedded_only"), nullptr);
  EXPECT_EQ(symbols->lookup_function("embedded_only")->get_maxnt_id(), 32u);
}

TEST_F(PtxModuleLoadingTest, AlternatingLoadsKeepValidStaleSymbolsOut) {
  const std::string header = ".version 8.0\n.target sm_90\n.address_size 64\n";
  // A syntactically valid file must not silently replace the embedded input.
  // Reuse its synthetic filename across repeated scanner lifetimes.
  const std::string stale = header +
      ".global .u32 stale_global;\n.entry stale_entry() { ret; }\n";
  std::ofstream("_98767.ptx") << stale;
  struct loaded_module {
    symbol_table *symbols;
    std::string entry;
    std::string global;
    unsigned threads;
  };
  std::vector<loaded_module> modules;
  for (unsigned i = 0; i < 6; ++i) {
    SCOPED_TRACE(i);
    const std::string suffix = std::to_string(i);
    const std::string entry = "alternating_entry_" + suffix;
    const std::string global = "alternating_global_" + suffix;
    const unsigned threads = 32 * (i + 1);
    const std::string input = header + ".global .u32 " + global +
        ";\n.entry " + entry + "() .maxntid " +
        std::to_string(threads) + " { ret; }\n";
    symbol_table *symbols = nullptr;
    if (i % 2 == 0) {
      std::ofstream("alternating.ptx") << input;
      symbols = ctx->gpgpu_ptx_sim_load_ptx_from_filename("alternating.ptx");
    } else {
      symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(input.c_str(), 98767);
    }
    ASSERT_NE(symbols, nullptr);
    modules.push_back({symbols, entry, global, threads});
    ASSERT_NE(symbols->lookup_function(entry.c_str()), nullptr);
    ASSERT_NE(symbols->lookup(global.c_str()), nullptr);
    EXPECT_EQ(symbols->lookup("stale_entry"), nullptr);
    EXPECT_EQ(symbols->lookup("stale_global"), nullptr);
  }
  std::ifstream stale_file("_98767.ptx");
  const std::string retained((std::istreambuf_iterator<char>(stale_file)), {});
  EXPECT_EQ(retained, stale);
  // Plain loads share a symbol table. Verify that later scanner lifetimes do
  // not overwrite the earlier definitions, without requiring module isolation.
  for (const auto &module : modules) {
    SCOPED_TRACE(module.entry);
    auto *entry = module.symbols->lookup_function(module.entry.c_str());
    ASSERT_NE(entry, nullptr);
    EXPECT_EQ(entry->get_maxnt_id(), module.threads);
    EXPECT_NE(module.symbols->lookup(module.global.c_str()), nullptr);
    EXPECT_EQ(module.symbols->lookup("stale_entry"), nullptr);
    EXPECT_EQ(module.symbols->lookup("stale_global"), nullptr);
  }
}
}  // namespace
