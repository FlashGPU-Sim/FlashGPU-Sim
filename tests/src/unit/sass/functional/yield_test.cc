#include "../test_support.h"

namespace {
class SassYieldTest : public ::testing::Test {
 protected:
  frontend sass;
  warp_state state;
  execution_context context;
  void load(std::vector<instruction> instructions,
            architecture arch = architecture::kSm120) {
    kernel image;
    image.name = "yield";
    image.arch = arch;
    image.instruction_bytes = 16;
    image.instructions = std::move(instructions);
    sass.add_kernel(std::move(image));
    register_sm120_functional_semantics(sass);
    for (unsigned lane = 0; lane < 32; ++lane)
      state.write_predicate(lane, 0, lane >= 16);
  }
  step_result step() { return sass.step("yield", state, context); }
  void finish() {
    for (unsigned n = 0; n < 64; ++n) {
      auto r = step();
      ASSERT_EQ(r.detail, "");
      if (r.status == step_status::kExited) return;
      ASSERT_EQ(r.status, step_status::kAdvanced);
    }
    FAIL() << "yield paths did not finish";
  }
};

TEST_F(SassYieldTest, AlternatesLivePathsAndReconverges) {
  load({official_instruction(0x00, "BSSY", "B0,0x90"),
        official_instruction(0x10, "BRA", "0x50", "@P0"),
        official_instruction(0x20, "YIELD"),
        official_instruction(0x30, "MOV", "R1,0x11"),
        official_instruction(0x40, "BRA", "0x80"),
        official_instruction(0x50, "MOV", "R1,0x22"),
        official_instruction(0x60, "YIELD"),
        official_instruction(0x70, "BRA", "0x80"),
        official_instruction(0x80, "BSYNC", "B0"),
        official_instruction(0x90, "EXIT")});
  step();
  step();
  step();
  ASSERT_EQ(state.pc, 0x50u);
  ASSERT_EQ(state.active_mask, 0xffff0000u);
  EXPECT_EQ(state.read_register(0, 1), 0u);
  step();
  step();
  ASSERT_EQ(state.pc, 0x30u);
  ASSERT_EQ(state.active_mask, 0xffffu);
  finish();
  for (unsigned l = 0; l < 32; ++l)
    EXPECT_EQ(state.read_register(l, 1), l < 16 ? 0x11u : 0x22u);
  EXPECT_TRUE(state.reconvergence_stack.empty());
}

TEST_F(SassYieldTest, ResumesYieldedPathWhenSiblingArrivesAtBsync) {
  load({official_instruction(0x00, "BSSY", "B0,0x80"),
        official_instruction(0x10, "BRA", "0x50", "@P0"),
        official_instruction(0x20, "YIELD"),
        official_instruction(0x30, "MOV", "R1,0x11"),
        official_instruction(0x40, "BRA", "0x70"),
        official_instruction(0x50, "MOV", "R1,0x22"),
        official_instruction(0x60, "BRA", "0x70"),
        official_instruction(0x70, "BSYNC", "B0"),
        official_instruction(0x80, "EXIT")});
  step();
  step();
  step();
  ASSERT_EQ(state.active_mask, 0xffff0000u);
  finish();
  for (unsigned l = 0; l < 32; ++l)
    EXPECT_EQ(state.read_register(l, 1), l < 16 ? 0x11u : 0x22u);
}

TEST_F(SassYieldTest, SuspendsNestedFramesAcrossSiblingYield) {
  load({official_instruction(0x20, "YIELD"),
        official_instruction(0x80, "YIELD")});
  state.pc = 0x20;
  state.active_mask = 0xffff;
  state.reconvergence_stack = {0, 1};
  auto &outer = state.reconvergence[0];
  outer.valid = true;
  outer.target_pc = 0x100;
  outer.participating_mask = 0xffffffff;
  outer.pending_paths.push_back({0x80, 0xffff0000});
  auto &inner = state.reconvergence[1];
  inner.valid = true;
  inner.target_pc = 0x70;
  inner.participating_mask = 0xffff;
  step();
  ASSERT_EQ(state.pc, 0x80u);
  EXPECT_EQ(state.reconvergence_stack, (std::vector<unsigned>{0}));
  EXPECT_FALSE(state.reconvergence[1].valid);
  step();
  EXPECT_EQ(state.pc, 0x30u);
  EXPECT_EQ(state.active_mask, 0xffffu);
  EXPECT_EQ(state.reconvergence_stack, (std::vector<unsigned>{0, 1}));
  EXPECT_TRUE(state.reconvergence[1].valid);
  EXPECT_EQ(state.reconvergence[1].target_pc, 0x70u);
}

TEST_F(SassYieldTest, ExitingSiblingDoesNotLoseYieldedLanes) {
  load({official_instruction(0x00, "BSSY", "B0,0x60"),
        official_instruction(0x10, "BRA", "0x50", "@P0"),
        official_instruction(0x20, "YIELD"),
        official_instruction(0x30, "MOV", "R1,0x11"),
        official_instruction(0x40, "BSYNC", "B0"),
        official_instruction(0x50, "EXIT"),
        official_instruction(0x60, "EXIT")});
  step();
  step();
  step();
  ASSERT_EQ(state.active_mask, 0xffff0000u);
  finish();
  EXPECT_EQ(state.read_register(0, 1), 0x11u);
}

TEST_F(SassYieldTest, UniformYieldAdvancesWithoutCreatingAnotherPath) {
  load({official_instruction(0, "YIELD"), official_instruction(0x10, "EXIT")});
  step();
  EXPECT_EQ(state.pc, 0x10u);
  EXPECT_EQ(state.active_mask, 0xffffffffu);
  finish();
}

TEST_F(SassYieldTest, IndependentPathsYieldAndRetire) {
  load({official_instruction(0, "YIELD"), official_instruction(0x10, "EXIT"),
        official_instruction(0x20, "YIELD"),
        official_instruction(0x30, "EXIT")});
  state.active_mask = 0xffff;
  state.independent_paths.push_back({0x20, 0xffff0000});
  step();
  ASSERT_EQ(state.pc, 0x20u);
  step();
  ASSERT_EQ(state.pc, 0x10u);
  finish();
}

TEST_F(SassYieldTest, EarlyExitResumesImplicitWarpSyncWaiter) {
  load({official_instruction(0x00, "EXIT"),
        official_instruction(0x10, "WARPSYNC.ALL"),
        official_instruction(0x20, "ELECT", "P2,URZ,PT"),
        official_instruction(0x30, "EXIT")});
  state.active_mask = 0xffffu;
  flash_gpgpu_sim::sass::reconvergence_state frame;
  frame.valid = true;
  frame.target_pc = 0x10;
  frame.participating_mask = 0xffffffffu;
  state.warp_sync_stack.push_back(frame);
  flash_gpgpu_sim::sass::collective_return_path waiting;
  waiting.pc = 0x10;
  waiting.active_mask = 0xffff0000u;
  state.warp_sync_waiting.push_back(waiting);
  ASSERT_EQ(step().status, step_status::kAdvanced);
  EXPECT_EQ(state.pc, 0x10u);
  EXPECT_EQ(state.active_mask, 0xffff0000u);
  finish();
  for (unsigned lane = 0; lane < 32; ++lane)
    EXPECT_EQ(state.read_predicate(lane, 2), lane == 16);
  EXPECT_TRUE(state.warp_sync_stack.empty());
  EXPECT_TRUE(state.warp_sync_waiting.empty());
}

TEST_F(SassYieldTest, EarlyExitDoesNotBorrowUnrelatedWarpSyncWaiter) {
  load({official_instruction(0x00, "EXIT")});
  state.active_mask = 0x00ff0000u;
  flash_gpgpu_sim::sass::reconvergence_state frame;
  frame.valid = true;
  frame.target_pc = 0x10;
  frame.participating_mask = 0xffff0000u;
  state.warp_sync_stack.push_back(frame);
  flash_gpgpu_sim::sass::collective_return_path unrelated;
  unrelated.pc = 0x20;
  unrelated.active_mask = 0xffffu;
  state.warp_sync_waiting.push_back(unrelated);
  // The missing upper-quarter path must still be diagnosed. A parked lower
  // half outside this implicit frame cannot satisfy its remaining obligation.
  const auto result = step();
  EXPECT_EQ(result.status, step_status::kUnsupported);
  EXPECT_NE(result.detail.find("EXIT is missing a WARPSYNC divergent path"),
            std::string::npos);
  EXPECT_EQ(state.active_mask, 0u);
  ASSERT_EQ(state.warp_sync_waiting.size(), 1u);
  EXPECT_EQ(state.warp_sync_waiting.front().active_mask, 0xffffu);
}

TEST_F(SassYieldTest, ImplicitWarpSyncPathsYield) {
  load({official_instruction(0, "YIELD"), official_instruction(0x20, "YIELD")});
  state.active_mask = 0xffff;
  flash_gpgpu_sim::sass::reconvergence_state frame;
  frame.valid = true;
  frame.participating_mask = 0xffffffff;
  frame.pending_paths.push_back({0x20, 0xffff0000});
  state.warp_sync_stack.push_back(frame);
  step();
  ASSERT_EQ(state.pc, 0x20u);
  step();
  EXPECT_EQ(state.pc, 0x10u);
  EXPECT_EQ(state.active_mask, 0xffffu);
}

TEST_F(SassYieldTest, FalseGuardDoesNotSwitchPaths) {
  load({official_instruction(0, "YIELD", "", "@P0")});
  state.active_mask = 0xffff;
  state.independent_paths.push_back({0x20, 0xffff0000});
  step();
  EXPECT_EQ(state.pc, 0x10u);
  EXPECT_EQ(state.active_mask, 0xffffu);
}

TEST_F(SassYieldTest, ThreeLiveArmsAllMakeProgress) {
  load({official_instruction(0, "YIELD"), official_instruction(0x20, "YIELD"),
        official_instruction(0x40, "YIELD")});
  state.active_mask = 1;
  state.reconvergence_stack = {0};
  auto &frame = state.reconvergence[0];
  frame.valid = true;
  frame.participating_mask = 7;
  frame.pending_paths = {{0x40, 4}, {0x20, 2}};
  step();
  EXPECT_EQ(state.active_mask, 2u);
  step();
  EXPECT_EQ(state.active_mask, 4u);
  step();
  EXPECT_EQ(state.active_mask, 1u);
  EXPECT_EQ(state.pc, 0x10u);
}

TEST_F(SassYieldTest, SleepingArmYieldsInsteadOfStarvingSibling) {
  load({official_instruction(0, "NANOSLEEP", "0x40"),
        official_instruction(0x10, "EXIT"),
        official_instruction(0x20, "NANOSLEEP.SYNCS", "R2"),
        official_instruction(0x30, "EXIT")});
  state.active_mask = 0xffff;
  state.independent_paths.push_back({0x20, 0xffff0000});
  step();
  ASSERT_EQ(state.pc, 0x20u);
  step();
  EXPECT_EQ(state.pc, 0x10u);
  finish();
}

TEST_F(SassYieldTest, BreakResumesYieldedInnerArmBeforeEscaping) {
  load({official_instruction(0, "YIELD"),
        official_instruction(0x10, "BSYNC", "B1"),
        official_instruction(0x20, "BREAK", "B1"),
        official_instruction(0x30, "BSYNC", "B0"),
        official_instruction(0x40, "EXIT")});
  state.active_mask = 0xff;
  state.reconvergence_stack = {0, 1};
  auto &outer = state.reconvergence[0];
  outer.valid = true;
  outer.target_pc = 0x40;
  outer.participating_mask = 0xffffffff;
  outer.pending_paths = {{0x30, 0xffff0000}};
  auto &inner = state.reconvergence[1];
  inner.valid = true;
  inner.target_pc = 0x30;
  inner.participating_mask = 0xffff;
  inner.pending_paths = {{0x20, 0xff00}};
  step();
  ASSERT_EQ(state.pc, 0x20u);
  step();
  ASSERT_EQ(state.pc, 0x10u);
  ASSERT_EQ(state.active_mask, 0xffu);
  finish();
  EXPECT_TRUE(state.reconvergence_stack.empty());
  EXPECT_TRUE(state.yielded_paths.empty());
}

class SassYieldWarpSyncTest : public SassYieldTest,
                             public ::testing::WithParamInterface<const char *> {};

TEST_P(SassYieldWarpSyncTest, ReconvergesSuspendedBssySiblingBeforeElect) {
  const std::string opcode = GetParam();
  load({official_instruction(0x00, "BSSY", "B0,0xb0"),
        official_instruction(0x10, "BRA", "0x50", "@P0"),
        official_instruction(0x20, "MOV", "R1,0x11"),
        official_instruction(0x30, opcode, opcode == "YIELD" ? "" : "0x40"),
        official_instruction(0x40, "BRA", "0x60"),
        official_instruction(0x50, "MOV", "R1,0x22"),
        official_instruction(0x60, "WARPSYNC.ALL"),
        official_instruction(0x70, "ELECT", "P1,URZ,PT"),
        official_instruction(0x80, "BRA", "0xa0", "@!P1"),
        official_instruction(0x90, "MOV", "R2,0x2a"),
        official_instruction(0xa0, "BSYNC", "B0"),
        official_instruction(0xb0, "EXIT")});
  for (unsigned lane = 0; lane < 32; ++lane)
    state.write_predicate(lane, 0, lane % 2 == 0);
  unsigned elections = 0;
  for (unsigned steps = 0; steps < 32; ++steps) {
    if (state.pc == 0x70) {
      ++elections;
      EXPECT_EQ(state.active_mask, 0xffffffffu);
    }
    const auto result = step();
    ASSERT_TRUE(result.status == step_status::kAdvanced ||
                result.status == step_status::kExited) << result.detail;
    if (result.status == step_status::kExited) break;
    ASSERT_LT(steps, 31u);
  }
  EXPECT_EQ(elections, 1u);
  for (unsigned lane = 0; lane < 32; ++lane) {
    EXPECT_EQ(state.read_register(lane, 1), lane % 2 == 0 ? 0x22u : 0x11u);
    EXPECT_EQ(state.read_register(lane, 2), lane == 0 ? 0x2au : 0u);
  }
  EXPECT_TRUE(state.reconvergence_stack.empty());
  EXPECT_TRUE(state.independent_paths.empty());
  EXPECT_TRUE(state.yielded_paths.empty());
}

TEST_P(SassYieldWarpSyncTest, ReconvergesIndependentBackwardPathBeforeElect) {
  const std::string op = GetParam();
  load({official_instruction(0x00, "BRA", "0x20", "@P0"),
        official_instruction(0x10, "BRA", "0x70"),
        official_instruction(0x20, "MOV", "R1,0x22"),
        official_instruction(0x30, "WARPSYNC.ALL"),
        official_instruction(0x40, "ELECT", "P1,URZ,PT"),
        official_instruction(0x50, "MOV", "R2,0x2a", "@P1"),
        official_instruction(0x60, "EXIT"),
        official_instruction(0x70, op, (op == "YIELD" || op == "NOP") ? "" : "0x40"),
        official_instruction(0x80, "BRA", "0x30")});
  unsigned elections = 0;
  bool exited = false;
  for (unsigned n = 0; n < 64; ++n) {
    if (state.pc == 0x40) {
      ++elections;
      EXPECT_EQ(state.active_mask, 0xffffffffu);
    }
    auto result = step();
    ASSERT_TRUE(result.status == step_status::kAdvanced ||
                result.status == step_status::kExited)
        << result.detail;
    if ((exited = result.status == step_status::kExited)) break;
  }
  EXPECT_TRUE(exited);
  EXPECT_EQ(elections, 1u);
  for (unsigned lane = 0; lane < 32; ++lane)
    EXPECT_EQ(state.read_register(lane, 2), lane == 0 ? 0x2au : 0u);
}

TEST_P(SassYieldWarpSyncTest, EarlyExitResumesSiblingWaitingAtWarpSync) {
  const std::string op = GetParam();
  load({official_instruction(0x00, "BSSY", "B0,0x80"),
        official_instruction(0x10, "BRA", "0x40", "@P0"),
        official_instruction(0x20, op, (op == "YIELD" || op == "NOP") ? "" : "0x40"),
        official_instruction(0x30, "EXIT"),
        official_instruction(0x40, "WARPSYNC.ALL"),
        official_instruction(0x50, "ELECT", "P1,URZ,PT"),
        official_instruction(0x60, "MOV", "R2,0x2a", "@P1"),
        official_instruction(0x70, "BSYNC", "B0"),
        official_instruction(0x80, "EXIT")});
  finish();
  for (unsigned lane = 0; lane < 32; ++lane)
    EXPECT_EQ(state.read_register(lane, 2), lane == 16 ? 0x2au : 0u);
  EXPECT_TRUE(state.reconvergence_stack.empty());
  EXPECT_TRUE(state.independent_paths.empty());
  EXPECT_TRUE(state.yielded_paths.empty());
}

TEST_P(SassYieldWarpSyncTest, LocalBssyPollingLetsIndependentWriterRun) {
  const std::string op = GetParam();
  mapped_functional_memory memory;
  memory.map(memory_space::kShared, 0, 4, true);
  context.memory = &memory;
  load({official_instruction(0x00, "BRA", "0x90", "@P0"),
        official_instruction(0x10, "BSSY", "B0,0x80"),
        official_instruction(0x20, "LDS", "R1[RZ]"),
        official_instruction(0x30, "ISETP.NE.U32.AND", "P1,PT,R1,RZ,PT"),
        official_instruction(0x40, "BRA", "0x70", "@P1"),
        official_instruction(0x50, op, (op == "YIELD" || op == "NOP") ? "" : "0x40"),
        official_instruction(0x60, "BRA", "0x20"),
        official_instruction(0x70, "BSYNC", "B0"),
        official_instruction(0x80, "EXIT"),
        official_instruction(0x90, "MOV", "R2,1"),
        official_instruction(0xa0, "STS", "[RZ],R2"),
        official_instruction(0xb0, "EXIT")});
  finish();
  EXPECT_EQ(memory.inspect<uint32_t>(memory_space::kShared, 0), 1u);
  for (unsigned lane = 0; lane < 16; ++lane)
    EXPECT_EQ(state.read_register(lane, 1), 1u);
  EXPECT_TRUE(state.reconvergence_stack.empty());
  EXPECT_TRUE(state.independent_paths.empty());
  EXPECT_TRUE(state.yielded_paths.empty());
}

TEST_P(SassYieldWarpSyncTest, IndependentLocalScopesReuseBarrierRegister) {
  const std::string op = GetParam();
  const std::string args = (op == "YIELD" || op == "NOP") ? "" : "0x40";
  load({official_instruction(0x00, "BRA", "0x90", "@P0"),
        official_instruction(0x10, "BSSY", "B0,0x80"),
        official_instruction(0x20, op, args),
        official_instruction(0x30, "MOV", "R1,0x11"),
        official_instruction(0x40, "BSYNC", "B0"),
        official_instruction(0x80, "EXIT"),
        official_instruction(0x90, "BSSY", "B0,0xd0"),
        official_instruction(0xa0, op, args),
        official_instruction(0xb0, "MOV", "R1,0x22"),
        official_instruction(0xc0, "BSYNC", "B0"),
        official_instruction(0xd0, "EXIT")});
  step();
  step();
  step();
  ASSERT_EQ(state.pc, 0x90u);
  EXPECT_TRUE(state.reconvergence_stack.empty());
  step();
  step();
  ASSERT_EQ(state.pc, 0x30u);
  EXPECT_EQ(state.reconvergence_stack, (std::vector<unsigned>{0}));
  EXPECT_EQ(state.reconvergence[0].target_pc, 0x80u);
  finish();
  for (unsigned lane = 0; lane < 32; ++lane)
    EXPECT_EQ(state.read_register(lane, 1), lane < 16 ? 0x11u : 0x22u);
  EXPECT_TRUE(state.reconvergence_stack.empty());
  EXPECT_TRUE(state.yielded_paths.empty());
}

TEST_P(SassYieldWarpSyncTest, ImplicitWarpSyncResumesYieldedSibling) {
  const std::string op = GetParam();
  load({official_instruction(0x00, "BRA", "0x50", "@P0"),
        official_instruction(0x10, op, (op == "YIELD" || op == "NOP") ? "" : "0x40"),
        official_instruction(0x20, "MOV", "R1,0x11"),
        official_instruction(0x30, "BRA", "0x50"),
        official_instruction(0x50, "WARPSYNC.ALL"),
        official_instruction(0x60, "ELECT", "P1,URZ,PT"),
        official_instruction(0x70, "EXIT")});
  finish();
  for (unsigned lane = 0; lane < 32; ++lane)
    EXPECT_EQ(state.read_predicate(lane, 1), lane == 0);
  EXPECT_TRUE(state.warp_sync_stack.empty());
  EXPECT_TRUE(state.yielded_paths.empty());
}

INSTANTIATE_TEST_SUITE_P(Handoffs, SassYieldWarpSyncTest,
                        ::testing::Values("YIELD", "NANOSLEEP", "NANOSLEEP.SYNCS"));

TEST_F(SassYieldTest, WarpSyncRestoresSuspendedArmLocalFrames) {
  load({official_instruction(0x00, "BSSY", "B0,0xb0"),
        official_instruction(0x10, "BRA", "0x70", "@P0"),
        official_instruction(0x20, "BSSY", "B1,0x60"),
        official_instruction(0x30, "YIELD"),
        official_instruction(0x40, "MOV", "R1,0x11"),
        official_instruction(0x50, "BSYNC", "B1"),
        official_instruction(0x60, "BRA", "0x80"),
        official_instruction(0x70, "MOV", "R1,0x22"),
        official_instruction(0x80, "WARPSYNC.ALL"),
        official_instruction(0x90, "ELECT", "P1,URZ,PT"),
        official_instruction(0xa0, "BSYNC", "B0"),
        official_instruction(0xb0, "EXIT")});
  for (unsigned i = 0; i < 4; ++i) step();
  ASSERT_EQ(state.pc, 0x70u);
  ASSERT_EQ(state.reconvergence_stack, (std::vector<unsigned>{0}));
  step();
  step();
  ASSERT_EQ(state.pc, 0x40u);
  EXPECT_EQ(state.reconvergence_stack, (std::vector<unsigned>{0, 1}));
  EXPECT_EQ(state.reconvergence[1].participating_mask, 0xffffu);
  finish();
  for (unsigned lane = 0; lane < 32; ++lane) {
    EXPECT_EQ(state.read_register(lane, 1), lane < 16 ? 0x11u : 0x22u);
    EXPECT_EQ(state.read_predicate(lane, 1), lane == 0);
  }
  EXPECT_TRUE(state.reconvergence_stack.empty());
  EXPECT_TRUE(state.independent_paths.empty());
  EXPECT_TRUE(state.yielded_paths.empty());
}

class SassPathContextTest : public SassYieldTest,
                            public ::testing::WithParamInterface<std::tuple<architecture, std::string>> {
 protected:
  instruction hint(uint64_t pc) {
    const auto &op = std::get<1>(GetParam());
    return official_instruction(pc, op, (op == "YIELD" || op == "NOP") ? "" : "0x40");
  }
  void check_election() {
    finish();
    for (unsigned lane = 0; lane < 32; ++lane)
      EXPECT_EQ(state.read_predicate(lane, 2), lane == 0) << lane;
    EXPECT_TRUE(state.reconvergence_stack.empty());
    EXPECT_TRUE(state.warp_sync_stack.empty());
    EXPECT_TRUE(state.yielded_paths.empty());
    EXPECT_TRUE(state.independent_paths.empty());
    EXPECT_TRUE(state.warp_sync_waiting.empty());
  }
  void check_surviving_election(uint64_t pc, uint32_t survivors,
                                unsigned leader) {
    unsigned elections = 0;
    bool exited = false;
    for (unsigned n = 0; n < 128; ++n) {
      if (state.pc == pc) {
        ++elections;
        EXPECT_EQ(state.active_mask, survivors);
      }
      auto result = step();
      ASSERT_TRUE(result.status == step_status::kAdvanced ||
                  result.status == step_status::kExited) << result.detail;
      if ((exited = result.status == step_status::kExited)) break;
    }
    EXPECT_TRUE(exited);
    EXPECT_EQ(elections, 1u);
    for (unsigned lane = 0; lane < 32; ++lane)
      EXPECT_EQ(state.read_predicate(lane, 2), lane == leader) << lane;
    EXPECT_EQ(state.active_mask, 0u);
    EXPECT_TRUE(state.reconvergence_stack.empty());
    EXPECT_TRUE(state.warp_sync_stack.empty());
    EXPECT_TRUE(state.yielded_paths.empty());
    EXPECT_TRUE(state.independent_paths.empty());
    EXPECT_TRUE(state.warp_sync_waiting.empty());
  }
};

TEST_P(SassPathContextTest, EarlyExitRestoresWarpSyncSiblingLocalBssy) {
  load({official_instruction(0x00, "BSSY", "B0,0x90"),
        official_instruction(0x10, "BRA", "0x40", "@P0"),
        hint(0x20), official_instruction(0x30, "EXIT"),
        official_instruction(0x40, "BSSY", "B1,0x80"),
        official_instruction(0x50, "WARPSYNC.ALL"),
        official_instruction(0x60, "ELECT", "P2,URZ,PT"),
        official_instruction(0x70, "BSYNC", "B1"),
        official_instruction(0x80, "BSYNC", "B0"),
        official_instruction(0x90, "EXIT")}, std::get<0>(GetParam()));
  check_surviving_election(0x60, 0xffff0000u, 16);
}

TEST_P(SassPathContextTest, EarlyExitRestoresNestedWarpSyncSiblingLocalBssy) {
  load({official_instruction(0x00, "BSSY", "B0,0xb0"),
        official_instruction(0x10, "BRA", "0x40", "@P0"),
        hint(0x20), official_instruction(0x30, "EXIT"),
        official_instruction(0x40, "BSSY", "B1,0xa0"),
        official_instruction(0x50, "BSSY", "B2,0x90"),
        official_instruction(0x60, "WARPSYNC.ALL"),
        official_instruction(0x70, "ELECT", "P2,URZ,PT"),
        official_instruction(0x80, "BSYNC", "B2"),
        official_instruction(0x90, "BSYNC", "B1"),
        official_instruction(0xa0, "BSYNC", "B0"),
        official_instruction(0xb0, "EXIT")}, std::get<0>(GetParam()));
  check_surviving_election(0x70, 0xffff0000u, 16);
}

TEST_P(SassPathContextTest, EarlyExitPreservesLowerHalfWarpSyncSibling) {
  load({official_instruction(0x00, "BSSY", "B0,0x90"),
        official_instruction(0x10, "BRA", "0x40", "@P0"),
        hint(0x20), official_instruction(0x30, "EXIT"),
        official_instruction(0x40, "BSSY", "B1,0x80"),
        official_instruction(0x50, "WARPSYNC.ALL"),
        official_instruction(0x60, "ELECT", "P2,URZ,PT"),
        official_instruction(0x70, "BSYNC", "B1"),
        official_instruction(0x80, "BSYNC", "B0"),
        official_instruction(0x90, "EXIT")}, std::get<0>(GetParam()));
  for (unsigned lane = 0; lane < 32; ++lane)
    state.write_predicate(lane, 0, lane < 16);
  check_surviving_election(0x60, 0xffffu, 0);
}

TEST_P(SassPathContextTest, WarpSyncIncludesYieldedRootOutsideLocalBssy) {
  load({official_instruction(0x00, "BRA", "0x30", "@P0"),
        hint(0x10), official_instruction(0x20, "BRA", "0x40"),
        official_instruction(0x30, "BSSY", "B0,0x80"),
        official_instruction(0x40, "WARPSYNC.ALL"),
        official_instruction(0x50, "ELECT", "P2,URZ,PT"),
        official_instruction(0x60, "EXIT", "", "@!P0"),
        official_instruction(0x70, "BSYNC", "B0"),
        official_instruction(0x80, "EXIT")}, std::get<0>(GetParam()));
  check_election();
}

TEST_P(SassPathContextTest, ImplicitWarpSyncDoesNotBorrowOuterYieldedLanes) {
  load({official_instruction(0x00, "BRA", "0x30", "@P0"),
        hint(0x10), official_instruction(0x20, "BRA", "0x60"),
        official_instruction(0x30, "BRA", "0x60", "@P1"),
        hint(0x40), official_instruction(0x50, "BRA", "0x60"),
        official_instruction(0x60, "WARPSYNC.ALL"),
        official_instruction(0x70, "ELECT", "P2,URZ,PT"),
        official_instruction(0x80, "EXIT")}, std::get<0>(GetParam()));
  for (unsigned lane = 0; lane < 32; ++lane)
    state.write_predicate(lane, 1, lane >= 24);
  check_election();
}

TEST_P(SassPathContextTest, IndependentArmsReuseLocalBarrierRegister) {
  load({official_instruction(0x00, "BRA", "0x60", "@P0"),
        official_instruction(0x10, "BSSY", "B0,0x50"),
        official_instruction(0x20, "WARPSYNC.ALL"),
        official_instruction(0x30, "ELECT", "P2,URZ,PT"),
        official_instruction(0x40, "BSYNC", "B0"),
        official_instruction(0x50, "EXIT"),
        official_instruction(0x60, "BSSY", "B0,0x90"),
        hint(0x70),
        official_instruction(0x80, "BSYNC", "B0"),
        official_instruction(0x90, "EXIT")}, std::get<0>(GetParam()));
  check_election();
}
INSTANTIATE_TEST_SUITE_P(Contexts, SassPathContextTest,
    ::testing::Combine(::testing::Values(architecture::kSm90, architecture::kSm120),
        ::testing::Values(std::string("NOP"), std::string("YIELD"), std::string("NANOSLEEP"),
                          std::string("NANOSLEEP.SYNCS"))));

}  // namespace
