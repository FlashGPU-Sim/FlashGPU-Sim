#include "../test_support.h"

namespace {

// UGETNEXTWORKID.SELFCAST/.BROADCAST is the SASS form of PTX
// clusterlaunchcontrol.try_cancel.  The response layout is the one the
// ptxas query_cancel lowering reads: word0=x, word1=(z<<16)|(y&0xffff),
// word2 bit0=canceled, word3=0, completed with a 16-byte mbarrier
// complete-tx.
struct ClcFixture {
  mapped_functional_memory memory;
  cta_execution_state cta{1};
  frontend sass;
  warp_state state;
  execution_context context{&memory};
  int claims = 0;
  bool last_broadcast = false;
  std::vector<std::array<uint32_t, 3>> queue{{5, 2, 1}, {6, 2, 1}};

  ClcFixture() {
    memory.map(memory_space::kShared, 0x100, 0x100, true);
    context.cta = &cta;
    // Response at 0x100, mbarrier at 0x120.
    state.write_uniform_register(4, 0x100);
    state.write_uniform_register(5, 0x120);
    context.cluster_launch_control =
        [this](bool broadcast, std::array<uint32_t, 3> &first_ctaid) {
          ++claims;
          last_broadcast = broadcast;
          if (queue.empty()) return false;
          first_ctaid = queue.front();
          queue.erase(queue.begin());
          return true;
        };
    kernel image;
    image.name = "clc";
    image.arch = architecture::kSm120;
    image.instruction_bytes = 16;
    image.instructions = {
        official_instruction(0x00, "UGETNEXTWORKID.SELFCAST", "[UR4],[UR5]"),
        official_instruction(0x10, "UGETNEXTWORKID.BROADCAST", "[UR4],[UR5]"),
        official_instruction(0x20, "UGETNEXTWORKID.SELFCAST", "[UR4],[UR5]"),
        official_instruction(0x30, "EXIT"),
    };
    sass.add_kernel(std::move(image));
    register_sm120_functional_semantics(sass);
  }

  std::array<uint32_t, 4> response() {
    std::array<uint32_t, 4> words{};
    for (unsigned i = 0; i < 4; ++i)
      words[i] = memory.inspect<uint32_t>(memory_space::kShared,
                                          0x100 + i * sizeof(uint32_t));
    return words;
  }
};

TEST(SassClusterLaunchControlTest, ClaimDeclineAndMbarrierCompletion) {
  ClcFixture fixture;
  ASSERT_TRUE(fixture.cta.initialize_mbarrier(0x120, 1));
  // One arrival plus 48 expected transaction bytes (three claims).
  ASSERT_TRUE(fixture.cta.arrive_mbarrier(0x120, 1, 48));

  step_result result = fixture.sass.step("clc", fixture.state, fixture.context);
  ASSERT_EQ(result.status, step_status::kAdvanced) << result.detail;
  EXPECT_EQ(fixture.response(), (std::array<uint32_t, 4>{5, (1u << 16) | 2u, 1, 0}));
  EXPECT_FALSE(fixture.last_broadcast);
  EXPECT_TRUE(fixture.context.clc_effect.valid);
  EXPECT_TRUE(fixture.context.clc_effect.canceled);
  EXPECT_EQ(fixture.context.mbarrier_effects[0].count, 16u);
  EXPECT_EQ(fixture.cta.mbarrier_pending_transaction_bytes(0x120), 32u);

  result = fixture.sass.step("clc", fixture.state, fixture.context);
  ASSERT_EQ(result.status, step_status::kAdvanced) << result.detail;
  EXPECT_EQ(fixture.response(), (std::array<uint32_t, 4>{6, (1u << 16) | 2u, 1, 0}));
  EXPECT_TRUE(fixture.last_broadcast);
  EXPECT_TRUE(fixture.context.clc_effect.broadcast);

  // Queue exhausted: decline writes canceled=0 and still completes 16B.
  result = fixture.sass.step("clc", fixture.state, fixture.context);
  ASSERT_EQ(result.status, step_status::kAdvanced) << result.detail;
  EXPECT_EQ(fixture.response(), (std::array<uint32_t, 4>{0, 0, 0, 0}));
  EXPECT_FALSE(fixture.context.clc_effect.canceled);
  EXPECT_EQ(fixture.claims, 3);
  EXPECT_EQ(fixture.cta.mbarrier_pending_transaction_bytes(0x120), 0u);
  EXPECT_EQ(fixture.cta.mbarrier_phase(0x120), 1u);
}

TEST(SassClusterLaunchControlTest, FailsClosedWithoutLaunchCursor) {
  ClcFixture fixture;
  fixture.context.cluster_launch_control = nullptr;
  ASSERT_TRUE(fixture.cta.initialize_mbarrier(0x120, 1));
  const step_result result =
      fixture.sass.step("clc", fixture.state, fixture.context);
  EXPECT_EQ(result.status, step_status::kUnsupported);
  EXPECT_EQ(fixture.claims, 0);
}

TEST(SassClusterLaunchControlTest, RejectsMisalignedResponse) {
  ClcFixture fixture;
  fixture.state.write_uniform_register(4, 0x104);
  ASSERT_TRUE(fixture.cta.initialize_mbarrier(0x120, 1));
  const step_result result =
      fixture.sass.step("clc", fixture.state, fixture.context);
  EXPECT_EQ(result.status, step_status::kUnsupported);
  EXPECT_EQ(fixture.claims, 0);
}

TEST(SassClusterLaunchControlTest, Sm90FailsClosed) {
  // CLC requires sm_100+; the SM90 semantics set must not register it.
  kernel image;
  image.name = "clc";
  image.arch = architecture::kSm90;
  image.instruction_bytes = 16;
  image.instructions = {
      official_instruction(0x00, "UGETNEXTWORKID.SELFCAST", "[UR4],[UR5]"),
      official_instruction(0x10, "EXIT"),
  };
  frontend sass;
  sass.add_kernel(std::move(image));
  register_sm90_functional_semantics(sass);
  mapped_functional_memory memory;
  memory.map(memory_space::kShared, 0x100, 0x100, true);
  warp_state state;
  state.write_uniform_register(4, 0x100);
  state.write_uniform_register(5, 0x120);
  execution_context context{&memory};
  const step_result result = sass.step("clc", state, context);
  EXPECT_EQ(result.status, step_status::kUnsupported);
}

TEST(SassClusterLaunchControlTest, TimingProjectionIsMbarrierCompleteTx) {
  for (const char *opcode :
       {"UGETNEXTWORKID.SELFCAST", "UGETNEXTWORKID.BROADCAST"}) {
    const timing_instruction projected(
        official_instruction(0, opcode, "[UR4],[UR5]"));
    EXPECT_EQ(projected.op, MBARRIER_OP) << opcode;
    EXPECT_EQ(projected.get_mbarrier_static_info().operation,
              inst_t::mbarrier_static_info_t::MBARRIER_COMPLETE_TX)
        << opcode;
    EXPECT_EQ(projected.data_size, 16u) << opcode;
    // Both address operands are sources; there is no register destination.
    EXPECT_EQ(projected.outcount, 0u) << opcode;
    EXPECT_EQ(projected.incount, 2u) << opcode;
  }
}

}  // namespace
