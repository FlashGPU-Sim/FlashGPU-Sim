#include "../test_support.h"

#include "gpgpu-sim/flash/sass/runtime/launch_geometry.h"

using flash_gpgpu_sim::sass::cluster_broadcast_state;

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

  std::shared_ptr<cluster_broadcast_state> cluster =
      std::make_shared<cluster_broadcast_state>(1);

  ClcFixture() {
    memory.map(memory_space::kShared, 0x100, 0x100, true);
    context.cta = &cta;
    context.clc_cluster = cluster;
    context.clc_cluster_rank = 0;
    cluster->register_peer(0, &memory, &cta);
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
  // Singleton cluster: broadcast is local delivery, no peers.
  EXPECT_EQ(fixture.context.clc_effect.peer_deliveries, 0u);
  EXPECT_EQ(fixture.context.clc_effect.peers_expected, 0u);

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

// One CTA of a multi-CTA cluster: its own shared memory and mbarrier
// state, registered (or not) with the shared cluster broadcast state.
struct ClcPeer {
  mapped_functional_memory memory;
  cta_execution_state cta{1};
  ClcPeer() { memory.map(memory_space::kShared, 0x100, 0x100, true); }
  std::array<uint32_t, 4> response() {
    std::array<uint32_t, 4> words{};
    for (unsigned i = 0; i < 4; ++i)
      words[i] = memory.inspect<uint32_t>(memory_space::kShared,
                                          0x100 + i * sizeof(uint32_t));
    return words;
  }
};

// Issuer (rank 0) plus three peers, all resident, each with an
// initialized mbarrier expecting one arrival and 32 transaction
// bytes (two broadcasts).
struct ClcClusterFixture {
  std::shared_ptr<cluster_broadcast_state> cluster =
      std::make_shared<cluster_broadcast_state>(4);
  ClcPeer peers[4];
  frontend sass;
  warp_state state;
  execution_context context{&peers[0].memory};
  int claims = 0;
  std::vector<std::array<uint32_t, 3>> queue{{8, 0, 0}};

  explicit ClcClusterFixture(bool register_peers = true) {
    context.cta = &peers[0].cta;
    context.clc_cluster = cluster;
    context.clc_cluster_rank = 0;
    state.write_uniform_register(4, 0x100);
    state.write_uniform_register(5, 0x120);
    context.cluster_launch_control =
        [this](bool, std::array<uint32_t, 3> &first_ctaid) {
          ++claims;
          if (queue.empty()) return false;
          first_ctaid = queue.front();
          queue.erase(queue.begin());
          return true;
        };
    for (uint32_t rank = 0; rank < 4; ++rank) {
      if (rank == 0 || register_peers)
        cluster->register_peer(rank, &peers[rank].memory, &peers[rank].cta);
    }
    kernel image;
    image.name = "clc";
    image.arch = architecture::kSm120;
    image.instruction_bytes = 16;
    image.instructions = {
        official_instruction(0x00, "UGETNEXTWORKID.BROADCAST", "[UR4],[UR5]"),
        official_instruction(0x10, "UGETNEXTWORKID.BROADCAST", "[UR4],[UR5]"),
        official_instruction(0x20, "EXIT"),
    };
    sass.add_kernel(std::move(image));
    register_sm120_functional_semantics(sass);
  }

  void init_mbarriers(uint64_t expected_bytes) {
    for (auto &peer : peers) {
      ASSERT_TRUE(peer.cta.initialize_mbarrier(0x120, 1));
      ASSERT_TRUE(peer.cta.arrive_mbarrier(0x120, 1, expected_bytes));
    }
  }
};

TEST(SassClusterLaunchControlTest, BroadcastReplicatesToResidentPeers) {
  ClcClusterFixture fixture;
  fixture.init_mbarriers(32);

  step_result result =
      fixture.sass.step("clc", fixture.state, fixture.context);
  ASSERT_EQ(result.status, step_status::kAdvanced) << result.detail;
  EXPECT_EQ(fixture.context.clc_effect.peer_deliveries, 3u);
  EXPECT_EQ(fixture.context.clc_effect.peers_expected, 3u);
  for (auto &peer : fixture.peers) {
    EXPECT_EQ(peer.response(), (std::array<uint32_t, 4>{8, 0, 1, 0}));
    EXPECT_EQ(peer.cta.mbarrier_pending_transaction_bytes(0x120), 16u);
    EXPECT_EQ(peer.cta.mbarrier_phase(0x120), 0u);
  }

  // Decline also broadcasts: every peer observes canceled=0 and its
  // mbarrier phase completes.
  result = fixture.sass.step("clc", fixture.state, fixture.context);
  ASSERT_EQ(result.status, step_status::kAdvanced) << result.detail;
  EXPECT_FALSE(fixture.context.clc_effect.canceled);
  for (auto &peer : fixture.peers) {
    EXPECT_EQ(peer.response(), (std::array<uint32_t, 4>{0, 0, 0, 0}));
    EXPECT_EQ(peer.cta.mbarrier_pending_transaction_bytes(0x120), 0u);
    EXPECT_EQ(peer.cta.mbarrier_phase(0x120), 1u);
  }
  EXPECT_EQ(fixture.claims, 2);
}

TEST(SassClusterLaunchControlTest, BroadcastQueuesForAbsentPeers) {
  // Sequential functional execution: peers have not started yet when
  // rank 0 broadcasts.  Copies queue and apply at registration,
  // before the peer executes anything.
  ClcClusterFixture fixture(/*register_peers=*/false);
  ASSERT_TRUE(fixture.peers[0].cta.initialize_mbarrier(0x120, 1));
  ASSERT_TRUE(fixture.peers[0].cta.arrive_mbarrier(0x120, 1, 16));

  const step_result result =
      fixture.sass.step("clc", fixture.state, fixture.context);
  ASSERT_EQ(result.status, step_status::kAdvanced) << result.detail;
  EXPECT_EQ(fixture.context.clc_effect.peer_deliveries, 3u);

  for (uint32_t rank = 1; rank < 4; ++rank) {
    ClcPeer &peer = fixture.peers[rank];
    EXPECT_EQ(peer.response(), (std::array<uint32_t, 4>{0, 0, 0, 0}));
    ASSERT_TRUE(fixture.cluster->register_peer(rank, &peer.memory, &peer.cta));
    EXPECT_EQ(peer.response(), (std::array<uint32_t, 4>{8, 0, 1, 0}));
    // Completion arrived before mbarrier init: retained, then matched
    // by the peer's arrive.expect_tx.
    EXPECT_EQ(peer.cta.mbarrier_retained_early_bytes(0x120), 16u);
    ASSERT_TRUE(peer.cta.initialize_mbarrier(0x120, 1));
    EXPECT_EQ(peer.cta.mbarrier_retained_early_bytes(0x120), 0u);
    ASSERT_TRUE(peer.cta.arrive_mbarrier(0x120, 1, 16));
    EXPECT_EQ(peer.cta.mbarrier_pending_transaction_bytes(0x120), 0u);
    EXPECT_EQ(peer.cta.mbarrier_phase(0x120), 1u);
  }
}

TEST(SassClusterLaunchControlTest, BroadcastRetainsEarlyPeerCompletion) {
  // Resident peer that has not executed mbarrier initialization yet.
  ClcClusterFixture fixture;
  ASSERT_TRUE(fixture.peers[0].cta.initialize_mbarrier(0x120, 1));
  ASSERT_TRUE(fixture.peers[0].cta.arrive_mbarrier(0x120, 1, 16));
  for (uint32_t rank = 1; rank < 3; ++rank) {
    ASSERT_TRUE(fixture.peers[rank].cta.initialize_mbarrier(0x120, 1));
    ASSERT_TRUE(fixture.peers[rank].cta.arrive_mbarrier(0x120, 1, 16));
  }
  // Rank 3 has not executed its mbarrier initialization yet.
  const step_result result =
      fixture.sass.step("clc", fixture.state, fixture.context);
  ASSERT_EQ(result.status, step_status::kAdvanced) << result.detail;
  EXPECT_EQ(fixture.peers[3].response(),
            (std::array<uint32_t, 4>{8, 0, 1, 0}));
  EXPECT_EQ(fixture.peers[3].cta.mbarrier_retained_early_bytes(0x120), 16u);
  ASSERT_TRUE(fixture.peers[3].cta.initialize_mbarrier(0x120, 1));
  ASSERT_TRUE(fixture.peers[3].cta.arrive_mbarrier(0x120, 1, 16));
  EXPECT_EQ(fixture.peers[3].cta.mbarrier_phase(0x120), 1u);

  // Retained bytes also accumulate across multiple early completions.
  cta_execution_state fresh{1};
  ASSERT_TRUE(fresh.complete_mbarrier_transaction_early(0x120, 16));
  ASSERT_TRUE(fresh.complete_mbarrier_transaction_early(0x120, 16));
  EXPECT_EQ(fresh.mbarrier_retained_early_bytes(0x120), 32u);
  ASSERT_TRUE(fresh.initialize_mbarrier(0x120, 1));
  ASSERT_TRUE(fresh.arrive_mbarrier(0x120, 1, 32));
  EXPECT_EQ(fresh.mbarrier_phase(0x120), 1u);
  EXPECT_FALSE(fresh.complete_mbarrier_transaction_early(0x120, 0));
}

TEST(SassClusterLaunchControlTest, BroadcastFailsClosedWithDepartedPeer) {
  ClcClusterFixture fixture;
  fixture.init_mbarriers(16);
  ASSERT_TRUE(fixture.cluster->unregister_peer(
      2, &fixture.peers[2].memory, &fixture.peers[2].cta));
  const step_result result =
      fixture.sass.step("clc", fixture.state, fixture.context);
  EXPECT_EQ(result.status, step_status::kUnsupported);
  // No claim was consumed and no copy was delivered anywhere.
  EXPECT_EQ(fixture.claims, 0);
  for (auto &peer : fixture.peers)
    EXPECT_EQ(peer.response(), (std::array<uint32_t, 4>{0, 0, 0, 0}));
}

TEST(SassClusterLaunchControlTest, BroadcastFailsClosedWithoutPeerSet) {
  ClcClusterFixture fixture;
  fixture.init_mbarriers(16);
  fixture.context.clc_cluster = nullptr;
  const step_result result =
      fixture.sass.step("clc", fixture.state, fixture.context);
  EXPECT_EQ(result.status, step_status::kUnsupported);
  EXPECT_EQ(fixture.claims, 0);
}

TEST(SassClusterLaunchControlTest, RejectsResponseOverlappingMbarrier) {
  ClcFixture fixture;
  fixture.state.write_uniform_register(5, 0x108);
  ASSERT_TRUE(fixture.cta.initialize_mbarrier(0x108, 1));
  const step_result result =
      fixture.sass.step("clc", fixture.state, fixture.context);
  EXPECT_EQ(result.status, step_status::kUnsupported);
  EXPECT_EQ(fixture.claims, 0);
}

TEST(SassClusterLaunchControlTest, GuardedOffBroadcastClaimsNothing) {
  ClcClusterFixture fixture;
  fixture.init_mbarriers(16);
  kernel image;
  image.name = "clc_guarded";
  image.arch = architecture::kSm120;
  image.instruction_bytes = 16;
  image.instructions = {
      official_instruction(0x00, "UGETNEXTWORKID.BROADCAST", "[UR4],[UR5]",
                           "@P0"),
      official_instruction(0x10, "EXIT"),
  };
  fixture.sass.add_kernel(std::move(image));
  // P0 is false for every lane and the addresses are misaligned:
  // guarded-off execution must neither claim nor validate.
  fixture.state.write_uniform_register(4, 0x104);
  const step_result result =
      fixture.sass.step("clc_guarded", fixture.state, fixture.context);
  ASSERT_EQ(result.status, step_status::kAdvanced) << result.detail;
  EXPECT_EQ(fixture.claims, 0);
  EXPECT_FALSE(fixture.context.clc_effect.valid);
}

TEST(SassClusterLaunchControlTest, ClusterGeometryAndRegistry) {
  using flash_gpgpu_sim::sass::runtime_detail::acquire_cluster_broadcast_state;
  using flash_gpgpu_sim::sass::runtime_detail::cluster_geometry_for;
  const auto geometry = cluster_geometry_for({5, 3, 1}, {2, 2, 1}, true);
  EXPECT_EQ(geometry.origin, (std::array<uint32_t, 3>{4, 2, 1}));
  EXPECT_EQ(geometry.rank, 3u);
  EXPECT_EQ(geometry.size, 4u);
  const auto single = cluster_geometry_for({5, 3, 1}, {2, 2, 1}, false);
  EXPECT_EQ(single.origin, (std::array<uint32_t, 3>{5, 3, 1}));
  EXPECT_EQ(single.rank, 0u);
  EXPECT_EQ(single.size, 1u);
  EXPECT_EQ(cluster_geometry_for({0, 0, 0}, {0xffffffffu, 2, 1}, true).size,
            0u);

  // Registry returns the same state for the same launch/cluster and
  // rejects a conflicting cluster size.
  const auto first = acquire_cluster_broadcast_state(0xC1C0, {4, 2, 1}, 4);
  const auto again = acquire_cluster_broadcast_state(0xC1C0, {4, 2, 1}, 4);
  EXPECT_EQ(first, again);
  EXPECT_EQ(acquire_cluster_broadcast_state(0xC1C0, {4, 2, 1}, 2), nullptr);
  EXPECT_NE(acquire_cluster_broadcast_state(0xC1C1, {4, 2, 1}, 4), first);
}

TEST(SassClusterLaunchControlTest, PeerRegistrationValidation) {
  cluster_broadcast_state cluster(2);
  ClcPeer peer;
  EXPECT_FALSE(cluster.register_peer(2, &peer.memory, &peer.cta));
  EXPECT_FALSE(cluster.register_peer(0, nullptr, &peer.cta));
  ASSERT_TRUE(cluster.register_peer(0, &peer.memory, &peer.cta));
  EXPECT_FALSE(cluster.register_peer(0, &peer.memory, &peer.cta));
  ClcPeer other;
  EXPECT_FALSE(cluster.unregister_peer(0, &other.memory, &other.cta));
  EXPECT_TRUE(cluster.can_broadcast(0, &peer.memory, &peer.cta));
  EXPECT_FALSE(cluster.can_broadcast(0, &other.memory, &other.cta));
  EXPECT_FALSE(cluster.complete());
  ASSERT_TRUE(cluster.unregister_peer(0, &peer.memory, &peer.cta));
  EXPECT_FALSE(cluster.can_broadcast(0, &peer.memory, &peer.cta));
}


}  // namespace
