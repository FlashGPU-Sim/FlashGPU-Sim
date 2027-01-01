#include "../test_support.h"
#include "gpgpu-sim/flash/sass/functional/tmem.h"
#include "gpgpu-sim/flash/sass/tcgen_owner.h"
namespace {
using flash_gpgpu_sim::sass::functional_cluster_state;
using flash_gpgpu_sim::sass::functional_tcgen_state;

struct PairFixture {
  mapped_functional_memory memory[4];
  cta_execution_state cta[4] = {cta_execution_state(4), cta_execution_state(4),
                                cta_execution_state(4), cta_execution_state(4)};
  functional_cluster_state cluster;
  execution_context context;
  frontend sass;
  warp_state state;
  PairFixture(const char *op, const char *operands, unsigned rank = 0) {
    kernel image;
    image.name = "pair";
    image.arch = architecture::kSm100;
    image.instruction_bytes = 16;
    image.instructions = {official_instruction(0, op, operands)};
    sass.add_kernel(std::move(image));
    register_sm100_functional_semantics(sass);
    for (unsigned i = 0; i < 4; ++i) {
      memory[i].map(memory_space::kShared, 0, 8192, true);
      cta[i].tcgen = std::make_shared<functional_tcgen_state>();
      cluster.ctas.push_back(&cta[i]);
      cluster.memories.push_back(&memory[i]);
    }
    context.cta = &cta[rank];
    context.memory = &memory[rank];
    context.cluster = &cluster;
    context.cga_cta_id = rank;
    state.active_mask = 1;
  }
  step_result run() { return sass.step("pair", state, context); }
};
TEST(Tcgen05PairAdapter, AllocationUsesIntersectionOfPeerFreeBlocks) {
  PairFixture f("UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN", "UP0, UR0, UR1", 2);
  f.cta[2].tcgen->allocated = 1;
  f.cta[3].tcgen->allocated = 2;
  f.state.write_uniform_register(1, 1);
  ASSERT_EQ(f.run().status, step_status::kAdvanced);
  EXPECT_TRUE(f.state.read_uniform_predicate(0));
  EXPECT_EQ(f.state.read_uniform_register(0), 2u);
  EXPECT_EQ(f.cta[2].tcgen->allocated, 5u);
  EXPECT_EQ(f.cta[3].tcgen->allocated, 6u);
  EXPECT_EQ(f.cta[0].tcgen->allocated, 0u);
}
TEST(Tcgen05PairAdapter, OddRankCannotPhysicallyAllocatePair) {
  PairFixture f("UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN", "UP0, UR0, UR1", 1);
  f.state.write_uniform_register(1, 1);
  EXPECT_EQ(f.run().status, step_status::kUnsupported);
  EXPECT_EQ(f.cta[0].tcgen->allocated, 0u);
  EXPECT_EQ(f.cta[1].tcgen->allocated, 0u);
}
TEST(Tcgen05PairAdapter, MulticastCommitTargetsOnlySelectedRanks) {
  PairFixture f("UTCBAR.2CTA.MULTICAST", "[UR0], URZ, UR1", 2);
  for (auto &cta : f.cta) ASSERT_TRUE(cta.initialize_mbarrier(128, 1));
  f.state.write_uniform_register(0, (2u << 24) | 128);
  f.state.write_uniform_register(1, 0xa);
  ASSERT_EQ(f.run().status, step_status::kAdvanced);
  for (unsigned rank = 0; rank < 4; ++rank)
    EXPECT_EQ(f.cta[rank].mbarrier_phase(128), rank & 1u);
  EXPECT_EQ(f.context.mbarrier_effects[0].multicast_mask, 0xau);
  EXPECT_EQ(f.context.mbarrier_effects[0].address, (2u << 24) | 128);
}
TEST(Tcgen05PairAdapter, ClusterStoreCompletesPeerAndPreservesPayloadWidth) {
  for (unsigned words : {1u, 2u, 4u}) {
    PairFixture f(words == 1   ? "STAS"
                  : words == 2 ? "STAS.64"
                               : "STAS.128",
                  "[R0.64], R8");
    ASSERT_TRUE(f.cta[1].initialize_mbarrier(128, 1));
    ASSERT_TRUE(f.cta[1].arrive_mbarrier(128, 1, words * 4));
    f.state.write_register(0, 0, (1u << 24) | 256);
    f.state.write_register(0, 1, (1u << 24) | 128);
    for (unsigned i = 0; i < words; ++i)
      f.state.write_register(0, 8 + i, 31 + i);
    ASSERT_EQ(f.run().status, step_status::kAdvanced);
    for (unsigned i = 0; i < words; ++i)
      EXPECT_EQ(
          f.memory[1].inspect<uint32_t>(memory_space::kShared, 256 + i * 4),
          31 + i);
    EXPECT_EQ(f.cta[1].mbarrier_phase(128), 1u);
    EXPECT_EQ(f.context.mbarrier_effects[0].address, (1u << 24) | 128);
    EXPECT_EQ(f.context.mbarrier_effects[0].count, words * 4);
  }
}
TEST(Tcgen05PairAdapter, RemoteArrivalUsesLocalStorageAndTaggedTimingTarget) {
  PairFixture f("SYNCS.ARRIVE.TRANS64.RED", "RZ[R0], R1");
  ASSERT_TRUE(f.cta[1].initialize_mbarrier(128, 1));
  f.state.write_register(0, 0, (1u << 24) | 128);
  f.state.write_register(0, 1, 16);
  ASSERT_EQ(f.run().status, step_status::kAdvanced);
  EXPECT_EQ(f.cta[1].mbarrier_pending_transaction_bytes(128), 16u);
  EXPECT_EQ(f.cta[1].mbarrier_pending_arrivals(128), 0u);
  EXPECT_FALSE(f.cta[0].mbarrier_initialized(128));
  EXPECT_EQ(f.context.cta, &f.cta[0]);
  EXPECT_EQ(f.context.cga_cta_id, 0u);
  EXPECT_EQ(f.context.mbarrier_effects[0].address, (1u << 24) | 128);
  EXPECT_EQ(f.context.mbarrier_effects[0].count, 16u);
}
TEST(Tcgen05PairAdapter, InvalidCommitOwnerDoesNotArrive) {
  PairFixture f("UTCBAR", "[UR0], URZ");
  ASSERT_TRUE(f.cta[0].initialize_mbarrier(128, 1));
  f.state.write_uniform_register(0, (255u << 24) | 128);
  EXPECT_EQ(f.run().status, step_status::kUnsupported);
  EXPECT_EQ(f.cta[0].mbarrier_pending_arrivals(128), 1u);
}
TEST(Tcgen05PairAdapter,
     RemoteUnicastSignalsOnlyTargetAndPreservesTimingRoute) {
  for (unsigned issuer : {0u, 1u, 2u, 3u}) {
    PairFixture f("UTCBAR", "[UR0], URZ", issuer);
    for (auto &cta : f.cta) ASSERT_TRUE(cta.initialize_mbarrier(128, 1));
    const unsigned target = issuer ^ 1u;
    f.state.write_uniform_register(0, (target << 24) | 128);
    ASSERT_EQ(f.run().status, step_status::kAdvanced);
    for (unsigned i = 0; i < 4; ++i)
      EXPECT_EQ(f.cta[i].mbarrier_phase(128), i == target ? 1u : 0u);
    EXPECT_EQ(f.context.mbarrier_effects[0].multicast_mask, 1u << target);
  }
}
TEST(Tcgen05PairAdapter,
     ShiftTouchesOnlyItsPairedCtasAndKeepsRegionBoundaries) {
  PairFixture f("UTCSHIFT.2CTA.DOWN", "tmem[UR0]", 3);
  f.state.write_uniform_register(0, 64u << 16);
  for (unsigned cta = 0; cta < 4; ++cta) {
    f.cta[cta].tcgen->allocated = 1;
    std::vector<uint32_t> values(128 * 8);
    for (unsigned i = 0; i < values.size(); ++i) values[i] = cta * 10000 + i;
    f.cta[cta].tcgen->memory.write_matrix_words({0, 0}, 0, values, 128, 8);
  }
  ASSERT_EQ(f.run().status, step_status::kAdvanced);
  for (unsigned cta = 0; cta < 4; ++cta) {
    const auto values =
        f.cta[cta].tcgen->memory.read_matrix_words({0, 0}, 0, 128, 8);
    for (unsigned row = 0; row < 128; ++row)
      for (unsigned col = 0; col < 8; ++col) {
        const unsigned src = cta >= 2 && row % 32 < 31 ? row + 1 : row;
        EXPECT_EQ(values[row * 8 + col], cta * 10000 + src * 8 + col);
      }
  }
}
TEST(Tcgen05PairAdapter, InvalidPeerShiftDoesNotModifyFirstTarget) {
  PairFixture f("UTCSHIFT.2CTA.DOWN", "tmem[UR0]");
  f.cta[0].tcgen->allocated = 1;
  std::vector<uint32_t> image(32 * 8, 7);
  f.cta[0].tcgen->memory.write_matrix_words({0, 0}, 0, image, 32, 8);
  EXPECT_EQ(f.run().status, step_status::kUnsupported);
  EXPECT_EQ(f.cta[0].tcgen->memory.read_matrix_words({0, 0}, 0, 32, 8), image);
}

TEST(Tcgen05PairAdapter, OverCompletingWarpDoesNotPartiallyStore) {
  PairFixture f("STAS", "[R0.64], R8");
  ASSERT_TRUE(f.cta[1].initialize_mbarrier(128, 1));
  ASSERT_TRUE(f.cta[1].arrive_mbarrier(128, 1, 4));
  f.state.active_mask = 3;
  for (unsigned lane = 0; lane < 2; ++lane) {
    f.state.write_register(lane, 0, (1u << 24) | (256 + lane * 4));
    f.state.write_register(lane, 1, (1u << 24) | 128);
    f.state.write_register(lane, 8, 42);
  }
  EXPECT_EQ(f.run().status, step_status::kUnsupported);
  EXPECT_EQ(f.memory[1].inspect<uint32_t>(memory_space::kShared, 256), 0u);
  EXPECT_EQ(f.cta[1].mbarrier_pending_transaction_bytes(128), 4u);
  EXPECT_FALSE(f.context.mbarrier_effects[0].valid);
}
TEST(Tcgen05PairAdapter, ClusterStoreProjectsAllPayloadDependencies) {
  for (unsigned words : {1u, 2u, 4u}) {
    const timing_instruction inst(official_instruction(0,
                                                       words == 1 ? "STAS"
                                                       : words == 2
                                                           ? "STAS.64"
                                                           : "STAS.128",
                                                       "[R0.64], R8"));
    EXPECT_EQ(inst.outcount, 0u);
    std::vector<int> expected{1, 2};
    for (unsigned i = 0; i < words; ++i) expected.push_back(9 + i);
    EXPECT_EQ(
        std::vector<int>(inst.arch_reg.src, inst.arch_reg.src + inst.incount),
        expected);
    EXPECT_TRUE(inst.get_mbarrier_static_info().per_lane_complete_tx);
  }
}
}  // namespace

TEST(Tcgen05PairAdapter, MmaRejectsTruncatedMaskAndReservedWsDescriptor) {
  for (const char *op : {"UTCHMMA", "UTCHMMA.2CTA", "UTCHMMA.WS"}) {
    const auto mask =
        std::to_string(flash_gpgpu_sim::sass::kZeroUniformRegister - 1);
    const auto operands =
        "gdesc[UR0],gdesc[UR2],tmem[UR4],tmem[UR5],idesc[UR6],UR" + mask +
        ",!UP0";
    PairFixture f(op, operands.c_str());
    auto result = f.run();
    EXPECT_EQ(result.status, step_status::kUnsupported);
    EXPECT_NE(result.detail.find("invalid MMA mask register group"),
              std::string::npos);
  }
  PairFixture f(
      "UTCHMMA.WS",
      "gdesc[UR0],gdesc[UR2],tmem[UR4],tmem[UR5],idesc[UR6],UR12,!UP0");
  f.state.write_uniform_register(6, (4u << 24) | (8u << 17) | 0x10);
  f.state.write_uniform_register(13,
                                 1u << 4);  // Descriptor bit 36 is reserved.
  auto result = f.run();
  EXPECT_EQ(result.status, step_status::kUnsupported);
  EXPECT_NE(result.detail.find("invalid WS B zero-column descriptor"),
            std::string::npos);
}

TEST(Tcgen05PairAdapter, MmaRejectsAbsoluteLeadingAddressBeforeWritingAccumulator) {
  for (unsigned kind = 0; kind < 4; ++kind) {
    PairFixture f(
        kind < 2    ? "UTCHMMA"
        : kind == 2 ? "UTCQMMA"
                    : "UTCOMMA",
        kind < 2 ? "gdesc[UR0],gdesc[UR2],tmem[UR4],tmem[UR5],idesc[UR6],UP0"
                 : "gdesc[UR0],gdesc[UR2],tmem[UR4],tmem[UR5],idesc[UR6],tmem["
                   "UR8],UP0");
    f.cta[0].tcgen->allocated = 0xffff;
    const uint64_t ad = (6ull << 61) | (1ull << 52) | (1ull << 46) |
                        (16ull << 32) | (1ull << 16) | 8;
    const uint64_t bd = (1ull << 46) | (16ull << 32) | (8ull << 16) | 256;
    f.state.write_uniform_register(0, static_cast<uint32_t>(ad));
    f.state.write_uniform_register(1, ad >> 32);
    f.state.write_uniform_register(2, static_cast<uint32_t>(bd));
    f.state.write_uniform_register(3, bd >> 32);
    uint32_t idesc = (8u << 24) | (2u << 17) | 0x10;
    if (kind == 1) idesc |= (2u << 7) | (2u << 10);
    if (kind >= 2) idesc = (1u << 27) | (1u << 23) | (2u << 17);
    if (kind == 3) idesc |= (1u << 7) | (1u << 10);
    f.state.write_uniform_register(6, idesc);
    f.state.write_uniform_register(8, 64);
    f.state.write_uniform_register(9, 68);
    f.cta[0].tcgen->memory.write_words({0, 0}, 0, {0x12345678});
    EXPECT_EQ(f.run().status, step_status::kUnsupported) << kind;
    EXPECT_EQ(f.cta[0].tcgen->memory.read_words({0, 0}, 0, 1)[0], 0x12345678u);
    EXPECT_EQ(f.state.pc, 0u);
    EXPECT_FALSE(f.context.tcgen_mma_effect.valid);
  }
}

TEST(Tcgen05PairAdapter, Fp8RejectsTruncatedMaskBeforeSideEffects) {
  const auto operands =
      "gdesc[UR0],gdesc[UR2],tmem[UR4],tmem[UR5],idesc[UR6],UR" +
      std::to_string(flash_gpgpu_sim::sass::kZeroUniformRegister - 2) + ",UP0";
  PairFixture f("UTCQMMA", operands.c_str());
  const auto result = f.run();
  EXPECT_EQ(result.status, step_status::kUnsupported);
  EXPECT_NE(result.detail.find("invalid MMA mask register group"),
            std::string::npos);
  EXPECT_EQ(f.state.pc, 0u);
  EXPECT_FALSE(f.context.tcgen_mma_effect.valid);
}

TEST(Tcgen05PairAdapter, RejectsIllegalScaleInputDWithoutSideEffects) {
  for (const char *operands :
       {"gdesc[UR0], gdesc[UR2], tmem[UR4], tmem[UR5], idesc[UR6], UPT, 0x10",
        "gdesc[UR0], gdesc[UR2], tmem[UR4], tmem[UR5], idesc[UR6], UPT, -0x1",
        "gdesc[UR0], gdesc[UR2], tmem[UR4], tmem[UR5], idesc[UR6], UPT, 0x1, "
        "0x1"}) {
    PairFixture f("UTCHMMA", operands);
    const auto result = f.run();
    EXPECT_EQ(result.status, step_status::kUnsupported);
    EXPECT_NE(result.detail.find("scale-input-d"), std::string::npos);
    EXPECT_EQ(f.cta[0].tcgen->allocated, 0u);
  }
  PairFixture ws(
      "UTCHMMA.WS",
      "gdesc[UR0], gdesc[UR2], tmem[UR4], tmem[UR5], idesc[UR6], UPT, 0x1");
  EXPECT_EQ(ws.run().status, step_status::kUnsupported);
}

namespace {
TEST(Tcgen05PairAdapter, AdjacentElectOwnsUniformCommitAndCollectorStream) {
  using namespace flash_gpgpu_sim::sass;
  PairFixture f("NOP", "");
  kernel image;
  image.name = "elected_owner";
  image.arch = architecture::kSm100;
  image.instruction_bytes = 16;
  image.instructions = {
      official_instruction(0, "ELECT", "P0,URZ,PT", "@P1"),
      official_instruction(16, "UTCBAR", "[UR0],URZ", "@!UP0"),
  };
  f.sass.add_kernel(std::move(image));
  f.state.active_mask = 0xffffffffu;
  f.state.write_predicate(3, 1, true);
  f.state.write_uniform_register(0, 128);
  ASSERT_TRUE(f.cta[0].initialize_mbarrier(128, 1));
  ASSERT_EQ(f.sass.step("elected_owner", f.state, f.context).status,
            step_status::kAdvanced);
  EXPECT_EQ(f.state.last_elect_lane, 3u);
  for (const char *op : {"UTCHMMA.WS", "UTCQMMA.WS", "UTCIMMA.WS", "UTCOMMA",
                         "UTCCP", "UTCSHIFT.DOWN", "UTCBAR"}) {
    auto inst = official_instruction(16, op, "");
    EXPECT_EQ(tcgen05_owner_lane(inst, f.state), 3u);
    EXPECT_EQ(tcgen05_elected_mask(inst, f.state, 0xffffffffu), 8u);
    EXPECT_EQ(tcgen05_elected_mask(inst, f.state, 0u), 0u);
    inst.pc = 32;
    EXPECT_EQ(tcgen05_owner_lane(inst, f.state), 0u);  // no stale election
  }
  for (const char *op : {"LDTM", "STTM", "FFMA", "UTCATOMSWS.FIND_AND_SET"})
    EXPECT_EQ(tcgen05_elected_mask(official_instruction(16, op, ""), f.state,
                                   0xffffffffu),
              0xffffffffu);
  ASSERT_EQ(f.sass.step("elected_owner", f.state, f.context).status,
            step_status::kAdvanced);
  EXPECT_TRUE(f.context.mbarrier_effects[3].valid);
  EXPECT_FALSE(f.context.mbarrier_effects[0].valid);
}
}  // namespace

TEST(Tcgen05PairAdapter, ACollectorReuseChargesOnlyCurrentBSharedRead) {
  PairFixture f("NOP", "");
  kernel image;
  image.name = "a_collector_resource";
  image.arch = architecture::kSm100;
  image.instruction_bytes = 16;
  image.instructions = {
      official_instruction(
          0, "UTCHMMA",
          "gdesc[UR0].A_KEEP,gdesc[UR2],tmem[UR4],tmem[URZ],idesc[UR6],UP0"),
      official_instruction(
          16, "UTCHMMA",
          "gdesc[UR0].A_REUSE,gdesc[UR2],tmem[UR4],tmem[URZ],idesc[UR6],UP0")};
  f.sass.add_kernel(std::move(image));
  f.cta[0].tcgen->allocated = 0xffff;
  const uint64_t ad = (1ull << 46) | (16ull << 32) | (8ull << 16);
  const uint64_t bd = ad | 256u;
  f.state.write_uniform_register(0, uint32_t(ad));
  f.state.write_uniform_register(1, ad >> 32);
  f.state.write_uniform_register(2, uint32_t(bd));
  f.state.write_uniform_register(3, bd >> 32);
  f.state.write_uniform_register(6, (8u << 24) | (2u << 17) | 0x10);
  ASSERT_EQ(f.sass.step("a_collector_resource", f.state, f.context).status,
            step_status::kAdvanced);
  unsigned bytes = 0;
  for (const auto &read : f.context.tcgen_mma_effect.shared_reads)
    bytes += read.bytes;
  EXPECT_EQ(bytes, 128u * 16 * 2 + 16u * 16 * 2);
  EXPECT_FALSE(f.context.tcgen_mma_effect.timing.a_reuse);
  ASSERT_EQ(f.sass.step("a_collector_resource", f.state, f.context).status,
            step_status::kAdvanced);
  bytes = 0;
  for (const auto &read : f.context.tcgen_mma_effect.shared_reads)
    bytes += read.bytes;
  EXPECT_EQ(bytes, 16u * 16 * 2);
  EXPECT_TRUE(f.context.tcgen_mma_effect.timing.a_reuse);
  EXPECT_EQ(f.context.tcgen_mma_effect.timing.profile,
            flash_gpgpu_sim::tcgen05_native_profile::unknown);
}
