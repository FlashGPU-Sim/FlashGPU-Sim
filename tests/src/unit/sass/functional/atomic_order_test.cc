#include "../test_support.h"
#include "gpgpu-sim/flash/functional_effects.h"

namespace {
using flash_gpgpu_sim::functional_effect_queue;

TEST(SassFunctionalTest, CommitsAtomicTicketsInClusterAndIssueOrder) {
  kernel image;
  image.name = "ordered_atomic";
  image.arch = architecture::kSm90;
  image.instruction_bytes = 16;
  image.instructions = {
      official_instruction(0, "ATOMG.E.ADD.STRONG.GPU",
                           "PT,R5,desc[UR22][R2.64],R5"),
      official_instruction(16, "EXIT"),
  };
  image.instructions[0].has_guard = true;
  image.instructions[0].guard.kind = operand_kind::kPredicate;
  image.instructions[0].guard.index = 0;
  frontend sass;
  sass.add_kernel(std::move(image));
  register_sm90_functional_semantics(sass);
  constexpr unsigned clusters = 8;
  constexpr uint64_t address = 0x200000120ull;

  for (bool independent : {false, true}) {
    mapped_functional_memory memory;
    memory.map(memory_space::kGlobal, address, clusters * 4, true);
    std::array<functional_effect_queue, clusters> queues;
    std::array<warp_state, clusters> states;
    std::array<std::thread, clusters> workers;
    // Enqueue in reverse host order, then commit in simulated cluster order.
    for (unsigned i = clusters; i-- > 0;) {
      workers[i] = std::thread([&, i] {
        warp_state &state = states[i];
        state.active_mask =
            0x7;  // lane 1 is predicated off; lane 3 is inactive
        for (unsigned lane : {0u, 2u}) {
          state.write_predicate(lane, 0, true);
          state.write_register(lane, 2, address + (independent ? 4 * i : 0));
          state.write_register(lane, 3, address >> 32);
          state.write_register(lane, 5, 1);
        }
        execution_context context{&memory};
        functional_effect_queue::scope scope(queues[i]);
        ASSERT_EQ(sass.step("ordered_atomic", state, context).status,
                  step_status::kAdvanced);
        EXPECT_EQ(state.pc, 16u);
        EXPECT_EQ(context.memory_accesses[0].size(), 1u);
        EXPECT_TRUE(context.memory_accesses[1].empty());
        EXPECT_EQ(state.read_register(0, 5), 1u);
        // Deferred effects must snapshot the source, even when it aliases the
        // result register and the issuing context no longer exists at commit.
        state.write_register(0, 5, 99);
        state.write_register(2, 5, 99);
      });
    }
    for (auto &worker : workers) worker.join();
    EXPECT_EQ(memory.inspect<uint32_t>(memory_space::kGlobal, address), 0u);
    for (unsigned i = 0; i < clusters; ++i) {
      queues[i].commit();
      EXPECT_TRUE(queues[i].empty());
      EXPECT_EQ(states[i].read_register(0, 5), independent ? 0u : 2 * i);
      EXPECT_EQ(states[i].read_register(2, 5), independent ? 1u : 2 * i + 1);
    }
    EXPECT_EQ(memory.inspect<uint32_t>(memory_space::kGlobal, address),
              independent ? 2u : 2 * clusters);
  }
}

TEST(SassFunctionalTest, DeferredBulkReductionSnapshotsSharedSource) {
  kernel image;
  image.name = "ordered_reduce";
  image.arch = architecture::kSm90;
  image.instruction_bytes = 16;
  image.instructions = {
      official_instruction(0, "UBLKRED.G.S.ADD.F32.RN",
                           "[UR6][UR5],UR4,desc[UR8]"),
      official_instruction(16, "EXIT"),
  };
  frontend sass;
  sass.add_kernel(std::move(image));
  register_sm90_functional_semantics(sass);
  mapped_functional_memory memory;
  memory.map(memory_space::kShared, 0x200, 16, true);
  memory.map(memory_space::kGlobal, 0x1000, 16, true);
  memory.initialize(memory_space::kShared, 0x200,
                    std::array<float, 4>{{1.f, 2.f, 3.f, 4.f}});
  functional_effect_queue queue;
  {
    warp_state state;
    state.active_mask = 1;
    state.write_uniform_register(4, 1);
    state.write_uniform_register(5, 0x200);
    state.write_uniform_register(6, 0x1000);
    state.write_uniform_register(9, 0x10000000);
    execution_context context{&memory};
    functional_effect_queue::scope scope(queue);
    ASSERT_EQ(sass.step("ordered_reduce", state, context).status,
              step_status::kAdvanced);
    EXPECT_TRUE(context.tma_effects[0].valid);
  }
  memory.initialize(memory_space::kShared, 0x200,
                    std::array<float, 4>{{99.f, 99.f, 99.f, 99.f}});
  EXPECT_EQ(memory.inspect<float>(memory_space::kGlobal, 0x1000), 0.f);
  queue.commit();
  for (unsigned i = 0; i < 4; ++i)
    EXPECT_EQ(memory.inspect<float>(memory_space::kGlobal, 0x1000 + 4 * i),
              float(i + 1));
}

TEST(SassFunctionalTest, DeferredExchangeAndAddShareTheSameOrder) {
  kernel image;
  image.name = "ordered_exchange_add";
  image.arch = architecture::kSm120;
  image.instruction_bytes = 16;
  image.instructions = {
      official_instruction(0, "ATOMG.E.EXCH.STRONG.GPU",
                           "PT,RZ,desc[UR4][R2.64],R6"),
      official_instruction(16, "ATOMG.E.ADD.STRONG.GPU",
                           "PT,R7,desc[UR4][R2.64],R5"),
      official_instruction(32, "EXIT"),
  };
  frontend sass;
  sass.add_kernel(std::move(image));
  register_sm120_functional_semantics(sass);
  mapped_functional_memory memory;
  memory.map(memory_space::kGlobal, 0x1000, 4, true);
  warp_state state;
  state.active_mask = 1;
  state.write_register(0, 2, 0x1000);
  state.write_register(0, 5, 1);
  state.write_register(0, 6, 42);
  functional_effect_queue queue;
  {
    execution_context context{&memory};
    functional_effect_queue::scope scope(queue);
    ASSERT_EQ(sass.step("ordered_exchange_add", state, context).status,
              step_status::kAdvanced);
    ASSERT_EQ(sass.step("ordered_exchange_add", state, context).status,
              step_status::kAdvanced);
  }
  queue.commit();
  EXPECT_EQ(state.read_register(0, 7), 42u);
  EXPECT_EQ(memory.inspect<uint32_t>(memory_space::kGlobal, 0x1000), 43u);
}

TEST(FunctionalEffectQueueTest, PreservesLocalIssueOrderAndReusableCycles) {
  functional_effect_queue queue;
  std::vector<unsigned> order;
  for (unsigned cycle = 0; cycle < 2; ++cycle) {
    {
      functional_effect_queue::scope scope(queue);
      // Actual scheduler order is intentionally not sorted by warp ID.
      for (unsigned warp : {7u, 2u, 5u})
        ASSERT_TRUE(functional_effect_queue::defer(
            [&, warp] { order.push_back(warp); }));
    }
    queue.commit();
  }
  EXPECT_EQ(order, (std::vector<unsigned>{7, 2, 5, 7, 2, 5}));
  EXPECT_FALSE(functional_effect_queue::defer([] {}));
}
}  // namespace
