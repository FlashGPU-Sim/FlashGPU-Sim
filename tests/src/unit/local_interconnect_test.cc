#include <gtest/gtest.h>
#include <atomic>
#include <thread>
#include <numeric>

#include "../../../libcuda/gpgpu_context.h"
#include "../../../src/gpgpu-sim/gpu-sim.h"

#include "../../../src/abstract_hardware_model.h"
#include "../../../src/gpgpu-sim/gpu_topology.h"
#include "../../../src/gpgpu-sim/local_interconnect.h"

const char *mem_access_type_str(enum mem_access_type) { return "TEST"; }

namespace {

inct_config NumericConfig(Arbiteration_type arbiter, unsigned input_width,
                          unsigned output_width) {
  inct_config config{};
  config.in_buffer_limit = 64;
  config.out_buffer_limit = 64;
  config.subnets = 2;
  config.arbiter_algo = arbiter;
  config.grant_cycles = 1;
  config.use_voq = 1;
  config.request_input_sectors_per_cycle = input_width;
  config.request_output_sectors_per_cycle = output_width;
  config.reply_input_sectors_per_cycle = input_width;
  config.reply_output_sectors_per_cycle = output_width;
  return config;
}

unsigned PopCount(xbar_router *router, unsigned output) {
  unsigned count = 0;
  while (router->Pop(output) != nullptr) ++count;
  return count;
}

// Input ports are owned by different cluster threads. A host scheduling
// permutation must not choose a different physical multicast master.
TEST(LocalInterconnectTest, RequestMulticastMasterIgnoresHostPushOrder) {
  memory_config memory(GPGPU_Context());
  memory.SST_mode = true;
  memory.icnt_flit_size = 32;
  mem_access_t access(TMA_ACC_R, 0x100, 32, false, GPGPU_Context());
  mem_fetch first(access, nullptr, 0, 8, 0, 0, 0, &memory, 0);
  mem_fetch second(access, nullptr, 0, 8, 0, 1, 1, &memory, 0);
  for (auto arbiter : {NAIVE_RR, iSLIP}) {
    for (unsigned voq : {0u, 1u}) {
      for (bool reverse : {false, true}) {
        SCOPED_TRACE(::testing::Message()
                     << arbiter << "/" << voq << "/" << reverse);
        auto config = NumericConfig(arbiter, 1, 1);
        config.use_voq = voq;
        config.tma_request_multicast = 1;
        xbar_router router(0, REQ_NET, 2, 1, config);
        if (reverse) {
          router.Push(1, 2, &second, 32);
          router.Push(0, 2, &first, 32);
        } else {
          router.Push(0, 2, &first, 32);
          router.Push(1, 2, &second, 32);
        }
        EXPECT_TRUE(router.Busy());
        router.Advance();
        EXPECT_EQ(router.Top(2), &first);
        EXPECT_EQ(router.Pop(2), &first);
        EXPECT_EQ(router.Pop(2), &second);
        EXPECT_EQ(router.Pop(2), nullptr);
        EXPECT_EQ(router.input_grants[0], 1u);
        EXPECT_EQ(router.input_grants[1], 0u);
        EXPECT_EQ(router.packets_num, 1u);
        EXPECT_FALSE(router.Busy());
      }
    }
  }
}

TEST(LocalInterconnectTest, RequestMulticastReservesAndReleasesInputCapacity) {
  memory_config memory(GPGPU_Context());
  memory.SST_mode = true;
  memory.icnt_flit_size = 32;
  mem_access_t access(TMA_ACC_R, 0x100, 32, false, GPGPU_Context());
  mem_fetch first(access, nullptr, 0, 8, 0, 0, 0, &memory, 0);
  mem_fetch second(access, nullptr, 0, 8, 0, 1, 1, &memory, 0);
  auto config = NumericConfig(iSLIP, 1, 1);
  config.in_buffer_limit = 1;
  config.out_buffer_limit = 1;
  config.tma_request_multicast = 1;
  xbar_router router(0, REQ_NET, 2, 1, config);
  router.Push(1, 2, &second, 32);
  router.Push(0, 2, &first, 32);
  EXPECT_FALSE(router.Has_Buffer_In(0, 1));
  EXPECT_FALSE(router.Has_Buffer_In(1, 1));
  EXPECT_TRUE(router.Busy());
  EXPECT_EQ(router.Top(2), nullptr);
  router.Advance();
  EXPECT_TRUE(router.Has_Buffer_In(0, 1));  // Physical master transferred.
  EXPECT_TRUE(router.Has_Buffer_In(1, 1));  // Waiter no longer uses an input.
  EXPECT_EQ(router.Pop(2), &first);
  EXPECT_TRUE(router.Busy());  // Logical delivery still pending.
  EXPECT_EQ(router.Pop(2), &second);
  EXPECT_FALSE(router.Busy());
}

TEST(LocalInterconnectTest, RequestMulticastKeepsEarlierTickMasterUntilPop) {
  memory_config memory(GPGPU_Context());
  memory.SST_mode = true;
  memory.icnt_flit_size = 32;
  mem_access_t access(TMA_ACC_R, 0x100, 32, false, GPGPU_Context());
  mem_fetch earlier(access, nullptr, 0, 8, 0, 1, 1, &memory, 0);
  mem_fetch later(access, nullptr, 0, 8, 0, 0, 0, &memory, 0);
  auto config = NumericConfig(iSLIP, 1, 1);
  config.out_buffer_limit = 1;
  config.tma_request_multicast = 1;
  xbar_router router(0, REQ_NET, 2, 1, config);
  router.Push(1, 2, &earlier, 32);
  router.Advance();
  router.Push(0, 2, &later, 32);
  router.Advance();
  EXPECT_EQ(router.Pop(2), &earlier);
  EXPECT_EQ(router.Pop(2), &later);
  EXPECT_EQ(router.packets_num, 1u);
  // Popping the master closes that generation, even at the same address.
  router.Push(0, 2, &later, 32);
  router.Advance();
  EXPECT_EQ(router.Pop(2), &later);
  EXPECT_EQ(router.packets_num, 2u);
  EXPECT_FALSE(router.Busy());
}

TEST(LocalInterconnectTest, RequestMulticastOrdersGenerationBoundariesByInput) {
  memory_config memory(GPGPU_Context());
  memory.SST_mode = true;
  memory.icnt_flit_size = 32;
  mem_access_t read(TMA_ACC_R, 0x100, 32, false, GPGPU_Context());
  for (auto type : {GLOBAL_ACC_W, GLOBAL_ACC_R, TMA_ACC_R}) {
    // All non-eligible accesses break a generation, including non-sector TMA.
    mem_access_t boundary(type, 0x100, type == TMA_ACC_R ? 64 : 32,
                          type == GLOBAL_ACC_W, GPGPU_Context());
    mem_fetch first(read, nullptr, 0, 8, 0, 0, 0, &memory, 0);
    mem_fetch waiter(read, nullptr, 0, 8, 0, 0, 0, &memory, 0);
    mem_fetch middle(boundary, nullptr, 0, 8, 0, 1, 1, &memory, 0);
    mem_fetch last(read, nullptr, 0, 8, 0, 1, 1, &memory, 0);
    for (bool reverse : {false, true}) {
      SCOPED_TRACE(::testing::Message() << type << "/" << reverse);
      auto config = NumericConfig(iSLIP, 1, 1);
      config.out_buffer_limit = 1;
      config.tma_request_multicast = 1;
      xbar_router router(0, REQ_NET, 2, 1, config);
      auto low = [&] {
        router.Push(0, 2, &first, 32);
        router.Push(0, 2, &waiter, 32);
      };
      auto high = [&] {
        router.Push(1, 2, &middle, 32);
        router.Push(1, 2, &last, 32);
      };
      if (reverse) {
        high();
        low();
      } else {
        low();
        high();
      }
      router.Advance();
      EXPECT_EQ(router.Pop(2), &first);
      EXPECT_EQ(router.Pop(2), &waiter);
      router.Advance();
      EXPECT_EQ(router.Pop(2), &middle);
      router.Advance();
      EXPECT_EQ(router.Pop(2), &last);
      EXPECT_EQ(router.packets_num, 3u);
      EXPECT_FALSE(router.Busy());
    }
  }
}

TEST(LocalInterconnectTest, ParallelBackpressureCountersEqualPerInputSum) {
  auto config = NumericConfig(iSLIP, 1, 1);
  config.in_buffer_limit = 1;
  config.tma_request_multicast = 1;
  xbar_router router(0, REQ_NET, 4, 1, config);
  // Staging reserves slots without dereferencing the payload until admission.
  int payload[4] = {};
  for (unsigned input = 0; input < 4; ++input)
    router.Push(input, 4, &payload[input], 32);
  std::atomic<bool> start{false};
  std::vector<std::thread> workers;
  for (unsigned input = 0; input < 4; ++input)
    workers.emplace_back([&, input] {
      while (!start.load(std::memory_order_acquire)) {}
      for (unsigned i = 0; i < 100000; ++i)
        router.Has_Buffer_In(input, 1, true);
    });
  start.store(true, std::memory_order_release);
  for (auto &worker : workers) worker.join();
  const auto sum = std::accumulate(router.input_full_events.begin(),
                                   router.input_full_events.end(), 0ull);
  EXPECT_EQ(sum, 400000u);
  EXPECT_EQ(router.in_buffer_full, sum);
}

TEST(LocalInterconnectTest, PeakOccupancyCountsReservedSlotsBeforeMerging) {
  memory_config memory(GPGPU_Context());
  memory.SST_mode = true;
  memory.icnt_flit_size = 32;
  mem_access_t x(TMA_ACC_R, 0x100, 32, false, GPGPU_Context());
  mem_access_t y(TMA_ACC_R, 0x200, 32, false, GPGPU_Context());
  mem_fetch master(x, nullptr, 0, 8, 0, 0, 0, &memory, 0);
  mem_fetch waiter(x, nullptr, 0, 8, 0, 1, 1, &memory, 0);
  mem_fetch other(y, nullptr, 0, 8, 0, 1, 1, &memory, 0);
  for (bool reverse : {false, true}) {
    auto config = NumericConfig(iSLIP, 1, 1);
    config.in_buffer_limit = 2;
    config.tma_request_multicast = 1;
    xbar_router router(0, REQ_NET, 2, 1, config);
    router.Push(0, 2, &master, 32);
    router.Push(1, 2, reverse ? &other : &waiter, 32);
    router.Push(1, 2, reverse ? &waiter : &other, 32);
    EXPECT_EQ(router.max_input_occupancy[1], 2u);
    router.Advance();
    EXPECT_EQ(router.max_input_occupancy[1], 2u);
    EXPECT_EQ(router.packets_num, 2u);
    EXPECT_EQ(router.input_pushes[1], 1u);
  }
}

TEST(LocalInterconnectTest, PopAdmitsEarlierPushBeforeClosingMasterGeneration) {
  memory_config memory(GPGPU_Context());
  memory.SST_mode = true;
  memory.icnt_flit_size = 32;
  mem_access_t access(TMA_ACC_R, 0x100, 32, false, GPGPU_Context());
  mem_fetch first(access, nullptr, 0, 8, 0, 0, 0, &memory, 0);
  mem_fetch second(access, nullptr, 0, 8, 0, 1, 1, &memory, 0);
  for (auto arbiter : {NAIVE_RR, iSLIP}) {
    auto config = NumericConfig(arbiter, 1, 1);
    config.tma_request_multicast = 1;
    xbar_router router(0, REQ_NET, 2, 1, config);
    router.Push(0, 2, &first, 32);
    router.Advance();
    router.Push(1, 2, &second, 32);
    // Production L2 consumers pop before the next interconnect Advance.
    EXPECT_EQ(router.Pop(2), &first);
    EXPECT_EQ(router.Pop(2), &second);
    router.Advance();
    EXPECT_EQ(router.Pop(2), nullptr);
    EXPECT_EQ(router.packets_num, 1u);
    EXPECT_EQ(router.input_grants[0] + router.input_grants[1], 1u);
    EXPECT_FALSE(router.Busy());
  }
}

TEST(LocalInterconnectTest, ParallelPushAndPreAdvancePopKeepCanonicalMaster) {
  memory_config memory(GPGPU_Context());
  memory.SST_mode = true;
  memory.icnt_flit_size = 32;
  mem_access_t access(TMA_ACC_R, 0x100, 32, false, GPGPU_Context());
  std::vector<std::unique_ptr<mem_fetch>> requests;
  for (unsigned input = 0; input < 4; ++input)
    requests.emplace_back(new mem_fetch(access, nullptr, 0, 8, 0, input, input, &memory, 0));
  for (unsigned repeat = 0; repeat < 32; ++repeat) {
    auto config = NumericConfig(iSLIP, 1, 1);
    config.tma_request_multicast = 1;
    xbar_router router(0, REQ_NET, 4, 1, config);
    std::vector<std::thread> workers;
    for (unsigned input = 0; input < 4; ++input)
      workers.emplace_back([&, input] { router.Push(input, 4, requests[input].get(), 32); });
    for (auto &worker : workers) worker.join();
    EXPECT_EQ(router.Pop(4), nullptr);  // Admission does not transfer packets.
    router.Advance();
    for (unsigned input = 0; input < 4; ++input)
      EXPECT_EQ(router.Pop(4), requests[input].get());
    EXPECT_EQ(router.packets_num, 1u);
    EXPECT_EQ(router.input_grants[0], 1u);
    EXPECT_FALSE(router.Busy());
  }
}

TEST(RequestMulticastGroupTrackerTest,
     ActiveMasterCollectsOrderedWaitersAndClosesAtPop) {
  request_multicast_group_tracker<int *, unsigned long long> tracker;
  int master = 0;
  int first_waiter = 1;
  int second_waiter = 2;
  unsigned long long waiter_count = 99;

  EXPECT_TRUE(tracker.admit(0x100, &master, waiter_count));
  EXPECT_EQ(waiter_count, 0u);
  EXPECT_FALSE(tracker.admit(0x100, &first_waiter, waiter_count));
  EXPECT_EQ(waiter_count, 1u);
  EXPECT_FALSE(tracker.admit(0x100, &second_waiter, waiter_count));
  EXPECT_EQ(waiter_count, 2u);

  std::deque<int *> waiters;
  ASSERT_TRUE(tracker.close_master(&master, waiters));
  ASSERT_EQ(waiters.size(), 2u);
  EXPECT_EQ(waiters[0], &first_waiter);
  EXPECT_EQ(waiters[1], &second_waiter);

  EXPECT_TRUE(tracker.admit(0x100, &first_waiter, waiter_count));
  EXPECT_EQ(waiter_count, 0u);
}

TEST(RequestMulticastGroupTrackerTest,
     InterveningAccessClosesOnlyTheActiveAddressGeneration) {
  request_multicast_group_tracker<int *, unsigned long long> tracker;
  int old_master = 0;
  int old_waiter = 1;
  int new_master = 2;
  unsigned long long waiter_count = 0;

  EXPECT_TRUE(tracker.admit(0x200, &old_master, waiter_count));
  EXPECT_FALSE(tracker.admit(0x200, &old_waiter, waiter_count));
  tracker.close_address(0x200);
  EXPECT_TRUE(tracker.admit(0x200, &new_master, waiter_count));

  std::deque<int *> old_waiters;
  ASSERT_TRUE(tracker.close_master(&old_master, old_waiters));
  ASSERT_EQ(old_waiters.size(), 1u);
  EXPECT_EQ(old_waiters.front(), &old_waiter);
  std::deque<int *> new_waiters;
  EXPECT_TRUE(tracker.close_master(&new_master, new_waiters));
  EXPECT_TRUE(new_waiters.empty());
}

TEST(LocalInterconnectTest,
     ResponseMulticastUsesOnePhysicalReplyAndFansOutByDestination) {
  inct_config config = NumericConfig(iSLIP, 1, 1);
  config.tma_response_multicast = 1;
  xbar_router router(/*router_id=*/1, REPLY_NET, /*n_shader=*/3, /*n_mem=*/1,
                     config);
  int master = 0;
  int waiter_1 = 1;
  int waiter_2 = 2;
  std::vector<std::pair<unsigned, void *> > destinations;
  destinations.push_back(std::make_pair(1u, (void *)&waiter_1));
  destinations.push_back(std::make_pair(2u, (void *)&waiter_2));

  router.PushMulticast(/*input_deviceID=*/3, /*output_deviceID=*/0, &master,
                       /*size=*/32, /*data_sectors=*/1, destinations);
  router.Advance();

  // Once the physical reply reaches the xbar output side, independently
  // buffered target clusters need not wait for the master's cluster to pop.
  EXPECT_EQ(router.Pop(1), &waiter_1);
  EXPECT_EQ(router.Pop(2), &waiter_2);
  EXPECT_EQ(router.Pop(0), &master);
  EXPECT_EQ(router.input_pushes[3], 1u);
  EXPECT_EQ(router.output_pushes[0], 1u);
  EXPECT_EQ(router.output_pushes[1], 0u);
  EXPECT_EQ(router.output_pushes[2], 0u);
}

TEST(LocalInterconnectTest, ResponseMulticastPreservesWaiterOrderPerOutput) {
  inct_config config = NumericConfig(iSLIP, 1, 1);
  config.tma_response_multicast = 1;
  xbar_router router(/*router_id=*/1, REPLY_NET, /*n_shader=*/2, /*n_mem=*/1,
                     config);
  int master = 0;
  int first = 1;
  int second = 2;
  std::vector<std::pair<unsigned, void *> > destinations;
  destinations.push_back(std::make_pair(0u, (void *)&first));
  destinations.push_back(std::make_pair(0u, (void *)&second));

  router.PushMulticast(/*input_deviceID=*/2, /*output_deviceID=*/0, &master,
                       /*size=*/32, /*data_sectors=*/1, destinations);
  router.Advance();

  EXPECT_EQ(router.Pop(0), &master);
  EXPECT_EQ(router.Top(0), &first);
  EXPECT_EQ(router.Pop(0), &first);
  EXPECT_EQ(router.Pop(0), &second);
  EXPECT_EQ(router.Pop(0), nullptr);
}

TEST(LocalInterconnectTest, VoqGrantsEachInputAtMostOncePerCycle) {
  inct_config config{};
  config.in_buffer_limit = 8;
  config.out_buffer_limit = 8;
  config.subnets = 2;
  config.arbiter_algo = iSLIP;
  config.grant_cycles = 1;
  config.use_voq = 1;

  xbar_router router(/*router_id=*/0, REQ_NET, /*n_shader=*/1, /*n_mem=*/2,
                     config);
  int packet_to_output_1 = 1;
  int packet_to_output_2 = 2;
  router.Push(/*input_deviceID=*/0, /*output_deviceID=*/1,
              &packet_to_output_1, /*size=*/1);
  router.Push(/*input_deviceID=*/0, /*output_deviceID=*/2,
              &packet_to_output_2, /*size=*/1);

  router.Advance();

  void *first_output = router.Pop(1);
  void *second_output = router.Pop(2);
  EXPECT_NE(first_output == nullptr, second_output == nullptr);
  EXPECT_EQ(router.input_grants[0], 1u);

  router.Advance();

  if (first_output == nullptr) first_output = router.Pop(1);
  if (second_output == nullptr) second_output = router.Pop(2);
  EXPECT_EQ(first_output, &packet_to_output_1);
  EXPECT_EQ(second_output, &packet_to_output_2);
  EXPECT_EQ(router.input_grants[0], 2u);
}

TEST(LocalInterconnectTest, VoqAllowsConfiguredRequestMultiGrant) {
  inct_config config{};
  config.in_buffer_limit = 8;
  config.out_buffer_limit = 8;
  config.subnets = 2;
  config.arbiter_algo = iSLIP;
  config.grant_cycles = 1;
  config.use_voq = 1;
  config.multi_grant_request = 1;

  xbar_router router(/*router_id=*/0, REQ_NET, /*n_shader=*/1, /*n_mem=*/2,
                     config);
  int packet_to_output_1 = 1;
  int packet_to_output_2 = 2;
  router.Push(/*input_deviceID=*/0, /*output_deviceID=*/1,
              &packet_to_output_1, /*size=*/1);
  router.Push(/*input_deviceID=*/0, /*output_deviceID=*/2,
              &packet_to_output_2, /*size=*/1);

  router.Advance();

  EXPECT_EQ(router.Pop(1), &packet_to_output_1);
  EXPECT_EQ(router.Pop(2), &packet_to_output_2);
  EXPECT_EQ(router.input_grants[0], 2u);
}

TEST(LocalInterconnectTest, VoqDoesNotStarveHigherOutput) {
  for (auto type : {REQ_NET, REPLY_NET}) {
    inct_config config{};
    config.in_buffer_limit = 16;
    config.out_buffer_limit = 8;
    config.subnets = 2;
    config.arbiter_algo = iSLIP;
    config.grant_cycles = 1;
    config.use_voq = 1;
    const unsigned input = type == REQ_NET ? 0 : 2;
    const unsigned low = type == REQ_NET ? 1 : 0;
    xbar_router router(0, type, type == REQ_NET ? 1 : 2,
                       type == REQ_NET ? 2 : 1, config);
    int low_packet = 0, high_packet = 1;
    router.Push(input, low + 1, &high_packet, 1);
    bool delivered = false;
    for (unsigned cycle = 0; cycle < 8; ++cycle) {
      router.Push(input, low, &low_packet, 1);
      const auto before = router.input_grants[input];
      router.Advance();
      EXPECT_LE(router.input_grants[input] - before, 1u);
      router.Pop(low);
      if (void *packet = router.Pop(low + 1)) {
        EXPECT_EQ(packet, &high_packet);
        delivered = true;
      }
    }
    EXPECT_TRUE(delivered) << "network type " << type;
  }
}

TEST(LocalInterconnectTest, VoqAllowsConfiguredReplyMultiGrant) {
  inct_config config{};
  config.in_buffer_limit = 8;
  config.out_buffer_limit = 8;
  config.subnets = 2;
  config.arbiter_algo = iSLIP;
  config.grant_cycles = 1;
  config.use_voq = 1;
  config.multi_grant_reply = 1;

  xbar_router router(/*router_id=*/1, REPLY_NET, /*n_shader=*/2, /*n_mem=*/1,
                     config);
  int packet_to_output_0 = 0;
  int packet_to_output_1 = 1;
  router.Push(/*input_deviceID=*/2, /*output_deviceID=*/0,
              &packet_to_output_0, /*size=*/1);
  router.Push(/*input_deviceID=*/2, /*output_deviceID=*/1,
              &packet_to_output_1, /*size=*/1);

  router.Advance();

  EXPECT_EQ(router.Pop(0), &packet_to_output_0);
  EXPECT_EQ(router.Pop(1), &packet_to_output_1);
  EXPECT_EQ(router.input_grants[2], 2u);
}

TEST(LocalInterconnectTest, ExplicitWidthsAreSectorSensitive) {
  for (unsigned width : {1u, 2u, 4u}) {
    inct_config config = NumericConfig(iSLIP, width, width);
    xbar_router router(/*router_id=*/0, REQ_NET, /*n_shader=*/1, /*n_mem=*/1,
                       config);
    int packets[4] = {};
    for (unsigned i = 0; i < 4; ++i)
      router.Push(0, 1, &packets[i], /*size=*/1, /*data_sectors=*/1);

    router.Advance();
    EXPECT_EQ(PopCount(&router, 1), width);
  }
}

TEST(LocalInterconnectTest, InputAndOutputWidthsLimitIndependently) {
  {
    inct_config config = NumericConfig(iSLIP, 2, 4);
    xbar_router router(/*router_id=*/0, REQ_NET, /*n_shader=*/1, /*n_mem=*/1,
                       config);
    int packets[4] = {};
    for (unsigned i = 0; i < 4; ++i) router.Push(0, 1, &packets[i], 1, 1);
    router.Advance();
    EXPECT_EQ(PopCount(&router, 1), 2u);
  }
  {
    inct_config config = NumericConfig(iSLIP, 4, 2);
    xbar_router router(/*router_id=*/0, REQ_NET, /*n_shader=*/4, /*n_mem=*/1,
                       config);
    int packets[4] = {};
    for (unsigned input = 0; input < 4; ++input)
      router.Push(input, 4, &packets[input], 1, 1);
    router.Advance();
    EXPECT_EQ(PopCount(&router, 4), 2u);
  }
}

TEST(LocalInterconnectTest, ZeroInputWidthPreservesNaiveRROneGrant) {
  inct_config config = NumericConfig(NAIVE_RR, /*input_width=*/0,
                                     /*output_width=*/4);
  config.multi_grant_request = 1;
  xbar_router router(/*router_id=*/0, REQ_NET, /*n_shader=*/1, /*n_mem=*/2,
                     config);
  int packets[2] = {};
  router.Push(0, 1, &packets[0], 1, 1);
  router.Push(0, 2, &packets[1], 1, 1);

  router.Advance();
  EXPECT_EQ(PopCount(&router, 1) + PopCount(&router, 2), 1u);
  EXPECT_EQ(router.input_service_stats[0].service_ticks, 1u);
}

TEST(LocalInterconnectTest, ZeroInputWidthPreservesISLIPMultiGrant) {
  inct_config config = NumericConfig(iSLIP, /*input_width=*/0,
                                     /*output_width=*/4);
  config.multi_grant_request = 1;
  xbar_router router(/*router_id=*/0, REQ_NET, /*n_shader=*/1, /*n_mem=*/2,
                     config);
  int packets[2] = {};
  router.Push(0, 1, &packets[0], 1, 1);
  router.Push(0, 2, &packets[1], 1, 1);

  router.Advance();
  EXPECT_EQ(router.Pop(1), &packets[0]);
  EXPECT_EQ(router.Pop(2), &packets[1]);
}

TEST(LocalInterconnectTest, ZeroOutputWidthPreservesOneGrantPerOutput) {
  inct_config config = NumericConfig(iSLIP, /*input_width=*/4,
                                     /*output_width=*/0);
  xbar_router router(/*router_id=*/0, REQ_NET, /*n_shader=*/2, /*n_mem=*/1,
                     config);
  int packets[2] = {};
  router.Push(0, 2, &packets[0], 1, 1);
  router.Push(1, 2, &packets[1], 1, 1);

  router.Advance();

  EXPECT_EQ(PopCount(&router, 2), 1u);
  EXPECT_EQ(router.output_service_stats[2].service_ticks, 1u);
}

TEST(LocalInterconnectTest, RequestAndReplyUseTheirOwnWidths) {
  inct_config config = NumericConfig(iSLIP, 4, 4);
  config.reply_input_sectors_per_cycle = 2;
  config.reply_output_sectors_per_cycle = 2;
  xbar_router request(/*router_id=*/0, REQ_NET, /*n_shader=*/1, /*n_mem=*/1,
                      config);
  xbar_router reply(/*router_id=*/1, REPLY_NET, /*n_shader=*/1, /*n_mem=*/1,
                    config);
  int request_packets[4] = {};
  int reply_packets[4] = {};
  for (unsigned i = 0; i < 4; ++i) {
    request.Push(0, 1, &request_packets[i], 1, 1);
    reply.Push(1, 0, &reply_packets[i], 1, 1);
  }

  request.Advance();
  reply.Advance();
  EXPECT_EQ(PopCount(&request, 1), 4u);
  EXPECT_EQ(PopCount(&reply, 0), 2u);
}

TEST(LocalInterconnectTest, MultipleInputsCanGrantOneOutput) {
  for (Arbiteration_type arbiter : {NAIVE_RR, iSLIP}) {
    inct_config config = NumericConfig(arbiter, 4, 4);
    xbar_router router(/*router_id=*/0, REQ_NET, /*n_shader=*/4, /*n_mem=*/1,
                       config);
    int packets[4] = {};
    for (unsigned input = 0; input < 4; ++input)
      router.Push(input, 4, &packets[input], /*size=*/1,
                  /*data_sectors=*/1);

    router.Advance();
    EXPECT_EQ(PopCount(&router, 4), 4u);
    for (unsigned input = 0; input < 4; ++input)
      EXPECT_EQ(router.input_grants[input], 1u);
  }
}

TEST(LocalInterconnectTest, OneInputCanGrantMultipleOutputs) {
  for (Arbiteration_type arbiter : {NAIVE_RR, iSLIP}) {
    inct_config config = NumericConfig(arbiter, 4, 4);
    xbar_router router(/*router_id=*/0, REQ_NET, /*n_shader=*/1, /*n_mem=*/4,
                       config);
    int packets[4] = {};
    for (unsigned output = 1; output <= 4; ++output)
      router.Push(0, output, &packets[output - 1], /*size=*/1,
                  /*data_sectors=*/1);

    router.Advance();
    for (unsigned output = 1; output <= 4; ++output)
      EXPECT_EQ(router.Pop(output), &packets[output - 1]);
    EXPECT_EQ(router.input_grants[0], 4u);
  }
}

TEST(LocalInterconnectTest, MixedDestinationsUseBothBudgets) {
  for (Arbiteration_type arbiter : {NAIVE_RR, iSLIP}) {
    inct_config config = NumericConfig(arbiter, 2, 2);
    xbar_router router(/*router_id=*/0, REQ_NET, /*n_shader=*/3, /*n_mem=*/2,
                       config);
    int packets[4] = {};
    router.Push(0, 3, &packets[0], 1, 1);
    router.Push(0, 4, &packets[1], 1, 1);
    router.Push(1, 3, &packets[2], 1, 1);
    router.Push(2, 4, &packets[3], 1, 1);

    router.Advance();
    EXPECT_EQ(PopCount(&router, 3), 2u);
    EXPECT_EQ(PopCount(&router, 4), 2u);
    EXPECT_EQ(router.input_grants[0], 2u);
    EXPECT_EQ(router.input_grants[1], 1u);
    EXPECT_EQ(router.input_grants[2], 1u);
  }
}

TEST(LocalInterconnectTest, OversizedPacketAccumulatesOnlyWidthCredit) {
  inct_config config = NumericConfig(iSLIP, 1, 1);
  xbar_router router(/*router_id=*/0, REQ_NET, /*n_shader=*/1, /*n_mem=*/1,
                     config);
  int packet = 0;
  router.Push(0, 1, &packet, /*size=*/1, /*data_sectors=*/4);

  for (unsigned tick = 0; tick < 3; ++tick) {
    router.Advance();
    EXPECT_EQ(router.Pop(1), nullptr);
  }
  router.Advance();
  EXPECT_EQ(router.Pop(1), &packet);
  EXPECT_EQ(router.input_service_stats[0].accepted_data_sectors, 4u);
  EXPECT_EQ(router.input_service_stats[0].width_limited_ticks, 3u);
}

TEST(LocalInterconnectTest, OversizedPacketProgressesWithUnequalWidths) {
  inct_config config = NumericConfig(iSLIP, 1, 3);
  xbar_router router(/*router_id=*/0, REQ_NET, /*n_shader=*/1, /*n_mem=*/1,
                     config);
  int packet = 0;
  router.Push(0, 1, &packet, /*size=*/1, /*data_sectors=*/4);

  for (unsigned tick = 0; tick < 3; ++tick) {
    router.Advance();
    EXPECT_EQ(router.Pop(1), nullptr);
  }
  router.Advance();
  EXPECT_EQ(router.Pop(1), &packet);
}

TEST(LocalInterconnectTest, SmallPacketsCannotStealOversizedOutputCredit) {
  for (Arbiteration_type arbiter : {NAIVE_RR, iSLIP}) {
    inct_config config = NumericConfig(arbiter, /*input_width=*/4,
                                       /*output_width=*/1);
    xbar_router router(/*router_id=*/0, REQ_NET, /*n_shader=*/2, /*n_mem=*/1,
                       config);
    int oversized = 0;
    int small[8] = {};
    router.Push(0, 2, &oversized, /*size=*/1, /*data_sectors=*/4);
    for (unsigned i = 0; i < 8; ++i)
      router.Push(1, 2, &small[i], /*size=*/1, /*data_sectors=*/1);

    bool saw_oversized = false;
    for (unsigned tick = 0; tick < 4; ++tick) {
      router.Advance();
      for (void *packet = router.Pop(2); packet != nullptr;
           packet = router.Pop(2)) {
        if (packet == &oversized) saw_oversized = true;
      }
    }
    EXPECT_TRUE(saw_oversized);
  }
}

TEST(LocalInterconnectTest, SmallPacketsCannotStealOversizedInputCredit) {
  for (Arbiteration_type arbiter : {NAIVE_RR, iSLIP}) {
    inct_config config = NumericConfig(arbiter, /*input_width=*/1,
                                       /*output_width=*/4);
    xbar_router router(/*router_id=*/0, REQ_NET, /*n_shader=*/1, /*n_mem=*/2,
                       config);
    int oversized = 0;
    int small[8] = {};
    router.Push(0, 1, &oversized, /*size=*/1, /*data_sectors=*/4);
    for (unsigned i = 0; i < 8; ++i)
      router.Push(0, 2, &small[i], /*size=*/1, /*data_sectors=*/1);

    bool saw_oversized = false;
    for (unsigned tick = 0; tick < 4; ++tick) {
      router.Advance();
      for (unsigned output = 1; output <= 2; ++output) {
        for (void *packet = router.Pop(output); packet != nullptr;
             packet = router.Pop(output)) {
          if (packet == &oversized) saw_oversized = true;
        }
      }
    }
    EXPECT_TRUE(saw_oversized);
  }
}

TEST(LocalInterconnectTest,
     OutputCreditWaitDoesNotBlockAnotherVoqOnTheSameInput) {
  inct_config config = NumericConfig(NAIVE_RR, /*input_width=*/4,
                                     /*output_width=*/1);
  xbar_router router(/*router_id=*/0, REQ_NET, /*n_shader=*/1, /*n_mem=*/2,
                     config);
  int oversized = 0;
  int independent = 1;
  router.Push(0, 1, &oversized, /*size=*/1, /*data_sectors=*/4);
  router.Push(0, 2, &independent, /*size=*/1, /*data_sectors=*/1);

  router.Advance();

  EXPECT_EQ(router.Pop(1), nullptr);
  EXPECT_EQ(router.Pop(2), &independent);
}

TEST(LocalInterconnectTest, ControlPacketUsesAServiceSlot) {
  inct_config config = NumericConfig(iSLIP, 2, 2);
  xbar_router router(/*router_id=*/1, REPLY_NET, /*n_shader=*/1, /*n_mem=*/1,
                     config);
  int acknowledgements[3] = {};
  for (unsigned i = 0; i < 3; ++i)
    router.Push(/*input_deviceID=*/1, /*output_deviceID=*/0,
                &acknowledgements[i], /*size=*/1, /*data_sectors=*/0);

  router.Advance();
  EXPECT_EQ(PopCount(&router, 0), 2u);
  EXPECT_EQ(router.input_service_stats[1].accepted_data_sectors, 0u);
  EXPECT_EQ(router.input_service_stats[1].accepted_control_packets, 2u);
  router.Advance();
  EXPECT_EQ(router.Pop(0), &acknowledgements[2]);
}

TEST(LocalInterconnectTest, OutputBackpressurePreservesQueuedPacket) {
  inct_config config = NumericConfig(iSLIP, 4, 4);
  config.out_buffer_limit = 1;
  xbar_router router(/*router_id=*/0, REQ_NET, /*n_shader=*/1, /*n_mem=*/1,
                     config);
  int first = 1;
  int second = 2;
  router.Push(0, 1, &first, /*size=*/1, /*data_sectors=*/1);
  router.Push(0, 1, &second, /*size=*/1, /*data_sectors=*/1);

  router.Advance();
  EXPECT_EQ(router.Pop(1), &first);
  EXPECT_GE(router.output_service_stats[1].downstream_full_ticks, 1u);
  router.Advance();
  EXPECT_EQ(router.Pop(1), &second);
}

TEST(LocalInterconnectTest, VoqControlsNumericHeadOfLineBlocking) {
  for (unsigned use_voq : {0u, 1u}) {
    inct_config config = NumericConfig(iSLIP, 4, 4);
    config.use_voq = use_voq;
    config.out_buffer_limit = 1;
    xbar_router router(/*router_id=*/0, REQ_NET, /*n_shader=*/1, /*n_mem=*/2,
                       config);
    int blocker = 0;
    int blocked_head = 1;
    int independent_tail = 2;

    router.Push(0, 1, &blocker, /*size=*/1, /*data_sectors=*/1);
    router.Advance();
    ASSERT_EQ(router.Top(1), &blocker);
    router.Push(0, 1, &blocked_head, /*size=*/1, /*data_sectors=*/1);
    router.Push(0, 2, &independent_tail, /*size=*/1, /*data_sectors=*/1);

    router.Advance();

    EXPECT_EQ(router.Pop(2),
              use_voq ? static_cast<void *>(&independent_tail) : nullptr);
    EXPECT_EQ(router.Top(1), &blocker);
  }
}

TEST(LocalInterconnectTest,
     FullUnrelatedVoqDoesNotPreventOversizedPacketCredit) {
  for (Arbiteration_type arbiter : {NAIVE_RR, iSLIP}) {
    inct_config config = NumericConfig(arbiter, 1, 1);
    config.out_buffer_limit = 1;
    xbar_router router(/*router_id=*/0, REQ_NET, /*n_shader=*/1, /*n_mem=*/2,
                       config);
    int blocker = 0;
    int oversized = 1;
    int blocked = 2;

    router.Push(0, 2, &blocker, /*size=*/1, /*data_sectors=*/1);
    router.Advance();
    ASSERT_EQ(router.Top(2), &blocker);

    router.Push(0, 1, &oversized, /*size=*/1, /*data_sectors=*/4);
    router.Push(0, 2, &blocked, /*size=*/1, /*data_sectors=*/1);
    for (unsigned tick = 0; tick < 3; ++tick) {
      router.Advance();
      EXPECT_EQ(router.Pop(1), nullptr);
    }
    router.Advance();
    EXPECT_EQ(router.Pop(1), &oversized);
    EXPECT_EQ(router.Top(2), &blocker);
  }
}

TEST(LocalInterconnectTest, LegacyStatsRecordPerTickService) {
  inct_config config = NumericConfig(iSLIP, 0, 0);
  xbar_router router(/*router_id=*/0, REQ_NET, /*n_shader=*/1, /*n_mem=*/1,
                     config);
  int packets[2] = {};
  router.Push(0, 1, &packets[0], /*size=*/1, /*data_sectors=*/2);
  router.Push(0, 1, &packets[1], /*size=*/1, /*data_sectors=*/0);

  router.Advance();
  EXPECT_EQ(router.Pop(1), &packets[0]);
  router.Advance();
  EXPECT_EQ(router.Pop(1), &packets[1]);

  EXPECT_EQ(router.input_service_stats[0].service_ticks, 2u);
  EXPECT_EQ(router.input_service_stats[0].max_service_slots_per_tick, 2u);
  EXPECT_EQ(router.output_service_stats[1].service_ticks, 2u);
  EXPECT_EQ(router.output_service_stats[1].max_service_slots_per_tick, 2u);
}

TEST(LocalInterconnectTest, LegacyStatsAttributeInputAndOutputLimits) {
  inct_config config = NumericConfig(iSLIP, 0, 0);
  config.use_voq = 1;
  xbar_router router(/*router_id=*/0, REQ_NET, /*n_shader=*/1, /*n_mem=*/2,
                     config);
  int packets[2] = {};
  router.Push(0, 1, &packets[0], 1, 1);
  router.Push(0, 2, &packets[1], 1, 1);

  router.Advance();

  EXPECT_EQ(router.input_service_stats[0].width_limited_ticks, 1u);
  EXPECT_EQ(router.output_service_stats[1].width_limited_ticks, 0u);
  EXPECT_EQ(router.output_service_stats[2].width_limited_ticks, 0u);
}

TEST(LocalInterconnectTest, ArbitrationRotatesFairlyAcrossInputs) {
  for (Arbiteration_type arbiter : {NAIVE_RR, iSLIP}) {
    inct_config config = NumericConfig(arbiter, 1, 1);
    xbar_router router(/*router_id=*/0, REQ_NET, /*n_shader=*/3, /*n_mem=*/1,
                       config);
    int packets[6] = {};
    for (unsigned input = 0; input < 3; ++input) {
      router.Push(input, 3, &packets[2 * input], 1, 1);
      router.Push(input, 3, &packets[2 * input + 1], 1, 1);
    }
    for (unsigned tick = 0; tick < 3; ++tick) {
      router.Advance();
      ASSERT_NE(router.Pop(3), nullptr);
    }
    for (unsigned input = 0; input < 3; ++input)
      EXPECT_EQ(router.input_grants[input], 1u);
  }
}

TEST(LocalInterconnectTest, PerSmShaderPortsDoNotShareBuffer) {
  gpu_topology_t topo;
  topo.build(4, 4, 3);
  const unsigned sm0 = topo.global_sm_node_id(0);
  const unsigned sm1 = topo.global_sm_node_id(1);
  const unsigned gpc = topo.gpc_id_of_sm(1);
  const unsigned l2 = topo.global_l2_node_id(0);
  EXPECT_EQ(topo.gpc_id_of_sm(0), gpc);
  EXPECT_NE(sm0, sm1);
  EXPECT_NE(sm1, gpc);

  inct_config config{};
  config.in_buffer_limit = 1;
  config.out_buffer_limit = 8;
  config.subnets = 2;
  config.arbiter_algo = iSLIP;
  config.grant_cycles = 1;
  config.use_voq = 1;

  LocalInterconnect icnt(config);
  icnt.CreateInterconnect(topo.num_sms(), /*n_mem=*/1);

  int pkt0 = 0;
  int pkt1 = 1;
  EXPECT_TRUE(icnt.HasBuffer(sm0, 1));
  EXPECT_TRUE(icnt.HasBuffer(sm1, 1));
  icnt.Push(sm0, l2, &pkt0, 1);
  EXPECT_FALSE(icnt.HasBuffer(sm0, 1));
  EXPECT_TRUE(icnt.HasBuffer(sm1, 1));
  icnt.Push(sm1, l2, &pkt1, 1);
  EXPECT_FALSE(icnt.HasBuffer(sm1, 1));
}

TEST(LocalInterconnectTest, ReplyReturnsToRequesterSmNotGpc) {
  gpu_topology_t topo;
  topo.build(4, 4, 3);
  const unsigned sm1 = topo.global_sm_node_id(1);
  const unsigned gpc = topo.gpc_id_of_sm(1);
  const unsigned l2 = topo.global_l2_node_id(0);
  EXPECT_NE(sm1, gpc);

  inct_config config{};
  config.in_buffer_limit = 8;
  config.out_buffer_limit = 8;
  config.subnets = 2;
  config.arbiter_algo = iSLIP;
  config.grant_cycles = 1;
  config.use_voq = 1;
  config.multi_grant_reply = 1;

  xbar_router reply(/*router_id=*/1, REPLY_NET, topo.num_sms(), /*n_mem=*/1,
                    config);
  int pkt = 1;
  reply.Push(l2, sm1, &pkt, 1);
  reply.Advance();
  EXPECT_EQ(reply.Pop(sm1), &pkt);
  EXPECT_EQ(reply.Pop(gpc), nullptr);
}

TEST(LocalInterconnectTest, ReplyOutputCanAcceptTwoDifferentInputsPerCycle) {
  inct_config config{};
  config.in_buffer_limit = 8;
  config.out_buffer_limit = 8;
  config.subnets = 2;
  config.arbiter_algo = iSLIP;
  config.grant_cycles = 1;
  config.use_voq = 1;
  config.reply_output_grants_per_cycle = 2;

  xbar_router router(/*router_id=*/1, REPLY_NET, /*n_shader=*/1, /*n_mem=*/2,
                     config);
  int packet_from_input_1 = 1;
  int packet_from_input_2 = 2;
  router.Push(/*input_deviceID=*/1, /*output_deviceID=*/0,
              &packet_from_input_1, /*size=*/1);
  router.Push(/*input_deviceID=*/2, /*output_deviceID=*/0,
              &packet_from_input_2, /*size=*/1);

  router.Advance();

  EXPECT_EQ(router.Pop(0), &packet_from_input_1);
  EXPECT_EQ(router.Pop(0), &packet_from_input_2);
  EXPECT_EQ(router.input_grants[1], 1u);
  EXPECT_EQ(router.input_grants[2], 1u);
  EXPECT_EQ(router.output_grants[0], 2u);
}

TEST(LocalInterconnectTest, ReplyOutputWidthDoesNotWidenOneInput) {
  inct_config config{};
  config.in_buffer_limit = 8;
  config.out_buffer_limit = 8;
  config.subnets = 2;
  config.arbiter_algo = iSLIP;
  config.grant_cycles = 1;
  config.use_voq = 1;
  config.reply_output_grants_per_cycle = 2;

  xbar_router router(/*router_id=*/1, REPLY_NET, /*n_shader=*/1, /*n_mem=*/1,
                     config);
  int first_packet = 1;
  int second_packet = 2;
  router.Push(/*input_deviceID=*/1, /*output_deviceID=*/0, &first_packet,
              /*size=*/1);
  router.Push(/*input_deviceID=*/1, /*output_deviceID=*/0, &second_packet,
              /*size=*/1);

  router.Advance();

  EXPECT_EQ(router.Pop(0), &first_packet);
  EXPECT_EQ(router.Pop(0), nullptr);
  EXPECT_EQ(router.input_grants[1], 1u);
  EXPECT_EQ(router.output_grants[0], 1u);

  router.Advance();
  EXPECT_EQ(router.Pop(0), &second_packet);
}

}  // namespace
