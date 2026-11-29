#include <gtest/gtest.h>
#include "gpgpu-sim/flash/shared_fence_ordering.h"
using flash_gpgpu_sim::shared_fence_ordering;

TEST(SharedFenceOrdering, WaitsForServiceAndVisibility) {
  shared_fence_ordering s;
  s.issue_store(3);
  s.fence(3, false);
  EXPECT_FALSE(s.ready(1, 1000, true));
  s.complete_store(3, 512);
  EXPECT_FALSE(s.ready(3, 511, true));
  EXPECT_TRUE(s.ready(3, 512, true));
}
TEST(SharedFenceOrdering, UnfencedSiblingCanMakeProgress) {
  shared_fence_ordering s;
  s.issue_store(0xffff);
  s.fence(0xffff, false);
  EXPECT_FALSE(s.ready(1, 1000, true));
  EXPECT_TRUE(s.ready(0xffff0000, 0, true));
  s.issue_store(0xffff0000);
  s.complete_store(0xffff, 100);
  EXPECT_TRUE(s.ready(0xffffffff, 100, true));
}
TEST(SharedFenceOrdering, ConsumedFenceDoesNotOrderFutureStores) {
  shared_fence_ordering s;
  s.issue_store(1);
  s.fence(1, false);
  s.complete_store(1, 100);
  ASSERT_TRUE(s.ready(1, 100, true));
  s.retire(1);
  s.issue_store(1);
  EXPECT_TRUE(s.ready(1, 100, true));
  s.fence(1, false);
  EXPECT_FALSE(s.ready(1, 100, true));
}
TEST(SharedFenceOrdering, ProxyVisibilityAndConsecutiveFences) {
  shared_fence_ordering s;
  s.issue_store(3);
  s.fence(3, false);
  s.fence(3, true);
  s.complete_store(3, 100);
  EXPECT_FALSE(s.ready(1, 100, false));
  EXPECT_TRUE(s.ready(1, 100, true));
  s.retire(1);
  EXPECT_TRUE(s.ready(1, 100, false));
  EXPECT_FALSE(s.ready(2, 100, false));
}
TEST(SharedFenceOrdering, EmptyMaskAndFreshWarpHaveNoObligation) {
  shared_fence_ordering s;
  s.issue_store(0);
  s.fence(0, true);
  EXPECT_TRUE(s.ready(~0u, 0, false));
  s.fence(1, false);
  EXPECT_TRUE(s.ready(1, 0, false));
}
