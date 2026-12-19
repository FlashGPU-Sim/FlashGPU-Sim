#include <gtest/gtest.h>
#include <cstring>
#include <new>

#include "libcuda/gpgpu_context.h"
#include "src/kernel_info.h"

TEST(KernelInfoFrontend, NativeLaunchStartsWithoutClusterState) {
  // Reused heap storage must not turn an ordinary native launch into a
  // cluster launch that the per-SM dispatcher silently skips.
  alignas(kernel_info_t) unsigned char storage[sizeof(kernel_info_t)];
  for (int fill : {0, 0xff}) {
    std::memset(storage, fill, sizeof(storage));
    auto *kernel = new (storage) kernel_info_t(
        dim3(2, 1, 1), dim3(32, 1, 1), "native_launch_defaults",
        GPGPU_Context(), 0, 1);
    EXPECT_FALSE(kernel->is_cluster_launch());
    EXPECT_EQ(kernel->get_ctas_per_cluster(), 1u);
    EXPECT_EQ(kernel->get_cluster_dim().x, 0u);
    EXPECT_FALSE(kernel->has_open_tb_cluster());
    EXPECT_EQ(kernel->open_tb_phys_cluster(), (unsigned)-1);
    EXPECT_EQ(kernel->open_tb_cluster_group(), (unsigned)-1);
    kernel->increment_cta_id();
    EXPECT_EQ(kernel->get_next_cta_id().x, 1u);
    kernel->~kernel_info_t();
  }
}

#include <mutex>
#include <set>
#include <thread>
#include <vector>

namespace {
kernel_info_t *make_kernel(dim3 grid, dim3 cluster) {
  auto *kernel = new kernel_info_t(grid, dim3(32, 1, 1), "clc_cursor",
                                   GPGPU_Context(), 0, 1);
  if (cluster.x || cluster.y || cluster.z) kernel->set_cluster_launch(cluster);
  return kernel;
}
}  // namespace

TEST(KernelInfoFrontend, TryCancelOrdinaryLaunchSkipsSingleCtas) {
  kernel_info_t *kernel = make_kernel(dim3(3, 1, 1), dim3(0, 0, 0));
  kernel->increment_cta_id();  // CTA 0 issued (the requester).
  dim3 first;
  ASSERT_TRUE(kernel->try_cancel_next_cluster(&first));
  EXPECT_EQ(first.x, 1u);
  ASSERT_TRUE(kernel->try_cancel_next_cluster(&first));
  EXPECT_EQ(first.x, 2u);
  EXPECT_FALSE(kernel->try_cancel_next_cluster(&first));
  EXPECT_TRUE(kernel->no_more_ctas_to_run());
  EXPECT_FALSE(kernel->try_cancel_next_cluster(nullptr));
  delete kernel;
}

TEST(KernelInfoFrontend, TryCancelClusterLaunchSkipsWholeClusters) {
  kernel_info_t *kernel = make_kernel(dim3(8, 2, 1), dim3(2, 2, 1));
  // Issue the whole first cluster (2x2), then cancel the next one.
  for (int i = 0; i < 4; ++i) kernel->increment_cta_id();
  dim3 first;
  ASSERT_TRUE(kernel->try_cancel_next_cluster(&first));
  EXPECT_EQ(first.x, 2u);
  EXPECT_EQ(first.y, 0u);
  // Cursor is now at the following cluster; cancel it too.
  ASSERT_TRUE(kernel->try_cancel_next_cluster(&first));
  EXPECT_EQ(first.x, 4u);
  // Issue one CTA of the last cluster: partial, must decline.
  kernel->increment_cta_id();
  EXPECT_FALSE(kernel->try_cancel_next_cluster(&first));
  delete kernel;
}

TEST(KernelInfoFrontend, TryCancelDeclinesNonDivisibleClusterGrid) {
  kernel_info_t *kernel = make_kernel(dim3(6, 1, 1), dim3(4, 1, 1));
  dim3 first;
  EXPECT_FALSE(kernel->try_cancel_next_cluster(&first));
  delete kernel;
}

TEST(KernelInfoFrontend, TryCancelConcurrentClaimsAreUnique) {
  kernel_info_t *kernel = make_kernel(dim3(64, 1, 1), dim3(2, 1, 1));
  std::mutex mutex;
  std::set<unsigned> claimed;
  std::vector<std::thread> threads;
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back([&] {
      dim3 first;
      while (kernel->try_cancel_next_cluster(&first)) {
        std::lock_guard<std::mutex> lock(mutex);
        EXPECT_TRUE(claimed.insert(first.x).second);
        EXPECT_EQ(first.x % 2, 0u);
      }
    });
  }
  for (auto &thread : threads) thread.join();
  EXPECT_EQ(claimed.size(), 32u);
  delete kernel;
}
