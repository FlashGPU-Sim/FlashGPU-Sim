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

TEST(KernelInfoFrontend, TryCancelNextClusterOrdinaryLaunch) {
  kernel_info_t kernel(dim3(3, 1, 1), dim3(32, 1, 1), "clc_ordinary",
                       GPGPU_Context(), 0, 1);
  dim3 first(99, 99, 99);
  EXPECT_TRUE(kernel.try_cancel_next_cluster(&first));
  EXPECT_EQ(first.x, 0u);
  EXPECT_EQ(first.y, 0u);
  EXPECT_EQ(first.z, 0u);
  EXPECT_EQ(kernel.get_next_cta_id().x, 1u);

  EXPECT_TRUE(kernel.try_cancel_next_cluster(&first));
  EXPECT_EQ(first.x, 1u);
  EXPECT_TRUE(kernel.try_cancel_next_cluster(&first));
  EXPECT_EQ(first.x, 2u);
  EXPECT_TRUE(kernel.no_more_ctas_to_run());

  // Exhausted grid: cancellation fails and does not move the cursor.
  EXPECT_FALSE(kernel.try_cancel_next_cluster(&first));
  EXPECT_TRUE(kernel.no_more_ctas_to_run());
}

TEST(KernelInfoFrontend, TryCancelNextClusterClusterLaunch) {
  kernel_info_t kernel(dim3(4, 1, 1), dim3(32, 1, 1), "clc_cluster",
                       GPGPU_Context(), 0, 1);
  kernel.set_cluster_launch(dim3(2, 1, 1));
  dim3 first(99, 99, 99);
  EXPECT_TRUE(kernel.try_cancel_next_cluster(&first));
  EXPECT_EQ(first.x, 0u);
  // Whole cluster skipped; cursor lands on the next cluster boundary.
  EXPECT_EQ(kernel.get_next_cta_id().x, 2u);
  EXPECT_TRUE(kernel.try_cancel_next_cluster(&first));
  EXPECT_EQ(first.x, 2u);
  EXPECT_TRUE(kernel.no_more_ctas_to_run());
  EXPECT_FALSE(kernel.try_cancel_next_cluster(&first));
}

TEST(KernelInfoFrontend, TryCancelNextClusterPartiallyIssuedCluster) {
  kernel_info_t kernel(dim3(4, 1, 1), dim3(32, 1, 1), "clc_partial",
                       GPGPU_Context(), 0, 1);
  kernel.set_cluster_launch(dim3(2, 1, 1));
  // First CTA of the first cluster issues normally.
  kernel.increment_cta_id();
  EXPECT_EQ(kernel.get_next_cta_id().x, 1u);
  dim3 first(99, 99, 99);
  // The started cluster cannot be canceled and the cursor must not move:
  // its remaining CTA still has to issue.
  EXPECT_FALSE(kernel.try_cancel_next_cluster(&first));
  EXPECT_EQ(kernel.get_next_cta_id().x, 1u);
  // Once the started cluster is fully issued, the next cluster cancels.
  kernel.increment_cta_id();
  EXPECT_TRUE(kernel.try_cancel_next_cluster(&first));
  EXPECT_EQ(first.x, 2u);
  EXPECT_TRUE(kernel.no_more_ctas_to_run());
}
