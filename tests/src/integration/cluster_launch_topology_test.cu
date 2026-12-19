// Thread-block cluster launch with DSM barrier on a heterogeneous
// cluster-visible GPC topology (e.g. the measured H100 SXM skyline in
// configs/SM90_H100). Skips where cores-per-cluster or DSM support is
// insufficient.
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <set>
#include <vector>

#include "common/gpgpusim_config_topology.h"

namespace {

__global__ void __cluster_dims__(4, 1, 1) cluster_kernel(int *out) {
  __shared__ int tile;
  unsigned rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  if (threadIdx.x == 0)
    tile = static_cast<int>(blockIdx.x / 4) * 100 + static_cast<int>(rank) + 10;
  asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (threadIdx.x == 0) {
    int sum = 0;
    for (unsigned peer = 0; peer < 4; ++peer) {
      unsigned addr;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                   : "=r"(addr)
                   : "r"(static_cast<unsigned>(__cvta_generic_to_shared(&tile))),
                     "r"(peer));
      int v;
      asm volatile("ld.shared::cluster.s32 %0, [%1];" : "=r"(v) : "r"(addr));
      sum += v;
    }
    out[blockIdx.x] = sum;
  }
  // No CTA may exit while a peer can still read its shared tile.
  asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}

TEST(ClusterLaunch, FourCtaClusterDsmBarrier) {
  SKIP_IF_N_CORES_PER_CLUSTER_LT(4);
  SKIP_IF_CLUSTER_NOC_OFF();
  int *dout;
  ASSERT_EQ(cudaMalloc(&dout, 8 * 4), cudaSuccess);
  ASSERT_EQ(cudaMemset(dout, 0, 8 * 4), cudaSuccess);
  cluster_kernel<<<8, 32>>>(dout);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<int> out(8);
  ASSERT_EQ(cudaMemcpy(out.data(), dout, 32, cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int i = 0; i < 8; ++i)
    EXPECT_EQ(out[i], (i < 4 ? 0 : 400) + 10 + 11 + 12 + 13) << i;
  cudaFree(dout);
}

template <int CLUSTER>
__global__ void __cluster_dims__(CLUSTER, 1, 1)
    cluster_smid_kernel(int *out) {
  if (threadIdx.x == 0) {
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    out[blockIdx.x] = static_cast<int>(smid);
  }
  asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}

// Cluster CTAs occupy distinct SMs of one GPC group: a group smaller than
// the cluster must never host it by stacking CTAs on its SMs. With a
// large grid the scheduler visits every group, including any small
// groups in a heterogeneous topology.
template <int CLUSTER>
void expect_distinct_sms_per_cluster() {
  const int blocks = 256;
  if (CLUSTER > 8) {
    ASSERT_EQ(cudaFuncSetAttribute(
                  (const void *)cluster_smid_kernel<CLUSTER>,
                  cudaFuncAttributeNonPortableClusterSizeAllowed, 1),
              cudaSuccess);
  }
  int *dout;
  ASSERT_EQ(cudaMalloc(&dout, blocks * 4), cudaSuccess);
  cluster_smid_kernel<CLUSTER><<<blocks, 32>>>(dout);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<int> out(blocks);
  ASSERT_EQ(cudaMemcpy(out.data(), dout, blocks * 4, cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int base = 0; base < blocks; base += CLUSTER) {
    std::set<int> sms(out.begin() + base, out.begin() + base + CLUSTER);
    EXPECT_EQ(static_cast<int>(sms.size()), CLUSTER)
        << "cluster at block " << base << " stacked CTAs on one SM";
  }
  cudaFree(dout);
}

TEST(ClusterLaunch, Cluster8CtasOnDistinctSms) {
  SKIP_IF_N_CORES_PER_CLUSTER_LT(8);
  SKIP_IF_CLUSTER_NOC_OFF();
  expect_distinct_sms_per_cluster<8>();
}

TEST(ClusterLaunch, Cluster16CtasOnDistinctSms) {
  SKIP_IF_N_CORES_PER_CLUSTER_LT(16);
  SKIP_IF_CLUSTER_NOC_OFF();
  expect_distinct_sms_per_cluster<16>();
}

}  // namespace
