// Distributed shared memory (DSM) functional tests for intra-cluster NoC.
//
// Requires a GPC with at least two SMs and -gpgpu_dsm_enable 1.
// Those cases skip on SM120_RTX5090. SM90_H200 can run them.
//
// Cross-rank coordination uses mbarrier (not bare smem spin-waits). Under
// PTX functional-first simulation, spinning on peer smem before the peer has
// issued hangs the simulator; mbarrier try_wait is interest-list based.
//
// Important: never mix __syncthreads with a single-thread try_wait in the
// same CTA — other threads waiting at bar.sync deadlock with tid0 in try_wait.

#include <cuda.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "common/cluster_launch.h"
#include "common/gpgpusim_config_topology.h"

// Defined by the simulator libcudart. The test binary links the system
// libcudart, so this stays weak and binds when the simulator library loads.
extern "C" __attribute__((weak)) void flashgpu_set_cluster_fatal_observer(
    void (*observer)(const char *message));

namespace {

// mapa.u64: map generic shared pointer into target CTA rank (returns generic).
// Prefer u64: 32-bit shared form cannot hold full generic windows on large SMs.
__device__ __forceinline__ unsigned long long mapa_u64(void *local,
                                                        unsigned rank) {
  unsigned long long out = 0;
  unsigned long long in = reinterpret_cast<unsigned long long>(local);
  asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(out) : "l"(in), "r"(rank));
  return out;
}

__device__ __forceinline__ uint32_t *mapa_shared_rank(uint32_t *local,
                                                       unsigned rank) {
  return reinterpret_cast<uint32_t *>(mapa_u64(local, rank));
}

__device__ __forceinline__ void mbarrier_init_local(unsigned long long *bar,
                                                    unsigned expected) {
  uint32_t p = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(p),
               "r"(expected));
}

__device__ __forceinline__ void mbarrier_arrive_remote(unsigned long long bar_g,
                                                       unsigned count) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;\n" ::"l"(bar_g),
               "r"(count));
}

__device__ __forceinline__ void mbarrier_try_wait_local(unsigned long long *bar,
                                                        int parity) {
  uint32_t p = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile("{\n"
               ".reg .pred P1;\n"
               "LAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@!P1 bra.uni LAB_WAIT;\n"
               "}\n" ::"r"(p),
               "r"(parity));
}

// ---------------------------------------------------------------------------
// Self-mapa: single CTA maps its own smem rank 0 (no peer / NoC required).
// ---------------------------------------------------------------------------
__global__ void dsm_self_mapa_kernel(uint32_t *out) {
  __shared__ uint32_t smem[4];
  if (threadIdx.x == 0) {
    smem[0] = 0x11223344u;
    uint32_t *mapped = mapa_shared_rank(smem, /*rank=*/0);
    out[0] = mapped[0];
  }
}

// ---------------------------------------------------------------------------
// Remote store: rank 0 writes into rank 1 smem via mapa; rank 1 waits on a
// local mbarrier that rank 0 arrives remotely after the store.
//
// Only tid0 participates (no bar.sync after try_wait).
// Order:
//   rank1: init bar (expect 1), publish ready flag, try_wait, read smem
//   rank0: wait ready, write out[0]=1 (progress), mapa+store, remote arrive,
//          stay alive until the consumer has read (deliver-only store)
// ---------------------------------------------------------------------------
__global__ void dsm_peer_store_kernel(uint32_t *out, volatile int *ready) {
  __shared__ uint32_t smem[32];
  __shared__ unsigned long long bar;
  const int rank = blockIdx.x;
  const int tid = threadIdx.x;

  if (tid == 0)
    smem[0] = 0;
  // No __syncthreads after this — only tid0 continues.

  if (rank == 1 && tid == 0) {
    mbarrier_init_local(&bar, 1);
    ready[0] = 1;
    __threadfence_system();
    mbarrier_try_wait_local(&bar, 0);
    out[1] = smem[0];
    ready[1] = 1;
    __threadfence_system();
  }

  if (rank == 0 && tid == 0) {
    while (ready[0] == 0) {
    }
    out[0] = 1;  // progress: past ready handshake
    __threadfence_system();
    uint32_t *remote = mapa_shared_rank(smem, /*rank=*/1);
    remote[0] = 0xCAFEBABEu;
    unsigned long long remote_bar = mapa_u64(&bar, /*rank=*/1);
    mbarrier_arrive_remote(remote_bar, 1);
    while (ready[1] == 0) {
    }
    out[0] = 2;  // done: store + arrive issued and consumer read
  }
}

// ---------------------------------------------------------------------------
// Remote load: rank 0 fills smem; rank 1 loads via mapa after rank 0 arrives
// on rank 1's mbarrier. Only tid0 on each rank participates.
//
// Rank 0 must stay alive until rank 1 finishes the load — mapa looks up the
// peer CTA by active cluster rank and aborts if that CTA has already exited.
// ---------------------------------------------------------------------------
__global__ void dsm_remote_load_kernel(uint32_t *out, volatile int *ready) {
  __shared__ uint32_t smem[32];
  __shared__ unsigned long long bar;
  const int rank = blockIdx.x;
  const int tid = threadIdx.x;

  if (tid == 0)
    smem[0] = 0;  // clear any recycled-slot residue

  if (rank == 1 && tid == 0) {
    mbarrier_init_local(&bar, 1);
    ready[0] = 1;
    __threadfence_system();
    mbarrier_try_wait_local(&bar, 0);
    uint32_t *remote = mapa_shared_rank(smem, /*rank=*/0);
    out[1] = remote[0];
    ready[1] = 1;  // allow producer to exit
    __threadfence_system();
  }

  if (rank == 0 && tid == 0) {
    while (ready[0] == 0) {
    }
    smem[0] = 0xA0000007u;
    // Self-mapa sanity on producer side.
    uint32_t *self = mapa_shared_rank(smem, /*rank=*/0);
    out[0] = self[0];
    unsigned long long remote_bar = mapa_u64(&bar, /*rank=*/1);
    mbarrier_arrive_remote(remote_bar, 1);
    // Stay alive until consumer has completed remote load + mapa.
    while (ready[1] == 0) {
    }
  }
}

class DsmTest : public ::testing::Test {};

TEST_F(DsmTest, SelfMapaLocal) {
  uint32_t *d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_out, 0, sizeof(uint32_t)), cudaSuccess);
  dim3 grid(1), block(32), cluster(1, 1, 1);
  void *args[] = {&d_out};
  ASSERT_EQ(flash_test::launch_kernel_with_cluster(
                (const void *)dsm_self_mapa_kernel, grid, block, cluster, args),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint32_t h = 0;
  ASSERT_EQ(cudaMemcpy(&h, d_out, sizeof(h), cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_out);
  EXPECT_EQ(h, 0x11223344u);
}

TEST_F(DsmTest, RemoteStoreToPeer_TwoCtas) {
  SKIP_IF_N_CORES_PER_CLUSTER_LT(2);
  constexpr int kRanks = 2;
  uint32_t *d_out = nullptr;
  int *d_ready = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, kRanks * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_ready, 4 * sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_out, 0, kRanks * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_ready, 0, 4 * sizeof(int)), cudaSuccess);

  dim3 grid(kRanks), block(32), cluster(kRanks, 1, 1);
  void *args[] = {&d_out, &d_ready};
  ASSERT_EQ(flash_test::launch_kernel_with_cluster(
                (const void *)dsm_peer_store_kernel, grid, block, cluster,
                args),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<uint32_t> h(kRanks, 0);
  ASSERT_EQ(cudaMemcpy(h.data(), d_out, kRanks * sizeof(uint32_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_out);
  cudaFree(d_ready);

  EXPECT_GE(h[0], 1u) << "rank0 never passed ready handshake (out[0]=" << h[0]
                      << ")";
  EXPECT_EQ(h[0], 2u) << "rank0 did not finish store+arrive (out[0]=" << h[0]
                      << ")";
  EXPECT_EQ(h[1], 0xCAFEBABEu) << "remote store via mapa not visible on peer";
}

TEST_F(DsmTest, RemoteLoadFromPeer_TwoCtas) {
  SKIP_IF_N_CORES_PER_CLUSTER_LT(2);
  constexpr int kRanks = 2;
  uint32_t *d_out = nullptr;
  int *d_ready = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, kRanks * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_ready, 4 * sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_out, 0, kRanks * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_ready, 0, 4 * sizeof(int)), cudaSuccess);

  dim3 grid(kRanks), block(32), cluster(kRanks, 1, 1);
  void *args[] = {&d_out, &d_ready};
  ASSERT_EQ(flash_test::launch_kernel_with_cluster(
                (const void *)dsm_remote_load_kernel, grid, block, cluster,
                args),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<uint32_t> h(kRanks, 0);
  ASSERT_EQ(cudaMemcpy(h.data(), d_out, kRanks * sizeof(uint32_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_out);
  cudaFree(d_ready);

  EXPECT_EQ(h[0], 0xA0000007u) << "producer self-mapa / local fill failed";
  EXPECT_EQ(h[1], 0xA0000007u) << "remote load via mapa not visible on peer";
}

// ---------------------------------------------------------------------------
// Remote atom.add: rank 0 mapa's rank 1 smem and atomicAdds; rank 1 waits
// on a local mbarrier then reads the sum. The issuer's own smem must stay
// the local sentinel (not the peer sum).
// ---------------------------------------------------------------------------
__global__ void dsm_remote_atom_kernel(uint32_t *out, volatile int *ready) {
  __shared__ uint32_t smem[32];
  __shared__ unsigned long long bar;
  const int rank = blockIdx.x;
  const int tid = threadIdx.x;

  if (tid == 0)
    smem[0] = 0;

  if (rank == 1 && tid == 0) {
    mbarrier_init_local(&bar, 1);
    ready[0] = 1;
    __threadfence_system();
    mbarrier_try_wait_local(&bar, 0);
    out[1] = smem[0];
    ready[1] = 1;
    __threadfence_system();
  }

  if (rank == 0 && tid == 0) {
    while (ready[0] == 0) {
    }
    smem[0] = 0x11111111u;
    uint32_t *remote = mapa_shared_rank(smem, /*rank=*/1);
    atomicAdd(remote, 5u);
    atomicAdd(remote, 13u);
    out[0] = smem[0];
    unsigned long long remote_bar = mapa_u64(&bar, /*rank=*/1);
    mbarrier_arrive_remote(remote_bar, 1);
    while (ready[1] == 0) {
    }
  }
}

TEST_F(DsmTest, RemoteAtomicAdd_TwoCtas) {
  SKIP_IF_N_CORES_PER_CLUSTER_LT(2);
  constexpr int kRanks = 2;
  uint32_t *d_out = nullptr;
  int *d_ready = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, kRanks * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_ready, 4 * sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_out, 0, kRanks * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_ready, 0, 4 * sizeof(int)), cudaSuccess);

  dim3 grid(kRanks), block(32), cluster(kRanks, 1, 1);
  void *args[] = {&d_out, &d_ready};
  ASSERT_EQ(flash_test::launch_kernel_with_cluster(
                (const void *)dsm_remote_atom_kernel, grid, block, cluster,
                args),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<uint32_t> h(kRanks, 0);
  ASSERT_EQ(cudaMemcpy(h.data(), d_out, kRanks * sizeof(uint32_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_out);
  cudaFree(d_ready);

  EXPECT_EQ(h[0], 0x11111111u)
      << "remote atom.add mutated the issuer's local smem (local alias)";
  EXPECT_EQ(h[1], 18u) << "peer smem did not see atomicAdd 5+13 via mapa";
}

// ---------------------------------------------------------------------------
// clusterDim=4 — rank 0 stores a distinct word into each peer.
// multi-peer fan-out is the same kernel (1 producer, 3 consumers).
// ---------------------------------------------------------------------------
__global__ void dsm_cluster4_fanout_kernel(uint32_t *out, volatile int *ready) {
  __shared__ uint32_t smem[8];
  __shared__ unsigned long long bar;
  const int rank = blockIdx.x;
  const int tid = threadIdx.x;

  if (tid == 0)
    smem[0] = 0;

  if (rank != 0 && tid == 0) {
    mbarrier_init_local(&bar, 1);
    ready[rank] = 1;
    __threadfence_system();
    mbarrier_try_wait_local(&bar, 0);
    out[rank] = smem[0];
    ready[rank + 4] = 1;
    __threadfence_system();
  }

  if (rank == 0 && tid == 0) {
    while (ready[1] == 0 || ready[2] == 0 || ready[3] == 0) {
    }
    out[0] = 1;
    __threadfence_system();
    for (unsigned r = 1; r < 4; r++) {
      uint32_t *remote = mapa_shared_rank(smem, r);
      remote[0] = 0xC0FFE000u + r;
      unsigned long long remote_bar = mapa_u64(&bar, r);
      mbarrier_arrive_remote(remote_bar, 1);
    }
    out[0] = 2;
    while (ready[5] == 0 || ready[6] == 0 || ready[7] == 0) {
    }
  }
}

TEST_F(DsmTest, RemoteStoreCluster4_Fanout) {
  SKIP_IF_N_CORES_PER_CLUSTER_LT(4);
  constexpr int kRanks = 4;
  uint32_t *d_out = nullptr;
  int *d_ready = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, kRanks * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_ready, 8 * sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_out, 0, kRanks * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_ready, 0, 8 * sizeof(int)), cudaSuccess);

  dim3 grid(kRanks), block(32), cluster(kRanks, 1, 1);
  void *args[] = {&d_out, &d_ready};
  ASSERT_EQ(flash_test::launch_kernel_with_cluster(
                (const void *)dsm_cluster4_fanout_kernel, grid, block, cluster,
                args),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<uint32_t> h(kRanks, 0);
  ASSERT_EQ(cudaMemcpy(h.data(), d_out, kRanks * sizeof(uint32_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_out);
  cudaFree(d_ready);

  EXPECT_EQ(h[0], 2u);
  EXPECT_EQ(h[1], 0xC0FFE001u);
  EXPECT_EQ(h[2], 0xC0FFE002u);
  EXPECT_EQ(h[3], 0xC0FFE003u);
}

// ---------------------------------------------------------------------------
// first cluster writes MAGIC via mapa and exits; a second launch on
// the same ranks must not see a late NoC deliver of MAGIC after it clears
// smem (drop_messages_to_cta + NULL smem on recycled slots).
// ---------------------------------------------------------------------------
__global__ void dsm_stale_writer_kernel(volatile int *ready) {
  __shared__ uint32_t smem[4];
  __shared__ unsigned long long bar;
  const int rank = blockIdx.x;
  const int tid = threadIdx.x;
  if (tid != 0)
    return;
  smem[0] = 0;
  if (rank == 1) {
    mbarrier_init_local(&bar, 1);
    ready[0] = 1;
    __threadfence_system();
    mbarrier_try_wait_local(&bar, 0);
  } else {
    while (ready[0] == 0) {
    }
    uint32_t *remote = mapa_shared_rank(smem, 1);
    remote[0] = 0xDEADBEEFu;
    unsigned long long remote_bar = mapa_u64(&bar, 1);
    mbarrier_arrive_remote(remote_bar, 1);
  }
}

__global__ void dsm_stale_occupant_kernel(uint32_t *out) {
  __shared__ uint32_t smem[4];
  if (threadIdx.x == 0 && blockIdx.x == 1) {
    smem[0] = 0x11111111u;
    out[0] = smem[0];
  }
}

TEST_F(DsmTest, DropOnCtaExit_NoStalePayload) {
  SKIP_IF_N_CORES_PER_CLUSTER_LT(2);
  int *d_ready = nullptr;
  uint32_t *d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_ready, sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_ready, 0, sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_out, 0, sizeof(uint32_t)), cudaSuccess);

  dim3 grid(2), block(32), cluster(2, 1, 1);
  void *args1[] = {&d_ready};
  ASSERT_EQ(flash_test::launch_kernel_with_cluster(
                (const void *)dsm_stale_writer_kernel, grid, block, cluster,
                args1),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  void *args2[] = {&d_out};
  ASSERT_EQ(flash_test::launch_kernel_with_cluster(
                (const void *)dsm_stale_occupant_kernel, grid, block, cluster,
                args2),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  uint32_t h = 0;
  ASSERT_EQ(cudaMemcpy(&h, d_out, sizeof(h), cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_ready);
  cudaFree(d_out);
  EXPECT_EQ(h, 0x11111111u) << "recycled CTA smem was overwritten by a stale "
                               "NoC DSM_STORE (expected drop_messages_to_cta)";
}

// ---------------------------------------------------------------------------
// mapa.u32 cannot hold the 64-bit generic shared window
// (SHARED_GENERIC_START is > 2^32). u64 self-mapa still works.
// ---------------------------------------------------------------------------
__device__ __forceinline__ unsigned mapa_u32(void *local, unsigned rank) {
  unsigned out = 0;
  unsigned in = static_cast<unsigned>(reinterpret_cast<unsigned long long>(local));
  asm volatile("mapa.u32 %0, %1, %2;\n" : "=r"(out) : "r"(in), "r"(rank));
  return out;
}

__global__ void dsm_mapa_width_kernel(unsigned long long *out) {
  __shared__ uint32_t smem[4];
  if (threadIdx.x == 0) {
    smem[0] = 0xA5A5A5A5u;
    unsigned long long u64 = mapa_u64(smem, /*rank=*/0);
    unsigned u32 = mapa_u32(smem, /*rank=*/0);
    out[0] = u64;
    out[1] = static_cast<unsigned long long>(u32);
    out[2] = *reinterpret_cast<uint32_t *>(u64);
  }
}

TEST_F(DsmTest, MapaU64WorksU32TruncatesGenericWindow) {
  unsigned long long *d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, 3 * sizeof(unsigned long long)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_out, 0, 3 * sizeof(unsigned long long)), cudaSuccess);
  dim3 grid(1), block(32), cluster(1, 1, 1);
  void *args[] = {&d_out};
  ASSERT_EQ(flash_test::launch_kernel_with_cluster(
                (const void *)dsm_mapa_width_kernel, grid, block, cluster,
                args),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  unsigned long long h[3] = {};
  ASSERT_EQ(cudaMemcpy(h, d_out, sizeof(h), cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_out);
  EXPECT_EQ(h[2], 0xA5A5A5A5ull) << "mapa.u64 self-map must read local smem";
  EXPECT_NE(h[0], h[1]) << "mapa.u32 should truncate the 64-bit generic window "
                           "(SHARED_GENERIC_START > 2^32); do not use u32";
  EXPECT_GT(h[0], 0xffffffffull);
}

// Rank 0 arrives on rank 1's mbarrier and exits. Rank 1 then maps rank 0.
// Mapping a cluster rank whose CTA is gone must abort, not alias local smem.
// Handshake is mbarrier (a global spin before the peer has issued hangs).
__global__ void dsm_mapa_after_peer_exit_kernel(volatile int *ready) {
  __shared__ uint32_t smem[4];
  __shared__ unsigned long long bar;
  const int rank = blockIdx.x;
  const int tid = threadIdx.x;
  if (tid != 0)
    return;

  if (rank == 1) {
    mbarrier_init_local(&bar, 1);
    ready[0] = 1;
    __threadfence_system();
    mbarrier_try_wait_local(&bar, 0);
    // With zero-latency DSM transport the arrive can be delivered before
    // the producer CTA has retired; give it time to exit so the mapa
    // below really targets a gone CTA.
    const unsigned long long start = clock64();
    while (clock64() - start < 20000ull) {
    }
    (void)mapa_u64(smem, /*rank=*/0);
    return;
  }

  while (ready[0] == 0) {
  }
  unsigned long long remote_bar = mapa_u64(&bar, /*rank=*/1);
  mbarrier_arrive_remote(remote_bar, 1);
}

std::string g_mapa_exit_fatal;

void note_mapa_exit_fatal(const char *message) {
  g_mapa_exit_fatal = message ? message : "";
}

void run_mapa_after_peer_exit() {
  int *d_ready = nullptr;
  if (cudaMalloc(&d_ready, sizeof(int)) != cudaSuccess) {
    g_mapa_exit_fatal = "alloc failed";
    return;
  }
  if (cudaMemset(d_ready, 0, sizeof(int)) != cudaSuccess) {
    g_mapa_exit_fatal = "memset failed";
    return;
  }
  dim3 grid(2), block(32), cluster(2, 1, 1);
  void *args[] = {&d_ready};
  if (flash_test::launch_kernel_with_cluster(
          (const void *)dsm_mapa_after_peer_exit_kernel, grid, block, cluster,
          args) != cudaSuccess) {
    g_mapa_exit_fatal = "launch failed";
    return;
  }
  if (cudaDeviceSynchronize() != cudaSuccess &&
      g_mapa_exit_fatal.find("not an active CTA") == std::string::npos)
    g_mapa_exit_fatal = "synchronize failed";
  cudaFree(d_ready);
}

TEST_F(DsmTest, MapaAfterProducerExit_FailsLoud) {
  SKIP_IF_N_CORES_PER_CLUSTER_LT(2);
  // The observer checks the abort string. It does not prove abort() teardown.
  g_mapa_exit_fatal.clear();
  ASSERT_TRUE(flashgpu_set_cluster_fatal_observer != nullptr);
  flashgpu_set_cluster_fatal_observer(note_mapa_exit_fatal);
  struct ClearObserver {
    ~ClearObserver() { flashgpu_set_cluster_fatal_observer(nullptr); }
  } clear_observer;
  run_mapa_after_peer_exit();
  EXPECT_NE(g_mapa_exit_fatal.find("not an active CTA"), std::string::npos)
      << g_mapa_exit_fatal;
}

// ---------------------------------------------------------------------------
// Delayed store visibility (code default is 0; env pins it for this process).
// Consumer parks (try_wait timeout — not a peer-smem spin), snapshots local
// smem once, then try_waits for the real arrive. After try_wait the payload
// must be visible. The first snapshot must not assume instant visibility.
// ---------------------------------------------------------------------------
struct DsmStoreImmediateEnv {
  explicit DsmStoreImmediateEnv(const char *val) {
    setenv("FLASHGPU_DSM_STORE_IMMEDIATE", val, 1);
  }
  ~DsmStoreImmediateEnv() { unsetenv("FLASHGPU_DSM_STORE_IMMEDIATE"); }
};

__device__ __forceinline__ unsigned
mbarrier_try_wait_parity_timeout(uint32_t bar_ptr, unsigned parity,
                                 unsigned timeout) {
  unsigned done = 0;
  asm volatile("{\n"
               ".reg .pred P1;\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2, %3;\n"
               "selp.u32 %0, 1, 0, P1;\n"
               "}\n"
               : "=r"(done)
               : "r"(bar_ptr), "r"(parity), "r"(timeout));
  return done;
}

__global__ void dsm_delayed_store_visibility_kernel(uint32_t *out,
                                                    volatile int *hs) {
  __shared__ uint32_t smem[32];
  __shared__ unsigned long long bar;
  const int rank = blockIdx.x;
  const int tid = threadIdx.x;

  if (tid == 0)
    smem[0] = 0;

  if (rank == 1 && tid == 0) {
    mbarrier_init_local(&bar, 1);
    hs[0] = 1;
    __threadfence_system();
    uint32_t p = static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
    // Short parked wait so the producer can issue the remote st. Not a hop.
    (void)mbarrier_try_wait_parity_timeout(p, /*parity=*/0, /*timeout=*/16);
    out[0] = smem[0];
    mbarrier_try_wait_local(&bar, 0);
    out[1] = smem[0];
    hs[1] = 1;
    __threadfence_system();
  }

  if (rank == 0 && tid == 0) {
    while (hs[0] == 0) {
    }
    uint32_t *remote = mapa_shared_rank(smem, /*rank=*/1);
    remote[0] = 0xCAFEBABEu;
    unsigned long long remote_bar = mapa_u64(&bar, /*rank=*/1);
    mbarrier_arrive_remote(remote_bar, 1);
    while (hs[1] == 0) {
    }
  }
}

bool run_delayed_store_visibility(uint32_t *h_out) {
  uint32_t *d_out = nullptr;
  int *d_hs = nullptr;
  if (cudaMalloc(&d_out, 2 * sizeof(uint32_t)) != cudaSuccess)
    return false;
  if (cudaMalloc(&d_hs, 4 * sizeof(int)) != cudaSuccess) {
    cudaFree(d_out);
    return false;
  }
  if (cudaMemset(d_out, 0, 2 * sizeof(uint32_t)) != cudaSuccess ||
      cudaMemset(d_hs, 0, 4 * sizeof(int)) != cudaSuccess) {
    cudaFree(d_out);
    cudaFree(d_hs);
    return false;
  }

  dim3 grid(2), block(32), cluster(2, 1, 1);
  void *args[] = {&d_out, &d_hs};
  if (flash_test::launch_kernel_with_cluster(
          (const void *)dsm_delayed_store_visibility_kernel, grid, block,
          cluster, args) != cudaSuccess) {
    cudaFree(d_out);
    cudaFree(d_hs);
    return false;
  }
  if (cudaDeviceSynchronize() != cudaSuccess) {
    cudaFree(d_out);
    cudaFree(d_hs);
    return false;
  }
  const bool ok = cudaMemcpy(h_out, d_out, 2 * sizeof(uint32_t),
                             cudaMemcpyDeviceToHost) == cudaSuccess;
  cudaFree(d_out);
  cudaFree(d_hs);
  return ok;
}

TEST_F(DsmTest, RemoteStoreDelayed_TryWaitSeesData) {
  SKIP_IF_N_CORES_PER_CLUSTER_LT(2);
  SKIP_IF_CLUSTER_NOC_OFF();
  DsmStoreImmediateEnv env("0");
  uint32_t h[2] = {};
  ASSERT_TRUE(run_delayed_store_visibility(h));
  EXPECT_EQ(h[1], 0xCAFEBABEu)
      << "delayed store + try_wait must still see the payload after deliver";
}

TEST_F(DsmTest, RemoteStoreDelayed_NoWaitDoesNotAssumeInstantVisibility) {
  SKIP_IF_N_CORES_PER_CLUSTER_LT(2);
  SKIP_IF_CLUSTER_NOC_OFF();
  DsmStoreImmediateEnv env("0");
  uint32_t h[2] = {};
  ASSERT_TRUE(run_delayed_store_visibility(h));
  // First local snapshot after a short parked wait — must not require the
  // new payload. If the issuer still wrote peer smem at issue, this would
  // be 0xCAFEBABE.
  EXPECT_NE(h[0], 0xCAFEBABEu)
      << "delayed store without a wait must not make the payload instantly "
         "visible on the peer (issue-time write is still on)";
  EXPECT_EQ(h[1], 0xCAFEBABEu)
      << "same kernel: try_wait after the hop must still see the payload";
}

// Mixed-target warp: rank 0 lanes 0 and 1 mapa different ranks and store.
// Both consumers must see their payload after the warp joins.
__global__ void dsm_mixed_lane_kernel(uint32_t *out, volatile int *ready) {
  __shared__ uint32_t smem[8];
  __shared__ unsigned long long bar;
  const int rank = blockIdx.x;
  const int tid = threadIdx.x;

  if (tid == 0)
    smem[0] = 0;

  if (rank != 0 && tid == 0) {
    mbarrier_init_local(&bar, 1);
    ready[rank] = 1;
    __threadfence_system();
    mbarrier_try_wait_local(&bar, 0);
    out[rank] = smem[0];
    ready[rank + 4] = 1;
    __threadfence_system();
  }

  if (rank == 0 && tid < 2) {
    while (ready[1] == 0 || ready[2] == 0) {
    }
    uint32_t *remote = mapa_shared_rank(smem, (unsigned)(tid + 1));
    remote[0] = 0xBEEF0000u + (unsigned)tid;
    unsigned long long remote_bar = mapa_u64(&bar, (unsigned)(tid + 1));
    mbarrier_arrive_remote(remote_bar, 1);
    while (ready[5] == 0 || ready[6] == 0) {
    }
    if (tid == 0)
      out[0] = 2;
  }
}

TEST_F(DsmTest, MixedLaneTargetJoin) {
  SKIP_IF_N_CORES_PER_CLUSTER_LT(3);
  constexpr int kRanks = 3;
  uint32_t *d_out = nullptr;
  int *d_ready = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, kRanks * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_ready, 8 * sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_out, 0, kRanks * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_ready, 0, 8 * sizeof(int)), cudaSuccess);

  dim3 grid(kRanks), block(32), cluster(kRanks, 1, 1);
  void *args[] = {&d_out, &d_ready};
  ASSERT_EQ(flash_test::launch_kernel_with_cluster(
                (const void *)dsm_mixed_lane_kernel, grid, block, cluster,
                args),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<uint32_t> h(kRanks, 0);
  ASSERT_EQ(cudaMemcpy(h.data(), d_out, kRanks * sizeof(uint32_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_out);
  cudaFree(d_ready);
  EXPECT_EQ(h[0], 2u);
  EXPECT_EQ(h[1], 0xBEEF0000u) << "rank 1 did not see lane 0 payload";
  EXPECT_EQ(h[2], 0xBEEF0001u) << "rank 2 did not see lane 1 payload";
}

// Two TB-cluster groups on one GPC: each group's rank 1 must see only its
// own producer's word.
__global__ void dsm_two_groups_kernel(uint32_t *out, volatile int *ready) {
  __shared__ uint32_t smem[8];
  __shared__ unsigned long long bar;
  const int rank = blockIdx.x % 2;
  const int grp = blockIdx.x / 2;
  const int tid = threadIdx.x;
  const int ready_base = grp * 4;

  if (tid == 0)
    smem[0] = 0;

  if (rank == 1 && tid == 0) {
    mbarrier_init_local(&bar, 1);
    ready[ready_base] = 1;
    __threadfence_system();
    mbarrier_try_wait_local(&bar, 0);
    out[grp] = smem[0];
    ready[ready_base + 1] = 1;
    __threadfence_system();
  }

  if (rank == 0 && tid == 0) {
    while (ready[ready_base] == 0) {
    }
    uint32_t *remote = mapa_shared_rank(smem, 1);
    remote[0] = grp ? 0xBBBBBBBBu : 0xAAAAAAAAu;
    unsigned long long remote_bar = mapa_u64(&bar, 1);
    mbarrier_arrive_remote(remote_bar, 1);
    while (ready[ready_base + 1] == 0) {
    }
  }
}

TEST_F(DsmTest, TwoTbClusterGroupsIsolated) {
  SKIP_IF_N_CORES_PER_CLUSTER_LT(4);
  uint32_t *d_out = nullptr;
  int *d_ready = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, 2 * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_ready, 8 * sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_out, 0, 2 * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_ready, 0, 8 * sizeof(int)), cudaSuccess);

  dim3 grid(4), block(32), cluster(2, 1, 1);
  void *args[] = {&d_out, &d_ready};
  ASSERT_EQ(flash_test::launch_kernel_with_cluster(
                (const void *)dsm_two_groups_kernel, grid, block, cluster,
                args),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  uint32_t h[2] = {};
  ASSERT_EQ(cudaMemcpy(h, d_out, sizeof(h), cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_out);
  cudaFree(d_ready);
  EXPECT_EQ(h[0], 0xAAAAAAAAu) << "group 0 saw the other group's payload";
  EXPECT_EQ(h[1], 0xBBBBBBBBu) << "group 1 saw the other group's payload";
}

__global__ void dsm_cross_gpc_kernel(unsigned n_sms_per_gpc) {
  __shared__ uint32_t smem[4];
  if (threadIdx.x != 0)
    return;
  unsigned long long self = mapa_u64(smem, 0);
  unsigned long long other =
      self + (unsigned long long)n_sms_per_gpc * (1024ull * 1024ull);
  volatile uint32_t *p = reinterpret_cast<volatile uint32_t *>(other);
  (void)*p;
}

std::string g_cross_gpc_fatal;

void note_cross_gpc_fatal(const char *message) {
  g_cross_gpc_fatal = message ? message : "";
}

void run_cross_gpc_reject() {
  auto topo = flash_test::read_gpgpusim_topology();
  unsigned n = topo.n_cores_per_cluster ? topo.n_cores_per_cluster : 16;
  dim3 grid(1), block(32), cluster(1, 1, 1);
  void *args[] = {&n};
  if (flash_test::launch_kernel_with_cluster(
          (const void *)dsm_cross_gpc_kernel, grid, block, cluster, args) !=
      cudaSuccess) {
    g_cross_gpc_fatal = "launch failed";
    return;
  }
  if (cudaDeviceSynchronize() != cudaSuccess &&
      g_cross_gpc_fatal.find("not an active CTA") == std::string::npos)
    g_cross_gpc_fatal = "synchronize failed";
}

// Vector remote store/load: rank 0 writes a v2 word into rank 1; rank 1
// reads it back with a v2 load after try_wait.
__global__ void dsm_vector_kernel(uint32_t *out, volatile int *ready) {
  __shared__ uint32_t smem[8];
  __shared__ unsigned long long bar;
  const int rank = blockIdx.x;
  const int tid = threadIdx.x;

  if (tid == 0)
    smem[0] = smem[1] = 0;

  if (rank == 1 && tid == 0) {
    mbarrier_init_local(&bar, 1);
    ready[0] = 1;
    __threadfence_system();
    mbarrier_try_wait_local(&bar, 0);
    uint2 got = *reinterpret_cast<uint2 *>(smem);
    out[0] = got.x;
    out[1] = got.y;
    ready[1] = 1;
    __threadfence_system();
  }

  if (rank == 0 && tid == 0) {
    while (ready[0] == 0) {
    }
    uint32_t *remote = mapa_shared_rank(smem, 1);
    *reinterpret_cast<uint2 *>(remote) = make_uint2(0x11111111u, 0x22222222u);
    unsigned long long remote_bar = mapa_u64(&bar, 1);
    mbarrier_arrive_remote(remote_bar, 1);
    while (ready[1] == 0) {
    }
  }
}

TEST_F(DsmTest, VectorRemoteLdSt) {
  SKIP_IF_N_CORES_PER_CLUSTER_LT(2);
  uint32_t *d_out = nullptr;
  int *d_ready = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, 2 * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_ready, 4 * sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_out, 0, 2 * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_ready, 0, 4 * sizeof(int)), cudaSuccess);

  dim3 grid(2), block(32), cluster(2, 1, 1);
  void *args[] = {&d_out, &d_ready};
  ASSERT_EQ(flash_test::launch_kernel_with_cluster(
                (const void *)dsm_vector_kernel, grid, block, cluster, args),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  uint32_t h[2] = {};
  ASSERT_EQ(cudaMemcpy(h, d_out, sizeof(h), cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_out);
  cudaFree(d_ready);
  EXPECT_EQ(h[0], 0x11111111u);
  EXPECT_EQ(h[1], 0x22222222u);
}

// ptxas rejects st.v3, so the remote v3 kernel lives in dsm_v3_remote.ptx and
// is loaded through the simulator's cubin/PTX sidecar path.
struct StV3Module {
  std::string dir;
  CUmodule module = nullptr;
  CUfunction function = nullptr;
  ~StV3Module() {
    if (dir.empty()) return;
    std::remove((dir + "/k.cubin").c_str());
    std::remove((dir + "/k.ptx").c_str());
    std::remove((dir + "/k.ptxinfo").c_str());
    std::remove((dir + "/k.ptxas").c_str());
    std::remove((dir + "/k.sass").c_str());
    rmdir(dir.c_str());
  }
};

bool load_st_v3_module(StV3Module *loaded, std::string *error) {
  const char *root = std::getenv("GPGPUSIM_ROOT");
  if (!root || !root[0]) {
    *error = "GPGPUSIM_ROOT is not set";
    return false;
  }
  const std::string src =
      std::string(root) + "/tests/src/integration/dsm_v3_remote.ptx";
  char tmpl[] = "/tmp/dsm-stv3-XXXXXX";
  char *made = mkdtemp(tmpl);
  if (!made) {
    *error = "mkdtemp failed";
    return false;
  }
  loaded->dir = made;
  const std::string ptx_path = loaded->dir + "/k.ptx";
  const std::string info_path = loaded->dir + "/k.ptxinfo";
  const std::string cubin_path = loaded->dir + "/k.cubin";
  const std::string sass_path = loaded->dir + "/k.sass";
  {
    std::ifstream in(src);
    if (!in) {
      *error = "missing " + src;
      return false;
    }
    std::ofstream ptx(ptx_path);
    ptx << in.rdbuf();
    std::ofstream info(info_path);
    info << "ptxas info    : 0 bytes gmem\n"
            "ptxas info    : Compiling entry function 'dsm_v3_remote' for "
            "'sm_90'\n"
            "ptxas info    : Function properties for dsm_v3_remote\n"
            "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            "ptxas info    : Used 40 registers, 128 bytes smem, 0 bytes "
            "cmem[0], 0 bytes lmem\n";
    std::ofstream cubin(cubin_path);
    // ptxas rejects st.v3, so SASS-guided reorder cannot generate a guide
    // for this module. Supply a synthetic guide with no rule-covered
    // anchors; the scheduler then falls back to plain reorder.
    std::ofstream sass(sass_path);
    sass << ".section .text.dsm_v3_remote\n"
            "//## File \"k.ptx\", line 1\n"
            "/*0000*/ NOP ;\n";
    if (!ptx || !info || !cubin || !sass) {
      *error = "failed to write sidecar PTX";
      return false;
    }
  }
  const char *prev_guide = std::getenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
  const std::string prev_guide_value = prev_guide ? prev_guide : "";
  setenv("GPGPUSIM_SASS_PTXLINE_GUIDE", sass_path.c_str(), 1);
  const CUresult load_result =
      cuModuleLoad(&loaded->module, cubin_path.c_str());
  if (prev_guide) {
    setenv("GPGPUSIM_SASS_PTXLINE_GUIDE", prev_guide_value.c_str(), 1);
  } else {
    unsetenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
  }
  if (load_result != CUDA_SUCCESS) {
    *error = "cuModuleLoad failed for " + cubin_path;
    return false;
  }
  if (cuModuleGetFunction(&loaded->function, loaded->module,
                          "dsm_v3_remote") != CUDA_SUCCESS) {
    *error = "dsm_v3_remote was not in the loaded PTX";
    return false;
  }
  return true;
}

TEST_F(DsmTest, VectorRemoteStV3) {
  SKIP_IF_N_CORES_PER_CLUSTER_LT(2);
  uint32_t *d_out = nullptr;
  int *d_ready = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, 9 * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_ready, 2 * sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_out, 0, 9 * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_ready, 0, 2 * sizeof(int)), cudaSuccess);

  StV3Module mod;
  std::string error;
  ASSERT_TRUE(load_st_v3_module(&mod, &error)) << error;

  void *args[] = {&d_out, &d_ready};
  ASSERT_EQ(flash_test::launch_kernel_with_cluster(
                (const void *)mod.function, dim3(2), dim3(32), dim3(2, 1, 1),
                args),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  uint32_t h[9] = {};
  ASSERT_EQ(cudaMemcpy(h, d_out, sizeof(h), cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_out);
  cudaFree(d_ready);
  EXPECT_EQ(h[0], 0xA1A1A1A1u);
  EXPECT_EQ(h[1], 0xB2B2B2B2u);
  EXPECT_EQ(h[2], 0xC3C3C3C3u);
  EXPECT_EQ(h[3], 0x11111111u);
  EXPECT_EQ(h[4], 0x11111111u);
  EXPECT_EQ(h[5], 0x22222222u);
  EXPECT_EQ(h[6], 0x22222222u);
  EXPECT_EQ(h[7], 0x33333333u);
  EXPECT_EQ(h[8], 0x33333333u);
}

TEST_F(DsmTest, CrossGpcReject) {
  SKIP_IF_N_CLUSTERS_LT(2);
  // Death-test re-exec loads a second copy of this binary and is SIGKILLed
  // in the CI memory cgroup. The observer records the same fatal message
  // and the simulation thread retires the kernel instead of aborting.
  g_cross_gpc_fatal.clear();
  ASSERT_TRUE(flashgpu_set_cluster_fatal_observer != nullptr);
  flashgpu_set_cluster_fatal_observer(note_cross_gpc_fatal);
  struct ClearObserver {
    ~ClearObserver() { flashgpu_set_cluster_fatal_observer(nullptr); }
  } clear_observer;
  run_cross_gpc_reject();
  EXPECT_NE(g_cross_gpc_fatal.find("not an active CTA"), std::string::npos)
      << g_cross_gpc_fatal;
}

// Dead-owner generic shared access must not read or write the issuer's smem.
// The fatal latch stays set, so a later local load of that smem still has to
// return the sentinel.
__global__ void dsm_dead_owner_alias_kernel(unsigned n_sms_per_gpc,
                                           uint32_t *out) {
  __shared__ uint32_t smem[4];
  if (threadIdx.x != 0)
    return;
  smem[0] = 0x11111111u;
  smem[1] = 0x22222222u;
  unsigned long long self = mapa_u64(smem, 0);
  unsigned long long other =
      self + (unsigned long long)n_sms_per_gpc * (1024ull * 1024ull);
  volatile uint32_t *p = reinterpret_cast<volatile uint32_t *>(other);
  uint32_t loaded = *p;
  *p = 0xDEADBEEFu;
  atomicAdd(reinterpret_cast<uint32_t *>(other), 1u);
  asm volatile("" ::: "memory");
  out[0] = loaded;
  out[1] = smem[0];
  out[2] = smem[1];
}

std::string g_dead_owner_fatal;

void note_dead_owner_fatal(const char *message) {
  if (message && message[0]) g_dead_owner_fatal += message;
}

TEST_F(DsmTest, DeadOwnerLoadStoreAtom_DoesNotAliasIssuerSmem) {
  SKIP_IF_N_CLUSTERS_LT(2);
  g_dead_owner_fatal.clear();
  ASSERT_TRUE(flashgpu_set_cluster_fatal_observer != nullptr);
  flashgpu_set_cluster_fatal_observer(note_dead_owner_fatal);
  struct ClearObserver {
    ~ClearObserver() { flashgpu_set_cluster_fatal_observer(nullptr); }
  } clear_observer;

  auto topo = flash_test::read_gpgpusim_topology();
  unsigned n = topo.n_cores_per_cluster ? topo.n_cores_per_cluster : 16;
  uint32_t *d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, 3 * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_out, 0, 3 * sizeof(uint32_t)), cudaSuccess);
  void *args[] = {&n, &d_out};
  ASSERT_EQ(flash_test::launch_kernel_with_cluster(
                (const void *)dsm_dead_owner_alias_kernel, dim3(1), dim3(32),
                dim3(1, 1, 1), args),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint32_t h[3] = {};
  ASSERT_EQ(cudaMemcpy(h, d_out, sizeof(h), cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_out);
  EXPECT_EQ(h[0], 0u);
  EXPECT_EQ(h[1], 0x11111111u);
  EXPECT_EQ(h[2], 0x22222222u);
  EXPECT_NE(g_dead_owner_fatal.find("not an active CTA"), std::string::npos)
      << g_dead_owner_fatal;
}

// Remote ld then add on that dest: add must see the loaded word (scoreboard
// holds dest until shared writeback, same as local ld.shared).
__global__ void dsm_remote_ld_then_add_kernel(uint32_t *out,
                                              volatile int *ready) {
  __shared__ uint32_t smem[32];
  __shared__ unsigned long long bar;
  const int rank = blockIdx.x;
  const int tid = threadIdx.x;

  if (tid == 0)
    smem[0] = 0;

  if (rank == 1 && tid == 0) {
    mbarrier_init_local(&bar, 1);
    ready[0] = 1;
    __threadfence_system();
    mbarrier_try_wait_local(&bar, 0);
    uint32_t *remote = mapa_shared_rank(smem, /*rank=*/0);
    uint32_t v = remote[0];
    out[1] = v + 1u;
    ready[1] = 1;
    __threadfence_system();
  }

  if (rank == 0 && tid == 0) {
    while (ready[0] == 0) {
    }
    smem[0] = 0xA0000007u;
    unsigned long long remote_bar = mapa_u64(&bar, /*rank=*/1);
    mbarrier_arrive_remote(remote_bar, 1);
    while (ready[1] == 0) {
    }
  }
}

TEST_F(DsmTest, RemoteLoadThenAdd) {
  SKIP_IF_N_CORES_PER_CLUSTER_LT(2);
  uint32_t *d_out = nullptr;
  int *d_ready = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, 2 * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_ready, 4 * sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_out, 0, 2 * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_ready, 0, 4 * sizeof(int)), cudaSuccess);

  dim3 grid(2), block(32), cluster(2, 1, 1);
  void *args[] = {&d_out, &d_ready};
  ASSERT_EQ(flash_test::launch_kernel_with_cluster(
                (const void *)dsm_remote_ld_then_add_kernel, grid, block,
                cluster, args),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint32_t h[2] = {};
  ASSERT_EQ(cudaMemcpy(h, d_out, sizeof(h), cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_out);
  cudaFree(d_ready);
  EXPECT_EQ(h[1], 0xA0000008u);
}

__global__ void dsm_local_ld_then_add_kernel(uint32_t *out) {
  __shared__ uint32_t smem[8];
  if (threadIdx.x == 0) {
    smem[0] = 0xA0000007u;
    uint32_t v = smem[0];
    out[0] = v + 1u;
  }
}

TEST_F(DsmTest, LocalSharedLoadThenAdd) {
  uint32_t *d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_out, 0, sizeof(uint32_t)), cudaSuccess);
  dim3 grid(1), block(32), cluster(1, 1, 1);
  void *args[] = {&d_out};
  ASSERT_EQ(flash_test::launch_kernel_with_cluster(
                (const void *)dsm_local_ld_then_add_kernel, grid, block,
                cluster, args),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint32_t h = 0;
  ASSERT_EQ(cudaMemcpy(&h, d_out, sizeof(h), cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_out);
  EXPECT_EQ(h, 0xA0000008u);
}

__global__ void dsm_sc_fence_timing_kernel(unsigned long long *out) {
  __shared__ unsigned value;
  auto cluster = cooperative_groups::this_cluster();
  if (threadIdx.x == 0) value = 0;
  cluster.sync();
  if (cluster.block_rank() == 0 && threadIdx.x == 0) {
    volatile unsigned *peer = cluster.map_shared_rank(&value, 1);
    const auto start = clock64();
    *peer = 42;
    asm volatile("fence.sc.cluster;" ::: "memory");
    out[0] = clock64() - start;
  }
  cluster.sync();
  if (cluster.block_rank() == 1 && threadIdx.x == 0) out[1] = value;
}

TEST_F(DsmTest, ScFenceWaitsForRemoteStore) {
  SKIP_IF_N_CORES_PER_CLUSTER_LT(2);
  // Check the configured delivery floor, not a hard-coded silicon latency.
  unsigned floor = 0;
  std::ifstream config("gpgpusim.config");
  std::string line;
  while (std::getline(config, line)) {
    std::istringstream fields(line);
    std::string key;
    if (fields >> key && key == "-gpgpu_dsm_store_visibility_latency_cycles")
      fields >> floor;
  }
  if (!floor)
    SKIP_WITH_REASON("requires a nonzero DSM store visibility floor");
  unsigned long long *device = nullptr;
  ASSERT_EQ(cudaMalloc(&device, 2 * sizeof(*device)), cudaSuccess);
  void *args[] = {&device};
  ASSERT_EQ(flash_test::launch_kernel_with_cluster(
                (const void *)dsm_sc_fence_timing_kernel, dim3(2), dim3(32),
                dim3(2, 1, 1), args), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  unsigned long long result[2] = {};
  ASSERT_EQ(cudaMemcpy(result, device, sizeof(result), cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaFree(device), cudaSuccess);
  EXPECT_EQ(result[1], 42u);
  EXPECT_GE(result[0], floor) << "fence retired before remote store delivery";
}

__device__ __forceinline__ void dsm_cluster_sync() {
  asm volatile("barrier.cluster.arrive;\n");
  asm volatile("barrier.cluster.wait;\n");
}

// grid (4,2,1) x cluster (2,2,1). Rank 0 of each cluster reads rank 2.
// Cluster-major order puts (0,1) with (0,0), not the next x-row.
__global__ void dsm_cluster_major_mapa_kernel(int *out) {
  __shared__ int id;
  if (threadIdx.x == 0)
    id = static_cast<int>(blockIdx.x + gridDim.x * blockIdx.y);
  dsm_cluster_sync();
  unsigned rank = 0;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  if (threadIdx.x == 0 && rank == 0) {
    const unsigned cluster_x = static_cast<unsigned>(blockIdx.x) / 2u;
    int *peer = reinterpret_cast<int *>(mapa_u64(&id, 2));
    out[cluster_x] = *peer;
    out[2 + cluster_x] = id;
  }
  // Rank 2 must still be resident while rank 0 reads it.
  dsm_cluster_sync();
}

TEST_F(DsmTest, ClusterMajor_MapaRank2) {
  SKIP_IF_N_CORES_PER_CLUSTER_LT(4);
  int *d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, 4 * sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_out, 0xFF, 4 * sizeof(int)), cudaSuccess);
  void *args[] = {&d_out};
  ASSERT_EQ(flash_test::launch_kernel_with_cluster(
                (const void *)dsm_cluster_major_mapa_kernel, dim3(4, 2, 1),
                dim3(32), dim3(2, 2, 1), args),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  int h[4] = {};
  ASSERT_EQ(cudaMemcpy(h, d_out, sizeof(h), cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_out);
  // Cluster 0 rank 2 is block (0,1) id 4. Cluster 1 rank 2 is block (2,1) id 6.
  EXPECT_EQ(h[0], 4);
  EXPECT_EQ(h[1], 6);
  EXPECT_EQ(h[2], 0);
  EXPECT_EQ(h[3], 2);
}

__global__ void dsm_lane_atomic_kernel(uint32_t *olds, uint32_t *mem,
                                       volatile int *ready) {
  __shared__ uint32_t slot[32];
  __shared__ unsigned long long bar;
  const int rank = blockIdx.x;
  const int lane = threadIdx.x;
  slot[lane] = 100u + static_cast<unsigned>(lane);
  if (rank == 1) {
    if (lane == 0) {
      mbarrier_init_local(&bar, 1);
      ready[0] = 1;
      __threadfence_system();
      mbarrier_try_wait_local(&bar, 0);
      for (int i = 0; i < 32; i++) mem[32 + i] = slot[i];
    }
    return;
  }
  while (ready[0] == 0) {
  }
  uint32_t *remote = reinterpret_cast<uint32_t *>(mapa_u64(slot, 1));
  olds[lane] = atomicAdd(slot + lane, 1u);
  olds[32 + lane] = atomicAdd(remote + lane, 1u);
  // Select the address before the atomic so one dynamic instruction has both
  // local and remote active lanes. Branch-local atomics do not exercise this.
  uint32_t *mixed_target = lane < 16 ? slot + lane : remote + lane;
  const uint32_t mixed_addend = lane < 16 ? 5u : 7u;
  olds[64 + lane] = atomicAdd(mixed_target, mixed_addend);
  olds[96 + lane] = atomicAdd(mixed_target, mixed_addend);
  uint32_t pred_old = 0;
  if (lane < 24) pred_old = atomicAdd(remote + lane, 1u);
  olds[128 + lane] = pred_old;
  if (lane == 0) {
    for (int i = 0; i < 32; i++) mem[i] = slot[i];
    mbarrier_arrive_remote(mapa_u64(&bar, 1), 1);
  }
}

TEST_F(DsmTest, MixedWarpAtomicLanes) {
  SKIP_IF_N_CORES_PER_CLUSTER_LT(2);
  uint32_t *olds = nullptr;
  uint32_t *mem = nullptr;
  int *ready = nullptr;
  ASSERT_EQ(cudaMalloc(&olds, 160 * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&mem, 64 * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&ready, sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(olds, 0, 160 * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemset(mem, 0, 64 * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemset(ready, 0, sizeof(int)), cudaSuccess);
  void *args[] = {&olds, &mem, &ready};
  ASSERT_EQ(flash_test::launch_kernel_with_cluster(
                (const void *)dsm_lane_atomic_kernel, dim3(2), dim3(32),
                dim3(2, 1, 1), args),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint32_t> h_old(160), h_mem(64);
  ASSERT_EQ(cudaMemcpy(h_old.data(), olds, 160 * sizeof(uint32_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(h_mem.data(), mem, 64 * sizeof(uint32_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(olds);
  cudaFree(mem);
  cudaFree(ready);
  for (int i = 0; i < 32; i++) {
    EXPECT_EQ(h_old[i], 100u + i) << "all-local old " << i;
    EXPECT_EQ(h_old[32 + i], 100u + i) << "all-remote old " << i;
    const unsigned local_after_first = 101u + i;
    const unsigned remote_after_first = 101u + i;
    if (i < 16) {
      EXPECT_EQ(h_old[64 + i], local_after_first) << "mixed local " << i;
      EXPECT_EQ(h_old[96 + i], local_after_first + 5u) << "repeat local " << i;
      EXPECT_EQ(h_mem[i], local_after_first + 10u) << "local mem " << i;
      EXPECT_EQ(h_old[128 + i], remote_after_first) << "pred remote " << i;
      EXPECT_EQ(h_mem[32 + i], remote_after_first + 1u);
    } else {
      EXPECT_EQ(h_old[64 + i], remote_after_first) << "mixed remote " << i;
      EXPECT_EQ(h_old[96 + i], remote_after_first + 7u) << "repeat remote " << i;
      EXPECT_EQ(h_mem[i], local_after_first) << "local untouched " << i;
      const unsigned remote_after_mixed = remote_after_first + 14u;
      if (i < 24) {
        EXPECT_EQ(h_old[128 + i], remote_after_mixed);
        EXPECT_EQ(h_mem[32 + i], remote_after_mixed + 1u);
      } else {
        EXPECT_EQ(h_old[128 + i], 0u);
        EXPECT_EQ(h_mem[32 + i], remote_after_mixed);
      }
    }
  }
}

__global__ void dsm_bad_exch_kernel(uint32_t *out, volatile int *ready) {
  __shared__ uint32_t smem;
  __shared__ unsigned long long bar;
  if (threadIdx.x != 0) return;
  if (blockIdx.x == 1) {
    smem = 0x5a5a5a5au;
    mbarrier_init_local(&bar, 1);
    ready[0] = 1;
    __threadfence_system();
    mbarrier_try_wait_local(&bar, 0);
    out[0] = smem;
    return;
  }
  while (ready[0] == 0) {
  }
  uint32_t *remote = reinterpret_cast<uint32_t *>(mapa_u64(&smem, 1));
  atomicExch(remote, 0x11111111u);
  mbarrier_arrive_remote(mapa_u64(&bar, 1), 1);
}

__global__ void dsm_bad_float_add_kernel(uint32_t *out, volatile int *ready) {
  __shared__ float smem;
  __shared__ unsigned long long bar;
  if (threadIdx.x != 0) return;
  if (blockIdx.x == 1) {
    smem = 1.0f;
    mbarrier_init_local(&bar, 1);
    ready[0] = 1;
    __threadfence_system();
    mbarrier_try_wait_local(&bar, 0);
    out[0] = *reinterpret_cast<uint32_t *>(&smem);
    return;
  }
  while (ready[0] == 0) {
  }
  float *remote = reinterpret_cast<float *>(mapa_u64(&smem, 1));
  atomicAdd(remote, 2.0f);
  mbarrier_arrive_remote(mapa_u64(&bar, 1), 1);
}

std::string g_bad_atom_fatal;

void note_bad_atom_fatal(const char *message) {
  if (message && message[0]) g_bad_atom_fatal += message;
}

TEST_F(DsmTest, RemoteAtomicExchAndFloatAdd_Rejected) {
  SKIP_IF_N_CORES_PER_CLUSTER_LT(2);
  g_bad_atom_fatal.clear();
  ASSERT_TRUE(flashgpu_set_cluster_fatal_observer != nullptr);
  flashgpu_set_cluster_fatal_observer(note_bad_atom_fatal);
  struct ClearObserver {
    ~ClearObserver() { flashgpu_set_cluster_fatal_observer(nullptr); }
  } clear_observer;

  uint32_t *out = nullptr;
  int *ready = nullptr;
  ASSERT_EQ(cudaMalloc(&out, sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&ready, sizeof(int)), cudaSuccess);

  ASSERT_EQ(cudaMemset(out, 0, sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemset(ready, 0, sizeof(int)), cudaSuccess);
  void *exch_args[] = {&out, &ready};
  ASSERT_EQ(flash_test::launch_kernel_with_cluster(
                (const void *)dsm_bad_exch_kernel, dim3(2), dim3(32),
                dim3(2, 1, 1), exch_args),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint32_t bits = 0;
  ASSERT_EQ(cudaMemcpy(&bits, out, sizeof(bits), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(bits, 0x5a5a5a5au);
  EXPECT_NE(g_bad_atom_fatal.find("exch"), std::string::npos) << g_bad_atom_fatal;

  g_bad_atom_fatal.clear();
  ASSERT_EQ(cudaMemset(out, 0, sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemset(ready, 0, sizeof(int)), cudaSuccess);
  void *float_args[] = {&out, &ready};
  ASSERT_EQ(flash_test::launch_kernel_with_cluster(
                (const void *)dsm_bad_float_add_kernel, dim3(2), dim3(32),
                dim3(2, 1, 1), float_args),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(&bits, out, sizeof(bits), cudaMemcpyDeviceToHost),
            cudaSuccess);
  float one = 1.0f;
  uint32_t one_bits = 0;
  memcpy(&one_bits, &one, sizeof(one_bits));
  EXPECT_EQ(bits, one_bits);
  EXPECT_NE(g_bad_atom_fatal.find("f32"), std::string::npos) << g_bad_atom_fatal;
  cudaFree(out);
  cudaFree(ready);
}

__device__ uint32_t ld_cluster_s16(unsigned long long addr) {
  uint32_t v = 0;
  asm volatile("ld.s16 %0, [%1];" : "=r"(v) : "l"(addr));
  return v;
}

__device__ uint32_t ld_cluster_u16(unsigned long long addr) {
  uint32_t v = 0;
  asm volatile("ld.u16 %0, [%1];" : "=r"(v) : "l"(addr));
  return v;
}

__device__ unsigned long long ld_cluster_s32_wide(unsigned long long addr) {
  unsigned long long v = 0;
  asm volatile("ld.s32 %0, [%1];" : "=l"(v) : "l"(addr));
  return v;
}

__device__ unsigned long long ld_cluster_u32_wide(unsigned long long addr) {
  unsigned long long v = 0;
  asm volatile("ld.u32 %0, [%1];" : "=l"(v) : "l"(addr));
  return v;
}

__global__ void dsm_signed_load_kernel(unsigned long long *out,
                                       volatile int *ready) {
  __shared__ uint16_t s16;
  __shared__ uint16_t u16;
  __shared__ int s32v;
  __shared__ unsigned u32v;
  __shared__ unsigned long long bar;
  if (threadIdx.x != 0) return;
  if (blockIdx.x == 1) {
    s16 = 0xffffu;
    u16 = 0xffffu;
    s32v = -1;
    u32v = 0xffffffffu;
    mbarrier_init_local(&bar, 1);
    ready[0] = 1;
    __threadfence_system();
    mbarrier_try_wait_local(&bar, 0);
    return;
  }
  while (ready[0] == 0) {
  }
  out[0] = ld_cluster_s16(mapa_u64(&s16, 1));
  out[1] = ld_cluster_u16(mapa_u64(&u16, 1));
  out[2] = ld_cluster_s32_wide(mapa_u64(&s32v, 1));
  out[3] = ld_cluster_u32_wide(mapa_u64(&u32v, 1));
  mbarrier_arrive_remote(mapa_u64(&bar, 1), 1);
}

TEST_F(DsmTest, RemoteSignedLoadSignExtends) {
  SKIP_IF_N_CORES_PER_CLUSTER_LT(2);
  unsigned long long *out = nullptr;
  int *ready = nullptr;
  ASSERT_EQ(cudaMalloc(&out, 4 * sizeof(unsigned long long)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&ready, sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(out, 0, 4 * sizeof(unsigned long long)), cudaSuccess);
  ASSERT_EQ(cudaMemset(ready, 0, sizeof(int)), cudaSuccess);
  void *args[] = {&out, &ready};
  ASSERT_EQ(flash_test::launch_kernel_with_cluster(
                (const void *)dsm_signed_load_kernel, dim3(2), dim3(32),
                dim3(2, 1, 1), args),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  unsigned long long h[4] = {};
  ASSERT_EQ(cudaMemcpy(h, out, sizeof(h), cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(out);
  cudaFree(ready);
  EXPECT_EQ(h[0], 0xffffffffull);
  EXPECT_EQ(h[1], 0x0000ffffull);
  EXPECT_EQ(h[2], 0xffffffffffffffffull);
  EXPECT_EQ(h[3], 0x00000000ffffffffull);
}

}  // namespace
