#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "execution_mode.h"
#include "ptx/mbarrier.cuh"
#include "ptx/tma.cuh"
#include "trace.h"

// Resolve simulator trace controls when its runtime is loaded; native CUDA
// builds retain no required dependency on simulator symbols.
namespace Trace {
extern bool enabled __attribute__((weak));
extern int sampling_core __attribute__((weak));
extern bool trace_streams_enabled[] __attribute__((weak));
}

namespace {

using flashgpu::test::ptx::cp_async_bulk_tensor_1d_load;
using flashgpu::test::ptx::fence_proxy_tensormap_acquire;
using flashgpu::test::ptx::mbarrier_arrive_expect_tx;
using flashgpu::test::ptx::mbarrier_init;
using flashgpu::test::ptx::mbarrier_try_wait_parity;
using flashgpu::test::ptx::smem_u32_addr;
using flashgpu::test::ptx::tensormap_cp_fenceproxy;
using flashgpu::test::ptx::tensormap_set_global_address;

constexpr int kOutputSize = 64;
constexpr int kPollLimit = 4096;
constexpr int kTmaTensorMapBytes = 128;
constexpr int kTmaTileElements = 16;
constexpr int kTmaTileBytes = kTmaTileElements * static_cast<int>(sizeof(float));
constexpr int kTmaScratchBytes = 256;
constexpr uint32_t kCompletionWakeHintNs = 100000;

__device__ bool test_wait_parity(uint64_t* barrier, unsigned parity) {
  unsigned ready;
  asm volatile("{ .reg .pred p; "
               "mbarrier.test_wait.parity.shared::cta.b64 p,[%1],%2; "
               "selp.u32 %0,1,0,p; }"
               : "=r"(ready) : "r"(smem_u32_addr(barrier)), "r"(parity)
               : "memory");
  return ready != 0;
}

__global__ void mbarrier_nonblocking_query_kernel(uint32_t* output) {
  __shared__ uint64_t barrier;
  if (threadIdx.x != 0) return;
  mbarrier_init(&barrier, 1);
  // The same thread must be able to arrive after observing false. Treating
  // test_wait as a suspending wait deadlocks this producer/consumer sequence.
  output[0] = test_wait_parity(&barrier, 0);
  mbarrier_arrive_expect_tx(&barrier, 0);
  unsigned polls = 0;
  while (!test_wait_parity(&barrier, 0) && ++polls < kPollLimit) {}
  output[1] = polls < kPollLimit;
  output[2] = test_wait_parity(&barrier, 0);
  output[3] = test_wait_parity(&barrier, 1);
}

// Mixed addresses/results in a partial warp. No-hint try_wait must be able
// to return false so the same lane can perform the missing arrival.
__global__ void mbarrier_nohint_per_lane_kernel(uint32_t* output) {
  __shared__ uint64_t barriers[32];
  const unsigned lane = threadIdx.x;
  mbarrier_init(&barriers[lane], 1);
  if ((lane & 1) == 0) mbarrier_arrive_expect_tx(&barriers[lane], 0);
  __syncthreads();
  unsigned value = 77;
  if (lane < 16) {
    value = mbarrier_try_wait_parity(&barriers[lane], 0);
    if (lane & 1) mbarrier_arrive_expect_tx(&barriers[lane], 0);
    unsigned polls = 0;
    while (!mbarrier_try_wait_parity(&barriers[lane], 0) && ++polls < kPollLimit) {}
    value |= (polls < kPollLimit) ? 4u : 0u;
  }
  output[lane] = value;
}

// Capture MBAR events and restore the caller's trace configuration.
class ScopedMBarrierTrace {
 public:
  ScopedMBarrierTrace() : enabled_(!flashgpu::test::running_on_native_gpu()) {
    if (!enabled_) return;
    if (&Trace::enabled == nullptr || &Trace::sampling_core == nullptr ||
        Trace::trace_streams_enabled == nullptr) {
      ADD_FAILURE() << "Simulator trace controls are unavailable";
      enabled_ = false;
      return;
    }
    previous_enabled_ = Trace::enabled;
    previous_component_ = Trace::trace_streams_enabled[Trace::MBAR];
    previous_core_ = Trace::sampling_core;
    Trace::enabled = true;
    Trace::trace_streams_enabled[Trace::MBAR] = true;
    Trace::sampling_core = -1;
    ::testing::internal::CaptureStdout();
  }
  ~ScopedMBarrierTrace() {
    if (!finished_) Finish();
  }
  std::string Finish() {
    if (finished_) return {};
    finished_ = true;
    if (!enabled_) return {};
    const std::string output = ::testing::internal::GetCapturedStdout();
    Trace::enabled = previous_enabled_;
    Trace::trace_streams_enabled[Trace::MBAR] = previous_component_;
    Trace::sampling_core = previous_core_;
    std::istringstream input(output);
    std::string line, events;
    while (std::getline(input, line)) {
      const auto marker = line.find(": MBAR - Core ");
      if (line.rfind("GPGPU-Sim Cycle ", 0) == 0 &&
          marker != std::string::npos &&
          line.find(" - MBAR_WAIT ", marker) != std::string::npos)
        events += line + "\n";
    }
    return events;
  }
 private:
  bool enabled_, finished_ = false;
  bool previous_enabled_ = false, previous_component_ = false;
  int previous_core_ = 0;
};

std::vector<std::string> TraceEvents(const std::string& trace,
                                    const std::string& match) {
  std::vector<std::string> events;
  std::istringstream input(trace);
  std::string line;
  while (std::getline(input, line)) {
    if (line.find(match) != std::string::npos) events.push_back(line);
  }
  return events;
}

uint64_t TraceNumber(const std::string& event, const std::string& key) {
  const std::string cycle_prefix = "GPGPU-Sim Cycle ";
  if (key == "cycle" && event.rfind(cycle_prefix, 0) == 0)
    return std::stoull(event.substr(cycle_prefix.size()));
  std::istringstream input(event);
  std::string token;
  const std::string prefix = key + "=";
  while (input >> token) {
    if (token.rfind(prefix, 0) == 0)
      return std::stoull(token.substr(prefix.size()), nullptr, 0);
  }
  ADD_FAILURE() << "Missing " << key << " in " << event;
  return 0;
}

__device__ inline void initialize_tensormap_shared(void* tmap_smem, int tid) {
  uint32_t* words = reinterpret_cast<uint32_t*>(tmap_smem);
  if (tid < 32) {
    words[tid] = 0;
  }
  __syncthreads();
}

__global__ void mbarrier_basic_phase_semantics_kernel(uint32_t* output) {
  __shared__ uint64_t barrier;

  if (threadIdx.x == 0) {
    mbarrier_init(&barrier, 1);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    output[0] = mbarrier_try_wait_parity(&barrier, 0) ? 1u : 0u;
    mbarrier_arrive_expect_tx(&barrier, 0);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    bool observed = false;
    int poll_count = 0;
    for (; poll_count < kPollLimit && !observed; ++poll_count) {
      observed = mbarrier_try_wait_parity(&barrier, 0);
    }

    output[1] = observed ? 1u : 0u;
    output[2] = mbarrier_try_wait_parity(&barrier, 0) ? 1u : 0u;
    output[3] = mbarrier_try_wait_parity(&barrier, 1) ? 1u : 0u;
    output[4] = static_cast<uint32_t>(poll_count);
  }
}

__global__ void mbarrier_true_false_distinguishability_kernel(uint32_t* output) {
  __shared__ uint64_t false_barrier;
  __shared__ uint64_t true_barrier;

  if (threadIdx.x == 0) {
    mbarrier_init(&false_barrier, 1);
    mbarrier_init(&true_barrier, 1);
    mbarrier_arrive_expect_tx(&true_barrier, 0);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    bool ready = false;
    for (int i = 0; i < kPollLimit && !ready; ++i) {
      ready = mbarrier_try_wait_parity(&true_barrier, 0);
    }

    uint32_t false_count = 0;
    uint32_t true_count = 0;
    for (int i = 0; i < 32; ++i) {
      false_count += mbarrier_try_wait_parity(&false_barrier, 0) ? 1u : 0u;
      true_count += mbarrier_try_wait_parity(&true_barrier, 0) ? 1u : 0u;
    }

    output[0] = ready ? 1u : 0u;
    output[1] = false_count;
    output[2] = true_count;
  }
}

__global__ void mbarrier_arrive_visibility_kernel(uint32_t* output) {
  __shared__ uint64_t barrier;

  if (threadIdx.x == 0) {
    mbarrier_init(&barrier, 1);
    mbarrier_arrive_expect_tx(&barrier, 0);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    bool observed = false;
    int poll_count = 0;
    for (; poll_count < kPollLimit && !observed; ++poll_count) {
      observed = mbarrier_try_wait_parity(&barrier, 0);
    }

    output[0] = observed ? 1u : 0u;
    output[1] = static_cast<uint32_t>(poll_count);
    output[2] = observed && mbarrier_try_wait_parity(&barrier, 0) ? 1u : 0u;
  }
}

__global__ void mbarrier_hint_and_active_mask_kernel(uint32_t* output, uint32_t hint_ns) {
  __shared__ uint64_t barrier;

  if (threadIdx.x == 0) {
    mbarrier_init(&barrier, 1);
  }
  __syncthreads();

  if (threadIdx.x < 2) {
    bool value = threadIdx.x == 1;
    if (threadIdx.x == 0) {
        value = mbarrier_try_wait_parity(&barrier, 0, hint_ns);
      }
    output[threadIdx.x] = value ? 1u : 0u;
  }
}

__global__ void mbarrier_divergent_lane_results_kernel(uint32_t* output) {
  __shared__ uint64_t barriers[2];

  if (threadIdx.x == 0) {
    mbarrier_init(&barriers[0], 1);
    mbarrier_init(&barriers[1], 1);
    mbarrier_arrive_expect_tx(&barriers[0], 0);
  }
  __syncthreads();

  if (threadIdx.x < 2) {
    const bool result = mbarrier_try_wait_parity(&barriers[threadIdx.x], 0, 1);
    output[threadIdx.x] = result ? 1u : 0u;
  }
}

__global__ void mbarrier_completion_during_suspension_kernel(uint32_t* output) {
  __shared__ uint64_t barrier;
  __shared__ volatile uint32_t consumer_started;

  if (threadIdx.x == 0) {
    mbarrier_init(&barrier, 1);
    consumer_started = 0;
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    consumer_started = 1;
    // The explicit bound is deliberately much longer than the producer's
    // delay. The producer's phase completion must wake the consumer early.
    output[0] =
        mbarrier_try_wait_parity(&barrier, 0, kCompletionWakeHintNs) ? 1u : 0u;
  } else if (threadIdx.x == 32) {
    while (consumer_started == 0) {
    }
    uint32_t dependency = 1;
#pragma unroll 1
    for (int i = 0; i < 32; ++i) {
      dependency = dependency * 1664525u + 1013904223u;
      asm volatile("" : "+r"(dependency));
    }
    output[1] = dependency != 0 ? 1u : 0u;
    mbarrier_arrive_expect_tx(&barrier, 0);
  }
}

__global__ void mbarrier_tma_completion_sanity_kernel(const float* source,
                                                      uint8_t* global_scratch,
                                                      uint32_t* output) {
  extern __shared__ uint8_t smem[];

  uintptr_t smem_ptr = reinterpret_cast<uintptr_t>(smem);
  uint8_t* tmap_smem =
      reinterpret_cast<uint8_t*>((smem_ptr + 127) & ~static_cast<uintptr_t>(127));
  float* tile = reinterpret_cast<float*>(tmap_smem + kTmaTensorMapBytes);
  uint64_t* barrier =
      reinterpret_cast<uint64_t*>(tmap_smem + kTmaTensorMapBytes + kTmaTileBytes);

  const int tid = static_cast<int>(threadIdx.x);
  initialize_tensormap_shared(tmap_smem, tid);

  if (tid == 0) {
    const uint64_t tmap_addr = __cvta_generic_to_shared(tmap_smem);

    tensormap_set_global_address(tmap_addr,
                                 reinterpret_cast<uint64_t>(source));
    asm volatile(
        "tensormap.replace.tile.rank.shared::cta.b1024.b32 [%0], 0x0;"
        :
        : "l"(tmap_addr));

    const uint32_t box_dim = kTmaTileElements;
    asm volatile(
        "tensormap.replace.tile.box_dim.shared::cta.b1024.b32 [%0], 0x0, %1;"
        :
        : "l"(tmap_addr), "r"(box_dim));

    const uint32_t global_dim = kTmaTileElements;
    asm volatile(
        "tensormap.replace.tile.global_dim.shared::cta.b1024.b32 [%0], 0x0, %1;"
        :
        : "l"(tmap_addr), "r"(global_dim));

    const uint32_t element_stride = 1;
    asm volatile(
        "tensormap.replace.tile.element_stride.shared::cta.b1024.b32 "
        "[%0], 0x0, %1;"
        :
        : "l"(tmap_addr), "r"(element_stride));

    asm volatile(
        "tensormap.replace.tile.elemtype.shared::cta.b1024.b32 [%0], 0x7;"
        :
        : "l"(tmap_addr));
    asm volatile(
        "tensormap.replace.tile.interleave_layout.shared::cta.b1024.b32 "
        "[%0], 0x0;"
        :
        : "l"(tmap_addr));
    asm volatile(
        "tensormap.replace.tile.swizzle_mode.shared::cta.b1024.b32 [%0], "
        "0x0;"
        :
        : "l"(tmap_addr));
    asm volatile(
        "tensormap.replace.tile.fill_mode.shared::cta.b1024.b32 [%0], 0x0;"
        :
        : "l"(tmap_addr));
  }
  __syncthreads();

  if (tid < 32) {
    const uint64_t tmap_addr = __cvta_generic_to_shared(tmap_smem);
    const uint64_t global_tmap = reinterpret_cast<uint64_t>(global_scratch);
    tensormap_cp_fenceproxy(global_tmap, tmap_addr);
    fence_proxy_tensormap_acquire(global_tmap);
  }
  __syncthreads();

  if (tid == 0) {
    output[0] = 0;
    output[1] = 0;
    output[2] = 0;

    mbarrier_init(barrier, 1);
    mbarrier_arrive_expect_tx(barrier, kTmaTileBytes);
  }
  asm volatile("fence.proxy.async.shared::cta;");
  __syncthreads();

  uint32_t elected = 0;
  uint32_t pred = 0;
  asm volatile("{\n"
               ".reg .pred p;\n"
               "elect.sync %0|p, -1;\n"
               "selp.u32 %1, 1, 0, p;\n"
               "}\n"
               : "=r"(elected), "=r"(pred));

  if (pred != 0 && elected < 32 && tid < 32) {
    const uint32_t smem_addr = smem_u32_addr(tile);
    const uint32_t mbar_addr = smem_u32_addr(barrier);
    cp_async_bulk_tensor_1d_load(
        smem_addr, reinterpret_cast<uint64_t>(global_scratch), 0, mbar_addr);
  }
  __syncthreads();

  if (tid == 0) {
    bool observed = false;
    int poll_count = 0;
    for (; poll_count < kPollLimit && !observed; ++poll_count) {
      observed = mbarrier_try_wait_parity(barrier, 0);
    }
    output[0] = observed ? 1u : 0u;
    output[1] = static_cast<uint32_t>(poll_count);
  }
  __syncthreads();

  if (tid < kTmaTileElements && output[0] == 1u) {
    const uint32_t got = __float_as_uint(tile[tid]);
    const uint32_t expected = __float_as_uint(source[tid]);
    if (got != expected) {
      atomicAdd(&output[2], 1u);
    }
  }
}

}  // namespace

class MBarrierSanityTest : public ::testing::Test {
 protected:
  void SetUp() override {
    cudaError_t err = cudaMalloc(&d_output_, sizeof(uint32_t) * kOutputSize);
    ASSERT_EQ(err, cudaSuccess) << "Failed to allocate output buffer";

    err = cudaMemset(d_output_, 0, sizeof(uint32_t) * kOutputSize);
    ASSERT_EQ(err, cudaSuccess) << "Failed to clear output buffer";

    err = cudaMalloc(&d_source_, sizeof(float) * kTmaTileElements);
    ASSERT_EQ(err, cudaSuccess) << "Failed to allocate TMA source buffer";

    std::vector<float> source(kTmaTileElements);
    for (int i = 0; i < kTmaTileElements; ++i) {
      source[i] = static_cast<float>(100 + i);
    }
    err = cudaMemcpy(d_source_, source.data(),
                     sizeof(float) * static_cast<size_t>(kTmaTileElements),
                     cudaMemcpyHostToDevice);
    ASSERT_EQ(err, cudaSuccess) << "Failed to upload TMA source buffer";

    err = cudaMalloc(&d_global_scratch_, kTmaScratchBytes);
    ASSERT_EQ(err, cudaSuccess) << "Failed to allocate TMA scratch buffer";

    err = cudaMemset(d_global_scratch_, 0, kTmaScratchBytes);
    ASSERT_EQ(err, cudaSuccess) << "Failed to clear TMA scratch buffer";
  }

  void TearDown() override {
    if (d_output_ != nullptr) {
      cudaFree(d_output_);
      d_output_ = nullptr;
    }
    if (d_source_ != nullptr) {
      cudaFree(d_source_);
      d_source_ = nullptr;
    }
    if (d_global_scratch_ != nullptr) {
      cudaFree(d_global_scratch_);
      d_global_scratch_ = nullptr;
    }
  }

  void ResetOutput() {
    const cudaError_t err =
        cudaMemset(d_output_, 0, sizeof(uint32_t) * kOutputSize);
    ASSERT_EQ(err, cudaSuccess) << "Failed to reset output buffer";
  }

  void SynchronizeAndAssert() {
    const cudaError_t err = cudaDeviceSynchronize();
    ASSERT_EQ(err, cudaSuccess) << "Kernel failed: " << cudaGetErrorString(err);
  }

  std::vector<uint32_t> CopyOutput(int count) {
    std::vector<uint32_t> host(count);
    const cudaError_t err =
        cudaMemcpy(host.data(), d_output_, sizeof(uint32_t) * count,
                   cudaMemcpyDeviceToHost);
    EXPECT_EQ(err, cudaSuccess) << "Failed to copy output buffer";
    return host;
  }

  uint32_t* d_output_ = nullptr;
  float* d_source_ = nullptr;
  uint8_t* d_global_scratch_ = nullptr;
};

TEST_F(MBarrierSanityTest, Phase) {
  mbarrier_basic_phase_semantics_kernel<<<1, 32>>>(d_output_);
  SynchronizeAndAssert();

  const auto output = CopyOutput(5);
  EXPECT_EQ(output[0], 0u) << "Initial try_wait on current parity should be false";
  EXPECT_EQ(output[1], 1u) << "Completed phase should become observable";
  EXPECT_EQ(output[2], 1u) << "Old parity should remain true after completion";
  EXPECT_EQ(output[3], 0u) << "New parity should start unsatisfied";
  EXPECT_LT(output[4], static_cast<uint32_t>(kPollLimit))
      << "Barrier completion should be observed before the poll limit";
}

TEST_F(MBarrierSanityTest, TryWait) {
  mbarrier_true_false_distinguishability_kernel<<<1, 32>>>(d_output_);
  SynchronizeAndAssert();

  const auto output = CopyOutput(3);
  EXPECT_EQ(output[0], 1u)
      << "Prepared completed barrier should become observable";
  EXPECT_EQ(output[1], 0u)
      << "Unsatisfied barrier should not spuriously return true";
  EXPECT_EQ(output[2], 32u)
      << "Completed barrier should consistently return true";
}

TEST_F(MBarrierSanityTest, Arrive) {
  mbarrier_arrive_visibility_kernel<<<1, 32>>>(d_output_);
  SynchronizeAndAssert();

  const auto output = CopyOutput(3);
  EXPECT_EQ(output[0], 1u)
      << "arrive_expect_tx(0) should become visible to try_wait";
  EXPECT_LT(output[1], static_cast<uint32_t>(kPollLimit))
      << "Visibility poll should converge before the safety bound";
  EXPECT_EQ(output[2], 1u)
      << "Once visible, try_wait on the old parity should stay true";
}

TEST_F(MBarrierSanityTest, HintAndActiveMask) {
  int clock_rate_khz = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&clock_rate_khz, cudaDevAttrClockRate, 0), cudaSuccess);
  for (uint32_t hint_ns : {0u, 1000u}) {
    SCOPED_TRACE(hint_ns);
    ResetOutput();
    ScopedMBarrierTrace capture;
    mbarrier_hint_and_active_mask_kernel<<<1, 32>>>(d_output_, hint_ns);
    SynchronizeAndAssert();
    const std::string trace = capture.Finish();
    SCOPED_TRACE(trace);
    const auto output = CopyOutput(3);
    EXPECT_EQ(output[0], 0u);
    EXPECT_EQ(output[1], 1u) << "Inactive lane must retain its value";
    if (flashgpu::test::running_on_native_gpu()) continue;

    const auto completed = TraceEvents(trace, "state=lane_complete");
    ASSERT_EQ(completed.size(), 1u);
    EXPECT_EQ(TraceNumber(completed[0], "lane"), 0u);
    EXPECT_NE(completed[0].find("result=false"), std::string::npos);
    const auto sleeping = TraceEvents(trace, "state=sleeping next_recheck=");
    if (hint_ns == 0) {
      EXPECT_TRUE(sleeping.empty()) << "Zero hint must not suspend";
      EXPECT_EQ(TraceNumber(completed[0], "cycle"),
                TraceNumber(completed[0], "deadline"));
    } else {
      ASSERT_EQ(sleeping.size(), 1u);
      const uint64_t expected_cycles =
          (uint64_t(hint_ns) * clock_rate_khz + 999999) / 1000000;
      EXPECT_EQ(TraceNumber(completed[0], "deadline") -
                    TraceNumber(sleeping[0], "cycle"), expected_cycles);
      EXPECT_EQ(TraceNumber(completed[0], "cycle"),
                TraceNumber(completed[0], "deadline"));
    }
  }
}

TEST_F(MBarrierSanityTest, NonblockingQueryAllowsFollowingArrival) {
  mbarrier_nonblocking_query_kernel<<<1, 32>>>(d_output_);
  SynchronizeAndAssert();
  const auto output = CopyOutput(4);
  EXPECT_EQ(output[0], 0u);
  EXPECT_EQ(output[1], 1u);
  EXPECT_EQ(output[2], 1u);
  EXPECT_EQ(output[3], 0u);
}

TEST_F(MBarrierSanityTest, NoHintTryWaitPerLane) {
  mbarrier_nohint_per_lane_kernel<<<1, 32>>>(d_output_);
  SynchronizeAndAssert();
  const auto output = CopyOutput(32);
  for (unsigned lane = 0; lane < 32; ++lane)
    EXPECT_EQ(output[lane], lane >= 16 ? 77u : (lane & 1) ? 4u : 5u) << lane;
}

TEST_F(MBarrierSanityTest, DivergentLaneResults) {
  mbarrier_divergent_lane_results_kernel<<<1, 32>>>(d_output_);
  SynchronizeAndAssert();

  const auto output = CopyOutput(2);
  EXPECT_EQ(output[0], 1u)
      << "A lane targeting a completed barrier should return true";
  EXPECT_EQ(output[1], 0u)
      << "A lane targeting an incomplete barrier should return false";
}

TEST_F(MBarrierSanityTest, CompletionDuringSuspension) {
  ScopedMBarrierTrace capture;
  mbarrier_completion_during_suspension_kernel<<<1, 64>>>(d_output_);
  SynchronizeAndAssert();
  const std::string trace = capture.Finish();

  const auto output = CopyOutput(2);
  EXPECT_EQ(output[0], 1u)
      << "Completion during suspension should return true at a recheck";
  EXPECT_EQ(output[1], 1u)
      << "A producer warp must progress while the consumer warp sleeps";
  if (!flashgpu::test::running_on_native_gpu()) {
    // Read the same run-directory config as the simulator. An omitted option
    // retains the simulator's default of zero additional wakeup latency.
    std::ifstream config("gpgpusim.config");
    ASSERT_TRUE(config.is_open());
    uint64_t phase_wakeup_latency = 0;
    std::string line;
    while (std::getline(config, line)) {
      std::istringstream option(line.substr(0, line.find('#')));
      std::string key;
      if (option >> key && key == "-gpgpu_mbarrier_phase_wakeup_latency") {
        ASSERT_TRUE(static_cast<bool>(option >> phase_wakeup_latency))
            << "Invalid phase wakeup latency in gpgpusim.config";
      }
    }
    SCOPED_TRACE(trace);
    const auto sleeping = TraceEvents(trace, "state=sleeping next_recheck=");
    const auto notified = TraceEvents(trace, "event=phase_notification");
    const auto rechecks = TraceEvents(trace, "state=recheck");
    const auto completed = TraceEvents(trace, "state=lane_complete");
    ASSERT_EQ(sleeping.size(), 1u) << "Consumer must actually suspend";
    ASSERT_EQ(notified.size(), 1u);
    ASSERT_EQ(rechecks.size(), 1u);
    ASSERT_EQ(completed.size(), 1u);
    EXPECT_LT(trace.find(sleeping[0]), trace.find(notified[0]));
    EXPECT_LT(trace.find(notified[0]), trace.find(rechecks[0]));
    EXPECT_NE(rechecks[0].find("complete=1 notified=1"), std::string::npos);
    EXPECT_NE(completed[0].find("result=true"), std::string::npos);
    for (const auto& event : {notified[0], rechecks[0], completed[0]}) {
      EXPECT_EQ(TraceNumber(event, "warp"), TraceNumber(sleeping[0], "warp"));
      EXPECT_EQ(TraceNumber(event, "pc"), TraceNumber(sleeping[0], "pc"));
    }
    EXPECT_LT(TraceNumber(completed[0], "cycle"),
              TraceNumber(completed[0], "deadline"));
    EXPECT_LE(TraceNumber(rechecks[0], "cycle"),
              TraceNumber(notified[0], "cycle") + 1);
    EXPECT_EQ(TraceNumber(completed[0], "cycle"),
              TraceNumber(rechecks[0], "cycle") + phase_wakeup_latency);
  }
}

TEST_F(MBarrierSanityTest, TMA) {
  if (!flashgpu::test::running_on_native_gpu() &&
      !flashgpu::test::running_with_sass_frontend()) {
    GTEST_SKIP() << "TMA mbarrier sanity requires native GPU or strict SASS "
                    "functional mode.";
  }
  ResetOutput();

  const size_t shared_memory_bytes =
      static_cast<size_t>(kTmaTensorMapBytes + kTmaTileBytes + sizeof(uint64_t) +
                          128);
  mbarrier_tma_completion_sanity_kernel<<<1, 32, shared_memory_bytes>>>(
      d_source_, d_global_scratch_, d_output_);
  SynchronizeAndAssert();

  const auto output = CopyOutput(3);
  EXPECT_EQ(output[0], 1u)
      << "TMA completion should flip the observer barrier";
  EXPECT_LT(output[1], static_cast<uint32_t>(kPollLimit))
      << "TMA barrier notification should be observed before the safety bound";
  EXPECT_EQ(output[2], 0u) << "Shared-memory tile should match source data";
}
