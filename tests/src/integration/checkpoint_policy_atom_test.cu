#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <dlfcn.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>

// Checkpoint driver APIs are resolved dynamically: the simulator library
// provides them, and the test must not gain a link dependency on a toolkit
// driver stub that may predate these symbols.
using CheckpointPidArgsFn = int (*)(int, void *);
using CheckpointPidOutFn = int (*)(int, int *);
using CheckpointHandleFn = int (*)(void *);

template <typename Fn>
Fn checkpoint_symbol(const char *name) {
  return reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, name));
}

int cuCheckpointProcessLock(int pid, void *args) {
  auto fn = checkpoint_symbol<CheckpointPidArgsFn>("cuCheckpointProcessLock");
  return fn ? fn(pid, args) : -1;
}
int cuCheckpointProcessCheckpoint(int pid, void *args) {
  auto fn =
      checkpoint_symbol<CheckpointPidArgsFn>("cuCheckpointProcessCheckpoint");
  return fn ? fn(pid, args) : -1;
}
int cuCheckpointProcessRestore(int pid, void *args) {
  auto fn = checkpoint_symbol<CheckpointPidArgsFn>("cuCheckpointProcessRestore");
  return fn ? fn(pid, args) : -1;
}
int cuCheckpointProcessUnlock(int pid, void *args) {
  auto fn = checkpoint_symbol<CheckpointPidArgsFn>("cuCheckpointProcessUnlock");
  return fn ? fn(pid, args) : -1;
}
int cuCheckpointProcessGetState(int pid, int *state) {
  auto fn = checkpoint_symbol<CheckpointPidOutFn>("cuCheckpointProcessGetState");
  return fn ? fn(pid, state) : -1;
}
int cuCheckpointProcessGetRestoreThreadId(int pid, int *tid) {
  auto fn = checkpoint_symbol<CheckpointPidOutFn>(
      "cuCheckpointProcessGetRestoreThreadId");
  return fn ? fn(pid, tid) : -1;
}
int cuCheckpointOperationComplete(void *handle) {
  auto fn = checkpoint_symbol<CheckpointHandleFn>("cuCheckpointOperationComplete");
  return fn ? fn(handle) : -1;
}

namespace {

// atom/red .noftz.f32 and .v2.f32 forms require a CUDA 12.9+ assembler.
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12090
#define TEST_POLICY_ATOM 1
#endif

#if defined(TEST_POLICY_ATOM)
__global__ void policy_atom_kernel(float2 *pair, float *scalar,
                                   uint64_t *policies, float *loaded,
                                   float *old_pair, float *old_scalar) {
  uint64_t fractional = 0;
  uint64_t range = 0;
  asm volatile(
      "createpolicy.fractional.L2::evict_last.L2::evict_unchanged.b64 %0, "
      "0.5;"
      : "=l"(fractional));
  asm volatile(
      "createpolicy.range.L2::evict_last.L2::evict_first.b64 %0, [%1], "
      "0x1000, 0x2000;"
      : "=l"(range)
      : "l"(pair));
  policies[0] = fractional;
  policies[1] = range;

  // The policy is a hint: loading through it must return the stored value.
  float value = 0.0f;
  asm volatile("ld.global.L2::cache_hint.f32 %0, [%1], %2;"
               : "=f"(value)
               : "l"(scalar), "l"(fractional));
  loaded[0] = value;

  float2 addend = make_float2(0.5f, -1.0f);
  float2 old = make_float2(0.0f, 0.0f);
  asm volatile(
      "atom.global.add.noftz.v2.f32 {%0, %1}, [%2], {%3, %4};"
      : "=f"(old.x), "=f"(old.y)
      : "l"(pair), "f"(addend.x), "f"(addend.y)
      : "memory");
  old_pair[0] = old.x;
  old_pair[1] = old.y;

  float old_one = 0.0f;
  asm volatile("atom.global.max.noftz.f32 %0, [%1], %2;"
               : "=f"(old_one)
               : "l"(scalar), "f"(2.5f)
               : "memory");
  old_scalar[0] = old_one;

  asm volatile("red.global.min.v2.f32 [%0], {%1, %2};"
               :
               : "l"(pair), "f"(1.25f), "f"(10.0f)
               : "memory");
  asm volatile("red.global.add.noftz.f32 [%0], %1;"
               :
               : "l"(scalar), "f"(0.25f)
               : "memory");
}

#endif  // TEST_POLICY_ATOM

__global__ void bump_kernel(float *value) { value[0] += 1.0f; }

float bits_to_float(uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

TEST(CheckpointPolicyAtomIntegrationTest, PolicyBitsAndVectorAtomics) {
#if defined(TEST_POLICY_ATOM)
  float2 *pair = nullptr;
  float *scalar = nullptr;
  uint64_t *policies = nullptr;
  float *loaded = nullptr;
  float *old_pair = nullptr;
  float *old_scalar = nullptr;
  ASSERT_EQ(cudaMalloc(&pair, sizeof(float2)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&scalar, sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&policies, 2 * sizeof(uint64_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&loaded, sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&old_pair, 2 * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&old_scalar, sizeof(float)), cudaSuccess);

  const float2 initial_pair = make_float2(1.0f, 2.0f);
  const float initial_scalar = 2.0f;
  ASSERT_EQ(cudaMemcpy(pair, &initial_pair, sizeof(initial_pair),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(scalar, &initial_scalar, sizeof(initial_scalar),
                       cudaMemcpyHostToDevice),
            cudaSuccess);

  policy_atom_kernel<<<1, 1>>>(pair, scalar, policies, loaded, old_pair,
                               old_scalar);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  uint64_t host_policies[2] = {};
  float host_loaded = 0.0f;
  float host_old_pair[2] = {};
  float host_old_scalar = 0.0f;
  float2 host_pair{};
  float host_scalar = 0.0f;
  ASSERT_EQ(cudaMemcpy(host_policies, policies, sizeof(host_policies),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(&host_loaded, loaded, sizeof(host_loaded),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(host_old_pair, old_pair, sizeof(host_old_pair),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(&host_old_scalar, old_scalar, sizeof(host_old_scalar),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(&host_pair, pair, sizeof(host_pair),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(&host_scalar, scalar, sizeof(host_scalar),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);

  // Fractional policy: magic, kind, priorities, exact f32 fraction.
  EXPECT_EQ(host_policies[0] >> 60, 0xCULL);
  EXPECT_EQ((host_policies[0] >> 59) & 1ULL, 0ULL);
  EXPECT_EQ((host_policies[0] >> 56) & 7ULL, 2ULL);  // evict_last
  EXPECT_EQ((host_policies[0] >> 53) & 7ULL, 3ULL);  // evict_unchanged
  EXPECT_EQ(bits_to_float(static_cast<uint32_t>(host_policies[0])), 0.5f);
  // Range policy: kind bit set, distinct bits.
  EXPECT_EQ((host_policies[1] >> 59) & 1ULL, 1ULL);
  EXPECT_EQ((host_policies[1] >> 56) & 7ULL, 2ULL);  // evict_last
  EXPECT_EQ((host_policies[1] >> 53) & 7ULL, 1ULL);  // evict_first
  EXPECT_NE(host_policies[0], host_policies[1]);

  EXPECT_EQ(host_loaded, 2.0f);
  EXPECT_EQ(host_old_pair[0], 1.0f);
  EXPECT_EQ(host_old_pair[1], 2.0f);
  EXPECT_EQ(host_old_scalar, 2.0f);
  // pair: (1+0.5, 2-1) then red.min.v2 with (1.25, 10) -> (1.25, 1)
  EXPECT_EQ(host_pair.x, 1.25f);
  EXPECT_EQ(host_pair.y, 1.0f);
  // scalar: max(2, 2.5) + 0.25
  EXPECT_EQ(host_scalar, 2.75f);

  EXPECT_EQ(cudaFree(pair), cudaSuccess);
  EXPECT_EQ(cudaFree(scalar), cudaSuccess);
  EXPECT_EQ(cudaFree(policies), cudaSuccess);
  EXPECT_EQ(cudaFree(loaded), cudaSuccess);
  EXPECT_EQ(cudaFree(old_pair), cudaSuccess);
  EXPECT_EQ(cudaFree(old_scalar), cudaSuccess);

#else
  GTEST_SKIP() << "atom/red .noftz.f32 requires CUDA 12.9+.";
#endif
}

TEST(CheckpointPolicyAtomIntegrationTest, NoFtzPreservesSubnormal) {
#if defined(TEST_POLICY_ATOM)
  float *scalar = nullptr;
  float *old_scalar = nullptr;
  float2 *pair = nullptr;
  uint64_t *policies = nullptr;
  float *loaded = nullptr;
  float *old_pair = nullptr;
  ASSERT_EQ(cudaMalloc(&scalar, sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&old_scalar, sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&pair, sizeof(float2)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&policies, 2 * sizeof(uint64_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&loaded, sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&old_pair, 2 * sizeof(float)), cudaSuccess);
  const float tiny = bits_to_float(1);
  const float2 zero_pair = make_float2(0.0f, 0.0f);
  ASSERT_EQ(cudaMemcpy(scalar, &tiny, sizeof(tiny), cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(pair, &zero_pair, sizeof(zero_pair),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  policy_atom_kernel<<<1, 1>>>(pair, scalar, policies, loaded, old_pair,
                               old_scalar);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  float host_loaded = 0.0f;
  ASSERT_EQ(cudaMemcpy(&host_loaded, loaded, sizeof(host_loaded),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(host_loaded, tiny);
  EXPECT_EQ(cudaFree(scalar), cudaSuccess);
  EXPECT_EQ(cudaFree(old_scalar), cudaSuccess);
  EXPECT_EQ(cudaFree(pair), cudaSuccess);
  EXPECT_EQ(cudaFree(policies), cudaSuccess);
  EXPECT_EQ(cudaFree(loaded), cudaSuccess);
  EXPECT_EQ(cudaFree(old_pair), cudaSuccess);

#else
  GTEST_SKIP() << "atom/red .noftz.f32 requires CUDA 12.9+.";
#endif
}

TEST(CheckpointPolicyAtomIntegrationTest, CheckpointCycleGatesLaunches) {
  float *value = nullptr;
  ASSERT_EQ(cudaMalloc(&value, sizeof(float)), cudaSuccess);
  const float initial = 41.0f;
  ASSERT_EQ(cudaMemcpy(value, &initial, sizeof(initial),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  bump_kernel<<<1, 1>>>(value);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const int pid = static_cast<int>(getpid());
  int state = -1;
  ASSERT_EQ(cuCheckpointProcessGetState(pid, &state), 0);
  EXPECT_EQ(state, 0);  // running
  // Another process and bad arguments fail closed.
  EXPECT_NE(cuCheckpointProcessLock(pid + 1, nullptr), 0);
  EXPECT_NE(cuCheckpointProcessGetState(pid, nullptr), 0);
  uint64_t reserved_args[8] = {};
  reserved_args[3] = 1;
  EXPECT_NE(cuCheckpointProcessUnlock(pid, reserved_args), 0);
  EXPECT_NE(cuCheckpointOperationComplete(nullptr), 0);
  int tid = 0;
  EXPECT_EQ(cuCheckpointProcessGetRestoreThreadId(pid, &tid), 0);
  EXPECT_GT(tid, 0);

  uint64_t lock_args[8] = {};
  ASSERT_EQ(cuCheckpointProcessLock(pid, lock_args), 0);
  ASSERT_EQ(cuCheckpointProcessGetState(pid, &state), 0);
  EXPECT_EQ(state, 1);  // locked
  // New launches are rejected while locked.
  bump_kernel<<<1, 1>>>(value);
  EXPECT_NE(cudaGetLastError(), cudaSuccess);

  ASSERT_EQ(cuCheckpointProcessCheckpoint(pid, nullptr), 0);
  ASSERT_EQ(cuCheckpointProcessGetState(pid, &state), 0);
  EXPECT_EQ(state, 2);  // checkpointed
  EXPECT_NE(cuCheckpointProcessUnlock(pid, nullptr), 0);

  ASSERT_EQ(cuCheckpointProcessRestore(pid, nullptr), 0);
  ASSERT_EQ(cuCheckpointProcessGetState(pid, &state), 0);
  EXPECT_EQ(state, 1);  // locked again
  ASSERT_EQ(cuCheckpointProcessUnlock(pid, nullptr), 0);
  ASSERT_EQ(cuCheckpointProcessGetState(pid, &state), 0);
  EXPECT_EQ(state, 0);  // running

  // Memory survived the cycle and launches work again.
  bump_kernel<<<1, 1>>>(value);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  float host_value = 0.0f;
  ASSERT_EQ(cudaMemcpy(&host_value, value, sizeof(host_value),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(host_value, 43.0f);
  EXPECT_EQ(cudaFree(value), cudaSuccess);
}

}  // namespace
