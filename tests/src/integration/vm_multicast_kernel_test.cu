// Kernel-side virtual memory + multimem test: a kernel writes through
// one VA alias and reads through another, then uses multimem.ld_reduce /
// multimem.st / multimem.red on a multicast VA with two bound
// allocations (the simulated NVLink-SHARP team).
#include <gtest/gtest.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstring>

namespace {
constexpr size_t kGranule = 64 * 1024;

__global__ void alias_kernel(float *write_va, const float *read_va,
                             float *out) {
  if (threadIdx.x == 0) {
    write_va[0] = 41.0f;
    out[0] = read_va[0] + 1.0f;
  }
}
__global__ void multimem_kernel(float *mc, float *out) {
  if (threadIdx.x == 0) {
    float reduced;
    asm volatile("multimem.ld_reduce.global.add.f32 %0, [%1];"
                 : "=f"(reduced)
                 : "l"(mc));
    out[0] = reduced;
    asm volatile("multimem.st.global.f32 [%0], %1;" ::"l"(mc), "f"(7.0f));
    asm volatile("multimem.red.global.add.f32 [%0], %1;" ::"l"(mc), "f"(1.0f));
  }
}
__global__ void multimem_vec_kernel(unsigned *mc, unsigned *out) {
  if (threadIdx.x == 0) {
    unsigned a, b, c, d;
    asm volatile(
        "multimem.ld_reduce.global.add.v4.f16x2 {%0, %1, %2, %3}, [%4];"
        : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
        : "l"(mc));
    out[0] = a;
    out[1] = b;
    out[2] = c;
    out[3] = d;
  }
}

struct VmAlloc {
  CUmemGenericAllocationHandle handle = 0;
  CUdeviceptr va = 0;
  void create() {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    ASSERT_EQ(cuMemCreate(&handle, kGranule, &prop, 0), CUDA_SUCCESS);
    ASSERT_EQ(cuMemAddressReserve(&va, kGranule, 0, 0, 0), CUDA_SUCCESS);
    ASSERT_EQ(cuMemMap(va, kGranule, 0, handle, 0), CUDA_SUCCESS);
    CUmemAccessDesc desc{};
    desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    ASSERT_EQ(cuMemSetAccess(va, kGranule, &desc, 1), CUDA_SUCCESS);
  }
  void destroy() {
    if (va) {
      cuMemUnmap(va, kGranule);
      cuMemAddressFree(va, kGranule);
      va = 0;
    }
    if (handle) cuMemRelease(handle);
    handle = 0;
  }
  ~VmAlloc() { destroy(); }
};
}  // namespace

TEST(VmMulticastKernel, AliasAndMultimem) {
  ASSERT_EQ(cuInit(0), CUDA_SUCCESS);
  CUdevice dev;
  ASSERT_EQ(cuDeviceGet(&dev, 0), CUDA_SUCCESS);
  CUcontext ctx;
  ASSERT_EQ(cuDevicePrimaryCtxRetain(&ctx, dev), CUDA_SUCCESS);
  ASSERT_EQ(cuCtxSetCurrent(ctx), CUDA_SUCCESS);

  VmAlloc a, b;
  a.create();
  b.create();
  float *out = nullptr;
  ASSERT_EQ(cudaMalloc(&out, 4 * sizeof(float)), cudaSuccess);

  // Alias: second VA for a's allocation.
  CUdeviceptr alias = 0;
  ASSERT_EQ(cuMemAddressReserve(&alias, kGranule, 0, 0, 0), CUDA_SUCCESS);
  ASSERT_EQ(cuMemMap(alias, kGranule, 0, a.handle, 0), CUDA_SUCCESS);
  CUmemAccessDesc desc{};
  desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  ASSERT_EQ(cuMemSetAccess(alias, kGranule, &desc, 1), CUDA_SUCCESS);
  alias_kernel<<<1, 1>>>((float *)alias, (float *)a.va, out);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  float host_out = 0;
  ASSERT_EQ(cudaMemcpy(&host_out, out, sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(host_out, 42.0f);
  cuMemUnmap(alias, kGranule);
  cuMemAddressFree(alias, kGranule);

  // Multicast team of two allocations.
  float one_half = 1.5f, two_half = 2.5f;
  ASSERT_EQ(cuMemcpyHtoD(a.va, &one_half, sizeof(float)), CUDA_SUCCESS);
  ASSERT_EQ(cuMemcpyHtoD(b.va, &two_half, sizeof(float)), CUDA_SUCCESS);
  CUmulticastObjectProp mc_prop{};
  mc_prop.numDevices = 2;
  mc_prop.size = kGranule;
  CUmemGenericAllocationHandle mc = 0;
  ASSERT_EQ(cuMulticastCreate(&mc, &mc_prop), CUDA_SUCCESS);
  ASSERT_EQ(cuMulticastAddDevice(mc, dev), CUDA_SUCCESS);
  ASSERT_EQ(cuMulticastAddDevice(mc, dev), CUDA_SUCCESS);
  ASSERT_EQ(cuMulticastBindMem(mc, 0, a.handle, 0, kGranule, 0), CUDA_SUCCESS);
  ASSERT_EQ(cuMulticastBindMem(mc, 0, b.handle, 0, kGranule, 0), CUDA_SUCCESS);
  CUdeviceptr mc_va = 0;
  ASSERT_EQ(cuMemAddressReserve(&mc_va, kGranule, 0, 0, 0), CUDA_SUCCESS);
  ASSERT_EQ(cuMemMap(mc_va, kGranule, 0, mc, 0), CUDA_SUCCESS);
  ASSERT_EQ(cuMemSetAccess(mc_va, kGranule, &desc, 1), CUDA_SUCCESS);

  multimem_kernel<<<1, 1>>>((float *)mc_va, out);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(&host_out, out, sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(host_out, 4.0f);  // 1.5 + 2.5 reduced across the team
  float ra = 0, rb = 0;
  ASSERT_EQ(cuMemcpyDtoH(&ra, a.va, sizeof(float)), CUDA_SUCCESS);
  ASSERT_EQ(cuMemcpyDtoH(&rb, b.va, sizeof(float)), CUDA_SUCCESS);
  EXPECT_EQ(ra, 8.0f);  // broadcast store 7, then red.add 1 in each
  EXPECT_EQ(rb, 8.0f);

  // Vector f16x2 reduction: a = {1,2} packed pairs, b = {10,20}.
  auto pack = [](float lo, float hi) {
    __half2 h = __halves2half2(__float2half(lo), __float2half(hi));
    unsigned u;
    std::memcpy(&u, &h, 4);
    return u;
  };
  unsigned a_vals[4], b_vals[4];
  for (int i = 0; i < 4; i++) {
    a_vals[i] = pack(1.0f + i, 2.0f + i);
    b_vals[i] = pack(10.0f, 20.0f);
  }
  ASSERT_EQ(cuMemcpyHtoD(a.va, a_vals, sizeof(a_vals)), CUDA_SUCCESS);
  ASSERT_EQ(cuMemcpyHtoD(b.va, b_vals, sizeof(b_vals)), CUDA_SUCCESS);
  unsigned *uout = nullptr;
  ASSERT_EQ(cudaMalloc(&uout, 4 * sizeof(unsigned)), cudaSuccess);
  multimem_vec_kernel<<<1, 1>>>((unsigned *)mc_va, uout);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  unsigned host_u[4] = {};
  ASSERT_EQ(cudaMemcpy(host_u, uout, sizeof(host_u), cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int i = 0; i < 4; i++) EXPECT_EQ(host_u[i], pack(11.0f + i, 22.0f + i));

  cuMemUnmap(mc_va, kGranule);
  cuMemAddressFree(mc_va, kGranule);
  cuMemRelease(mc);
  cudaFree(out);
  cudaFree(uout);
  cuDevicePrimaryCtxRelease(dev);
}
