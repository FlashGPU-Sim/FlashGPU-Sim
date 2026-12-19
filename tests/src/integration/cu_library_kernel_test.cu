// Driver library/kernel API tests: cuLibraryLoadFromFile, cuLibraryGetKernel,
// cuLibraryGetKernelCount, cuLibraryEnumerateKernels, cuLibraryGetModule,
// cuKernelGetFunction, cuKernelGetLibrary, cuKernelSetAttribute,
// cuKernelGetAttribute, cuLibraryUnload invalidation.
//
// The library image is a sidecar PTX module (empty .cubin plus .ptx/.ptxinfo),
// the same loading path cuModuleLoad uses in the simulator.

#include <cuda.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

const char *kPtx = R"PTX(
.version 8.5
.target sm_90
.address_size 64

.visible .entry lib_add_one(
    .param .u64 lib_add_one_param_0
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [lib_add_one_param_0];
    mov.u32 %r1, %tid.x;
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra $L_done;
    ld.global.u32 %r2, [%rd1];
    add.u32 %r3, %r2, 1;
    st.global.u32 [%rd1], %r3;
$L_done:
    ret;
}

.visible .entry lib_write42(
    .param .u64 lib_write42_param_0
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<3>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [lib_write42_param_0];
    mov.u32 %r1, %tid.x;
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra $L_done2;
    mov.u32 %r2, 42;
    st.global.u32 [%rd1], %r2;
$L_done2:
    ret;
}
)PTX";

struct LibraryFixture {
  std::string dir;
  std::string cubin_path;
  CUlibrary library = nullptr;

  bool Load(std::string *error) {
    char tmpl[] = "/tmp/cu-library-XXXXXX";
    char *made = mkdtemp(tmpl);
    if (!made) {
      *error = "mkdtemp failed";
      return false;
    }
    dir = made;
    cubin_path = dir + "/k.cubin";
    {
      std::ofstream ptx(dir + "/k.ptx");
      ptx << kPtx;
      std::ofstream info(dir + "/k.ptxinfo");
      info << "ptxas info    : 0 bytes gmem\n"
              "ptxas info    : Compiling entry function 'lib_add_one' for "
              "'sm_90'\n"
              "ptxas info    : Function properties for lib_add_one\n"
              "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill "
              "loads\n"
              "ptxas info    : Used 8 registers, 0 bytes smem, 0 bytes "
              "cmem[0], 0 bytes lmem\n"
              "ptxas info    : Compiling entry function 'lib_write42' for "
              "'sm_90'\n"
              "ptxas info    : Function properties for lib_write42\n"
              "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill "
              "loads\n"
              "ptxas info    : Used 8 registers, 0 bytes smem, 0 bytes "
              "cmem[0], 0 bytes lmem\n";
      std::ofstream cubin(cubin_path);
      if (!ptx || !info || !cubin) {
        *error = "failed to write sidecar PTX";
        return false;
      }
    }
    if (cuInit(0) != CUDA_SUCCESS) {
      *error = "cuInit failed";
      return false;
    }
    CUresult r = cuLibraryLoadFromFile(&library, cubin_path.c_str(), nullptr,
                                       nullptr, 0, nullptr, nullptr, 0);
    if (r != CUDA_SUCCESS) {
      *error = "cuLibraryLoadFromFile failed";
      return false;
    }
    return true;
  }

  void Cleanup() {
    if (!dir.empty()) {
      std::remove((dir + "/k.cubin").c_str());
      std::remove((dir + "/k.ptx").c_str());
      std::remove((dir + "/k.ptxinfo").c_str());
      rmdir(dir.c_str());
    }
  }
};

}  // namespace

TEST(CuLibraryKernelTest, LoadEnumerateLaunchUnload) {
  LibraryFixture fx;
  std::string error;
  ASSERT_TRUE(fx.Load(&error)) << error;

  unsigned int count = 0;
  ASSERT_EQ(cuLibraryGetKernelCount(&count, fx.library), CUDA_SUCCESS);
  EXPECT_EQ(count, 2u);

  std::vector<CUkernel> kernels(count);
  ASSERT_EQ(cuLibraryEnumerateKernels(kernels.data(), count, fx.library),
            CUDA_SUCCESS);
  EXPECT_NE(kernels[0], nullptr);
  EXPECT_NE(kernels[1], nullptr);
  EXPECT_NE(kernels[0], kernels[1]);

  CUkernel add_one = nullptr;
  ASSERT_EQ(cuLibraryGetKernel(&add_one, fx.library, "lib_add_one"),
            CUDA_SUCCESS);
  // Repeated lookup returns the same kernel handle.
  CUkernel add_one_again = nullptr;
  ASSERT_EQ(cuLibraryGetKernel(&add_one_again, fx.library, "lib_add_one"),
            CUDA_SUCCESS);
  EXPECT_EQ(add_one, add_one_again);

  CUkernel missing = nullptr;
  EXPECT_NE(cuLibraryGetKernel(&missing, fx.library, "no_such_kernel"),
            CUDA_SUCCESS);

  CUmodule module = nullptr;
  ASSERT_EQ(cuLibraryGetModule(&module, fx.library), CUDA_SUCCESS);
  EXPECT_NE(module, nullptr);

  CUlibrary owner = nullptr;
  ASSERT_EQ(cuKernelGetLibrary(&owner, add_one), CUDA_SUCCESS);
  EXPECT_EQ(owner, fx.library);

  CUfunction function = nullptr;
  ASSERT_EQ(cuKernelGetFunction(&function, add_one), CUDA_SUCCESS);
  EXPECT_NE(function, nullptr);

  EXPECT_EQ(cuKernelSetAttribute(
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 0, add_one, 0),
            CUDA_SUCCESS);
  const char *kernel_name = nullptr;
  ASSERT_EQ(cuKernelGetName(&kernel_name, add_one), CUDA_SUCCESS);
  EXPECT_STREQ(kernel_name, "lib_add_one");
  int attr = -1;
  EXPECT_EQ(cuKernelGetAttribute(&attr, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                 add_one, 0),
            CUDA_SUCCESS);

  int *d_value = nullptr;
  ASSERT_EQ(cudaMalloc(&d_value, sizeof(int)), cudaSuccess);
  int host = 41;
  ASSERT_EQ(cudaMemcpy(d_value, &host, sizeof(int), cudaMemcpyHostToDevice),
            cudaSuccess);
  void *args[] = {&d_value};
  ASSERT_EQ(cuLaunchKernel(function, 1, 1, 1, 32, 1, 1, 0, nullptr, args,
                           nullptr),
            CUDA_SUCCESS);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(&host, d_value, sizeof(int), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(host, 42);
  cudaFree(d_value);

  ASSERT_EQ(cuLibraryUnload(fx.library), CUDA_SUCCESS);
  // Kernels and the library itself are invalid after unload.
  CUfunction after = nullptr;
  EXPECT_EQ(cuKernelGetFunction(&after, add_one), CUDA_ERROR_INVALID_HANDLE);
  CUkernel after_kernel = nullptr;
  EXPECT_EQ(cuLibraryGetKernel(&after_kernel, fx.library, "lib_add_one"),
            CUDA_ERROR_INVALID_HANDLE);
  EXPECT_EQ(cuLibraryUnload(fx.library), CUDA_ERROR_INVALID_HANDLE);
  fx.Cleanup();
}

TEST(CuLibraryKernelTest, InvalidArguments) {
  CUlibrary library = nullptr;
  EXPECT_EQ(cuLibraryLoadFromFile(nullptr, "x.cubin", nullptr, nullptr, 0,
                                  nullptr, nullptr, 0),
            CUDA_ERROR_INVALID_VALUE);
  EXPECT_EQ(cuLibraryLoadFromFile(&library, nullptr, nullptr, nullptr, 0,
                                  nullptr, nullptr, 0),
            CUDA_ERROR_INVALID_VALUE);
  EXPECT_EQ(cuLibraryLoadData(&library, nullptr, nullptr, nullptr, 0, nullptr,
                              nullptr, 0),
            CUDA_ERROR_INVALID_VALUE);
  // CU_LIBRARY_BINARY_IS_PRESERVED is invalid with LoadFromFile.
  CUlibraryOption option = CU_LIBRARY_BINARY_IS_PRESERVED;
  void *option_value = nullptr;
  EXPECT_EQ(cuLibraryLoadFromFile(&library, "x.cubin", nullptr, nullptr, 0,
                                  &option, &option_value, 1),
            CUDA_ERROR_INVALID_VALUE);
  unsigned int count = 0;
  EXPECT_EQ(cuLibraryGetKernelCount(&count, nullptr),
            CUDA_ERROR_INVALID_HANDLE);
  EXPECT_EQ(cuLibraryGetKernelCount(nullptr, nullptr),
            CUDA_ERROR_INVALID_VALUE);
}
