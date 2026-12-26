// Host checks for cudaGetErrorName / cudaGetErrorString and the
// cooperative multi-device launch validation paths.
#include <gtest/gtest.h>
#include <cstring>

extern "C" {
const char *cudaGetErrorName(int error);
const char *cudaGetErrorString(int error);
struct LaunchParams {
  void *function;
  unsigned int gridDimX, gridDimY, gridDimZ;
  unsigned int blockDimX, blockDimY, blockDimZ;
  unsigned int sharedMemBytes;
  void *hStream;
  void **kernelParams;
};
int cuLaunchCooperativeKernel(void *f, unsigned int gx, unsigned int gy,
                              unsigned int gz, unsigned int bx,
                              unsigned int by, unsigned int bz,
                              unsigned int shared, void *stream,
                              void **params);
int cuLaunchCooperativeKernelMultiDevice(LaunchParams *list,
                                         unsigned int numDevices,
                                         unsigned int flags);
}

TEST(CudaErrorName, KnownCodes) {
  EXPECT_STREQ(cudaGetErrorName(0), "cudaSuccess");
  EXPECT_STREQ(cudaGetErrorName(1), "cudaErrorInvalidValue");
  EXPECT_STREQ(cudaGetErrorName(2), "cudaErrorMemoryAllocation");
  EXPECT_STREQ(cudaGetErrorName(101), "cudaErrorInvalidDevice");
  EXPECT_STREQ(cudaGetErrorName(217), "cudaErrorPeerAccessUnsupported");
  EXPECT_STREQ(cudaGetErrorName(704), "cudaErrorPeerAccessAlreadyEnabled");
  EXPECT_STREQ(cudaGetErrorName(801), "cudaErrorNotSupported");
  EXPECT_STREQ(cudaGetErrorName(999), "cudaErrorUnknown");
}

TEST(CudaErrorName, UnknownCodesAndString) {
  EXPECT_STREQ(cudaGetErrorName(424242), "cudaErrorUnknown");
  EXPECT_STREQ(cudaGetErrorName(-7), "cudaErrorUnknown");
  EXPECT_STREQ(cudaGetErrorString(0), "no error");
  const char *s = cudaGetErrorString(101);
  ASSERT_NE(s, nullptr);
  EXPECT_NE(std::strstr(s, "cudaErrorInvalidDevice"), nullptr);
  EXPECT_NE(std::strstr(s, "101"), nullptr);
}

TEST(CoopMultiDevice, Validation) {
  EXPECT_EQ(cuLaunchCooperativeKernel(nullptr, 1, 1, 1, 1, 1, 1, 0, nullptr,
                                      nullptr),
            400);
  EXPECT_EQ(cuLaunchCooperativeKernelMultiDevice(nullptr, 1, 0), 1);
  LaunchParams params{};
  EXPECT_EQ(cuLaunchCooperativeKernelMultiDevice(&params, 0, 0), 1);
  EXPECT_EQ(cuLaunchCooperativeKernelMultiDevice(&params, 1, 1), 1);
  // Several devices are not modelled; fail closed, do not launch.
  EXPECT_EQ(cuLaunchCooperativeKernelMultiDevice(&params, 2, 0), 801);
  // One device but no function.
  EXPECT_EQ(cuLaunchCooperativeKernelMultiDevice(&params, 1, 0), 400);
}
