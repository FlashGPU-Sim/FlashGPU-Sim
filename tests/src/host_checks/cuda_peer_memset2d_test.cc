// Host checks for cudaDeviceCanAccessPeer / cudaDeviceEnablePeerAccess /
// cudaDeviceDisablePeerAccess / cudaSetValidDevices / cudaMemset2D.
// Prototypes are declared locally so the test does not depend on the
// toolkit runtime header matching the simulator library.
#include <gtest/gtest.h>
#include <cstring>

extern "C" {
int cudaGetDeviceCount(int *count);
int cudaSetDevice(int device);
int cudaGetDevice(int *device);
int cudaMalloc(void **devPtr, size_t size);
int cudaFree(void *devPtr);
int cudaMemcpy(void *dst, const void *src, size_t count, int kind);
int cudaMemset(void *devPtr, int value, size_t count);
int cudaMemset2D(void *devPtr, size_t pitch, int value, size_t width,
                 size_t height);
int cudaDeviceCanAccessPeer(int *canAccessPeer, int device, int peerDevice);
int cudaDeviceEnablePeerAccess(int peerDevice, unsigned int flags);
int cudaDeviceDisablePeerAccess(int peerDevice);
int cudaSetValidDevices(int *device_arr, int len);
}

namespace {
constexpr int kSuccess = 0;
constexpr int kInvalidValue = 1;
constexpr int kInvalidDevice = 101;
constexpr int kPeerAccessUnsupported = 217;
constexpr int kPeerAccessNotEnabled = 705;
constexpr int kMemcpyDeviceToHost = 2;
}  // namespace

TEST(CudaPeer, CanAccessPeerValidation) {
  int count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&count), kSuccess);
  ASSERT_GE(count, 1);
  int can = -1;
  EXPECT_EQ(cudaDeviceCanAccessPeer(nullptr, 0, 0), kInvalidValue);
  EXPECT_EQ(cudaDeviceCanAccessPeer(&can, -1, 0), kInvalidDevice);
  EXPECT_EQ(cudaDeviceCanAccessPeer(&can, 0, count), kInvalidDevice);
  // A device never needs peer access to itself, and distinct
  // simulated devices have no peer mapping.
  EXPECT_EQ(cudaDeviceCanAccessPeer(&can, 0, 0), kSuccess);
  EXPECT_EQ(can, 0);
}

TEST(CudaPeer, EnableDisablePeerAccess) {
  ASSERT_EQ(cudaSetDevice(0), kSuccess);
  EXPECT_EQ(cudaDeviceEnablePeerAccess(0, 1), kInvalidValue);
  EXPECT_EQ(cudaDeviceEnablePeerAccess(0, 0), kInvalidDevice);
  EXPECT_EQ(cudaDeviceEnablePeerAccess(9999, 0), kInvalidDevice);
  EXPECT_EQ(cudaDeviceDisablePeerAccess(0), kInvalidDevice);
  EXPECT_EQ(cudaDeviceDisablePeerAccess(9999), kInvalidDevice);
  int count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&count), kSuccess);
  if (count > 1) {
    EXPECT_EQ(cudaDeviceEnablePeerAccess(1, 0), kPeerAccessUnsupported);
    EXPECT_EQ(cudaDeviceDisablePeerAccess(1), kPeerAccessNotEnabled);
  }
}

TEST(CudaPeer, SetValidDevices) {
  EXPECT_EQ(cudaSetValidDevices(nullptr, 1), kInvalidValue);
  int dev = 0;
  EXPECT_EQ(cudaSetValidDevices(&dev, 0), kInvalidValue);
  int bad = 9999;
  EXPECT_EQ(cudaSetValidDevices(&bad, 1), kInvalidDevice);
  int good[] = {0, 0};
  EXPECT_EQ(cudaSetValidDevices(good, 2), kSuccess);
  int current = -1;
  EXPECT_EQ(cudaGetDevice(&current), kSuccess);
  EXPECT_EQ(current, 0);
}

TEST(CudaMemset2D, PitchedRowsOnly) {
  const size_t pitch = 16, width = 8, height = 4;
  unsigned char *dev = nullptr;
  ASSERT_EQ(cudaMalloc((void **)&dev, pitch * height), kSuccess);
  ASSERT_EQ(cudaMemset(dev, 0x11, pitch * height), kSuccess);
  EXPECT_EQ(cudaMemset2D(dev, pitch, 0x5a, width, height), kSuccess);
  unsigned char host[pitch * height];
  ASSERT_EQ(cudaMemcpy(host, dev, sizeof(host), kMemcpyDeviceToHost),
            kSuccess);
  for (size_t row = 0; row < height; row++) {
    for (size_t col = 0; col < pitch; col++) {
      EXPECT_EQ(host[row * pitch + col], col < width ? 0x5a : 0x11)
          << "row " << row << " col " << col;
    }
  }
  EXPECT_EQ(cudaMemset2D(dev, width - 1, 0, width, height), kInvalidValue);
  EXPECT_EQ(cudaMemset2D(nullptr, pitch, 0, width, height), kInvalidValue);
  EXPECT_EQ(cudaMemset2D(nullptr, pitch, 0, 0, height), kSuccess);
  EXPECT_EQ(cudaMemset2D(dev, pitch, 0, width, 0), kSuccess);
  EXPECT_EQ(cudaFree(dev), kSuccess);
}
