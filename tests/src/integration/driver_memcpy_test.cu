// Driver 2D/3D memcpy tests: pitched host/device copies with differing
// source and destination pitches, unaligned and async forms, 3D and peer
// forms on the single simulated device, invalid-parameter handling, and the
// runtime cudaMemcpy2D differing-pitch regression.  The driver entry points
// used to print a warning and return success without copying; the runtime
// path asserted equal pitches and overcopied spitch*height bytes.

#include <cuda.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr size_t kWidth = 13;
constexpr size_t kHeight = 5;
constexpr size_t kSrcPitch = 32;
constexpr size_t kDstPitch = 24;

std::vector<uint8_t> MakeSrc() {
  std::vector<uint8_t> src(kSrcPitch * kHeight, 0xEE);
  for (size_t r = 0; r < kHeight; r++)
    for (size_t c = 0; c < kWidth; c++)
      src[r * kSrcPitch + c] = static_cast<uint8_t>(r * 16 + c + 1);
  return src;
}

void ExpectRows(const std::vector<uint8_t> &dst, size_t pitch) {
  for (size_t r = 0; r < kHeight; r++) {
    for (size_t c = 0; c < kWidth; c++)
      EXPECT_EQ(dst[r * pitch + c], static_cast<uint8_t>(r * 16 + c + 1))
          << "row " << r << " col " << c;
    for (size_t c = kWidth; c < pitch; c++)
      EXPECT_EQ(dst[r * pitch + c], 0xEE) << "padding row " << r;
  }
}

}  // namespace

TEST(DriverMemcpyTest, RuntimeMemcpy2DDifferingPitches) {
  auto src = MakeSrc();
  uint8_t *dev = nullptr;
  ASSERT_EQ(cudaMalloc(&dev, kDstPitch * kHeight), cudaSuccess);
  ASSERT_EQ(cudaMemset(dev, 0xEE, kDstPitch * kHeight), cudaSuccess);
  ASSERT_EQ(cudaMemcpy2D(dev, kDstPitch, src.data(), kSrcPitch, kWidth,
                         kHeight, cudaMemcpyHostToDevice),
            cudaSuccess);
  std::vector<uint8_t> dst(kDstPitch * kHeight, 0);
  ASSERT_EQ(cudaMemcpy(dst.data(), dev, dst.size(), cudaMemcpyDeviceToHost),
            cudaSuccess);
  ExpectRows(dst, kDstPitch);
  // Width larger than a pitch is invalid, not an overcopy.
  EXPECT_EQ(cudaMemcpy2D(dev, 8, src.data(), kSrcPitch, kWidth, kHeight,
                         cudaMemcpyHostToDevice),
            cudaErrorInvalidValue);
  cudaFree(dev);
}

TEST(DriverMemcpyTest, DriverMemcpy2DHostDeviceAndBack) {
  auto src = MakeSrc();
  uint8_t *dev_raw = nullptr;
  ASSERT_EQ(cudaMalloc(&dev_raw, kDstPitch * kHeight), cudaSuccess);
  ASSERT_EQ(cudaMemset(dev_raw, 0xEE, kDstPitch * kHeight), cudaSuccess);
  CUdeviceptr dev = reinterpret_cast<CUdeviceptr>(dev_raw);

  CUDA_MEMCPY2D copy = {};
  copy.srcMemoryType = CU_MEMORYTYPE_HOST;
  copy.srcHost = src.data();
  copy.srcPitch = kSrcPitch;
  copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  copy.dstDevice = dev;
  copy.dstPitch = kDstPitch;
  copy.WidthInBytes = kWidth;
  copy.Height = kHeight;
  ASSERT_EQ(cuMemcpy2D(&copy), CUDA_SUCCESS);

  std::vector<uint8_t> dst(kSrcPitch * kHeight, 0xEE);
  CUDA_MEMCPY2D back = {};
  back.srcMemoryType = CU_MEMORYTYPE_DEVICE;
  back.srcDevice = dev;
  back.srcPitch = kDstPitch;
  back.dstMemoryType = CU_MEMORYTYPE_HOST;
  back.dstHost = dst.data();
  back.dstPitch = kSrcPitch;
  back.WidthInBytes = kWidth;
  back.Height = kHeight;
  ASSERT_EQ(cuMemcpy2DUnaligned(&back), CUDA_SUCCESS);
  ExpectRows(dst, kSrcPitch);

  EXPECT_EQ(cuMemcpy2D(nullptr), CUDA_ERROR_INVALID_VALUE);
  copy.dstPitch = 4;  // narrower than WidthInBytes
  EXPECT_EQ(cuMemcpy2D(&copy), CUDA_ERROR_INVALID_VALUE);
  cudaFree(dev_raw);
}

TEST(DriverMemcpyTest, DriverMemcpy3DAndPeerAsync) {
  constexpr size_t depth = 3;
  auto src = MakeSrc();
  std::vector<uint8_t> volume(kSrcPitch * kHeight * depth, 0xEE);
  for (size_t z = 0; z < depth; z++)
    memcpy(volume.data() + z * kSrcPitch * kHeight, src.data(), src.size());

  uint8_t *dev_raw = nullptr;
  ASSERT_EQ(cudaMalloc(&dev_raw, kDstPitch * kHeight * depth), cudaSuccess);
  ASSERT_EQ(cudaMemset(dev_raw, 0xEE, kDstPitch * kHeight * depth),
            cudaSuccess);
  CUdeviceptr dev = reinterpret_cast<CUdeviceptr>(dev_raw);

  CUDA_MEMCPY3D copy = {};
  copy.srcMemoryType = CU_MEMORYTYPE_HOST;
  copy.srcHost = volume.data();
  copy.srcPitch = kSrcPitch;
  copy.srcHeight = kHeight;
  copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  copy.dstDevice = dev;
  copy.dstPitch = kDstPitch;
  copy.dstHeight = kHeight;
  copy.WidthInBytes = kWidth;
  copy.Height = kHeight;
  copy.Depth = depth;
  cudaStream_t rt_stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&rt_stream), cudaSuccess);
  CUstream stream = reinterpret_cast<CUstream>(rt_stream);
  ASSERT_EQ(cuMemcpy3DAsync(&copy, stream), CUDA_SUCCESS);
  ASSERT_EQ(cudaStreamSynchronize(rt_stream), cudaSuccess);

  std::vector<uint8_t> dst(kDstPitch * kHeight * depth, 0);
  ASSERT_EQ(cudaMemcpy(dst.data(), reinterpret_cast<void *>(dev), dst.size(),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (size_t z = 0; z < depth; z++) {
    std::vector<uint8_t> plane(dst.begin() + z * kDstPitch * kHeight,
                               dst.begin() + (z + 1) * kDstPitch * kHeight);
    ExpectRows(plane, kDstPitch);
  }

  // Peer form on the single device/context is a local copy.
  uint8_t *dev2_raw = nullptr;
  ASSERT_EQ(cudaMalloc(&dev2_raw, kDstPitch * kHeight * depth), cudaSuccess);
  ASSERT_EQ(cudaMemset(dev2_raw, 0xEE, kDstPitch * kHeight * depth),
            cudaSuccess);
  CUdeviceptr dev2 = reinterpret_cast<CUdeviceptr>(dev2_raw);
  CUDA_MEMCPY3D_PEER peer = {};
  peer.srcMemoryType = CU_MEMORYTYPE_DEVICE;
  peer.srcDevice = dev;
  peer.srcPitch = kDstPitch;
  peer.srcHeight = kHeight;
  peer.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  peer.dstDevice = dev2;
  peer.dstPitch = kDstPitch;
  peer.dstHeight = kHeight;
  peer.WidthInBytes = kWidth;
  peer.Height = kHeight;
  peer.Depth = depth;
  ASSERT_EQ(cuMemcpy3DPeerAsync(&peer, stream), CUDA_SUCCESS);
  ASSERT_EQ(cudaStreamSynchronize(rt_stream), cudaSuccess);
  std::vector<uint8_t> dst2(dst.size(), 0);
  ASSERT_EQ(cudaMemcpy(dst2.data(), reinterpret_cast<void *>(dev2),
                       dst2.size(), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(dst2, dst);
  EXPECT_EQ(cuMemcpy3D(nullptr), CUDA_ERROR_INVALID_VALUE);
  cudaStreamDestroy(rt_stream);
  cudaFree(dev_raw);
  cudaFree(dev2_raw);
}
