// Host checks for array sparse-properties / plane /
// memory-requirement queries (driver and runtime spellings).
#include <gtest/gtest.h>
#include <cstring>

extern "C" {
struct ChannelDesc {
  int x, y, z, w;
  int f;
};
int cudaMallocArray(void **array, const ChannelDesc *desc, size_t width,
                    size_t height);
int cudaFreeArray(void *array);
struct SparseProps {
  struct {
    unsigned int width, height, depth;
  } tileExtent;
  unsigned int miptailFirstLevel;
  unsigned long long miptailSize;
  unsigned int flags;
  unsigned int reserved[4];
};
struct MemReq {
  size_t size;
  size_t alignment;
  unsigned int reserved[4];
};
int cuArrayGetSparseProperties(SparseProps *props, void *array);
int cuArrayGetPlane(void **plane, void *array, unsigned int planeIdx);
int cuArrayGetMemoryRequirements(MemReq *req, void *array, int device);
int cudaArrayGetSparseProperties(SparseProps *props, void *array);
int cudaArrayGetPlane(void **plane, void *array, unsigned int planeIdx);
int cudaArrayGetMemoryRequirements(MemReq *req, void *array, int device);
}

TEST(CudaArraySparse, Queries) {
  ChannelDesc desc{8, 8, 8, 8, 0};  // 4 bytes per element
  void *array = nullptr;
  ASSERT_EQ(cudaMallocArray(&array, &desc, 64, 32), 0);
  ASSERT_NE(array, nullptr);

  SparseProps props;
  std::memset(&props, 0xff, sizeof(props));
  ASSERT_EQ(cudaArrayGetSparseProperties(&props, array), 0);
  EXPECT_EQ(props.tileExtent.width, 64u);
  EXPECT_EQ(props.tileExtent.height, 32u);
  EXPECT_EQ(props.tileExtent.depth, 1u);
  EXPECT_EQ(props.miptailFirstLevel, 0u);
  EXPECT_EQ(props.miptailSize, 64ull * 32 * 4);
  EXPECT_EQ(props.flags, 1u);  // SingleMipTail

  SparseProps driver_props;
  ASSERT_EQ(cuArrayGetSparseProperties(&driver_props, array), 0);
  EXPECT_EQ(driver_props.miptailSize, props.miptailSize);

  MemReq req;
  ASSERT_EQ(cudaArrayGetMemoryRequirements(&req, array, 0), 0);
  EXPECT_EQ(req.alignment, 64u * 1024);
  EXPECT_EQ(req.size % req.alignment, 0u);
  EXPECT_GE(req.size, 64u * 32 * 4);
  MemReq driver_req;
  ASSERT_EQ(cuArrayGetMemoryRequirements(&driver_req, array, 0), 0);
  EXPECT_EQ(driver_req.size, req.size);
  EXPECT_EQ(cudaArrayGetMemoryRequirements(&req, array, 9), 101);
  EXPECT_EQ(cuArrayGetMemoryRequirements(&req, array, 9), 101);

  void *plane = nullptr;
  ASSERT_EQ(cudaArrayGetPlane(&plane, array, 0), 0);
  EXPECT_EQ(plane, array);
  EXPECT_EQ(cudaArrayGetPlane(&plane, array, 1), 1);
  ASSERT_EQ(cuArrayGetPlane(&plane, array, 0), 0);
  EXPECT_EQ(plane, array);
  EXPECT_EQ(cuArrayGetPlane(&plane, array, 2), 1);

  EXPECT_EQ(cudaArrayGetSparseProperties(nullptr, array), 1);
  EXPECT_EQ(cudaArrayGetSparseProperties(&props, nullptr), 1);
  EXPECT_EQ(cuArrayGetPlane(nullptr, array, 0), 1);
  EXPECT_EQ(cudaFreeArray(array), 0);
}
