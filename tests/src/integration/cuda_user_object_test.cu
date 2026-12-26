// CUDA user object tests: create/retain/release reference counting, destroy
// callback exactly once at zero, graph retain/release accounting.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

namespace {
int g_destroy_calls = 0;
void *g_destroy_ptr = nullptr;
void destroy_cb(void *ptr) {
  g_destroy_calls++;
  g_destroy_ptr = ptr;
}
}  // namespace

TEST(CudaUserObjectTest, RefcountDestroyOnce) {
  g_destroy_calls = 0;
  g_destroy_ptr = nullptr;
  int payload = 0;
  cudaUserObject_t object = nullptr;
  ASSERT_EQ(cudaUserObjectCreate(&object, &payload, destroy_cb, 2,
                                 cudaUserObjectNoDestructorSync),
            cudaSuccess);
  ASSERT_NE(object, nullptr);
  EXPECT_EQ(cudaUserObjectRelease(object, 1), cudaSuccess);
  EXPECT_EQ(g_destroy_calls, 0);
  EXPECT_EQ(cudaUserObjectRetain(object, 2), cudaSuccess);
  EXPECT_EQ(cudaUserObjectRelease(object, 3), cudaSuccess);
  EXPECT_EQ(g_destroy_calls, 1);
  EXPECT_EQ(g_destroy_ptr, static_cast<void *>(&payload));
  // Destroyed objects reject further retain/release.
  EXPECT_EQ(cudaUserObjectRetain(object, 1), cudaErrorInvalidValue);
  EXPECT_EQ(cudaUserObjectRelease(object, 1), cudaErrorInvalidValue);
  EXPECT_EQ(g_destroy_calls, 1);
}

TEST(CudaUserObjectTest, OverReleaseRejected) {
  g_destroy_calls = 0;
  cudaUserObject_t object = nullptr;
  ASSERT_EQ(cudaUserObjectCreate(&object, nullptr, destroy_cb, 1,
                                 cudaUserObjectNoDestructorSync),
            cudaSuccess);
  EXPECT_EQ(cudaUserObjectRelease(object, 2), cudaErrorInvalidValue);
  EXPECT_EQ(g_destroy_calls, 0);
  EXPECT_EQ(cudaUserObjectRelease(object, 1), cudaSuccess);
  EXPECT_EQ(g_destroy_calls, 1);
}

TEST(CudaUserObjectTest, GraphRetainRelease) {
  g_destroy_calls = 0;
  cudaUserObject_t object = nullptr;
  ASSERT_EQ(cudaUserObjectCreate(&object, nullptr, destroy_cb, 1,
                                 cudaUserObjectNoDestructorSync),
            cudaSuccess);
  // A graph handle is only used as an accounting key here; graph execution
  // itself is covered by the graph tests.
  cudaGraph_t graph = reinterpret_cast<cudaGraph_t>(static_cast<uintptr_t>(0x1234));
  ASSERT_EQ(cudaGraphRetainUserObject(graph, object, 2, 0), cudaSuccess);
  // Caller drops its own reference; graph references keep the object alive.
  ASSERT_EQ(cudaUserObjectRelease(object, 1), cudaSuccess);
  EXPECT_EQ(g_destroy_calls, 0);
  // The graph cannot release more than it retained.
  EXPECT_EQ(cudaGraphReleaseUserObject(graph, object, 3),
            cudaErrorInvalidValue);
  ASSERT_EQ(cudaGraphReleaseUserObject(graph, object, 2), cudaSuccess);
  EXPECT_EQ(g_destroy_calls, 1);
}

TEST(CudaUserObjectTest, GraphMoveTransfersReference) {
  g_destroy_calls = 0;
  cudaUserObject_t object = nullptr;
  ASSERT_EQ(cudaUserObjectCreate(&object, nullptr, destroy_cb, 1,
                                 cudaUserObjectNoDestructorSync),
            cudaSuccess);
  cudaGraph_t graph = reinterpret_cast<cudaGraph_t>(static_cast<uintptr_t>(0x5678));
  ASSERT_EQ(cudaGraphRetainUserObject(graph, object, 1,
                                      cudaGraphUserObjectMove),
            cudaSuccess);
  ASSERT_EQ(cudaGraphReleaseUserObject(graph, object, 1), cudaSuccess);
  EXPECT_EQ(g_destroy_calls, 1);
}

TEST(CudaUserObjectTest, InvalidArguments) {
  EXPECT_EQ(cudaUserObjectCreate(nullptr, nullptr, destroy_cb, 1, 0),
            cudaErrorInvalidValue);
  cudaUserObject_t object = nullptr;
  EXPECT_EQ(cudaUserObjectCreate(&object, nullptr, destroy_cb, 1, 0x8000),
            cudaErrorInvalidValue);
  EXPECT_EQ(cudaUserObjectRetain(nullptr, 1), cudaErrorInvalidValue);
  EXPECT_EQ(cudaUserObjectRelease(nullptr, 1), cudaErrorInvalidValue);
}
