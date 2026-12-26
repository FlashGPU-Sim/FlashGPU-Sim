// CUDA Graphs: stream capture, explicit construction, instantiation,
// repeated launch, dependencies, exec update, fork/join capture, and
// fail-closed behavior for unsupported nodes / capture-unsafe calls.
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstring>
#include <vector>

namespace {

__global__ void add_kernel(int *data, int delta, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) data[i] += delta;
}

__global__ void scale_kernel(int *data, int factor, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) data[i] *= factor;
}

__global__ void sum_kernel(const int *a, const int *b, int *out) {
  if (threadIdx.x == 0) *out = a[0] + b[0];
}

int g_host_calls = 0;
void host_fn(void *data) { g_host_calls += *static_cast<int *>(data); }

void stream_callback(cudaStream_t, cudaError_t, void *data) {
  g_host_calls += *static_cast<int *>(data);
}

constexpr int kN = 32;

struct DeviceBuffer {
  int *ptr = nullptr;
  explicit DeviceBuffer(int value = 0) {
    EXPECT_EQ(cudaMalloc(&ptr, kN * sizeof(int)), cudaSuccess);
    std::vector<int> host(kN, value);
    EXPECT_EQ(cudaMemcpy(ptr, host.data(), kN * sizeof(int),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }
  ~DeviceBuffer() { cudaFree(ptr); }
  std::vector<int> read() {
    std::vector<int> host(kN, -1);
    EXPECT_EQ(cudaMemcpy(host.data(), ptr, kN * sizeof(int),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    return host;
  }
};

}  // namespace

TEST(CudaGraphs, CaptureInstantiateRepeatedLaunch) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  DeviceBuffer device(0);
  std::vector<int> host_in(kN), host_out(kN, -7);
  for (int i = 0; i < kN; i++) host_in[i] = i;
  int host_add = 5;
  g_host_calls = 0;

  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  ASSERT_EQ(cudaStreamIsCapturing(stream, &status), cudaSuccess);
  EXPECT_EQ(status, cudaStreamCaptureStatusNone);

  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
            cudaSuccess);
  ASSERT_EQ(cudaStreamIsCapturing(stream, &status), cudaSuccess);
  EXPECT_EQ(status, cudaStreamCaptureStatusActive);
  unsigned long long capture_id = 0;
  cudaGraph_t capturing_graph = nullptr;
  ASSERT_EQ(cudaStreamGetCaptureInfo(stream, &status, &capture_id,
                                     &capturing_graph),
            cudaSuccess);
  EXPECT_NE(capture_id, 0ull);
  EXPECT_NE(capturing_graph, nullptr);

  ASSERT_EQ(cudaMemcpyAsync(device.ptr, host_in.data(), kN * sizeof(int),
                            cudaMemcpyHostToDevice, stream),
            cudaSuccess);
  add_kernel<<<1, kN, 0, stream>>>(device.ptr, 10, kN);
  ASSERT_EQ(cudaLaunchHostFunc(stream, host_fn, &host_add), cudaSuccess);
  add_kernel<<<1, kN, 0, stream>>>(device.ptr, 1, kN);
  ASSERT_EQ(cudaMemcpyAsync(host_out.data(), device.ptr, kN * sizeof(int),
                            cudaMemcpyDeviceToHost, stream),
            cudaSuccess);

  // Nothing captured has executed yet.
  EXPECT_EQ(g_host_calls, 0);
  EXPECT_EQ(host_out[0], -7);

  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_NE(graph, nullptr);
  EXPECT_EQ(graph, capturing_graph);
  ASSERT_EQ(cudaStreamIsCapturing(stream, &status), cudaSuccess);
  EXPECT_EQ(status, cudaStreamCaptureStatusNone);

  size_t num_nodes = 0;
  ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
  EXPECT_EQ(num_nodes, 5u);
  std::vector<cudaGraphNode_t> nodes(num_nodes);
  ASSERT_EQ(cudaGraphGetNodes(graph, nodes.data(), &num_nodes), cudaSuccess);
  const cudaGraphNodeType expected_types[] = {
      cudaGraphNodeTypeMemcpy, cudaGraphNodeTypeKernel,
      cudaGraphNodeTypeHost,   cudaGraphNodeTypeKernel,
      cudaGraphNodeTypeMemcpy};
  for (size_t i = 0; i < num_nodes; i++) {
    cudaGraphNodeType type;
    ASSERT_EQ(cudaGraphNodeGetType(nodes[i], &type), cudaSuccess);
    EXPECT_EQ(type, expected_types[i]) << "node " << i;
    size_t num_deps = 0;
    ASSERT_EQ(cudaGraphNodeGetDependencies(nodes[i], nullptr, &num_deps),
              cudaSuccess);
    EXPECT_EQ(num_deps, i == 0 ? 0u : 1u) << "node " << i;
  }
  size_t num_edges = 0;
  ASSERT_EQ(cudaGraphGetEdges(graph, nullptr, nullptr, &num_edges),
            cudaSuccess);
  EXPECT_EQ(num_edges, 4u);

  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  ASSERT_NE(exec, nullptr);
  // The template may be destroyed once instantiated.
  ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);

  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  EXPECT_EQ(g_host_calls, 5);
  for (int i = 0; i < kN; i++) EXPECT_EQ(host_out[i], i + 11);

  // Repeated launch re-reads the host source buffer.
  for (int i = 0; i < kN; i++) host_in[i] = 100 + i;
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(g_host_calls, 10);
  for (int i = 0; i < kN; i++) EXPECT_EQ(host_out[i], 111 + i);

  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(CudaGraphs, ManualGraphDependenciesAndExecUpdate) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  DeviceBuffer device(3);
  g_host_calls = 0;
  int host_add = 2;

  cudaGraph_t graph;
  ASSERT_EQ(cudaGraphCreate(&graph, 0), cudaSuccess);
  int factor = 4;
  int n = kN;
  void *scale_args[] = {&device.ptr, &factor, &n};
  cudaKernelNodeParams scale_params{};
  scale_params.func = (void *)scale_kernel;
  scale_params.gridDim = dim3(1);
  scale_params.blockDim = dim3(kN);
  scale_params.kernelParams = scale_args;
  cudaGraphNode_t scale_node, empty_node, host_node, add_node;
  ASSERT_EQ(cudaGraphAddKernelNode(&scale_node, graph, nullptr, 0,
                                   &scale_params),
            cudaSuccess);
  ASSERT_EQ(cudaGraphAddEmptyNode(&empty_node, graph, &scale_node, 1),
            cudaSuccess);
  cudaHostNodeParams host_params{host_fn, &host_add};
  ASSERT_EQ(cudaGraphAddHostNode(&host_node, graph, &empty_node, 1,
                                 &host_params),
            cudaSuccess);
  int delta = 1;
  void *add_args[] = {&device.ptr, &delta, &n};
  cudaKernelNodeParams add_params{};
  add_params.func = (void *)add_kernel;
  add_params.gridDim = dim3(1);
  add_params.blockDim = dim3(kN);
  add_params.kernelParams = add_args;
  ASSERT_EQ(cudaGraphAddKernelNode(&add_node, graph, &host_node, 1,
                                   &add_params),
            cudaSuccess);

  // A dependency back from the last node to the first would cycle.
  EXPECT_NE(cudaGraphAddDependencies(graph, &add_node, &scale_node, 1),
            cudaSuccess);
  size_t num_roots = 0;
  ASSERT_EQ(cudaGraphGetRootNodes(graph, nullptr, &num_roots), cudaSuccess);
  EXPECT_EQ(num_roots, 1u);

  cudaGraphExec_t exec;
  ASSERT_EQ(cudaGraphInstantiateWithFlags(&exec, graph, 0), cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(g_host_calls, 2);
  for (int v : device.read()) EXPECT_EQ(v, 3 * 4 + 1);

  // Update one kernel node's argument in the executable graph.
  delta = 10;
  ASSERT_EQ(cudaGraphExecKernelNodeSetParams(exec, add_node, &add_params),
            cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (int v : device.read()) EXPECT_EQ(v, (3 * 4 + 1) * 4 + 10);

  // Whole-graph update from a same-topology template with new parameters.
  factor = 1;
  delta = 100;
  ASSERT_EQ(cudaGraphKernelNodeSetParams(scale_node, &scale_params),
            cudaSuccess);
  ASSERT_EQ(cudaGraphKernelNodeSetParams(add_node, &add_params),
            cudaSuccess);
  cudaGraphExecUpdateResultInfo update_info{};
  ASSERT_EQ(cudaGraphExecUpdate(exec, graph, &update_info), cudaSuccess);
  EXPECT_EQ(update_info.result, cudaGraphExecUpdateSuccess);
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (int v : device.read()) EXPECT_EQ(v, (3 * 4 + 1) * 4 + 10 + 100);

  // Topology change is rejected and leaves the exec graph usable.
  cudaGraphNode_t extra_node;
  ASSERT_EQ(cudaGraphAddEmptyNode(&extra_node, graph, &add_node, 1),
            cudaSuccess);
  EXPECT_NE(cudaGraphExecUpdate(exec, graph, &update_info), cudaSuccess);
  EXPECT_EQ(update_info.result,
            cudaGraphExecUpdateErrorTopologyChanged);

  // Disabling a node skips it at launch.
  ASSERT_EQ(cudaGraphNodeSetEnabled(exec, add_node, 0), cudaSuccess);
  unsigned int enabled = 1;
  ASSERT_EQ(cudaGraphNodeGetEnabled(exec, add_node, &enabled), cudaSuccess);
  EXPECT_EQ(enabled, 0u);
  const int before = device.read()[0];
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(device.read()[0], before);  // scale by 1, add disabled

  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(CudaGraphs, ForkJoinCaptureAcrossStreams) {
  cudaStream_t origin, forked;
  ASSERT_EQ(cudaStreamCreate(&origin), cudaSuccess);
  ASSERT_EQ(cudaStreamCreate(&forked), cudaSuccess);
  DeviceBuffer a(1), b(2), out(0);
  cudaEvent_t fork_event, join_event;
  ASSERT_EQ(cudaEventCreate(&fork_event), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&join_event), cudaSuccess);

  ASSERT_EQ(cudaStreamBeginCapture(origin, cudaStreamCaptureModeGlobal),
            cudaSuccess);
  add_kernel<<<1, kN, 0, origin>>>(a.ptr, 10, kN);
  ASSERT_EQ(cudaEventRecord(fork_event, origin), cudaSuccess);
  // Waiting on the capture event forks `forked` into the capture.
  ASSERT_EQ(cudaStreamWaitEvent(forked, fork_event, 0), cudaSuccess);
  cudaStreamCaptureStatus status;
  ASSERT_EQ(cudaStreamIsCapturing(forked, &status), cudaSuccess);
  EXPECT_EQ(status, cudaStreamCaptureStatusActive);
  add_kernel<<<1, kN, 0, forked>>>(b.ptr, 20, kN);
  ASSERT_EQ(cudaEventRecord(join_event, forked), cudaSuccess);
  // Origin waiting on the forked stream's event joins it back.
  ASSERT_EQ(cudaStreamWaitEvent(origin, join_event, 0), cudaSuccess);
  ASSERT_EQ(cudaStreamIsCapturing(forked, &status), cudaSuccess);
  EXPECT_EQ(status, cudaStreamCaptureStatusNone);
  sum_kernel<<<1, 1, 0, origin>>>(a.ptr, b.ptr, out.ptr);

  cudaGraph_t graph;
  ASSERT_EQ(cudaStreamEndCapture(origin, &graph), cudaSuccess);
  cudaGraphExec_t exec;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(exec, origin), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(out.read()[0], (1 + 10) + (2 + 20));

  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  EXPECT_EQ(cudaEventDestroy(fork_event), cudaSuccess);
  EXPECT_EQ(cudaEventDestroy(join_event), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(origin), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(forked), cudaSuccess);
}

TEST(CudaGraphs, ChildGraphCaptureToGraphAndCapturedLaunch) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  DeviceBuffer device(1);

  // Child graph as a node of a parent graph.
  cudaGraph_t child;
  ASSERT_EQ(cudaGraphCreate(&child, 0), cudaSuccess);
  int delta = 3;
  int n = kN;
  void *args[] = {&device.ptr, &delta, &n};
  cudaKernelNodeParams params{};
  params.func = (void *)add_kernel;
  params.gridDim = dim3(1);
  params.blockDim = dim3(kN);
  params.kernelParams = args;
  cudaGraphNode_t child_kernel;
  ASSERT_EQ(cudaGraphAddKernelNode(&child_kernel, child, nullptr, 0,
                                   &params),
            cudaSuccess);
  cudaGraph_t parent;
  ASSERT_EQ(cudaGraphCreate(&parent, 0), cudaSuccess);
  cudaGraphNode_t child_node;
  ASSERT_EQ(cudaGraphAddChildGraphNode(&child_node, parent, nullptr, 0,
                                       child),
            cudaSuccess);
  cudaGraphExec_t parent_exec;
  ASSERT_EQ(cudaGraphInstantiate(&parent_exec, parent, 0), cudaSuccess);

  // Capture into an existing graph, launching the parent graph inside the
  // capture (becomes a child-graph node), then append a memset node.
  cudaGraph_t captured;
  ASSERT_EQ(cudaGraphCreate(&captured, 0), cudaSuccess);
  ASSERT_EQ(cudaStreamBeginCaptureToGraph(stream, captured, nullptr,
                                          nullptr, 0,
                                          cudaStreamCaptureModeRelaxed),
            cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(parent_exec, stream), cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync(device.ptr, 0, sizeof(int), stream),
            cudaSuccess);
  cudaGraph_t ended = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(stream, &ended), cudaSuccess);
  EXPECT_EQ(ended, captured);

  cudaGraphExec_t exec;
  ASSERT_EQ(cudaGraphInstantiate(&exec, captured, 0), cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<int> values = device.read();
  EXPECT_EQ(values[0], 0);  // memset ran after the child graph
  EXPECT_EQ(values[1], 1 + 3);

  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphExecDestroy(parent_exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(captured), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(parent), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(child), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(CudaGraphs, UnsupportedNodesAndCaptureInvalidation) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  DeviceBuffer device(0);

  // Legacy default stream cannot be captured.
  EXPECT_EQ(cudaStreamBeginCapture((cudaStream_t)0,
                                   cudaStreamCaptureModeGlobal),
            (cudaError_t)900);
  // Ending a capture that never began.
  cudaGraph_t graph = nullptr;
  EXPECT_EQ(cudaStreamEndCapture(stream, &graph), (cudaError_t)903);
  EXPECT_EQ(graph, nullptr);

  // Unsupported node kinds fail closed.
  ASSERT_EQ(cudaGraphCreate(&graph, 0), cudaSuccess);
  cudaGraphNode_t node;
  cudaGraphNodeParams conditional{};
  conditional.type = cudaGraphNodeTypeConditional;
  EXPECT_EQ(cudaGraphAddNode(&node, graph, nullptr, 0, &conditional),
            (cudaError_t)801);
  cudaMemAllocNodeParams alloc_params{};
  EXPECT_EQ(cudaGraphAddMemAllocNode(&node, graph, nullptr, 0,
                                     &alloc_params),
            (cudaError_t)801);
  EXPECT_EQ(cudaGraphAddMemFreeNode(&node, graph, nullptr, 0, device.ptr),
            (cudaError_t)801);
  size_t num_nodes = 99;
  ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
  EXPECT_EQ(num_nodes, 0u);  // failed adds left the graph unchanged
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);

  // Capture-unsafe allocation invalidates the capture.
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
            cudaSuccess);
  void *ptr = nullptr;
  EXPECT_EQ(cudaMalloc(&ptr, 16), (cudaError_t)901);
  cudaStreamCaptureStatus status;
  ASSERT_EQ(cudaStreamIsCapturing(stream, &status), cudaSuccess);
  EXPECT_EQ(status, cudaStreamCaptureStatusInvalidated);
  graph = (cudaGraph_t)0x1;
  EXPECT_EQ(cudaStreamEndCapture(stream, &graph), (cudaError_t)901);
  EXPECT_EQ(graph, nullptr);

  // Stream callbacks are not capturable.
  int add = 1;
  g_host_calls = 0;
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
            cudaSuccess);
  EXPECT_EQ(cudaStreamAddCallback(stream, stream_callback, &add, 0),
            (cudaError_t)901);
  EXPECT_EQ(cudaStreamEndCapture(stream, &graph), (cudaError_t)901);
  EXPECT_EQ(g_host_calls, 0);

  // Outside capture the callback runs in stream order.
  ASSERT_EQ(cudaStreamAddCallback(stream, stream_callback, &add, 0),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(g_host_calls, 1);

  // Thread capture-mode exchange round-trips.
  cudaStreamCaptureMode mode = cudaStreamCaptureModeThreadLocal;
  ASSERT_EQ(cudaThreadExchangeStreamCaptureMode(&mode), cudaSuccess);
  EXPECT_EQ(mode, cudaStreamCaptureModeGlobal);
  mode = cudaStreamCaptureModeGlobal;
  ASSERT_EQ(cudaThreadExchangeStreamCaptureMode(&mode), cudaSuccess);
  EXPECT_EQ(mode, cudaStreamCaptureModeThreadLocal);

  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(CudaGraphs, MemsetAndMemcpyNodes) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  DeviceBuffer device(0);

  cudaGraph_t graph;
  ASSERT_EQ(cudaGraphCreate(&graph, 0), cudaSuccess);
  cudaMemsetParams memset_params{};
  memset_params.dst = device.ptr;
  memset_params.pitch = kN * sizeof(int);
  memset_params.value = 0x01020304;
  memset_params.elementSize = 4;
  memset_params.width = kN;
  memset_params.height = 1;
  cudaGraphNode_t memset_node;
  ASSERT_EQ(cudaGraphAddMemsetNode(&memset_node, graph, nullptr, 0,
                                   &memset_params),
            cudaSuccess);
  std::vector<int> host_out(kN, 0);
  cudaGraphNode_t memcpy_node;
  ASSERT_EQ(cudaGraphAddMemcpyNode1D(&memcpy_node, graph, &memset_node, 1,
                                     host_out.data(), device.ptr,
                                     kN * sizeof(int),
                                     cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaGraphExec_t exec;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (int v : host_out) EXPECT_EQ(v, 0x01020304);

  // Debug DOT output lists nodes and edges.
  const char *dot_path = "cuda_graphs_test.dot";
  ASSERT_EQ(cudaGraphDebugDotPrint(graph, dot_path, 0), cudaSuccess);
  FILE *dot = fopen(dot_path, "r");
  ASSERT_NE(dot, nullptr);
  char buffer[512] = {};
  size_t read = fread(buffer, 1, sizeof(buffer) - 1, dot);
  fclose(dot);
  EXPECT_GT(read, 0u);
  EXPECT_NE(std::strstr(buffer, "memset"), nullptr);

  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}
