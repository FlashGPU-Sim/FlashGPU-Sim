// CUDA Graphs: stream capture, explicit construction, instantiation,
// repeated launch, dependencies, exec update, fork/join capture,
// conditional nodes (IF/ELSE/WHILE/SWITCH, nested, captured bodies),
// and fail-closed behavior for unsupported nodes / capture-unsafe calls.
#include <cuda.h>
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

__global__ void set_conditional_kernel(cudaGraphConditionalHandle handle,
                                       const int *value) {
  if (threadIdx.x == 0)
    cudaGraphSetConditional(handle, static_cast<unsigned int>(*value));
}

__global__ void decrement_and_set_kernel(cudaGraphConditionalHandle handle,
                                         int *counter) {
  if (threadIdx.x == 0) {
    *counter -= 1;
    cudaGraphSetConditional(handle, *counter > 0 ? 1u : 0u);
  }
}

// Add a 1-block kernel node; `args` are deep-copied by the graph layer.
cudaError_t add_kernel_node(cudaGraph_t graph, cudaGraphNode_t *node,
                            const cudaGraphNode_t *deps, size_t num_deps,
                            void *func, void **args, int block) {
  cudaKernelNodeParams params{};
  params.func = func;
  params.gridDim = dim3(1);
  params.blockDim = dim3(block);
  params.kernelParams = args;
  return cudaGraphAddKernelNode(node, graph, deps, num_deps, &params);
}

cudaError_t add_conditional_node(cudaGraph_t graph, cudaGraphNode_t *node,
                                 const cudaGraphNode_t *deps,
                                 size_t num_deps,
                                 cudaGraphConditionalHandle handle,
                                 cudaGraphConditionalNodeType type,
                                 unsigned int size,
                                 cudaGraphNodeParams *params_out) {
  cudaGraphNodeParams params{};
  params.type = cudaGraphNodeTypeConditional;
  params.conditional.handle = handle;
  params.conditional.type = type;
  params.conditional.size = size;
  cudaError_t error =
      cudaGraphAddNode(node, graph, deps, num_deps, &params);
  if (params_out) *params_out = params;
  return error;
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
  // A conditional node without a valid handle is rejected.
  cudaGraphNodeParams conditional{};
  conditional.type = cudaGraphNodeTypeConditional;
  EXPECT_EQ(cudaGraphAddNode(&node, graph, nullptr, 0, &conditional),
            cudaErrorInvalidValue);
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

TEST(CudaGraphs, ConditionalIfElseSetFromDevice) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  DeviceBuffer device(0), flag(1);

  cudaGraph_t graph;
  ASSERT_EQ(cudaGraphCreate(&graph, 0), cudaSuccess);
  cudaGraphConditionalHandle handle;
  ASSERT_EQ(cudaGraphConditionalHandleCreate(&handle, graph), cudaSuccess);
  EXPECT_NE(handle, 0ull);

  void *set_args[] = {&handle, &flag.ptr};
  cudaGraphNode_t set_node;
  ASSERT_EQ(add_kernel_node(graph, &set_node, nullptr, 0,
                            (void *)set_conditional_kernel, set_args, 1),
            cudaSuccess);
  cudaGraphNode_t cond_node;
  cudaGraphNodeParams cond_params{};
  ASSERT_EQ(add_conditional_node(graph, &cond_node, &set_node, 1, handle,
                                 cudaGraphCondTypeIf, 2, &cond_params),
            cudaSuccess);
  cudaGraphNodeType type;
  ASSERT_EQ(cudaGraphNodeGetType(cond_node, &type), cudaSuccess);
  EXPECT_EQ(type, cudaGraphNodeTypeConditional);
  ASSERT_NE(cond_params.conditional.phGraph_out, nullptr);
  cudaGraph_t then_body = cond_params.conditional.phGraph_out[0];
  cudaGraph_t else_body = cond_params.conditional.phGraph_out[1];
  ASSERT_NE(then_body, nullptr);
  ASSERT_NE(else_body, nullptr);
  EXPECT_NE(then_body, else_body);

  int n = kN;
  int then_delta = 10, else_delta = 100;
  void *then_args[] = {&device.ptr, &then_delta, &n};
  void *else_args[] = {&device.ptr, &else_delta, &n};
  cudaGraphNode_t body_node;
  ASSERT_EQ(add_kernel_node(then_body, &body_node, nullptr, 0,
                            (void *)add_kernel, then_args, kN),
            cudaSuccess);
  ASSERT_EQ(add_kernel_node(else_body, &body_node, nullptr, 0,
                            (void *)add_kernel, else_args, kN),
            cudaSuccess);

  cudaGraphExec_t exec;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);

  // flag == 1: then-body runs.
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (int v : device.read()) EXPECT_EQ(v, 10);

  // flag == 0: else-body runs.
  int zero = 0;
  ASSERT_EQ(cudaMemcpy(flag.ptr, &zero, sizeof(int),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (int v : device.read()) EXPECT_EQ(v, 110);

  // Disabling the conditional node skips both bodies.
  ASSERT_EQ(cudaGraphNodeSetEnabled(exec, cond_node, 0), cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (int v : device.read()) EXPECT_EQ(v, 110);
  ASSERT_EQ(cudaGraphNodeSetEnabled(exec, cond_node, 1), cudaSuccess);

  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(CudaGraphs, ConditionalWhileLoopWithDefault) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  DeviceBuffer device(0), counter(5);

  cudaGraph_t graph;
  ASSERT_EQ(cudaGraphCreate(&graph, 0), cudaSuccess);
  cudaGraphConditionalHandle handle;
  ASSERT_EQ(cudaGraphConditionalHandleCreate(&handle, graph, 1,
                                             cudaGraphCondAssignDefault),
            cudaSuccess);
  cudaGraphNode_t cond_node;
  cudaGraphNodeParams cond_params{};
  ASSERT_EQ(add_conditional_node(graph, &cond_node, nullptr, 0, handle,
                                 cudaGraphCondTypeWhile, 1, &cond_params),
            cudaSuccess);
  cudaGraph_t body = cond_params.conditional.phGraph_out[0];
  int n = kN;
  int delta = 1;
  void *add_args[] = {&device.ptr, &delta, &n};
  cudaGraphNode_t add_node, dec_node;
  ASSERT_EQ(add_kernel_node(body, &add_node, nullptr, 0,
                            (void *)add_kernel, add_args, kN),
            cudaSuccess);
  void *dec_args[] = {&handle, &counter.ptr};
  ASSERT_EQ(add_kernel_node(body, &dec_node, &add_node, 1,
                            (void *)decrement_and_set_kernel, dec_args, 1),
            cudaSuccess);

  cudaGraphExec_t exec;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (int v : device.read()) EXPECT_EQ(v, 5);
  EXPECT_EQ(counter.read()[0], 0);

  // Default is re-applied on the next launch, so the loop runs again
  // once the counter is reset.
  int three = 3;
  ASSERT_EQ(cudaMemcpy(counter.ptr, &three, sizeof(int),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (int v : device.read()) EXPECT_EQ(v, 8);
  EXPECT_EQ(counter.read()[0], 0);

  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(CudaGraphs, ConditionalWhileDefaultZeroSkipsBody) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  DeviceBuffer device(7);

  cudaGraph_t graph;
  ASSERT_EQ(cudaGraphCreate(&graph, 0), cudaSuccess);
  cudaGraphConditionalHandle handle;
  ASSERT_EQ(cudaGraphConditionalHandleCreate(&handle, graph, 0,
                                             cudaGraphCondAssignDefault),
            cudaSuccess);
  cudaGraphNode_t cond_node;
  cudaGraphNodeParams cond_params{};
  ASSERT_EQ(add_conditional_node(graph, &cond_node, nullptr, 0, handle,
                                 cudaGraphCondTypeWhile, 1, &cond_params),
            cudaSuccess);
  int n = kN;
  int delta = 1;
  void *add_args[] = {&device.ptr, &delta, &n};
  cudaGraphNode_t body_node;
  ASSERT_EQ(add_kernel_node(cond_params.conditional.phGraph_out[0],
                            &body_node, nullptr, 0, (void *)add_kernel,
                            add_args, kN),
            cudaSuccess);
  cudaGraphExec_t exec;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (int v : device.read()) EXPECT_EQ(v, 7);

  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(CudaGraphs, ConditionalSwitch) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  DeviceBuffer device(0), selector(0);

  cudaGraph_t graph;
  ASSERT_EQ(cudaGraphCreate(&graph, 0), cudaSuccess);
  cudaGraphConditionalHandle handle;
  ASSERT_EQ(cudaGraphConditionalHandleCreate(&handle, graph), cudaSuccess);
  void *set_args[] = {&handle, &selector.ptr};
  cudaGraphNode_t set_node;
  ASSERT_EQ(add_kernel_node(graph, &set_node, nullptr, 0,
                            (void *)set_conditional_kernel, set_args, 1),
            cudaSuccess);
  cudaGraphNode_t cond_node;
  cudaGraphNodeParams cond_params{};
  ASSERT_EQ(add_conditional_node(graph, &cond_node, &set_node, 1, handle,
                                 cudaGraphCondTypeSwitch, 3, &cond_params),
            cudaSuccess);
  int n = kN;
  int deltas[] = {1, 10, 100};
  for (int i = 0; i < 3; i++) {
    void *args[] = {&device.ptr, &deltas[i], &n};
    cudaGraphNode_t body_node;
    ASSERT_EQ(add_kernel_node(cond_params.conditional.phGraph_out[i],
                              &body_node, nullptr, 0, (void *)add_kernel,
                              args, kN),
            cudaSuccess);
  }
  cudaGraphExec_t exec;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);

  const int selectors[] = {0, 1, 2, 7};
  const int expected[] = {1, 11, 111, 111};  // 7 matches no case
  for (int i = 0; i < 4; i++) {
    ASSERT_EQ(cudaMemcpy(selector.ptr, &selectors[i], sizeof(int),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    for (int v : device.read()) EXPECT_EQ(v, expected[i]);
  }

  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(CudaGraphs, ConditionalNestedAndCapturedBody) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  DeviceBuffer device(0), counter(3), flag(1);

  // WHILE (counter) { IF (inner default 1) { device += 2 } counter-- }
  cudaGraph_t graph;
  ASSERT_EQ(cudaGraphCreate(&graph, 0), cudaSuccess);
  cudaGraphConditionalHandle while_handle, if_handle;
  ASSERT_EQ(cudaGraphConditionalHandleCreate(&while_handle, graph, 1,
                                             cudaGraphCondAssignDefault),
            cudaSuccess);
  ASSERT_EQ(cudaGraphConditionalHandleCreate(&if_handle, graph, 1,
                                             cudaGraphCondAssignDefault),
            cudaSuccess);
  cudaGraphNode_t while_node;
  cudaGraphNodeParams while_params{};
  ASSERT_EQ(add_conditional_node(graph, &while_node, nullptr, 0,
                                 while_handle, cudaGraphCondTypeWhile, 1,
                                 &while_params),
            cudaSuccess);
  cudaGraph_t while_body = while_params.conditional.phGraph_out[0];
  cudaGraphNode_t if_node;
  cudaGraphNodeParams if_params{};
  ASSERT_EQ(add_conditional_node(while_body, &if_node, nullptr, 0,
                                 if_handle, cudaGraphCondTypeIf, 1,
                                 &if_params),
            cudaSuccess);
  int n = kN;
  int delta = 2;
  void *add_args[] = {&device.ptr, &delta, &n};
  cudaGraphNode_t body_node;
  ASSERT_EQ(add_kernel_node(if_params.conditional.phGraph_out[0],
                            &body_node, nullptr, 0, (void *)add_kernel,
                            add_args, kN),
            cudaSuccess);
  void *dec_args[] = {&while_handle, &counter.ptr};
  cudaGraphNode_t dec_node;
  ASSERT_EQ(add_kernel_node(while_body, &dec_node, &if_node, 1,
                            (void *)decrement_and_set_kernel, dec_args, 1),
            cudaSuccess);
  cudaGraphExec_t exec;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (int v : device.read()) EXPECT_EQ(v, 6);
  EXPECT_EQ(counter.read()[0], 0);
  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);

  // Body populated by stream capture into the body graph.
  ASSERT_EQ(cudaGraphCreate(&graph, 0), cudaSuccess);
  cudaGraphConditionalHandle handle;
  ASSERT_EQ(cudaGraphConditionalHandleCreate(&handle, graph), cudaSuccess);
  void *set_args[] = {&handle, &flag.ptr};
  cudaGraphNode_t set_node;
  ASSERT_EQ(add_kernel_node(graph, &set_node, nullptr, 0,
                            (void *)set_conditional_kernel, set_args, 1),
            cudaSuccess);
  cudaGraphNode_t cond_node;
  cudaGraphNodeParams cond_params{};
  ASSERT_EQ(add_conditional_node(graph, &cond_node, &set_node, 1, handle,
                                 cudaGraphCondTypeIf, 1, &cond_params),
            cudaSuccess);
  cudaGraph_t body = cond_params.conditional.phGraph_out[0];
  ASSERT_EQ(cudaStreamBeginCaptureToGraph(stream, body, nullptr, nullptr,
                                          0,
                                          cudaStreamCaptureModeRelaxed),
            cudaSuccess);
  add_kernel<<<1, kN, 0, stream>>>(device.ptr, 5, kN);
  cudaGraph_t ended = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(stream, &ended), cudaSuccess);
  EXPECT_EQ(ended, body);
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (int v : device.read()) EXPECT_EQ(v, 11);
  int zero = 0;
  ASSERT_EQ(cudaMemcpy(flag.ptr, &zero, sizeof(int),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (int v : device.read()) EXPECT_EQ(v, 11);

  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(CudaGraphs, ConditionalRestrictionsAndExecUpdate) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  DeviceBuffer device(0);

  cudaGraph_t graph;
  ASSERT_EQ(cudaGraphCreate(&graph, 0), cudaSuccess);
  // Bad handle-creation arguments.
  EXPECT_EQ(cudaGraphConditionalHandleCreate(nullptr, graph),
            cudaErrorInvalidValue);
  cudaGraphConditionalHandle handle;
  EXPECT_EQ(cudaGraphConditionalHandleCreate(&handle, graph, 0, 0x8000),
            cudaErrorInvalidValue);
  ASSERT_EQ(cudaGraphConditionalHandleCreate(&handle, graph, 1,
                                             cudaGraphCondAssignDefault),
            cudaSuccess);

  // Invalid conditional shapes leave the graph unchanged.
  cudaGraphNode_t node;
  EXPECT_EQ(add_conditional_node(graph, &node, nullptr, 0, handle,
                                 cudaGraphCondTypeWhile, 2, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(add_conditional_node(graph, &node, nullptr, 0, handle,
                                 cudaGraphCondTypeIf, 3, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(add_conditional_node(graph, &node, nullptr, 0, handle,
                                 cudaGraphCondTypeSwitch, 0, nullptr),
            cudaErrorInvalidValue);
  size_t num_nodes = 99;
  ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
  EXPECT_EQ(num_nodes, 0u);

  cudaGraphNodeParams cond_params{};
  ASSERT_EQ(add_conditional_node(graph, &node, nullptr, 0, handle,
                                 cudaGraphCondTypeIf, 1, &cond_params),
            cudaSuccess);
  cudaGraph_t body = cond_params.conditional.phGraph_out[0];
  // The same handle cannot drive a second conditional node.
  cudaGraphNode_t second;
  EXPECT_EQ(add_conditional_node(graph, &second, nullptr, 0, handle,
                                 cudaGraphCondTypeIf, 1, nullptr),
            cudaErrorInvalidValue);
  // Body graphs are owned by the node.
  EXPECT_EQ(cudaGraphDestroy(body), cudaErrorInvalidValue);
  // Host nodes are not allowed inside a conditional body.
  int host_add = 1;
  cudaHostNodeParams host_params{host_fn, &host_add};
  EXPECT_NE(cudaGraphAddHostNode(&second, body, nullptr, 0, &host_params),
            cudaSuccess);
  // Conditional node parameters cannot be changed after creation.
  EXPECT_EQ(cudaGraphNodeSetParams(node, &cond_params), (cudaError_t)801);

  int n = kN;
  int delta = 4;
  void *add_args[] = {&device.ptr, &delta, &n};
  cudaGraphNode_t body_node;
  ASSERT_EQ(add_kernel_node(body, &body_node, nullptr, 0,
                            (void *)add_kernel, add_args, kN),
            cudaSuccess);

  // A conditional graph cannot be cloned or used as a child graph.
  cudaGraph_t clone = nullptr;
  EXPECT_NE(cudaGraphClone(&clone, graph), cudaSuccess);
  cudaGraph_t parent;
  ASSERT_EQ(cudaGraphCreate(&parent, 0), cudaSuccess);
  cudaGraphNode_t child_node;
  EXPECT_NE(cudaGraphAddChildGraphNode(&child_node, parent, nullptr, 0,
                                       graph),
            cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(parent), cudaSuccess);

  cudaGraphExec_t exec;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  // Only one live instantiation.
  cudaGraphExec_t exec2 = nullptr;
  EXPECT_NE(cudaGraphInstantiate(&exec2, graph, 0), cudaSuccess);
  EXPECT_EQ(exec2, nullptr);

  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (int v : device.read()) EXPECT_EQ(v, 4);

  // Exec update with a changed body kernel parameter.
  delta = 6;
  cudaKernelNodeParams params{};
  params.func = (void *)add_kernel;
  params.gridDim = dim3(1);
  params.blockDim = dim3(kN);
  params.kernelParams = add_args;
  ASSERT_EQ(cudaGraphKernelNodeSetParams(body_node, &params), cudaSuccess);
  cudaGraphExecUpdateResultInfo update_info{};
  ASSERT_EQ(cudaGraphExecUpdate(exec, graph, &update_info), cudaSuccess);
  EXPECT_EQ(update_info.result, cudaGraphExecUpdateSuccess);
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (int v : device.read()) EXPECT_EQ(v, 10);

  // Topology change inside the body is rejected.
  cudaGraphNode_t extra;
  ASSERT_EQ(cudaGraphAddEmptyNode(&extra, body, &body_node, 1),
            cudaSuccess);
  EXPECT_NE(cudaGraphExecUpdate(exec, graph, &update_info), cudaSuccess);
  EXPECT_EQ(update_info.result, cudaGraphExecUpdateErrorTopologyChanged);

  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  // After destroying the exec, instantiating again works -- but the
  // body now has the extra empty node, which is fine.
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);

  // A handle never associated with a node fails instantiation.
  ASSERT_EQ(cudaGraphCreate(&graph, 0), cudaSuccess);
  ASSERT_EQ(cudaGraphConditionalHandleCreate(&handle, graph), cudaSuccess);
  exec = nullptr;
  EXPECT_NE(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  EXPECT_EQ(exec, nullptr);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// ---------------------------------------------------------------------------
// Driver-API graphs (cuGraph*): the same graph objects as the runtime
// API, built/inspected/launched through the driver entry points.
// CUfunction values in this simulator are the registered kernel's
// host-function pointer, exactly as the runtime layer identifies it.
// ---------------------------------------------------------------------------

TEST(CudaGraphs, DriverManualGraphLaunchAndUpdate) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  DeviceBuffer device(0);
  std::vector<int> host_in(kN), host_out(kN, -7);
  for (int i = 0; i < kN; i++) host_in[i] = i;
  g_host_calls = 0;
  int host_add = 3;

  CUgraph graph = nullptr;
  ASSERT_EQ(cuGraphCreate(&graph, 0), CUDA_SUCCESS);
  ASSERT_NE(graph, nullptr);

  // Memcpy H2D node.
  CUDA_MEMCPY3D copy{};
  copy.srcMemoryType = CU_MEMORYTYPE_HOST;
  copy.srcHost = host_in.data();
  copy.srcPitch = kN * sizeof(int);
  copy.srcHeight = 1;
  copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  copy.dstDevice = reinterpret_cast<CUdeviceptr>(device.ptr);
  copy.dstPitch = kN * sizeof(int);
  copy.dstHeight = 1;
  copy.WidthInBytes = kN * sizeof(int);
  copy.Height = 1;
  copy.Depth = 1;
  CUgraphNode memcpy_node = nullptr;
  ASSERT_EQ(cuGraphAddMemcpyNode(&memcpy_node, graph, nullptr, 0, &copy,
                                 nullptr),
            CUDA_SUCCESS);
  CUDA_MEMCPY3D copy_out{};
  ASSERT_EQ(cuGraphMemcpyNodeGetParams(memcpy_node, &copy_out), CUDA_SUCCESS);
  EXPECT_EQ(copy_out.srcMemoryType, CU_MEMORYTYPE_HOST);
  EXPECT_EQ(copy_out.dstDevice,
            reinterpret_cast<CUdeviceptr>(device.ptr));
  EXPECT_EQ(copy_out.WidthInBytes, kN * sizeof(int));

  // Kernel node (current headers resolve this to the _v2 params form).
  int delta = 10;
  int n = kN;
  void *kernel_args[] = {&device.ptr, &delta, &n};
  CUDA_KERNEL_NODE_PARAMS kernel_params{};
  kernel_params.func =
      reinterpret_cast<CUfunction>(reinterpret_cast<void *>(add_kernel));
  kernel_params.gridDimX = 1;
  kernel_params.gridDimY = 1;
  kernel_params.gridDimZ = 1;
  kernel_params.blockDimX = kN;
  kernel_params.blockDimY = 1;
  kernel_params.blockDimZ = 1;
  kernel_params.kernelParams = kernel_args;
  CUgraphNode kernel_node = nullptr;
  ASSERT_EQ(cuGraphAddKernelNode(&kernel_node, graph, &memcpy_node, 1,
                                 &kernel_params),
            CUDA_SUCCESS);
  CUDA_KERNEL_NODE_PARAMS kernel_out{};
  ASSERT_EQ(cuGraphKernelNodeGetParams(kernel_node, &kernel_out),
            CUDA_SUCCESS);
  EXPECT_EQ(kernel_out.func, kernel_params.func);
  EXPECT_EQ(kernel_out.blockDimX, (unsigned)kN);
  ASSERT_NE(kernel_out.kernelParams, nullptr);
  EXPECT_EQ(*static_cast<int *>(kernel_out.kernelParams[1]), 10);

  // Host + empty nodes, chained.
  CUDA_HOST_NODE_PARAMS host_params{};
  host_params.fn = host_fn;
  host_params.userData = &host_add;
  CUgraphNode host_node = nullptr;
  ASSERT_EQ(cuGraphAddHostNode(&host_node, graph, &kernel_node, 1,
                               &host_params),
            CUDA_SUCCESS);
  CUgraphNode empty_node = nullptr;
  ASSERT_EQ(cuGraphAddEmptyNode(&empty_node, graph, &host_node, 1),
            CUDA_SUCCESS);

  size_t num_nodes = 0;
  ASSERT_EQ(cuGraphGetNodes(graph, nullptr, &num_nodes), CUDA_SUCCESS);
  EXPECT_EQ(num_nodes, 4u);
  size_t num_roots = 0;
  ASSERT_EQ(cuGraphGetRootNodes(graph, nullptr, &num_roots), CUDA_SUCCESS);
  EXPECT_EQ(num_roots, 1u);
  size_t num_edges = 0;
  ASSERT_EQ(cuGraphGetEdges(graph, nullptr, nullptr, &num_edges),
            CUDA_SUCCESS);
  EXPECT_EQ(num_edges, 3u);
  CUgraphNodeType type;
  ASSERT_EQ(cuGraphNodeGetType(kernel_node, &type), CUDA_SUCCESS);
  EXPECT_EQ(type, CU_GRAPH_NODE_TYPE_KERNEL);
  size_t num_deps = 0;
  ASSERT_EQ(cuGraphNodeGetDependencies(kernel_node, nullptr, nullptr,
                                       &num_deps),
            CUDA_SUCCESS);
  EXPECT_EQ(num_deps, 1u);
  size_t num_dependents = 0;
  ASSERT_EQ(cuGraphNodeGetDependentNodes(kernel_node, nullptr, nullptr,
                                         &num_dependents),
            CUDA_SUCCESS);
  EXPECT_EQ(num_dependents, 1u);

  // Clone + find-in-clone.
  CUgraph clone = nullptr;
  ASSERT_EQ(cuGraphClone(&clone, graph), CUDA_SUCCESS);
  CUgraphNode cloned_kernel = nullptr;
  ASSERT_EQ(cuGraphNodeFindInClone(&cloned_kernel, kernel_node, clone),
            CUDA_SUCCESS);
  EXPECT_NE(cloned_kernel, nullptr);
  EXPECT_NE(cloned_kernel, kernel_node);
  ASSERT_EQ(cuGraphDestroy(clone), CUDA_SUCCESS);

  CUgraphExec exec = nullptr;
  ASSERT_EQ(cuGraphInstantiateWithFlags(&exec, graph, 0), CUDA_SUCCESS);
  ASSERT_NE(exec, nullptr);
  cuuint64_t exec_flags = 99;
  ASSERT_EQ(cuGraphExecGetFlags(exec, &exec_flags), CUDA_SUCCESS);
  EXPECT_EQ(exec_flags, 0u);
  ASSERT_EQ(cuGraphUpload(exec, reinterpret_cast<CUstream>(stream)),
            CUDA_SUCCESS);
  ASSERT_EQ(cuGraphLaunch(exec, reinterpret_cast<CUstream>(stream)),
            CUDA_SUCCESS);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  EXPECT_EQ(g_host_calls, 3);
  std::vector<int> values = device.read();
  for (int i = 0; i < kN; i++) EXPECT_EQ(values[i], i + 10);

  // Exec kernel-node update: delta 10 -> 100, then disable the node.
  delta = 100;
  ASSERT_EQ(cuGraphExecKernelNodeSetParams(exec, kernel_node,
                                           &kernel_params),
            CUDA_SUCCESS);
  ASSERT_EQ(cuGraphLaunch(exec, reinterpret_cast<CUstream>(stream)),
            CUDA_SUCCESS);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  values = device.read();
  for (int i = 0; i < kN; i++) EXPECT_EQ(values[i], i + 100);

  unsigned int enabled = 0;
  ASSERT_EQ(cuGraphNodeGetEnabled(exec, kernel_node, &enabled),
            CUDA_SUCCESS);
  EXPECT_EQ(enabled, 1u);
  ASSERT_EQ(cuGraphNodeSetEnabled(exec, kernel_node, 0), CUDA_SUCCESS);
  ASSERT_EQ(cuGraphLaunch(exec, reinterpret_cast<CUstream>(stream)),
            CUDA_SUCCESS);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  values = device.read();
  for (int i = 0; i < kN; i++) EXPECT_EQ(values[i], i);
  ASSERT_EQ(cuGraphNodeSetEnabled(exec, kernel_node, 1), CUDA_SUCCESS);

  // Whole-graph exec update from the (edited) template: change the
  // template kernel delta to 7 and update.
  delta = 7;
  ASSERT_EQ(cuGraphKernelNodeSetParams(kernel_node, &kernel_params),
            CUDA_SUCCESS);
  CUgraphExecUpdateResultInfo update_info{};
  ASSERT_EQ(cuGraphExecUpdate(exec, graph, &update_info), CUDA_SUCCESS);
  EXPECT_EQ(update_info.result, CU_GRAPH_EXEC_UPDATE_SUCCESS);
  ASSERT_EQ(cuGraphLaunch(exec, reinterpret_cast<CUstream>(stream)),
            CUDA_SUCCESS);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  values = device.read();
  for (int i = 0; i < kN; i++) EXPECT_EQ(values[i], i + 7);

  EXPECT_EQ(cuGraphExecDestroy(exec), CUDA_SUCCESS);
  EXPECT_EQ(cuGraphDestroy(graph), CUDA_SUCCESS);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  (void)host_out;
}

TEST(CudaGraphs, DriverCaptureEventNodesAndRuntimeInterop) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  DeviceBuffer device(1);
  CUstream drv_stream = reinterpret_cast<CUstream>(stream);

  CUstreamCaptureStatus status = CU_STREAM_CAPTURE_STATUS_NONE;
  ASSERT_EQ(cuStreamIsCapturing(drv_stream, &status), CUDA_SUCCESS);
  EXPECT_EQ(status, CU_STREAM_CAPTURE_STATUS_NONE);

  ASSERT_EQ(cuStreamBeginCapture(drv_stream, CU_STREAM_CAPTURE_MODE_GLOBAL),
            CUDA_SUCCESS);
  ASSERT_EQ(cuStreamIsCapturing(drv_stream, &status), CUDA_SUCCESS);
  EXPECT_EQ(status, CU_STREAM_CAPTURE_STATUS_ACTIVE);
  cuuint64_t capture_id = 0;
  CUgraph capturing_graph = nullptr;
  const CUgraphNode *capture_deps = nullptr;
  const CUgraphEdgeData *capture_edges = nullptr;
  size_t num_capture_deps = 0;
  ASSERT_EQ(cuStreamGetCaptureInfo(drv_stream, &status, &capture_id,
                                   &capturing_graph, &capture_deps,
                                   &capture_edges, &num_capture_deps),
            CUDA_SUCCESS);
  EXPECT_NE(capture_id, 0u);
  EXPECT_NE(capturing_graph, nullptr);

  add_kernel<<<1, kN, 0, stream>>>(device.ptr, 4, kN);
  CUgraph graph = nullptr;
  ASSERT_EQ(cuStreamEndCapture(drv_stream, &graph), CUDA_SUCCESS);
  ASSERT_NE(graph, nullptr);
  EXPECT_EQ(graph, capturing_graph);

  // Event record/wait nodes added through the driver API, with
  // get/set round-trips.
  cudaEvent_t event_a, event_b;
  ASSERT_EQ(cudaEventCreate(&event_a), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&event_b), cudaSuccess);
  size_t num_nodes = 0;
  ASSERT_EQ(cuGraphGetNodes(graph, nullptr, &num_nodes), CUDA_SUCCESS);
  ASSERT_EQ(num_nodes, 1u);
  CUgraphNode kernel_node = nullptr;
  size_t one = 1;
  ASSERT_EQ(cuGraphGetNodes(graph, &kernel_node, &one), CUDA_SUCCESS);
  CUgraphNode record_node = nullptr;
  ASSERT_EQ(cuGraphAddEventRecordNode(
                &record_node, graph, &kernel_node, 1,
                reinterpret_cast<CUevent>(event_a)),
            CUDA_SUCCESS);
  CUevent event_out = nullptr;
  ASSERT_EQ(cuGraphEventRecordNodeGetEvent(record_node, &event_out),
            CUDA_SUCCESS);
  EXPECT_EQ(event_out, reinterpret_cast<CUevent>(event_a));
  ASSERT_EQ(cuGraphEventRecordNodeSetEvent(
                record_node, reinterpret_cast<CUevent>(event_b)),
            CUDA_SUCCESS);
  CUgraphNode wait_node = nullptr;
  ASSERT_EQ(cuGraphAddEventWaitNode(&wait_node, graph, &record_node, 1,
                                    reinterpret_cast<CUevent>(event_b)),
            CUDA_SUCCESS);
  ASSERT_EQ(cuGraphEventWaitNodeGetEvent(wait_node, &event_out),
            CUDA_SUCCESS);
  EXPECT_EQ(event_out, reinterpret_cast<CUevent>(event_b));

  // Instantiate the driver-built graph through the runtime API and
  // launch it through the driver API: same object, both spellings.
  cudaGraphExec_t rt_exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(
                &rt_exec, reinterpret_cast<cudaGraph_t>(graph), 0),
            cudaSuccess);
  ASSERT_EQ(cuGraphLaunch(reinterpret_cast<CUgraphExec>(rt_exec),
                          drv_stream),
            CUDA_SUCCESS);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::vector<int> values = device.read();
  for (int i = 0; i < kN; i++) EXPECT_EQ(values[i], 5);

  EXPECT_EQ(cuGraphExecDestroy(reinterpret_cast<CUgraphExec>(rt_exec)),
            CUDA_SUCCESS);
  EXPECT_EQ(cuGraphDestroy(graph), CUDA_SUCCESS);
  EXPECT_EQ(cudaEventDestroy(event_a), cudaSuccess);
  EXPECT_EQ(cudaEventDestroy(event_b), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(CudaGraphs, DriverFailClosedUserObjectsAndConditional) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  DeviceBuffer device(2);

  CUgraph graph = nullptr;
  ASSERT_EQ(cuGraphCreate(&graph, 0), CUDA_SUCCESS);

  // Unmodelled node kinds fail closed by name, never abort/succeed.
  CUgraphNode node = nullptr;
  CUDA_EXT_SEM_SIGNAL_NODE_PARAMS sem_params{};
  EXPECT_EQ(cuGraphAddExternalSemaphoresSignalNode(&node, graph, nullptr, 0,
                                                   &sem_params),
            CUDA_ERROR_NOT_SUPPORTED);
  CUDA_MEM_ALLOC_NODE_PARAMS alloc_params{};
  EXPECT_EQ(cuGraphAddMemAllocNode(&node, graph, nullptr, 0, &alloc_params),
            CUDA_ERROR_NOT_SUPPORTED);
  EXPECT_EQ(cuGraphAddMemFreeNode(&node, graph, nullptr, 0,
                                  reinterpret_cast<CUdeviceptr>(device.ptr)),
            CUDA_ERROR_NOT_SUPPORTED);
  CUDA_BATCH_MEM_OP_NODE_PARAMS batch_params{};
  EXPECT_EQ(cuGraphAddBatchMemOpNode(&node, graph, nullptr, 0, &batch_params),
            CUDA_ERROR_NOT_SUPPORTED);
  // The graph is unchanged by the rejected additions.
  size_t num_nodes = 99;
  ASSERT_EQ(cuGraphGetNodes(graph, nullptr, &num_nodes), CUDA_SUCCESS);
  EXPECT_EQ(num_nodes, 0u);

  // Non-default dependency ports fail closed.
  CUgraphNode empty_a = nullptr, empty_b = nullptr;
  ASSERT_EQ(cuGraphAddEmptyNode(&empty_a, graph, nullptr, 0), CUDA_SUCCESS);
  ASSERT_EQ(cuGraphAddEmptyNode(&empty_b, graph, nullptr, 0), CUDA_SUCCESS);
  CUgraphEdgeData edge{};
  edge.from_port = 1;  // programmatic-completion port
  EXPECT_EQ(cuGraphAddDependencies(graph, &empty_a, &empty_b, &edge, 1),
            CUDA_ERROR_NOT_SUPPORTED);
  ASSERT_EQ(cuGraphAddDependencies(graph, &empty_a, &empty_b, nullptr, 1),
            CUDA_SUCCESS);
  ASSERT_EQ(cuGraphRemoveDependencies(graph, &empty_a, &empty_b, nullptr, 1),
            CUDA_SUCCESS);

  // User object: destroy callback fires when the graph's reference
  // and the creator's reference are both released.
  g_host_calls = 0;
  int user_value = 11;
  CUuserObject object = nullptr;
  ASSERT_EQ(cuUserObjectCreate(&object, &user_value, host_fn, 1, 0),
            CUDA_SUCCESS);
  ASSERT_EQ(cuGraphRetainUserObject(graph, object, 1, 0), CUDA_SUCCESS);
  ASSERT_EQ(cuUserObjectRelease(object, 1), CUDA_SUCCESS);
  EXPECT_EQ(g_host_calls, 0);  // graph still holds a reference
  ASSERT_EQ(cuGraphReleaseUserObject(graph, object, 1), CUDA_SUCCESS);
  EXPECT_EQ(g_host_calls, 11);

  // Conditional IF node with a default-true handle, populated and
  // launched entirely through the driver API.
  CUgraphConditionalHandle handle = 0;
  ASSERT_EQ(cuGraphConditionalHandleCreate(&handle, graph, nullptr, 1,
                                           CU_GRAPH_COND_ASSIGN_DEFAULT),
            CUDA_SUCCESS);
  CUgraphNodeParams cond_params{};
  cond_params.type = CU_GRAPH_NODE_TYPE_CONDITIONAL;
  cond_params.conditional.handle = handle;
  cond_params.conditional.type = CU_GRAPH_COND_TYPE_IF;
  cond_params.conditional.size = 1;
  CUgraphNode cond_node = nullptr;
  ASSERT_EQ(cuGraphAddNode(&cond_node, graph, &empty_b, 1, &cond_params),
            CUDA_SUCCESS);
  ASSERT_NE(cond_params.conditional.phGraph_out, nullptr);
  CUgraph body = cond_params.conditional.phGraph_out[0];
  ASSERT_NE(body, nullptr);
  int delta = 6;
  int n = kN;
  void *kernel_args[] = {&device.ptr, &delta, &n};
  CUDA_KERNEL_NODE_PARAMS kernel_params{};
  kernel_params.func =
      reinterpret_cast<CUfunction>(reinterpret_cast<void *>(add_kernel));
  kernel_params.gridDimX = 1;
  kernel_params.gridDimY = 1;
  kernel_params.gridDimZ = 1;
  kernel_params.blockDimX = kN;
  kernel_params.blockDimY = 1;
  kernel_params.blockDimZ = 1;
  kernel_params.kernelParams = kernel_args;
  CUgraphNode body_kernel = nullptr;
  ASSERT_EQ(cuGraphAddKernelNode(&body_kernel, body, nullptr, 0,
                                 &kernel_params),
            CUDA_SUCCESS);

  CUgraphExec exec = nullptr;
  CUDA_GRAPH_INSTANTIATE_PARAMS instantiate_params{};
  ASSERT_EQ(cuGraphInstantiateWithParams(&exec, graph, &instantiate_params),
            CUDA_SUCCESS);
  EXPECT_EQ(instantiate_params.result_out, CUDA_GRAPH_INSTANTIATE_SUCCESS);
  ASSERT_EQ(cuGraphLaunch(exec, reinterpret_cast<CUstream>(stream)),
            CUDA_SUCCESS);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::vector<int> values = device.read();
  for (int i = 0; i < kN; i++) EXPECT_EQ(values[i], 8);

  // Graph memory attributes / trim.
  cuuint64_t graph_mem = 123;
  ASSERT_EQ(cuDeviceGetGraphMemAttribute(
                0, CU_GRAPH_MEM_ATTR_USED_MEM_CURRENT, &graph_mem),
            CUDA_SUCCESS);
  EXPECT_EQ(graph_mem, 0u);
  ASSERT_EQ(cuDeviceGraphMemTrim(0), CUDA_SUCCESS);
  EXPECT_EQ(cuDeviceGraphMemTrim(7), CUDA_ERROR_INVALID_DEVICE);

  EXPECT_EQ(cuGraphExecDestroy(exec), CUDA_SUCCESS);
  EXPECT_EQ(cuGraphDestroy(graph), CUDA_SUCCESS);
  EXPECT_EQ(cuGraphDestroy(graph), CUDA_ERROR_INVALID_VALUE);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}
