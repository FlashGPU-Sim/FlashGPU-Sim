// CUDA Graphs for the FlashGPU-Sim runtime and driver shims.
//
// Included once from cuda_runtime_api.cc (after the event tracker and the
// GPGPU_Context()/GPGPUSim_Context() helpers are declared).  This is not a
// standalone translation unit: graph replay deliberately reuses the shim's
// own launch / memcpy / event internals so a captured or hand-built graph
// executes through exactly the same stream queue as uncaptured work.
//
// Model:
//  * A graph is a DAG of nodes (kernel, memcpy, memset, host, empty,
//    child-graph, event-record, event-wait).  Node parameters -- including
//    kernel argument bytes -- are deep-copied at capture/add time, so the
//    caller may reuse its argument storage immediately, and an executable
//    graph can be launched repeatedly.
//  * Instantiation clones the graph (snapshot semantics); later edits to
//    the template do not affect the executable graph except through
//    cudaGraphExec*SetParams / cudaGraphExecUpdate.
//  * Launch topologically sorts the DAG (stable by insertion order) and
//    enqueues every node, in that order, on the launch stream.  The
//    simulator's per-stream queue is FIFO, so dependency order is the
//    execution order.  Independent branches therefore serialize on the
//    launch stream instead of overlapping; that is a timing-model
//    simplification, not a functional one, and is called out in the PR.
//  * Stream capture records into the same node model.  Fork/join through
//    events joins the waiting stream into the capture; the origin stream
//    waiting on an event recorded on a joined stream merges it back.
//  * Conditional nodes (IF / IF-ELSE / WHILE / SWITCH, CUDA 12.4/12.8)
//    own body graphs populated through cudaGraphAddNode's phGraph_out.
//    A handle's condition cell is written by device code through the
//    cudaGraphSetConditional PTX extern-function intrinsic (handled in
//    cuda_device_runtime.cc) and/or seeded from the handle's default at
//    each launch.  Because the branch decision depends on work already
//    enqueued on the launch stream, replay synchronizes the stream at
//    each conditional node, evaluates the cell on the host, and then
//    replays the selected body (repeatedly for WHILE, with a safety
//    iteration cap).  That makes conditional graph launch partially
//    synchronous -- a timing-model simplification, not a functional
//    one, like the branch serialization above.  CUDA's restrictions are
//    enforced: a graph containing a conditional node cannot be cloned,
//    used as a child-graph node, captured as a child node, or have
//    more than one live instantiation; conditional bodies may only
//    contain kernel/empty/child-graph/memset/memcpy/conditional nodes.
//    Device-side setting is supported on the PTX execution path; in
//    strict SASS functional mode the call is a driver-patched CALL.ABS
//    with no resolvable target, so kernels using it fail there rather
//    than silently mis-branching.  Concurrent launches of the same
//    conditional exec graph share one condition cell and are not
//    modeled (CUDA allows only one instantiation; serialize launches).
//  * Unsupported node kinds (external semaphores, graph memory
//    alloc/free, batch mem ops, device-side update)
//    fail closed with cudaErrorNotSupported and a printed reason instead
//    of aborting or silently succeeding.  Capture-unsafe calls
//    (synchronous copies/memsets, allocation, synchronization, stream
//    callbacks) invalidate the capture, matching CUDA semantics.

#include <atomic>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>

// Internals defined later in cuda_runtime_api.cc.  The definitions carry
// default arguments; these declarations intentionally do not repeat them.
cudaError_t cudaConfigureCallInternal(dim3 gridDim, dim3 blockDim,
                                      size_t sharedMem, cudaStream_t stream,
                                      gpgpu_context *gpgpu_ctx);
cudaError_t cudaSetupArgumentInternal(const void *arg, size_t size,
                                      size_t offset, gpgpu_context *gpgpu_ctx);
cudaError_t cudaLaunchInternal(const char *hostFun, gpgpu_context *gpgpu_ctx);
__host__ cudaError_t CUDARTAPI cudaMemcpyAsyncInternal(
    void *dst, const void *src, size_t count, enum cudaMemcpyKind kind,
    cudaStream_t stream, gpgpu_context *gpgpu_ctx);
__host__ cudaError_t CUDARTAPI cudaEventRecordInternal(
    cudaEvent_t event, cudaStream_t stream, gpgpu_context *gpgpu_ctx);
__host__ cudaError_t CUDARTAPI cudaStreamWaitEventInternal(
    cudaStream_t stream, cudaEvent_t event, unsigned int flags,
    gpgpu_context *gpgpu_ctx);
CUevent_st *get_event(cudaEvent_t event);

namespace flash_graph {

// Error codes that postdate some vendored headers; spell them numerically
// so this file does not depend on the toolkit header vintage.
const cudaError_t kNotSupported = (cudaError_t)801;
const cudaError_t kCaptureUnsupported = (cudaError_t)900;
const cudaError_t kCaptureInvalidated = (cudaError_t)901;
const cudaError_t kCaptureMerge = (cudaError_t)902;
const cudaError_t kCaptureUnmatched = (cudaError_t)903;
const cudaError_t kCaptureUnjoined = (cudaError_t)904;
const cudaError_t kCaptureIsolation = (cudaError_t)905;
const cudaError_t kCaptureImplicit = (cudaError_t)906;
const cudaError_t kCaptureWrongThread = (cudaError_t)908;
const cudaError_t kGraphExecUpdateFailure = (cudaError_t)910;

struct Graph;
struct Exec;
struct UserObject;
struct Node;

// One cudaGraphConditionalHandle.  The opaque value handed to user and
// device code is this object's address; the condition cell is registered
// with the device-runtime layer so a kernel calling
// cudaGraphSetConditional(handle, value) writes `value_cell` directly.
// Refcounted: the creating graph holds one reference, each conditional
// node (template or instantiated snapshot) naming it holds another, so
// the handle survives template destruction after instantiation.
struct ConditionalHandle {
  std::atomic<unsigned int> value_cell{0};
  unsigned int default_value = 0;
  unsigned int flags = 0;  // cudaGraphCondAssignDefault or 0
  Graph *owner = nullptr;  // graph it was created on
  Node *node = nullptr;    // associated conditional node, if any
  unsigned refcount = 0;
  unsigned live_execs = 0;  // instantiations naming this handle
};

struct KernelArg {
  size_t offset = 0;
  std::vector<unsigned char> bytes;
};

struct Node {
  Graph *graph = nullptr;
  enum cudaGraphNodeType type = cudaGraphNodeTypeEmpty;
  std::vector<Node *> deps;
  bool enabled = true;
  // Kernel node.
  const char *func = nullptr;
  dim3 grid_dim = dim3(1, 1, 1);
  dim3 block_dim = dim3(1, 1, 1);
  dim3 cluster_dim = dim3(0, 0, 0);
  bool has_cluster = false;
  unsigned shared_mem = 0;
  std::vector<KernelArg> args;
  // Stable pointers into args[i].bytes, rebuilt whenever args change, for
  // cudaGraphKernelNodeGetParams' kernelParams array.
  std::vector<void *> arg_ptrs;
  std::map<int, cudaLaunchAttributeValue> attributes;
  // Memcpy node (3D form; 1D captures/adds are normalized into it).
  cudaMemcpy3DParms memcpy_params = {};
  // Memset node.
  cudaMemsetParams memset_params = {};
  // Host node.
  cudaHostNodeParams host_params = {nullptr, nullptr};
  // Child-graph node: owned clone of the child template.
  Graph *child = nullptr;
  // Event record/wait node.
  cudaEvent_t event = nullptr;
  // Conditional node: handle, kind, and owned body graphs
  // (IF: [then] or [then, else]; WHILE: [body]; SWITCH: [case0..n-1]).
  ConditionalHandle *cond_handle = nullptr;
  enum cudaGraphConditionalNodeType cond_type = cudaGraphCondTypeIf;
  std::vector<Graph *> cond_bodies;
  // Stable storage for cudaConditionalNodeParams::phGraph_out.
  std::vector<cudaGraph_t> cond_body_handles;

  void rebuild_arg_ptrs() {
    arg_ptrs.clear();
    for (auto &arg : args)
      arg_ptrs.push_back(arg.bytes.empty() ? nullptr : arg.bytes.data());
  }
};

struct Graph {
  std::vector<std::unique_ptr<Node>> nodes;
  std::map<UserObject *, unsigned> user_objects;
  // Conditional handles created on this graph (one reference each).
  std::vector<ConditionalHandle *> conditional_handles;
  // Containing graph when this graph is a conditional body or a cloned
  // child graph; nullptr for user-created top-level graphs.
  Graph *parent = nullptr;
  // True for conditional body graphs: owned by their node, populated by
  // the user through phGraph_out, not destroyable directly.
  bool owned_by_conditional = false;
  // Set when this graph is the body of a capture that has not ended; the
  // template must not be edited or destroyed underneath the capture.
  bool capturing = false;
};

struct Exec {
  Graph *graph = nullptr;         // owned snapshot
  Graph *source = nullptr;        // template it was instantiated from
  std::vector<Node *> source_nodes;  // index-parallel to graph->nodes
  unsigned long long flags = 0;
  // Conditional handles named by the snapshot, for the
  // one-live-instantiation rule.
  std::vector<ConditionalHandle *> cond_handles;
};

struct UserObject {
  void *ptr = nullptr;
  cudaHostFn_t destroy = nullptr;
  unsigned refcount = 0;
  unsigned flags = 0;
};

struct CaptureSession {
  Graph *graph = nullptr;
  bool owns_graph = true;
  cudaStream_t origin = nullptr;
  enum cudaStreamCaptureMode mode = cudaStreamCaptureModeGlobal;
  std::thread::id owner;
  unsigned long long id = 0;
  bool invalidated = false;
  struct StreamState {
    std::vector<Node *> frontier;  // last node(s) captured on this stream
    std::vector<Node *> pending;   // extra deps for the next node (joins)
    bool joined = false;           // forked into the capture via an event
    // Stable storage handed out by cudaStreamGetCaptureInfo.
    std::vector<cudaGraphNode_t> frontier_handles;
  };
  std::map<cudaStream_t, StreamState> streams;
  std::map<cudaEvent_t, Node *> event_nodes;
};

struct Registry {
  std::mutex lock;
  std::unordered_set<Graph *> graphs;
  std::unordered_set<Exec *> execs;
  std::unordered_set<UserObject *> user_objects;
  std::unordered_set<ConditionalHandle *> conditional_handles;
  std::map<cudaStream_t, CaptureSession *> captures;  // stream -> session
  std::unordered_set<CaptureSession *> sessions;
  unsigned long long next_capture_id = 1;
};

Registry &registry() {
  static Registry r;
  return r;
}

// >0 while this thread is replaying a graph (or otherwise issuing work on
// behalf of the graph machinery): capture hooks must not re-capture it and
// capture-safety checks must not fire for it.
thread_local int t_replay_depth = 0;
thread_local enum cudaStreamCaptureMode t_capture_mode =
    cudaStreamCaptureModeGlobal;

struct ReplayGuard {
  ReplayGuard() { t_replay_depth++; }
  ~ReplayGuard() { t_replay_depth--; }
};

cudaError_t fail(cudaError_t error, const char *what) {
  printf("GPGPU-Sim PTX: CUDA graphs: %s (error %d)\n", what, (int)error);
  fflush(stdout);
  return g_last_cudaError = error;
}

Graph *as_graph(cudaGraph_t graph) {
  return reinterpret_cast<Graph *>(graph);
}
cudaGraph_t as_handle(Graph *graph) {
  return reinterpret_cast<cudaGraph_t>(graph);
}
Node *as_node(cudaGraphNode_t node) {
  return reinterpret_cast<Node *>(node);
}
cudaGraphNode_t as_handle(Node *node) {
  return reinterpret_cast<cudaGraphNode_t>(node);
}
Exec *as_exec(cudaGraphExec_t exec) {
  return reinterpret_cast<Exec *>(exec);
}
cudaGraphExec_t as_handle(Exec *exec) {
  return reinterpret_cast<cudaGraphExec_t>(exec);
}

// Caller must hold registry().lock.
bool valid_graph(Graph *graph) {
  return graph && registry().graphs.count(graph);
}
bool valid_exec(Exec *exec) { return exec && registry().execs.count(exec); }
bool valid_node(Node *node) {
  if (!node || !valid_graph(node->graph)) return false;
  for (auto &candidate : node->graph->nodes)
    if (candidate.get() == node) return true;
  return false;
}

Graph *new_graph() {
  Graph *graph = new Graph();
  registry().graphs.insert(graph);
  return graph;
}

void release_user_object_locked(UserObject *object, unsigned count);

// Caller must hold registry().lock.
bool valid_handle(ConditionalHandle *handle) {
  return handle && registry().conditional_handles.count(handle);
}
ConditionalHandle *as_handle_obj(cudaGraphConditionalHandle handle) {
  return reinterpret_cast<ConditionalHandle *>(
      static_cast<uintptr_t>(handle));
}
cudaGraphConditionalHandle as_handle_value(ConditionalHandle *handle) {
  return static_cast<cudaGraphConditionalHandle>(
      reinterpret_cast<uintptr_t>(handle));
}
void retain_handle_locked(ConditionalHandle *handle) {
  if (handle) handle->refcount++;
}
void release_handle_locked(ConditionalHandle *handle) {
  if (!valid_handle(handle)) return;
  if (--handle->refcount > 0) return;
  registry().conditional_handles.erase(handle);
  flash_graph_conditional_unregister(as_handle_value(handle));
  delete handle;
}

void destroy_graph_locked(Graph *graph) {
  if (!valid_graph(graph)) return;
  registry().graphs.erase(graph);
  for (auto &node : graph->nodes) {
    if (node->child) destroy_graph_locked(node->child);
    for (Graph *body : node->cond_bodies) destroy_graph_locked(body);
    if (node->cond_handle) {
      if (node->cond_handle->node == node.get())
        node->cond_handle->node = nullptr;
      release_handle_locked(node->cond_handle);
      node->cond_handle = nullptr;
    }
  }
  for (ConditionalHandle *handle : graph->conditional_handles) {
    if (handle->owner == graph) handle->owner = nullptr;
    release_handle_locked(handle);
  }
  for (auto &kv : graph->user_objects)
    release_user_object_locked(kv.first, kv.second);
  delete graph;
}

// True when `graph` or anything nested in it (child graphs, conditional
// bodies) contains a conditional node.
bool contains_conditional(Graph *graph) {
  for (auto &node : graph->nodes) {
    if (node->type == cudaGraphNodeTypeConditional) return true;
    if (node->child && contains_conditional(node->child)) return true;
    for (Graph *body : node->cond_bodies)
      if (contains_conditional(body)) return true;
  }
  return false;
}

// Every conditional handle named by a conditional node in the subtree.
void collect_handles(Graph *graph,
                     std::vector<ConditionalHandle *> *out) {
  for (auto &node : graph->nodes) {
    if (node->type == cudaGraphNodeTypeConditional && node->cond_handle &&
        std::find(out->begin(), out->end(), node->cond_handle) ==
            out->end())
      out->push_back(node->cond_handle);
    if (node->child) collect_handles(node->child, out);
    for (Graph *body : node->cond_bodies) collect_handles(body, out);
  }
}

// True when `graph` is a conditional body or nested inside one (through
// child-graph clones), where CUDA restricts the allowed node types.
bool in_conditional_body(Graph *graph) {
  for (Graph *g = graph; g; g = g->parent)
    if (g->owned_by_conditional) return true;
  return false;
}

void release_user_object_locked(UserObject *object, unsigned count) {
  if (!object || !registry().user_objects.count(object)) return;
  if (count >= object->refcount) {
    registry().user_objects.erase(object);
    cudaHostFn_t destroy = object->destroy;
    void *ptr = object->ptr;
    delete object;
    if (destroy) destroy(ptr);
  } else {
    object->refcount -= count;
  }
}

Node *add_node_locked(Graph *graph, enum cudaGraphNodeType type,
                      const std::vector<Node *> &deps) {
  std::unique_ptr<Node> node(new Node());
  node->graph = graph;
  node->type = type;
  node->deps = deps;
  Node *raw = node.get();
  graph->nodes.push_back(std::move(node));
  return raw;
}

// Validate a caller-supplied dependency list for `graph`.
cudaError_t check_deps_locked(Graph *graph, const cudaGraphNode_t *deps,
                              size_t num_deps, std::vector<Node *> *out) {
  out->clear();
  if (num_deps && !deps) return cudaErrorInvalidValue;
  for (size_t i = 0; i < num_deps; i++) {
    Node *dep = as_node(deps[i]);
    if (!valid_node(dep) || dep->graph != graph)
      return cudaErrorInvalidValue;
    if (std::find(out->begin(), out->end(), dep) == out->end())
      out->push_back(dep);
  }
  return cudaSuccess;
}

bool reaches(Node *from, Node *target,
             std::unordered_set<Node *> *seen) {
  if (from == target) return true;
  if (!seen->insert(from).second) return false;
  for (Node *dep : from->deps)
    if (reaches(dep, target, seen)) return true;
  return false;
}

// Adding edge dep -> node creates a cycle iff node is already an ancestor
// of dep (following dependency links from dep reaches node).
bool would_cycle(Node *dep, Node *node) {
  std::unordered_set<Node *> seen;
  return reaches(dep, node, &seen);
}

// Stable topological order (Kahn, ties broken by insertion order).
// Returns false on a cycle.
bool topo_order(Graph *graph, std::vector<Node *> *out) {
  out->clear();
  std::unordered_map<Node *, size_t> indegree;
  std::unordered_map<Node *, std::vector<Node *>> dependents;
  for (auto &node : graph->nodes) indegree[node.get()] = 0;
  for (auto &node : graph->nodes) {
    for (Node *dep : node->deps) {
      if (!indegree.count(dep)) return false;
      indegree[node.get()]++;
      dependents[dep].push_back(node.get());
    }
  }
  std::vector<Node *> ready;
  for (auto &node : graph->nodes)
    if (indegree[node.get()] == 0) ready.push_back(node.get());
  while (!ready.empty()) {
    Node *node = ready.front();
    ready.erase(ready.begin());
    out->push_back(node);
    for (Node *dependent : dependents[node])
      if (--indegree[dependent] == 0) ready.push_back(dependent);
  }
  return out->size() == graph->nodes.size();
}

Graph *clone_graph_locked(Graph *source,
                          std::vector<Node *> *source_nodes_out) {
  Graph *clone = new_graph();
  std::unordered_map<Node *, Node *> remap;
  for (auto &src : source->nodes) {
    Node *node = add_node_locked(clone, src->type, {});
    remap[src.get()] = node;
    node->enabled = src->enabled;
    node->func = src->func;
    node->grid_dim = src->grid_dim;
    node->block_dim = src->block_dim;
    node->cluster_dim = src->cluster_dim;
    node->has_cluster = src->has_cluster;
    node->shared_mem = src->shared_mem;
    node->args = src->args;
    node->rebuild_arg_ptrs();
    node->attributes = src->attributes;
    node->memcpy_params = src->memcpy_params;
    node->memset_params = src->memset_params;
    node->host_params = src->host_params;
    node->event = src->event;
    if (src->child) {
      node->child = clone_graph_locked(src->child, nullptr);
      node->child->parent = clone;
    }
    node->cond_type = src->cond_type;
    if (src->cond_handle) {
      // Snapshots share the template's handle object (condition cell,
      // default, flags): CUDA allows only one live instantiation of a
      // conditional graph, so there is no second exec to alias with,
      // and kernel arguments already carry this handle's value.
      node->cond_handle = src->cond_handle;
      retain_handle_locked(node->cond_handle);
    }
    for (Graph *body : src->cond_bodies) {
      Graph *body_clone = clone_graph_locked(body, nullptr);
      body_clone->parent = clone;
      body_clone->owned_by_conditional = true;
      node->cond_bodies.push_back(body_clone);
      node->cond_body_handles.push_back(as_handle(body_clone));
    }
    if (source_nodes_out) source_nodes_out->push_back(src.get());
  }
  for (size_t i = 0; i < source->nodes.size(); i++)
    for (Node *dep : source->nodes[i]->deps)
      clone->nodes[i]->deps.push_back(remap[dep]);
  for (auto &kv : source->user_objects) {
    clone->user_objects[kv.first] += kv.second;
    kv.first->refcount += kv.second;
  }
  return clone;
}

// Deep-copy kernel arguments described by a cudaKernelNodeParams.  Argument
// sizes/offsets come from the registered kernel (PTX function_info, or the
// SASS runtime ABI in strict SASS mode), exactly as a normal launch packs
// them.  `extra` (CU_LAUNCH_PARAM_BUFFER form) is not modeled.
cudaError_t copy_kernel_args(Node *node, const void *func,
                             void *const *kernel_params, void **extra) {
  node->args.clear();
  if (extra)
    return fail(kNotSupported,
                "kernel node 'extra' argument form is not supported; "
                "use kernelParams");
  if (!func) return cudaErrorInvalidValue;
  gpgpu_context *ctx = GPGPU_Context();
  CUctx_st *context = GPGPUSim_Context(ctx);
  if (flash_gpgpu_sim::sass::runtime_functional_requested()) {
    const std::string kernel_name =
        context->get_sass_kernel_name((const char *)func);
    const unsigned fatbin_handle =
        context->get_sass_fatbin_handle((const char *)func);
    const flash_gpgpu_sim::sass::runtime_kernel_abi abi =
        flash_gpgpu_sim::sass::load_runtime_kernel_abi(
            flash_gpgpu_sim::sass::runtime_sassir_path(kernel_name,
                                                       fatbin_handle),
            kernel_name);
    for (const auto &parameter : abi.parameters) {
      if (!kernel_params || !kernel_params[parameter.ordinal])
        return cudaErrorInvalidValue;
      KernelArg arg;
      arg.offset = parameter.offset;
      arg.bytes.resize(parameter.size);
      memcpy(arg.bytes.data(), kernel_params[parameter.ordinal],
             parameter.size);
      node->args.push_back(std::move(arg));
    }
  } else {
    function_info *entry = context->get_kernel((const char *)func);
    if (!entry) return cudaErrorInvalidDeviceFunction;
    for (unsigned i = 0; i < entry->num_args(); i++) {
      if (!kernel_params || !kernel_params[i])
        return cudaErrorInvalidValue;
      std::pair<size_t, unsigned> config = entry->get_param_config(i);
      KernelArg arg;
      arg.offset = config.second;
      arg.bytes.resize(config.first);
      memcpy(arg.bytes.data(), kernel_params[i], config.first);
      node->args.push_back(std::move(arg));
    }
  }
  node->rebuild_arg_ptrs();
  return cudaSuccess;
}

cudaError_t set_kernel_params_locked(Node *node,
                                     const cudaKernelNodeParams *params) {
  if (!params || !params->func) return cudaErrorInvalidValue;
  if (params->gridDim.x == 0 || params->gridDim.y == 0 ||
      params->gridDim.z == 0 || params->blockDim.x == 0 ||
      params->blockDim.y == 0 || params->blockDim.z == 0)
    return cudaErrorInvalidConfiguration;
  Node scratch;
  cudaError_t error = copy_kernel_args(&scratch, params->func,
                                       params->kernelParams, params->extra);
  if (error != cudaSuccess) return error;
  node->func = (const char *)params->func;
  node->grid_dim = params->gridDim;
  node->block_dim = params->blockDim;
  node->shared_mem = params->sharedMemBytes;
  node->args = std::move(scratch.args);
  node->rebuild_arg_ptrs();
  // A cluster dimension set through node attributes survives a params
  // update, mirroring cudaGraphKernelNodeSetAttribute being separate.
  auto cluster = node->attributes.find(cudaLaunchAttributeClusterDimension);
  if (cluster != node->attributes.end()) {
    node->has_cluster = true;
    node->cluster_dim = dim3(cluster->second.clusterDim.x,
                             cluster->second.clusterDim.y,
                             cluster->second.clusterDim.z);
  }
  return cudaSuccess;
}

cudaError_t check_memcpy_params(const cudaMemcpy3DParms *params) {
  if (!params) return cudaErrorInvalidValue;
  if (params->srcArray || params->dstArray)
    return fail(kNotSupported,
                "memcpy graph nodes involving CUDA arrays are not "
                "supported");
  switch (params->kind) {
    case cudaMemcpyHostToDevice:
    case cudaMemcpyDeviceToHost:
    case cudaMemcpyDeviceToDevice:
    case cudaMemcpyDefault:
      break;
    default:
      return fail(kNotSupported,
                  "memcpy graph node kind is not supported (peer copies "
                  "need a second device)");
  }
  if (params->extent.width && (!params->srcPtr.ptr || !params->dstPtr.ptr))
    return cudaErrorInvalidValue;
  return cudaSuccess;
}

cudaError_t check_memset_params(const cudaMemsetParams *params) {
  if (!params || !params->dst) return cudaErrorInvalidValue;
  if (params->elementSize != 1 && params->elementSize != 2 &&
      params->elementSize != 4)
    return cudaErrorInvalidValue;
  if (params->height > 1 &&
      params->pitch < params->width * params->elementSize)
    return cudaErrorInvalidValue;
  return cudaSuccess;
}

cudaMemcpyKind resolve_kind(cudaMemcpyKind kind, const void *dst,
                            const void *src) {
  if (kind != cudaMemcpyDefault) return kind;
  const bool dst_device = (size_t)dst >= GLOBAL_HEAP_START;
  const bool src_device = (size_t)src >= GLOBAL_HEAP_START;
  if (dst_device && src_device) return cudaMemcpyDeviceToDevice;
  if (dst_device) return cudaMemcpyHostToDevice;
  return cudaMemcpyDeviceToHost;
}

void make_memcpy_1d(Node *node, void *dst, const void *src, size_t count,
                    cudaMemcpyKind kind) {
  cudaMemcpy3DParms &params = node->memcpy_params;
  params = {};
  params.srcPtr.ptr = (void *)src;
  params.srcPtr.pitch = count;
  params.srcPtr.xsize = count;
  params.srcPtr.ysize = 1;
  params.dstPtr.ptr = dst;
  params.dstPtr.pitch = count;
  params.dstPtr.xsize = count;
  params.dstPtr.ysize = 1;
  params.extent.width = count;
  params.extent.height = 1;
  params.extent.depth = 1;
  params.kind = kind;
}

// ---------------------------------------------------------------------------
// Capture machinery
// ---------------------------------------------------------------------------

// Caller must hold registry().lock.
CaptureSession *session_for_locked(cudaStream_t stream) {
  auto it = registry().captures.find(stream);
  return it == registry().captures.end() ? nullptr : it->second;
}

void invalidate_locked(CaptureSession *session, const char *what) {
  if (!session->invalidated) {
    printf(
        "GPGPU-Sim PTX: CUDA graphs: capture invalidated by %s\n", what);
    fflush(stdout);
  }
  session->invalidated = true;
}

// Record `node` as the next node on `stream`'s capture frontier.
// Caller must hold registry().lock and have checked the session is valid.
void capture_advance_locked(CaptureSession *session, cudaStream_t stream,
                            Node *node) {
  CaptureSession::StreamState &state = session->streams[stream];
  std::vector<Node *> deps = state.frontier;
  for (Node *pending : state.pending)
    if (std::find(deps.begin(), deps.end(), pending) == deps.end())
      deps.push_back(pending);
  node->deps = deps;
  state.frontier = {node};
  state.pending.clear();
}

// Gate for an operation that is about to be captured on `stream`.
// Returns cudaSuccess and sets *session when the operation should be
// captured; sets *session to nullptr when it should execute normally;
// returns an error when it must not execute at all (invalidated capture,
// or work on another stream while a global capture is in progress).
cudaError_t capture_gate(cudaStream_t stream, const char *what,
                         CaptureSession **session_out) {
  *session_out = nullptr;
  if (t_replay_depth > 0) return cudaSuccess;
  std::lock_guard<std::mutex> guard(registry().lock);
  CaptureSession *session = stream ? session_for_locked(stream) : nullptr;
  if (session) {
    if (session->invalidated) return kCaptureInvalidated;
    *session_out = session;
    return cudaSuccess;
  }
  // Work on a non-capturing stream during a capture: only relaxed capture
  // (or a relaxed calling thread) may proceed alongside it.
  for (CaptureSession *active : registry().sessions) {
    if (active->mode == cudaStreamCaptureModeRelaxed) continue;
    if (t_capture_mode == cudaStreamCaptureModeRelaxed) continue;
    if (active->mode == cudaStreamCaptureModeThreadLocal &&
        active->owner != std::this_thread::get_id())
      continue;
    if (t_capture_mode == cudaStreamCaptureModeThreadLocal &&
        active->owner != std::this_thread::get_id())
      continue;
    invalidate_locked(active, what);
    return fail(kCaptureIsolation,
                "work submitted to a non-capturing stream during stream "
                "capture; use cudaStreamCaptureModeRelaxed or join the "
                "stream to the capture with an event");
  }
  return cudaSuccess;
}

// Gate for capture-unsafe calls (synchronous copies, allocation,
// synchronization, callbacks).  Invalidates every capture the calling
// thread's capture mode says it can conflict with, and reports the error
// instead of performing the call.
cudaError_t capture_unsafe_gate(const char *what) {
  if (t_replay_depth > 0) return cudaSuccess;
  if (t_capture_mode == cudaStreamCaptureModeRelaxed) return cudaSuccess;
  std::lock_guard<std::mutex> guard(registry().lock);
  bool conflict = false;
  for (CaptureSession *active : registry().sessions) {
    if (active->mode == cudaStreamCaptureModeRelaxed) continue;
    if (active->mode == cudaStreamCaptureModeThreadLocal &&
        active->owner != std::this_thread::get_id())
      continue;
    if (t_capture_mode == cudaStreamCaptureModeThreadLocal &&
        active->owner != std::this_thread::get_id())
      continue;
    invalidate_locked(active, what);
    conflict = true;
  }
  if (!conflict) return cudaSuccess;
  return fail(kCaptureInvalidated,
              "capture-unsafe call during stream capture");
}

// ---------------------------------------------------------------------------
// Replay
// ---------------------------------------------------------------------------

cudaError_t replay_graph(Graph *graph, cudaStream_t stream);

// Wait for everything enqueued so far on the launch stream.  A
// conditional node's decision reads a cell device code may have just
// written, so evaluation cannot happen at enqueue time; synchronizing
// here (only at conditional nodes) is what makes the branch correct.
// It also waits for unrelated prior work on the stream -- timing only.
void synchronize_stream(cudaStream_t stream) {
  if (stream)
    reinterpret_cast<CUstream_st *>(stream)->synchronize();
  else
    GPGPU_Context()->synchronize();
}

// Safety bound on WHILE iterations so a body that never clears its
// condition fails with an error instead of hanging the simulation
// forever.  Override with FLASHGPU_GRAPH_WHILE_MAX_ITERATIONS.
unsigned long long while_iteration_cap() {
  static const unsigned long long cap = [] {
    const char *env = getenv("FLASHGPU_GRAPH_WHILE_MAX_ITERATIONS");
    if (env) {
      unsigned long long parsed = strtoull(env, nullptr, 10);
      if (parsed > 0) return parsed;
    }
    return 1000000ull;
  }();
  return cap;
}

cudaError_t replay_conditional(Node *node, cudaStream_t stream) {
  if (!node->cond_handle || node->cond_bodies.empty())
    return cudaErrorInvalidValue;
  const unsigned int value =
      node->cond_handle->value_cell.load(std::memory_order_acquire);
  switch (node->cond_type) {
    case cudaGraphCondTypeIf:
      if (value != 0) return replay_graph(node->cond_bodies[0], stream);
      if (node->cond_bodies.size() > 1)
        return replay_graph(node->cond_bodies[1], stream);
      return cudaSuccess;
    case cudaGraphCondTypeSwitch:
      if (value < node->cond_bodies.size())
        return replay_graph(node->cond_bodies[value], stream);
      return cudaSuccess;
    case cudaGraphCondTypeWhile: {
      unsigned long long iterations = 0;
      while (node->cond_handle->value_cell.load(
                 std::memory_order_acquire) != 0) {
        if (++iterations > while_iteration_cap())
          return fail((cudaError_t)719 /*cudaErrorLaunchFailure*/,
                      "conditional WHILE node exceeded the iteration "
                      "cap (FLASHGPU_GRAPH_WHILE_MAX_ITERATIONS); the "
                      "body never cleared its condition");
        cudaError_t error = replay_graph(node->cond_bodies[0], stream);
        if (error != cudaSuccess) return error;
        // The body may have updated the condition from device code;
        // wait for it before re-evaluating.
        synchronize_stream(stream);
      }
      return cudaSuccess;
    }
    default:
      return fail(kNotSupported, "unknown conditional node type");
  }
}

cudaError_t replay_node(Node *node, cudaStream_t stream) {
  if (!node->enabled) return cudaSuccess;
  gpgpu_context *ctx = GPGPU_Context();
  switch (node->type) {
    case cudaGraphNodeTypeEmpty:
      return cudaSuccess;
    case cudaGraphNodeTypeKernel: {
      cudaError_t error = cudaConfigureCallInternal(
          node->grid_dim, node->block_dim, node->shared_mem, stream, ctx);
      if (error != cudaSuccess) return error;
      if (node->has_cluster)
        ctx->api->g_cuda_launch_stack.back().set_cluster_dim(
            node->cluster_dim);
      for (auto &arg : node->args)
        cudaSetupArgumentInternal(arg.bytes.data(), arg.bytes.size(),
                                  arg.offset, ctx);
      return cudaLaunchInternal(node->func, ctx);
    }
    case cudaGraphNodeTypeMemcpy: {
      const cudaMemcpy3DParms &params = node->memcpy_params;
      const size_t row_bytes = params.extent.width;
      for (size_t z = 0; z < params.extent.depth; z++) {
        for (size_t y = 0; y < params.extent.height; y++) {
          const size_t src_slice =
              params.srcPtr.pitch *
              (params.srcPtr.ysize ? params.srcPtr.ysize
                                   : params.extent.height);
          const size_t dst_slice =
              params.dstPtr.pitch *
              (params.dstPtr.ysize ? params.dstPtr.ysize
                                   : params.extent.height);
          const char *src = (const char *)params.srcPtr.ptr +
                            (params.srcPos.z + z) * src_slice +
                            (params.srcPos.y + y) * params.srcPtr.pitch +
                            params.srcPos.x;
          char *dst = (char *)params.dstPtr.ptr +
                      (params.dstPos.z + z) * dst_slice +
                      (params.dstPos.y + y) * params.dstPtr.pitch +
                      params.dstPos.x;
          cudaError_t error = cudaMemcpyAsyncInternal(
              dst, src, row_bytes,
              resolve_kind(params.kind, dst, src), stream, ctx);
          if (error != cudaSuccess) return error;
        }
      }
      return cudaSuccess;
    }
    case cudaGraphNodeTypeMemset: {
      const cudaMemsetParams &params = node->memset_params;
      const size_t row_bytes = params.width * params.elementSize;
      const size_t pitch = params.height > 1 ? params.pitch : row_bytes;
      for (size_t y = 0; y < params.height; y++) {
        stream_operation op((size_t)params.dst + y * pitch,
                            (int)params.value, params.elementSize, row_bytes,
                            (struct CUstream_st *)stream, true);
        ctx->the_gpgpusim->g_stream_manager->push(op);
      }
      return cudaSuccess;
    }
    case cudaGraphNodeTypeHost: {
      if (!node->host_params.fn) return cudaErrorInvalidValue;
      stream_operation op((void *)node->host_params.fn,
                          node->host_params.userData, false,
                          (struct CUstream_st *)stream);
      ctx->the_gpgpusim->g_stream_manager->push(op);
      return cudaSuccess;
    }
    case cudaGraphNodeTypeGraph:
      return node->child ? replay_graph(node->child, stream)
                         : cudaErrorInvalidValue;
    case cudaGraphNodeTypeEventRecord:
      return cudaEventRecordInternal(node->event, stream, ctx);
    case cudaGraphNodeTypeWaitEvent:
      return cudaStreamWaitEventInternal(stream, node->event, 0, ctx);
    case cudaGraphNodeTypeConditional:
      synchronize_stream(stream);
      return replay_conditional(node, stream);
    default:
      return fail(kNotSupported, "unsupported graph node type at launch");
  }
}

cudaError_t replay_graph(Graph *graph, cudaStream_t stream) {
  std::vector<Node *> order;
  if (!topo_order(graph, &order))
    return fail(cudaErrorInvalidValue, "graph contains a cycle");
  ReplayGuard guard;
  for (Node *node : order) {
    cudaError_t error = replay_node(node, stream);
    if (error != cudaSuccess) return error;
  }
  return cudaSuccess;
}

// Validate every node of a graph about to be instantiated, so unsupported
// work fails at instantiate time with the offending node identified
// rather than midway through a launch.
cudaError_t validate_graph(Graph *graph, Node **bad_node) {
  if (graph->capturing) {
    if (bad_node) *bad_node = nullptr;
    return fail(kCaptureInvalidated,
                "graph is still being captured into");
  }
  std::vector<Node *> order;
  if (!topo_order(graph, &order)) {
    if (bad_node) *bad_node = nullptr;
    return cudaErrorInvalidValue;
  }
  const bool in_body = in_conditional_body(graph);
  for (auto &node : graph->nodes) {
    cudaError_t error = cudaSuccess;
    if (in_body && node->type != cudaGraphNodeTypeKernel &&
        node->type != cudaGraphNodeTypeEmpty &&
        node->type != cudaGraphNodeTypeGraph &&
        node->type != cudaGraphNodeTypeMemcpy &&
        node->type != cudaGraphNodeTypeMemset &&
        node->type != cudaGraphNodeTypeConditional)
      error = fail(kNotSupported,
                   "conditional body graphs may only contain kernel, "
                   "empty, child-graph, memcpy, memset and conditional "
                   "nodes");
    if (error == cudaSuccess) switch (node->type) {
      case cudaGraphNodeTypeKernel:
        if (!node->func) error = cudaErrorInvalidValue;
        break;
      case cudaGraphNodeTypeMemcpy:
        error = check_memcpy_params(&node->memcpy_params);
        break;
      case cudaGraphNodeTypeMemset:
        error = check_memset_params(&node->memset_params);
        break;
      case cudaGraphNodeTypeHost:
        if (!node->host_params.fn) error = cudaErrorInvalidValue;
        break;
      case cudaGraphNodeTypeGraph:
        if (node->child) error = validate_graph(node->child, bad_node);
        break;
      case cudaGraphNodeTypeConditional: {
        if (!node->cond_handle || node->cond_bodies.empty()) {
          error = cudaErrorInvalidValue;
          break;
        }
        const size_t bodies = node->cond_bodies.size();
        if ((node->cond_type == cudaGraphCondTypeWhile && bodies != 1) ||
            (node->cond_type == cudaGraphCondTypeIf &&
             bodies != 1 && bodies != 2) ||
            (node->cond_type == cudaGraphCondTypeSwitch && bodies == 0) ||
            (node->cond_type != cudaGraphCondTypeIf &&
             node->cond_type != cudaGraphCondTypeWhile &&
             node->cond_type != cudaGraphCondTypeSwitch)) {
          error = cudaErrorInvalidValue;
          break;
        }
        for (Graph *body : node->cond_bodies) {
          error = validate_graph(body, bad_node);
          if (error != cudaSuccess) break;
        }
        break;
      }
      case cudaGraphNodeTypeEmpty:
      case cudaGraphNodeTypeEventRecord:
      case cudaGraphNodeTypeWaitEvent:
        break;
      default:
        error = kNotSupported;
        break;
    }
    if (error != cudaSuccess) {
      if (bad_node && !*bad_node) *bad_node = node.get();
      return error;
    }
  }
  // Handles created on this graph must be associated with a conditional
  // node in this graph or one of its children/bodies.
  if (!graph->conditional_handles.empty()) {
    std::vector<ConditionalHandle *> used;
    collect_handles(graph, &used);
    for (ConditionalHandle *handle : graph->conditional_handles)
      if (std::find(used.begin(), used.end(), handle) == used.end())
        return fail(cudaErrorInvalidValue,
                    "conditional handle created on this graph is not "
                    "associated with a conditional node");
  }
  return cudaSuccess;
}

}  // namespace flash_graph

using namespace flash_graph;

extern "C" {

// ---------------------------------------------------------------------------
// Stream capture
// ---------------------------------------------------------------------------

__host__ cudaError_t CUDARTAPI cudaThreadExchangeStreamCaptureMode(
    enum cudaStreamCaptureMode *mode) {
  if (!mode) return g_last_cudaError = cudaErrorInvalidValue;
  if (*mode != cudaStreamCaptureModeGlobal &&
      *mode != cudaStreamCaptureModeThreadLocal &&
      *mode != cudaStreamCaptureModeRelaxed)
    return g_last_cudaError = cudaErrorInvalidValue;
  enum cudaStreamCaptureMode previous = t_capture_mode;
  t_capture_mode = *mode;
  *mode = previous;
  return g_last_cudaError = cudaSuccess;
}

static cudaError_t begin_capture(cudaStream_t stream, Graph *graph,
                                 bool owns_graph,
                                 const cudaGraphNode_t *dependencies,
                                 size_t num_dependencies,
                                 enum cudaStreamCaptureMode mode) {
  // 0, cudaStreamLegacy (1) and cudaStreamPerThread (2) are all the
  // default stream in this shim, not capturable CUstream_st objects.
  if ((size_t)(void *)stream <= 2)
    return fail(kCaptureUnsupported,
                "the legacy default stream cannot be captured; create a "
                "stream with cudaStreamCreate");
  if (mode != cudaStreamCaptureModeGlobal &&
      mode != cudaStreamCaptureModeThreadLocal &&
      mode != cudaStreamCaptureModeRelaxed)
    return g_last_cudaError = cudaErrorInvalidValue;
  GPGPUSim_Context(GPGPU_Context());
  std::lock_guard<std::mutex> guard(registry().lock);
  if (session_for_locked(stream))
    return fail(kCaptureInvalidated,
                "stream is already capturing");
  if (!valid_graph(graph)) return g_last_cudaError = cudaErrorInvalidValue;
  if (graph->capturing)
    return fail(kCaptureInvalidated,
                "graph is already being captured into");
  std::vector<Node *> deps;
  cudaError_t error =
      check_deps_locked(graph, dependencies, num_dependencies, &deps);
  if (error != cudaSuccess) return g_last_cudaError = error;
  CaptureSession *session = new CaptureSession();
  session->graph = graph;
  session->owns_graph = owns_graph;
  session->origin = stream;
  session->mode = mode;
  session->owner = std::this_thread::get_id();
  session->id = registry().next_capture_id++;
  CaptureSession::StreamState &state = session->streams[stream];
  state.frontier = deps;
  graph->capturing = true;
  registry().captures[stream] = session;
  registry().sessions.insert(session);
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaStreamBeginCapture(
    cudaStream_t stream, enum cudaStreamCaptureMode mode) {
  Graph *graph;
  {
    std::lock_guard<std::mutex> guard(registry().lock);
    graph = new_graph();
  }
  cudaError_t error = begin_capture(stream, graph, true, nullptr, 0, mode);
  if (error != cudaSuccess) {
    std::lock_guard<std::mutex> guard(registry().lock);
    destroy_graph_locked(graph);
  }
  return error;
}

__host__ cudaError_t CUDARTAPI cudaStreamBeginCaptureToGraph(
    cudaStream_t stream, cudaGraph_t graph,
    const cudaGraphNode_t *dependencies,
    const cudaGraphEdgeData *dependencyData, size_t numDependencies,
    enum cudaStreamCaptureMode mode) {
  (void)dependencyData;  // edge annotations are not modeled; see header note
  return begin_capture(stream, as_graph(graph), false, dependencies,
                       numDependencies, mode);
}

__host__ cudaError_t CUDARTAPI cudaStreamEndCapture(cudaStream_t stream,
                                                    cudaGraph_t *pGraph) {
  if (!pGraph) return g_last_cudaError = cudaErrorInvalidValue;
  *pGraph = nullptr;
  std::lock_guard<std::mutex> guard(registry().lock);
  CaptureSession *session = stream ? session_for_locked(stream) : nullptr;
  if (!session)
    return fail(kCaptureUnmatched,
                "cudaStreamEndCapture on a stream that is not capturing");
  if (session->origin != stream)
    return fail(kCaptureUnmatched,
                "capture must be ended on the stream it was begun on");
  cudaError_t result = cudaSuccess;
  if (session->mode != cudaStreamCaptureModeRelaxed &&
      session->owner != std::this_thread::get_id()) {
    invalidate_locked(session, "cudaStreamEndCapture from another thread");
    result = kCaptureWrongThread;
  } else if (session->invalidated) {
    result = kCaptureInvalidated;
  } else if (session->streams.size() > 1) {
    // Forked streams that never joined back: their nodes would be
    // unreachable from the origin stream's frontier.
    invalidate_locked(session, "unjoined forked stream at end of capture");
    result = kCaptureUnjoined;
  }
  Graph *graph = session->graph;
  graph->capturing = false;
  for (auto &kv : session->streams) registry().captures.erase(kv.first);
  registry().sessions.erase(session);
  const bool owns_graph = session->owns_graph;
  delete session;
  if (result != cudaSuccess) {
    if (owns_graph) destroy_graph_locked(graph);
    return fail(result, "stream capture did not complete");
  }
  *pGraph = as_handle(graph);
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaStreamIsCapturing(
    cudaStream_t stream, enum cudaStreamCaptureStatus *pCaptureStatus) {
  if (!pCaptureStatus) return g_last_cudaError = cudaErrorInvalidValue;
  std::lock_guard<std::mutex> guard(registry().lock);
  if ((size_t)(void *)stream <= 2 && !registry().sessions.empty()) {
    *pCaptureStatus = cudaStreamCaptureStatusNone;
    return fail(kCaptureImplicit,
                "legacy default stream queried during stream capture");
  }
  CaptureSession *session = stream ? session_for_locked(stream) : nullptr;
  *pCaptureStatus =
      !session ? cudaStreamCaptureStatusNone
               : session->invalidated ? cudaStreamCaptureStatusInvalidated
                                      : cudaStreamCaptureStatusActive;
  return g_last_cudaError = cudaSuccess;
}

static cudaError_t get_capture_info(
    cudaStream_t stream, enum cudaStreamCaptureStatus *status_out,
    cuuint64_t *id_out, cudaGraph_t *graph_out,
    const cudaGraphNode_t **dependencies_out, size_t *num_dependencies_out) {
  if (!status_out) return g_last_cudaError = cudaErrorInvalidValue;
  std::lock_guard<std::mutex> guard(registry().lock);
  if ((size_t)(void *)stream <= 2 && !registry().sessions.empty()) {
    *status_out = cudaStreamCaptureStatusNone;
    return fail(kCaptureImplicit,
                "legacy default stream queried during stream capture");
  }
  CaptureSession *session = stream ? session_for_locked(stream) : nullptr;
  if (!session) {
    *status_out = cudaStreamCaptureStatusNone;
    if (id_out) *id_out = 0;
    if (graph_out) *graph_out = nullptr;
    if (dependencies_out) *dependencies_out = nullptr;
    if (num_dependencies_out) *num_dependencies_out = 0;
    return g_last_cudaError = cudaSuccess;
  }
  *status_out = session->invalidated ? cudaStreamCaptureStatusInvalidated
                                     : cudaStreamCaptureStatusActive;
  if (id_out) *id_out = session->id;
  if (graph_out) *graph_out = as_handle(session->graph);
  CaptureSession::StreamState &state = session->streams[stream];
  std::vector<Node *> deps = state.frontier;
  for (Node *pending : state.pending)
    if (std::find(deps.begin(), deps.end(), pending) == deps.end())
      deps.push_back(pending);
  state.frontier_handles.clear();
  for (Node *dep : deps) state.frontier_handles.push_back(as_handle(dep));
  if (dependencies_out)
    *dependencies_out = state.frontier_handles.empty()
                            ? nullptr
                            : state.frontier_handles.data();
  if (num_dependencies_out)
    *num_dependencies_out = state.frontier_handles.size();
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaStreamGetCaptureInfo_v2(
    cudaStream_t stream, enum cudaStreamCaptureStatus *captureStatus_out,
    cuuint64_t *id_out, cudaGraph_t *graph_out,
    const cudaGraphNode_t **dependencies_out,
    size_t *numDependencies_out) {
  return get_capture_info(stream, captureStatus_out, id_out, graph_out,
                          dependencies_out, numDependencies_out);
}

__host__ cudaError_t CUDARTAPI cudaStreamGetCaptureInfo_v3(
    cudaStream_t stream, enum cudaStreamCaptureStatus *captureStatus_out,
    cuuint64_t *id_out, cudaGraph_t *graph_out,
    const cudaGraphNode_t **dependencies_out,
    const cudaGraphEdgeData **edgeData_out, size_t *numDependencies_out) {
  if (edgeData_out) *edgeData_out = nullptr;
  return get_capture_info(stream, captureStatus_out, id_out, graph_out,
                          dependencies_out, numDependencies_out);
}

static cudaError_t update_capture_dependencies(
    cudaStream_t stream, cudaGraphNode_t *dependencies,
    size_t num_dependencies, unsigned int flags) {
  std::lock_guard<std::mutex> guard(registry().lock);
  CaptureSession *session = stream ? session_for_locked(stream) : nullptr;
  if (!session)
    return fail(kCaptureUnmatched,
                "cudaStreamUpdateCaptureDependencies on a stream that is "
                "not capturing");
  if (session->invalidated) return g_last_cudaError = kCaptureInvalidated;
  std::vector<Node *> deps;
  cudaError_t error =
      check_deps_locked(session->graph, dependencies, num_dependencies,
                        &deps);
  if (error != cudaSuccess) return g_last_cudaError = error;
  CaptureSession::StreamState &state = session->streams[stream];
  if (flags == 1 /*cudaStreamSetCaptureDependencies*/) {
    state.frontier = deps;
    state.pending.clear();
  } else if (flags == 0 /*cudaStreamAddCaptureDependencies*/) {
    for (Node *dep : deps)
      if (std::find(state.pending.begin(), state.pending.end(), dep) ==
          state.pending.end())
        state.pending.push_back(dep);
  } else {
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaStreamUpdateCaptureDependencies(
    cudaStream_t stream, cudaGraphNode_t *dependencies,
    size_t numDependencies, unsigned int flags) {
  return update_capture_dependencies(stream, dependencies, numDependencies,
                                     flags);
}

__host__ cudaError_t CUDARTAPI cudaStreamUpdateCaptureDependencies_v2(
    cudaStream_t stream, cudaGraphNode_t *dependencies,
    const cudaGraphEdgeData *dependencyData, size_t numDependencies,
    unsigned int flags) {
  (void)dependencyData;
  return update_capture_dependencies(stream, dependencies, numDependencies,
                                     flags);
}

// ---------------------------------------------------------------------------
// Host functions / stream callbacks
// ---------------------------------------------------------------------------

__host__ cudaError_t CUDARTAPI cudaLaunchHostFunc(cudaStream_t stream,
                                                  cudaHostFn_t fn,
                                                  void *userData) {
  if (!fn) return g_last_cudaError = cudaErrorInvalidValue;
  CaptureSession *session = nullptr;
  cudaError_t error = capture_gate(stream, "cudaLaunchHostFunc", &session);
  if (error != cudaSuccess) return g_last_cudaError = error;
  if (session) {
    std::lock_guard<std::mutex> guard(registry().lock);
    Node *node =
        add_node_locked(session->graph, cudaGraphNodeTypeHost, {});
    node->host_params = {fn, userData};
    capture_advance_locked(session, stream, node);
    return g_last_cudaError = cudaSuccess;
  }
  gpgpu_context *ctx = GPGPU_Context();
  stream_operation op((void *)fn, userData, false,
                      (struct CUstream_st *)stream);
  ctx->the_gpgpusim->g_stream_manager->push(op);
  return g_last_cudaError = cudaSuccess;
}

typedef void(CUDART_CB *cudaStreamCallback_t)(cudaStream_t stream,
                                              cudaError_t status,
                                              void *userData);

__host__ cudaError_t CUDARTAPI cudaStreamAddCallback(
    cudaStream_t stream, cudaStreamCallback_t callback, void *userData,
    unsigned int flags) {
  if (!callback || flags != 0)
    return g_last_cudaError = cudaErrorInvalidValue;
  // Stream callbacks are explicitly not capturable in CUDA.
  cudaError_t error = capture_unsafe_gate("cudaStreamAddCallback");
  if (error != cudaSuccess) return g_last_cudaError = error;
  gpgpu_context *ctx = GPGPU_Context();
  stream_operation op((void *)callback, userData, true,
                      (struct CUstream_st *)stream);
  ctx->the_gpgpusim->g_stream_manager->push(op);
  return g_last_cudaError = cudaSuccess;
}

// ---------------------------------------------------------------------------
// Graph construction / inspection
// ---------------------------------------------------------------------------

__host__ cudaError_t CUDARTAPI cudaGraphCreate(cudaGraph_t *pGraph,
                                               unsigned int flags) {
  if (!pGraph || flags != 0) return g_last_cudaError = cudaErrorInvalidValue;
  std::lock_guard<std::mutex> guard(registry().lock);
  *pGraph = as_handle(new_graph());
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGraphDestroy(cudaGraph_t graph) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Graph *g = as_graph(graph);
  if (!valid_graph(g)) return g_last_cudaError = cudaErrorInvalidValue;
  if (g->capturing)
    return fail(kCaptureInvalidated,
                "cannot destroy a graph that is being captured into");
  if (g->owned_by_conditional)
    return fail(cudaErrorInvalidValue,
                "conditional body graphs are owned by their node and "
                "cannot be destroyed directly");
  destroy_graph_locked(g);
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGraphClone(cudaGraph_t *pGraphClone,
                                              cudaGraph_t originalGraph) {
  if (!pGraphClone) return g_last_cudaError = cudaErrorInvalidValue;
  std::lock_guard<std::mutex> guard(registry().lock);
  Graph *source = as_graph(originalGraph);
  if (!valid_graph(source)) return g_last_cudaError = cudaErrorInvalidValue;
  if (contains_conditional(source))
    return fail(kNotSupported,
                "a graph containing conditional nodes cannot be cloned");
  *pGraphClone = as_handle(clone_graph_locked(source, nullptr));
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGraphNodeFindInClone(
    cudaGraphNode_t *pNode, cudaGraphNode_t originalNode,
    cudaGraph_t clonedGraph) {
  if (!pNode) return g_last_cudaError = cudaErrorInvalidValue;
  std::lock_guard<std::mutex> guard(registry().lock);
  Node *original = as_node(originalNode);
  Graph *clone = as_graph(clonedGraph);
  if (!valid_node(original) || !valid_graph(clone) ||
      original->graph->nodes.size() != clone->nodes.size())
    return g_last_cudaError = cudaErrorInvalidValue;
  for (size_t i = 0; i < original->graph->nodes.size(); i++)
    if (original->graph->nodes[i].get() == original) {
      *pNode = as_handle(clone->nodes[i].get());
      return g_last_cudaError = cudaSuccess;
    }
  return g_last_cudaError = cudaErrorInvalidValue;
}

// Shared add-node path: validates the graph/deps, creates the node, then
// lets `fill` populate (and validate) its parameters; on failure the node
// is removed again so the graph is left unchanged.
}  // extern "C"
template <typename Fill>
static cudaError_t add_node(cudaGraphNode_t *pGraphNode, cudaGraph_t graph,
                            const cudaGraphNode_t *pDependencies,
                            size_t numDependencies,
                            enum cudaGraphNodeType type, Fill fill) {
  if (!pGraphNode) return g_last_cudaError = cudaErrorInvalidValue;
  std::lock_guard<std::mutex> guard(registry().lock);
  Graph *g = as_graph(graph);
  if (!valid_graph(g)) return g_last_cudaError = cudaErrorInvalidValue;
  if (g->capturing)
    return fail(kCaptureInvalidated,
                "cannot add nodes directly to a graph being captured "
                "into");
  if (in_conditional_body(g) && type != cudaGraphNodeTypeKernel &&
      type != cudaGraphNodeTypeEmpty && type != cudaGraphNodeTypeGraph &&
      type != cudaGraphNodeTypeMemcpy && type != cudaGraphNodeTypeMemset &&
      type != cudaGraphNodeTypeConditional)
    return fail(kNotSupported,
                "conditional body graphs may only contain kernel, "
                "empty, child-graph, memcpy, memset and conditional "
                "nodes");
  std::vector<Node *> deps;
  cudaError_t error = check_deps_locked(g, pDependencies, numDependencies,
                                        &deps);
  if (error != cudaSuccess) return g_last_cudaError = error;
  Node *node = add_node_locked(g, type, deps);
  error = fill(node);
  if (error != cudaSuccess) {
    if (node->child) destroy_graph_locked(node->child);
    for (Graph *body : node->cond_bodies) destroy_graph_locked(body);
    if (node->cond_handle) {
      if (node->cond_handle->node == node) node->cond_handle->node = nullptr;
      release_handle_locked(node->cond_handle);
    }
    g->nodes.pop_back();
    return g_last_cudaError = error;
  }
  *pGraphNode = as_handle(node);
  return g_last_cudaError = cudaSuccess;
}

extern "C" {
__host__ cudaError_t CUDARTAPI cudaGraphAddKernelNode(
    cudaGraphNode_t *pGraphNode, cudaGraph_t graph,
    const cudaGraphNode_t *pDependencies, size_t numDependencies,
    const struct cudaKernelNodeParams *pNodeParams) {
  return add_node(pGraphNode, graph, pDependencies, numDependencies,
                  cudaGraphNodeTypeKernel, [&](Node *node) {
                    return set_kernel_params_locked(node, pNodeParams);
                  });
}

__host__ cudaError_t CUDARTAPI cudaGraphAddMemcpyNode(
    cudaGraphNode_t *pGraphNode, cudaGraph_t graph,
    const cudaGraphNode_t *pDependencies, size_t numDependencies,
    const struct cudaMemcpy3DParms *pCopyParams) {
  return add_node(pGraphNode, graph, pDependencies, numDependencies,
                  cudaGraphNodeTypeMemcpy, [&](Node *node) {
                    cudaError_t error = check_memcpy_params(pCopyParams);
                    if (error == cudaSuccess)
                      node->memcpy_params = *pCopyParams;
                    return error;
                  });
}

__host__ cudaError_t CUDARTAPI cudaGraphAddMemcpyNode1D(
    cudaGraphNode_t *pGraphNode, cudaGraph_t graph,
    const cudaGraphNode_t *pDependencies, size_t numDependencies, void *dst,
    const void *src, size_t count, enum cudaMemcpyKind kind) {
  return add_node(pGraphNode, graph, pDependencies, numDependencies,
                  cudaGraphNodeTypeMemcpy, [&](Node *node) {
                    make_memcpy_1d(node, dst, src, count, kind);
                    return check_memcpy_params(&node->memcpy_params);
                  });
}

__host__ cudaError_t CUDARTAPI cudaGraphAddMemsetNode(
    cudaGraphNode_t *pGraphNode, cudaGraph_t graph,
    const cudaGraphNode_t *pDependencies, size_t numDependencies,
    const struct cudaMemsetParams *pMemsetParams) {
  return add_node(pGraphNode, graph, pDependencies, numDependencies,
                  cudaGraphNodeTypeMemset, [&](Node *node) {
                    cudaError_t error = check_memset_params(pMemsetParams);
                    if (error == cudaSuccess)
                      node->memset_params = *pMemsetParams;
                    return error;
                  });
}

__host__ cudaError_t CUDARTAPI cudaGraphAddHostNode(
    cudaGraphNode_t *pGraphNode, cudaGraph_t graph,
    const cudaGraphNode_t *pDependencies, size_t numDependencies,
    const struct cudaHostNodeParams *pNodeParams) {
  return add_node(pGraphNode, graph, pDependencies, numDependencies,
                  cudaGraphNodeTypeHost, [&](Node *node) {
                    if (!pNodeParams || !pNodeParams->fn)
                      return cudaErrorInvalidValue;
                    node->host_params = *pNodeParams;
                    return cudaSuccess;
                  });
}

__host__ cudaError_t CUDARTAPI cudaGraphAddChildGraphNode(
    cudaGraphNode_t *pGraphNode, cudaGraph_t graph,
    const cudaGraphNode_t *pDependencies, size_t numDependencies,
    cudaGraph_t childGraph) {
  return add_node(pGraphNode, graph, pDependencies, numDependencies,
                  cudaGraphNodeTypeGraph, [&](Node *node) {
                    Graph *child = as_graph(childGraph);
                    if (!valid_graph(child) || child == node->graph)
                      return cudaErrorInvalidValue;
                    if (contains_conditional(child))
                      return fail(kNotSupported,
                                  "a graph containing conditional "
                                  "nodes cannot be used in a "
                                  "child-graph node");
                    node->child = clone_graph_locked(child, nullptr);
                    node->child->parent = node->graph;
                    return cudaSuccess;
                  });
}

__host__ cudaError_t CUDARTAPI cudaGraphAddEmptyNode(
    cudaGraphNode_t *pGraphNode, cudaGraph_t graph,
    const cudaGraphNode_t *pDependencies, size_t numDependencies) {
  return add_node(pGraphNode, graph, pDependencies, numDependencies,
                  cudaGraphNodeTypeEmpty,
                  [](Node *) { return cudaSuccess; });
}

static cudaError_t add_event_node(cudaGraphNode_t *pGraphNode,
                                  cudaGraph_t graph,
                                  const cudaGraphNode_t *pDependencies,
                                  size_t numDependencies,
                                  enum cudaGraphNodeType type,
                                  cudaEvent_t event) {
  return add_node(pGraphNode, graph, pDependencies, numDependencies, type,
                  [&](Node *node) {
                    if (!event || !get_event(event))
                      return cudaErrorInvalidValue;
                    node->event = event;
                    return cudaSuccess;
                  });
}

__host__ cudaError_t CUDARTAPI cudaGraphAddEventRecordNode(
    cudaGraphNode_t *pGraphNode, cudaGraph_t graph,
    const cudaGraphNode_t *pDependencies, size_t numDependencies,
    cudaEvent_t event) {
  return add_event_node(pGraphNode, graph, pDependencies, numDependencies,
                        cudaGraphNodeTypeEventRecord, event);
}

__host__ cudaError_t CUDARTAPI cudaGraphAddEventWaitNode(
    cudaGraphNode_t *pGraphNode, cudaGraph_t graph,
    const cudaGraphNode_t *pDependencies, size_t numDependencies,
    cudaEvent_t event) {
  return add_event_node(pGraphNode, graph, pDependencies, numDependencies,
                        cudaGraphNodeTypeWaitEvent, event);
}

// Unified node creation (CUDA 12.2+).  External-semaphore and memory
// alloc/free nodes fail closed; conditional nodes are implemented.
static cudaError_t add_node_params(cudaGraphNode_t *pGraphNode,
                                   cudaGraph_t graph,
                                   const cudaGraphNode_t *pDependencies,
                                   size_t numDependencies,
                                   struct cudaGraphNodeParams *nodeParams) {
  if (!nodeParams) return g_last_cudaError = cudaErrorInvalidValue;
  switch (nodeParams->type) {
    case cudaGraphNodeTypeKernel: {
      cudaKernelNodeParams params;
      params.func = nodeParams->kernel.func;
      params.gridDim = nodeParams->kernel.gridDim;
      params.blockDim = nodeParams->kernel.blockDim;
      params.sharedMemBytes = nodeParams->kernel.sharedMemBytes;
      params.kernelParams = nodeParams->kernel.kernelParams;
      params.extra = nodeParams->kernel.extra;
      return cudaGraphAddKernelNode(pGraphNode, graph, pDependencies,
                                    numDependencies, &params);
    }
    case cudaGraphNodeTypeMemcpy:
      return cudaGraphAddMemcpyNode(pGraphNode, graph, pDependencies,
                                    numDependencies,
                                    &nodeParams->memcpy.copyParams);
    case cudaGraphNodeTypeMemset: {
      cudaMemsetParams params;
      params.dst = nodeParams->memset.dst;
      params.pitch = nodeParams->memset.pitch;
      params.value = nodeParams->memset.value;
      params.elementSize = nodeParams->memset.elementSize;
      params.width = nodeParams->memset.width;
      params.height = nodeParams->memset.height;
      return cudaGraphAddMemsetNode(pGraphNode, graph, pDependencies,
                                    numDependencies, &params);
    }
    case cudaGraphNodeTypeHost: {
      cudaHostNodeParams params = {nodeParams->host.fn,
                                   nodeParams->host.userData};
      return cudaGraphAddHostNode(pGraphNode, graph, pDependencies,
                                  numDependencies, &params);
    }
    case cudaGraphNodeTypeGraph:
      return cudaGraphAddChildGraphNode(pGraphNode, graph, pDependencies,
                                        numDependencies,
                                        nodeParams->graph.graph);
    case cudaGraphNodeTypeEmpty:
      return cudaGraphAddEmptyNode(pGraphNode, graph, pDependencies,
                                   numDependencies);
    case cudaGraphNodeTypeEventRecord:
      return cudaGraphAddEventRecordNode(pGraphNode, graph, pDependencies,
                                         numDependencies,
                                         nodeParams->eventRecord.event);
    case cudaGraphNodeTypeWaitEvent:
      return cudaGraphAddEventWaitNode(pGraphNode, graph, pDependencies,
                                       numDependencies,
                                       nodeParams->eventWait.event);
    case cudaGraphNodeTypeConditional:
      return add_node(
          pGraphNode, graph, pDependencies, numDependencies,
          cudaGraphNodeTypeConditional, [&](Node *node) {
            const cudaConditionalNodeParams &params =
                nodeParams->conditional;
            ConditionalHandle *handle = as_handle_obj(params.handle);
            if (!valid_handle(handle)) return cudaErrorInvalidValue;
            const unsigned int size = params.size;
            switch (params.type) {
              case cudaGraphCondTypeIf:
                if (size != 1 && size != 2) return cudaErrorInvalidValue;
                break;
              case cudaGraphCondTypeWhile:
                if (size != 1) return cudaErrorInvalidValue;
                break;
              case cudaGraphCondTypeSwitch:
                if (size == 0 || size > 4096)
                  return cudaErrorInvalidValue;
                break;
              default:
                return cudaErrorInvalidValue;
            }
            if (handle->node)
              return fail(cudaErrorInvalidValue,
                          "conditional handle is already associated "
                          "with a conditional node");
            // The handle must have been created on this graph or an
            // ancestor (a conditional body inherits its parent graph's
            // handles for nested conditionals).
            bool owner_ok = false;
            for (Graph *g = node->graph; g; g = g->parent)
              if (g == handle->owner) owner_ok = true;
            if (!owner_ok)
              return fail(cudaErrorInvalidValue,
                          "conditional handle was not created on this "
                          "graph or one of its parents");
            node->cond_handle = handle;
            node->cond_type = params.type;
            retain_handle_locked(handle);
            handle->node = node;
            for (unsigned int i = 0; i < size; i++) {
              Graph *body = new_graph();
              body->parent = node->graph;
              body->owned_by_conditional = true;
              node->cond_bodies.push_back(body);
              node->cond_body_handles.push_back(as_handle(body));
            }
            // CUDA-owned output array, valid for the node's lifetime;
            // the caller populates phGraph_out[i] from here.
            nodeParams->conditional.phGraph_out =
                node->cond_body_handles.data();
            return cudaSuccess;
          });
    default:
      return fail(kNotSupported,
                  "graph node type is not supported (external-"
                  "semaphore and memory alloc/free nodes are not "
                  "modeled)");
  }
}

__host__ cudaError_t CUDARTAPI cudaGraphAddNode(
    cudaGraphNode_t *pGraphNode, cudaGraph_t graph,
    const cudaGraphNode_t *pDependencies, size_t numDependencies,
    struct cudaGraphNodeParams *nodeParams) {
  return add_node_params(pGraphNode, graph, pDependencies, numDependencies,
                         nodeParams);
}

__host__ cudaError_t CUDARTAPI cudaGraphAddNode_v2(
    cudaGraphNode_t *pGraphNode, cudaGraph_t graph,
    const cudaGraphNode_t *pDependencies,
    const cudaGraphEdgeData *dependencyData, size_t numDependencies,
    struct cudaGraphNodeParams *nodeParams) {
  (void)dependencyData;
  return add_node_params(pGraphNode, graph, pDependencies, numDependencies,
                         nodeParams);
}

static cudaError_t set_node_params(Node *node,
                                   struct cudaGraphNodeParams *nodeParams) {
  if (!nodeParams || nodeParams->type != node->type)
    return cudaErrorInvalidValue;
  switch (node->type) {
    case cudaGraphNodeTypeKernel: {
      cudaKernelNodeParams params;
      params.func = nodeParams->kernel.func;
      params.gridDim = nodeParams->kernel.gridDim;
      params.blockDim = nodeParams->kernel.blockDim;
      params.sharedMemBytes = nodeParams->kernel.sharedMemBytes;
      params.kernelParams = nodeParams->kernel.kernelParams;
      params.extra = nodeParams->kernel.extra;
      return set_kernel_params_locked(node, &params);
    }
    case cudaGraphNodeTypeMemcpy: {
      cudaError_t error =
          check_memcpy_params(&nodeParams->memcpy.copyParams);
      if (error == cudaSuccess)
        node->memcpy_params = nodeParams->memcpy.copyParams;
      return error;
    }
    case cudaGraphNodeTypeMemset: {
      cudaMemsetParams params;
      params.dst = nodeParams->memset.dst;
      params.pitch = nodeParams->memset.pitch;
      params.value = nodeParams->memset.value;
      params.elementSize = nodeParams->memset.elementSize;
      params.width = nodeParams->memset.width;
      params.height = nodeParams->memset.height;
      cudaError_t error = check_memset_params(&params);
      if (error == cudaSuccess) node->memset_params = params;
      return error;
    }
    case cudaGraphNodeTypeHost:
      if (!nodeParams->host.fn) return cudaErrorInvalidValue;
      node->host_params = {nodeParams->host.fn, nodeParams->host.userData};
      return cudaSuccess;
    case cudaGraphNodeTypeGraph: {
      Graph *child = as_graph(nodeParams->graph.graph);
      if (!valid_graph(child)) return cudaErrorInvalidValue;
      if (contains_conditional(child))
        return fail(kNotSupported,
                    "a graph containing conditional nodes cannot be "
                    "used in a child-graph node");
      Graph *clone = clone_graph_locked(child, nullptr);
      clone->parent = node->graph;
      if (node->child) destroy_graph_locked(node->child);
      node->child = clone;
      return cudaSuccess;
    }
    case cudaGraphNodeTypeEventRecord:
      if (!get_event(nodeParams->eventRecord.event))
        return cudaErrorInvalidValue;
      node->event = nodeParams->eventRecord.event;
      return cudaSuccess;
    case cudaGraphNodeTypeWaitEvent:
      if (!get_event(nodeParams->eventWait.event))
        return cudaErrorInvalidValue;
      node->event = nodeParams->eventWait.event;
      return cudaSuccess;
    case cudaGraphNodeTypeEmpty:
      return cudaSuccess;
    case cudaGraphNodeTypeConditional:
      // CUDA: conditional node parameters cannot be changed after
      // creation (body contents and handle default/flags update
      // through whole-graph cudaGraphExecUpdate instead).
      return fail(kNotSupported,
                  "conditional node parameters cannot be changed");
    default:
      return kNotSupported;
  }
}

__host__ cudaError_t CUDARTAPI cudaGraphNodeSetParams(
    cudaGraphNode_t node, struct cudaGraphNodeParams *nodeParams) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Node *n = as_node(node);
  if (!valid_node(n)) return g_last_cudaError = cudaErrorInvalidValue;
  return g_last_cudaError = set_node_params(n, nodeParams);
}

// Per-type parameter accessors.  The Get forms return pointers into the
// node's own argument storage (kernelParams), valid until the node is
// updated or its graph destroyed.
#define GRAPH_NODE_GET_SET(Name, Type, Field, Check)                        \
  __host__ cudaError_t CUDARTAPI cudaGraph##Name##NodeGetParams(            \
      cudaGraphNode_t node, struct Type *pNodeParams) {                     \
    std::lock_guard<std::mutex> guard(registry().lock);                     \
    Node *n = as_node(node);                                                \
    if (!valid_node(n) || !pNodeParams)                                     \
      return g_last_cudaError = cudaErrorInvalidValue;                      \
    *pNodeParams = n->Field;                                                \
    return g_last_cudaError = cudaSuccess;                                  \
  }                                                                         \
  __host__ cudaError_t CUDARTAPI cudaGraph##Name##NodeSetParams(            \
      cudaGraphNode_t node, const struct Type *pNodeParams) {               \
    std::lock_guard<std::mutex> guard(registry().lock);                     \
    Node *n = as_node(node);                                                \
    if (!valid_node(n)) return g_last_cudaError = cudaErrorInvalidValue;    \
    cudaError_t error = Check(pNodeParams);                                 \
    if (error == cudaSuccess) n->Field = *pNodeParams;                      \
    return g_last_cudaError = error;                                        \
  }

GRAPH_NODE_GET_SET(Memcpy, cudaMemcpy3DParms, memcpy_params,
                   check_memcpy_params)
GRAPH_NODE_GET_SET(Memset, cudaMemsetParams, memset_params,
                   check_memset_params)
#undef GRAPH_NODE_GET_SET

__host__ cudaError_t CUDARTAPI cudaGraphKernelNodeGetParams(
    cudaGraphNode_t node, struct cudaKernelNodeParams *pNodeParams) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Node *n = as_node(node);
  if (!valid_node(n) || !pNodeParams ||
      n->type != cudaGraphNodeTypeKernel)
    return g_last_cudaError = cudaErrorInvalidValue;
  n->rebuild_arg_ptrs();
  pNodeParams->func = (void *)n->func;
  pNodeParams->gridDim = n->grid_dim;
  pNodeParams->blockDim = n->block_dim;
  pNodeParams->sharedMemBytes = n->shared_mem;
  pNodeParams->kernelParams = n->arg_ptrs.empty() ? nullptr
                                                  : n->arg_ptrs.data();
  pNodeParams->extra = nullptr;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGraphKernelNodeSetParams(
    cudaGraphNode_t node, const struct cudaKernelNodeParams *pNodeParams) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Node *n = as_node(node);
  if (!valid_node(n) || n->type != cudaGraphNodeTypeKernel)
    return g_last_cudaError = cudaErrorInvalidValue;
  return g_last_cudaError = set_kernel_params_locked(n, pNodeParams);
}

__host__ cudaError_t CUDARTAPI cudaGraphHostNodeGetParams(
    cudaGraphNode_t node, struct cudaHostNodeParams *pNodeParams) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Node *n = as_node(node);
  if (!valid_node(n) || !pNodeParams || n->type != cudaGraphNodeTypeHost)
    return g_last_cudaError = cudaErrorInvalidValue;
  *pNodeParams = n->host_params;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGraphHostNodeSetParams(
    cudaGraphNode_t node, const struct cudaHostNodeParams *pNodeParams) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Node *n = as_node(node);
  if (!valid_node(n) || !pNodeParams || !pNodeParams->fn ||
      n->type != cudaGraphNodeTypeHost)
    return g_last_cudaError = cudaErrorInvalidValue;
  n->host_params = *pNodeParams;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGraphChildGraphNodeGetGraph(
    cudaGraphNode_t node, cudaGraph_t *pGraph) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Node *n = as_node(node);
  if (!valid_node(n) || !pGraph || n->type != cudaGraphNodeTypeGraph)
    return g_last_cudaError = cudaErrorInvalidValue;
  *pGraph = as_handle(n->child);
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGraphMemcpyNodeSetParams1D(
    cudaGraphNode_t node, void *dst, const void *src, size_t count,
    enum cudaMemcpyKind kind) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Node *n = as_node(node);
  if (!valid_node(n) || n->type != cudaGraphNodeTypeMemcpy)
    return g_last_cudaError = cudaErrorInvalidValue;
  make_memcpy_1d(n, dst, src, count, kind);
  return g_last_cudaError = check_memcpy_params(&n->memcpy_params);
}

__host__ cudaError_t CUDARTAPI cudaGraphKernelNodeGetAttribute(
    cudaGraphNode_t hNode, enum cudaKernelNodeAttrID attr,
    union cudaKernelNodeAttrValue *value_out) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Node *n = as_node(hNode);
  if (!valid_node(n) || !value_out || n->type != cudaGraphNodeTypeKernel)
    return g_last_cudaError = cudaErrorInvalidValue;
  auto it = n->attributes.find((int)attr);
  if (it == n->attributes.end()) {
    memset(value_out, 0, sizeof(*value_out));
    if (attr == cudaLaunchAttributeClusterDimension && n->has_cluster) {
      value_out->clusterDim.x = n->cluster_dim.x;
      value_out->clusterDim.y = n->cluster_dim.y;
      value_out->clusterDim.z = n->cluster_dim.z;
    }
    return g_last_cudaError = cudaSuccess;
  }
  *value_out = it->second;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGraphKernelNodeSetAttribute(
    cudaGraphNode_t hNode, enum cudaKernelNodeAttrID attr,
    const union cudaKernelNodeAttrValue *value) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Node *n = as_node(hNode);
  if (!valid_node(n) || !value || n->type != cudaGraphNodeTypeKernel)
    return g_last_cudaError = cudaErrorInvalidValue;
  if (attr == cudaLaunchAttributeClusterSchedulingPolicyPreference &&
      ((int)value->clusterSchedulingPolicyPreference < 0 ||
       (int)value->clusterSchedulingPolicyPreference > 2))
    return g_last_cudaError = cudaErrorInvalidValue;
  n->attributes[(int)attr] = *value;
  if (attr == cudaLaunchAttributeClusterDimension) {
    n->has_cluster = true;
    n->cluster_dim = dim3(value->clusterDim.x, value->clusterDim.y,
                          value->clusterDim.z);
  }
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGraphKernelNodeCopyAttributes(
    cudaGraphNode_t hSrc, cudaGraphNode_t hDst) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Node *src = as_node(hSrc);
  Node *dst = as_node(hDst);
  if (!valid_node(src) || !valid_node(dst) ||
      src->type != cudaGraphNodeTypeKernel ||
      dst->type != cudaGraphNodeTypeKernel)
    return g_last_cudaError = cudaErrorInvalidValue;
  dst->attributes = src->attributes;
  dst->has_cluster = src->has_cluster;
  dst->cluster_dim = src->cluster_dim;
  return g_last_cudaError = cudaSuccess;
}

static cudaError_t list_nodes(const std::vector<Node *> &nodes,
                              cudaGraphNode_t *out, size_t *num_out) {
  if (!num_out) return g_last_cudaError = cudaErrorInvalidValue;
  if (out) {
    size_t count = std::min(*num_out, nodes.size());
    for (size_t i = 0; i < count; i++) out[i] = as_handle(nodes[i]);
  }
  *num_out = nodes.size();
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGraphGetNodes(cudaGraph_t graph,
                                                 cudaGraphNode_t *nodes,
                                                 size_t *numNodes) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Graph *g = as_graph(graph);
  if (!valid_graph(g)) return g_last_cudaError = cudaErrorInvalidValue;
  std::vector<Node *> all;
  for (auto &node : g->nodes) all.push_back(node.get());
  return list_nodes(all, nodes, numNodes);
}

__host__ cudaError_t CUDARTAPI cudaGraphGetRootNodes(
    cudaGraph_t graph, cudaGraphNode_t *pRootNodes, size_t *pNumRootNodes) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Graph *g = as_graph(graph);
  if (!valid_graph(g)) return g_last_cudaError = cudaErrorInvalidValue;
  std::vector<Node *> roots;
  for (auto &node : g->nodes)
    if (node->deps.empty()) roots.push_back(node.get());
  return list_nodes(roots, pRootNodes, pNumRootNodes);
}

static cudaError_t get_edges(cudaGraph_t graph, cudaGraphNode_t *from,
                             cudaGraphNode_t *to, size_t *num_edges) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Graph *g = as_graph(graph);
  if (!valid_graph(g) || !num_edges)
    return g_last_cudaError = cudaErrorInvalidValue;
  std::vector<std::pair<Node *, Node *>> edges;
  for (auto &node : g->nodes)
    for (Node *dep : node->deps) edges.push_back({dep, node.get()});
  if (from && to) {
    size_t count = std::min(*num_edges, edges.size());
    for (size_t i = 0; i < count; i++) {
      from[i] = as_handle(edges[i].first);
      to[i] = as_handle(edges[i].second);
    }
  }
  *num_edges = edges.size();
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGraphGetEdges(cudaGraph_t graph,
                                                 cudaGraphNode_t *from,
                                                 cudaGraphNode_t *to,
                                                 size_t *numEdges) {
  return get_edges(graph, from, to, numEdges);
}

__host__ cudaError_t CUDARTAPI cudaGraphGetEdges_v2(
    cudaGraph_t graph, cudaGraphNode_t *from, cudaGraphNode_t *to,
    cudaGraphEdgeData *edgeData, size_t *numEdges) {
  if (edgeData && numEdges)
    memset(edgeData, 0, *numEdges * sizeof(cudaGraphEdgeData));
  return get_edges(graph, from, to, numEdges);
}

__host__ cudaError_t CUDARTAPI cudaGraphNodeGetType(
    cudaGraphNode_t node, enum cudaGraphNodeType *pType) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Node *n = as_node(node);
  if (!valid_node(n) || !pType)
    return g_last_cudaError = cudaErrorInvalidValue;
  *pType = n->type;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGraphNodeGetDependencies(
    cudaGraphNode_t node, cudaGraphNode_t *pDependencies,
    size_t *pNumDependencies) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Node *n = as_node(node);
  if (!valid_node(n)) return g_last_cudaError = cudaErrorInvalidValue;
  return list_nodes(n->deps, pDependencies, pNumDependencies);
}

__host__ cudaError_t CUDARTAPI cudaGraphNodeGetDependencies_v2(
    cudaGraphNode_t node, cudaGraphNode_t *pDependencies,
    cudaGraphEdgeData *edgeData, size_t *pNumDependencies) {
  if (edgeData && pNumDependencies)
    memset(edgeData, 0, *pNumDependencies * sizeof(cudaGraphEdgeData));
  return cudaGraphNodeGetDependencies(node, pDependencies,
                                      pNumDependencies);
}

static cudaError_t get_dependent_nodes(cudaGraphNode_t node,
                                       cudaGraphNode_t *out,
                                       size_t *num_out) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Node *n = as_node(node);
  if (!valid_node(n)) return g_last_cudaError = cudaErrorInvalidValue;
  std::vector<Node *> dependents;
  for (auto &candidate : n->graph->nodes)
    if (std::find(candidate->deps.begin(), candidate->deps.end(), n) !=
        candidate->deps.end())
      dependents.push_back(candidate.get());
  return list_nodes(dependents, out, num_out);
}

__host__ cudaError_t CUDARTAPI cudaGraphNodeGetDependentNodes(
    cudaGraphNode_t node, cudaGraphNode_t *pDependentNodes,
    size_t *pNumDependentNodes) {
  return get_dependent_nodes(node, pDependentNodes, pNumDependentNodes);
}

__host__ cudaError_t CUDARTAPI cudaGraphNodeGetDependentNodes_v2(
    cudaGraphNode_t node, cudaGraphNode_t *pDependentNodes,
    cudaGraphEdgeData *edgeData, size_t *pNumDependentNodes) {
  if (edgeData && pNumDependentNodes)
    memset(edgeData, 0, *pNumDependentNodes * sizeof(cudaGraphEdgeData));
  return get_dependent_nodes(node, pDependentNodes, pNumDependentNodes);
}

static cudaError_t add_dependencies(cudaGraph_t graph,
                                    const cudaGraphNode_t *from,
                                    const cudaGraphNode_t *to,
                                    size_t num_dependencies, bool add) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Graph *g = as_graph(graph);
  if (!valid_graph(g) || (num_dependencies && (!from || !to)))
    return g_last_cudaError = cudaErrorInvalidValue;
  if (g->capturing)
    return fail(kCaptureInvalidated,
                "cannot edit dependencies of a graph being captured into");
  // Validate everything before mutating anything.
  for (size_t i = 0; i < num_dependencies; i++) {
    Node *dep = as_node(from[i]);
    Node *node = as_node(to[i]);
    if (!valid_node(dep) || !valid_node(node) || dep->graph != g ||
        node->graph != g)
      return g_last_cudaError = cudaErrorInvalidValue;
    if (add && would_cycle(dep, node))
      return fail(cudaErrorInvalidValue,
                  "dependency would create a cycle in the graph");
  }
  for (size_t i = 0; i < num_dependencies; i++) {
    Node *dep = as_node(from[i]);
    Node *node = as_node(to[i]);
    auto it = std::find(node->deps.begin(), node->deps.end(), dep);
    if (add && it == node->deps.end()) node->deps.push_back(dep);
    if (!add && it != node->deps.end()) node->deps.erase(it);
  }
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGraphAddDependencies(
    cudaGraph_t graph, const cudaGraphNode_t *from,
    const cudaGraphNode_t *to, size_t numDependencies) {
  return add_dependencies(graph, from, to, numDependencies, true);
}

__host__ cudaError_t CUDARTAPI cudaGraphAddDependencies_v2(
    cudaGraph_t graph, const cudaGraphNode_t *from,
    const cudaGraphNode_t *to, const cudaGraphEdgeData *edgeData,
    size_t numDependencies) {
  (void)edgeData;
  return add_dependencies(graph, from, to, numDependencies, true);
}

__host__ cudaError_t CUDARTAPI cudaGraphRemoveDependencies(
    cudaGraph_t graph, const cudaGraphNode_t *from,
    const cudaGraphNode_t *to, size_t numDependencies) {
  return add_dependencies(graph, from, to, numDependencies, false);
}

__host__ cudaError_t CUDARTAPI cudaGraphRemoveDependencies_v2(
    cudaGraph_t graph, const cudaGraphNode_t *from,
    const cudaGraphNode_t *to, const cudaGraphEdgeData *edgeData,
    size_t numDependencies) {
  (void)edgeData;
  return add_dependencies(graph, from, to, numDependencies, false);
}

__host__ cudaError_t CUDARTAPI cudaGraphDestroyNode(cudaGraphNode_t node) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Node *n = as_node(node);
  if (!valid_node(n)) return g_last_cudaError = cudaErrorInvalidValue;
  Graph *g = n->graph;
  if (g->capturing)
    return fail(kCaptureInvalidated,
                "cannot destroy nodes of a graph being captured into");
  for (auto &candidate : g->nodes) {
    std::vector<Node *> &deps = candidate->deps;
    deps.erase(std::remove(deps.begin(), deps.end(), n), deps.end());
  }
  if (n->child) destroy_graph_locked(n->child);
  for (Graph *body : n->cond_bodies) destroy_graph_locked(body);
  if (n->cond_handle) {
    if (n->cond_handle->node == n) n->cond_handle->node = nullptr;
    release_handle_locked(n->cond_handle);
    n->cond_handle = nullptr;
  }
  g->nodes.erase(std::remove_if(g->nodes.begin(), g->nodes.end(),
                                [&](const std::unique_ptr<Node> &p) {
                                  return p.get() == n;
                                }),
                 g->nodes.end());
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGraphDebugDotPrint(cudaGraph_t graph,
                                                      const char *path,
                                                      unsigned int flags) {
  (void)flags;
  std::lock_guard<std::mutex> guard(registry().lock);
  Graph *g = as_graph(graph);
  if (!valid_graph(g) || !path)
    return g_last_cudaError = cudaErrorInvalidValue;
  FILE *out = fopen(path, "w");
  if (!out) return g_last_cudaError = cudaErrorInvalidValue;
  static const char *type_names[] = {"kernel",   "memcpy",  "memset",
                                     "host",     "graph",   "empty",
                                     "waitEvent", "eventRecord"};
  fprintf(out, "digraph cudaGraph {\n");
  std::unordered_map<Node *, size_t> index;
  for (size_t i = 0; i < g->nodes.size(); i++) {
    Node *node = g->nodes[i].get();
    index[node] = i;
    const char *name = node->type == cudaGraphNodeTypeConditional
                           ? "conditional"
                           : (int)node->type < 8
                                 ? type_names[(int)node->type]
                                 : "unsupported";
    fprintf(out, "  node_%zu [label=\"%zu: %s\"];\n", i, i, name);
  }
  for (auto &node : g->nodes)
    for (Node *dep : node->deps)
      fprintf(out, "  node_%zu -> node_%zu;\n", index[dep],
              index[node.get()]);
  fprintf(out, "}\n");
  fclose(out);
  return g_last_cudaError = cudaSuccess;
}

// ---------------------------------------------------------------------------
// Instantiation / executable graphs
// ---------------------------------------------------------------------------

static cudaError_t instantiate(cudaGraphExec_t *pGraphExec, cudaGraph_t graph,
                               unsigned long long flags,
                               cudaGraphNode_t *err_node_out,
                               cudaGraphInstantiateResult *result_out) {
  if (err_node_out) *err_node_out = nullptr;
  if (result_out) *result_out = cudaGraphInstantiateError;
  if (!pGraphExec) return g_last_cudaError = cudaErrorInvalidValue;
  *pGraphExec = nullptr;
  const unsigned long long known_flags =
      cudaGraphInstantiateFlagAutoFreeOnLaunch |
      cudaGraphInstantiateFlagUpload | cudaGraphInstantiateFlagDeviceLaunch |
      cudaGraphInstantiateFlagUseNodePriority;
  if (flags & ~known_flags)
    return fail(cudaErrorInvalidValue, "unknown graph instantiate flags");
  if (flags & cudaGraphInstantiateFlagDeviceLaunch)
    return fail(kNotSupported,
                "device-launchable graphs are not supported");
  std::lock_guard<std::mutex> guard(registry().lock);
  Graph *source = as_graph(graph);
  if (!valid_graph(source)) return g_last_cudaError = cudaErrorInvalidValue;
  Node *bad = nullptr;
  cudaError_t error = validate_graph(source, &bad);
  if (error != cudaSuccess) {
    if (err_node_out && bad) *err_node_out = as_handle(bad);
    if (result_out)
      *result_out = error == kNotSupported
                        ? cudaGraphInstantiateNodeOperationNotSupported
                        : cudaGraphInstantiateInvalidStructure;
    return fail(error, "graph failed instantiation validation");
  }
  std::vector<ConditionalHandle *> handles;
  collect_handles(source, &handles);
  for (ConditionalHandle *handle : handles)
    if (handle->live_execs > 0)
      return fail(cudaErrorInvalidValue,
                  "only one instantiation of a graph containing "
                  "conditional nodes may exist at a time");
  Exec *exec = new Exec();
  exec->source = source;
  exec->flags = flags;
  exec->cond_handles = handles;
  for (ConditionalHandle *handle : handles) handle->live_execs++;
  exec->graph = clone_graph_locked(source, &exec->source_nodes);
  registry().execs.insert(exec);
  if (result_out) *result_out = cudaGraphInstantiateSuccess;
  *pGraphExec = as_handle(exec);
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGraphInstantiate(
    cudaGraphExec_t *pGraphExec, cudaGraph_t graph,
    unsigned long long flags) {
  return instantiate(pGraphExec, graph, flags, nullptr, nullptr);
}

__host__ cudaError_t CUDARTAPI cudaGraphInstantiateWithFlags(
    cudaGraphExec_t *pGraphExec, cudaGraph_t graph,
    unsigned long long flags) {
  return instantiate(pGraphExec, graph, flags, nullptr, nullptr);
}

__host__ cudaError_t CUDARTAPI cudaGraphInstantiateWithParams(
    cudaGraphExec_t *pGraphExec, cudaGraph_t graph,
    cudaGraphInstantiateParams *instantiateParams) {
  if (!instantiateParams) return g_last_cudaError = cudaErrorInvalidValue;
  cudaError_t error =
      instantiate(pGraphExec, graph, instantiateParams->flags,
                  &instantiateParams->errNode_out,
                  &instantiateParams->result_out);
  // Upload is a no-op here: replay reads the snapshot directly, there is
  // no device-side graph image to populate.
  return error;
}

__host__ cudaError_t CUDARTAPI cudaGraphExecDestroy(
    cudaGraphExec_t graphExec) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Exec *exec = as_exec(graphExec);
  if (!valid_exec(exec)) return g_last_cudaError = cudaErrorInvalidValue;
  registry().execs.erase(exec);
  for (ConditionalHandle *handle : exec->cond_handles)
    if (handle->live_execs > 0) handle->live_execs--;
  destroy_graph_locked(exec->graph);
  delete exec;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGraphExecGetFlags(
    cudaGraphExec_t graphExec, unsigned long long *flags) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Exec *exec = as_exec(graphExec);
  if (!valid_exec(exec) || !flags)
    return g_last_cudaError = cudaErrorInvalidValue;
  *flags = exec->flags;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGraphUpload(cudaGraphExec_t graphExec,
                                               cudaStream_t stream) {
  (void)stream;
  std::lock_guard<std::mutex> guard(registry().lock);
  if (!valid_exec(as_exec(graphExec)))
    return g_last_cudaError = cudaErrorInvalidValue;
  return g_last_cudaError = cudaSuccess;
}

// Resolve a node handle passed to an exec-update API: it may be a node of
// the template the exec was instantiated from, or of the exec's snapshot.
static Node *exec_node_locked(Exec *exec, cudaGraphNode_t node) {
  Node *n = as_node(node);
  if (!n) return nullptr;
  for (size_t i = 0; i < exec->source_nodes.size(); i++)
    if (exec->source_nodes[i] == n) return exec->graph->nodes[i].get();
  if (valid_node(n) && n->graph == exec->graph) return n;
  return nullptr;
}

}  // extern "C"
template <typename Apply>
static cudaError_t exec_set_params(cudaGraphExec_t hGraphExec,
                                   cudaGraphNode_t node,
                                   enum cudaGraphNodeType type, Apply apply) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Exec *exec = as_exec(hGraphExec);
  if (!valid_exec(exec)) return g_last_cudaError = cudaErrorInvalidValue;
  Node *n = exec_node_locked(exec, node);
  if (!n || n->type != type) return g_last_cudaError = cudaErrorInvalidValue;
  return g_last_cudaError = apply(n);
}

extern "C" {
__host__ cudaError_t CUDARTAPI cudaGraphExecKernelNodeSetParams(
    cudaGraphExec_t hGraphExec, cudaGraphNode_t node,
    const struct cudaKernelNodeParams *pNodeParams) {
  return exec_set_params(hGraphExec, node, cudaGraphNodeTypeKernel,
                         [&](Node *n) {
                           return set_kernel_params_locked(n, pNodeParams);
                         });
}

__host__ cudaError_t CUDARTAPI cudaGraphExecMemcpyNodeSetParams(
    cudaGraphExec_t hGraphExec, cudaGraphNode_t node,
    const struct cudaMemcpy3DParms *pNodeParams) {
  return exec_set_params(hGraphExec, node, cudaGraphNodeTypeMemcpy,
                         [&](Node *n) {
                           cudaError_t error =
                               check_memcpy_params(pNodeParams);
                           if (error == cudaSuccess)
                             n->memcpy_params = *pNodeParams;
                           return error;
                         });
}

__host__ cudaError_t CUDARTAPI cudaGraphExecMemcpyNodeSetParams1D(
    cudaGraphExec_t hGraphExec, cudaGraphNode_t node, void *dst,
    const void *src, size_t count, enum cudaMemcpyKind kind) {
  return exec_set_params(hGraphExec, node, cudaGraphNodeTypeMemcpy,
                         [&](Node *n) {
                           make_memcpy_1d(n, dst, src, count, kind);
                           return check_memcpy_params(&n->memcpy_params);
                         });
}

__host__ cudaError_t CUDARTAPI cudaGraphExecMemsetNodeSetParams(
    cudaGraphExec_t hGraphExec, cudaGraphNode_t node,
    const struct cudaMemsetParams *pNodeParams) {
  return exec_set_params(hGraphExec, node, cudaGraphNodeTypeMemset,
                         [&](Node *n) {
                           cudaError_t error =
                               check_memset_params(pNodeParams);
                           if (error == cudaSuccess)
                             n->memset_params = *pNodeParams;
                           return error;
                         });
}

__host__ cudaError_t CUDARTAPI cudaGraphExecHostNodeSetParams(
    cudaGraphExec_t hGraphExec, cudaGraphNode_t node,
    const struct cudaHostNodeParams *pNodeParams) {
  return exec_set_params(hGraphExec, node, cudaGraphNodeTypeHost,
                         [&](Node *n) {
                           if (!pNodeParams || !pNodeParams->fn)
                             return cudaErrorInvalidValue;
                           n->host_params = *pNodeParams;
                           return cudaSuccess;
                         });
}

__host__ cudaError_t CUDARTAPI cudaGraphExecChildGraphNodeSetParams(
    cudaGraphExec_t hGraphExec, cudaGraphNode_t node,
    cudaGraph_t childGraph) {
  return exec_set_params(hGraphExec, node, cudaGraphNodeTypeGraph,
                         [&](Node *n) {
                           Graph *child = as_graph(childGraph);
                           if (!valid_graph(child))
                             return cudaErrorInvalidValue;
                           if (contains_conditional(child))
                             return fail(kNotSupported,
                                         "a graph containing "
                                         "conditional nodes cannot be "
                                         "used in a child-graph node");
                           Graph *clone =
                               clone_graph_locked(child, nullptr);
                           clone->parent = n->graph;
                           if (n->child) destroy_graph_locked(n->child);
                           n->child = clone;
                           return cudaSuccess;
                         });
}

__host__ cudaError_t CUDARTAPI cudaGraphExecNodeSetParams(
    cudaGraphExec_t graphExec, cudaGraphNode_t node,
    struct cudaGraphNodeParams *nodeParams) {
  if (!nodeParams) return g_last_cudaError = cudaErrorInvalidValue;
  return exec_set_params(graphExec, node, nodeParams->type,
                         [&](Node *n) {
                           return set_node_params(n, nodeParams);
                         });
}

__host__ cudaError_t CUDARTAPI cudaGraphNodeSetEnabled(
    cudaGraphExec_t hGraphExec, cudaGraphNode_t hNode,
    unsigned int isEnabled) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Exec *exec = as_exec(hGraphExec);
  if (!valid_exec(exec)) return g_last_cudaError = cudaErrorInvalidValue;
  Node *n = exec_node_locked(exec, hNode);
  if (!n) return g_last_cudaError = cudaErrorInvalidValue;
  n->enabled = isEnabled != 0;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGraphNodeGetEnabled(
    cudaGraphExec_t hGraphExec, cudaGraphNode_t hNode,
    unsigned int *isEnabled) {
  if (!isEnabled) return g_last_cudaError = cudaErrorInvalidValue;
  std::lock_guard<std::mutex> guard(registry().lock);
  Exec *exec = as_exec(hGraphExec);
  if (!valid_exec(exec)) return g_last_cudaError = cudaErrorInvalidValue;
  Node *n = exec_node_locked(exec, hNode);
  if (!n) return g_last_cudaError = cudaErrorInvalidValue;
  *isEnabled = n->enabled ? 1 : 0;
  return g_last_cudaError = cudaSuccess;
}


// Recursive structural comparison for cudaGraphExecUpdate: node types,
// dependency edges by position, conditional kind/body count, and the
// same checks inside child graphs and conditional bodies.  Returns
// cudaSuccess, or the exec-update result describing the mismatch.
static enum cudaGraphExecUpdateResult exec_update_structure_matches(
    Graph *source, Graph *snapshot, Node **error_node) {
  if (source->nodes.size() != snapshot->nodes.size())
    return cudaGraphExecUpdateErrorTopologyChanged;
  std::unordered_map<Node *, size_t> source_index;
  for (size_t i = 0; i < source->nodes.size(); i++)
    source_index[source->nodes[i].get()] = i;
  for (size_t i = 0; i < source->nodes.size(); i++) {
    Node *src = source->nodes[i].get();
    Node *dst = snapshot->nodes[i].get();
    if (src->type != dst->type) {
      *error_node = src;
      return cudaGraphExecUpdateErrorNodeTypeChanged;
    }
    std::vector<size_t> src_deps, dst_deps;
    for (Node *dep : src->deps) src_deps.push_back(source_index[dep]);
    for (Node *dep : dst->deps) {
      size_t dep_index = snapshot->nodes.size();
      for (size_t j = 0; j < snapshot->nodes.size(); j++)
        if (snapshot->nodes[j].get() == dep) dep_index = j;
      dst_deps.push_back(dep_index);
    }
    std::sort(src_deps.begin(), src_deps.end());
    std::sort(dst_deps.begin(), dst_deps.end());
    if (src_deps != dst_deps) {
      *error_node = src;
      return cudaGraphExecUpdateErrorTopologyChanged;
    }
    if (src->type == cudaGraphNodeTypeConditional) {
      if (src->cond_type != dst->cond_type ||
          src->cond_bodies.size() != dst->cond_bodies.size()) {
        *error_node = src;
        return cudaGraphExecUpdateErrorParametersChanged;
      }
      for (size_t b = 0; b < src->cond_bodies.size(); b++) {
        enum cudaGraphExecUpdateResult result =
            exec_update_structure_matches(src->cond_bodies[b],
                                          dst->cond_bodies[b], error_node);
        if (result != cudaGraphExecUpdateSuccess) return result;
      }
    }
    if (src->type == cudaGraphNodeTypeGraph) {
      if (!src->child || !dst->child) {
        *error_node = src;
        return cudaGraphExecUpdateErrorTopologyChanged;
      }
      enum cudaGraphExecUpdateResult result =
          exec_update_structure_matches(src->child, dst->child, error_node);
      if (result != cudaGraphExecUpdateSuccess) return result;
    }
  }
  return cudaGraphExecUpdateSuccess;
}

// After cloning the update source, rebind its conditional nodes to the
// executable graph's existing handle objects: handle identity (and the
// value kernel arguments carry) must not change across an update, only
// the default value and flags are copied over.  Kernel arguments that
// are exactly one handle value are rewritten to the exec's handle.
static void exec_update_rebind_handles(
    Graph *clone, Graph *snapshot,
    std::vector<std::pair<ConditionalHandle *, ConditionalHandle *>>
        *mapping) {
  for (size_t i = 0; i < clone->nodes.size(); i++) {
    Node *node = clone->nodes[i].get();
    Node *old = snapshot->nodes[i].get();
    if (node->type == cudaGraphNodeTypeConditional && node->cond_handle &&
        old->cond_handle && node->cond_handle != old->cond_handle) {
      mapping->push_back({node->cond_handle, old->cond_handle});
      old->cond_handle->default_value = node->cond_handle->default_value;
      old->cond_handle->flags = node->cond_handle->flags;
      release_handle_locked(node->cond_handle);
      node->cond_handle = old->cond_handle;
      retain_handle_locked(node->cond_handle);
    } else if (node->type == cudaGraphNodeTypeConditional &&
               node->cond_handle && old->cond_handle) {
      old->cond_handle->default_value = node->cond_handle->default_value;
      old->cond_handle->flags = node->cond_handle->flags;
    }
    if (node->child && old->child)
      exec_update_rebind_handles(node->child, old->child, mapping);
    for (size_t b = 0; b < node->cond_bodies.size() &&
                        b < old->cond_bodies.size();
         b++)
      exec_update_rebind_handles(node->cond_bodies[b],
                                 old->cond_bodies[b], mapping);
  }
}

static void exec_update_rewrite_handle_args(
    Graph *graph,
    const std::vector<std::pair<ConditionalHandle *,
                                ConditionalHandle *>> &mapping) {
  if (mapping.empty()) return;
  for (auto &node : graph->nodes) {
    for (auto &arg : node->args) {
      if (arg.bytes.size() != sizeof(cudaGraphConditionalHandle))
        continue;
      cudaGraphConditionalHandle value;
      memcpy(&value, arg.bytes.data(), sizeof(value));
      for (auto &pair : mapping)
        if (value == as_handle_value(pair.first)) {
          value = as_handle_value(pair.second);
          memcpy(arg.bytes.data(), &value, sizeof(value));
        }
    }
    if (node->child) exec_update_rewrite_handle_args(node->child, mapping);
    for (Graph *body : node->cond_bodies)
      exec_update_rewrite_handle_args(body, mapping);
  }
}

// Whole-graph update: topology (node count, types, dependency edges by
// position) must match, recursively through child graphs and
// conditional bodies; parameters are then copied node by node.
// Conditional node parameters themselves cannot change, but body node
// parameters and handle defaults/flags update.  Any mismatch leaves
// the executable graph untouched and reports why.
__host__ cudaError_t CUDARTAPI cudaGraphExecUpdate(
    cudaGraphExec_t hGraphExec, cudaGraph_t hGraph,
    cudaGraphExecUpdateResultInfo *resultInfo) {
  if (resultInfo) {
    resultInfo->result = cudaGraphExecUpdateError;
    resultInfo->errorNode = nullptr;
    resultInfo->errorFromNode = nullptr;
  }
  std::lock_guard<std::mutex> guard(registry().lock);
  Exec *exec = as_exec(hGraphExec);
  Graph *source = as_graph(hGraph);
  if (!valid_exec(exec) || !valid_graph(source))
    return g_last_cudaError = cudaErrorInvalidValue;
  auto reject = [&](enum cudaGraphExecUpdateResult result, Node *node,
                    Node *from) {
    if (resultInfo) {
      resultInfo->result = result;
      resultInfo->errorNode = node ? as_handle(node) : nullptr;
      resultInfo->errorFromNode = from ? as_handle(from) : nullptr;
    }
    return fail(kGraphExecUpdateFailure,
                "cudaGraphExecUpdate topology/parameters do not match "
                "the instantiated graph");
  };
  Graph *snapshot = exec->graph;
  Node *structure_error_node = nullptr;
  enum cudaGraphExecUpdateResult structure_result =
      exec_update_structure_matches(source, snapshot,
                                    &structure_error_node);
  if (structure_result != cudaGraphExecUpdateSuccess)
    return reject(structure_result, structure_error_node, nullptr);
  Node *bad = nullptr;
  cudaError_t error = validate_graph(source, &bad);
  if (error != cudaSuccess)
    return reject(cudaGraphExecUpdateErrorNotSupported, bad, nullptr);
  // Copy parameters into a fresh clone first so a failure cannot leave
  // the executable graph half-updated, then swap snapshots.
  std::vector<Node *> new_source_nodes;
  Graph *clone = clone_graph_locked(source, &new_source_nodes);
  {
    std::vector<std::pair<ConditionalHandle *, ConditionalHandle *>>
        mapping;
    exec_update_rebind_handles(clone, snapshot, &mapping);
    exec_update_rewrite_handle_args(clone, mapping);
  }
  // Preserve per-node enabled state from the executable graph.
  for (size_t i = 0; i < clone->nodes.size(); i++)
    clone->nodes[i]->enabled = snapshot->nodes[i]->enabled;
  destroy_graph_locked(snapshot);
  exec->graph = clone;
  exec->source = source;
  exec->source_nodes = new_source_nodes;
  if (resultInfo) resultInfo->result = cudaGraphExecUpdateSuccess;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGraphLaunch(cudaGraphExec_t graphExec,
                                               cudaStream_t stream) {
  Exec *exec;
  Graph *snapshot;
  {
    std::lock_guard<std::mutex> guard(registry().lock);
    exec = as_exec(graphExec);
    if (!valid_exec(exec)) return g_last_cudaError = cudaErrorInvalidValue;
    snapshot = exec->graph;
  }
  // Launching a graph into a capturing stream captures it as a child
  // graph node, as in CUDA.
  CaptureSession *session = nullptr;
  cudaError_t error = capture_gate(stream, "cudaGraphLaunch", &session);
  if (error != cudaSuccess) return g_last_cudaError = error;
  if (session) {
    if (contains_conditional(snapshot))
      return fail(kNotSupported,
                  "a graph containing conditional nodes cannot be "
                  "launched into a capture (child-graph node)");
    std::lock_guard<std::mutex> guard(registry().lock);
    Node *node = add_node_locked(session->graph, cudaGraphNodeTypeGraph,
                                 {});
    node->child = clone_graph_locked(snapshot, nullptr);
    node->child->parent = session->graph;
    capture_advance_locked(session, stream, node);
    return g_last_cudaError = cudaSuccess;
  }
  // Seed condition cells from handle defaults at the beginning of each
  // graph execution (cudaGraphCondAssignDefault handles only; other
  // handles keep whatever device code last wrote).
  {
    std::vector<ConditionalHandle *> handles;
    collect_handles(snapshot, &handles);
    for (ConditionalHandle *handle : handles)
      if (handle->flags & cudaGraphCondAssignDefault)
        handle->value_cell.store(handle->default_value,
                                 std::memory_order_release);
  }
  error = replay_graph(snapshot, stream);
  if (error != cudaSuccess) return g_last_cudaError = error;
  return g_last_cudaError = cudaSuccess;
}

// ---------------------------------------------------------------------------
// User objects
// ---------------------------------------------------------------------------

__host__ cudaError_t CUDARTAPI cudaUserObjectCreate(
    cudaUserObject_t *object_out, void *ptr, cudaHostFn_t destroy,
    unsigned int initialRefcount, unsigned int flags) {
  if (!object_out || initialRefcount == 0 ||
      (flags & ~cudaUserObjectNoDestructorSync))
    return g_last_cudaError = cudaErrorInvalidValue;
  std::lock_guard<std::mutex> guard(registry().lock);
  UserObject *object = new UserObject();
  object->ptr = ptr;
  object->destroy = destroy;
  object->refcount = initialRefcount;
  object->flags = flags;
  registry().user_objects.insert(object);
  *object_out = reinterpret_cast<cudaUserObject_t>(object);
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaUserObjectRetain(
    cudaUserObject_t object, unsigned int count) {
  std::lock_guard<std::mutex> guard(registry().lock);
  UserObject *o = reinterpret_cast<UserObject *>(object);
  if (!o || !registry().user_objects.count(o))
    return g_last_cudaError = cudaErrorInvalidValue;
  o->refcount += count;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaUserObjectRelease(
    cudaUserObject_t object, unsigned int count) {
  std::lock_guard<std::mutex> guard(registry().lock);
  UserObject *o = reinterpret_cast<UserObject *>(object);
  if (!o || !registry().user_objects.count(o) || count > o->refcount)
    return g_last_cudaError = cudaErrorInvalidValue;
  release_user_object_locked(o, count);
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGraphRetainUserObject(
    cudaGraph_t graph, cudaUserObject_t object, unsigned int count,
    unsigned int flags) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Graph *g = as_graph(graph);
  UserObject *o = reinterpret_cast<UserObject *>(object);
  if (!valid_graph(g) || !o || !registry().user_objects.count(o))
    return g_last_cudaError = cudaErrorInvalidValue;
  g->user_objects[o] += count;
  if (!(flags & cudaGraphUserObjectMove)) o->refcount += count;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGraphReleaseUserObject(
    cudaGraph_t graph, cudaUserObject_t object, unsigned int count) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Graph *g = as_graph(graph);
  UserObject *o = reinterpret_cast<UserObject *>(object);
  if (!valid_graph(g) || !o || !g->user_objects.count(o))
    return g_last_cudaError = cudaErrorInvalidValue;
  unsigned held = g->user_objects[o];
  unsigned released = std::min(held, count);
  if (released == held)
    g->user_objects.erase(o);
  else
    g->user_objects[o] = held - released;
  release_user_object_locked(o, released);
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGraphConditionalHandleCreate(
    cudaGraphConditionalHandle *pHandle_out, cudaGraph_t graph,
    unsigned int defaultLaunchValue, unsigned int flags) {
  if (!pHandle_out) return g_last_cudaError = cudaErrorInvalidValue;
  *pHandle_out = 0;
  if (flags & ~cudaGraphCondAssignDefault)
    return fail(cudaErrorInvalidValue,
                "unknown conditional handle flags");
  std::lock_guard<std::mutex> guard(registry().lock);
  Graph *g = as_graph(graph);
  if (!valid_graph(g)) return g_last_cudaError = cudaErrorInvalidValue;
  if (g->capturing)
    return fail(kCaptureInvalidated,
                "cannot create a conditional handle on a graph being "
                "captured into");
  ConditionalHandle *handle = new ConditionalHandle();
  handle->default_value = defaultLaunchValue;
  handle->flags = flags;
  handle->owner = g;
  handle->refcount = 1;  // held by the creating graph
  handle->value_cell.store(defaultLaunchValue,
                           std::memory_order_release);
  registry().conditional_handles.insert(handle);
  g->conditional_handles.push_back(handle);
  flash_graph_conditional_register(as_handle_value(handle),
                                   &handle->value_cell);
  *pHandle_out = as_handle_value(handle);
  return g_last_cudaError = cudaSuccess;
}


// Event-record / event-wait node event accessors.
static cudaError_t event_node_get_event(cudaGraphNode_t node,
                                        enum cudaGraphNodeType type,
                                        cudaEvent_t *event_out) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Node *n = as_node(node);
  if (!valid_node(n) || !event_out || n->type != type)
    return g_last_cudaError = cudaErrorInvalidValue;
  *event_out = n->event;
  return g_last_cudaError = cudaSuccess;
}
static cudaError_t event_node_set_event(cudaGraphNode_t node,
                                        enum cudaGraphNodeType type,
                                        cudaEvent_t event) {
  std::lock_guard<std::mutex> guard(registry().lock);
  Node *n = as_node(node);
  if (!valid_node(n) || n->type != type || !event || !get_event(event))
    return g_last_cudaError = cudaErrorInvalidValue;
  n->event = event;
  return g_last_cudaError = cudaSuccess;
}
__host__ cudaError_t CUDARTAPI cudaGraphEventRecordNodeGetEvent(
    cudaGraphNode_t node, cudaEvent_t *event_out) {
  return event_node_get_event(node, cudaGraphNodeTypeEventRecord, event_out);
}
__host__ cudaError_t CUDARTAPI cudaGraphEventRecordNodeSetEvent(
    cudaGraphNode_t node, cudaEvent_t event) {
  return event_node_set_event(node, cudaGraphNodeTypeEventRecord, event);
}
__host__ cudaError_t CUDARTAPI cudaGraphEventWaitNodeGetEvent(
    cudaGraphNode_t node, cudaEvent_t *event_out) {
  return event_node_get_event(node, cudaGraphNodeTypeWaitEvent, event_out);
}
__host__ cudaError_t CUDARTAPI cudaGraphEventWaitNodeSetEvent(
    cudaGraphNode_t node, cudaEvent_t event) {
  return event_node_set_event(node, cudaGraphNodeTypeWaitEvent, event);
}
__host__ cudaError_t CUDARTAPI cudaGraphExecEventRecordNodeSetEvent(
    cudaGraphExec_t hGraphExec, cudaGraphNode_t node, cudaEvent_t event) {
  return exec_set_params(hGraphExec, node, cudaGraphNodeTypeEventRecord,
                         [&](Node *n) {
                           if (!event || !get_event(event))
                             return cudaErrorInvalidValue;
                           n->event = event;
                           return cudaSuccess;
                         });
}
__host__ cudaError_t CUDARTAPI cudaGraphExecEventWaitNodeSetEvent(
    cudaGraphExec_t hGraphExec, cudaGraphNode_t node, cudaEvent_t event) {
  return exec_set_params(hGraphExec, node, cudaGraphNodeTypeWaitEvent,
                         [&](Node *n) {
                           if (!event || !get_event(event))
                             return cudaErrorInvalidValue;
                           n->event = event;
                           return cudaSuccess;
                         });
}

__host__ cudaError_t CUDARTAPI cudaDeviceGraphMemTrim(int device) {
  (void)device;  // no separately reserved graph memory to trim
  return g_last_cudaError = cudaSuccess;
}

// ---------------------------------------------------------------------------
// Unsupported node kinds: fail closed with a clear error, never abort.
// ---------------------------------------------------------------------------

#define GRAPH_UNSUPPORTED(Name, Signature, Args)                            \
  __host__ cudaError_t CUDARTAPI Name Signature {                           \
    return fail(kNotSupported, #Name " is not supported by FlashGPU-Sim");  \
  }

GRAPH_UNSUPPORTED(cudaGraphAddExternalSemaphoresSignalNode,
                  (cudaGraphNode_t *, cudaGraph_t, const cudaGraphNode_t *,
                   size_t,
                   const struct cudaExternalSemaphoreSignalNodeParams *),
                  )
GRAPH_UNSUPPORTED(cudaGraphExternalSemaphoresSignalNodeGetParams,
                  (cudaGraphNode_t,
                   struct cudaExternalSemaphoreSignalNodeParams *),
                  )
GRAPH_UNSUPPORTED(cudaGraphExternalSemaphoresSignalNodeSetParams,
                  (cudaGraphNode_t,
                   const struct cudaExternalSemaphoreSignalNodeParams *),
                  )
GRAPH_UNSUPPORTED(cudaGraphAddExternalSemaphoresWaitNode,
                  (cudaGraphNode_t *, cudaGraph_t, const cudaGraphNode_t *,
                   size_t,
                   const struct cudaExternalSemaphoreWaitNodeParams *),
                  )
GRAPH_UNSUPPORTED(cudaGraphExternalSemaphoresWaitNodeGetParams,
                  (cudaGraphNode_t,
                   struct cudaExternalSemaphoreWaitNodeParams *),
                  )
GRAPH_UNSUPPORTED(cudaGraphExternalSemaphoresWaitNodeSetParams,
                  (cudaGraphNode_t,
                   const struct cudaExternalSemaphoreWaitNodeParams *),
                  )
GRAPH_UNSUPPORTED(cudaGraphExecExternalSemaphoresSignalNodeSetParams,
                  (cudaGraphExec_t, cudaGraphNode_t,
                   const struct cudaExternalSemaphoreSignalNodeParams *),
                  )
GRAPH_UNSUPPORTED(cudaGraphExecExternalSemaphoresWaitNodeSetParams,
                  (cudaGraphExec_t, cudaGraphNode_t,
                   const struct cudaExternalSemaphoreWaitNodeParams *),
                  )
GRAPH_UNSUPPORTED(cudaGraphAddMemAllocNode,
                  (cudaGraphNode_t *, cudaGraph_t, const cudaGraphNode_t *,
                   size_t, struct cudaMemAllocNodeParams *),
                  )
GRAPH_UNSUPPORTED(cudaGraphMemAllocNodeGetParams,
                  (cudaGraphNode_t, struct cudaMemAllocNodeParams *), )
GRAPH_UNSUPPORTED(cudaGraphAddMemFreeNode,
                  (cudaGraphNode_t *, cudaGraph_t, const cudaGraphNode_t *,
                   size_t, void *),
                  )
GRAPH_UNSUPPORTED(cudaGraphMemFreeNodeGetParams,
                  (cudaGraphNode_t, void *), )
#undef GRAPH_UNSUPPORTED

__host__ cudaError_t CUDARTAPI cudaDeviceGetGraphMemAttribute(
    int device, enum cudaGraphMemAttributeType attr, void *value) {
  (void)device;
  (void)attr;
  if (!value) return g_last_cudaError = cudaErrorInvalidValue;
  *(unsigned long long *)value = 0;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaDeviceSetGraphMemAttribute(
    int device, enum cudaGraphMemAttributeType attr, void *value) {
  (void)device;
  (void)attr;
  if (!value) return g_last_cudaError = cudaErrorInvalidValue;
  return g_last_cudaError = cudaSuccess;
}

// 3D / 2D async copies and memsets, capturable as single graph nodes.
__host__ cudaError_t CUDARTAPI cudaMemcpy3DAsync(
    const struct cudaMemcpy3DParms *p, cudaStream_t stream) {
  if (p && (p->srcArray || p->dstArray)) {
    // Array operands execute through the array-capable synchronous copy;
    // capturing them as graph nodes is not supported.
    CaptureSession *array_session = nullptr;
    cudaError_t gate_error =
        capture_gate(stream, "cudaMemcpy3DAsync", &array_session);
    if (gate_error != cudaSuccess) return g_last_cudaError = gate_error;
    if (array_session)
      return g_last_cudaError = fail(
          kNotSupported,
          "memcpy graph nodes involving CUDA arrays are not supported");
    return cudaMemcpy3D(p);
  }
  cudaError_t error = check_memcpy_params(p);
  if (error != cudaSuccess) return g_last_cudaError = error;
  CaptureSession *session = nullptr;
  error = capture_gate(stream, "cudaMemcpy3DAsync", &session);
  if (error != cudaSuccess) return g_last_cudaError = error;
  if (session) {
    std::lock_guard<std::mutex> guard(registry().lock);
    Node *node =
        add_node_locked(session->graph, cudaGraphNodeTypeMemcpy, {});
    node->memcpy_params = *p;
    capture_advance_locked(session, stream, node);
    return g_last_cudaError = cudaSuccess;
  }
  // Uncaptured: replay the same row decomposition a graph launch uses.
  Node node;
  node.type = cudaGraphNodeTypeMemcpy;
  node.memcpy_params = *p;
  ReplayGuard guard;
  return g_last_cudaError = replay_node(&node, stream);
}

__host__ cudaError_t CUDARTAPI cudaMemset2DAsync(void *devPtr, size_t pitch,
                                                 int value, size_t width,
                                                 size_t height,
                                                 cudaStream_t stream) {
  CaptureSession *session = nullptr;
  cudaError_t error = capture_gate(stream, "cudaMemset2DAsync", &session);
  if (error != cudaSuccess) return g_last_cudaError = error;
  if (session) {
    std::lock_guard<std::mutex> guard(registry().lock);
    Node *node =
        add_node_locked(session->graph, cudaGraphNodeTypeMemset, {});
    node->memset_params.dst = devPtr;
    node->memset_params.pitch = pitch;
    node->memset_params.value = (unsigned int)(value & 0xff);
    node->memset_params.elementSize = 1;
    node->memset_params.width = width;
    node->memset_params.height = height;
    capture_advance_locked(session, stream, node);
    return g_last_cudaError = cudaSuccess;
  }
  Node node;
  node.type = cudaGraphNodeTypeMemset;
  node.memset_params.dst = devPtr;
  node.memset_params.pitch = pitch;
  node.memset_params.value = (unsigned int)(value & 0xff);
  node.memset_params.elementSize = 1;
  node.memset_params.width = width;
  node.memset_params.height = height;
  return g_last_cudaError = replay_node(&node, stream);
}

__host__ cudaError_t CUDARTAPI cudaMemset3DAsync(
    struct cudaPitchedPtr pitchedDevPtr, int value,
    struct cudaExtent extent, cudaStream_t stream) {
  // One memset node per slice; each is stream-ordered / captured in turn.
  for (size_t z = 0; z < extent.depth; z++) {
    char *slice = (char *)pitchedDevPtr.ptr +
                  z * pitchedDevPtr.pitch * pitchedDevPtr.ysize;
    cudaError_t error = cudaMemset2DAsync(slice, pitchedDevPtr.pitch, value,
                                          extent.width, extent.height,
                                          stream);
    if (error != cudaSuccess) return error;
  }
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMemcpyPeer(void *dst, int dstDevice,
                                              const void *src, int srcDevice,
                                              size_t count) {
  if (dstDevice != srcDevice)
    return fail(kNotSupported,
                "cudaMemcpyPeer across devices is not supported "
                "(single simulated device)");
  cudaError_t error = capture_unsafe_gate("cudaMemcpyPeer");
  if (error != cudaSuccess) return g_last_cudaError = error;
  return cudaMemcpyAsyncInternal(dst, src, count, cudaMemcpyDeviceToDevice,
                                 nullptr, nullptr);
}

// ---------------------------------------------------------------------------
// Driver-API CUDA Graphs (cuGraph*, cuStream*Capture, cuUserObject*).
//
// The driver and runtime graph APIs describe the same objects, so this
// layer is a translation shim over the runtime graph machinery above:
// CUgraph/CUgraphNode/CUgraphExec/CUstream/CUevent handles are the very
// same pointers the runtime layer mints (a graph captured through
// cuStreamBeginCapture can be instantiated through cudaGraphInstantiate
// and vice versa), kernel-node CUfunction values are the kernel-name
// pointers the rest of the driver shim already uses, and node parameters
// are converted field by field (CUDA_KERNEL_NODE_PARAMS,
// CUDA_MEMCPY3D, CUDA_MEMSET_NODE_PARAMS, CUDA_HOST_NODE_PARAMS, the
// unified CUgraphNodeParams union).  cudaError_t and CUresult share
// numeric values for every code this layer can produce (including the
// 801/900-series graph and capture codes), so errors pass through
// unchanged.
//
// Node kinds the runtime layer does not model -- external-semaphore,
// graph memory alloc/free, and batch memory-op nodes -- fail closed
// with CUDA_ERROR_NOT_SUPPORTED naming the entry point, exactly like
// their runtime counterparts, instead of aborting or silently
// succeeding.  Non-zero CUgraphEdgeData ports (programmatic /
// launch-order dependencies) likewise fail closed: replay is
// stream-ordered, so honouring a partial-completion port is not
// possible and ignoring it would mis-order work.
//
// Types newer than the vendored driver header are spelled with
// ABI-compatible local definitions (layouts match the public CUDA
// driver header); only the exported symbol names and the bytes the
// caller passes/reads are part of the ABI.
// ---------------------------------------------------------------------------

}  // extern "C"

namespace flash_driver_graph {

// ABI layouts (public CUDA driver header).
struct EdgeData {
  unsigned char from_port;
  unsigned char to_port;
  unsigned char reserved[6];
};
struct KernelNodeParamsV2 {
  CUfunction func;
  unsigned int gridDimX, gridDimY, gridDimZ;
  unsigned int blockDimX, blockDimY, blockDimZ;
  unsigned int sharedMemBytes;
  void **kernelParams;
  void **extra;
  void *kern;  // CUkernel
  CUcontext ctx;
};
struct MemcpyNodeParams {
  int flags;
  int reserved;
  CUcontext copyCtx;
  CUDA_MEMCPY3D copyParams;
};
struct MemsetNodeParamsV2 {
  CUdeviceptr dst;
  size_t pitch;
  unsigned int value;
  unsigned int elementSize;
  size_t width;
  size_t height;
  CUcontext ctx;
};
struct ChildGraphNodeParams {
  CUgraph graph;
  int ownership;  // 0 = clone, 1 = move
};
struct EventNodeParams {
  CUevent event;
};
struct ConditionalNodeParams {
  unsigned long long handle;
  int type;  // CUgraphConditionalNodeType: if=0, while=1, switch=2
  unsigned int size;
  CUgraph *phGraph_out;
  CUcontext ctx;
};
// Parameter blocks for node kinds that fail closed; never read beyond
// a null check, so an opaque block of the right order of size suffices.
struct OpaqueNodeParams {
  unsigned long long words[32];
};
struct GraphNodeParams {
  int type;  // CUgraphNodeType
  int reserved0[3];
  union {
    long long reserved1[29];
    KernelNodeParamsV2 kernel;
    MemcpyNodeParams memcpy;
    MemsetNodeParamsV2 memset;
    CUDA_HOST_NODE_PARAMS host;
    ChildGraphNodeParams graph;
    EventNodeParams eventWait;
    EventNodeParams eventRecord;
    OpaqueNodeParams extSemSignal;
    OpaqueNodeParams extSemWait;
    OpaqueNodeParams alloc;
    CUdeviceptr free_dptr;
    OpaqueNodeParams memOp;
    ConditionalNodeParams conditional;
  };
  long long reserved2;
};
struct InstantiateParams {
  unsigned long long flags;
  CUstream hUploadStream;
  CUgraphNode hErrNode_out;
  int result_out;  // CUgraphInstantiateResult
};
struct ExecUpdateResultInfo {
  int result;  // CUgraphExecUpdateResult
  CUgraphNode errorNode;
  CUgraphNode errorFromNode;
};

inline CUresult map_error(cudaError_t error) {
  return static_cast<CUresult>(static_cast<int>(error));
}
inline cudaGraph_t rt_graph(CUgraph graph) {
  return reinterpret_cast<cudaGraph_t>(graph);
}
inline CUgraph drv_graph(cudaGraph_t graph) {
  return reinterpret_cast<CUgraph>(graph);
}
inline cudaGraphNode_t rt_node(CUgraphNode node) {
  return reinterpret_cast<cudaGraphNode_t>(node);
}
inline CUgraphNode drv_node(cudaGraphNode_t node) {
  return reinterpret_cast<CUgraphNode>(node);
}
inline cudaGraphExec_t rt_exec(CUgraphExec exec) {
  return reinterpret_cast<cudaGraphExec_t>(exec);
}
inline cudaStream_t rt_stream(CUstream stream) {
  return reinterpret_cast<cudaStream_t>(stream);
}
inline cudaEvent_t rt_event(CUevent event) {
  return reinterpret_cast<cudaEvent_t>(event);
}

// Dependency lists are pointer-identical; only the element type differs.
inline const cudaGraphNode_t *rt_deps(const CUgraphNode *deps) {
  return reinterpret_cast<const cudaGraphNode_t *>(deps);
}

// Reject non-default edge ports (see header note).  A null edgeData
// means default ports throughout.
inline CUresult check_edge_data(const EdgeData *edge_data, size_t count,
                                const char *what) {
  if (!edge_data) return CUDA_SUCCESS;
  for (size_t i = 0; i < count; i++)
    if (edge_data[i].from_port != 0 || edge_data[i].to_port != 0)
      return map_error(fail(kNotSupported, what));
  return CUDA_SUCCESS;
}

inline CUresult not_supported(const char *what) {
  return map_error(fail(kNotSupported, what));
}

// Context arguments: the simulator has one context; accept null (the
// common spelling in node params) or that context, reject others.
inline CUresult check_ctx(CUcontext ctx, const char *what) {
  if (!ctx) return CUDA_SUCCESS;
  if (ctx == GPGPUSim_Context(GPGPU_Context())) return CUDA_SUCCESS;
  return map_error(fail(cudaErrorInvalidValue, what));
}

inline cudaKernelNodeParams to_rt_kernel(const CUDA_KERNEL_NODE_PARAMS *p) {
  cudaKernelNodeParams out{};
  out.func = reinterpret_cast<void *>(p->func);
  out.gridDim = dim3(p->gridDimX, p->gridDimY, p->gridDimZ);
  out.blockDim = dim3(p->blockDimX, p->blockDimY, p->blockDimZ);
  out.sharedMemBytes = p->sharedMemBytes;
  out.kernelParams = p->kernelParams;
  out.extra = p->extra;
  return out;
}
inline cudaKernelNodeParams to_rt_kernel_v2(const KernelNodeParamsV2 *p) {
  cudaKernelNodeParams out{};
  // CUkernel values carry the same kernel-name pointer as CUfunction
  // in this shim; prefer func, fall back to kern.
  out.func = p->func ? reinterpret_cast<void *>(p->func) : p->kern;
  out.gridDim = dim3(p->gridDimX, p->gridDimY, p->gridDimZ);
  out.blockDim = dim3(p->blockDimX, p->blockDimY, p->blockDimZ);
  out.sharedMemBytes = p->sharedMemBytes;
  out.kernelParams = p->kernelParams;
  out.extra = p->extra;
  return out;
}
inline void from_rt_kernel(const cudaKernelNodeParams &in,
                           CUDA_KERNEL_NODE_PARAMS *out) {
  out->func = reinterpret_cast<CUfunction>(in.func);
  out->gridDimX = in.gridDim.x;
  out->gridDimY = in.gridDim.y;
  out->gridDimZ = in.gridDim.z;
  out->blockDimX = in.blockDim.x;
  out->blockDimY = in.blockDim.y;
  out->blockDimZ = in.blockDim.z;
  out->sharedMemBytes = in.sharedMemBytes;
  out->kernelParams = in.kernelParams;
  out->extra = in.extra;
}
inline void from_rt_kernel_v2(const cudaKernelNodeParams &in,
                              KernelNodeParamsV2 *out) {
  CUDA_KERNEL_NODE_PARAMS base{};
  from_rt_kernel(in, &base);
  out->func = base.func;
  out->gridDimX = base.gridDimX;
  out->gridDimY = base.gridDimY;
  out->gridDimZ = base.gridDimZ;
  out->blockDimX = base.blockDimX;
  out->blockDimY = base.blockDimY;
  out->blockDimZ = base.blockDimZ;
  out->sharedMemBytes = base.sharedMemBytes;
  out->kernelParams = base.kernelParams;
  out->extra = base.extra;
  out->kern = in.func;
  out->ctx = GPGPUSim_Context(GPGPU_Context());
}

// CUDA_MEMCPY3D -> cudaMemcpy3DParms.  Array operands are carried
// through so the runtime layer rejects them by name; unified memory
// resolves by pointer range in the runtime layer (cudaMemcpyDefault).
inline CUresult to_rt_memcpy(const CUDA_MEMCPY3D *in,
                             cudaMemcpy3DParms *out) {
  if (!in || !out) return CUDA_ERROR_INVALID_VALUE;
  if (in->reserved0 || in->reserved1) return CUDA_ERROR_INVALID_VALUE;
  *out = {};
  auto side = [](CUmemorytype type, const void *host, CUdeviceptr device,
                 CUarray array, size_t pitch, size_t height, size_t x,
                 size_t y, size_t z, cudaArray_t *array_out, cudaPos *pos,
                 cudaPitchedPtr *ptr) -> bool {
    pos->x = x;
    pos->y = y;
    pos->z = z;
    ptr->pitch = pitch;
    ptr->xsize = 0;
    ptr->ysize = height;
    switch (type) {
      case CU_MEMORYTYPE_HOST:
        ptr->ptr = const_cast<void *>(host);
        return true;
      case CU_MEMORYTYPE_DEVICE:
      case CU_MEMORYTYPE_UNIFIED:
        ptr->ptr = reinterpret_cast<void *>(static_cast<size_t>(device));
        return true;
      case CU_MEMORYTYPE_ARRAY:
        *array_out = reinterpret_cast<cudaArray_t>(array);
        ptr->ptr = nullptr;
        return true;
      default:
        return false;
    }
  };
  if (!side(in->srcMemoryType, in->srcHost, in->srcDevice, in->srcArray,
            in->srcPitch, in->srcHeight, in->srcXInBytes, in->srcY,
            in->srcZ, &out->srcArray, &out->srcPos, &out->srcPtr) ||
      !side(in->dstMemoryType, in->dstHost, in->dstDevice, in->dstArray,
            in->dstPitch, in->dstHeight, in->dstXInBytes, in->dstY,
            in->dstZ, &out->dstArray, &out->dstPos, &out->dstPtr))
    return CUDA_ERROR_INVALID_VALUE;
  out->srcPtr.xsize = in->WidthInBytes;
  out->dstPtr.xsize = in->WidthInBytes;
  out->extent.width = in->WidthInBytes;
  out->extent.height = in->Height;
  out->extent.depth = in->Depth;
  const bool src_host = in->srcMemoryType == CU_MEMORYTYPE_HOST;
  const bool dst_host = in->dstMemoryType == CU_MEMORYTYPE_HOST;
  const bool unified = in->srcMemoryType == CU_MEMORYTYPE_UNIFIED ||
                       in->dstMemoryType == CU_MEMORYTYPE_UNIFIED;
  out->kind = unified ? cudaMemcpyDefault
              : src_host && !dst_host ? cudaMemcpyHostToDevice
              : dst_host && !src_host ? cudaMemcpyDeviceToHost
                                      : cudaMemcpyDeviceToDevice;
  return CUDA_SUCCESS;
}

// cudaMemcpy3DParms -> CUDA_MEMCPY3D (for node GetParams).  Memory
// types are recovered from the copy kind; a Default-kind node (from
// unified operands) reports device operands, matching where replay
// resolved them.
inline void from_rt_memcpy(const cudaMemcpy3DParms &in, CUDA_MEMCPY3D *out) {
  *out = {};
  const bool src_host = in.kind == cudaMemcpyHostToDevice ||
                        in.kind == cudaMemcpyHostToHost;
  const bool dst_host = in.kind == cudaMemcpyDeviceToHost ||
                        in.kind == cudaMemcpyHostToHost;
  out->srcXInBytes = in.srcPos.x;
  out->srcY = in.srcPos.y;
  out->srcZ = in.srcPos.z;
  out->srcMemoryType = in.srcArray ? CU_MEMORYTYPE_ARRAY
                       : src_host  ? CU_MEMORYTYPE_HOST
                                   : CU_MEMORYTYPE_DEVICE;
  out->srcHost = src_host ? in.srcPtr.ptr : nullptr;
  out->srcDevice = src_host
                       ? 0
                       : static_cast<CUdeviceptr>(
                             reinterpret_cast<size_t>(in.srcPtr.ptr));
  out->srcArray = reinterpret_cast<CUarray>(in.srcArray);
  out->srcPitch = in.srcPtr.pitch;
  out->srcHeight = in.srcPtr.ysize;
  out->dstXInBytes = in.dstPos.x;
  out->dstY = in.dstPos.y;
  out->dstZ = in.dstPos.z;
  out->dstMemoryType = in.dstArray ? CU_MEMORYTYPE_ARRAY
                       : dst_host  ? CU_MEMORYTYPE_HOST
                                   : CU_MEMORYTYPE_DEVICE;
  out->dstHost = dst_host ? in.dstPtr.ptr : nullptr;
  out->dstDevice = dst_host
                       ? 0
                       : static_cast<CUdeviceptr>(
                             reinterpret_cast<size_t>(in.dstPtr.ptr));
  out->dstArray = reinterpret_cast<CUarray>(in.dstArray);
  out->dstPitch = in.dstPtr.pitch;
  out->dstHeight = in.dstPtr.ysize;
  out->WidthInBytes = in.extent.width;
  out->Height = in.extent.height;
  out->Depth = in.extent.depth;
}

inline cudaMemsetParams to_rt_memset(const CUDA_MEMSET_NODE_PARAMS *p) {
  cudaMemsetParams out{};
  out.dst = reinterpret_cast<void *>(static_cast<size_t>(p->dst));
  out.pitch = p->pitch;
  out.value = p->value;
  out.elementSize = p->elementSize;
  out.width = p->width;
  out.height = p->height;
  return out;
}
inline void from_rt_memset(const cudaMemsetParams &in,
                           CUDA_MEMSET_NODE_PARAMS *out) {
  out->dst = static_cast<CUdeviceptr>(reinterpret_cast<size_t>(in.dst));
  out->pitch = in.pitch;
  out->value = in.value;
  out->elementSize = in.elementSize;
  out->width = in.width;
  out->height = in.height;
}

// Runtime node type -> CUgraphNodeType value (explicit: the runtime
// enum's conditional value postdates the driver numbering).
inline int drv_node_type(enum cudaGraphNodeType type) {
  switch (type) {
    case cudaGraphNodeTypeKernel: return 0;
    case cudaGraphNodeTypeMemcpy: return 1;
    case cudaGraphNodeTypeMemset: return 2;
    case cudaGraphNodeTypeHost: return 3;
    case cudaGraphNodeTypeGraph: return 4;
    case cudaGraphNodeTypeEmpty: return 5;
    case cudaGraphNodeTypeWaitEvent: return 6;
    case cudaGraphNodeTypeEventRecord: return 7;
    case cudaGraphNodeTypeExtSemaphoreSignal: return 8;
    case cudaGraphNodeTypeExtSemaphoreWait: return 9;
    case cudaGraphNodeTypeMemAlloc: return 10;
    case cudaGraphNodeTypeMemFree: return 11;
    case cudaGraphNodeTypeConditional: return 13;
    default: return -1;
  }
}

}  // namespace flash_driver_graph

using namespace flash_driver_graph;

// The vendored header macro-renames cuStreamBeginCapture to its _v2
// spelling; both symbols are exported below, so drop the rename.
#undef cuStreamBeginCapture

extern "C" {

CUresult CUDAAPI cuGraphNodeGetType(CUgraphNode hNode,
                                    CUgraphNodeType *type);

// -- Graph construction / destruction ---------------------------------------

CUresult CUDAAPI cuGraphCreate(CUgraph *phGraph, unsigned int flags) {
  cudaGraph_t graph = nullptr;
  CUresult result = map_error(cudaGraphCreate(&graph, flags));
  if (phGraph) *phGraph = drv_graph(graph);
  return result;
}

CUresult CUDAAPI cuGraphDestroy(CUgraph hGraph) {
  return map_error(cudaGraphDestroy(rt_graph(hGraph)));
}

CUresult CUDAAPI cuGraphClone(CUgraph *phGraphClone, CUgraph originalGraph) {
  if (!phGraphClone) return CUDA_ERROR_INVALID_VALUE;
  cudaGraph_t clone = nullptr;
  CUresult result =
      map_error(cudaGraphClone(&clone, rt_graph(originalGraph)));
  *phGraphClone = drv_graph(clone);
  return result;
}

CUresult CUDAAPI cuGraphNodeFindInClone(CUgraphNode *phNode,
                                        CUgraphNode hOriginalNode,
                                        CUgraph hClonedGraph) {
  if (!phNode) return CUDA_ERROR_INVALID_VALUE;
  cudaGraphNode_t node = nullptr;
  CUresult result = map_error(cudaGraphNodeFindInClone(
      &node, rt_node(hOriginalNode), rt_graph(hClonedGraph)));
  *phNode = drv_node(node);
  return result;
}

CUresult CUDAAPI cuGraphDestroyNode(CUgraphNode hNode) {
  return map_error(cudaGraphDestroyNode(rt_node(hNode)));
}

CUresult CUDAAPI cuGraphDebugDotPrint(CUgraph hGraph, const char *path,
                                      unsigned int flags) {
  return map_error(cudaGraphDebugDotPrint(rt_graph(hGraph), path, flags));
}

// -- Node addition ----------------------------------------------------------

CUresult CUDAAPI cuGraphAddKernelNode(CUgraphNode *phGraphNode,
                                      CUgraph hGraph,
                                      const CUgraphNode *dependencies,
                                      size_t numDependencies,
                                      const CUDA_KERNEL_NODE_PARAMS *nodeParams) {
  if (!nodeParams) return CUDA_ERROR_INVALID_VALUE;
  cudaKernelNodeParams params = to_rt_kernel(nodeParams);
  cudaGraphNode_t node = nullptr;
  CUresult result = map_error(cudaGraphAddKernelNode(
      &node, rt_graph(hGraph), rt_deps(dependencies), numDependencies,
      &params));
  if (phGraphNode) *phGraphNode = drv_node(node);
  return result;
}
// v2/v3 parameter form (adds CUkernel + context); the unversioned
// symbol above is the v1 form applications linked against older
// headers call, and cuGraphAddKernelNode_v2 is what current headers
// resolve cuGraphAddKernelNode to.
CUresult CUDAAPI cuGraphAddKernelNode_v2(
    CUgraphNode *phGraphNode, CUgraph hGraph,
    const CUgraphNode *dependencies, size_t numDependencies,
    const KernelNodeParamsV2 *nodeParams) {
  if (!nodeParams) return CUDA_ERROR_INVALID_VALUE;
  CUresult ctx = check_ctx(nodeParams->ctx,
                           "cuGraphAddKernelNode: foreign context");
  if (ctx != CUDA_SUCCESS) return ctx;
  cudaKernelNodeParams params = to_rt_kernel_v2(nodeParams);
  cudaGraphNode_t node = nullptr;
  CUresult result = map_error(cudaGraphAddKernelNode(
      &node, rt_graph(hGraph), rt_deps(dependencies), numDependencies,
      &params));
  if (phGraphNode) *phGraphNode = drv_node(node);
  return result;
}

CUresult CUDAAPI cuGraphAddMemcpyNode(CUgraphNode *phGraphNode,
                                      CUgraph hGraph,
                                      const CUgraphNode *dependencies,
                                      size_t numDependencies,
                                      const CUDA_MEMCPY3D *copyParams,
                                      CUcontext ctx) {
  CUresult checked = check_ctx(ctx, "cuGraphAddMemcpyNode: foreign context");
  if (checked != CUDA_SUCCESS) return checked;
  cudaMemcpy3DParms params{};
  CUresult converted = to_rt_memcpy(copyParams, &params);
  if (converted != CUDA_SUCCESS) return converted;
  cudaGraphNode_t node = nullptr;
  CUresult result = map_error(cudaGraphAddMemcpyNode(
      &node, rt_graph(hGraph), rt_deps(dependencies), numDependencies,
      &params));
  if (phGraphNode) *phGraphNode = drv_node(node);
  return result;
}

CUresult CUDAAPI cuGraphAddMemsetNode(
    CUgraphNode *phGraphNode, CUgraph hGraph,
    const CUgraphNode *dependencies, size_t numDependencies,
    const CUDA_MEMSET_NODE_PARAMS *memsetParams, CUcontext ctx) {
  if (!memsetParams) return CUDA_ERROR_INVALID_VALUE;
  CUresult checked = check_ctx(ctx, "cuGraphAddMemsetNode: foreign context");
  if (checked != CUDA_SUCCESS) return checked;
  cudaMemsetParams params = to_rt_memset(memsetParams);
  cudaGraphNode_t node = nullptr;
  CUresult result = map_error(cudaGraphAddMemsetNode(
      &node, rt_graph(hGraph), rt_deps(dependencies), numDependencies,
      &params));
  if (phGraphNode) *phGraphNode = drv_node(node);
  return result;
}

CUresult CUDAAPI cuGraphAddHostNode(CUgraphNode *phGraphNode, CUgraph hGraph,
                                    const CUgraphNode *dependencies,
                                    size_t numDependencies,
                                    const CUDA_HOST_NODE_PARAMS *nodeParams) {
  if (!nodeParams) return CUDA_ERROR_INVALID_VALUE;
  cudaHostNodeParams params{};
  params.fn = reinterpret_cast<cudaHostFn_t>(nodeParams->fn);
  params.userData = nodeParams->userData;
  cudaGraphNode_t node = nullptr;
  CUresult result = map_error(cudaGraphAddHostNode(
      &node, rt_graph(hGraph), rt_deps(dependencies), numDependencies,
      &params));
  if (phGraphNode) *phGraphNode = drv_node(node);
  return result;
}

CUresult CUDAAPI cuGraphAddChildGraphNode(CUgraphNode *phGraphNode,
                                          CUgraph hGraph,
                                          const CUgraphNode *dependencies,
                                          size_t numDependencies,
                                          CUgraph childGraph) {
  cudaGraphNode_t node = nullptr;
  CUresult result = map_error(cudaGraphAddChildGraphNode(
      &node, rt_graph(hGraph), rt_deps(dependencies), numDependencies,
      rt_graph(childGraph)));
  if (phGraphNode) *phGraphNode = drv_node(node);
  return result;
}

CUresult CUDAAPI cuGraphAddEmptyNode(CUgraphNode *phGraphNode, CUgraph hGraph,
                                     const CUgraphNode *dependencies,
                                     size_t numDependencies) {
  cudaGraphNode_t node = nullptr;
  CUresult result = map_error(cudaGraphAddEmptyNode(
      &node, rt_graph(hGraph), rt_deps(dependencies), numDependencies));
  if (phGraphNode) *phGraphNode = drv_node(node);
  return result;
}

CUresult CUDAAPI cuGraphAddEventRecordNode(CUgraphNode *phGraphNode,
                                           CUgraph hGraph,
                                           const CUgraphNode *dependencies,
                                           size_t numDependencies,
                                           CUevent event) {
  cudaGraphNode_t node = nullptr;
  CUresult result = map_error(cudaGraphAddEventRecordNode(
      &node, rt_graph(hGraph), rt_deps(dependencies), numDependencies,
      rt_event(event)));
  if (phGraphNode) *phGraphNode = drv_node(node);
  return result;
}

CUresult CUDAAPI cuGraphAddEventWaitNode(CUgraphNode *phGraphNode,
                                         CUgraph hGraph,
                                         const CUgraphNode *dependencies,
                                         size_t numDependencies,
                                         CUevent event) {
  cudaGraphNode_t node = nullptr;
  CUresult result = map_error(cudaGraphAddEventWaitNode(
      &node, rt_graph(hGraph), rt_deps(dependencies), numDependencies,
      rt_event(event)));
  if (phGraphNode) *phGraphNode = drv_node(node);
  return result;
}

// Fail-closed node kinds (see header note).
#define DRV_GRAPH_UNSUPPORTED_ADD(Name)                                     \
  CUresult CUDAAPI Name(CUgraphNode *, CUgraph, const CUgraphNode *,        \
                        size_t, const OpaqueNodeParams *) {                 \
    return not_supported(#Name " is not supported by FlashGPU-Sim");        \
  }
DRV_GRAPH_UNSUPPORTED_ADD(cuGraphAddExternalSemaphoresSignalNode)
DRV_GRAPH_UNSUPPORTED_ADD(cuGraphAddExternalSemaphoresWaitNode)
DRV_GRAPH_UNSUPPORTED_ADD(cuGraphAddBatchMemOpNode)
#undef DRV_GRAPH_UNSUPPORTED_ADD
CUresult CUDAAPI cuGraphAddMemAllocNode(CUgraphNode *, CUgraph,
                                        const CUgraphNode *, size_t,
                                        OpaqueNodeParams *) {
  return not_supported(
      "cuGraphAddMemAllocNode is not supported by FlashGPU-Sim");
}
CUresult CUDAAPI cuGraphAddMemFreeNode(CUgraphNode *, CUgraph,
                                       const CUgraphNode *, size_t,
                                       CUdeviceptr) {
  return not_supported(
      "cuGraphAddMemFreeNode is not supported by FlashGPU-Sim");
}

// Unified node creation (CUgraphNodeParams).  Conditional bodies are
// returned through phGraph_out exactly as the runtime layer hands
// them out; child-graph move ownership destroys the source template
// after cloning, as CUDA specifies.
static CUresult drv_add_node_params(CUgraphNode *phGraphNode, CUgraph hGraph,
                                const CUgraphNode *dependencies,
                                size_t numDependencies,
                                GraphNodeParams *nodeParams) {
  if (!nodeParams) return CUDA_ERROR_INVALID_VALUE;
  switch (nodeParams->type) {
    case 0: {  // kernel
      CUresult ctx = check_ctx(nodeParams->kernel.ctx,
                               "cuGraphAddNode: foreign context");
      if (ctx != CUDA_SUCCESS) return ctx;
      cudaKernelNodeParams params = to_rt_kernel_v2(&nodeParams->kernel);
      cudaGraphNode_t node = nullptr;
      CUresult result = map_error(cudaGraphAddKernelNode(
          &node, rt_graph(hGraph), rt_deps(dependencies), numDependencies,
          &params));
      if (phGraphNode) *phGraphNode = drv_node(node);
      return result;
    }
    case 1: {  // memcpy
      if (nodeParams->memcpy.flags != 0)
        return CUDA_ERROR_INVALID_VALUE;
      CUresult ctx = check_ctx(nodeParams->memcpy.copyCtx,
                               "cuGraphAddNode: foreign context");
      if (ctx != CUDA_SUCCESS) return ctx;
      return cuGraphAddMemcpyNode(phGraphNode, hGraph, dependencies,
                                  numDependencies,
                                  &nodeParams->memcpy.copyParams, nullptr);
    }
    case 2: {  // memset
      CUresult ctx = check_ctx(nodeParams->memset.ctx,
                               "cuGraphAddNode: foreign context");
      if (ctx != CUDA_SUCCESS) return ctx;
      CUDA_MEMSET_NODE_PARAMS params{};
      params.dst = nodeParams->memset.dst;
      params.pitch = nodeParams->memset.pitch;
      params.value = nodeParams->memset.value;
      params.elementSize = nodeParams->memset.elementSize;
      params.width = nodeParams->memset.width;
      params.height = nodeParams->memset.height;
      return cuGraphAddMemsetNode(phGraphNode, hGraph, dependencies,
                                  numDependencies, &params, nullptr);
    }
    case 3:  // host
      return cuGraphAddHostNode(phGraphNode, hGraph, dependencies,
                                numDependencies, &nodeParams->host);
    case 4: {  // child graph
      CUgraph child = nodeParams->graph.graph;
      CUresult result = cuGraphAddChildGraphNode(
          phGraphNode, hGraph, dependencies, numDependencies, child);
      if (result == CUDA_SUCCESS && nodeParams->graph.ownership == 1 &&
          child != hGraph)
        cuGraphDestroy(child);
      return result;
    }
    case 5:  // empty
      return cuGraphAddEmptyNode(phGraphNode, hGraph, dependencies,
                                 numDependencies);
    case 6:  // wait event
      return cuGraphAddEventWaitNode(phGraphNode, hGraph, dependencies,
                                     numDependencies,
                                     nodeParams->eventWait.event);
    case 7:  // event record
      return cuGraphAddEventRecordNode(phGraphNode, hGraph, dependencies,
                                       numDependencies,
                                       nodeParams->eventRecord.event);
    case 13: {  // conditional
      CUresult ctx = check_ctx(nodeParams->conditional.ctx,
                               "cuGraphAddNode: foreign context");
      if (ctx != CUDA_SUCCESS) return ctx;
      cudaGraphNodeParams params{};
      params.type = cudaGraphNodeTypeConditional;
      params.conditional.handle =
          static_cast<cudaGraphConditionalHandle>(
              nodeParams->conditional.handle);
      // Driver if/while/switch = 0/1/2; runtime if/while/switch
      // values are if=0, while=1, switch=2 as well.
      params.conditional.type = static_cast<cudaGraphConditionalNodeType>(
          nodeParams->conditional.type);
      params.conditional.size = nodeParams->conditional.size;
      cudaGraphNode_t node = nullptr;
      CUresult result = map_error(cudaGraphAddNode(
          &node, rt_graph(hGraph), rt_deps(dependencies), numDependencies,
          &params));
      if (result == CUDA_SUCCESS) {
        nodeParams->conditional.phGraph_out =
            reinterpret_cast<CUgraph *>(params.conditional.phGraph_out);
        if (phGraphNode) *phGraphNode = drv_node(node);
      }
      return result;
    }
    case 8:
    case 9:
    case 10:
    case 11:
    case 12:
      return not_supported(
          "cuGraphAddNode: external-semaphore, memory alloc/free and "
          "batch memory-op nodes are not supported by FlashGPU-Sim");
    default:
      return CUDA_ERROR_INVALID_VALUE;
  }
}

CUresult CUDAAPI cuGraphAddNode(CUgraphNode *phGraphNode, CUgraph hGraph,
                                const CUgraphNode *dependencies,
                                size_t numDependencies,
                                GraphNodeParams *nodeParams) {
  return drv_add_node_params(phGraphNode, hGraph, dependencies, numDependencies,
                         nodeParams);
}
CUresult CUDAAPI cuGraphAddNode_v2(CUgraphNode *phGraphNode, CUgraph hGraph,
                                   const CUgraphNode *dependencies,
                                   const EdgeData *dependencyData,
                                   size_t numDependencies,
                                   GraphNodeParams *nodeParams) {
  CUresult edges = check_edge_data(
      dependencyData, numDependencies,
      "cuGraphAddNode: non-default dependency ports are not supported");
  if (edges != CUDA_SUCCESS) return edges;
  return drv_add_node_params(phGraphNode, hGraph, dependencies, numDependencies,
                         nodeParams);
}

// -- Node parameter get/set -------------------------------------------------

CUresult CUDAAPI cuGraphKernelNodeGetParams(CUgraphNode hNode,
                                            CUDA_KERNEL_NODE_PARAMS *nodeParams) {
  if (!nodeParams) return CUDA_ERROR_INVALID_VALUE;
  cudaKernelNodeParams params{};
  CUresult result =
      map_error(cudaGraphKernelNodeGetParams(rt_node(hNode), &params));
  if (result == CUDA_SUCCESS) from_rt_kernel(params, nodeParams);
  return result;
}
CUresult CUDAAPI cuGraphKernelNodeGetParams_v2(CUgraphNode hNode,
                                               KernelNodeParamsV2 *nodeParams) {
  if (!nodeParams) return CUDA_ERROR_INVALID_VALUE;
  cudaKernelNodeParams params{};
  CUresult result =
      map_error(cudaGraphKernelNodeGetParams(rt_node(hNode), &params));
  if (result == CUDA_SUCCESS) from_rt_kernel_v2(params, nodeParams);
  return result;
}
CUresult CUDAAPI cuGraphKernelNodeSetParams(
    CUgraphNode hNode, const CUDA_KERNEL_NODE_PARAMS *nodeParams) {
  if (!nodeParams) return CUDA_ERROR_INVALID_VALUE;
  cudaKernelNodeParams params = to_rt_kernel(nodeParams);
  return map_error(cudaGraphKernelNodeSetParams(rt_node(hNode), &params));
}
CUresult CUDAAPI cuGraphKernelNodeSetParams_v2(
    CUgraphNode hNode, const KernelNodeParamsV2 *nodeParams) {
  if (!nodeParams) return CUDA_ERROR_INVALID_VALUE;
  CUresult ctx = check_ctx(nodeParams->ctx,
                           "cuGraphKernelNodeSetParams: foreign context");
  if (ctx != CUDA_SUCCESS) return ctx;
  cudaKernelNodeParams params = to_rt_kernel_v2(nodeParams);
  return map_error(cudaGraphKernelNodeSetParams(rt_node(hNode), &params));
}

CUresult CUDAAPI cuGraphMemcpyNodeGetParams(CUgraphNode hNode,
                                            CUDA_MEMCPY3D *nodeParams) {
  if (!nodeParams) return CUDA_ERROR_INVALID_VALUE;
  cudaMemcpy3DParms params{};
  CUresult result =
      map_error(cudaGraphMemcpyNodeGetParams(rt_node(hNode), &params));
  if (result == CUDA_SUCCESS) from_rt_memcpy(params, nodeParams);
  return result;
}
CUresult CUDAAPI cuGraphMemcpyNodeSetParams(CUgraphNode hNode,
                                            const CUDA_MEMCPY3D *nodeParams) {
  cudaMemcpy3DParms params{};
  CUresult converted = to_rt_memcpy(nodeParams, &params);
  if (converted != CUDA_SUCCESS) return converted;
  return map_error(cudaGraphMemcpyNodeSetParams(rt_node(hNode), &params));
}

CUresult CUDAAPI cuGraphMemsetNodeGetParams(
    CUgraphNode hNode, CUDA_MEMSET_NODE_PARAMS *nodeParams) {
  if (!nodeParams) return CUDA_ERROR_INVALID_VALUE;
  cudaMemsetParams params{};
  CUresult result =
      map_error(cudaGraphMemsetNodeGetParams(rt_node(hNode), &params));
  if (result == CUDA_SUCCESS) from_rt_memset(params, nodeParams);
  return result;
}
CUresult CUDAAPI cuGraphMemsetNodeSetParams(
    CUgraphNode hNode, const CUDA_MEMSET_NODE_PARAMS *nodeParams) {
  if (!nodeParams) return CUDA_ERROR_INVALID_VALUE;
  cudaMemsetParams params = to_rt_memset(nodeParams);
  return map_error(cudaGraphMemsetNodeSetParams(rt_node(hNode), &params));
}

CUresult CUDAAPI cuGraphHostNodeGetParams(CUgraphNode hNode,
                                          CUDA_HOST_NODE_PARAMS *nodeParams) {
  if (!nodeParams) return CUDA_ERROR_INVALID_VALUE;
  cudaHostNodeParams params{};
  CUresult result =
      map_error(cudaGraphHostNodeGetParams(rt_node(hNode), &params));
  if (result == CUDA_SUCCESS) {
    nodeParams->fn = reinterpret_cast<CUhostFn>(params.fn);
    nodeParams->userData = params.userData;
  }
  return result;
}
CUresult CUDAAPI cuGraphHostNodeSetParams(
    CUgraphNode hNode, const CUDA_HOST_NODE_PARAMS *nodeParams) {
  if (!nodeParams) return CUDA_ERROR_INVALID_VALUE;
  cudaHostNodeParams params{};
  params.fn = reinterpret_cast<cudaHostFn_t>(nodeParams->fn);
  params.userData = nodeParams->userData;
  return map_error(cudaGraphHostNodeSetParams(rt_node(hNode), &params));
}

CUresult CUDAAPI cuGraphChildGraphNodeGetGraph(CUgraphNode hNode,
                                               CUgraph *phGraph) {
  if (!phGraph) return CUDA_ERROR_INVALID_VALUE;
  cudaGraph_t graph = nullptr;
  CUresult result =
      map_error(cudaGraphChildGraphNodeGetGraph(rt_node(hNode), &graph));
  *phGraph = drv_graph(graph);
  return result;
}

CUresult CUDAAPI cuGraphEventRecordNodeGetEvent(CUgraphNode hNode,
                                                CUevent *event_out) {
  if (!event_out) return CUDA_ERROR_INVALID_VALUE;
  cudaEvent_t event = nullptr;
  CUresult result =
      map_error(cudaGraphEventRecordNodeGetEvent(rt_node(hNode), &event));
  *event_out = reinterpret_cast<CUevent>(event);
  return result;
}
CUresult CUDAAPI cuGraphEventRecordNodeSetEvent(CUgraphNode hNode,
                                                CUevent event) {
  return map_error(
      cudaGraphEventRecordNodeSetEvent(rt_node(hNode), rt_event(event)));
}
CUresult CUDAAPI cuGraphEventWaitNodeGetEvent(CUgraphNode hNode,
                                              CUevent *event_out) {
  if (!event_out) return CUDA_ERROR_INVALID_VALUE;
  cudaEvent_t event = nullptr;
  CUresult result =
      map_error(cudaGraphEventWaitNodeGetEvent(rt_node(hNode), &event));
  *event_out = reinterpret_cast<CUevent>(event);
  return result;
}
CUresult CUDAAPI cuGraphEventWaitNodeSetEvent(CUgraphNode hNode,
                                              CUevent event) {
  return map_error(
      cudaGraphEventWaitNodeSetEvent(rt_node(hNode), rt_event(event)));
}

// Kernel node attributes: CUkernelNodeAttrID is CUlaunchAttributeID
// and CUkernelNodeAttrValue is the 64-byte CUlaunchAttributeValue
// union, layout-identical to the runtime pair.
CUresult CUDAAPI cuGraphKernelNodeGetAttribute(CUgraphNode hNode, int attr,
                                               void *value_out) {
  if (!value_out) return CUDA_ERROR_INVALID_VALUE;
  return map_error(cudaGraphKernelNodeGetAttribute(
      rt_node(hNode), static_cast<cudaKernelNodeAttrID>(attr),
      static_cast<cudaKernelNodeAttrValue *>(value_out)));
}
CUresult CUDAAPI cuGraphKernelNodeSetAttribute(CUgraphNode hNode, int attr,
                                               const void *value) {
  if (!value) return CUDA_ERROR_INVALID_VALUE;
  return map_error(cudaGraphKernelNodeSetAttribute(
      rt_node(hNode), static_cast<cudaKernelNodeAttrID>(attr),
      static_cast<const cudaKernelNodeAttrValue *>(value)));
}
CUresult CUDAAPI cuGraphKernelNodeCopyAttributes(CUgraphNode dst,
                                                 CUgraphNode src) {
  // Note the driver argument order is (dst, src); the runtime order
  // is (src, dst).
  return map_error(
      cudaGraphKernelNodeCopyAttributes(rt_node(src), rt_node(dst)));
}

// Fail-closed parameter accessors for unmodelled node kinds.
#define DRV_GRAPH_UNSUPPORTED_PARAMS(Name, Sig)                             \
  CUresult CUDAAPI Name Sig {                                               \
    return not_supported(#Name " is not supported by FlashGPU-Sim");        \
  }
DRV_GRAPH_UNSUPPORTED_PARAMS(cuGraphExternalSemaphoresSignalNodeGetParams,
                             (CUgraphNode, OpaqueNodeParams *))
DRV_GRAPH_UNSUPPORTED_PARAMS(cuGraphExternalSemaphoresSignalNodeSetParams,
                             (CUgraphNode, const OpaqueNodeParams *))
DRV_GRAPH_UNSUPPORTED_PARAMS(cuGraphExternalSemaphoresWaitNodeGetParams,
                             (CUgraphNode, OpaqueNodeParams *))
DRV_GRAPH_UNSUPPORTED_PARAMS(cuGraphExternalSemaphoresWaitNodeSetParams,
                             (CUgraphNode, const OpaqueNodeParams *))
DRV_GRAPH_UNSUPPORTED_PARAMS(cuGraphBatchMemOpNodeGetParams,
                             (CUgraphNode, OpaqueNodeParams *))
DRV_GRAPH_UNSUPPORTED_PARAMS(cuGraphBatchMemOpNodeSetParams,
                             (CUgraphNode, const OpaqueNodeParams *))
DRV_GRAPH_UNSUPPORTED_PARAMS(cuGraphMemAllocNodeGetParams,
                             (CUgraphNode, OpaqueNodeParams *))
DRV_GRAPH_UNSUPPORTED_PARAMS(cuGraphMemFreeNodeGetParams,
                             (CUgraphNode, CUdeviceptr *))
#undef DRV_GRAPH_UNSUPPORTED_PARAMS

// Unified node parameter update.
static CUresult set_node_params_drv(CUgraphNode hNode,
                                    GraphNodeParams *nodeParams,
                                    CUgraphExec hGraphExec) {
  if (!nodeParams) return CUDA_ERROR_INVALID_VALUE;
  const bool exec = hGraphExec != nullptr;
  switch (nodeParams->type) {
    case 0: {
      CUresult ctx = check_ctx(nodeParams->kernel.ctx,
                               "cuGraphNodeSetParams: foreign context");
      if (ctx != CUDA_SUCCESS) return ctx;
      cudaKernelNodeParams params = to_rt_kernel_v2(&nodeParams->kernel);
      return map_error(exec ? cudaGraphExecKernelNodeSetParams(
                                  rt_exec(hGraphExec), rt_node(hNode),
                                  &params)
                            : cudaGraphKernelNodeSetParams(rt_node(hNode),
                                                           &params));
    }
    case 1: {
      if (nodeParams->memcpy.flags != 0) return CUDA_ERROR_INVALID_VALUE;
      cudaMemcpy3DParms params{};
      CUresult converted =
          to_rt_memcpy(&nodeParams->memcpy.copyParams, &params);
      if (converted != CUDA_SUCCESS) return converted;
      return map_error(exec ? cudaGraphExecMemcpyNodeSetParams(
                                  rt_exec(hGraphExec), rt_node(hNode),
                                  &params)
                            : cudaGraphMemcpyNodeSetParams(rt_node(hNode),
                                                           &params));
    }
    case 2: {
      CUDA_MEMSET_NODE_PARAMS base{};
      base.dst = nodeParams->memset.dst;
      base.pitch = nodeParams->memset.pitch;
      base.value = nodeParams->memset.value;
      base.elementSize = nodeParams->memset.elementSize;
      base.width = nodeParams->memset.width;
      base.height = nodeParams->memset.height;
      cudaMemsetParams params = to_rt_memset(&base);
      return map_error(exec ? cudaGraphExecMemsetNodeSetParams(
                                  rt_exec(hGraphExec), rt_node(hNode),
                                  &params)
                            : cudaGraphMemsetNodeSetParams(rt_node(hNode),
                                                           &params));
    }
    case 3: {
      cudaHostNodeParams params{};
      params.fn = reinterpret_cast<cudaHostFn_t>(nodeParams->host.fn);
      params.userData = nodeParams->host.userData;
      return map_error(exec ? cudaGraphExecHostNodeSetParams(
                                  rt_exec(hGraphExec), rt_node(hNode),
                                  &params)
                            : cudaGraphHostNodeSetParams(rt_node(hNode),
                                                         &params));
    }
    case 4: {
      CUgraph child = nodeParams->graph.graph;
      CUresult result = map_error(
          exec ? cudaGraphExecChildGraphNodeSetParams(
                     rt_exec(hGraphExec), rt_node(hNode), rt_graph(child))
               : [&] {
                   // Template child-graph replacement goes through
                   // the runtime unified setter.
                   cudaGraphNodeParams params{};
                   params.type = cudaGraphNodeTypeGraph;
                   params.graph.graph = rt_graph(child);
                   return cudaGraphNodeSetParams(rt_node(hNode), &params);
                 }());
      if (result == CUDA_SUCCESS && nodeParams->graph.ownership == 1)
        cuGraphDestroy(child);
      return result;
    }
    case 5: {  // empty: nothing to update, but validate the node
      CUgraphNodeType type = CU_GRAPH_NODE_TYPE_COUNT;
      CUresult result = cuGraphNodeGetType(hNode, &type);
      if (result != CUDA_SUCCESS) return result;
      return (int)type == 5 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
    }
    case 6:
      return map_error(exec ? cudaGraphExecEventWaitNodeSetEvent(
                                  rt_exec(hGraphExec), rt_node(hNode),
                                  rt_event(nodeParams->eventWait.event))
                            : cudaGraphEventWaitNodeSetEvent(
                                  rt_node(hNode),
                                  rt_event(nodeParams->eventWait.event)));
    case 7:
      return map_error(exec ? cudaGraphExecEventRecordNodeSetEvent(
                                  rt_exec(hGraphExec), rt_node(hNode),
                                  rt_event(nodeParams->eventRecord.event))
                            : cudaGraphEventRecordNodeSetEvent(
                                  rt_node(hNode),
                                  rt_event(nodeParams->eventRecord.event)));
    case 13:
      return not_supported(
          "cuGraphNodeSetParams: conditional node parameters cannot "
          "be changed");
    case 8:
    case 9:
    case 10:
    case 11:
    case 12:
      return not_supported(
          "cuGraphNodeSetParams: external-semaphore, memory "
          "alloc/free and batch memory-op nodes are not supported "
          "by FlashGPU-Sim");
    default:
      return CUDA_ERROR_INVALID_VALUE;
  }
}

CUresult CUDAAPI cuGraphNodeSetParams(CUgraphNode hNode,
                                      GraphNodeParams *nodeParams) {
  return set_node_params_drv(hNode, nodeParams, nullptr);
}
CUresult CUDAAPI cuGraphExecNodeSetParams(CUgraphExec hGraphExec,
                                          CUgraphNode hNode,
                                          GraphNodeParams *nodeParams) {
  if (!hGraphExec) return CUDA_ERROR_INVALID_VALUE;
  return set_node_params_drv(hNode, nodeParams, hGraphExec);
}

// -- Inspection / dependencies ----------------------------------------------

CUresult CUDAAPI cuGraphGetNodes(CUgraph hGraph, CUgraphNode *nodes,
                                 size_t *numNodes) {
  return map_error(cudaGraphGetNodes(
      rt_graph(hGraph), reinterpret_cast<cudaGraphNode_t *>(nodes),
      numNodes));
}
CUresult CUDAAPI cuGraphGetRootNodes(CUgraph hGraph, CUgraphNode *rootNodes,
                                     size_t *numRootNodes) {
  return map_error(cudaGraphGetRootNodes(
      rt_graph(hGraph), reinterpret_cast<cudaGraphNode_t *>(rootNodes),
      numRootNodes));
}
CUresult CUDAAPI cuGraphGetEdges(CUgraph hGraph, CUgraphNode *from,
                                 CUgraphNode *to, size_t *numEdges) {
  return map_error(cudaGraphGetEdges(
      rt_graph(hGraph), reinterpret_cast<cudaGraphNode_t *>(from),
      reinterpret_cast<cudaGraphNode_t *>(to), numEdges));
}
CUresult CUDAAPI cuGraphGetEdges_v2(CUgraph hGraph, CUgraphNode *from,
                                    CUgraphNode *to, EdgeData *edgeData,
                                    size_t *numEdges) {
  if (edgeData && numEdges)
    memset(edgeData, 0, *numEdges * sizeof(EdgeData));
  return cuGraphGetEdges(hGraph, from, to, numEdges);
}
CUresult CUDAAPI cuGraphNodeGetType(CUgraphNode hNode,
                                    CUgraphNodeType *type) {
  if (!type) return CUDA_ERROR_INVALID_VALUE;
  enum cudaGraphNodeType rt_type;
  CUresult result = map_error(cudaGraphNodeGetType(rt_node(hNode), &rt_type));
  if (result == CUDA_SUCCESS)
    *type = static_cast<CUgraphNodeType>(drv_node_type(rt_type));
  return result;
}
CUresult CUDAAPI cuGraphNodeGetDependencies(CUgraphNode hNode,
                                            CUgraphNode *dependencies,
                                            size_t *numDependencies) {
  return map_error(cudaGraphNodeGetDependencies(
      rt_node(hNode), reinterpret_cast<cudaGraphNode_t *>(dependencies),
      numDependencies));
}
CUresult CUDAAPI cuGraphNodeGetDependencies_v2(CUgraphNode hNode,
                                               CUgraphNode *dependencies,
                                               EdgeData *edgeData,
                                               size_t *numDependencies) {
  if (edgeData && numDependencies)
    memset(edgeData, 0, *numDependencies * sizeof(EdgeData));
  return cuGraphNodeGetDependencies(hNode, dependencies, numDependencies);
}
CUresult CUDAAPI cuGraphNodeGetDependentNodes(CUgraphNode hNode,
                                              CUgraphNode *dependentNodes,
                                              size_t *numDependentNodes) {
  return map_error(cudaGraphNodeGetDependentNodes(
      rt_node(hNode), reinterpret_cast<cudaGraphNode_t *>(dependentNodes),
      numDependentNodes));
}
CUresult CUDAAPI cuGraphNodeGetDependentNodes_v2(CUgraphNode hNode,
                                                 CUgraphNode *dependentNodes,
                                                 EdgeData *edgeData,
                                                 size_t *numDependentNodes) {
  if (edgeData && numDependentNodes)
    memset(edgeData, 0, *numDependentNodes * sizeof(EdgeData));
  return cuGraphNodeGetDependentNodes(hNode, dependentNodes,
                                      numDependentNodes);
}
CUresult CUDAAPI cuGraphAddDependencies(CUgraph hGraph,
                                        const CUgraphNode *from,
                                        const CUgraphNode *to,
                                        size_t numDependencies) {
  return map_error(cudaGraphAddDependencies(
      rt_graph(hGraph), rt_deps(from), rt_deps(to), numDependencies));
}
CUresult CUDAAPI cuGraphAddDependencies_v2(CUgraph hGraph,
                                           const CUgraphNode *from,
                                           const CUgraphNode *to,
                                           const EdgeData *edgeData,
                                           size_t numDependencies) {
  CUresult edges = check_edge_data(
      edgeData, numDependencies,
      "cuGraphAddDependencies: non-default dependency ports are not "
      "supported");
  if (edges != CUDA_SUCCESS) return edges;
  return cuGraphAddDependencies(hGraph, from, to, numDependencies);
}
CUresult CUDAAPI cuGraphRemoveDependencies(CUgraph hGraph,
                                           const CUgraphNode *from,
                                           const CUgraphNode *to,
                                           size_t numDependencies) {
  return map_error(cudaGraphRemoveDependencies(
      rt_graph(hGraph), rt_deps(from), rt_deps(to), numDependencies));
}
CUresult CUDAAPI cuGraphRemoveDependencies_v2(CUgraph hGraph,
                                              const CUgraphNode *from,
                                              const CUgraphNode *to,
                                              const EdgeData *edgeData,
                                              size_t numDependencies) {
  CUresult edges = check_edge_data(
      edgeData, numDependencies,
      "cuGraphRemoveDependencies: non-default dependency ports are "
      "not supported");
  if (edges != CUDA_SUCCESS) return edges;
  return cuGraphRemoveDependencies(hGraph, from, to, numDependencies);
}

// -- Instantiation / executable graphs --------------------------------------

CUresult CUDAAPI cuGraphInstantiateWithFlags(CUgraphExec *phGraphExec,
                                             CUgraph hGraph,
                                             unsigned long long flags) {
  if (!phGraphExec) return CUDA_ERROR_INVALID_VALUE;
  cudaGraphExec_t exec = nullptr;
  CUresult result =
      map_error(cudaGraphInstantiateWithFlags(&exec, rt_graph(hGraph), flags));
  *phGraphExec = reinterpret_cast<CUgraphExec>(exec);
  return result;
}
// Pre-flags form: error node + log buffer.  The log is a short
// human-readable reason; the structured result is the error node.
CUresult CUDAAPI cuGraphInstantiate(CUgraphExec *phGraphExec, CUgraph hGraph,
                                    CUgraphNode *phErrorNode, char *logBuffer,
                                    size_t bufferSize) {
  if (!phGraphExec) return CUDA_ERROR_INVALID_VALUE;
  cudaGraphInstantiateParams params{};
  params.flags = 0;
  cudaGraphExec_t exec = nullptr;
  CUresult result = map_error(cudaGraphInstantiateWithParams(
      &exec, rt_graph(hGraph), &params));
  *phGraphExec = reinterpret_cast<CUgraphExec>(exec);
  if (phErrorNode) *phErrorNode = drv_node(params.errNode_out);
  if (logBuffer && bufferSize > 0) {
    const char *message =
        result == CUDA_SUCCESS
            ? ""
            : "graph instantiation failed (see error node)";
    snprintf(logBuffer, bufferSize, "%s", message);
  }
  return result;
}
CUresult CUDAAPI cuGraphInstantiateWithParams(
    CUgraphExec *phGraphExec, CUgraph hGraph,
    InstantiateParams *instantiateParams) {
  if (!phGraphExec || !instantiateParams) return CUDA_ERROR_INVALID_VALUE;
  cudaGraphInstantiateParams params{};
  params.flags = instantiateParams->flags;
  cudaGraphExec_t exec = nullptr;
  CUresult result = map_error(cudaGraphInstantiateWithParams(
      &exec, rt_graph(hGraph), &params));
  *phGraphExec = reinterpret_cast<CUgraphExec>(exec);
  instantiateParams->hErrNode_out = drv_node(params.errNode_out);
  instantiateParams->result_out = static_cast<int>(params.result_out);
  return result;
}
CUresult CUDAAPI cuGraphInstantiateWithParams_ptsz(
    CUgraphExec *phGraphExec, CUgraph hGraph,
    InstantiateParams *instantiateParams) {
  return cuGraphInstantiateWithParams(phGraphExec, hGraph,
                                      instantiateParams);
}

CUresult CUDAAPI cuGraphExecDestroy(CUgraphExec hGraphExec) {
  return map_error(cudaGraphExecDestroy(rt_exec(hGraphExec)));
}
CUresult CUDAAPI cuGraphExecGetFlags(CUgraphExec hGraphExec,
                                     cuuint64_t *flags) {
  unsigned long long rt_flags = 0;
  CUresult result =
      map_error(cudaGraphExecGetFlags(rt_exec(hGraphExec), &rt_flags));
  if (flags) *flags = static_cast<cuuint64_t>(rt_flags);
  return result;
}
CUresult CUDAAPI cuGraphUpload(CUgraphExec hGraphExec, CUstream hStream) {
  return map_error(cudaGraphUpload(rt_exec(hGraphExec), rt_stream(hStream)));
}
CUresult CUDAAPI cuGraphUpload_ptsz(CUgraphExec hGraphExec,
                                    CUstream hStream) {
  return cuGraphUpload(hGraphExec, hStream);
}
CUresult CUDAAPI cuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream) {
  return map_error(cudaGraphLaunch(rt_exec(hGraphExec), rt_stream(hStream)));
}
CUresult CUDAAPI cuGraphLaunch_ptsz(CUgraphExec hGraphExec,
                                    CUstream hStream) {
  return cuGraphLaunch(hGraphExec, hStream);
}

CUresult CUDAAPI cuGraphNodeSetEnabled(CUgraphExec hGraphExec,
                                       CUgraphNode hNode,
                                       unsigned int isEnabled) {
  return map_error(cudaGraphNodeSetEnabled(rt_exec(hGraphExec),
                                           rt_node(hNode), isEnabled));
}
CUresult CUDAAPI cuGraphNodeGetEnabled(CUgraphExec hGraphExec,
                                       CUgraphNode hNode,
                                       unsigned int *isEnabled) {
  return map_error(cudaGraphNodeGetEnabled(rt_exec(hGraphExec),
                                           rt_node(hNode), isEnabled));
}

// Exec node parameter updates.
CUresult CUDAAPI cuGraphExecKernelNodeSetParams(
    CUgraphExec hGraphExec, CUgraphNode hNode,
    const CUDA_KERNEL_NODE_PARAMS *nodeParams) {
  if (!nodeParams) return CUDA_ERROR_INVALID_VALUE;
  cudaKernelNodeParams params = to_rt_kernel(nodeParams);
  return map_error(cudaGraphExecKernelNodeSetParams(
      rt_exec(hGraphExec), rt_node(hNode), &params));
}
CUresult CUDAAPI cuGraphExecKernelNodeSetParams_v2(
    CUgraphExec hGraphExec, CUgraphNode hNode,
    const KernelNodeParamsV2 *nodeParams) {
  if (!nodeParams) return CUDA_ERROR_INVALID_VALUE;
  CUresult ctx = check_ctx(nodeParams->ctx,
                           "cuGraphExecKernelNodeSetParams: foreign "
                           "context");
  if (ctx != CUDA_SUCCESS) return ctx;
  cudaKernelNodeParams params = to_rt_kernel_v2(nodeParams);
  return map_error(cudaGraphExecKernelNodeSetParams(
      rt_exec(hGraphExec), rt_node(hNode), &params));
}
CUresult CUDAAPI cuGraphExecMemcpyNodeSetParams(CUgraphExec hGraphExec,
                                                CUgraphNode hNode,
                                                const CUDA_MEMCPY3D *copyParams,
                                                CUcontext ctx) {
  CUresult checked =
      check_ctx(ctx, "cuGraphExecMemcpyNodeSetParams: foreign context");
  if (checked != CUDA_SUCCESS) return checked;
  cudaMemcpy3DParms params{};
  CUresult converted = to_rt_memcpy(copyParams, &params);
  if (converted != CUDA_SUCCESS) return converted;
  return map_error(cudaGraphExecMemcpyNodeSetParams(
      rt_exec(hGraphExec), rt_node(hNode), &params));
}
CUresult CUDAAPI cuGraphExecMemsetNodeSetParams(
    CUgraphExec hGraphExec, CUgraphNode hNode,
    const CUDA_MEMSET_NODE_PARAMS *memsetParams, CUcontext ctx) {
  if (!memsetParams) return CUDA_ERROR_INVALID_VALUE;
  CUresult checked =
      check_ctx(ctx, "cuGraphExecMemsetNodeSetParams: foreign context");
  if (checked != CUDA_SUCCESS) return checked;
  cudaMemsetParams params = to_rt_memset(memsetParams);
  return map_error(cudaGraphExecMemsetNodeSetParams(
      rt_exec(hGraphExec), rt_node(hNode), &params));
}
CUresult CUDAAPI cuGraphExecHostNodeSetParams(
    CUgraphExec hGraphExec, CUgraphNode hNode,
    const CUDA_HOST_NODE_PARAMS *nodeParams) {
  if (!nodeParams) return CUDA_ERROR_INVALID_VALUE;
  cudaHostNodeParams params{};
  params.fn = reinterpret_cast<cudaHostFn_t>(nodeParams->fn);
  params.userData = nodeParams->userData;
  return map_error(cudaGraphExecHostNodeSetParams(
      rt_exec(hGraphExec), rt_node(hNode), &params));
}
CUresult CUDAAPI cuGraphExecChildGraphNodeSetParams(CUgraphExec hGraphExec,
                                                    CUgraphNode hNode,
                                                    CUgraph childGraph) {
  return map_error(cudaGraphExecChildGraphNodeSetParams(
      rt_exec(hGraphExec), rt_node(hNode), rt_graph(childGraph)));
}
CUresult CUDAAPI cuGraphExecEventRecordNodeSetEvent(CUgraphExec hGraphExec,
                                                    CUgraphNode hNode,
                                                    CUevent event) {
  return map_error(cudaGraphExecEventRecordNodeSetEvent(
      rt_exec(hGraphExec), rt_node(hNode), rt_event(event)));
}
CUresult CUDAAPI cuGraphExecEventWaitNodeSetEvent(CUgraphExec hGraphExec,
                                                  CUgraphNode hNode,
                                                  CUevent event) {
  return map_error(cudaGraphExecEventWaitNodeSetEvent(
      rt_exec(hGraphExec), rt_node(hNode), rt_event(event)));
}
#define DRV_GRAPH_UNSUPPORTED_EXEC(Name)                                    \
  CUresult CUDAAPI Name(CUgraphExec, CUgraphNode,                           \
                        const OpaqueNodeParams *) {                         \
    return not_supported(#Name " is not supported by FlashGPU-Sim");        \
  }
DRV_GRAPH_UNSUPPORTED_EXEC(cuGraphExecExternalSemaphoresSignalNodeSetParams)
DRV_GRAPH_UNSUPPORTED_EXEC(cuGraphExecExternalSemaphoresWaitNodeSetParams)
DRV_GRAPH_UNSUPPORTED_EXEC(cuGraphExecBatchMemOpNodeSetParams)
#undef DRV_GRAPH_UNSUPPORTED_EXEC

CUresult CUDAAPI cuGraphExecUpdate_v2(CUgraphExec hGraphExec, CUgraph hGraph,
                                      ExecUpdateResultInfo *resultInfo) {
  cudaGraphExecUpdateResultInfo info{};
  CUresult result = map_error(cudaGraphExecUpdate(
      rt_exec(hGraphExec), rt_graph(hGraph), resultInfo ? &info : nullptr));
  if (resultInfo) {
    resultInfo->result = static_cast<int>(info.result);
    resultInfo->errorNode = drv_node(info.errorNode);
    resultInfo->errorFromNode = drv_node(info.errorFromNode);
  }
  return result;
}
CUresult CUDAAPI cuGraphExecUpdate(CUgraphExec hGraphExec, CUgraph hGraph,
                                   CUgraphNode *hErrorNode_out,
                                   int *updateResult_out) {
  ExecUpdateResultInfo info{};
  CUresult result = cuGraphExecUpdate_v2(hGraphExec, hGraph, &info);
  if (hErrorNode_out) *hErrorNode_out = info.errorNode;
  if (updateResult_out) *updateResult_out = info.result;
  return result;
}

// -- User objects / conditional handles -------------------------------------

CUresult CUDAAPI cuUserObjectCreate(void **object_out, void *ptr,
                                    CUhostFn destroy,
                                    unsigned int initialRefcount,
                                    unsigned int flags) {
  if (!object_out) return CUDA_ERROR_INVALID_VALUE;
  cudaUserObject_t object = nullptr;
  CUresult result = map_error(cudaUserObjectCreate(
      &object, ptr, reinterpret_cast<cudaHostFn_t>(destroy),
      initialRefcount, flags));
  *object_out = reinterpret_cast<void *>(object);
  return result;
}
CUresult CUDAAPI cuUserObjectRetain(void *object, unsigned int count) {
  return map_error(cudaUserObjectRetain(
      reinterpret_cast<cudaUserObject_t>(object), count));
}
CUresult CUDAAPI cuUserObjectRelease(void *object, unsigned int count) {
  return map_error(cudaUserObjectRelease(
      reinterpret_cast<cudaUserObject_t>(object), count));
}
CUresult CUDAAPI cuGraphRetainUserObject(CUgraph graph, void *object,
                                         unsigned int count,
                                         unsigned int flags) {
  return map_error(cudaGraphRetainUserObject(
      rt_graph(graph), reinterpret_cast<cudaUserObject_t>(object), count,
      flags));
}
CUresult CUDAAPI cuGraphReleaseUserObject(CUgraph graph, void *object,
                                          unsigned int count) {
  return map_error(cudaGraphReleaseUserObject(
      rt_graph(graph), reinterpret_cast<cudaUserObject_t>(object), count));
}

CUresult CUDAAPI cuGraphConditionalHandleCreate(
    cuuint64_t *pHandle_out, CUgraph hGraph, CUcontext ctx,
    unsigned int defaultLaunchValue, unsigned int flags) {
  if (!pHandle_out) return CUDA_ERROR_INVALID_VALUE;
  CUresult checked =
      check_ctx(ctx, "cuGraphConditionalHandleCreate: foreign context");
  if (checked != CUDA_SUCCESS) return checked;
  cudaGraphConditionalHandle handle = 0;
  CUresult result = map_error(cudaGraphConditionalHandleCreate(
      &handle, rt_graph(hGraph), defaultLaunchValue, flags));
  *pHandle_out = static_cast<cuuint64_t>(handle);
  return result;
}

// -- Graph memory attributes ------------------------------------------------
// Graph memory is not separately reserved in the simulator (nodes
// replay through the ordinary stream queue), so usage reads as zero
// and trim is a no-op, matching the runtime layer.

CUresult CUDAAPI cuDeviceGetGraphMemAttribute(CUdevice device, int attr,
                                              void *value) {
  if (device != 0) return CUDA_ERROR_INVALID_DEVICE;
  return map_error(cudaDeviceGetGraphMemAttribute(
      device, static_cast<cudaGraphMemAttributeType>(attr), value));
}
CUresult CUDAAPI cuDeviceSetGraphMemAttribute(CUdevice device, int attr,
                                              void *value) {
  if (device != 0) return CUDA_ERROR_INVALID_DEVICE;
  return map_error(cudaDeviceSetGraphMemAttribute(
      device, static_cast<cudaGraphMemAttributeType>(attr), value));
}
CUresult CUDAAPI cuDeviceGraphMemTrim(CUdevice device) {
  if (device != 0) return CUDA_ERROR_INVALID_DEVICE;
  return map_error(cudaDeviceGraphMemTrim(device));
}

// -- Stream capture ---------------------------------------------------------
// Capture state lives in the runtime layer, so work issued through
// either API on a capturing stream is recorded into the same graph.

CUresult CUDAAPI cuThreadExchangeStreamCaptureMode(
    CUstreamCaptureMode *mode) {
  if (!mode) return CUDA_ERROR_INVALID_VALUE;
  enum cudaStreamCaptureMode rt_mode =
      static_cast<enum cudaStreamCaptureMode>(*mode);
  CUresult result = map_error(cudaThreadExchangeStreamCaptureMode(&rt_mode));
  if (result == CUDA_SUCCESS)
    *mode = static_cast<CUstreamCaptureMode>(rt_mode);
  return result;
}
static CUresult begin_capture_drv(CUstream hStream,
                                  CUstreamCaptureMode mode) {
  return map_error(cudaStreamBeginCapture(
      rt_stream(hStream), static_cast<enum cudaStreamCaptureMode>(mode)));
}
// Legacy unversioned symbol: no mode argument (global capture).
CUresult CUDAAPI cuStreamBeginCapture(CUstream hStream) {
  return begin_capture_drv(hStream, CU_STREAM_CAPTURE_MODE_GLOBAL);
}
CUresult CUDAAPI cuStreamBeginCapture_v2(CUstream hStream,
                                         CUstreamCaptureMode mode) {
  return begin_capture_drv(hStream, mode);
}
CUresult CUDAAPI cuStreamBeginCapture_ptsz(CUstream hStream) {
  return begin_capture_drv(hStream, CU_STREAM_CAPTURE_MODE_GLOBAL);
}
CUresult CUDAAPI cuStreamBeginCapture_v2_ptsz(CUstream hStream,
                                              CUstreamCaptureMode mode) {
  return begin_capture_drv(hStream, mode);
}
CUresult CUDAAPI cuStreamBeginCaptureToGraph(CUstream hStream, CUgraph hGraph,
                                             const CUgraphNode *dependencies,
                                             const EdgeData *dependencyData,
                                             size_t numDependencies,
                                             CUstreamCaptureMode mode) {
  CUresult edges = check_edge_data(
      dependencyData, numDependencies,
      "cuStreamBeginCaptureToGraph: non-default dependency ports are "
      "not supported");
  if (edges != CUDA_SUCCESS) return edges;
  return map_error(cudaStreamBeginCaptureToGraph(
      rt_stream(hStream), rt_graph(hGraph), rt_deps(dependencies), nullptr,
      numDependencies, static_cast<enum cudaStreamCaptureMode>(mode)));
}
CUresult CUDAAPI cuStreamBeginCaptureToGraph_ptsz(
    CUstream hStream, CUgraph hGraph, const CUgraphNode *dependencies,
    const EdgeData *dependencyData, size_t numDependencies,
    CUstreamCaptureMode mode) {
  return cuStreamBeginCaptureToGraph(hStream, hGraph, dependencies,
                                     dependencyData, numDependencies, mode);
}
CUresult CUDAAPI cuStreamEndCapture(CUstream hStream, CUgraph *phGraph) {
  if (!phGraph) return CUDA_ERROR_INVALID_VALUE;
  cudaGraph_t graph = nullptr;
  CUresult result =
      map_error(cudaStreamEndCapture(rt_stream(hStream), &graph));
  *phGraph = drv_graph(graph);
  return result;
}
CUresult CUDAAPI cuStreamEndCapture_ptsz(CUstream hStream, CUgraph *phGraph) {
  return cuStreamEndCapture(hStream, phGraph);
}
CUresult CUDAAPI cuStreamIsCapturing(CUstream hStream,
                                     CUstreamCaptureStatus *captureStatus) {
  if (!captureStatus) return CUDA_ERROR_INVALID_VALUE;
  enum cudaStreamCaptureStatus status;
  CUresult result =
      map_error(cudaStreamIsCapturing(rt_stream(hStream), &status));
  if (result == CUDA_SUCCESS)
    *captureStatus = static_cast<CUstreamCaptureStatus>(status);
  return result;
}
CUresult CUDAAPI cuStreamIsCapturing_ptsz(
    CUstream hStream, CUstreamCaptureStatus *captureStatus) {
  return cuStreamIsCapturing(hStream, captureStatus);
}
CUresult CUDAAPI cuStreamGetCaptureInfo(CUstream hStream,
                                        CUstreamCaptureStatus *captureStatus_out,
                                        cuuint64_t *id_out) {
  if (!captureStatus_out) return CUDA_ERROR_INVALID_VALUE;
  enum cudaStreamCaptureStatus status;
  CUresult result = map_error(cudaStreamGetCaptureInfo_v2(
      rt_stream(hStream), &status, id_out, nullptr, nullptr, nullptr));
  if (result == CUDA_SUCCESS)
    *captureStatus_out = static_cast<CUstreamCaptureStatus>(status);
  return result;
}
CUresult CUDAAPI cuStreamGetCaptureInfo_v2(
    CUstream hStream, CUstreamCaptureStatus *captureStatus_out, cuuint64_t *id_out,
    CUgraph *graph_out, const CUgraphNode **dependencies_out,
    size_t *numDependencies_out) {
  if (!captureStatus_out) return CUDA_ERROR_INVALID_VALUE;
  enum cudaStreamCaptureStatus status;
  cudaGraph_t graph = nullptr;
  const cudaGraphNode_t *deps = nullptr;
  CUresult result = map_error(cudaStreamGetCaptureInfo_v2(
      rt_stream(hStream), &status, id_out, graph_out ? &graph : nullptr,
      dependencies_out ? &deps : nullptr, numDependencies_out));
  if (result == CUDA_SUCCESS) {
    *captureStatus_out = static_cast<CUstreamCaptureStatus>(status);
    if (graph_out) *graph_out = drv_graph(graph);
    if (dependencies_out)
      *dependencies_out = reinterpret_cast<const CUgraphNode *>(deps);
  }
  return result;
}
CUresult CUDAAPI cuStreamGetCaptureInfo_v3(
    CUstream hStream, CUstreamCaptureStatus *captureStatus_out, cuuint64_t *id_out,
    CUgraph *graph_out, const CUgraphNode **dependencies_out,
    const EdgeData **edgeData_out, size_t *numDependencies_out) {
  // Edge annotations are all default ports; hand out a zeroed array
  // sized to the dependency count, valid until the next call on this
  // thread (the same lifetime CUDA gives the dependencies array).
  static thread_local std::vector<EdgeData> edge_storage;
  CUresult result = cuStreamGetCaptureInfo_v2(
      hStream, captureStatus_out, id_out, graph_out, dependencies_out,
      numDependencies_out);
  if (edgeData_out) {
    const size_t count =
        (result == CUDA_SUCCESS && numDependencies_out)
            ? *numDependencies_out
            : 0;
    edge_storage.assign(count, EdgeData{});
    *edgeData_out = count ? edge_storage.data() : nullptr;
  }
  return result;
}
CUresult CUDAAPI cuStreamGetCaptureInfo_ptsz(CUstream hStream,
                                             CUstreamCaptureStatus *captureStatus_out,
                                             cuuint64_t *id_out) {
  return cuStreamGetCaptureInfo(hStream, captureStatus_out, id_out);
}
CUresult CUDAAPI cuStreamGetCaptureInfo_v2_ptsz(
    CUstream hStream, CUstreamCaptureStatus *captureStatus_out, cuuint64_t *id_out,
    CUgraph *graph_out, const CUgraphNode **dependencies_out,
    size_t *numDependencies_out) {
  return cuStreamGetCaptureInfo_v2(hStream, captureStatus_out, id_out,
                                   graph_out, dependencies_out,
                                   numDependencies_out);
}
CUresult CUDAAPI cuStreamGetCaptureInfo_v3_ptsz(
    CUstream hStream, CUstreamCaptureStatus *captureStatus_out, cuuint64_t *id_out,
    CUgraph *graph_out, const CUgraphNode **dependencies_out,
    const EdgeData **edgeData_out, size_t *numDependencies_out) {
  return cuStreamGetCaptureInfo_v3(hStream, captureStatus_out, id_out,
                                   graph_out, dependencies_out, edgeData_out,
                                   numDependencies_out);
}
CUresult CUDAAPI cuStreamUpdateCaptureDependencies(CUstream hStream,
                                                   CUgraphNode *dependencies,
                                                   size_t numDependencies,
                                                   unsigned int flags) {
  return map_error(cudaStreamUpdateCaptureDependencies(
      rt_stream(hStream),
      reinterpret_cast<cudaGraphNode_t *>(dependencies), numDependencies,
      flags));
}
CUresult CUDAAPI cuStreamUpdateCaptureDependencies_v2(
    CUstream hStream, CUgraphNode *dependencies,
    const EdgeData *dependencyData, size_t numDependencies,
    unsigned int flags) {
  CUresult edges = check_edge_data(
      dependencyData, numDependencies,
      "cuStreamUpdateCaptureDependencies: non-default dependency "
      "ports are not supported");
  if (edges != CUDA_SUCCESS) return edges;
  return cuStreamUpdateCaptureDependencies(hStream, dependencies,
                                           numDependencies, flags);
}
CUresult CUDAAPI cuStreamUpdateCaptureDependencies_ptsz(
    CUstream hStream, CUgraphNode *dependencies, size_t numDependencies,
    unsigned int flags) {
  return cuStreamUpdateCaptureDependencies(hStream, dependencies,
                                           numDependencies, flags);
}
CUresult CUDAAPI cuStreamUpdateCaptureDependencies_v2_ptsz(
    CUstream hStream, CUgraphNode *dependencies,
    const EdgeData *dependencyData, size_t numDependencies,
    unsigned int flags) {
  return cuStreamUpdateCaptureDependencies_v2(
      hStream, dependencies, dependencyData, numDependencies, flags);
}

// Per-thread-default-stream spellings of the stream-taking entry points.
__host__ cudaError_t CUDARTAPI cudaStreamBeginCapture_ptsz(
    cudaStream_t stream, enum cudaStreamCaptureMode mode) {
  return cudaStreamBeginCapture(stream, mode);
}
__host__ cudaError_t CUDARTAPI cudaStreamBeginCaptureToGraph_ptsz(
    cudaStream_t stream, cudaGraph_t graph,
    const cudaGraphNode_t *dependencies,
    const cudaGraphEdgeData *dependencyData, size_t numDependencies,
    enum cudaStreamCaptureMode mode) {
  return cudaStreamBeginCaptureToGraph(stream, graph, dependencies,
                                       dependencyData, numDependencies,
                                       mode);
}
__host__ cudaError_t CUDARTAPI cudaStreamEndCapture_ptsz(
    cudaStream_t stream, cudaGraph_t *pGraph) {
  return cudaStreamEndCapture(stream, pGraph);
}
__host__ cudaError_t CUDARTAPI cudaStreamIsCapturing_ptsz(
    cudaStream_t stream, enum cudaStreamCaptureStatus *pCaptureStatus) {
  return cudaStreamIsCapturing(stream, pCaptureStatus);
}
__host__ cudaError_t CUDARTAPI cudaStreamGetCaptureInfo_v2_ptsz(
    cudaStream_t stream, enum cudaStreamCaptureStatus *captureStatus_out,
    cuuint64_t *id_out, cudaGraph_t *graph_out,
    const cudaGraphNode_t **dependencies_out,
    size_t *numDependencies_out) {
  return cudaStreamGetCaptureInfo_v2(stream, captureStatus_out, id_out,
                                     graph_out, dependencies_out,
                                     numDependencies_out);
}
__host__ cudaError_t CUDARTAPI cudaStreamGetCaptureInfo_v3_ptsz(
    cudaStream_t stream, enum cudaStreamCaptureStatus *captureStatus_out,
    cuuint64_t *id_out, cudaGraph_t *graph_out,
    const cudaGraphNode_t **dependencies_out,
    const cudaGraphEdgeData **edgeData_out, size_t *numDependencies_out) {
  return cudaStreamGetCaptureInfo_v3(stream, captureStatus_out, id_out,
                                     graph_out, dependencies_out,
                                     edgeData_out, numDependencies_out);
}
__host__ cudaError_t CUDARTAPI cudaStreamUpdateCaptureDependencies_ptsz(
    cudaStream_t stream, cudaGraphNode_t *dependencies,
    size_t numDependencies, unsigned int flags) {
  return cudaStreamUpdateCaptureDependencies(stream, dependencies,
                                             numDependencies, flags);
}
__host__ cudaError_t CUDARTAPI cudaStreamUpdateCaptureDependencies_v2_ptsz(
    cudaStream_t stream, cudaGraphNode_t *dependencies,
    const cudaGraphEdgeData *dependencyData, size_t numDependencies,
    unsigned int flags) {
  return cudaStreamUpdateCaptureDependencies_v2(
      stream, dependencies, dependencyData, numDependencies, flags);
}
__host__ cudaError_t CUDARTAPI cudaLaunchHostFunc_ptsz(cudaStream_t stream,
                                                       cudaHostFn_t fn,
                                                       void *userData) {
  return cudaLaunchHostFunc(stream, fn, userData);
}
__host__ cudaError_t CUDARTAPI cudaStreamAddCallback_ptsz(
    cudaStream_t stream, cudaStreamCallback_t callback, void *userData,
    unsigned int flags) {
  return cudaStreamAddCallback(stream, callback, userData, flags);
}
__host__ cudaError_t CUDARTAPI cudaGraphLaunch_ptsz(
    cudaGraphExec_t graphExec, cudaStream_t stream) {
  return cudaGraphLaunch(graphExec, stream);
}
__host__ cudaError_t CUDARTAPI cudaGraphUpload_ptsz(
    cudaGraphExec_t graphExec, cudaStream_t stream) {
  return cudaGraphUpload(graphExec, stream);
}
__host__ cudaError_t CUDARTAPI cudaGraphInstantiateWithParams_ptsz(
    cudaGraphExec_t *pGraphExec, cudaGraph_t graph,
    cudaGraphInstantiateParams *instantiateParams) {
  return cudaGraphInstantiateWithParams(pGraphExec, graph,
                                        instantiateParams);
}

}  // extern "C"
