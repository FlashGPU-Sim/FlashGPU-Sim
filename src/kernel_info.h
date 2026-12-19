#ifndef KERNEL_INFO_INCLUDED
#define KERNEL_INFO_INCLUDED

#include <assert.h>
#include <list>
#include <map>
#include <string>
#include "gpgpu-sim/flash/frontend/launch_types.h"

#include <mutex>
#ifdef FLASH_GPGPU_SIM_OMP
#include <shared_mutex>
#endif

// Forward declarations
class function_info;
class ptx_thread_info;
class memory_space;
struct CUstream_st;
struct cudaArray;
struct textureInfo;

#if !defined(__VECTOR_TYPES_H__)
#include "vector_types.h"
#endif
struct dim3comp {
  bool operator()(const dim3 &a, const dim3 &b) const {
    if (a.z < b.z)
      return true;
    else if (a.y < b.y)
      return true;
    else if (a.x < b.x)
      return true;
    else
      return false;
  }
};

// Linear CTA order: x, then y, then z. Past the last id, z == bound.z.
inline void increment_x_then_y_then_z(dim3 &i, const dim3 &bound) {
  i.x++;
  if (i.x >= bound.x) {
    i.x = 0;
    i.y++;
    if (i.y >= bound.y) {
      i.y = 0;
      if (i.z < bound.z) i.z++;
    }
  }
}

// Cluster launches walk the next rank inside the cluster (x, then y, then z),
// then the next cluster the same way. A zero extent is 1. A grid that is not
// a multiple of the cluster keeps the linear order. Past the last CTA, x ==
// grid.x so no_more_ctas_to_run() is true. Host tests call this directly.
inline void step_next_cta(dim3 &cta, const dim3 &grid, const dim3 &cluster,
                          bool cluster_launch) {
  const unsigned cx = cluster.x ? cluster.x : 1u;
  const unsigned cy = cluster.y ? cluster.y : 1u;
  const unsigned cz = cluster.z ? cluster.z : 1u;
  const bool divisible = cluster_launch && grid.x && grid.y && grid.z &&
                         (grid.x % cx) == 0 && (grid.y % cy) == 0 &&
                         (grid.z % cz) == 0;
  if (!divisible) {
    increment_x_then_y_then_z(cta, grid);
    return;
  }
  unsigned rx = cta.x % cx;
  unsigned ry = cta.y % cy;
  unsigned rz = cta.z % cz;
  unsigned ox = cta.x - rx;
  unsigned oy = cta.y - ry;
  unsigned oz = cta.z - rz;
  rx++;
  if (rx >= cx) {
    rx = 0;
    ry++;
    if (ry >= cy) {
      ry = 0;
      rz++;
      if (rz >= cz) {
        rz = 0;
        ox += cx;
        if (ox >= grid.x) {
          ox = 0;
          oy += cy;
          if (oy >= grid.y) {
            oy = 0;
            oz += cz;
            if (oz >= grid.z) {
              cta.x = grid.x;
              cta.y = 0;
              cta.z = 0;
              return;
            }
          }
        }
      }
    }
  }
  cta.x = ox + rx;
  cta.y = oy + ry;
  cta.z = oz + rz;
}

/**
 * ! This is shared among all simulator threads and causes race conditions.
 * ! So far, the issue_block2core() is not in parallel region, so CTA allocation
 * ! is fine. However, thread exiting has race conditions as the call chain:
 * !
 * ! gpgpu_sim::cycle() ->
 * ! // Parallel region starts
 * ! simt_core_cluster::core_cycle() ->
 * ! shader_core_ctx::cycle() ->
 * ! shader_core_ctx::fetch() ->
 * ! shader_core_ctx::register_cta_thread_exit() ->
 * ! kernel->dec_running()
 *
 * ! dec_running() returns the zero transition while holding the mutex so only
 * ! one simulator thread can publish kernel completion.
 */
class kernel_info_t {
public:
  kernel_info_t(dim3 gridDim, dim3 blockDim, class function_info *entry,
                unsigned long long streamID);
  kernel_info_t(dim3 gridDim, dim3 blockDim, std::string kernel_name,
                class gpgpu_context *context, unsigned long long streamID,
                unsigned sass_fatbin_handle);
  kernel_info_t(
      dim3 gridDim, dim3 blockDim, class function_info *entry,
      std::map<std::string, const struct cudaArray *> nameToCudaArray,
      std::map<std::string, const struct textureInfo *> nameToTextureInfo,
      unsigned long long streamID = 0);
  ~kernel_info_t();

  void inc_running() { m_num_cores_running++; }
  bool dec_running() {
#ifdef FLASH_GPGPU_SIM_OMP
    std::unique_lock<std::shared_mutex> lock(m_mutex);
#endif
    assert(m_num_cores_running > 0);
    m_num_cores_running--;
    return m_num_cores_running == 0;
  }
  bool running() const {
#ifdef FLASH_GPGPU_SIM_OMP
    std::shared_lock<std::shared_mutex> lock(m_mutex);
#endif
    return m_num_cores_running > 0;
  }
  bool done() const { return no_more_ctas_to_run() && !running(); }
  class function_info *entry() { return m_kernel_entry; }
  const class function_info *entry() const { return m_kernel_entry; }

  size_t num_blocks() const {
    return m_grid_dim.x * m_grid_dim.y * m_grid_dim.z;
  }

  size_t threads_per_cta() const {
    return m_block_dim.x * m_block_dim.y * m_block_dim.z;
  }

  dim3 get_grid_dim() const { return m_grid_dim; }
  dim3 get_cta_dim() const { return m_block_dim; }

  void increment_cta_id() {
    std::lock_guard<std::recursive_mutex> lock(m_next_cta_mutex);
    step_next_cta(m_next_cta, m_grid_dim, m_cluster_dim, m_is_cluster_launch);
    m_next_tid.x = 0;
    m_next_tid.y = 0;
    m_next_tid.z = 0;
  }

  // Cluster Launch Control: atomically cancel the next not-yet-issued
  // CTA cluster (a single CTA for ordinary launches) and report its
  // first CTA id. Canceled CTAs are skipped by the issue cursor and
  // never run. Returns false when no cluster remains to cancel: the
  // grid is exhausted, or the next CTA belongs to a partially issued
  // cluster that has already started (later clusters then remain for
  // normal issue or a later request). Safe to call concurrently from
  // functional execution on multiple SMs.
  bool try_cancel_next_cluster(dim3 *first_ctaid) {
    if (first_ctaid == nullptr) return false;
    std::lock_guard<std::recursive_mutex> lock(m_next_cta_mutex);
    if (no_more_ctas_to_run()) return false;
    unsigned long long ctas_to_skip = 1;
    if (m_is_cluster_launch) {
      const unsigned cx = m_cluster_dim.x ? m_cluster_dim.x : 1u;
      const unsigned cy = m_cluster_dim.y ? m_cluster_dim.y : 1u;
      const unsigned cz = m_cluster_dim.z ? m_cluster_dim.z : 1u;
      // A cluster launch requires grid dimensions that are multiples
      // of the cluster dimensions; decline rather than cancel a
      // partial cluster at a grid edge.
      if ((m_grid_dim.x % cx) != 0 || (m_grid_dim.y % cy) != 0 ||
          (m_grid_dim.z % cz) != 0) {
        return false;
      }
      if ((m_next_cta.x % cx) != 0 || (m_next_cta.y % cy) != 0 ||
          (m_next_cta.z % cz) != 0) {
        return false;
      }
      ctas_to_skip = static_cast<unsigned long long>(cx) * cy * cz;
    }
    *first_ctaid = m_next_cta;
    for (unsigned long long i = 0; i < ctas_to_skip && !no_more_ctas_to_run(); i++) {
      step_next_cta(m_next_cta, m_grid_dim, m_cluster_dim,
                    m_is_cluster_launch);
    }
    m_next_tid.x = 0;
    m_next_tid.y = 0;
    m_next_tid.z = 0;
    return true;
  }
  dim3 get_next_cta_id() const {
    std::lock_guard<std::recursive_mutex> lock(m_next_cta_mutex);
    return m_next_cta;
  }
  unsigned get_next_cta_id_single() const {
    std::lock_guard<std::recursive_mutex> lock(m_next_cta_mutex);
    return m_next_cta.x + m_grid_dim.x * m_next_cta.y +
           m_grid_dim.x * m_grid_dim.y * m_next_cta.z;
  }
  bool no_more_ctas_to_run() const {
    std::lock_guard<std::recursive_mutex> lock(m_next_cta_mutex);
    return (m_next_cta.x >= m_grid_dim.x || m_next_cta.y >= m_grid_dim.y ||
            m_next_cta.z >= m_grid_dim.z);
  }

  void increment_thread_id() {
    increment_x_then_y_then_z(m_next_tid, m_block_dim);
  }
  dim3 get_next_thread_id_3d() const { return m_next_tid; }
  unsigned get_next_thread_id() const {
    return m_next_tid.x + m_block_dim.x * m_next_tid.y +
           m_block_dim.x * m_block_dim.y * m_next_tid.z;
  }
  bool more_threads_in_cta() const {
    return m_next_tid.z < m_block_dim.z && m_next_tid.y < m_block_dim.y &&
           m_next_tid.x < m_block_dim.x;
  }
  unsigned get_uid() const { return m_uid; }
  unsigned long long get_streamID() const { return m_streamID; }
  std::string get_name() const { return name(); }
  std::string name() const;
  unsigned get_sass_fatbin_handle() const { return m_sass_fatbin_handle; }
  flash_gpgpu_sim::frontend_kind frontend() const { return m_frontend; }
  bool uses_sass_frontend() const {
    return frontend() == flash_gpgpu_sim::frontend_kind::sass;
  }
  void set_resource_usage(flash_gpgpu_sim::kernel_resource_usage resources);
  flash_gpgpu_sim::kernel_resource_usage resource_usage() const;
  unsigned registers_per_thread() const;
  unsigned static_shared_memory() const;
  unsigned local_memory_per_thread() const;
  unsigned stack_size_per_thread() const;

  std::list<class ptx_thread_info *> &active_threads() {
    return m_active_threads;
  }
  class memory_space *get_param_memory() { return m_param_mem; }

  // The following functions access texture bindings present at the kernel's
  // launch

  const struct cudaArray *get_texarray(const std::string &texname) const {
    std::map<std::string, const struct cudaArray *>::const_iterator t =
        m_NameToCudaArray.find(texname);
    assert(t != m_NameToCudaArray.end());
    return t->second;
  }

  const struct textureInfo *get_texinfo(const std::string &texname) const {
    std::map<std::string, const struct textureInfo *>::const_iterator t =
        m_NameToTextureInfo.find(texname);
    assert(t != m_NameToTextureInfo.end());
    return t->second;
  }

private:
  kernel_info_t(const kernel_info_t &);  // disable copy constructor
  void operator=(const kernel_info_t &); // disable copy operator

  class function_info *m_kernel_entry;
  std::string m_kernel_name;
  unsigned m_sass_fatbin_handle = 0;
  flash_gpgpu_sim::frontend_kind m_frontend = flash_gpgpu_sim::frontend_kind::ptx;
  bool m_has_resources = false;
  flash_gpgpu_sim::kernel_resource_usage m_resources;

  unsigned m_uid; // Kernel ID
  unsigned long long m_streamID;

  // These maps contain the snapshot of the texture mappings at kernel launch
  std::map<std::string, const struct cudaArray *> m_NameToCudaArray;
  std::map<std::string, const struct textureInfo *> m_NameToTextureInfo;

  dim3 m_grid_dim;
  dim3 m_block_dim;
  dim3 m_next_cta;
  dim3 m_next_tid;
  // Serializes issue-cursor advances (CTA issue vs. CLC cancellation).
  mutable std::recursive_mutex m_next_cta_mutex;

  unsigned m_num_cores_running;

  std::list<class ptx_thread_info *> m_active_threads;
  class memory_space *m_param_mem;

#ifdef FLASH_GPGPU_SIM_OMP
  mutable std::shared_mutex m_mutex;
#endif

  // dynamic shared memory specified at kernel launch (bytes per CTA)
  unsigned m_dynamic_smem;

public:
  // Jin: parent and child kernel management for CDP
  void set_parent(kernel_info_t *parent, dim3 parent_ctaid, dim3 parent_tid);
  void set_child(kernel_info_t *child);
  void remove_child(kernel_info_t *child);
  bool is_finished();
  bool children_all_finished();
  void notify_parent_finished();
  CUstream_st *create_stream_cta(dim3 ctaid);
  CUstream_st *get_default_stream_cta(dim3 ctaid);
  bool cta_has_stream(dim3 ctaid, CUstream_st *stream);
  void destroy_cta_streams();
  void print_parent_info();
  kernel_info_t *get_parent() { return m_parent_kernel; }

private:
  kernel_info_t *m_parent_kernel;
  dim3 m_parent_ctaid;
  dim3 m_parent_tid;
  std::list<kernel_info_t *> m_child_kernels; // child kernel launched
  std::map<dim3, std::list<CUstream_st *>, dim3comp>
      m_cta_streams; // streams created in each CTA

  // Jin: kernel timing
public:
  unsigned long long launch_cycle;
  unsigned long long start_cycle;
  unsigned long long end_cycle;
  unsigned m_launch_latency;

  mutable bool cache_config_set;

  unsigned m_kernel_TB_latency; // this used for any CPU-GPU kernel latency and
                                // counted in the gpu_cycle
  // Dynamic shared memory per CTA (specified at launch)
  void set_dynamic_smem(unsigned bytes) { m_dynamic_smem = bytes; }
  unsigned get_dynamic_smem() const { return m_dynamic_smem; }

  // Thread Block Cluster launch metadata (Hopper/Blackwell cooperative clusters).
  // Non-cluster launches leave m_is_cluster_launch=false and m_ctas_per_cluster=1.
  void set_cluster_launch(dim3 cluster_dim) {
    m_is_cluster_launch = true;
    m_cluster_dim = cluster_dim;
    unsigned prod = cluster_dim.x * cluster_dim.y * cluster_dim.z;
    m_ctas_per_cluster = prod > 0 ? prod : 1;
  }
  void clear_cluster_launch() {
    m_is_cluster_launch = false;
    m_cluster_dim = dim3(0, 0, 0);
    m_ctas_per_cluster = 1;
  }
  bool is_cluster_launch() const { return m_is_cluster_launch; }
  dim3 get_cluster_dim() const { return m_cluster_dim; }
  unsigned get_ctas_per_cluster() const { return m_ctas_per_cluster; }

  // Pending TB-cluster co-residency while issuing CTAs of one cluster.
  // When open, subsequent CTAs of this TB cluster must go to m_open_tb_phys_cluster.
  bool has_open_tb_cluster() const { return m_open_tb_remaining > 0; }
  unsigned open_tb_phys_cluster() const { return m_open_tb_phys_cluster; }
  unsigned open_tb_cluster_group() const { return m_open_tb_cluster_group; }
  unsigned open_tb_remaining() const { return m_open_tb_remaining; }
  void open_tb_cluster(unsigned phys_cluster, unsigned group,
                       unsigned remaining) {
    m_open_tb_phys_cluster = phys_cluster;
    m_open_tb_cluster_group = group;
    m_open_tb_remaining = remaining;
  }
  void consume_open_tb_cta() {
    if (m_open_tb_remaining > 0) m_open_tb_remaining--;
  }
  void clear_open_tb_cluster() {
    m_open_tb_remaining = 0;
    m_open_tb_phys_cluster = (unsigned)-1;
    m_open_tb_cluster_group = (unsigned)-1;
  }

private:
  bool m_is_cluster_launch = false;
  dim3 m_cluster_dim = dim3(0, 0, 0);
  unsigned m_ctas_per_cluster = 1;
  unsigned m_open_tb_phys_cluster = (unsigned)-1;
  unsigned m_open_tb_cluster_group = (unsigned)-1;
  unsigned m_open_tb_remaining = 0;
};

#endif // #ifndef KERNEL_INFO_INCLUDED
