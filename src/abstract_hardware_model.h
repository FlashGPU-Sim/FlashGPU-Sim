// Copyright (c) 2009-2021, Tor M. Aamodt, Inderpreet Singh, Vijay Kandiah,
// Nikos Hardavellas, Mahmoud Khairy, Junrui Pan, Timothy G. Rogers The
// University of British Columbia, Northwestern University, Purdue University
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
// this
//    list of conditions and the following disclaimer;
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution;
// 3. Neither the names of The University of British Columbia, Northwestern
//    University nor the names of their contributors may be used to
//    endorse or promote products derived from this software without specific
//    prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#ifndef ABSTRACT_HARDWARE_MODEL_INCLUDED
#define ABSTRACT_HARDWARE_MODEL_INCLUDED

// Forward declarations
class gpgpu_sim;
class kernel_info_t;
class gpgpu_context;

// Set a hard limit of 32 CTAs per shader [cuda only has 8]
#define MAX_CTA_PER_SHADER 32
#define MAX_BARRIERS_PER_CTA 16

// After expanding the vector input and output operands
#define MAX_INPUT_VALUES 24
#define MAX_OUTPUT_VALUES 8

enum _memory_space_t {
  undefined_space = 0,
  reg_space,
  local_space,
  shared_space,
  sstarr_space,
  param_space_unclassified,
  param_space_kernel, /* global to all threads in a kernel : read-only */
  param_space_local,  /* local to a thread : read-writable */
  const_space,
  tex_space,
  surf_space,
  global_space,
  generic_space,
  instruction_space
};

#ifndef COEFF_STRUCT
#define COEFF_STRUCT

struct PowerscalingCoefficients {
  double int_coeff;
  double int_mul_coeff;
  double int_mul24_coeff;
  double int_mul32_coeff;
  double int_div_coeff;
  double fp_coeff;
  double dp_coeff;
  double fp_mul_coeff;
  double fp_div_coeff;
  double dp_mul_coeff;
  double dp_div_coeff;
  double sqrt_coeff;
  double log_coeff;
  double sin_coeff;
  double exp_coeff;
  double tensor_coeff;
  double tex_coeff;
};
#endif

enum FuncCache {
  FuncCachePreferNone = 0,
  FuncCachePreferShared = 1,
  FuncCachePreferL1 = 2
};

enum AdaptiveCache { FIXED = 0, ADAPTIVE_CACHE = 1 };

#include "parallel_sim_util.h"

#ifdef __cplusplus

#include <stdio.h>
#include <string.h>
#include <set>

typedef unsigned long long new_addr_type;
typedef unsigned long long cudaTextureObject_t;
typedef unsigned long long address_type;
typedef unsigned long long addr_t;

// the following are operations the timing model can see
#define SPECIALIZED_UNIT_NUM 8
#define SPEC_UNIT_START_ID 100

enum uarch_op_t {
  NO_OP = -1,
  ALU_OP = 1,
  SFU_OP,
  TENSOR_CORE_OP,
  DP_OP,
  SP_OP,
  INTP_OP,
  ALU_SFU_OP,
  LOAD_OP,
  TENSOR_CORE_LOAD_OP,
  TENSOR_CORE_STORE_OP,
  TENSOR_MEMORY_ACCELERATOR_OP,
  ASYNC_COPY_OP,
  TENSOR_MAP_OP,
  STORE_OP,
  BRANCH_OP,
  BARRIER_OP,
  MBARRIER_OP,
  MEMORY_BARRIER_OP,
  CALL_OPS,
  RET_OPS,
  EXIT_OPS,
  SPECIALIZED_UNIT_1_OP = SPEC_UNIT_START_ID,
  SPECIALIZED_UNIT_2_OP,
  SPECIALIZED_UNIT_3_OP,
  SPECIALIZED_UNIT_4_OP,
  SPECIALIZED_UNIT_5_OP,
  SPECIALIZED_UNIT_6_OP,
  SPECIALIZED_UNIT_7_OP,
  SPECIALIZED_UNIT_8_OP
};
typedef enum uarch_op_t op_type;

enum uarch_bar_t { NOT_BAR = -1, SYNC = 1, ARRIVE, RED };
typedef enum uarch_bar_t barrier_type;

enum uarch_red_t { NOT_RED = -1, POPC_RED = 1, AND_RED, OR_RED };
typedef enum uarch_red_t reduction_type;

enum uarch_operand_type_t { UN_OP = -1, INT_OP, FP_OP };
typedef enum uarch_operand_type_t types_of_operands;

enum special_operations_t {
  OTHER_OP,
  INT__OP,
  INT_MUL24_OP,
  INT_MUL32_OP,
  INT_MUL_OP,
  INT_DIV_OP,
  FP_MUL_OP,
  FP_DIV_OP,
  FP__OP,
  FP_SQRT_OP,
  FP_LG_OP,
  FP_SIN_OP,
  FP_EXP_OP,
  DP_MUL_OP,
  DP_DIV_OP,
  DP___OP,
  TENSOR__OP,
  TEX__OP
};

typedef enum special_operations_t
    special_ops;  // Required to identify for the power model
enum operation_pipeline_t {
  UNKOWN_OP,
  SP__OP,
  DP__OP,
  INTP__OP,
  SFU__OP,
  TENSOR_CORE__OP,
  TENSOR_MAP__OP,
  CP_ASYNC__OP,
  MEM__OP,
  SPECIALIZED__OP,
};
typedef enum operation_pipeline_t operation_pipeline;
enum mem_operation_t { NOT_TEX, TEX };
typedef enum mem_operation_t mem_operation;

enum _memory_op_t { no_memory_op = 0, memory_load, memory_store };

#include <assert.h>
#include <stdlib.h>
#include <algorithm>
#include <bitset>
#include <cstdint>
#include <deque>
#include <list>
#include <map>
#include <vector>

// Jin: child kernel information for CDP
#include "stream_manager.h"
class stream_manager;
struct CUstream_st;
// extern stream_manager * g_stream_manager;
// support for pinned memories added
extern std::map<void *, void **> pinned_memory;
extern std::map<void *, size_t> pinned_memory_size;

#include "kernel_info.h"

class core_config {
 public:
  core_config(gpgpu_context *ctx) {
    gpgpu_ctx = ctx;
    m_valid = false;
    num_shmem_bank = 16;
    shmem_limited_broadcast = false;
    shmem_load_min_dispatch_cycles = 1;
    shmem_store_min_dispatch_cycles = 1;
    ldmatrix_min_dispatch_cycles = 1;
    shmem_data_wavefronts_per_cycle = 1;
    shmem_matrix_store_data_wavefronts_per_cycle = 0;
    shmem_mio_load_initiation_interval = 1;
    gpgpu_shmem_sizeDefault = (unsigned)-1;
    gpgpu_shmem_sizePrefL1 = (unsigned)-1;
    gpgpu_shmem_sizePrefShared = (unsigned)-1;
    max_dynamic_smem_prefer_occupancy_carveout = false;
  }
  virtual void init() = 0;

  bool m_valid;
  unsigned warp_size;
  // backward pointer
  class gpgpu_context *gpgpu_ctx;

  // off-chip memory request architecture parameters
  int gpgpu_coalesce_arch;

  // shared memory bank conflict checking parameters
  bool shmem_limited_broadcast;
  static const address_type WORD_SIZE = 4;
  unsigned num_shmem_bank;
  unsigned shmem_data_wavefronts_per_cycle;
  unsigned shmem_matrix_store_data_wavefronts_per_cycle;
  unsigned shmem_mio_load_initiation_interval;
  unsigned shmem_bank_func(address_type addr) const {
    return ((addr / WORD_SIZE) % num_shmem_bank);
  }
  unsigned mem_warp_parts;
  unsigned shmem_load_min_dispatch_cycles;
  unsigned shmem_store_min_dispatch_cycles;
  unsigned ldmatrix_min_dispatch_cycles;
  mutable unsigned gpgpu_shmem_size;
  char *gpgpu_shmem_option;
  std::vector<unsigned> shmem_opt_list;
  unsigned gpgpu_shmem_sizeDefault;
  unsigned gpgpu_shmem_sizePrefL1;
  unsigned gpgpu_shmem_sizePrefShared;
  bool max_dynamic_smem_prefer_occupancy_carveout;
  unsigned mem_unit_ports;

  // texture and constant cache line sizes (used to determine number of memory
  // accesses)
  unsigned gpgpu_cache_texl1_linesize;
  unsigned gpgpu_cache_constl1_linesize;

  unsigned gpgpu_max_insn_issue_per_warp;
  bool gmem_skip_L1D;  // on = global memory access always skip the L1 cache

  bool adaptive_cache_config;
};

// bounded stack that implements simt reconvergence using pdom mechanism from
// MICRO'07 paper
const unsigned MAX_WARP_SIZE = 32;
typedef std::bitset<MAX_WARP_SIZE> active_mask_t;
#define MAX_WARP_SIZE_SIMT_STACK MAX_WARP_SIZE
typedef std::bitset<MAX_WARP_SIZE_SIMT_STACK> simt_mask_t;
typedef std::vector<address_type> addr_vector_t;

class simt_stack {
 public:
  simt_stack(unsigned wid, unsigned warpSize, class gpgpu_sim *gpu);

  void reset();
  void launch(address_type start_pc, const simt_mask_t &active_mask);
  void update(simt_mask_t &thread_done, addr_vector_t &next_pc,
              address_type recvg_pc, op_type next_inst_op,
              unsigned next_inst_size, address_type next_inst_pc);
  void reconverge_barrier(const simt_mask_t &thread_done,
                          const addr_vector_t &next_pc,
                          class ptx_thread_info *const *threads);

  bool signals_barrier() const {
    return m_stack.back().m_type != STACK_ENTRY_TYPE_BARRIER_FRAGMENT;
  }
  const simt_mask_t &get_active_mask() const;
  void get_pdom_stack_top_info(unsigned *pc, unsigned *rpc) const;
  unsigned get_rp() const;
  void print(FILE *fp) const;
  void resume(char *fname);
  void print_checkpoint(FILE *fout) const;

 protected:
  unsigned m_warp_id;
  unsigned m_warp_size;

  enum stack_entry_type {
    STACK_ENTRY_TYPE_NORMAL = 0,
    STACK_ENTRY_TYPE_CALL,
    STACK_ENTRY_TYPE_BARRIER_FRAGMENT,
    STACK_ENTRY_TYPE_BARRIER_ARRIVAL
  };

  struct simt_stack_entry {
    address_type m_pc;
    unsigned int m_calldepth;
    simt_mask_t m_active_mask;
    address_type m_recvg_pc;
    unsigned long long m_branch_div_cycle;
    stack_entry_type m_type;
    simt_stack_entry()
        : m_pc(-1),
          m_calldepth(0),
          m_active_mask(),
          m_recvg_pc(-1),
          m_branch_div_cycle(0),
          m_type(STACK_ENTRY_TYPE_NORMAL){};
  };

  std::deque<simt_stack_entry> m_stack;

  class gpgpu_sim *m_gpu;
};

// Generic Addressing Window Configuration
// ========================================
// These constants define the memory layout for PTX generic addressing mode.
// The generic address space is partitioned into:
//   1. [0, STATIC_ALLOC_LIMIT): Static allocations (globals from .ptx)
//   2. [LOCAL_GENERIC_START, SHARED_GENERIC_START): Per-thread local memory
//   3. [SHARED_GENERIC_START, GLOBAL_HEAP_START): Per-SM shared memory
//   4. [GLOBAL_HEAP_START, ...): Dynamic heap allocations
//
// CRITICAL: These values must be large enough to accommodate modern GPUs.
//           - RTX 5090 has 170 SMs, requiring MAX_STREAMING_MULTIPROCESSORS >= 170
//           - Blackwell architecture supports up to 228KB shared memory per SM
//           - The address space MUST be 64-bit (.address_size 64 in PTX)
//
// IMPORTANT: When increasing these limits, GLOBAL_HEAP_START must be adjusted
//            to ensure (GLOBAL_HEAP_START > SHARED_GENERIC_START) to avoid
//            overlap between shared memory and global heap regions.
//
// See docs/addressing_mode.md for detailed explanation of the generic addressing layout.

// Start of dynamic heap allocation region (must be 64-bit address)
// Increased from 0xC0000000 (32-bit) to 0xC00000000 (64-bit) to accommodate
// larger local and shared memory windows for modern GPUs (e.g., RTX 5090 with 170 SMs)
const unsigned long long GLOBAL_HEAP_START = 0xC00000000;

// Maximum shared memory per SM (1 MB = 1024 KB)
// Increased from 96KB (Volta) to 1MB to support future architectures
// (e.g., Hopper/Blackwell with up to 228KB per SM)
const unsigned long long SHARED_MEM_SIZE_MAX = 1024 * (1 << 10);

// Maximum local memory per thread (16 KB)
const unsigned long long LOCAL_MEM_SIZE_MAX = 1 << 14;

// Maximum number of streaming multiprocessors supported
// Increased from 80 (Volta Titan V) to 1024 to support modern GPUs
// (e.g., RTX 5090 with 170 SMs, Blackwell GB202 with 192 SMs)
const unsigned MAX_STREAMING_MULTIPROCESSORS = 1024;
// Max 2048 threads / SM
const unsigned MAX_THREAD_PER_SM = 1 << 11;
// MAX 64 warps / SM
const unsigned MAX_WARP_PER_SM = 1 << 6;
const unsigned long long TOTAL_LOCAL_MEM_PER_SM =
    MAX_THREAD_PER_SM * LOCAL_MEM_SIZE_MAX;
const unsigned long long TOTAL_SHARED_MEM =
    MAX_STREAMING_MULTIPROCESSORS * SHARED_MEM_SIZE_MAX;
const unsigned long long TOTAL_LOCAL_MEM =
    MAX_STREAMING_MULTIPROCESSORS * MAX_THREAD_PER_SM * LOCAL_MEM_SIZE_MAX;
const unsigned long long SHARED_GENERIC_START =
    GLOBAL_HEAP_START - TOTAL_SHARED_MEM;
const unsigned long long LOCAL_GENERIC_START =
    SHARED_GENERIC_START - TOTAL_LOCAL_MEM;
const unsigned long long STATIC_ALLOC_LIMIT =
    GLOBAL_HEAP_START - (TOTAL_LOCAL_MEM + TOTAL_SHARED_MEM);

#if !defined(__CUDA_RUNTIME_API_H__)

#include "builtin_types.h"

struct cudaArray {
  void *devPtr;
  int devPtr32;
  struct cudaChannelFormatDesc desc;
  int width;   // elements
  int height;  // elements (rows)
  int size;    // in bytes
  unsigned dimensions;
  int depth;          // elements; layers for layered/cubemap arrays
  unsigned flags;     // cudaArrayLayered|SurfaceLoadStore|Cubemap|...
  size_t pitch;       // bytes per row; 0 means tightly packed width*texel
  unsigned num_levels;  // mipmapped arrays: number of levels (else 1)
  struct cudaArray **levels;  // mipmapped arrays: per-level arrays
};

#endif  // !defined(__CUDA_RUNTIME_API_H__)

// One texture or surface object (or a legacy named texture/surface
// reference binding).  Plain integer fields mirror the CUDA runtime
// enums (cudaTextureAddressMode, cudaTextureFilterMode,
// cudaTextureReadMode, cudaResourceType, cudaResourceViewFormat) so
// this header does not need the runtime headers.
struct tex_surf_object {
  bool is_surface;
  const struct cudaArray *array;  // backing array (synthesized for
                                  // linear/pitch2D resources)
  bool owns_array;                // free array with the object
  int resource_type;              // cudaResourceType
  void *resource_dev_ptr;         // linear/pitch2D device pointer
  size_t resource_size;           // linear size in bytes
  size_t resource_pitch;          // pitch2D pitch in bytes
  int view_format;                // cudaResourceViewFormat (0 = none)
  size_t view_width, view_height, view_depth;
  unsigned first_mipmap_level, last_mipmap_level;
  unsigned first_layer, last_layer;
  // Texture sampling state (unused for surfaces).
  int address_mode[3];
  int filter_mode;
  int read_mode;
  int sRGB;
  float border_color[4];
  int normalized_coords;
  unsigned max_anisotropy;
  int mipmap_filter_mode;
  float mipmap_level_bias;
  float min_mipmap_level_clamp;
  float max_mipmap_level_clamp;
  int seamless_cubemap;
  tex_surf_object()
      : is_surface(false),
        array(NULL),
        owns_array(false),
        resource_type(0),
        resource_dev_ptr(NULL),
        resource_size(0),
        resource_pitch(0),
        view_format(0),
        view_width(0),
        view_height(0),
        view_depth(0),
        first_mipmap_level(0),
        last_mipmap_level(0),
        first_layer(0),
        last_layer(0),
        filter_mode(0),
        read_mode(0),
        sRGB(0),
        normalized_coords(0),
        max_anisotropy(1),
        mipmap_filter_mode(0),
        mipmap_level_bias(0.0f),
        min_mipmap_level_clamp(0.0f),
        max_mipmap_level_clamp(0.0f),
        seamless_cubemap(0) {
    address_mode[0] = address_mode[1] = address_mode[2] = 1;  // clamp
    border_color[0] = border_color[1] = border_color[2] = border_color[3] =
        0.0f;
  }
};

// Struct that record other attributes in the textureReference declaration
// - These attributes are passed thru __cudaRegisterTexture()
struct textureReferenceAttr {
  const struct textureReference *m_texref;
  int m_dim;
  enum cudaTextureReadMode m_readmode;
  int m_ext;
  textureReferenceAttr(const struct textureReference *texref, int dim,
                       enum cudaTextureReadMode readmode, int ext)
      : m_texref(texref), m_dim(dim), m_readmode(readmode), m_ext(ext) {}
};

class gpgpu_functional_sim_config {
 public:
  void reg_options(class OptionParser *opp);

  void ptx_set_tex_cache_linesize(unsigned linesize);

  unsigned get_forced_max_capability() const {
    return m_ptx_force_max_capability;
  }
  bool convert_to_ptxplus() const { return m_ptx_convert_to_ptxplus; }
  bool use_cuobjdump() const { return m_ptx_use_cuobjdump; }
  bool experimental_lib_support() const { return m_experimental_lib_support; }

  int get_ptx_inst_debug_to_file() const { return g_ptx_inst_debug_to_file; }
  const char *get_ptx_inst_debug_file() const { return g_ptx_inst_debug_file; }
  int get_ptx_inst_debug_thread_uid() const {
    return g_ptx_inst_debug_thread_uid;
  }
  unsigned get_texcache_linesize() const { return m_texcache_linesize; }
  int get_checkpoint_option() const { return checkpoint_option; }
  int get_checkpoint_kernel() const { return checkpoint_kernel; }
  int get_checkpoint_CTA() const { return checkpoint_CTA; }
  int get_resume_option() const { return resume_option; }
  int get_resume_kernel() const { return resume_kernel; }
  int get_resume_CTA() const { return resume_CTA; }
  int get_checkpoint_CTA_t() const { return checkpoint_CTA_t; }
  int get_checkpoint_insn_Y() const { return checkpoint_insn_Y; }

 private:
  // PTX options
  int m_ptx_convert_to_ptxplus;
  int m_ptx_use_cuobjdump;
  int m_experimental_lib_support;
  unsigned m_ptx_force_max_capability;
  int checkpoint_option;
  int checkpoint_kernel;
  int checkpoint_CTA;
  unsigned resume_option;
  unsigned resume_kernel;
  unsigned resume_CTA;
  unsigned checkpoint_CTA_t;
  int checkpoint_insn_Y;
  int g_ptx_inst_debug_to_file;
  char *g_ptx_inst_debug_file;
  int g_ptx_inst_debug_thread_uid;

  unsigned m_texcache_linesize;
};

class gpgpu_t {
 public:
  gpgpu_t(const gpgpu_functional_sim_config &config, gpgpu_context *ctx);
  // backward pointer
  class gpgpu_context *gpgpu_ctx;
  int checkpoint_option;
  int checkpoint_kernel;
  int checkpoint_CTA;
  unsigned resume_option;
  unsigned resume_kernel;
  unsigned resume_CTA;
  unsigned checkpoint_CTA_t;
  int checkpoint_insn_Y;

  // Move some cycle core stats here instead of being global
  unsigned long long gpu_sim_cycle;
  unsigned long long gpu_tot_sim_cycle;

  void *gpu_malloc(size_t size);
  void *gpu_mallocarray(size_t count);
  void gpu_memset(size_t dst_start_addr, int c, size_t count);
  void memcpy_to_gpu(size_t dst_start_addr, const void *src, size_t count);
  void memcpy_from_gpu(void *dst, size_t src_start_addr, size_t count);
  void memcpy_gpu_to_gpu(size_t dst, size_t src, size_t count);

  class memory_space *get_global_memory() { return m_global_mem; }
  class memory_space *get_tex_memory() { return m_tex_mem; }
  class memory_space *get_surf_memory() { return m_surf_mem; }

  void gpgpu_ptx_sim_bindTextureToArray(const struct textureReference *texref,
                                        const struct cudaArray *array);
  void gpgpu_ptx_sim_bindNameToTexture(const char *name,
                                       const struct textureReference *texref,
                                       int dim, int readmode, int ext);
  void gpgpu_ptx_sim_unbindTexture(const struct textureReference *texref);
  const char *gpgpu_ptx_sim_findNamefromTexture(
      const struct textureReference *texref);

  const struct textureReference *get_texref(const std::string &texname) const {
    std::map<std::string,
             std::set<const struct textureReference *> >::const_iterator t =
        m_NameToTextureRef.find(texname);
    assert(t != m_NameToTextureRef.end());
    return *(t->second.begin());
  }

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

  const struct textureReferenceAttr *get_texattr(
      const std::string &texname) const {
    std::map<std::string, const struct textureReferenceAttr *>::const_iterator
        t = m_NameToAttribute.find(texname);
    assert(t != m_NameToAttribute.end());
    return t->second;
  }

  const gpgpu_functional_sim_config &get_config() const {
    return m_function_model_config;
  }
  FILE *get_ptx_inst_debug_file() { return ptx_inst_debug_file; }

  // Texture/surface objects (cudaCreateTextureObject and friends).
  // Handles are opaque 64-bit values handed to kernels; the registry
  // maps them back to the sampling/binding state above.
  unsigned long long create_tex_surf_object(const tex_surf_object &obj);
  bool destroy_tex_surf_object(unsigned long long handle, bool is_surface);
  const tex_surf_object *lookup_tex_surf_object(
      unsigned long long handle) const {
    std::map<unsigned long long, tex_surf_object>::const_iterator t =
        m_TexSurfObjects.find(handle);
    return t == m_TexSurfObjects.end() ? NULL : &t->second;
  }
  // Legacy named surface references (.surfref + cudaBindSurfaceToArray).
  void gpgpu_ptx_sim_bindNameToSurface(const char *name,
                                       const void *surfref, int dim,
                                       int ext);
  void gpgpu_ptx_sim_bindSurfaceToArray(const void *surfref,
                                        const struct cudaArray *array);
  const char *gpgpu_ptx_sim_findNamefromSurface(const void *surfref);
  const tex_surf_object *get_named_tex_surf_object(
      const std::string &name) const {
    std::map<std::string, tex_surf_object>::const_iterator t =
        m_NameToTexSurfObject.find(name);
    return t == m_NameToTexSurfObject.end() ? NULL : &t->second;
  }
  void set_named_tex_surf_object(const std::string &name,
                                 const tex_surf_object &obj) {
    m_NameToTexSurfObject[name] = obj;
  }
  const void *find_surface_ref(const std::string &name) const {
    for (std::map<const void *, std::string>::const_iterator t =
             m_SurfaceRefToName.begin();
         t != m_SurfaceRefToName.end(); ++t)
      if (t->second == name) return t->first;
    return NULL;
  }
  const void *find_texture_ref(const std::string &name) const {
    std::map<std::string,
             std::set<const struct textureReference *> >::const_iterator t =
        m_NameToTextureRef.find(name);
    if (t == m_NameToTextureRef.end() || t->second.empty()) return NULL;
    return *t->second.begin();
  }
  bool has_named_tex_surf_object(const std::string &name) const {
    return m_NameToTexSurfObject.find(name) != m_NameToTexSurfObject.end();
  }

  //  These maps return the current texture mappings for the GPU at any given
  //  time.
  std::map<std::string, const struct cudaArray *> getNameArrayMapping() {
    return m_NameToCudaArray;
  }
  std::map<std::string, const struct textureInfo *> getNameInfoMapping() {
    return m_NameToTextureInfo;
  }

  virtual ~gpgpu_t() {}

 protected:
  const gpgpu_functional_sim_config &m_function_model_config;
  FILE *ptx_inst_debug_file;

  class memory_space *m_global_mem;
  class memory_space *m_tex_mem;
  class memory_space *m_surf_mem;

  unsigned long long m_dev_malloc;
  //  These maps contain the current texture mappings for the GPU at any given
  //  time.
  std::map<std::string, std::set<const struct textureReference *> >
      m_NameToTextureRef;
  std::map<const struct textureReference *, std::string> m_TextureRefToName;
  std::map<std::string, const struct cudaArray *> m_NameToCudaArray;
  std::map<std::string, const struct textureInfo *> m_NameToTextureInfo;
  std::map<std::string, const struct textureReferenceAttr *> m_NameToAttribute;
  std::map<unsigned long long, tex_surf_object> m_TexSurfObjects;
  unsigned long long m_next_tex_surf_handle = 0x7e58000000000000ull;
  std::map<std::string, tex_surf_object> m_NameToTexSurfObject;
  std::map<const void *, std::string> m_SurfaceRefToName;
};

struct gpgpu_ptx_sim_info {
  // Holds properties of the kernel (Kernel's resource use).
  // These will be set to zero if a ptxinfo file is not present.
  int lmem;
  int smem;
  int cmem;
  int gmem;
  int regs;
  int barriers;
  unsigned maxthreads;
  unsigned ptx_version;
  unsigned sm_target;
};

struct gpgpu_ptx_sim_arg {
  gpgpu_ptx_sim_arg() { m_start = NULL; }
  gpgpu_ptx_sim_arg(const void *arg, size_t size, size_t offset) {
    m_start = arg;
    m_nbytes = size;
    m_offset = offset;
  }
  const void *m_start;
  size_t m_nbytes;
  size_t m_offset;
};

typedef std::list<gpgpu_ptx_sim_arg> gpgpu_ptx_sim_arg_list_t;

class memory_space_t {
 public:
  memory_space_t() {
    m_type = undefined_space;
    m_bank = 0;
  }
  memory_space_t(const enum _memory_space_t &from) {
    m_type = from;
    m_bank = 0;
  }
  bool operator==(const memory_space_t &x) const {
    return (m_bank == x.m_bank) && (m_type == x.m_type);
  }
  bool operator!=(const memory_space_t &x) const { return !(*this == x); }
  bool operator<(const memory_space_t &x) const {
    if (m_type < x.m_type)
      return true;
    else if (m_type > x.m_type)
      return false;
    else if (m_bank < x.m_bank)
      return true;
    return false;
  }
  enum _memory_space_t get_type() const { return m_type; }
  void set_type(enum _memory_space_t t) { m_type = t; }
  unsigned get_bank() const { return m_bank; }
  void set_bank(unsigned b) { m_bank = b; }
  bool is_const() const {
    return (m_type == const_space) || (m_type == param_space_kernel);
  }
  bool is_local() const {
    return (m_type == local_space) || (m_type == param_space_local);
  }
  bool is_global() const { return (m_type == global_space); }

 private:
  enum _memory_space_t m_type;
  unsigned m_bank;  // n in ".const[n]"; note .const == .const[0] (see PTX 2.1
                    // manual, sec. 5.1.3)
};

const unsigned MAX_MEMORY_ACCESS_SIZE = 128;
typedef std::bitset<MAX_MEMORY_ACCESS_SIZE> mem_access_byte_mask_t;
const unsigned SECTOR_CHUNCK_SIZE = 4;  // four sectors
const unsigned SECTOR_SIZE = 32;        // sector is 32 bytes width
typedef std::bitset<SECTOR_CHUNCK_SIZE> mem_access_sector_mask_t;
#define NO_PARTIAL_WRITE (mem_access_byte_mask_t())

#define MEM_ACCESS_TYPE_TUP_DEF                                         \
  MA_TUP_BEGIN(mem_access_type)                                         \
  MA_TUP(GLOBAL_ACC_R), MA_TUP(LOCAL_ACC_R), MA_TUP(CONST_ACC_R),       \
      MA_TUP(TEXTURE_ACC_R), MA_TUP(GLOBAL_ACC_W), MA_TUP(LOCAL_ACC_W), \
      MA_TUP(L1_WRBK_ACC), MA_TUP(L2_WRBK_ACC), MA_TUP(INST_ACC_R),     \
      MA_TUP(L1_WR_ALLOC_R), MA_TUP(L2_WR_ALLOC_R),                     \
      MA_TUP(TMA_ACC_R), MA_TUP(TMA_ACC_W), MA_TUP(CP_ASYNC_ACC_R),     \
      MA_TUP(NUM_MEM_ACCESS_TYPE) MA_TUP_END(mem_access_type)

#define MA_TUP_BEGIN(X) enum X {
#define MA_TUP(X) X
#define MA_TUP_END(X) \
  }                   \
  ;
MEM_ACCESS_TYPE_TUP_DEF
#undef MA_TUP_BEGIN
#undef MA_TUP
#undef MA_TUP_END

const char *mem_access_type_str(enum mem_access_type access_type);

enum cache_operator_type {
  CACHE_UNDEFINED,

  // loads
  CACHE_ALL,       // .ca
  CACHE_LAST_USE,  // .lu
  CACHE_VOLATILE,  // .cv
  CACHE_L1,        // .nc

  // loads and stores
  CACHE_STREAMING,  // .cs
  CACHE_GLOBAL,     // .cg

  // stores
  CACHE_WRITE_BACK,    // .wb
  CACHE_WRITE_THROUGH  // .wt
};

class mem_access_t {
 public:
  mem_access_t(gpgpu_context *ctx) { init(ctx); }
  mem_access_t(mem_access_type type, new_addr_type address, unsigned size,
               bool wr, gpgpu_context *ctx) {
    init(ctx);
    m_type = type;
    m_addr = address;
    m_req_size = size;
    m_write = wr;
  }
  mem_access_t(mem_access_type type, new_addr_type address, unsigned size,
               bool wr, const active_mask_t &active_mask,
               const mem_access_byte_mask_t &byte_mask,
               const mem_access_sector_mask_t &sector_mask, gpgpu_context *ctx)
      : m_warp_mask(active_mask),
        m_byte_mask(byte_mask),
        m_sector_mask(sector_mask) {
    init(ctx);
    m_type = type;
    m_addr = address;
    m_req_size = size;
    m_write = wr;
  }

  new_addr_type get_addr() const { return m_addr; }
  void set_addr(new_addr_type addr) { m_addr = addr; }
  unsigned get_size() const { return m_req_size; }
  const active_mask_t &get_warp_mask() const { return m_warp_mask; }
  bool is_write() const { return m_write; }
  enum mem_access_type get_type() const { return m_type; }
  mem_access_byte_mask_t get_byte_mask() const { return m_byte_mask; }
  mem_access_sector_mask_t get_sector_mask() const { return m_sector_mask; }

  void print(FILE *fp) const {
    fprintf(fp, "addr=0x%llx, %s, size=%u, ", m_addr,
            m_write ? "store" : "load ", m_req_size);
    switch (m_type) {
      case GLOBAL_ACC_R:
        fprintf(fp, "GLOBAL_R");
        break;
      case LOCAL_ACC_R:
        fprintf(fp, "LOCAL_R ");
        break;
      case CONST_ACC_R:
        fprintf(fp, "CONST   ");
        break;
      case TEXTURE_ACC_R:
        fprintf(fp, "TEXTURE ");
        break;
      case GLOBAL_ACC_W:
        fprintf(fp, "GLOBAL_W");
        break;
      case CP_ASYNC_ACC_R:
        fprintf(fp, "CP_ASYNC_R");
        break;
      case LOCAL_ACC_W:
        fprintf(fp, "LOCAL_W ");
        break;
      case L2_WRBK_ACC:
        fprintf(fp, "L2_WRBK ");
        break;
      case INST_ACC_R:
        fprintf(fp, "INST    ");
        break;
      case L1_WRBK_ACC:
        fprintf(fp, "L1_WRBK ");
        break;
      default:
        fprintf(fp, "unknown ");
        break;
    }
  }

  gpgpu_context *gpgpu_ctx;

 private:
  void init(gpgpu_context *ctx);

  unsigned m_uid;
  new_addr_type m_addr;  // request address
  bool m_write;
  unsigned m_req_size;  // bytes
  mem_access_type m_type;
  active_mask_t m_warp_mask;
  mem_access_byte_mask_t m_byte_mask;
  mem_access_sector_mask_t m_sector_mask;
};

class mem_fetch;

class mem_fetch_interface {
 public:
  virtual bool full(unsigned size, bool write) const = 0;
  virtual void push(mem_fetch *mf) = 0;
};

class mem_fetch_allocator {
 public:
  virtual mem_fetch *alloc(new_addr_type addr, mem_access_type type,
                           unsigned size, bool wr, unsigned long long cycle,
                           unsigned long long streamID) const = 0;
  virtual mem_fetch *alloc(const class warp_inst_t &inst,
                           const mem_access_t &access,
                           unsigned long long cycle) const = 0;
  virtual mem_fetch *alloc(new_addr_type addr, mem_access_type type,
                           const active_mask_t &active_mask,
                           const mem_access_byte_mask_t &byte_mask,
                           const mem_access_sector_mask_t &sector_mask,
                           unsigned size, bool wr, unsigned long long cycle,
                           unsigned wid, unsigned sid, unsigned tpc,
                           mem_fetch *original_mf,
                           unsigned long long streamID) const = 0;
};

// the maximum number of destination, source, or address uarch operands in a
// instruction
#define MAX_REG_OPERANDS 32

struct dram_callback_t {
  dram_callback_t() {
    function = NULL;
    instruction = NULL;
    thread = NULL;
  }
  void (*function)(const class inst_t *, class ptx_thread_info *);

  const class inst_t *instruction;
  class ptx_thread_info *thread;
};

class inst_t {
 public:
  inst_t() {
    m_decoded = false;
    pc = (address_type)-1;
    reconvergence_pc = (address_type)-1;
    op = NO_OP;
    bar_type = NOT_BAR;
    red_type = NOT_RED;
    bar_id = (unsigned)-1;
    bar_count = (unsigned)-1;
    bar_parity = false;
    cluster_barrier = false;
    oprnd_type = UN_OP;
    sp_op = OTHER_OP;
    op_pipe = UNKOWN_OP;
    mem_op = NOT_TEX;
    memory_op = no_memory_op;
    const_cache_operand = 0;
    num_operands = 0;
    num_regs = 0;
    memset(out, 0, sizeof(out));
    memset(in, 0, sizeof(in));
    is_vectorin = 0;
    is_vectorout = 0;
    space = memory_space_t();
    cache_op = CACHE_UNDEFINED;
    latency = 1;
    initiation_interval = 1;
    wgmma_compute_latency = 0;
    wgmma_completion_tail_latency = 0;
    shared_mem_dispatch_cycles = 0;
    vector_elements = 1;
    for (unsigned i = 0; i < MAX_REG_OPERANDS; i++) {
      arch_reg.src[i] = -1;
      arch_reg.dst[i] = -1;
    }
    isize = 0;
  }
  bool valid() const { return m_decoded; }
  virtual void print_insn(FILE *fp) const {
    fprintf(fp, " [inst @ pc=0x%04llx] ", pc);
  }
  bool is_load() const {
    return (op == LOAD_OP || op == TENSOR_CORE_LOAD_OP ||
            memory_op == memory_load);
  }
  bool is_store() const {
    return (op == STORE_OP || op == TENSOR_CORE_STORE_OP ||
            memory_op == memory_store);
  }

  bool is_fp() const { return ((sp_op == FP__OP)); }  // VIJAY
  bool is_fpdiv() const { return ((sp_op == FP_DIV_OP)); }
  bool is_fpmul() const { return ((sp_op == FP_MUL_OP)); }
  bool is_dp() const { return ((sp_op == DP___OP)); }
  bool is_dpdiv() const { return ((sp_op == DP_DIV_OP)); }
  bool is_dpmul() const { return ((sp_op == DP_MUL_OP)); }
  bool is_imul() const { return ((sp_op == INT_MUL_OP)); }
  bool is_imul24() const { return ((sp_op == INT_MUL24_OP)); }
  bool is_imul32() const { return ((sp_op == INT_MUL32_OP)); }
  bool is_idiv() const { return ((sp_op == INT_DIV_OP)); }
  bool is_sfu() const {
    return ((sp_op == FP_SQRT_OP) || (sp_op == FP_LG_OP) ||
            (sp_op == FP_SIN_OP) || (sp_op == FP_EXP_OP) ||
            (sp_op == TENSOR__OP));
  }
  bool is_alu() const { return (sp_op == INT__OP); }

  unsigned get_num_operands() const { return num_operands; }
  unsigned get_num_regs() const { return num_regs; }
  void set_num_regs(unsigned num) { num_regs = num; }
  void set_num_operands(unsigned num) { num_operands = num; }
  void set_bar_id(unsigned id) { bar_id = id; }
  void set_bar_count(unsigned count) { bar_count = count; }
  void set_bar_parity(bool parity) { bar_parity = parity; }

  address_type pc;  // program counter address of instruction
  unsigned isize;   // size of instruction in bytes
  op_type op;       // opcode (uarch visible)

  barrier_type bar_type;
  reduction_type red_type;
  unsigned bar_id;
  unsigned bar_count;
  bool bar_parity = false;
  bool cluster_barrier = false;

public:
  // ISA-neutral metadata consumed by the timing model.  Frontends translate
  // their instruction encoding into these hardware-facing descriptions during
  // decode; timing units must not inspect frontend-specific instruction types.
  struct wgmma_static_info_t {
    enum operation_t {
      WGMMA_INVALID = 0,
      WGMMA_MMA_ASYNC,
      WGMMA_MMA_ASYNC_SPARSE,
      WGMMA_COMMIT_GROUP,
      WGMMA_WAIT_GROUP,
    };

    operation_t operation = WGMMA_INVALID;
    unsigned accumulator_bytes_per_thread = 0;
    unsigned register_a_registers_per_thread = 0;
    unsigned wait_group_num = 0;
    // Native GMMA marks the last MMA in a group with a scoreboard operand,
    // whereas PTX represents the same boundary with a separate commit_group.
    bool commit_group_after_issue = false;

    bool is_mma_async() const {
      return operation == WGMMA_MMA_ASYNC ||
             operation == WGMMA_MMA_ASYNC_SPARSE;
    }
    bool is_group_control() const {
      return operation == WGMMA_COMMIT_GROUP ||
             operation == WGMMA_WAIT_GROUP;
    }
    bool is_warpgroup_instruction() const {
      return is_mma_async() || is_group_control();
    }
    bool uses_register_a() const {
      return register_a_registers_per_thread != 0;
    }
  };
  void set_wgmma_static_info(const wgmma_static_info_t &info) {
    wgmma_static_info = info;
  }
  const wgmma_static_info_t &get_wgmma_static_info() const {
    return wgmma_static_info;
  }

  struct mbarrier_static_info_t {
    enum operation_t {
      MBARRIER_INVALID = 0,
      MBARRIER_INIT,
      MBARRIER_TRY_WAIT,
      MBARRIER_COMPLETE_TX,
      MBARRIER_ARRIVE_EXPECT_TX,
      MBARRIER_INVAL,
    };

    operation_t operation = MBARRIER_INVALID;
    bool arrive = false;
    bool expect_tx = false;
    bool per_lane_complete_tx = false;
  };
  void set_mbarrier_static_info(const mbarrier_static_info_t &info) {
    mbarrier_static_info = info;
  }
  const mbarrier_static_info_t &get_mbarrier_static_info() const {
    return mbarrier_static_info;
  }

  struct async_copy_static_info_t {
    bool has_source_size = false;
    unsigned source_size = 0;
    bool mbarrier_increment_pending = true;
    // Ordinary PTX waits name the cp.async group explicitly. Some machine
    // instructions instead share a scoreboard with bulk-store groups.
    bool shares_bulk_wait_scoreboard = false;
  };
  void set_async_copy_static_info(const async_copy_static_info_t &info) {
    async_copy_static_info = info;
  }
  const async_copy_static_info_t &get_async_copy_static_info() const {
    return async_copy_static_info;
  }

  struct tma_static_info_t {
    enum type_t {
      TMA_TYPE_INVALID = 0,
      TMA_NORMAL,
      TMA_TENSOR,
      TMA_BULK_COMMIT,
      TMA_BULK_WAIT,
    };
    enum space_t {
      TMA_SPACE_INVALID = 0,
      TMA_SHARED_CTA,
      TMA_SHARED_CLUSTER,
      TMA_GLOBAL,
    };
    type_t tma_type = TMA_TYPE_INVALID;
    space_t dst_space = TMA_SPACE_INVALID;
    space_t src_space = TMA_SPACE_INVALID;
    unsigned tensor_dim = 0;
    bool tensor_gather4 = false;
    unsigned bulk_wait_num = 0;  // For TMA_BULK_WAIT: number of recent groups to wait for
    bool bulk_wait_read_only = false;
    // PTX .multicast::cluster (cluster-level selective destination only).
    bool multicast_cluster = false;
  };
  struct tma_dyn_info_t {
    static constexpr unsigned TMA_DESCRIPTOR_BYTES = 128;
    uint64_t dst_addr = 0;
    uint64_t src_addr = 0;
    uint32_t size_in_bytes = 0;
    uint32_t mbar_addr = -1;
    int32_t coords[5] = {0, 0, 0, 0, 0};
    uint8_t tensormap_descriptor[TMA_DESCRIPTOR_BYTES] = {};
    bool has_tensormap_descriptor = false;
    // 16-bit CTA rank mask for .multicast::cluster (bit i = cluster rank i).
    // Also routes a remote unicast barrier completion to one rank.
    // Without a mask, completion targets the issuing CTA.
    uint16_t cta_mask = 0xFFFF;
    bool has_cta_mask = false;
    bool mapped_cluster_copy = false;
    bool has_completion_mask = false;
    uint32_t completion_mask = 0;
    bool is_valid() const {
      return mbar_addr != (uint32_t)-1 || size_in_bytes > 0;
    }
  };
  void set_tma_static_info(const tma_static_info_t &info) {
    tma_static_info = info;
  }
  const tma_static_info_t &get_tma_static_info() const {
    return tma_static_info;
  }

  // Frontend-neutral dependency control carried by native machine
  // instructions. PTX leaves this structure at its defaults; a SASS frontend
  // fills it from the instruction control word before issue. The timing
  // scheduler consumes these fields without inspecting a frontend-specific
  // instruction object.
  struct dependency_control_t {
    static constexpr uint8_t NO_BARRIER = 7;

    uint8_t stall_cycles = 0;
    bool yield = false;
    uint8_t write_barrier = NO_BARRIER;
    uint8_t read_barrier = NO_BARRIER;
    uint8_t wait_mask = 0;
    uint8_t reuse_mask = 0;

    bool waits_on(unsigned barrier) const {
      return barrier < 6 && (wait_mask & (1u << barrier)) != 0;
    }
    bool has_write_barrier() const { return write_barrier < 6; }
    bool has_read_barrier() const { return read_barrier < 6; }
  };
  void set_dependency_control(const dependency_control_t &control) {
    dependency_control = control;
    explicit_dependency_control = true;
  }
  const dependency_control_t &get_dependency_control() const {
    return dependency_control;
  }
  bool has_explicit_dependency_control() const {
    return explicit_dependency_control;
  }

  // Frontend-neutral description of physical regular-register reads.  Native
  // frontends retain the logical source position because modern register-file
  // reuse caches distinguish the same register used in different positions.
  // PTX leaves this list empty and continues through the legacy operand path.
  struct register_file_source_t {
    unsigned reg = 0;
    uint8_t slot = 0;
    bool retain = false;
  };

  struct register_file_destination_t {
    unsigned reg = 0;
  };
  void add_register_file_source(unsigned reg, unsigned slot, bool retain) {
    assert(register_file_source_count < MAX_REG_OPERANDS);
    register_file_sources[register_file_source_count++] =
        register_file_source_t{reg, static_cast<uint8_t>(slot), retain};
  }
  unsigned get_register_file_source_count() const {
    return register_file_source_count;
  }
  const register_file_source_t &get_register_file_source(unsigned index) const {
    assert(index < register_file_source_count);
    return register_file_sources[index];
  }
  void add_register_file_destination(unsigned reg) {
    assert(register_file_destination_count < MAX_REG_OPERANDS);
    register_file_destinations[register_file_destination_count++] =
        register_file_destination_t{reg};
  }
  unsigned get_register_file_destination_count() const {
    return register_file_destination_count;
  }
  const register_file_destination_t &
  get_register_file_destination(unsigned index) const {
    assert(index < register_file_destination_count);
    return register_file_destinations[index];
  }
  // Select a physical bank-width transaction model explicitly. The default
  // retains the public PTX subwarp/vector service model.
  void set_physical_shared_transactions(bool value = true) {
    physical_shared_transactions = value;
  }
  bool uses_physical_shared_transactions() const {
    return physical_shared_transactions;
  }
  void set_mio_client(bool value = true) { mio_client = value; }
  bool is_mio_client() const { return mio_client; }
  void set_async_proxy_fence(bool value = true) {
    async_proxy_fence = value;
  }
  bool is_async_proxy_fence() const { return async_proxy_fence; }
  void set_tma_dyn_info(int laneid, const tma_dyn_info_t &info) {
    tma_dyn_info[laneid] = info;
  }
  const tma_dyn_info_t &get_tma_dyn_info(int laneid) const {
    return tma_dyn_info[laneid];
  }
  void reset_tma_dyn_info() {
    for (unsigned i = 0; i < MAX_WARP_SIZE; i++) {
      tma_dyn_info[i] = tma_dyn_info_t();  // Reset to defaults (mbar_addr = -1)
    }
  }

private:
  wgmma_static_info_t wgmma_static_info;
  mbarrier_static_info_t mbarrier_static_info;
  async_copy_static_info_t async_copy_static_info;
  tma_static_info_t tma_static_info;
  dependency_control_t dependency_control;
  bool explicit_dependency_control = false;
  bool physical_shared_transactions = false;
  register_file_source_t register_file_sources[MAX_REG_OPERANDS];
  unsigned register_file_source_count = 0;
  register_file_destination_t register_file_destinations[MAX_REG_OPERANDS];
  unsigned register_file_destination_count = 0;
  // Frontend-neutral marker for instructions admitted through the SM's
  // memory-input/output queue. Frontends classify ISA opcodes; the timing
  // backend models only the shared hardware resource.
  bool mio_client = false;
  // Frontend-neutral marker for a fence that orders shared-memory writes with
  // the asynchronous proxy. Other memory barriers do not consume this path.
  bool async_proxy_fence = false;
  tma_dyn_info_t tma_dyn_info[MAX_WARP_SIZE];

public:
  // Per-thread mbarrier info (mbarrier is thread-level, not warp-level)
  // Note: Whether a thread participates is determined by inst->active(lane)
  // at warp_reaches_mbarrier time, not stored in this struct.
  struct mbarrier_info_t {
    unsigned bar_id = (unsigned)-1;     // mbarrier address (smem offset on owner)
    unsigned bar_count = (unsigned)-1;  // expected count or arrival count
    bool bar_parity = false;            // parity for try_wait
    bool bar_has_time_hint = false;     // optional try_wait suspendTimeHint
    uint32_t bar_time_hint_ns = 0;      // hint value in nanoseconds
    // Remote (mapa / DSM) target; when is_remote, bar_id is offset on owner CTA.
    bool is_remote = false;
    unsigned remote_cid = 0;
    unsigned remote_hw_cta = 0;

    void reset() {
      bar_id = (unsigned)-1;
      bar_count = (unsigned)-1;
      bar_parity = false;
      bar_has_time_hint = false;
      bar_time_hint_ns = 0;
      is_remote = false;
      remote_cid = 0;
      remote_hw_cta = 0;
    }
  };
  void set_mbarrier_info(int laneid, const mbarrier_info_t &info) {
    mbarrier_info[laneid] = info;
  }
  const mbarrier_info_t &get_mbarrier_info(int laneid) const {
    return mbarrier_info[laneid];
  }
  // Initial state decoded from a native shared-memory barrier store.
  struct native_mbarrier_initialization_t {
    unsigned bar_id = (unsigned)-1;
    unsigned bar_count = 0;
    bool bar_parity = false;
    unsigned target_cta_rank = (unsigned)-1;
  };
  std::vector<native_mbarrier_initialization_t> native_mbarrier_initializations;
  void reset_mbarrier_info() {
    for (unsigned i = 0; i < MAX_WARP_SIZE; i++) {
      mbarrier_info[i].reset();
    }
  }

private:
  mbarrier_info_t mbarrier_info[MAX_WARP_SIZE];

public:
  struct tcgen05_dyn_info_t {
    uint64_t mma_work = 0;
  };
  void set_tcgen05_dyn_info(int laneid, const tcgen05_dyn_info_t &info) {
    tcgen05_dyn_info[laneid] = info;
  }
  const tcgen05_dyn_info_t &get_tcgen05_dyn_info(int laneid) const {
    return tcgen05_dyn_info[laneid];
  }
  void reset_tcgen05_dyn_info() {
    for (unsigned i = 0; i < MAX_WARP_SIZE; ++i)
      tcgen05_dyn_info[i] = tcgen05_dyn_info_t();
  }

private:
  tcgen05_dyn_info_t tcgen05_dyn_info[MAX_WARP_SIZE];

public:
  types_of_operands oprnd_type;  // code (uarch visible) identify if the
                                 // operation is an interger or a floating point
  special_ops
      sp_op;  // code (uarch visible) identify if int_alu, fp_alu, int_mul ....
  operation_pipeline op_pipe;  // code (uarch visible) identify the pipeline of
                               // the operation (SP, SFU or MEM)
  mem_operation mem_op;        // code (uarch visible) identify memory type
  bool const_cache_operand;    // has a load from constant memory as an operand
  _memory_op_t memory_op;      // memory_op used by ptxplus
  unsigned num_operands;
  unsigned num_regs;  // count vector operand as one register operand

  address_type reconvergence_pc;  // -1 => not a branch, -2 => use function
                                  // return address

  unsigned out[8];
  unsigned outcount;
  unsigned in[24];
  unsigned incount;
  // Logical dependencies beyond the fixed operand-collector arrays. Wide
  // register vectors must not lose RAW/WAW hazards at those array limits.
  std::vector<unsigned> extra_out;
  std::vector<unsigned> extra_in;
  unsigned char is_vectorin;
  unsigned char is_vectorout;
  int pred;  // predicate register number
  int ar1, ar2;
  // register number for bank conflict evaluation
  struct {
    int dst[MAX_REG_OPERANDS];
    int src[MAX_REG_OPERANDS];
  } arch_reg;
  // int arch_reg[MAX_REG_OPERANDS]; // register number for bank conflict
  // evaluation
  unsigned latency;  // operation latency
  unsigned initiation_interval;
  unsigned wgmma_compute_latency;
  unsigned wgmma_completion_tail_latency;
  // Nonzero for collective shared-memory instructions whose aligned hardware
  // operation has a fixed dispatch service time. Ordinary loads/stores
  // continue to derive this value from their lane addresses.
  unsigned shared_mem_dispatch_cycles;

  unsigned data_size;  // what is the size of the word being operated on?
  // Number of scalar words encoded by a generic PTX vector load/store.  This
  // is separate from collective matrix width, which uses the fixed dispatch
  // field above.
  unsigned vector_elements;
  memory_space_t space;
  cache_operator_type cache_op;

 protected:
  bool m_decoded;
  virtual void pre_decode() {}
};

enum divergence_support_t { POST_DOMINATOR = 1, NUM_SIMD_MODEL };

const unsigned MAX_ACCESSES_PER_INSN_PER_THREAD = 8;

class warp_inst_t : public inst_t {
 public:
  // constructors
  warp_inst_t() {
    m_uid = 0;
    m_streamID = (unsigned long long)-1;
    m_empty = true;
    m_config = NULL;
    m_wgmma_warpgroup = false;
    m_mio_service_cycle = 0;
    m_wgmma_warpgroup_size = 0;
    m_wgmma_warpgroup_base_warp_id = (unsigned)-1;
    m_shared_dispatch_bank_conflict = false;
    for (unsigned i = 0; i < 4; ++i)
      m_wgmma_warpgroup_warp_id[i] = (unsigned)-1;

    // Ni:
    m_is_ldgsts = false;
    m_is_ldgdepbar = false;
    m_is_depbar = false;
    m_is_cp_async_mbarrier_arrive = false;

    m_depbar_group_no = 0;
    m_dsm_remote = false;
    m_smem_exposed = false;
    m_smem_got = 0;
    m_current_lane = 0;
    m_dsm_atomic_lanes.reset();
  }
  warp_inst_t(const core_config *config) {
    m_uid = 0;
    m_streamID = (unsigned long long)-1;
    assert(config->warp_size <= MAX_WARP_SIZE);
    m_config = config;
    m_empty = true;
    m_isatomic = false;
    m_per_scalar_thread_valid = false;
    m_mem_accesses_created = false;
    m_cache_hit = false;
    m_is_printf = false;
    m_is_cdp = 0;
    should_do_atomic = true;
    m_wgmma_warpgroup = false;
    m_mio_service_cycle = 0;
    m_wgmma_warpgroup_size = 0;
    m_wgmma_warpgroup_base_warp_id = (unsigned)-1;
    m_shared_dispatch_bank_conflict = false;
    for (unsigned i = 0; i < 4; ++i)
      m_wgmma_warpgroup_warp_id[i] = (unsigned)-1;

    // Ni:
    m_is_ldgsts = false;
    m_is_ldgdepbar = false;
    m_is_depbar = false;
    m_is_cp_async_mbarrier_arrive = false;

    m_depbar_group_no = 0;
    m_dsm_remote = false;
    m_smem_exposed = false;
    m_smem_got = 0;
    m_current_lane = 0;
    m_dsm_atomic_lanes.reset();
  }
  virtual ~warp_inst_t() {}

  // modifiers
  void broadcast_barrier_reduction(const active_mask_t &access_mask);
  void do_atomic(bool forceDo = false);
  void do_atomic(const active_mask_t &access_mask, bool forceDo = false);
  // Lanes whose atom was handed to the DSM endpoint. do_atomic skips them.
  void note_dsm_atomic_lane(unsigned lane) {
    if (lane < MAX_WARP_SIZE) m_dsm_atomic_lanes.set(lane);
  }
  // Mark a timing instruction as an atomic memory transaction. Native
  // frontends may already have applied the architectural RMW while issuing
  // the instruction, in which case the memory-system callback must remain
  // disabled even though coalescing, cache handling, and response timing are
  // still atomic.
  void set_atomic(bool execute_callback = true) {
    m_isatomic = true;
    should_do_atomic = execute_callback;
  }
  bool executes_atomic_callback() const {
    return m_isatomic && should_do_atomic;
  }
  void clear() { m_empty = true; }

  void issue(const active_mask_t &mask, unsigned warp_id,
             unsigned long long cycle, int dynamic_warp_id, int sch_id,
             unsigned long long streamID);
  void set_wgmma_warpgroup_info(const unsigned *warp_ids, unsigned count) {
    assert(count > 0 && count <= 4);
    m_wgmma_warpgroup = true;
    m_wgmma_warpgroup_size = count;
    m_wgmma_warpgroup_base_warp_id = warp_ids[0];
    for (unsigned i = 0; i < 4; ++i)
      m_wgmma_warpgroup_warp_id[i] = (i < count) ? warp_ids[i] : (unsigned)-1;
  }
  bool is_wgmma_warpgroup() const { return m_wgmma_warpgroup; }
  unsigned wgmma_warpgroup_size() const { return m_wgmma_warpgroup_size; }
  unsigned wgmma_warpgroup_warp_id(unsigned idx) const {
    assert(idx < m_wgmma_warpgroup_size);
    return m_wgmma_warpgroup_warp_id[idx];
  }
  unsigned wgmma_warpgroup_base_warp_id() const {
    return m_wgmma_warpgroup_base_warp_id;
  }

  const active_mask_t &get_active_mask() const { return m_warp_active_mask; }
  void completed(unsigned long long cycle)
      const;  // stat collection: called when the instruction is completed

  void set_addr(unsigned n, new_addr_type addr) {
    if (!m_per_scalar_thread_valid) {
      m_per_scalar_thread.resize(m_config->warp_size);
      m_per_scalar_thread_valid = true;
    }
    m_per_scalar_thread[n].memreqaddr[0] = addr;
    m_per_scalar_thread[n].memreqaddr_count = 1;
  }
  void set_addr(unsigned n, new_addr_type *addr, unsigned num_addrs) {
    if (!m_per_scalar_thread_valid) {
      m_per_scalar_thread.resize(m_config->warp_size);
      m_per_scalar_thread_valid = true;
    }
    assert(num_addrs <= MAX_ACCESSES_PER_INSN_PER_THREAD);
    for (unsigned i = 0; i < num_addrs; i++)
      m_per_scalar_thread[n].memreqaddr[i] = addr[i];
    m_per_scalar_thread[n].memreqaddr_count = num_addrs;
  }
  void set_per_thread_memory_access_size(unsigned n, unsigned size) {
    if (!m_per_scalar_thread_valid) {
      m_per_scalar_thread.resize(m_config->warp_size);
      m_per_scalar_thread_valid = true;
    }
    m_per_scalar_thread[n].memory_access_size = size;
    m_per_scalar_thread[n].memory_access_size_valid = true;
  }
  void print_m_accessq() {
    if (accessq_empty())
      return;
    else {
      printf("Printing mem access generated\n");
      std::list<mem_access_t>::iterator it;
      for (it = m_accessq.begin(); it != m_accessq.end(); ++it) {
        printf("MEM_TXN_GEN:%s:%llx, Size:%d \n",
               mem_access_type_str(it->get_type()), it->get_addr(),
               it->get_size());
      }
    }
  }
  struct transaction_info {
    std::bitset<4> chunks;  // bitmask: 32-byte chunks accessed
    mem_access_byte_mask_t bytes;
    active_mask_t active;  // threads in this transaction

    bool test_bytes(unsigned start_bit, unsigned end_bit) {
      for (unsigned i = start_bit; i <= end_bit; i++)
        if (bytes.test(i)) return true;
      return false;
    }
  };

  void generate_mem_accesses();
  void memory_coalescing_arch(bool is_write, mem_access_type access_type);
  void memory_coalescing_arch_atomic(bool is_write,
                                     mem_access_type access_type);
  void memory_coalescing_arch_reduce_and_send(bool is_write,
                                              mem_access_type access_type,
                                              const transaction_info &info,
                                              new_addr_type addr,
                                              unsigned segment_size);

  void add_callback(unsigned lane_id,
                    void (*function)(const class inst_t *,
                                     class ptx_thread_info *),
                    const inst_t *inst, class ptx_thread_info *thread,
                    bool atomic) {
    if (!m_per_scalar_thread_valid) {
      m_per_scalar_thread.resize(m_config->warp_size);
      m_per_scalar_thread_valid = true;
      if (atomic) m_isatomic = true;
    }
    m_per_scalar_thread[lane_id].callback.function = function;
    m_per_scalar_thread[lane_id].callback.instruction = inst;
    m_per_scalar_thread[lane_id].callback.thread = thread;
  }
  void set_active(const active_mask_t &active);

  void clear_active(const active_mask_t &inactive);
  void set_not_active(unsigned lane_id);

  // accessors
  virtual void print_insn(FILE *fp) const {
    fprintf(fp, " [inst @ pc=0x%04llx] ", pc);
    for (int i = (int)m_config->warp_size - 1; i >= 0; i--)
      fprintf(fp, "%c", ((m_warp_active_mask[i]) ? '1' : '0'));
  }
  bool active(unsigned thread) const { return m_warp_active_mask.test(thread); }
  unsigned active_count() const { return m_warp_active_mask.count(); }
  unsigned issued_count() const {
    assert(m_empty == false);
    return m_warp_issued_mask.count();
  }  // for instruction counting
  bool empty() const { return m_empty; }
  unsigned warp_id() const {
    assert(!m_empty);
    return m_warp_id;
  }
  unsigned warp_id_func() const  // to be used in functional simulations only
  {
    return m_warp_id;
  }
  void set_warp_id_func(unsigned warp_id) { m_warp_id = warp_id; }
  unsigned dynamic_warp_id() const {
    assert(!m_empty);
    return m_dynamic_warp_id;
  }
  bool has_callback(unsigned n) const {
    return m_warp_active_mask[n] && m_per_scalar_thread_valid &&
           (m_per_scalar_thread[n].callback.function != NULL);
  }
  new_addr_type get_addr(unsigned n) const {
    assert(m_per_scalar_thread_valid);
    return m_per_scalar_thread[n].memreqaddr[0];
  }
  unsigned get_addr_count(unsigned n) const {
    assert(m_per_scalar_thread_valid);
    return m_per_scalar_thread[n].memreqaddr_count;
  }

  bool isatomic() const { return m_isatomic; }

  unsigned warp_size() const { return m_config->warp_size; }

  bool accessq_empty() const { return m_accessq.empty(); }
  unsigned accessq_count() const { return m_accessq.size(); }
  const mem_access_t &accessq_back() { return m_accessq.back(); }
  void accessq_pop_back() { m_accessq.pop_back(); }

  bool dispatch_delay() {
    if (cycles > 0) cycles--;
    return cycles > 0;
  }

  bool has_dispatch_delay() { return cycles > 0; }
  bool shared_dispatch_delay_is_bank_conflict() const {
    return m_shared_dispatch_bank_conflict;
  }

  void print(FILE *fout) const;
  unsigned get_uid() const { return m_uid; }
  unsigned long long get_issue_cycle() const { return issue_cycle; }
  unsigned long long get_mio_service_cycle() const {
    return m_mio_service_cycle;
  }
  void set_mio_service_cycle(unsigned long long cycle) {
    m_mio_service_cycle = cycle;
  }
  unsigned long long get_streamID() const { return m_streamID; }
  unsigned get_schd_id() const { return m_scheduler_id; }
  active_mask_t get_warp_active_mask() const { return m_warp_active_mask; }
  void set_current_lane(unsigned lane) { m_current_lane = lane; }
  unsigned current_lane() const { return m_current_lane; }

 protected:
  unsigned m_uid;
  unsigned long long m_streamID;
  bool m_empty;
  bool m_cache_hit;
  unsigned long long issue_cycle;
  unsigned long long m_mio_service_cycle;
  unsigned cycles;  // used for implementing initiation interval delay
  bool m_shared_dispatch_bank_conflict;
  bool m_isatomic;
  bool should_do_atomic;
  active_mask_t m_dsm_atomic_lanes;
  bool m_is_printf;
  unsigned m_warp_id;
  unsigned m_dynamic_warp_id;
  unsigned m_current_lane;
  const core_config *m_config;
  active_mask_t m_warp_active_mask;  // dynamic active mask for timing model
                                     // (after predication)
  active_mask_t
      m_warp_issued_mask;  // active mask at issue (prior to predication test)
                           // -- for instruction counting

  struct per_thread_info {
    per_thread_info() {
      for (unsigned i = 0; i < MAX_ACCESSES_PER_INSN_PER_THREAD; i++)
        memreqaddr[i] = 0;
      memreqaddr_count = 0;
      memory_access_size = 0;
      memory_access_size_valid = false;
    }
    dram_callback_t callback;
    unsigned memory_access_size;
    bool memory_access_size_valid;
    unsigned memreqaddr_count;
    new_addr_type
        memreqaddr[MAX_ACCESSES_PER_INSN_PER_THREAD];  // effective address,
                                                       // upto 8 different
                                                       // requests (to support
                                                       // 32B access in 8 chunks
                                                       // of 4B each)
  };
  bool m_per_scalar_thread_valid;
  std::vector<per_thread_info> m_per_scalar_thread;
  bool m_mem_accesses_created;
  std::list<mem_access_t> m_accessq;

  unsigned m_scheduler_id;  // the scheduler that issues this inst
  bool m_wgmma_warpgroup;
  unsigned m_wgmma_warpgroup_size;
  unsigned m_wgmma_warpgroup_base_warp_id;
  unsigned m_wgmma_warpgroup_warp_id[4];

  // Jin: cdp support
 public:
  int m_is_cdp;

  // Ni: add boolean to indicate whether the instruction is ldgsts
  bool m_is_ldgsts;
  bool m_is_ldgdepbar;
  bool m_is_depbar;
  bool m_is_cp_async_mbarrier_arrive;

  unsigned int m_depbar_group_no;

  // Remote shared accesses are tracked by the DSM endpoint.
  bool m_dsm_remote;
  bool m_smem_exposed;
  unsigned m_smem_got;
  bool is_dsm_remote() const { return m_dsm_remote; }
  void set_dsm_remote(bool remote) { m_dsm_remote = remote; }
};

#ifdef FLASH_GPGPU_SIM
inline void move_warp(warp_inst_t *&dst, warp_inst_t *&src) {
  // assert(dst->empty());
  warp_inst_t *temp = dst;
  dst = src;
  src = temp;
  // src->clear();
}
#else
void move_warp(warp_inst_t *&dst, warp_inst_t *&src);
#endif

size_t get_kernel_code_size(class function_info *entry);
class checkpoint {
 public:
  checkpoint();
  ~checkpoint() { printf("clasfsfss destructed\n"); }

  void load_global_mem(class memory_space *temp_mem, char *f1name);
  void store_global_mem(class memory_space *mem, char *fname, char *format);
  unsigned radnom;
};
/*
 * This abstract class used as a base for functional and performance and
 * simulation, it has basic functional simulation data structures and
 * procedures.
 */
class core_t {
 public:
  core_t(gpgpu_sim *gpu, kernel_info_t *kernel, unsigned warp_size,
         unsigned threads_per_shader)
      : m_gpu(gpu),
        m_kernel(kernel),
        m_simt_stack(NULL),
        m_thread(NULL),
        m_warp_size(warp_size) {
    m_warp_count = threads_per_shader / m_warp_size;
    // Handle the case where the number of threads is not a
    // multiple of the warp size
    if (threads_per_shader % m_warp_size != 0) {
      m_warp_count += 1;
    }
    assert(m_warp_count * m_warp_size > 0);
    m_thread = (ptx_thread_info **)calloc(m_warp_count * m_warp_size,
                                          sizeof(ptx_thread_info *));
    initilizeSIMTStack(m_warp_count, m_warp_size);

    for (unsigned i = 0; i < MAX_CTA_PER_SHADER; i++) {
      for (unsigned j = 0; j < MAX_BARRIERS_PER_CTA; j++) {
        reduction_storage[i][j] = 0;
        reduction_active[i][j] = false;
      }
    }
  }
  virtual ~core_t() { free(m_thread); }
  virtual void warp_exit(unsigned warp_id) = 0;
  virtual bool warp_waiting_at_barrier(unsigned warp_id) const = 0;
  virtual void checkExecutionStatusAndUpdate(warp_inst_t &inst, unsigned t,
                                             unsigned tid) = 0;
  class gpgpu_sim *get_gpu() { return m_gpu; }
  void execute_warp_inst_t(warp_inst_t &inst, unsigned warpId = (unsigned)-1);
  bool ptx_thread_done(unsigned hw_thread_id) const;
  virtual void updateSIMTStack(unsigned warpId, warp_inst_t *inst);
  void initilizeSIMTStack(unsigned warp_count, unsigned warps_size);
  void deleteSIMTStack();
  warp_inst_t getExecuteWarp(unsigned warpId);
  void get_pdom_stack_top_info(unsigned warpId, unsigned *pc,
                               unsigned *rpc) const;
  kernel_info_t *get_kernel_info() { return m_kernel; }
  class ptx_thread_info **get_thread_info() { return m_thread; }
  unsigned get_warp_size() const { return m_warp_size; }
  // PTX lanes execute serially on the host. SHFL must read the pre-instruction
  // source image even when destination and source alias. Scratch is per core,
  // reset for each warp instruction, and never shared between host workers.
  bool shuffle_sources_valid() const { return m_shuffle_sources_valid; }
  uint32_t *shuffle_sources() { return m_shuffle_sources; }
  void mark_shuffle_sources_valid() { m_shuffle_sources_valid = true; }
  void and_reduction(unsigned ctaid, unsigned barid, bool value) {
    begin_reduction(ctaid, barid, 1);
    reduction_storage[ctaid][barid] &= value;
  }
  void or_reduction(unsigned ctaid, unsigned barid, bool value) {
    begin_reduction(ctaid, barid, 0);
    reduction_storage[ctaid][barid] |= value;
  }
  void popc_reduction(unsigned ctaid, unsigned barid, bool value) {
    begin_reduction(ctaid, barid, 0);
    reduction_storage[ctaid][barid] += value;
  }
  void begin_reduction(unsigned ctaid, unsigned barid, unsigned identity) {
    assert(ctaid < MAX_CTA_PER_SHADER && barid < MAX_BARRIERS_PER_CTA);
    if (!reduction_active[ctaid][barid]) {
      reduction_storage[ctaid][barid] = identity;
      reduction_active[ctaid][barid] = true;
    }
  }
  void reset_reduction(unsigned ctaid, unsigned barid) {
    assert(ctaid < MAX_CTA_PER_SHADER && barid < MAX_BARRIERS_PER_CTA);
    reduction_active[ctaid][barid] = false;
  }
  unsigned get_reduction_value(unsigned ctaid, unsigned barid) {
    assert(ctaid < MAX_CTA_PER_SHADER && barid < MAX_BARRIERS_PER_CTA);
    assert(reduction_active[ctaid][barid]);
    return reduction_storage[ctaid][barid];
  }

 protected:
  class gpgpu_sim *m_gpu;
  kernel_info_t *m_kernel;
  simt_stack **m_simt_stack;  // pdom based reconvergence context for each warp
  class ptx_thread_info **m_thread;
  unsigned m_warp_size;
  unsigned m_warp_count;
  uint32_t m_shuffle_sources[MAX_WARP_SIZE]{};
  bool m_shuffle_sources_valid = false;
  unsigned reduction_storage[MAX_CTA_PER_SHADER][MAX_BARRIERS_PER_CTA];
  bool reduction_active[MAX_CTA_PER_SHADER][MAX_BARRIERS_PER_CTA];
};

// register that can hold multiple instructions.
class register_set {
 public:
  register_set(unsigned num, const char *name) {
    for (unsigned i = 0; i < num; i++) {
      regs.push_back(new warp_inst_t());
    }
    m_name = name;
  }
  const char *get_name() { return m_name; }
  bool has_free() {
    for (unsigned i = 0; i < regs.size(); i++) {
      if (regs[i]->empty()) {
        return true;
      }
    }
    return false;
  }
  bool has_free(bool sub_core_model, unsigned reg_id) {
    // in subcore model, each sched has a one specific reg to use (based on
    // sched id)
    if (!sub_core_model) return has_free();

    assert(reg_id < regs.size());
    return regs[reg_id]->empty();
  }
  bool has_ready() {
    for (unsigned i = 0; i < regs.size(); i++) {
      if (not regs[i]->empty()) {
        return true;
      }
    }
    return false;
  }
  bool has_ready(bool sub_core_model, unsigned reg_id) {
    if (!sub_core_model) return has_ready();
    assert(reg_id < regs.size());
    return (not regs[reg_id]->empty());
  }

  unsigned get_ready_reg_id() {
    // for sub core model we need to figure which reg_id has the ready warp
    // this function should only be called if has_ready() was true
    assert(has_ready());
    warp_inst_t **ready;
    ready = NULL;
    unsigned reg_id = 0;
    for (unsigned i = 0; i < regs.size(); i++) {
      if (not regs[i]->empty()) {
        if (ready and (*ready)->get_uid() < regs[i]->get_uid()) {
          // ready is oldest
        } else {
          ready = &regs[i];
          reg_id = i;
        }
      }
    }
    return reg_id;
  }
  unsigned get_schd_id(unsigned reg_id) {
    assert(not regs[reg_id]->empty());
    return regs[reg_id]->get_schd_id();
  }
  void move_in(warp_inst_t *&src) {
    warp_inst_t **free = get_free();
    move_warp(*free, src);
  }
  // void copy_in( warp_inst_t* src ){
  //   src->copy_contents_to(*get_free());
  //}
  void move_in(bool sub_core_model, unsigned reg_id, warp_inst_t *&src) {
    warp_inst_t **free;
    if (!sub_core_model) {
      free = get_free();
    } else {
      assert(reg_id < regs.size());
      free = get_free(sub_core_model, reg_id);
    }
    move_warp(*free, src);
  }

  void move_out_to(warp_inst_t *&dest) {
    warp_inst_t **ready = get_ready();
    move_warp(dest, *ready);
  }
  void move_out_to(bool sub_core_model, unsigned reg_id, warp_inst_t *&dest) {
    if (!sub_core_model) {
      return move_out_to(dest);
    }
    warp_inst_t **ready = get_ready(sub_core_model, reg_id);
    assert(ready != NULL);
    move_warp(dest, *ready);
  }

  warp_inst_t **get_ready() {
    warp_inst_t **ready;
    ready = NULL;
    for (unsigned i = 0; i < regs.size(); i++) {
      if (not regs[i]->empty()) {
        if (ready and (*ready)->get_uid() < regs[i]->get_uid()) {
          // ready is oldest
        } else {
          ready = &regs[i];
        }
      }
    }
    return ready;
  }
  template <typename Predicate>
  warp_inst_t **get_ready_if(Predicate predicate) {
    warp_inst_t **ready = NULL;
    for (unsigned i = 0; i < regs.size(); i++) {
      if (not regs[i]->empty() && predicate(*regs[i])) {
        if (ready and (*ready)->get_uid() < regs[i]->get_uid()) {
          // ready is oldest
        } else {
          ready = &regs[i];
        }
      }
    }
    return ready;
  }
  warp_inst_t **get_ready(bool sub_core_model, unsigned reg_id) {
    if (!sub_core_model) return get_ready();
    warp_inst_t **ready;
    ready = NULL;
    assert(reg_id < regs.size());
    if (not regs[reg_id]->empty()) ready = &regs[reg_id];
    return ready;
  }

  void print(FILE *fp) const {
    fprintf(fp, "%s : @%p\n", m_name, this);
    for (unsigned i = 0; i < regs.size(); i++) {
      fprintf(fp, "     ");
      regs[i]->print(fp);
      fprintf(fp, "\n");
    }
  }

  warp_inst_t **get_free() {
    for (unsigned i = 0; i < regs.size(); i++) {
      if (regs[i]->empty()) {
        return &regs[i];
      }
    }
    assert(0 && "No free registers found");
    return NULL;
  }

  warp_inst_t **get_free(bool sub_core_model, unsigned reg_id) {
    // in subcore model, each sched has a one specific reg to use (based on
    // sched id)
    if (!sub_core_model) return get_free();

    assert(reg_id < regs.size());
    if (regs[reg_id]->empty()) {
      return &regs[reg_id];
    }
    assert(0 && "No free register found");
    return NULL;
  }

  unsigned get_size() { return regs.size(); }

 private:
  std::vector<warp_inst_t *> regs;
  const char *m_name;
};

#endif  // #ifdef __cplusplus

#endif  // #ifndef ABSTRACT_HARDWARE_MODEL_INCLUDED
