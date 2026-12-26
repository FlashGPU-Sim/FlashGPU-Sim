// This file created from cuda_runtime_api.h distributed with CUDA 1.1
// Changes Copyright 2009,  Tor M. Aamodt, Ali Bakhoda and George L. Yuan
// University of British Columbia

/*
 * cuda_runtime_api.cc
 *
 * Copyright © 2009 by Tor M. Aamodt, Wilson W. L. Fung, Ali Bakhoda,
 * George L. Yuan and the University of British Columbia, Vancouver,
 * BC V6T 1Z4, All Rights Reserved.
 *
 * THIS IS A LEGAL DOCUMENT BY DOWNLOADING GPGPU-SIM, YOU ARE AGREEING TO THESE
 * TERMS AND CONDITIONS.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNERS OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 *
 * NOTE: The files libcuda/cuda_runtime_api.c and src/cuda-sim/cuda-math.h
 * are derived from the CUDA Toolset available from http://www.nvidia.com/cuda
 * (property of NVIDIA).  The files benchmarks/BlackScholes/ and
 * benchmarks/template/ are derived from the CUDA SDK available from
 * http://www.nvidia.com/cuda (also property of NVIDIA).  The files from
 * src/intersim/ are derived from Booksim (a simulator provided with the
 * textbook "Principles and Practices of Interconnection Networks" available
 * from http://cva.stanford.edu/books/ppin/). As such, those files are bound by
 * the corresponding legal terms and conditions set forth separately (original
 * copyright notices are left in files from these sources and where we have
 * modified a file our copyright notice appears before the original copyright
 * notice).
 *
 * Using this version of GPGPU-Sim requires a complete installation of CUDA
 * which is distributed seperately by NVIDIA under separate terms and
 * conditions.  To use this version of GPGPU-Sim with OpenCL requires a
 * recent version of NVIDIA's drivers which support OpenCL.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the University of British Columbia nor the names of
 * its contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * 4. This version of GPGPU-SIM is distributed freely for non-commercial use
 * only.
 *
 * 5. No nonprofit user may place any restrictions on the use of this software,
 * including as modified by the user, by any other authorized user.
 *
 * 6. GPGPU-SIM was developed primarily by Tor M. Aamodt, Wilson W. L. Fung,
 * Ali Bakhoda, George L. Yuan, at the University of British Columbia,
 * Vancouver, BC V6T 1Z4
 */

/*
 * Copyright 1993-2007 NVIDIA Corporation.  All rights reserved.
 *
 * NOTICE TO USER:
 *
 * This source code is subject to NVIDIA ownership rights under U.S. and
 * international Copyright laws.  Users and possessors of this source code
 * are hereby granted a nonexclusive, royalty-free license to use this code
 * in individual and commercial software.
 *
 * NVIDIA MAKES NO REPRESENTATION ABOUT THE SUITABILITY OF THIS SOURCE
 * CODE FOR ANY PURPOSE.  IT IS PROVIDED "AS IS" WITHOUT EXPRESS OR
 * IMPLIED WARRANTY OF ANY KIND.  NVIDIA DISCLAIMS ALL WARRANTIES WITH
 * REGARD TO THIS SOURCE CODE, INCLUDING ALL IMPLIED WARRANTIES OF
 * MERCHANTABILITY, NONINFRINGEMENT, AND FITNESS FOR A PARTICULAR PURPOSE.
 * IN NO EVENT SHALL NVIDIA BE LIABLE FOR ANY SPECIAL, INDIRECT, INCIDENTAL,
 * OR CONSEQUENTIAL DAMAGES, OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS
 * OF USE, DATA OR PROFITS,  WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE
 * OR OTHER TORTIOUS ACTION,  ARISING OUT OF OR IN CONNECTION WITH THE USE
 * OR PERFORMANCE OF THIS SOURCE CODE.
 *
 * U.S. Government End Users.   This source code is a "commercial item" as
 * that term is defined at  48 C.F.R. 2.101 (OCT 1995), consisting  of
 * "commercial computer  software"  and "commercial computer software
 * documentation" as such terms are  used in 48 C.F.R. 12.212 (SEPT 1995)
 * and is provided to the U.S. Government only as a commercial end item.
 * Consistent with 48 C.F.R.12.212 and 48 C.F.R. 227.7202-1 through
 * 227.7202-4 (JUNE 1995), all U.S. Government End Users acquire the
 * source code with only those rights set forth herein.
 *
 * Any use of this source code in individual and commercial software must
 * include, in the user documentation and internal comments to the code,
 * the above Disclaimer and U.S. Government End Users Notice.
 */

#include <assert.h>
#include <cctype>
#include "ptx_image_select.h"
#include <elf.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>
#ifdef OPENGL_SUPPORT
#define GL_GLEXT_PROTOTYPES
#ifdef __APPLE__
#include <GLUT/glut.h>  // Apple's version of GLUT is here
#else
#include <GL/gl.h>
#endif
#endif

#define __CUDA_RUNTIME_API_H__
// clang-format off
#include "host_defines.h"
#include "builtin_types.h"
#include "driver_types.h"
#include "cuda_api.h"
#if defined(__has_include)
#if __has_include("cudaProfiler.h")
#include "cudaProfiler.h"
#else
typedef enum CUoutput_mode_enum {
  CU_OUT_KEY_VALUE_PAIR = 0x00,
  CU_OUT_CSV = 0x01
} CUoutput_mode;
#endif
#else
#include "cudaProfiler.h"
#endif
// clang-format on
#if (CUDART_VERSION < 8000)
#include "__cudaFatFormat.h"
#endif
#include "../src/abstract_hardware_model.h"
#include "../src/cuda-sim/cuda-sim.h"
#include "../src/cuda-sim/ptx_ir.h"
#include "../src/cuda-sim/ptx_loader.h"
#include "../src/cuda-sim/ptx_parser.h"
#include "../src/gpgpu-sim/flash/tensormap.h"
#include "../src/gpgpu-sim/flash/sass/runtime/runtime_adapter.h"
#include "../src/gpgpu-sim/gpu-sim.h"
#include "../src/gpgpusim_entrypoint.h"
#include "../src/stream_manager.h"
#include "../src/trace.h"
#include "cuda_api_object.h"
#include "gpgpu_context.h"

typedef cudaKernel_t CUkernel;

#include <pthread.h>
#include <cstdlib>
#include <algorithm>
#include <semaphore.h>

#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

// SST cycle
extern bool SST_Cycle();

/*DEVICE_BUILTIN*/
struct cudaArray {
  void *devPtr;
  int devPtr32;
  struct cudaChannelFormatDesc desc;
  int width;
  int height;
  int size;  // in bytes
  unsigned dimensions;
};

#if !defined(__dv)
#if defined(__cplusplus)
#define __dv(v) = v
#else /* __cplusplus */
#define __dv(v)
#endif /* __cplusplus */
#endif /* !__dv */

cudaError_t g_last_cudaError = cudaSuccess;

void register_ptx_function(const char *name, function_info *impl) {
  // no longer need this
}

#if defined __APPLE__
#define __my_func__ __PRETTY_FUNCTION__
#else
#if defined __cplusplus ? __GNUC_PREREQ(2, 6) : __GNUC_PREREQ(2, 4)
#define __my_func__ __PRETTY_FUNCTION__
#else
#if defined __STDC_VERSION__ && __STDC_VERSION__ >= 199901L
#define __my_func__ __func__
#else
#define __my_func__ ((__const char *)0)
#endif
#endif
#endif

struct _cuda_device_id *gpgpu_context::GPGPUSim_Init() {
  _cuda_device_id *the_device = the_gpgpusim->the_cude_device;
  if (!the_device) {
    gpgpu_sim *the_gpu = gpgpu_ptx_sim_init_perf();

    cudaDeviceProp *prop = (cudaDeviceProp *)calloc(sizeof(cudaDeviceProp), 1);
    snprintf(prop->name, sizeof(prop->name), "%s",
             g_gpgpusim_version_string);
    prop->major = the_gpu->compute_capability_major();
    prop->minor = the_gpu->compute_capability_minor();
    prop->totalGlobalMem = 0x80000000 /* 2 GB */;
    prop->memPitch = 0;
    if (prop->major >= 2) {
      prop->maxThreadsPerBlock = 1024;
      prop->maxThreadsDim[0] = 1024;
      prop->maxThreadsDim[1] = 1024;
    } else {
      prop->maxThreadsPerBlock = 512;
      prop->maxThreadsDim[0] = 512;
      prop->maxThreadsDim[1] = 512;
    }

    prop->maxThreadsDim[2] = 64;
    prop->maxGridSize[0] = 0x40000000;
    prop->maxGridSize[1] = 0x40000000;
    prop->maxGridSize[2] = 0x40000000;
    prop->totalConstMem = 0x40000000;
    prop->textureAlignment = 0;
    //        * TODO: Update the .config and xml files of all GPU config files
    //        with new value of sharedMemPerBlock and regsPerBlock
    prop->sharedMemPerBlock = the_gpu->shared_mem_per_block();
#if (CUDART_VERSION > 5050)
    prop->regsPerMultiprocessor = the_gpu->num_registers_per_core();
    prop->sharedMemPerMultiprocessor = the_gpu->shared_mem_size();
#endif
#if (CUDART_VERSION >= 9000)
    prop->sharedMemPerBlockOptin = the_gpu->shared_mem_per_block_optin();
#endif
    prop->sharedMemPerBlock = the_gpu->shared_mem_per_block();
    prop->regsPerBlock = the_gpu->num_registers_per_block();
    prop->warpSize = the_gpu->wrp_size();
#if (CUDART_VERSION < 13000)
    prop->clockRate = the_gpu->shader_clock();
#endif
#if (CUDART_VERSION >= 2010)
    prop->multiProcessorCount = the_gpu->get_config().num_shader();
#endif
#if (CUDART_VERSION >= 4000)
    prop->maxThreadsPerMultiProcessor = the_gpu->threads_per_core();
#endif
    the_gpu->set_prop(prop);
    the_gpgpusim->the_cude_device = new _cuda_device_id(the_gpu);
    the_device = the_gpgpusim->the_cude_device;
  }
  start_sim_thread(1);
  return the_device;
}

CUctx_st *GPGPUSim_Context(gpgpu_context *ctx) {
  // static CUctx_st *the_context = NULL;
  CUctx_st *the_context = ctx->the_gpgpusim->the_context;
  if (the_context == NULL) {
    _cuda_device_id *the_gpu = ctx->GPGPUSim_Init();
    ctx->the_gpgpusim->the_context = new CUctx_st(the_gpu);
    the_context = ctx->the_gpgpusim->the_context;
  }
  return the_context;
}

gpgpu_context *GPGPU_Context() {
  static gpgpu_context *gpgpu_ctx = NULL;
  if (gpgpu_ctx == NULL) {
    gpgpu_ctx = new gpgpu_context();
  }
  return gpgpu_ctx;
}

void ptxinfo_data::ptxinfo_addinfo() {
  CUctx_st *context = GPGPUSim_Context(gpgpu_ctx);
  if (!get_ptxinfo_kname()) {
    /* This info is not per kernel (since CUDA 5.0 some info (e.g. gmem, and
     * cmem) is added at the beginning for the whole binary ) */
    print_ptxinfo();
    context->add_ptxinfo(get_ptxinfo());
    clear_ptxinfo();
    return;
  }
  if (!strcmp("__cuda_dummy_entry__", get_ptxinfo_kname())) {
    // this string produced by ptxas for empty ptx files (e.g., bandwidth test)
    clear_ptxinfo();
    return;
  }
  print_ptxinfo();
  context->add_ptxinfo(get_ptxinfo_kname(), get_ptxinfo());
  clear_ptxinfo();
}

void cuda_not_implemented(const char *func, unsigned line) {
  fflush(stdout);
  fflush(stderr);
  printf(
      "\n\nGPGPU-Sim PTX: Execution error: CUDA API function \"%s()\" has not "
      "been implemented yet.\n"
      "                 [$GPGPUSIM_ROOT/libcuda/%s around line %u]\n\n\n",
      func, __FILE__, line);
  fflush(stdout);
  abort();
}

void announce_call(const char *func) {
  printf("\n\nGPGPU-Sim PTX: CUDA API function \"%s\" has been called.\n",
         func);
  fflush(stdout);
}

#define gpgpusim_ptx_error(msg, ...) \
  gpgpusim_ptx_error_impl(__func__, __FILE__, __LINE__, msg, ##__VA_ARGS__)
#define gpgpusim_ptx_assert(cond, msg, ...)                           \
  gpgpusim_ptx_assert_impl((cond), __func__, __FILE__, __LINE__, msg, \
                           ##__VA_ARGS__)

void gpgpusim_ptx_error_impl(const char *func, const char *file, unsigned line,
                             const char *msg, ...) {
  va_list ap;
  char buf[1024];
  va_start(ap, msg);
  vsnprintf(buf, 1024, msg, ap);
  va_end(ap);

  printf("GPGPU-Sim CUDA API: %s\n", buf);
  printf("                    [%s:%u : %s]\n", file, line, func);
  abort();
}

void gpgpusim_ptx_assert_impl(int test_value, const char *func,
                              const char *file, unsigned line, const char *msg,
                              ...) {
  va_list ap;
  char buf[1024];
  va_start(ap, msg);
  vsnprintf(buf, 1024, msg, ap);
  va_end(ap);

  if (test_value == 0) gpgpusim_ptx_error_impl(func, file, line, msg);
}

typedef std::map<unsigned, CUevent_st *> event_tracker_t;

int CUevent_st::m_next_event_uid;
event_tracker_t g_timer_events;

extern int cuobjdump_lex_init(yyscan_t *scanner);
extern void cuobjdump_set_in(FILE *_in_str, yyscan_t yyscanner);
extern int cuobjdump_parse(yyscan_t scanner, struct cuobjdump_parser *parser,
                           std::list<cuobjdumpSection *> &cuobjdumpSectionList);
extern int cuobjdump_lex_destroy(yyscan_t scanner);

enum cuobjdumpSectionType { PTXSECTION = 0, ELFSECTION };

// sectiontype: 0 for ptx, 1 for elf
void addCuobjdumpSection(int sectiontype,
                         std::list<cuobjdumpSection *> &cuobjdumpSectionList) {
  if (sectiontype)
    cuobjdumpSectionList.push_front(new cuobjdumpELFSection());
  else
    cuobjdumpSectionList.push_front(new cuobjdumpPTXSection());
  printf("## Adding new section %s\n", sectiontype ? "ELF" : "PTX");
}

void setCuobjdumparch(const char *arch,
                      std::list<cuobjdumpSection *> &cuobjdumpSectionList) {
  unsigned archnum;
  sscanf(arch, "sm_%u", &archnum);
  assert(archnum && "cannot have sm_0");
  printf("Adding arch: %s\n", arch);
  cuobjdumpSectionList.front()->setArch(archnum);
}

void setCuobjdumpidentifier(
    const char *identifier,
    std::list<cuobjdumpSection *> &cuobjdumpSectionList) {
  printf("Adding identifier: %s\n", identifier);
  cuobjdumpSectionList.front()->setIdentifier(identifier);
}

void setCuobjdumpptxfilename(
    const char *filename, std::list<cuobjdumpSection *> &cuobjdumpSectionList) {
  printf("Adding ptx filename: %s\n", filename);
  cuobjdumpSection *x = cuobjdumpSectionList.front();
  if (dynamic_cast<cuobjdumpPTXSection *>(x) == NULL) {
    assert(0 &&
           "You shouldn't be trying to add a ptxfilename to an elf section");
  }
  (dynamic_cast<cuobjdumpPTXSection *>(x))->setPTXfilename(filename);
}

void setCuobjdumpelffilename(
    const char *filename, std::list<cuobjdumpSection *> &cuobjdumpSectionList) {
  if (dynamic_cast<cuobjdumpELFSection *>(cuobjdumpSectionList.front()) ==
      NULL) {
    assert(0 &&
           "You shouldn't be trying to add a elffilename to an ptx section");
  }
  (dynamic_cast<cuobjdumpELFSection *>(cuobjdumpSectionList.front()))
      ->setELFfilename(filename);
}

void setCuobjdumpsassfilename(
    const char *filename, std::list<cuobjdumpSection *> &cuobjdumpSectionList) {
  if (dynamic_cast<cuobjdumpELFSection *>(cuobjdumpSectionList.front()) ==
      NULL) {
    assert(0 &&
           "You shouldn't be trying to add a sassfilename to an ptx section");
  }
  (dynamic_cast<cuobjdumpELFSection *>(cuobjdumpSectionList.front()))
      ->setSASSfilename(filename);
}

//! Return the executable file of the process containing the PTX/SASS code
//!
//! This Function returns the executable file ran by the process.  This
//! executable is supposed to contain the PTX/SASS code.  It provides workaround
//! for processes running on valgrind by dereferencing /proc/<pid>/exe within
//! the GPGPU-Sim process before calling cuobjdump to extract PTX/SASS.  This is
//! needed because valgrind uses x86 emulation to detect memory leak.  Other
//! processes (e.g. cuobjdump) reading /proc/<pid>/exe will see the emulator
//! executable instead of the application binary.
//!
// In SST need the string to pass the binary information
// as we cannot get it from /proc/self/exe
std::string get_app_binary(const char *fn) {
  printf("self exe links to: %s\n", fn);
  return fn;
}

std::string get_app_binary() {
  char self_exe_path[1025];
#ifdef __APPLE__
  uint32_t size = sizeof(self_exe_path);
  if (_NSGetExecutablePath(self_exe_path, &size) != 0) {
    printf("GPGPU-Sim ** ERROR: _NSGetExecutablePath input buffer too small\n");
    exit(1);
  }
#else
  std::stringstream exec_link;
  exec_link << "/proc/self/exe";

  // ssize_t path_length = readlink(exec_link.str().c_str(), self_exe_path, 1024);
  ssize_t path_length = readlink("/proc/self/exe", self_exe_path, 1024);
  assert(path_length != -1);
  self_exe_path[path_length] = '\0';
#endif

  printf("self exe links to: %s\n", self_exe_path);
  return self_exe_path;
}

// above func gives abs path whereas this give just the name of application.
char *get_app_binary_name(std::string abs_path) {
  char *self_exe_path = NULL;
#ifdef __APPLE__
  // TODO: get apple device and check the result.
  printf("WARNING: not tested for Apple-mac devices \n");
  abort();
#else
  char *buf = strdup(abs_path.c_str());
  char *token = strtok(buf, "/");
  while (token != NULL) {
    self_exe_path = token;
    token = strtok(NULL, "/");
  }
#endif
  self_exe_path = strtok(self_exe_path, ".");
  printf("self exe links to: %s\n", self_exe_path);
  return self_exe_path;
}

static int get_app_cuda_version_internal(std::string app_binary) {
  int app_cuda_version = 0;
  char fname[1024];
  snprintf(fname, 1024, "_app_cuda_version_XXXXXX");
  int fd = mkstemp(fname);
  close(fd);
  // Weili: Add way to extract CUDA version information from Balar Vanadis
  // binary (stored as a const string)
  // Try ldd first, then fall back to readelf for cases where ldd doesn't
  // display libcudart (e.g., gpgpu-sim's libcudart.so has no versioned SONAME)
  std::string app_cuda_version_command =
      "{ ldd " + app_binary +
      " | grep libcudart.so | sed  's/.*libcudart.so.\\(.*\\) =>.*/\\1/'; "
      "readelf -d " +
      app_binary +
      " 2>/dev/null | grep 'libcudart.so\\.' | sed "
      "'s/.*libcudart.so\\.\\([0-9][0-9.]*\\)\\].*/\\1/'; "
      "strings " +
      app_binary +
      " | grep libcudart_vanadis.a | sed  "
      "'s/.*libcudart_vanadis.a.\\(.*\\)/\\1/'; } | grep -E '^[0-9]+' | "
      "head -1 > " +
      fname;
  int res = system(app_cuda_version_command.c_str());
  if (res == -1) {
    printf("Error - Cannot detect the app's CUDA version. Command: %s\n",
           app_cuda_version_command.c_str());
    exit(1);
  }
  FILE *cmd = fopen(fname, "r");
  char buf[256];
  while (fgets(buf, sizeof(buf), cmd) != 0) {
    std::cout << buf;
    app_cuda_version = atoi(buf);
  }
  fclose(cmd);
  if (app_cuda_version == 0) {
    printf("Error - Cannot detect the app's CUDA version. Command: %s\n",
           app_cuda_version_command.c_str());
    exit(1);
  }
  return app_cuda_version;
}

static int get_app_cuda_version(const char *fn) {
  // Use for other simulator integration
  std::string app_binary = get_app_binary(fn);
  return get_app_cuda_version_internal(app_binary);
}

static int get_app_cuda_version() {
  std::string app_binary = get_app_binary();
  return get_app_cuda_version_internal(app_binary);
}

//! Keep track of the association between filename and cubin handle
void cuda_runtime_api::cuobjdumpRegisterFatBinary(unsigned int handle,
                                                  const char *filename,
                                                  CUctx_st *context) {
  fatbinmap[handle] = filename;
}

/*******************************************************************************
 * Add internal cuda runtime API call to accept gpgpu_context *
 *******************************************************************************/
cudaError_t cudaSetDeviceInternal(int device, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // set the active device to run cuda
  if (device <= ctx->GPGPUSim_Init()->num_devices()) {
    ctx->api->g_active_device = device;
    return g_last_cudaError = cudaSuccess;
  } else {
    return g_last_cudaError = cudaErrorInvalidDevice;
  }
}

cudaError_t cudaGetDeviceInternal(int *device,
                                  gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  *device = ctx->api->g_active_device;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaDeviceGetLimitInternal(
    size_t *pValue, cudaLimit limit, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  _cuda_device_id *dev = ctx->GPGPUSim_Init();
  const struct cudaDeviceProp *prop = dev->get_prop();
  const gpgpu_sim_config &config = dev->get_gpgpu()->get_config();
  switch (limit) {
    case 0:  // cudaLimitStackSize
      *pValue = config.stack_limit();
      break;
    case 2:  // cudaLimitMallocHeapSize
      *pValue = config.heap_limit();
      break;
#if (CUDART_VERSION > 5050)
    case 3:  // cudaLimitDevRuntimeSyncDepth
      if (prop->major > 2) {
        *pValue = config.sync_depth_limit();
        break;
      } else {
        printf("ERROR:Limit %d is not supported on this architecture \n",
               limit);
        abort();
      }
    case 4:  // cudaLimitDevRuntimePendingLaunchCount
      if (prop->major > 2) {
        *pValue = config.pending_launch_count_limit();
        break;
      } else {
        printf("ERROR:Limit %d is not supported on this architecture \n",
               limit);
        abort();
      }
#endif
    default:
      printf("ERROR:Limit %d unimplemented \n", limit);
      abort();
  }
  return g_last_cudaError = cudaSuccess;
}

// Helper function to allocate unique fatbin/module handles
static unsigned get_next_fat_bin_handle() {
  static unsigned next_fat_bin_handle = 1;
  unsigned handle = next_fat_bin_handle;
  next_fat_bin_handle++;
  return handle;
}

static bool file_exists(const std::string &path) {
  std::ifstream file(path.c_str());
  return file.good();
}

static std::string sidecar_ptx_for_module(const char *module_path) {
  std::string path(module_path);
  const std::string cubin_suffix = ".cubin";
  if (path.length() <= cubin_suffix.length()) return "";
  if (path.compare(path.length() - cubin_suffix.length(), cubin_suffix.length(),
                   cubin_suffix) != 0) {
    return "";
  }
  std::string ptx_path =
      path.substr(0, path.length() - cubin_suffix.length()) + ".ptx";
  return file_exists(ptx_path) ? ptx_path : "";
}

static std::string ptx_target_from_file(const std::string &ptx_path) {
  std::ifstream file(ptx_path.c_str());
  std::string line;
  while (std::getline(file, line)) {
    size_t target_pos = line.find(".target");
    if (target_pos == std::string::npos) continue;
    size_t sm_pos = line.find("sm_", target_pos);
    if (sm_pos == std::string::npos) continue;
    size_t end = line.find_first_of(", \t\r\n", sm_pos);
    return line.substr(sm_pos, end == std::string::npos ? std::string::npos
                                                        : end - sm_pos);
  }
  return "";
}

static std::string get_cuda_library_ptx_path() {
  const char *ptx_path = getenv("GPGPUSIM_CUDA_LIBRARY_PTX");
  if (ptx_path != NULL && strlen(ptx_path) != 0) return std::string(ptx_path);

  ptx_path = getenv("PTX_SIM_KERNELFILE");
  if (ptx_path != NULL && strlen(ptx_path) != 0) return std::string(ptx_path);

  return std::string();
}

static CUresult load_module_from_ptx_file(CUmodule *module,
                                          const std::string &ptx_path,
                                          const char *caller) {
  gpgpu_context *ctx = GPGPU_Context();
  if (!ctx) {
    printf("ERROR: No active GPGPU context\n");
    return CUDA_ERROR_INVALID_HANDLE;
  }

  if (ptx_path.empty() || !file_exists(ptx_path)) {
    printf("GPGPU-Sim PTX: ERROR: %s sidecar PTX not found: %s\n", caller,
           ptx_path.c_str());
    return CUDA_ERROR_INVALID_VALUE;
  }

  CUctx_st *context = GPGPUSim_Context(ctx);
  unsigned module_handle = get_next_fat_bin_handle();
  printf("GPGPU-Sim PTX: %s loading module handle %u using PTX sidecar %s\n",
         caller, module_handle, ptx_path.c_str());

  symbol_table *symtab =
      ctx->gpgpu_ptx_sim_load_ptx_from_filename(ptx_path.c_str());
  context->add_binary(symtab, module_handle);
  ctx->api->fatbinmap[module_handle] = ptx_path;
  ctx->api->fatbin_registered[module_handle] = true;
  ctx->api->name_symtab[ptx_path] = symtab;

  std::string arch = ptx_target_from_file(ptx_path);
  if (arch.empty()) {
    unsigned forced_capability =
        context->get_device()->get_gpgpu()->get_config().get_forced_max_capability();
    if (forced_capability == 0) forced_capability = 20;
    arch = "sm_" + std::to_string(forced_capability);
  }
  ctx->gpgpu_ptx_info_load_from_filename(ptx_path.c_str(), arch.c_str());

  ctx->api->load_static_globals(symtab, STATIC_ALLOC_LIMIT,
                                context->get_device()->get_gpgpu());
  ctx->api->load_constants(symtab, STATIC_ALLOC_LIMIT,
                           context->get_device()->get_gpgpu());

  *module = (CUmodule)(unsigned long long)module_handle;
  return CUDA_SUCCESS;
}

static CUresult load_module_from_cuda_library_ptx(CUmodule *module,
                                                  const char *caller) {
  const std::string ptx_path = get_cuda_library_ptx_path();
  if (ptx_path.empty()) {
    printf(
        "GPGPU-Sim PTX: ERROR: %s needs GPGPUSIM_CUDA_LIBRARY_PTX or "
        "PTX_SIM_KERNELFILE to point at the PTX sidecar for an in-memory CUDA "
        "library\n",
        caller);
    return CUDA_ERROR_INVALID_VALUE;
  }
  return load_module_from_ptx_file(module, ptx_path, caller);
}

// Internal implementation for cudaRegisterFatBiaryInternal
void **cudaRegisterFatBiaryInternal_impl(
    void *fatCubin, gpgpu_context *gpgpu_ctx, std::string &app_binary_path,
    int app_cuda_version,
    std::function<void(gpgpu_context *)> ctx_cuobjdumpInit_func) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
#if (CUDART_VERSION < 2010)
  printf(
      "GPGPU-Sim PTX: ERROR ** this version of GPGPU-Sim requires CUDA 2.1 or "
      "higher\n");
  exit(1);
#endif
  CUctx_st *context = GPGPUSim_Context(ctx);
  if (context->get_device()->get_gpgpu()->get_config().use_cuobjdump()) {
    // The following workaround has only been verified on 64-bit systems.
    if (sizeof(void *) == 4)
      printf(
          "GPGPU-Sim PTX: FatBin file name extraction has not been tested on "
          "32-bit system.\n");

    // This code will get the CUDA version the app was compiled with.
    // We need this to determine how to handle the parsing of the binary.
    // Making this a runtime variable based on the app, enables GPGPU-Sim
    // compiled with a newer version of CUDA to run apps compiled with older
    // versions of CUDA. This is especially useful for PTXPLUS execution.
    // Skip cuda version check for pytorch application
    size_t pos = app_binary_path.find("python");
    if (pos == std::string::npos) {
      // Not pytorch app : checking cuda version
      if (app_cuda_version != CUDART_VERSION / 1000) {
        printf(
            "GPGPU-Sim PTX: warning -- app CUDA major version %d differs from "
            "simulator CUDA major version %d; continuing with compatibility "
            "shim\n",
            app_cuda_version, CUDART_VERSION / 1000);
      }
    }

    // int app_cuda_version = get_app_cuda_version();
    // assert( app_cuda_version == CUDART_VERSION / 1000  && "The app must be
    // compiled with same major version as the simulator." );
    const char *filename;
#if CUDART_VERSION < 6000
    // FatBin handle from the .fatbin.c file (one of the intermediate files
    // generated by NVCC)
    typedef struct {
      int m;
      int v;
      const unsigned long long *d;
      char *f;
    } __fatDeviceText __attribute__((aligned(8)));
    __fatDeviceText *fatDeviceText = (__fatDeviceText *)fatCubin;

    // Extract the source code file name that generate the given FatBin.
    // - Obtains the pointer to the actual fatbin structure from the FatBin
    // handle (fatCubin).
    // - An integer inside the fatbin structure contains the relative offset to
    // the source code file name.
    // - This offset differs among different CUDA and GCC versions.
    char *pfatbin = (char *)fatDeviceText->d;
    int offset = *((int *)(pfatbin + 48));
    filename = (pfatbin + 16 + offset);
#else
    filename = "default";
#endif

    // The extracted file name is associated with a fat_cubin_handle passed
    // into cudaLaunch().  Inside cudaLaunch(), the associated file name is
    // used to find the PTX/SASS section from cuobjdump, which contains the
    // PTX/SASS code for the launched kernel function.
    // This allows us to work around the fact that cuobjdump only outputs the
    // file name associated with each section.
    unsigned long long fat_cubin_handle = get_next_fat_bin_handle();
    printf(
        "GPGPU-Sim PTX: __cudaRegisterFatBinary, fat_cubin_handle = %llu, "
        "filename=%s\n",
        fat_cubin_handle, filename);
    /*!
     * This function extracts all data from all files in first call
     * then for next calls, only returns the appropriate number
     */
    assert(fat_cubin_handle >= 1);
    const bool sass_functional =
        flash_gpgpu_sim::sass::runtime_functional_requested();
    if (fat_cubin_handle == 1 && !sass_functional) ctx_cuobjdumpInit_func(ctx);
    ctx->api->cuobjdumpRegisterFatBinary(fat_cubin_handle, filename, context);
    if (sass_functional)
      printf(
          "FlashGPU-Sim SASS: deferred fatbin %llu to the configured "
          "static manifest; PTX was not parsed.\n",
          fat_cubin_handle);

    return (void **)fat_cubin_handle;
  }
#if (CUDART_VERSION < 8000)
  else {
    static unsigned source_num = 1;
    unsigned long long fat_cubin_handle = next_fat_bin_handle++;
    __cudaFatCudaBinary *info = (__cudaFatCudaBinary *)fatCubin;
    assert(info->version >= 3);
    unsigned num_ptx_versions = 0;
    unsigned max_capability = 0;
    unsigned selected_capability = 0;
    bool found = false;
    unsigned forced_max_capability = context->get_device()
                                         ->get_gpgpu()
                                         ->get_config()
                                         .get_forced_max_capability();
    if (!info->ptx) {
      printf(
          "ERROR: Cannot find ptx code in cubin file\n"
          "\tIf you are using CUDA 4.0 or higher, please enable "
          "-gpgpu_ptx_use_cuobjdump or downgrade to CUDA 3.1\n");
      exit(1);
    }
    while (info->ptx[num_ptx_versions].gpuProfileName != NULL) {
      unsigned capability = 0;
      sscanf(info->ptx[num_ptx_versions].gpuProfileName, "compute_%u",
             &capability);
      printf(
          "GPGPU-Sim PTX: __cudaRegisterFatBinary found PTX versions for "
          "'%s', ",
          info->ident);
      printf("capability = %s\n", info->ptx[num_ptx_versions].gpuProfileName);
      if (forced_max_capability) {
        if (capability > max_capability &&
            capability <= forced_max_capability) {
          found = true;
          max_capability = capability;
          selected_capability = num_ptx_versions;
        }
      } else {
        if (capability > max_capability) {
          found = true;
          max_capability = capability;
          selected_capability = num_ptx_versions;
        }
      }
      num_ptx_versions++;
    }
    if (found) {
      printf("GPGPU-Sim PTX: Loading PTX for %s, capability = %s\n",
             info->ident, info->ptx[selected_capability].gpuProfileName);
      symbol_table *symtab;
      const char *ptx = info->ptx[selected_capability].ptx;
      if (context->get_device()
              ->get_gpgpu()
              ->get_config()
              .convert_to_ptxplus()) {
        printf(
            "GPGPU-Sim PTX: ERROR ** PTXPlus is only supported through "
            "cuobjdump\n"
            "\tEither enable cuobjdump or disable PTXPlus in your "
            "configuration file\n");
        exit(1);
      } else {
        symtab = ctx->gpgpu_ptx_sim_load_ptx_from_string(ptx, source_num);
        context->add_binary(symtab, fat_cubin_handle);
        ctx->gpgpu_ptxinfo_load_from_string(ptx, source_num, max_capability,
                                            context->no_of_ptx);
      }
      source_num++;
      ctx->api->load_static_globals(symtab, STATIC_ALLOC_LIMIT,
                                    context->get_device()->get_gpgpu());
      ctx->api->load_constants(symtab, STATIC_ALLOC_LIMIT,
                               context->get_device()->get_gpgpu());
    } else {
      printf(
          "GPGPU-Sim PTX: warning -- did not find an appropriate PTX in "
          "cubin\n");
    }
    return (void **)fat_cubin_handle;
  }
#else
  else {
    printf("ERROR **  __cudaRegisterFatBinary() needs to be updated\n");
    abort();
  }
#endif
}

void **cudaRegisterFatBinaryInternal(const char *fn, void *fatCubin,
                                     gpgpu_context *gpgpu_ctx) {
  std::string app_binary_path = get_app_binary(fn);
  int app_cuda_version = get_app_cuda_version(fn);
  auto ctx_cuobjdumpInit = [=](gpgpu_context *ctx) {
    ctx->api->cuobjdumpInit(fn);
  };
  return cudaRegisterFatBiaryInternal_impl(fatCubin, gpgpu_ctx, app_binary_path,
                                           app_cuda_version, ctx_cuobjdumpInit);
}

void **cudaRegisterFatBinaryInternal(void *fatCubin,
                                     gpgpu_context *gpgpu_ctx = NULL) {
  std::string app_binary_path = get_app_binary();
  int app_cuda_version = get_app_cuda_version();
  auto ctx_cuobjdumpInit = [](gpgpu_context *ctx) {
    ctx->api->cuobjdumpInit();
  };
  return cudaRegisterFatBiaryInternal_impl(fatCubin, gpgpu_ctx, app_binary_path,
                                           app_cuda_version, ctx_cuobjdumpInit);
}

void cudaRegisterFunctionInternal(void **fatCubinHandle, const char *hostFun,
                                  char *deviceFun, const char *deviceName,
                                  int thread_limit, uint3 *tid, uint3 *bid,
                                  dim3 *bDim, dim3 *gDim,
                                  gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUctx_st *context = GPGPUSim_Context(ctx);
  unsigned fat_cubin_handle = (unsigned)(unsigned long long)fatCubinHandle;
  printf(
      "GPGPU-Sim PTX: __cudaRegisterFunction %s : hostFun 0x%p, "
      "fat_cubin_handle = %u\n",
      deviceFun, hostFun, fat_cubin_handle);
  if (flash_gpgpu_sim::sass::runtime_functional_requested()) {
    flash_gpgpu_sim::sass::bind_runtime_device(
        fat_cubin_handle, context->get_device()->get_gpgpu());
    context->register_sass_function(fat_cubin_handle, hostFun, deviceFun);
    return;
  }
  if (context->get_device()->get_gpgpu()->get_config().use_cuobjdump())
    ctx->cuobjdumpParseBinary(fat_cubin_handle);
  context->register_function(fat_cubin_handle, hostFun, deviceFun);
}

void cudaRegisterVarInternal(
    void **fatCubinHandle,
    char *hostVar,           // pointer to...something
    char *deviceAddress,     // name of variable
    const char *deviceName,  // name of variable (same as above)
    int ext, int size, int constant, int global,
    gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // printf(
  //     "GPGPU-Sim PTX: __cudaRegisterVar: hostVar = %p; deviceAddress = %s; "
  //     "deviceName = %s\n",
  //     hostVar, deviceAddress, deviceName);
  // printf(
  //     "GPGPU-Sim PTX: __cudaRegisterVar: Registering const memory space of %d "
  //     "bytes\n",
  //     size);
  if (flash_gpgpu_sim::sass::runtime_functional_requested()) {
    if (constant || global || ext || size <= 0 || deviceName == nullptr)
      cuda_not_implemented(__my_func__, __LINE__);
    flash_gpgpu_sim::sass::register_runtime_device_global(
        (unsigned)(unsigned long long)fatCubinHandle, hostVar, deviceName, size,
        GPGPUSim_Context(ctx)->get_device()->get_gpgpu());
    return;
  }
  if (GPGPUSim_Context(ctx)
          ->get_device()
          ->get_gpgpu()
          ->get_config()
          .use_cuobjdump())
    ctx->cuobjdumpParseBinary((unsigned)(unsigned long long)fatCubinHandle);
  fflush(stdout);
  if (constant && !global && !ext) {
    ctx->func_sim->gpgpu_ptx_sim_register_const_variable(hostVar, deviceName,
                                                         size);
  } else if (!constant && !global && !ext) {
    ctx->func_sim->gpgpu_ptx_sim_register_global_variable(hostVar, deviceName,
                                                          size);
  } else
    cuda_not_implemented(__my_func__, __LINE__);
}

cudaError_t cudaConfigureCallInternal(dim3 gridDim, dim3 blockDim,
                                      size_t sharedMem, cudaStream_t stream,
                                      gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
    printf(
        "GPGPU-Sim PTX: cudaConfigureCall gridDim=(%u,%u,%u) "
        "blockDim=(%u,%u,%u) sharedMem=%zu stream=0x%p\n",
        gridDim.x, gridDim.y, gridDim.z, blockDim.x, blockDim.y, blockDim.z,
        sharedMem, stream);
  }
  struct CUstream_st *s = (struct CUstream_st *)stream;
  ctx->api->g_cuda_launch_stack.push_back(
      kernel_config(gridDim, blockDim, sharedMem, s));
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI
cudaGetDeviceCountInternal(int *count, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  _cuda_device_id *dev = ctx->GPGPUSim_Init();
  *count = dev->num_devices();
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGetDevicePropertiesInternal(
    struct cudaDeviceProp *prop, int device, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  _cuda_device_id *dev = ctx->GPGPUSim_Init();
  if (device <= dev->num_devices()) {
    *prop = *dev->get_prop();
    return g_last_cudaError = cudaSuccess;
  } else {
    return g_last_cudaError = cudaErrorInvalidDevice;
  }
}

__host__ cudaError_t CUDARTAPI
cudaChooseDeviceInternal(int *device, const struct cudaDeviceProp *prop,
                         gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  _cuda_device_id *dev = ctx->GPGPUSim_Init();
  *device = dev->get_id();
  return g_last_cudaError = cudaSuccess;
}

cudaError_t cudaSetupArgumentInternal(const void *arg, size_t size,
                                      size_t offset,
                                      gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  gpgpusim_ptx_assert(!ctx->api->g_cuda_launch_stack.empty(),
                      "empty launch stack");
  kernel_config &config = ctx->api->g_cuda_launch_stack.back();
  config.set_arg(arg, size, offset);
  printf(
      "GPGPU-Sim PTX: Setting up arguments for %zu bytes starting at "
      "0x%llx..\n",
      size, (unsigned long long)arg);

  return g_last_cudaError = cudaSuccess;
}

cudaError_t cudaLaunchInternal(const char *hostFun,
                               gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUctx_st *context = GPGPUSim_Context(ctx);
  char *mode = getenv("PTX_SIM_MODE_FUNC");
  if (mode) sscanf(mode, "%u", &(ctx->func_sim->g_ptx_sim_mode));
  const bool sass_functional =
      flash_gpgpu_sim::sass::runtime_functional_requested();
  const bool sass_timing =
      flash_gpgpu_sim::sass::runtime_timing_requested();
  if (sass_functional)
    ctx->func_sim->g_ptx_sim_mode = sass_timing ? 0 : 1;
  gpgpusim_ptx_assert(!ctx->api->g_cuda_launch_stack.empty(),
                      "empty launch stack");
  kernel_config config = ctx->api->g_cuda_launch_stack.back();
  {
    dim3 gridDim = config.grid_dim();
    dim3 blockDim = config.block_dim();
    if (gridDim.x * gridDim.y * gridDim.z == 0 ||
        blockDim.x * blockDim.y * blockDim.z == 0) {
      // can't launch
      printf("can't launch a empty kernel\n");
      ctx->api->g_cuda_launch_stack.pop_back();
      return g_last_cudaError = cudaErrorInvalidConfiguration;
    }
  }
  struct CUstream_st *stream = config.get_stream();

  function_info *entry = sass_functional ? NULL : context->get_kernel(hostFun);
  const std::string launch_kernel_name =
      sass_functional ? context->get_sass_kernel_name(hostFun)
                      : entry->get_name();
  const unsigned launch_fatbin_handle =
      sass_functional ? context->get_sass_fatbin_handle(hostFun) : 0;
  const struct gpgpu_ptx_sim_info *kernel_info =
      entry != NULL ? entry->get_kernel_info() : NULL;
  unsigned static_smem = kernel_info ? kernel_info->smem : 0;
  flash_gpgpu_sim::sass::runtime_kernel_resources sass_resources;
  if (sass_functional) {
    sass_resources = flash_gpgpu_sim::sass::load_runtime_kernel_resources(
        flash_gpgpu_sim::sass::runtime_sassir_path(
            launch_kernel_name, launch_fatbin_handle),
        launch_kernel_name);
    static_smem = sass_resources.static_shared;
  }
  size_t dynamic_smem = config.shared_mem();
  gpgpu_sim *device_gpu = context->get_device()->get_gpgpu();
  bool opted_in = device_gpu->has_kernel_max_dynamic_smem(launch_kernel_name);
  unsigned dynamic_limit = 0;
  unsigned total_limit = 0;
  if (opted_in) {
    dynamic_limit = device_gpu->get_kernel_max_dynamic_smem(launch_kernel_name);
    total_limit = device_gpu->shared_mem_per_block_optin();
  } else {
    total_limit = device_gpu->shared_mem_per_block();
    dynamic_limit =
        static_smem < total_limit ? total_limit - static_smem : 0;
  }
  unsigned long long total_smem =
      static_cast<unsigned long long>(static_smem) + dynamic_smem;
  if (dynamic_smem > dynamic_limit || total_smem > total_limit) {
    printf("GPGPU-Sim PTX: kernel launch dynamic shared memory invalid for "
           "'%s': static=%u, dynamic=%zu, max_dynamic=%u, max_total=%u%s\n",
           launch_kernel_name.c_str(), static_smem, dynamic_smem, dynamic_limit,
           total_limit, opted_in ? " (opt-in)" : " (default)");
    ctx->api->g_cuda_launch_stack.pop_back();
    return g_last_cudaError = cudaErrorInvalidConfiguration;
  }

  printf("\nGPGPU-Sim PTX: cudaLaunch for 0x%p (mode=%s) on stream %u\n",
         hostFun,
         sass_timing ? "execution-driven SASS timing simulation"
         : sass_functional                 ? "strict SASS functional simulation"
         : (ctx->func_sim->g_ptx_sim_mode) ? "functional simulation"
                                         : "performance simulation",
         stream ? stream->get_uid() : 0);

  // Resolve Thread Block Cluster dimensions:
  // 1) Explicit launch attribute (cudaLaunchKernelEx) on kernel_config
  // 2) Else required dims from function_info (PTX .reqnctapercluster /
  //    cudaFuncSetAttribute RequiredCluster*)
  function_info *entry_for_cluster =
      sass_functional ? nullptr : context->get_kernel(hostFun);
  bool cluster_launch = config.is_cluster_launch();
  dim3 cluster_dim = config.cluster_dim();
  if (!cluster_launch && entry_for_cluster &&
      entry_for_cluster->has_explicit_cluster()) {
    cluster_launch = true;
    cluster_dim = entry_for_cluster->get_req_cluster_dim();
  }
  if (entry_for_cluster && entry_for_cluster->cluster_dim_must_be_set() &&
      !cluster_launch) {
    printf(
        "GPGPU-Sim PTX: ERROR ** cluster dimension must be set for kernel "
        "0x%p (cudaFuncAttributeClusterDimMustBeSet)\n",
        hostFun);
    ctx->api->g_cuda_launch_stack.pop_back();
    return g_last_cudaError = cudaErrorInvalidClusterSize;
  }
  if (cluster_launch) {
    if (cluster_dim.x == 0 || cluster_dim.y == 0 || cluster_dim.z == 0) {
      printf(
          "GPGPU-Sim PTX: ERROR ** invalid clusterDim=(%u,%u,%u) for 0x%p\n",
          cluster_dim.x, cluster_dim.y, cluster_dim.z, hostFun);
      ctx->api->g_cuda_launch_stack.pop_back();
      return g_last_cudaError = cudaErrorInvalidClusterSize;
    }
    dim3 gd = config.grid_dim();
    if ((gd.x % cluster_dim.x) != 0 || (gd.y % cluster_dim.y) != 0 ||
        (gd.z % cluster_dim.z) != 0) {
      printf(
          "GPGPU-Sim PTX: ERROR ** gridDim=(%u,%u,%u) not a multiple of "
          "clusterDim=(%u,%u,%u)\n",
          gd.x, gd.y, gd.z, cluster_dim.x, cluster_dim.y, cluster_dim.z);
      ctx->api->g_cuda_launch_stack.pop_back();
      return g_last_cudaError = cudaErrorInvalidClusterSize;
    }
    // A GPC's SM count is physical capacity, not the architectural CTA
    // cluster limit. TMA rank masks cover at most 16 CTAs; sizes above the
    // portable limit of 8 require an explicit opt-in.
    gpgpu_sim *gpu_for_check =
        context->get_device()->get_gpgpu();
    unsigned n_cores = 1;
    if (gpu_for_check) {
      n_cores = gpu_for_check->getShaderCoreConfig()
                    ->n_simt_cores_per_cluster;
      if (n_cores == 0) n_cores = 1;
    }
    const unsigned architecture_limit =
        entry_for_cluster && entry_for_cluster->nonportable_cluster_size_allowed()
            ? 16 : 8;
    const unsigned limit = std::min(n_cores, architecture_limit);
    // Bound each dimension before multiplying: three unsigned dimensions
    // can otherwise wrap to a small value and bypass the cluster limit.
    if (cluster_dim.x > limit || cluster_dim.y > limit ||
        cluster_dim.z > limit ||
        cluster_dim.x * cluster_dim.y * cluster_dim.z > limit) {
      printf(
          "GPGPU-Sim PTX: ERROR ** cluster dimensions (%u,%u,%u) exceed "
          "supported limit %u (config capacity %u)\n",
          cluster_dim.x, cluster_dim.y, cluster_dim.z, limit, n_cores);
      ctx->api->g_cuda_launch_stack.pop_back();
      return g_last_cudaError = cudaErrorInvalidClusterSize;
    }
  }

  kernel_info_t *grid = NULL;
  if (sass_functional) {
    grid = new kernel_info_t(config.grid_dim(), config.block_dim(),
                             launch_kernel_name, ctx,
                             stream ? stream->get_uid() : 0,
                             launch_fatbin_handle);
    grid->set_resource_usage({
        sass_resources.registers, sass_resources.static_shared,
        sass_resources.local_memory, sass_resources.stack_size});
    const gpgpu_ptx_sim_arg_list_t arguments = config.get_args();
    for (const gpgpu_ptx_sim_arg &argument : arguments)
      grid->get_param_memory()->write(argument.m_offset, argument.m_nbytes,
                                      argument.m_start, NULL, NULL);
  } else {
    grid = ctx->api->gpgpu_cuda_ptx_sim_init_grid(
        hostFun, config.get_args(), config.grid_dim(), config.block_dim(),
        context, stream ? stream->get_uid() : 0);
  }

  if (cluster_launch) {
    grid->set_cluster_launch(cluster_dim);
    printf(
        "GPGPU-Sim PTX: Thread Block Cluster launch clusterDim=(%u,%u,%u) "
        "ctas_per_cluster=%u\n",
        cluster_dim.x, cluster_dim.y, cluster_dim.z,
        grid->get_ctas_per_cluster());
  }

  // Handle dynamic shared memory for extern shared symbols and record the
  // per-launch dynamic shared memory size on the kernel grid object
  size_t shared_mem_size = config.shared_mem();
  grid->set_dynamic_smem((unsigned)shared_mem_size);
  if (!sass_functional) grid->entry()->alloc_dyn_shared_mem(shared_mem_size);

  // do dynamic PDOM analysis for performance simulation scenario
  std::string kname = grid->name();
  if (sass_functional) {
    printf("FlashGPU-Sim SASS: skipping PTX PDOM analysis for '%s'.\n",
           kname.c_str());
  } else if (grid->entry()->is_pdom_set()) {
    printf("GPGPU-Sim PTX: PDOM analysis already done for %s \n",
           kname.c_str());
  } else {
    printf("GPGPU-Sim PTX: finding reconvergence points for \'%s\'...\n",
           kname.c_str());
    grid->entry()->do_pdom();
    grid->entry()->set_pdom();
  }
  dim3 gridDim = config.grid_dim();
  dim3 blockDim = config.block_dim();

  gpgpu_t *gpu = context->get_device()->get_gpgpu();
  checkpoint *g_checkpoint;
  g_checkpoint = new checkpoint();
  class memory_space *global_mem;
  global_mem = gpu->get_global_memory();

  if (gpu->resume_option == 1 && (grid->get_uid() == gpu->resume_kernel)) {
    char f1name[2048];
    snprintf(f1name, 2048, "checkpoint_files/global_mem_%d.txt",
             grid->get_uid());

    g_checkpoint->load_global_mem(global_mem, f1name);
    for (unsigned i = 0; i < gpu->resume_CTA; i++) grid->increment_cta_id();
  }
  if (gpu->resume_option == 1 && (grid->get_uid() < gpu->resume_kernel)) {
    char f1name[2048];
    snprintf(f1name, 2048, "checkpoint_files/global_mem_%d.txt",
             grid->get_uid());

    g_checkpoint->load_global_mem(global_mem, f1name);
    printf("Skipping kernel %d as resuming from kernel %d\n", grid->get_uid(),
           gpu->resume_kernel);
    ctx->api->g_cuda_launch_stack.pop_back();
    return g_last_cudaError = cudaSuccess;
  }
  if (gpu->checkpoint_option == 1 &&
      (grid->get_uid() > (unsigned)gpu->checkpoint_kernel)) {
    printf("Skipping kernel %d as checkpoint from kernel %d\n", grid->get_uid(),
           gpu->checkpoint_kernel);
    ctx->api->g_cuda_launch_stack.pop_back();
    return g_last_cudaError = cudaSuccess;
  }
  printf(
      "GPGPU-Sim PTX: pushing kernel \'%s\' to stream %u, gridDim= (%u,%u,%u) "
      "blockDim = (%u,%u,%u) \n",
      kname.c_str(), stream ? stream->get_uid() : 0, gridDim.x, gridDim.y,
      gridDim.z, blockDim.x, blockDim.y, blockDim.z);
  printf("GPGPU-Sim PTX: runtime launch kernel mangled='%s'\n",
         kname.c_str());
  stream_operation op(grid, ctx->func_sim->g_ptx_sim_mode, stream);
  ctx->the_gpgpusim->g_stream_manager->push(op);
  ctx->api->g_cuda_launch_stack.pop_back();
  return g_last_cudaError = cudaSuccess;
}

cudaError_t cudaMallocInternal(void **devPtr, size_t size,
                               gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUctx_st *context = GPGPUSim_Context(ctx);
  *devPtr = context->get_device()->get_gpgpu()->gpu_malloc(size);
  if (g_debug_execution >= 3) {
    printf("GPGPU-Sim PTX: cudaMallocing %zu bytes starting at 0x%llx..\n",
           size, (unsigned long long)*devPtr);
    ctx->api->g_mallocPtr_Size[(unsigned long long)*devPtr] = size;
  }
  if (*devPtr) {
    return g_last_cudaError = cudaSuccess;
  } else {
    return g_last_cudaError = cudaErrorMemoryAllocation;
  }
}

cudaError_t cudaMallocHostInternal(void **ptr, size_t size,
                                   gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  *ptr = malloc(size);
  if (*ptr) {
    // track pinned memory size allocated in the host so that same amount of
    // memory is also allocated in GPU.
    ctx->api->pinned_memory_size[*ptr] = size;
    return g_last_cudaError = cudaSuccess;
  } else {
    return g_last_cudaError = cudaErrorMemoryAllocation;
  }
}

// SST malloc done by vanadis, we just need to record the memory addr
cudaError_t CUDARTAPI cudaMallocHostSSTInternal(
    void *addr, size_t size, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // track pinned memory size allocated in the host so that same amount of
  // memory is also allocated in GPU.
  ctx->api->pinned_memory_size[addr] = size;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI
cudaMallocPitchInternal(void **devPtr, size_t *pitch, size_t width,
                        size_t height, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  unsigned malloc_width_inbytes = width;
  printf("GPGPU-Sim PTX: cudaMallocPitch (width = %d)\n", malloc_width_inbytes);
  CUctx_st *context = GPGPUSim_Context(ctx);
  *devPtr = context->get_device()->get_gpgpu()->gpu_malloc(
      malloc_width_inbytes * height);
  pitch[0] = malloc_width_inbytes;
  if (*devPtr) {
    return g_last_cudaError = cudaSuccess;
  } else {
    return g_last_cudaError = cudaErrorMemoryAllocation;
  }
}

cudaError_t cudaHostGetDevicePointerInternal(void **pDevice, void *pHost,
                                             unsigned int flags,
                                             gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // only cpu memory allocation happens in cudaHostAlloc. Linking with device
  // pointer to pinned memory happens here.
  // TODO: once kernel is executed, the contents in global pointer of GPU must
  // be copied back to CPU host pointer!
  flags = 0;
  CUctx_st *context = GPGPUSim_Context(ctx);
  gpgpu_t *gpu = context->get_device()->get_gpgpu();
  std::map<void *, size_t>::const_iterator i =
      ctx->api->pinned_memory_size.find(pHost);
  assert(i != ctx->api->pinned_memory_size.end());
  size_t size = i->second;
  *pDevice = gpu->gpu_malloc(size);
  if (g_debug_execution >= 3) {
    printf("GPGPU-Sim PTX: cudaMallocing %zu bytes starting at 0x%llx..\n",
           size, (unsigned long long)*pDevice);
    ctx->api->g_mallocPtr_Size[(unsigned long long)*pDevice] = size;
  }
  if (*pDevice) {
    ctx->api->pinned_memory[pHost] = pDevice;
    // Copy contents in cpu to gpu
    gpu->memcpy_to_gpu((size_t)*pDevice, pHost, size);
    return g_last_cudaError = cudaSuccess;
  } else {
    return g_last_cudaError = cudaErrorMemoryAllocation;
  }
}

__host__ cudaError_t CUDARTAPI cudaMallocArrayInternal(
    struct cudaArray **array, const struct cudaChannelFormatDesc *desc,
    size_t width, size_t height __dv(1), gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  unsigned size =
      width * height * ((desc->x + desc->y + desc->z + desc->w) / 8);
  CUctx_st *context = GPGPUSim_Context(ctx);
  (*array) = (struct cudaArray *)malloc(sizeof(struct cudaArray));
  (*array)->desc = *desc;
  (*array)->width = width;
  (*array)->height = height;
  (*array)->size = size;
  (*array)->dimensions = 2;
  ((*array)->devPtr32) =
      (int)(long long)context->get_device()->get_gpgpu()->gpu_mallocarray(size);
  printf("GPGPU-Sim PTX: cudaMallocArray: devPtr32 = %d\n",
         ((*array)->devPtr32));
  ((*array)->devPtr) = (void *)(long long)((*array)->devPtr32);
  if (((*array)->devPtr)) {
    return g_last_cudaError = cudaSuccess;
  } else {
    return g_last_cudaError = cudaErrorMemoryAllocation;
  }
}

__host__ cudaError_t CUDARTAPI
cudaMemcpyInternal(void *dst, const void *src, size_t count,
                   enum cudaMemcpyKind kind, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // CUctx_st *context = GPGPUSim_Context();
  // gpgpu_t *gpu = context->get_device()->get_gpgpu();
  if (g_debug_execution >= 3)
    printf("GPGPU-Sim PTX: cudaMemcpy(): devPtr = %p\n", dst);
  if (kind == cudaMemcpyHostToDevice)
    ctx->the_gpgpusim->g_stream_manager->push(
        stream_operation(src, (size_t)dst, count, 0));
  else if (kind == cudaMemcpyDeviceToHost)
    ctx->the_gpgpusim->g_stream_manager->push(
        stream_operation((size_t)src, dst, count, 0));
  else if (kind == cudaMemcpyDeviceToDevice)
    ctx->the_gpgpusim->g_stream_manager->push(
        stream_operation((size_t)src, (size_t)dst, count, 0));
  else if (kind == cudaMemcpyDefault) {
    if ((size_t)src >= GLOBAL_HEAP_START) {
      if ((size_t)dst >= GLOBAL_HEAP_START)
        ctx->the_gpgpusim->g_stream_manager->push(stream_operation(
            (size_t)src, (size_t)dst, count, 0));  // device to device
      else
        ctx->the_gpgpusim->g_stream_manager->push(
            stream_operation((size_t)src, dst, count, 0));  // device to host
    } else {
      if ((size_t)dst >= GLOBAL_HEAP_START)
        ctx->the_gpgpusim->g_stream_manager->push(
            stream_operation(src, (size_t)dst, count, 0));
      else {
        printf(
            "GPGPU-Sim PTX: cudaMemcpy - ERROR : unsupported transfer: host to "
            "host\n");
        abort();
      }
    }
  } else {
    printf("GPGPU-Sim PTX: cudaMemcpy - ERROR : unsupported cudaMemcpyKind\n");
    abort();
  }
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMemcpyToArrayInternal(
    struct cudaArray *dst, size_t wOffset, size_t hOffset, const void *src,
    size_t count, enum cudaMemcpyKind kind, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUctx_st *context = GPGPUSim_Context(ctx);
  gpgpu_t *gpu = context->get_device()->get_gpgpu();
  size_t size = count;
  printf("GPGPU-Sim PTX: cudaMemcpyToArray\n");
  if (kind == cudaMemcpyHostToDevice)
    gpu->memcpy_to_gpu((size_t)(dst->devPtr), src, size);
  else if (kind == cudaMemcpyDeviceToHost)
    gpu->memcpy_from_gpu(dst->devPtr, (size_t)src, size);
  else if (kind == cudaMemcpyDeviceToDevice)
    gpu->memcpy_gpu_to_gpu((size_t)(dst->devPtr), (size_t)src, size);
  else {
    printf(
        "GPGPU-Sim PTX: cudaMemcpyToArray - ERROR : unsupported "
        "cudaMemcpyKind\n");
    abort();
  }
  dst->devPtr32 = (unsigned)(size_t)(dst->devPtr);
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMemcpy2DInternal(
    void *dst, size_t dpitch, const void *src, size_t spitch, size_t width,
    size_t height, enum cudaMemcpyKind kind, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUctx_st *context = GPGPUSim_Context(ctx);
  gpgpu_t *gpu = context->get_device()->get_gpgpu();
  size_t size = spitch * height;
  gpgpusim_ptx_assert((dpitch == spitch),
                      "different src and dst pitch not supported yet");
  if (kind == cudaMemcpyHostToDevice)
    gpu->memcpy_to_gpu((size_t)dst, src, size);
  else if (kind == cudaMemcpyDeviceToHost)
    gpu->memcpy_from_gpu(dst, (size_t)src, size);
  else if (kind == cudaMemcpyDeviceToDevice)
    gpu->memcpy_gpu_to_gpu((size_t)dst, (size_t)src, size);
  else {
    printf(
        "GPGPU-Sim PTX: cudaMemcpy2D - ERROR : unsupported cudaMemcpyKind\n");
    abort();
  }
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMemcpy2DToArrayInternal(
    struct cudaArray *dst, size_t wOffset, size_t hOffset, const void *src,
    size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind,
    gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUctx_st *context = GPGPUSim_Context(ctx);
  gpgpu_t *gpu = context->get_device()->get_gpgpu();
  size_t size = spitch * height;
  size_t channel_size = dst->desc.w + dst->desc.x + dst->desc.y + dst->desc.z;
  gpgpusim_ptx_assert(
      ((channel_size % 8) == 0),
      "none byte multiple destination channel size not supported (sz=%u)",
      channel_size);
  unsigned elem_size = channel_size / 8;
  gpgpusim_ptx_assert((dst->dimensions == 2),
                      "copy to none 2D array not supported");
  gpgpusim_ptx_assert((wOffset == 0), "non-zero wOffset not yet supported");
  gpgpusim_ptx_assert((hOffset == 0), "non-zero hOffset not yet supported");
  gpgpusim_ptx_assert((dst->height == (int)height),
                      "partial copy not supported");
  gpgpusim_ptx_assert((elem_size * dst->width == width),
                      "partial copy not supported");
  gpgpusim_ptx_assert((spitch == width), "spitch != width not supported");
  if (kind == cudaMemcpyHostToDevice)
    gpu->memcpy_to_gpu((size_t)(dst->devPtr), src, size);
  else if (kind == cudaMemcpyDeviceToHost)
    gpu->memcpy_from_gpu(dst->devPtr, (size_t)src, size);
  else if (kind == cudaMemcpyDeviceToDevice)
    gpu->memcpy_gpu_to_gpu((size_t)dst->devPtr, (size_t)src, size);
  else {
    printf(
        "GPGPU-Sim PTX: cudaMemcpy2D - ERROR : unsupported cudaMemcpyKind\n");
    abort();
  }
  dst->devPtr32 = (unsigned)(size_t)(dst->devPtr);
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMemcpyToSymbolInternal(
    const char *symbol, const void *src, size_t count, size_t offset __dv(0),
    enum cudaMemcpyKind kind __dv(cudaMemcpyHostToDevice),
    gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // CUctx_st *context = GPGPUSim_Context();
  assert(kind == cudaMemcpyHostToDevice);
  if (flash_gpgpu_sim::sass::runtime_functional_requested()) {
    const uint64_t address = flash_gpgpu_sim::sass::runtime_device_global_address(
        symbol, count, offset);
    return cudaMemcpyInternal(reinterpret_cast<void *>(address), src, count,
                              kind, ctx);
  }
  printf("GPGPU-Sim PTX: cudaMemcpyToSymbol: symbol = %p\n", symbol);
  // stream_operation( const char *symbol, const void *src, size_t count, size_t
  // offset )
  ctx->the_gpgpusim->g_stream_manager->push(
      stream_operation(src, symbol, count, offset, 0));
  // gpgpu_ptx_sim_memcpy_symbol(symbol,src,count,offset,1,context->get_device()->get_gpgpu());
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMemcpyFromSymbolInternal(
    void *dst, const char *symbol, size_t count, size_t offset __dv(0),
    enum cudaMemcpyKind kind __dv(cudaMemcpyDeviceToHost),
    gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // CUctx_st *context = GPGPUSim_Context();
  assert(kind == cudaMemcpyDeviceToHost);
  if (flash_gpgpu_sim::sass::runtime_functional_requested()) {
    const uint64_t address = flash_gpgpu_sim::sass::runtime_device_global_address(
        symbol, count, offset);
    return cudaMemcpyInternal(dst, reinterpret_cast<const void *>(address), count,
                              kind, ctx);
  }
  printf("GPGPU-Sim PTX: cudaMemcpyFromSymbol: symbol = %p\n", symbol);
  ctx->the_gpgpusim->g_stream_manager->push(
      stream_operation(symbol, dst, count, offset, 0));
  // gpgpu_ptx_sim_memcpy_symbol(symbol,dst,count,offset,0,context->get_device()->get_gpgpu());
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMemcpyAsyncInternal(
    void *dst, const void *src, size_t count, enum cudaMemcpyKind kind,
    cudaStream_t stream, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  struct CUstream_st *s = (struct CUstream_st *)stream;
  switch (kind) {
    case cudaMemcpyHostToDevice:
      ctx->the_gpgpusim->g_stream_manager->push(
          stream_operation(src, (size_t)dst, count, s));
      break;
    case cudaMemcpyDeviceToHost:
      ctx->the_gpgpusim->g_stream_manager->push(
          stream_operation((size_t)src, dst, count, s));
      break;
    case cudaMemcpyDeviceToDevice:
      ctx->the_gpgpusim->g_stream_manager->push(
          stream_operation((size_t)src, (size_t)dst, count, s));
      break;
    default:
      abort();
  }
  return g_last_cudaError = cudaSuccess;
}

#if (CUDART_VERSION >= 8000)
cudaError_t CUDARTAPI
cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlagsInternal(
    int *numBlocks, const char *hostFunc, int blockSize, size_t dynamicSMemSize,
    unsigned int flags, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  printf(
      "GPGPU-Sim PTX: cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags "
      "%p\n",
      hostFunc);
  CUctx_st *context = GPGPUSim_Context(ctx);
  function_info *entry = context->get_kernel(hostFunc);
  printf(
      "Calculate Maxium Active Block with function ptr=%p, blockSize=%d, "
      "SMemSize=%lu\n",
      hostFunc, blockSize, dynamicSMemSize);
  if (flags == cudaOccupancyDefault) {
    // create kernel_info based on entry
    dim3 gridDim(context->get_device()->get_gpgpu()->max_cta_per_core() *
                 context->get_device()->get_gpgpu()->get_config().num_shader());
    dim3 blockDim(blockSize);
    // because this fuction is only checking for resource requirements, we do
    // not care which stream this kernel runs at, just picked -1
    kernel_info_t result(gridDim, blockDim, entry, -1);
    // if(entry == NULL){
    //	*numBlocks = 1;
    //	return g_last_cudaError = cudaErrorUnknown;
    //}
    *numBlocks = context->get_device()->get_gpgpu()->get_max_cta(result);
    printf("Maximum size is %d with gridDim %d and blockDim %d\n", *numBlocks,
           gridDim.x, blockDim.x);
    return g_last_cudaError = cudaSuccess;
  } else {
    cuda_not_implemented(__my_func__, __LINE__);
    return g_last_cudaError = cudaErrorUnknown;
  }
}

#endif

__host__ cudaError_t CUDARTAPI cudaMemsetInternal(
    void *mem, int c, size_t count, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUctx_st *context = GPGPUSim_Context(ctx);
  gpgpu_t *gpu = context->get_device()->get_gpgpu();
  gpu->gpu_memset((size_t)mem, c, count);
  return g_last_cudaError = cudaSuccess;
}

// memset operation is done but i think its not async?
__host__ cudaError_t CUDARTAPI
cudaMemsetAsyncInternal(void *mem, int c, size_t count, cudaStream_t stream = 0,
                        gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("GPGPU-Sim PTX: WARNING: Asynchronous memset not supported (%s)\n",
         __my_func__);
  CUctx_st *context = GPGPUSim_Context(ctx);
  gpgpu_t *gpu = context->get_device()->get_gpgpu();
  gpu->gpu_memset((size_t)mem, c, count);
  return g_last_cudaError = cudaSuccess;
}

cudaError_t cudaGLMapBufferObjectInternal(void **devPtr, GLuint bufferObj,
                                          gpgpu_context *gpgpu_ctx = NULL) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
#ifdef OPENGL_SUPPORT
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  GLint buffer_size = 0;
  CUctx_st *context = GPGPUSim_Context(ctx);

  glbmap_entry_t *p = ctx->api->g_glbmap;
  while (p && p->m_bufferObj != bufferObj) p = p->m_next;
  if (p == NULL) {
    glBindBuffer(GL_ARRAY_BUFFER, bufferObj);
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_SIZE, &buffer_size);
    assert(buffer_size != 0);
    *devPtr = context->get_device()->get_gpgpu()->gpu_malloc(buffer_size);

    // create entry and insert to front of list
    glbmap_entry_t *n = (glbmap_entry_t *)calloc(1, sizeof(glbmap_entry_t));
    n->m_next = ctx->api->g_glbmap;
    ctx->api->g_glbmap = n;

    // initialize entry
    n->m_bufferObj = bufferObj;
    n->m_devPtr = *devPtr;
    n->m_size = buffer_size;

    p = n;
  } else {
    buffer_size = p->m_size;
    *devPtr = p->m_devPtr;
  }

  if (*devPtr) {
    char *data = (char *)calloc(p->m_size, 1);
    glGetBufferSubData(GL_ARRAY_BUFFER, 0, buffer_size, data);
    memcpy_to_gpu((size_t)*devPtr, data, buffer_size);
    free(data);
    printf(
        "GPGPU-Sim PTX: cudaGLMapBufferObject %zu bytes starting at 0x%llx..\n",
        (size_t)buffer_size, (unsigned long long)*devPtr);
    return g_last_cudaError = cudaSuccess;
  } else {
    return g_last_cudaError = cudaErrorMemoryAllocation;
  }

  return g_last_cudaError = cudaSuccess;
#else
  fflush(stdout);
  fflush(stderr);
  printf(
      "GPGPU-Sim PTX: GPGPU-Sim support for OpenGL integration disabled -- "
      "exiting\n");
  fflush(stdout);
  exit(50);
#endif
}

#if CUDART_VERSION >= 6050
CUresult cuLinkAddFileInternal(CUlinkState state, CUjitInputType type,
                               const char *path, unsigned int numOptions,
                               CUjit_option *options, void **optionValues,
                               gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  static bool addedFile = false;
  if (addedFile) {
    printf(
        "GPGPU-Sim PTX: ERROR: cuLinkAddFile does not support multiple "
        "files\n");
    abort();
  }

  // blocking
  assert(type == CU_JIT_INPUT_PTX);
  CUctx_st *context = GPGPUSim_Context(ctx);
  char *file = getenv("PTX_JIT_PATH");
  if (file == NULL) {
    printf("GPGPU-Sim PTX: ERROR: PTX_JIT_PATH has not been set\n");
    abort();
  }
  strcat(file, "/");
  strcat(file, path);
  symbol_table *symtab = ctx->gpgpu_ptx_sim_load_ptx_from_filename(file);
  std::string fname(path);
  ctx->api->name_symtab[fname] = symtab;
  context->add_binary(symtab, 1);
  ctx->api->load_static_globals(symtab, STATIC_ALLOC_LIMIT,
                                context->get_device()->get_gpgpu());
  ctx->api->load_constants(symtab, STATIC_ALLOC_LIMIT,
                           context->get_device()->get_gpgpu());
  addedFile = true;
  return CUDA_SUCCESS;
}
#endif

#if (CUDART_VERSION >= 2010)

cudaError_t cudaHostAllocInternal(void **pHost, size_t bytes,
                                  unsigned int flags,
                                  gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  *pHost = malloc(bytes);
  // need to track the size allocated so that cudaHostGetDevicePointer() can
  // function properly.
  // TODO: vary this function behavior based on flags value (following nvidia
  // documentation)
  ctx->api->pinned_memory_size[*pHost] = bytes;
  if (*pHost)
    return g_last_cudaError = cudaSuccess;
  else
    return g_last_cudaError = cudaErrorMemoryAllocation;
}

#endif

size_t getMaxThreadsPerBlock(struct cudaFuncAttributes *attr,
                             gpgpu_context *ctx) {
  _cuda_device_id *dev = ctx->GPGPUSim_Init();
  struct cudaDeviceProp prop;

  prop = *dev->get_prop();

  size_t max = prop.maxThreadsPerBlock;

  if (attr->numRegs && (size_t)(prop.regsPerBlock / attr->numRegs) < max)
    max = prop.regsPerBlock / attr->numRegs;

  if (attr->sharedSizeBytes &&
      (prop.sharedMemPerBlock / attr->sharedSizeBytes) < max)
    max = prop.sharedMemPerBlock / attr->sharedSizeBytes;

  return max;
}

cudaError_t CUDARTAPI cudaFuncGetAttributesInternal(
    struct cudaFuncAttributes *attr, const char *hostFun,
    gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUctx_st *context = GPGPUSim_Context(ctx);
  if (flash_gpgpu_sim::sass::runtime_functional_requested() &&
      context->has_sass_function(hostFun)) {
    const std::string kernel_name = context->get_sass_kernel_name(hostFun);
    const unsigned fatbin_handle =
        context->get_sass_fatbin_handle(hostFun);
    const flash_gpgpu_sim::sass::runtime_kernel_resources resources =
        flash_gpgpu_sim::sass::load_runtime_kernel_resources(
            flash_gpgpu_sim::sass::runtime_sassir_path(kernel_name,
                                                         fatbin_handle),
            kernel_name);

    // In strict SASS mode PTX is intentionally not parsed, so there is no
    // function_info to query.  The official decoder cache carries the
    // corresponding ELF resource metadata needed by runtime launch helpers.
    struct cudaFuncAttributes sass_attr = {};
    sass_attr.sharedSizeBytes = resources.static_shared;
    sass_attr.localSizeBytes = resources.local_memory;
    sass_attr.numRegs = resources.registers;
    *attr = sass_attr;
    attr->maxThreadsPerBlock = getMaxThreadsPerBlock(attr, ctx);
#if CUDART_VERSION >= 3000
    const struct cudaDeviceProp *prop = ctx->GPGPUSim_Init()->get_prop();
    attr->binaryVersion = prop->major * 10 + prop->minor;
    // This execution path consumes native code rather than a PTX target.
    attr->ptxVersion = 0;
#endif
    return g_last_cudaError = cudaSuccess;
  }
  function_info *entry = context->get_kernel(hostFun);
  if (entry) {
    const struct gpgpu_ptx_sim_info *kinfo = entry->get_kernel_info();
    attr->sharedSizeBytes = kinfo->smem;
    attr->constSizeBytes = kinfo->cmem;
    attr->localSizeBytes = kinfo->lmem;
    attr->numRegs = kinfo->regs;
    if (kinfo->maxthreads > 0)
      attr->maxThreadsPerBlock = kinfo->maxthreads;
    else
      attr->maxThreadsPerBlock = getMaxThreadsPerBlock(attr, ctx);
#if CUDART_VERSION >= 3000
    attr->ptxVersion = kinfo->ptx_version;
    attr->binaryVersion = kinfo->sm_target;
#endif
  }
  return g_last_cudaError = cudaSuccess;
}

#if (CUDART_VERSION > 5000)
__host__ cudaError_t CUDARTAPI
cudaDeviceGetAttributeInternal(int *value, enum cudaDeviceAttr attr, int device,
                               gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }

  const struct cudaDeviceProp *prop;
  _cuda_device_id *dev = ctx->GPGPUSim_Init();

  if (device <= dev->num_devices()) {
    prop = dev->get_prop();
    switch ((int)attr) {
      case 1:
        *value = prop->maxThreadsPerBlock;
        break;
      case 2:
        *value = prop->maxThreadsDim[0];
        break;
      case 3:
        *value = prop->maxThreadsDim[1];
        break;
      case 4:
        *value = prop->maxThreadsDim[2];
        break;
      case 5:
        *value = prop->maxGridSize[0];
        break;
      case 6:
        *value = prop->maxGridSize[1];
        break;
      case 7:
        *value = prop->maxGridSize[2];
        break;
      case 8:
        *value = prop->sharedMemPerBlock;
        break;
      case 9:
        *value = prop->totalConstMem;
        break;
      case 10:
        *value = prop->warpSize;
        break;
      case 11:
        *value = 16;  // dummy value
        break;
      case 12:
        *value = prop->regsPerBlock;
        break;
      case 13:
#if (CUDART_VERSION >= 13000)
        *value = dev->get_gpgpu()->shader_clock();
#else
        *value = prop->clockRate;
#endif
        printf("GPGPU-Sim: cudaDevAttrClockRate returning %d kHz (%.0f MHz)\n",
               *value, *value / 1000.0);
        break;
      case 14:
        *value = prop->textureAlignment;
        break;
      case 15:
        *value = 0;
        break;
      case 16:
        *value = prop->multiProcessorCount;
        break;
      case 17:
      case 18:
      case 19:
        *value = 0;
        break;
      case 21:
      case 22:
      case 23:
      case 24:
      case 25:
      case 26:
      case 27:
      case 28:
      case 42:
      case 45:
      case 46:
      case 47:
      case 48:
      case 49:
      case 52:
      case 53:
      case 55:
      case 56:
      case 57:
      case 58:
      case 59:
      case 60:
      case 61:
      case 62:
      case 63:
      case 64:
      case 66:
      case 67:
      case 69:
      case 70:
      case 71:
      case 73:
      case 74:
      case 77:
        *value = 1000;  // dummy value
        break;
      case 29:
      case 43:
      case 54:
      case 65:
      case 68:
      case 72:
        *value = 10;  // dummy value
        break;
      case 30:
      case 51:
        *value = 128;  // dummy value
        break;
      case 31:
        *value = 1;
        break;
      case 32:
        *value = 0;
        break;
      case 33:
      case 50:
        *value = 0;  // dummy value
        break;
      case 34:
        *value = 0;
        break;
      case 35:
        *value = 0;
        break;
      case 36:
        *value = 1250000;  // CK value for 1080ti
        break;
      case 37:
        *value = 352;  // value for 1080ti
        break;
      case 38:
        *value = 3000000;  // value for 1080ti
        break;
      case 39:
        *value = dev->get_gpgpu()->threads_per_core();
        break;
      case 40:
        *value = 0;
        break;
      case 41:
        *value = 0;
        break;
      case 75:  // cudaDevAttrComputeCapabilityMajor
        *value = prop->major;
        break;
      case 76:  // cudaDevAttrComputeCapabilityMinor
        *value = prop->minor;
        break;
      case 78:
        *value = 0;  // TODO: as of now, we dont support stream priorities.
        break;
      case 79:
        *value = 0;
        break;
      case 80:
        *value = 0;
        break;
#if (CUDART_VERSION > 5050)
      case 81:
        *value = prop->sharedMemPerMultiprocessor;
        break;
      case 82:
        *value = prop->regsPerMultiprocessor;
        break;
#endif
      case 83:
      case 84:
      case 85:
      case 86:
        *value = 0;
        break;
      case 87:
        *value = 4;  // dummy value
        break;
      case 88:
      case 89:
        *value = 0;
        break;
      case 90:  // cudaDevAttrComputePreemptionSupported
        *value = 0;
        break;
      case 91:  // cudaDevAttrCanUseHostPointerForRegisteredMem
        *value = 0;
        break;
      case 92:  // cudaDevAttrReserved92
      case 93:  // cudaDevAttrReserved93
      case 94:  // cudaDevAttrReserved94
        *value = 0;
        break;
      case 95:  // cudaDevAttrCooperativeLaunch
        *value = 1;  // Support cooperative kernels
        break;
      case 96:  // cudaDevAttrCooperativeMultiDeviceLaunch (deprecated)
        *value = 0;
        break;
      case 97:  // cudaDevAttrMaxSharedMemoryPerBlockOptin
        *value = dev->get_gpgpu()->shared_mem_per_block_optin();
        break;
      case 98:  // cudaDevAttrCanFlushRemoteWrites
        *value = 0;
        break;
      case 99:  // cudaDevAttrHostRegisterSupported
        *value = 1;
        break;
      case 100:  // cudaDevAttrPageableMemoryAccessUsesHostPageTables
        *value = 0;
        break;
      case 101:  // cudaDevAttrDirectManagedMemAccessFromHost
        *value = 1;
        break;
      case 102:  // Unassigned
      case 103:  // Unassigned
      case 104:  // Unassigned
      case 105:  // Unassigned
        *value = 0;
        break;
      case 106:  // cudaDevAttrMaxBlocksPerMultiprocessor
        *value = 32;  // Reasonable default for modern GPUs
        break;
      case 107:  // Unassigned
        *value = 0;
        break;
      case 108:  // cudaDevAttrMaxPersistingL2CacheSize
        *value = prop->l2CacheSize;  // Use L2 cache size from device properties
        break;
      case 109:  // cudaDevAttrMaxAccessPolicyWindowSize
        *value = 0;
        break;
      case 110:  // Unassigned
        *value = 0;
        break;
      case 111:  // cudaDevAttrReservedSharedMemoryPerBlock
        *value = 0;
        break;
      case 112:  // cudaDevAttrSparseCudaArraySupported
        *value = 0;
        break;
      case 113:  // cudaDevAttrHostRegisterReadOnlySupported
        *value = 0;
        break;
      case 114:  // cudaDevAttrTimelineSemaphoreInteropSupported
        *value = 0;
        break;
      case 115:  // cudaDevAttrMemoryPoolsSupported
        *value = 0;
        break;
      case 116:  // cudaDevAttrGPUDirectRDMASupported
        *value = 0;
        break;
      case 117:  // cudaDevAttrGPUDirectRDMAFlushWritesOptions
        *value = 0;
        break;
      case 118:  // cudaDevAttrGPUDirectRDMAWritesOrdering
        *value = 0;
        break;
      case 119:  // cudaDevAttrMemoryPoolSupportedHandleTypes
        *value = 0;
        break;
      case 120:  // cudaDevAttrClusterLaunch
        *value = 1;  // Support cluster launch for SM 9.0+
        break;
      case 121:  // cudaDevAttrDeferredMappingCudaArraySupported
        *value = 0;
        break;
      case 122:  // cudaDevAttrReserved122
      case 123:  // cudaDevAttrReserved123
      case 124:  // cudaDevAttrReserved124
        *value = 0;
        break;
      case 125:  // cudaDevAttrIpcEventSupport
        *value = 0;
        break;
      case 126:  // cudaDevAttrMemSyncDomainCount
        *value = 0;
        break;
      case 127:  // cudaDevAttrReserved127
      case 128:  // cudaDevAttrReserved128
      case 129:  // cudaDevAttrReserved129
        *value = 0;
        break;
      case 130:  // cudaDevAttrNumaConfig
        *value = 0;
        break;
      case 131:  // cudaDevAttrNumaId
        *value = 0;
        break;
      case 132:  // cudaDevAttrReserved132
        *value = 0;
        break;
      case 133:  // cudaDevAttrMpsEnabled
        *value = 0;
        break;
      case 134:  // cudaDevAttrHostNumaId
        *value = 0;
        break;
      default:
        printf("ERROR: Attribute number %d unimplemented \n", attr);
        abort();
    }
    return g_last_cudaError = cudaSuccess;
  } else {
    return g_last_cudaError = cudaErrorInvalidDevice;
  }
}
#endif

__host__ cudaError_t CUDARTAPI cudaBindTextureInternal(
    size_t *offset, const struct textureReference *texref, const void *devPtr,
    const struct cudaChannelFormatDesc *desc, size_t size __dv(UINT_MAX),
    gpgpu_context *gpgpu_ctx = NULL) {
#if (CUDART_VERSION <= 1200)
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUctx_st *context = GPGPUSim_Context(ctx);
  gpgpu_t *gpu = context->get_device()->get_gpgpu();
  printf(
      "GPGPU-Sim PTX: in cudaBindTexture: sizeof(struct textureReference) = "
      "%zu\n",
      sizeof(struct textureReference));
  struct cudaArray *array;
  array = (struct cudaArray *)malloc(sizeof(struct cudaArray));
  array->desc = *desc;
  array->size = size;
  array->width = size;
  array->height = 1;
  array->dimensions = 1;
  array->devPtr = (void *)devPtr;
  array->devPtr32 = (int)(long long)devPtr;
  offset = 0;
  printf("GPGPU-Sim PTX:   size = %zu\n", size);
  printf("GPGPU-Sim PTX:   texref = %p, array = %p\n", texref, array);
  printf("GPGPU-Sim PTX:   devPtr32 = %x\n", array->devPtr32);
  printf("GPGPU-Sim PTX:   Name corresponding to textureReference: %s\n",
         gpu->gpgpu_ptx_sim_findNamefromTexture(texref));
  printf("GPGPU-Sim PTX:   ChannelFormatDesc: x=%d, y=%d, z=%d, w=%d\n",
         desc->x, desc->y, desc->z, desc->w);
  printf("GPGPU-Sim PTX:   Texture Normalized? = %d\n", texref->normalized);
  gpu->gpgpu_ptx_sim_bindTextureToArray(texref, array);
  devPtr = (void *)(long long)array->devPtr32;
  printf("GPGPU-Sim PTX: devPtr = %p\n", devPtr);
#endif
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaBindTextureToArrayInternal(
    const struct textureReference *texref, const struct cudaArray *array,
    const struct cudaChannelFormatDesc *desc, gpgpu_context *gpgpu_ctx = NULL) {
#if (CUDART_VERSION <= 1200)
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUctx_st *context = GPGPUSim_Context(ctx);
  gpgpu_t *gpu = context->get_device()->get_gpgpu();
  printf("GPGPU-Sim PTX: in cudaBindTextureToArray: %p %p\n", texref, array);
  printf("GPGPU-Sim PTX:   devPtr32 = %x\n", array->devPtr32);
  printf("GPGPU-Sim PTX:   Name corresponding to textureReference: %s\n",
         gpu->gpgpu_ptx_sim_findNamefromTexture(texref));
  printf("GPGPU-Sim PTX:   Texture Normalized? = %d\n", texref->normalized);
  gpu->gpgpu_ptx_sim_bindTextureToArray(texref, array);
#endif
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaUnbindTextureInternal(
    const struct textureReference *texref, gpgpu_context *gpgpu_ctx = NULL) {
#if (CUDART_VERSION <= 1200)
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUctx_st *context = GPGPUSim_Context(ctx);
  gpgpu_t *gpu = context->get_device()->get_gpgpu();
  printf(
      "GPGPU-Sim PTX: in cudaUnbindTexture: sizeof(struct textureReference) = "
      "%zu\n",
      sizeof(struct textureReference));
  printf("GPGPU-Sim PTX:   Name corresponding to textureReference: %s\n",
         gpu->gpgpu_ptx_sim_findNamefromTexture(texref));

  gpu->gpgpu_ptx_sim_unbindTexture(texref);
#endif
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaLaunchKernelInternal(
    const char *hostFun, dim3 gridDim, dim3 blockDim, const void **args,
    size_t sharedMem, cudaStream_t stream, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }

  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
    // Get the actual shared memory size from the kernel configuration
    // instead of using the potentially garbage sharedMem parameter
    if (!ctx->api->g_cuda_launch_stack.empty()) {
      kernel_config config = ctx->api->g_cuda_launch_stack.back();
      printf("shared mem size = %zu\n", config.shared_mem());
    } else {
      printf("shared mem size = %zu (no config available)\n", sharedMem);
    }
  }
  CUctx_st *context = GPGPUSim_Context(ctx);
#if CUDART_VERSION < 10000
  cudaConfigureCallInternal(gridDim, blockDim, sharedMem, stream, ctx);
#else
  // Compiler-generated launches pre-push a configuration; direct calls to
  // cudaLaunchKernel do not. Both paths must have a frame before arguments
  // are packed, and cudaLaunchInternal consumes that frame exactly once.
  if (ctx->api->g_cuda_launch_stack.empty())
    cudaConfigureCallInternal(gridDim, blockDim, sharedMem, stream, ctx);
#endif
  if (flash_gpgpu_sim::sass::runtime_functional_requested()) {
    const std::string kernel_name = context->get_sass_kernel_name(hostFun);
    const unsigned fatbin_handle =
        context->get_sass_fatbin_handle(hostFun);
    const flash_gpgpu_sim::sass::runtime_kernel_abi abi =
        flash_gpgpu_sim::sass::load_runtime_kernel_abi(
            flash_gpgpu_sim::sass::runtime_sassir_path(kernel_name,
                                                         fatbin_handle),
            kernel_name);
    for (const flash_gpgpu_sim::sass::runtime_kernel_parameter &parameter :
         abi.parameters)
      cudaSetupArgumentInternal(args[parameter.ordinal], parameter.size,
                                parameter.offset, ctx);
  } else {
    function_info *entry = context->get_kernel(hostFun);
    for (unsigned i = 0; i < entry->num_args(); i++) {
      std::pair<size_t, unsigned> p = entry->get_param_config(i);
      cudaSetupArgumentInternal(args[i], p.first, p.second);
    }
  }

  return cudaLaunchInternal(hostFun, ctx);
}

__host__ cudaError_t CUDARTAPI cudaStreamCreateInternal(
    cudaStream_t *stream, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("GPGPU-Sim PTX: cudaStreamCreate\n");
#if (CUDART_VERSION >= 3000)
  *stream = new struct CUstream_st();
  ctx->the_gpgpusim->g_stream_manager->add_stream(*stream);
#else
  *stream = 0;
  printf(
      "GPGPU-Sim PTX: WARNING: Asynchronous kernel execution not supported "
      "(%s)\n",
      __my_func__);
#endif
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaStreamDestroyInternal(
    cudaStream_t stream, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
#if (CUDART_VERSION >= 3000)
  // per-stream synchronization required for application using external
  // libraries without explicit synchronization in the code to avoid the
  // stream_manager from spinning forever to destroy non-empty streams without
  // making any forward progress.
  stream->synchronize();
  ctx->the_gpgpusim->g_stream_manager->destroy_stream(stream);
#endif
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaStreamSynchronizeInternal(
    cudaStream_t stream, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
#if (CUDART_VERSION >= 3000)
  if (stream == NULL) ctx->synchronize();
  return g_last_cudaError = cudaSuccess;
  stream->synchronize();
#else
  printf(
      "GPGPU-Sim PTX: WARNING: Asynchronous kernel execution not supported "
      "(%s)\n",
      __my_func__);
#endif
  return g_last_cudaError = cudaSuccess;
}

void __cudaRegisterTextureInternal(
    void **fatCubinHandle, const struct textureReference *hostVar,
    const void **deviceAddress, const char *deviceName, int dim, int norm,
    int ext,
    gpgpu_context *gpgpu_ctx =
        NULL)  // passes in a newly created textureReference
{
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  std::string devStr(deviceName);
#if (CUDART_VERSION > 4020)
  if (devStr.size() > 2 && devStr.data()[0] == ':' && devStr.data()[1] == ':')
    devStr = devStr.replace(0, 2, "");
#endif
  CUctx_st *context = GPGPUSim_Context(ctx);
  gpgpu_t *gpu = context->get_device()->get_gpgpu();
  printf("GPGPU-Sim PTX: in __cudaRegisterTexture:\n");
  gpu->gpgpu_ptx_sim_bindNameToTexture(devStr.data(), hostVar, dim, norm, ext);
  printf("GPGPU-Sim PTX:   int dim = %d\n", dim);
  printf("GPGPU-Sim PTX:   int norm = %d\n", norm);
  printf("GPGPU-Sim PTX:   int ext = %d\n", ext);
  printf(
      "GPGPU-Sim PTX:   Execution warning: Not finished implementing \"%s\"\n",
      __my_func__);
}

cudaError_t cudaGLUnmapBufferObjectInternal(GLuint bufferObj,
                                            gpgpu_context *gpgpu_ctx = NULL) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
#ifdef OPENGL_SUPPORT
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  CUctx_st *ctx = GPGPUSim_Context(ctx);
  glbmap_entry_t *p = ctx->api->g_glbmap;
  while (p && p->m_bufferObj != bufferObj) p = p->m_next;
  if (p == NULL) return g_last_cudaError = cudaErrorUnknown;

  char *data = (char *)calloc(p->m_size, 1);
  memcpy_from_gpu(data, (size_t)p->m_devPtr, p->m_size);
  glBufferSubData(GL_ARRAY_BUFFER, 0, p->m_size, data);
  free(data);

  return g_last_cudaError = cudaSuccess;
#else
  fflush(stdout);
  fflush(stderr);
  printf("GPGPU-Sim PTX: support for OpenGL integration disabled -- exiting\n");
  fflush(stdout);
  exit(50);
#endif
}

#if CUDART_VERSION >= 3000

__host__ cudaError_t CUDARTAPI
cudaFuncSetCacheConfigInternal(const char *func, enum cudaFuncCache cacheConfig,
                               gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUctx_st *context = GPGPUSim_Context(ctx);
  context->get_device()->get_gpgpu()->set_cache_config(
      context->get_kernel(func)->get_name(), (FuncCache)cacheConfig);
  return g_last_cudaError = cudaSuccess;
}

#endif

#if CUDART_VERSION >= 4000
CUresult CUDAAPI cuLaunchKernelInternal(
    CUfunction f, unsigned int gridDimX, unsigned int gridDimY,
    unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY,
    unsigned int blockDimZ, unsigned int sharedMemBytes, CUstream hStream,
    void **kernelParams, void **extra, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (extra != NULL) {
    printf(
        "GPGPU-Sim CUDA DRIVER API: ERROR: Currently do not support void** "
        "extra.\n");
    abort();
  }
  const char *hostFun = (const char *)f;
  CUctx_st *context = GPGPUSim_Context(ctx);
  cudaConfigureCallInternal(dim3(gridDimX, gridDimY, gridDimZ),
                            dim3(blockDimX, blockDimY, blockDimZ),
                            sharedMemBytes, (cudaStream_t)hStream, ctx);
  if (flash_gpgpu_sim::sass::runtime_functional_requested()) {
    const std::string kernel_name = context->get_sass_kernel_name(hostFun);
    const unsigned fatbin_handle =
        context->get_sass_fatbin_handle(hostFun);
    const flash_gpgpu_sim::sass::runtime_kernel_abi abi =
        flash_gpgpu_sim::sass::load_runtime_kernel_abi(
            flash_gpgpu_sim::sass::runtime_sassir_path(kernel_name,
                                                         fatbin_handle),
            kernel_name);
    for (const flash_gpgpu_sim::sass::runtime_kernel_parameter &parameter :
         abi.parameters)
      cudaSetupArgumentInternal(kernelParams[parameter.ordinal],
                                parameter.size, parameter.offset, ctx);
  } else {
    function_info *entry = context->get_kernel(hostFun);
    for (unsigned i = 0; i < entry->num_args(); i++) {
      std::pair<size_t, unsigned> p = entry->get_param_config(i);
      cudaSetupArgumentInternal(kernelParams[i], p.first, p.second, ctx);
    }
  }
  cudaError_t launch_result = cudaLaunchInternal(hostFun, ctx);
  return launch_result == cudaSuccess ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
#endif /* CUDART_VERSION >= 4000 */

CUevent_st *get_event(cudaEvent_t event) {
  unsigned event_uid;
#if CUDART_VERSION >= 3000
  event_uid = event->get_uid();
#else
  event_uid = event;
#endif
  event_tracker_t::iterator e = g_timer_events.find(event_uid);
  if (e == g_timer_events.end()) return NULL;
  return e->second;
}

__host__ cudaError_t CUDARTAPI cudaEventRecordInternal(
    cudaEvent_t event, cudaStream_t stream, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUevent_st *e = get_event(event);
  if (!e) return g_last_cudaError = cudaErrorUnknown;
  struct CUstream_st *s = (struct CUstream_st *)stream;
  stream_operation op(e, s);
  e->issue();
  ctx->the_gpgpusim->g_stream_manager->push(op);
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaStreamWaitEventInternal(
    cudaStream_t stream, cudaEvent_t event, unsigned int flags,
    gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // reference:
  // https://www.cs.cmu.edu/afs/cs/academic/class/15668-s11/www/cuda-doc/html/group__CUDART__STREAM_gfe68d207dc965685d92d3f03d77b0876.html
  CUevent_st *e = get_event(event);
  if (!e) {
    printf(
        "GPGPU-Sim API: Error at cudaStreamWaitEvent. Event is not created "
        ".\n");
    return g_last_cudaError = cudaErrorInvalidResourceHandle;
  } else if (e->num_issued() == 0) {
    printf(
        "GPGPU-Sim API: Warning: cudaEventRecord has not been called on event "
        "before calling cudaStreamWaitEvent.\nNothin    g to be done.\n");
    return g_last_cudaError = cudaSuccess;
  }
  if (!stream) {
    ctx->the_gpgpusim->g_stream_manager->pushCudaStreamWaitEventToAllStreams(
        e, flags);
  } else {
    struct CUstream_st *s = (struct CUstream_st *)stream;
    stream_operation op(s, e, flags);
    ctx->the_gpgpusim->g_stream_manager->push(op);
  }
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI
cudaThreadExitInternal(gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  ctx->exit_simulation();
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI
cudaThreadSynchronizeInternal(gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // Called on host side
  ctx->synchronize();
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI
cudaDeviceSynchronizeInternal(gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // Blocks until the device has completed all preceding requested tasks
  ctx->synchronize();
  return g_last_cudaError = cudaSuccess;
}

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/

/*******************************************************************************
 *                                                                              *
 *   SST Specific functions, used by Balar *
 *                                                                              *
 *******************************************************************************/

/**
 * @brief Custom function to get CUDA function parameter size and offset
 *        from PTX parsing result
 *
 * @param hostFun
 * @param index
 * @return std::tuple<cudaError_t, size_t, unsigned>
 */
std::tuple<cudaError_t, size_t, unsigned> SST_cudaGetParamConfig(
    uint64_t hostFun, unsigned index) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUctx_st *context = GPGPUSim_Context(GPGPU_Context());
  function_info *entry = context->get_kernel((char *)hostFun);
  cudaError_t result = cudaSuccess;
  size_t size = 0;
  unsigned alignment = 0;
  if (index >= entry->num_args()) {
    result = cudaErrorAssert;
  } else {
    std::pair<size_t, unsigned> p = entry->get_param_config(index);
    size = p.first;
    alignment = p.second;
  }
  return std::tuple<cudaError_t, size_t, unsigned>(result, size, alignment);
}

extern "C" {
void SST_receive_mem_reply(unsigned core_id, void *mem_req) {
  CUctx_st *context = GPGPUSim_Context(GPGPU_Context());
  static_cast<sst_gpgpu_sim *>(context->get_device()->get_gpgpu())
      ->SST_receive_mem_reply(core_id, mem_req);
}

bool SST_gpu_core_cycle() { return SST_Cycle(); }

void SST_gpgpusim_numcores_equal_check(unsigned sst_numcores) {
  CUctx_st *context = GPGPUSim_Context(GPGPU_Context());
  static_cast<sst_gpgpu_sim *>(context->get_device()->get_gpgpu())
      ->SST_gpgpusim_numcores_equal_check(sst_numcores);
}

uint64_t cudaMallocSST(void **devPtr, size_t size) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  void *test_malloc;
  test_malloc = (void *)malloc(size);
  void **test_malloc2 = &test_malloc;
  CUctx_st *context = GPGPUSim_Context(GPGPU_Context());
  *test_malloc2 = context->get_device()->get_gpgpu()->gpu_malloc(size);
  printf("GPGPU-Sim PTX: cudaMallocing %zu bytes starting at 0x%llx..\n", size,
         (unsigned long long)*test_malloc2);
  if (g_debug_execution >= 3)
    printf("GPGPU-Sim PTX: cudaMallocing %zu bytes starting at 0x%llx..\n",
           size, (unsigned long long)*test_malloc2);
  return (uint64_t)*test_malloc2;
}

__host__ cudaError_t CUDARTAPI cudaMallocHostSST(void *addr, size_t size) {
  return cudaMallocHostSSTInternal(addr, size);
}

cudaError_t cudaPeekAtLastError(void) { return g_last_cudaError; }

__host__ cudaError_t CUDARTAPI cudaMalloc(void **devPtr, size_t size) {
  return cudaMallocInternal(devPtr, size);
}

__host__ cudaError_t CUDARTAPI cudaMallocHost(void **ptr, size_t size) {
  return cudaMallocHostInternal(ptr, size);
}
__host__ cudaError_t CUDARTAPI cudaMallocPitch(void **devPtr, size_t *pitch,
                                               size_t width, size_t height) {
  return cudaMallocPitchInternal(devPtr, pitch, width, height);
}

__host__ cudaError_t CUDARTAPI cudaMallocArray(
    struct cudaArray **array, const struct cudaChannelFormatDesc *desc,
    size_t width, size_t height __dv(1)) {
  return cudaMallocArrayInternal(array, desc, width, height);
}

__host__ cudaError_t CUDARTAPI cudaFree(void *devPtr) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // TODO...  manage g_global_mem space?
  return g_last_cudaError = cudaSuccess;
}
__host__ cudaError_t CUDARTAPI cudaFreeHost(void *ptr) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  free(ptr);  // this will crash the system if called twice
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaFreeArray(struct cudaArray *array) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // TODO...  manage g_global_mem space?
  return g_last_cudaError = cudaSuccess;
};

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/

__host__ cudaError_t CUDARTAPI cudaMemcpy(void *dst, const void *src,
                                          size_t count,
                                          enum cudaMemcpyKind kind) {
  return cudaMemcpyInternal(dst, src, count, kind);
}

__host__ cudaError_t CUDARTAPI cudaMemcpyToArray(struct cudaArray *dst,
                                                 size_t wOffset, size_t hOffset,
                                                 const void *src, size_t count,
                                                 enum cudaMemcpyKind kind) {
  return cudaMemcpyToArrayInternal(dst, wOffset, hOffset, src, count, kind);
}

__host__ cudaError_t CUDARTAPI cudaMemcpyFromArray(void *dst,
                                                   const struct cudaArray *src,
                                                   size_t wOffset,
                                                   size_t hOffset, size_t count,
                                                   enum cudaMemcpyKind kind) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

__host__ cudaError_t CUDARTAPI cudaMemcpyArrayToArray(
    struct cudaArray *dst, size_t wOffsetDst, size_t hOffsetDst,
    const struct cudaArray *src, size_t wOffsetSrc, size_t hOffsetSrc,
    size_t count, enum cudaMemcpyKind kind __dv(cudaMemcpyDeviceToDevice)) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

__host__ cudaError_t CUDARTAPI cudaMemcpy2D(void *dst, size_t dpitch,
                                            const void *src, size_t spitch,
                                            size_t width, size_t height,
                                            enum cudaMemcpyKind kind) {
  return cudaMemcpy2DInternal(dst, dpitch, src, spitch, width, height, kind);
}

__host__ cudaError_t CUDARTAPI cudaMemcpy2DToArray(
    struct cudaArray *dst, size_t wOffset, size_t hOffset, const void *src,
    size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind) {
  return cudaMemcpy2DToArrayInternal(dst, wOffset, hOffset, src, spitch, width,
                                     height, kind);
}

__host__ cudaError_t CUDARTAPI cudaMemcpy2DFromArray(
    void *dst, size_t dpitch, const struct cudaArray *src, size_t wOffset,
    size_t hOffset, size_t width, size_t height, enum cudaMemcpyKind kind) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

__host__ cudaError_t CUDARTAPI cudaMemcpy2DArrayToArray(
    struct cudaArray *dst, size_t wOffsetDst, size_t hOffsetDst,
    const struct cudaArray *src, size_t wOffsetSrc, size_t hOffsetSrc,
    size_t width, size_t height,
    enum cudaMemcpyKind kind __dv(cudaMemcpyDeviceToDevice)) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

__host__ cudaError_t CUDARTAPI cudaMemcpyToSymbol(
    const char *symbol, const void *src, size_t count, size_t offset __dv(0),
    enum cudaMemcpyKind kind __dv(cudaMemcpyHostToDevice)) {
  return cudaMemcpyToSymbolInternal(symbol, src, count, offset, kind);
}

__host__ cudaError_t CUDARTAPI cudaMemcpyFromSymbol(
    void *dst, const char *symbol, size_t count, size_t offset __dv(0),
    enum cudaMemcpyKind kind __dv(cudaMemcpyDeviceToHost)) {
  return cudaMemcpyFromSymbolInternal(dst, symbol, count, offset, kind);
}

__host__ cudaError_t CUDARTAPI cudaMemGetInfo(size_t *free, size_t *total) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // placeholder; should interact with cudaMalloc and cudaFree?
  *free = 10000000000;
  *total = 10000000000;

  return g_last_cudaError = cudaSuccess;
}

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/

__host__ cudaError_t CUDARTAPI cudaMemcpyAsync(void *dst, const void *src,
                                               size_t count,
                                               enum cudaMemcpyKind kind,
                                               cudaStream_t stream) {
  return cudaMemcpyAsyncInternal(dst, src, count, kind, stream);
}

__host__ cudaError_t CUDARTAPI cudaMemcpyToArrayAsync(
    struct cudaArray *dst, size_t wOffset, size_t hOffset, const void *src,
    size_t count, enum cudaMemcpyKind kind, cudaStream_t stream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

__host__ cudaError_t CUDARTAPI cudaMemcpyFromArrayAsync(
    void *dst, const struct cudaArray *src, size_t wOffset, size_t hOffset,
    size_t count, enum cudaMemcpyKind kind, cudaStream_t stream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

__host__ cudaError_t CUDARTAPI cudaMemcpy2DAsync(void *dst, size_t dpitch,
                                                 const void *src, size_t spitch,
                                                 size_t width, size_t height,
                                                 enum cudaMemcpyKind kind,
                                                 cudaStream_t stream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

__host__ cudaError_t CUDARTAPI cudaMemcpy2DToArrayAsync(
    struct cudaArray *dst, size_t wOffset, size_t hOffset, const void *src,
    size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind,
    cudaStream_t stream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

__host__ cudaError_t CUDARTAPI cudaMemcpy2DFromArrayAsync(
    void *dst, size_t dpitch, const struct cudaArray *src, size_t wOffset,
    size_t hOffset, size_t width, size_t height, enum cudaMemcpyKind kind,
    cudaStream_t stream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

#if (CUDART_VERSION >= 8000)
cudaError_t CUDARTAPI cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int *numBlocks, const char *hostFunc, int blockSize, size_t dynamicSMemSize,
    unsigned int flags) {
  return cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlagsInternal(
      numBlocks, hostFunc, blockSize, dynamicSMemSize, flags);
}

#endif

#if CUDART_VERSION >= 11040
__host__ cudaError_t CUDARTAPI cudaOccupancyMaxActiveClusters(
    int *numClusters, const void *func, const cudaLaunchConfig_t *config) {
  (void)func;
  (void)config;
  if (!numClusters) return g_last_cudaError = cudaErrorInvalidValue;
  *numClusters = 1;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaOccupancyMaxPotentialClusterSize(
    int *clusterSize, const void *func, const cudaLaunchConfig_t *config) {
  (void)config;
  if (!clusterSize) return g_last_cudaError = cudaErrorInvalidValue;
  // Native cluster support is not implemented. SASS-only registrations have
  // no PTX function_info, and get_kernel() would abort rather than return null.
  if (flash_gpgpu_sim::sass::runtime_functional_requested())
    return g_last_cudaError = cudaErrorNotSupported;
  gpgpu_context *ctx = GPGPU_Context();
  _cuda_device_id *dev = ctx->GPGPUSim_Init();
  unsigned sms_per_gpc = 16;
  if (dev->get_gpgpu() && dev->get_gpgpu()->getShaderCoreConfig())
    sms_per_gpc =
        dev->get_gpgpu()->getShaderCoreConfig()->n_simt_cores_per_cluster;
  function_info *entry = GPGPUSim_Context(ctx)->get_kernel((const char *)func);
  unsigned limit = entry && entry->nonportable_cluster_size_allowed() ? 16 : 8;
  *clusterSize = (int)std::min(sms_per_gpc, limit);
  return g_last_cudaError = cudaSuccess;
}
#endif

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/

__host__ cudaError_t CUDARTAPI cudaMemset(void *mem, int c, size_t count) {
  return cudaMemsetInternal(mem, c, count);
}

// memset operation is done but i think its not async?
__host__ cudaError_t CUDARTAPI cudaMemsetAsync(void *mem, int c, size_t count,
                                               cudaStream_t stream = 0) {
  return cudaMemsetAsyncInternal(mem, c, count, stream = 0);
}

__host__ cudaError_t CUDARTAPI cudaMemset2D(void *mem, size_t pitch, int c,
                                            size_t width, size_t height) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/

__host__ cudaError_t CUDARTAPI cudaGetSymbolAddress(void **devPtr,
                                                    const char *symbol) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

__host__ cudaError_t CUDARTAPI cudaGetSymbolSize(size_t *size,
                                                 const char *symbol) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/
__host__ cudaError_t CUDARTAPI cudaGetDeviceCount(int *count) {
  return cudaGetDeviceCountInternal(count);
}

__host__ cudaError_t CUDARTAPI
cudaGetDeviceProperties(struct cudaDeviceProp *prop, int device) {
  return cudaGetDevicePropertiesInternal(prop, device);
}

#if (CUDART_VERSION > 5000)
__host__ cudaError_t CUDARTAPI cudaDeviceGetAttribute(int *value,
                                                      enum cudaDeviceAttr attr,
                                                      int device) {
  return cudaDeviceGetAttributeInternal(value, attr, device);
}
#endif

__host__ cudaError_t CUDARTAPI
cudaChooseDevice(int *device, const struct cudaDeviceProp *prop) {
  return cudaChooseDeviceInternal(device, prop);
}

__host__ cudaError_t CUDARTAPI cudaSetDevice(int device) {
  return cudaSetDeviceInternal(device);
}

__host__ cudaError_t CUDARTAPI cudaGetDevice(int *device) {
  return cudaGetDeviceInternal(device);
}

__host__ cudaError_t CUDARTAPI cudaDeviceGetLimit(size_t *pValue,
                                                  cudaLimit limit) {
  return cudaDeviceGetLimitInternal(pValue, limit);
}

__host__ cudaError_t CUDARTAPI cudaStreamGetPriority(cudaStream_t hStream,
                                                     int *priority) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaDeviceGetPCIBusId(char *pciBusId, int len,
                                                     int device) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

__host__ cudaError_t CUDARTAPI cudaIpcGetMemHandle(cudaIpcMemHandle_t *handle,
                                                   void *devPtr) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

__host__ cudaError_t cudaIpcOpenMemHandle(void **devPtr,
                                          cudaIpcMemHandle_t handle,
                                          unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

__host__ cudaError_t CUDARTAPI
cudaDestroyTextureObject(cudaTextureObject_t texObject) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/

__host__ cudaError_t CUDARTAPI cudaBindTexture(
    size_t *offset, const struct textureReference *texref, const void *devPtr,
    const struct cudaChannelFormatDesc *desc, size_t size __dv(UINT_MAX)) {
  return cudaBindTextureInternal(offset, texref, devPtr, desc,
                                 size __dv(UINT_MAX));
}

__host__ cudaError_t CUDARTAPI cudaBindTextureToArray(
    const struct textureReference *texref, const struct cudaArray *array,
    const struct cudaChannelFormatDesc *desc) {
  return cudaBindTextureToArrayInternal(texref, array, desc);
}

__host__ cudaError_t CUDARTAPI
cudaUnbindTexture(const struct textureReference *texref) {
  return cudaUnbindTextureInternal(texref);
}

__host__ cudaError_t CUDARTAPI cudaGetTextureAlignmentOffset(
    size_t *offset, const struct textureReference *texref) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

__host__ cudaError_t CUDARTAPI cudaGetTextureReference(
    const struct textureReference **texref, const char *symbol) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

__host__ cudaError_t CUDARTAPI cudaGetChannelDesc(
    struct cudaChannelFormatDesc *desc, const struct cudaArray *array) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  *desc = array->desc;
  return g_last_cudaError = cudaSuccess;
}

__host__ struct cudaChannelFormatDesc CUDARTAPI cudaCreateChannelDesc(
    int x, int y, int z, int w, enum cudaChannelFormatKind f) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  struct cudaChannelFormatDesc dummy;
  dummy.x = x;
  dummy.y = y;
  dummy.z = z;
  dummy.w = w;
  dummy.f = f;
  return dummy;
}

__host__ cudaError_t CUDARTAPI cudaGetLastError(void) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cudaError_t error = g_last_cudaError;
  g_last_cudaError = cudaSuccess;
  return error;
}

__host__ const char *cudaGetErrorName(cudaError_t error) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return NULL;
}

__host__ const char *CUDARTAPI cudaGetErrorString(cudaError_t error) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (g_last_cudaError == cudaSuccess) return "no error";
  char buf[1024];
  snprintf(buf, 1024, "<<GPGPU-Sim PTX: there was an error (code = %d)>>",
           g_last_cudaError);
  return strdup(buf);
}

// SST specific cuda apis
__host__ cudaError_t CUDARTAPI cudaSetupArgumentSST(uint64_t arg,
                                                    uint8_t value[200],
                                                    size_t size,
                                                    size_t offset) {
  void *local_value;
  local_value = (void *)malloc(size);

  if (arg) {
    memcpy(local_value, (void *)&arg, size);
  } else {
    memcpy(local_value, value, size);
  }
  return cudaSetupArgumentInternal(local_value, size, offset);
}

__host__ cudaError_t CUDARTAPI cudaSetupArgument(const void *arg, size_t size,
                                                 size_t offset) {
  return cudaSetupArgumentInternal(arg, size, offset);
}

// SST specific cuda apis
__host__ cudaError_t CUDARTAPI cudaLaunchSST(uint64_t hostFun) {
  return cudaLaunchInternal((char *)hostFun);
}

__host__ cudaError_t CUDARTAPI cudaLaunch(const char *hostFun) {
  return cudaLaunchInternal(hostFun);
}

__host__ cudaError_t CUDARTAPI cudaLaunchKernel(const char *hostFun,
                                                dim3 gridDim, dim3 blockDim,
                                                const void **args,
                                                size_t sharedMem,
                                                cudaStream_t stream) {
  return cudaLaunchKernelInternal(hostFun, gridDim, blockDim, args, sharedMem,
                                  stream);
}

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/

__host__ cudaError_t CUDARTAPI cudaStreamCreate(cudaStream_t *stream) {
  return cudaStreamCreateInternal(stream);
}

// TODO: introduce priorities
__host__ cudaError_t CUDARTAPI cudaStreamCreateWithPriority(
    cudaStream_t *stream, unsigned int flags, int priority) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return cudaStreamCreate(stream);
}

__host__ cudaError_t CUDARTAPI
cudaDeviceGetStreamPriorityRange(int *leastPriority, int *greatestPriority) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return cudaSuccess;
}

__host__ __device__ cudaError_t CUDARTAPI
cudaStreamCreateWithFlags(cudaStream_t *stream, unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return cudaStreamCreate(stream);
}

__host__ cudaError_t CUDARTAPI cudaStreamDestroy(cudaStream_t stream) {
  return cudaStreamDestroyInternal(stream);
}

__host__ cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t stream) {
  return cudaStreamSynchronizeInternal(stream);
}

__host__ cudaError_t CUDARTAPI cudaStreamQuery(cudaStream_t stream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
#if (CUDART_VERSION >= 3000)
  if (stream == NULL) {
    gpgpu_context *ctx = GPGPU_Context();
    return g_last_cudaError =
               ctx->the_gpgpusim->g_stream_manager->empty_protected()
                   ? cudaSuccess
                   : cudaErrorNotReady;
  }
  return g_last_cudaError = stream->empty() ? cudaSuccess : cudaErrorNotReady;
#else
  printf(
      "GPGPU-Sim PTX: WARNING: Asynchronous kernel execution not supported "
      "(%s)\n",
      __my_func__);
  return g_last_cudaError = cudaSuccess;  // it is always success because all
                                          // cuda calls are synchronous
#endif
}

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/

__host__ cudaError_t CUDARTAPI cudaEventCreate(cudaEvent_t *event) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUevent_st *e = new CUevent_st(false);
  g_timer_events[e->get_uid()] = e;
#if CUDART_VERSION >= 3000
  *event = e;
#else
  *event = e->get_uid();
#endif
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t event,
                                               cudaStream_t stream) {
  return cudaEventRecordInternal(event, stream);
}

__host__ cudaError_t CUDARTAPI cudaStreamWaitEvent(cudaStream_t stream,
                                                   cudaEvent_t event,
                                                   unsigned int flags) {
  return cudaStreamWaitEventInternal(stream, event, flags);
}

__host__ cudaError_t CUDARTAPI cudaEventQuery(cudaEvent_t event) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUevent_st *e = get_event(event);
  if (e == NULL) {
    return g_last_cudaError = cudaErrorInvalidValue;
  } else if (e->done()) {
    return g_last_cudaError = cudaSuccess;
  } else {
    return g_last_cudaError = cudaErrorNotReady;
  }
}

__host__ cudaError_t CUDARTAPI cudaEventSynchronize(cudaEvent_t event) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("GPGPU-Sim API: cudaEventSynchronize ** waiting for event\n");
  fflush(stdout);
  CUevent_st *e = (CUevent_st *)event;
  while (!e->done());
  printf("GPGPU-Sim API: cudaEventSynchronize ** event detected\n");
  fflush(stdout);
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t event) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUevent_st *e = get_event(event);
  unsigned event_uid = e->get_uid();
  event_tracker_t::iterator pe = g_timer_events.find(event_uid);
  if (pe == g_timer_events.end())
    return g_last_cudaError = cudaErrorInvalidValue;
  g_timer_events.erase(pe);
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaEventElapsedTime(float *ms,
                                                    cudaEvent_t start,
                                                    cudaEvent_t end) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (ms == nullptr || start == nullptr || end == nullptr)
    return g_last_cudaError = cudaErrorInvalidValue;
  CUevent_st *s = get_event(start);
  CUevent_st *e = get_event(end);
  if (s == NULL || e == NULL) return g_last_cudaError = cudaErrorUnknown;
  if (!s->done() || !e->done())
    return g_last_cudaError = cudaErrorNotReady;
  // CUDA event time follows the device timeline, not simulator host runtime.
  // shader_clock() is kHz, so cycles / kHz yields milliseconds.
  *ms = (e->sim_cycle() - s->sim_cycle()) /
        GPGPU_Context()->the_gpgpusim->g_the_gpu->shader_clock();
  return g_last_cudaError = cudaSuccess;
}

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/

__host__ cudaError_t CUDARTAPI cudaThreadExit(void) {
  return cudaThreadExitInternal();
}

__host__ cudaError_t CUDARTAPI cudaThreadSynchronize(void) {
  return cudaThreadSynchronizeInternal();
}

__host__ cudaError_t CUDARTAPI cudaThreadSynchronizeSST(void) {
  // For SST, perform a one-time check and let SST_Cycle()
  // do the polling test and invoke callback to SST
  // to signal ThreadSynchonize done
  gpgpu_context *ctx = GPGPU_Context();
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }

  // Called on host side
  bool thread_sync_done = ctx->synchronize_check();
  g_last_cudaError = cudaSuccess;
  if (thread_sync_done) {
    // We are already done, so no need to poll for sync done
    ctx->requested_synchronize = false;
    return cudaSuccess;
  } else {
    return cudaErrorNotReady;
  }
}

int CUDARTAPI __cudaSynchronizeThreads(void **, void *) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return cudaThreadExit();
}

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/

#if (CUDART_VERSION >= 3010)
int dummy0() {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return 0;
}

int dummy1() {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return 2 << 20;
}

typedef int (*ExportedFunction)();

static ExportedFunction exportTable[3] = {&dummy0, &dummy0, &dummy0};

__host__ cudaError_t CUDARTAPI cudaGetExportTable(
    const void **ppExportTable, const cudaUUID_t *pExportTableId) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("cudaGetExportTable: UUID = ");
  for (int s = 0; s < 16; s++) {
    printf("%#2x ", (unsigned char)(pExportTableId->bytes[s]));
  }
  *ppExportTable = &exportTable;

  printf("\n");
  return g_last_cudaError = cudaSuccess;
}

#endif

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/

// #include "../../cuobjdump_to_ptxplus/cuobjdump_parser.h"

// extracts all ptx files from binary and dumps into
// prog_name.unique_no.sm_<>.ptx files
void cuda_runtime_api::extract_ptx_files_using_cuobjdump_internal(
    CUctx_st *context, std::string &app_binary) {
  char command[2048];
  char *pytorch_bin = getenv("PYTORCH_BIN");

  char ptx_list_file_name[1024];
  snprintf(ptx_list_file_name, 1024, "_cuobjdump_list_ptx_XXXXXX");
  int fd2 = mkstemp(ptx_list_file_name);
  close(fd2);

  if (pytorch_bin != NULL && strlen(pytorch_bin) != 0) {
    app_binary = std::string(pytorch_bin);
  }
  app_binary_path = app_binary;

  // only want file names
  snprintf(command, sizeof(command),
           "$CUDA_INSTALL_PATH/bin/cuobjdump -lptx %s  | cut -d \":\" -f 2 | "
           "awk '{$1=$1}1' > %s",
           app_binary.c_str(), ptx_list_file_name);
  if (GPTRACE(PTX_IR)) {
    char cwd_buf[4096];
    [[maybe_unused]] const char *cwd =
        getcwd(cwd_buf, sizeof(cwd_buf)) ? cwd_buf : "<getcwd failed>";
    GPPRINTF_GPU(context->get_device()->get_gpgpu(), PTX_IR,
                 "PTX load: extract cwd=%s app_binary=%s list_file=%s\n", cwd,
                 app_binary.c_str(), ptx_list_file_name);
    GPPRINTF_GPU(context->get_device()->get_gpgpu(), PTX_IR,
                 "PTX load: extract command=%s\n", command);
  }
  if (system(command) != 0) {
    printf("WARNING: Failed to execute cuobjdump to get list of ptx files \n");
    exit(0);
  }
  if (!gpgpu_ctx->device_runtime->g_cdp_enabled) {
    // based on the list above, dump ptx files individually. Format of dumped
    // ptx file is prog_name.unique_no.sm_<>.ptx

    std::ifstream infile(ptx_list_file_name);
    std::string line;
    while (std::getline(infile, line)) {
      // int pos = line.find(std::string(get_app_binary_name(app_binary)));
      const char *ptx_file = line.c_str();
      printf("Extracting specific PTX file named %s \n", ptx_file);
      snprintf(command, 1000, "$CUDA_INSTALL_PATH/bin/cuobjdump -xptx %s %s",
               ptx_file, app_binary.c_str());
      if (system(command) != 0) {
        printf("ERROR: command: %s failed \n", command);
        exit(0);
      }
      context->no_of_ptx++;
    }
  }

  if (!context->no_of_ptx) {
    printf(
        "WARNING: Number of ptx in the executable file are 0. One of the "
        "reasons might be\n");
    printf("\t1. CDP is enabled\n");
    printf("\t2. When using PyTorch, PYTORCH_BIN is not set correctly\n");
  }

  std::ifstream infile(ptx_list_file_name);
  std::string line;
  while (std::getline(infile, line)) {
    // int pos = line.find(std::string(get_app_binary_name(app_binary)));
    size_t pos1 = line.find("sm_");
    size_t pos2 = line.find_last_of(".");
    if (pos1 == std::string::npos && pos2 == std::string::npos) {
      printf("ERROR: PTX list is not in correct format");
      exit(0);
    }
    std::string vstr = line.substr(pos1 + 3, pos2 - pos1 - 3);
    // Extract base version number and suffix
    unsigned version = 0;
    size_t i = 0;
    while (i < vstr.length() && isdigit(vstr[i])) {
      version = version * 10 + (vstr[i] - '0');
      i++;
    }
    if (version_filename.find(version) == version_filename.end()) {
      version_filename[version] = std::set<std::string>();
    }
    version_filename[version].insert(line);
  }
}

void cuda_runtime_api::extract_ptx_files_using_cuobjdump(CUctx_st *context,
                                                         const char *fn) {
  std::string app_binary = get_app_binary(fn);
  this->extract_ptx_files_using_cuobjdump_internal(context, app_binary);
}

void cuda_runtime_api::extract_ptx_files_using_cuobjdump(CUctx_st *context) {
  std::string app_binary = get_app_binary();
  this->extract_ptx_files_using_cuobjdump_internal(context, app_binary);
}

//! Call cuobjdump to extract everything (-elf -sass -ptx)
/*!
 *	This Function extract the whole PTX (for all the files) using cuobjdump
 *	to _cuobjdump_complete_output_XXXXXX then runs a parser to chop it up
 *with each binary in its own file It is also responsible for extracting the
 *libraries linked to the binary if the option is enabled
 * */
void cuda_runtime_api::extract_code_using_cuobjdump_internal(
    CUctx_st *context, std::string &app_binary,
    std::function<void(CUctx_st *)> ctx_extract_ptx_func) {
  // prevent the dumping by cuobjdump everytime we execute the code!
  const char *override_cuobjdump = getenv("CUOBJDUMP_SIM_FILE");
  char command[1000];
  // Running cuobjdump using dynamic link to current process
  snprintf(command, 1000, "md5sum %s ", app_binary.c_str());
  printf("Running md5sum using \"%s\"\n", command);
  if (system(command)) {
    std::cout << "Failed to execute: " << command << std::endl;
    exit(1);
  }
  // Running cuobjdump using dynamic link to current process
  // Needs the option '-all' to extract PTX from CDP-enabled binary

  // dump ptx for all individial ptx files into sepearte files which is later
  // used by ptxas.
  int result = 0;
#if (CUDART_VERSION >= 6000)
  ctx_extract_ptx_func(context);
  return;
#endif
  // TODO: redundant to dump twice. how can it be prevented?
  // dump only for specific arch
  char fname[1024];
  if ((override_cuobjdump == NULL) || (strlen(override_cuobjdump) == 0)) {
    snprintf(fname, 1024, "_cuobjdump_complete_output_XXXXXX");
    int fd = mkstemp(fname);
    close(fd);
    if (!gpgpu_ctx->device_runtime->g_cdp_enabled)
      snprintf(command, 1000,
               "$CUDA_INSTALL_PATH/bin/cuobjdump -ptx -elf -sass %s > %s",
               app_binary.c_str(), fname);
    else
      snprintf(command, 1000,
               "$CUDA_INSTALL_PATH/bin/cuobjdump -ptx -elf -sass -all %s > %s",
               app_binary.c_str(), fname);
    bool parse_output = true;
    result = system(command);
    if (result) {
      if (context->get_device()
              ->get_gpgpu()
              ->get_config()
              .experimental_lib_support() &&
          (result == 65280)) {
        // Some CUDA application may exclusively use kernels provided by CUDA
        // libraries (e.g. CUBLAS).  Skipping cuobjdump extraction from the
        // executable for this case.
        // 65280 is the return code from cuobjdump denoting the specific error
        // (tested on CUDA 4.0/4.1/4.2)
        printf("WARNING: Failed to execute: %s\n", command);
        printf("         Executable binary does not contain any GPU kernel.\n");
        parse_output = false;
      } else {
        printf("ERROR: Failed to execute: %s\n", command);
        exit(1);
      }
    }

    if (parse_output) {
      printf("Parsing file %s\n", fname);
      FILE *cuobjdump_in;
      cuobjdump_in = fopen(fname, "r");

      struct cuobjdump_parser parser;
      parser.elfserial = 1;
      parser.ptxserial = 1;
      cuobjdump_lex_init(&(parser.scanner));
      cuobjdump_set_in(cuobjdump_in, (parser.scanner));
      cuobjdump_parse(parser.scanner, &parser, cuobjdumpSectionList);
      cuobjdump_lex_destroy(parser.scanner);
      fclose(cuobjdump_in);
      printf("Done parsing!!!\n");
    } else {
      printf("Parsing skipped for %s\n", fname);
    }

    if (context->get_device()
            ->get_gpgpu()
            ->get_config()
            .experimental_lib_support()) {
      // Experimental library support
      // Currently only for cufft

      std::stringstream cmd;
      cmd << "ldd " << app_binary
          << " | grep $CUDA_INSTALL_PATH | awk \'{print $3}\' > _tempfile_.txt";
      int result = system(cmd.str().c_str());
      if (result) {
        std::cout << "Failed to execute: " << cmd.str() << std::endl;
        exit(1);
      }
      std::ifstream libsf;
      libsf.open("_tempfile_.txt");
      if (!libsf.is_open()) {
        std::cout << "Failed to open: _tempfile_.txt" << std::endl;
        exit(1);
      }

      // Save the original section list
      std::list<cuobjdumpSection *> tmpsl = cuobjdumpSectionList;
      cuobjdumpSectionList.clear();

      std::string line;
      std::getline(libsf, line);
      std::cout << "DOING: " << line << std::endl;
      int cnt = 1;
      while (libsf.good()) {
        std::stringstream libcodfn;
        libcodfn << "_cuobjdump_complete_lib_" << cnt << "_";
        cmd.str("");  // resetting
        cmd << "$CUDA_INSTALL_PATH/bin/cuobjdump -ptx -elf -sass ";
        cmd << line;
        cmd << " > ";
        cmd << libcodfn.str();
        std::cout << "Running cuobjdump on " << line << std::endl;
        std::cout << "Using command: " << cmd.str() << std::endl;
        result = system(cmd.str().c_str());
        if (result) {
          printf("ERROR: Failed to execute: %s\n", command);
          exit(1);
        }
        std::cout << "Done" << std::endl;

        std::cout << "Trying to parse " << libcodfn.str() << std::endl;
        FILE *cuobjdump_in;
        cuobjdump_in = fopen(libcodfn.str().c_str(), "r");
        struct cuobjdump_parser parser;
        parser.elfserial = 1;
        parser.ptxserial = 1;
        cuobjdump_lex_init(&(parser.scanner));
        cuobjdump_set_in(cuobjdump_in, (parser.scanner));
        cuobjdump_parse(parser.scanner, &parser, cuobjdumpSectionList);
        cuobjdump_lex_destroy(parser.scanner);
        fclose(cuobjdump_in);
        std::getline(libsf, line);
      }
      libSectionList = cuobjdumpSectionList;

      // Restore the original section list
      cuobjdumpSectionList = tmpsl;
    }
  } else {
    printf(
        "GPGPU-Sim PTX: overriding cuobjdump with '%s' (CUOBJDUMP_SIM_FILE is "
        "set)\n",
        override_cuobjdump);
    snprintf(fname, 1024, "%s", override_cuobjdump);
  }
}

void cuda_runtime_api::extract_code_using_cuobjdump(const char *fn) {
  CUctx_st *context = GPGPUSim_Context(gpgpu_ctx);
  std::string app_binary = get_app_binary(fn);
  auto ctx_extract_ptx_func = [=](CUctx_st *context) {
    extract_ptx_files_using_cuobjdump(context, fn);
  };
  extract_code_using_cuobjdump_internal(context, app_binary,
                                        ctx_extract_ptx_func);
}

void cuda_runtime_api::extract_code_using_cuobjdump() {
  CUctx_st *context = GPGPUSim_Context(gpgpu_ctx);
  std::string app_binary = get_app_binary();
  auto ctx_extract_ptx_func = [=](CUctx_st *context) {
    extract_ptx_files_using_cuobjdump(context);
  };
  extract_code_using_cuobjdump_internal(context, app_binary,
                                        ctx_extract_ptx_func);
}

//! Read file into char*
// TODO: convert this to C++ streams, will be way cleaner
char *readfile(const std::string filename) {
  assert(filename != "");
  FILE *fp = fopen(filename.c_str(), "r");
  if (!fp) {
    std::cout << "ERROR: Could not open file %s for reading\n"
              << filename << std::endl;
    assert(0);
  }
  // finding size of the file
  int filesize = 0;
  fseek(fp, 0, SEEK_END);

  filesize = ftell(fp);
  fseek(fp, 0, SEEK_SET);
  // allocate and copy the entire ptx
  char *ret = (char *)malloc((filesize + 1) * sizeof(char));
  int num = fread(ret, 1, filesize, fp);
  if (num == 0) {
    std::cout << "ERROR: Could not read data from file %s\n"
              << filename << std::endl;
    assert(0);
  }
  ret[filesize] = '\0';
  fclose(fp);
  return ret;
}

//! Function that helps debugging
void printSectionList(std::list<cuobjdumpSection *> sl) {
  std::list<cuobjdumpSection *>::iterator iter;
  for (iter = sl.begin(); iter != sl.end(); iter++) {
    (*iter)->print();
  }
}

//! Remove unecessary sm versions from the section list
std::list<cuobjdumpSection *> cuda_runtime_api::pruneSectionList(
    CUctx_st *context) {
  unsigned forced_max_capability = context->get_device()
                                       ->get_gpgpu()
                                       ->get_config()
                                       .get_forced_max_capability();

  // For ptxplus, force the max capability to 19 if it's higher or
  // unspecified(0)
  if (context->get_device()->get_gpgpu()->get_config().convert_to_ptxplus()) {
    if ((forced_max_capability == 0) || (forced_max_capability >= 20)) {
      printf(
          "GPGPU-Sim: WARNING: Capability >= 20 are not supported in "
          "PTXPlus\n\tSetting forced_max_capability to 19\n");
      forced_max_capability = 19;
    }
  }

  std::list<cuobjdumpSection *> prunedList;

  // Find the highest capability (that is lower than the forced maximum) for
  // each cubin file and set it in cuobjdumpSectionMap. Do this only for ptx
  // sections
  std::map<std::string, unsigned> cuobjdumpSectionMap;
  unsigned min_ptx_capability_found = 0;
  for (std::list<cuobjdumpSection *>::iterator iter =
           cuobjdumpSectionList.begin();
       iter != cuobjdumpSectionList.end(); iter++) {
    unsigned capability = (*iter)->getArch();
    if (dynamic_cast<cuobjdumpPTXSection *>(*iter) != NULL) {
      if (capability < min_ptx_capability_found ||
          min_ptx_capability_found == 0)
        min_ptx_capability_found = capability;
      if (capability <= forced_max_capability || forced_max_capability == 0) {
        if ((cuobjdumpSectionMap.find((*iter)->getIdentifier()) ==
             cuobjdumpSectionMap.end()) ||
            (cuobjdumpSectionMap[(*iter)->getIdentifier()] < capability))
          cuobjdumpSectionMap[(*iter)->getIdentifier()] = capability;
      }
    }
  }

  // Throw away the sections with the lower capabilites and push those with the
  // highest in the pruned list
  for (std::list<cuobjdumpSection *>::iterator iter =
           cuobjdumpSectionList.begin();
       iter != cuobjdumpSectionList.end(); iter++) {
    unsigned capability = (*iter)->getArch();
    if (capability == cuobjdumpSectionMap[(*iter)->getIdentifier()]) {
      prunedList.push_back(*iter);
    } else {
      delete *iter;
    }
  }
  if (prunedList.empty()) {
    printf(
        "Error: No PTX sections found with sm capability that is lower than "
        "current forced maximum capability \n minimum ptx capability found = "
        "%u, maximum forced ptx capability = %u \n User might want to change "
        "either the forced maximum capability from gpgpusim configuration or "
        "update the compilation to generate the required PTX version\n",
        min_ptx_capability_found, forced_max_capability);
    abort();
  }
  return prunedList;
}

//! Merge all PTX sections that have a specific identifier into one file
std::list<cuobjdumpSection *> cuda_runtime_api::mergeMatchingSections(
    std::string identifier) {
  const char *ptxcode = "";
  std::list<cuobjdumpSection *>::iterator old_iter;
  cuobjdumpPTXSection *old_ptxsection = NULL;
  cuobjdumpPTXSection *ptxsection;
  std::list<cuobjdumpSection *> mergedList;

  for (std::list<cuobjdumpSection *>::iterator iter =
           cuobjdumpSectionList.begin();
       iter != cuobjdumpSectionList.end(); iter++) {
    if ((ptxsection = dynamic_cast<cuobjdumpPTXSection *>(*iter)) != NULL &&
        strcmp(ptxsection->getIdentifier().c_str(), identifier.c_str()) == 0) {
      // Read and remove the last PTX section
      if (old_ptxsection != NULL) {
        ptxcode = readfile(old_ptxsection->getPTXfilename());
        // remove ptx file?
        delete *old_iter;
      }

      // Append all the PTX from the last PTX section into the current PTX
      // section Add 50 to ptxcode to ignore the information regarding
      // version/target/address_size
      if (strlen(ptxcode) >= 50) {
        FILE *ptxfile = fopen((ptxsection->getPTXfilename()).c_str(), "a");
        fprintf(ptxfile, "%s", ptxcode + 50);
        fclose(ptxfile);
      }

      old_iter = iter;
      old_ptxsection = ptxsection;
    }
    // Store all non-PTX sections and PTX sections with non-matching identifiers
    else {
      mergedList.push_back(*iter);
    }
  }

  // Store the final PTX section
  mergedList.push_back(*old_iter);

  return mergedList;
}

//! Merge any PTX sections with matching identifiers
std::list<cuobjdumpSection *> cuda_runtime_api::mergeSections() {
  std::vector<std::string> identifier;
  cuobjdumpPTXSection *ptxsection;

  // Add all identifiers present in PTX sections to a vector
  for (std::list<cuobjdumpSection *>::iterator iter =
           cuobjdumpSectionList.begin();
       iter != cuobjdumpSectionList.end(); iter++) {
    if ((ptxsection = dynamic_cast<cuobjdumpPTXSection *>(*iter)) != NULL) {
      std::string current_id = ptxsection->getIdentifier();

      // If we haven't yet seen a given identifier, add it to the vector
      if (std::find(identifier.begin(), identifier.end(), current_id) ==
          identifier.end()) {
        identifier.push_back(current_id);
      }
    }
  }

  // Call mergeMatchingSections on all identifiers in the vector
  for (std::vector<std::string>::iterator iter = identifier.begin();
       iter != identifier.end(); iter++) {
    cuobjdumpSectionList = mergeMatchingSections(*iter);
  }

  return cuobjdumpSectionList;
}

//! Within the section list, find the ELF section corresponding to a given
//! identifier
cuobjdumpELFSection *findELFSectionInList(
    std::list<cuobjdumpSection *> sectionlist, const std::string identifier) {
  std::list<cuobjdumpSection *>::iterator iter;
  for (iter = sectionlist.begin(); iter != sectionlist.end(); iter++) {
    cuobjdumpELFSection *elfsection;
    if ((elfsection = dynamic_cast<cuobjdumpELFSection *>(*iter)) != NULL) {
      if (elfsection->getIdentifier() == identifier) return elfsection;
    }
  }
  return NULL;
}

//! Find an ELF section in all the known lists
cuobjdumpELFSection *cuda_runtime_api::findELFSection(
    const std::string identifier) {
  cuobjdumpELFSection *sec =
      findELFSectionInList(cuobjdumpSectionList, identifier);
  if (sec != NULL) return sec;
  sec = findELFSectionInList(libSectionList, identifier);
  if (sec != NULL) return sec;
  std::cout << "Could not find " << identifier << std::endl;
  assert(0 && "Could not find the required ELF section");
  return NULL;
}

//! Within the section list, find the PTX section corresponding to a given
//! identifier
cuobjdumpPTXSection *cuda_runtime_api::findPTXSectionInList(
    std::list<cuobjdumpSection *> &sectionlist, const std::string identifier) {
  std::list<cuobjdumpSection *>::iterator iter;
  for (iter = sectionlist.begin(); iter != sectionlist.end(); iter++) {
    cuobjdumpPTXSection *ptxsection;
    if ((ptxsection = dynamic_cast<cuobjdumpPTXSection *>(*iter)) != NULL) {
      if (ptxsection->getIdentifier() == identifier)
        return ptxsection;
      else {
        if (gpgpu_ctx->device_runtime->g_cdp_enabled) {
          printf(
              "Warning: __cudaRegisterFatBinary needs %s, but find PTX section "
              "with %s\n",
              identifier.c_str(), ptxsection->getIdentifier().c_str());
          return ptxsection;
        }
      }
    }
  }
  return NULL;
}

//! Find an PTX section in all the known lists
cuobjdumpPTXSection *cuda_runtime_api::findPTXSection(
    const std::string identifier) {
  cuobjdumpPTXSection *sec =
      findPTXSectionInList(cuobjdumpSectionList, identifier);
  if (sec != NULL) return sec;
  sec = findPTXSectionInList(libSectionList, identifier);
  if (sec != NULL) return sec;
  std::cout << "Could not find " << identifier << std::endl;
  assert(0 && "Could not find the required PTX section");
  return NULL;
}

//! Extract the code using cuobjdump and remove unnecessary sections
void cuda_runtime_api::cuobjdumpInit_internal(
    std::function<void()> ctx_extract_code_func) {
  CUctx_st *context = GPGPUSim_Context(gpgpu_ctx);
  ctx_extract_code_func();  // extract all the output of cuobjdump to
                            // _cuobjdump_*.*
  const char *pre_load = getenv("CUOBJDUMP_SIM_FILE");
  if (pre_load == NULL || strlen(pre_load) == 0) {
    cuobjdumpSectionList = pruneSectionList(context);
    cuobjdumpSectionList = mergeSections();
  }
}

void cuda_runtime_api::cuobjdumpInit(const char *fn) {
  auto ctx_extract_code_func = [=]() { extract_code_using_cuobjdump(fn); };
  cuobjdumpInit_internal(ctx_extract_code_func);
}

void cuda_runtime_api::cuobjdumpInit() {
  auto ctx_extract_code_func = [=]() { extract_code_using_cuobjdump(); };
  cuobjdumpInit_internal(ctx_extract_code_func);
}

//! Either submit PTX for simulation or convert SASS to PTXPlus and submit it
void gpgpu_context::cuobjdumpParseBinary(unsigned int handle) {
  CUctx_st *context = GPGPUSim_Context(this);
  if (api->fatbin_registered[handle]) return;
  api->fatbin_registered[handle] = true;
  std::string fname = api->fatbinmap[handle];

  if (api->name_symtab.find(fname) != api->name_symtab.end()) {
    symbol_table *symtab = api->name_symtab[fname];
    context->add_binary(symtab, handle);
    return;
  }
  symbol_table *symtab = NULL;

#if (CUDART_VERSION >= 6000)
  // Build selected_files based on forced_max_capability and suffix rules
  std::vector<std::string> selected_files;
  unsigned forced_max_capability = context->get_device()
                                       ->get_gpgpu()
                                       ->get_config()
                                       .get_forced_max_capability();
  std::vector<std::string> version_files;
  if (!api->version_filename.empty()) {
    // pick selected_version: largest version <= forced_max_capability (or
    // largest available)
    unsigned selected_version = 0;
    if (forced_max_capability != 0) {
      for (auto rit = api->version_filename.rbegin();
           rit != api->version_filename.rend(); ++rit) {
        if (rit->first <= forced_max_capability) {
          selected_version = rit->first;
          break;
        }
      }
      if (selected_version == 0)
        selected_version = api->version_filename.rbegin()->first;
    } else {
      selected_version = api->version_filename.rbegin()->first;
    }

    version_files.assign(api->version_filename[selected_version].begin(),
                         api->version_filename[selected_version].end());
  }
  selected_files = drop_base_ptx_when_suffix_present(version_files);
  {
    std::set<std::string> kept(selected_files.begin(), selected_files.end());
    for (const auto &name : version_files) {
      if (!kept.count(name))
        printf("GPGPU-Sim PTX: Skipping %s (suffix version available)\n",
               name.c_str());
    }
  }

  // Parse the selected files (if any)
  const char *selected_ptx_override = getenv("GPGPUSIM_SELECTED_PTX_OVERRIDE");
  const bool use_selected_ptx_override =
      selected_ptx_override != NULL && strlen(selected_ptx_override) != 0;
  if (GPTRACE(PTX_IR)) {
    char cwd_buf[4096];
    [[maybe_unused]] const char *cwd =
        getcwd(cwd_buf, sizeof(cwd_buf)) ? cwd_buf : "<getcwd failed>";
    GPPRINTF_GPU(context->get_device()->get_gpgpu(), PTX_IR,
                 "PTX load: selected-file path cwd=%s fname=%s handle=%u\n",
                 cwd, fname.c_str(), handle);
    GPPRINTF_GPU(context->get_device()->get_gpgpu(), PTX_IR,
                 "PTX load: env GPGPUSIM_SELECTED_PTX_OVERRIDE=%s\n",
                 selected_ptx_override ? selected_ptx_override : "<unset>");
    GPPRINTF_GPU(context->get_device()->get_gpgpu(), PTX_IR,
                 "PTX load: env PTX_SIM_USE_PTX_FILE=%s\n",
                 getenv("PTX_SIM_USE_PTX_FILE") ? getenv("PTX_SIM_USE_PTX_FILE")
                                                : "<unset>");
    GPPRINTF_GPU(context->get_device()->get_gpgpu(), PTX_IR,
                 "PTX load: env PTX_SIM_KERNELFILE=%s\n",
                 getenv("PTX_SIM_KERNELFILE") ? getenv("PTX_SIM_KERNELFILE")
                                              : "<unset>");
    GPPRINTF_GPU(context->get_device()->get_gpgpu(), PTX_IR,
                 "PTX load: selected_files=%zu override_enabled=%d\n",
                 selected_files.size(), use_selected_ptx_override ? 1 : 0);
    for (size_t i = 0; i < selected_files.size(); ++i) {
      GPPRINTF_GPU(context->get_device()->get_gpgpu(), PTX_IR,
                   "PTX load: selected_files[%zu]=%s\n", i,
                   selected_files[i].c_str());
    }
  }

  for (auto &ptx_filename : selected_files) {
    const char *parse_filename =
        use_selected_ptx_override ? selected_ptx_override : ptx_filename.c_str();
    if (use_selected_ptx_override) {
      printf("GPGPU-Sim PTX: overriding selected PTX %s with %s\n",
             ptx_filename.c_str(), selected_ptx_override);
    }
    if (GPTRACE(PTX_IR)) {
      GPPRINTF_GPU(context->get_device()->get_gpgpu(), PTX_IR,
                   "PTX load: parse selected=%s parse_filename=%s\n",
                   ptx_filename.c_str(), parse_filename);
    }
    printf("GPGPU-Sim PTX: Parsing %s\n", parse_filename);
    symtab = gpgpu_ptx_sim_load_ptx_from_filename(parse_filename);
  }
  api->name_symtab[fname] = symtab;
  context->add_binary(symtab, handle);
  api->load_static_globals(symtab, STATIC_ALLOC_LIMIT,
                           context->get_device()->get_gpgpu());
  api->load_constants(symtab, STATIC_ALLOC_LIMIT,
                      context->get_device()->get_gpgpu());
  // Load PTXInfo only for the selected files (if any)
  for (auto &ptx_filename : selected_files) {
    // Extract full architecture string (e.g., "sm_120a" from "kernel.2.sm_120a.ptx")
    std::string arch_str = "";
    size_t sm_pos = ptx_filename.rfind("sm_");
    if (sm_pos != std::string::npos) {
      size_t dot_pos = ptx_filename.find('.', sm_pos);
      arch_str = ptx_filename.substr(sm_pos, dot_pos - sm_pos);
    }
    const char *ptxinfo_filename = use_selected_ptx_override
                                       ? selected_ptx_override
                                       : ptx_filename.c_str();
    if (GPTRACE(PTX_IR)) {
      GPPRINTF_GPU(
          context->get_device()->get_gpgpu(), PTX_IR,
          "PTX load: ptxinfo selected=%s ptxinfo_filename=%s arch=%s\n",
          ptx_filename.c_str(), ptxinfo_filename, arch_str.c_str());
    }
    printf("GPGPU-Sim PTX: Loading PTXInfo from %s\n", ptxinfo_filename);
    gpgpu_ptx_info_load_from_filename(ptxinfo_filename, arch_str.c_str());
  }
  return;
#endif

  unsigned max_capability = 0;
  for (std::list<cuobjdumpSection *>::iterator iter =
           api->cuobjdumpSectionList.begin();
       iter != api->cuobjdumpSectionList.end(); iter++) {
    unsigned capability = (*iter)->getArch();
    if (capability > max_capability) max_capability = capability;
  }
  if (max_capability > 20)
    printf("WARNING: No guarantee that PTX will be parsed for SM version %u\n",
           max_capability);
  if (max_capability == 0)
    max_capability = context->get_device()
                         ->get_gpgpu()
                         ->get_config()
                         .get_forced_max_capability();

  cuobjdumpPTXSection *ptx = NULL;
  const char *pre_load = getenv("CUOBJDUMP_SIM_FILE");
  if (pre_load == NULL || strlen(pre_load) == 0)
    ptx = api->findPTXSection(fname);
  char *ptxcode;
  const char *override_ptx_name = getenv("PTX_SIM_KERNELFILE");
  if (override_ptx_name == NULL or getenv("PTX_SIM_USE_PTX_FILE") == NULL or
      strlen(getenv("PTX_SIM_USE_PTX_FILE")) == 0) {
    ptxcode = readfile(ptx->getPTXfilename());
  } else {
    printf(
        "GPGPU-Sim PTX: overriding embedded ptx with '%s' "
        "(PTX_SIM_USE_PTX_FILE is set)\n",
        override_ptx_name);
    ptxcode = readfile(override_ptx_name);
  }
  if (context->get_device()->get_gpgpu()->get_config().convert_to_ptxplus()) {
    cuobjdumpELFSection *elfsection = api->findELFSection(ptx->getIdentifier());
    assert(elfsection != NULL);
    char *ptxplus_str = ptxinfo->gpgpu_ptx_sim_convert_ptx_and_sass_to_ptxplus(
        ptx->getPTXfilename(), elfsection->getELFfilename(),
        elfsection->getSASSfilename());
    symtab = gpgpu_ptx_sim_load_ptx_from_string(ptxplus_str, handle);
    printf("Adding %s with cubin handle %u\n", ptx->getPTXfilename().c_str(),
           handle);
    context->add_binary(symtab, handle);
    gpgpu_ptxinfo_load_from_string(ptxcode, handle, max_capability,
                                   context->no_of_ptx);
    delete[] ptxplus_str;
  } else {
    symtab = gpgpu_ptx_sim_load_ptx_from_string(ptxcode, handle);
    context->add_binary(symtab, handle);
    gpgpu_ptxinfo_load_from_string(ptxcode, handle, max_capability,
                                   context->no_of_ptx);
  }
  api->load_static_globals(symtab, STATIC_ALLOC_LIMIT,
                           context->get_device()->get_gpgpu());
  api->load_constants(symtab, STATIC_ALLOC_LIMIT,
                      context->get_device()->get_gpgpu());
  api->name_symtab[fname] = symtab;

  // TODO: Remove temporarily files as per configurations
}
}

extern "C" {

void **CUDARTAPI __cudaRegisterFatBinarySST(const char *fn) {
  return cudaRegisterFatBinaryInternal(fn, NULL, NULL);
}

void **CUDARTAPI __cudaRegisterFatBinary(void *fatCubin) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return cudaRegisterFatBinaryInternal(fatCubin);
}

void CUDARTAPI __cudaRegisterFatBinaryEnd(void **fatCubinHandle) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
}

unsigned CUDARTAPI __cudaPushCallConfiguration(dim3 gridDim, dim3 blockDim,
                                               size_t sharedMem = 0,
                                               struct CUstream_st *stream = 0) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cudaConfigureCallInternal(gridDim, blockDim, sharedMem, stream);
  return 0;
}

cudaError_t CUDARTAPI __cudaPopCallConfiguration(dim3 *gridDim, dim3 *blockDim,
                                                 size_t *sharedMem,
                                                 void *stream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  gpgpu_context *ctx = GPGPU_Context();
  gpgpusim_ptx_assert(!ctx->api->g_cuda_launch_stack.empty(),
                      "empty launch stack");
  kernel_config &config = ctx->api->g_cuda_launch_stack.back();
  if (gridDim) {
    *gridDim = config.grid_dim();
  }
  if (blockDim) {
    *blockDim = config.block_dim();
  }
  if (sharedMem) {
    *sharedMem = config.shared_mem();
  }
  if (stream) {
    *reinterpret_cast<cudaStream_t *>(stream) = config.get_stream();
  }
  return g_last_cudaError = cudaSuccess;
}

void CUDARTAPI __cudaRegisterFunctionSST(unsigned fatCubinHandle,
                                         uint64_t hostFun,
                                         char deviceFun[512]) {
  cudaRegisterFunctionInternal((void **)(uintptr_t)fatCubinHandle,
                               (const char *)(uintptr_t)hostFun,
                               (char *)deviceFun, NULL, 0, NULL, NULL, NULL,
                               NULL);
}

void CUDARTAPI __cudaRegisterFunction(void **fatCubinHandle,
                                      const char *hostFun, char *deviceFun,
                                      const char *deviceName, int thread_limit,
                                      uint3 *tid, uint3 *bid, dim3 *bDim,
                                      dim3 *gDim) {
  cudaRegisterFunctionInternal(fatCubinHandle, hostFun, deviceFun, deviceName,
                               thread_limit, tid, bid, bDim, gDim);
}

cudaError_t CUDARTAPI __cudaGetKernel(cudaKernel_t *kernelPtr,
                                      const void *entryFuncAddr) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  *kernelPtr = reinterpret_cast<cudaKernel_t>(const_cast<void *>(entryFuncAddr));
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI __cudaLaunchKernel(cudaKernel_t kernel, dim3 gridDim,
                                         dim3 blockDim, void **args,
                                         size_t sharedMem,
                                         cudaStream_t stream) {
  return cudaLaunchKernelInternal(
      reinterpret_cast<const char *>(kernel), gridDim, blockDim,
      const_cast<const void **>(args), sharedMem, stream);
}

cudaError_t CUDARTAPI __cudaLaunchKernel_ptsz(cudaKernel_t kernel,
                                              dim3 gridDim, dim3 blockDim,
                                              void **args, size_t sharedMem,
                                              cudaStream_t stream) {
  return __cudaLaunchKernel(kernel, gridDim, blockDim, args, sharedMem, stream);
}

extern void __cudaRegisterVar(
    void **fatCubinHandle,
    char *hostVar,           // pointer to...something
    char *deviceAddress,     // name of variable
    const char *deviceName,  // name of variable (same as above)
    int ext, int size, int constant, int global) {
  cudaRegisterVarInternal(fatCubinHandle, hostVar, deviceAddress, deviceName,
                          ext, size, constant, global);
}

__host__ cudaError_t CUDARTAPI cudaConfigureCall(dim3 gridDim, dim3 blockDim,
                                                 size_t sharedMem,
                                                 cudaStream_t stream) {
  return cudaConfigureCallInternal(gridDim, blockDim, sharedMem, stream);
}

void __cudaUnregisterFatBinary(void **fatCubinHandle) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
}

cudaError_t cudaDeviceReset(void) {
  // Should reset the simulated GPU
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceSynchronize(void) {
  return cudaDeviceSynchronizeInternal();
}

void __cudaRegisterShared(void **fatCubinHandle, void **devicePtr) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // we don't do anything here
  printf("GPGPU-Sim PTX: __cudaRegisterShared\n");
}

void CUDARTAPI __cudaRegisterSharedVar(void **fatCubinHandle, void **devicePtr,
                                       size_t size, size_t alignment,
                                       int storage) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // we don't do anything here
  printf("GPGPU-Sim PTX: __cudaRegisterSharedVar\n");
}

void __cudaRegisterTexture(
    void **fatCubinHandle, const struct textureReference *hostVar,
    const void **deviceAddress, const char *deviceName, int dim, int norm,
    int ext)  // passes in a newly created textureReference
{
  __cudaRegisterTextureInternal(fatCubinHandle, hostVar, deviceAddress,
                                deviceName, dim, norm, ext);
}

char __cudaInitModule(void **fatCubinHandle) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

cudaError_t cudaGLRegisterBufferObject(GLuint bufferObj) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("GPGPU-Sim PTX: Execution warning: ignoring call to \"%s\"\n",
         __my_func__);
  return g_last_cudaError = cudaSuccess;
}

cudaError_t cudaGLMapBufferObject(void **devPtr, GLuint bufferObj) {
  return cudaGLMapBufferObjectInternal(devPtr, bufferObj);
}

cudaError_t cudaGLUnmapBufferObject(GLuint bufferObj) {
  return cudaGLUnmapBufferObjectInternal(bufferObj);
}

cudaError_t cudaGLUnregisterBufferObject(GLuint bufferObj) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("GPGPU-Sim PTX: Execution warning: ignoring call to \"%s\"\n",
         __my_func__);
  return g_last_cudaError = cudaSuccess;
}

#if (CUDART_VERSION >= 2010)

cudaError_t CUDARTAPI cudaHostAlloc(void **pHost, size_t bytes,
                                    unsigned int flags) {
  return cudaHostAllocInternal(pHost, bytes, flags);
}

cudaError_t CUDARTAPI cudaHostGetDevicePointer(void **pDevice, void *pHost,
                                               unsigned int flags) {
  return cudaHostGetDevicePointerInternal(pDevice, pHost, flags);
}

__host__ cudaError_t CUDARTAPI
cudaPointerGetAttributes(cudaPointerAttributes *attributes, const void *ptr) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }

  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

__host__ cudaError_t CUDARTAPI cudaDeviceCanAccessPeer(int *canAccessPeer,
                                                       int device,
                                                       int peerDevice) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

__host__ cudaError_t CUDARTAPI cudaDeviceEnablePeerAccess(int peerDevice,
                                                          unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

cudaError_t CUDARTAPI cudaSetValidDevices(int *device_arr, int len) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

cudaError_t CUDARTAPI cudaSetDeviceFlags(int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // This flag is implicitly always on (unless you are using the driver API). It
  // is safe for GPGPU-Sim to just ignore it.
  if (cudaDeviceMapHost == flags) {
    return g_last_cudaError = cudaSuccess;
  } else {
    cuda_not_implemented(__my_func__, __LINE__);
    return g_last_cudaError = cudaErrorUnknown;
  }
}

cudaError_t CUDARTAPI cudaFuncGetAttributes(struct cudaFuncAttributes *attr,
                                            const char *hostFun) {
  return cudaFuncGetAttributesInternal(attr, hostFun);
}

cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t *event, int flags) {
  CUevent_st *e = new CUevent_st(flags == cudaEventBlockingSync);
  g_timer_events[e->get_uid()] = e;
#if CUDART_VERSION >= 3000
  *event = e;
#else
  *event = e->get_uid();
#endif
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaDriverGetVersion(int *driverVersion) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  *driverVersion = CUDART_VERSION;
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaRuntimeGetVersion(int *runtimeVersion) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  *runtimeVersion = CUDART_VERSION;
  return g_last_cudaError = cudaSuccess;
}

#if CUDART_VERSION >= 3000
__host__ cudaError_t CUDARTAPI
cudaFuncSetCacheConfig(const char *func, enum cudaFuncCache cacheConfig) {
  return cudaFuncSetCacheConfigInternal(func, cacheConfig);
}

// Jin: hack for cdp
__host__ cudaError_t CUDARTAPI cudaDeviceSetLimit(enum cudaLimit limit,
                                                  size_t value) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return g_last_cudaError = cudaSuccess;
}

// #if CUDART_VERSION >= 9000
//__host__  cudaError_t cudaFuncSetAttribute ( const void* func, enum
//  cudaFuncAttribute attr, int value ) {

// ignore this Attribute for now, and the default is that carveout =
// cudaSharedmemCarveoutDefault;   //  (-1)
//	return g_last_cudaError = cudaSuccess;
//}

#endif

#endif

static bool max_dynamic_shared_memory_fits(
    CUctx_st *context, unsigned static_smem, unsigned requested_dynamic,
    unsigned *static_smem_out, unsigned *max_per_block_optin) {
  *static_smem_out = static_smem;
  *max_per_block_optin =
      context->get_device()->get_gpgpu()->shared_mem_per_block_optin();
  // The device limit includes static storage. Subtract only after checking
  // the static allocation to avoid overflow or unsigned underflow.
  return static_smem <= *max_per_block_optin &&
         requested_dynamic <= *max_per_block_optin - static_smem;
}

#if CUDART_VERSION >= 9000
/**
 * \brief Set attributes for a given function
 *
 * This function sets the attributes of a function specified via \p entry.
 * The parameter \p entry must be a pointer to a function that executes
 * on the device. The parameter specified by \p entry must be declared as a \p
 * __global__ function. The enumeration defined by \p attr is set to the value
 * defined by \p value If the specified function does not exist, then
 * ::cudaErrorInvalidDeviceFunction is returned. If the specified attribute
 * cannot be written, or if the value is incorrect, then ::cudaErrorInvalidValue
 * is returned.
 *
 * Valid values for \p attr are:
 * ::cuFuncAttrMaxDynamicSharedMem - Maximum size of dynamic shared memory per
 * block
 * ::cudaFuncAttributePreferredSharedMemoryCarveout - Preferred shared memory-L1
 * cache split ratio
 *
 * \param entry - Function to get attributes of
 * \param attr  - Attribute to set
 * \param value - Value to set
 *
 * \return
 * ::cudaSuccess,
 * ::cudaErrorInitializationError,
 * ::cudaErrorInvalidDeviceFunction,
 * ::cudaErrorInvalidValue
 * \notefnerr
 *
 * \ref ::cudaLaunchKernel(const T *func, dim3 gridDim, dim3 blockDim, void
 * **args, size_t sharedMem, cudaStream_t stream) "cudaLaunchKernel (C++ API)",
 * \ref ::cudaFuncSetCacheConfig(T*, enum cudaFuncCache) "cudaFuncSetCacheConfig
 * (C++ API)", \ref ::cudaFuncGetAttributes(struct cudaFuncAttributes*, const
 * void*) "cudaFuncGetAttributes (C API)",
 * ::cudaSetDoubleForDevice,
 * ::cudaSetDoubleForHost,
 * \ref ::cudaSetupArgument(T, size_t) "cudaSetupArgument (C++ API)"
 */
cudaError_t CUDARTAPI cudaFuncSetAttribute(const void *func,
                                           enum cudaFuncAttribute attr,
                                           int value) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }

  gpgpu_context *ctx = GPGPU_Context();
  CUctx_st *context = GPGPUSim_Context(ctx);
  const bool sass_functional =
      flash_gpgpu_sim::sass::runtime_functional_requested();
  function_info *entry =
      sass_functional ? NULL : context->get_kernel((const char *)func);
  std::string kernel_name;
  unsigned kernel_static_smem = 0;
  if (sass_functional) {
    if (!context->has_sass_function((const char *)func))
      return g_last_cudaError = cudaErrorInvalidDeviceFunction;
    kernel_name = context->get_sass_kernel_name((const char *)func);
    const unsigned fatbin_handle =
        context->get_sass_fatbin_handle((const char *)func);
    kernel_static_smem =
        flash_gpgpu_sim::sass::load_runtime_kernel_resources(
            flash_gpgpu_sim::sass::runtime_sassir_path(kernel_name,
                                                         fatbin_handle),
            kernel_name)
            .static_shared;
  } else {
    kernel_name = entry->get_name();
    const struct gpgpu_ptx_sim_info *kinfo = entry->get_kernel_info();
    kernel_static_smem = kinfo ? kinfo->smem : 0;
  }

  if (attr == cudaFuncAttributeMaxDynamicSharedMemorySize) {
    if (!sass_functional && !entry)
      return g_last_cudaError = cudaErrorInvalidDeviceFunction;
    if (value < 0) return g_last_cudaError = cudaErrorInvalidValue;
    unsigned static_smem;
    unsigned max_per_block_optin;
    if (!max_dynamic_shared_memory_fits(
            context, kernel_static_smem, (unsigned)value, &static_smem,
            &max_per_block_optin)) {
      printf("GPGPU-Sim PTX: cudaFuncSetAttribute "
             "MaxDynamicSharedMemorySize invalid for '%s': static=%u, "
             "dynamic=%u, max_per_block_optin=%u\n",
             kernel_name.c_str(), static_smem, (unsigned)value,
             max_per_block_optin);
      return g_last_cudaError = cudaErrorInvalidValue;
    }
    context->get_device()->get_gpgpu()->set_kernel_max_dynamic_smem(
        kernel_name, (unsigned)value, static_smem);
    printf("GPGPU-Sim PTX: cudaFuncSetAttribute "
           "MaxDynamicSharedMemorySize for '%s' = %u bytes\n",
           kernel_name.c_str(), (unsigned)value);
    return g_last_cudaError = cudaSuccess;
  }

  if (attr == cudaFuncAttributePreferredSharedMemoryCarveout) {
    if (!sass_functional && !entry)
      return g_last_cudaError = cudaErrorInvalidDeviceFunction;
    if (value != cudaSharedmemCarveoutDefault &&
        (value < 0 || value > 100)) {
      return g_last_cudaError = cudaErrorInvalidValue;
    }
    context->get_device()->get_gpgpu()->set_kernel_preferred_shared_carveout(
        kernel_name, value);
    printf("GPGPU-Sim PTX: cudaFuncSetAttribute "
           "PreferredSharedMemoryCarveout for '%s' = %d\n",
           kernel_name.c_str(), value);
    return g_last_cudaError = cudaSuccess;
  }

  if (!entry) {
    printf(
        "GPGPU-Sim PTX: cudaFuncSetAttribute: no kernel for %p (attr=%d "
        "value=%d); ignoring\n",
        func, (int)attr, value);
    return g_last_cudaError = cudaSuccess;
  }

  switch (attr) {
#if CUDART_VERSION >= 11040
    case cudaFuncAttributeRequiredClusterWidth: {
      dim3 d = entry->get_req_cluster_dim();
      d.x = (unsigned)value;
      if (d.y == 0) d.y = 1;
      if (d.z == 0) d.z = 1;
      entry->set_req_cluster_dim(d.x, d.y, d.z);
      break;
    }
    case cudaFuncAttributeRequiredClusterHeight: {
      dim3 d = entry->get_req_cluster_dim();
      if (d.x == 0) d.x = 1;
      d.y = (unsigned)value;
      if (d.z == 0) d.z = 1;
      entry->set_req_cluster_dim(d.x, d.y, d.z);
      break;
    }
    case cudaFuncAttributeRequiredClusterDepth: {
      dim3 d = entry->get_req_cluster_dim();
      if (d.x == 0) d.x = 1;
      if (d.y == 0) d.y = 1;
      d.z = (unsigned)value;
      entry->set_req_cluster_dim(d.x, d.y, d.z);
      break;
    }
    case cudaFuncAttributeClusterDimMustBeSet:
      entry->set_cluster_dim_must_be_set(value != 0);
      break;
    case cudaFuncAttributeNonPortableClusterSizeAllowed:
      entry->set_nonportable_cluster_size_allowed(value != 0);
      break;
    case cudaFuncAttributeClusterSchedulingPolicyPreference:
      entry->set_cluster_sched_policy(value);
      break;
#endif
    default:
      printf(
          "GPGPU-Sim PTX: Execution warning: ignoring call to \"%s ( "
          "func=%p, attr=%d, value=%d )\"\n",
          __my_func__, func, attr, value);
      break;
  }
  return g_last_cudaError = cudaSuccess;
}
#endif

cudaError_t CUDARTAPI cudaLibraryLoadData(
    cudaLibrary_t *library, const void *code, cudaJitOption *jitOptions,
    void **jitOptionsValues, unsigned int numJitOptions,
    cudaLibraryOption *libraryOptions, void **libraryOptionValues,
    unsigned int numLibraryOptions) {
  (void)code;
  (void)jitOptions;
  (void)jitOptionsValues;
  (void)numJitOptions;
  (void)libraryOptions;
  (void)libraryOptionValues;
  (void)numLibraryOptions;
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (library == NULL) return g_last_cudaError = cudaErrorInvalidValue;

  CUmodule module = NULL;
  CUresult result = load_module_from_cuda_library_ptx(&module, __my_func__);
  if (result != CUDA_SUCCESS) {
    return g_last_cudaError = cudaErrorInvalidValue;
  }

  *library = (cudaLibrary_t)module;
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaLibraryUnload(cudaLibrary_t library) {
  (void)library;
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaLibraryGetKernel(cudaKernel_t *pKernel,
                                           cudaLibrary_t library,
                                           const char *name) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (pKernel == NULL || library == NULL || name == NULL) {
    return g_last_cudaError = cudaErrorInvalidValue;
  }

  CUfunction function = NULL;
  CUresult result = cuModuleGetFunction(&function, (CUmodule)library, name);
  if (result != CUDA_SUCCESS) return g_last_cudaError = cudaErrorInvalidValue;

  *pKernel = (cudaKernel_t)function;
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaKernelSetAttributeForDevice(
    cudaKernel_t kernel, enum cudaFuncAttribute attr, int value, int device) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)device;
  return cudaFuncSetAttribute((const void *)kernel, attr, value);
}

extern "C" cudaError_t CUDARTAPI _cudaLibraryLoadData(
    cudaLibrary_t *library, const void *code, cudaJitOption *jitOptions,
    void **jitOptionsValues, unsigned int numJitOptions,
    cudaLibraryOption *libraryOptions, void **libraryOptionValues,
    unsigned int numLibraryOptions) {
  return cudaLibraryLoadData(library, code, jitOptions, jitOptionsValues,
                             numJitOptions, libraryOptions, libraryOptionValues,
                             numLibraryOptions);
}

extern "C" cudaError_t CUDARTAPI _cudaLibraryUnload(cudaLibrary_t library) {
  return cudaLibraryUnload(library);
}

extern "C" cudaError_t CUDARTAPI _cudaLibraryGetKernel(
    cudaKernel_t *pKernel, cudaLibrary_t library, const char *name) {
  return cudaLibraryGetKernel(pKernel, library, name);
}

extern "C" cudaError_t CUDARTAPI _cudaFuncSetAttribute(
    const void *func, enum cudaFuncAttribute attr, int value) {
  return cudaFuncSetAttribute(func, attr, value);
}

extern "C" cudaError_t CUDARTAPI _cudaKernelSetAttributeForDevice(
    cudaKernel_t kernel, enum cudaFuncAttribute attr, int value, int device) {
  return cudaKernelSetAttributeForDevice(kernel, attr, value, device);
}

extern "C" cudaError_t CUDARTAPI _cudaGetDevice(int *device) {
  return cudaGetDevice(device);
}

extern "C" cudaError_t CUDARTAPI _cudaGetDeviceCount(int *count) {
  return cudaGetDeviceCount(count);
}

extern "C" cudaError_t CUDARTAPI _cudaDeviceGetAttribute(
    int *value, enum cudaDeviceAttr attr, int device) {
  return cudaDeviceGetAttribute(value, attr, device);
}

extern "C" cudaError_t CUDARTAPI _cudaSetDevice(int device) {
  return cudaSetDevice(device);
}

cudaError_t CUDARTAPI cudaGLSetGLDevice(int device) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("GPGPU-Sim PTX: Execution warning: ignoring call to \"%s\"\n",
         __my_func__);
  return g_last_cudaError = cudaErrorUnknown;
}

typedef void *HGPUNV;

cudaError_t CUDARTAPI cudaWGLGetDevice(int *device, HGPUNV hGpu) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

void CUDARTAPI __cudaMutexOperation(int lock) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
}

void CUDARTAPI __cudaTextureFetch(const void *tex, void *index, int integer,
                                  void *val) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
}
}

namespace cuda_math {

void CUDARTAPI __cudaMutexOperation(int lock) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
}

void CUDARTAPI __cudaTextureFetch(const void *tex, void *index, int integer,
                                  void *val) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
}

int CUDARTAPI __cudaSynchronizeThreads(void **, void *) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // TODO This function should syncronize if we support Asyn kernel calls
  return g_last_cudaError = cudaSuccess;
}

}  // namespace cuda_math

////////

/// static functions

int cuda_runtime_api::load_static_globals(symbol_table *symtab,
                                          addr_t min_gaddr, gpgpu_t *gpu) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("GPGPU-Sim PTX: loading globals with explicit initializers... \n");
  fflush(stdout);
  int ng_bytes = 0;
  symbol_table::iterator g = symtab->global_iterator_begin();

  for (; g != symtab->global_iterator_end(); g++) {
    symbol *global = *g;
    if (global->has_initializer()) {
      printf("GPGPU-Sim PTX:     initializing '%s' ... ",
             global->name().c_str());
      addr_t addr = global->get_address();
      const type_info *type = global->type();
      type_info_key ti = type->get_key();
      size_t size;
      int t;
      ti.type_decode(size, t);
      int nbytes = size / 8;
      int offset = 0;
      std::list<operand_info> init_list = global->get_initializer();
      for (std::list<operand_info>::iterator i = init_list.begin();
           i != init_list.end(); i++) {
        operand_info op = *i;
        ptx_reg_t value = op.get_literal_value();
        assert((addr + offset + nbytes) <
               min_gaddr);  // min_gaddr is start of "heap" for cudaMalloc
        gpu->get_global_memory()->write(addr + offset, nbytes, &value, NULL,
                                        NULL);  // assuming little endian here
        offset += nbytes;
        ng_bytes += nbytes;
      }
      printf(" wrote %u bytes\n", offset);
    }
  }
  printf("GPGPU-Sim PTX: finished loading globals (%u bytes total).\n",
         ng_bytes);
  fflush(stdout);
  return ng_bytes;
}

int cuda_runtime_api::load_constants(symbol_table *symtab, addr_t min_gaddr,
                                     gpgpu_t *gpu) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("GPGPU-Sim PTX: loading constants with explicit initializers... ");
  fflush(stdout);
  int nc_bytes = 0;
  symbol_table::iterator g = symtab->const_iterator_begin();

  for (; g != symtab->const_iterator_end(); g++) {
    symbol *constant = *g;
    if (constant->is_const() && constant->has_initializer()) {
      // get the constant element data size
      int basic_type;
      size_t num_bits;
      constant->type()->get_key().type_decode(num_bits, basic_type);

      std::list<operand_info> init_list = constant->get_initializer();
      int nbytes_written = 0;
      for (std::list<operand_info>::iterator i = init_list.begin();
           i != init_list.end(); i++) {
        operand_info op = *i;
        ptx_reg_t value = op.get_literal_value();
        int nbytes = num_bits / 8;
        switch (op.get_type()) {
          case int_t:
            assert(nbytes >= 1);
            break;
          case float_op_t:
            assert(nbytes == 4);
            break;
          case double_op_t:
            assert(nbytes >= 4);
            break;  // account for double DEMOTING
          default:
            abort();
        }
        unsigned addr = constant->get_address() + nbytes_written;
        assert(addr + nbytes < min_gaddr);

        gpu->get_global_memory()->write(
            addr, nbytes, &value, NULL,
            NULL);  // assume little endian (so u8 is the first byte in u32)
        nc_bytes += nbytes;
        nbytes_written += nbytes;
      }
    }
  }
  printf(" done.\n");
  fflush(stdout);
  return nc_bytes;
}

kernel_info_t *cuda_runtime_api::gpgpu_cuda_ptx_sim_init_grid(
    const char *hostFun, gpgpu_ptx_sim_arg_list_t args, struct dim3 gridDim,
    struct dim3 blockDim, CUctx_st *context, unsigned long long streamID) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  function_info *entry = context->get_kernel(hostFun);
  gpgpu_t *gpu = context->get_device()->get_gpgpu();
  /*
  Passing a snapshot of the GPU's current texture mapping to the kernel's info
  as kernels should use texture bindings present at the time of their launch.
  */
  kernel_info_t *result =
      new kernel_info_t(gridDim, blockDim, entry, gpu->getNameArrayMapping(),
                        gpu->getNameInfoMapping(), streamID);
  if (entry == NULL) {
    printf(
        "GPGPU-Sim PTX: ERROR launching kernel -- no PTX implementation found "
        "for %p\n",
        hostFun);
    abort();
  }
  unsigned argcount = args.size();
  unsigned argn = 1;
  for (gpgpu_ptx_sim_arg_list_t::iterator a = args.begin(); a != args.end();
       a++) {
    entry->add_param_data(argcount - argn, &(*a));
    argn++;
  }

  entry->finalize(result->get_param_memory());
  gpgpu_ctx->func_sim->g_ptx_kernel_count++;
  fflush(stdout);

  if (g_debug_execution >= 4) {
    entry->ptx_jit_config(g_mallocPtr_Size, result->get_param_memory(),
                          (gpgpu_t *)context->get_device()->get_gpgpu(),
                          gridDim, blockDim);
  }

  return result;
}

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/
//***extra api for pytorch***


// ---- Driver-API state for contexts, VM, multicast, external memory and
// green contexts.  The simulator has one device; everything below models
// the documented driver semantics on top of it (see vm_memory.h for the
// address-space model).  Objects are intentionally leaked on destroy:
// other simulator structures may still hold pointers, and process lifetime
// bounds the leak.
#include <condition_variable>
#include <fcntl.h>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unordered_map>
#include <vector>
#include "../src/cuda-sim/vm_memory.h"

struct CUgreenCtx_st {
  CUdevice device = 0;
  unsigned sm_count = 0;
  unsigned flags = 0;
  CUcontext context = nullptr;      // CUctx_st backing this green context
  CUstream default_stream = nullptr;
  bool destroyed = false;
};
struct CUdevResourceDesc_st {
  unsigned sm_count = 0;
};
struct CUextMemory_st {
  std::shared_ptr<flash_vm::Backing> backing;
  size_t size = 0;
  int fd = -1;  // owned dup of the imported fd, closed on destroy
  std::vector<std::pair<uint64_t, size_t>> buffers;  // mapped VA ranges
  bool destroyed = false;
};
struct CUextSemaphore_st {
  int fd = -1;             // owned dup; -1 for in-process semaphores
  uint64_t value = 0;      // timeline value (fence semantics)
  bool destroyed = false;
  std::mutex mutex;
  std::condition_variable cv;
};

namespace flash_drv {

constexpr size_t kGranularityMin = 64 * 1024;
constexpr size_t kGranularityRec = 2 * 1024 * 1024;

struct HandleEntry {
  std::shared_ptr<flash_vm::Backing> backing;        // cuMemCreate
  std::shared_ptr<flash_vm::MulticastState> mc;      // cuMulticastCreate
  CUmemAllocationProp prop{};
  size_t size = 0;
  unsigned refcount = 1;
  unsigned long long handle_types = 0;  // exportable types requested
};

struct CtxInfo {
  unsigned flags = 0;
  CUgreenCtx green = nullptr;
  bool primary = false;
  bool destroyed = false;
};
struct StreamInfo {
  unsigned flags = 0;
  int priority = 0;
  CUgreenCtx green = nullptr;
  bool destroyed = false;
};

struct State {
  std::mutex mutex;
  std::unordered_map<CUcontext, CtxInfo> contexts;
  std::unordered_map<CUstream, StreamInfo> streams;
  std::set<CUevent> events;
  std::unordered_map<uint64_t, size_t> allocations;  // cuMemAlloc ptr->size
  std::unordered_map<void *, size_t> host_allocations;
  std::unordered_map<uint64_t, std::shared_ptr<HandleEntry>> handles;
  uint64_t next_handle = 1;
  unsigned primary_refcount = 0;
  unsigned primary_flags = 0;
  bool initialized = false;
};
State &state() {
  static State s;
  return s;
}

inline CUctx_st *primary_context() {
  return GPGPUSim_Context(GPGPU_Context());
}
inline void ensure_init() {
  std::lock_guard<std::mutex> lock(state().mutex);
  if (!state().initialized) {
    state().initialized = true;
    state().contexts[primary_context()].primary = true;
  }
}
inline std::vector<CUcontext> &ctx_stack() {
  static thread_local std::vector<CUcontext> stack;
  return stack;
}
inline CUcontext current_context() {
  ensure_init();
  auto &s = ctx_stack();
  return s.empty() ? primary_context() : s.back();
}
inline bool valid_context(CUcontext ctx) {
  if (!ctx) return false;
  ensure_init();
  std::lock_guard<std::mutex> lock(state().mutex);
  auto it = state().contexts.find(ctx);
  if (it != state().contexts.end()) return !it->second.destroyed;
  return ctx == primary_context();
}
inline unsigned sm_count() {
  ensure_init();
  auto *dev = primary_context()->get_device();
  const cudaDeviceProp *prop = dev->get_prop();
  if (prop && prop->multiProcessorCount > 0)
    return (unsigned)prop->multiProcessorCount;
  return dev->num_shader();
}
inline CUresult check_vm(uint64_t va, size_t size, bool write) {
  int r = flash_vm::check_access(va, size, write);
  if (r == 0) return CUDA_SUCCESS;
  return CUDA_ERROR_INVALID_VALUE;
}
inline void push_op(stream_operation op) {
  GPGPU_Context()->the_gpgpusim->g_stream_manager->push(op);
}
inline CUresult memcpy_h2d(uint64_t dst, const void *src, size_t n,
                           CUstream stream, bool sync) {
  if (n && !src) return CUDA_ERROR_INVALID_VALUE;
  CUresult r = check_vm(dst, n, true);
  if (r != CUDA_SUCCESS) return r;
  ensure_init();
  push_op(stream_operation(src, (size_t)dst, n, stream));
  if (sync) GPGPU_Context()->synchronize();
  return CUDA_SUCCESS;
}
inline CUresult memcpy_d2h(void *dst, uint64_t src, size_t n, CUstream stream,
                           bool sync) {
  if (n && !dst) return CUDA_ERROR_INVALID_VALUE;
  CUresult r = check_vm(src, n, false);
  if (r != CUDA_SUCCESS) return r;
  ensure_init();
  push_op(stream_operation((size_t)src, dst, n, stream));
  if (sync) GPGPU_Context()->synchronize();
  return CUDA_SUCCESS;
}
inline CUresult memcpy_d2d(uint64_t dst, uint64_t src, size_t n,
                           CUstream stream, bool sync) {
  CUresult r = check_vm(src, n, false);
  if (r != CUDA_SUCCESS) return r;
  r = check_vm(dst, n, true);
  if (r != CUDA_SUCCESS) return r;
  ensure_init();
  push_op(stream_operation((size_t)src, (size_t)dst, n, stream));
  if (sync) GPGPU_Context()->synchronize();
  return CUDA_SUCCESS;
}
inline CUresult memset_d(uint64_t dst, const void *pattern, size_t elem,
                         size_t count, CUstream stream, bool sync) {
  size_t n = elem * count;
  CUresult r = check_vm(dst, n, true);
  if (r != CUDA_SUCCESS) return r;
  ensure_init();
  // The stream op references host memory; keep the pattern buffer alive
  // until the copy has executed by synchronizing even for async calls
  // when the buffer is large, and leak small ones into a pool otherwise.
  static std::mutex pool_mutex;
  static std::vector<std::shared_ptr<std::vector<uint8_t>>> pool;
  auto buf = std::make_shared<std::vector<uint8_t>>(n);
  for (size_t i = 0; i < count; i++)
    std::memcpy(buf->data() + i * elem, pattern, elem);
  {
    std::lock_guard<std::mutex> lock(pool_mutex);
    pool.push_back(buf);
    if (pool.size() > 64) pool.erase(pool.begin(), pool.begin() + 32);
  }
  push_op(stream_operation(buf->data(), (size_t)dst, n, stream));
  if (sync) GPGPU_Context()->synchronize();
  return CUDA_SUCCESS;
}
inline CUstream make_stream(unsigned flags, int priority, CUgreenCtx green) {
  ensure_init();
  CUstream s = new CUstream_st();
  GPGPU_Context()->the_gpgpusim->g_stream_manager->add_stream(s);
  std::lock_guard<std::mutex> lock(state().mutex);
  state().streams[s] = StreamInfo{flags, priority, green, false};
  return s;
}
inline std::shared_ptr<HandleEntry> lookup_handle(uint64_t h) {
  std::lock_guard<std::mutex> lock(state().mutex);
  auto it = state().handles.find(h);
  return it == state().handles.end() ? nullptr : it->second;
}
inline uint64_t register_handle(std::shared_ptr<HandleEntry> e) {
  std::lock_guard<std::mutex> lock(state().mutex);
  uint64_t h = state().next_handle++;
  state().handles[h] = std::move(e);
  return h;
}
inline bool valid_location(const CUmemLocation &loc, bool allow_host) {
  switch (loc.type) {
    case CU_MEM_LOCATION_TYPE_DEVICE:
      return loc.id == 0;
    case CU_MEM_LOCATION_TYPE_HOST:
    case CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT:
      return allow_host;
    case CU_MEM_LOCATION_TYPE_HOST_NUMA:
      return allow_host && loc.id >= 0;
    default:
      return false;
  }
}

}  // namespace flash_drv


CUresult CUDAAPI cuGetErrorString(CUresult error, const char **pStr) {
  if (!pStr) return CUDA_ERROR_INVALID_VALUE;
  switch (error) {
    case CUDA_SUCCESS: *pStr = "no error"; break;
    case CUDA_ERROR_INVALID_VALUE: *pStr = "invalid argument"; break;
    case CUDA_ERROR_OUT_OF_MEMORY: *pStr = "out of memory"; break;
    case CUDA_ERROR_NOT_INITIALIZED: *pStr = "initialization error"; break;
    case CUDA_ERROR_INVALID_DEVICE: *pStr = "invalid device ordinal"; break;
    case CUDA_ERROR_INVALID_CONTEXT: *pStr = "invalid device context"; break;
    case CUDA_ERROR_INVALID_HANDLE: *pStr = "invalid resource handle"; break;
    case CUDA_ERROR_NOT_READY: *pStr = "resource not ready"; break;
    case CUDA_ERROR_ILLEGAL_ADDRESS: *pStr = "an illegal memory access was encountered"; break;
    case CUDA_ERROR_NOT_SUPPORTED: *pStr = "operation not supported"; break;
    default: *pStr = "unknown error"; break;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGetErrorName(CUresult error, const char **pStr) {
  if (!pStr) return CUDA_ERROR_INVALID_VALUE;
  switch (error) {
    case CUDA_SUCCESS: *pStr = "CUDA_SUCCESS"; break;
    case CUDA_ERROR_INVALID_VALUE: *pStr = "CUDA_ERROR_INVALID_VALUE"; break;
    case CUDA_ERROR_OUT_OF_MEMORY: *pStr = "CUDA_ERROR_OUT_OF_MEMORY"; break;
    case CUDA_ERROR_NOT_INITIALIZED: *pStr = "CUDA_ERROR_NOT_INITIALIZED"; break;
    case CUDA_ERROR_INVALID_DEVICE: *pStr = "CUDA_ERROR_INVALID_DEVICE"; break;
    case CUDA_ERROR_INVALID_CONTEXT: *pStr = "CUDA_ERROR_INVALID_CONTEXT"; break;
    case CUDA_ERROR_INVALID_HANDLE: *pStr = "CUDA_ERROR_INVALID_HANDLE"; break;
    case CUDA_ERROR_NOT_READY: *pStr = "CUDA_ERROR_NOT_READY"; break;
    case CUDA_ERROR_ILLEGAL_ADDRESS: *pStr = "CUDA_ERROR_ILLEGAL_ADDRESS"; break;
    case CUDA_ERROR_NOT_SUPPORTED: *pStr = "CUDA_ERROR_NOT_SUPPORTED"; break;
    default: *pStr = "CUDA_ERROR_UNKNOWN"; break;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuInit(unsigned int Flags) {
  if (Flags != 0) return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  return CUDA_SUCCESS;
}

extern "C" CUresult CUDAAPI cuTensorMapEncodeTiled(
    CUtensorMap *tensorMap, CUtensorMapDataType tensorDataType,
    cuuint32_t tensorRank, void *globalAddress,
    const cuuint64_t *globalDim, const cuuint64_t *globalStrides,
    const cuuint32_t *boxDim, const cuuint32_t *elementStrides,
    CUtensorMapInterleave interleave, CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2Promotion, CUtensorMapFloatOOBfill oobFill) {

  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }

  // Null pointer checks
  if (!tensorMap || !globalAddress || !globalDim || !globalStrides ||
      !boxDim || !elementStrides)
    return CUDA_ERROR_INVALID_VALUE;

  // tensorRank: must be 1-5
  if (tensorRank < 1 || tensorRank > 5)
    return CUDA_ERROR_INVALID_VALUE;

  // globalAddress: must be 16-byte aligned
  if (reinterpret_cast<uint64_t>(globalAddress) % 16 != 0)
    return CUDA_ERROR_INVALID_VALUE;

  // Per-dimension validation
  for (cuuint32_t i = 0; i < tensorRank; i++) {
    // globalDim: must be non-zero
    if (globalDim[i] == 0)
      return CUDA_ERROR_INVALID_VALUE;
    // boxDim: must be non-zero and <= 256
    if (boxDim[i] == 0 || boxDim[i] > 256)
      return CUDA_ERROR_INVALID_VALUE;
    // elementStrides: must be non-zero and <= 8
    if (elementStrides[i] == 0 || elementStrides[i] > 8)
      return CUDA_ERROR_INVALID_VALUE;
  }

  // globalStrides: must be a multiple of 16 and < 2^40
  for (cuuint32_t i = 0; i < tensorRank - 1; i++) {
    if (globalStrides[i] % 16 != 0)
      return CUDA_ERROR_INVALID_VALUE;
    if (globalStrides[i] >= (1ULL << 40))
      return CUDA_ERROR_INVALID_VALUE;
  }

  // Enum range checks
  if (static_cast<unsigned>(swizzle) > 6) return CUDA_ERROR_INVALID_VALUE;
  if (interleave > CU_TENSOR_MAP_INTERLEAVE_32B)
    return CUDA_ERROR_INVALID_VALUE;

  tensormap_descriptor_t desc;
  memset(&desc, 0, sizeof(desc));

  desc.fields.globalAddress = reinterpret_cast<uint64_t>(globalAddress);
  desc.fields.tensorRank = tensorRank - 1;  // API: 1-based → internal: 0-based

  // Map CUDA API data type enum to internal TMA dtype constants
  switch (tensorDataType) {
    case CU_TENSOR_MAP_DATA_TYPE_UINT8:
      desc.fields.tensorDataType = TMA_DTYPE_U8;
      break;
    case CU_TENSOR_MAP_DATA_TYPE_UINT16:
      desc.fields.tensorDataType = TMA_DTYPE_U16;
      break;
    case CU_TENSOR_MAP_DATA_TYPE_UINT32:
      desc.fields.tensorDataType = TMA_DTYPE_U32;
      break;
    case CU_TENSOR_MAP_DATA_TYPE_INT32:
      desc.fields.tensorDataType = TMA_DTYPE_S32;
      break;
    case CU_TENSOR_MAP_DATA_TYPE_UINT64:
      desc.fields.tensorDataType = TMA_DTYPE_U64;
      break;
    case CU_TENSOR_MAP_DATA_TYPE_INT64:
      desc.fields.tensorDataType = TMA_DTYPE_S64;
      break;
    case CU_TENSOR_MAP_DATA_TYPE_FLOAT16:
      desc.fields.tensorDataType = TMA_DTYPE_F16;
      break;
    case CU_TENSOR_MAP_DATA_TYPE_FLOAT32:
      desc.fields.tensorDataType = TMA_DTYPE_F32;
      break;
    case CU_TENSOR_MAP_DATA_TYPE_FLOAT64:
      desc.fields.tensorDataType = TMA_DTYPE_F64;
      break;
    case CU_TENSOR_MAP_DATA_TYPE_BFLOAT16:
      desc.fields.tensorDataType = TMA_DTYPE_BF16;
      break;
    case CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ:
      desc.fields.tensorDataType = TMA_DTYPE_F32_FTZ;
      break;
    case CU_TENSOR_MAP_DATA_TYPE_TFLOAT32:
      desc.fields.tensorDataType = TMA_DTYPE_TF32;
      break;
    case CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ:
      desc.fields.tensorDataType = TMA_DTYPE_TF32_FTZ;
      break;
    case static_cast<CUtensorMapDataType>(13):
    case static_cast<CUtensorMapDataType>(14):
    case static_cast<CUtensorMapDataType>(15):
      desc.fields.tensorDataType = static_cast<unsigned>(tensorDataType);
      break;
    default:
      printf("WARNING: cuTensorMapEncodeTiled: unsupported tensorDataType %d\n",
             (int)tensorDataType);
      return CUDA_ERROR_INVALID_VALUE;
  }

  const bool packed = desc.fields.tensorDataType >= TMA_DTYPE_16U4_ALIGN8B;
  const bool expanded = desc.fields.tensorDataType >= TMA_DTYPE_16U4_ALIGN16B;
  const unsigned bits = desc.fields.tensorDataType == TMA_DTYPE_16U6_ALIGN16B
                            ? 6
                        : packed ? 4
                                 : 8 * desc.get_element_size();
  if (interleave == CU_TENSOR_MAP_INTERLEAVE_NONE &&
      (boxDim[0] * bits) % 128 != 0)
    return CUDA_ERROR_INVALID_VALUE;
  if (packed) {
    if (interleave != CU_TENSOR_MAP_INTERLEAVE_NONE ||
        oobFill != CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE ||
        globalDim[0] % (expanded ? 128 : 2))
      return CUDA_ERROR_INVALID_VALUE;
    if (expanded) {
      if (reinterpret_cast<uint64_t>(globalAddress) % 32 || boxDim[0] != 128 ||
          (swizzle != 0 && swizzle != 3 && swizzle != 4 &&
           !(desc.fields.tensorDataType == TMA_DTYPE_16U6_ALIGN16B &&
             swizzle == 6)))
        return CUDA_ERROR_INVALID_VALUE;
      for (unsigned i = 0; i + 1 < tensorRank; ++i)
        if (globalStrides[i] % 32) return CUDA_ERROR_INVALID_VALUE;
    }
  }
  for (cuuint32_t i = 0; i < tensorRank; i++) {
    desc.fields.globalDim[i] = static_cast<uint32_t>(globalDim[i]);
    desc.fields.boxDim[i] = boxDim[i];
    desc.fields.elementStrides[i] =
        i == 0 && interleave == CU_TENSOR_MAP_INTERLEAVE_NONE
            ? 1
            : elementStrides[i];
  }
  for (cuuint32_t i = 0; i < tensorRank - 1; i++) {
    desc.fields.globalStrides[i] = globalStrides[i];
  }

  desc.fields.interleave = static_cast<uint32_t>(interleave);
  desc.fields.swizzle = static_cast<uint32_t>(swizzle);
  desc.fields.oobFill = static_cast<uint32_t>(oobFill);

  memcpy(tensorMap, &desc, sizeof(desc));
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDriverGetVersion(int *driverVersion) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cudaError_t e = cudaDriverGetVersion(driverVersion);
  assert(e == cudaSuccess);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGet(CUdevice *device, int ordinal) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!device) return CUDA_ERROR_INVALID_VALUE;
  if (ordinal != 0) return CUDA_ERROR_INVALID_DEVICE;
  flash_drv::ensure_init();
  *device = 0;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetCount(int *count) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cudaError_t e = cudaGetDeviceCount(count);
  assert(e == cudaSuccess);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetName(char *name, int len, CUdevice dev) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  assert(len >= 10);
  strcpy(name, "GPGPU-Sim");
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 3020
CUresult CUDAAPI cuDeviceTotalMem(size_t *bytes, CUdevice dev) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  *bytes = 20000000000;  // dummy value
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 3020 */
#if (CUDART_VERSION > 5000)
CUresult CUDAAPI cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib,
                                      CUdevice dev) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!pi) return CUDA_ERROR_INVALID_VALUE;
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  flash_drv::ensure_init();
  switch ((int)attrib) {
    case 102:  // VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED
    case 103:  // HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED
    case 132:  // MULTICAST_SUPPORTED
      *pi = 1;
      return CUDA_SUCCESS;
    case 104: case 105:  // Win32 handle types
    case 107:            // GENERIC_COMPRESSION_SUPPORTED
    case 110:            // GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED
    case 128:            // HANDLE_TYPE_FABRIC_SUPPORTED
      *pi = 0;
      return CUDA_SUCCESS;
    case 119:  // MEMPOOL_SUPPORTED_HANDLE_TYPES (posix fd)
      *pi = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
      return CUDA_SUCCESS;
    case 126:  // MEM_SYNC_DOMAIN_COUNT
      *pi = 1;
      return CUDA_SUCCESS;
    default:
      break;
  }
  cudaError_t e = cudaDeviceGetAttribute(pi, (cudaDeviceAttr)attrib, dev);
  return e == cudaSuccess ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
#endif
CUresult CUDAAPI cuDeviceGetProperties(CUdevprop *prop, CUdevice dev) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceComputeCapability(int *major, int *minor,
                                           CUdevice dev) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 7000

CUresult CUDAAPI cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev) {
  if (!pctx) return CUDA_ERROR_INVALID_VALUE;
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  flash_drv::ensure_init();
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  flash_drv::state().primary_refcount++;
  *pctx = flash_drv::primary_context();
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevicePrimaryCtxRelease(CUdevice dev) {
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  flash_drv::ensure_init();
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  if (flash_drv::state().primary_refcount > 0)
    flash_drv::state().primary_refcount--;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevicePrimaryCtxSetFlags(CUdevice dev, unsigned int flags) {
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  flash_drv::ensure_init();
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  flash_drv::state().primary_flags = flags;
  flash_drv::state().contexts[flash_drv::primary_context()].flags = flags;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevicePrimaryCtxGetState(CUdevice dev, unsigned int *flags,
                                            int *active) {
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  flash_drv::ensure_init();
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  if (flags) *flags = flash_drv::state().primary_flags;
  if (active) *active = flash_drv::state().primary_refcount > 0 ? 1 : 0;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevicePrimaryCtxReset(CUdevice dev) {
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  flash_drv::ensure_init();
  GPGPU_Context()->synchronize();
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  flash_drv::state().primary_refcount = 0;
  return CUDA_SUCCESS;
}

// Versioned entry points the CUDA headers redirect to.
extern "C" CUresult CUDAAPI cuDevicePrimaryCtxRelease_v2(CUdevice dev) {
  return cuDevicePrimaryCtxRelease(dev);
}
extern "C" CUresult CUDAAPI cuDevicePrimaryCtxReset_v2(CUdevice dev) {
  return cuDevicePrimaryCtxReset(dev);
}
extern "C" CUresult CUDAAPI cuDevicePrimaryCtxSetFlags_v2(CUdevice dev,
                                                          unsigned int flags) {
  return cuDevicePrimaryCtxSetFlags(dev, flags);
}

#endif /* CUDART_VERSION >= 7000 */

#if CUDART_VERSION >= 3020
CUresult CUDAAPI cuCtxCreate(CUcontext *pctx, unsigned int flags,
                             CUdevice dev) {
  if (!pctx) return CUDA_ERROR_INVALID_VALUE;
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  flash_drv::ensure_init();
  CUcontext ctx = new CUctx_st(flash_drv::primary_context()->get_device());
  {
    std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
    flash_drv::state().contexts[ctx].flags = flags;
  }
  flash_drv::ctx_stack().push_back(ctx);
  *pctx = ctx;
  return CUDA_SUCCESS;
}

extern "C" CUresult CUDAAPI cuCtxCreate_v3(CUcontext *pctx, void *paramsArray,
                                           int numParams, unsigned int flags,
                                           CUdevice dev) {
  (void)paramsArray;
  (void)numParams;
  return cuCtxCreate(pctx, flags, dev);
}

extern "C" CUresult CUDAAPI cuCtxCreate_v4(CUcontext *pctx,
                                           void *ctxCreateParams,
                                           unsigned int flags, CUdevice dev) {
  (void)ctxCreateParams;
  return cuCtxCreate(pctx, flags, dev);
}
#endif /* CUDART_VERSION >= 3020 */

#if CUDART_VERSION >= 4000
CUresult CUDAAPI cuCtxDestroy(CUcontext ctx) {
  if (!flash_drv::valid_context(ctx)) return CUDA_ERROR_INVALID_CONTEXT;
  if (ctx == flash_drv::primary_context())
    return CUDA_ERROR_INVALID_CONTEXT;  // primary ctx: use Release/Reset
  auto &stack = flash_drv::ctx_stack();
  stack.erase(std::remove(stack.begin(), stack.end(), ctx), stack.end());
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  auto it = flash_drv::state().contexts.find(ctx);
  if (it != flash_drv::state().contexts.end()) it->second.destroyed = true;
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 4000 */

#if CUDART_VERSION >= 4000
CUresult CUDAAPI cuCtxPushCurrent(CUcontext ctx) {
  if (!flash_drv::valid_context(ctx)) return CUDA_ERROR_INVALID_CONTEXT;
  flash_drv::ctx_stack().push_back(ctx);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxPopCurrent(CUcontext *pctx) {
  auto &stack = flash_drv::ctx_stack();
  if (stack.empty()) return CUDA_ERROR_INVALID_CONTEXT;
  if (pctx) *pctx = stack.back();
  stack.pop_back();
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxSetCurrent(CUcontext ctx) {
  auto &stack = flash_drv::ctx_stack();
  if (!ctx) { stack.clear(); return CUDA_SUCCESS; }
  if (!flash_drv::valid_context(ctx)) return CUDA_ERROR_INVALID_CONTEXT;
  stack.assign(1, ctx);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetCurrent(CUcontext *pctx) {
  if (!pctx) return CUDA_ERROR_INVALID_VALUE;
  auto &stack = flash_drv::ctx_stack();
  *pctx = stack.empty() ? nullptr : stack.back();
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 4000 */

CUresult CUDAAPI cuCtxGetDevice(CUdevice *device) {
  if (!device) return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  *device = 0;
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 7000
CUresult CUDAAPI cuCtxGetFlags(unsigned int *flags) {
  if (!flags) return CUDA_ERROR_INVALID_VALUE;
  CUcontext ctx = flash_drv::current_context();
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  auto it = flash_drv::state().contexts.find(ctx);
  *flags = it == flash_drv::state().contexts.end() ? 0 : it->second.flags;
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 7000 */

CUresult CUDAAPI cuCtxSynchronize(void) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // The driver API has the same device-wide synchronization semantics as the
  // runtime API here.  Generated Triton launchers use cuLaunchKernel followed
  // by cuCtxSynchronize, so returning immediately can let the host tear down
  // a still-running timing simulation.
  GPGPU_Context()->synchronize();
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxSetLimit(CUlimit limit, size_t value) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetLimit(size_t *pvalue, CUlimit limit) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetCacheConfig(CUfunc_cache *pconfig) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxSetCacheConfig(CUfunc_cache config) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 4020
CUresult CUDAAPI cuCtxGetSharedMemConfig(CUsharedconfig *pConfig) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxSetSharedMemConfig(CUsharedconfig config) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif

CUresult CUDAAPI cuCtxGetApiVersion(CUcontext ctx, unsigned int *version) {
  if (!version) return CUDA_ERROR_INVALID_VALUE;
  if (!flash_drv::valid_context(ctx)) return CUDA_ERROR_INVALID_CONTEXT;
  *version = 12080;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetStreamPriorityRange(int *leastPriority,
                                            int *greatestPriority) {
  if (leastPriority) *leastPriority = 0;
  if (greatestPriority) *greatestPriority = -1;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxAttach(CUcontext *pctx, unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxDetach(CUcontext ctx) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuModuleLoad(CUmodule *module, const char *fname) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("cuModuleLoad: fname=%s\n", fname);

  // Get the current context
  gpgpu_context *ctx = GPGPU_Context();
  if (!ctx) {
    printf("ERROR: No active GPGPU context\n");
    return CUDA_ERROR_INVALID_HANDLE;
  }

  CUctx_st *context = GPGPUSim_Context(ctx);

  // Allocate a unique module handle using the same mechanism as
  // cudaRegisterFatBinary
  unsigned module_handle = get_next_fat_bin_handle();
  printf("cuModuleLoad: Allocated module handle %u\n", module_handle);

  if (flash_gpgpu_sim::sass::runtime_functional_requested()) {
    flash_gpgpu_sim::sass::bind_runtime_device(
        module_handle, context->get_device()->get_gpgpu());
    flash_gpgpu_sim::sass::register_runtime_binary(module_handle, fname);
    context->register_sass_module(module_handle, fname);
    *module = (CUmodule)(unsigned long long)module_handle;
    printf("FlashGPU-Sim SASS: registered Driver API module %u from %s "
           "without parsing PTX.\n",
           module_handle, fname);
    return CUDA_SUCCESS;
  }

  const std::string sidecar_ptx = sidecar_ptx_for_module(fname);
  if (!sidecar_ptx.empty()) {
    return load_module_from_ptx_file(module, sidecar_ptx, __my_func__);
  }

  // 1. INIT: Extract code using cuobjdump on first load (handle == 1)
  if (module_handle == 1) {
    printf("cuModuleLoad: Initializing cuobjdump (first load)\n");
    ctx->api->cuobjdumpInit();
  }

  // 2. REGISTER: Map handle → fname in fatbinmap
  ctx->api->cuobjdumpRegisterFatBinary(module_handle, fname, context);

  ctx->api->extract_code_using_cuobjdump(fname);

  // 3. PARSE: Load PTX code into context's symbol table
  ctx->cuobjdumpParseBinary(module_handle);
  printf("cuModuleLoad: Parsed binary for module handle %u\n", module_handle);

  // Return the module handle as CUmodule
  *module = (CUmodule)(unsigned long long)module_handle;

  printf("cuModuleLoad: Successfully loaded module with handle %u\n",
         module_handle);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuModuleLoadData(CUmodule *module, const void *image) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)image;
  return load_module_from_cuda_library_ptx(module, __my_func__);
}

CUresult CUDAAPI cuModuleLoadDataEx(CUmodule *module, const void *image,
                                    unsigned int numOptions,
                                    CUjit_option *options,
                                    void **optionValues) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)image;
  (void)numOptions;
  (void)options;
  (void)optionValues;
  return load_module_from_cuda_library_ptx(module, __my_func__);
}

CUresult CUDAAPI cuModuleLoadFatBinary(CUmodule *module, const void *fatCubin) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuModuleUnload(CUmodule hmod) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod,
                                     const char *name) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("cuModuleGetFunction: hmod=%p, name=%s\n", hmod, name);

  // Get the current context
  gpgpu_context *ctx = GPGPU_Context();
  if (!ctx) {
    printf("ERROR: No active GPGPU context\n");
    return CUDA_ERROR_INVALID_HANDLE;
  }

  CUctx_st *context = GPGPUSim_Context(ctx);

  // Convert module handle to unsigned
  unsigned module_handle = (unsigned)(unsigned long long)hmod;

  if (flash_gpgpu_sim::sass::runtime_functional_requested()) {
    const char *hostFunc =
        context->register_sass_driver_function(module_handle, name);
    if (hostFunc == NULL) {
      printf("ERROR: SASS module handle %u not found\n", module_handle);
      return CUDA_ERROR_INVALID_HANDLE;
    }
    *hfunc = (CUfunction)hostFunc;
    printf("FlashGPU-Sim SASS: registered Driver API kernel '%s' at %p\n",
           name, hostFunc);
    return CUDA_SUCCESS;
  }

  // Look up the symbol table for this module using the public accessor
  symbol_table *symtab = context->get_symbol_table(module_handle);
  if (symtab == NULL) {
    printf("ERROR: Module handle %u not found\n", module_handle);
    return CUDA_ERROR_INVALID_HANDLE;
  }

  // Look up the kernel function by name in the symbol table
  symbol *sym = symtab->lookup(name);
  if (sym == NULL) {
    printf("ERROR: Kernel '%s' not found in module\n", name);
    return CUDA_ERROR_INVALID_HANDLE;
  }

  // Get the function_info from the symbol
  function_info *deviceFunc = sym->get_pc();
  if (deviceFunc == NULL) {
    printf("ERROR: Function info for '%s' is NULL\n", name);
    return CUDA_ERROR_INVALID_HANDLE;
  }

  // Driver modules may contain identically named kernels. Use a distinct
  // opaque handle for every lookup instead of using function_info as the key;
  // the latter aliases when the PTX parser reuses a named function object.
  const char *hostFunc = new char[1];
  context->register_hostFun_function(hostFunc, deviceFunc);

  *hfunc = (CUfunction)hostFunc;

  printf("cuModuleGetFunction: Found kernel '%s' at %p\n", name, hostFunc);
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 3020
CUresult CUDAAPI cuModuleGetGlobal(CUdeviceptr *dptr, size_t *bytes,
                                   CUmodule hmod, const char *name) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 3020 */

CUresult CUDAAPI cuModuleGetTexRef(CUtexref *pTexRef, CUmodule hmod,
                                   const char *name) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuModuleGetSurfRef(CUsurfref *pSurfRef, CUmodule hmod,
                                    const char *name) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 6050

CUresult CUDAAPI cuLinkCreate(unsigned int numOptions, CUjit_option *options,
                              void **optionValues, CUlinkState *stateOut) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // currently do not support options or multiple CUlinkStates
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLinkAddData(CUlinkState state, CUjitInputType type,
                               void *data, size_t size, const char *name,
                               unsigned int numOptions, CUjit_option *options,
                               void **optionValues) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  assert(type == CU_JIT_INPUT_PTX);
  cuda_not_implemented(__my_func__, __LINE__);
  return CUDA_ERROR_UNKNOWN;
}

CUresult CUDAAPI cuLinkAddFile(CUlinkState state, CUjitInputType type,
                               const char *path, unsigned int numOptions,
                               CUjit_option *options, void **optionValues) {
  return cuLinkAddFileInternal(state, type, path, numOptions, options,
                               optionValues);
}
#endif

#if CUDART_VERSION >= 5050

CUresult CUDAAPI cuLinkComplete(CUlinkState state, void **cubinOut,
                                size_t *sizeOut) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // all cuLink* function are implemented to block until completion so nothing
  // to do here
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLinkDestroy(CUlinkState state) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // currently do not support options or multiple CUlinkStates
  return CUDA_SUCCESS;
}

#endif /* CUDART_VERSION >= 5050 */

#if CUDART_VERSION >= 3020
CUresult CUDAAPI cuMemGetInfo(size_t *free, size_t *total) {
  flash_drv::ensure_init();
  const cudaDeviceProp *prop =
      flash_drv::primary_context()->get_device()->get_prop();
  size_t tot = prop ? prop->totalGlobalMem : (size_t)0x80000000;
  size_t used = 0;
  {
    std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
    for (auto &kv : flash_drv::state().allocations) used += kv.second;
  }
  if (total) *total = tot;
  if (free) *free = used < tot ? tot - used : 0;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAlloc(CUdeviceptr *dptr, size_t bytesize) {
  if (!dptr || bytesize == 0) return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  void *p = flash_drv::primary_context()->get_device()->get_gpgpu()->gpu_malloc(bytesize);
  if (!p) return CUDA_ERROR_OUT_OF_MEMORY;
  *dptr = (CUdeviceptr)p;
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  flash_drv::state().allocations[*dptr] = bytesize;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAllocPitch(CUdeviceptr *dptr, size_t *pPitch,
                                 size_t WidthInBytes, size_t Height,
                                 unsigned int ElementSizeBytes) {
  if (!dptr || !pPitch || WidthInBytes == 0 || Height == 0)
    return CUDA_ERROR_INVALID_VALUE;
  (void)ElementSizeBytes;
  size_t pitch = (WidthInBytes + 255) & ~(size_t)255;
  CUresult r = cuMemAlloc(dptr, pitch * Height);
  if (r == CUDA_SUCCESS) *pPitch = pitch;
  return r;
}

CUresult CUDAAPI cuMemFree(CUdeviceptr dptr) {
  if (dptr == 0) return CUDA_SUCCESS;
  // External-memory buffers are freed with cuMemFree per the driver API.
  if (flash_vm::overlaps_reservation(dptr, 1)) {
    size_t size = 0;
    {
      std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
      auto it = flash_drv::state().allocations.find(dptr);
      if (it != flash_drv::state().allocations.end()) {
        size = it->second;
        flash_drv::state().allocations.erase(it);
      }
    }
    if (size) {
      flash_vm::unmap(dptr, size);
      flash_vm::release_reservation(dptr, size);
      return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_VALUE;
  }
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  flash_drv::state().allocations.erase(dptr);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemGetAddressRange(CUdeviceptr *pbase, size_t *psize,
                                      CUdeviceptr dptr) {
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  for (auto &kv : flash_drv::state().allocations) {
    if (dptr >= kv.first && dptr < kv.first + kv.second) {
      if (pbase) *pbase = kv.first;
      if (psize) *psize = kv.second;
      return CUDA_SUCCESS;
    }
  }
  return CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemAllocHost(void **pp, size_t bytesize) {
  if (!pp || bytesize == 0) return CUDA_ERROR_INVALID_VALUE;
  *pp = malloc(bytesize);
  if (!*pp) return CUDA_ERROR_OUT_OF_MEMORY;
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  flash_drv::state().host_allocations[*pp] = bytesize;
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 3020 */

CUresult CUDAAPI cuMemFreeHost(void *p) {
  if (!p) return CUDA_SUCCESS;
  {
    std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
    flash_drv::state().host_allocations.erase(p);
  }
  free(p);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemHostAlloc(void **pp, size_t bytesize,
                                unsigned int Flags) {
  (void)Flags;
  return cuMemAllocHost(pp, bytesize);
}

#if CUDART_VERSION >= 3020
CUresult CUDAAPI cuMemHostGetDevicePointer(CUdeviceptr *pdptr, void *p,
                                           unsigned int Flags) {
  if (!pdptr || !p) return CUDA_ERROR_INVALID_VALUE;
  (void)Flags;
  // Unified addressing in the simulator: host pointer is the device pointer
  // for pinned allocations registered through cuMemHostAlloc.
  *pdptr = (CUdeviceptr)p;
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 3020 */

CUresult CUDAAPI cuMemHostGetFlags(unsigned int *pFlags, void *p) {
  if (!pFlags || !p) return CUDA_ERROR_INVALID_VALUE;
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  if (!flash_drv::state().host_allocations.count(p))
    return CUDA_ERROR_INVALID_VALUE;
  *pFlags = 0;
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 6000

CUresult CUDAAPI cuMemAllocManaged(CUdeviceptr *dptr, size_t bytesize,
                                   unsigned int flags) {
  (void)flags;
  return cuMemAlloc(dptr, bytesize);
}

#endif /* CUDART_VERSION >= 6000 */

#if CUDART_VERSION >= 4010

CUresult CUDAAPI cuDeviceGetByPCIBusId(CUdevice *dev, const char *pciBusId) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetPCIBusId(char *pciBusId, int len, CUdevice dev) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuIpcGetEventHandle(CUipcEventHandle *pHandle, CUevent event) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuIpcOpenEventHandle(CUevent *phEvent,
                                      CUipcEventHandle handle) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuIpcGetMemHandle(CUipcMemHandle *pHandle, CUdeviceptr dptr) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuIpcOpenMemHandle(CUdeviceptr *pdptr, CUipcMemHandle handle,
                                    unsigned int Flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuIpcCloseMemHandle(CUdeviceptr dptr) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

#endif /* CUDART_VERSION >= 4010 */

#if CUDART_VERSION >= 6050
CUresult CUDAAPI cuMemHostRegister(void *p, size_t bytesize,
                                   unsigned int Flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
extern "C" __host__ cudaError_t CUDARTAPI cudaHostRegister(void *ptr, size_t size,
                                      unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return g_last_cudaError = cudaSuccess;
}

extern "C" __host__ cudaError_t cudaProfilerStart() {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return g_last_cudaError = cudaSuccess;
}

extern "C" __host__ cudaError_t cudaProfilerStop() {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return g_last_cudaError = cudaSuccess;
}

#endif
#if CUDART_VERSION >= 4000

CUresult CUDAAPI cuMemHostUnregister(void *p) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemcpy(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount) {
  return flash_drv::memcpy_d2d(dst, src, ByteCount, nullptr, true);
}

CUresult CUDAAPI cuMemcpyPeer(CUdeviceptr dstDevice, CUcontext dstContext,
                              CUdeviceptr srcDevice, CUcontext srcContext,
                              size_t ByteCount) {
  if (!flash_drv::valid_context(dstContext) ||
      !flash_drv::valid_context(srcContext))
    return CUDA_ERROR_INVALID_CONTEXT;
  return flash_drv::memcpy_d2d(dstDevice, srcDevice, ByteCount, nullptr, true);
}

#endif /* CUDART_VERSION >= 4000 */

#if CUDART_VERSION >= 3020
CUresult CUDAAPI cuMemcpyHtoD(CUdeviceptr dstDevice, const void *srcHost,
                              size_t ByteCount) {
  return flash_drv::memcpy_h2d(dstDevice, srcHost, ByteCount, nullptr, true);
}

CUresult CUDAAPI cuMemcpyDtoH(void *dstHost, CUdeviceptr srcDevice,
                              size_t ByteCount) {
  return flash_drv::memcpy_d2h(dstHost, srcDevice, ByteCount, nullptr, true);
}

CUresult CUDAAPI cuMemcpyDtoD(CUdeviceptr dstDevice, CUdeviceptr srcDevice,
                              size_t ByteCount) {
  return flash_drv::memcpy_d2d(dstDevice, srcDevice, ByteCount, nullptr, true);
}

CUresult CUDAAPI cuMemcpyDtoA(CUarray dstArray, size_t dstOffset,
                              CUdeviceptr srcDevice, size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemcpyAtoD(CUdeviceptr dstDevice, CUarray srcArray,
                              size_t srcOffset, size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemcpyHtoA(CUarray dstArray, size_t dstOffset,
                              const void *srcHost, size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemcpyAtoH(void *dstHost, CUarray srcArray, size_t srcOffset,
                              size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemcpyAtoA(CUarray dstArray, size_t dstOffset,
                              CUarray srcArray, size_t srcOffset,
                              size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemcpy2D(const CUDA_MEMCPY2D *pCopy) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemcpy2DUnaligned(const CUDA_MEMCPY2D *pCopy) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemcpy3D(const CUDA_MEMCPY3D *pCopy) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 3020 */

#if CUDART_VERSION >= 4000
CUresult CUDAAPI cuMemcpy3DPeer(const CUDA_MEMCPY3D_PEER *pCopy) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src,
                               size_t ByteCount, CUstream hStream) {
  return flash_drv::memcpy_d2d(dst, src, ByteCount, hStream, false);
}

CUresult CUDAAPI cuMemcpyPeerAsync(CUdeviceptr dstDevice, CUcontext dstContext,
                                   CUdeviceptr srcDevice, CUcontext srcContext,
                                   size_t ByteCount, CUstream hStream) {
  if (!flash_drv::valid_context(dstContext) ||
      !flash_drv::valid_context(srcContext))
    return CUDA_ERROR_INVALID_CONTEXT;
  return flash_drv::memcpy_d2d(dstDevice, srcDevice, ByteCount, hStream, false);
}
#endif /* CUDART_VERSION >= 4000 */

#if CUDART_VERSION >= 3020
CUresult CUDAAPI cuMemcpyHtoDAsync(CUdeviceptr dstDevice, const void *srcHost,
                                   size_t ByteCount, CUstream hStream) {
  return flash_drv::memcpy_h2d(dstDevice, srcHost, ByteCount, hStream, false);
}

CUresult CUDAAPI cuMemcpyDtoHAsync(void *dstHost, CUdeviceptr srcDevice,
                                   size_t ByteCount, CUstream hStream) {
  return flash_drv::memcpy_d2h(dstHost, srcDevice, ByteCount, hStream, false);
}

CUresult CUDAAPI cuMemcpyDtoDAsync(CUdeviceptr dstDevice, CUdeviceptr srcDevice,
                                   size_t ByteCount, CUstream hStream) {
  return flash_drv::memcpy_d2d(dstDevice, srcDevice, ByteCount, hStream, false);
}

CUresult CUDAAPI cuMemcpyHtoAAsync(CUarray dstArray, size_t dstOffset,
                                   const void *srcHost, size_t ByteCount,
                                   CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemcpyAtoHAsync(void *dstHost, CUarray srcArray,
                                   size_t srcOffset, size_t ByteCount,
                                   CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemcpy2DAsync(const CUDA_MEMCPY2D *pCopy, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemcpy3DAsync(const CUDA_MEMCPY3D *pCopy, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 3020 */

#if CUDART_VERSION >= 4000
CUresult CUDAAPI cuMemcpy3DPeerAsync(const CUDA_MEMCPY3D_PEER *pCopy,
                                     CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 4000 */

#if CUDART_VERSION >= 3020
CUresult CUDAAPI cuMemsetD8(CUdeviceptr dstDevice, unsigned char uc, size_t N) {
  return flash_drv::memset_d(dstDevice, &uc, 1, N, nullptr, true);
}

CUresult CUDAAPI cuMemsetD16(CUdeviceptr dstDevice, unsigned short us, size_t N) {
  return flash_drv::memset_d(dstDevice, &us, 2, N, nullptr, true);
}

CUresult CUDAAPI cuMemsetD32(CUdeviceptr dstDevice, unsigned int ui, size_t N) {
  return flash_drv::memset_d(dstDevice, &ui, 4, N, nullptr, true);
}

CUresult CUDAAPI cuMemsetD2D8(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc,
                      size_t Width, size_t Height) {
  for (size_t row = 0; row < Height; row++) {
    CUresult r = flash_drv::memset_d(dstDevice + row * dstPitch, &uc, 1,
                                     Width, nullptr, row + 1 == Height);
    if (r != CUDA_SUCCESS) return r;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemsetD2D16(CUdeviceptr dstDevice, size_t dstPitch, unsigned short us,
                      size_t Width, size_t Height) {
  for (size_t row = 0; row < Height; row++) {
    CUresult r = flash_drv::memset_d(dstDevice + row * dstPitch, &us, 2,
                                     Width, nullptr, row + 1 == Height);
    if (r != CUDA_SUCCESS) return r;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemsetD2D32(CUdeviceptr dstDevice, size_t dstPitch, unsigned int ui,
                      size_t Width, size_t Height) {
  for (size_t row = 0; row < Height; row++) {
    CUresult r = flash_drv::memset_d(dstDevice + row * dstPitch, &ui, 4,
                                     Width, nullptr, row + 1 == Height);
    if (r != CUDA_SUCCESS) return r;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemsetD8Async(CUdeviceptr dstDevice, unsigned char uc, size_t N,
                           CUstream hStream) {
  return flash_drv::memset_d(dstDevice, &uc, 1, N, hStream, false);
}

CUresult CUDAAPI cuMemsetD16Async(CUdeviceptr dstDevice, unsigned short us, size_t N,
                           CUstream hStream) {
  return flash_drv::memset_d(dstDevice, &us, 2, N, hStream, false);
}

CUresult CUDAAPI cuMemsetD32Async(CUdeviceptr dstDevice, unsigned int ui, size_t N,
                           CUstream hStream) {
  return flash_drv::memset_d(dstDevice, &ui, 4, N, hStream, false);
}

CUresult CUDAAPI cuMemsetD2D8Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc,
                           size_t Width, size_t Height, CUstream hStream) {
  for (size_t row = 0; row < Height; row++) {
    CUresult r = flash_drv::memset_d(dstDevice + row * dstPitch, &uc, 1,
                                     Width, hStream, false);
    if (r != CUDA_SUCCESS) return r;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemsetD2D16Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned short us,
                           size_t Width, size_t Height, CUstream hStream) {
  for (size_t row = 0; row < Height; row++) {
    CUresult r = flash_drv::memset_d(dstDevice + row * dstPitch, &us, 2,
                                     Width, hStream, false);
    if (r != CUDA_SUCCESS) return r;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemsetD2D32Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned int ui,
                           size_t Width, size_t Height, CUstream hStream) {
  for (size_t row = 0; row < Height; row++) {
    CUresult r = flash_drv::memset_d(dstDevice + row * dstPitch, &ui, 4,
                                     Width, hStream, false);
    if (r != CUDA_SUCCESS) return r;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuArrayCreate(CUarray *pHandle,
                               const CUDA_ARRAY_DESCRIPTOR *pAllocateArray) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuArrayGetDescriptor(CUDA_ARRAY_DESCRIPTOR *pArrayDescriptor,
                                      CUarray hArray) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 3020 */

CUresult CUDAAPI cuArrayDestroy(CUarray hArray) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 3020
CUresult CUDAAPI cuArray3DCreate(
    CUarray *pHandle, const CUDA_ARRAY3D_DESCRIPTOR *pAllocateArray) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuArray3DGetDescriptor(
    CUDA_ARRAY3D_DESCRIPTOR *pArrayDescriptor, CUarray hArray) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 3020 */

#if CUDART_VERSION >= 5000

CUresult CUDAAPI
cuMipmappedArrayCreate(CUmipmappedArray *pHandle,
                       const CUDA_ARRAY3D_DESCRIPTOR *pMipmappedArrayDesc,
                       unsigned int numMipmapLevels) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMipmappedArrayGetLevel(CUarray *pLevelArray,
                                          CUmipmappedArray hMipmappedArray,
                                          unsigned int level) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMipmappedArrayDestroy(CUmipmappedArray hMipmappedArray) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

#endif /* CUDART_VERSION >= 5000 */

/** @} */ /* END CUDA_MEM */

#if CUDART_VERSION >= 4000
CUresult CUDAAPI cuPointerGetAttribute(void *data,
                                       CUpointer_attribute attribute,
                                       CUdeviceptr ptr) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 4000 */

#if CUDART_VERSION >= 8000
__host__ cudaError_t CUDARTAPI cudaCreateTextureObject(
    cudaTextureObject_t *pTexObject, const cudaResourceDesc *pResDesc,
    const cudaTextureDesc *pTexDesc, const cudaResourceViewDesc *pResViewDesc) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaSuccess;
}

CUresult CUDAAPI cuMemPrefetchAsync(CUdeviceptr devPtr, size_t count,
                                    CUdevice dstDevice, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAdvise(CUdeviceptr devPtr, size_t count,
                             CUmem_advise advice, CUdevice device) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemRangeGetAttribute(void *data, size_t dataSize,
                                        CUmem_range_attribute attribute,
                                        CUdeviceptr devPtr, size_t count) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemRangeGetAttributes(void **data, size_t *dataSizes,
                                         CUmem_range_attribute *attributes,
                                         size_t numAttributes,
                                         CUdeviceptr devPtr, size_t count) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 8000 */

#if CUDART_VERSION >= 6000
CUresult CUDAAPI cuPointerSetAttribute(const void *value,
                                       CUpointer_attribute attribute,
                                       CUdeviceptr ptr) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 6000 */

#if CUDART_VERSION >= 7000
CUresult CUDAAPI cuPointerGetAttributes(unsigned int numAttributes,
                                        CUpointer_attribute *attributes,
                                        void **data, CUdeviceptr ptr) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 7000 */

/** @} */ /* END CUDA_UNIFIED */

CUresult CUDAAPI cuStreamCreate(CUstream *phStream, unsigned int Flags) {
  if (!phStream) return CUDA_ERROR_INVALID_VALUE;
  if (Flags & ~1u) return CUDA_ERROR_INVALID_VALUE;
  *phStream = flash_drv::make_stream(Flags, 0, nullptr);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamCreateWithPriority(CUstream *phStream,
                                            unsigned int flags, int priority) {
  if (!phStream) return CUDA_ERROR_INVALID_VALUE;
  if (flags & ~1u) return CUDA_ERROR_INVALID_VALUE;
  *phStream = flash_drv::make_stream(flags, priority, nullptr);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamGetPriority(CUstream hStream, int *priority) {
  if (!priority) return CUDA_ERROR_INVALID_VALUE;
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  auto it = flash_drv::state().streams.find(hStream);
  *priority = it == flash_drv::state().streams.end() ? 0 : it->second.priority;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamGetFlags(CUstream hStream, unsigned int *flags) {
  if (!flags) return CUDA_ERROR_INVALID_VALUE;
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  auto it = flash_drv::state().streams.find(hStream);
  *flags = it == flash_drv::state().streams.end() ? 0 : it->second.flags;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamWaitEvent(CUstream hStream, CUevent hEvent,
                                   unsigned int Flags) {
  if (!hEvent || Flags != 0) return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  flash_drv::push_op(stream_operation(hStream, hEvent, Flags));
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamAddCallback(CUstream hStream,
                                     CUstreamCallback callback, void *userData,
                                     unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 6000

CUresult CUDAAPI cuStreamAttachMemAsync(CUstream hStream, CUdeviceptr dptr,
                                        size_t length, unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

#endif /* CUDART_VERSION >= 6000 */

CUresult CUDAAPI cuStreamQuery(CUstream hStream) {
  flash_drv::ensure_init();
  if (!hStream) return CUDA_SUCCESS;
  return hStream->empty() ? CUDA_SUCCESS : CUDA_ERROR_NOT_READY;
}

CUresult CUDAAPI cuStreamSynchronize(CUstream hStream) {
  flash_drv::ensure_init();
  if (hStream) hStream->synchronize();
  GPGPU_Context()->synchronize();
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 4000
CUresult CUDAAPI cuStreamDestroy(CUstream hStream) {
  if (!hStream) return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  hStream->synchronize();
  {
    std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
    auto it = flash_drv::state().streams.find(hStream);
    if (it != flash_drv::state().streams.end()) it->second.destroyed = true;
  }
  GPGPU_Context()->the_gpgpusim->g_stream_manager->destroy_stream(hStream);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 4000 */

/** @} */ /* END CUDA_STREAM */

CUresult CUDAAPI cuEventCreate(CUevent *phEvent, unsigned int Flags) {
  if (!phEvent) return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  *phEvent = new CUevent_st((Flags & 1u) != 0);
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  flash_drv::state().events.insert(*phEvent);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuEventRecord(CUevent hEvent, CUstream hStream) {
  if (!hEvent) return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  hEvent->issue();
  flash_drv::push_op(stream_operation(hEvent, hStream));
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuEventQuery(CUevent hEvent) {
  if (!hEvent) return CUDA_ERROR_INVALID_VALUE;
  return hEvent->done() ? CUDA_SUCCESS : CUDA_ERROR_NOT_READY;
}

CUresult CUDAAPI cuEventSynchronize(CUevent hEvent) {
  if (!hEvent) return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  GPGPU_Context()->synchronize();
  while (!hEvent->done()) std::this_thread::yield();
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 4000
CUresult CUDAAPI cuEventDestroy(CUevent hEvent) {
  if (!hEvent) return CUDA_ERROR_INVALID_VALUE;
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  flash_drv::state().events.erase(hEvent);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 4000 */

CUresult CUDAAPI cuEventElapsedTime(float *pMilliseconds, CUevent hStart,
                                    CUevent hEnd) {
  if (!pMilliseconds || !hStart || !hEnd) return CUDA_ERROR_INVALID_VALUE;
  if (!hStart->done() || !hEnd->done()) return CUDA_ERROR_NOT_READY;
  flash_drv::ensure_init();
  *pMilliseconds = (float)((hEnd->sim_cycle() - hStart->sim_cycle()) /
      GPGPU_Context()->the_gpgpusim->g_the_gpu->shader_clock());
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 8000
CUresult CUDAAPI cuStreamWaitValue32(CUstream stream, CUdeviceptr addr,
                                     cuuint32_t value, unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamWriteValue32(CUstream stream, CUdeviceptr addr,
                                      cuuint32_t value, unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamBatchMemOp(CUstream stream, unsigned int count,
                                    CUstreamBatchMemOpParams *paramArray,
                                    unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 8000 */

/** @} */ /* END CUDA_EVENT */

CUresult CUDAAPI cuFuncGetAttribute(int *pi, CUfunction_attribute attrib,
                                    CUfunction hfunc) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  if (pi) *pi = 0;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuKernelGetAttribute(int *pi, CUfunction_attribute attrib,
                                      CUkernel kernel, CUdevice dev) {
  (void)dev;
  return cuFuncGetAttribute(pi, attrib, (CUfunction)kernel);
}

extern "C" CUresult CUDAAPI _cuKernelGetAttribute(
    int *pi, CUfunction_attribute attrib, CUkernel kernel, CUdevice dev) {
  return cuKernelGetAttribute(pi, attrib, kernel, dev);
}

CUresult CUDAAPI cuFuncSetAttribute(CUfunction hfunc,
                                    CUfunction_attribute attrib, int value) {

  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  gpgpu_context *ctx = GPGPU_Context();
  CUctx_st *context = GPGPUSim_Context(ctx);
  const char *hostFun = reinterpret_cast<const char *>(hfunc);
  if (flash_gpgpu_sim::sass::runtime_functional_requested() &&
      context->has_sass_function(hostFun)) {
    const std::string kernel_name = context->get_sass_kernel_name(hostFun);
    if (attrib == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES) {
      if (value < 0) return CUDA_ERROR_INVALID_VALUE;
      const unsigned fatbin_handle =
          context->get_sass_fatbin_handle(hostFun);
      const unsigned kernel_static_smem =
          flash_gpgpu_sim::sass::load_runtime_kernel_resources(
              flash_gpgpu_sim::sass::runtime_sassir_path(
                  kernel_name, fatbin_handle),
              kernel_name)
              .static_shared;
      unsigned static_smem;
      unsigned max_per_block_optin;
      if (!max_dynamic_shared_memory_fits(
              context, kernel_static_smem, (unsigned)value, &static_smem,
              &max_per_block_optin)) {
        printf("FlashGPU-Sim SASS: cuFuncSetAttribute "
               "MAX_DYNAMIC_SHARED_SIZE_BYTES invalid for '%s': "
               "static=%u, dynamic=%u, max_per_block_optin=%u\n",
               kernel_name.c_str(), static_smem, (unsigned)value,
               max_per_block_optin);
        return CUDA_ERROR_INVALID_VALUE;
      }
      context->get_device()->get_gpgpu()->set_kernel_max_dynamic_smem(
          kernel_name, (unsigned)value, static_smem);
      return CUDA_SUCCESS;
    }

    if (attrib == CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT) {
      if (value != CU_SHAREDMEM_CARVEOUT_DEFAULT &&
          (value < 0 || value > 100))
        return CUDA_ERROR_INVALID_VALUE;
      context->get_device()->get_gpgpu()->set_kernel_preferred_shared_carveout(
          kernel_name, value);
      return CUDA_SUCCESS;
    }

    return CUDA_SUCCESS;
  }

  function_info *entry = context->get_kernel(hostFun);
  if (entry == NULL) return CUDA_ERROR_INVALID_HANDLE;

  if (attrib == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES) {
    if (value < 0) return CUDA_ERROR_INVALID_VALUE;
    unsigned static_smem;
    unsigned max_per_block_optin;
    const struct gpgpu_ptx_sim_info *kinfo = entry->get_kernel_info();
    const unsigned kernel_static_smem = kinfo ? kinfo->smem : 0;
    if (!max_dynamic_shared_memory_fits(
            context, kernel_static_smem, (unsigned)value, &static_smem,
            &max_per_block_optin)) {
      printf("GPGPU-Sim PTX: cuFuncSetAttribute "
             "MAX_DYNAMIC_SHARED_SIZE_BYTES invalid for '%s': static=%u, "
             "dynamic=%u, max_per_block_optin=%u\n",
             entry->get_name().c_str(), static_smem, (unsigned)value,
             max_per_block_optin);
      return CUDA_ERROR_INVALID_VALUE;
    }
    context->get_device()->get_gpgpu()->set_kernel_max_dynamic_smem(
        entry->get_name(), (unsigned)value, static_smem);
    printf("GPGPU-Sim PTX: cuFuncSetAttribute "
           "MAX_DYNAMIC_SHARED_SIZE_BYTES for '%s' = %u bytes\n",
           entry->get_name().c_str(), (unsigned)value);
    return CUDA_SUCCESS;
  }

  if (attrib == CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT) {
    if (value != CU_SHAREDMEM_CARVEOUT_DEFAULT &&
        (value < 0 || value > 100)) {
      return CUDA_ERROR_INVALID_VALUE;
    }
    context->get_device()->get_gpgpu()->set_kernel_preferred_shared_carveout(
        entry->get_name(), value);
    printf("GPGPU-Sim PTX: cuFuncSetAttribute "
           "PREFERRED_SHARED_MEMORY_CARVEOUT for '%s' = %d\n",
           entry->get_name().c_str(), value);
    return CUDA_SUCCESS;
  }

  printf("GPGPU-Sim PTX: Execution warning: ignoring call to \"%s "
         "( func=%p, attrib=%d, value=%d )\"\n",
         __my_func__, hfunc, attrib, value);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuFuncSetCacheConfig(CUfunction hfunc, CUfunc_cache config) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 4020
CUresult CUDAAPI cuFuncSetSharedMemConfig(CUfunction hfunc,
                                          CUsharedconfig config) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif

#if CUDART_VERSION >= 4000
CUresult CUDAAPI cuLaunchKernel(CUfunction f, unsigned int gridDimX,
                                unsigned int gridDimY, unsigned int gridDimZ,
                                unsigned int blockDimX, unsigned int blockDimY,
                                unsigned int blockDimZ,
                                unsigned int sharedMemBytes, CUstream hStream,
                                void **kernelParams, void **extra) {
  return cuLaunchKernelInternal(f, gridDimX, gridDimY, gridDimZ, blockDimX,
                                blockDimY, blockDimZ, sharedMemBytes, hStream,
                                kernelParams, extra);
}
#endif /* CUDART_VERSION >= 4000 */

/** @} */ /* END CUDA_EXEC */

CUresult CUDAAPI cuFuncSetBlockShape(CUfunction hfunc, int x, int y, int z) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuFuncSetSharedSize(CUfunction hfunc, unsigned int bytes) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuParamSetSize(CUfunction hfunc, unsigned int numbytes) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuParamSeti(CUfunction hfunc, int offset, unsigned int value) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuParamSetf(CUfunction hfunc, int offset, float value) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuParamSetv(CUfunction hfunc, int offset, void *ptr,
                             unsigned int numbytes) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLaunch(CUfunction f) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLaunchGrid(CUfunction f, int grid_width, int grid_height) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLaunchGridAsync(CUfunction f, int grid_width,
                                   int grid_height, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuParamSetTexRef(CUfunction hfunc, int texunit,
                                  CUtexref hTexRef) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
/** @} */ /* END CUDA_EXEC_DEPRECATED */

#if CUDART_VERSION >= 6050

CUresult CUDAAPI cuOccupancyMaxActiveBlocksPerMultiprocessor(
    int *numBlocks, CUfunction func, int blockSize, size_t dynamicSMemSize) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int *numBlocks, CUfunction func, int blockSize, size_t dynamicSMemSize,
    unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuOccupancyMaxPotentialBlockSize(
    int *minGridSize, int *blockSize, CUfunction func,
    CUoccupancyB2DSize blockSizeToDynamicSMemSize, size_t dynamicSMemSize,
    int blockSizeLimit) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuOccupancyMaxPotentialBlockSizeWithFlags(
    int *minGridSize, int *blockSize, CUfunction func,
    CUoccupancyB2DSize blockSizeToDynamicSMemSize, size_t dynamicSMemSize,
    int blockSizeLimit, unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

/** @} */ /* END CUDA_OCCUPANCY */
#endif    /* CUDART_VERSION >= 6050 */

CUresult CUDAAPI cuTexRefSetArray(CUtexref hTexRef, CUarray hArray,
                                  unsigned int Flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefSetMipmappedArray(CUtexref hTexRef,
                                           CUmipmappedArray hMipmappedArray,
                                           unsigned int Flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 3020
CUresult CUDAAPI cuTexRefSetAddress(size_t *ByteOffset, CUtexref hTexRef,
                                    CUdeviceptr dptr, size_t bytes) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefSetAddress2D(CUtexref hTexRef,
                                      const CUDA_ARRAY_DESCRIPTOR *desc,
                                      CUdeviceptr dptr, size_t Pitch) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 3020 */

CUresult CUDAAPI cuTexRefSetFormat(CUtexref hTexRef, CUarray_format fmt,
                                   int NumPackedComponents) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefSetAddressMode(CUtexref hTexRef, int dim,
                                        CUaddress_mode am) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefSetFilterMode(CUtexref hTexRef, CUfilter_mode fm) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefSetMipmapFilterMode(CUtexref hTexRef,
                                             CUfilter_mode fm) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefSetMipmapLevelBias(CUtexref hTexRef, float bias) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefSetMipmapLevelClamp(CUtexref hTexRef,
                                             float minMipmapLevelClamp,
                                             float maxMipmapLevelClamp) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefSetMaxAnisotropy(CUtexref hTexRef,
                                          unsigned int maxAniso) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefSetBorderColor(CUtexref hTexRef, float *pBorderColor) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefSetFlags(CUtexref hTexRef, unsigned int Flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 3020
CUresult CUDAAPI cuTexRefGetAddress(CUdeviceptr *pdptr, CUtexref hTexRef) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 3020 */

CUresult CUDAAPI cuTexRefGetArray(CUarray *phArray, CUtexref hTexRef) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefGetMipmappedArray(CUmipmappedArray *phMipmappedArray,
                                           CUtexref hTexRef) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefGetAddressMode(CUaddress_mode *pam, CUtexref hTexRef,
                                        int dim) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefGetFilterMode(CUfilter_mode *pfm, CUtexref hTexRef) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefGetFormat(CUarray_format *pFormat, int *pNumChannels,
                                   CUtexref hTexRef) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefGetMipmapFilterMode(CUfilter_mode *pfm,
                                             CUtexref hTexRef) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefGetMipmapLevelBias(float *pbias, CUtexref hTexRef) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefGetMipmapLevelClamp(float *pminMipmapLevelClamp,
                                             float *pmaxMipmapLevelClamp,
                                             CUtexref hTexRef) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefGetMaxAnisotropy(int *pmaxAniso, CUtexref hTexRef) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefGetBorderColor(float *pBorderColor, CUtexref hTexRef) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefGetFlags(unsigned int *pFlags, CUtexref hTexRef) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefCreate(CUtexref *pTexRef) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefDestroy(CUtexref hTexRef) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuSurfRefSetArray(CUsurfref hSurfRef, CUarray hArray,
                                   unsigned int Flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuSurfRefGetArray(CUarray *phArray, CUsurfref hSurfRef) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

/** @} */ /* END CUDA_SURFREF */

#if CUDART_VERSION >= 5000
CUresult CUDAAPI
cuTexObjectCreate(CUtexObject *pTexObject, const CUDA_RESOURCE_DESC *pResDesc,
                  const CUDA_TEXTURE_DESC *pTexDesc,
                  const CUDA_RESOURCE_VIEW_DESC *pResViewDesc) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexObjectDestroy(CUtexObject texObject) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexObjectGetResourceDesc(CUDA_RESOURCE_DESC *pResDesc,
                                            CUtexObject texObject) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexObjectGetTextureDesc(CUDA_TEXTURE_DESC *pTexDesc,
                                           CUtexObject texObject) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexObjectGetResourceViewDesc(
    CUDA_RESOURCE_VIEW_DESC *pResViewDesc, CUtexObject texObject) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

/** @} */ /* END CUDA_TEXOBJECT */

CUresult CUDAAPI cuSurfObjectCreate(CUsurfObject *pSurfObject,
                                    const CUDA_RESOURCE_DESC *pResDesc) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuSurfObjectDestroy(CUsurfObject surfObject) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuSurfObjectGetResourceDesc(CUDA_RESOURCE_DESC *pResDesc,
                                             CUsurfObject surfObject) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

#endif /* CUDART_VERSION >= 5000 */

#if CUDART_VERSION >= 4000
CUresult CUDAAPI cuDeviceCanAccessPeer(int *canAccessPeer, CUdevice dev,
                                       CUdevice peerDev) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetP2PAttribute(int *value,
                                         CUdevice_P2PAttribute attrib,
                                         CUdevice srcDevice,
                                         CUdevice dstDevice) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxEnablePeerAccess(CUcontext peerContext,
                                       unsigned int Flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxDisablePeerAccess(CUcontext peerContext) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

/** @} */ /* END CUDA_PEER_ACCESS */
#endif    /* CUDART_VERSION >= 4000 */

CUresult CUDAAPI cuGraphicsUnregisterResource(CUgraphicsResource resource) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphicsSubResourceGetMappedArray(
    CUarray *pArray, CUgraphicsResource resource, unsigned int arrayIndex,
    unsigned int mipLevel) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 5000

CUresult CUDAAPI cuGraphicsResourceGetMappedMipmappedArray(
    CUmipmappedArray *pMipmappedArray, CUgraphicsResource resource) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

#endif /* CUDART_VERSION >= 5000 */

#if CUDART_VERSION >= 3020
CUresult CUDAAPI cuGraphicsResourceGetMappedPointer(
    CUdeviceptr *pDevPtr, size_t *pSize, CUgraphicsResource resource) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 3020 */

CUresult CUDAAPI cuGraphicsResourceSetMapFlags(CUgraphicsResource resource,
                                               unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphicsMapResources(unsigned int count,
                                        CUgraphicsResource *resources,
                                        CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphicsUnmapResources(unsigned int count,
                                          CUgraphicsResource *resources,
                                          CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

/** @} */ /* END CUDA_GRAPHICS */

CUresult CUDAAPI cuGetExportTable(const void **ppExportTable,
                                  const CUuuid *pExportTableId) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cudaError_t e = cudaGetExportTable(ppExportTable, pExportTableId);
  assert(e == cudaSuccess);
  return CUDA_SUCCESS;
}

#if defined(CUDART_VERSION_INTERNAL) || \
    (CUDART_VERSION >= 4000 && CUDART_VERSION < 6050)
CUresult CUDAAPI cuMemHostRegister(void *p, size_t bytesize,
                                   unsigned int Flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif /* defined(CUDART_VERSION_INTERNAL) || (CUDART_VERSION >= 4000 && \
          CUDART_VERSION < 6050) */

#if defined(CUDART_VERSION_INTERNAL) || \
    (CUDART_VERSION >= 5050 && CUDART_VERSION < 6050)
CUresult CUDAAPI cuLinkCreate(unsigned int numOptions, CUjit_option *options,
                              void **optionValues, CUlinkState *stateOut) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuLinkAddData(CUlinkState state, CUjitInputType type,
                               void *data, size_t size, const char *name,
                               unsigned int numOptions, CUjit_option *options,
                               void **optionValues) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuLinkAddFile(CUlinkState state, CUjitInputType type,
                               const char *path, unsigned int numOptions,
                               CUjit_option *options, void **optionValues) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION_INTERNAL || (CUDART_VERSION >= 5050 && CUDART_VERSION \
          < 6050) */

#if defined(CUDART_VERSION_INTERNAL) || \
    (CUDART_VERSION >= 3020 && CUDART_VERSION < 4010)
CUresult CUDAAPI cuTexRefSetAddress2D_v2(CUtexref hTexRef,
                                         const CUDA_ARRAY_DESCRIPTOR *desc,
                                         CUdeviceptr dptr, size_t Pitch) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION_INTERNAL || (CUDART_VERSION >= 3020 && CUDART_VERSION \
          < 4010) */

#if defined(CUDART_VERSION_INTERNAL) || CUDART_VERSION < 4000
CUresult CUDAAPI cuCtxDestroy(CUcontext ctx) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuCtxPopCurrent(CUcontext *pctx) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuCtxPushCurrent(CUcontext ctx) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamDestroy(CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuEventDestroy(CUevent hEvent) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION_INTERNAL || CUDART_VERSION < 4000 */

#if defined(CUDART_VERSION_INTERNAL)
CUresult CUDAAPI cuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void *srcHost,
                                 size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyDtoH_v2(void *dstHost, CUdeviceptr srcDevice,
                                 size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyDtoD_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice,
                                 size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyDtoA_v2(CUarray dstArray, size_t dstOffset,
                                 CUdeviceptr srcDevice, size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyAtoD_v2(CUdeviceptr dstDevice, CUarray srcArray,
                                 size_t srcOffset, size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyHtoA_v2(CUarray dstArray, size_t dstOffset,
                                 const void *srcHost, size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyAtoH_v2(void *dstHost, CUarray srcArray,
                                 size_t srcOffset, size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyAtoA_v2(CUarray dstArray, size_t dstOffset,
                                 CUarray srcArray, size_t srcOffset,
                                 size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyHtoAAsync_v2(CUarray dstArray, size_t dstOffset,
                                      const void *srcHost, size_t ByteCount,
                                      CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyAtoHAsync_v2(void *dstHost, CUarray srcArray,
                                      size_t srcOffset, size_t ByteCount,
                                      CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpy2D_v2(const CUDA_MEMCPY2D *pCopy) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpy2DUnaligned_v2(const CUDA_MEMCPY2D *pCopy) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpy3D_v2(const CUDA_MEMCPY3D *pCopy) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyHtoDAsync_v2(CUdeviceptr dstDevice,
                                      const void *srcHost, size_t ByteCount,
                                      CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyDtoHAsync_v2(void *dstHost, CUdeviceptr srcDevice,
                                      size_t ByteCount, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyDtoDAsync_v2(CUdeviceptr dstDevice,
                                      CUdeviceptr srcDevice, size_t ByteCount,
                                      CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpy2DAsync_v2(const CUDA_MEMCPY2D *pCopy,
                                    CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpy3DAsync_v2(const CUDA_MEMCPY3D *pCopy,
                                    CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemsetD8_v2(CUdeviceptr dstDevice, unsigned char uc,
                               size_t N) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemsetD16_v2(CUdeviceptr dstDevice, unsigned short us,
                                size_t N) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemsetD32_v2(CUdeviceptr dstDevice, unsigned int ui,
                                size_t N) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemsetD2D8_v2(CUdeviceptr dstDevice, size_t dstPitch,
                                 unsigned char uc, size_t Width,
                                 size_t Height) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemsetD2D16_v2(CUdeviceptr dstDevice, size_t dstPitch,
                                  unsigned short us, size_t Width,
                                  size_t Height) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemsetD2D32_v2(CUdeviceptr dstDevice, size_t dstPitch,
                                  unsigned int ui, size_t Width,
                                  size_t Height) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpy(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src,
                               size_t ByteCount, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyPeer(CUdeviceptr dstDevice, CUcontext dstContext,
                              CUdeviceptr srcDevice, CUcontext srcContext,
                              size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyPeerAsync(CUdeviceptr dstDevice, CUcontext dstContext,
                                   CUdeviceptr srcDevice, CUcontext srcContext,
                                   size_t ByteCount, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpy3DPeer(const CUDA_MEMCPY3D_PEER *pCopy) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpy3DPeerAsync(const CUDA_MEMCPY3D_PEER *pCopy,
                                     CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemsetD8Async(CUdeviceptr dstDevice, unsigned char uc,
                                 size_t N, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemsetD16Async(CUdeviceptr dstDevice, unsigned short us,
                                  size_t N, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemsetD32Async(CUdeviceptr dstDevice, unsigned int ui,
                                  size_t N, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemsetD2D8Async(CUdeviceptr dstDevice, size_t dstPitch,
                                   unsigned char uc, size_t Width,
                                   size_t Height, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemsetD2D16Async(CUdeviceptr dstDevice, size_t dstPitch,
                                    unsigned short us, size_t Width,
                                    size_t Height, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemsetD2D32Async(CUdeviceptr dstDevice, size_t dstPitch,
                                    unsigned int ui, size_t Width,
                                    size_t Height, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamGetPriority(CUstream hStream, int *priority) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamGetFlags(CUstream hStream, unsigned int *flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamWaitEvent(CUstream hStream, CUevent hEvent,
                                   unsigned int Flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamAddCallback(CUstream hStream,
                                     CUstreamCallback callback, void *userData,
                                     unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamAttachMemAsync(CUstream hStream, CUdeviceptr dptr,
                                        size_t length, unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamQuery(CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamSynchronize(CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuEventRecord(CUevent hEvent, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuLaunchKernel(CUfunction f, unsigned int gridDimX,
                                unsigned int gridDimY, unsigned int gridDimZ,
                                unsigned int blockDimX, unsigned int blockDimY,
                                unsigned int blockDimZ,
                                unsigned int sharedMemBytes, CUstream hStream,
                                void **kernelParams, void **extra) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphicsMapResources(unsigned int count,
                                        CUgraphicsResource *resources,
                                        CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphicsUnmapResources(unsigned int count,
                                          CUgraphicsResource *resources,
                                          CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemPrefetchAsync(CUdeviceptr devPtr, size_t count,
                                    CUdevice dstDevice, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamWriteValue32(CUstream stream, CUdeviceptr addr,
                                      cuuint32_t value, unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamWaitValue32(CUstream stream, CUdeviceptr addr,
                                     cuuint32_t value, unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamBatchMemOp(CUstream stream, unsigned int count,
                                    CUstreamBatchMemOpParams *paramArray,
                                    unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif

CUresult cuProfilerInitialize(const char *configFile, const char *outputFile,
                              CUoutput_mode outputMode) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult cuProfilerStart(void) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult cuProfilerStop(void) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

//_ptds

extern "C" CUresult CUDAAPI cuMemcpy_ptds(CUdeviceptr dst, CUdeviceptr src,
                                          size_t ByteCount) {
  return cuMemcpy(dst, src, ByteCount);
}

extern "C" CUresult CUDAAPI cuMemcpyPeer_ptds(CUdeviceptr dstDevice,
                                              CUcontext dstContext,
                                              CUdeviceptr srcDevice,
                                              CUcontext srcContext,
                                              size_t ByteCount) {
  return cuMemcpyPeer(dstDevice, dstContext, srcDevice, srcContext, ByteCount);
}

extern "C" CUresult CUDAAPI cuMemcpyHtoD_v2_ptds(CUdeviceptr dstDevice,
                                                 const void *srcHost,
                                                 size_t ByteCount) {
  return cuMemcpyHtoD(dstDevice, srcHost, ByteCount);
}
extern "C" CUresult CUDAAPI cuMemcpyDtoH_v2_ptds(void *dstHost,
                                                 CUdeviceptr srcDevice,
                                                 size_t ByteCount) {
  return cuMemcpyDtoH(dstHost, srcDevice, ByteCount);
}
extern "C" CUresult CUDAAPI cuMemcpyDtoD_v2_ptds(CUdeviceptr dstDevice,
                                                 CUdeviceptr srcDevice,
                                                 size_t ByteCount) {
  return cuMemcpyDtoD(dstDevice, srcDevice, ByteCount);
}
extern "C" CUresult CUDAAPI
cuMemcpy2DUnaligned_v2_ptds(const CUDA_MEMCPY2D *pCopy) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuMemcpy3D_v2_ptds(const CUDA_MEMCPY3D *pCopy) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI
cuMemcpy3DPeer_ptds(const CUDA_MEMCPY3D_PEER *pCopy) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuMemsetD8_v2_ptds(CUdeviceptr dstDevice,
                                               unsigned char uc,
                                               unsigned int N) {
  return cuMemsetD8(dstDevice, uc, N);
}
extern "C" CUresult CUDAAPI cuMemsetD16_v2_ptds(CUdeviceptr dstDevice,
                                                unsigned short us,
                                                unsigned int N) {
  return cuMemsetD16(dstDevice, us, N);
}
extern "C" CUresult CUDAAPI cuMemsetD32_v2_ptds(CUdeviceptr dstDevice,
                                                unsigned int ui,
                                                unsigned int N) {
  return cuMemsetD32(dstDevice, ui, N);
}
extern "C" CUresult CUDAAPI cuMemsetD2D8_v2_ptds(CUdeviceptr dstDevice,
                                                 unsigned int dstPitch,
                                                 unsigned char uc,
                                                 unsigned int Width,
                                                 unsigned int Height) {
  return cuMemsetD2D8(dstDevice, dstPitch, uc, Width, Height);
}
extern "C" CUresult CUDAAPI cuMemsetD2D16_v2_ptds(CUdeviceptr dstDevice,
                                                  unsigned int dstPitch,
                                                  unsigned short us,
                                                  unsigned int Width,
                                                  unsigned int Height) {
  return cuMemsetD2D16(dstDevice, dstPitch, us, Width, Height);
}
extern "C" CUresult CUDAAPI cuMemsetD2D32_v2_ptds(CUdeviceptr dstDevice,
                                                  unsigned int dstPitch,
                                                  unsigned int ui,
                                                  unsigned int Width,
                                                  unsigned int Height) {
  return cuMemsetD2D32(dstDevice, dstPitch, ui, Width, Height);
}

//_ptsz
extern "C" CUresult CUDAAPI
cuMemcpy3DPeer_ptsz(const CUDA_MEMCPY3D_PEER *pCopy) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

extern "C" CUresult CUDAAPI cuMemcpyAsync_ptsz(CUdeviceptr dst, CUdeviceptr src,
                                               size_t ByteCount,
                                               CUstream hStream) {
  return cuMemcpyAsync(dst, src, ByteCount, hStream);
}

extern "C" CUresult CUDAAPI cuMemcpyPeerAsync_ptsz(
    CUdeviceptr dstDevice, CUcontext dstContext, CUdeviceptr srcDevice,
    CUcontext srcContext, size_t ByteCount, CUstream hStream) {
  return cuMemcpyPeerAsync(dstDevice, dstContext, srcDevice, srcContext, ByteCount, hStream);
}
extern "C" CUresult CUDAAPI cuMemcpyHtoAAsync_v2_ptsz(CUarray dstArray,
                                                      size_t dstOffset,
                                                      const void *srcHost,
                                                      size_t ByteCount,
                                                      CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuMemcpyAtoHAsync_v2_ptsz(void *dstHost,
                                                      CUarray srcArray,
                                                      size_t srcOffset,
                                                      size_t ByteCount,
                                                      CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuMemcpyHtoDAsync_v2_ptsz(CUdeviceptr dstDevice,
                                                      const void *srcHost,
                                                      size_t ByteCount,
                                                      CUstream hStream) {
  return cuMemcpyHtoDAsync(dstDevice, srcHost, ByteCount, hStream);
}
extern "C" CUresult CUDAAPI cuMemcpyDtoHAsync_v2_ptsz(void *dstHost,
                                                      CUdeviceptr srcDevice,
                                                      size_t ByteCount,
                                                      CUstream hStream) {
  return cuMemcpyDtoHAsync(dstHost, srcDevice, ByteCount, hStream);
}
extern "C" CUresult CUDAAPI cuMemcpyDtoDAsync_v2_ptsz(CUdeviceptr dstDevice,
                                                      CUdeviceptr srcDevice,
                                                      size_t ByteCount,
                                                      CUstream hStream) {
  return cuMemcpyDtoDAsync(dstDevice, srcDevice, ByteCount, hStream);
}
extern "C" CUresult CUDAAPI cuMemcpy2DAsync_v2_ptsz(const CUDA_MEMCPY2D *pCopy,
                                                    CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuMemcpy3DAsync_v2_ptsz(const CUDA_MEMCPY3D *pCopy,
                                                    CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI
cuMemcpy3DPeerAsync_ptsz(const CUDA_MEMCPY3D_PEER *pCopy, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

extern "C" CUresult CUDAAPI cuMemsetD8Async_ptsz(CUdeviceptr dstDevice,
                                                 unsigned char uc, size_t N,
                                                 CUstream hStream) {
  return cuMemsetD8Async(dstDevice, uc, N, hStream);
}
extern "C" CUresult CUDAAPI cuMemsetD2D8Async_ptsz(CUdeviceptr dstDevice,
                                                   size_t dstPitch,
                                                   unsigned char uc,
                                                   size_t Width, size_t Height,
                                                   CUstream hStream) {
  return cuMemsetD2D8Async(dstDevice, dstPitch, uc, Width, Height, hStream);
}
extern "C" CUresult CUDAAPI cuLaunchKernel_ptsz(
    CUfunction f, unsigned int gridDimX, unsigned int gridDimY,
    unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY,
    unsigned int blockDimZ, unsigned int sharedMemBytes, CUstream hStream,
    void **kernelParams, void **extra) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuEventRecord_ptsz(CUevent hEvent,
                                               CUstream hStream) {
  return cuEventRecord(hEvent, hStream);
}
extern "C" CUresult CUDAAPI cuStreamWriteValue32_ptsz(CUstream stream,
                                                      CUdeviceptr addr,
                                                      cuuint32_t value,
                                                      unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuStreamWaitValue32_ptsz(CUstream stream,
                                                     CUdeviceptr addr,
                                                     cuuint32_t value,
                                                     unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuStreamBatchMemOp_ptsz(
    CUstream stream, unsigned int count, CUstreamBatchMemOpParams *paramArray,
    unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuStreamGetPriority_ptsz(CUstream hStream,
                                                     int *priority) {
  return cuStreamGetPriority(hStream, priority);
}
extern "C" CUresult CUDAAPI cuStreamGetFlags_ptsz(CUstream hStream,
                                                  unsigned int *flags) {
  return cuStreamGetFlags(hStream, flags);
}

extern "C" CUresult CUDAAPI cuStreamWaitEvent_ptsz(CUstream hStream,
                                                   CUevent hEvent,
                                                   unsigned int Flags) {
  return cuStreamWaitEvent(hStream, hEvent, Flags);
}

extern "C" CUresult CUDAAPI cuStreamAddCallback_ptsz(CUstream hStream,
                                                     CUstreamCallback callback,
                                                     void *userData,
                                                     unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

extern "C" CUresult CUDAAPI cuStreamSynchronize_ptsz(CUstream hStream) {
  return cuStreamSynchronize(hStream);
}

extern "C" CUresult CUDAAPI cuStreamQuery_ptsz(CUstream hStream) {
  return cuStreamQuery(hStream);
}
extern "C" CUresult CUDAAPI cuStreamAttachMemAsync_ptsz(CUstream hStream,
                                                        CUdeviceptr dptr,
                                                        size_t length,
                                                        unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

extern "C" CUresult CUDAAPI cuGraphicsMapResources_ptsz(
    unsigned int count, CUgraphicsResource *resources, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

extern "C" CUresult CUDAAPI cuGraphicsUnmapResources_ptsz(
    unsigned int count, CUgraphicsResource *resources, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

extern "C" CUresult CUDAAPI cuMemPrefetchAsync_ptsz(CUdeviceptr devPtr,
                                                    size_t count,
                                                    CUdevice dstDevice,
                                                    CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

extern "C" {

#define cuda_error_not_impl \
  if (g_debug_execution >= 3) { \
    announce_call(__my_func__); \
  } \
  printf("ERROR: %s is not implemented yet.", __my_func__); \
  abort(); \
  return cudaSuccess;

__host__ cudaError_t CUDARTAPI cudaThreadExchangeStreamCaptureMode(enum cudaStreamCaptureMode *mode) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaDeviceGetDefaultMemPool(cudaMemPool_t *memPool, int device) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaMemPoolGetAttribute(cudaMemPool_t memPool, enum cudaMemPoolAttr attr, void *value ) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaMemPoolSetAttribute(cudaMemPool_t memPool, enum cudaMemPoolAttr attr, void *value ) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaMemPoolSetAccess(cudaMemPool_t memPool, const struct cudaMemAccessDesc *descList, size_t count) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaMemPoolTrimTo(cudaMemPool_t memPool, size_t minBytesToKeep) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaStreamIsCapturing(cudaStream_t stream, enum cudaStreamCaptureStatus *pCaptureStatus) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaMallocAsync(void **devPtr, size_t size, cudaStream_t hStream) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaMemcpyPeerAsync(void *dst, int dstDevice, const void *src, int srcDevice, size_t count, cudaStream_t stream __dv(0)) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaFreeAsync(void *devPtr, cudaStream_t hStream) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaIpcOpenEventHandle(cudaEvent_t *event, cudaIpcEventHandle_t handle) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaIpcGetEventHandle(cudaIpcEventHandle_t *handle, cudaEvent_t event) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaIpcCloseMemHandle(void *devPtr) {
  cuda_error_not_impl;
}

__host__ __cudart_builtin__ cudaError_t CUDARTAPI cudaGetDeviceProperties_v2(struct cudaDeviceProp *prop, int device) {
  return cudaGetDevicePropertiesInternal(prop, device);
}

__host__ cudaError_t CUDARTAPI cudaGraphDebugDotPrint(cudaGraph_t graph, const char *path, unsigned int flags) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaGraphDestroy(cudaGraph_t graph) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaGraphExecDestroy(cudaGraphExec_t graphExec) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaGraphGetNodes(cudaGraph_t graph, cudaGraphNode_t *nodes, size_t *numNodes) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaGraphInstantiate(cudaGraphExec_t *pGraphExec, cudaGraph_t graph, unsigned long long flags __dv(0)) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaGraphInstantiateWithFlags(cudaGraphExec_t *pGraphExec, cudaGraph_t graph, unsigned long long flags __dv(0)) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaGraphNodeGetDependencies(
    cudaGraphNode_t node, cudaGraphNode_t *pDependencies,
    size_t *pNumDependencies) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaUserObjectCreate(
    cudaUserObject_t *object_out, void *ptr, cudaHostFn_t destroy,
    unsigned int initialRefcount, unsigned int flags) {
  cuda_error_not_impl;
}

typedef void (CUDART_CB *cudaStreamCallback_t)(cudaStream_t stream, cudaError_t status, void *userData);

__host__ cudaError_t CUDARTAPI cudaStreamAddCallback(cudaStream_t stream,
        cudaStreamCallback_t callback, void *userData, unsigned int flags) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaStreamBeginCapture(cudaStream_t stream, enum cudaStreamCaptureMode mode) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t *pGraph) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaStreamGetCaptureInfo_v2(cudaStream_t stream, enum cudaStreamCaptureStatus *captureStatus_out, unsigned long long *id_out __dv(0), cudaGraph_t *graph_out __dv(0), const cudaGraphNode_t **dependencies_out __dv(0), size_t *numDependencies_out __dv(0)) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaGetDriverEntryPoint(
    const char *symbol, void **funcPtr, unsigned long long flags,
    enum cudaDriverEntryPointQueryResult *driverStatus = NULL) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }

  (void)flags;
  if (!symbol || !funcPtr) {
    if (driverStatus) {
      *driverStatus = cudaDriverEntryPointSymbolNotFound;
    }
    return cudaErrorInvalidValue;
  }

  if (strcmp(symbol, "cuDeviceGet") == 0 ||
      strcmp(symbol, "cuKernelGetAttribute") == 0) {
    *funcPtr = strcmp(symbol, "cuDeviceGet") == 0
                   ? reinterpret_cast<void *>(&cuDeviceGet)
                   : reinterpret_cast<void *>(&cuKernelGetAttribute);
    if (driverStatus) {
      *driverStatus = cudaDriverEntryPointSuccess;
    }
    return cudaSuccess;
  }

  if (strcmp(symbol, "cuTensorMapEncodeTiled") == 0) {
    *funcPtr = reinterpret_cast<void *>(&cuTensorMapEncodeTiled);
    if (driverStatus) {
      *driverStatus = cudaDriverEntryPointSuccess;
    }
    return cudaSuccess;
  }

  *funcPtr = NULL;
  if (driverStatus) {
    *driverStatus = cudaDriverEntryPointSymbolNotFound;
  }
  return cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGetDriverEntryPointByVersion(
    const char *symbol, void **funcPtr, unsigned int cudaVersion,
    unsigned long long flags,
    enum cudaDriverEntryPointQueryResult *driverStatus = NULL) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }

  if (!symbol || !funcPtr) {
    if (driverStatus) {
      *driverStatus = cudaDriverEntryPointSymbolNotFound;
    }
    return cudaErrorInvalidValue;
  }

  if (strcmp(symbol, "cuTensorMapEncodeTiled") == 0 && cudaVersion < 12000) {
    *funcPtr = NULL;
    if (driverStatus) {
      *driverStatus = cudaDriverEntryPointVersionNotSufficent;
    }
    return cudaSuccess;
  }

  return cudaGetDriverEntryPoint(symbol, funcPtr, flags, driverStatus);
}

__host__ cudaError_t CUDARTAPI cudaHostUnregister(void *ptr) {
  cuda_error_not_impl;
}

__host__ cudaError_t CUDARTAPI cudaLaunchKernelExC(
    const cudaLaunchConfig_t *config, const void *func, void **args) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!config || !func) {
    return g_last_cudaError = cudaErrorInvalidValue;
  }

  gpgpu_context *ctx = GPGPU_Context();
  CUctx_st *context = GPGPUSim_Context(ctx);
  const bool native = flash_gpgpu_sim::sass::runtime_functional_requested();
  function_info *entry =
      native ? nullptr : context->get_kernel((const char *)func);
  if (native ? !context->has_sass_function((const char *)func) : !entry) {
    printf(
        "GPGPU-Sim PTX: ERROR cudaLaunchKernelExC -- no PTX implementation "
        "found for %p\n",
        func);
    return g_last_cudaError = cudaErrorInvalidDeviceFunction;
  }

  dim3 gridDim = config->gridDim;
  dim3 blockDim = config->blockDim;
  size_t sharedMem = config->dynamicSmemBytes;
  cudaStream_t stream = config->stream;

  // Parse launch attributes for cluster dimension (and ignore others with log).
  bool have_cluster_attr = false;
  dim3 cluster_dim(0, 0, 0);
  for (unsigned i = 0; i < config->numAttrs; i++) {
    const cudaLaunchAttribute &attr = config->attrs[i];
    switch (attr.id) {
#if CUDART_VERSION >= 11040
      case cudaLaunchAttributeClusterDimension:
        have_cluster_attr = true;
        cluster_dim.x = attr.val.clusterDim.x;
        cluster_dim.y = attr.val.clusterDim.y;
        cluster_dim.z = attr.val.clusterDim.z;
        break;
      case cudaLaunchAttributeClusterSchedulingPolicyPreference:
        // Stored on function for issuer; no full spread model yet.
        if (entry)
          entry->set_cluster_sched_policy(
              (int)attr.val.clusterSchedulingPolicyPreference);
        break;
      case cudaLaunchAttributePreferredClusterDimension:
        printf(
            "GPGPU-Sim PTX: WARNING cudaLaunchKernelExC: "
            "PreferredClusterDimension not fully modeled; ignoring\n");
        break;
#endif
      case cudaLaunchAttributeIgnore:
        break;
      default:
        // Accept other attrs without error (cooperative, priority, ...).
        break;
    }
  }

  // Fall back to required cluster dims on the function if no launch attr.
  if (!have_cluster_attr && entry && entry->has_explicit_cluster()) {
    have_cluster_attr = true;
    cluster_dim = entry->get_req_cluster_dim();
  }

  // Push config (with optional cluster metadata) then set up args + launch.
  struct CUstream_st *s = (struct CUstream_st *)stream;
  kernel_config kcfg(gridDim, blockDim, sharedMem, s);
  if (have_cluster_attr) {
    kcfg.set_cluster_dim(cluster_dim);
  }
  ctx->api->g_cuda_launch_stack.push_back(kcfg);

  // Use the same ABI packing path as ordinary launches. Strict native mode
  // has no PTX function_info; cluster metadata stays on the pushed frame.
  return cudaLaunchKernelInternal((const char *)func, gridDim, blockDim,
                                  const_cast<const void **>(args), sharedMem,
                                  stream, ctx);
}

__host__ cudaError_t CUDARTAPI _cudaLaunchKernelEx(
    const cudaLaunchConfig_t *config, const void *func, void **args) {
  return cudaLaunchKernelExC(config, func, args);
}

#if CUDART_VERSION >= 11080
// Vendored cuda_api.h has no CUlaunchConfig; match CUDA 12 driver layout.
struct cu_launch_config_compat {
  unsigned int gridDimX, gridDimY, gridDimZ;
  unsigned int blockDimX, blockDimY, blockDimZ;
  unsigned int sharedMemBytes;
  CUstream hStream;
  cudaLaunchAttribute *attrs;
  unsigned int numAttrs;
};

CUresult CUDAAPI cuLaunchKernelEx(const cu_launch_config_compat *config,
                                  CUfunction f, void **kernelParams,
                                  void **extra) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (extra != NULL) {
    printf("GPGPU-Sim CUDA DRIVER API: ERROR: cuLaunchKernelEx extra not "
           "supported.\n");
    abort();
  }
  if (!config || !f) return CUDA_ERROR_INVALID_VALUE;
  cudaLaunchConfig_t rt{};
  rt.gridDim = dim3(config->gridDimX, config->gridDimY, config->gridDimZ);
  rt.blockDim = dim3(config->blockDimX, config->blockDimY, config->blockDimZ);
  rt.dynamicSmemBytes = config->sharedMemBytes;
  rt.stream = (cudaStream_t)config->hStream;
  rt.numAttrs = config->numAttrs;
  rt.attrs = config->attrs;
  cudaError_t e = cudaLaunchKernelExC(&rt, (const void *)f, kernelParams);
  return (e == cudaSuccess) ? CUDA_SUCCESS : CUDA_ERROR_LAUNCH_FAILED;
}

CUresult CUDAAPI cuLaunchKernelEx_ptsz(const cu_launch_config_compat *config,
                                       CUfunction f, void **kernelParams,
                                       void **extra) {
  return cuLaunchKernelEx(config, f, kernelParams, extra);
}
#endif

__host__ cudaError_t CUDARTAPI cudaLaunchHostFunc(cudaStream_t stream, cudaHostFn_t fn, void *userData) {
  cuda_error_not_impl;
}

#undef cuda_error_not_impl

}

#ifdef __linux__
#include <sys/syscall.h>
#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 0x0001U
#endif
static int flash_memfd_create(const char *name, unsigned flags) {
#ifdef SYS_memfd_create
  return (int)syscall(SYS_memfd_create, name, flags);
#else
  (void)name; (void)flags;
  return -1;
#endif
}
#define memfd_create flash_memfd_create
#endif

// ---- Virtual memory management, multicast, external memory/semaphore,
// green contexts -----------------------------------------------------------
// Single-device simulator semantics:
//  * Physical allocations (cuMemCreate) are host-backed buffers; mapping
//    them at several VAs aliases the same bytes (vm_memory.cc), unmap /
//    remap preserves contents, access flags are enforced on host copies
//    (error) and kernel accesses (fault).
//  * Shareable handles: POSIX fd export creates a memfd holding a copy
//    that stays coherent via mmap (the backing is remapped onto the
//    memfd); import mmaps the fd.  Fabric/Win32 handles are not supported
//    (device attributes report them unsupported) and fail closed.
//  * Multicast: one simulated device, so the team is the set of bound
//    allocations.  cuMulticastAddDevice accepts device 0 (repeated adds
//    are accepted up to numDevices so multi-rank setup code runs);
//    binding several allocations at the same mcOffset models the team
//    members.  Stores to a mapped multicast VA broadcast to every bound
//    allocation; loads read the first; multimem PTX reduces across all.
//  * External memory: opaque-fd import mmaps the fd MAP_SHARED, so host
//    and kernel writes are mutually visible.  Win32/D3D12 fail closed.
//  * External semaphores: opaque-fd imports are timeline fences in
//    process; signal/wait honor the fence value, waits block the stream
//    by synchronizing first (documented ordering simplification).
//  * Green contexts: SM partitions are tracked exactly (split counts sum
//    to the device total); streams created in a green context run on the
//    simulated device, cuStreamGetGreenCtx reports the association.  The
//    timing model does not yet restrict CTA placement to the partition.
extern "C" {

CUresult CUDAAPI cuMemGetAllocationGranularity(
    size_t *granularity, const CUmemAllocationProp *prop,
    CUmemAllocationGranularity_flags option) {
  if (!granularity || !prop) return CUDA_ERROR_INVALID_VALUE;
  if (prop->type != CU_MEM_ALLOCATION_TYPE_PINNED)
    return CUDA_ERROR_INVALID_VALUE;
  if (!flash_drv::valid_location(prop->location, true))
    return CUDA_ERROR_INVALID_VALUE;
  if (option == CU_MEM_ALLOC_GRANULARITY_MINIMUM)
    *granularity = flash_drv::kGranularityMin;
  else if (option == CU_MEM_ALLOC_GRANULARITY_RECOMMENDED)
    *granularity = flash_drv::kGranularityRec;
  else
    return CUDA_ERROR_INVALID_VALUE;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAddressReserve(CUdeviceptr *ptr, size_t size,
                                     size_t alignment, CUdeviceptr addr,
                                     unsigned long long flags) {
  if (!ptr || size == 0 || flags != 0) return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  if (alignment == 0) alignment = flash_drv::kGranularityMin;
  uint64_t va = flash_vm::reserve(addr, size, alignment);
  if (!va) return CUDA_ERROR_INVALID_VALUE;
  *ptr = va;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAddressFree(CUdeviceptr ptr, size_t size) {
  if (!ptr || size == 0) return CUDA_ERROR_INVALID_VALUE;
  return flash_vm::release_reservation(ptr, size) ? CUDA_SUCCESS
                                                  : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemCreate(CUmemGenericAllocationHandle *handle, size_t size,
                             const CUmemAllocationProp *prop,
                             unsigned long long flags) {
  if (!handle || !prop || size == 0) return CUDA_ERROR_INVALID_VALUE;
  if (flags != 0) return CUDA_ERROR_INVALID_VALUE;
  if (prop->type != CU_MEM_ALLOCATION_TYPE_PINNED)
    return CUDA_ERROR_INVALID_VALUE;
  if (!flash_drv::valid_location(prop->location, true))
    return CUDA_ERROR_INVALID_VALUE;
  if (prop->requestedHandleTypes &
      ~(unsigned)CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)
    return CUDA_ERROR_NOT_SUPPORTED;
  if (prop->allocFlags.compressionType != CU_MEM_ALLOCATION_COMP_NONE)
    return CUDA_ERROR_NOT_SUPPORTED;
  if (size % flash_drv::kGranularityMin != 0)
    return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  auto e = std::make_shared<flash_drv::HandleEntry>();
  e->backing = flash_vm::make_backing(size);
  e->prop = *prop;
  e->size = size;
  e->handle_types = prop->requestedHandleTypes;
  *handle = flash_drv::register_handle(e);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemRelease(CUmemGenericAllocationHandle handle) {
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  auto it = flash_drv::state().handles.find(handle);
  if (it == flash_drv::state().handles.end()) return CUDA_ERROR_INVALID_HANDLE;
  if (--it->second->refcount == 0) flash_drv::state().handles.erase(it);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemMap(CUdeviceptr ptr, size_t size, size_t offset,
                          CUmemGenericAllocationHandle handle,
                          unsigned long long flags) {
  if (!ptr || size == 0 || flags != 0) return CUDA_ERROR_INVALID_VALUE;
  if (ptr % flash_drv::kGranularityMin != 0 ||
      size % flash_drv::kGranularityMin != 0 ||
      offset % flash_drv::kGranularityMin != 0)
    return CUDA_ERROR_INVALID_VALUE;
  auto e = flash_drv::lookup_handle(handle);
  if (!e) return CUDA_ERROR_INVALID_HANDLE;
  bool ok;
  if (e->mc)
    ok = flash_vm::map_multicast(ptr, size, e->mc, offset,
                                 flash_vm::kAccessNone);
  else
    ok = flash_vm::map_backing(ptr, size, e->backing, offset,
                               flash_vm::kAccessNone);
  return ok ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemUnmap(CUdeviceptr ptr, size_t size) {
  if (!ptr || size == 0) return CUDA_ERROR_INVALID_VALUE;
  return flash_vm::unmap(ptr, size) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemSetAccess(CUdeviceptr ptr, size_t size,
                                const CUmemAccessDesc *desc, size_t count) {
  if (!ptr || size == 0 || !desc || count == 0)
    return CUDA_ERROR_INVALID_VALUE;
  for (size_t i = 0; i < count; i++) {
    if (!flash_drv::valid_location(desc[i].location, true))
      return CUDA_ERROR_INVALID_VALUE;
    if (desc[i].flags != CU_MEM_ACCESS_FLAGS_PROT_NONE &&
        desc[i].flags != CU_MEM_ACCESS_FLAGS_PROT_READ &&
        desc[i].flags != CU_MEM_ACCESS_FLAGS_PROT_READWRITE)
      return CUDA_ERROR_INVALID_VALUE;
  }
  // One simulated device (+host): the strictest requested protection wins
  // only if every descriptor agrees; otherwise apply the device entry,
  // which is what kernel/host copies from this process observe.
  int access = -1;
  for (size_t i = 0; i < count; i++)
    if (desc[i].location.type == CU_MEM_LOCATION_TYPE_DEVICE)
      access = desc[i].flags;
  if (access < 0) access = desc[0].flags;
  return flash_vm::set_access(ptr, size, access) ? CUDA_SUCCESS
                                                 : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemGetAccess(unsigned long long *flags,
                                const CUmemLocation *location,
                                CUdeviceptr ptr) {
  if (!flags || !location) return CUDA_ERROR_INVALID_VALUE;
  if (!flash_drv::valid_location(*location, true))
    return CUDA_ERROR_INVALID_VALUE;
  int access = flash_vm::get_access(ptr);
  if (access < 0) return CUDA_ERROR_INVALID_VALUE;
  *flags = (unsigned long long)access;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemExportToShareableHandle(
    void *shareableHandle, CUmemGenericAllocationHandle handle,
    CUmemAllocationHandleType handleType, unsigned long long flags) {
  if (!shareableHandle || flags != 0) return CUDA_ERROR_INVALID_VALUE;
  auto e = flash_drv::lookup_handle(handle);
  if (!e) return CUDA_ERROR_INVALID_HANDLE;
  if (!(e->handle_types & (unsigned long long)handleType))
    return CUDA_ERROR_INVALID_VALUE;
  if (handleType != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)
    return CUDA_ERROR_NOT_SUPPORTED;
  if (e->mc) return CUDA_ERROR_NOT_SUPPORTED;  // no fd form for a team
#ifdef __linux__
  int fd = memfd_create("flashgpu-vm", MFD_CLOEXEC);
  if (fd < 0) return CUDA_ERROR_OUT_OF_MEMORY;
  if (ftruncate(fd, (off_t)e->size) != 0) {
    close(fd);
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  bool ok = false;
  auto shared = flash_vm::make_mmap_backing(fd, e->size, true, &ok);
  if (!ok) {
    close(fd);
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  {
    std::lock_guard<std::mutex> lock(e->backing->mutex);
    std::memcpy(shared->data, e->backing->data, e->size);
  }
  // Swap the allocation onto the shared mapping so the exporter, the
  // importer and every existing VA mapping stay coherent.  Existing
  // mappings hold the old Backing object; repoint its storage instead.
  {
    std::lock_guard<std::mutex> lock(e->backing->mutex);
    e->backing->data = shared->data;
    e->backing->owner = shared->owner;
  }
  *(int *)shareableHandle = fd;
  return CUDA_SUCCESS;
#else
  return CUDA_ERROR_NOT_SUPPORTED;
#endif
}

CUresult CUDAAPI cuMemImportFromShareableHandle(
    CUmemGenericAllocationHandle *handle, void *osHandle,
    CUmemAllocationHandleType shHandleType) {
  if (!handle || !osHandle) return CUDA_ERROR_INVALID_VALUE;
  if (shHandleType != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)
    return CUDA_ERROR_NOT_SUPPORTED;
  int fd = *(int *)osHandle;
  struct stat st;
  if (fd < 0 || fstat(fd, &st) != 0 || st.st_size <= 0)
    return CUDA_ERROR_INVALID_HANDLE;
  bool ok = false;
  auto backing = flash_vm::make_mmap_backing(fd, (size_t)st.st_size, true, &ok);
  if (!ok) return CUDA_ERROR_INVALID_HANDLE;
  auto e = std::make_shared<flash_drv::HandleEntry>();
  e->backing = backing;
  e->size = (size_t)st.st_size;
  e->prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  e->prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  e->prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  e->prop.location.id = 0;
  e->handle_types = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  *handle = flash_drv::register_handle(e);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemGetAllocationPropertiesFromHandle(
    CUmemAllocationProp *prop, CUmemGenericAllocationHandle handle) {
  if (!prop) return CUDA_ERROR_INVALID_VALUE;
  auto e = flash_drv::lookup_handle(handle);
  if (!e) return CUDA_ERROR_INVALID_HANDLE;
  *prop = e->prop;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemRetainAllocationHandle(
    CUmemGenericAllocationHandle *handle, void *addr) {
  if (!handle || !addr) return CUDA_ERROR_INVALID_VALUE;
  std::shared_ptr<flash_vm::MulticastState> mc;
  auto backing = flash_vm::backing_at((uint64_t)addr, nullptr, &mc);
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  for (auto &kv : flash_drv::state().handles) {
    if ((backing && kv.second->backing == backing) ||
        (mc && kv.second->mc == mc)) {
      kv.second->refcount++;
      *handle = kv.first;
      return CUDA_SUCCESS;
    }
  }
  return CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemGetHandleForAddressRange(void *handle, CUdeviceptr dptr,
                                               size_t size,
                                               CUmemRangeHandleType handleType,
                                               unsigned long long flags) {
  (void)handle; (void)dptr; (void)size; (void)flags;
  if (handleType != CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD)
    return CUDA_ERROR_INVALID_VALUE;
  return CUDA_ERROR_NOT_SUPPORTED;  // no dma-buf exporter in the simulator
}

// ---- Multicast ------------------------------------------------------------

CUresult CUDAAPI cuMulticastGetGranularity(
    size_t *granularity, const CUmulticastObjectProp *prop,
    CUmulticastGranularity_flags option) {
  if (!granularity || !prop) return CUDA_ERROR_INVALID_VALUE;
  if (option == CU_MULTICAST_GRANULARITY_MINIMUM)
    *granularity = flash_drv::kGranularityMin;
  else if (option == CU_MULTICAST_GRANULARITY_RECOMMENDED)
    *granularity = flash_drv::kGranularityRec;
  else
    return CUDA_ERROR_INVALID_VALUE;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMulticastCreate(CUmemGenericAllocationHandle *mcHandle,
                                   const CUmulticastObjectProp *prop) {
  if (!mcHandle || !prop) return CUDA_ERROR_INVALID_VALUE;
  if (prop->numDevices == 0 || prop->size == 0 || prop->flags != 0)
    return CUDA_ERROR_INVALID_VALUE;
  if (prop->size % flash_drv::kGranularityMin != 0)
    return CUDA_ERROR_INVALID_VALUE;
  if (prop->handleTypes &
      ~(unsigned long long)CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)
    return CUDA_ERROR_NOT_SUPPORTED;
  flash_drv::ensure_init();
  auto e = std::make_shared<flash_drv::HandleEntry>();
  e->mc = std::make_shared<flash_vm::MulticastState>();
  e->mc->size = prop->size;
  e->mc->num_devices = prop->numDevices;
  e->size = prop->size;
  e->handle_types = prop->handleTypes;
  e->prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  e->prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  e->prop.location.id = 0;
  *mcHandle = flash_drv::register_handle(e);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMulticastAddDevice(CUmemGenericAllocationHandle mcHandle,
                                      CUdevice dev) {
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  auto e = flash_drv::lookup_handle(mcHandle);
  if (!e || !e->mc) return CUDA_ERROR_INVALID_HANDLE;
  std::lock_guard<std::mutex> lock(e->mc->mutex);
  if (e->mc->devices.size() >= e->mc->num_devices)
    return CUDA_ERROR_INVALID_VALUE;
  e->mc->devices.push_back(dev);
  return CUDA_SUCCESS;
}

static CUresult multicast_bind(CUmemGenericAllocationHandle mcHandle, int dev,
                        size_t mcOffset, std::shared_ptr<flash_vm::Backing> b,
                        size_t memOffset, size_t size,
                        unsigned long long flags) {
  if (flags != 0 || size == 0) return CUDA_ERROR_INVALID_VALUE;
  if (mcOffset % flash_drv::kGranularityMin != 0 ||
      size % flash_drv::kGranularityMin != 0 ||
      memOffset % flash_drv::kGranularityMin != 0)
    return CUDA_ERROR_INVALID_VALUE;
  auto e = flash_drv::lookup_handle(mcHandle);
  if (!e || !e->mc) return CUDA_ERROR_INVALID_HANDLE;
  if (!b || memOffset + size > b->size) return CUDA_ERROR_INVALID_VALUE;
  std::lock_guard<std::mutex> lock(e->mc->mutex);
  if (e->mc->devices.empty()) return CUDA_ERROR_INVALID_VALUE;
  if (mcOffset + size > e->mc->size) return CUDA_ERROR_INVALID_VALUE;
  flash_vm::MulticastBinding binding;
  binding.mc_offset = mcOffset;
  binding.size = size;
  binding.device = dev;
  binding.backing = std::move(b);
  binding.backing_offset = memOffset;
  e->mc->bindings.push_back(std::move(binding));
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMulticastBindMem(CUmemGenericAllocationHandle mcHandle,
                                    size_t mcOffset,
                                    CUmemGenericAllocationHandle memHandle,
                                    size_t memOffset, size_t size,
                                    unsigned long long flags) {
  auto mem = flash_drv::lookup_handle(memHandle);
  if (!mem || !mem->backing) return CUDA_ERROR_INVALID_HANDLE;
  return multicast_bind(mcHandle, 0, mcOffset, mem->backing, memOffset, size,
                        flags);
}

CUresult CUDAAPI cuMulticastBindMem_v2(CUmemGenericAllocationHandle mcHandle,
                                       CUdevice dev, size_t mcOffset,
                                       CUmemGenericAllocationHandle memHandle,
                                       size_t memOffset, size_t size,
                                       unsigned long long flags) {
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  return cuMulticastBindMem(mcHandle, mcOffset, memHandle, memOffset, size,
                            flags);
}

CUresult CUDAAPI cuMulticastBindAddr(CUmemGenericAllocationHandle mcHandle,
                                     size_t mcOffset, CUdeviceptr memptr,
                                     size_t size, unsigned long long flags) {
  auto backing = flash_vm::backing_at(memptr, nullptr, nullptr);
  size_t offset = 0;
  if (backing) flash_vm::backing_at(memptr, &offset, nullptr);
  if (!backing) {
    // Ordinary cuMemAlloc memory: snapshot it into a backing and alias
    // the VA onto it so multicast writes are visible at memptr.
    if (!flash_vm::reserve(memptr, size, flash_drv::kGranularityMin))
      return CUDA_ERROR_INVALID_VALUE;
    backing = flash_vm::make_backing(size);
    if (!flash_vm::map_backing(memptr, size, backing, 0,
                               flash_vm::kAccessReadWrite)) {
      flash_vm::release_reservation(memptr, size);
      return CUDA_ERROR_INVALID_VALUE;
    }
    offset = 0;
  }
  return multicast_bind(mcHandle, 0, mcOffset, backing, offset, size, flags);
}

CUresult CUDAAPI cuMulticastBindAddr_v2(CUmemGenericAllocationHandle mcHandle,
                                        CUdevice dev, size_t mcOffset,
                                        CUdeviceptr memptr, size_t size,
                                        unsigned long long flags) {
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  return cuMulticastBindAddr(mcHandle, mcOffset, memptr, size, flags);
}

CUresult CUDAAPI cuMulticastUnbind(CUmemGenericAllocationHandle mcHandle,
                                   CUdevice dev, size_t mcOffset, size_t size) {
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  auto e = flash_drv::lookup_handle(mcHandle);
  if (!e || !e->mc) return CUDA_ERROR_INVALID_HANDLE;
  std::lock_guard<std::mutex> lock(e->mc->mutex);
  auto &v = e->mc->bindings;
  auto it = std::find_if(v.begin(), v.end(), [&](const auto &b) {
    return b.mc_offset == mcOffset && b.size == size;
  });
  if (it == v.end()) return CUDA_ERROR_INVALID_VALUE;
  v.erase(it);
  return CUDA_SUCCESS;
}

// ---- External memory ------------------------------------------------------

CUresult CUDAAPI cuImportExternalMemory(
    CUexternalMemory *extMem_out,
    const CUDA_EXTERNAL_MEMORY_HANDLE_DESC *memHandleDesc) {
  if (!extMem_out || !memHandleDesc) return CUDA_ERROR_INVALID_VALUE;
  if (memHandleDesc->flags & ~CUDA_EXTERNAL_MEMORY_DEDICATED)
    return CUDA_ERROR_INVALID_VALUE;
  if (memHandleDesc->type != CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD)
    return CUDA_ERROR_NOT_SUPPORTED;
  int fd = memHandleDesc->handle.fd;
  size_t size = (size_t)memHandleDesc->size;
  if (fd < 0 || size == 0) return CUDA_ERROR_INVALID_HANDLE;
  struct stat st;
  if (fstat(fd, &st) != 0) return CUDA_ERROR_INVALID_HANDLE;
  if (S_ISREG(st.st_mode) && (size_t)st.st_size < size)
    return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  bool ok = false;
  auto backing = flash_vm::make_mmap_backing(fd, size, true, &ok);
  if (!ok) return CUDA_ERROR_INVALID_HANDLE;
  auto *ext = new CUextMemory_st();
  ext->backing = backing;
  ext->size = size;
  ext->fd = dup(fd);
  *extMem_out = ext;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuExternalMemoryGetMappedBuffer(
    CUdeviceptr *devPtr, CUexternalMemory extMem,
    const CUDA_EXTERNAL_MEMORY_BUFFER_DESC *bufferDesc) {
  if (!devPtr || !extMem || extMem->destroyed || !bufferDesc)
    return CUDA_ERROR_INVALID_VALUE;
  if (bufferDesc->flags != 0) return CUDA_ERROR_INVALID_VALUE;
  size_t offset = (size_t)bufferDesc->offset;
  size_t size = (size_t)bufferDesc->size;
  if (size == 0 || offset + size > extMem->size)
    return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  size_t rounded = (size + flash_drv::kGranularityMin - 1) &
                   ~(flash_drv::kGranularityMin - 1);
  uint64_t va = flash_vm::reserve(0, rounded, flash_drv::kGranularityMin);
  if (!va) return CUDA_ERROR_OUT_OF_MEMORY;
  if (!flash_vm::map_backing(va, rounded, extMem->backing, offset,
                             flash_vm::kAccessReadWrite)) {
    flash_vm::release_reservation(va, rounded);
    return CUDA_ERROR_INVALID_VALUE;
  }
  extMem->buffers.push_back({va, rounded});
  {
    std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
    flash_drv::state().allocations[va] = rounded;
  }
  *devPtr = va;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuExternalMemoryGetMappedMipmappedArray(
    CUmipmappedArray *mipmap, CUexternalMemory extMem,
    const CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC *mipmapDesc) {
  if (!mipmap || !extMem || extMem->destroyed || !mipmapDesc)
    return CUDA_ERROR_INVALID_VALUE;
  if (mipmapDesc->numLevels == 0) return CUDA_ERROR_INVALID_VALUE;
  // The simulator's texture path does not sample mipmapped arrays; hand
  // back a descriptor-carrying handle whose level arrays alias the
  // imported backing so descriptor queries and destruction work.
  struct Mipmapped {
    CUDA_ARRAY3D_DESCRIPTOR desc;
    unsigned levels;
    CUexternalMemory ext;
    size_t offset;
  };
  auto *mm = new Mipmapped{mipmapDesc->arrayDesc, mipmapDesc->numLevels,
                           extMem, (size_t)mipmapDesc->offset};
  *mipmap = (CUmipmappedArray)mm;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDestroyExternalMemory(CUexternalMemory extMem) {
  if (!extMem || extMem->destroyed) return CUDA_ERROR_INVALID_HANDLE;
  extMem->destroyed = true;
  for (auto &b : extMem->buffers) {
    flash_vm::unmap(b.first, b.second);
    flash_vm::release_reservation(b.first, b.second);
    std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
    flash_drv::state().allocations.erase(b.first);
  }
  extMem->buffers.clear();
  if (extMem->fd >= 0) close(extMem->fd);
  extMem->fd = -1;
  return CUDA_SUCCESS;
}

// ---- External semaphores --------------------------------------------------

CUresult CUDAAPI cuImportExternalSemaphore(
    CUexternalSemaphore *extSem_out,
    const CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC *semHandleDesc) {
  if (!extSem_out || !semHandleDesc) return CUDA_ERROR_INVALID_VALUE;
  if (semHandleDesc->flags != 0) return CUDA_ERROR_INVALID_VALUE;
  if (semHandleDesc->type != CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD)
    return CUDA_ERROR_NOT_SUPPORTED;
  int fd = semHandleDesc->handle.fd;
  if (fd < 0 || fcntl(fd, F_GETFD) < 0) return CUDA_ERROR_INVALID_HANDLE;
  flash_drv::ensure_init();
  auto *sem = new CUextSemaphore_st();
  sem->fd = dup(fd);
  *extSem_out = sem;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuSignalExternalSemaphoresAsync(
    const CUexternalSemaphore *extSemArray,
    const CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS *paramsArray,
    unsigned int numExtSems, CUstream stream) {
  if (!extSemArray || !paramsArray || numExtSems == 0)
    return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  if (stream) stream->synchronize();
  GPGPU_Context()->synchronize();
  for (unsigned i = 0; i < numExtSems; i++) {
    CUexternalSemaphore sem = extSemArray[i];
    if (!sem || sem->destroyed) return CUDA_ERROR_INVALID_HANDLE;
    if (paramsArray[i].flags != 0) return CUDA_ERROR_INVALID_VALUE;
    std::lock_guard<std::mutex> lock(sem->mutex);
    sem->value = std::max<uint64_t>(sem->value, paramsArray[i].params.fence.value);
    sem->cv.notify_all();
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuWaitExternalSemaphoresAsync(
    const CUexternalSemaphore *extSemArray,
    const CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS *paramsArray,
    unsigned int numExtSems, CUstream stream) {
  if (!extSemArray || !paramsArray || numExtSems == 0)
    return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  (void)stream;
  for (unsigned i = 0; i < numExtSems; i++) {
    CUexternalSemaphore sem = extSemArray[i];
    if (!sem || sem->destroyed) return CUDA_ERROR_INVALID_HANDLE;
    if (paramsArray[i].flags != 0) return CUDA_ERROR_INVALID_VALUE;
    uint64_t want = paramsArray[i].params.fence.value;
    std::unique_lock<std::mutex> lock(sem->mutex);
    sem->cv.wait(lock, [&] { return sem->value >= want || sem->destroyed; });
    if (sem->destroyed && sem->value < want) return CUDA_ERROR_INVALID_HANDLE;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDestroyExternalSemaphore(CUexternalSemaphore extSem) {
  if (!extSem || extSem->destroyed) return CUDA_ERROR_INVALID_HANDLE;
  {
    std::lock_guard<std::mutex> lock(extSem->mutex);
    extSem->destroyed = true;
  }
  extSem->cv.notify_all();
  if (extSem->fd >= 0) close(extSem->fd);
  extSem->fd = -1;
  return CUDA_SUCCESS;
}

// ---- Green contexts -------------------------------------------------------

static void fill_sm_resource(CUdevResource *resource, unsigned sm_count) {
  std::memset(resource, 0, sizeof(*resource));
  resource->type = CU_DEV_RESOURCE_TYPE_SM;
  resource->sm.smCount = sm_count;
}
CUresult CUDAAPI cuDeviceGetDevResource(CUdevice device,
                                        CUdevResource *resource,
                                        CUdevResourceType type) {
  if (!resource) return CUDA_ERROR_INVALID_VALUE;
  if (device != 0) return CUDA_ERROR_INVALID_DEVICE;
  if (type != CU_DEV_RESOURCE_TYPE_SM) return CUDA_ERROR_INVALID_VALUE;
  fill_sm_resource(resource, flash_drv::sm_count());
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetDevResource(CUcontext hCtx, CUdevResource *resource,
                                     CUdevResourceType type) {
  if (!resource) return CUDA_ERROR_INVALID_VALUE;
  if (type != CU_DEV_RESOURCE_TYPE_SM) return CUDA_ERROR_INVALID_VALUE;
  if (!flash_drv::valid_context(hCtx)) return CUDA_ERROR_INVALID_CONTEXT;
  unsigned count = flash_drv::sm_count();
  {
    std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
    auto it = flash_drv::state().contexts.find(hCtx);
    if (it != flash_drv::state().contexts.end() && it->second.green)
      count = it->second.green->sm_count;
  }
  fill_sm_resource(resource, count);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGreenCtxGetDevResource(CUgreenCtx hCtx,
                                          CUdevResource *resource,
                                          CUdevResourceType type) {
  if (!resource) return CUDA_ERROR_INVALID_VALUE;
  if (type != CU_DEV_RESOURCE_TYPE_SM) return CUDA_ERROR_INVALID_VALUE;
  if (!hCtx || hCtx->destroyed) return CUDA_ERROR_INVALID_HANDLE;
  fill_sm_resource(resource, hCtx->sm_count);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevSmResourceSplitByCount(CUdevResource *result,
                                             unsigned int *nbGroups,
                                             const CUdevResource *input,
                                             CUdevResource *remaining,
                                             unsigned int flags,
                                             unsigned int minCount) {
  if (!nbGroups || !input) return CUDA_ERROR_INVALID_VALUE;
  if (input->type != CU_DEV_RESOURCE_TYPE_SM) return CUDA_ERROR_INVALID_VALUE;
  if (flags & ~(unsigned)(CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING |
                          CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE))
    return CUDA_ERROR_INVALID_VALUE;
  unsigned total = input->sm.smCount;
  if (minCount == 0 || minCount > total) return CUDA_ERROR_INVALID_VALUE;
  unsigned groups = total / minCount;
  if (!result) {  // query mode
    *nbGroups = groups;
    return CUDA_SUCCESS;
  }
  if (*nbGroups == 0) return CUDA_ERROR_INVALID_VALUE;
  unsigned n = std::min(*nbGroups, groups);
  unsigned used = 0;
  for (unsigned i = 0; i < n; i++) {
    // Last group absorbs the remainder so counts sum to the input.
    unsigned count = (i + 1 == n) ? (total - used) : minCount;
    fill_sm_resource(&result[i], count);
    used += count;
  }
  *nbGroups = n;
  if (remaining) fill_sm_resource(remaining, total - used);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevResourceGenerateDesc(CUdevResourceDesc *phDesc,
                                           CUdevResource *resources,
                                           unsigned int nbResources) {
  if (!phDesc || !resources || nbResources == 0)
    return CUDA_ERROR_INVALID_VALUE;
  unsigned total = 0;
  for (unsigned i = 0; i < nbResources; i++) {
    if (resources[i].type != CU_DEV_RESOURCE_TYPE_SM)
      return CUDA_ERROR_INVALID_VALUE;
    total += resources[i].sm.smCount;
  }
  if (total == 0 || total > flash_drv::sm_count())
    return CUDA_ERROR_INVALID_VALUE;
  auto *desc = new CUdevResourceDesc_st();
  desc->sm_count = total;
  *phDesc = desc;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGreenCtxCreate(CUgreenCtx *phCtx, CUdevResourceDesc desc,
                                  CUdevice dev, unsigned int flags) {
  if (!phCtx || !desc) return CUDA_ERROR_INVALID_VALUE;
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  if (flags & ~(unsigned)CU_GREEN_CTX_DEFAULT_STREAM)
    return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  auto *green = new CUgreenCtx_st();
  green->device = dev;
  green->sm_count = desc->sm_count;
  green->flags = flags;
  green->context = new CUctx_st(flash_drv::primary_context()->get_device());
  {
    std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
    flash_drv::state().contexts[green->context].green = green;
    flash_drv::state().primary_refcount++;  // retained until destroy
  }
  if (flags & CU_GREEN_CTX_DEFAULT_STREAM)
    green->default_stream = flash_drv::make_stream(0, 0, green);
  *phCtx = green;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGreenCtxDestroy(CUgreenCtx hCtx) {
  if (!hCtx || hCtx->destroyed) return CUDA_ERROR_INVALID_HANDLE;
  hCtx->destroyed = true;
  auto &stack = flash_drv::ctx_stack();
  stack.erase(std::remove(stack.begin(), stack.end(), hCtx->context),
              stack.end());
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  auto it = flash_drv::state().contexts.find(hCtx->context);
  if (it != flash_drv::state().contexts.end()) it->second.destroyed = true;
  if (flash_drv::state().primary_refcount > 0)
    flash_drv::state().primary_refcount--;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxFromGreenCtx(CUcontext *pContext, CUgreenCtx hCtx) {
  if (!pContext) return CUDA_ERROR_INVALID_VALUE;
  if (!hCtx || hCtx->destroyed) return CUDA_ERROR_INVALID_HANDLE;
  *pContext = hCtx->context;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGreenCtxStreamCreate(CUstream *phStream, CUgreenCtx greenCtx,
                                        unsigned int flags, int priority) {
  if (!phStream) return CUDA_ERROR_INVALID_VALUE;
  if (!greenCtx || greenCtx->destroyed) return CUDA_ERROR_INVALID_HANDLE;
  if (flags & ~1u) return CUDA_ERROR_INVALID_VALUE;
  *phStream = flash_drv::make_stream(flags, priority, greenCtx);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamGetGreenCtx(CUstream hStream, CUgreenCtx *phCtx) {
  if (!phCtx) return CUDA_ERROR_INVALID_VALUE;
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  auto it = flash_drv::state().streams.find(hStream);
  *phCtx = it == flash_drv::state().streams.end() ? nullptr : it->second.green;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGreenCtxRecordEvent(CUgreenCtx hCtx, CUevent hEvent) {
  if (!hCtx || hCtx->destroyed) return CUDA_ERROR_INVALID_HANDLE;
  return cuEventRecord(hEvent, hCtx->default_stream);
}

CUresult CUDAAPI cuGreenCtxWaitEvent(CUgreenCtx hCtx, CUevent hEvent) {
  if (!hCtx || hCtx->destroyed) return CUDA_ERROR_INVALID_HANDLE;
  return cuStreamWaitEvent(hCtx->default_stream, hEvent, 0);
}

}  // extern "C"
