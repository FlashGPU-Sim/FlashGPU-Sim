// Copyright (c) 2009-2021, Tor M. Aamodt, Wilson W.L. Fung, George L. Yuan,
// Ali Bakhoda, Andrew Turner, Ivan Sham, Vijay Kandiah, Nikos Hardavellas,
// Mahmoud Khairy, Junrui Pan, Timothy G. Rogers
// The University of British Columbia, Northwestern University, Purdue
// University All rights reserved.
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

#include "flash/cta_dispatch_budget.h"
#include "gpu-sim.h"

#include <algorithm>
#include "flash/panic.h"
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include "zlib.h"

#include "dram.h"
#include "dsm_endpoint.h"
#include "mem_fetch.h"
#include "shader.h"
#include "shader_trace.h"

#include <time.h>
#include "addrdec.h"
#include "delayqueue.h"
#include "dram.h"
#include "gpu-cache.h"
#include "gpu-misc.h"
#include "icnt_wrapper.h"
#include "l2cache.h"
#include "shader.h"
#include "stat-tool.h"

#include "../../libcuda/gpgpu_context.h"
#include "../abstract_hardware_model.h"
#include "../cuda-sim/cuda-sim.h"
#include "../cuda-sim/cuda_device_runtime.h"
#include "../cuda-sim/ptx-stats.h"
#include "../cuda-sim/ptx_ir.h"
#include "../debug.h"
#include "../gpgpusim_entrypoint.h"
#include "../statwrapper.h"
#include "../trace.h"
#include "mem_latency_stat.h"
#include "power_stat.h"
#include "stats.h"
#include "visualizer.h"
#include "gpu-sim-profiler.h"
#include "flash/tma.h"

#ifdef GPGPUSIM_POWER_MODEL
#include "power_interface.h"
#else
class gpgpu_sim_wrapper {};
#endif

#include <stdio.h>
#include <string.h>
#include <strings.h>
#include <iostream>
#include <sstream>
#include <string>

// #define MAX(a, b) (((a) > (b)) ? (a) : (b)) //redefined

#ifdef FLASH_GEM_FORGE
namespace {

bool flashgpu_env_bool(const char *name, bool default_value) {
  const char *value = getenv(name);
  if (value == nullptr || value[0] == '\0') {
    return default_value;
  }
  if (strcmp(value, "0") == 0 || strcasecmp(value, "false") == 0 ||
      strcasecmp(value, "off") == 0 || strcasecmp(value, "no") == 0) {
    return false;
  }
  return true;
}

}  // namespace
#endif

bool g_interactive_debugger_enabled = false;

tr1_hash_map<new_addr_type, unsigned> address_random_interleaving;

static unsigned long long gpu_async_progress_signature() {
  const auto tma = flash_gpgpu_sim::get_global_tma_progress_counters();
  const auto cp_async = flash_gpgpu_sim::get_global_cp_async_debug_counters();
  return tma.tx_started + tma.tx_completed + tma.mf_issued +
         tma.mf_responses + cp_async.tx_started + cp_async.tx_completed +
         cp_async.mf_issued + cp_async.mf_responses;
}

/* Clock Domains */

#define CORE 0x01
#define L2 0x02
#define DRAM 0x04
#define ICNT 0x08

#define MEM_LATENCY_STAT_IMPL

#include "mem_latency_stat.h"

void power_config::reg_options(class OptionParser *opp) {
  option_parser_register(opp, "-accelwattch_xml_file", OPT_CSTR,
                         &g_power_config_name, "AccelWattch XML file",
                         "accelwattch_sass_sim.xml");

  option_parser_register(opp, "-power_simulation_enabled", OPT_BOOL,
                         &g_power_simulation_enabled,
                         "Turn on power simulator (1=On, 0=Off)", "0");

  option_parser_register(opp, "-power_per_cycle_dump", OPT_BOOL,
                         &g_power_per_cycle_dump,
                         "Dump detailed power output each cycle", "0");

  option_parser_register(opp, "-hw_perf_file_name", OPT_CSTR,
                         &g_hw_perf_file_name,
                         "Hardware Performance Statistics file", "hw_perf.csv");

  option_parser_register(
      opp, "-hw_perf_bench_name", OPT_CSTR, &g_hw_perf_bench_name,
      "Kernel Name in Hardware Performance Statistics file", "");

  option_parser_register(opp, "-power_simulation_mode", OPT_INT32,
                         &g_power_simulation_mode,
                         "Switch performance counter input for power "
                         "simulation (0=Sim, 1=HW, 2=HW-Sim Hybrid)",
                         "0");

  option_parser_register(opp, "-dvfs_enabled", OPT_BOOL, &g_dvfs_enabled,
                         "Turn on DVFS for power model", "0");
  option_parser_register(opp, "-aggregate_power_stats", OPT_BOOL,
                         &g_aggregate_power_stats,
                         "Accumulate power across all kernels", "0");

  // Accelwattch Hyrbid Configuration

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L1_RH", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L1_RH],
      "Get L1 Read Hits for Accelwattch-Hybrid from Accel-Sim", "0");
  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L1_RM", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L1_RM],
      "Get L1 Read Misses for Accelwattch-Hybrid from Accel-Sim", "0");
  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L1_WH", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L1_WH],
      "Get L1 Write Hits for Accelwattch-Hybrid from Accel-Sim", "0");
  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L1_WM", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L1_WM],
      "Get L1 Write Misses for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L2_RH", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L2_RH],
      "Get L2 Read Hits for Accelwattch-Hybrid from Accel-Sim", "0");
  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L2_RM", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L2_RM],
      "Get L2 Read Misses for Accelwattch-Hybrid from Accel-Sim", "0");
  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L2_WH", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L2_WH],
      "Get L2 Write Hits for Accelwattch-Hybrid from Accel-Sim", "0");
  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L2_WM", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L2_WM],
      "Get L2 Write Misses for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_CC_ACC", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_CC_ACC],
      "Get Constant Cache Acesses for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_SHARED_ACC", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_SHRD_ACC],
      "Get Shared Memory Acesses for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(opp, "-accelwattch_hybrid_perfsim_DRAM_RD", OPT_BOOL,
                         &accelwattch_hybrid_configuration[HW_DRAM_RD],
                         "Get DRAM Reads for Accelwattch-Hybrid from Accel-Sim",
                         "0");
  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_DRAM_WR", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_DRAM_WR],
      "Get DRAM Writes for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_NOC", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_NOC],
      "Get Interconnect Acesses for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_PIPE_DUTY", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_PIPE_DUTY],
      "Get Pipeline Duty Cycle Acesses for Accelwattch-Hybrid from Accel-Sim",
      "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_NUM_SM_IDLE", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_NUM_SM_IDLE],
      "Get Number of Idle SMs for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_CYCLES", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_CYCLES],
      "Get Executed Cycles for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_VOLTAGE", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_VOLTAGE],
      "Get Chip Voltage for Accelwattch-Hybrid from Accel-Sim", "0");

  // Output Data Formats
  option_parser_register(
      opp, "-power_trace_enabled", OPT_BOOL, &g_power_trace_enabled,
      "produce a file for the power trace (1=On, 0=Off)", "0");

  option_parser_register(
      opp, "-power_trace_zlevel", OPT_INT32, &g_power_trace_zlevel,
      "Compression level of the power trace output log (0=no comp, 9=highest)",
      "6");

  option_parser_register(
      opp, "-steady_power_levels_enabled", OPT_BOOL,
      &g_steady_power_levels_enabled,
      "produce a file for the steady power levels (1=On, 0=Off)", "0");

  option_parser_register(opp, "-steady_state_definition", OPT_CSTR,
                         &gpu_steady_state_definition,
                         "allowed deviation:number of samples", "8:4");
}

void memory_config::reg_options(class OptionParser *opp) {
  option_parser_register(opp, "-gpgpu_perf_sim_memcpy", OPT_BOOL,
                         &m_perf_sim_memcpy, "Fill the L2 cache on memcpy",
                         "1");
  option_parser_register(opp, "-gpgpu_simple_dram_model", OPT_BOOL,
                         &simple_dram_model,
                         "simple_dram_model with fixed latency and BW", "0");
  option_parser_register(
      opp, "-gpgpu_simple_dram_service_rate_num", OPT_UINT32,
      &simple_dram_service_rate_num,
      "simple DRAM service-rate numerator in DRAM atoms per partition per "
      "DRAM tick",
      "1");
  option_parser_register(
      opp, "-gpgpu_simple_dram_service_rate_den", OPT_UINT32,
      &simple_dram_service_rate_den,
      "simple DRAM service-rate denominator in DRAM atoms per partition per "
      "DRAM tick",
      "1");
  option_parser_register(
      opp, "-gpgpu_simple_dram_max_inflight", OPT_UINT32,
      &simple_dram_max_inflight,
      "maximum in-flight requests per memory partition in the simple DRAM "
      "model (0 derives the limit from detailed DRAM queue sizes)",
      "0");
  option_parser_register(opp, "-gpgpu_dram_scheduler", OPT_INT32,
                         &scheduler_type, "0 = fifo, 1 = FR-FCFS (defaul)",
                         "1");
  option_parser_register(opp, "-gpgpu_dram_partition_queues", OPT_CSTR,
                         &gpgpu_L2_queue_config, "i2$:$2d:d2$:$2i", "8:8:8:8");

  option_parser_register(opp, "-l2_ideal", OPT_BOOL, &l2_ideal,
                         "Use a ideal L2 cache that always hit", "0");
  option_parser_register(
      opp, "-gpgpu_cache:dl2", OPT_CSTR, &m_L2_config.m_config_string,
      "unified banked L2 data cache config "
      " {<sector?>:<nsets>:<bsize>:<assoc>,<rep>:<wr>:<alloc>:<wr_alloc>:<set_"
      "index_fn>,<mshr>:<N>:<merge>,<mq>:<fifo_entry>,<data_port_width>",
      "S:32:128:24,L:B:m:L:P,A:192:4,32:0,32");
  option_parser_register(opp, "-gpgpu_cache:dl2_texture_only", OPT_BOOL,
                         &m_L2_texure_only, "L2 cache used for texture only",
                         "1");
  option_parser_register(
      opp, "-gpgpu_n_mem", OPT_UINT32, &m_n_mem,
      "number of memory modules (e.g. memory controllers) in gpu", "8");
  option_parser_register(opp, "-gpgpu_n_sub_partition_per_mchannel", OPT_UINT32,
                         &m_n_sub_partition_per_memory_channel,
                         "number of memory subpartition in each memory module",
                         "1");
  option_parser_register(opp, "-gpgpu_n_mem_per_ctrlr", OPT_UINT32,
                         &gpu_n_mem_per_ctrlr,
                         "number of memory chips per memory controller", "1");
  option_parser_register(opp, "-gpgpu_memlatency_stat", OPT_INT32,
                         &gpgpu_memlatency_stat,
                         "track and display latency statistics 0x2 enables MC, "
                         "0x4 enables queue logs",
                         "0");
  option_parser_register(opp, "-gpgpu_frfcfs_dram_sched_queue_size", OPT_INT32,
                         &gpgpu_frfcfs_dram_sched_queue_size,
                         "0 = unlimited (default); # entries per chip", "0");
  option_parser_register(opp, "-gpgpu_dram_return_queue_size", OPT_INT32,
                         &gpgpu_dram_return_queue_size,
                         "0 = unlimited (default); # entries per chip", "0");
  option_parser_register(
      opp, "-gpgpu_dram_frfcfs_rowhit_first", OPT_UINT32,
      &gpgpu_dram_frfcfs_rowhit_first,
      "Prefer banks with row-hit requests when assigning FR-FCFS requests to "
      "banks. 0 = legacy round-robin bank assignment.",
      "0");
  option_parser_register(opp, "-gpgpu_dram_buswidth", OPT_UINT32, &busW,
                         "default = 4 bytes (8 bytes per cycle at DDR)", "4");
  option_parser_register(
      opp, "-gpgpu_dram_burst_length", OPT_UINT32, &BL,
      "Burst length of each DRAM request (default = 4 data bus cycle)", "4");
  option_parser_register(opp, "-dram_data_command_freq_ratio", OPT_UINT32,
                         &data_command_freq_ratio,
                         "Frequency ratio between DRAM data bus and command "
                         "bus (default = 2 times, i.e. DDR)",
                         "2");
  option_parser_register(
      opp, "-gpgpu_dram_timing_opt", OPT_CSTR, &gpgpu_dram_timing_opt,
      "DRAM timing parameters = "
      "{nbk:tCCD:tRRD:tRCD:tRAS:tRP:tRC:CL:WL:tCDLR:tWR:nbkgrp:tCCDL:tRTPL}",
      "4:2:8:12:21:13:34:9:4:5:13:1:0:0");
  option_parser_register(opp, "-gpgpu_l2_rop_latency", OPT_UINT32, &rop_latency,
                         "ROP queue latency (default 85)", "85");
  option_parser_register(
      opp, "-gpgpu_l2_rop_delay_output_sectors_per_cycle", OPT_UINT32,
      &l2_rop_delay_output_sectors_per_cycle,
      "Ready ROP-delay output service per memory subpartition and L2 tick, "
      "in 32-byte sector work packages (default 1 preserves legacy)",
      "1");
  option_parser_register(
      opp, "-gpgpu_l2_partition_count", OPT_UINT32, &l2_partition_count,
      "Number of coarse L2/NOC locality partitions used for remote L2 latency "
      "modeling. 1 disables remote partition detection.",
      "1");
  option_parser_register(
      opp, "-gpgpu_l2_partition_extra_latency", OPT_UINT32,
      &l2_partition_extra_latency,
      "Extra cycles charged when an SM accesses a remote coarse L2 partition "
      "(default 0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_l2_multi_issue_port_model", OPT_UINT32,
      &l2_multi_issue_port_model,
      "L2 internal port model: 0 = legacy single-request busy-delay data/fill "
      "ports, 1 = independent multi-issue lookup/data/fill sector ports",
      "0");
  option_parser_register(
      opp, "-gpgpu_l2_lookup_sectors_per_cycle", OPT_UINT32,
      &l2_lookup_sectors_per_cycle,
      "Multi-issue L2 tag lookup width per memory subpartition and L2 cycle, "
      "in 32-byte sector work packages (used only when port model = 1)",
      "1");
  option_parser_register(
      opp, "-gpgpu_l2_data_port_sectors_per_cycle", OPT_UINT32,
      &l2_data_port_sectors_per_cycle,
      "Multi-issue L2 data-port service numerator per memory subpartition, "
      "in 32-byte sector work packages (used only when port model = 1)",
      "1");
  option_parser_register(
      opp, "-gpgpu_l2_data_port_cycle_period", OPT_UINT32,
      &l2_data_port_cycle_period,
      "L2 ticks per data-port service numerator (default 1 preserves integer "
      "widths; unused whole-sector slots do not accumulate)",
      "1");
  option_parser_register(
      opp, "-gpgpu_l2_fill_port_sectors_per_cycle", OPT_UINT32,
      &l2_fill_port_sectors_per_cycle,
      "Multi-issue L2 fill-port width per memory subpartition and L2 cycle, "
      "in 32-byte sector work packages (used only when port model = 1)",
      "1");
  option_parser_register(
      opp, "-gpgpu_l2_shared_data_array", OPT_BOOL,
      &l2_shared_data_array,
      "Charge L2 fills and miss read responses to the shared data-array budget "
      "(multi-issue model only; default preserves independent ports)", "0");
  option_parser_register(
      opp, "-gpgpu_l2_tma_request_coalescing", OPT_BOOL,
      &l2_tma_request_coalescing,
      "Coalesce identical outstanding TMA read sectors at each L2 "
      "subpartition while retaining one response per requester (default=0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_l2_mshr_release_requests_per_cycle", OPT_UINT32,
      &l2_mshr_release_requests_per_cycle,
      "Maximum ready MSHR waiter requests released per subpartition per L2 "
      "cycle; output queue and downstream bandwidth limits still apply", "1");
  option_parser_register(opp, "-dram_latency", OPT_UINT32, &dram_latency,
                         "DRAM latency (default 30)", "30");
  option_parser_register(
      opp, "-gpgpu_simple_dram_local_read_latency", OPT_UINT32,
      &simple_dram_local_read_latency,
      "Local read core cycles when remote read model is enabled; 0 uses dram_latency",
      "0");
  option_parser_register(
      opp, "-gpgpu_simple_dram_remote_read_latency", OPT_UINT32,
      &simple_dram_remote_read_latency,
      "Experimental simple-DRAM remote read extra core cycles; 0 disables. "
      "Synthetic two-domain mapping: SM id parity versus address stripe parity. "
      "Only shader-originated non-write requests reaching DRAM are affected.", "0");
  option_parser_register(
      opp, "-gpgpu_simple_dram_locality_stripe_bytes", OPT_UINT32,
      &simple_dram_locality_stripe_bytes,
      "Synthetic HBM home stripe bytes (minimum 128, power of two)", "128");
  option_parser_register(opp, "-dram_dual_bus_interface", OPT_UINT32,
                         &dual_bus_interface,
                         "dual_bus_interface (default = 0) ", "0");
  option_parser_register(opp, "-dram_bnk_indexing_policy", OPT_UINT32,
                         &dram_bnk_indexing_policy,
                         "dram_bnk_indexing_policy (0 = normal indexing, 1 = "
                         "Xoring with the higher bits) (Default = 0)",
                         "0");
  option_parser_register(opp, "-dram_bnkgrp_indexing_policy", OPT_UINT32,
                         &dram_bnkgrp_indexing_policy,
                         "dram_bnkgrp_indexing_policy (0 = take higher bits, 1 "
                         "= take lower bits) (Default = 0)",
                         "0");
  option_parser_register(opp, "-dram_seperate_write_queue_enable", OPT_BOOL,
                         &seperate_write_queue_enabled,
                         "Seperate_Write_Queue_Enable", "0");
  option_parser_register(opp, "-dram_write_queue_size", OPT_CSTR,
                         &write_queue_size_opt, "Write_Queue_Size", "32:28:16");
  option_parser_register(
      opp, "-dram_elimnate_rw_turnaround", OPT_BOOL, &elimnate_rw_turnaround,
      "elimnate_rw_turnaround i.e set tWTR and tRTW = 0", "0");
  option_parser_register(opp, "-icnt_flit_size", OPT_UINT32, &icnt_flit_size,
                         "icnt_flit_size", "32");
  option_parser_register(
      opp, "-gpgpu_l2_request_ingress_sectors_per_cycle", OPT_UINT32,
      &gpgpu_l2_request_ingress_sectors_per_cycle,
      "Request sector slots entering each L2 subpartition per L2 tick "
      "(0=legacy)",
      "0");
  option_parser_register(
      opp, "-gpgpu_l2_response_egress_sectors_per_cycle", OPT_UINT32,
      &gpgpu_l2_response_egress_sectors_per_cycle,
      "Response sector slots leaving each L2 subpartition per ICNT tick "
      "(0=legacy)",
      "0");
  // SST mode activate
  option_parser_register(opp, "-SST_mode", OPT_BOOL, &SST_mode, "SST mode",
                         "0");
  m_address_mapping.addrdec_setoption(opp);
}

void shader_core_config::apply_gpc_knob_aliases() {
  gpc_apply_topology_aliases(m_opp, &n_simt_clusters, &n_simt_cores_per_cluster,
                             &num_gpcs_alias, &num_sms_per_gpc_alias);
}

void shader_core_config::reg_options(class OptionParser *opp) {
  option_parser_register(opp, "-gpgpu_simd_model", OPT_INT32, &model,
                         "1 = post-dominator", "1");
  option_parser_register(
      opp, "-gpgpu_shader_core_pipeline", OPT_CSTR,
      &gpgpu_shader_core_pipeline_opt,
      "shader core pipeline config, i.e., {<nthread>:<warpsize>}", "1024:32");
  option_parser_register(opp, "-gpgpu_tex_cache:l1", OPT_CSTR,
                         &m_L1T_config.m_config_string,
                         "per-shader L1 texture cache  (READ-ONLY) config "
                         " {<nsets>:<bsize>:<assoc>,<rep>:<wr>:<alloc>:<wr_"
                         "alloc>,<mshr>:<N>:<merge>,<mq>:<rf>}",
                         "8:128:5,L:R:m:N,F:128:4,128:2");
  option_parser_register(
      opp, "-gpgpu_const_cache:l1", OPT_CSTR, &m_L1C_config.m_config_string,
      "per-shader L1 constant memory cache  (READ-ONLY) config "
      " {<nsets>:<bsize>:<assoc>,<rep>:<wr>:<alloc>:<wr_alloc>,<mshr>:<N>:<"
      "merge>,<mq>} ",
      "64:64:2,L:R:f:N,A:2:32,4");
  option_parser_register(
      opp, "-gpgpu_cache:il1", OPT_CSTR, &m_L1I_config.m_config_string,
      "shader L1 instruction cache config "
      " {<sector?>:<nsets>:<bsize>:<assoc>,<rep>:<wr>:<alloc>:<wr_"
      "alloc>:<set_index_fn>,<mshr>:<N>:<merge>,<mq>} ",
      "N:64:128:16,L:R:f:N:L,S:2:48,4");
  option_parser_register(opp, "-gpgpu_cache:dl1", OPT_CSTR,
                         &m_L1D_config.m_config_string,
                         "per-shader L1 data cache config "
                         " {<sector?>:<nsets>:<bsize>:<assoc>,<rep>:<wr>:<"
                         "alloc>:<wr_alloc>:<set_index_fn>,<mshr>:<N>:<merge>,<"
                         "mq>:<fifo_entry>,<data_port_width> | none}",
                         "none");
  option_parser_register(opp, "-gpgpu_l1_cache_write_ratio", OPT_UINT32,
                         &m_L1D_config.m_wr_percent, "L1D write ratio", "0");
  option_parser_register(opp, "-gpgpu_l1_banks", OPT_UINT32,
                         &m_L1D_config.l1_banks, "The number of L1 cache banks",
                         "1");
  option_parser_register(opp, "-gpgpu_l1_banks_byte_interleaving", OPT_UINT32,
                         &m_L1D_config.l1_banks_byte_interleaving,
                         "l1 banks byte interleaving granularity", "32");
  option_parser_register(opp, "-gpgpu_l1_banks_hashing_function", OPT_UINT32,
                         &m_L1D_config.l1_banks_hashing_function,
                         "l1 banks hashing function", "0");
  option_parser_register(opp, "-gpgpu_l1_latency", OPT_UINT32,
                         &m_L1D_config.l1_latency, "L1 Hit Latency", "1");
  option_parser_register(opp, "-gpgpu_smem_latency", OPT_UINT32, &smem_latency,
                         "smem Latency", "3");
  option_parser_register(opp, "-gpgpu_smem_store_visibility_latency",
                         OPT_UINT32, &gpgpu_smem_store_visibility_latency,
                         "Shared-store dispatch completion to named-barrier "
                         "issue delay",
                         "0");
  option_parser_register(
      opp, "-gpgpu_barrier_release_latency", OPT_UINT32,
      &gpgpu_barrier_release_latency,
      "CTA bar.sync satisfaction-to-warp-release latency (default=0)", "0");
  option_parser_register(opp, "-gpgpu_named_barrier_arrive_latency", OPT_UINT32,
                         &gpgpu_named_barrier_arrive_latency,
                         "Named arrive issue to issuing-warp readiness", "0");
  option_parser_register(opp, "-gpgpu_named_barrier_arrive_visibility_latency",
                         OPT_UINT32,
                         &gpgpu_named_barrier_arrive_visibility_latency,
                         "Named arrive issue to waiter-visible arrival", "0");
  option_parser_register(opp, "-gpgpu_cache:dl1PrefL1", OPT_CSTR,
                         &m_L1D_config.m_config_stringPrefL1,
                         "per-shader L1 data cache config "
                         " {<sector?>:<nsets>:<bsize>:<assoc>,<rep>:<wr>:<"
                         "alloc>:<wr_alloc>:<set_index_fn>,<mshr>:<N>:<merge>,<"
                         "mq>:<fifo_entry>,<data_port_width> | none | none}",
                         "none");
  option_parser_register(opp, "-gpgpu_cache:dl1PrefShared", OPT_CSTR,
                         &m_L1D_config.m_config_stringPrefShared,
                         "per-shader L1 data cache config "
                         " {<sector?>:<nsets>:<bsize>:<assoc>,<rep>:<wr>:<"
                         "alloc>:<wr_alloc>:<set_index_fn>,<mshr>:<N>:<merge>,<"
                         "mq>:<fifo_entry>,<data_port_width> | none | none}",
                         "none");
  option_parser_register(opp, "-gpgpu_gmem_skip_L1D", OPT_BOOL, &gmem_skip_L1D,
                         "global memory access skip L1D cache (implements "
                         "-Xptxas -dlcm=cg, default=no skip)",
                         "0");

  option_parser_register(opp, "-gpgpu_perfect_mem", OPT_BOOL,
                         &gpgpu_perfect_mem,
                         "enable perfect memory mode (no cache miss)", "0");
  option_parser_register(
      opp, "-n_regfile_gating_group", OPT_UINT32, &n_regfile_gating_group,
      "group of lanes that should be read/written together)", "4");
  option_parser_register(
      opp, "-gpgpu_clock_gated_reg_file", OPT_BOOL, &gpgpu_clock_gated_reg_file,
      "enable clock gated reg file for power calculations", "0");
  option_parser_register(
      opp, "-gpgpu_reg_file_read_bytes_per_cycle", OPT_UINT32,
      &gpgpu_reg_file_read_bytes_per_cycle,
      "maximum operand collector register-file read bandwidth per shader core "
      "cycle in bytes (0=unlimited)",
      "0");
  option_parser_register(
      opp, "-gpgpu_native_fixed_latency_rf", OPT_BOOL,
      &gpgpu_native_fixed_latency_rf,
      "Use atomic fixed-window register reads for native fixed-latency "
      "instructions instead of operand collection",
      "0");
  option_parser_register(
      opp, "-gpgpu_native_rf_reuse_cache", OPT_BOOL,
      &gpgpu_native_rf_reuse_cache,
      "Honor native per-source .reuse retention in the register-file cache",
      "1");
  option_parser_register(
      opp, "-gpgpu_native_rf_banks_per_subcore", OPT_UINT32,
      &gpgpu_native_rf_banks_per_subcore,
      "Regular register-file banks owned by each native subcore", "2");
  option_parser_register(
      opp, "-gpgpu_native_rf_read_ports_per_bank", OPT_UINT32,
      &gpgpu_native_rf_read_ports_per_bank,
      "Regular register-file read ports per bank in each native subcore", "1");
  option_parser_register(
      opp, "-gpgpu_native_rf_write_ports_per_bank", OPT_UINT32,
      &gpgpu_native_rf_write_ports_per_bank,
      "Regular register-file write ports per bank in each native subcore",
      "1");
  option_parser_register(
      opp, "-gpgpu_native_rf_read_window", OPT_UINT32,
      &gpgpu_native_rf_read_window,
      "Future cycles atomically reserved by native fixed-latency reads", "3");
  option_parser_register(
      opp, "-gpgpu_native_rf_result_queue_depth", OPT_UINT32,
      &gpgpu_native_rf_result_queue_depth,
      "Per-subcore result queue entries reserved by native fixed-latency "
      "instructions",
      "8");
  option_parser_register(
      opp, "-gpgpu_native_rf_result_queue_max_pops", OPT_UINT32,
      &gpgpu_native_rf_result_queue_max_pops,
      "Maximum fixed-latency result queue pops per subcore and cycle", "1");
  option_parser_register(
      opp, "-gpgpu_clock_gated_lanes", OPT_BOOL, &gpgpu_clock_gated_lanes,
      "enable clock gated lanes for power calculations", "0");
  option_parser_register(opp, "-gpgpu_shader_registers", OPT_UINT32,
                         &gpgpu_shader_registers,
                         "Number of registers per shader core. Limits number "
                         "of concurrent CTAs. (default 8192)",
                         "8192");
  option_parser_register(
      opp, "-gpgpu_registers_per_block", OPT_UINT32, &gpgpu_registers_per_block,
      "Maximum number of registers per CTA. (default 8192)", "8192");
  option_parser_register(opp, "-gpgpu_ignore_resources_limitation", OPT_BOOL,
                         &gpgpu_ignore_resources_limitation,
                         "gpgpu_ignore_resources_limitation (default 0)", "0");
  option_parser_register(
      opp, "-gpgpu_shader_cta", OPT_UINT32, &max_cta_per_core,
      "Maximum number of concurrent CTAs in shader (default 32)", "32");
  option_parser_register(
      opp, "-gpgpu_num_cta_barriers", OPT_UINT32, &max_barriers_per_cta,
      "Maximum number of named barriers per CTA (default 16)", "16");
  m_opp = opp;
  option_parser_register(opp, "-gpgpu_n_clusters", OPT_UINT32, &n_simt_clusters,
                         "number of processing clusters (GPC count; alias of "
                         "-gpgpu_num_gpcs)",
                         "10");
  option_parser_register(opp, "-gpgpu_num_gpcs", OPT_UINT32, &num_gpcs_alias,
                         "number of GPCs (alias of -gpgpu_n_clusters)", "0");
  option_parser_register(opp, "-gpgpu_n_cores_per_cluster", OPT_UINT32,
                         &n_simt_cores_per_cluster,
                         "enabled SMs per GPC (alias of -gpgpu_num_sms_per_gpc)",
                         "3");
  option_parser_register(opp, "-gpgpu_num_sms_per_gpc", OPT_UINT32,
                         &num_sms_per_gpc_alias,
                         "enabled SMs per GPC (alias of "
                         "-gpgpu_n_cores_per_cluster)",
                         "0");
  option_parser_register(
      opp, "-gpgpu_gpc_sms", OPT_CSTR, &gpgpu_gpc_sms,
      "per-GPC enabled SM counts, comma-separated (e.g. "
      "16,16,16,16,16,16,18,18). Empty = uniform num_sms_per_gpc. inferred "
      "H200 packing: 6x16+2x18=132. Omit scalar sms-per-gpc or set it to the "
      "max.",
      "");
  option_parser_register(opp, "-gpgpu_dsm_cpcs_per_gpc", OPT_UINT32,
                         &dsm_cpcs_per_gpc,
                         "CPCs per GPC (each CPC has 6 SM slots; extra slots "
                         "are PG'd)",
                         "3");
  option_parser_register(opp, "-gpgpu_n_cluster_ejection_buffer_size",
                         OPT_UINT32, &n_simt_ejection_buffer_size,
                         "number of packets in ejection buffer", "8");
  option_parser_register(
      opp, "-gpgpu_n_ldst_response_buffer_size", OPT_UINT32,
      &ldst_unit_response_queue_size,
      "number of response packets in ld/st unit ejection buffer", "2");
  option_parser_register(
      opp, "-gpgpu_cluster_response_ingress_sectors_per_cycle", OPT_UINT32,
      &gpgpu_cluster_response_ingress_sectors_per_cycle,
      "Reply sectors ejected into the cluster per target SM and core tick "
      "(0=legacy)",
      "0");
  option_parser_register(
      opp, "-gpgpu_cluster_response_dispatch_sectors_per_cycle", OPT_UINT32,
      &gpgpu_cluster_response_dispatch_sectors_per_cycle,
      "Shared response sectors dispatched per target SM and core tick "
      "(0=legacy)",
      "0");
  option_parser_register(
      opp, "-gpgpu_ldst_request_width", OPT_UINT32,
      &gpgpu_ldst_request_width,
      "Global/local coalescer children injected per SM and core tick; "
      "on sector-coalescing architectures each child is 32 bytes (0=legacy)",
      "0");
  option_parser_register(
      opp, "-gpgpu_ldst_response_sectors_per_cycle", OPT_UINT32,
      &gpgpu_ldst_response_sectors_per_cycle,
      "LD/ST response sectors advanced per SM and core tick "
      "(0=legacy)",
      "0");
  option_parser_register(
      opp, "-gpgpu_shmem_per_block", OPT_UINT32, &gpgpu_shmem_per_block,
      "Size of shared memory per thread block or CTA (default 48kB)", "49152");
  option_parser_register(
      opp, "-gpgpu_shmem_per_block_optin", OPT_UINT32,
      &gpgpu_shmem_per_block_optin,
      "Maximum opt-in shared memory per thread block or CTA; 0 inherits "
      "-gpgpu_shmem_per_block (default 0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_shmem_size", OPT_UINT32, &gpgpu_shmem_size,
      "Size of shared memory per shader core (default 16kB)", "16384");
  option_parser_register(opp, "-gpgpu_shmem_option", OPT_CSTR,
                         &gpgpu_shmem_option,
                         "Option list of shared memory sizes", "0");
  option_parser_register(
      opp, "-gpgpu_unified_l1d_size", OPT_UINT32,
      &m_L1D_config.m_unified_cache_size,
      "Size of unified data cache(L1D + shared memory) in KB", "0");
  option_parser_register(opp, "-gpgpu_adaptive_cache_config", OPT_BOOL,
                         &adaptive_cache_config, "adaptive_cache_config", "0");
  option_parser_register(
      opp, "-gpgpu_shmem_sizeDefault", OPT_UINT32, &gpgpu_shmem_sizeDefault,
      "Size of shared memory per shader core (default 16kB)", "16384");
  option_parser_register(
      opp, "-gpgpu_shmem_size_PrefL1", OPT_UINT32, &gpgpu_shmem_sizePrefL1,
      "Size of shared memory per shader core (default 16kB)", "16384");
  option_parser_register(opp, "-gpgpu_shmem_size_PrefShared", OPT_UINT32,
                         &gpgpu_shmem_sizePrefShared,
                         "Size of shared memory per shader core (default 16kB)",
                         "16384");
  option_parser_register(
      opp, "-gpgpu_max_dynamic_smem_prefer_occupancy_carveout", OPT_BOOL,
      &max_dynamic_smem_prefer_occupancy_carveout,
      "When cudaFuncAttributeMaxDynamicSharedMemorySize is set without an "
      "explicit preferred carveout, model the NVIDIA driver choosing the "
      "smallest shared/L1 carveout that maximizes shared-memory-limited CTA "
      "occupancy (default 0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_shmem_num_banks", OPT_UINT32, &num_shmem_bank,
      "Number of banks in the shared memory in each shader core (default 16)",
      "16");
  option_parser_register(
      opp, "-gpgpu_shmem_bytes_per_cycle", OPT_UINT32,
      &gpgpu_shmem_bytes_per_cycle,
      "Per-SM shared-memory service byte budget (0=unlimited; local LSU, "
      "TMA landing, and DSM ingress share it)",
      "0");
  option_parser_register(
      opp, "-gpgpu_shmem_limited_broadcast", OPT_BOOL, &shmem_limited_broadcast,
      "Limit shared memory to do one broadcast per cycle (default on)", "1");
  option_parser_register(
      opp, "-gpgpu_shmem_load_min_dispatch_cycles", OPT_UINT32,
      &shmem_load_min_dispatch_cycles,
      "Minimum shared-load dispatch service time per warp instruction in "
      "core cycles",
      "1");
  option_parser_register(
      opp, "-gpgpu_shmem_store_min_dispatch_cycles", OPT_UINT32,
      &shmem_store_min_dispatch_cycles,
      "Minimum shared-store dispatch service time per warp instruction in "
      "core cycles",
      "1");
  option_parser_register(
      opp, "-gpgpu_ldmatrix_min_dispatch_cycles", OPT_UINT32,
      &ldmatrix_min_dispatch_cycles,
      "Minimum LDMATRIX dispatch service time per warp instruction in core "
      "cycles",
      "1");
  option_parser_register(
      opp, "-gpgpu_shmem_data_wavefronts_per_cycle", OPT_UINT32,
      &shmem_data_wavefronts_per_cycle,
      "Number of independent shared-memory data wavefronts serviced per "
      "shader-core cycle. Bank-conflict wavefronts from the same access phase "
      "remain serialized. (default 1)",
      "1");
  option_parser_register(
      opp, "-gpgpu_shmem_matrix_store_data_wavefronts_per_cycle", OPT_UINT32,
      &shmem_matrix_store_data_wavefronts_per_cycle,
      "Number of independent shared-memory data wavefronts serviced per "
      "shader-core cycle for matrix stores. 0 inherits "
      "gpgpu_shmem_data_wavefronts_per_cycle. (default 0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_shmem_mio_load_initiation_interval", OPT_UINT32,
      &shmem_mio_load_initiation_interval,
      "Minimum SM-wide service cycles for a shared-memory load warp "
      "instruction, independent of its data-wavefront count. (default 1)",
      "1");
  option_parser_register(opp, "-gpgpu_shmem_warp_parts", OPT_INT32,
                         &mem_warp_parts,
                         "Number of portions a warp is divided into for shared "
                         "memory bank conflict check ",
                         "2");
  option_parser_register(
      opp, "-gpgpu_mem_unit_ports", OPT_INT32, &mem_unit_ports,
      "The number of memory transactions allowed per core cycle", "1");
  option_parser_register(opp, "-gpgpu_shmem_warp_parts", OPT_INT32,
                         &mem_warp_parts,
                         "Number of portions a warp is divided into for shared "
                         "memory bank conflict check ",
                         "2");
  option_parser_register(
      opp, "-gpgpu_warpdistro_shader", OPT_INT32, &gpgpu_warpdistro_shader,
      "Specify which shader core to collect the warp size distribution from",
      "-1");
  option_parser_register(
      opp, "-gpgpu_warp_issue_shader", OPT_INT32, &gpgpu_warp_issue_shader,
      "Specify which shader core to collect the warp issue distribution from",
      "0");
  option_parser_register(opp, "-gpgpu_local_mem_map", OPT_BOOL,
                         &gpgpu_local_mem_map,
                         "Mapping from local memory space address to simulated "
                         "GPU physical address space (default = enabled)",
                         "1");
  option_parser_register(opp, "-gpgpu_num_reg_banks", OPT_INT32,
                         &gpgpu_num_reg_banks,
                         "Number of register banks (default = 8)", "8");
  option_parser_register(
      opp, "-gpgpu_reg_bank_use_warp_id", OPT_BOOL, &gpgpu_reg_bank_use_warp_id,
      "Use warp ID in mapping registers to banks (default = off)", "0");
  option_parser_register(opp, "-gpgpu_sub_core_model", OPT_BOOL,
                         &sub_core_model,
                         "Sub Core Volta/Pascal model (default = off)", "0");
  option_parser_register(opp, "-gpgpu_enable_specialized_operand_collector",
                         OPT_BOOL, &enable_specialized_operand_collector,
                         "enable_specialized_operand_collector", "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_sp",
                         OPT_INT32, &gpgpu_operand_collector_num_units_sp,
                         "number of collector units (default = 4)", "4");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_dp",
                         OPT_INT32, &gpgpu_operand_collector_num_units_dp,
                         "number of collector units (default = 0)", "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_sfu",
                         OPT_INT32, &gpgpu_operand_collector_num_units_sfu,
                         "number of collector units (default = 4)", "4");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_int",
                         OPT_INT32, &gpgpu_operand_collector_num_units_int,
                         "number of collector units (default = 0)", "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_tensor_core",
                         OPT_INT32,
                         &gpgpu_operand_collector_num_units_tensor_core,
                         "number of collector units (default = 4)", "4");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_mem",
                         OPT_INT32, &gpgpu_operand_collector_num_units_mem,
                         "number of collector units (default = 2)", "2");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_gen",
                         OPT_INT32, &gpgpu_operand_collector_num_units_gen,
                         "number of collector units (default = 0)", "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_sp",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_sp,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_dp",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_dp,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_sfu",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_sfu,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_int",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_int,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(
      opp, "-gpgpu_operand_collector_num_in_ports_tensor_core", OPT_INT32,
      &gpgpu_operand_collector_num_in_ports_tensor_core,
      "number of collector unit in ports (default = 1)", "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_mem",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_mem,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_gen",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_gen,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_sp",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_sp,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_dp",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_dp,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_sfu",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_sfu,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_int",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_int,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(
      opp, "-gpgpu_operand_collector_num_out_ports_tensor_core", OPT_INT32,
      &gpgpu_operand_collector_num_out_ports_tensor_core,
      "number of collector unit in ports (default = 1)", "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_mem",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_mem,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_gen",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_gen,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_coalesce_arch", OPT_INT32,
                         &gpgpu_coalesce_arch,
                         "Coalescing arch (GT200 = 13, Fermi = 20)", "13");
  option_parser_register(opp, "-gpgpu_num_sched_per_core", OPT_INT32,
                         &gpgpu_num_sched_per_core,
                         "Number of warp schedulers per core", "1");
  option_parser_register(opp, "-gpgpu_max_insn_issue_per_warp", OPT_INT32,
                         &gpgpu_max_insn_issue_per_warp,
                         "Max number of instructions that can be issued per "
                         "warp in one cycle by scheduler (either 1 or 2)",
                         "2");
  option_parser_register(opp, "-gpgpu_dual_issue_diff_exec_units", OPT_BOOL,
                         &gpgpu_dual_issue_diff_exec_units,
                         "should dual issue use two different execution unit "
                         "resources (Default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_simt_core_sim_order", OPT_INT32,
                         &simt_core_sim_order,
                         "Select the simulation order of cores in a cluster "
                         "(0=Fix, 1=Round-Robin)",
                         "1");
  option_parser_register(
      opp, "-gpgpu_pipeline_widths", OPT_CSTR, &pipeline_widths_string,
      "Pipeline widths "
      "ID_OC_SP,ID_OC_DP,ID_OC_INT,ID_OC_SFU,ID_OC_MEM,OC_EX_SP,OC_EX_DP,OC_EX_"
      "INT,OC_EX_SFU,OC_EX_MEM,EX_WB,ID_OC_TENSOR_CORE,OC_EX_TENSOR_CORE,"
      "ID_OC_TMA,OC_EX_TMA,ID_OC_CP_ASYNC,OC_EX_CP_ASYNC,ID_OC_TENSOR_MAP,"
      "OC_EX_TENSOR_MAP",
      "1,1,1,1,1,1,1,1,1,1,1,1,1,1,1");
  option_parser_register(opp, "-gpgpu_tensor_core_avail", OPT_UINT32,
                         &gpgpu_tensor_core_avail,
                         "Tensor Core Available (default=0)", "0");
  option_parser_register(opp, "-gpgpu_num_sp_units", OPT_UINT32,
                         &gpgpu_num_sp_units, "Number of SP units (default=1)",
                         "1");
  option_parser_register(opp, "-gpgpu_num_dp_units", OPT_UINT32,
                         &gpgpu_num_dp_units, "Number of DP units (default=0)",
                         "0");
  option_parser_register(opp, "-gpgpu_num_int_units", OPT_UINT32,
                         &gpgpu_num_int_units,
                         "Number of INT units (default=0)", "0");
  option_parser_register(opp, "-gpgpu_num_sfu_units", OPT_UINT32,
                         &gpgpu_num_sfu_units, "Number of SF units (default=1)",
                         "1");
  option_parser_register(opp, "-gpgpu_num_tensor_core_units", OPT_UINT32,
                         &gpgpu_num_tensor_core_units,
                         "Number of tensor_core units (default=1)", "0");
  option_parser_register(
      opp, "-gpgpu_tensor_core_units_per_sub_partition", OPT_UINT32,
      &gpgpu_tensor_core_units_per_sub_partition,
      "Tensor core issue units sharing each subpartition issue register "
      "(default=1)",
      "1");
  option_parser_register(
      opp, "-gpgpu_tensor_core_issue_queue_depth", OPT_UINT32,
      &gpgpu_tensor_core_issue_queue_depth,
      "Ideal tensor-core pre-FU issue queue depth. 0 disables the queue.",
      "0");
  option_parser_register(
      opp, "-gpgpu_alu_scoreboard_forwarding", OPT_BOOL,
      &gpgpu_alu_scoreboard_forwarding,
      "Expose ALU results before physical writeback using opcode latency as "
      "issue-to-dependent-ready with execution queue delays preserved",
      "0");
  option_parser_register(
      opp, "-gpgpu_tensor_core_scheduler_backpressure", OPT_BOOL,
      &gpgpu_tensor_core_scheduler_backpressure,
      "Block classic warp-level MMA at scheduler issue until that scheduler's "
      "tensor admission lane is ready.",
      "0");
  option_parser_register(
      opp, "-gpgpu_mio_queue_depth", OPT_UINT32, &gpgpu_mio_queue_depth,
      "Per-scheduler MIO admission depth for frontend-marked instructions. "
      "0 disables the queue.",
      "0");
  option_parser_register(
      opp, "-gpgpu_mio_ldsm_queue_depth", OPT_UINT32,
      &gpgpu_mio_ldsm_queue_depth,
      "SM-wide queue depth between MIO LDSM admission and serialized "
      "shared-data service. 0 disables the queue.",
      "0");
  option_parser_register(
      opp, "-gpgpu_mio_ldsm_issue_interval", OPT_UINT32,
      &gpgpu_mio_ldsm_issue_interval,
      "Minimum cycles between matrix shared-load issues from one scheduler. "
      "The SM-wide shared-data path is modeled separately. 0 disables the "
      "per-scheduler limit.",
      "0");
  option_parser_register(
      opp, "-gpgpu_mio_read_barrier_latency", OPT_UINT32,
      &gpgpu_mio_read_barrier_latency,
      "Cycles from MIO service start until an explicit read barrier is "
      "visible as released. 0 releases after ordinary operand collection.",
      "0");
  option_parser_register(
      opp, "-gpgpu_tma_read_barrier_latency", OPT_UINT32,
      &gpgpu_tma_read_barrier_latency,
      "Cycles from TMA service start until an explicit read barrier is "
      "visible as released. 0 releases after ordinary operand collection.",
      "0");
  option_parser_register(
      opp, "-gpgpu_cta_barrier_issue_interval", OPT_UINT32,
      &gpgpu_cta_barrier_issue_interval,
      "Minimum cycles between CTA barrier arrivals across the whole SM. 0 "
      "disables the shared admission limit.",
      "0");
  option_parser_register(
      opp, "-gpgpu_cta_barrier_release_latency", OPT_UINT32,
      &gpgpu_cta_barrier_release_latency,
      "Cycles from the final CTA barrier arrival until participating warps "
      "are released. 0 releases immediately.",
      "0");
  option_parser_register(
      opp, "-gpgpu_mbarrier_issue_interval", OPT_UINT32,
      &gpgpu_mbarrier_issue_interval,
      "Minimum cycles between mbarrier instructions across the whole SM. 0 "
      "disables the shared admission limit.",
      "0");
  option_parser_register(
      opp, "-gpgpu_async_proxy_fence_extra_stall", OPT_UINT32,
      &gpgpu_async_proxy_fence_extra_stall,
      "Completion-token stall for a clean native async proxy fence.",
      "0");
  option_parser_register(
      opp, "-gpgpu_sass_yield_resume_delay", OPT_UINT32,
      &gpgpu_sass_yield_resume_delay,
      "Native YIELD issue-to-resume delay for participating lanes; overlaps "
      "outstanding work and does not suspend divergent siblings. 0 disables.",
      "0");
  option_parser_register(
      opp, "-gpgpu_async_proxy_fence_dirty_extra_stall", OPT_UINT32,
      &gpgpu_async_proxy_fence_dirty_extra_stall,
      "Additional completion-token stall after a CTA TMA load has dirtied "
      "the async proxy epoch.",
      "0");
  option_parser_register(
      opp, "-gpgpu_async_proxy_fence_initiation_stall", OPT_UINT32,
      &gpgpu_async_proxy_fence_initiation_stall,
      "Frontend occupancy for a clean tokenless native async proxy fence.",
      "0");
  option_parser_register(
      opp, "-gpgpu_async_proxy_fence_dirty_initiation_stall", OPT_UINT32,
      &gpgpu_async_proxy_fence_dirty_initiation_stall,
      "Frontend occupancy for a dirty tokenless native async proxy fence.",
      "0");
  option_parser_register(
      opp, "-gpgpu_async_proxy_shared_store_visibility_latency", OPT_UINT32,
      &gpgpu_async_proxy_shared_store_visibility_latency,
      "Cycles from matrix-store shared-data service until async-proxy "
      "visibility. 0 makes visibility immediate.",
      "0");
  option_parser_register(
      opp, "-gpgpu_async_proxy_shared_store_initiation_interval", OPT_UINT32,
      &gpgpu_async_proxy_shared_store_initiation_interval,
      "Per-scheduler admission interval for matrix stores entering the "
      "async-proxy visibility path. 0 disables admission serialization.",
      "0");
  option_parser_register(
      opp, "-gpgpu_native_fp32_aux_paths", OPT_BOOL,
      &gpgpu_native_fp32_aux_paths,
      "Route qualified native FP32 pack/compare to ALU and 32-bit integer "
      "conversions to XU (shared SFU timing); default preserves legacy routing.",
      "0");
  option_parser_register(
      opp, "-gpgpu_native_imad_on_sp", OPT_BOOL,
      &gpgpu_native_imad_on_sp,
      "Route native vector IMAD through the SP/FMA pipeline; keep integer operands.",
      "0");
  option_parser_register(
      opp, "-gpgpu_native_imad_wide_initiation", OPT_UINT32,
      &gpgpu_native_imad_wide_initiation,
      "Native register-multiply zero-addend IMAD.WIDE initiation; 0 inherits MAD.",
      "0");
  option_parser_register(
      opp, "-gpgpu_native_imad_wide_min_issue_interval", OPT_UINT32,
      &gpgpu_native_imad_wide_min_issue_interval,
      "Minimum warp issue interval for native register-multiply zero-addend IMAD.WIDE.",
      "0");
  option_parser_register(
      opp, "-gpgpu_native_imad_wide_result_latency", OPT_UINT32,
      &gpgpu_native_imad_wide_result_latency,
      "Issue-to-dependent-register visibility for native register-multiply zero-addend IMAD.WIDE.",
      "0");
  option_parser_register(
      opp, "-gpgpu_sfu_to_sp_forwarding_latency", OPT_UINT32,
      &gpgpu_sfu_to_sp_forwarding_latency,
      "Cycles from SFU service start until an explicit write barrier is "
      "visible to an SP consumer. 0 waits for ordinary completion.",
      "0");
  option_parser_register(
      opp, "-gpgpu_instruction_backedge_redirect_latency", OPT_UINT32,
      &gpgpu_instruction_backedge_redirect_latency,
      "Additional fetch/decode redirect cycles for a taken physical-ISA "
      "backedge.",
      "0");
  option_parser_register(
      opp, "-gpgpu_instruction_loop_buffer_bytes", OPT_UINT32,
      &gpgpu_instruction_loop_buffer_bytes,
      "Physical instruction bytes retained across a taken backedge. 0 "
      "disables execution-driven loop refill timing.",
      "0");
  option_parser_register(
      opp, "-gpgpu_instruction_loop_refill_granularity", OPT_UINT32,
      &gpgpu_instruction_loop_refill_granularity,
      "Physical instruction bytes represented by one loop refill level.",
      "256");
  option_parser_register(
      opp, "-gpgpu_instruction_loop_refill_latency", OPT_UINT32,
      &gpgpu_instruction_loop_refill_latency,
      "Fetch bubble cycles per physical instruction loop refill level.",
      "0");
  option_parser_register(
      opp, "-gpgpu_instruction_loop_refill_max_latency", OPT_UINT32,
      &gpgpu_instruction_loop_refill_max_latency,
      "Maximum physical instruction refill cycles charged per backedge.",
      "0");
  option_parser_register(
      opp, "-gpgpu_tensor_core_skip_writeback", OPT_BOOL,
      &gpgpu_tensor_core_skip_writeback,
      "Complete tensor-core instructions without using the register-file "
      "writeback path.",
      "0");
  option_parser_register(
      opp, "-gpgpu_tma_instruction_issue_hold", OPT_BOOL,
      &gpgpu_tma_instruction_issue_hold,
      "Model the Blackwell ordinary-TMA PTX-to-SASS issue expansion by "
      "holding its warp until the configured TMA initiation interval (for "
      "another TMA) or latency (for another instruction). CTA-group::2 "
      "tensor copies use their independent backend timing and are excluded. "
      "Default=0",
      "0");
  option_parser_register(
      opp, "-gpgpu_tma_ptx_issue_hold_latency", OPT_UINT32,
      &gpgpu_tma_ptx_issue_hold_latency,
      "Implicit PTX TMA per-warp hold before a non-TMA instruction. "
      "Separate from SM-wide TMA service latency; 0 inherits opcode latency.",
      "0");
  option_parser_register(
      opp, "-gpgpu_tma_ptx_issue_hold_interval", OPT_UINT32,
      &gpgpu_tma_ptx_issue_hold_interval,
      "Implicit PTX TMA per-warp hold before another TMA instruction. "
      "Separate from SM-wide TMA service interval; 0 inherits opcode interval.",
      "0");
  option_parser_register(opp, "-gpgpu_num_tma_units", OPT_UINT32,
                         &gpgpu_num_tma_units,
                         "Number of TMA units (default=0)", "0");
  option_parser_register(opp, "-gpgpu_num_cp_async_units", OPT_UINT32,
                         &gpgpu_num_cp_async_units,
                         "Number of ordinary cp.async units (default=0)", "0");
  option_parser_register(opp, "-gpgpu_num_tensormap_units", OPT_UINT32,
                         &gpgpu_num_tensormap_units,
                         "Number of tensor-map descriptor units (default=0)",
                         "0");
  option_parser_register(
      opp, "-gpgpu_tma_transaction_slots", OPT_UINT32,
      &gpgpu_tma_transaction_slots,
      "Max active TMA transactions accepted from warps per SM "
      "(default=0, 0=unlimited)",
      "0");
  option_parser_register(opp, "-gpgpu_tma_max_inflight", OPT_UINT32,
                         &gpgpu_tma_max_inflight,
                         "Max in-flight TMA mem_fetch requests per SM (default=0, 0=unlimited)", "0");
  option_parser_register(
      opp, "-gpgpu_tma_max_inflight_bytes", OPT_UINT32,
      &gpgpu_tma_max_inflight_bytes,
      "Max in-flight TMA bytes per SM (default=0, 0=unlimited)", "0");
  option_parser_register(opp, "-gpgpu_tma_tx_quota", OPT_UINT32,
                         &gpgpu_tma_tx_quota,
                         "Max in-flight mem_fetch per TMA transaction (default=0, 0=unlimited)", "0");
  option_parser_register(
      opp, "-gpgpu_tma_tx_quota_bytes", OPT_UINT32,
      &gpgpu_tma_tx_quota_bytes,
      "Base in-flight byte quota per TMA transaction (default=0; when "
      "nonzero, overrides gpgpu_tma_tx_quota)",
      "0");
  option_parser_register(
      opp, "-gpgpu_tma_quota_segment_bytes", OPT_UINT32,
      &gpgpu_tma_quota_segment_bytes,
      "Scale the base per-transaction quota by ceil(transaction bytes / "
      "segment bytes), modeling independently credited internal transfer "
      "segments (default=0, 0=disabled)",
      "0");
  option_parser_register(opp, "-gpgpu_tma_response_width", OPT_UINT32,
                         &gpgpu_tma_response_width,
                         "TMA response tokens accepted per SM per cycle (default=1)", "1");
  option_parser_register(
      opp, "-gpgpu_tma_request_granularity", OPT_UINT32,
      &gpgpu_tma_request_granularity,
      "TMA memory request granularity in bytes (32/64/128; default=32)",
      "32");
  option_parser_register(
      opp, "-gpgpu_tma_request_width", OPT_UINT32,
      &gpgpu_tma_request_width,
      "TMA memory requests issued per TMA unit per cycle (default=1)", "1");
  option_parser_register(
      opp, "-gpgpu_tma_request_bytes_per_cycle", OPT_UINT32,
      &gpgpu_tma_request_bytes_per_cycle,
      "TMA request-side byte issue budget per TMA unit per cycle "
      "(default=0, disabled; e.g. 32 makes one 128B coalesced request consume "
      "four cycles)",
      "0");
  option_parser_register(
      opp, "-gpgpu_tma_issue_to_next_instruction_latency", OPT_UINT32,
      &gpgpu_tma_issue_to_next_instruction_latency,
      "Minimum cycles from an active regular TMA copy issue until that warp "
      "may issue its next instruction; independent of asynchronous data "
      "completion (default=0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_shmem_load_issue_interval", OPT_UINT32,
      &gpgpu_shmem_load_issue_interval,
      "Minimum cycles between ordinary shared-load issues from the same "
      "warp; other instructions remain issuable (default=0, disabled)",
      "0");
  option_parser_register(
      opp, "-gpgpu_shmem_store_issue_interval", OPT_UINT32,
      &gpgpu_shmem_store_issue_interval,
      "Minimum cycles between ordinary shared-store issues from the same "
      "warp; other instructions remain issuable (default=0, disabled)",
      "0");
  option_parser_register(
      opp, "-gpgpu_mio_issue_interval", OPT_UINT32,
      &gpgpu_mio_issue_interval,
      "Minimum cycles between recognized MIO-routed instruction issues "
      "across the entire SM (default=0, disabled)",
      "0");
  option_parser_register(
      opp, "-gpgpu_mio_issue_queue_depth", OPT_UINT32,
      &gpgpu_mio_issue_queue_depth,
      "Frontend queue depth for recurrent aggregate MIO service; 0 uses a "
      "strict issue gate (default=0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_tma_store_source_bytes_per_cycle", OPT_UINT32,
      &gpgpu_tma_store_source_bytes_per_cycle,
      "Shared-memory source consumption rate for TMA global stores. 0 waits "
      "for destination memory acknowledgement (legacy behavior)",
      "0");
  option_parser_register(
      opp, "-gpgpu_tma_store_source_fixed_latency", OPT_UINT32,
      &gpgpu_tma_store_source_fixed_latency,
      "Setup latency before a TMA global store begins consuming its shared "
      "source (default=0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_cp_async_max_inflight", OPT_UINT32,
      &gpgpu_cp_async_max_inflight,
      "Maximum in-flight ordinary cp.async memory requests per SM "
      "(0=unlimited)",
      "0");
  option_parser_register(
      opp, "-gpgpu_cp_async_request_width", OPT_UINT32,
      &gpgpu_cp_async_request_width,
      "Ordinary cp.async memory requests issued per SM per cycle (default=1)",
      "1");
  option_parser_register(
      opp, "-gpgpu_cp_async_response_width", OPT_UINT32,
      &gpgpu_cp_async_response_width,
      "Ordinary cp.async memory responses accepted per SM per cycle (default=1)",
      "1");
  option_parser_register(
      opp, "-gpgpu_cp_async_request_granularity", OPT_UINT32,
      &gpgpu_cp_async_request_granularity,
      "Ordinary cp.async memory request granularity in bytes "
      "(32/64/128; default=32)",
      "32");
  option_parser_register(
      opp, "-gpgpu_cp_async_idealized_memory", OPT_UINT32,
      &gpgpu_cp_async_idealized_memory,
      "Idealized ordinary cp.async memory: requests complete instantly "
      "(default=0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_cp_async_wait_release_latency", OPT_UINT32,
      &gpgpu_cp_async_wait_release_latency,
      "Warp release latency for ordinary cp.async.wait_group after the group "
      "condition is satisfied (default=5)",
      "5");
  option_parser_register(opp, "-gpgpu_cta_load_balance", OPT_BOOL,
                         &gpgpu_cta_load_balance,
                         "Cap CTAs per core to ceil(total_ctas/n_cores) for load balancing (default=0)", "0");
  option_parser_register(opp, "-gpgpu_cta_dispatch_width", OPT_UINT32,
      &gpgpu_cta_dispatch_width,
      "Device-wide CTA admissions per core cycle; 0 is unrestricted", "0");
  option_parser_register(opp, "-gpgpu_cta_dispatch_per_gpc", OPT_UINT32,
      &gpgpu_cta_dispatch_per_gpc,
      "Per-GPC CTA admissions per core cycle, shared by ordinary and clustered launches; 0 is unrestricted", "0");
  option_parser_register(opp, "-gpgpu_cta_dispatch_interval", OPT_UINT32,
      &gpgpu_cta_dispatch_interval,
      "Minimum core cycles between CTA admissions on one SM; 0 disables", "0");
  option_parser_register(
      opp, "-gpgpu_cta_replacement_latency", OPT_UINT32,
      &gpgpu_cta_replacement_latency,
      "Per-SM hardware CTA slot transition latency after resource release; "
      "a never-used slot is immediately available (default=0)",
      "0");
  option_parser_register(opp, "-gpgpu_tma_idealized_memory", OPT_UINT32,
                         &gpgpu_tma_idealized_memory,
                         "Idealized TMA memory: all requests complete instantly (default=0)", "0");
  option_parser_register(opp, "-gpgpu_tma_oob_l2_traffic", OPT_BOOL,
                         &gpgpu_tma_oob_l2_traffic,
                         "Send OOB fill requests through L2 (default=1)", "1");
  option_parser_register(
      opp, "-gpgpu_clc_latency", OPT_UINT32, &gpgpu_clc_latency,
      "CLC response latency after serial arbitration (uncalibrated)", "0");
  option_parser_register(opp, "-gpgpu_mbarrier_arrive_latency", OPT_UINT32,
                         &gpgpu_mbarrier_arrive_latency,
                         "Latency (cycles) for arrive_tx shared memory write before mbarrier update (default=0)", "0");
  option_parser_register(opp, "-gpgpu_mbarrier_trywait_latency", OPT_UINT32,
                         &gpgpu_mbarrier_trywait_latency,
                         "Maximum modeled suspension (core cycles) for a "
                         "no-hint mbarrier.try_wait; 0 returns false "
                         "immediately when incomplete (default=32)",
                         "32");
  option_parser_register(
      opp, "-gpgpu_mbarrier_predicate_latency", OPT_UINT32,
      &gpgpu_mbarrier_predicate_latency,
      "Minimum issue-to-predicate-ready latency (core cycles) for a no-hint "
      "mbarrier.try_wait; 0 preserves immediate results (default=0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_mbarrier_phase_wakeup_latency", OPT_UINT32,
      &gpgpu_mbarrier_phase_wakeup_latency,
      "Additional delay (core cycles) after a phase notification makes a "
      "suspended mbarrier.try_wait succeed (default=0)",
      "0");

  option_parser_register(
      opp, "-gpgpu_tma_multicast_latency", OPT_UINT32,
      &gpgpu_tma_multicast_latency,
      "Fixed TMA multicast completion latency; no network or contention "
      "is modeled (default=0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_cluster_hang_watchdog", OPT_UINT32,
      &gpgpu_cluster_hang_watchdog,
      "Abort after this many cycles of a bare peer spin or mixed "
      "bar.sync+single-thread try_wait (0=off; default 8192). Ignored "
      "unless -gpgpu_dsm_enable or -gpgpu_mbarrier_cluster_enable, or "
      "FLASHGPU_CLUSTER_HANG_WATCHDOG is set",
      "8192");
  option_parser_register(opp, "-gpgpu_mbarrier_cluster_enable", OPT_BOOL,
                         &gpgpu_mbarrier_cluster_enable,
                         "Allow mbarrier ops on remote (DSM-mapped) shared addresses (default=0)",
                         "0");
  option_parser_register(
      opp, "-gpgpu_dsm_enable", OPT_BOOL, &gpgpu_dsm_enable,
      "Use intra-GPC fabric for cluster ld/st/atom and remote "
      "mbarrier (default=0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_dsm_flit_payload_bytes", OPT_UINT32,
      &gpgpu_dsm_flit_payload_bytes,
      "DSM fabric payload bytes per grant (default=32; header unmodeled)",
      "32");
  option_parser_register(
      opp, "-gpgpu_dsm_flit_bytes", OPT_UINT32, &gpgpu_dsm_flit_payload_bytes,
      "Alias of -gpgpu_dsm_flit_payload_bytes", "32");
  option_parser_register(opp, "-gpgpu_dsm_lanes_per_cpc", OPT_UINT32,
                         &gpgpu_dsm_lanes_per_cpc,
                         "GPCARB outputs per CPC (default=4)", "4");
  option_parser_register(
      opp, "-gpgpu_dsm_gx_planes", OPT_UINT32, &gpgpu_dsm_gx_planes,
      "Parallel GX switch planes (default=2; not request/response VCs). "
      "Routes = gx_planes * lanes_per_cpc; GPCARB still grants at most "
      "lanes_per_cpc per CPC per cycle",
      "2");
  option_parser_register(
      opp, "-gpgpu_dsm_shaper", OPT_CSTR, &gpgpu_dsm_shaper,
      "SM send shaper: skip_mod | fixed_tdm | hard_rate_cap (default skip_mod)",
      "skip_mod");
  option_parser_register(opp, "-gpgpu_dsm_shaper_period", OPT_UINT32,
                         &gpgpu_dsm_shaper_period,
                         "Shaper period for skip_mod (default=3)", "3");
  option_parser_register(
      opp, "-gpgpu_dsm_shaper_index", OPT_CSTR, &gpgpu_dsm_shaper_index,
      "skip_mod index: sm_id or cpc_slot (default sm_id)", "sm_id");
  option_parser_register(
      opp, "-gpgpu_dsm_request_vc_flits", OPT_UINT32,
      &gpgpu_dsm_request_vc_flits,
      "Request VC ingress depth in payload flits (default=64)", "64");
  option_parser_register(
      opp, "-gpgpu_dsm_response_vc_flits", OPT_UINT32,
      &gpgpu_dsm_response_vc_flits,
      "Response VC ingress depth in payload flits (default=64)", "64");
  option_parser_register(
      opp, "-gpgpu_dsm_ejection_vc_flits", OPT_UINT32,
      &gpgpu_dsm_ejection_vc_flits,
      "Per-dest ejection depth in payload flits (default=64)", "64");
  option_parser_register(
      opp, "-gpgpu_dsm_vc_arbiter", OPT_CSTR, &gpgpu_dsm_vc_arbiter,
      "VC select: bounded_response_priority (default)",
      "bounded_response_priority");
  option_parser_register(
      opp, "-gpgpu_dsm_route_policy", OPT_CSTR, &gpgpu_dsm_route_policy,
      "GPCMMU hash: deterministic_hash (default)", "deterministic_hash");
  option_parser_register(opp, "-gpgpu_dsm_route_seed", OPT_UINT32,
                         &gpgpu_dsm_route_seed, "GPCMMU hash seed (default=0)",
                         "0");
  option_parser_register(
      opp, "-gpgpu_dsm_max_outstanding_per_sm", OPT_UINT32,
      &gpgpu_dsm_max_outstanding_per_sm,
      "Endpoint outstanding transaction window per SM (default=16; not a "
      "VC/link credit)",
      "16");
  option_parser_register(
      opp, "-gpgpu_dsm_ack_coalesce_threshold", OPT_UINT32,
      &gpgpu_dsm_ack_coalesce_threshold,
      "Store/TMA completions per coalesced write_ack (default=4)", "4");
  option_parser_register(
      opp, "-gpgpu_dsm_ack_timeout_cycles", OPT_UINT32,
      &gpgpu_dsm_ack_timeout_cycles,
      "Flush remaining ACK debt after this many cycles (default=64)", "64");
  option_parser_register(
      opp, "-gpgpu_dsm_base_latency_cycles", OPT_UINT32,
      &gpgpu_dsm_base_latency_cycles,
      "DSM fabric pipeline floor in addition to flit grants (default=0). "
      "A packet is visible at dest at max(tail_arrival, injected+floor). "
      "Does not add flit occupancy.",
      "0");
  option_parser_register(
      opp, "-gpgpu_dsm_store_visibility_latency_cycles", OPT_UINT32,
      &gpgpu_dsm_store_visibility_latency_cycles,
      "Remote DSM store visibility floor from injection (default=0 means "
      "use the generic fabric floor).",
      "0");
  option_parser_register(
      opp, "-gpgpu_tma_load_completion_base_cycles", OPT_UINT32,
      &gpgpu_tma_load_completion_base_cycles,
      "Architectural non-cluster TMA load completion cycles from transaction "
      "creation, before the size term (default=0 disables).",
      "0");
  option_parser_register(
      opp, "-gpgpu_tma_load_completion_cycles_per_kib", OPT_UINT32,
      &gpgpu_tma_load_completion_cycles_per_kib,
      "Architectural non-cluster TMA load completion size term (default=0).",
      "0");
  option_parser_register(
      opp, "-gpgpu_tma_cluster_load_completion_base_cycles", OPT_UINT32,
      &gpgpu_tma_cluster_load_completion_base_cycles,
      "Cluster global-to-shared TMA completion floor from creation; actual "
      "memory completion is also required (default=0 disables).", "0");
  option_parser_register(
      opp, "-gpgpu_tma_cluster_load_completion_cycles_per_kib", OPT_UINT32,
      &gpgpu_tma_cluster_load_completion_cycles_per_kib,
      "Cluster global-to-shared TMA completion floor size term (default=0).", "0");
  option_parser_register(
      opp, "-gpgpu_mbarrier_trywait_predicate_latency", OPT_UINT32,
      &gpgpu_mbarrier_trywait_predicate_latency,
      "Issue-to-predicate visibility latency for native mbarrier.try_wait "
      "write barriers (default=0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_wgmma_issue_chain_ss", OPT_CSTR,
      &gpgpu_wgmma_issue_chain_ss,
      "Per-SM WGMMA SS issue chain throttle "
      "<depth,startup_gap,fast_gap,slow_gap,reset_gap>; depth=0 disables",
      "0,0,0,0,64");
  option_parser_register(
      opp, "-gpgpu_wgmma_issue_chain_rs", OPT_CSTR,
      &gpgpu_wgmma_issue_chain_rs,
      "Per-SM WGMMA RS issue chain throttle "
      "<depth,startup_gap,fast_gap,slow_gap,reset_gap>; depth=0 disables",
      "0,0,0,0,64");
  option_parser_register(
      opp, "-gpgpu_wgmma_admission_queue_depth_ss", OPT_UINT32,
      &gpgpu_wgmma_admission_queue_depth_ss,
      "Maximum per-SM SS WGMMA operations admitted but not yet consumed by "
      "the tensor backend; 0 disables admission backpressure (default=0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_wgmma_admission_queue_depth_rs", OPT_UINT32,
      &gpgpu_wgmma_admission_queue_depth_rs,
      "Maximum per-SM RS WGMMA operations admitted but not yet consumed by "
      "the tensor backend; 0 disables admission backpressure (default=0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_wgmma_accumulator_queue_depth", OPT_UINT32,
      &gpgpu_wgmma_accumulator_queue_depth,
      "Maximum WGMMA writers in flight per warpgroup and accumulator base; 0 "
      "disables accumulator-queue backpressure (default=0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_wgmma_warp_arrival_model", OPT_BOOL,
      &gpgpu_wgmma_warp_arrival_model,
      "Latch WGMMA arrivals per warp and dispatch the collective operation "
      "when the fourth warp arrives (default=0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_wgmma_dispatch_pressure_period", OPT_UINT32,
      &gpgpu_wgmma_dispatch_pressure_period,
      "Period of asynchronous WGMMA result-side dispatch reservations; 0 "
      "disables the model (default=0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_wgmma_dispatch_pressure_tail_multiplier", OPT_UINT32,
      &gpgpu_wgmma_dispatch_pressure_tail_multiplier,
      "Number of completion-tail intervals retained by WGMMA result-side "
      "dispatch pressure after tensor compute (default=0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_wgmma_sfu_dispatch_pressure_percent", OPT_UINT32,
      &gpgpu_wgmma_sfu_dispatch_pressure_percent,
      "Percentage of base WGMMA result-side pressure seen by SFU/MUFU "
      "instructions (default=100)",
      "100");
  option_parser_register(
      opp, "-gpgpu_wgmma_rf_traffic_enable", OPT_BOOL,
      &gpgpu_wgmma_rf_traffic_enable,
      "Model WGMMA accumulator register-file traffic as shared RF read "
      "bandwidth tokens (default=0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_wgmma_rf_traffic_bytes_per_cycle", OPT_UINT32,
      &gpgpu_wgmma_rf_traffic_bytes_per_cycle,
      "Maximum WGMMA RF traffic drain bytes per shader core cycle; 0 uses "
      "all pending WGMMA RF traffic or all remaining RF read bandwidth when "
      "share_read_budget is enabled (default=0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_wgmma_rf_traffic_share_read_budget", OPT_BOOL,
      &gpgpu_wgmma_rf_traffic_share_read_budget,
      "Make WGMMA RF traffic consume the normal operand-collector RF read "
      "bandwidth budget (default=0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_wgmma_rf_ordinary_read_priority", OPT_BOOL,
      &gpgpu_wgmma_rf_ordinary_read_priority,
      "Serve ordinary operand reads before asynchronous WGMMA RF traffic; "
      "0 preserves public WGMMA-first arbitration (default=0)", "0");
  option_parser_register(
      opp, "-gpgpu_wgmma_rf_traffic_assume_accumulate", OPT_BOOL,
      &gpgpu_wgmma_rf_traffic_assume_accumulate,
      "Include accumulator reads in WGMMA RF traffic tokens (default=1)", "1");
  option_parser_register(
      opp, "-gpgpu_wgmma_rf_traffic_include_rs_a", OPT_BOOL,
      &gpgpu_wgmma_rf_traffic_include_rs_a,
      "Include register-A operand reads in WGMMA RF traffic tokens for RS "
      "WGMMA (default=0)",
      "0");
  option_parser_register(opp, "-gpgpu_tcgen05_precision_timing", OPT_BOOL,
                         &gpgpu_tcgen05_precision_timing,
                         "Enable typed MMA service and paired-SM reservations",
                         "0");
  option_parser_register(opp, "-gpgpu_tcgen05_recurrence_b200", OPT_BOOL,
                         &gpgpu_tcgen05_recurrence_b200,
                         "Exact measured B200 owner recurrence; unknown forms "
                         "use explicit fallback",
                         "0");
  option_parser_register(
      opp, "-gpgpu_tcgen05_shared_operand_model", OPT_BOOL,
      &gpgpu_tcgen05_shared_operand_model,
      "Reserve TC read ports per 128KiB region; ordinary shared loads contend",
      "0");
  option_parser_register(opp, "-gpgpu_tmem_b200_load_timing", OPT_BOOL,
                         &gpgpu_tmem_b200_load_timing,
                         "Apply LD tables only to ordinary 32dp TMEM reads "
                         "with SMSP-local service",
                         "0");
  option_parser_register(opp, "-gpgpu_shared_region_write_model", OPT_BOOL,
                         &gpgpu_shared_region_write_model,
                         "Share per-128KiB write ports between aligned local "
                         "TMA landing and STS; retain independent read ports", "0");
  option_parser_register(opp, "-gpgpu_tmem_b200_transfer_timing", OPT_BOOL,
                         &gpgpu_tmem_b200_transfer_timing,
                         "B200 ordinary stores and qualified 16dp transfers: "
                         "SMSP-local pipeline service and retirement", "0");
  option_parser_register(opp, "-gpgpu_tmem_b200_extended_timing", OPT_BOOL,
                         &gpgpu_tmem_b200_extended_timing,
                         "B200 packed/half-warp TMEM service, up to 32 words "
                         "per lane; wider forms retain legacy timing", "0");
  option_parser_register(opp, "-ptx_opcode_tcgen05_mma_half_flops_per_cycle",
                         OPT_UINT32, &tcgen05_mma_rates[0],
                         "Half MMA rate, zero inherits legacy FP16", "0");
  option_parser_register(opp, "-ptx_opcode_tcgen05_mma_tf32_flops_per_cycle",
                         OPT_UINT32, &tcgen05_mma_rates[1],
                         "TF32 MMA rate, zero inherits legacy FP16", "0");
  option_parser_register(opp, "-ptx_opcode_tcgen05_mma_fp8_flops_per_cycle",
                         OPT_UINT32, &tcgen05_mma_rates[2],
                         "Dense FP8 MMA rate, zero inherits legacy FP16", "0");
  option_parser_register(
      opp, "-ptx_opcode_tcgen05_mma_mixed_flops_per_cycle", OPT_UINT32,
      &tcgen05_mma_rates[3],
      "Mixed block-scaled MMA rate, zero inherits legacy FP16", "0");
  option_parser_register(opp, "-ptx_opcode_tcgen05_mma_fp4_flops_per_cycle",
                         OPT_UINT32, &tcgen05_mma_rates[4],
                         "Compact FP4 MMA rate, zero inherits legacy FP16",
                         "0");
  option_parser_register(
      opp, "-gpgpu_tcgen05_owner_recurrence", OPT_UINT32,
      &tcgen05_owner_recurrence[0],
      "Unmeasured single-CTA owner recurrence fallback, zero disables", "0");
  option_parser_register(
      opp, "-gpgpu_tcgen05_owner_recurrence_cta2", OPT_UINT32,
      &tcgen05_owner_recurrence[1],
      "Unmeasured paired-CTA owner recurrence fallback, zero disables", "0");
  option_parser_register(opp, "-gpgpu_tcgen05_owner_startup", OPT_UINT32,
                         &tcgen05_owner_startup[0],
                         "Single-CTA first owner completion startup", "0");
  option_parser_register(opp, "-gpgpu_tcgen05_owner_startup_cta2", OPT_UINT32,
                         &tcgen05_owner_startup[1],
                         "Paired-CTA first owner completion startup", "0");
  option_parser_register(opp, "-gpgpu_tcgen05_owner_issue_interval", OPT_UINT32,
                         &tcgen05_owner_issue_interval,
                         "Per-owner MMA admission interval", "0");
  option_parser_register(
      opp, "-gpgpu_tcgen05_owner_queue_depth", OPT_UINT32,
      &tcgen05_owner_queue_depth[0],
      "Single-CTA per-owner outstanding MMA limit, zero unlimited", "0");
  option_parser_register(
      opp, "-gpgpu_tcgen05_owner_queue_depth_cta2", OPT_UINT32,
      &tcgen05_owner_queue_depth[1],
      "Paired-CTA per-owner outstanding MMA limit, zero unlimited", "0");
  option_parser_register(opp, "-gpgpu_tcgen05_shared_bytes_per_cycle",
                         OPT_UINT32, &tcgen05_shared_bytes_per_cycle,
                         "TC shared read path bytes per cycle", "128");
  option_parser_register(opp, "-gpgpu_tcgen05_shared_bank_bytes_per_cycle",
                         OPT_UINT32, &tcgen05_shared_bank_bytes_per_cycle,
                         "Shared read bytes per cycle per 128KiB region",
                         "128");
  option_parser_register(
      opp, "-gpgpu_tcgen05_ws_tmem_a_service_cycles", OPT_UINT32,
      &tcgen05_ws_tmem_a_service_cycles,
      "WS TMEM-A effective feed charge; not a general TMEM rate", "0");
  option_parser_register(
      opp, "-ptx_opcode_tcgen05_mma_issue_interval", OPT_UINT32,
      &ptx_opcode_tcgen05_mma_issue_interval,
      "Minimum cycles between accepted TCGen05 FP16 MMA operations", "1");
  option_parser_register(
      opp, "-ptx_opcode_tcgen05_mma_completion_tail_latency", OPT_UINT32,
      &ptx_opcode_tcgen05_mma_completion_tail_latency,
      "Fixed TCGen05 MMA completion tail in cycles", "0");
  option_parser_register(
      opp, "-ptx_opcode_tcgen05_mma_f16_flops_per_cycle", OPT_UINT32,
      &ptx_opcode_tcgen05_mma_f16_flops_per_cycle,
      "Per-SM dense FP16 TCGen05 backend throughput in FLOP/cycle", "1");
  option_parser_register(
      opp, "-gpgpu_tcgen05_async_queue_depth", OPT_UINT32,
      &gpgpu_tcgen05_async_queue_depth,
      "Maximum per-SM outstanding TCGen05 operations (0=unlimited)", "0");
  option_parser_register(
      opp, "-ptx_opcode_tcgen05_cp_completion_latency", OPT_CSTR,
      &ptx_opcode_tcgen05_cp_completion_latency,
      "TCGen05 CP completion cycles for "
      "<128x256b,128x128b,64x128b,32x128b,4x256b>",
      "1,1,1,1,1");
  option_parser_register(
      opp, "-ptx_opcode_tcgen05_cp_initiation_interval", OPT_CSTR,
      &ptx_opcode_tcgen05_cp_initiation_interval,
      "TCGen05 CP initiation intervals for "
      "<128x256b,128x128b,64x128b,32x128b,4x256b>",
      "1,1,1,1,1");
  option_parser_register(
      opp, "-ptx_opcode_tcgen05_ld_completion_latency", OPT_CSTR,
      &ptx_opcode_tcgen05_ld_completion_latency,
      "TCGen05 LD completion cycles for <x1,x2,x4,x8,x16,x32,x64,x128>",
      "1,1,1,1,1,1,1,1");
  option_parser_register(
      opp, "-ptx_opcode_tcgen05_ld_initiation_interval", OPT_CSTR,
      &ptx_opcode_tcgen05_ld_initiation_interval,
      "TCGen05 LD initiation intervals for <x1,x2,x4,x8,x16,x32,x64,x128>",
      "1,1,1,1,1,1,1,1");
  option_parser_register(
      opp, "-ptx_opcode_tcgen05_st_completion_latency", OPT_CSTR,
      &ptx_opcode_tcgen05_st_completion_latency,
      "TCGen05 ST completion cycles for <x1,x2,x4,x8,x16,x32,x64,x128>",
      "1,1,1,1,1,1,1,1");
  option_parser_register(
      opp, "-ptx_opcode_tcgen05_st_initiation_interval", OPT_CSTR,
      &ptx_opcode_tcgen05_st_initiation_interval,
      "TCGen05 ST initiation intervals for <x1,x2,x4,x8,x16,x32,x64,x128>",
      "1,1,1,1,1,1,1,1");
  option_parser_register(
      opp, "-ptx_opcode_tcgen05_shift_latency", OPT_UINT32,
      &ptx_opcode_tcgen05_shift_latency,
      "TCGen05 shift completion latency in cycles", "1");
  option_parser_register(
      opp, "-gpgpu_num_mem_units", OPT_UINT32, &gpgpu_num_mem_units,
      "Number if ldst units (default=1) WARNING: not hooked up to anything",
      "1");
  option_parser_register(
      opp, "-gpgpu_scheduler", OPT_CSTR, &gpgpu_scheduler_string,
      "Scheduler configuration: < lrr | gto | two_level_active > "
      "If "
      "two_level_active:<num_active_warps>:<inner_prioritization>:<outer_"
      "prioritization>"
      "For complete list of prioritization values see shader.h enum "
      "scheduler_prioritization_type"
      "Default: gto",
      "gto");

  option_parser_register(
      opp, "-gpgpu_concurrent_kernel_sm", OPT_BOOL, &gpgpu_concurrent_kernel_sm,
      "Support concurrent kernels on a SM (default = disabled)", "0");
  option_parser_register(opp, "-gpgpu_perfect_inst_const_cache", OPT_BOOL,
                         &perfect_inst_const_cache,
                         "perfect inst and const cache mode, so all inst and "
                         "const hits in the cache(default = disabled)",
                         "0");
  option_parser_register(
      opp, "-gpgpu_perfect_inst_cache", OPT_INT32,
      &perfect_inst_cache_override,
      "Override perfect instruction cache mode only (-1 inherits "
      "gpgpu_perfect_inst_const_cache)",
      "-1");
  option_parser_register(
      opp, "-gpgpu_inst_fetch_throughput", OPT_INT32, &inst_fetch_throughput,
      "the number of fetched intruction per warp each cycle", "1");
  option_parser_register(
      opp, "-gpgpu_icache_address_scale", OPT_UINT32, &icache_address_scale,
      "Scale PTX byte PCs when addressing the instruction cache", "1");
  option_parser_register(
      opp, "-gpgpu_icache_prefetch_enable", OPT_BOOL,
      &icache_prefetch_enable,
      "Enable bounded instruction stream-buffer prefetching", "0");
  option_parser_register(
      opp, "-gpgpu_icache_prefetch_streams", OPT_UINT32,
      &icache_prefetch_streams, "Instruction prefetch streams per SM", "1");
  option_parser_register(
      opp, "-gpgpu_icache_prefetch_depth", OPT_UINT32,
      &icache_prefetch_depth,
      "Instruction cache lines kept ahead of each demand stream", "4");
  option_parser_register(
      opp, "-gpgpu_icache_prefetch_issue_width", OPT_UINT32,
      &icache_prefetch_issue_width,
      "Maximum instruction prefetch attempts per SM fetch invocation", "1");
  option_parser_register(
      opp, "-gpgpu_icache_gcc_preload_lines", OPT_UINT32,
      &icache_gcc_preload_lines,
      "Instruction lines in the launch-time GCC preload window", "0");
  option_parser_register(
      opp, "-gpgpu_icache_gcc_hit_latency", OPT_UINT32,
      &icache_gcc_hit_latency,
      "Cycles from a GCC preload hit to ICC fill", "16");
  option_parser_register(opp, "-gpgpu_reg_file_port_throughput", OPT_INT32,
                         &reg_file_port_throughput,
                         "the number ports of the register file", "1");

  for (unsigned j = 0; j < SPECIALIZED_UNIT_NUM; ++j) {
    std::stringstream ss;
    ss << "-specialized_unit_" << j + 1;
    option_parser_register(opp, ss.str().c_str(), OPT_CSTR,
                           &specialized_unit_string[j],
                           "specialized unit config"
                           " {<enabled>,<num_units>,<latency>,<initiation>,"
                           "<ID_OC_SPEC>,<OC_EX_SPEC>,<NAME>}"
                           " (legacy records omit initiation)",
                           "0,4,4,4,4,BRA");
  }
}

void gpgpu_sim_config::reg_options(option_parser_t opp) {
  gpgpu_functional_sim_config::reg_options(opp);
  m_shader_config.reg_options(opp);
  m_memory_config.reg_options(opp);
  power_config::reg_options(opp);
  option_parser_register(opp, "-gpgpu_max_cycle", OPT_INT64, &gpu_max_cycle_opt,
                         "terminates gpu simulation early (0 = no limit)", "0");
  option_parser_register(opp, "-gpgpu_max_insn", OPT_INT64, &gpu_max_insn_opt,
                         "terminates gpu simulation early (0 = no limit)", "0");
  option_parser_register(opp, "-gpgpu_max_cta", OPT_INT32, &gpu_max_cta_opt,
                         "terminates gpu simulation early (0 = no limit)", "0");
  option_parser_register(opp, "-gpgpu_max_completed_cta", OPT_INT32,
                         &gpu_max_completed_cta_opt,
                         "terminates gpu simulation early (0 = no limit)", "0");
  option_parser_register(
      opp, "-gpgpu_runtime_stat", OPT_CSTR, &gpgpu_runtime_stat,
      "display runtime statistics such as dram utilization {<freq>:<flag>}",
      "10000:0");
  option_parser_register(opp, "-liveness_message_freq", OPT_INT64,
                         &liveness_message_freq,
                         "Minimum number of seconds between simulation "
                         "liveness messages (0 = always print)",
                         "1");
  option_parser_register(opp, "-gpgpu_compute_capability_major", OPT_UINT32,
                         &gpgpu_compute_capability_major,
                         "Major compute capability version number", "7");
  option_parser_register(opp, "-gpgpu_compute_capability_minor", OPT_UINT32,
                         &gpgpu_compute_capability_minor,
                         "Minor compute capability version number", "0");
  option_parser_register(opp, "-gpgpu_flush_l1_cache", OPT_BOOL,
                         &gpgpu_flush_l1_cache,
                         "Flush L1 cache at the end of each kernel call", "0");
  option_parser_register(opp, "-gpgpu_flush_l2_cache", OPT_BOOL,
                         &gpgpu_flush_l2_cache,
                         "Flush L2 cache at the end of each kernel call", "0");
  option_parser_register(
      opp, "-gpgpu_deadlock_detect", OPT_BOOL, &gpu_deadlock_detect,
      "Stop the simulation at deadlock (1=on (default), 0=off)", "1");
  option_parser_register(
      opp, "-gpgpu_ptx_instruction_classification", OPT_INT32,
      &(gpgpu_ctx->func_sim->gpgpu_ptx_instruction_classification),
      "if enabled will classify ptx instruction types per kernel (Max 255 "
      "kernels now)",
      "0");
  option_parser_register(
      opp, "-gpgpu_ptx_sim_mode", OPT_INT32,
      &(gpgpu_ctx->func_sim->g_ptx_sim_mode),
      "Select between Performance (default) or Functional simulation (1)", "0");
  option_parser_register(opp, "-gpgpu_clock_domains", OPT_CSTR,
                         &gpgpu_clock_domains,
                         "Clock Domain Frequencies in MhZ {<Core Clock>:<ICNT "
                         "Clock>:<L2 Clock>:<DRAM Clock>}",
                         "500.0:2000.0:2000.0:2000.0");
  option_parser_register(
      opp, "-gpgpu_l2_expected_bandwidth_TBp", OPT_DOUBLE,
      &l2_expected_bandwidth_tbps,
      "Nominal L2 bandwidth validation target in TB/s; parsed as config "
      "metadata and unused by the simulator timing model",
      "0");
  option_parser_register(
      opp, "-gpgpu_dram_expected_bandwidth_TBp", OPT_DOUBLE,
      &dram_expected_bandwidth_tbps,
      "Nominal DRAM bandwidth validation target in TB/s; parsed as config "
      "metadata and unused by the simulator timing model",
      "0");
  option_parser_register(
      opp, "-gpgpu_max_concurrent_kernel", OPT_INT32, &max_concurrent_kernel,
      "maximum kernels that can run concurrently on GPU, set this value "
      "according to max resident grids for your compute capability",
      "32");
  option_parser_register(
      opp, "-gpgpu_cflog_interval", OPT_INT32, &gpgpu_cflog_interval,
      "Interval between each snapshot in control flow logger", "0");
  option_parser_register(opp, "-visualizer_enabled", OPT_BOOL,
                         &g_visualizer_enabled,
                         "Turn on visualizer output (1=On, 0=Off)", "1");
  option_parser_register(opp, "-visualizer_outputfile", OPT_CSTR,
                         &g_visualizer_filename,
                         "Specifies the output log file for visualizer", NULL);
  option_parser_register(
      opp, "-visualizer_zlevel", OPT_INT32, &g_visualizer_zlevel,
      "Compression level of the visualizer output log (0=no comp, 9=highest)",
      "6");
  option_parser_register(opp, "-gpgpu_stack_size_limit", OPT_INT32,
                         &stack_size_limit, "GPU thread stack size", "1024");
  option_parser_register(opp, "-gpgpu_heap_size_limit", OPT_INT32,
                         &heap_size_limit, "GPU malloc heap size ", "8388608");
  option_parser_register(opp, "-gpgpu_runtime_sync_depth_limit", OPT_INT32,
                         &runtime_sync_depth_limit,
                         "GPU device runtime synchronize depth", "2");
  option_parser_register(opp, "-gpgpu_runtime_pending_launch_count_limit",
                         OPT_INT32, &runtime_pending_launch_count_limit,
                         "GPU device runtime pending launch count", "2048");
  option_parser_register(opp, "-trace_enabled", OPT_BOOL, &Trace::enabled,
                         "Turn on traces", "0");
  option_parser_register(opp, "-trace_components", OPT_CSTR, &Trace::config_str,
                         "comma seperated list of traces to enable. "
                         "Complete list found in trace_streams.tup. "
                         "Default none",
                         "none");
  option_parser_register(
      opp, "-trace_sampling_core", OPT_INT32, &Trace::sampling_core,
      "The core which is printed using CORE_GPPRINTF. Default 0", "0");
  option_parser_register(opp, "-trace_sampling_memory_partition", OPT_INT32,
                         &Trace::sampling_memory_partition,
                         "The memory partition which is printed using "
                         "MEMPART_GPPRINTF. Default -1 (i.e. all)",
                         "-1");
  gpgpu_ctx->stats->ptx_file_line_stats_options(opp);

  // Jin: kernel launch latency
  option_parser_register(opp, "-gpgpu_kernel_launch_latency", OPT_INT32,
                         &(gpgpu_ctx->device_runtime->g_kernel_launch_latency),
                         "Kernel launch latency in cycles. Default: 0", "0");
  option_parser_register(opp, "-gpgpu_cdp_enabled", OPT_BOOL,
                         &(gpgpu_ctx->device_runtime->g_cdp_enabled),
                         "Turn on CDP", "0");

  option_parser_register(opp, "-gpgpu_TB_launch_latency", OPT_INT32,
                         &(gpgpu_ctx->device_runtime->g_TB_launch_latency),
                         "thread block launch latency in cycles. Default: 0",
                         "0");
}

/////////////////////////////////////////////////////////////////////////////

void gpgpu_sim::launch(kernel_info_t *kinfo) {
  unsigned kernelID = kinfo->get_uid();
  unsigned long long streamID = kinfo->get_streamID();

  kernel_time_t kernel_time = {gpu_tot_sim_cycle + gpu_sim_cycle, 0};
  if (gpu_kernel_time.find(streamID) == gpu_kernel_time.end()) {
    std::map<unsigned, kernel_time_t> new_val;
    new_val.insert(std::pair<unsigned, kernel_time_t>(kernelID, kernel_time));
    gpu_kernel_time.insert(
        std::pair<unsigned long long, std::map<unsigned, kernel_time_t>>(
            streamID, new_val));
  } else {
    gpu_kernel_time.at(streamID).insert(
        std::pair<unsigned, kernel_time_t>(kernelID, kernel_time));
    ////////// assume same kernel ID do not appear more than once
  }

  unsigned cta_size = kinfo->threads_per_cta();
  if (cta_size > m_shader_config->n_thread_per_shader) {
    printf(
        "Execution error: Shader kernel CTA (block) size is too large for "
        "microarch config.\n");
    printf("                 CTA size (x*y*z) = %u, max supported = %u\n",
           cta_size, m_shader_config->n_thread_per_shader);
    printf(
        "                 => either change -gpgpu_shader argument in "
        "gpgpusim.config file or\n");
    printf(
        "                 modify the CUDA source to decrease the kernel block "
        "size.\n");
    abort();
  }

  // CRITICAL: Validate kernel shared memory usage against SHARED_MEM_SIZE_MAX
  // This check prevents address space corruption in generic addressing mode.
  // With large SM counts (e.g., 170 SMs), exceeding SHARED_MEM_SIZE_MAX will
  // cause generic address calculation to overflow into adjacent SM regions.
  // See docs/addressing_mode.md for details.
  unsigned static_smem = kinfo->static_shared_memory();
  unsigned dynamic_smem = kinfo->get_dynamic_smem();
  unsigned total_smem = static_smem + dynamic_smem;

  if (total_smem > SHARED_MEM_SIZE_MAX) {
    fprintf(stderr, "\n");
    fprintf(stderr, "================================================================================\n");
    fprintf(stderr, "GPGPU-Sim Kernel Launch ERROR: Shared memory exceeds maximum\n");
    fprintf(stderr, "================================================================================\n");
    fprintf(stderr, "\n");
    fprintf(stderr, "Kernel: %s\n", kinfo->name().c_str());
    fprintf(stderr, "\n");
    fprintf(stderr, "Shared memory required:\n");
    fprintf(stderr, "  Static:  %u bytes\n", static_smem);
    fprintf(stderr, "  Dynamic: %u bytes\n", dynamic_smem);
    fprintf(stderr, "  Total:   %u bytes (%u KB)\n", total_smem, total_smem / 1024);
    fprintf(stderr, "\n");
    fprintf(stderr, "Maximum supported: %llu bytes (%llu KB)\n",
            SHARED_MEM_SIZE_MAX, SHARED_MEM_SIZE_MAX / 1024);
    fprintf(stderr, "  Defined in: src/abstract_hardware_model.h\n");
    fprintf(stderr, "\n");
    fprintf(stderr, "Impact:\n");
    fprintf(stderr, "  Exceeding this limit will cause address space corruption in generic\n");
    fprintf(stderr, "  addressing mode. The shared memory region for this SM will overflow\n");
    fprintf(stderr, "  into adjacent SM's shared memory region, causing catastrophic data\n");
    fprintf(stderr, "  corruption and incorrect simulation results.\n");
    fprintf(stderr, "\n");
    fprintf(stderr, "To fix:\n");
    fprintf(stderr, "  Option 1: Reduce kernel shared memory usage\n");
    fprintf(stderr, "    - Reduce static shared memory in CUDA source (__shared__ variables)\n");
    fprintf(stderr, "    - Reduce dynamic shared memory in kernel launch (3rd <<<...>>> parameter)\n");
    fprintf(stderr, "\n");
    fprintf(stderr, "  Option 2: If you need more than %llu KB per SM:\n", SHARED_MEM_SIZE_MAX / 1024);
    fprintf(stderr, "    1. Increase SHARED_MEM_SIZE_MAX in src/abstract_hardware_model.h\n");
    fprintf(stderr, "    2. Increase GLOBAL_HEAP_START to accommodate larger address space\n");
    fprintf(stderr, "       (ensure GLOBAL_HEAP_START > SHARED_GENERIC_START)\n");
    fprintf(stderr, "    3. Rebuild GPGPU-Sim: make clean && make FLASH=1 -j\n");
    fprintf(stderr, "\n");
    fprintf(stderr, "See docs/addressing_mode.md for detailed explanation.\n");
    fprintf(stderr, "================================================================================\n");
    fflush(stderr);
    abort();
  }
  unsigned n = 0;
  for (n = 0; n < m_running_kernels.size(); n++) {
    if ((NULL == m_running_kernels[n]) || m_running_kernels[n]->done()) {
      m_running_kernels[n] = kinfo;
      break;
    }
  }
  assert(n < m_running_kernels.size());
}

bool gpgpu_sim::can_start_kernel() {
  for (unsigned n = 0; n < m_running_kernels.size(); n++) {
    if ((NULL == m_running_kernels[n]) || m_running_kernels[n]->done())
      return true;
  }
  return false;
}

bool gpgpu_sim::hit_max_cta_count() const {
  if (m_config.gpu_max_cta_opt != 0) {
    if ((gpu_tot_issued_cta + m_total_cta_launched) >= m_config.gpu_max_cta_opt)
      return true;
  }
  return false;
}

bool gpgpu_sim::kernel_more_cta_left(kernel_info_t *kernel) const {
  if (hit_max_cta_count()) return false;

  if (kernel && !kernel->no_more_ctas_to_run()) return true;

  return false;
}

bool gpgpu_sim::get_more_cta_left() const {
  if (hit_max_cta_count()) return false;

  for (unsigned n = 0; n < m_running_kernels.size(); n++) {
    if (m_running_kernels[n] && !m_running_kernels[n]->no_more_ctas_to_run())
      return true;
  }
  return false;
}

void gpgpu_sim::decrement_kernel_latency() {
  for (unsigned n = 0; n < m_running_kernels.size(); n++) {
    if (m_running_kernels[n] && m_running_kernels[n]->m_kernel_TB_latency)
      m_running_kernels[n]->m_kernel_TB_latency--;
  }
}

kernel_info_t *gpgpu_sim::select_kernel() {
  if (m_running_kernels[m_last_issued_kernel] &&
      !m_running_kernels[m_last_issued_kernel]->no_more_ctas_to_run() &&
      !m_running_kernels[m_last_issued_kernel]->m_kernel_TB_latency) {
    unsigned launch_uid = m_running_kernels[m_last_issued_kernel]->get_uid();
    if (std::find(m_executed_kernel_uids.begin(), m_executed_kernel_uids.end(),
                  launch_uid) == m_executed_kernel_uids.end()) {
      m_running_kernels[m_last_issued_kernel]->start_cycle =
          gpu_sim_cycle + gpu_tot_sim_cycle;
      m_executed_kernel_uids.push_back(launch_uid);
      m_executed_kernel_names.push_back(
          m_running_kernels[m_last_issued_kernel]->name());
    }
    return m_running_kernels[m_last_issued_kernel];
  }

  for (unsigned n = 0; n < m_running_kernels.size(); n++) {
    unsigned idx =
        (n + m_last_issued_kernel + 1) % m_config.max_concurrent_kernel;
    if (kernel_more_cta_left(m_running_kernels[idx]) &&
        !m_running_kernels[idx]->m_kernel_TB_latency) {
      m_last_issued_kernel = idx;
      m_running_kernels[idx]->start_cycle = gpu_sim_cycle + gpu_tot_sim_cycle;
      // record this kernel for stat print if it is the first time this kernel
      // is selected for execution
      unsigned launch_uid = m_running_kernels[idx]->get_uid();
      assert(std::find(m_executed_kernel_uids.begin(),
                       m_executed_kernel_uids.end(),
                       launch_uid) == m_executed_kernel_uids.end());
      m_executed_kernel_uids.push_back(launch_uid);
      m_executed_kernel_names.push_back(m_running_kernels[idx]->name());

      return m_running_kernels[idx];
    }
  }
  return NULL;
}

unsigned gpgpu_sim::finished_kernel() {
  if (m_finished_kernel.empty()) {
    last_streamID = -1;
    return 0;
  }
  unsigned result = m_finished_kernel.front();
  m_finished_kernel.pop_front();
  return result;
}

void gpgpu_sim::set_kernel_done(kernel_info_t *kernel) {
  // Idle SMs can be pre-bound without ever receiving a CTA (notably during
  // cluster dispatch). They never execute the last-CTA release path. Clear
  // these bindings before stream retirement deletes the kernel; allocator
  // reuse otherwise lets a later launch bypass select_kernel's latency gate.
  for (unsigned gpc = 0; gpc < m_shader_config->n_simt_clusters; ++gpc)
    for (unsigned core = 0; core < m_cluster[gpc]->num_cores(); ++core)
      m_cluster[gpc]->get_core(core)->clear_kernel_binding(kernel);
  unsigned uid = kernel->get_uid();
  last_uid = uid;
  unsigned long long streamID = kernel->get_streamID();
  last_streamID = streamID;
  gpu_kernel_time.at(streamID).at(uid).end_cycle =
      gpu_tot_sim_cycle + gpu_sim_cycle;
  m_finished_kernel.push_back(uid);
  std::vector<kernel_info_t *>::iterator k;
  for (k = m_running_kernels.begin(); k != m_running_kernels.end(); k++) {
    if (*k == kernel) {
      kernel->end_cycle = gpu_sim_cycle + gpu_tot_sim_cycle;
      printf("gpu_kernel_sim_cycle[%u] = %llu\n", uid,
             kernel->end_cycle - kernel->start_cycle);
      *k = NULL;
      break;
    }
  }
  assert(k != m_running_kernels.end());
}

void gpgpu_sim::stop_all_running_kernels() {
  std::vector<kernel_info_t *>::iterator k;
  for (k = m_running_kernels.begin(); k != m_running_kernels.end(); ++k) {
    if (*k != NULL) {       // If a kernel is active
      set_kernel_done(*k);  // Stop the kernel
      assert(*k == NULL);
    }
  }
}

void exec_gpgpu_sim::createSIMTCluster() {
  m_cluster = new simt_core_cluster *[m_shader_config->n_simt_clusters];
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    m_cluster[i] = new exec_simt_core_cluster(
        this, i, m_shader_config, m_memory_config, m_shader_stats, m_mem_stats);
}

// SST get its own simt_cluster
void sst_gpgpu_sim::createSIMTCluster() {
  m_cluster = new simt_core_cluster *[m_shader_config->n_simt_clusters];
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    m_cluster[i] = new sst_simt_core_cluster(
        this, i, m_shader_config, m_memory_config, m_shader_stats, m_mem_stats);
  // SST still indexes one shader port per GPC. Unsupported until a per-SM
  // adapter exists.
  SST_gpgpu_reply_buffer.resize(m_shader_config->n_simt_clusters);
}

gpgpu_sim::gpgpu_sim(const gpgpu_sim_config &config, gpgpu_context *ctx)
    : gpgpu_t(config, ctx), m_config(config) {
  gpgpu_ctx = ctx;
  m_shader_config = &m_config.m_shader_config;
  m_memory_config = &m_config.m_memory_config;
  ctx->ptx_parser->set_ptx_warp_size(m_shader_config);
  ptx_file_line_stats_create_exposed_latency_tracker(m_config.num_shader());

#ifdef GPGPUSIM_POWER_MODEL
  m_gpgpusim_wrapper = new gpgpu_sim_wrapper(
      config.g_power_simulation_enabled, config.g_power_config_name,
      config.g_power_simulation_mode, config.g_dvfs_enabled);
#endif

  m_shader_stats = new shader_core_stats(m_shader_config);
  // m_memory_stats = new memory_stats_t(m_config.num_shader(), m_shader_config,
  //                                     m_memory_config, this);
  m_mem_stats = new memory_stats_manager_t(
      m_config.num_shader(), m_memory_config, m_shader_config, this);
  average_pipeline_duty_cycle = (float *)malloc(sizeof(float));
  active_sms = (float *)malloc(sizeof(float));
  m_power_stats =
      new power_stat_t(m_shader_config, average_pipeline_duty_cycle, active_sms,
                       m_shader_stats, m_memory_config, m_mem_stats);

  gpu_sim_insn = 0;
  gpu_tot_sim_insn = 0;
  gpu_tot_issued_cta = 0;
  gpu_completed_cta = 0;
  m_total_cta_launched = 0;
  m_stuck_cta_dump_done = false;
  m_stuck_cta_dump_last_completed = ~(0ull);
  gpu_deadlock = false;

  gpu_stall_dramfull = 0;
  gpu_stall_icnt2sh = 0;
  partiton_reqs_in_parallel = 0;
  partiton_reqs_in_parallel_total = 0;
  partiton_reqs_in_parallel_util = 0;
  partiton_reqs_in_parallel_util_total = 0;
  gpu_sim_cycle_parition_util = 0;
  gpu_tot_sim_cycle_parition_util = 0;
  partiton_replys_in_parallel = 0;
  partiton_replys_in_parallel_total = 0;
  m_l2_request_ingress_budgets.resize(m_memory_config->m_n_mem_sub_partition);
  m_l2_response_egress_budgets.resize(m_memory_config->m_n_mem_sub_partition);
  m_l2_request_ingress_stats.resize(m_memory_config->m_n_mem_sub_partition);
  m_l2_response_egress_stats.resize(m_memory_config->m_n_mem_sub_partition);
  last_streamID = -1;

  gpu_kernel_time.clear();

  // TODO: somehow move this logic to the sst_gpgpu_sim constructor?
  if (!m_config.is_SST_mode()) {
    // Init memory if not in SST mode
    m_memory_partition_unit =
        new memory_partition_unit *[m_memory_config->m_n_mem];
    m_memory_sub_partition =
        new memory_sub_partition *[m_memory_config->m_n_mem_sub_partition];
    for (unsigned i = 0; i < m_memory_config->m_n_mem; i++) {
      m_memory_partition_unit[i] =
          new memory_partition_unit(i, m_memory_config, m_mem_stats, this);
      for (unsigned p = 0;
           p < m_memory_config->m_n_sub_partition_per_memory_channel; p++) {
        unsigned submpid =
            i * m_memory_config->m_n_sub_partition_per_memory_channel + p;
        m_memory_sub_partition[submpid] =
            m_memory_partition_unit[i]->get_sub_partition(p);
      }
    }

    icnt_wrapper_init();
    icnt_create(m_shader_config->num_shader(),
                m_memory_config->m_n_mem_sub_partition);
  }

  /**
   * ! GemForge
   */
#ifdef FLASH_GEM_FORGE
  if (flashgpu_env_bool("FLASHGPU_GEM5_ENABLE", false)) {
    const char *flashgpu_top_env = getenv("FLASHGPU_GEM5_TOP");
    const char *gem_forge_top_env = getenv("GEM_FORGE_TOP");
    std::string gem5_top;
    if (flashgpu_top_env && flashgpu_top_env[0]) {
      gem5_top = flashgpu_top_env;
    } else if (gem_forge_top_env && gem_forge_top_env[0]) {
      gem5_top = gem_forge_top_env;
    } else {
      gem5_top = "/gem-forge-stack";
    }

    const std::string gem5_config_dir =
        gem5_top + "/gem5/configs/example/gem_forge";
    const char *gem5_config_file_env = getenv("FLASHGPU_GEM5_CONFIG_FILE");
    const char *gem5_config_name_env = getenv("FLASHGPU_GEM5_CONFIG_NAME");
    std::string gem5_config_file;
    if (gem5_config_file_env && gem5_config_file_env[0]) {
      gem5_config_file = gem5_config_file_env;
    } else if (gem5_config_name_env && gem5_config_name_env[0]) {
      gem5_config_file = gem5_config_dir + "/" + gem5_config_name_env;
    } else {
      gem5_config_file =
          gem5_config_dir + "/example_config_crossbar_garnet.txt";
    }
    printf("FLASHGPU_GEM5_ENABLE=1; using gem5 config file: %s\n",
           gem5_config_file.c_str());

    std::vector<std::string> gem5_args = {gem5_config_file};
    m_gem5_wrapper = std::make_unique<flash_gpgpu_sim::Gem5Wrapper>(
        gem5_config_dir + "/run.py", gem5_args);

    m_gem5_wrapper->initialize();

    m_gem5_mem_subsys = std::make_shared<flash_gpgpu_sim::Gem5MemSubsystem>(
        m_gem5_wrapper->getSystem(), m_gem5_wrapper->getGPGPUSimRequestors(),
        m_shader_config->gmem_skip_L1D);

    m_gem5_mem_subsys->registerGPGPUSimInterconnectInterface();
  } else {
    printf("FLASHGPU_GEM5_ENABLE=0; using FlashGPU-Sim standalone memory "
           "system.\n");
  }
#endif

  time_vector_create(NUM_MEM_REQ_STAT);
  fprintf(stdout,
          "GPGPU-Sim uArch: performance model initialization complete.\n");

  m_running_kernels.resize(config.max_concurrent_kernel, NULL);
  m_last_issued_kernel = 0;
  m_last_cluster_issue = m_shader_config->n_simt_clusters -
                         1;  // this causes first launch to use simt cluster 0
  *average_pipeline_duty_cycle = 0;
  *active_sms = 0;

  last_liveness_message_time = 0;

  // Jin: functional simulation for CDP
  m_functional_sim = false;
  m_functional_sim_kernel = NULL;
}

void sst_gpgpu_sim::SST_receive_mem_reply(unsigned core_id, void *mem_req) {
  assert(core_id < m_shader_config->n_simt_clusters);
  mem_fetch *mf = (mem_fetch *)mem_req;

  (SST_gpgpu_reply_buffer[core_id]).push_back(mf);
}

mem_fetch *sst_gpgpu_sim::SST_pop_mem_reply(unsigned core_id) {
  if (SST_gpgpu_reply_buffer[core_id].size() > 0) {
    mem_fetch *temp = SST_gpgpu_reply_buffer[core_id].front();
    SST_gpgpu_reply_buffer[core_id].pop_front();
    return temp;
  } else
    return NULL;
}

int gpgpu_sim::shared_mem_size() const {
  return m_shader_config->gpgpu_shmem_size;
}

int gpgpu_sim::shared_mem_per_block() const {
  return m_shader_config->gpgpu_shmem_per_block;
}

int gpgpu_sim::shared_mem_per_block_optin() const {
  unsigned optin = m_shader_config->gpgpu_shmem_per_block_optin;
  return optin == 0 ? shared_mem_per_block() : optin;
}

int gpgpu_sim::num_registers_per_core() const {
  return m_shader_config->gpgpu_shader_registers;
}

int gpgpu_sim::num_registers_per_block() const {
  return m_shader_config->gpgpu_registers_per_block;
}

int gpgpu_sim::wrp_size() const { return m_shader_config->warp_size; }

int gpgpu_sim::shader_clock() const { return m_config.core_freq / 1000; }

int gpgpu_sim::max_cta_per_core() const {
  return m_shader_config->max_cta_per_core;
}

int gpgpu_sim::get_max_cta(const kernel_info_t &k) const {
  return m_shader_config->max_cta(k);
}

void gpgpu_sim::set_prop(cudaDeviceProp *prop) { m_cuda_properties = prop; }

int gpgpu_sim::compute_capability_major() const {
  return m_config.gpgpu_compute_capability_major;
}

int gpgpu_sim::compute_capability_minor() const {
  return m_config.gpgpu_compute_capability_minor;
}

const struct cudaDeviceProp *gpgpu_sim::get_prop() const {
  return m_cuda_properties;
}

enum divergence_support_t gpgpu_sim::simd_model() const {
  return m_shader_config->model;
}

void gpgpu_sim_config::init_clock_domains(void) {
  sscanf(gpgpu_clock_domains, "%lf:%lf:%lf:%lf", &core_freq, &icnt_freq,
         &l2_freq, &dram_freq);
  core_freq = core_freq MhZ;
  icnt_freq = icnt_freq MhZ;
  l2_freq = l2_freq MhZ;
  dram_freq = dram_freq MhZ;
  core_period = 1 / core_freq;
  icnt_period = 1 / icnt_freq;
  dram_period = 1 / dram_freq;
  l2_period = 1 / l2_freq;
  printf("GPGPU-Sim uArch: clock freqs: %lf:%lf:%lf:%lf\n", core_freq,
         icnt_freq, l2_freq, dram_freq);
  printf("GPGPU-Sim uArch: clock periods: %.20lf:%.20lf:%.20lf:%.20lf\n",
         core_period, icnt_period, l2_period, dram_period);
}

void gpgpu_sim::reinit_clock_domains(void) {
  core_time = 0;
  dram_time = 0;
  icnt_time = 0;
  l2_time = 0;
  next_sim_time = 0;
  prev_sim_time = 0;
}

bool gpgpu_sim::active() {
  if (m_config.gpu_max_cycle_opt &&
      (gpu_tot_sim_cycle + gpu_sim_cycle) >= m_config.gpu_max_cycle_opt)
    return false;
  if (m_config.gpu_max_insn_opt &&
      (gpu_tot_sim_insn + gpu_sim_insn) >= m_config.gpu_max_insn_opt)
    return false;
  if (m_config.gpu_max_cta_opt &&
      (gpu_tot_issued_cta >= m_config.gpu_max_cta_opt))
    return false;
  if (m_config.gpu_max_completed_cta_opt &&
      (gpu_completed_cta >= m_config.gpu_max_completed_cta_opt))
    return false;
  if (m_config.gpu_deadlock_detect && gpu_deadlock) return false;
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    if (m_cluster[i]->get_not_completed() > 0) return true;
  ;
  for (unsigned i = 0; i < m_memory_config->m_n_mem; i++)
    if (m_memory_partition_unit[i]->busy() > 0) return true;
  ;
  if (icnt_busy()) return true;
  if (get_more_cta_left()) return true;
  return false;
}

bool sst_gpgpu_sim::active() {
  if (m_config.gpu_max_cycle_opt &&
      (gpu_tot_sim_cycle + gpu_sim_cycle) >= m_config.gpu_max_cycle_opt)
    return false;
  if (m_config.gpu_max_insn_opt &&
      (gpu_tot_sim_insn + gpu_sim_insn) >= m_config.gpu_max_insn_opt)
    return false;
  if (m_config.gpu_max_cta_opt &&
      (gpu_tot_issued_cta >= m_config.gpu_max_cta_opt))
    return false;
  if (m_config.gpu_max_completed_cta_opt &&
      (gpu_completed_cta >= m_config.gpu_max_completed_cta_opt))
    return false;
  if (m_config.gpu_deadlock_detect && gpu_deadlock) return false;
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    if (m_cluster[i]->get_not_completed() > 0) return true;
  if (get_more_cta_left()) return true;
  return false;
}

void gpgpu_sim::init() {
  // run a CUDA grid on the GPU microarchitecture simulator
  gpu_sim_cycle = 0;
  gpu_sim_insn = 0;
  last_gpu_sim_insn = 0;
  last_gpu_async_progress = gpu_async_progress_signature();
  m_total_cta_launched = 0;
  gpu_completed_cta = 0;
  m_stuck_cta_dump_done = false;
  m_stuck_cta_dump_last_completed = ~(0ull);
  partiton_reqs_in_parallel = 0;
  partiton_replys_in_parallel = 0;
  partiton_reqs_in_parallel_util = 0;
  gpu_sim_cycle_parition_util = 0;

// McPAT initialization function. Called on first launch of GPU
#ifdef GPGPUSIM_POWER_MODEL
  if (m_config.g_power_simulation_enabled) {
    init_mcpat(m_config, m_gpgpusim_wrapper, m_config.gpu_stat_sample_freq,
               gpu_tot_sim_insn, gpu_sim_insn);
  }
#endif

  reinit_clock_domains();
  gpgpu_ctx->func_sim->set_param_gpgpu_num_shaders(m_config.num_shader());
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    m_cluster[i]->reinit();
  m_shader_stats->new_grid();
  // initialize the control-flow, memory access, memory latency logger
  if (m_config.g_visualizer_enabled) {
    create_thread_CFlogger(gpgpu_ctx, m_config.num_shader(),
                           m_shader_config->n_thread_per_shader, 0,
                           m_config.gpgpu_cflog_interval);
  }
  shader_CTA_count_create(m_config.num_shader(), m_config.gpgpu_cflog_interval);
  if (m_config.gpgpu_cflog_interval != 0) {
    insn_warp_occ_create(m_config.num_shader(), m_shader_config->warp_size);
    shader_warp_occ_create(m_config.num_shader(), m_shader_config->warp_size,
                           m_config.gpgpu_cflog_interval);
    shader_mem_acc_create(m_config.num_shader(), m_memory_config->m_n_mem, 4,
                          m_config.gpgpu_cflog_interval);
    shader_mem_lat_create(m_config.num_shader(), m_config.gpgpu_cflog_interval);
    shader_cache_access_create(m_config.num_shader(), 3,
                               m_config.gpgpu_cflog_interval);
    set_spill_interval(m_config.gpgpu_cflog_interval * 40);
  }

  if (g_network_mode) icnt_init();
}

void gpgpu_sim::update_stats() {
  m_mem_stats->get_stats()->memlatstat_lat_pw();
  gpu_tot_sim_cycle += gpu_sim_cycle;
  gpu_tot_sim_insn += gpu_sim_insn;
  gpu_tot_issued_cta += m_total_cta_launched;
  partiton_reqs_in_parallel_total += partiton_reqs_in_parallel;
  partiton_replys_in_parallel_total += partiton_replys_in_parallel;
  partiton_reqs_in_parallel_util_total += partiton_reqs_in_parallel_util;
  gpu_tot_sim_cycle_parition_util += gpu_sim_cycle_parition_util;
  gpu_tot_occupancy += gpu_occupancy;

  gpu_sim_cycle = 0;
  partiton_reqs_in_parallel = 0;
  partiton_replys_in_parallel = 0;
  partiton_reqs_in_parallel_util = 0;
  gpu_sim_cycle_parition_util = 0;
  gpu_sim_insn = 0;
  m_total_cta_launched = 0;
  gpu_completed_cta = 0;
  m_stuck_cta_dump_done = false;
  m_stuck_cta_dump_last_completed = ~(0ull);
  gpu_occupancy = occupancy_stats();
}

PowerscalingCoefficients *gpgpu_sim::get_scaling_coeffs() {
  return m_gpgpusim_wrapper->get_scaling_coeffs();
}

void gpgpu_sim::print_stats(unsigned long long streamID) {
  gpgpu_ctx->stats->ptx_file_line_stats_write_file();
  gpu_print_stat(streamID);

  const char *dsm_stats = getenv("FLASHGPU_DSM_STATS");
  if (dsm_stats && dsm_stats[0] && dsm_stats[0] != '0') {
    printf("DSM_ROUTE_STATS_BEGIN clusters=%u enabled=%u\n", m_config.num_cluster(),
           m_shader_config->gpgpu_dsm_enable ? 1u : 0u);
    for (unsigned i = 0; i < m_config.num_cluster(); ++i) {
      printf("DSM_ROUTE_STATS_CLUSTER id=%u\n", i);
      if (auto *endpoint = m_cluster[i]->get_dsm_endpoint())
        endpoint->display_state(stdout);
    }
    printf("DSM_ROUTE_STATS_END\n");
  }

  if (g_network_mode) {
    printf(
        "----------------------------Interconnect-DETAILS----------------------"
        "----------\n");
    icnt_display_stats();
    icnt_display_overall_stats();
    printf(
        "----------------------------END-of-Interconnect-DETAILS---------------"
        "----------\n");
  }

#if defined(FLASH_GEM_FORGE)
  if (m_gem5_wrapper) {
    m_gem5_wrapper->dumpStats();
  }
#endif
}

void gpgpu_sim::deadlock_check() {
  if (m_config.gpu_deadlock_detect && gpu_deadlock) {
    fflush(stdout);
    printf(
        "\n\nGPGPU-Sim uArch: ERROR ** deadlock detected: last writeback core "
        "%u @ gpu_sim_cycle %u (+ gpu_tot_sim_cycle %u) (%u cycles ago)\n",
        gpu_sim_insn_last_update_sid, (unsigned)gpu_sim_insn_last_update,
        (unsigned)(gpu_tot_sim_cycle - gpu_sim_cycle),
        (unsigned)(gpu_sim_cycle - gpu_sim_insn_last_update));
    unsigned num_cores = 0;
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
      unsigned not_completed = m_cluster[i]->get_not_completed();
      if (not_completed) {
        if (!num_cores) {
          printf(
              "GPGPU-Sim uArch: DEADLOCK  shader cores no longer committing "
              "instructions [core(# threads)]:\n");
          printf("GPGPU-Sim uArch: DEADLOCK  ");
          m_cluster[i]->print_not_completed(stdout);
        } else if (num_cores < 8) {
          m_cluster[i]->print_not_completed(stdout);
        } else if (num_cores >= 8) {
          printf(" + others ... ");
        }
        num_cores += m_cluster[i]->num_cores();
      }
    }
    printf("\n");
    for (unsigned i = 0; i < m_memory_config->m_n_mem; i++) {
      bool busy = m_memory_partition_unit[i]->busy();
      if (busy)
        printf("GPGPU-Sim uArch DEADLOCK:  memory partition %u busy\n", i);
    }
    if (icnt_busy()) {
      printf("GPGPU-Sim uArch DEADLOCK:  iterconnect contains traffic\n");
      icnt_display_state(stdout);
    }
    const char *deadlock_dump = getenv("FLASHGPU_SIM_DEADLOCK_DUMP");
    if (deadlock_dump != NULL && deadlock_dump[0] != '\0' &&
        deadlock_dump[0] != '0') {
      unsigned dump_core = gpu_sim_insn_last_update_sid;
      const char *deadlock_dump_core =
          getenv("FLASHGPU_SIM_DEADLOCK_DUMP_CORE");
      if (deadlock_dump_core != NULL && deadlock_dump_core[0] != '\0') {
        char *end = NULL;
        const unsigned long requested =
            strtoul(deadlock_dump_core, &end, 0);
        if (end != deadlock_dump_core && *end == '\0' &&
            requested < m_shader_config->num_shader()) {
          dump_core = static_cast<unsigned>(requested);
        }
      }
      printf("GPGPU-Sim uArch DEADLOCK: dumping shader pipeline for core %u\n",
             dump_core);
      dump_pipeline(1, dump_core, 0);
    }
    printf(
        "\nRe-run the simulator in gdb and use debug routines in .gdbinit to "
        "debug this\n");
    fflush(stdout);
    abort();
  }
}

/// printing the names and uids of a set of executed kernels (usually there is
/// only one)
std::string gpgpu_sim::executed_kernel_info_string() {
  std::stringstream statout;

  statout << "kernel_name = ";
  for (unsigned int k = 0; k < m_executed_kernel_names.size(); k++) {
    statout << m_executed_kernel_names[k] << " ";
  }
  statout << std::endl;
  statout << "kernel_launch_uid = ";
  for (unsigned int k = 0; k < m_executed_kernel_uids.size(); k++) {
    statout << m_executed_kernel_uids[k] << " ";
  }
  statout << std::endl;

  return statout.str();
}

std::string gpgpu_sim::executed_kernel_name() {
  std::stringstream statout;
  if (m_executed_kernel_names.size() == 1)
    statout << m_executed_kernel_names[0];
  else {
    for (unsigned int k = 0; k < m_executed_kernel_names.size(); k++) {
      statout << m_executed_kernel_names[k] << " ";
    }
  }
  return statout.str();
}
void gpgpu_sim::set_cache_config(std::string kernel_name,
                                 FuncCache cacheConfig) {
  m_special_cache_config[kernel_name] = cacheConfig;
}

FuncCache gpgpu_sim::get_cache_config(std::string kernel_name) {
  for (std::map<std::string, FuncCache>::iterator iter =
           m_special_cache_config.begin();
       iter != m_special_cache_config.end(); iter++) {
    std::string kernel = iter->first;
    if (kernel_name.compare(kernel) == 0) {
      return iter->second;
    }
  }
  return (FuncCache)0;
}

bool gpgpu_sim::has_special_cache_config(std::string kernel_name) {
  for (std::map<std::string, FuncCache>::iterator iter =
           m_special_cache_config.begin();
       iter != m_special_cache_config.end(); iter++) {
    std::string kernel = iter->first;
    if (kernel_name.compare(kernel) == 0) {
      return true;
    }
  }
  return false;
}

void gpgpu_sim::set_kernel_max_dynamic_smem(std::string kernel_name,
                                            unsigned bytes,
                                            unsigned static_smem) {
  m_kernel_max_dynamic_smem[kernel_name] = bytes;
  m_kernel_min_smem_for_max_dynamic[kernel_name] = static_smem + bytes;
}

bool gpgpu_sim::has_kernel_max_dynamic_smem(std::string kernel_name) {
  return m_kernel_max_dynamic_smem.find(kernel_name) !=
         m_kernel_max_dynamic_smem.end();
}

unsigned gpgpu_sim::get_kernel_max_dynamic_smem(std::string kernel_name) {
  std::map<std::string, unsigned>::const_iterator it =
      m_kernel_max_dynamic_smem.find(kernel_name);
  if (it == m_kernel_max_dynamic_smem.end()) return 0;
  return it->second;
}

void gpgpu_sim::apply_kernel_max_dynamic_smem(std::string kernel_name) {
  if (!has_kernel_max_dynamic_smem(kernel_name)) return;

  unsigned requested = get_kernel_max_dynamic_smem(kernel_name);
  unsigned required = requested;
  std::map<std::string, unsigned>::const_iterator required_it =
      m_kernel_min_smem_for_max_dynamic.find(kernel_name);
  if (required_it != m_kernel_min_smem_for_max_dynamic.end()) {
    required = std::max(required, required_it->second);
  }
  unsigned target = std::max(m_shader_config->gpgpu_shmem_size, required);
  bool applied_occupancy_policy = false;
  bool has_explicit_carveout =
      has_kernel_preferred_shared_carveout(kernel_name) &&
      get_kernel_preferred_shared_carveout(kernel_name) >= 0;

  if (m_shader_config->max_dynamic_smem_prefer_occupancy_carveout &&
      !has_explicit_carveout && required > 0 &&
      m_shader_config->adaptive_cache_config &&
      !m_shader_config->shmem_opt_list.empty()) {
    unsigned max_carveout = m_shader_config->shmem_opt_list.back();
    unsigned target_ctas = max_carveout / required;
    if (target_ctas == 0) target_ctas = 1;
    target = std::max(target, target_ctas * required);
    applied_occupancy_policy = true;
  }

  if (m_shader_config->adaptive_cache_config &&
      !m_shader_config->shmem_opt_list.empty()) {
    std::vector<unsigned>::const_iterator it = std::lower_bound(
        m_shader_config->shmem_opt_list.begin(),
        m_shader_config->shmem_opt_list.end(), target);
    if (it != m_shader_config->shmem_opt_list.end()) {
      target = *it;
    } else {
      target = m_shader_config->shmem_opt_list.back();
    }
  }

  if (target != m_shader_config->gpgpu_shmem_size) {
    if (applied_occupancy_policy) {
      printf("GPGPU-Sim: Apply max dynamic shared memory occupancy carveout "
             "policy for '%s': requested=%u, required_block_smem=%u, "
             "shmem_size=%u\n",
             kernel_name.c_str(), requested, required, target);
    } else {
      printf("GPGPU-Sim: Apply kernel max dynamic shared memory opt-in for "
             "'%s': requested=%u, required_block_smem=%u, shmem_size=%u\n",
             kernel_name.c_str(), requested, required, target);
    }
  }
  m_shader_config->gpgpu_shmem_size = target;
}

void gpgpu_sim::set_kernel_preferred_shared_carveout(std::string kernel_name,
                                                     int carveout) {
  m_kernel_preferred_shared_carveout[kernel_name] = carveout;
}

bool gpgpu_sim::has_kernel_preferred_shared_carveout(std::string kernel_name) {
  return m_kernel_preferred_shared_carveout.find(kernel_name) !=
         m_kernel_preferred_shared_carveout.end();
}

int gpgpu_sim::get_kernel_preferred_shared_carveout(std::string kernel_name) {
  std::map<std::string, int>::const_iterator it =
      m_kernel_preferred_shared_carveout.find(kernel_name);
  if (it == m_kernel_preferred_shared_carveout.end()) return -1;
  return it->second;
}

void gpgpu_sim::apply_kernel_preferred_shared_carveout(
    std::string kernel_name) {
  if (!has_kernel_preferred_shared_carveout(kernel_name)) return;

  int carveout = get_kernel_preferred_shared_carveout(kernel_name);
  if (carveout < 0) return;

  unsigned max_shared = m_shader_config->gpgpu_shmem_size;
  if (m_shader_config->adaptive_cache_config &&
      !m_shader_config->shmem_opt_list.empty()) {
    max_shared = m_shader_config->shmem_opt_list.back();
  }

  unsigned target =
      (unsigned)(((unsigned long long)max_shared * (unsigned)carveout + 99) /
                 100);
  if (m_shader_config->adaptive_cache_config &&
      !m_shader_config->shmem_opt_list.empty()) {
    std::vector<unsigned>::const_iterator it = std::lower_bound(
        m_shader_config->shmem_opt_list.begin(),
        m_shader_config->shmem_opt_list.end(), target);
    if (it != m_shader_config->shmem_opt_list.end()) {
      target = *it;
    } else {
      target = m_shader_config->shmem_opt_list.back();
    }
  }

  if (target != m_shader_config->gpgpu_shmem_size) {
    printf("GPGPU-Sim: Apply kernel preferred shared memory carveout for "
           "'%s': carveout=%d%%, shmem_size=%u\n",
           kernel_name.c_str(), carveout, target);
  }
  m_shader_config->gpgpu_shmem_size = target;
}

void gpgpu_sim::set_cache_config(std::string kernel_name) {
  if (has_special_cache_config(kernel_name)) {
    change_cache_config(get_cache_config(kernel_name));
  } else {
    change_cache_config(FuncCachePreferNone);
  }
  apply_kernel_preferred_shared_carveout(kernel_name);
  apply_kernel_max_dynamic_smem(kernel_name);
}

void gpgpu_sim::change_cache_config(FuncCache cache_config) {
  if (cache_config != m_shader_config->m_L1D_config.get_cache_status()) {
    printf("FLUSH L1 Cache at configuration change between kernels\n");
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
      m_cluster[i]->cache_invalidate();
    }
  }

  switch (cache_config) {
    case FuncCachePreferNone:
      m_shader_config->m_L1D_config.init(
          m_shader_config->m_L1D_config.m_config_string, FuncCachePreferNone);
      m_shader_config->gpgpu_shmem_size =
          m_shader_config->gpgpu_shmem_sizeDefault;
      break;
    case FuncCachePreferL1:
      if ((m_shader_config->m_L1D_config.m_config_stringPrefL1 == NULL) ||
          (m_shader_config->gpgpu_shmem_sizePrefL1 == (unsigned)-1)) {
        printf("WARNING: missing Preferred L1 configuration\n");
        m_shader_config->m_L1D_config.init(
            m_shader_config->m_L1D_config.m_config_string, FuncCachePreferNone);
        m_shader_config->gpgpu_shmem_size =
            m_shader_config->gpgpu_shmem_sizeDefault;

      } else {
        m_shader_config->m_L1D_config.init(
            m_shader_config->m_L1D_config.m_config_stringPrefL1,
            FuncCachePreferL1);
        m_shader_config->gpgpu_shmem_size =
            m_shader_config->gpgpu_shmem_sizePrefL1;
      }
      break;
    case FuncCachePreferShared:
      if ((m_shader_config->m_L1D_config.m_config_stringPrefShared == NULL) ||
          (m_shader_config->gpgpu_shmem_sizePrefShared == (unsigned)-1)) {
        printf("WARNING: missing Preferred L1 configuration\n");
        m_shader_config->m_L1D_config.init(
            m_shader_config->m_L1D_config.m_config_string, FuncCachePreferNone);
        m_shader_config->gpgpu_shmem_size =
            m_shader_config->gpgpu_shmem_sizeDefault;
      } else {
        m_shader_config->m_L1D_config.init(
            m_shader_config->m_L1D_config.m_config_stringPrefShared,
            FuncCachePreferShared);
        m_shader_config->gpgpu_shmem_size =
            m_shader_config->gpgpu_shmem_sizePrefShared;
      }
      break;
    default:
      break;
  }
}

void gpgpu_sim::clear_executed_kernel_info() {
  m_executed_kernel_names.clear();
  m_executed_kernel_uids.clear();
}

void gpgpu_sim::gpu_print_stat(unsigned long long streamID) {
  FILE *statfout = stdout;

  std::string kernel_info_str = executed_kernel_info_string();
  fprintf(statfout, "%s", kernel_info_str.c_str());

  printf("kernel_stream_id = %llu\n", streamID);

  printf("gpu_sim_cycle = %lld\n", gpu_sim_cycle);
  printf("gpu_sim_insn = %lld\n", gpu_sim_insn);
  printf("gpu_ipc = %12.4f\n", (float)gpu_sim_insn / gpu_sim_cycle);
  printf("gpu_tot_sim_cycle = %lld\n", gpu_tot_sim_cycle + gpu_sim_cycle);
  printf("gpu_tot_sim_insn = %lld\n", gpu_tot_sim_insn + gpu_sim_insn);
  printf("gpu_tot_ipc = %12.4f\n", (float)(gpu_tot_sim_insn + gpu_sim_insn) /
                                       (gpu_tot_sim_cycle + gpu_sim_cycle));
  printf("gpu_tot_issued_cta = %lld\n",
         gpu_tot_issued_cta + m_total_cta_launched);
  printf("gpu_occupancy = %.4f%% \n", gpu_occupancy.get_occ_fraction() * 100);
  printf("gpu_tot_occupancy = %.4f%% \n",
         (gpu_occupancy + gpu_tot_occupancy).get_occ_fraction() * 100);

  fprintf(statfout, "max_total_param_size = %llu\n",
          gpgpu_ctx->device_runtime->g_max_total_param_size);

  // performance counter for stalls due to congestion.
  printf("gpu_stall_dramfull = %d\n", gpu_stall_dramfull);
  for (unsigned i = 0; i < m_memory_config->m_n_mem; ++i) {
    m_memory_partition_unit[i]->print_locality_stat(stdout);
  }
  unsigned long long mem_sub_part_full_stats
      [NUM_MEM_SUB_PARTITION_FULL_STATS] = {};
  for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; i++) {
    m_memory_sub_partition[i]->accumulate_full_state_stats(
        mem_sub_part_full_stats);
  }
  printf("memory_sub_partition_full_breakdown:\n");
  for (unsigned i = 0; i < NUM_MEM_SUB_PARTITION_FULL_STATS; i++) {
    printf("\tmemory_sub_partition_full_breakdown[%s] = %llu\n",
           mem_sub_partition_full_stat_str(
               static_cast<mem_sub_partition_full_stat>(i)),
           mem_sub_part_full_stats[i]);
  }
  if (l2_multi_issue_port_model_enabled(
          m_memory_config->l2_multi_issue_port_model)) {
    l2_multi_issue_port_stats l2_port_stats;
    for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; i++) {
      m_memory_sub_partition[i]->accumulate_l2_multi_issue_port_stats(
          l2_port_stats);
    }
    printf("L2_multi_issue_lookup_accepted_sectors = %llu\n",
           l2_port_stats.lookup_accepted_sectors);
    printf("L2_multi_issue_data_port_accepted_sectors = %llu\n",
           l2_port_stats.data_port_accepted_sectors);
    printf("L2_multi_issue_data_port_hit_sectors = %llu\n",
           l2_port_stats.data_port_hit_sectors);
    printf("L2_multi_issue_data_port_miss_read_sectors = %llu\n",
           l2_port_stats.data_port_miss_read_sectors);
    printf("L2_multi_issue_data_port_fill_sectors = %llu\n",
           l2_port_stats.data_port_fill_sectors);
    printf("L2_multi_issue_data_port_dirty_eviction_sectors = %llu\n",
           l2_port_stats.data_port_dirty_eviction_sectors);
    printf("L2_multi_issue_fill_port_accepted_sectors = %llu\n",
           l2_port_stats.fill_port_accepted_sectors);
    printf("L2_multi_issue_lookup_width_stall_cycles = %llu\n",
           l2_port_stats.lookup_width_stall_cycles);
    printf("L2_multi_issue_data_port_width_stall_cycles = %llu\n",
           l2_port_stats.data_port_width_stall_cycles);
    printf("L2_multi_issue_fill_port_width_stall_cycles = %llu\n",
           l2_port_stats.fill_port_width_stall_cycles);
  }
  unsigned long long l2_partition_remote_accesses = 0;
  unsigned long long l2_partition_extra_latency_cycles = 0;
  rop_delay_output_service_stats rop_delay_output_total;
  for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; i++) {
    m_memory_sub_partition[i]->accumulate_l2_partition_stats(
        l2_partition_remote_accesses, l2_partition_extra_latency_cycles);
    m_memory_sub_partition[i]->accumulate_rop_delay_output_stats(
        rop_delay_output_total);
  }
  printf("l2_partition_remote_accesses = %llu\n",
         l2_partition_remote_accesses);
  printf("l2_partition_extra_latency_cycles = %llu\n",
         l2_partition_extra_latency_cycles);
  rop_delay_output_total.print(statfout, "gpgpu_l2_rop_delay_output");
  memory_transport_service_stats l2_request_ingress_total;
  memory_transport_service_stats l2_response_egress_total;
  memory_transport_service_stats cluster_response_ingress_total;
  memory_transport_service_stats cluster_response_dispatch_total;
  memory_transport_service_stats ldst_request_total;
  memory_transport_service_stats ldst_response_total;
  for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; ++i) {
    l2_request_ingress_total.add(m_l2_request_ingress_stats[i]);
    l2_response_egress_total.add(m_l2_response_egress_stats[i]);
  }
  l2_request_ingress_total.print(statfout,
                                 "gpgpu_l2_request_ingress_transport");
  l2_response_egress_total.print(statfout,
                                 "gpgpu_l2_response_egress_transport");
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; ++i) {
    m_cluster[i]->accumulate_response_transport_stats(
        cluster_response_ingress_total, cluster_response_dispatch_total);
    m_cluster[i]->accumulate_ldst_transport_stats(ldst_request_total,
                                                  ldst_response_total);
  }
  cluster_response_ingress_total.print(
      statfout, "gpgpu_cluster_response_ingress_transport");
  cluster_response_dispatch_total.print(
      statfout, "gpgpu_cluster_response_dispatch_transport");
  ldst_request_total.print(statfout,
                           "gpgpu_ldst_ordinary_request_transport");
  ldst_response_total.print(statfout,
                            "gpgpu_ldst_ordinary_response_transport");
  auto tma_progress = flash_gpgpu_sim::get_global_tma_progress_counters();
  printf("tma_max_active_transactions = %llu\n",
         tma_progress.max_active_transactions);
  printf("tma_max_mf_inflight = %llu\n", tma_progress.max_mf_inflight);
  printf("tma_issue_blocked_inflight_cycles = %llu\n",
         tma_progress.issue_blocked_inflight_cycles);
  auto cp_async_debug = flash_gpgpu_sim::get_global_cp_async_debug_counters();
  printf("cp_async_debug_tx_started = %llu\n", cp_async_debug.tx_started);
  printf("cp_async_debug_tx_completed = %llu\n", cp_async_debug.tx_completed);
  printf("cp_async_debug_mf_issued = %llu\n", cp_async_debug.mf_issued);
  printf("cp_async_debug_mf_responses = %llu\n", cp_async_debug.mf_responses);
  printf("cp_async_debug_bytes_issued = %llu\n", cp_async_debug.bytes_issued);
  printf("cp_async_debug_bytes_completed = %llu\n",
         cp_async_debug.bytes_completed);
  printf("cp_async_debug_issue_queue_cycles = %llu\n",
         cp_async_debug.issue_queue_cycles);
  printf("cp_async_debug_issue_active_cycles = %llu\n",
         cp_async_debug.issue_active_cycles);
  printf("cp_async_debug_issue_width_limited_cycles = %llu\n",
         cp_async_debug.issue_width_limited_cycles);
  printf("cp_async_debug_issue_blocked_inflight_cycles = %llu\n",
         cp_async_debug.issue_blocked_inflight_cycles);
  printf("cp_async_debug_issue_blocked_icnt_cycles = %llu\n",
         cp_async_debug.issue_blocked_icnt_cycles);
  printf("cp_async_debug_max_issue_queue = %llu\n",
         cp_async_debug.max_issue_queue);
  printf("cp_async_debug_max_inflight = %llu\n",
         cp_async_debug.max_inflight);
  printf("cp_async_debug_wait_calls = %llu\n", cp_async_debug.wait_calls);
  printf("cp_async_debug_wait_immediate = %llu\n",
         cp_async_debug.wait_immediate);
  printf("cp_async_debug_wait_blocked = %llu\n", cp_async_debug.wait_blocked);
  printf("cp_async_debug_wait_releases = %llu\n",
         cp_async_debug.wait_releases);
  printf("cp_async_debug_waiting_warp_cycles = %llu\n",
         cp_async_debug.waiting_warp_cycles);
  printf("cp_async_debug_response_fifo_nonempty_cycles = %llu\n",
         cp_async_debug.response_fifo_nonempty_cycles);
  printf("cp_async_debug_response_width_limited_cycles = %llu\n",
         cp_async_debug.response_width_limited_cycles);
  printf("cp_async_debug_max_response_fifo = %llu\n",
         cp_async_debug.max_response_fifo);
  printf("gpu_stall_icnt2sh    = %d\n", gpu_stall_icnt2sh);

  // printf("partiton_reqs_in_parallel = %lld\n", partiton_reqs_in_parallel);
  // printf("partiton_reqs_in_parallel_total    = %lld\n",
  // partiton_reqs_in_parallel_total );
  printf("partiton_level_parallism = %12.4f\n",
         (float)partiton_reqs_in_parallel / gpu_sim_cycle);
  printf("partiton_level_parallism_total  = %12.4f\n",
         (float)(partiton_reqs_in_parallel + partiton_reqs_in_parallel_total) /
             (gpu_tot_sim_cycle + gpu_sim_cycle));
  // printf("partiton_reqs_in_parallel_util = %lld\n",
  // partiton_reqs_in_parallel_util);
  // printf("partiton_reqs_in_parallel_util_total    = %lld\n",
  // partiton_reqs_in_parallel_util_total ); printf("gpu_sim_cycle_parition_util
  // = %lld\n", gpu_sim_cycle_parition_util);
  // printf("gpu_tot_sim_cycle_parition_util    = %lld\n",
  // gpu_tot_sim_cycle_parition_util );
  printf("partiton_level_parallism_util = %12.4f\n",
         (float)partiton_reqs_in_parallel_util / gpu_sim_cycle_parition_util);
  printf("partiton_level_parallism_util_total  = %12.4f\n",
         (float)(partiton_reqs_in_parallel_util +
                 partiton_reqs_in_parallel_util_total) /
             (gpu_sim_cycle_parition_util + gpu_tot_sim_cycle_parition_util));
  // printf("partiton_replys_in_parallel = %lld\n",
  // partiton_replys_in_parallel); printf("partiton_replys_in_parallel_total =
  // %lld\n", partiton_replys_in_parallel_total );
  l2_tma_request_coalescing_stats tma_coalescing;
  for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; ++i)
    m_memory_sub_partition[i]->accumulate_l2_tma_request_coalescing_stats(
        tma_coalescing);
  printf("L2_tma_coalescing_master_sectors = %llu\n",
         tma_coalescing.master_sectors);
  printf("L2_tma_coalescing_merged_sectors = %llu\n",
         tma_coalescing.merged_sectors);
  printf("L2_tma_coalescing_max_waiters = %llu\n",
         tma_coalescing.max_waiters);
  printf("L2_BW  = %12.4f GB/Sec\n",
         ((float)(partiton_replys_in_parallel * SECTOR_SIZE) /
          (gpu_sim_cycle * m_config.core_period)) /
             1000000000);
  printf("L2_BW_total  = %12.4f GB/Sec\n",
         ((float)((partiton_replys_in_parallel +
                   partiton_replys_in_parallel_total) *
                  SECTOR_SIZE) /
          ((gpu_tot_sim_cycle + gpu_sim_cycle) * m_config.core_period)) /
             1000000000);

  time_t curr_time;
  time(&curr_time);
  unsigned long long elapsed_time =
      MAX(curr_time - gpgpu_ctx->the_gpgpusim->g_simulation_starttime, 1);
  printf("gpu_total_sim_rate=%u\n",
         (unsigned)((gpu_tot_sim_insn + gpu_sim_insn) / elapsed_time));

  // shader_print_l1_miss_stat( stdout );
  shader_print_cache_stats(stdout);

  cache_stats core_cache_stats;
  core_cache_stats.clear();
  for (unsigned i = 0; i < m_config.num_cluster(); i++) {
    m_cluster[i]->get_cache_stats(core_cache_stats);
  }
  printf("\nTotal_core_cache_stats:\n");
  core_cache_stats.print_stats(stdout, streamID,
                               "Total_core_cache_stats_breakdown");
  printf("\nTotal_core_cache_fail_stats:\n");
  core_cache_stats.print_fail_stats(stdout, streamID,
                                    "Total_core_cache_fail_stats_breakdown");
  shader_print_scheduler_stat(stdout, false);

  m_shader_stats->print(stdout);
#ifdef GPGPUSIM_POWER_MODEL
  if (m_config.g_power_simulation_enabled) {
    if (m_config.g_power_simulation_mode > 0) {
      // if(!m_config.g_aggregate_power_stats)
      mcpat_reset_perf_count(m_gpgpusim_wrapper);
      calculate_hw_mcpat(m_config, getShaderCoreConfig(), m_gpgpusim_wrapper,
                         m_power_stats, m_config.gpu_stat_sample_freq,
                         gpu_tot_sim_cycle, gpu_sim_cycle, gpu_tot_sim_insn,
                         gpu_sim_insn, m_config.g_power_simulation_mode,
                         m_config.g_dvfs_enabled, m_config.g_hw_perf_file_name,
                         m_config.g_hw_perf_bench_name, executed_kernel_name(),
                         m_config.accelwattch_hybrid_configuration,
                         m_config.g_aggregate_power_stats);
    }
    m_gpgpusim_wrapper->print_power_kernel_stats(
        gpu_sim_cycle, gpu_tot_sim_cycle, gpu_tot_sim_insn + gpu_sim_insn,
        kernel_info_str, true);
    // if(!m_config.g_aggregate_power_stats)
    mcpat_reset_perf_count(m_gpgpusim_wrapper);
  }
#endif

  // performance counter that are not local to one shader
  m_mem_stats->get_aggregate_stats()->memlatstat_print(m_memory_config->m_n_mem,
                                                       m_memory_config->nbk);
  for (unsigned i = 0; i < m_memory_config->m_n_mem; i++)
    m_memory_partition_unit[i]->print(stdout);

  // L2 cache stats
  if (!m_memory_config->m_L2_config.disabled()) {
    cache_stats l2_stats;
    struct cache_sub_stats l2_css;
    struct cache_sub_stats total_l2_css;
    l2_stats.clear();
    l2_css.clear();
    total_l2_css.clear();

    printf("\n========= L2 cache stats =========\n");
    for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; i++) {
      m_memory_sub_partition[i]->accumulate_L2cache_stats(l2_stats);
      m_memory_sub_partition[i]->get_L2cache_sub_stats(l2_css);

      fprintf(stdout,
              "L2_cache_bank[%d]: Access = %llu, Miss = %llu, Miss_rate = "
              "%.3lf, Pending_hits = %llu, Reservation_fails = %llu\n",
              i, l2_css.accesses, l2_css.misses,
              (double)l2_css.misses / (double)l2_css.accesses,
              l2_css.pending_hits, l2_css.res_fails);

      total_l2_css += l2_css;
    }
    if (!m_memory_config->m_L2_config.disabled() &&
        m_memory_config->m_L2_config.get_num_lines()) {
      // L2c_print_cache_stat();
      printf("L2_total_cache_accesses = %llu\n", total_l2_css.accesses);
      printf("L2_total_cache_misses = %llu\n", total_l2_css.misses);
      if (total_l2_css.accesses > 0)
        printf("L2_total_cache_miss_rate = %.4lf\n",
               (double)total_l2_css.misses / (double)total_l2_css.accesses);
      printf("L2_total_cache_pending_hits = %llu\n", total_l2_css.pending_hits);
      printf("L2_total_cache_reservation_fails = %llu\n",
             total_l2_css.res_fails);
      printf("L2_total_cache_breakdown:\n");
      l2_stats.print_aggregate_stats(stdout, "L2_cache_stats_breakdown");
      printf("L2_total_cache_reservation_fail_reason_breakdown:\n");
      l2_stats.print_fail_reason_stats(stdout, (unsigned long long)-1,
                                       "L2_cache_stats_fail_reason_breakdown");
      printf("L2_total_cache_reservation_fail_breakdown:\n");
      l2_stats.print_aggregate_fail_stats(stdout,
                                          "L2_cache_stats_fail_breakdown");
      if (!l2_multi_issue_port_model_enabled(
              m_memory_config->l2_multi_issue_port_model))
        total_l2_css.print_port_stats(stdout, "L2_cache");
    }
  }

  if (m_config.gpgpu_cflog_interval != 0) {
    spill_log_to_file(stdout, 1, gpu_sim_cycle);
    insn_warp_occ_print(stdout);
  }
  if (gpgpu_ctx->func_sim->gpgpu_ptx_instruction_classification) {
    StatDisp(gpgpu_ctx->func_sim->g_inst_classification_stat
                 [gpgpu_ctx->func_sim->g_ptx_kernel_count]);
    StatDisp(gpgpu_ctx->func_sim->g_inst_op_classification_stat
                 [gpgpu_ctx->func_sim->g_ptx_kernel_count]);
  }

#ifdef GPGPUSIM_POWER_MODEL
  if (m_config.g_power_simulation_enabled) {
    m_gpgpusim_wrapper->detect_print_steady_state(
        1, gpu_tot_sim_insn + gpu_sim_insn);
  }
#endif

  // Interconnect power stat print
  long total_simt_to_mem = 0;
  long total_mem_to_simt = 0;
  long temp_stm = 0;
  long temp_mts = 0;
  for (unsigned i = 0; i < m_config.num_cluster(); i++) {
    m_cluster[i]->get_icnt_stats(temp_stm, temp_mts);
    total_simt_to_mem += temp_stm;
    total_mem_to_simt += temp_mts;
  }
  printf("\nicnt_total_pkts_mem_to_simt=%ld\n", total_mem_to_simt);
  printf("icnt_total_pkts_simt_to_mem=%ld\n", total_simt_to_mem);

  time_vector_print();
  fflush(stdout);

  clear_executed_kernel_info();
}

// performance counter that are not local to one shader
unsigned gpgpu_sim::threads_per_core() const {
  return m_shader_config->n_thread_per_shader;
}

void shader_core_ctx::mem_instruction_stats(const warp_inst_t &inst) {
  unsigned active_count = inst.active_count();
  // this breaks some encapsulation: the is_[space] functions, if you change
  // those, change this.
  switch (inst.space.get_type()) {
    case undefined_space:
    case reg_space:
      break;
    case shared_space:
      m_stats->gpgpu_n_shmem_insn += active_count;
      break;
    case sstarr_space:
      m_stats->gpgpu_n_sstarr_insn += active_count;
      break;
    case const_space:
      m_stats->gpgpu_n_const_insn += active_count;
      break;
    case param_space_kernel:
    case param_space_local:
      m_stats->gpgpu_n_param_insn += active_count;
      break;
    case tex_space:
      m_stats->gpgpu_n_tex_insn += active_count;
      break;
    case global_space:
    case local_space:
      if (inst.is_store())
        m_stats->gpgpu_n_store_insn += active_count;
      else
        m_stats->gpgpu_n_load_insn += active_count;
      break;
    default:
      abort();
  }
}

bool shader_core_ctx::cta_context_ready(unsigned hw_cta_id) const {
  if (m_cta_status[hw_cta_id] != 0 ||
      m_pending_tma_cta_releases.find(hw_cta_id) !=
          m_pending_tma_cta_releases.end()) {
    return false;
  }

  const cta_lifecycle_state_t &lifecycle = m_cta_lifecycle[hw_cta_id];
  if (!lifecycle.ever_used) return true;

  const unsigned long long now =
      m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle;
  return now >= lifecycle.replacement_ready_cycle;
}

bool shader_core_ctx::can_issue_1block(kernel_info_t &kernel) {
  const unsigned max_cta_per_core = m_config->gpgpu_concurrent_kernel_sm
                                        ? m_config->max_cta_per_core
                                        : m_config->max_cta(kernel);
  assert(max_cta_per_core <= MAX_CTA_PER_SHADER);
  bool has_ready_cta_context = false;
  for (unsigned i = 0; i < max_cta_per_core; ++i) {
    if (cta_context_ready(i)) {
      has_ready_cta_context = true;
      break;
    }
  }
  if (!has_ready_cta_context) return false;
  if (m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle <
      m_next_cta_admission_cycle) return false;

  // Jin: concurrent kernels on one SM
  if (m_config->gpgpu_concurrent_kernel_sm) {
    if (m_config->max_cta(kernel) < 1) return false;

    return occupy_shader_resource_1block(kernel, false);
  } else {
    return (get_n_active_cta() < m_config->max_cta(kernel));
  }
}

int shader_core_ctx::find_available_hwtid(unsigned int cta_size, bool occupy) {
  unsigned int step;
  for (step = 0; step < m_config->n_thread_per_shader; step += cta_size) {
    unsigned int hw_tid;
    for (hw_tid = step; hw_tid < step + cta_size; hw_tid++) {
      if (m_occupied_hwtid.test(hw_tid)) break;
    }
    if (hw_tid == step + cta_size)  // consecutive non-active
      break;
  }
  if (step >= m_config->n_thread_per_shader)  // didn't find
    return -1;
  else {
    if (occupy) {
      for (unsigned hw_tid = step; hw_tid < step + cta_size; hw_tid++)
        m_occupied_hwtid.set(hw_tid);
    }
    return step;
  }
}

bool shader_core_ctx::occupy_shader_resource_1block(kernel_info_t &k,
                                                    bool occupy) {
  unsigned threads_per_cta = k.threads_per_cta();
  unsigned int padded_cta_size = threads_per_cta;
  unsigned int warp_size = m_config->warp_size;
  if (padded_cta_size % warp_size)
    padded_cta_size = ((padded_cta_size / warp_size) + 1) * (warp_size);

  if (m_occupied_n_threads + padded_cta_size > m_config->n_thread_per_shader)
    return false;

  if (find_available_hwtid(padded_cta_size, false) == -1) return false;

  const unsigned static_smem = k.static_shared_memory();
  const unsigned registers = k.registers_per_thread();
  if (m_occupied_shmem + static_smem + k.get_dynamic_smem() >
      m_config->gpgpu_shmem_size)
    return false;

  unsigned int used_regs = padded_cta_size * ((registers + 3) & ~3);
  if (m_occupied_regs + used_regs > m_config->gpgpu_shader_registers)
    return false;

  if (m_occupied_ctas + 1 > m_config->max_cta_per_core) return false;

  if (occupy) {
    m_occupied_n_threads += padded_cta_size;
    m_occupied_shmem += static_smem + k.get_dynamic_smem();
    m_occupied_regs += used_regs;
    m_occupied_ctas++;

    SHADER_GPPRINTF(LIVENESS,
                   "GPGPU-Sim uArch: Occupied %u threads, %u shared mem, %u "
                   "registers, %u ctas, on shader %d\n",
                   m_occupied_n_threads, m_occupied_shmem, m_occupied_regs,
                   m_occupied_ctas, m_sid);
  }

  return true;
}

void shader_core_ctx::release_shader_resource_1block(unsigned hw_ctaid,
                                                     kernel_info_t &k) {
  if (m_config->gpgpu_concurrent_kernel_sm) {
    unsigned threads_per_cta = k.threads_per_cta();
    unsigned int padded_cta_size = threads_per_cta;
    unsigned int warp_size = m_config->warp_size;
    if (padded_cta_size % warp_size)
      padded_cta_size = ((padded_cta_size / warp_size) + 1) * (warp_size);

    assert(m_occupied_n_threads >= padded_cta_size);
    m_occupied_n_threads -= padded_cta_size;

    int start_thread = m_occupied_cta_to_hwtid[hw_ctaid];

    for (unsigned hwtid = start_thread; hwtid < start_thread + padded_cta_size;
         hwtid++)
      m_occupied_hwtid.reset(hwtid);
    m_occupied_cta_to_hwtid.erase(hw_ctaid);

    const unsigned registers = k.registers_per_thread();
    unsigned int total_smem = k.static_shared_memory() + k.get_dynamic_smem();
    assert(m_occupied_shmem >= total_smem);
    m_occupied_shmem -= total_smem;

    unsigned int used_regs = padded_cta_size * ((registers + 3) & ~3);
    assert(m_occupied_regs >= used_regs);
    m_occupied_regs -= used_regs;

    assert(m_occupied_ctas >= 1);
    m_occupied_ctas--;
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////

/**
 * Launches a cooperative thread array (CTA).
 *
 * @param kernel
 *    object that tells us which kernel to ask for a CTA from
 */

void shader_core_ctx::issue_block2core(kernel_info_t &kernel) {
  if (!m_config->gpgpu_concurrent_kernel_sm)
    set_max_cta(kernel);
  else
    assert(occupy_shader_resource_1block(kernel, true));

  kernel.inc_running();
  m_total_ctas_issued++;
  m_next_cta_admission_cycle = m_gpu->gpu_tot_sim_cycle +
      m_gpu->gpu_sim_cycle + m_config->gpgpu_cta_dispatch_interval;

  // find a free CTA context
  unsigned free_cta_hw_id = (unsigned)-1;

  unsigned max_cta_per_core;
  if (!m_config->gpgpu_concurrent_kernel_sm)
    max_cta_per_core = kernel_max_cta_per_shader;
  else
    max_cta_per_core = m_config->max_cta_per_core;
  assert(max_cta_per_core <= MAX_CTA_PER_SHADER);
  for (unsigned i = 0; i < max_cta_per_core; i++) {
    if (cta_context_ready(i)) {
      free_cta_hw_id = i;
      break;
    }
  }
  assert(free_cta_hw_id != (unsigned)-1);

  // determine hardware threads and warps that will be used for this CTA
  int cta_size = kernel.threads_per_cta();

  // hw warp id = hw thread id mod warp size, so we need to find a range
  // of hardware thread ids corresponding to an integral number of hardware
  // thread ids
  int padded_cta_size = cta_size;
  if (cta_size % m_config->warp_size)
    padded_cta_size =
        ((cta_size / m_config->warp_size) + 1) * (m_config->warp_size);

  unsigned int start_thread, end_thread;

  if (!m_config->gpgpu_concurrent_kernel_sm) {
    start_thread = free_cta_hw_id * padded_cta_size;
    end_thread = start_thread + cta_size;
  } else {
    start_thread = find_available_hwtid(padded_cta_size, true);
    assert((int)start_thread != -1);
    end_thread = start_thread + cta_size;
    assert(m_occupied_cta_to_hwtid.find(free_cta_hw_id) ==
           m_occupied_cta_to_hwtid.end());
    m_occupied_cta_to_hwtid[free_cta_hw_id] = start_thread;
  }

  // reset the microarchitecture state of the selected hardware thread and warp
  // contexts
  reinit(start_thread, end_thread, false);

  // initalize scalar threads and determine which hardware warps they are
  // allocated to bind functional simulation state of threads to hardware
  // resources (simulation)
  warp_set_t warps;
  unsigned nthreads_in_block = 0;
  function_info *kernel_func_info = kernel.entry();
  symbol_table *symtab =
      kernel_func_info == nullptr ? nullptr : kernel_func_info->get_symtab();
  unsigned ctaid = kernel.get_next_cta_id_single();
  const unsigned long long admit_cycle =
      m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle;
  cta_lifecycle_state_t &lifecycle = m_cta_lifecycle[free_cta_hw_id];
  assert(!lifecycle.active);
  const bool slot_reuse = lifecycle.ever_used;
  const unsigned long long release_to_admit =
      slot_reuse ? admit_cycle - lifecycle.last_release_cycle : 0;
  lifecycle.active = true;
  lifecycle.ever_used = true;
  lifecycle.threads_exited = false;
  lifecycle.pending_tma = false;
  lifecycle.kernel_uid = kernel.get_uid();
  lifecycle.logical_cta_id = ctaid;
  lifecycle.generation++;
  lifecycle.admit_cycle = admit_cycle;
  lifecycle.threads_exit_cycle = 0;
  SHADER_GPPRINTF(LIVENESS,
                  "CTA_LIFECYCLE event=admit kernel_uid=%u sid=%u hw_cta=%u "
                  "logical_cta=%u generation=%u cycle=%llu slot_reuse=%u "
                  "previous_release=%llu release_to_admit=%llu\n",
                  lifecycle.kernel_uid, m_sid, free_cta_hw_id,
                  lifecycle.logical_cta_id, lifecycle.generation, admit_cycle,
                  slot_reuse ? 1 : 0, lifecycle.last_release_cycle,
                  release_to_admit);
  checkpoint *g_checkpoint = new checkpoint();
  for (unsigned i = start_thread; i < end_thread; i++) {
    m_threadState[i].m_cta_id = free_cta_hw_id;
    unsigned warp_id = i / m_config->warp_size;
    nthreads_in_block += initialize_frontend_thread(
        kernel, i, cta_size - (i - start_thread), free_cta_hw_id);
    m_threadState[i].m_active = true;
    // load thread local memory and register file
    if (kernel_func_info != nullptr && m_gpu->resume_option == 1 &&
        kernel.get_uid() == m_gpu->resume_kernel &&
        ctaid >= m_gpu->resume_CTA && ctaid < m_gpu->checkpoint_CTA_t) {
      char fname[2048];
      snprintf(fname, 2048, "checkpoint_files/thread_%d_%d_reg.txt",
               i % cta_size, ctaid);
      m_thread[i]->resume_reg_thread(fname, symtab);
      char f1name[2048];
      snprintf(f1name, 2048, "checkpoint_files/local_mem_thread_%d_%d_reg.txt",
               i % cta_size, ctaid);
      g_checkpoint->load_global_mem(m_thread[i]->m_local_mem, f1name);
    }
    //
    warps.set(warp_id);
  }
  assert(nthreads_in_block > 0 &&
         nthreads_in_block <=
             m_config->n_thread_per_shader);  // should be at least one, but
                                              // less than max
  m_cta_status[free_cta_hw_id] = nthreads_in_block;

  // Cache the CTA's shared memory pointer for TMA cluster multicast.
  m_cta_smem[free_cta_hw_id] = (kernel_func_info != nullptr ? m_thread[start_thread]->m_shared_mem : nullptr);
  // Cluster group for peer matching: explicit TB-cluster group when set by
  // co-resident issuer, else per-CTA groups for ordinary launches.
  {
    unsigned force_group = m_cluster->pending_issue_cluster_group();
    unsigned group_size = m_cluster->pending_issue_group_size();
    set_cta_cluster_group(
        free_cta_hw_id,
        m_cluster->allocate_cta_cluster_group(group_size, force_group));
    // TB-cluster relative rank for .multicast::cluster ctaMask (bit = rank).
    // Matches %cluster_ctarank: rank within product(clusterDim).
    // `ctaid` was captured before sim_init_thread advanced the next-CTA cursor.
    unsigned rank = 0;
    if (kernel.is_cluster_launch()) {
      dim3 cdim = kernel.get_cluster_dim();
      if (cdim.x == 0) cdim.x = 1;
      if (cdim.y == 0) cdim.y = 1;
      if (cdim.z == 0) cdim.z = 1;
      unsigned gx = kernel.get_grid_dim().x;
      unsigned gy = kernel.get_grid_dim().y;
      if (gx == 0) gx = 1;
      if (gy == 0) gy = 1;
      unsigned cx = ctaid % gx;
      unsigned cy = (ctaid / gx) % gy;
      unsigned cz = ctaid / (gx * gy);
      unsigned rel_x = cx % cdim.x;
      unsigned rel_y = cy % cdim.y;
      unsigned rel_z = cz % cdim.z;
      rank = rel_x + cdim.x * (rel_y + cdim.y * rel_z);
    }
    set_cta_cluster_rank(free_cta_hw_id, rank);
  }

  if (kernel_func_info != nullptr && m_gpu->resume_option == 1 &&
      kernel.get_uid() == m_gpu->resume_kernel &&
      ctaid >= m_gpu->resume_CTA && ctaid < m_gpu->checkpoint_CTA_t) {
    char f1name[2048];
    snprintf(f1name, 2048, "checkpoint_files/shared_mem_%d.txt", ctaid);

    g_checkpoint->load_global_mem(m_thread[start_thread]->m_shared_mem, f1name);
  }
  // now that we know which warps are used in this CTA, we can allocate
  // resources for use in CTA-wide barrier operations
  m_barriers.allocate_barrier(free_cta_hw_id, warps);

  // initialize the SIMT stacks and fetch hardware
  init_warps(free_cta_hw_id, start_thread, end_thread, ctaid, cta_size, kernel);
  m_n_active_cta++;

  shader_CTA_count_log(m_sid, 1);
  SHADER_GPPRINTF(LIVENESS,
                 "GPGPU-Sim uArch: cta:%2u, start_tid:%4u, end_tid:%4u, "
                 "initialized @(%lld,%lld), kernel_uid:%u, kernel_name:%s\n",
                 free_cta_hw_id, start_thread, end_thread, m_gpu->gpu_sim_cycle,
                 m_gpu->gpu_tot_sim_cycle, kernel.get_uid(),
                 kernel.get_name().c_str());
}

///////////////////////////////////////////////////////////////////////////////////////////

void dram_t::dram_log(int task) {
  if (task == SAMPLELOG) {
    StatAddSample(mrqq_Dist, que_length());
  } else if (task == DUMPLOG) {
    printf("Queue Length DRAM[%d] ", id);
    StatDisp(mrqq_Dist);
  }
}

// Find next clock domain and increment its time
int gpgpu_sim::next_clock_domain(void) {
  // Store the current simulation time before advancing
  prev_sim_time = next_sim_time;
  int mask = 0x00;
  if (l2_time <= prev_sim_time) {
    mask |= L2;
    l2_time += m_config.l2_period;
  }
  if (icnt_time <= prev_sim_time) {
    mask |= ICNT;
    icnt_time += m_config.icnt_period;
  }
  if (dram_time <= prev_sim_time) {
    mask |= DRAM;
    dram_time += m_config.dram_period;
  }
  if (core_time <= prev_sim_time) {
    mask |= CORE;
    core_time += m_config.core_period;
  }
  // Calculate the new simulation time after domains have advanced
  next_sim_time = std::min({core_time, l2_time, icnt_time, dram_time});
  return mask;
}

void gpgpu_sim::issue_block2core() {
  flash_gpgpu_sim::cta_dispatch_budget dispatch(
      m_shader_config->gpgpu_cta_dispatch_width,
      m_shader_config->gpgpu_cta_dispatch_per_gpc,
      m_shader_config->n_simt_clusters);
  // 1) Co-resident issue for Thread Block Cluster launches.
  // Prefer completing an open TB cluster, else start a new one on a physical
  // cluster that can fit the whole TB cluster (never split across physical
  // clusters).
  kernel_info_t *ckernel = select_kernel();
  if (ckernel && ckernel->is_cluster_launch() &&
      kernel_more_cta_left(ckernel)) {
    unsigned ctas_per = ckernel->get_ctas_per_cluster();
    if (ctas_per == 0) ctas_per = 1;

    if (ckernel->has_open_tb_cluster()) {
      unsigned phys = ckernel->open_tb_phys_cluster();
      unsigned group = ckernel->open_tb_cluster_group();
      if (phys < m_shader_config->n_simt_clusters) {
        unsigned issued = 0;
        while (ckernel->has_open_tb_cluster() && dispatch.available(phys)) {
          unsigned num =
              m_cluster[phys]->issue_block2core_for_kernel(ckernel, group);
          if (!num) break;
          issued += num;
          ckernel->consume_open_tb_cta();
          dispatch.consume(phys, num);
        }
        if (issued) {
          m_last_cluster_issue = phys;
          m_total_cta_launched += issued;
        }
      }
    } else {
      // Start a new TB cluster: find a physical cluster with enough free slots.
      unsigned last_issued = m_last_cluster_issue;
      for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
        unsigned idx =
            (i + last_issued + 1) % m_shader_config->n_simt_clusters;
        if (m_cluster[idx]->count_free_cta_slots(*ckernel) < ctas_per) {
          continue;
        }
        // Reserve one unique group id for the whole TB cluster.
        unsigned group =
            m_cluster[idx]->allocate_cta_cluster_group(ctas_per, (unsigned)-1);
        unsigned issued = 0;
        while (issued < ctas_per && dispatch.available(idx)) {
          unsigned num =
              m_cluster[idx]->issue_block2core_for_kernel(ckernel, group);
          if (!num) break;
          issued += num;
          dispatch.consume(idx, num);
        }
        if (!issued) {
          // Slot count can disagree with can_issue (pending TMA, kernel bind).
          // Do not stick on this GPC; try the next one that has room.
          continue;
        }
        if (issued < ctas_per) {
          ckernel->open_tb_cluster(idx, group, ctas_per - issued);
        }
        m_last_cluster_issue = idx;
        m_total_cta_launched += issued;
        break;
      }
    }
  }

  // 2) Ordinary (non-cluster) launch path: RR across physical clusters.
  unsigned last_issued = m_last_cluster_issue;
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
    unsigned idx = (i + last_issued + 1) % m_shader_config->n_simt_clusters;
    const unsigned available = dispatch.available(idx);
    if (!available) continue;
    unsigned num = m_cluster[idx]->issue_block2core(available);
    dispatch.consume(idx, num);
    if (num) {
      m_last_cluster_issue = idx;
      m_total_cta_launched += num;
    }
  }
}

void gpgpu_sim::maybe_dump_stuck_cluster_ctas(
    unsigned long long cta_launched, unsigned long long cta_completed,
    unsigned long long tma_tx_started, unsigned long long tma_tx_completed,
    unsigned long long tma_bytes_issued, unsigned long long tma_bytes_completed) {
  if (m_stuck_cta_dump_done) return;
  const bool tma_idle = (tma_tx_started == tma_tx_completed) &&
                        (tma_bytes_issued == tma_bytes_completed);
  const bool no_cta_retire =
      cta_launched > cta_completed &&
      m_stuck_cta_dump_last_completed == cta_completed;
  m_stuck_cta_dump_last_completed = cta_completed;
  if (!tma_idle || !no_cta_retire) return;

  unsigned live = 0;
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    live += m_cluster[i]->get_not_completed();
  if (!live) return;

  m_stuck_cta_dump_done = true;
  printf("GPGPU-Sim uArch: STUCK-CTA dump: TMA idle, no CTA retire, "
         "launched=%llu completed=%llu live_threads=%u cycle=%llu\n",
         cta_launched, cta_completed, live,
         (unsigned long long)(gpu_sim_cycle + gpu_tot_sim_cycle));
  for (kernel_info_t *kernel : m_running_kernels) {
    if (!kernel) continue;
    printf("  kernel uid=%u open_tb_remaining=%u phys=%u group=%u\n",
           kernel->get_uid(), kernel->open_tb_remaining(),
           kernel->has_open_tb_cluster() ? kernel->open_tb_phys_cluster()
                                         : (unsigned)-1,
           kernel->has_open_tb_cluster() ? kernel->open_tb_cluster_group()
                                         : (unsigned)-1);
  }
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    m_cluster[i]->dump_live_cta_waits(stdout);
  fflush(stdout);
}

unsigned long long g_single_step =
    0;  // set this in gdb to single step the pipeline

void gpgpu_sim::aggregate_cluster_stats() {
  m_shader_stats->clear_accumulator();
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
    m_cluster[i]->aggregate_stats();
  }
  m_mem_stats->aggregate_stats();
}

void gpgpu_sim::cycle() {
  int clock_mask = next_clock_domain();

  static flash_gpgpu_sim::gpgpu_sim_profiler_t profiler;

#if defined(FLASH_GEM_FORGE)
  const bool gem5_integrated = (m_gem5_wrapper != nullptr);
#else
  const bool gem5_integrated = false;
#endif

  if (clock_mask & CORE) {
    profiler.start_step();
    // shader core loading (pop from ICNT into core) follows CORE clock
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
      m_cluster[i]->icnt_cycle();
    profiler.end_step(profiler.total_icnt_cycle_time);
  }
  unsigned partiton_replys_in_parallel_per_cycle = 0;

  if (clock_mask & ICNT && !gem5_integrated) {
    profiler.start_step();
    const bool tma_response_multicast =
        icnt_tma_response_multicast_enabled();
    // pop from memory controller to interconnect
    for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; i++) {
      const unsigned width =
          m_memory_config->gpgpu_l2_response_egress_sectors_per_cycle;
      if (width == 0) {
        mem_fetch *mf = m_memory_sub_partition[i]->top();
        if (mf) {
          unsigned response_size =
              mf->get_is_write() ? mf->get_ctrl_size() : mf->size();
          if (::icnt_has_buffer(m_shader_config->mem2device(i),
                                response_size)) {
            std::deque<mem_fetch *> multicast_waiters;
            if (tma_response_multicast) {
              mem_fetch *popped =
                  m_memory_sub_partition[i]->pop(&multicast_waiters);
              assert(popped == mf);
            }
            mf->set_return_timestamp(gpu_sim_cycle + gpu_tot_sim_cycle);
            mf->set_status(IN_ICNT_TO_SHADER,
                           gpu_sim_cycle + gpu_tot_sim_cycle);
            std::vector<std::pair<unsigned, void *> > destinations;
            for (std::deque<mem_fetch *>::iterator it =
                     multicast_waiters.begin();
                 it != multicast_waiters.end(); ++it) {
              mem_fetch *waiter = *it;
              waiter->set_return_timestamp(gpu_sim_cycle + gpu_tot_sim_cycle);
              waiter->set_status(IN_ICNT_TO_SHADER,
                                 gpu_sim_cycle + gpu_tot_sim_cycle);
              destinations.push_back(std::make_pair(
                  m_shader_config->topology().global_sm_node_id(
                      waiter->get_requester_sm_id()),
                  (void *)waiter));
            }
            if (!destinations.empty())
              ::icnt_push_multicast(
                  m_shader_config->mem2device(i),
                  m_shader_config->topology().global_sm_node_id(
                      mf->get_requester_sm_id()),
                  mf, response_size, destinations);
            else
              ::icnt_push(m_shader_config->mem2device(i),
                          m_shader_config->topology().global_sm_node_id(
                              mf->get_requester_sm_id()),
                          mf, response_size);
            if (!tma_response_multicast)
              m_memory_sub_partition[i]->pop();
            const unsigned sectors = memory_transport_data_sectors(mf);
            m_l2_response_egress_stats[i].record_accept(sectors);
            m_l2_response_egress_stats[i].record_tick_service(
                memory_transport_service_slots(sectors));
            partiton_replys_in_parallel_per_cycle += sectors;
          } else {
            gpu_stall_icnt2sh++;
            ++m_l2_response_egress_stats[i].downstream_full_ticks;
          }
        }
      } else {
        memory_transport_service_budget &budget =
            m_l2_response_egress_budgets[i];
        memory_transport_service_stats &stats = m_l2_response_egress_stats[i];
        budget.begin_tick(width);
        while (true) {
          mem_fetch *mf = m_memory_sub_partition[i]->top();
          // top() already consumes internal writeback entries.  Unlike the
          // legacy path, do not pop a second entry after that null return.
          if (!mf) break;
          const unsigned sectors = memory_transport_data_sectors(mf);
          if (!budget.can_accept(sectors)) {
            budget.note_width_limited(sectors);
            break;
          }
          const unsigned response_size =
              mf->get_is_write() ? mf->get_ctrl_size() : mf->size();
          if (!::icnt_has_buffer(m_shader_config->mem2device(i),
                                 response_size)) {
            budget.note_downstream_full();
            ++gpu_stall_icnt2sh;
            break;
          }

          mf->set_return_timestamp(gpu_sim_cycle + gpu_tot_sim_cycle);
          mf->set_status(IN_ICNT_TO_SHADER, gpu_sim_cycle + gpu_tot_sim_cycle);
          std::deque<mem_fetch *> multicast_waiters;
          mem_fetch *popped = tma_response_multicast
                                  ? m_memory_sub_partition[i]->pop(
                                        &multicast_waiters)
                                  : m_memory_sub_partition[i]->pop();
          assert(popped == mf);
          std::vector<std::pair<unsigned, void *> > destinations;
          for (std::deque<mem_fetch *>::iterator it =
                   multicast_waiters.begin();
               it != multicast_waiters.end(); ++it) {
            mem_fetch *waiter = *it;
            waiter->set_return_timestamp(gpu_sim_cycle + gpu_tot_sim_cycle);
            waiter->set_status(IN_ICNT_TO_SHADER,
                               gpu_sim_cycle + gpu_tot_sim_cycle);
            destinations.push_back(std::make_pair(
                m_shader_config->topology().global_sm_node_id(
                    waiter->get_requester_sm_id()),
                (void *)waiter));
          }
          if (!destinations.empty())
            ::icnt_push_multicast(
                m_shader_config->mem2device(i),
                m_shader_config->topology().global_sm_node_id(
                    mf->get_requester_sm_id()),
                mf, response_size, destinations);
          else
            ::icnt_push(m_shader_config->mem2device(i),
                        m_shader_config->topology().global_sm_node_id(
                            mf->get_requester_sm_id()),
                        mf, response_size);
          budget.consume(sectors);
          stats.record_accept(sectors);
          partiton_replys_in_parallel_per_cycle += sectors;
        }
        budget.end_tick(&stats);
      }
    }
    profiler.end_step(profiler.total_mem_to_icnt_time);
  }
  partiton_replys_in_parallel += partiton_replys_in_parallel_per_cycle;

  if (clock_mask & DRAM && !gem5_integrated) {
    profiler.start_step();
    for (unsigned i = 0; i < m_memory_config->m_n_mem; i++) {
      if (m_memory_config->simple_dram_model)
        m_memory_partition_unit[i]->simple_dram_model_cycle();
      else
        m_memory_partition_unit[i]
            ->dram_cycle();  // Issue the dram command (scheduler + delay model)
      // Update performance counters for DRAM
      m_memory_partition_unit[i]->set_dram_power_stats(
          m_power_stats->pwr_mem_stat->n_cmd[CURRENT_STAT_IDX][i],
          m_power_stats->pwr_mem_stat->n_activity[CURRENT_STAT_IDX][i],
          m_power_stats->pwr_mem_stat->n_nop[CURRENT_STAT_IDX][i],
          m_power_stats->pwr_mem_stat->n_act[CURRENT_STAT_IDX][i],
          m_power_stats->pwr_mem_stat->n_pre[CURRENT_STAT_IDX][i],
          m_power_stats->pwr_mem_stat->n_rd[CURRENT_STAT_IDX][i],
          m_power_stats->pwr_mem_stat->n_wr[CURRENT_STAT_IDX][i],
          m_power_stats->pwr_mem_stat->n_wr_WB[CURRENT_STAT_IDX][i],
          m_power_stats->pwr_mem_stat->n_req[CURRENT_STAT_IDX][i]);
    }
    profiler.end_step(profiler.total_dram_cycle_time);
  }

  // L2 operations follow L2 clock domain
  unsigned partiton_reqs_in_parallel_per_cycle = 0;
  if (clock_mask & L2 && !gem5_integrated) {
    profiler.start_step();
    m_power_stats->pwr_mem_stat->l2_cache_stats[CURRENT_STAT_IDX].clear();
    for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; i++) {
      // move memory request from interconnect into memory partition (if not
      // backed up) Note:This needs to be called in DRAM clock domain if there
      // is no L2 cache in the system In the worst case, we may need to push
      // SECTOR_CHUNCK_SIZE requests, so ensure you have enough buffer for them
      const unsigned width =
          m_memory_config->gpgpu_l2_request_ingress_sectors_per_cycle;
      if (width == 0) {
        const mem_fetch *request =
            (mem_fetch *)icnt_top(m_shader_config->mem2device(i));
        if (m_memory_sub_partition[i]->full(SECTOR_CHUNCK_SIZE, request)) {
          gpu_stall_dramfull++;
          ++m_l2_request_ingress_stats[i].downstream_full_ticks;
          m_memory_sub_partition[i]->record_full_state(SECTOR_CHUNCK_SIZE, request);
        } else {
          mem_fetch *mf = (mem_fetch *)icnt_pop(m_shader_config->mem2device(i));
          m_memory_sub_partition[i]->push(mf,
                                          gpu_sim_cycle + gpu_tot_sim_cycle);
          if (mf) {
            const unsigned sectors = memory_transport_data_sectors(mf);
            m_l2_request_ingress_stats[i].record_accept(sectors);
            m_l2_request_ingress_stats[i].record_tick_service(
                memory_transport_service_slots(sectors));
            partiton_reqs_in_parallel_per_cycle++;
          }
        }
      } else {
        memory_transport_service_budget &budget =
            m_l2_request_ingress_budgets[i];
        memory_transport_service_stats &stats = m_l2_request_ingress_stats[i];
        budget.begin_tick(width);
        while (true) {
          mem_fetch *mf = (mem_fetch *)icnt_top(m_shader_config->mem2device(i));
          if (!mf) break;
          const unsigned sectors = memory_transport_data_sectors(mf);
          if (!budget.can_accept(sectors)) {
            budget.note_width_limited(sectors);
            break;
          }
          if (m_memory_sub_partition[i]->full(SECTOR_CHUNCK_SIZE, mf)) {
            ++gpu_stall_dramfull;
            budget.note_downstream_full();
            m_memory_sub_partition[i]->record_full_state(SECTOR_CHUNCK_SIZE, mf);
            break;
          }
          mem_fetch *popped =
              (mem_fetch *)icnt_pop(m_shader_config->mem2device(i));
          assert(popped == mf);
          m_memory_sub_partition[i]->push(mf,
                                          gpu_sim_cycle + gpu_tot_sim_cycle);
          budget.consume(sectors);
          stats.record_accept(sectors);
          ++partiton_reqs_in_parallel_per_cycle;
        }
        budget.end_tick(&stats);
      }
      m_memory_sub_partition[i]->cache_cycle(gpu_sim_cycle + gpu_tot_sim_cycle);
      if (m_config.g_power_simulation_enabled) {
        m_memory_sub_partition[i]->accumulate_L2cache_stats(
            m_power_stats->pwr_mem_stat->l2_cache_stats[CURRENT_STAT_IDX]);
      }
    }
    profiler.end_step(profiler.total_l2_cache_time);
  }
  partiton_reqs_in_parallel += partiton_reqs_in_parallel_per_cycle;
  if (partiton_reqs_in_parallel_per_cycle > 0) {
    partiton_reqs_in_parallel_util += partiton_reqs_in_parallel_per_cycle;
    gpu_sim_cycle_parition_util++;
  }

  if (clock_mask & ICNT && !gem5_integrated) {
    profiler.start_step();
    icnt_transfer();
    profiler.end_step(profiler.total_icnt_transfer_time);
  }

#if defined(FLASH_GEM_FORGE)
  if (gem5_integrated) {
    // We have gem5 integrated. Advance its simulation by the actual elapsed
    // time. next_clock_domain() advanced time by determining the smallest time
    // among all clock domains and incrementing it. The elapsed time is stored
    // in prev_sim_time, which represents the simulation time BEFORE the
    // domain(s) incremented. gem5 uses 1 Tick = 1 picosecond by default (1e12
    // ticks/second). The time delta is the smallest period among whichever
    // domain(s) just fired.
    double time_delta = next_sim_time - prev_sim_time;
    gem5::Tick ticks_to_advance = static_cast<gem5::Tick>(time_delta * 1e12);
    profiler.start_step();
    m_gem5_mem_subsys->drainPendingMemFetches();
    m_gem5_wrapper->simulate(ticks_to_advance);
    profiler.end_step(profiler.total_gem5_simulate_time);
  }
#endif

  if (clock_mask & CORE) {
    profiler.start_step();
    // L1 cache + shader core pipeline stages
    m_power_stats->pwr_mem_stat->core_cache_stats[CURRENT_STAT_IDX].clear();

 #ifdef FLASH_GPGPU_SIM_OMP
 
    unsigned int active_sms_local = 0;
    #pragma omp parallel for schedule(static) reduction(+:active_sms_local) 
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
      if (m_cluster[i]->get_not_completed() || get_more_cta_left()) {
        m_cluster[i]->core_cycle();
        m_cluster[i]->dsm_cycle();
        active_sms_local += m_cluster[i]->get_n_active_sms();
      }
    }
    *active_sms += active_sms_local;
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
      // Update core icnt/cache stats for AccelWattch
      if (m_config.g_power_simulation_enabled) {
        m_cluster[i]->get_icnt_stats(
            m_power_stats->pwr_mem_stat->n_simt_to_mem[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_mem_to_simt[CURRENT_STAT_IDX][i]);
        m_cluster[i]->get_cache_stats(
            m_power_stats->pwr_mem_stat->core_cache_stats[CURRENT_STAT_IDX]);
      }
      m_cluster[i]->get_current_occupancy(
          gpu_occupancy.aggregate_warp_slot_filled,
          gpu_occupancy.aggregate_theoretical_warp_slots);
    }
 #else
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
      if (m_cluster[i]->get_not_completed() || get_more_cta_left()) {
        m_cluster[i]->core_cycle();
        m_cluster[i]->dsm_cycle();
        *active_sms += m_cluster[i]->get_n_active_sms();
      }
      // Update core icnt/cache stats for AccelWattch
      if (m_config.g_power_simulation_enabled) {
        m_cluster[i]->get_icnt_stats(
            m_power_stats->pwr_mem_stat->n_simt_to_mem[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_mem_to_simt[CURRENT_STAT_IDX][i]);
        m_cluster[i]->get_cache_stats(
            m_power_stats->pwr_mem_stat->core_cache_stats[CURRENT_STAT_IDX]);
      }
      m_cluster[i]->get_current_occupancy(
          gpu_occupancy.aggregate_warp_slot_filled,
          gpu_occupancy.aggregate_theoretical_warp_slots);
    }
#endif
    // Commit cross-core functional RMWs only after every cluster has issued.
    // Use the same boundary with one host thread and without OpenMP.
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; ++i)
      m_cluster[i]->commit_functional_effects();
    const uint64_t clc_now = gpu_tot_sim_cycle + gpu_sim_cycle;
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; ++i)
      for (unsigned j = 0; j < m_cluster[i]->num_cores(); ++j)
        m_cluster[i]->get_core(j)->arbitrate_clc(clc_now);
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; ++i)
      for (unsigned j = 0; j < m_cluster[i]->num_cores(); ++j)
        m_cluster[i]->get_core(j)->deliver_clc(clc_now);
    profiler.end_step(profiler.total_core_cycle_time);
    
    profiler.start_step();
    float temp = 0;
    for (unsigned i = 0; i < m_shader_config->num_shader(); i++) {
      temp += m_shader_stats->m_pipeline_duty_cycle[i];
    }
    temp = temp / m_shader_config->num_shader();
    *average_pipeline_duty_cycle = ((*average_pipeline_duty_cycle) + temp);
    // cout<<"Average pipeline duty cycle:
    // "<<*average_pipeline_duty_cycle<<endl;

    if (g_single_step &&
        ((gpu_sim_cycle + gpu_tot_sim_cycle) >= g_single_step)) {
      raise(SIGTRAP);  // Debug breakpoint
    }
    gpu_sim_cycle++;

    if (g_interactive_debugger_enabled) gpgpu_debug();

      // McPAT main cycle (interface with McPAT)
#ifdef GPGPUSIM_POWER_MODEL
    if (m_config.g_power_simulation_enabled) {
      if (m_config.g_power_simulation_mode == 0) {
        mcpat_cycle(m_config, getShaderCoreConfig(), m_gpgpusim_wrapper,
                    m_power_stats, m_config.gpu_stat_sample_freq,
                    gpu_tot_sim_cycle, gpu_sim_cycle, gpu_tot_sim_insn,
                    gpu_sim_insn, m_config.g_dvfs_enabled);
      }
    }
#endif

    issue_block2core();
    decrement_kernel_latency();

    // Depending on configuration, invalidate the caches once all of threads are
    // completed.
    int all_threads_complete = 1;
    if (m_config.gpgpu_flush_l1_cache) {
      for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
        if (m_cluster[i]->get_not_completed() == 0)
          m_cluster[i]->cache_invalidate();
        else
          all_threads_complete = 0;
      }
    }

    if (m_config.gpgpu_flush_l2_cache) {
      if (!m_config.gpgpu_flush_l1_cache) {
        for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
          if (m_cluster[i]->get_not_completed() != 0) {
            all_threads_complete = 0;
            break;
          }
        }
      }

      if (all_threads_complete && !m_memory_config->m_L2_config.disabled()) {
        printf("Flushed L2 caches...\n");
        if (m_memory_config->m_L2_config.get_num_lines()) {
          int dlc = 0;
          for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; i++) {
            dlc = m_memory_sub_partition[i]->flushL2();
            assert(dlc == 0);  // TODO: need to model actual writes to DRAM here
            printf("Dirty lines flushed from L2 %d is %d\n", i, dlc);
          }
        }
      }
    }

    if (!(gpu_sim_cycle % m_config.gpu_stat_sample_freq)) {
      time_t days, hrs, minutes, sec;
      time_t curr_time;
      time(&curr_time);
      unsigned long long elapsed_time =
          MAX(curr_time - gpgpu_ctx->the_gpgpusim->g_simulation_starttime, 1);
      if ((elapsed_time - last_liveness_message_time) >=
              m_config.liveness_message_freq &&
          GPTRACE(LIVENESS)) {
        days = elapsed_time / (3600 * 24);
        hrs = elapsed_time / 3600 - 24 * days;
        minutes = elapsed_time / 60 - 60 * (hrs + 24 * days);
        sec = elapsed_time - 60 * (minutes + 60 * (hrs + 24 * days));

        unsigned long long active = 0, total = 0;
        for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
          m_cluster[i]->get_current_occupancy(active, total);
        }
        GPPRINTFG(LIVENESS,
                 "uArch: inst.: %lld (ipc=%4.1f, occ=%0.4f%% [%llu / %llu]) "
                 "sim_rate=%u (inst/sec) elapsed = %u:%u:%02u:%02u / %s",
                 gpu_tot_sim_insn + gpu_sim_insn,
                 (double)gpu_sim_insn / (double)gpu_sim_cycle,
                 float(active) / float(total) * 100, active, total,
                 (unsigned)((gpu_tot_sim_insn + gpu_sim_insn) / elapsed_time),
                 (unsigned)days, (unsigned)hrs, (unsigned)minutes,
                 (unsigned)sec, ctime(&curr_time));
        fflush(stdout);
        last_liveness_message_time = elapsed_time;
      }
      // Need to aggregate before we can print visualizer stats
      aggregate_cluster_stats();
      visualizer_printstat();
      auto mem_stats = m_mem_stats->get_stats();
      mem_stats->memlatstat_lat_pw();
      if (m_config.gpgpu_runtime_stat &&
          (m_config.gpu_runtime_stat_flag != 0)) {
        if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_BW_STAT) {
          for (unsigned i = 0; i < m_memory_config->m_n_mem; i++)
            m_memory_partition_unit[i]->print_stat(stdout);
          printf("maxmrqlatency = %d \n", mem_stats->max_mrq_latency);
          printf("maxmflatency = %d \n", mem_stats->max_mf_latency);
        }
        if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_SHD_INFO)
          shader_print_runtime_stat(stdout);
        if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_L1MISS)
          shader_print_l1_miss_stat(stdout);
        if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_SCHED)
          shader_print_scheduler_stat(stdout, false);
      }
    }

    if (!(gpu_sim_cycle % 50000)) {
      // deadlock detection
      const unsigned long long async_progress =
          gpu_async_progress_signature();
      if (m_config.gpu_deadlock_detect && gpu_sim_insn == last_gpu_sim_insn &&
          async_progress == last_gpu_async_progress) {
        gpu_deadlock = true;
      } else {
        last_gpu_sim_insn = gpu_sim_insn;
        last_gpu_async_progress = async_progress;
      }
    }
    try_snap_shot(gpu_sim_cycle);
    spill_log_to_file(stdout, 0, gpu_sim_cycle);

#if (CUDART_VERSION >= 5000)
    // launch device kernel
    gpgpu_ctx->device_runtime->launch_one_device_kernel();
#endif
    
    profiler.end_step(profiler.total_other_time);
    if (profiler.should_print_next()) {
      auto tma_progress = flash_gpgpu_sim::get_global_tma_progress_counters();
      flash_gpgpu_sim::gpgpu_sim_profile_progress_t progress;
      progress.cycle = gpu_sim_cycle + gpu_tot_sim_cycle;
      for (kernel_info_t *kernel : m_running_kernels) {
        if (kernel && !kernel->done()) progress.cta_total += kernel->num_blocks();
      }
      if (m_config.gpu_max_cta_opt != 0 &&
          progress.cta_total > m_config.gpu_max_cta_opt) {
        progress.cta_total = m_config.gpu_max_cta_opt;
      }
      progress.cta_launched = gpu_tot_issued_cta + m_total_cta_launched;
      progress.cta_completed = gpu_completed_cta;
      progress.tma_tx_started = tma_progress.tx_started;
      progress.tma_read_tx_started = tma_progress.read_tx_started;
      progress.tma_write_tx_started = tma_progress.write_tx_started;
      progress.tma_tx_completed = tma_progress.tx_completed;
      progress.tma_read_tx_completed = tma_progress.read_tx_completed;
      progress.tma_write_tx_completed = tma_progress.write_tx_completed;
      progress.tma_mf_issued = tma_progress.mf_issued;
      progress.tma_read_mf_issued = tma_progress.read_mf_issued;
      progress.tma_write_mf_issued = tma_progress.write_mf_issued;
      progress.tma_mf_responses = tma_progress.mf_responses;
      progress.tma_read_mf_responses = tma_progress.read_mf_responses;
      progress.tma_write_mf_responses = tma_progress.write_mf_responses;
      progress.tma_bytes_issued = tma_progress.bytes_issued;
      progress.tma_bytes_completed = tma_progress.bytes_completed;
      maybe_dump_stuck_cluster_ctas(
          progress.cta_launched, progress.cta_completed,
          progress.tma_tx_started, progress.tma_tx_completed,
          progress.tma_bytes_issued, progress.tma_bytes_completed);
      profiler.increment_and_check(&progress);
    } else {
      profiler.increment_and_check();
    }
  }
}

void sst_gpgpu_sim::cycle() {
  SST_cycle();
  return;
}

void shader_core_ctx::dump_warp_state(FILE *fout) const {
  fprintf(fout, "\n");
  fprintf(fout, "per warp functional simulation status:\n");
  for (unsigned w = 0; w < m_config->max_warps_per_shader; w++)
    m_warp[w]->print(fout);
}

void gpgpu_sim::perf_memcpy_to_gpu(size_t dst_start_addr, size_t count) {
  if (m_memory_config->m_perf_sim_memcpy) {
    // if(!m_config.trace_driven_mode)    //in trace-driven mode, CUDA runtime
    // can start nre data structure at any position 	assert (dst_start_addr %
    // 32
    //== 0);

    // CUDA allocations start above 4 GiB; preserve the caller's address width.
    for (size_t counter = 0; counter < count; counter += 32) {
      const size_t wr_addr = dst_start_addr + counter;
      addrdec_t raw_addr;
      mem_access_sector_mask_t mask;
      mask.set(wr_addr % 128 / 32);
      m_memory_config->m_address_mapping.addrdec_tlx(wr_addr, &raw_addr);
      const unsigned partition_id =
          raw_addr.sub_partition /
          m_memory_config->m_n_sub_partition_per_memory_channel;
      m_memory_partition_unit[partition_id]->handle_memcpy_to_gpu(
          wr_addr, raw_addr.sub_partition, mask);
    }
  }
}

void gpgpu_sim::dump_pipeline(int mask, int s, int m) const {
  /*
     You may want to use this function while running GPGPU-Sim in gdb.
     One way to do that is add the following to your .gdbinit file:

        define dp
           call g_the_gpu.dump_pipeline_impl((0x40|0x4|0x1),$arg0,0)
        end

     Then, typing "dp 3" will show the contents of the pipeline for shader
     core 3.
  */

  printf("Dumping pipeline state...\n");
  if (!mask) mask = 0xFFFFFFFF;
  for (unsigned i = 0; i < m_shader_config->num_shader(); i++) {
    if (s != -1) {
      i = s;
    }
    if (mask & 1)
      m_cluster[m_shader_config->sid_to_cluster(i)]->display_pipeline(
          i, stdout, 1, mask & 0x2E);
    if (s != -1) {
      break;
    }
  }
  if (mask & 0x10000) {
    for (unsigned i = 0; i < m_memory_config->m_n_mem; i++) {
      if (m != -1) {
        i = m;
      }
      printf("DRAM / memory controller %u:\n", i);
      if (mask & 0x100000) m_memory_partition_unit[i]->print_stat(stdout);
      if (mask & 0x1000000) m_memory_partition_unit[i]->visualize();
      if (mask & 0x10000000) m_memory_partition_unit[i]->print(stdout);
      if (m != -1) {
        break;
      }
    }
  }
  fflush(stdout);
}

const shader_core_config *gpgpu_sim::getShaderCoreConfig() {
  return m_shader_config;
}

const memory_config *gpgpu_sim::getMemoryConfig() { return m_memory_config; }

simt_core_cluster *gpgpu_sim::getSIMTCluster() { return *m_cluster; }

void sst_gpgpu_sim::SST_gpgpusim_numcores_equal_check(unsigned sst_numcores) {
  // SST still treats one shader port per GPC. Unsupported until a per-SM
  // adapter exists.
  if (m_shader_config->n_simt_clusters != sst_numcores) {
    assert(
        "\nSST core is not equal the GPGPU-sim cores. Open gpgpu-sim.config "
        "file and ensure n_simt_clusters"
        "is the same as SST gpu cores.\n" &&
        0);
  } else {
    printf("\nSST GPU core is equal the GPGPU-sim cores = %d\n", sst_numcores);
  }
}

void sst_gpgpu_sim::SST_cycle() {
  // shader core loading (pop from ICNT into core) follows CORE clock
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    static_cast<sst_simt_core_cluster *>(m_cluster[i])->icnt_cycle_SST();

  // L1 cache + shader core pipeline stages
  m_power_stats->pwr_mem_stat->core_cache_stats[CURRENT_STAT_IDX].clear();
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
    if (m_cluster[i]->get_not_completed() || get_more_cta_left()) {
      m_cluster[i]->core_cycle();
      *active_sms += m_cluster[i]->get_n_active_sms();
    }
    // Update core icnt/cache stats for GPUWattch
    m_cluster[i]->get_icnt_stats(
        m_power_stats->pwr_mem_stat->n_simt_to_mem[CURRENT_STAT_IDX][i],
        m_power_stats->pwr_mem_stat->n_mem_to_simt[CURRENT_STAT_IDX][i]);
    m_cluster[i]->get_cache_stats(
        m_power_stats->pwr_mem_stat->core_cache_stats[CURRENT_STAT_IDX]);
  }
  const uint64_t clc_now = gpu_tot_sim_cycle + gpu_sim_cycle;
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; ++i)
    for (unsigned j = 0; j < m_cluster[i]->num_cores(); ++j)
      m_cluster[i]->get_core(j)->arbitrate_clc(clc_now);
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; ++i)
    for (unsigned j = 0; j < m_cluster[i]->num_cores(); ++j)
      m_cluster[i]->get_core(j)->deliver_clc(clc_now);
  float temp = 0;
  for (unsigned i = 0; i < m_shader_config->num_shader(); i++) {
    temp += m_shader_stats->m_pipeline_duty_cycle[i];
  }
  temp = temp / m_shader_config->num_shader();
  *average_pipeline_duty_cycle = ((*average_pipeline_duty_cycle) + temp);
  // cout<<"Average pipeline duty cycle: "<<*average_pipeline_duty_cycle<<endl;

  if (g_single_step && ((gpu_sim_cycle + gpu_tot_sim_cycle) >= g_single_step)) {
    raise(SIGTRAP);  // Debug breakpoint
  }
  gpu_sim_cycle++;
  if (g_interactive_debugger_enabled) gpgpu_debug();

    // McPAT main cycle (interface with McPAT)
#ifdef GPGPUSIM_POWER_MODEL
  if (m_config.g_power_simulation_enabled) {
    mcpat_cycle(m_config, getShaderCoreConfig(), m_gpgpusim_wrapper,
                m_power_stats, m_config.gpu_stat_sample_freq, gpu_tot_sim_cycle,
                gpu_sim_cycle, gpu_tot_sim_insn, gpu_sim_insn,
                m_config.g_dvfs_enabled);
  }
#endif

  issue_block2core();

  if (!(gpu_sim_cycle % m_config.gpu_stat_sample_freq)) {
    time_t curr_time;
    time(&curr_time);
    unsigned long long elapsed_time =
        MAX(curr_time - gpgpu_ctx->the_gpgpusim->g_simulation_starttime, 1);
    if ((elapsed_time - last_liveness_message_time) >=
        m_config.liveness_message_freq) {
      last_liveness_message_time = elapsed_time;
    }
    visualizer_printstat();
    auto mem_stats = m_mem_stats->get_stats();
    mem_stats->memlatstat_lat_pw();
    if (m_config.gpgpu_runtime_stat && (m_config.gpu_runtime_stat_flag != 0)) {
      if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_BW_STAT) {
        for (unsigned i = 0; i < m_memory_config->m_n_mem; i++)
          m_memory_partition_unit[i]->print_stat(stdout);
        printf("maxmrqlatency = %d \n", mem_stats->max_mrq_latency);
        printf("maxmflatency = %d \n", mem_stats->max_mf_latency);
      }
      if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_SHD_INFO)
        shader_print_runtime_stat(stdout);
      if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_L1MISS)
        shader_print_l1_miss_stat(stdout);
      if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_SCHED)
        shader_print_scheduler_stat(stdout, false);
    }
  }

  if (!(gpu_sim_cycle % 20000)) {
    // deadlock detection
    const unsigned long long async_progress = gpu_async_progress_signature();
    if (m_config.gpu_deadlock_detect && gpu_sim_insn == last_gpu_sim_insn &&
        async_progress == last_gpu_async_progress) {
      gpu_deadlock = true;
    } else {
      last_gpu_sim_insn = gpu_sim_insn;
      last_gpu_async_progress = async_progress;
    }
  }
  try_snap_shot(gpu_sim_cycle);
  spill_log_to_file(stdout, 0, gpu_sim_cycle);

#if (CUDART_VERSION >= 5000)
  // launch device kernel
  gpgpu_ctx->device_runtime->launch_one_device_kernel();
#endif
}
