# FlashGPU-Sim Configuration Guide

FlashGPU-Sim loads its GPU model from `gpgpusim.config` in the workload's
working directory. The configurations in this directory are the supported
starting points for simulation and architecture studies.

## Available Configurations

### SM90_H100

[`SM90_H100`](SM90_H100/gpgpusim.config) models an H100 GPU with:

- **Compute capability:** 9.0
- **Resources:** 132 SMs, 80 memory channels, and 160 L2/memory subpartitions
- **Timing models:** TMA, ordinary `cp.async`, `mbarrier`, MMA, and WGMMA
- **PTX transformation:** Register allocation and SASS-guided conservative
  instruction reordering
- **Clock domains (MHz):** `1500:1700:1700:2617`
  (core:interconnect:L2:DRAM)

The H100 L2 model represents 50 MiB with 160 service instances. This is a
service/capacity abstraction. WGMMA register-file pressure uses traffic tokens
sharing the operand-collector read budget; RF write bandwidth is not modeled
separately.

### SM100_B200

See the [B200 model notes](SM100_B200/README.md) for assumptions and limits.

[`SM100_B200`](SM100_B200/gpgpusim.config) models a B200 GPU with:

- **Compute capability:** 10.0
- **Resources:** 148 SMs, 16 memory channels, and 192 L2/memory subpartitions
- **Timing models:** TMA, ordinary `cp.async`, `mbarrier`, MMA, and TCGen05
- **PTX transformation:** SASS-guided conservative instruction reordering
- **Clock domains (MHz):** `1080:1080:1155:3996`
  (core:interconnect:L2:DRAM)
### SM90_H100_SASS_FRONTEND

[`SM90_H100_SASS_FRONTEND`](SM90_H100_SASS_FRONTEND/gpgpusim.config) is the
frozen H100 baseline for FA-3 SASS-frontend validation. It uses the current
SM90 core timing model but retains the historical memory/SoC behavior from
before the experimental partition-mapping changes. It is intended for SASS
functionality and accuracy regressions, not general H100 architecture studies.

The exact frozen differences and maintenance rules are documented in its
[`README`](SM90_H100_SASS_FRONTEND/README.md).

### SM120_RTX5090

See the [RTX 5090 model notes](SM120_RTX5090/README.md) for assumptions and limits.

[`SM120_RTX5090`](SM120_RTX5090/gpgpusim.config) models an RTX 5090 GPU with:

- **Compute capability:** 12.0
- **Resources:** 170 SMs, 16 memory channels, and 48 L2/memory subpartitions
- **Timing models:** TMA, ordinary `cp.async`, `mbarrier`, MMA, and TensorMap
- **PTX transformation:** Register allocation and SASS-guided conservative
  instruction reordering
- **Clock domains (MHz):** `2580:2580:2317:14001`
  (core:interconnect:L2:DRAM)

All three configuration directories include `sass_primary_hints.rules` and
enable SASS-guided PTX reordering.

### Derived Hopper/Blackwell product configs

These start from the calibrated config named in each directory's README and
change only SM count, modeled memory channels/clocks where noted, and the
reported device identity below. Timing is retained from the base config;
none is a separate timing calibration.

| Config | Product | SMs | Memory | Reported boost |
| --- | --- | ---: | --- | ---: |
| `SM90_H200_SXM` | H200 SXM | 132 | 141 GiB HBM3e | 1980 MHz |
| `SM90_H100_NVL` | H100 NVL | 132 | 94 GiB HBM3 | 1785 MHz |
| `SM90_H100_PCIE` | H100 PCIe | 114 | 80 GiB HBM2e | 1755 MHz |
| `SM100_GB200` | GB200 | 152 | 186 GiB HBM3e | 2062 MHz |

`SM90_H100` is H100 SXM (132 SMs, 80 GiB, boost 1980 MHz), `SM90_H200` is
H200 NVL (132 SMs, 141 GiB, boost/memory 1785/3201 MHz), and `SM100_B200`
is B200 HGX (148 SMs, 180 GiB, boost 1965 MHz).

### Reported device identity

`cudaDeviceProp`, `cudaDeviceGetAttribute`, the driver API, and
`cudaMemGetInfo` report the product a config models, independently of the
timing model. Reported capacity is nominal (for example 80 GiB), not
driver-reserved usable bytes, and reported L2/bus width can differ from
modeled geometry: H200 NVL reports the driver-visible 6144-bit bus and
60 MiB L2 while timing models 94 channels (6016 bits, 58.75 MiB of L2
slices). Likewise `clockRate` is the product boost clock, not the modeled
core clock in `-gpgpu_clock_domains`.

| Option | Meaning |
| --- | --- |
| `-gpgpu_device_name` | Reported device name; empty uses the simulator version string |
| `-gpgpu_device_total_global_mem_bytes` | Reported `totalGlobalMem`; `0` keeps the legacy 2 GiB |
| `-gpgpu_device_l2_cache_size_bytes` | Reported `l2CacheSize`; `0` is unset |
| `-gpgpu_device_memory_bus_width_bits` | Reported `memoryBusWidth`; `0` is unset |
| `-gpgpu_device_memory_clock_khz` | Reported `memoryClockRate`; `0` uses the modeled DRAM clock |
| `-gpgpu_device_boost_clock_khz` | Reported `clockRate`; `0` uses the modeled core clock |
| `-gpgpu_device_max_blocks_per_sm` | Reported `maxBlocksPerMultiProcessor`; `0` uses `-gpgpu_shader_cta` |

`totalConstMem` is always 64 KiB. Reported
`maxBlocksPerMultiProcessor` is 32 for the Hopper/Blackwell products above;
the modeled resident-CTA limit remains `-gpgpu_shader_cta` (24 in
`SM90_H100`/`SM100_B200`, 32 in `SM90_H200`), so occupancy can still be
modeled below the reported architectural limit. The cluster-visible SM skylines for
H100 SXM (`18,18,16,16,16,16,16,8,2,2,2,2`) and B200 HGX
(`20,20,20,18,18,18,18,10,2,2,2`) are handled by the DSM topology work
(PRs #116 and #99) and are not duplicated in these configs.

### Cluster and DSM presets

Design: `docs/cluster_noc/README.md`. `SM120_RTX5090` and `SM90_H100` stay
the flash defaults, with DSM off.

| Config | Role |
| --- | --- |
| `SM90_H200` | H200 packing for calibration. DSM and remote mbarrier are on. Not a default CI config. |


The separate [SM120_RTX5090_SASS_FRONTEND](SM120_RTX5090_SASS_FRONTEND/README.md)
selects SASS timing with the local 1800 MHz SM120 calibration. Use it explicitly
with `--config SM120_RTX5090_SASS_FRONTEND --sass-timing`; the original
SM120 configuration remains the PTX baseline.

### Legacy Configurations

`tested-cfgs/` contains configurations validated by earlier GPGPU-Sim
releases. `deprecated-cfgs/` contains older configurations retained for
reference. They are not maintained as FlashGPU-Sim release configurations.

## Common Parameters

The options below are inherited from GPGPU-Sim and are common starting points
for architecture studies. Parameters that describe topology, caches, address
mapping, and interconnects must be changed consistently.

### GPU Topology and Clock Domains

| Option | Meaning |
| --- | --- |
| `-gpgpu_compute_capability_major`, `-gpgpu_compute_capability_minor` | Compute capability exposed by the simulated device |
| `-gpgpu_n_clusters` | Number of processing clusters |
| `-gpgpu_n_cores_per_cluster` | SMs per cluster; total SMs are the product of this value and `-gpgpu_n_clusters` |
| `-gpgpu_clock_domains` | Core, interconnect, L2, and DRAM clocks in MHz |

Changing the compute capability also requires compiling the workload for the
matching SM architecture.

### Execution Resources

| Option | Meaning |
| --- | --- |
| `-gpgpu_shader_core_pipeline` | Maximum threads per SM and warp size, encoded as `<threads>:<warp_size>` |
| `-gpgpu_shader_cta` | Maximum resident CTAs per SM |
| `-gpgpu_num_sched_per_core` | Warp schedulers per SM |
| `-gpgpu_num_sp_units`, `-gpgpu_num_dp_units`, `-gpgpu_num_int_units`, `-gpgpu_num_sfu_units` | Scalar execution units per SM |
| `-gpgpu_num_tensor_core_units` | Tensor-core execution units per SM |
| `-gpgpu_pipeline_widths` | Widths of the issue and execution paths, including the FlashGPU-Sim TMA, `cp.async`, and TensorMap paths when present |

The order of `-gpgpu_pipeline_widths` is documented immediately above the
option in each `gpgpusim.config`.

### Cache and Shared Memory

| Option | Meaning |
| --- | --- |
| `-gpgpu_unified_l1d_size` | Unified L1 data cache and shared-memory capacity in KiB per SM |
| `-gpgpu_cache:dl1` | L1 data-cache geometry, policy, MSHRs, queues, and data-port width |
| `-gpgpu_cache:dl2` | L2 cache geometry and policy per subpartition |
| `-gpgpu_l2_multi_issue_port_model` | Select `0` for the legacy single-request data/fill busy-delay model or `1` for independent multi-issue lookup, data, and fill sector ports |
| `-gpgpu_l2_lookup_sectors_per_cycle` | Lookup width in 32-byte sector work packages when the multi-issue port model is enabled |
| `-gpgpu_l2_data_port_sectors_per_cycle` | Data-port service numerator for hits and dirty-eviction reads, in 32-byte sector work packages |
| `-gpgpu_l2_data_port_cycle_period` | L2 ticks per data-service numerator; default `1` preserves integer widths. Unused whole-sector service does not accumulate |
| `-gpgpu_l2_fill_port_sectors_per_cycle` | Independent fill-port width in 32-byte sector work packages when the multi-issue model is enabled |
| `-gpgpu_l2_rop_delay_output_sectors_per_cycle` | Ready ROP-delay output service width per L2 instance and L2 tick; `1` preserves the legacy one-item cadence |
| `-gpgpu_shmem_size` | Shared-memory capacity in bytes per SM |
| `-gpgpu_shmem_per_block` | Default shared-memory limit in bytes per CTA |
| `-gpgpu_adaptive_cache_config` | Enable runtime selection among supported shared-memory/L1 carveouts |

Cache configuration strings encode several mutually dependent fields. Start
from a supported configuration rather than constructing one field at a time.

### Memory System

| Option | Meaning |
| --- | --- |
| `-gpgpu_n_mem` | Number of memory channels |
| `-gpgpu_n_sub_partition_per_mchannel` | L2/memory subpartitions per memory channel |
| `-gpgpu_mem_addr_mapping` | Mapping from physical-address bits to channels, banks, rows, columns, and bursts |
| `-gpgpu_memory_partition_indexing` | Memory-partition indexing policy |
| `-gpgpu_non_power2_l2_slice_mapping` | Direct per-channel policy for a non-power-of-two L2-slice count under consecutive indexing: `0` plain quotient/remainder, `1` deterministic stable rotation |
| `-gpgpu_dram_buswidth`, `-gpgpu_dram_burst_length` | DRAM interface width and burst length |
| `-gpgpu_dram_timing_opt` | DRAM bank, row, column, and bus timing |
| `-gpgpu_l2_rop_latency` | Fixed L2/ROP frontend delay in core cycles |
| `-dram_latency` | Fixed internal DRAM delay in core cycles, calibrated for the configuration's core clock |
| `-network_mode`, `-inter_config_file` | Interconnect backend and its optional configuration file |

The number of channels, subpartitions, L2 geometry, address mapping, and
interconnect endpoints form one model and should not be scaled independently.

Latency values expressed in core cycles are calibration parameters for the
configuration's clock domains. Recalibrate them when overriding the core
clock; the SM120 RTX 5090 DRAM latency, for example, assumes a 2.58 GHz core
clock.

## FlashGPU-Sim-Specific Parameters

`Code default` is the fallback used when an option is absent. It is not a
calibrated GPU configuration. In the tables below, `default` means that the
configuration omits the option and therefore uses the code default.

The meaning of zero is option-specific: it can mean disabled, unlimited, or
inherit another limit.

### Data Movement and Synchronization

| Option | Code default | SM90_H100 | SM120_RTX5090 | Meaning |
| --- | ---: | ---: | ---: | --- |
| `-gpgpu_num_tma_units` | `0` | `1` | `1` | TMA execution units per SM; `0` disables the TMA pipeline |
| `-gpgpu_tma_transaction_slots` | `0` | default | `16` | Active TMA transactions accepted from warps per SM; a full table backpressures new TMA copies, and `0` is unlimited |
| `-gpgpu_tma_max_inflight` | `0` | `384` | `1024` | Aggregate in-flight TMA request capacity per SM, shared by all TMA sources; `0` is unlimited |
| `-gpgpu_tma_request_granularity` | `32` | `128` | `32` | Bytes represented by one TMA memory request |
| `-gpgpu_tma_request_width` | `1` | default | default | TMA memory requests issued per TMA unit per cycle |
| `-gpgpu_tma_response_width` | `1` | default | default | TMA response tokens accepted per SM per cycle |
| `-gpgpu_tma_issue_to_next_instruction_latency` | `0` | default | `168` | Issue-side warp occupancy after an active regular TMA copy; independent of asynchronous data completion |
| `-gpgpu_tma_oob_l2_traffic` | `1` | `1` | `1` | Route out-of-bounds TMA fill traffic through L2 |
| `-ptx_opcode_latency_tma` | `33` | `32` | `32` | TMA instruction latency in SM cycles |
| `-ptx_opcode_initiation_tma` | `33` | `32` | `32` | Minimum TMA issue interval in SM cycles |
| `-gpgpu_num_cp_async_units` | `0` | `1` | `1` | Ordinary `cp.async` execution units per SM; `0` disables this pipeline |
| `-gpgpu_cp_async_max_inflight` | `0` | `256` | `192` | Maximum in-flight ordinary `cp.async` requests per SM; `0` is unlimited |
| `-gpgpu_cp_async_request_width` | `1` | `4` | `4` | Ordinary `cp.async` requests issued per SM per cycle |
| `-gpgpu_cp_async_response_width` | `1` | `4` | `4` | Ordinary `cp.async` responses accepted per SM per cycle |
| `-gpgpu_cp_async_request_granularity` | `32` | `128` | default | Bytes represented by one ordinary `cp.async` request |
| `-gpgpu_cp_async_wait_release_latency` | `5` | `5` | `5` | Warp-release latency after a `cp.async.wait_group` condition is satisfied |
| `-ptx_opcode_latency_cp_async`, `-ptx_opcode_initiation_cp_async` | `7` | `7` | `7` | Ordinary `cp.async` latency and issue interval |
| `-ptx_opcode_latency_cp_async_commit`, `-ptx_opcode_initiation_cp_async_commit` | `7` | `7` | `7` | `cp.async.commit_group` latency and issue interval |
| `-ptx_opcode_latency_cp_async_wait`, `-ptx_opcode_initiation_cp_async_wait` | `5` | `5` | `5` | `cp.async.wait_group` and `wait_all` latency and issue interval |
| `-gpgpu_num_tensormap_units` | `0` | default | `1` | TensorMap descriptor execution units per SM |
| `-ptx_opcode_latency_tensormap`, `-ptx_opcode_initiation_tensormap` | `1,1,1` | default | `11,448,79` / `1,1,1` | Latency and issue interval for replace, `cp_fenceproxy`, and TensorMap fence operations; RTX 5090 timing is charged only to the active leader fragment |
| `-gpgpu_mbarrier_arrive_latency` | `0` | `29` | `29` | Delay before an arrive operation updates the barrier |
| `-gpgpu_mbarrier_trywait_latency` | `32` | `32` | `34` | Deterministic no-hint maximum suspension for `mbarrier.try_wait`; an explicit PTX hint overrides the bound |
| `-gpgpu_mbarrier_predicate_latency` | `0` | default | `34` | Minimum issue-to-predicate-ready latency for no-hint `mbarrier.try_wait` |
| `-gpgpu_mbarrier_phase_wakeup_latency` | `0` | default | `110` | Delay from a notified phase transition to a suspended successful `mbarrier.try_wait` resuming |
| `-gpgpu_barrier_release_latency` | `0` | default | `20` | Delay from CTA `bar.sync` satisfaction to warp release |
| `-gpgpu_shmem_load_min_dispatch_cycles` | `1` | default | `2` | Minimum ordinary shared-load dispatch service time per warp instruction; vector accesses still count every scalar element |
| `-gpgpu_shmem_load_issue_interval` | `0` | default | `4` | Minimum issue-to-issue recurrence for ordinary shared loads from one warp; other instruction classes remain issuable |
| `-gpgpu_shmem_store_min_dispatch_cycles` | `1` | default | `2` | Minimum aggregate ordinary shared-store dispatch service time per warp instruction |
| `-gpgpu_shmem_store_issue_interval` | `0` | default | `4` | Minimum issue-to-issue recurrence for ordinary shared stores from one warp; other instruction classes remain issuable |
| `-gpgpu_mio_issue_interval` | `0` | default | `2` | Aggregate service interval across one SM for instruction classes included in the simulator's MIO model |
| `-gpgpu_mio_issue_queue_depth` | `0` | default | `16` | Modeled frontend run-ahead capacity for aggregate MIO service; `0` selects a strict issue gate |
| `-gpgpu_shmem_per_block_optin` | `0` | `232448` | `101376` | Opt-in shared-memory limit per CTA; `0` inherits `-gpgpu_shmem_per_block` |
| `-gpgpu_max_dynamic_smem_prefer_occupancy_carveout` | `0` | `1` | default | Model the driver selecting an occupancy-oriented shared-memory/L1 carveout when no explicit preference is supplied |

### Scalar Predicate Execution

| Option | Code default | SM90_H100 | SM100_B200 | SM120_RTX5090 | Meaning |
| --- | ---: | ---: | ---: | ---: | --- |
| `-ptx_opcode_latency_predicate` | `0` | default | `5` | `5` | Result latency for SETP and SELP; `0` preserves the legacy one-cycle ALU dependency behavior |
| `-gpgpu_alu_scoreboard_forwarding` | `0` | default | `1` | `1` | Make ordinary ALU dependency readiness follow configured opcode latency while preserving physical pipeline and writeback timing |

With ALU scoreboard forwarding enabled, a producer admitted to its execution
unit at cycle `E`, issued at cycle `I`, and configured with latency `L` becomes
dependency-ready at `max(I + L, E + max(L - 2, 0))`. Additional collector or
execution-queue delays remain visible. The physical pipeline and writeback run
to completion, and producer identities protect younger writes from older
completion events. Memory, tensor-core, and asynchronous barrier results are
excluded.

### Matrix Execution

> [!NOTE]
> The comma-separated MMA latency and initiation lists follow this shape/type
> order: `m16n8k16.f16`, `m16n8k8.tf32`, `m16n8k32.int8`, `m16n8k8.f16`,
> `m16n8k8.bf16`, `m16n8k4.tf32`, and `m16n8k16.int8`.

| Option | Code default | SM90_H100 | SM100_B200 | SM120_RTX5090 | Meaning |
| --- | ---: | ---: | ---: | ---: | --- |
| `-ptx_opcode_latency_tensor` | `64` | `22,32,19,32,32,32,19` | `34,32,19,32,32,32,19` | `34,32,16,32,32,32,16` | MMA result latency by shape and type |
| `-ptx_opcode_initiation_tensor` | `64` | `6,32,19,32,32,32,19` | `34,32,19,32,32,32,19` | `32,32,16,32,32,32,16` | MMA issue interval by shape and type |
| `-gpgpu_cta_load_balance` | `0` | `1` | `1` | `1` | Cap CTAs per SM for uniform kernels using `ceil(total_ctas / total_sms)` |
| `-gpgpu_cta_replacement_latency` | `0` | default | `1200` | default | Per-SM hardware CTA slot transition after resource release; a never-used slot is immediately available and slots on different SMs transition in parallel |
| `-gpgpu_ldmatrix_min_dispatch_cycles` | `1` | `4` | `4` | `4` | Minimum LDMATRIX dispatch service time per warp instruction; the decoded x1/x2/x4 collective width still applies when larger |

`ldmatrix` and `stmatrix` execute through the shared-memory LD/ST path.
`-gpgpu_ldmatrix_min_dispatch_cycles` sets the LDMATRIX dispatch lower bound;
the decoded aligned `.x1`, `.x2`, or `.x4` collective width may require more
cycles. STMATRIX uses its decoded aligned collective width and is unaffected
by this option.

The public SM90 configuration also models asynchronous WGMMA execution. SS
uses shared-memory operands for A and B; RS uses registers for A and shared
memory for B. SM120 does not set the WGMMA-specific options.

| Option | Code default | SM90_H100 | Meaning |
| --- | ---: | ---: | --- |
| `-ptx_opcode_latency_wgmma_ss`, `-ptx_opcode_initiation_wgmma_ss` | `4,4,4,4` | `17,17,17,17` | Non-overlappable SS tensor-pipe latency and issue interval for N = 8, 16, 32, and 64 |
| `-ptx_opcode_latency_wgmma_rs`, `-ptx_opcode_initiation_wgmma_rs` | `12,12,12,12` | `17,17,17,17` | Non-overlappable RS tensor-pipe latency and issue interval |
| `-ptx_opcode_completion_wgmma_ss` | `66,66,66,66` | `66,66,66,66` | Overlappable SS completion tail |
| `-ptx_opcode_completion_wgmma_rs` | `64,65,64,64` | `64,65,64,64` | Overlappable RS completion tail |
| `-ptx_opcode_completion_wgmma_int_ss` | `64,64,64,64` | `64,64,64,64` | Overlappable INT/B1 SS completion tail |
| `-ptx_opcode_completion_wgmma_int_rs` | `62,62,62,61` | `62,62,62,61` | Overlappable INT/B1 RS completion tail |
| `-ptx_opcode_compute_throughput_wgmma` | `4096,2048,8192,8192,65536` | `4096,2048,8192,8192,65536` | Per-SM work/cycle for FP16/BF16, TF32, FP8, INT8, and B1 |
| `-gpgpu_wgmma_issue_chain_ss` | `0,0,0,0,64` | `7,0,4,20,64` | SS issue-chain throttle encoded as `depth,startup_gap,fast_gap,slow_gap,reset_gap`; depth `0` disables it |
| `-gpgpu_wgmma_issue_chain_rs` | `0,0,0,0,64` | `7,0,3,13,64` | RS issue-chain throttle using the same encoding |
| `-gpgpu_wgmma_admission_queue_depth_ss` | `0` | `6` | Per-SM SS operations admitted but not yet consumed by the tensor backend; `0` disables it |
| `-gpgpu_wgmma_admission_queue_depth_rs` | `0` | `5` | Per-SM RS operations admitted but not yet consumed by the tensor backend; `0` disables it |

WGMMA register-file pressure is represented by pending traffic tokens sharing
the normal operand-collector read budget:

| Option | Code default | SM90_H100 | Meaning |
| --- | ---: | ---: | --- |
| `-gpgpu_reg_file_read_bytes_per_cycle` | `0` | `1024` | Total register-file read budget per SM cycle; `0` is unlimited |
| `-gpgpu_wgmma_rf_traffic_enable` | `0` | `1` | Enable WGMMA register-file traffic tokens |
| `-gpgpu_wgmma_rf_traffic_bytes_per_cycle` | `0` | `512` | Maximum WGMMA traffic drained per SM cycle |
| `-gpgpu_wgmma_rf_traffic_share_read_budget` | `0` | `1` | Charge WGMMA traffic against the normal register-file read budget |
| `-gpgpu_wgmma_rf_traffic_assume_accumulate` | `1` | `0` | Include accumulator reads in the WGMMA traffic tokens |
| `-gpgpu_wgmma_rf_traffic_include_rs_a` | `0` | `0` | Include register-A operand reads for RS WGMMA |

### PTX Transformation

| Option | Code default | SM90_H100 | SM100_B200 | SM120_RTX5090 | Meaning |
| --- | ---: | ---: | ---: | ---: | --- |
| `-gpgpu_ptx_register_allocator` | `0` | `1` | `0` | `1` | Enable conservative PTX virtual-register aliasing |
| `-gpgpu_ptx_register_allocator_stats` | `0` | `0` | `0` | `0` | Print register-allocation statistics |
| `-gpgpu_ptx_reorder` | `0` | `1` | `1` | `1` | Enable conservative PTX instruction reordering |
| `-gpgpu_ptx_reorder_sass_guided` | `0` | `1` | `1` | `1` | Guide PTX reordering with auto-extracted SASS/PTX-line anchors |

When SASS-guided reordering is enabled, FlashGPU-Sim generates a guide for each
PTX module at load time, before parsing and reordering. Generation uses
`python3`, `ptxas`, and `nvdisasm`. The CUDA tools come from
`PTXAS_CUDA_INSTALL_PATH`, falling back to `CUDA_INSTALL_PATH`. Select a toolkit
compatible with the workload's PTX version and target architecture; it can
differ from the toolkit used to build the simulator.

FlashGPU-Sim also loads the single `*.rules` file in the run directory. The
supplied SM90, SM100, and SM120 configurations include
`sass_primary_hints.rules` and enable the feature.
Functions without a rule-covered PTX opcode use conservative plain reordering.
A function that contains covered PTX but has no mapped SASS anchor fails
explicitly. When at least one anchor maps, covered PTX without guide evidence
keeps its conservative crossing constraints. Repeated copies of the same
primary SASS opcode stay unanchored because they do not identify a unique
position; missing candidates or different primary opcodes remain fatal.

### Memory-System Controls

These controls describe architecture-specific memory locality and local
interconnect behavior. They should be changed together with the corresponding
topology and address mapping.

| Option | Code default | SM90_H100 | SM120_RTX5090 | Meaning |
| --- | ---: | ---: | ---: | --- |
| `-gpgpu_ipoly_non_power2_balanced` | `0` | `2` | default | Non-power-of-two IPOLY policy; mode `3` uses a bijective cyclic rotation; mode `7` independently hashes channel/slice; mode `4` rotates each decoded stripe; mode `5` keeps one channel rotation for an entire decoded DRAM bank-row; mode `6` keeps mode `5`'s channel mapping and independently hashes only the local L2 slice |
| `-gpgpu_ipoly_channel_stable_l2slice` | `0` | `0` | default | Keep the decoded DRAM channel stable while hashing the L2 slice |
| L2 data-port width | cache-line width | `32 B/cycle` | `32 B/cycle` | Per-subpartition bandwidth; H100 has 160 subpartitions, giving 7.68 TB/s at 1.5 GHz |
| `-gpgpu_l2_partition_count` | `1` | `2` | default | Coarse L2/locality partitions; `1` disables remote-partition detection |
| `-gpgpu_l2_partition_extra_latency` | `0` | `150` | default | Extra cycles for an access to a remote coarse L2 partition |
| `-icnt_use_voq` | `0` | `1` | `1` | Use virtual output queues in the local crossbar |
| `-icnt_multi_grant_request` | `0` | default | `1` | Permit one request-network input to grant multiple outputs per cycle |
| `-icnt_multi_grant_reply` | `0` | default | `1` | Permit one reply-network input to grant multiple outputs per cycle |

The B200 transport model uses the following independent integer service widths.
For the sector-service options, `0` preserves the legacy packet-per-tick path;
a positive value is a 32-byte sector budget for the stated local tick. The
LD/ST request option follows the same convention: `0` preserves the
legacy LD/ST-cycle path, while a positive value counts coalescer children.
Under B200's `coalesce_arch=100`, every such child is one 32-byte sector.

The B200 configurations leave `-gpgpu_mem_unit_ports` at its code default of
one. Raising that older option repeats the complete LD/ST-unit cycle, including
request generation, shared-memory and L1 cache activity, response handling,
and writeback. The dedicated request width below drains multiple children only
for global/local operations which already bypass L1D (`.cg`, no L1D,
or the existing global skip-L1 policy); it does not repeat or widen an L1D
access. These 32-byte `m_accessq` entries are internal sector children: one
physical L2 request may cover one to four sectors of the same 128-byte line, so
the model does not claim that each child is a distinct physical request.

The dedicated LD/ST response width applies a sector budget only to
global/local response staging and packet retirement. The final sector enqueues
one instruction-level RF/scoreboard completion through the legacy writeback
arbiter; shared, texture, constant, L1D, and writeback behavior keep their
legacy cadence.

TMA and ordinary `cp.async` keep their existing local producer and consumer
limits rather than borrowing the LD/ST width. B200 makes their
32-byte request granularity and width of four explicit, so either type can use
the complete four-sector shared transport budget when it runs alone. A mixed
response stream still shares the single cluster-dispatch budget shown below.
`-gpgpu_tma_request_bytes_per_cycle` remains at its code default of `0`, which
disables the additional byte-credit limiter instead of restricting service.

| Option | Code default | SM100_B200 | Meaning |
| --- | ---: | ---: | --- |
| `-icnt_request_input_sectors_per_cycle` | `0` | `4` | Request sectors per local-xbar input and ICNT tick |
| `-icnt_request_output_sectors_per_cycle` | `0` | `4` | Request sectors per local-xbar output and ICNT tick |
| `-gpgpu_l2_request_ingress_sectors_per_cycle` | `0` | `4` | Request sectors entering each memory subpartition and L2 tick |
| `-gpgpu_l2_rop_delay_output_sectors_per_cycle` | `1` | `2` | Ready 32-byte sector children leaving each ROP-delay queue per L2 instance and L2 tick |
| `-gpgpu_l2_response_egress_sectors_per_cycle` | `0` | `4` | Response sectors leaving each memory subpartition and ICNT tick |
| `-icnt_reply_input_sectors_per_cycle` | `0` | `4` | Reply sectors per local-xbar input and ICNT tick |
| `-icnt_reply_output_sectors_per_cycle` | `0` | `4` | Reply sectors per local-xbar output and ICNT tick |
| `-gpgpu_cluster_response_ingress_sectors_per_cycle` | `0` | `4` | Reply sectors entering a cluster FIFO per target SM and core tick |
| `-gpgpu_cluster_response_dispatch_sectors_per_cycle` | `0` | `4` | Shared response sectors dispatched per target SM and core tick |
| `-gpgpu_ldst_request_width` | `0` | `4` | Internal 32-byte global/local bypass children injected per SM and core tick; `0` preserves the legacy LD/ST-cycle path |
| `-gpgpu_ldst_response_sectors_per_cycle` | `0` | `4` | LD/ST response sectors advanced per SM and core tick |
| `-gpgpu_cta_replacement_latency` | `0` | `1200` | Per-SM hardware CTA slot transition after resource release; a never-used slot is immediately available and different SMs transition in parallel |
| `-gpgpu_tma_max_inflight` | `0` | `3200` | Issued TMA child requests awaiting response per SM; `0` is unlimited. The full-model value covers the uniform 800-cycle DRAM approximation's bandwidth-delay product while response service width independently limits steady-state bandwidth |
| `-gpgpu_tma_request_granularity` | `32` | `32` | Bytes represented by one TMA request |
| `-gpgpu_tma_request_width` | `1` | `4` | TMA requests issued per TMA unit and core tick |
| `-gpgpu_tma_response_width` | `1` | `4` | TMA response tokens consumed per SM and core tick |
| `-gpgpu_cp_async_request_granularity` | `32` | `32` | Bytes represented by one ordinary `cp.async` request |
| `-gpgpu_cp_async_request_width` | `1` | `4` | Ordinary `cp.async` requests issued per SM and core tick |
| `-gpgpu_cp_async_response_width` | `1` | `4` | Ordinary `cp.async` response tokens consumed per SM and core tick |
| `-gpgpu_mbarrier_trywait_latency` | `32` | `32` | No-hint maximum suspension; an explicit PTX hint selects the deterministic hinted-wait policy |
| `-gpgpu_mbarrier_phase_wakeup_latency` | `0` | `110` | Additional aggregate wakeup delay after a phase notification makes a suspended successful `mbarrier.try_wait` ready |

### Experimental Controls

The supported configurations leave the following sensitivity controls at
their code defaults. They are useful for isolating bottlenecks, but do not
represent the calibrated default models.

| Option | Code default | Meaning |
| --- | ---: | --- |
| `-gpgpu_tma_idealized_memory` | `0` | Complete TMA memory requests immediately |
| `-gpgpu_cp_async_idealized_memory` | `0` | Complete ordinary `cp.async` requests immediately |
| `-gpgpu_tensor_core_issue_queue_depth` | `0` | Add an ideal pre-functional-unit tensor-core queue; `0` disables it |
| `-gpgpu_mio_queue_depth` | `0` | Per-scheduler admission depth for instructions explicitly marked as MIO clients; `0` disables it |
| `-gpgpu_tensor_core_skip_writeback` | `0` | Complete tensor-core instructions without the register-file writeback path |
| `-gpgpu_tensor_core_units_per_sub_partition` | `1` | Tensor issue units sharing each ideal queue subpartition |
| `-gpgpu_tma_request_bytes_per_cycle` | `0` | Apply a TMA request-side byte budget; `0` disables the budget |
| `-gpgpu_dram_frfcfs_rowhit_first` | `0` | Prefer row-hit banks during FR-FCFS bank assignment |

## Runtime Tracing

Use `-trace_enabled`, `-trace_components` and the sampling options to select
stdout diagnostics. See the [runtime tracing guide](../docs/tracing.md) for
component names, examples and timestamp meanings.

## Custom Configurations

Create a custom configuration by copying the closest supported model as a
complete directory:

```bash
cp -a configs/SM120_RTX5090 configs/MY_CUSTOM_CONFIG
$EDITOR configs/MY_CUSTOM_CONFIG/gpgpusim.config
```

The directory must contain `gpgpusim.config`. A configuration may also include
an interconnect file used by the selected network backend and a
`sass_primary_hints.rules` file for SASS-guided PTX reordering. Keeping these
files together makes the directory self-contained when it is copied into a
workload's run directory.

When changing topology, update the SM count, memory channels, subpartitions,
L2 geometry, address mapping, and interconnect endpoints as one consistent
model. Do not infer an interconnect topology from the SM count alone.

After building FlashGPU-Sim and sourcing `setup_environment`, verify discovery
from the repository root and run a matching integration test:

```bash
./tests/run_tests.py list-configs
./tests/run_tests.py -c MY_CUSTOM_CONFIG run \
  --arch sm120 --group integration CudaVectorAdd
```

Use `--arch sm90` and an SM90 test group for a Hopper configuration. See the
[test guide](../tests/README.md) for the supported architecture/test-group hierarchy.

When troubleshooting a custom configuration:

- **Configuration not discovered:** Confirm that it is a direct child of
  `configs/` and contains a readable `gpgpusim.config`.
- **Simulation fails at startup:** Check compute-capability compatibility,
  then verify the memory topology, cache geometry, address mapping, and
  interconnect as one consistent model.
- **Unexpected performance:** Compare the complete run directory with its base
  configuration and confirm that an automation script has not recopied the
  bundled default configuration over local edits.


