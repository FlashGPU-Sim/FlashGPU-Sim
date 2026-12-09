# Experimental RTX 3070 Ti Laptop GPU configuration

This configuration models the measured GeForce RTX 3070 Ti Laptop GPU (GA104,
compute capability 8.6). It targets PTX replay of FP16 GEMM and attention
workloads with FP32 accumulation. It enables tensor MMA and ordinary
`cp.async`, with TMA and TensorMap units disabled.

## Model parameters

| Setting | Value |
| --- | --- |
| Streaming multiprocessors | 46 |
| Maximum resident threads / CTAs per SM | 1,536 / 16 |
| L2 capacity / GDDR6 interface | 4 MiB / 256-bit |
| Core, interconnect, L2 and DRAM clocks (MHz) | 507, 1,132, 1,132, 3,000.5 |
| Kernel launch delay | 1,500 simulated core cycles |
| Ordinary `cp.async` request / response width | 2 requests / 4 responses per SM per cycle |

The SM count and resource limits come from device profiling. The modeled
core clock follows the effective clock observed in the Nsight Compute
profiling setup. The fabric clocks, internal timing and memory topology are
model estimates. The fixed launch delay and async-copy widths are calibration
settings. General PTX reordering is enabled. SASS-guided reordering is disabled.

## Saved validation results

One configuration was used across all 64 cases. Cycle MAPE is the arithmetic
mean of the per-case absolute percentage error relative to the hardware
reference. The comparison uses Nsight Compute `sm__cycles_elapsed.avg` and
the simulator's `gpu_tot_sim_cycle`. See the per-case
[measurements and output checks](validation/cycles.csv).

| Workload | Output checks passed | Cycle MAPE |
| --- | ---: | ---: |
| FP16 GEMM | 40/40 | 15.31% |
| Triton pointer-load attention forward | 8/8 | 9.71% |
| Official FlashAttention 1 forward | 8/8 | 17.75% |
| Official FlashAttention 2 forward | 8/8 | 3.44% |
| **All cases** | **64/64** | **13.43%** |

50 of 64 cases had an absolute cycle error of at most 20%. The largest
absolute error was 35.19% on the FA1 full-attention case with batch 8,
sequence length 128, 16 heads and head dimension 128. These results describe
the workload set and profiling conditions listed here.

## Workloads and replay

The workload family definitions follow the RTX 4060 experiment in
[PR #59](https://github.com/FlashGPU-Sim/FlashGPU-Sim/pull/59).

- [GEMM](workloads/gemm_paper_fp16_cases.csv) uses 40 fixed-tile FP16 cases
  with a 64 × 64 × 32 tile, four warps and three stages.
- [Triton attention](workloads/fa_triton_pointer_fp16_cases.csv) uses eight
  pointer-load forward-attention cases with both full and causal masks.
- [Official FA1 and FA2](workloads/fa_official_fa1_fa2_fp16_cases.csv) covers
  eight shapes per implementation at batch 8 and sequence lengths 128 and 256.

Generate SM86 captures for Triton workloads or use the corresponding CUDA
harness for the official kernels. Profile native execution with Nsight Compute
and save the output for comparison. Copy [gpgpusim.config](gpgpusim.config) to
the replay working directory, then compare the replayed outputs and cycle
counts with the native references. The CSV files record the workload
definitions and saved results.

## Simulator revision and dependencies

The saved results are from simulator revision `06aa70a8` from PR #59 with a
local packed-BF16 PTX fix. The compact pipeline-width list relies on mapping
values to enabled stages. This is tracked in
[PR #73](https://github.com/FlashGPU-Sim/FlashGPU-Sim/pull/73) and
[PR #78](https://github.com/FlashGPU-Sim/FlashGPU-Sim/pull/78). The official FA1
module also contains `.bf16x2` PTX when the selected workload uses FP16.
Loading that module in the validated setup required the local packed-BF16 fix,
which is a separate follow-up. The table reports the archived run with those
dependencies. The current upstream base still needs replay validation.
