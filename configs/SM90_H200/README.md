# SM90_H200

Product-scale **H200 NVL** packing for published cycle calibration.

**This is the default full-chip GPC map** for published H200 calibration.

## Packing (`inferred`, not a measured SMID layout)

| GPC | Enabled SMs | PG'd CPC slots (of 18) |
|-----|------------:|-----------------------:|
| 0–5 | 16 | 2 |
| 6–7 | 18 | 0 |

Total SMs = **132**. Knob: `-gpgpu_gpc_sms 16,16,16,16,16,16,18,18`.

TB-cluster `product(clusterDim) ≤ 16` (min enabled SMs in a GPC).

## Occupancy

CUDA CC 9.0: 2048 threads / 64 warps / 32 blocks per SM (`-gpgpu_shader_core_pipeline 2048:32`, `-gpgpu_shader_cta 32`).

## HBM and L2 geometry

`-gpgpu_n_mem 94` is derived from the
[NVIDIA H200 NVL product brief](https://dam-cdn.nvd.orangelogic.com/AssetLink/7n7vya4684sdccfyy6kv37ek5lw702h7.pdf)'s
6016-bit bus: 94 simulated channels × 64 bits. At the specified 3201 MHz
memory clock and data-command ratio 2, the modeled peak is 4.814 TB/s versus
the brief's 4.813 TB/s. Two subpartitions per channel produce 188 L2 slices;
the existing 320 KiB slice geometry therefore models 58.75 MiB total L2.

Selected latency and throughput knobs use validation-clean rows from H200 job
2119329. That job is only a partial hardware pass (its 4096^3 GEMM case
failed). Unmeasured fields use H100 same-Hopper baselines.

## Relationship

This is the H200 NVL calibration config. SM90_H200_SXM derives from it
with the SXM reported boost clock; both have the DSM fabric on.
Driver-reported identity is 141 GiB, 6144-bit bus, 60 MiB L2; the
6016-bit / 58.75 MiB figures above are the modeled timing geometry.

Model and knobs: `docs/cluster_noc/README.md`.

## Usage

```bash
export OMP_NUM_THREADS=4
export FLASHGPU_ALLOW_CC_MISMATCH=1
# list-configs includes this directory name
```
