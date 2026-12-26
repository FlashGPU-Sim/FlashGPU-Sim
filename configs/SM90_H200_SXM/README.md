# SM90_H200_SXM

NVIDIA H200 SXM derived from [`SM90_H200`](../SM90_H200/README.md) (H200 NVL).
Same GH100 silicon: 132 SMs, 141 GiB HBM3e at 4.8 TB/s, driver-reported
6144-bit bus and 60 MiB L2 (timing models 94 channels = 6016 bits and
58.75 MiB of L2 slices). The only product difference modeled here is the
reported boost clock: 1980 MHz (SXM) instead of 1785 MHz (NVL).

Timing knobs are the H200 NVL calibration retained unchanged, including the
1785 MHz modeled core clock and the inferred 6x16+2x18 GPC packing. This is
not an SXM timing recalibration and makes no silicon claim.
