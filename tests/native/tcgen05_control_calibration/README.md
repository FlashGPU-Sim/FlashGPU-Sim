# B200 CP/control and ordinary TMEM store follow-up

This is an unmeasured native package, not a completed timing qualification.
It follows the 2026-12-27 packed/half-warp TMEM calibration and does not change
simulator timing constants. The outstanding questions are the CP/control
decomposition and the ordinary 32x32b x32 store burst discrepancy.

## Measurements

- Control: loop-only, already-completed query, ordinary arrive/wait, empty TC
  commit/wait, and CP batch/commit/wait. CP uses 128x256b, 128x128b and 4x256b,
  CTA groups 1/2, depth 1/2/4/8. A dependent 16-instruction integer gap for
  selected cases tests overlap; it is not specified as 16 cycles.
- Queries compare test_wait and try_wait; ready-query cases also cover explicit
  try_wait hints 0 and 128. The hint is in nanoseconds, not cycles, and is not
  a guaranteed suspension duration. See NVIDIA PTX ISA, mbarrier.test_wait /
  mbarrier.try_wait:
  https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html
- An exact cubin ablation replaces timed YIELD instructions with NOP while
  retaining encoded scheduling fields. It includes retry-loop YIELD if emitted.
  This variant is SASS-only; its embedded PTX is deliberately unchanged.
- Ordinary TMEM stores: x8/16/32/64, depths 1/4/8, wait after every instruction
  or after each batch, one/four warps. Destinations do not overlap within a
  batch. Every batch drains before reuse; allocation is 512 columns.

There are 344 native timing points (64/256 iterations), three native repeats
each, and 172 NCU full reports at 256 iterations. Only two clock reads surround
each complete loop. Preparation and exhaustive destination checks are outside
the window. Control logs include poll counts and an independently checked
integer checksum. Private per-iteration barriers avoid phase-reuse ambiguity.
Raw cycles and queries must be analyzed together; a loop slope is not a bare
instruction latency. Group-2 results retain both CTA ranks, not their average.

## Build and local qualification

Run build.py in the CUDA 13.3/GCC 11.4 environment used by PR71. It emits native
static-cudart and replay dynamic-cudart pairs from the same object, cubin/PTX,
SASS, source, config, decoder, SHA256SUMS and a static audit. No spills or global
memory operations are permitted inside clock windows; actual CP/store work is
checked after ptxas. Do not modify a sealed package; build a new revision.

The local gate is reduced-iteration numeric replay of all specializations and
launch shapes: 282 launches, PTX/SASS originals and SASS-only NOP controls.
This validates simulator execution, not real B200 timing or correctness.

PTX parity test_wait uses the shared barrier predicate path with an immediate
deadline. State-token test_wait is outside this addition. SASS PHASECHK without
TRYWAIT still uses the legacy suspending timing path: its native/replay poll
counts are diagnostic evidence, not proof that nonblocking timing is correct.
Keep that model gap separate from CP transfer latency when analyzing results.

## On B200

No compiler or source rebuild is needed on the rented host. Use a driver that
supports CUDA 13.3 / sm_100a and install Nsight Compute. Results must be outside
the package. From the extracted package directory:

```
sha256sum -c SHA256SUMS
python3 collect.py /absolute/path/results --plan-only
python3 collect.py /absolute/path/native-results --ncu /path/to/ncu
```

Native timing runs are not clock-locked; NCU uses `--set full --clock-control
base --cache-control all`, matching previous captures. Preserve raw cycles,
frequencies, all .ncu-rep files, CSVs, errors, environment and hashes. Collection
continues after individual failures and never treats an absent NCU report as
success. Archive and verify results locally before releasing the server.
