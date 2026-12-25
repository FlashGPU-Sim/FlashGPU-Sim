# TCGen05 Support

This directory contains the functional and execution-driven TCGen05/TMEM
support for Blackwell PTX execution.

Current scope:

- `cta_group::1` and `cta_group::2` (CTA-pair) operation: alloc /
  dealloc / relinquish (one warp per CTA), MMA, CP and shift touch
  both CTAs' Tensor Memory; the pair halves of A (rows), B (columns),
  D (rows) and the sparsity metadata are gathered from / written to
  each CTA at the same descriptor/TMEM offsets.
- Dense and sparse (`.sp`) `.kind::f16` MMA (f16/bf16 inputs, f16 or
  f32 accumulator, 2:4 sparsity) and `.kind::tf32` MMA (tf32 inputs,
  f32 accumulator, 1:2 sparsity), including the PTX datapath layouts
  A/B/C/D/F, sparsity-metadata TMEM layout and selector,
  disable-output-lane masks and scale-input-d.
- Dense and sparse `.kind::f8f6f4` MMA (E4M3/E5M2/E3M2/E2M3/E2M1
  inputs, mixed A/B formats, negate, f32 accumulator, K=32 dense /
  K=64 sparse 2:4) and `.kind::i8` MMA (s8/u8 inputs, s32
  accumulator, optional saturation, K=32 dense / K=64 sparse),
  `cta_group::1` and `::2`, A in shared memory or TMEM (narrow TMEM
  packing is byte containers, four per word, f6/f4 included).
- `.ws` / `.ws.sp` weight-stationary MMA (`cta_group::1` only, kinds
  f16/tf32/f8f6f4/i8, M=32/64/128, dense N=64/128/256, sparse
  N=64/128; datapath layouts D/E/G with per-segment A tiles when A
  is in TMEM), collector buffers (`.collector::a::{fill,use,lastuse,
  discard}` non-.ws, `.collector::b0..b3::...` .ws; kind/shape/type
  checked on use), the nonzero zero-column-mask descriptor (submask
  generation, column shift into physical B columns, enable bit 0 =
  all-zero mask), and idesc bits 30-31 maximum B-reuse shift
  (0/8/16/32, rejected outside .ws).  Collector B stores the logical
  B after the fill's shift/mask; a use must present the same
  shift/mask.
- `.ashift` on the A-in-TMEM convolution forms (`mma`/`mma.sp`,
  kinds f16/tf32/f8f6f4/i8, M=128/256; illegal with
  `.collector::a::use`/`::fill`).  PTX does not state the vacated
  first row's value or whether TMEM itself is modified, and no
  CUTLASS/hardware reference was found; the simulator assumption is
  that the effective A row 0 is zero, row i takes old row i-1, the
  last row of each CTA's TMEM is dropped (per-CTA boundary for
  M=256 / cta_group::2), and TMEM is not modified.  Sparse .ashift shifts the packed A
  rows before metadata expansion (metadata of the destination row).
- Dense block-scaled MMA: `.kind::mxf8f6f4` (UE8M0 scales,
  `.scale_vec::1X`/`.block32`, K=32), `.kind::mxf4` (E2M1, UE8M0,
  `.scale_vec::2X`/`.block32`, K=64) and `.kind::mxf4nvf4` (E2M1,
  UE4M3 scales with `.scale_vec::4X`/`.block16`, or UE8M0 with
  `.scale_vec::2X`/`.block32` or `.scale_vec::4X`/`.block16`, K=64).
  Scale factors are read from TMEM in the PTX scale-factor layout
  (32 lanes per subpartition, SFA_ID/SFB_ID byte sub-columns).
- Narrow operands are gathered from shared memory through the matrix
  descriptor in K-major core-matrix layout, with no-swizzle and
  32B/64B/128B swizzle modes.
- TMEM allocation, deallocation, register load/store, and accumulator storage.
- Parsing and validation for the TCGen05 instruction family; functional
  support is limited to the variants described here.
- A per-SM asynchronous timing unit with thread-stream MMA/CP/shift ordering,
  warp-stream LD/ST waits, commit-to-mbarrier completion, issue intervals,
  queue backpressure, and timing statistics.
- MMA service time derived from decoded `2*M*N*K` work (logical K for
  sparse; charged to the issuing SM only for `cta_group::2`). The B200
  config uses 8192 FLOP/SM-cycle, a one-cycle issue interval, and a 160-cycle
  completion tail. These combine a counter-informed service rate with an
  effective completion overhead; they do not establish timing accuracy for
  every TCGen05 variant. Narrow and block-scaled kinds reuse the same
  work-based service time; their relative throughput is not calibrated.

Model limits:

- MMA completion uses a fixed tail. The asynchronous queue depth is
  configurable; `0` leaves it unlimited, as in the B200 configuration.
- CP/shift and vector-width-specific LD/ST timing use configurable tables
  with provisional one-cycle defaults.
- TMEM banking and contention are not modeled. LD/ST share the tensor-pipeline
  and register-file infrastructure; there is no independent TMEM byte-rate
  knob.

Unsupported execution variants (parsed where noted, then rejected
fail-closed with a named message rather than approximated):

- Sparse and cta_group::2 block-scaled forms, collector buffers with
  block-scaled kinds, the mxf4 K=96 form, MN-major (transposed)
  narrow/block-scaled operands, and the 128B-with-32B-atomicity
  shared swizzle mode.  The .ws.sp sparsity-metadata TMEM layout is
  modeled segment-locally and the narrow-sparse metadata chunks 8-15
  in the next TMEM column; neither mapping is PTX-figure-verified.
  f16/tf32 shared operands are gathered linearized (descriptor
  swizzle/LBO/SBO not modeled); narrow K-major gather models swizzle.
- `.kind::ti16` and `tcgen05.ld.red` (sm_107-family / sm_101a+sm_103a
  only, not sm_100).
