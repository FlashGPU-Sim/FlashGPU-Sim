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
  every TCGen05 variant.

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

- Warp-specialized (`.ws`) MMA and collector buffers, `.ashift`.
- Block scaling and the narrow kinds `.kind::f8f6f4` / `.kind::i8` /
  `.kind::mxf8f6f4` / `.kind::mxf4` / `.kind::mxf4nvf4` (standalone
  narrow/block-scaled change).
- `.kind::ti16` and `tcgen05.ld.red` (sm_107-family / sm_101a+sm_103a
  only, not sm_100).
- Shared-memory swizzle/LBO/SBO operand gather (standalone swizzle
  change); operands are gathered linearized as before.
