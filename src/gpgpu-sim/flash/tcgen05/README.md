# TCGen05 Support

This directory contains the functional and execution-driven TCGen05/TMEM
support for Blackwell PTX execution.

Current scope:

- `cta_group::1` only.
- Dense `.kind::f16` MMA with f16/bf16 inputs and f32 accumulator output.
- Dense `.kind::f8f6f4` MMA (E4M3/E5M2/E3M2/E2M3/E2M1 inputs, mixed
  A/B formats, negate, f32 accumulator, K=32) and `.kind::i8` MMA
  (s8/u8 inputs, s32 accumulator, optional saturation, K=32).
- Dense block-scaled MMA: `.kind::mxf8f6f4` (UE8M0 scales,
  `.scale_vec::1X`/`.block32`, K=32), `.kind::mxf4` (E2M1, UE8M0,
  `.scale_vec::2X`/`.block32`) and `.kind::mxf4nvf4` (E2M1, UE4M3
  scales with `.scale_vec::4X`/`.block16`, or UE8M0 with
  `.scale_vec::2X`/`.block32` or `.scale_vec::4X`/`.block16`), at
  K=64 and at K=96.  K=96 (idesc bit 31 set, bit 3 clear) exists
  only on sm_103a/sm_107a: it executes only when the simulated
  compute capability is 10.3/10.7 and is rejected with an explicit
  message on sm_100a (B200), never silently accepted.  At K=96
  `.block32` consumes 3 scale factors per row and `.block16`
  consumes 6, while `.scale_vec::2X`/`.scale_vec::4X` still consume
  2/4 (48/24 K elements each); an omitted scale-vectorsize
  qualifier defaults to `.block32`.  Scale factors are read from
  TMEM in the PTX 32-lane scale-factor layout, including the
  column-group spill of the 3X/6X forms and SFA_ID/SFB_ID legality
  (any ID for 1X/3X, 0 or 2 for 2X/6X, 0 for 4X).
- Narrow operands are gathered from shared memory through the matrix
  descriptor in K-major core-matrix layout, with no-swizzle and
  32B/64B/128B swizzle modes.  MN-major (transposed) operands are
  supported for 8-bit formats only (`.kind::f8f6f4`/`.kind::mxf8f6f4`
  E4M3/E5M2 and `.kind::i8`, transpose A and/or B, same swizzle
  modes; 8-bit transpose B requires N=16..256 step 16 for
  cta_group::1, step 32 validated for cta_group::2); sub-byte
  transpose and mxf4 transpose are illegal and rejected.  A narrow
  A operand may also live in TMEM (K-major packed bytes/nibbles).
- TMEM allocation, deallocation, register load/store, and accumulator storage.
- Parsing and validation for the TCGen05 instruction family; functional
  support is limited to the variants described here.
- A per-SM asynchronous timing unit with thread-stream MMA/CP/shift ordering,
  warp-stream LD/ST waits, commit-to-mbarrier completion, issue intervals,
  queue backpressure, and timing statistics.
- Dense FP16 MMA service time derived from decoded `2*M*N*K` work. The B200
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

Unsupported execution variants:

- `cta_group::2`.
- Sparse and warp-specialized (`.ws`) MMA variants, `.kind::tf32`
  (and with it the 128B-with-32B-atomicity shared swizzle mode, which
  PTX reserves for transposed tf32 operands), mxf4 K=128, UE5M3
  scale type, the 128-lane scale-factor layout, the
  leading-dimension absolute-address shared-descriptor mode, and
  disable-output-lane masks. These are rejected with assertions
  rather than silently approximated.
