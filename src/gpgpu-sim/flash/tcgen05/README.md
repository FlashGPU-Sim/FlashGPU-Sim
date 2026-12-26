# TCGen05 Support

This directory contains the functional and execution-driven TCGen05/TMEM
support for Blackwell PTX execution.

Current scope:

- `cta_group::1` and `cta_group::2` (CTA-pair) operation for every MMA
  kind below: alloc / dealloc / relinquish (one warp per CTA), MMA, CP
  and shift touch both CTAs' Tensor Memory; the pair halves of A (rows),
  B (columns), D (rows), sparsity metadata, scale-A (rows) and scale-B
  (columns) are gathered from / written to each CTA at the same
  descriptor/TMEM offsets.
- Dense and sparse (`.sp`) MMA for all sm_100 kinds, with the PTX
  datapath layouts A/B/C/D/F and Table 38 shapes (non-block:
  cta_group::1 M=64/128, N step 8; cta_group::2 M=128/256, N step 16;
  i8 cta_group::1 N in {8,16,24,32,48,...,256} and cta_group::2 N step
  32; block-scaled: cta_group::1 M=128, cta_group::2 dense M=128/256
  but sparse M=256 only, N steps 8/16):
  - `.kind::f16` (f16/bf16 inputs, f16 or f32 accumulator, 2:4
    sparsity, sparsity selector 0/1) and `.kind::tf32` (tf32 inputs,
    f32 accumulator, 1:2 sparsity, selector 0/1), including
    disable-output-lane masks and scale-input-d (PTX-legal only for
    these two kinds).
  - `.kind::f8f6f4` (E4M3/E5M2/E3M2/E2M3/E2M1 inputs, mixed A/B
    formats, negate, f16 or f32 accumulator, dense K=32 / sparse
    2:4 K=64) and `.kind::i8` (s8/u8 inputs, s32 accumulator,
    optional saturation, dense K=32 / sparse 2:4 K=64), including
    disable-output-lane masks. The sparsity selector must be zero
    for these kinds (all metadata columns are selected).
  - Block-scaled `.kind::mxf8f6f4` (UE8M0 scales,
    `.scale_vec::1X`/`.block32`, dense K=32 / sparse 2:4 K=64),
    `.kind::mxf4` (E2M1, UE8M0, `.scale_vec::2X`/`.block32`, dense
    K=64 / sparse 4:8-in-pairs K=128) and `.kind::mxf4nvf4` (E2M1,
    UE4M3 scales with `.scale_vec::4X`/`.block16`, or UE8M0 with
    `.scale_vec::2X`/`.block32` or `.scale_vec::4X`/`.block16`, dense
    K=64 / sparse K=128). The block-scaled form takes
    `[scale-A-tmem], [scale-B-tmem], enable-input-d` after idesc and
    has no disable-output-lane or scale-input-d operand. Scale
    factors are read from TMEM in the PTX scale-factor layout (32
    lanes per subpartition, SFA_ID/SFB_ID byte sub-columns); the
    scale-vector count does not double when sparse K doubles, so each
    scale covers twice as many logical K elements as in the dense
    form. mxf8f6f4/mxf4 scale-vector sizes default per PTX when the
    qualifier is omitted; mxf4nvf4 must specify it.
- Sparsity metadata: 8 chunks/row for f16/tf32 in the
  selector-chosen TMEM column; 16 chunks/row for narrow/block-scaled
  kinds across two TMEM columns (selector assumed zero), with the
  same lane/bit pattern per column. Indices outside the PTX
  meaningful set fail closed.
- The A operand may be a shared-memory descriptor or a TMEM address
  in every form (dense/sparse, block-scaled or not). A in TMEM is
  row-major on datapath lanes, K packed into 32-bit columns (f16
  2/word, tf32 1/word, narrow byte-container kinds 4/word, mxf4
  kinds 8 E2M1/word). Narrow operands are gathered from shared
  memory through the matrix descriptor in K-major core-matrix layout
  (no-swizzle and 32B/64B/128B swizzle), and MN-major (transposed)
  8-bit narrow operands are gathered with the roles swapped; mxf4
  kinds are K-major only (no transpose, per PTX).
- TMEM allocation, deallocation, register load/store, and accumulator
  storage.
- Parsing and validation for the TCGen05 instruction family; functional
  support is limited to the variants described here. Illegal shapes,
  reserved descriptor bits, selector violations and wrong operand
  forms abort with a named message rather than executing silently.
- A per-SM asynchronous timing unit with thread-stream MMA/CP/shift
  ordering, warp-stream LD/ST waits, commit-to-mbarrier completion,
  issue intervals, queue backpressure, and timing statistics.
- MMA service time derived from decoded `2*M*N*K` work (logical K for
  sparse; charged to the issuing SM only for `cta_group::2`). The
  B200 config uses 8192 FLOP/SM-cycle, a one-cycle issue interval, and
  a 160-cycle completion tail. These combine a counter-informed
  service rate with an effective completion overhead; they do not
  establish timing accuracy for every TCGen05 variant. Narrow and
  block-scaled kinds reuse the same work-based service time; their
  relative throughput is not calibrated.

Model limits:

- MMA completion uses a fixed tail. The asynchronous queue depth is
  configurable; `0` leaves it unlimited, as in the B200 configuration.
- CP/shift and vector-width-specific LD/ST timing use configurable
  tables with provisional one-cycle defaults.
- TMEM banking and contention are not modeled. LD/ST share the
  tensor-pipeline and register-file infrastructure; there is no
  independent TMEM byte-rate knob.

Unsupported execution variants (parsed where noted, then rejected
fail-closed with a named message rather than approximated):

- Warp-specialized (`.ws`) MMA and collector buffers, `.ashift`
  (separate tcgen05 corners).
- `.kind::ti16` and `tcgen05.ld.red` (sm_107-family / sm_101a+sm_103a
  only, not sm_100).
- The mxf4/mxf4nvf4 K=96 form (restricted targets), the
  128B-with-32B-atomicity shared swizzle mode, absolute
  leading-dimension shared descriptors, and transpose-A with A in
  Tensor Memory (not a PTX form).
- Shared-memory swizzle/LBO/SBO gather for f16/tf32 operands; those
  operands are gathered linearized as before.
