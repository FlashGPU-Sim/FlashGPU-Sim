# Blackwell functional review — 2026-12-25

This is the current functional boundary of draft #71. The extraction documents
retain earlier branch checkpoints; their historical "private" or "not yet
implemented" statements are not a current support matrix. See the
[integration review](blackwell-integration-review.md) for dependency heads and
versioned validation. This review does not add Rubin or retune timing.

## Reproduced execution-boundary bugs

**PTX TMEM SHIFT silently did nothing.** The inherited handler accepted
`tcgen05.shift` and the timing path charged service, but no TMEM data moved.
The production-handler reproducer returned normally before the repair. The
handler now explicitly rejects execution until actual row movement and a native
adapter are implemented and qualified. This is a functional gap, not a latency
calibration issue. It is distinct from the supported WS B-column mask/shift,
which selects values from the saved B collector and does not shift TMEM rows.
The no-op was already present on public `flash`; it is not a new arithmetic
regression introduced by this integration.

**PTX commit discarded remote barrier ownership.** The adapter stripped the
encoded CTA rank before checking the address. Remote unicast, already listed as
unsupported and rejected by SASS, could therefore signal the issuer's barrier
at the same offset. A second reproducer uses a remote generic shared pointer:
truncating it to 32 bits likewise lost its owner. PTX now validates ownership
before reducing to the local offset and explicitly rejects remote unicast.
Local encoded and generic addresses remain accepted; a 32-bit shared register
ignores its unused high union bits. Non-shared 64-bit addresses are rejected.
Multicast retains its explicit target-mask path.

The negative tests exercise the real parser and instruction handlers without
allocating a timing GPU. A SASS counterpart verifies that remote unicast in
both rank directions leaves both barriers and PC unchanged. These repairs do
**not** claim implementation of SHIFT or remote unicast commit.

## Implemented and qualified subsets

| Area | Shared implementation / current qualification | Remaining boundary |
|---|---|---|
| TMEM LD/ST/CP | Shared word/fragment storage, selected 16/32-datapath transfers, pack/unpack, wide vectors and broadcast copies; PTX/SASS numerical launches | Not every modifier/layout combination is a complete-launch case; legacy `cp.4x256b` remains PTX-only and outside dual-frontend qualification |
| Dense half MMA | F16/BF16 shared/TMEM A, transpose/negation/accumulation, F16/F32 output where valid, output masks; group 1 and selected group 2 layouts | Additional ISA forms must pass the descriptor/layout gates; not a blanket MMA implementation |
| TF32 / dense FP8 | Group 1 TF32 shared/TMEM A and FP8 shared A, including supported swizzles and masks | Group 2 TF32/FP8 and non-block-scaled FP6/FP4 are not qualified execution paths |
| Block-scaled MMA | Shared padded K32 mixed formats, compact block32 MXFP4 K64, common scale addressing/arithmetic; selected paired FP4×FP8 launches | Mixed-format arithmetic tests do not prove launches for every datatype pair; mixed transpose/TMEM A, paired compact FP4, NVFP4/block16 remain outside this subset |
| WS collectors | M64 F16/BF16, four banks and fill/use/lastuse/discard, shared/TMEM A, qualified B masks and column windows | M32/M128 WS, other WS datatypes, sparse MMA and cross-thread collector handoff are unqualified |
| Paired CTA | Peer ownership, matched allocation histories, copies/MMA and selected multicast completion | Unequal allocation histories and broader paired layouts need qualification; remote unicast commit is rejected |
| Async completion | Per-thread MMA/CP commit cutoffs, warp LD/ST waits, multicast targets and CTA retirement | Fence-only inter-thread publication is not an independently qualified replacement for commit/wait; a no-op functional fence body alone does not establish async timing coverage |
| Shared descriptors | Qualified relative-address layouts and swizzles through common validation | Nonzero pattern-base fields and absolute leading-address forms are rejected rather than approximated |

Sparse TCGen05 MMA, integer TCGen05 MMA and the remaining unqualified forms must
not be inferred from parser tokens or general arithmetic helpers. The shipped
B200 calibration similarly does not establish timing accuracy for every accepted
shape. Existing HMMA/IMMA support is a different instruction family.

## Resource-model limitation

PTX TMEM allocation retains the public functional allocator: per-CTA virtual
ranges advance monotonically, and retired ranges remain readable until CTA
teardown to accommodate functional replay order. This is not a physical
SM-wide 512-column blocking allocator and does not detect every use-after-free.
SASS follows compiler bitmap allocation in its CTA state. Matched paired
sequences are tested, but arbitrary allocation pressure/interleavings cannot be
claimed equivalent between frontends. That is a separate resource/lifetime
model project, not something established by the current numerical fixtures.

## ISA reference and validation boundary

The [NVIDIA PTX TCGen05 specification](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-instructions)
defines TMEM SHIFT as data movement, gives commit cluster-scope destinations,
and requires allocation to block when TMEM is unavailable. Those semantics
motivate the explicit boundaries above. This review targets Blackwell; newer
PTX features in that evolving manual are not automatically included.

Fresh host/launch results are recorded in `runs/pr71-functional-audit-20261225/`
and selected by `runs/CURRENT.json`. Negative rejection tests and positive
numerical launches are reported separately. A current-head full DeepInfer
numerical/performance sweep remains pending; historical 59/58-case acceptance
is not relabeled as this review's result.

Fresh CUDA 13.3 / GCC 11.4 validation for these boundary repairs passes 19
SM100 host checks and 414 SM100 unit tests. TMEM, paired CTA and WS collector
numerical gates pass **32 tests / 47 launches per frontend** using one frozen
runtime. Three original rejection probes fail before the repair. These selected
gates do not replace the broader earlier review sweep or full DeepInfer coverage.
