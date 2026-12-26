# Blackwell functional review — 2026-12-25

This is the current functional boundary of draft #71. The extraction documents
retain earlier branch checkpoints; their historical "private" or "not yet
implemented" statements are not a current support matrix. See the
[integration review](blackwell-integration-review.md) for dependency heads and
versioned validation. This review does not add Rubin or retune timing.

## Repaired execution boundaries

The first review found a silent no-op PTX `tcgen05.shift` and commit address
truncation that discarded remote barrier ownership. Checkpoint `730b30c3`
rejected these forms explicitly. The subsequent completion patch implements
single/paired SHIFT in the shared TMEM backend and cluster unicast commit through
the existing asynchronous target-mask delivery (one destination bit). Both PTX
and SASS use these paths. Invalid/nonresident targets still fail explicitly.

B200 qualification on 2026-12-26 invalidated the initial SHIFT interpretation
in `12ec3233`: DOWN reads row i+1 into row i in **all four** 32-row regions,
independently, rather than writing row i into i+1 in one addressed quarter.
Aligned row-address bits do not select a single quarter on the measured B200.
Each region's last row remains unchanged in the captured raw matrices. The
common backend and reference tests are corrected accordingly. A paired
operation validates both targets before changing either. Native `UTCSHIFT.DOWN` and `UTCSHIFT.2CTA.DOWN` come from CUDA 13.3
SM100 disassembly, not inferred spellings. No new timing parameter is fitted.

Remote commit preserves the issuing thread's asynchronous cutoff and only
notifies the selected target after completion. Encoded shared addresses and
64-bit generic shared pointers are tested in both directions across two clusters.
The shared timing unit also checks that an unrelated lane's empty commit cannot
prematurely release the SHIFT issuer's remote commit.

The corrected-reference eight-case suite passes on B200 both natively and under
NCU full/base-clock profiling. The original failure logs and raw output matrices
are retained alongside successful results, so the pre-hardware local pass is not
mistaken for native qualification. The WS B-column selection window is a separate operation from TMEM
row movement.

## Implemented and qualified subsets

| Area | Shared implementation / current qualification | Remaining boundary |
|---|---|---|
| TMEM LD/ST/CP/SHIFT | Shared word/fragment storage, selected 16/32-datapath transfers, pack/unpack, wide vectors, broadcast copies and single/paired SHIFT; PTX/SASS numerical launches | Not every modifier/layout combination is a complete-launch case; legacy `cp.4x256b` remains PTX-only and outside dual-frontend qualification |
| Dense half MMA | F16/BF16 shared/TMEM A, transpose/negation/accumulation, F16/F32 output where valid, output masks; group 1 and selected group 2 layouts | Additional ISA forms must pass the descriptor/layout gates; not a blanket MMA implementation |
| TF32 / dense FP8 | Group 1 TF32 shared/TMEM A and FP8 shared A, including supported swizzles and masks | Group 2 TF32/FP8 and non-block-scaled FP6/FP4 are not qualified execution paths |
| Block-scaled MMA | Shared padded K32 mixed formats, compact block32 MXFP4 K64, common scale addressing/arithmetic; selected paired FP4×FP8 launches | Mixed-format arithmetic tests do not prove launches for every datatype pair; mixed transpose/TMEM A, paired compact FP4, NVFP4/block16 remain outside this subset |
| WS collectors | M64 F16/BF16, four banks and fill/use/lastuse/discard, shared/TMEM A, qualified B masks and column windows | M32/M128 WS, other WS datatypes, sparse MMA and cross-thread collector handoff are unqualified |
| Paired CTA | Peer ownership, matched allocation histories, copies/MMA and selected multicast/unicast completion | Unequal allocation histories and broader paired layouts need qualification; single-destination remote commit is qualified; generic physical resource contention remains separate |
| Async completion | Per-thread MMA/CP commit cutoffs, warp LD/ST waits, multicast targets and CTA retirement | Same-warp CP-to-MMA handoff across lanes has single/burst numerical tests; arbitrary cross-warp publication and timing are not established by those tests |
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

The rejection-only checkpoint passed 19 host checks, 414 unit tests and selected
32-test launch gates; those remain historical results for that runtime. The
completion patch is tracked separately in `runs/pr71-functional-completion-20261225/`.
Its current local results and native-pending state are selected by `runs/CURRENT.json`.
The native package also records per-SM allocation/free timelines at different
column counts and CTA pressure, to guide the still-pending physical allocator.
No current-head full DeepInfer sweep is implied.

Final local completion-patch checks pass **18 host checks, 418 SM100 unit
tests, and 29 numerical tests / 44 launches per frontend** (extended TMEM and
paired CTA gates). Eight of those numerical tests are the SHIFT/remote-commit/fence-handoff
fixtures, now also exercised on B200 after the SHIFT semantic correction. Physical allocator behavior and broad ISA coverage remain open.
