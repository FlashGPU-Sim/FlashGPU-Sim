# Blackwell functional review — 2026-12-25

This records the resource/synchronization checkpoint of draft #71. The later
[ISA completion follow-up](blackwell-isa-completion.md) supersedes the arithmetic
coverage rows and exclusions below; it distinguishes local execution from
native qualification. The extraction documents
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
| Paired CTA | Peer ownership, matched allocation histories, copies/MMA and selected multicast/unicast completion | Common physical-capacity allocator and paired rendezvous tested; unequal occupancy from other resident CTAs is covered in backend tests; broader paired arithmetic layouts remain separate |
| Async completion | Per-thread MMA/CP commit cutoffs, warp LD/ST waits, multicast targets and CTA retirement | Same-warp and explicitly completed cross-warp CP-to-MMA single/burst numerical tests; isolated timing calibration is pending |
| Shared descriptors | Qualified relative-address layouts and swizzles through common validation | Nonzero pattern-base fields and absolute leading-address forms are rejected rather than approximated |

Sparse TCGen05 MMA, integer TCGen05 MMA and the remaining unqualified forms must
not be inferred from parser tokens or general arithmetic helpers. The shipped
B200 calibration similarly does not establish timing accuracy for every accepted
shape. Existing HMMA/IMMA support is a different instruction family.

## Physical TMEM resource model — 2026-12-26

PTX and timed SASS now share an SM-wide 512-column capacity manager. Allocation
reserves aligned 32–512-column ranges; exhausted PTX allocations wait for free
capacity, while native UTCATOMSWS retains the compiler's predicate/retry lowering.
A free makes the physical range reusable and rejects subsequent accesses through
that allocation. CTA teardown releases only that CTA's capacity. PTX paired
allocation/deallocation rendezvous before proceeding; native paired allocation
reserves both SMs atomically. TMEM arithmetic and storage layout remain common.

Backend tests cover capacity shared by resident CTAs, independent SMs, reuse,
stale accesses, reset, asymmetric peer occupancy and reservation races. Launch
tests exercise repeated reuse and capacity pressure, and CP completion followed
by MMA from a different warp. The latter explicitly waits for the producer's
commit; a fence alone is not treated as asynchronous completion.

CUDA 13.3 rejects mixing cta_group::1 and ::2 instructions in the same kernel.
Thus a proposed single-CTA prefix allocation before paired allocation is not a
valid native test. Asymmetric capacity from *other resident CTAs* is tested in
the common backend instead. These changes model resources and lifetime, not an
invented intrinsic allocation or SHIFT latency.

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
column counts and CTA pressure, as evidence for the physical allocator above.
No current-head full DeepInfer sweep is implied.

Final local completion-patch checks pass **18 host checks, 418 SM100 unit
tests, and 29 numerical tests / 44 launches per frontend** (extended TMEM and
paired CTA gates). Eight of those numerical tests are the SHIFT/remote-commit/fence-handoff
fixtures, now also exercised on B200 after the SHIFT semantic correction. These counts describe the earlier completion checkpoint, before the physical allocator patch.


The resource follow-up passes 19 host checks and 424 SM100 unit tests, plus
26 TMEM tests / 30 launches and 7 paired tests / 18 launches **per frontend**.
The independent cluster-retirement regression passes 12 consecutive launches
through each frontend; frozen pre-fix SASS deadlocks at its fifth launch.
The native timing image also passes 20 short launches / 40 validation records
per frontend. These are local functional checks; new B200 timing measurements
and a current-head full DeepInfer sweep remain pending.

The locally built [follow-up package](../../tests/native/tcgen05_followup/README.md)
provides matched SHIFT and local/remote completion controls, allocation timelines,
raw validation output and NCU full collection. It does not silently extend
sparse/integer MMA, NVFP4/block16, paired TF32/FP8 or other rejected ISA forms.
