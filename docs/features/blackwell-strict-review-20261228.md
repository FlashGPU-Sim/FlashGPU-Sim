# Blackwell strict review — 2026-12-28

Review baseline: `17be370a`; integration public base: `9cb7b1d6`.
Scope: PR71's assembled SM100 TCGen05 implementation, its PTX/SASS adapters,
and the resource/synchronization paths it uses. The aggregate diff also contains
separate scalar, gather4, progress and fence prerequisites; it is not all new
TCGen05 code. Rubin/3D and new timing parameter fitting are excluded.

The workspace evidence index is `runs/CURRENT.json`, entry
`pr71_strict_review_20261228`. Its review directory contains compiler inventories,
pre-fix reproductions, immutable runtime libraries and validation reports.
The latest full DeepInfer acceptance belongs to **17be370a**, not automatically
to subsequent fixes: 117 retained acceptances (67 strict native matches,
46 unchanged numerical residuals, four reviewed dispatch permutations).

## Architecture and ownership

```
PTX instruction/options            SASS decoded instruction/elected issuer
          |                                     |
          +--- frontend operand/storage adapters+
                              |
        shared descriptor / layout / collector / arithmetic helpers
                              |
           shared TMEM allocation and per-CTA storage lifetime
                              |
        dynamic instruction metadata -> timing_adapter.cc -> timing.cc
                              |
            shader issue / completion / barrier delivery
```

Functional data is updated eagerly; asynchronous completion is represented
separately. This is not a memory-race detector: legal producer/consumer programs
must still obey the required waits and synchronization. PTX collective allocation
and native allocation's predicate/retry lowering legitimately have different
adapter control flow. They share physical capacity and arithmetic, rather than
pretending their instruction streams are identical.

Inspection covered the shared allocator, operand gathers, sparse expansion,
scaled/unscaled arithmetic, typed A/WS-B collectors, native owner selection,
per-lane dynamic metadata, scheduler issue, wait/commit delivery and CTA teardown.
No second numerical backend was introduced. The standalone functional SASS
storage fallback is for isolated execution without a timed SM capacity manager;
timed execution uses the common manager.

## Findings and disposition

| ID | Priority | Finding / evidence | Disposition |
|---|---|---|---|
| R1 | P1 | I8 metadata was the sixth enum value but precision throughput had five entries. Its index read the adjacent owner recurrence. The repro changed completion from 35 to 77/30 cycles merely by changing that unrelated field. `i8-before.log`. | Fixed in `ed283259`: array follows enum count, checked index, explicit zero/fallback I8 slot. Existing five-value config syntax retained; no unmeasured I8 rate fitted. |
| R2 | P2 | CTA cleanup removed pending operations but retained already-ready completion events. A reused CTA slot could receive the old arrival/wait-release. `cleanup-before.log` and independent public-base `public-cleanup/before.log`. | Fixed separately in `e02c7b0b`. Ready events of that CTA are removed; other CTAs and physical SM service reservations remain. Public-fix extraction candidate. |
| R3 | P2 documentation | Live fixture README still described overwriting collector backing operands and pending native tests after native correction/acquisition. | Corrected instructions and added versioned review entry links. Historical measurements are retained as history. |
| R4 | organization | PTX functional dispatch and common timing configuration/operation conversion occupied the same 821-line file. | Moved timing adapters into `tcgen05/timing_adapter.cc`; function tokens unchanged apart from whitespace. No frontend arithmetic copy and no service-model change. |

R2 is a demonstrated backend cleanup contract violation, **not** a demonstrated
legal workload failure. Normal shader cycles drain ready events immediately;
no claim is made that this explains a DeepInfer error. Its public-base unit repro
passes after applying only the event cleanup, independently of the new ISA.

## ISA-to-code review matrix

Reference: [NVIDIA PTX ISA 9.5, fifth-generation TensorCore instructions](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-instructions).
Target support notes were checked, not just opcode spellings. In particular,
SM103/110 load reductions and SM107 compression/ordinary B reuse/early-read
commit variants are not SM100 omissions. Collector reuse is opportunistic;
fixtures keep backing operands stable. Commit tracks the issuing thread's
prior asynchronous work, whereas LD/ST waits are warp scoped. The implementation
uses those distinct keys. A fence is not substituted for asynchronous completion.

The evidence column identifies representative executable suites, not the full
Cartesian product of descriptors, datatypes and modifiers. See
[the native qualification record](blackwell-isa-native-readiness.md) for measured
images, invalidated fixtures and explicitly unqualified scale layouts.

| Family / boundary checked | Shared backend and adapter boundary | Evidence / remaining limit |
|---|---|---|
| Allocation, deallocation, relinquish; CTA1/2 | `tmem_allocation.cc`: common 512-column capacity, aligned reservations, paired atomic admission, capacity wait/retry, per-CTA cleanup | `Tcgen05Allocation`, allocator units, repeated reuse and asymmetric peer occupancy. Kernel must use one CTA group consistently. |
| TMEM LD/ST; vector width, packing and half-split | `tmem.cc`, fragment mapping; both adapters validate allocation/warp participation; timing uses metadata | `Tcgen05TransferMatrix` (74 combinations), fragment tests. Wider-than-measured timing is fallback, not calibration. |
| CP; six layout spellings, byte expansion, peer destinations | `copy.cc`; common address/layout expansion, frontend descriptor decoding | `Tcgen05CopyFormats` (39 launches), copy units; 36 compiler forms. Arbitrary strides/swizzle combinations beyond accepted canonical forms are not qualified. |
| Standalone/fused SHIFT | common TMEM movement and A-collector helpers; both targets validated before paired write | `Tcgen05Shift`, `Tcgen05AShift`, saved native images. Sparse M128/CTA2 fused form rejected after native trap; A/D aliasing unqualified. |
| Dense F16/BF16/TF32 and small floats | `dense_unscaled.h`, `operands.h`, `mma.cc`; common transpose/type/layout gates | `Tcgen05Mma`, `Tcgen05Pair`, output masks and nonzero issuers. TF32 transpose swizzle and byte-N restrictions retained. |
| I8 signedness, accumulation, saturation | `integer_mma.h`; common widened accumulation and explicit wrapping/clamping | `Tcgen05IntegerMma`, integer units; R1 repairs timing metadata indexing. Integer-specific hardware throughput remains uncalibrated. |
| Mixed/compact block scaling, block16/block32 | `scaled_mma.h`, scale addressing and common packed conversion | NVFP4 and scaled-pair suites; saved native-image comparison. Unequal scale subpartitions remain diagnostic, not qualified numerical coverage. |
| Sparse half/TF32/byte/scaled | `sparse_mma.h`; common metadata expansion and physical layout distinction | Three sparse suites; illegal metadata/shape rejects. Sparse timing does not borrow a dense recurrence row. |
| WS, masks, numbered B banks and column window | `collector.h`, `ws_mask.h`; frontend encodings normalize to shared controls | WS shape/type/collector suites and native mask evidence. Shift-window timing residual remains separate; no invented correction. |
| A fill/use/lastuse/discard and fused shift | `a_collector.h`, same typed collector bank template as WS B | A-collector/fused-shift suites, per-owner/CTA lifetime units; invalid reuse rejected. No cross-thread collector-sharing promise. |
| D enable/scale and output masks | shared descriptor/arithmetic/writeback; frontend predicate and immediate decoding | Scale-D, mask, saturation and paired physical-layout tests; compiler negatives for illegal scale immediates/forms. |
| commit/wait/fence and remote delivery | `timing.cc`, common barrier delivery; owner lane/group retained | Nonzero issuer, cross-warp handoff, local/remote commit, wait cutoffs, CTA cleanup tests. Eager functional execution is not relaxed-memory litmus verification. |
| Descriptors and architecture gates | `descriptor.cc`; target-specific acceptance before arithmetic | Native layout/rejection tests; phase/interior-subtile fixtures. Absolute-leading SM103 and widened Rubin fields excluded. Legacy zero-stride natural-layout helper behavior lacks native qualification; no general zero-stride hardware equivalence claim. |

Fresh CUDA 13.3 SM100a compiler inventory: base 98 accepted + 3 expected rejects;
A collector 192 accepted + 5 expected rejects; copy 36 accepted. All **334**
expectations matched. These are compile-only kernels and were not launched.
Acceptance does not validate a runtime descriptor or establish numerical support.

## State, resource and timing checks

* Per-thread commit sequence includes CTA, warp, lane and group; LD/ST waits use
  a separate warp key. An unrelated lane cannot complete another owner's work.
* Effective native active masks incorporate elected issuer selection before
  both functional and timing issue. The apparent generic first-active-lane
  mismatch is therefore not a defect in the checked path.
* Allocation and peer reservation use the same capacity lock; cluster timing
  stays within its serialized cluster step. Retirement clears per-CTA TMEM and
  collectors. Physical compute/port reservations must survive CTA cleanup.
* Dynamic metadata copies are independent across instruction reuse; tests cover
  reset and copy. Shared/TMEM operand traffic is supplied to the same timing
  backend. Optional shared-read/write models are not enabled by this review.
* Recurrence lookup uses exact qualified profile/shape/storage keys. Sparse,
  transpose, unmeasured accumulator/type and collector forms do not silently
  select a measured BF16 row. Fallback remains explicit, including I8 after R1.
* The B200 preset intentionally enables its selected timing extensions. Global
  legacy defaults and non-B200 presets are unchanged by this review. This is not
  a claim that B200 preset cycles equal public's older defaults.

Known residuals remain scoped to their measurements: WS shift windows, wider
TMEM transfers, some CP/control completion paths and unequal scale layouts are
not universally calibrated. The latest TMEM/YIELD/finite-wait evidence entries
supersede older pending-status prose; historical logs are not deleted.

## Repeatability finding R5 — original evidence and subsequent resolution

**2026-12-29 update:** the two affected workloads now repeat exactly at one and
four threads after independent NoC fix `9ff3a2f6`. The cause was host-order
selection of a TMA multicast master. See the
[follow-up report](noc-multicast-determinism-20261229.md) for before/after cycles,
unchanged numerical qualification and scope. The observations below are the
original 2026-12-28 evidence, retained without retroactively changing its claims.

The targeted comparison also exposed cycle repeatability differences. Numerical
qualification is unchanged and config/cubin/recovered-PTX hashes match:

| Case | Old original | Old repeat | New first | New repeat |
|---|---:|---:|---:|---:|
| PTX gate | 23,592 | 23,580 | 23,616 | 23,580 |
| SASS FP4 indexer | 29,120 | 29,233 | 29,226 | 29,190 |

These observations rule out reporting the first +0.10%/+0.36% differences as
an established regression caused by this patch. They do **not** prove exact
cycle determinism, identify the cause, or establish a public-base defect.
The old frozen runtime itself changes on repetition. The pending issue is a
separate repeatability investigation, not justification to alter MMA delays.
Both runs use four simulator threads; no one-versus-four-thread conclusion is
claimed. Evidence: `cycle-recheck/reviewed.json`. This is an explicit P2 review
limitation, not a failed numerical case or a silently relaxed strict pass.

## Organization and validation boundary

The generated 899-line recurrence table should remain generated, with provenance
and generator consistency checks. The 1,608-line SASS timing projection and
older scalar/control handlers span other prerequisite features; splitting them
all in this review would add unrelated churn. TCGen05 arithmetic/layout helpers
are already separated by responsibility; the targeted timing-adapter split
removes a real responsibility overlap without making new abstractions.

The fresh production build passed. Both frontends passed all 175 TCGen05
fixtures / 537 launches each; 171 component tests, 31 standalone UBSan timing
tests and four collector-harness fault checks passed. The 334 compiler
expectations and recurrence-generator consistency check also passed.

Validation results and exact source/runtime/config hashes are recorded in
`runs/pr71-strict-review-20261228/VALIDATION.json`. The current review must not
reuse the old 117-workload acceptance as if it ran after these fixes. No remote
PR update, merge or new public PR is implied by local review completion.

## Final local disposition

Eight targeted DeepInfer runs (four kernels through both frontends) retain
the same numerical qualification as 17be370a. Six original cycle comparisons
are exact; the two remaining cases were repeated with both frozen runtimes. They cover
FP4 indexer, QKV projection, gate and narrow projection. Two runs match the
native reference strictly; six retain the identical complete numerical residual.
Cubin/input runner or recovered PTX and configuration identities are checked
separately from the runtime version. This is a targeted gate, not a new 117-case
sweep or a new hardware-error measurement.

The confirmed functional/backend defects in this review are repaired. The
original repeatability finding was subsequently resolved for the two affected
workloads; the follow-up report defines the narrower validated determinism scope.
R1/R2 have separate fix commits, and the timing-adapter extraction is isolated.
The branch is ready for a draft PR update with the documented validation scope,
subject to normal remote CI/review; this
local review did not push or change any PR. Remaining limits above are explicit,
not reasons to fit more timing constants before submission.
