# Blackwell draft integration — 2026-12-30

Current integration status: [January 1 checkpoint](blackwell-integration-20270101.md).
The entries below describe their dated checkpoints. In particular, the user
subsequently deferred ordinary global-memory visibility repair; it no longer
blocks the independent functional workload queue. Its counter test has not
been declared passed.

## December 31 superseding review checkpoint

### Subsequent cycle attribution and repair

Commit `4f2fafb0` fixes a missed notification in native ARRIVE and
ARRIVE.EXPECT_TX: they still used the old delayed warp release while native
queries had moved to the common pending-wait state. That state correctly
rejects the old release event, so only its timeout recheck observed completion.
Both native arrival paths now notify the common state. The H100 profile also
preserves its existing 43-cycle phase-release cost in the separate wakeup
setting; the suspension bound stays unchanged. Two targeted regressions fail
before and pass after the repair, and all six native barrier core tests pass.
All four repaired FA3 shapes validate O/LSE. Against the unchanged frozen
references, D128 causal takes97,456 cycles (+0.3945%), D64 full178,019
(+0.4571%), and D64 causal122,461 (-0.1517%); those pass the0.5% gate.
D128 full takes116,902 (-1.3152%) and still fails. The notification repair
does not close the cycle gate, and its conditional push was not performed.

A diagnostic that changes only native no-hint TRYWAIT to indefinite waiting
takes119,300 cycles, versus118,911 on the public PR76 control. Both execute
564,101,492 lane instructions; production's bounded wait executes587,103,966
and returns false415,189 times. Trace shows why more polling can still run
faster: after the first false return, SM0/warp4 executes independent address
setup at6327--6379 while the transfer is pending. Indefinite waiting delays
that setup to11344--11395. The common continuation starts52 cycles earlier
in the bounded example. This demonstrates overlap, not an attribution of the
whole kernel to a single wait.

The public and common indefinite-wait traces also expose a one-cycle release
boundary difference: TMA completion at11301 releases public's warp at11343
because its countdown decrements immediately; the common absolute deadline
releases at11344. This identifies the first difference, not all389 remaining
kernel cycles. H100's configured43 was historically a release cost; using43
as a suspension bound has not been hardware-calibrated. Diagnostic indefinite
waiting is not a production fix: valid false-return programs can deadlock.
No cycle tolerance or reference is changed. The complete policy matrix and
cutoff-trace receipts live in `fa3-wait-policy-matrix.json` and
`fa3-wait-policy-traces.json` under the evidence directory below.

The final isolated diagnostic also reproduces the old inclusive countdown
without changing the configured43. With indefinite native TRYWAIT, it restores
the public result exactly:118,911 kernel cycles,564,101,492 lane instructions,
and identical O/LSE digests. This closes the remaining389-cycle attribution;
see `fa3-legacy-countdown-comparison.json`. Plain-query bounded blocking alone
gives117,903 versus116,902 for the correct immediate query; with indefinite
TRYWAIT, both plain-query policies give119,300. These effects interact through
the compiler's predicated polling helper and are not additive hardware costs.
All diagnostic overrides have been removed, and the default release library
has been rebuilt from production sources. This identifies why the versions
differ; it does not make the production cycle gate pass or establish new
hardware calibration.

The 175 PTX and 175 SASS numerical fixtures have completed successfully on
`baab708f`. The repeated gate/indexer checks match total cycles and numerical
outcomes at one/four host threads, but gate's instruction/multicast counters
differ. The queue correctly stopped before the117-workload sweep.

The counter difference is now traced to ordinary global visibility: at cycle
6027, SM72 stores64 to the same flag that SM76 reads; one host thread observes
64, while four observe the old582. This changes one five-instruction polling
iteration and later TMA traffic. Immediate functional global stores/loads in
the parallel core phase also exist in public. This requires an independent
common-backend visibility repair; the ARRIVE patch does not fix it. Keep this
PR draft and the full-workload queue blocked until that issue is repaired.

The subsequent backing-store audit strengthens this finding: ordinary global
stores publish bytes at scheduler issue, and ordinary global loads sample
bytes at issue. Timing responses only release dependencies or acknowledge
stores. In the gate trace, the load samples at6027 but its first dependent
subtraction issues at6356. A cycle-boundary-only publication fix would remove
host-order variation without correcting premature memory visibility. That
earlier proposal is superseded: service-point value publication/sampling,
stable response payloads, forwarding and ordinary acquire/release ordering
must be designed together. Ordinary PTX ST_OP also does not propagate the
release flag used by RED_OP's scheduler gate. The detailed audit and limits are
in `GLOBAL-MEMORY-VISIBILITY-TIMING.md` in the evidence workspace; no production
memory change has been made.

Detailed immutable traces and test attempts are in the evidence workspace's
`runs/pr-invariant-pr71-20261231/ATTRIBUTION.md`, `root-causes.json` and
`GLOBAL-VISIBILITY-FIX.md`. No diagnostic instrumentation remains in production.

### Earlier December 31 checkpoint

The production checkpoint is now `baab708f`. It integrates PR #76's
`9dfa6fd3`, PR #188's `3097b884` and PR #187's `2fbcc694` repairs. PRs #189
and #190 have merged upstream; their equivalent fixes remain in this draft.
The December 30 sections below describe their original checkpoints, not the
current qualification result.

The invariant review added coverage for shared-vector size/nonoverlap,
declaration-option isolation, static versus dynamic shared allocation,
divergent arm-local BSSY ownership, collective participant masks, parallel
NoC counter accuracy, reserved-slot occupancy and the pre-Pop multicast
merge window. These belong to the independent public fixes, not TCGen05.
Their regression tests fail before the respective repairs and pass afterward.

The assembled runtime passes 479 SM100 unit tests, 767 SM120/SASS unit
tests, 27 host/parser tests and four native barrier core tests. Linear bulk
descriptor replay passes all four selected tests on each frontend. The CI
expected count is corrected from three to four. The former SM100 core job
is split into core, integration and TMA jobs with identical suite and
post-check definitions; its prior failure exhausted the total job budget.

This checkpoint is **not ready for merge**. The full SASS FA3 numerical
reference passes, but its 116,966 kernel cycles differ by -1.2612% from the
frozen 118,460-cycle baseline, beyond the existing 0.5% gate. A diagnostic
that restores the old path's 43-cycle phase-wakeup cost gives 117,599 cycles
(-0.7268%); it explains only part of the change. Neither this diagnostic
configuration nor a baseline/threshold change is committed. The shared
bounded-wait transition remains under investigation.

The 175-test-per-frontend numerical gate and repeated 1/4-thread checks are
running. A new 117-workload sweep is gated on those checks and actual PTX/SASS
driver smoke tests. The previous sweep failed in its harness because the
runtime receipt lacked `runtime-source.patch`; it is not a passing workload
qualification. The new immutable runtime includes that source patch and
source, library and decoder hashes. The latest completed full acceptance
still belongs to `17be370a` until replacement results are reviewed.

Evidence workspace: `runs/pr-invariant-fixes-20261231/REVIEW.md` and
`runs/pr-invariant-pr71-20261231/`. Pending stages are recorded separately in
`runs/CURRENT.json`, `pipeline.json` and the per-suite reports. Hosted CI and
maintainer review remain separate gates.

## December 30 checkpoint (historical)

PR #71 remains draft. This document supersedes the integration/dependency status
in the December 25 review; dated hardware and performance evidence retains its
original source, binary and configuration boundaries.

## Integration and scope

Public `flash` is integrated through `ad8ff932`. PR #76 is integrated through
`59b62668`, including backward WARPSYNC, early EXIT, local BSSY and independent
barrier-register reuse regressions. Existing published branch history is retained
with explicit merge commits; no force-push or duplicated control implementation.

The previously listed #64, #65, #77 and #185 prerequisites are already in public.
Outstanding independent prerequisites are #76 and public fixes #187–190:

| PR | Existing equivalent in this draft | Reconciliation |
|---|---|---|
| #187 | Deterministic multicast admission | Production patch reverse-applies cleanly; retained NoC regressions |
| #188 | Static shared alignment | Production patch reverse-applies cleanly; retained both explicit-alignment and uneven-array tests |
| #189 | Transitive test header dependencies | `tests/make/build.mk` matches; CI includes dependency tests alongside feature checks |
| #190 | Retired CTA ready-event cleanup | Same ready-event erase block; feature also cleans owner maps; existing regression covers arrivals, LD/ST releases and slot reuse |

These fixes are not new TCGen05 features and should be reviewed/merged separately.
No additional independent public bug was established by this cleanup.

Scope remains Blackwell/SM100, with shared functional/timing backends and PTX/SASS
adapters. Rubin/SM107, 3D placement, custom mesh and ICC/GCC remain excluded.
Unmeasured instruction combinations and timing fallbacks are not qualified by a
successful workload sweep; see the functional coverage matrix and strict review.

## Behavior-preserving organization

The former 1,608-line SASS timing projection is separated into:

- `projection_classification.cc`: execution class, timing and instruction metadata.
- `projection_registers.cc`: dependency and physical register-file spans.
- `timing_profile.cc`: configuration parsing and validation.
- `timing_projection.cc`: normalized instruction assembly and dynamic barrier effects.
- `projection_internal.h`: private shared helpers and projection entry points.

All 43 original function bodies retain identical C++ tokens and multiplicity,
including dependency order and timing metadata. Formatting, namespace placement
and linkage are excluded from that mechanical comparison. Existing projection
fixtures independently verify register spans, zero registers, masks, transfer
widths and copied metadata. Both production and standalone SM120 test builds
include the new translation units; duplicate tests/manifests introduced by
integration are reconciled rather than compiled twice.

TMEM's `pending_pair` flag is renamed `allocation_receipt_pending`: it also marks
a single-CTA reservation awaiting consumption. This changes no state transition.
Warp-stream keys explicitly document that scheduler partition is service metadata,
not part of warp-scoped wait identity. No lock, capacity or latency policy changes.

The broader typed transfer-description consolidation is left as a nonblocking
follow-up. This cleanup does not rewrite adapters or add another timing model.

## Configuration and evidence boundaries

No configuration values change. `SM100_B200` explicitly selects extended B200 TMEM
timing; the historical `SM100_B200_SASS` profile leaves it disabled and differs in
scheduling/transport choices too. These are separate hardware-model profiles,
not a frontend-only A/B comparison. Frontend comparisons use the same profile.

The SASS profile's three configuration hashes still match its November 28 receipt.
Its performance figures qualify source `f34fd18c` and that frozen runtime only.
The last completed full 59-SASS/58-PTX DeepInfer acceptance belongs to `17be370a`.
Neither historical result is attributed to the new candidate without rerunning it.

## Current validation

Production-code checkpoint: `58a20b32`; subsequent `ebfb693d` adds only the PR188
host test. Frozen runtime and decoder hashes are recorded in
`runs/pr71-cleanup-20261230/runtime/runtime-provenance.json` in the evidence workspace.

Completed on the assembled candidate:

- Release library build; 475 SM100 unit tests, 739 SM120/SASS unit tests and 20
  PTX host/parser tests pass. The latest PR76 control regressions are included.
- 43-function projection token comparison, recurrence regeneration and architecture
  manifest validation pass. C++ and NVCC transitive-header dependency checks pass.
- The 175-test PTX half of the numerical fixture gate passes. The SASS half is
  running at publication; this is not yet a completed dual-frontend qualification.

The local queue runs the full 175-test dual-frontend suite, then repeats the PTX
gate and SASS FP4 indexer at 1/4 threads. Only if those checks pass (including
complete numerical-residual and cycle/counter comparisons) does it start the
117-entry DeepInfer sweep. The sweep uses four workers with four simulator
threads each, retaining the existing two-heavy-MoE memory limit while other jobs
fill available slots. Captured inputs, cubins and correctness profiles are reused;
there is no new native collection, preprocessing or production-profile claim.

Live workspace evidence: `runs/pr71-cleanup-20261230/pipeline.json`,
`functional-gate-final/report.json`, `fixed-summary.json`, `preflight.json`, and
`regression/report.json` when created. Pending stages are not counted as passed.
The final report must be reviewed before this draft can become ready.

The first direct host invocation used container-compiled absolute fixture paths:
SM120 stopped on a missing SASS file, and two SM100 checks could not locate the
repository config. The complete suites were rerun in their build container and
passed; these were harness path failures, not disabled tests or relaxed checks.

This evidence does not replace hosted CI on the pushed head or maintainer review.
