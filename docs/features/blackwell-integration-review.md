# Blackwell integration review — 2026-12-25

Current integration status: [December 30 cleanup and validation](blackwell-integration-20261230.md).
Earlier cross-cutting audit: [December 28 strict review](blackwell-strict-review-20261228.md).
The dated results below retain their original version boundaries.

This is the historical December 25 integration checkpoint for **draft PR #71** on
`feature/blackwell-timing-qualification`. Owner documents retain their historical
extraction checkpoints; their old acceptance counts and private-branch status
are not a fresh qualification of this integration.

## Integration boundary

Public base: `9cb7b1d698d61b93fc90a04b949ef8e5478ba69f`. The refreshed draft
also includes these independently reviewed, still separate prerequisites:

| PR | Head at integration | Scope |
|---|---|---|
| #64 | `7d416541` | Scalar modifiers, shared conversion/arithmetic helpers |
| #65 | `d765991c` | PTX/SASS gather4 and stored-barrier owner propagation |
| #76 | `58af153c` | YIELD/NANOSLEEP subwarp progress and saved control state |
| #77 | `6cebdac6` | Shared-fence consumer ordering; register MMA remains independent |

Already merged public fixes are integrated from `flash`, not reimplemented as
Blackwell-specific behavior. No new public-fix PR is needed for the atomic
integration repair below: the public branch already has the correct mechanism.

## Ownership and scope

| Area | Common backend | Frontend-specific work |
|---|---|---|
| TMEM | `tcgen05/tmem.*`, `copy.*`, shared async timing | PTX options; native register fragments, allocation lowering and dependencies |
| Dense/scaled MMA | `descriptor.*`, `operands.h`, `mma.*`, common accumulator writeback | PTX/SASS operand and predicate decoding, timing metadata |
| Paired CTA | Common cluster peer resolution, TMEM/copy/MMA and completion engine | Native allocator/remote shared helpers and PTX group qualifiers |
| Blackwell WS | Common collector banks and B-window selection | Native numbered collector encoding and PTX qualifiers |
| CLC | `flash/clc.cc`, common admission cursor/service | PTX cancellation and native `UGETNEXTWORKID` adapters |
| B200 timing | Common TC service, recurrence table, TMEM service and shared ports | Both frontends supply shape/type/operand metadata |

Numerical MMA, TMEM layout, collector storage and timing arbitration are not
copied between frontends. Adapter control flow still differs where PTX has a
collective operation and SASS contains the compiler's explicit lowering.
Rubin/SM107, 3D placement, custom mesh and ICC/GCC are outside this draft.

## Findings and repairs

1. **Uninitialized common instruction classification.** `inst_t` did not
   initialize `memory_op`. Reusing storage from a load/store could classify an
   ordinary SASS arithmetic instruction as memory, spuriously applying the
   pending shared fence. A poisoned/reused-storage unit test fails on both
   load and store residues; initializing to `no_memory_op` fixes the common
   constructor. This is an independent public-fix candidate (`d66a2bcc`), not
   Blackwell-specific timing calibration. It is also prepared on public-only
   branch `fix/instruction-memory-kind-public` (`5e1068c9`), with independent
   before/after reproduction, now submitted as public PR #185.
2. **Deterministic atomic integration regression.** The feature's wider native
   ADD/RED handler overrode public's ADD handler but performed immediate RMW.
   It therefore bypassed the cycle-end functional-effect queue, including for
   old 32-bit ADD. The handler now uses the public submission helper; address,
   addend/XOR operand and destination are captured before deferred execution.
   Uniform reductions use the same path. Public threaded-ticket tests and a
   new wide/uniform operand-lifetime regression reproduce the failure before
   repair. PTX global reductions retain their memory-completion callback path.
3. **Test manifest duplication.** Public and feature branches listed the same
   parser/control/alignment fixtures. The merged SM90/SM100/SM120 source lists
   are deduplicated; distinct tests are retained.
4. **Fence test integration.** The inherited endpoint regression now has four
   cases, including register-only MMA. The dual-frontend wrapper requires all
   four instead of the obsolete count of two. WGMMA/TCGen05 remain shared-memory
   consumers; only register-only HMMA/PTX MMA bypass that fence dependency.
5. **Barrier ownership checked.** Native cluster SYNCS/CLC adapters already tag
   imported barriers with owner rank. Gather4 carries its explicit peer owner
   into the same timing resolver. No second ownership resolver was introduced.
6. **Paired-CTA coverage drift.** The owner document advertised seven tests but
   the assembled fixture and gate contained only six. Restored the missing
   lane-7 CP/MMA/multicast-commit test across two clusters, sharing the original
   fixture and host numerical oracle. The gate now requires seven tests and
   eighteen launches per frontend.
7. **Documentation/version boundary.** Removed the claim that no public PR
   exists; separated historical extraction results from current validation.
   Corrected configuration-isolation wording as described below.

## Configuration and timing boundary

New optional model switches retain off/zero legacy defaults. However,
`configs/SM100_B200` explicitly enables the B200 TCGen05/TMEM calibration, for
both PTX and SASS. This changes its selected timing versus public; it must not
be described as an unchanged preset. The TMA service interval of 4 cycles is
inherited from #65's multi-warp gather4 calibration. `SM100_B200_SASS` explicitly
selects experimental SASS, GTO, perfect instruction cache, cold L2, and its
separately documented system profile. Other architecture presets are unchanged.

Recurrence comes from the provenance-bound measured CSV and generated exact
shape/type lookup. Unmeasured shapes do not silently inherit another datatype's
calibration. The regional STS/TMA write extension stays experimental and off.
Packed/half-warp TMEM, paired contention and WS SHIFT-window timing remain
limited; passing numerical gates is not new hardware calibration.

## Code organization

The arithmetic/storage backend is already split by responsibility. The generated
899-line recurrence header is data and should stay generated. Remaining large
files are `sass/timing/timing_projection.cc` (1608 lines), `tcgen05.cc` (707), and
common `tma.cc` (3656). Projection decoding/dependency construction and runtime
effect projection could be separated later; generic TMA decomposition needs a
separate common-backend review. This refresh does not mix those mechanical
refactors with ordering fixes or introduce a second implementation to shorten
files. Shared launch harnesses and the shared fence fixture avoid duplicate
numerical oracles.

## Current validation

Source checkpoint `6972e61d` builds with CUDA 13.3 / GCC 11.4. Local results:

- SM120 unit suite: **711 passed**.
- SM100 unit suite: **413 passed**, including timing-default isolation.
- SM100 parser/host checks: **13 passed**.
- Python runner tests: **42 passed**.
- Recurrence-table generator `--check` and architecture-manifest generation pass.

Full PTX/SASS launch gates pass: **101 numerical tests and 296 launches per
frontend**, covering TMEM, dense/scaled MMA, paired CTA, WS collectors, CLC,
global reductions, fence visibility, gather4, ordinary TMA and shared addressing.
All reports use the same frozen runtime SHA-256
`5d0fa2497a92d5eaa51ca89573fcadc21d263381d54b06ac91e9d7a7f3d00567`.

Threaded atomic replay passes at 1, 2, 4, 8 and repeated 4 host threads:
outputs and cycles are identical **within each frontend** (PTX 16,447 cycles;
SASS 16,199). This is the covered atomic workload, not proof that every workload
is deterministic. The independent public-only instruction-classification test
fails before the fix and passes after. PR #65's parser subprocess checks also
pass all 12 cases with a 512 MiB runtime limit after removing full-GPU setup.

The final documentation commit follows this frozen source checkpoint and changes
no production code or test fixtures. Initial runs invalidated by a runtime
rebuild are retained as diagnostic evidence and excluded from these totals.
Evidence is indexed in the workspace `runs/CURRENT.json` under
`pr71_review_20261225`, with logs in `runs/pr71-review-20261225/`.

## Remaining acceptance boundary

Keep this PR draft until its prerequisites and refreshed hosted CI are reviewed.
The prior all-60-green hosted run belongs to `063474df`, not this head.
No fresh 59-SASS / 58-PTX DeepInfer sweep is claimed here. The retained
2026-11-28 performance qualification belongs to `f34fd18c`; the later recorded
PTX MegaMoE L2 retry still has a numerical-review item. A current-head workload
sweep is needed before replacing those historical functional/performance claims.

## Follow-up integration audit

Public `flash` and all four prerequisite heads remain unchanged at this check;
#71 already contains them and is mergeable. No history rewrite is needed.
Public PR #185 now carries the constructor initialization fix independently.

The refreshed hosted `acq-rel-fence` job exposed a second entry point still
expecting two shared-fence tests after the fixture expanded to four. Both entry
points now call the same gate, preserving its exact-count and 512-cycle checks.
The ordinary acquire/release suite itself passed in CI. The failed job also
exposed root-owned `0600` CUDA scratch files that prevented host artifact upload.
The shared launch harness now grants read/traverse access only within its own
output tree, including on failure; it skips symlinks to external runtime inputs.
Two runner tests cover file/directory permissions, symlink isolation and failure
propagation, and run in the existing planner job without adding a CI job.

Local follow-up validation passes all 44 Python runner tests (16 selected by the
planner step), plus 11 acquire/release and 4 shared-fence launches per frontend.
An unprivileged UID 65534 reader can open all 53 regular files in those two
output trees. The runtime hash matches the frozen qualification above.

These follow-up changes affect test orchestration and documentation only; the
frozen production runtime above is unchanged. Large generated calibration data
and the generic TMA backend remain separate from this targeted cleanup.

## Functional follow-up

The [current functional coverage review](blackwell-functional-coverage.md)
records a second pass over execution boundaries and remaining ISA/resource
limitations. In particular, PTX TMEM SHIFT is now rejected instead of silently
executing a no-op, and PTX remote unicast commit is rejected before stripping
barrier ownership. These are explicit unsupported boundaries, not newly
implemented instruction forms. Fresh validation belongs to this follow-up
runtime; the frozen results above retain their original version boundary.
