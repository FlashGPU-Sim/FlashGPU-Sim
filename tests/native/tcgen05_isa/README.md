# Blackwell ISA qualification preparation

`compile_forms.py NEW_OUTPUT_DIRECTORY` uses CUDA 13.3 `ptxas` and `nvdisasm`
to inventory SM100a instruction spellings. The report records the compiler,
PTX, cubin and SASS hashes, native instruction text and expected rejections.
`SHA256SUMS` covers the complete output. Its kernels are **compile-only and
must not be launched**: they do not allocate TMEM or initialize operands.

Runnable numerical fixtures live in `tests/src/tcgen05/` and are checked by
`tests/ci/check_{mma,pair}_dual.py` using the same executable for PTX and SASS. This
directory contains repeatable preparation and collection tooling. Native collections
have since completed; see [the qualification
record](../../../docs/features/blackwell-isa-native-readiness.md) and the workspace
`runs/CURRENT.json` for versioned results. A new bundle must link native/simulator
executables from identical device objects, verify the extracted SASS, include numerical
and timing/competition fixtures, and retain full NCU reports and version/hash manifests.

The inventory accepts ordinary and sparse forms, shared/TMEM A, one/two CTAs,
FP16/BF16/TF32/small-float/integer kinds, block-scaled formats, WS and A collector
spellings. A compiler acceptance does not validate a runtime descriptor, imply
that the simulator implements the form, or replace a numerical/native test.
`scale-input-d` uses an immediate in [0,15] for F16/TF32. Negative controls
require rejection of a register shift, out-of-range shift and FP8 shift.
Rubin-only ordinary B collectors, TI16 and LUT decompression are excluded.

`collect_correctness.py NEW_RESULT_DIRECTORY` in a built package verifies all
package hashes, then runs each GoogleTest case in a fresh native process and
profiles each passing case with NCU full/base clocks and cold-cache replay.
Failures are recorded per case and do not discard the rest of the session.
A timeout terminates the profiler and its workload process group. Numerical
pass requires a nonempty, passing GoogleTest XML result; zero matching tests
cannot count as a pass. Reports, raw outputs, clocks and hashes stay separate.
`--plan-only` checks the package and lists cases without GPU access. This
collector covers correctness and full counters; the final isolated timing and
competition probes remain separate work. No application-clock change or
shutdown command is issued.

The NVFP4 execution matrix uses `Tcgen05Nvfp4.*` and
`Tcgen05Nvfp4Pair.*`: single/paired CTA, shared/TMEM A, block16 with UE8M0
or UE4M3, and block32 with UE8M0 (including equivalent scale-vector syntax
and nonzero scale selectors). Block16 consumes four scale bytes from ID0.
Blackwell does **not** support UE4M3 + block32, UE5M3, or the 128-lane SFA
layout; those are explicitly excluded even if the generic opcode compiles.
The new block16 forms have no measured recurrence profile and must not use
the existing block32 calibration as evidence of timing accuracy.

`Tcgen05SparseByteMma.*` covers SM100 ordinary K64 sparse I8 and f8f6f4, including
nonuniform 2:4 indices, shared/TMEM A, half-datapath/full CTA2, transpose, packed
FP6/FP4, output masks and integer saturation. Both frontends use the common expansion
and MMA backends. Sparse work counts actual nonzero multiply-adds, with the logical K
retained in metadata; no dense recurrence profile is substituted. Block-scaled and WS
sparse forms use separate suites. Native results and timing limitations are recorded in
the qualification record; this suite description does not imply that every descriptor
combination is qualified.

`Tcgen05SparseHalfMma.*` additionally exercises F16/BF16 K32 and TF32 K16,
both selectors and datapath alignments, shared/TMEM A, single/paired CTA,
transpose, F16 output and scale-input-d. These metadata layouts exchange a row
bit with the upper K half; they do not use the byte-format row layout. The
same generic expansion feeds the existing half/TF32 arithmetic backends.
The fixture coverage is distinct from the versioned native measurement record.

`Tcgen05SparseScaledMma.*` covers mixed K64 and compact K128 sparse forms,
including FP4 v0 pair sparsity, single/paired CTA, shared/TMEM A, block16/block32,
non-unit UE8M0/UE4M3 scales and equivalent spellings. Each sparse scale factor
covers twice its encoded block size along expanded K. Paired scaled sparse is
M256 only. The suite includes nonuniform metadata, per-row/K values and scale
selectors; these are local numerical tests, not measured B200 timing.

Sparse M128/CTA2 uses **Layout C**, not the folded dense Layout B. The paired
fixtures now read all N columns from sixteen datapaths in each warp partition,
with the same0/16 alignment in A, D and metadata. Tests cover both alignments;
the old folded model fails the corrected numerical oracle.

The WS-type follow-up adds `Tcgen05WsTypes.*` (8 tests / 29 launches). These
include nonzero issuing-lane TF32 collectors, sparse metadata and integer
saturation. B storage remains stable through fill/use/lastuse: collector reuse
is opportunistic, so overwriting the backing storage cannot test guaranteed
retention. Local numerical passes alone do not constitute timing calibration.

`compile_forms.py OUTPUT --subset a-collector` separately inventories 192 SM100
A-collector/fused-shift forms and five expected rejections. The runnable
`Tcgen05ACollector.*` matrix uses 31 launches to test shared/TMEM A, dense/sparse,
CTA1/2, transpose and unscaled/block-scaled datatypes. A, sparse metadata and SFA remain
stable through fill/use/lastuse, while the independent B operand can change. Earlier
overwrite fixtures were invalidated by native qualification. A and WS B use one common
typed bank backend; per-thread and per-CTA lifetimes are covered by backend tests.

`Tcgen05AShift.*` adds ten native probes for fused shift, including lastuse, paired CTAs
and sparse datatypes. Each checks original MMA output, every shifted A word (including
the four 32-row boundaries), and a subsequent MMA. The fused implementation uses the
native-corrected standalone SHIFT row movement. Sparse M128/CTA2 fused shift is
explicitly rejected after a native trap; the positive paired fixture uses M256. A/D
aliasing is not covered. A reuse and fused shift have explicit timing metadata;
reuse/shift do not select a measured recurrence profile and no new delay was fitted.
Fill retains the normal operand-read path as a timing approximation, not a measured
fill-specific profile. See the qualification record for measured cases and remaining
timing limits.

`build_correctness.sh` includes the full architecture manifest, including the
74-form TMEM LD/ST matrix and the 39-launch CP format/layout matrix. Critical
new copy/shift/transfer tests retain complete raw output images when the
collector sets `TCGEN05_RAW_DIR`; ordinary CI does not write these files.

`build_timing.sh NEW_DIRECTORY` builds two additional static-native/dynamic-
simulator executable pairs from identical objects and verifies SASS equality:

- `copy_timing`: 148 launches, six layouts × three formats × one/two CTAs ×
  depth 1/8, plus empty-commit controls, at 64/256 iterations. Every batch has a
  unique completion barrier, and destinations are reused only after completion.
- `mma_timing`: 232 launches, eight datatype families, dense/sparse, shared/
  TMEM A, discard/reuse and legal fused-shift probes, at 64/256 iterations.
  The first MMA has its own timing window. Subsequent work uses one dependent
  accumulator; existing independent-chain measurements remain separate.

`collect_timing.py OUTPUT --plan-only` verifies hashes without a GPU. Actual
collection preserves three native clock samples per case and NCU full/base-
clock reports for long runs. Short runs are retained for slopes; profiling the
same device kernel twice is unnecessary. `--select REGEX` selects `binary:case`
for retry into a new directory without overwriting earlier evidence. No
shutdown or application-clock change is issued. The paired-CTA CP samples
include completion-notification/polling effects, not just a pure SRAM latency.

`run_timing_sim.py` replays these device objects with two/eight iterations by
default; this is a numerical smoke test, not a timing comparison to 64/256.
Use `--short-iterations 64` for matching native loops. The final collection
bundle also retains existing SHIFT/local-remote/allocation probes and resource
contention evidence with their original hashes. Timing support for unmeasured
forms remains an approximation until those hardware results are collected;
local passes do not establish performance accuracy or universal ISA coverage.
