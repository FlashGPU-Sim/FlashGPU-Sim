# B200 control queries and ordinary TMEM store follow-up

## Evidence and scope

Native observations are retained in
[data/calibration/b200-control-store-20261228.csv](../../data/calibration/b200-control-store-20261228.csv).
Each cycle value is `(median(clock64[256]) - median(clock64[64])) / 192`,
with three native repetitions, separate CTA/warp rows, initialization outside
both clocks, and destination validation after the window. These are complete
loop costs, not bare instruction latencies. The immutable native/replay package
SHA256 is `1e3657e3fd630d2168570de36c5d25998d4be3bfa3897e138cb68d89355228a0`.
Native and replay device SASS were checked identical. The workspace evidence
index is `runs/CURRENT.json`, entry
`pr71_blackwell_isa_completion_20261226.control_native_preparation_20261228`.
Raw acquisition includes 344 timing points and 173 NCU full reports (172 matrix
points plus one semantic guard). NCU whole-kernel counters include setup and
validation; the CSV uses unprofiled clock64 windows instead.

## Nonblocking phase queries

[PTX test_wait](https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-test-wait-mbarrier-try-wait)
checks completion without suspending until the phase completes. Native B200
passes a false-query / same-thread-arrive / true-query guard. The previous SASS
backend suspended on both `PHASECHK.TRANS64` and `.TRYWAIT`, deadlocking this
legal sequence. Plain PHASECHK now queries the common timing barrier manager,
returns per-lane predicates, and does not register a waiter. Timing results may
overwrite eager functional completion, including true-to-false corrections.
Inactive lanes are preserved. This initial change left TRYWAIT unchanged; the
subsequent bounded-wait correction is documented below.

This is a functional correction, **not** complete query timing calibration.
The same-binary 344-launch SASS regression passes: 256 launches have identical
cycles and output rows, and the 88 changed launches are CP/nonblocking-query
cases. Unit coverage includes per-lane addresses, inactive lanes, and eager
functional versus timing phase differences. The CUDA guard passes both PTX and
SASS; native passed before this simulator change.

## Store cadence versus execution latency

Ordinary 32x32b x8/x16/x32 bursts establish sustained increments of 4/8/16 cycles
per instruction, respectively. One and four active warps have the same measured
per-warp slopes. This supports SMSP-local service; it does not establish
same-SMSP multiwarp saturation or concurrent MMA arbitration.

The retained execution timing subtracts an operand-collection adjustment for
wide stores. That adjustment was incorrectly also applied to the scheduler
reservation, giving x16/x32 sustained intervals of 4/12 instead of 8/16 cycles.
`frontend_initiation_interval` separates scheduler cadence from post-collection
execution latency/interval. Zero retains existing behavior. The B200 ordinary
store path sets the measured cadence for at most 32 register words per lane;
packed/half transfers, wider forms, and the disabled B200 timing model keep
their previous policy. PTX and SASS use the same backend. Wait completion remains
tied to actual retirement, independent of cadence expiry.

Matched SASS whole-loop cycles, one warp (four-warps controls agree):

| Transfer / depth / wait | Native | Previous | Separated cadence |
|---|---:|---:|---:|
| x16 / 1 / after burst | 31 | 35 | 35 |
| x16 / 4 / after burst | 61 | 46 | 58 |
| x16 / 8 / after burst | 93 | 62 | 90 |
| x32 / 1 / after burst | 38 | 42 | 42 |
| x32 / 4 / after burst | 93 | 77 | 89 |
| x32 / 8 / after burst | 157 | 125 | 153 |
| x16 / 8 / after each | 170 | 112 | 112 |
| x32 / 8 / after each | 234 | 168 | 168 |

Increasing execution latency alongside cadence was separately tested: it makes
x32 burst timing exact but worsens isolated x32 from 10.5% slow to 21.1% slow.
That alternative is not adopted. The accepted change fixes sustained issue
capacity without claiming to fix serial store/wait timing.

## Open timing questions

- Serial store/wait remains fast: at depth eight, x8/x16/x32 are approximately
  18.8%/34.1%/28.2% fast. Completion observation, wait release, and subsequent
  issue must be separated before attributing this to a fixed fence latency.
- x64 burst intervals are not bare transfer service: ptxas interleaves repeated
  writes to the same uniform address register, unlike the independently
  prepared addresses of x32. Its additional dependency is a candidate cause of
  the measured 40-cycle increment, not proof of a 40-cycle SRAM service time.
- The original versus YIELD-to-NOP control difference is 97 cycles in empty
  controls. Experimental YIELD102 retains its earlier evidence; production
  remains disabled. Already-completed query controls still have 60–65 cycles
  of residual loop error. Do not charge that residual to CP.
- Nonblocking CP now exposes additional simulated polling. Finite
  TRYWAIT semantics now use the common backend, but native timeout and predicate
  visibility timing remain unqualified (see below).
- The test_wait/try_wait CP8 binaries differ in encoded wait masks as well as
  query opcode. Their timing difference is not an opcode-only ablation.
- These changes do not constitute a new DeepInfer performance qualification.

## Follow-up: shared bounded-wait semantics

SASS `.TRYWAIT` previously parked until success, whereas PTX uses a bounded
wait that may return false. Both frontends now use the existing per-lane pending
wait state, phase notifications, timeout/recheck policy, and predicate writeback
scheduling. Only final predicate delivery differs by frontend. Plain PHASECHK
uses the immediate-query policy; inactive lanes remain untouched. Different
active lanes may query different objects and receive different predicates.
No new wait or CP timing constants were introduced.

The same local barrier binary deadlocks on the previous SASS runtime in the
false-query / later-arrive case and passes with the fix. Six SASS semantic
checks, eight PTX checks, and 94 frontend/projection unit tests pass. Six visible
PTX kernel cycle records are unchanged. The newly added per-lane guard was
validated locally, not newly measured on hardware. The immutable native-count
control matrix also passes all 248 SASS launches.

This fixes semantics, not absolute timing. For example, whole-loop costs are:

| Control (group 1, original SASS) | Native cycles | Sim cycles | Native/sim queries per loop |
|---|---:|---:|---:|
| Already-ready query | 225.5 | 161 | 1 / 1 |
| Empty TC commit, test query | 264 | 204 | 1 / 1 |
| CP1, test query | 310 | 367 | 1 / 2 |
| CP8, test query | 650.5 | 832 | 1 / 2 |
| CP1, bounded TRYWAIT | 310 | 356 | 1 / 1 |
| CP8, bounded TRYWAIT | 795.5 | 821 | 2 / 1 |

The last row's small cycle error does not establish correct timing: polling
counts disagree. These runs retain the experimental YIELD102 override; it is
not the production default. Compared against the immediately preceding runtime,
selected group-2 loop-control/empty-commit cases retain identical clock windows
and numerical rows but add 78–80 whole-kernel cycles. Compiler-generated
TRYWAIT instructions also occur outside the clock window during cluster setup
and teardown. Whole-kernel changes must not be attributed solely to timed CP.

## Follow-up: store completion trace

The existing opt-in `FGSIM_ISSUE_TRACE_FILE` trace now includes `TMEM_ISSUE`,
`FU_ISSUE` (TMEM), `TC_WAIT` (ready/pending), and `TC_WAIT_DRAINED`. These are
observability events, not new timing stages. Twelve traced probes pass numeric
validation. The four serial-store probes with retained pre-fix traces have
identical output rows and whole-kernel cycles.

For serial ordinary stores, measured simulator stages are:

| Words/lane | Issue to operand collection | Issue to FU | Issue to retirement | Retirement to next store (inside burst) |
|---|---:|---:|---:|---:|
| 8 | 1 | 3 | 11 | 0–1 |
| 16 | 2 | 3 | 11 | 0–1 |
| 32 | 3 | 4 | 18 | 0–1 |
| 64 | 3 | 4 | 34 | 0 |

Wait drain coincides with actual store retirement in these traces. The normal
ALU retirement of `FENCE.VIEW.ASYNC.T` can occur earlier, but that event does
not unblock the warp: the asynchronous wait remains active. There is no
observed early-release correctness bug.

Native depth-four to depth-eight serial-loop differences imply incremental
chain costs of approximately 15/19/27/43 cycles for x8/x16/x32/x64. The analogous
simulated increments are 11.25/11.25/18.25/34 cycles. These are complete chain
costs, including wait and compiler-generated control; they do not separately
measure a hardware fence or completion latency. In particular, the model's
x8 and x16 completion costs coincide, unlike the native chains.

A close single-store whole-loop result can mask opposite errors in the loop
control and store/wait chain. It is therefore not sufficient evidence to lock
down the execution latency. The trace identifies a too-short completion chain,
but does not justify assigning its entire residual to a new constant. Store
and control timing remain open; no additional delay was fitted here. Broader
DeepInfer acceptance has not been rerun for this follow-up.
