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
Inactive lanes are preserved; blocking TRYWAIT behavior is unchanged.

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
- Nonblocking CP now exposes additional simulated polling. Native finite
  TRYWAIT timeout and predicate visibility remain unresolved in SASS; do not
  call the legacy always-completing wait timing qualified.
- The test_wait/try_wait CP8 binaries differ in encoded wait masks as well as
  query opcode. Their timing difference is not an opcode-only ablation.
- These changes do not constitute a new DeepInfer performance qualification.
