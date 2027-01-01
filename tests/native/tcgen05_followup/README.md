# Blackwell TCGen05 follow-up

Build locally using `build.sh NEW_DIRECTORY` with CUDA 13.3; ship the complete
result. Native and simulator executables are linked from identical device
objects; disassembly equality is checked. No compilation is needed on B200.
`collect_timing.py NEW_DIRECTORY` runs each clock probe in a fresh process and
continues after a failed case, then collects allocator timelines and NCU full.
The complete ISA package's collector covers numerical tests independently.
The older `collect.sh` remains a fail-fast standalone shortcut. Neither changes application clocks nor shuts
the machine down. Copy and hash-verify the result before releasing the server.

## Experiments

* 12 correctness tests: existing SHIFT/remote commit, same-warp CP→MMA,
  new cross-warp CP completion→MMA, physical-address reuse and capacity pressure.
* SHIFT: dependent-address serial completion and batches of
  16 independent 8-column destinations. Empty-loop/commit controls share the
  loop-counter instruction. Two lengths (64 and 256), three repetitions.
* Notification: identical one/eight-CP work followed by local versus remote
  commit. Both variants launch two CTAs in one cluster. Remote is bidirectional.
  Each serial iteration has a distinct barrier to avoid parity wrap overtaking
  a delayed consumer; the same barrier-address pattern is used in local controls.
* Every timed launch validates TMEM values after the clock window. Allocation,
  initialization, cluster rendezvous, validation and free are outside the window.
  CP/SHIFT remain asynchronous: the clock ends only after the matching commit
  completion has been observed. Counts and SM IDs are printed with cycle values.
* The allocator timeline records 128/256/512-column demand under 1x/4x SM CTA
  pressure independently of timing probes. Existing 2026-12-26 native evidence
  is preserved; the repeat is a cross-check of a new server, not supersession.

Clock-window slopes include loop issue and barrier-observation costs. Differences
between matched controls are diagnostic, not automatically a new hardware latency
parameter. Remote-minus-local also includes polling/phase-observation effects;
it cannot by itself identify a physical inter-SM link latency. NCU replay can
change CTA residency and clocks, so profiled/unprofiled timelines stay separate.
Use `timing 1 4` for a short simulator functional smoke, not timing calibration.

## Scope

This package closes resource/synchronization and isolated timing evidence gaps.
It does not establish sparse/integer MMA, NVFP4/block16, remaining WS formats,
or all descriptor modes. Those are additional instruction families, not implied
by successful CP/SHIFT tests. Mixed cta_group::1/::2 in one kernel is rejected by
CUDA 13.3 ptxas, so it is deliberately absent from native paired-allocation tests.
No Rubin instructions are included.

The December27 follow-up corrects the timing fixture's asynchronous ownership:
CP bursts use disjoint eight-column destinations, and a serial remote round
joins **both** local completion and the peer's notification before reuse.
The remote empty-commit control uses the same two-arrival protocol. These are
completion-observation measurements, not an isolated one-way NoC latency.
Earlier r4 clock samples must not be compared as if they used this protocol;
the new native/simulator pair requires its own local replay qualification.

SHIFT→SHIFT is also absent from PTX's implicit-dependency list. The default
matrix therefore keeps same-address SHIFT serialized and drains independent
16-destination SHIFT batches before wrapping. Op4 is the matching empty batch
control, replacing the earlier unqualified same-address burst. There are still
20 launches per repeat (two lengths), but case4/14 now have different semantics.
