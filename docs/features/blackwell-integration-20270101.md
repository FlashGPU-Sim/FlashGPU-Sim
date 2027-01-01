# Blackwell integration checkpoint — 2027-01-01

The draft integrates public `4824034d` and PR76 `0ac6b97d` at production
commit `3b60a265`. Published history is preserved. PR187/188 and the earlier
public fixes are now in the public parent; PR76 remains a separate dependency.

## Integration decisions

The four public merge conflicts were reconciled individually:

- Retain public's removal of ready completion events at CTA retirement and
  the feature's additional owner recurrence/issue-state cleanup. Physical SM
  reservations survive CTA retirement.
- Retain the distinct public ready-LD-release test. The feature's combined
  commit/ST/slot-reuse test already covers the public commit-only example;
  avoid duplicating that example.
- Keep each parser host-test source once in the SM100 architecture manifest.
- Keep CUDA 13.3 for SM100 core tests: the predecode fixtures contain PTX 9.0.

PR76's early-EXIT repair is included unchanged. An exiting divergent path now
checks parked WARPSYNC siblings before declaring its enclosing scope missing
a path; saved local BSSY state and participating-lane checks are preserved.
This checkpoint adds no timing constant, instruction or memory-model change.

## Current qualification

The immutable runtime is built from `3b60a265` with GCC 11.4/CUDA 13.3.
Its SHA256 is
`d57be54ab43a0a4bd9db8d7f8d63e056cc504fe32efa6d59e0d3db5d944df7a0`.

- Release build, 480 SM100 units, 793 SM120/SASS units, 27 host/parser tests
  and six native barrier core tests pass.
- An initial isolated SM100 test directory lacked the repository configuration
  path: 478 tests passed and two configuration-read tests failed. Supplying the
  configuration-tree link fixes the harness; the complete 480-test rerun passes.
- All 175 retained PTX numerical fixtures pass; the 175 SASS counterparts are
  running against this runtime. CUDA fixture source is unchanged; executable
  hashes are recorded.
- Four same-cubin FA3 checks and a 59-SASS/58-PTX DeepInfer queue follow those
  gates. Results must be read from their completion reports, not inferred from
  a submitted queue. The last completed full117 acceptance is still `17be370a`.

Reproduction scripts, source/library/configuration receipts and results are in
the evidence workspace's `runs/pr71-integration-20270101/`. `VALIDATION.json`
records local tests, `pipeline.json` the queue stage, and `regression/report.json`
the individual workloads once the full queue starts. `runs/CURRENT.json` points
to the latest completed evidence. Original captures and old runtimes are retained.

## Separate unresolved contracts

The prior four-shape FA3 result and causal diagnostics are documented in
[the December 31 attribution](blackwell-integration-20261230.md). The common
bounded wait, nonblocking plain query and release-cycle convention explain the
version difference. D128 full still fails the original 0.5% cycle gate at that
checkpoint. Neither the reference nor the threshold is changed here. H100's
43-cycle no-hint suspension bound is not a new native calibration result.

The user deferred ordinary global-memory visibility repair. It remains a known
public model limitation, including thread-count-dependent polling counters;
equal total cycles are not a claim of full determinism. This limitation no
longer blocks the independent functional DeepInfer queue. Its status is recorded
separately instead of declaring the counter test passed or deleting it.

Keep PR71 draft until its remaining cycle-qualification contract, current-head
workload results and hosted CI have been reviewed. Functional acceptance,
historical cycle stability and hardware timing accuracy are separate claims.
