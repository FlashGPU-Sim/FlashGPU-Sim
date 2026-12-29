# TMA request multicast cycle determinism — 2026-12-29

Follow-up to R5 of the [strict Blackwell review](blackwell-strict-review-20261228.md).
Baseline `cfe50311`; independent public fix `9ff3a2f6`.
Evidence: `runs/pr71-cycle-determinism-20261229/VALIDATION.json`.

## Cause and repair

`xbar_router::Push` previously locked a shared multicast tracker and selected the
first arriving request as the physical master. Cluster threads inject concurrently:
the lock prevented concurrent map corruption but did not define a deterministic
master/input port. Host scheduling changed request arbitration and waiter delivery,
then TMA completions, warp scheduling and total cycles. Baseline diagnostic traces
already diverge in transaction completion before the downstream instruction streams.

The repair stages requests in cluster-private input queues. `Advance` admits them
in input-ID order, preserving each input's FIFO, before arbitration in that same
NoC tick. Every request participates, including stores and noneligible reads that
close a multicast generation. Existing masters survive until popped; merged waiters
release reserved input capacity. Merging remains enabled and SM simulation remains
parallel. No MMA, latency, bandwidth or configuration parameter was changed.

Staged requests reserve input capacity until admission; merged waiters subsequently
release it. This is an explicit bounded staging rule. Together with canonical master
selection it defines a new deterministic baseline, rather than promising to reproduce
one arbitrary historical single-thread interleaving.

## Reproduction and validation

Same captured inputs, cubins/recovered PTX and correctness configurations throughout.
Request/response NoC multicast and L2 TMA coalescing remain enabled. Each cell below
contains two independent processes. Both frontends retain their previous numerical
qualification.

| Workload | Before: 1 thread | Before: 4 threads | After: 1 thread | After: 4 threads |
|---|---:|---:|---:|---:|
| PTX gate | 23,580 / 23,580 | 23,610 / 23,618 | 23,610 / 23,610 | 23,610 / 23,610 |
| SASS FP4 indexer | 29,133 / 29,133 | 29,129 / 29,192 | 29,205 / 29,205 | 29,205 / 29,205 |

After repair, instruction counts and the checked request/response multicast counters
also match across all four runs of each case. The deterministic cycle baselines are
+0.127% and +0.247% relative to the former single-thread runs; these are not new
native-hardware accuracy measurements.

Indexer strictly matches the native output. Gate retains the exact complete prior
residual (216,668 mismatched bytes out of 60,817,408 checked bytes), with sparse
residual SHA256 `5180bdcd79c8401e7a7eefc0f1a29094d47e453e2ceb6736ed1ede34bda28e70`
unchanged before/after and across thread counts. It is not relabeled a strict match.

The two-input call-permutation regression fails before repair and passes after,
without relying on probabilistic thread scheduling. All 37 NoC/tracker tests pass,
including FIFO/VOQ, RR/iSLIP, request-capacity release, prior-tick generations,
write/noneligible-read boundaries and existing response fanout behavior.

The production library was rebuilt and frozen with its source patch and hash.
Post-build formatting is verified whitespace-only against that exact source.
This is eight before plus eight after workload runs, not a rerun of all 117 cases.
It does not prove every workload/configuration deterministic or promise stable host
UIDs, wall-clock measurements or unrelated diagnostic counters.

## Public extraction and review boundary

Both local-interconnect source/header files at `cfe50311` are byte-identical to
public base `9cb7b1d6`; this is an existing shared-backend defect, not a new SM100
ISA dependency. The isolated patch applies cleanly to that public base. A separate
full public-runtime build/remote CI was not performed here. See `PUBLIC-FIX.md`,
`public-source-comparison.json` and `public-patch-check.log` in the evidence directory.
No remote PR, push or merge was performed.
