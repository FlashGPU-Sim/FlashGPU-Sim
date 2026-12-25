# Host-thread determinism probe

`atomic_ticket_order.cu` is a simulator stress fixture, not a hardware timing
benchmark. Sixty-four CTAs wait until an absolute simulated clock deadline,
claim a ticket from one global atomic counter, and execute ticket-dependent
integer work. It checks that tickets are a permutation and that the arithmetic
is correct, then prints each CTA's ticket and checksum. CUDA permits multiple
valid ticket assignments; the additional simulator requirement is that changing
host thread count or host scheduling must not choose a different assignment.

Build once, then replay the same executable in cold processes:

```sh
nvcc -O3 -std=c++17 -arch=sm_90a -cudart shared \
  tests/src/microbench/atomic/atomic_ticket_order.cu -o atomic_ticket_order
```

Use the simulator setup environment and SM90 configuration. For SASS timing,
use `SM90_H100_SASS_FRONTEND` and the usual `FLASHGPU_SASS_AUTO=1`,
`FLASHGPU_SASS_BINARY`, `FLASHGPU_SASS_ARCH=sm90`, and
`FLASHGPU_SASS_TIMING=1` replay settings. For PTX, use `SM90_H100` without the
SASS environment. Repeat each frontend with `OMP_NUM_THREADS=1,2,4,8`, recording
the full output separately. Do not compare PTX against SASS as a determinism
gate; they currently have different functional atomic execution stages.

```sh
python3 tests/scripts/check_atomic_ticket_determinism.py \
  sass-1t.log sass-2t.log sass-4t.log sass-8t.log
```

The checker requires complete, valid probe output and identical per-CTA values
and kernel cycles. Matching final counter values or matching cycles alone is
insufficient. The checker fails on the unfixed parallel SASS runtime. Required CI now runs
this probe with both frontends at 1/2/4/8 threads plus a repeated four-thread
run; the four FA3 medium jobs also compare serial/parallel cycles and complete
O/LSE tensor digests.

## Public-base reproduction

On public `13d448fa`, CUDA 13.3/GCC 11.4, using the same executable and unchanged
configuration within each frontend:

| Frontend | Host threads | Cycles | CTAs differing from the serial run |
|---|---:|---:|---:|
| SASS | 1 | 16,199 | 0 |
| SASS | 4, first run | 16,196 | 63/64 |
| SASS | 4, second run | 16,199 | 52/64 |
| PTX | 1 | 16,447 | 0 |
| PTX | 4 | 16,447 | 0 |

Every run passes the ticket-permutation and arithmetic checks. The SASS
failures therefore isolate the simulator's deterministic-order contract rather
than an invalid atomic result. The PTX result qualifies only this probe, not
all PTX memory operations or DSM.

## Repair boundary

The parallel core loop currently reaches SASS global atomic handlers directly.
Their global mutex protects RMW indivisibility but orders operations by host
lock acquisition. PTX global atomics instead use callbacks in the memory
response path. SASS tensor/bulk reductions also use the functional atomic
mutex and need review alongside ordinary atomic operations.

The fix stages native global ADD/EXCH and tensor/bulk reductions in per-cluster
functional-effect queues. Workers append in their actual local core/warp/lane
issue order; after all clusters finish the core cycle, the main simulation
thread commits queues in cluster order. This uses the same boundary with one
host thread and without OpenMP. Ordinary pipeline stages remain parallel.

Addresses, addends and reduction payloads are captured at issue. Return
registers are filled before the next core cycle; the original memory-response
scoreboard readiness still applies. Global effects become visible at this
cycle boundary, consistently across thread counts, rather than at arbitrary
host lock-acquisition points. A CTA with an issued memory instruction remains
live until its timing operation retires, beyond this boundary. Standalone
functional execution remains immediate with the existing shared atomic mutex.

This extends earlier fixes: the September 14 mutex prevented lost RMW updates
but explicitly did not guarantee global determinism; the September 18 CLC fix
already used deterministic post-parallel arbitration for work grants. This
change does not replace that CLC machinery or move PTX response callbacks.

Tests cover returned ticket ownership, predication, inactive lanes, independent
counters, aliasing input/output registers, local issue order, queue reuse, and
bulk-reduction input snapshots. The full medium FA3 CI compares bitwise output
digests and exact cycles in addition to its unchanged numerical and 0.5% frozen
cycle gates. Passing these workloads is not a proof for every possible DSM or
cross-frontend communication pattern.
