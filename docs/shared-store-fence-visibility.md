# Shared-store ordering and divergent-path progress

This independent change is based on public `b3378cb9` and does not depend on
the SASS subwarp scheduling or PTX mbarrier wakeup fixes. No production
configuration or latency parameter is added here.

## Shared fence correction

The first prototype waited for all shared stores in
`warp_waiting_at_mem_barrier()`. Native RTX5090 probes contradict that execution
barrier: independent register instructions after MEMBAR can advance while the
shared-memory service path is busy. A fence must still order subsequent memory
operations; simply removing the shared-store check is insufficient.

The replacement uses the existing shared LSU completion and configured store
visibility delay. Each lane records its issued/completed store sequence and a
fence target. The issue gate checks that target for later loads, stores, atomics,
async copies, TMA, tensor operations, and synchronization consumers. Register
arithmetic and control flow do not wait for that shared-store obligation.
Consecutive fences combine obligations; a proxy fence also retains the existing
matrix-store proxy-visibility constraint. Warpgroup issue checks every
participant's obligation, not only its representative warp.

Targets use the dynamically executed fence/store mask. A different active
sibling path does not inherit the fenced lanes' obligation. The issue gate uses
the frontend's active-path mask; it can conservatively wait for predicated-off
lanes within that same path. It does not speculate predicate readiness. An
entirely predicated-off fence creates no obligation.

The existing global-store acknowledgement, scoreboard, DSM and L1-invalidation
behavior remains unchanged. This is a shared-store correction, not a complete
new memory-consistency model. Shared functional values are still written eagerly
at issue, so numerical PASS alone is not evidence of correct timing.

## Acceptance

`SharedFenceVisibility.Default` and `.Sequential` inject 512 cycles of shared
store visibility delay. A post-fence clock must precede this deadline; the later
shared load must not. Its address depends on that first clock, and the final
clock depends on the loaded value. The generated SASS was inspected to exclude
load/timestamp hoisting. All 32 output values are also checked.

Same executable/config, with each timing backend:

| Backend | Old whole-warp fence: register / load endpoint | New: register / load endpoint |
|---|---:|---:|
| PTX default/sc | 525 / 588 | 11 / 565 |
| SASS default | 523 / 586 | 14 / 584 |
| SASS sc | 522 / 585 | 13 / 584 |

These are synthetic regression cycles, **not measured fence latency**. The
post-check `tests/ci/check_shared_fence_visibility.py` runs this test with its own
512-cycle configuration and rejects skipped tests. Host unit tests additionally
cover per-lane participation, completion versus visibility, proxy ordering,
consecutive fences, and retirement before newer stores.

