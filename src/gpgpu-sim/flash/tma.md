# TMA Support

FlashGPU-Sim models asynchronous bulk and tensor transfers between global
and shared memory, tensor-map updates, and completion synchronization through
CTA memory barriers or bulk groups.

## Operations

- Linear `cp.async.bulk` global/shared transfers.
- `cp.async.bulk.tensor` tile transfers with one through five dimensions.
- `cp.async.bulk.commit_group` and `cp.async.bulk.wait_group`: commit bulk
  operations to groups and suspend the issuing warp until the requested
  outstanding-group condition is satisfied.
- `tensormap.replace`: update supported descriptor fields.
- `tensormap.cp_fenceproxy`: copy descriptor bytes from shared to global memory.
- `cp.reduce.async.bulk.tensor` tile reduction stores.

Functional simulation performs the data transfer or reduction. Timing
simulation generates memory-system requests and tracks their completion,
including mbarrier transaction-byte accounting and bulk-group waits. The
functional copy alone does not determine when the issuing warp may proceed.

Tensor tiles use descriptor dimensions, strides, element sizes and swizzle
settings. Integration coverage includes multidimensional address mapping,
swizzles, tensor-map updates and bulk-group synchronization. Support for a
particular descriptor or instruction variant is bounded by the implemented
validation and the tested cases.

## Tensor Reduction Stores

The functional `.tile` path reduces each shared-memory element into its
corresponding global-memory destination:

| Operation | Supported tensor-map element types |
| --- | --- |
| `add` | `u32`, `s32`, `u64`, `f16`, `bf16`, `f32` |
| `min`, `max` | `u32`, `s32`, `u64`, `s64`, `f16`, `bf16` |
| `inc`, `dec` | `u32` |
| `and`, `or`, `xor` | 32-bit and 64-bit integer types |

`FLOAT32` preserves subnormal inputs/results; `FLOAT32_FTZ` flushes them to
signed zero.

Reduction-store timing reuses normal tensor-store requests and completion.
It does not separately model the atomic destination read, same-address
serialization or a dedicated reduction resource, so this timing path is
uncalibrated.

## Model Limits and Controls

- Some tensor-map manipulation options are not fully validated.
- Non-cacheline-aligned bulk-copy sizes have limited corner-case coverage.
- The implemented descriptor copy does not establish a complete proxy-memory
  ordering model.
- Tensor reduction stores currently support `.tile` addressing only.

See [data movement and synchronization controls](../../../configs/README.md#data-movement-and-synchronization)
for TMA latency, request granularity/width, inflight limits and response width.
Enable the `TMA` trace component to inspect transactions and memory events;
see [runtime tracing](../../../docs/tracing.md).

## Validate

From the repository root:

```bash
./tests/run_tests.py list-cases --arch sm120 --group tma
./tests/run_tests.py run --arch sm120 --group tma
./tests/run_tests.py run --arch sm100 --group tma
```

See [`tma_test.cu`](../../../tests/src/tma/tma_test.cu) and
[`tma_multidim_test.cu`](../../../tests/src/tma/tma_multidim_test.cu) for the
selected functional and synchronization checks, and the
[mbarrier model](mbarrier.md) for phase-completion semantics.

Global-to-shared loads using `.shared::cluster` are unicast unless
`.multicast::cluster` is present. A unicast destination may be local or a
`mapa`-derived address in another CTA of the same cluster. Its mbarrier address
is resolved independently; a remote barrier is notified on its owning CTA.
For tensor loads with the default CTA group, destination and mbarrier must
belong to the same CTA. `.shared::cta` restricts the destination to the issuer.
Only explicit multicast replicates data and mbarrier completion to the
`ctaMask` destinations.
Cluster launch dimensions alone do not enable multicast. The
completion floor uses the cluster setting for multi-CTA cluster launches or
explicit multicast, and the non-cluster setting otherwise. Only explicit
multicast adds the multicast latency to global-to-shared loads.

The `TMAClusterUnicastTest` integration cases check bulk and tensor loads with
ordinary launches and cluster sizes one and two, including repeated barrier
phases and distinct per-CTA data. Run the size-two cases on `SM90_H200`.

```bash
./tests/run_tests.py run --arch sm90 --group integration -c SM90_H200 \
  --gtest-filter 'TMAClusterUnicastTest.*:TmaMulticastMaskTest.*'
```

This follows the explicit multicast and `ctaMask` semantics in the
[PTX ISA](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk).

The `TMAClusterAddressTest` matrix uses five representative shapes: 1D sizes
1, 2, 8, and 16, plus a 4x2x2 cluster to check 3D rank mapping. Each shape
runs bulk/tensor loads with local `.shared::cta`, local `.shared::cluster`,
remote unicast, and explicit multicast in two independent clusters. Together
with five boundary cases, this gives 45 tests without sweeping every size.
Mask rounds select all ranks, the highest rank, all except the issuer, and
alternating ranks. Sentinel regions check both non-receivers and the bytes
surrounding each destination tile.
Boundary tests also cover 1 KiB transfers at size 16 and launch rejection above
the portable/opt-in limits. The runtime caps cluster launches at 8 CTAs, or 16
with `cudaFuncAttributeNonPortableClusterSizeAllowed`, and at the configured
physical capacity. Its occupancy query reports this capacity bound; it does
not yet calculate a kernel-specific register/shared-memory occupancy limit.

The kernel also prints per-CTA `clock64` wait intervals as `TMA_TIMING`; these
are diagnostic measurements, not a calibrated hardware-cycle oracle.
Global-to-shared remote unicast currently uses the issuing TMA stream and
completion floor; it has no separately calibrated destination-routing or
remote shared-memory contention latency. Timing accuracy against hardware
and other instruction variants such as `.cta_group::2` are outside this
matrix's claim.

The simultaneous completion of CTAs in different GPCs also exercises kernel
retirement. `KernelRetirementTest` verifies that the live-CTA decrement elects
one retirement owner under the same lock; checking the live count afterward
allows multiple host simulation threads to retire the same kernel.

Cluster multicast is a functional fan-out plus a fixed latency knob, not a
bandwidth or contention model. See `docs/cluster_noc/README.md`.


## Im2col modes and createpolicy

`cp.async.bulk.tensor` im2col-family modes are supported functionally and
in the timing AGU, which enumerates the same per-pixel segments as the
functional transfer (`tma_im2col.h`):

- `.im2col` loads (3D/4D/5D), including `.multicast::cluster` (the
  `im2colInfo` operand precedes `ctaMask`) and a trailing cache-policy
  operand from `.L2::cache_hint`.
- `.im2col::w` and `.im2col::w::128` loads with `wHalo`/`wOffset`.
  Halo rows are the linear W successors of the preceding main group, so
  they duplicate the next group's head or fall in the padding region.
- `.im2col_no_offs` and `.im2col_no_offs::w` stores. The general store
  skips out-of-bounds pixels; the `::w` store stops at the first one.
- Prefetch forms parse and remain a functional no-op, like tile prefetch.

Descriptors are built with `cuTensorMapEncodeIm2col` /
`cuTensorMapEncodeIm2colWide` (also reachable through
`cudaGetDriverEntryPoint`). The internal descriptor repurposes the box
fields for channels-per-pixel, pixels-per-column, and the packed
pixel-box corners; see `tensormap.h`. Traversal follows the PTX
bounding-box rules: W fastest, then H, then D, wrapping each spatial
dimension to its lower bound and carrying into the next, finally into
the batch dimension. Out-of-bounds pixels (including partial channel
ranges) take the descriptor OOB fill on loads.

Known limits, all rejected with an explicit error rather than silently
mis-copied: interleaved im2col layouts, tensor reduction combined with
an im2col mode, load modes used as stores (and vice versa), and ranks
below 3. Element strides step the traversal and wrap at the window
bound; the stride-1 case is exact, while stride overshoot at a window
edge is modeled as wrap-to-lower-bound.

`createpolicy` is implemented for `.fractional`, `.range`,
`.range.fabric`, and `.cvt`. The policy value is an opaque eviction
hint; the simulator encodes the form and priorities in the high bits
and a deterministic payload below (`.cvt` passes its access property
through unchanged). It is not claimed bit-compatible with hardware
policy encodings, and no cache eviction behavior is modeled from it.
