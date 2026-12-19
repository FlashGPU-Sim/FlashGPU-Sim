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

## Layout Corners: Interleave, Im2col, Swizzle Atomicity, Sub-Byte

The segment plan in `tma_packed_layout.h` is shared by the functional
transfer and the timing AGU, so both cover exactly the same bytes and
the mbarrier complete-tx count is the shared-tile size.

- **Interleaved layouts** (16B/32B, rank >= 3): dimension 0 is the
  channel dimension.  The dimension-0 traversal stride selects which
  channels of each slice are loaded (`ceil(boxDim[0]/elementStrides[0])`
  channels, compacted in shared memory), matching the driver contract.
  32B interleave requires 32B swizzle and 32B-aligned address/strides.
- **Im2col** (`.im2col`, `.im2col::w`, `.im2col::w::128` loads;
  `.im2col_no_offs`, `.im2col_no_offs::w` stores): pixel-major rows of
  loaded channels over the descriptor's pixel-box window, with halo
  rows for the `::w` modes.  Interleaved im2col compacts the strided
  channel selection into each pixel row; interleave is rejected for
  the `::w` modes, as PTX requires.  `cuTensorMapEncodeIm2col` is
  implemented (corner arrays are outermost-first `{D, H, W}`);
  `cuTensorMapEncodeIm2colWide` is not.
- **Swizzle**: none/32/64/96/128B plus the 128B atomicity sub-modes
  (atom32, atom32+8B flip load-only, atom64), with the destination
  tile's base phase included in the permutation.  96B is encodable
  only through `tensormap.replace.tile.swizzle_mode` value 4 and
  requires no interleave and a <=96B inner extent.  The SASS host-ABI
  descriptor decode carries all of these modes plus interleave and
  element strides; the raw compact SM120 descriptor has only two
  swizzle bits, so 96B/atomicity raw encodings are not invented and
  unknown control bits fail closed.
- **Sub-byte packed types**: `.b4x16` (copied as-is), `.b4x16_p64`
  (load-only, 8B packed + 8B padding per 16 lanes), `.b6x16_p32`
  (12B + 4B padding) and `.b6p2x16` stores (one 6-bit lane per shared
  byte, packed LSB-first).  Padding is zero-filled deterministically
  (uninitialized on hardware).  Reduction, OOB-NaN fill, interleaved
  layout, and the SASS frontend reject sub-byte types with precise
  errors; the newer 48B-box `.b6p2x16` variant is not implemented.
- Descriptor validation is fail-closed with a precise reason at both
  encode time and transfer time.  A global dimension of exactly 2^32
  is rejected rather than truncated to the internal 32-bit field.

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

