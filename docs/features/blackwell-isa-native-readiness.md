# SM100 ISA follow-up: native qualification boundary

This closes the implementation work identified by the December 26 PR71 audit.
It is not a claim that every descriptor cross-product has been measured on
hardware. The authoritative experimental status and frozen evidence paths live
in the workspace `runs/CURRENT.json`, entry
`pr71_blackwell_isa_completion_20261226`.

## Implementation and evidence

| Original gap | Current implementation | Numerical fixture |
| --- | --- | --- |
| Paired TF32 / FP8 | Shared physical layouts and arithmetic; PTX and SASS adapters | `mma_pair_unscaled_test.cu` |
| Ordinary FP8 TMEM A, packed FP6/FP4 | Shared typed operand gathering and transpose mapping | `mma_dense_test.cu` |
| Compact paired FP4, mixed-format TMEM A | Shared block-scale and compact packing helpers | `mma_pair_compact_test.cu`, dense/scaled tests |
| NVFP4 / block16 | Legal SM100 UE8M0/UE4M3 combinations and scale-byte addressing | NVFP4 and paired suites |
| Integer MMA | Signed/unsigned I8, wrapping/saturating S32, masks and paired layouts | `mma_integer_test.cu` |
| Sparse MMA | Common metadata expansion into existing arithmetic, distinct physical layouts | Sparse byte, half and scaled suites |
| WS shapes/types | Shared typed collectors and M32/M64/M128 layouts, sparse variants | WS shape/type and collector suites |
| A collector / fused A shift | Common collector storage and lifetime, explicit timing metadata | `mma_a_collector_test.cu`, `mma_ashift_test.cu` |
| Scale input D | Immediate validation and accumulator scaling | `mma_scale_d_test.cu` |
| Shared descriptor base patterns | Phase-aware addressing shared across MMA and CP | Descriptor pattern/interior-subtile fixtures |
| Equivalent PTX spellings | Normalize legal scale-vector aliases/defaults | Alias and compiler negative controls |
| TMEM LD/ST | Shared address mapping with complete wide register footprints | `tmem_matrix_test.cu`: 74 combinations |
| CP layouts / expansion | Six layouts, single/paired CTA, plain/FP4/FP6 byte expansion | `tmem_copy_formats_test.cu`: 39 launches |

The simulator runtime is frozen at `5702cb20`. Later commits adjust test helpers,
probe ordering, collectors and documentation, not simulator timing parameters.
The 175-case native correctness executable and its dynamic simulator counterpart
share device objects; extracted SASS identity is verified. Timing binaries have
separate source identities recorded in their manifests. Neither host source
HEAD nor a successful compiler invocation substitutes for those binary hashes.

## Timing qualification

No new fixed latency has been fitted to compensate for missing semantics.
Existing recurrence rows require matching datatype, shape and storage. Sparse,
collector, fused-shift, decompression and new packing combinations retain
explicit unmeasured/approximate timing until B200 evidence is reviewed.

The new package collects:

- CP layouts/expansion: single or eight disjoint destinations per batch, CTA1/2,
  empty-commit controls, 64/256-iteration slopes.
- MMA: eight datatype families, dense/sparse, shared/TMEM A, discard/reuse/fused
  shift where legal, queued versus serialized dependent accumulation, first MMA
  separate from subsequent work.
- SHIFT/completion: serialized overlapping shifts, bounded independent batches,
  local completion and joined local/peer completion before buffer reuse.
- Allocation: 128/256/512 columns, one/four waves, repeated allocate/free, with
  every sample's address and completion timestamps validated by the collector.

The older measured resource-contention package remains retained and is not
silently replaced by these probes. Prior independent accumulator-chain studies
also remain valid evidence. New probe smoke tests use shorter loops and small
functional-validation topology; their cycles are not calibrated B200 results.

## Explicit exclusions

- Rubin-only B collector controls, TI16/LUT and architecture-specific forms.
- Absolute leading-address mode requiring SM103 rather than SM100.
- Arbitrary CP descriptor strides or broadcast swizzles beyond the qualified
  canonical forms.
- Fused A/D aliasing and undocumented collector sharing across issuing threads.
- Packed E5M2 scalar conversion, a separate scalar feature gap rather than an
  excuse to duplicate arithmetic inside TCGen05.

The old PTX `cp.4x256b` partition correction is tracked for independent public
fix extraction after native confirmation. Test header dependencies, shared
symbol alignment and SASS cluster lifecycle fixes have separate evidence and
must retain their own review scope.

## Before deployment

Require the exact-native-image PTX/SASS gates, current-runtime DeepInfer
acceptance against the retained numerical qualification, collector failure
checks, and final package hash verification. The bundle rejects GPU collection
until its preparation manifest is marked ready. One failed native/profiler case
must be recorded without suppressing the remainder of the collection. Full NCU
reports, raw exports, native outputs and effective clock information must all
be copied and verified before ending the rental.
