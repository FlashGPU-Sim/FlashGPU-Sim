# PTX ISA + CUDA runtime coverage catalog (sm90 / sm100)

Snapshot date: 2026-12-19. Base: `flash` at `f4762d71`, plus the open
standalone PRs listed below. This is a simulator-coverage catalog only;
nothing here is a claim of H100/H200/B200 silicon validation. Expected
values in the referenced tests come from PTX ISA / CUDA documentation
semantics and `ptxas` acceptance probes, not from hardware runs.

## Method

- PTX: counted `OP_DEF` entries in `src/cuda-sim/opcodes.def` (117) and
  opcode spellings in `src/cuda-sim/ptx.l` (139 `return OPCODE` rules,
  including aliases such as `madp`/`madc` spellings). Explicit abort stubs
  were found by grepping `inst_not_implemented` in
  `src/cuda-sim/instructions.cc`. Candidate missing forms were confirmed
  as valid PTX by assembling them with `ptxas -arch=sm_90a` and
  `-arch=sm_100a` (CUDA 12.8) before classifying them as gaps; forms
  `ptxas` rejects are not listed as gaps.
- Runtime/driver: counted aborting `cuda_error_not_impl` stubs in
  `libcuda/cuda_runtime_api.cc` (28 at base) and `cu*` names declared in
  the vendored `libcuda/cuda_api.h` (291 unique) vs defined in
  `cuda_runtime_api.cc` (285 unique name mentions). Symbol counts are
  approximate: header inlines, `_ptsz`/`_ptds` variants, and versioned
  symbols make an exact exported-symbol diff misleading, so families are
  classified instead of pretending to an exact per-symbol audit.

Classification: **implemented** (functional semantics modeled),
**explicit-abort/error** (parses/links, fails closed with a message or
error code), **missing** (does not parse / no symbol; link or parse
failure is the fail-closed behavior).

## PTX at base `f4762d71`

Implemented (functional): the bulk of the 117 opcodes — integer/float
arithmetic and logic, `ld`/`st`/`atom` (scoped, acquire/release),
`cp.async`, TMA `cp.async.bulk.tensor` family, `wgmma.mma_async` dense
forms, `tcgen05` alloc/dealloc/ld/st/mma/commit, `mbarrier` family,
cluster `mapa`/`barrier.cluster`, `elect.sync`, `redux.sync`,
`match.sync`, `shfl`, `vote` (ballot/any/all), `setp`, `cvt` common
forms, `fence`/`bar`/`bra`/`call`/`ret`/`exit`, `prefetch`, texture
`suld`-adjacent `tex` path where implemented, `createpolicy` parsing in
later PRs (below).

Explicit-abort stubs at base (parse, then `inst_not_implemented`):
`addc`, `subc`, `brkpt`, `pmevent`, `red`, `suld`, `sured`, `sust`
(also mis-lexed as `surst`, so the real mnemonic did not parse), `suq`,
`txq`, `trap`, `vabsdiff`, `vadd`, `vmad`, `vset`, `vshl`, `vshr`,
`vsub`. `vmin`/`vmax` existed but only handled a narrow signed form.

Silently wrong at base: `.cc` parsed and ignored (no carry state);
`vote.sync.uni` never set `vote_uni` and its semantics were inverted;
`setp.cmp.boolOp.type p,a,b,q` hit an operand-count assert;
`%lanemask_*`/`%nwarpid` aborted in `get_builtin`.

Missing (valid PTX, did not parse) at base, confirmed by `ptxas` probes:
`discard.global.L2`, `.L1::evict_*` / `.L1::no_allocate` on ld/st,
`.L2::evict_*` on prefetch, `ld.global.L2::256B`, `prefetch.global.L1`,
`prefetchu.L1`, `fence.proxy.alias`, `%dynamic_smem_size`,
`%total_smem_size`, `%aggr_smem_size`, `%globaltimer_lo/hi`.
(`prefetch.tensormap` and `.L2::cache_hint` policy operands already
parsed at base.)

## Open PRs covering catalog gaps

Each is standalone, one commit, base `flash`:

| PR | Coverage |
|---|---|
| #93 | `tcgen05.ld/st` `.x8/.x64/.x128` parse |
| #94 | tcgen05 shared-memory swizzle gather |
| #95 | `bfind.shiftamt`, `rsqrt.approx` edges, 64-bit `cvt` |
| #96 | FP64 DMMA m16n8k4/k8 |
| #97 | `redux.sync`, `match.sync`, `copysign` |
| #98 | cooperative launch, stream attributes (cudart) |
| #99 | SM100 cluster topology / DSM config |
| #100 | float-to-integer `cvt` range/saturation/NaN |
| #101 | `cudaMemcpyToSymbolAsync` + symbol-copy fixes |
| #102 | `dp4a`, packed f16x2 sub/mul |
| #103 | FP8 E4M3/E5M2 `mma.sync` m16n8k16/k32 |
| #104 | `cudaMallocAsync`/`cudaFreeAsync` |
| #105 | SASS guide duplicate-local fallback |
| #106 | PTX `red` read-modify-write |
| #107 | m16n8k32 s8 MMA A-fragment layout |
| #108 | `prmt` sign-extension/mode selection |
| #109 | `cudaStreamSynchronize`, stream-ordered async memset |
| #110 | tcgen05 f8f6f4/i8 + block-scaled MX MMA kinds |
| #111 | tcgen05 ld/st shape, pack/unpack, split forms |
| #112 | f16x2 fma/min/max, `ex2.approx` |
| #113 | packed `cvt` e4m3x2/e5m2x2/e2m1x2 |
| #114 | `redux.sync` f32 min/max `.abs`/`.NaN` |
| #115 | mbarrier `test_wait`/`noComplete`/`arrive_drop`, tcgen05 commit ctaMask |
| #116 | SM90 cluster topology / DSM |
| #117 | tcgen05 shape validation, wide LD/ST register-file drain |
| #118 | SM90/SM100 occupancy limits (2048 threads, 32 CTAs/SM) |
| #119 | Cluster Launch Control PTX `try_cancel`/`query_cancel` |
| #120 | min/max modifiers; `lop3`, `dp2a`, `bmsk`, `szext`, `testp`, `nanosleep`, `createpolicy` |
| #121 | tcgen05 `mma.ws` + collector, `cvt.rs`, TMA gather4/scatter4/reduce, `getctarank` |
| #122 | wide-N dense WGMMA m64n8..256 f16/bf16/tf32/fp8/int8 |
| #123 | TMA im2col modes, `createpolicy`, `dp4a`, `cuTensorMapEncodeIm2col/Wide` |
| #124 | SASS cluster launch control `UGETNEXTWORKID` |
| #126 | carry chain (`addc`/`subc`/`madc` + `.cc`), scalar video ops, `vote.uni`, `setp` boolOp, `pmevent`, `sust` lexer, lanemask/nwarpid/pm/smem-size/globaltimer special registers |
| #127 | cache eviction hints, `discard.global.L2`, `fence.proxy.alias`, `.L2::256B` |
| #129 | cudart capture queries/errors, mempool, host funcs/callbacks, peer memcpy, stream info, device config, 3D memcpy/memset/malloc |

Also open: #91 packed BF16 `cvt.rn.bf16x2.f32` + plain `max.bf16x2`.

## CUDA runtime/driver at base

Implemented: device/context management, malloc/free/pitch, memcpy
(1D/2D, sync/async, symbol), memset, streams/events (basic), kernel
launch incl. `cudaLaunchKernelExC` cluster attributes, occupancy query,
texture/surface registration, tensormap encode (tiled), driver
`cuLaunchKernel{,Ex}`, `cuDeviceGet`, `cuKernelGetAttribute`.

Explicit-abort stubs at base (28 `cuda_error_not_impl`): stream capture
query/exchange/begin/end + capture info, default mempool + mempool
attributes/access/trim, `cudaMallocAsync`/`cudaFreeAsync` (#104),
`cudaMemcpyPeerAsync`, IPC event/mem handles, graph
destroy/instantiate/launch/nodes/dependencies/debug-print,
`cudaUserObjectCreate`, `cudaStreamAddCallback`, `cudaHostUnregister`,
`cudaLaunchHostFunc`. #129 implements or converts most of these to
explicit error returns; graph/IPC/user-object remain unsupported but no
longer abort.

Missing symbols at base (link fail-closed), implemented by #129:
`cudaMemcpyPeer`, `cudaMemPoolCreate/Destroy`, `cudaDeviceGet/SetMemPool`,
`cudaMallocFromPoolAsync`, `cudaStreamGetFlags/GetId/GetDevice`,
`cudaEventRecordWithFlags`, `cudaDeviceGet/SetCacheConfig`,
`cudaDeviceGet/SetSharedMemConfig`, `cudaMemcpy3D{,Async}`,
`cudaMalloc3D`, `cudaMemset2DAsync`, `cudaMemset3D{,Async}`.

## Honest remaining gaps

PTX:
- Surface/texture: `suld`/`sust`/`sured`/`suq`/`txq`/`tld4` remain
  explicit-abort or missing; no surface-memory model.
- Scalar video byte/half selectors, destination-merge selectors, and
  SIMD `vop2`/`vop4` forms do not parse (fail closed). #126 covers the
  selector-free scalar forms.
- `createpolicy` policy bits are opaque (#120/#123): cache-hint operands
  are accepted and ignored functionally.
- TMA im2col interleave mode rejected; TMA 96B swizzle aborts (#123).
- `cvt.f16x2` only from f32 sources; packed bf16x2 arithmetic beyond
  #91 (add/sub/fma/min/max bf16x2) is missing; atom/red `.v2.f32` and
  packed f16x2/bf16x2 `.noftz` forms are not modeled.
- `brkpt`/`trap` abort (no debugger model).
- Cluster Launch Control: `.BROADCAST` peer replication gap in #124;
  #119 PTX CLC response layout diverges from the SASS form.
- Sparse `wgmma`/`mma` and tcgen05 sparse/non-f16/`cta_group::2` are
  owned by parallel workstreams and intentionally not catalogued here.
- SASS frontend: unimplemented SASS forms fail closed; see
  `docs/sass-frontend.md`.

Runtime/driver (missing, link fail-closed unless noted):
- Full CUDA graphs (capture returns `cudaErrorStreamCaptureUnsupported`
  after #129; graph APIs return `cudaErrorNotSupported`).
- Virtual memory management `cuMem*` (reserve/map/access), multicast,
  external memory/semaphores, IPC (error return after #129).
- Library/kernel driver APIs (`cuLibrary*`, `cuKernel*` beyond attribute
  query), green contexts, checkpointing, `cuTensorMapEncode` variants
  beyond tiled/im2col.
- Mempool reuse/stream-ordering semantics are not modeled (#129 pool
  allocation is a plain allocation); peer copies are same-device only.
- Non-null `cudaStreamSynchronize` is a no-op at base (fixed by #109);
  until it merges, host functions/callbacks are observed after
  `cudaDeviceSynchronize`.
