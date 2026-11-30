# Shared-store fence scheduling probe

This is a native hardware diagnostic, not a cycle-regression test or a calibrated simulator preset. It measures separate independent-ALU and dependent-memory endpoints after shared stores and a CTA fence, including partially active fences and explicit divergent branches.

Build and run (change the architecture for the target GPU):

```sh
nvcc -O3 -lineinfo -arch=sm_120 -cudart shared shared_fence_warp_bench.cu -o shared_fence_warp_bench
cuobjdump --dump-sass shared_fence_warp_bench > shared_fence_warp_bench.sass
./shared_fence_warp_bench > native.log
```

Use the native CUDA runtime, not the simulator's libcudart. The probe does not lock clocks, change device settings, or require Nsight Compute. It launches one 32-thread CTA, with 64 samples and 8 warmups per point after 2000 preliminary warmups.

`summary` CSV fields are: path, stores, fence, ALU-chain-length, stride-in-words, participating-lanes, observed-lane, minimum, median, maximum. Raw rows replace the final three statistics with sample-index and elapsed-cycles. Fence=1 uses `fence.acq_rel.cta`.

- Path0: stores/fence are predicated; all lanes subsequently execute ALU work and a dependent timestamp.
- Path1: writer and nonwriter lanes take explicit divergent branches, with separate timestamps inside the branches.
- Path2: the endpoint depends on a subsequent load of an unrelated shared sentinel. Use chain=0 for memory-path comparison; independent arithmetic can be scheduled around the load.

A post-fence clock checkpoint seeds the ALU chain. Verify in the generated SASS that the measured chain is after MEMBAR; an earlier version without this checkpoint allowed ptxas to hoist most ALU work before the fence. Each sample validates the arithmetic chain for all32 lanes; stores are retained by volatile inline PTX and verified by disassembly. This is not a cross-thread stale-read litmus.

Predicated PTX fences may lower to BSSY/BRA/MEMBAR/BSYNC. Common post-fence progress can therefore include compiler reconvergence. Do not infer a per-lane fence implementation from source predicates, or assume nonparticipating lanes must wait until every preceding store completes. All timings are complete instruction-sequence windows, not intrinsic fence latency.

The final version also records a second memory-dependent timestamp in the same launch after the first endpoint. Its LDS address depends on the first clock value and selects one of two initialized shared sentinels, preventing the compiler from moving that LDS before the first endpoint. `memory_raw` and `memory_summary` use the same fields as `raw` and `summary` and measure from the same start timestamp.

For RTX5090, eight32-way-conflicting stores with all32 lanes executing the fence gave these median cycles in one launch:

| Subsequent dependent IMAD chain | ALU endpoint | Later LDS endpoint |
|---:|---:|---:|
|0|119|591|
|16|185|591|
|64|377|591|

SASS inspection places the seed clock and all64 chained IMAD instructions after MEMBAR and reconvergence. This supports independent register progress while the memory service path remains busy, rather than blocking all warp instructions until the shared-store queue drains. These are instruction-sequence timings, not universal fence latencies.

With16 writer/fence lanes and no ALU chain, explicit divergent branches recorded writer-lane timestamps at221 cycles and nonwriter-lane timestamps at287 cycles, with a later memory endpoint at437 cycles. The nonwriter path being later is a compiler branch-order/reconvergence effect in this cubin, not evidence that fence semantically synchronizes all32 lanes.

