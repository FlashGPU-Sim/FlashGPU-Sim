# B200 completion/control follow-up

Scope: SM100 only. This package supplements the retained 2026-12-27 acquisition,
not a repeat of the full ISA or DeepInfer suite. Native programs are linked to
static CUDA runtime; `-sim` executables share their exact device objects/SASS.
No compilation is needed on the GPU server.

## Measurement order

1. **YIELD ablation**: existing serial/batched empty commit, SHIFT and CP controls,
   local and remote. Original versus nine timed-loop YIELD opcodes replaced with
   NOP; addresses/control bits unchanged. Retry loops are untouched. The NOP
   variant is **SASS-only**: its embedded PTX still describes the original.
2. **CP controls**: same-session `4x256b` (byte/FP6/FP4), depths 1/8, CTA groups
   1/2, with empty/128x128b/128x256b anchors. Existing intermediate depth data
   remain available; these are not all newly unmeasured configurations.
3. **Scale partition diagnostics**: existing tag0/CTA-tag controls plus distinct
   32-row TMEM scale subpartitions (SFA and SFB). Full raw outputs are retained.
   A finite output is **not** numerical correctness qualification.
4. **TMEM timing**: packed 32x32b, 16x64b/128b/256b and normal/packed 16x32bx2;
   ordinary 32x32b anchors. Repeat 1/8/32 where four register destinations fit
   within 128 registers. Dependent LD, four independent LDs, four STs; 1/4 warps.
   Burst operations address four disjoint TMEM regions; every region is checked
   and the next iteration waits before reusing it (no same-address WAW probe).
   Each independent LD burst contributes four register sums to observable
   checks; this prevents dead-load elimination across unrolled iterations.
   These four integer adds are part of the measured instruction stream.
   No global loads/stores or clocks inside the measured loop. Integrity checks
   follow the end timestamp. Existing transfer tests qualify nonuniform layout;
   this uniform-pattern timing fixture alone does not.

Every timing has 64/256 iterations, three unprofiled native launches, NCU full
for the long point. Scale captures get NCU full separately. NCU uses existing
`--clock-control base --cache-control all`; clock64 sampling does not lock clocks.
Analyze native cycles/slopes and actual NCU frequencies separately from time.

The prior 443 NCU reports, 416 timing cases and STS/TMA competition evidence stay
authoritative. No full mixed-bandwidth rerun, illegal ashift trap or Rubin form
is silently added. Paired contention and write-model limits are not closed by
this package. No production timing parameters are changed.

## Run

```
python3 collect.py /absolute/path/to/new-results --plan-only
python3 collect.py /absolute/path/to/new-results --ncu /path/to/ncu
```

Results must be outside the immutable package. Use `--families yield cp scale
tmem` to split sessions. Each case gets a fresh process and bounded timeout;
failures are recorded and other cases continue. Full reports, CSV, outputs,
hardware/NCU versions and SHA256SUMS are retained. The script never shuts down
the server. Copy results locally and verify hashes before notifying the user.

Local simulator smoke runs use reduced iterations, same cubin and frozen
runtime/config/decoder hashes. They are functional gates, not GPU timing passes.
`plan.json` is the exact case inventory; `provenance.json` and `source/` record
versions, generated code and modifications to historical fixtures.
