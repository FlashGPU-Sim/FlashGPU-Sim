# B200 packed TMEM and explicit YIELD timing

This supplements the retained ordinary TMEM model; it does not claim complete
TCGen05 timing coverage. Both options default to disabled in the option parser;
the B200 preset enables the qualified TMEM extension, but keeps YIELD disabled.
Current qualification/evidence is indexed by the workspace `runs/CURRENT.json`,
entry `pr71_blackwell_isa_completion_20261226.timing_calibration_20261227`.

## Transfer service

`-gpgpu_tmem_b200_extended_timing 1` applies SMSP-local pipeline service to
packed 32x32b, packed 16x64b/128b/256b, and packed/unpacked 16x32bx2 transfers
with at most 32 register words per lane. At this original qualification point, ordinary 32x32b and unqualified wider
forms retained their previous timing. The [2026-12-28 follow-up](blackwell-control-store-calibration.md)
separates the ordinary store scheduler cadence from execution latency. The new geometry metadata is ISA-neutral:
the native adapter records the shape and packing, PTX decodes the same shape,
and `tcgen05/transfer_timing.h` supplies the shared policy. Native 16x32bx2
expands into two half-warp operations; PTX pays their combined service.

The model charges physical transfer work, not just register footprint. Packed
32dp service is one cycle per register word. The packed 16dp 64/128bit paths
take twice that service, and 256bit takes four times. Native half-warp 32bit
operations take half the unpacked full-warp service or the full packed service;
the pair pays twice. These are empirical path rates, not proof of physical
SRAM port organization. Loads retain a six-cycle execution-stage tail. Store
completion and initiation are distinct: its minimum six-cycle completion does
not prevent another store from issuing at the physical service interval.
Operation completion is tied to actual pipeline retirement, including waits.

Data: [native loop slopes](../../data/calibration/b200-tmem-supplement-20261227.csv).
Modes 0/1/2 are dependent LD / four independent LD / four ST, respectively.
Numbers are median 64/256-iteration whole-loop slopes, including address/control
instructions and (for mode1) four register checksum additions. They are not
isolated instruction latency. One/four-warp controls test independent SMSP
service, not same-SMSP multiwarp saturation or MMA contention.

The independent-LD source had to be corrected: final-only validation allowed
ptxas to remove intermediate loads across unrolled iterations. The new probe
consumes every burst and audits actual SASS loop work. Old raw measurements are
retained but excluded from intended four-load bandwidth claims. Native and
simulator use identical device code within each of these two immutable packages:

- Original: `363bd94f143b989e53d1f78d299a99f02231b664d56fbc67aea8a76cba55d90d`.
- Corrected LD: `aa0c4fe23d5e2bd544a8125b4e154f42b7c0a4cde3f025ee4ba43549be658c95`.

Only repeat counts and register widths present in the CSV have native evidence;
intermediate widths follow the same service formula but are interpolations.
There is no claim of simultaneous LD/ST/MMA port calibration from this suite.

Frozen runtime-r2 SASS comparison, 32 configurations per row (each measured at
64/256 iterations): dependent LD error 0% at loop-slope precision; independent
LD error -1.30% to +1.41%; ST error -9.78% to +13.33%. The 152 dependent-LD/ST
launches and 152 corrected independent-LD PTX/SASS launches pass numerical
integrity checks. Ordinary transfer controls have unchanged cycles. PTX
independent-LD error is separately -7.23% to +18.31%; its scalar/control stream
differs from native SASS, and is not included in the SASS accuracy range.

## Explicit YIELD

`-gpgpu_sass_yield_resume_delay 102` is an experimental native issue-to-resume
deadline. It applies only to executing lanes of the explicit YIELD instruction,
not the instruction control-word yield bit, NOP or predicated-off lanes. Saved
divergent siblings can execute while the yielding arm is suspended. Deadlines
overlap already-issued compute/memory work and expire with architectural cycles;
no completion/fence ordering is added. Per-CTA state destruction clears them.
PTX has no explicit native YIELD and gets no synthetic penalty.

Native opcode ablation preserves all control words, including a five-cycle
encoded stall. The 102-cycle deadline predicts a 97-cycle increase over NOP in
most loops. The CP8 loop overlaps a preceding LDS and exposes about 85 cycles
in simulation versus 86 on the GPU. This causal check supports a resume deadline
rather than adding a loop-level constant or extending every TC operation.

It does **not** complete absolute control timing calibration: even the NOP
control is 79 simulator versus 112 GPU cycles. Existing CP completion parameters
partly compensated for missing control time, so enabling YIELD alone makes some
CP cases slower than the GPU. Keep this option off in the production B200 preset
until CP/control decomposition is validated. Do not solve that residual by
increasing the independently measured YIELD deadline.

## Boundaries

Functional pass and timing accuracy are separate. PTX and SASS share backend
service but have different instruction streams, and their whole-loop errors are
reported separately. At this original qualification point, the ordinary 32x32b x32 store burst retained
its prior approximately 20.7% fast error (see the dated follow-up above); extending new shapes does not qualify it. CP
128x128b, CTA2 completion, unequal scale subpartitions and the previously deferred
ASHIFT cases are not fixed by this change. No Rubin functionality is included.
