# Blackwell TCGen05 ISA completion follow-up

This is an incremental follow-up to the resource and synchronization work.
It does not claim full Blackwell ISA coverage or new hardware calibration.
Rubin-only forms remain outside this change.

## Implemented and locally qualified

- Equivalent compact MXFP4 default, `block32` and `scale_vec::2X` spellings;
  mixed-format `block32` and `scale_vec::1X`. Numerical probes use non-unit
  factors and nonzero scale-byte selectors.
- Paired TF32 shared-A and TMEM-A, M128 folded and M256 full layouts,
  independent physical A images for the N halves, accumulation and eight-word
  output masks. F16/BF16 and TF32 share the physical TMEM layout helper.
- E4M3/E5M2 paired shared-A and TMEM-A with independent physical images,
  masks and accumulation, plus single-CTA TMEM-A. FP8 and TF32 now share
  the unscaled frontend adapter path as well as the common layout backend.
- F16/BF16 and TF32 `scale-input-d`, an immediate in [0,15], applied to the
  input accumulator before adding the product. Tests include overwrite and
  accumulate, F16/F32 output, paired masks, and illegal immediate forms.
  Native resource projection distinguishes an optional mask register group
  from the predicate followed by a scale immediate.

- Ordinary K32 small-float E2M3/E3M2/E2M1 shared and TMEM A, plus M64/N8
  and F16 accumulation for ordinary FP8. Shared FP6/FP4 uses packed 16-element
  atoms; TMEM uses byte containers (FP4 in bits 5:2). Transpose uses the shared
  layout backend, including TF32 shared A/B and TMEM A with transposed B.
- Paired FP6/FP4 folded/full layouts, masks, accumulation and different A/B
  formats. The oracle distinguishes peer CTAs, clusters and physical A halves.
  The expanded full gates pass 41 tests/103 launches (MMA) and 17 tests/51
  launches (paired) per frontend, including paired TF32 transpose.

- Compact FP4 K64/block32 paired shared-A, M128 folded and M256 full layouts,
  two accumulated MMAs and nonzero scale selectors. Distinct peer/cluster signs
  and per-K-block factors check SFA ownership and the full replicated SFB image.
  Both frontends now use the common scaled descriptor, packing and arithmetic
  path. New compact pairs pass 2 tests/4 launches per frontend; existing
  single-CTA scaled cases pass 4 tests/9 launches. The old runtime rejects the
  exact new binary through both frontends. Compact TMEM-A remains separate.

Both frontends share arithmetic and layout code. Timed launches test the
functional and resource-metadata paths together. Acceptance gates use the same
executable for both frontends, and record executable, runtime and configuration
hashes. The small cluster-validation topology is a functional qualification;
its cycle totals are not B200 calibration data.

## Work still in progress

Mixed-format block-scaled TMEM-A and transpose,
NVFP4/block16, integer/sparse MMA, remaining WS shapes/types,
A collectors/fused ashift, descriptor modes and transfer cross-products are
tracked separately. A form accepted by `ptxas` is not necessarily executed by
the simulator. `tests/native/tcgen05_isa/compile_forms.py` makes this distinction
explicit; its kernels must never be launched.

Final qualification also requires DeepInfer acceptance and a frozen native
collection bundle. New timing and contention measurements remain pending on
B200; this follow-up has not added unexplained fitted delays.

## References

- [PTX MMA syntax and semantics](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-mma-instructions-mma)
- [Matrix shapes and target restrictions](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-matrix-shape)
- [Tensor-memory data layouts](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-data-path-layout-b)

A separate scalar-conversion gap was found while building device-side FP8
inputs: `cvt.rn.satfinite.e5m2x2.f32` and native
`F2FP.SATFINITE.E5M2.F32.PACK_AB_MERGE_C` are unsupported. The paired MMA
fixtures construct exactly representable input bytes directly; this does not
qualify packed conversion semantics. Keep its future implementation independent
of the TCGen05 feature.

The newly added small-float and transpose cases remain **native-pending**.
Descriptor acceptance covers more cross-products than these representative
launch tests; it is not a claim that every combination was measured. Timing
profiles remain exact matches to the retained hardware table: unmeasured
transposes or accumulator types do not borrow an unrelated calibrated profile.
Packed transpose reads visit the packed dimension consecutively so physical
byte overlaps are charged once per operand, as for existing K-major reads.
