# Blackwell ISA qualification preparation

`compile_forms.py NEW_OUTPUT_DIRECTORY` uses CUDA 13.3 `ptxas` and `nvdisasm`
to inventory SM100a instruction spellings. The report records the compiler,
PTX, cubin and SASS hashes, native instruction text and expected rejections.
`SHA256SUMS` covers the complete output. Its kernels are **compile-only and
must not be launched**: they do not allocate TMEM or initialize operands.

Runnable numerical fixtures live in `tests/src/tcgen05/` and are checked by
`tests/ci/check_{mma,pair}_dual.py` using the same executable for PTX and SASS.
This directory is preparation tooling, not a completed B200 collection bundle.
The final bundle must link native/simulator executables from identical device
objects, verify the extracted SASS, include numerical and timing/competition
fixtures, and retain full NCU reports and version/hash manifests.

The inventory accepts ordinary and sparse forms, shared/TMEM A, one/two CTAs,
FP16/BF16/TF32/small-float/integer kinds, block-scaled formats, WS and A collector
spellings. A compiler acceptance does not validate a runtime descriptor, imply
that the simulator implements the form, or replace a numerical/native test.
`scale-input-d` uses an immediate in [0,15] for F16/TF32. Negative controls
require rejection of a register shift, out-of-range shift and FP8 shift.
Rubin-only ordinary B collectors, TI16 and LUT decompression are excluded.
