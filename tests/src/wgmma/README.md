# WGMMA Integration Tests

End-to-end tests for Hopper warp-group MMA instructions.

These tests follow the same validation pattern as `tests/src/mma`:

- launch a real CUDA kernel with inline PTX `wgmma.mma_async`
- compute the expected result on CPU
- copy accumulator-register results back to host
- compare with Google Test tolerances

## Current Coverage

`wgmma_f16_test.cu` covers the minimal Hopper WGMMA shape:

- `wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16`
- A operand from registers
- B operand from shared memory through a GMMA descriptor
- 128-thread warpgroup execution
- `wgmma.fence`, `wgmma.commit_group`, and `wgmma.wait_group`

Additional dense data-type tests mirror the current NVIDIA PTX ISA WGMMA
coverage using the smallest documented `m64n8` shape for each type family:

- `wgmma_bf16_test.cu`: `m64n8k16.f32.bf16.bf16`
- `wgmma_tf32_test.cu`: `m64n8k8.f32.tf32.tf32`
- `wgmma_fp8_test.cu`: `m64n8k32.f32.e4m3/e5m2`
- `wgmma_s8_test.cu`: `m64n8k32.s32.s8/u8`
- `wgmma_b1_test.cu`: `m64n8k256.s32.b1.b1.and.popc`
- `wgmma_sparse_test.cu`: `wgmma.mma_async.sp` F16/BF16/TF32/FP8/INT8, RS and SS A, wide N, transposed A/B, scale-d/scale-a/scale-b, F16 accumulator, INT8 `.satfinite`

Uniform-input cases compare every accumulator register with the same CPU
reference. The data-type cases also exercise their respective operand formats
and accumulation behavior.

The sparse tests build a dense A matrix with a known 2:4 (TF32: 1:2)
structured-sparsity pattern, feed the packed A (registers or shared
memory) plus per-warp sparsity metadata, and compare against a dense
CPU reference.  Non-contributor lanes carry an invalid metadata
word, so reading metadata from the wrong lanes aborts.  There is no
sparse B1 form in PTX; it and other unsupported combinations abort
with an explicit diagnostic.  Strict SASS sparse forms are not
implemented and fail closed as unsupported.

## Running On Hopper

WGMMA requires an architecture-accelerated Hopper build. From `tests/`:

```bash
./run_tests.py build --arch sm90 --group wgmma
./run_tests.py run --arch sm90 --group wgmma \
  WgmmaF16M64N8K16IntegrationTest
./run_tests.py run --arch sm90 --group wgmma \
  WgmmaF16M64N8K16IntegrationTest.AllOnesTest
```

The `sm90` selection forces `sm_90a` code generation and uses `SM90_H100` unless
a compatible configuration is selected with `-c/--config`.
