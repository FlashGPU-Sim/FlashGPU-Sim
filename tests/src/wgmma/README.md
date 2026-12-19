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

Uniform-input cases compare every accumulator register with the same CPU
reference. The data-type cases also exercise their respective operand formats
and accumulation behavior.

`wgmma_wide_n_test.cu` covers wide shapes (`m64nN`, N = 8..256) for the
dense f16/bf16/tf32/fp8/int8 families: register and descriptor A operands,
`imm-scale-a`/`imm-scale-b` negation, f16/bf16 transpose (MN-major)
layouts, the f16 accumulator form, and integer `.satfinite` saturation vs
wraparound overflow. BF16 register-A is swept over every N; the other
families use representative widths plus descriptor-A cases.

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
