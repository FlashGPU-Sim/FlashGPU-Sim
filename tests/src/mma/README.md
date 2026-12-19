# MMA Integration Tests

These CUDA/GoogleTest workloads execute inline PTX `mma.sync` instructions
through FlashGPU-Sim and compare the results with CPU reference calculations.
The SM120 architecture manifest selects this test group.

## Coverage

| Source | Input type | Instruction shapes |
| --- | --- | --- |
| `mma_f16_test.cu` | F16 | `m16n8k8`, `m8n8k4`, `m16n8k16` |
| `mma_bf16_test.cu` | BF16 | `m16n8k8`, `m16n8k16` |
| `mma_tf32_test.cu` | TF32 | `m16n8k4`, `m16n8k8` |
| `mma_s8_test.cu` | S8 | `m16n8k16`, `m16n8k32`, `m8n8k16` |
| `mma_sparse_test.cu` | F16/BF16/TF32/FP8/INT8 sparse | `mma.sp` / `mma.sp::ordered_metadata` `m16n8k8`..`m16n8k64` |

The floating-point tests round inputs to the instruction format before
computing their references and compare with a format-appropriate tolerance.
The integer tests use exact S32 accumulation checks.

The sparse tests build a dense A matrix with a known 2:4 (TF32: 1:2)
structured-sparsity pattern, pack the stored non-zero elements plus
sparsity metadata, and compare against a dense CPU reference.  They
cover every selector mode (single lane, lane pair, all lanes),
ordered and unordered metadata indices, F16 and F32 accumulators, and
INT8 `.satfinite` saturation versus wrap-around.  Non-contributor
lanes carry an invalid metadata word, so reading metadata from the
wrong lanes aborts.  Unsupported sparse forms (S4/U4 pair-wise
sparsity, `.kind::*` block-scaled forms, F64, B1) abort with an
explicit diagnostic in the simulator; strict SASS sparse forms are
not implemented and fail closed as unsupported.

## Run

From the repository root:

```bash
./tests/run_tests.py list-cases --arch sm120 --group mma
./tests/run_tests.py run --arch sm120 --group mma
./tests/run_tests.py run --arch sm120 --group mma \
  --gtest-filter 'MMAF16M16N8K8IntegrationTest.AllOnesTest'
```

The `sm120` manifest supplies the NVCC target and simulator configuration; no
per-test configuration is required.

## Strict SASS gate

All 29 SM120 MMA integration cases run through their original numerical
GoogleTests in strict execution-driven SASS:

```bash
./tests/run_sass_suite.py tests/src/mma/sass_functional_suite.json
```

The runner selects `mma_tests`, pairs every registered kernel with its exact
fatbin handle, and generates SASSIR under the ignored content-addressed cache.
The four case families cover F16 (`HMMA.1688`/`HMMA.16816` plus the compiler
helper for legacy `m8n8k4`), BF16, TF32, and signed INT8. All original CPU
references remain unchanged, and unsupported official SASS forms fail closed.
No manifest, cubin selector, or kernel name is stored in the suite JSON.

## Adding coverage

Add the CUDA source below this directory, register it in
[`tests/arch/sm120.toml`](../../arch/sm120.toml), and implement a CPU reference
that applies the input format's rounding and accumulation rules. Keep the
fragment-to-lane mapping consistent with the PTX ISA definition.

See the [test framework documentation](../../README.md), the
[MMA implementation](../../../src/gpgpu-sim/flash/mma/), and NVIDIA's
[PTX MMA instruction reference](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-for-mma).
