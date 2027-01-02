# PTX WMMA with FP16 inputs

The PTX simulator implements a warp-wide `m16n16k16` tile with FP16 A and B.
C and D each use FP16 or FP32, including the two mixed combinations.
Row-major and column-major memory layouts use strides in elements. Omitting
the stride on a load or store selects 16. Explicit `.global` and `.shared`
select global and CTA shared memory respectively. Unqualified addresses go
through the simulator's generic address decoder.

The parser rejects `m32n8k16` and `m8n32k16` for `wmma.load`, `wmma.mma` and
`wmma.store` before execution. For example, a module containing the former
fails to load with `unsupported WMMA shape m32n8k16 (only m16n16k16 is supported)`.
This prevents a rectangular tile from accessing padding using the square
tile's lane mapping.

## Fragment layout and arithmetic

Each lane holds eight FP16 accumulator elements in four registers. The first
element of each pair occupies the low 16 bits for C loads, MMA inputs and
outputs, and D stores. This permits direct reuse of D as the next C. The
simulator keeps the existing high-half-first order for A and B. These
register conventions are internal to the simulator.

The simulator converts both FP16 multiplicands to FP32, accumulates the 16
products in increasing K order, adds C in FP32, then converts to FP16 only
for an FP16 destination. This meets the precision requirements in NVIDIA's
[PTX ISA section on WMMA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-wmma-mma).
PTX leaves accumulation order, rounding and subnormal handling unspecified.
Exact agreement with an individual GPU's reduction order is outside this
model. The existing memory and tensor pipelines handle timing.

## Regression coverage

Run the following after building the simulator and sourcing `setup_environment`.

```bash
for arch in sm90 sm100 sm120; do
  ./tests/run_tests.py run --arch "$arch" --group integration --gtest-filter 'PtxWmma.*'
  ./tests/run_tests.py run --arch "$arch" --group host_checks --gtest-filter 'PtxWmmaDeathTest.*'
done
```

The integration cases check all 256 outputs for chained MMA, mixed precision,
FP32 cancellation, shared memory and a stride-free row-to-column transfer.
The host tests feed both rectangular shapes directly to the PTX parser and
check the exit code and shape-specific diagnostic for each instruction.
