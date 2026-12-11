# RTX 4070 Laptop SM89 model

This configuration represents the tested 36-SM RTX 4070 Laptop at a requested
2400 MHz core and 8001 MHz memory clock. It models 32 MiB L2 as four controllers
with four 2 MiB slices each, and a 128-bit GDDR6 interface with a nominal
256.032 GB/s service limit. Controller organization and address mapping are
model assumptions.

The timing parameters were selected using native and simulated SM89
microbenchmarks before freezing the configuration for workload validation.
Measured probes cover seven MMA variants, ILP and chain-length sweeps,
scalar/SFU dependencies, shared memory, L2/DRAM pointer chasing, ordinary
global-load scaling, and ordinary `cp.async` issue/commit/wait behavior.
The 1200 MHz interconnect domain represents an effective data-path service
rate; it is not a measurement of the physical interconnect clock.

This model requires the optional SIN/RCP latency and blocked `cp.async` wait
release settings documented in the parent configuration guide. Their defaults
preserve existing configurations. L1, ldmatrix, barrier, queue-capacity, and
some instruction timing parameters retain inherited assumptions.

Use SM89-compiled kernels. TMA and WGMMA are unavailable on this GPU. The
port includes the BF16 scalar/packed conversion and RN FMA support required by
the captured workloads. Unsupported BF16 forms fail explicitly; this does not
establish complete BF16 or FP8 support.

The workspace calibration report, raw microbenchmark comparisons, and
same-kernel FP16 workload validation are under `tasks-3/calibration/`.
The original 36-case Task 2 library-kernel sweep is outside this validation.

## Optional prefill address mapping

`prefill-ipoly.config` is an opt-in overlay for the BF16 prefill investigation.
It selects the existing IPOLY partition mapping and preserves the task2 replay
condition with PTX register allocation disabled. The base configuration remains
available for the earlier workload calibration.

From a separate run directory, combine the base and overlay in this order:

```bash
cat "$GPGPUSIM_ROOT/configs/SM89_RTX4070_Laptop/gpgpusim.config" \
    "$GPGPUSIM_ROOT/configs/SM89_RTX4070_Laptop/prefill-ipoly.config" \
    > gpgpusim.config
```

Independent 3072-byte-stride `cp.async` probes expose artificial concentration
on two modeled L2 slices with consecutive indexing. IPOLY spreads those requests
over all 16 slices. This is an effective mapping choice; the physical AD106 hash
has not been reverse engineered. Other GPU configurations are unaffected.

In the historical experiment (source commit `291fbe1` plus local prerequisites),
the fixed DeepSeek gate/up GEMM improves from 1,290,183 to 377,537 cycles with
unchanged inputs, PTX, launch parameters, clocks, and output tolerances. The O
projection's error against the original read/write-eviction timing increases.
Read-only eviction yields substantially different native latencies, so the two
protocols are reported separately. This overlay is not a uniform accuracy
improvement. Frozen parameters, complete validation status, and the technical
report are in the workspace `advanced-task3/prefill-gemm/` directory.

## Port validation

The calibration and accuracy figures above are historical measurements, not
measurements of every later simulator version. This port adapts SIN/RCP timing
to the shared `instruction_timing_config` owner and retains default-zero
inheritance for other GPU models. The blocked-wait setting applies only when
a pending copy completes; immediately satisfied waits keep the common delay.

The standalone BF16 and strided-copy probes are available in
`tests/src/microbench/`. After building the simulator and sourcing this
checkout's `setup_environment`, run the
[compatibility checker](../../tests/scripts/check_sm89_compatibility.py) from
the repository root with a new output directory:

```bash
python3 tests/scripts/check_sm89_compatibility.py \
    --out /absolute/new/sm89-compatibility --threads 1
```

The checker compares BF16 outputs bit for bit against the native GPU and checks
strided copies under consecutive and IPOLY mapping. It requires an SM89 GPU and
CUDA 12.8, without model captures, weights, NumPy, or PyTorch. These probes cover
BF16 functionality and mapping behavior; they do not independently assert
SIN/RCP latency or blocked-wait release timing.

Detailed replay reports, source/library fingerprints, and historical datasets
are maintained in the external validation archive. Representative port checks
covered six capture classes under both mappings, plus FP16 GEMM/attention and
small vector-add and SM120 smoke checks. The full historical accuracy sweep was
not repeated for this port.

For the existing vector-add tutorial, run:

```bash
PERF_SIM_CONFIG=SM89_RTX4070_Laptop CUDA_ARCH=89 bash tutorials/vectorAdd/run.sh
```

The shared architecture manifests require SM90+ integration workloads. The
standalone checker builds the SM89 probes directly.
