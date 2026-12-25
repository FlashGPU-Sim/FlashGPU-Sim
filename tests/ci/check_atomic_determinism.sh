#!/usr/bin/env bash
# Called after the simulator environment has been set up by run_ci_tests.sh.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
results="$root/tests/logs/ci/atomic-determinism"
mkdir -p "$results"
"$CUDA_INSTALL_PATH/bin/nvcc" -O3 -std=c++17 -arch=sm_90a -cudart shared \
  "$root/tests/src/microbench/atomic/atomic_ticket_order.cu" \
  -o "$results/atomic_ticket_order"

for frontend in ptx sass; do
  logs=()
  for threads in 1 2 4 8 4; do
    run="$results/$frontend-${threads}t-${#logs[@]}"
    mkdir -p "$run"
    (
      unset FLASHGPU_SASS_AUTO FLASHGPU_SASS_BINARY FLASHGPU_SASS_TIMING
      if [[ "$frontend" == sass ]]; then
        cp "$root"/configs/SM90_H100_SASS_FRONTEND/* "$run/"
        export FLASHGPU_SASS_AUTO=1 FLASHGPU_SASS_TIMING=1
        export FLASHGPU_SASS_BINARY="$results/atomic_ticket_order"
        export FLASHGPU_SASS_ARCH=sm90
        export FLASHGPU_SASS_PYTHON="$(command -v python3)"
        export FLASHGPU_SASS_NVDISASM="$CUDA_INSTALL_PATH/bin/nvdisasm"
        export FLASHGPU_SASS_CUOBJDUMP="$CUDA_INSTALL_PATH/bin/cuobjdump"
        export FLASHGPU_SASS_DECODE_TOOL="$root/src/gpgpu-sim/flash/sass/tools/dump_kernel_sassir.py"
      else
        cp "$root"/configs/SM90_H100/* "$run/"
      fi
      cd "$run"
      OMP_NUM_THREADS="$threads" timeout 240 "$results/atomic_ticket_order"
    ) > "$run/run.log" 2>&1
    logs+=("$run/run.log")
  done
  python3 "$root/tests/scripts/check_atomic_ticket_determinism.py" "${logs[@]}"
done
