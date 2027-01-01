#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
out=${1:?usage: collect.sh OUTPUT_DIRECTORY}
mkdir -p "$out"
out=$(cd -- "$out" && pwd)
if [[ -e "$out/started.txt" ]]; then
  echo "Refusing to overwrite an existing collection: $out" >&2
  exit 1
fi
date -u +%FT%TZ > "$out/started.txt"
(cd "$here" && sha256sum -c SHA256SUMS) > "$out/package-verification.txt"
nvidia-smi -q > "$out/nvidia-smi-before.txt"
command -v ncu > "$out/ncu-path.txt"
ncu --version > "$out/ncu-version.txt"
# Prefer the native CUDA runtime linked into these binaries; never inherit
# a simulator LD_PRELOAD / library search path from a login environment.
unset LD_PRELOAD LD_LIBRARY_PATH PTX_SIM_USE_PTX_FILE FLASHGPU_TEST_LIBRARY_DIR
finish() {
  local status=$?
  trap - EXIT
  printf '%s\n' "$status" > "$out/exit-code.txt"
  nvidia-smi -q > "$out/nvidia-smi-after.txt" 2>&1 || true
  (cd "$out" && find . -type f ! -name RESULT_SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > RESULT_SHA256SUMS)
  exit "$status"
}
trap finish EXIT
# NCU failures must not hide a successful or failed native numerical result.
timeout 180 "$here/tcgen05_boundaries" --gtest_output="xml:$out/correctness.xml" > "$out/correctness.log" 2>&1
timeout 180 "$here/allocation_pressure" > "$out/allocation-timeline.csv" 2> "$out/allocation-errors.log"
timeout 1200 ncu --set full --clock-control base --force-overwrite \
  --export "$out/boundaries-full" "$here/tcgen05_boundaries" > "$out/ncu-boundaries.log" 2>&1
timeout 1200 ncu --set full --clock-control base --force-overwrite \
  --export "$out/allocation-full" "$here/allocation_pressure" > "$out/ncu-allocation.log" 2>&1
ncu --import "$out/boundaries-full.ncu-rep" --page raw --csv > "$out/boundaries-full.csv"
ncu --import "$out/allocation-full.ncu-rep" --page raw --csv > "$out/allocation-full.csv"
date -u +%FT%TZ > "$out/completed.txt"
