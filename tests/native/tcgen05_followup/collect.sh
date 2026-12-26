#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
out=${1:?usage: collect.sh NEW_RESULT_DIRECTORY}
if [[ -e "$out" ]]; then echo "Refusing to overwrite $out" >&2; exit 1; fi
mkdir -p "$out"
out=$(cd -- "$out" && pwd)
unset LD_PRELOAD LD_LIBRARY_PATH PTX_SIM_USE_PTX_FILE FLASHGPU_TEST_LIBRARY_DIR
ncu=${NCU:-$(command -v ncu || true)}
if [[ -z "$ncu" && -x /usr/local/cuda/bin/ncu ]]; then ncu=/usr/local/cuda/bin/ncu; fi
[[ -x "$ncu" ]] || { echo "NCU executable missing" >&2; exit 1; }
(cd "$here" && sha256sum -c SHA256SUMS) > "$out/package-verification.txt"
finish() {
  local status=$?
  trap - EXIT
  printf '%s\n' "$status" > "$out/exit-code.txt"
  nvidia-smi -q > "$out/gpu-after.txt" 2>&1 || true
  (cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
  exit "$status"
}
trap finish EXIT
date -u +%FT%TZ > "$out/started.txt"
nvidia-smi -q > "$out/gpu-before.txt"
"$ncu" --version > "$out/ncu-version.txt"
mkdir "$out/raw"
TCGEN05_RAW_DIR="$out/raw" timeout 180 "$here/correctness" --gtest_output="xml:$out/correctness.xml" > "$out/correctness.log" 2>&1
timeout 240 "$here/timing" 3 64 > "$out/timing.csv" 2> "$out/timing-errors.log"
# Allocation pressure is retained as a separate experiment, never folded into
# an intrinsic instruction-latency estimate.
timeout 180 "$here/allocation_pressure" > "$out/allocation.csv" 2> "$out/allocation-errors.log"
for name in correctness timing; do
  args=()
  if [[ "$name" == timing ]]; then args=(1 64); fi
  timeout 1800 "$ncu" --set full --clock-control base --export "$out/$name-full" \
    "$here/$name" "${args[@]}" > "$out/ncu-$name.log" 2>&1
  "$ncu" --import "$out/$name-full.ncu-rep" --page raw --csv > "$out/$name-full.csv"
done
date -u +%FT%TZ > "$out/completed.txt"
