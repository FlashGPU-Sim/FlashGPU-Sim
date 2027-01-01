#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../../.." && pwd)
out=${1:?usage: build_timing.sh NEW_OUTPUT_DIRECTORY}
[[ ! -e "$out" ]] || { echo "Output exists: $out" >&2; exit 1; }
mkdir -p "$out"
out=$(cd -- "$out" && pwd)
cuda=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.3}
mkdir "$out/source" "$out/objects" "$out/cubins" "$out/ptx"
cp "$root/tests/src/tcgen05/"{copy_test_ops.h,mma_a_test_format.h,mma_test_layout.h} "$out/source/"
cp "$root/tests/native/tcgen05_isa/"{copy_timing.cu,mma_timing.cu,build_timing.sh,collect_timing.py,collect_correctness.py,run_timing_sim.py} "$out/source/"
cp "$root/tests/native/tcgen05_isa/"{collect_timing.py,collect_correctness.py,timing_schema.json} "$out/"
git -C "$root" rev-parse HEAD > "$out/source-head.txt"
git -C "$root" diff HEAD --binary > "$out/source.patch"
for name in copy_timing mma_timing; do
  "$cuda/bin/nvcc" -std=c++17 -O3 -lineinfo -gencode arch=compute_100a,code=sm_100a \
    -gencode arch=compute_100a,code=compute_100a -c "$out/source/$name.cu" -o "$out/objects/$name.o" > "$out/$name-build.log" 2>&1
  c++ "$out/objects/$name.o" -pthread -L"$cuda/lib64" -lcudart_static -ldl -lrt -o "$out/$name"
  c++ "$out/objects/$name.o" -pthread -L"$cuda/lib64" -lcudart -ldl -lrt -o "$out/$name-sim"
  "$cuda/bin/cuobjdump" -sass "$out/$name" > "$out/$name.sass"
  "$cuda/bin/cuobjdump" -sass "$out/$name-sim" > "$out/$name-sim.sass"
  cmp "$out/$name.sass" "$out/$name-sim.sass"
  (cd "$out/cubins" && "$cuda/bin/cuobjdump" -xelf all "../$name") > "$out/$name-extract.txt"
  (cd "$out/ptx" && "$cuda/bin/cuobjdump" -xptx all "../$name") >> "$out/$name-extract.txt"
  "$out/$name" --list > "$out/$name-cases.csv"
done
"$cuda/bin/nvcc" --version > "$out/compiler.txt"
(cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
chmod -R a+rX "$out"
