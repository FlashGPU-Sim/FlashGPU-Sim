#!/usr/bin/env bash
# Run with CUDA 13.3 and GoogleTest headers/libraries (the pinned CI image works).
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../../.." && pwd)
out=${1:?usage: build.sh NEW_OUTPUT_DIRECTORY}
if [[ -e "$out" ]]; then echo "Output already exists: $out" >&2; exit 1; fi
mkdir -p "$out"
out=$(cd -- "$out" && pwd)
cuda=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.3}
gtest_include=${GTEST_INCLUDE:-/opt/googletest/include}
gtest_main=${GTEST_MAIN:-$root/tests/build/obj/gtest_main.a}
flags=(-std=c++17 -O3 -lineinfo -gencode arch=compute_100a,code=sm_100a -gencode arch=compute_100a,code=compute_100a)
mkdir "$out/source" "$out/objects" "$out/cubins" "$out/ptx"
cp "$root/tests/native/tcgen05_followup/"{timing.cu,collect.sh,README.md} "$out/source/"
cp "$root/tests/native/tcgen05_followup/collect.sh" "$out/collect.sh"
cp "$root/tests/native/tcgen05_followup/collect_timing.py" "$out/"
cp "$root/tests/native/tcgen05_isa/collect_correctness.py" "$out/"
cp "$root/tests/native/tcgen05_boundaries/allocation_pressure.cu" "$out/source/"
for name in tmem_shift_commit_test tmem_fence_handoff_test tmem_allocation_test; do
  cp "$root/tests/src/tcgen05/$name.cu" "$out/source/"
  "$cuda/bin/nvcc" "${flags[@]}" -I"$gtest_include" -c "$out/source/$name.cu" -o "$out/objects/$name.o"
done
c++ "$out/objects/"tmem*.o "$gtest_main" -pthread -L"$cuda/lib64" -lcudart_static -ldl -lrt -o "$out/correctness"
c++ "$out/objects/"tmem*.o "$gtest_main" -pthread -L"$cuda/lib64" -lcudart -ldl -lrt -o "$out/correctness-sim"
for name in timing allocation_pressure; do
  "$cuda/bin/nvcc" "${flags[@]}" -c "$out/source/$name.cu" -o "$out/objects/$name.o"
  c++ "$out/objects/$name.o" -pthread -L"$cuda/lib64" -lcudart_static -ldl -lrt -o "$out/$name"
  c++ "$out/objects/$name.o" -pthread -L"$cuda/lib64" -lcudart -ldl -lrt -o "$out/$name-sim"
done
for name in correctness timing allocation_pressure; do
  (cd "$out/cubins" && "$cuda/bin/cuobjdump" -xelf all "../$name") > "$out/$name-extract.txt"
  (cd "$out/ptx" && "$cuda/bin/cuobjdump" -xptx all "../$name") >> "$out/$name-extract.txt"
  "$cuda/bin/cuobjdump" -sass "$out/$name" > "$out/$name.sass"
  "$cuda/bin/cuobjdump" -sass "$out/$name-sim" > "$out/$name-sim.sass"
  cmp "$out/$name.sass" "$out/$name-sim.sass"
done
"$out/timing" --help > "$out/timing-help.txt"
"$out/allocation_pressure" --help > "$out/allocation-help.txt"
"$out/correctness" --gtest_list_tests > "$out/test-list.txt"
git -C "$root" rev-parse HEAD > "$out/source-head.txt"
git -C "$root" diff --binary > "$out/source.patch"
"$cuda/bin/nvcc" --version > "$out/compiler.txt"
(cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
chmod -R a+rX "$out"
