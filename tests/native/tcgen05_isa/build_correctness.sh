#!/usr/bin/env bash
# Build the runnable correctness matrix locally; no GPU is needed.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../../.." && pwd)
out=${1:?usage: build_correctness.sh NEW_OUTPUT_DIRECTORY}
if [[ -e "$out" ]]; then echo "Output already exists: $out" >&2; exit 1; fi
mkdir -p "$out"
out=$(cd -- "$out" && pwd)
cuda=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.3}
gtest_include=${GTEST_INCLUDE:-/opt/googletest/include}
gtest_main=${GTEST_MAIN:-$root/tests/build/obj/gtest_main.a}
flags=(-std=c++17 -O2 -lineinfo -gencode arch=compute_100a,code=sm_100a -gencode arch=compute_100a,code=compute_100a)
mkdir "$out/source" "$out/objects" "$out/cubins" "$out/ptx"
python3 "$root/tests/scripts/generate_tmem_vectors.py" --check
cp "$root/tests/scripts/generate_tmem_vectors.py" "$out/source/"
cp "$root/tests/src/tcgen05/"*.h "$out/source/"
cp "$root/tests/arch/sm100.toml" "$out/source/"
cp "$root/tests/native/tcgen05_isa/"{build_correctness.sh,collect_correctness.py,README.md} "$out/source/"
cp "$root/tests/native/tcgen05_isa/collect_correctness.py" "$out/collect_correctness.py"
# Keep the native matrix synchronized with the actual architecture manifest.
python3 - "$out/source/sm100.toml" > "$out/source-list.txt" <<'PY'
import re, sys
from pathlib import Path
for name in re.findall(r'^\s*"(tcgen05/[^"\n]+\.cu)",?\s*$', Path(sys.argv[1]).read_text(), re.M):
    print(name)
PY
[[ -s "$out/source-list.txt" ]]
while IFS= read -r source; do
  cp "$root/tests/src/$source" "$out/source/"
done < "$out/source-list.txt"
# Snapshot every source before compilation; subsequent worktree edits must not
# change the tail of a package while earlier translation units are building.
git -C "$root" rev-parse HEAD > "$out/source-head.txt"
git -C "$root" diff HEAD --binary > "$out/source.patch"
while IFS= read -r source; do
  name=$(basename "$source" .cu)
  "$cuda/bin/nvcc" "${flags[@]}" -I"$gtest_include" -c "$out/source/$name.cu" -o "$out/objects/$name.o"
done < "$out/source-list.txt"
c++ "$out/objects/"*.o "$gtest_main" -pthread -L"$cuda/lib64" -lcudart_static -ldl -lrt -o "$out/correctness"
c++ "$out/objects/"*.o "$gtest_main" -pthread -L"$cuda/lib64" -lcudart -ldl -lrt -o "$out/correctness-sim"
for name in correctness correctness-sim; do
  "$cuda/bin/cuobjdump" -sass "$out/$name" > "$out/$name.sass"
done
cmp "$out/correctness.sass" "$out/correctness-sim.sass"
(cd "$out/cubins" && "$cuda/bin/cuobjdump" -xelf all ../correctness) > "$out/extract.txt"
(cd "$out/ptx" && "$cuda/bin/cuobjdump" -xptx all ../correctness) >> "$out/extract.txt"
"$out/correctness" --gtest_list_tests > "$out/test-list.txt"
"$cuda/bin/nvcc" --version > "$out/compiler.txt"
printf '%s\n' 'CORRECTNESS_ONLY: timing/competition bundle and exact-image simulator validation still required' > "$out/SCOPE.txt"
(cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
chmod -R a+rX "$out"
