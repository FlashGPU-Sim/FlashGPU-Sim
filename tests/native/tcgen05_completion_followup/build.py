#!/usr/bin/env python3
"""Assemble a new immutable native package; never rebuild on the rented GPU.

Run in the CUDA 13.3 CI image. Input packages are retained historical evidence,
not editable build directories. The generated TMEM fixture uses current ISA
forms already checked by the functional matrix, adding isolated timing only.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from generate_tmem import generate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--yield-package", required=True, type=Path)
    p.add_argument("--timing-package", required=True, type=Path)
    p.add_argument("--scale-package", required=True, type=Path)
    p.add_argument("--cuda", type=Path, default=Path("/usr/local/cuda-13.3"))
    p.add_argument("--gtest-include", default="/opt/googletest/include")
    a = p.parse_args()
    root = Path(__file__).resolve().parents[3]
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    src = out / "source"
    src.mkdir()
    for d in ("objects", "cubins", "ptx"):
        (out / d).mkdir()
    for f in Path(__file__).parent.glob("*"):
        if f.is_file(): shutil.copy2(f, src / f.name)
    for f in ("collect.py", "schema.py"):
        shutil.copy2(src / f, out / f)
    shutil.copy2(root / "tests/native/tcgen05_isa/collect_correctness.py", out / "collector_common.py")
    source_head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    (out / "source-head.txt").write_text(source_head + "\n")
    (out / "source.patch").write_bytes(subprocess.check_output(["git", "-C", str(root), "diff", "HEAD", "--binary"]))
    generate(src)
    shutil.copy2(src / "tmem-cases.json", out / "tmem-cases.json")
    # Preserve all original mapping data; only change partition tags and cases
    # in a new snapshot. This captures raw outputs, not a guessed GPU oracle.
    scale_source = a.scale_package / "source/mma_pair_compact_test.cu"
    code = scale_source.read_text().split("TEST(ScaleAddressMap,")[0]
    old = "const unsigned bit = Tag == 10 ? rank : Tag ? (logical_row >> (Tag-1)) & 1u : 0u;"
    assert code.count(old) == 1
    code = code.replace(old, "const unsigned bit = Tag == 10 ? rank : Tag == 11 ? (t >> 5) & 1u : Tag == 12 ? (t >> 6) & 1u : Tag == 13 ? t / 32 + rank * 4 : 0u;")
    code = code.replace("const unsigned sa = 0x7f7f7f7fu;", "const unsigned sa = 0x7f7f7f7fu + (Tag == 14 ? ((t >> 5) & 1u) : Tag == 15 ? ((t >> 6) & 1u) : 0u) * 0x01010101u;")
    code = code.replace("Peer CTAs own separate M/N partitions; SFB is replicated as a full-N image.", "Diagnostic only: independently tagged CTA and 32-row scale subpartitions.")
    scale_cases = []
    for m, n in ((128, 16), (128, 64), (128, 256), (256, 32)):
        for tag in (0, 10, 11, 12, 13, 14, 15):
            name = f"M{m}N{n}Tag{tag}"
            scale_cases.append("ScalePartitions." + name)
            code += f"\nTEST(ScalePartitions,{name}) {{ check_compact_pair<{m},{n},0,false,0,{tag}>(); }}\n"
    (src / "scale_partitions.cu").write_text(code)
    shutil.copy2(root / "tests/src/tcgen05/raw_dump.h", src / "raw_dump.h")
    (src / "scale-source-provenance.json").write_text(json.dumps(dict(
        source=str(scale_source), sha256=hashlib.sha256(scale_source.read_bytes()).hexdigest(),
        scope="Tag0/10 controls; Tag11/12 SFB partition bits; Tag13 combined partition+CTA; Tag14/15 SFA partition bits. Raw diagnostic only."), indent=2) + "\n")
    compiler = str(a.cuda / "bin/nvcc")
    def run(cmd, log):
        with (out / log).open("w") as f:
            subprocess.run(list(map(str, cmd)), check=True, stdout=f, stderr=subprocess.STDOUT)
    for name in ("tmem_timing", "scale_partitions"):
        run([compiler, "-std=c++17", "-O3", "-lineinfo", "--ptxas-options=-v",
             "-gencode", "arch=compute_100a,code=sm_100a", "-gencode", "arch=compute_100a,code=compute_100a",
             "-I" + a.gtest_include, "-c", src / (name + ".cu"), "-o", out / "objects" / (name + ".o")], name + "-build.log")
        objects = [out / "objects" / (name + ".o")]
        if name == "scale_partitions": objects += [root / "tests/build/obj/gtest_main.a"]
        for suffix, lib in (("", "cudart_static"), ("-sim", "cudart")):
            run(["c++", *objects, "-pthread", "-L" + str(a.cuda / "lib64"), "-l" + lib, "-ldl", "-lrt",
                 "-o", out / (name + suffix)], name + suffix + "-link.log")
    for variant in ("original", "noyield"):
        for suffix in ("", "-sim"):
            shutil.copy2(a.yield_package / variant / ("timing" + suffix), out / ("yield_" + variant + suffix))
    shutil.copy2(a.yield_package / "ablation-manifest.json", out / "yield-ablation-manifest.json")
    shutil.copytree(a.yield_package / "source", src / "yield")
    shutil.copy2(a.yield_package / "patch_yield.py", src / "yield/patch_yield.py")
    for suffix in ("", "-sim"):
        shutil.copy2(a.timing_package / ("copy_timing" + suffix), out / ("copy_timing" + suffix))
    shutil.copytree(a.timing_package / "source", src / "prior-timing")
    binaries = ("yield_original", "yield_noyield", "copy_timing", "tmem_timing", "scale_partitions")
    provenance = {}
    for name in binaries:
        for suffix in ("", "-sim"):
            run([a.cuda / "bin/cuobjdump", "-sass", out / (name + suffix)], name + suffix + ".sass")
        assert (out / (name + ".sass")).read_bytes() == (out / (name + "-sim.sass")).read_bytes(), name
        for directory, switch in (("cubins", "-xelf"), ("ptx", "-xptx")):
            # Namespaces prevent identically named timing.cu images colliding.
            dest = out / directory / name
            dest.mkdir()
            subprocess.run([str(a.cuda / "bin/cuobjdump"), switch, "all", str(out / name)], cwd=dest, check=True,
                           stdout=subprocess.DEVNULL)
        provenance[name] = {s or "native": hashlib.sha256((out / (name + s)).read_bytes()).hexdigest() for s in ("", "-sim")}
    run([compiler, "--version"], "compiler.txt")
    # Each launch is isolated. Repeated native samples are separate from NCU.
    plan = []
    for variant in ("original", "noyield"):
        for index in range(20):
            plan.append(dict(id=f"yield-{variant}-{index:02}", family="yield", binary="yield_" + variant,
                args=["1", "64"], env={"TCGEN05_PROBE_CASE": str(index)}, schema="yield", case=index,
                iterations=64 if index < 10 else 256, samples=2, ncu=index >= 10, frontends=["sass-timing"] if variant == "noyield" else ["ptx", "sass-timing"]))
    for row in csv.DictReader((a.timing_package / "copy_timing-cases.csv").open()):
        r = {k: int(v) for k, v in row.items()}
        if r["control"] or r["shape"] == 2 or (r["shape"] in (0, 1) and r["bits"] == 8):
            plan.append(dict(id=f"cp-{r['case']:03}", family="cp", binary="copy_timing", args=["1", "64"],
                env={"TCGEN05_PROBE_CASE": str(r["case"])}, schema="cp", case=r["case"], iterations=r["iterations"],
                samples=r["group"], ncu=r["iterations"] == 256, frontends=["ptx", "sass-timing"], dimensions=r))
    for name in scale_cases:
        plan.append(dict(id="scale-" + name.split(".")[1], family="scale", binary="scale_partitions",
            args=["--gtest_filter=" + name], env={}, schema="raw", test=name, ncu=True, frontends=["ptx", "sass-timing"],
            diagnostic_only=True))
    for case in json.loads((out / "tmem-cases.json").read_text()):
        for n in (64, 256):
            plan.append(dict(id=f"tmem-{case['case']:03}-{n}", family="tmem", binary="tmem_timing",
                args=[str(case["case"]), str(n)], env={}, schema="tmem", case=case["case"], iterations=n,
                samples=case["warps"], ncu=n == 256, frontends=["ptx", "sass-timing"], dimensions=case))
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (out / "provenance.json").write_text(json.dumps(dict(source_head=source_head, binaries=provenance,
        native_measured=False, note="Same native/replay SASS. YIELD NOP image must never be replayed through embedded PTX."), indent=2) + "\n")
    shutil.copy2(src / "README.md", out / "README.md")
    def seal():
        (out / "SHA256SUMS").write_text("".join(hashlib.sha256(f.read_bytes()).hexdigest() + "  " + str(f.relative_to(out)) + "\n"
            for f in sorted(out.rglob("*")) if f.is_file() and f.name != "SHA256SUMS"))
    seal()
    try:
        subprocess.run([sys.executable, str(src / "audit.py"), str(out), str(out / "work-audit.json")], check=True)
    except subprocess.CalledProcessError:
        # A partial build must not pass the native collector's package gate.
        (out / "SHA256SUMS").rename(out / "BUILD-FAILED-SHA256SUMS")
        raise
    seal()
    print(json.dumps(dict(directory=str(out), cases=len(plan), ncu_full=sum(c["ncu"] for c in plan))))


if __name__ == "__main__":
    main()
