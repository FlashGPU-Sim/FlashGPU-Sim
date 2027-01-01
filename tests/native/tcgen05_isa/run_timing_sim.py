#!/usr/bin/env python3
"""Replay packaged timing device code with bounded functional smoke counts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from collect_timing import cases, records
from collect_correctness import verify_package, write_json


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--package", required=True, type=Path)
    p.add_argument("--runtime", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--binary", choices=("copy_timing", "mma_timing"), required=True)
    p.add_argument("--frontends", nargs="+", default=["ptx", "sass-timing"])
    p.add_argument("--short-iterations", type=int, default=2)
    p.add_argument("--case", type=int)
    args = p.parse_args()
    root, package, runtime, out = [x.resolve() for x in
                                 (args.root, args.package, args.runtime, args.output)]
    if args.short_iterations < 1 or args.short_iterations > 1024:
        p.error("Iteration count outside [1,1024]")
    if any(f not in ("ptx", "sass-timing") for f in args.frontends):
        p.error("Unknown frontend")
    verify_package(package, (args.binary, args.binary + "-sim", args.binary + "-cases.csv"))
    planned = [row for name, row in cases(package)
               if name == args.binary and (args.case is None or int(row["case"]) == args.case)]
    if not planned:
        p.error("No cases selected")
    out.mkdir(parents=True, exist_ok=False)
    binary = package / (args.binary + "-sim")
    library = runtime / "libcudart.so"
    report = dict(status="RUNNING", binary=str(binary), binary_sha256=sha(binary),
                  runtime_sha256=sha(library), runtime=str(library), runs={},
                  short_iterations=args.short_iterations,
                  scope="Same device objects; reduced iteration functional smoke unless short_iterations=64")
    cuda = Path("/usr/local/cuda-13.3")
    for frontend in args.frontends:
        work = out / frontend
        work.mkdir()
        for f in (root / "configs/SM100_B200").iterdir():
            if f.suffix in (".config", ".icnt", ".rules") and f.is_file():
                shutil.copy2(f, work / f.name)
        config = work / "gpgpusim.config"
        config.write_text(config.read_text() + "\n-gpgpu_n_clusters 2\n-gpgpu_n_cores_per_cluster 4\n"
            "-gpgpu_dsm_enable 1\n-gpgpu_ptx_reorder 0\n-gpgpu_ptx_reorder_sass_guided 0\n"
            "-gpgpu_execution_frontend " + frontend + "\n-gpgpu_max_cycle 3000000\n")
        aliases = work / "runtime"
        aliases.mkdir()
        for name in ("libcudart.so", "libcudart.so.13", "libcuda.so", "libcuda.so.1"):
            (aliases / name).symlink_to(library)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("FLASHGPU_", "PTX_SIM_", "GPGPUSIM_"))
               and k not in ("LD_PRELOAD", "TCGEN05_PROBE_CASE")}
        env.update(CUDA_INSTALL_PATH=str(cuda), OMP_NUM_THREADS="4", FLASHGPU_TEST_LIBRARY_DIR=str(aliases))
        if args.case is not None:
            env["TCGEN05_PROBE_CASE"] = str(args.case)
        if frontend == "ptx":
            subprocess.run([cuda / "bin/cuobjdump", "-xptx", "all", binary], cwd=work,
                           check=True, stdout=subprocess.DEVNULL)
            env["PTX_SIM_USE_PTX_FILE"] = "1"
        else:
            env.update(FLASHGPU_SASS_AUTO="1", FLASHGPU_SASS_TIMING="1", FLASHGPU_SASS_ARCH="sm100",
                FLASHGPU_SASS_BINARY=str(binary), FLASHGPU_SASS_PYTHON=shutil.which("python3"),
                FLASHGPU_SASS_NVDISASM=str(cuda / "bin/nvdisasm"), FLASHGPU_SASS_CUOBJDUMP=str(cuda / "bin/cuobjdump"),
                FLASHGPU_SASS_DECODE_TOOL=str(runtime / "decoder/dump_kernel_sassir.py"))
        command = ["bash", "-c", 'set -e; ulimit -c 0; cd "$1"; source setup_environment release >/dev/null; '
            'cd "$2"; export LD_LIBRARY_PATH="$FLASHGPU_TEST_LIBRARY_DIR:$LD_LIBRARY_PATH"; '
            'shift 2; exec timeout 3600 "$@"', "sim", str(root), str(work), str(binary), "1", str(args.short_iterations)]
        (work / "command.json").write_text(json.dumps(command, indent=2))
        log = work / "sim.log"
        start = time.monotonic()
        with log.open("w") as stream:
            rc = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
        samples = records(log, args.binary)
        expected = sum(int(row.get("group", 1)) for row in planned)
        cases_seen = {s["case"] for s in samples}
        text = log.read_text(errors="replace")
        mode = ("mode=execution-driven SASS timing simulation" in text if frontend == "sass-timing"
                else "GPGPU-Sim PTX: Parsing" in text)
        passed = (rc == 0 and mode and len(samples) == expected and
            cases_seen == {int(row["case"]) for row in planned} and all(s["errors"] == 0 for s in samples)
            and len(re.findall(r"^gpu_sim_cycle\s*=", text, re.M)) == len(planned)
            and sha(binary) == report["binary_sha256"] and sha(library) == report["runtime_sha256"])
        report["runs"][frontend] = dict(passed=passed, returncode=rc, samples=samples,
            wall_seconds=time.monotonic()-start, config_sha256=sha(config), log=str(log))
        write_json(out / "report.json", report)
    report["status"] = "PASS" if all(x["passed"] for x in report["runs"].values()) else "FAIL"
    write_json(out / "report.json", report)
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
