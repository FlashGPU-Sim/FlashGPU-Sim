#!/usr/bin/env python3
"""Replay the frozen package, four independent jobs with four threads each."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", required=True, type=Path)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--runtime", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--families", nargs="+")
    p.add_argument("--tmem-modes", nargs="+", type=int, choices=(0, 1, 2))
    p.add_argument("--case-ids", nargs="+", help="Select archived plan IDs without modifying the immutable package")
    p.add_argument("--frontends", nargs="+", default=["ptx", "sass-timing"])
    p.add_argument("--limit", type=int)
    p.add_argument("--full-counts", action="store_true", help="Use the native 64/256 counts for cycle comparison")
    p.add_argument("--config-overrides", type=Path, help="Archive and append an explicit experimental config; never modify the binary package")
    p.add_argument("--config-source", type=Path, help="Explicit frozen base configuration, for packages without replay-config")
    a = p.parse_args()
    if not 1 <= a.workers <= 4: p.error("workers must be 1..4")
    package, root, runtime, out = [x.resolve() for x in (a.package, a.root, a.runtime, a.output)]
    sys.path.insert(0, str(package))
    from collector_common import digest, run, stamp, verify_package, write_json
    from schema import command, validate
    verify_package(package, ("plan.json", "provenance.json"))
    plan = json.loads((package / "plan.json").read_text())
    # The same TMEM specialization at 64/256 is one device-image smoke gate.
    plan = [c for c in plan if (not a.families or c["family"] in a.families)
            and (a.full_counts or not c.get("smoke_skip", False))
            and (not a.case_ids or c["id"] in a.case_ids)
            and (not a.tmem_modes or c["family"] != "tmem" or c["dimensions"]["mode"] in a.tmem_modes)
            and (a.full_counts or c["family"] != "tmem" or c["iterations"] == 256)]
    jobs = [(c, f) for c in plan for f in a.frontends if f in c["frontends"]]
    if a.limit is not None: jobs = jobs[:a.limit]
    if not jobs: p.error("empty replay selection")
    out.mkdir(parents=True, exist_ok=False)
    library = runtime / "libcudart.so"
    aliases = out / "runtime"
    aliases.mkdir()
    for name in ("libcuda.so", "libcuda.so.1", "libcudart.so", "libcudart.so.13"):
        (aliases / name).symlink_to(library)
    # Freeze the decoder and base config, not paths into a changing worktree.
    decoder = out / "decoder"
    decoder_source = package / "replay-decoder"
    if not decoder_source.is_dir():
        decoder_source = root / "src/gpgpu-sim/flash/sass/tools"
    shutil.copytree(decoder_source, decoder,
                    ignore=shutil.ignore_patterns("__pycache__"))
    config = out / "config"
    config_source = a.config_source.resolve() if a.config_source else package / "replay-config"
    if a.config_source and not config_source.is_dir():
        p.error("--config-source must be an existing directory")
    if not config_source.is_dir():
        config_source = root / "configs/SM100_B200"
    shutil.copytree(config_source, config)
    overrides = a.config_overrides.read_text() if a.config_overrides else ""
    if overrides:
        (out / "config-overrides.config").write_text(overrides)
    report = dict(status="RUNNING", started=stamp(), planned=len(jobs), workers=a.workers,
                  threads_per_job=4, runtime_sha256=digest(library), runtime=str(library),
                  package_manifest_sha256=digest(package / "SHA256SUMS"), runs=[],
                  full_counts=a.full_counts,
                  scope=("Native-count timing replay; scale remains diagnostic." if a.full_counts else
                         "Reduced-iteration functional smoke, not native timing calibration. Scale is raw diagnostic."))
    write_json(out / "report.json", report)
    cuda = Path(os.environ.get("CUDA_INSTALL_PATH", "/usr/local/cuda-13.3"))
    def execute(job):
        case, frontend = job
        work = out / (case["id"] + "-" + frontend)
        shutil.copytree(config, work)
        (work / "raw").mkdir()
        cfg = work / "gpgpusim.config"
        with cfg.open("a") as stream:
            stream.write("\n" + overrides + "\n")
            stream.write("\n-gpgpu_n_clusters 2\n-gpgpu_n_cores_per_cluster 4\n-gpgpu_dsm_enable 1\n"
                         "-gpgpu_ptx_reorder 0\n-gpgpu_ptx_reorder_sass_guided 0\n"
                         "-gpgpu_max_cycle 3000000\n-gpgpu_execution_frontend " + frontend + "\n")
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("FLASHGPU_", "PTX_SIM_", "GPGPUSIM_", "TCGEN05_", "GTEST_"))
               and k not in ("LD_PRELOAD", "LD_LIBRARY_PATH", "CUDA_FORCE_PTX_JIT", "CUDA_DISABLE_PTX_JIT")}
        env.update(case["env"])
        env.update(CUDA_INSTALL_PATH=str(cuda), OMP_NUM_THREADS="4", TCGEN05_RAW_DIR=str(work / "raw"))
        cmd, iterations = command(case, package, work, smoke=True)
        if a.full_counts and case["schema"] != "raw":
            cmd = [cmd[0], *case["args"]]
            iterations = case["iterations"]
        binary = Path(cmd[0])
        if frontend == "ptx":
            with (work / "extract.log").open("w") as f:
                subprocess.run([str(cuda / "bin/cuobjdump"), "-xptx", "all", str(binary)], cwd=work,
                               check=True, stdout=f, stderr=subprocess.STDOUT)
            env["PTX_SIM_USE_PTX_FILE"] = "1"
        else:
            env.update(FLASHGPU_SASS_AUTO="1", FLASHGPU_SASS_TIMING="1", FLASHGPU_SASS_ARCH="sm100",
                       FLASHGPU_SASS_BINARY=str(binary), FLASHGPU_SASS_PYTHON=shutil.which("python3"),
                       FLASHGPU_SASS_NVDISASM=str(cuda / "bin/nvdisasm"),
                       FLASHGPU_SASS_CUOBJDUMP=str(cuda / "bin/cuobjdump"),
                       FLASHGPU_SASS_DECODE_TOOL=str(decoder / "dump_kernel_sassir.py"))
        shell = ["bash", "-c", 'set -e; ulimit -c 0; cd "$1"; source setup_environment release >/dev/null; '
                 'cd "$2"; export LD_LIBRARY_PATH="$3:$LD_LIBRARY_PATH"; shift 3; exec "$@"',
                 "sim", str(root), str(work), str(aliases), *cmd]
        recorded_env = {k: v for k, v in env.items() if k.startswith(("FLASHGPU_", "PTX_SIM_", "TCGEN05_"))
                        or k in ("CUDA_INSTALL_PATH", "OMP_NUM_THREADS")}
        write_json(work / "command.json", dict(command=shell, env=recorded_env, config_sha256=digest(cfg),
                                                binary_sha256=digest(binary)))
        result = run(shell, work / "sim.log", env, 600)
        check = validate(case, work / "sim.log", work, iterations)
        text = (work / "sim.log").read_text(errors="replace")
        mode = ("mode=execution-driven SASS timing simulation" in text if frontend == "sass-timing" else
                "GPGPU-Sim PTX: Parsing" in text)
        cycles = re.findall(r"^gpu_sim_cycle\s*=\s*(\d+)", text, re.M)
        result.update(id=case["id"], frontend=frontend, validation=check, cycles=cycles,
                      passed=result["returncode"] == 0 and mode and len(cycles) == 1 and check["passed"])
        write_json(work / "result.json", result)
        return result
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = {pool.submit(execute, job): job for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            try:
                result = future.result()
            except Exception as e:
                c, f = futures[future]
                result = dict(id=c["id"], frontend=f, passed=False, error=repr(e))
            report["runs"].append(result)
            write_json(out / "report.json", report)
            print(len(report["runs"]), "/", len(jobs), result["id"], result["frontend"], result["passed"], flush=True)
    report["runtime_unchanged"] = digest(library) == report["runtime_sha256"]
    report["status"] = "PASS_LOCAL_SMOKE" if report["runtime_unchanged"] and all(r["passed"] for r in report["runs"]) else "FAIL"
    report["finished"] = stamp()
    write_json(out / "report.json", report)
    return int(report["status"] == "FAIL")


if __name__ == "__main__":
    raise SystemExit(main())
