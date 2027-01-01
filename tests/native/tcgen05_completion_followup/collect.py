#!/usr/bin/env python3
"""Collect isolated native samples then NCU full; never change GPU clocks."""
import argparse
import json
import os
from pathlib import Path
import shutil
from collector_common import digest, run, stamp, verify_package, write_json
from schema import command, validate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--families", nargs="+", choices=("yield", "cp", "scale", "tmem"))
    p.add_argument("--ncu", default="ncu")
    p.add_argument("--repetitions", type=int, default=3)
    a = p.parse_args()
    if a.repetitions < 1: p.error("repetitions must be positive")
    root, out = Path(__file__).resolve().parent, a.output.resolve()
    if out.is_relative_to(root): p.error("Results must be outside immutable package")
    out.mkdir(parents=True, exist_ok=False)
    report = dict(status="PREPARING", started=stamp(), cases=[],
                  scope="Collection only; raw scale images are diagnostic. Timing accuracy requires cycle/slope analysis.")
    target = out / "report.json"
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("FLASHGPU_", "PTX_SIM_", "GPGPUSIM_", "TCGEN05_", "GTEST_"))
           and k not in ("LD_LIBRARY_PATH", "LD_PRELOAD", "CUDA_FORCE_PTX_JIT")}
    env.update(CUDA_DISABLE_PTX_JIT="1", CUDA_MODULE_LOADING="EAGER")
    try:
        plan = json.loads((root / "plan.json").read_text())
        required = {"plan.json", "provenance.json", "collect.py", "schema.py", "collector_common.py"}
        required |= {c["binary"] for c in plan}
        report["verified_files"] = len(verify_package(root, required))
        plan = [c for c in plan if not a.families or c["family"] in a.families]
        report["plan_sha256"] = digest(root / "plan.json")
        report["plan"] = dict(cases=len(plan), native_launches=len(plan) * a.repetitions,
                              ncu_full=sum(c["ncu"] for c in plan))
        if a.plan_only:
            report["status"] = "PLAN_ONLY_NO_GPU_ACCESSED"
            return 0
        ncu = shutil.which(a.ncu)
        if not ncu: raise RuntimeError("NCU not found")
        for name, cmd in (("gpu-before", ["nvidia-smi", "-q"]), ("ncu-version", [ncu, "--version"])):
            if run(cmd, out / (name + ".txt"), env, 30)["returncode"]:
                raise RuntimeError(name + " query failed")
        if "B200" not in (out / "gpu-before.txt").read_text():
            raise RuntimeError("This package requires B200; no B200 found")
        report["status"] = "RUNNING"
        for case in plan:
            work = out / case["id"]
            work.mkdir()
            entry = dict(id=case["id"], native=[])
            report["cases"].append(entry)
            for rep in range(a.repetitions):
                sample = work / f"native-{rep}"
                sample.mkdir(); (sample / "raw").mkdir()
                ce = dict(env, **case["env"], TCGEN05_RAW_DIR=str(sample / "raw"))
                cmd, _ = command(case, root, sample)
                result = run(cmd, sample / "run.log", ce, 180)
                result["validation"] = validate(case, sample / "run.log", sample)
                result["passed"] = result["returncode"] == 0 and result["validation"]["passed"]
                entry["native"].append(result)
                if not result["passed"]: break
            native_ok = len(entry["native"]) == a.repetitions and all(r["passed"] for r in entry["native"])
            profile_ok = not case["ncu"]
            if native_ok and case["ncu"]:
                sample = work / "ncu"
                sample.mkdir(); (sample / "raw").mkdir()
                ce = dict(env, **case["env"], TCGEN05_RAW_DIR=str(sample / "raw"))
                # NCU 2025.3.1 needs JIT for its profiling support on B200.
                # Disabling it makes kernel preparation fail even when the
                # same native cubin runs correctly without the profiler.
                ce.pop("CUDA_DISABLE_PTX_JIT", None)
                cmd, _ = command(case, root, sample)
                entry["ncu"] = run([ncu, "--set", "full", "--clock-control", "base", "--cache-control", "all",
                    "--export", str(sample / "full"), *cmd], sample / "run.log", ce, 900)
                profile = sample / "full.ncu-rep"
                entry["ncu"]["validation"] = validate(case, sample / "run.log", sample)
                if entry["ncu"]["returncode"] == 0 and profile.is_file() and entry["ncu"]["validation"]["passed"]:
                    entry["ncu_sha256"] = digest(profile)
                    entry["csv"] = run([ncu, "--import", str(profile), "--page", "raw", "--csv"], sample / "full.csv", env, 120)
                    profile_ok = entry["csv"]["returncode"] == 0
            entry["status"] = ("COLLECTED_REVIEW_REQUIRED" if native_ok and profile_ok else
                               "NATIVE_FAILED" if not native_ok else "PROFILE_INCOMPLETE")
            entry["diagnostic_only"] = case.get("diagnostic_only", False)
            write_json(target, report)
            print(case["id"], entry["status"], flush=True)
        report["gpu_after"] = run(["nvidia-smi", "-q"], out / "gpu-after.txt", env, 30)
        report["failures"] = [c["id"] for c in report["cases"] if c["status"] != "COLLECTED_REVIEW_REQUIRED"]
        report["status"] = "COMPLETE_WITH_FAILURES" if report["failures"] else "COLLECTED_REVIEW_REQUIRED"
        return int(bool(report["failures"]))
    except BaseException as e:
        report.update(status="FAILED", error=repr(e))
        raise
    finally:
        report["finished"] = stamp()
        write_json(target, report)
        (out / "SHA256SUMS").write_text("".join(digest(f) + "  " + str(f.relative_to(out)) + "\n"
            for f in sorted(out.rglob("*")) if f.is_file() and f.name != "SHA256SUMS"))


if __name__ == "__main__":
    raise SystemExit(main())
