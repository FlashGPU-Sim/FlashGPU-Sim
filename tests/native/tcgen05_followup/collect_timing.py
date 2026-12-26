#!/usr/bin/env python3
"""Collect corrected CP/SHIFT completion probes independently of ISA tests."""
import argparse
import os
from pathlib import Path
import re
import shutil
from collect_correctness import run, stamp, verify_package, write_json, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ncu", default="ncu")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    out = args.output.resolve()
    if out.is_relative_to(root):
        parser.error("Use a result directory outside the package")
    out.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("FLASHGPU_", "PTX_SIM_"))
           and k not in ("LD_PRELOAD", "LD_LIBRARY_PATH", "TCGEN05_PROBE_CASE")}
    report = dict(status="PREPARING", started=stamp(), cases=[],
                  scope="Corrected disjoint CP batches, local+peer join, serialized/bounded SHIFT; not r4 timing")
    target = out / "report.json"
    try:
        report["verified_files"] = verify_package(root, ("timing", "allocation_pressure"))
        report["plan"] = dict(timing_launches=20, samples_per_launch=2, repetitions=3,
                              lengths=[64, 256], ncu_full_timing_launches=10, allocation_launches=6)
        if args.plan_only:
            report["status"] = "PLAN_ONLY_NO_GPU_ACCESSED"
            return 0
        ncu = shutil.which(args.ncu)
        if not ncu:
            raise RuntimeError("NCU missing")
        for name, command in (("gpu-before", ["nvidia-smi", "-q"]), ("ncu-version", [ncu, "--version"])):
            result = run(command, out / (name + ".txt"), env, 30)
            if result["returncode"] != 0:
                raise RuntimeError(name + " query failed")
        report["status"] = "RUNNING"
        for index in range(20):
            work = out / f"timing-{index:02d}"
            work.mkdir()
            ce = dict(env, TCGEN05_PROBE_CASE=str(index))
            entry = dict(case=index, native=[])
            report["cases"].append(entry)
            for repetition in range(3):
                log = work / f"native-{repetition}.csv"
                result = run([str(root / "timing"), "1", "64"], log, ce, 180)
                rows = [list(map(int, line.split(','))) for line in log.read_text().splitlines()
                        if re.fullmatch(r'\d+(?:,\d+){9}', line)]
                result["samples"] = rows
                result["passed"] = (result["returncode"] == 0 and len(rows) == 2 and
                    {r[6] for r in rows} == {0, 1} and
                    all(r[-1] == 0 and r[8] > 0 and r[4] == (64 if index < 10 else 256) for r in rows))
                entry["native"].append(result)
                if not result["passed"]:
                    break
            if index >= 10 and all(r["passed"] for r in entry["native"]):
                entry["ncu"] = run([ncu, "--set", "full", "--clock-control", "base", "--cache-control", "all",
                    "--export", str(work / "full"), str(root / "timing"), "1", "64"], work / "ncu.log", ce, 900)
                profile = work / "full.ncu-rep"
                if entry["ncu"]["returncode"] == 0 and profile.is_file():
                    entry["ncu_sha256"] = digest(profile)
                    entry["csv_export"] = run([ncu, "--import", str(profile), "--page", "raw", "--csv"],
                                               work / "full.csv", env, 120)
            write_json(target, report)
            print(index, "native_pass=", all(r["passed"] for r in entry["native"]), flush=True)
        report["allocation"] = run([str(root / "allocation_pressure")], out / "allocation.csv", env, 180)
        if report["allocation"]["returncode"] == 0:
            report["allocation_ncu"] = run([ncu, "--set", "full", "--clock-control", "base", "--cache-control", "all",
                "--export", str(out / "allocation-full"), str(root / "allocation_pressure")],
                out / "allocation-ncu.log", env, 900)
            profile = out / "allocation-full.ncu-rep"
            if report["allocation_ncu"]["returncode"] == 0 and profile.is_file():
                report["allocation_csv"] = run([ncu, "--import", str(profile), "--page", "raw", "--csv"],
                    out / "allocation-full.csv", env, 120)
                report["allocation_ncu_sha256"] = digest(profile)
        run(["nvidia-smi", "-q"], out / "gpu-after.txt", env, 30)
        report["status"] = "COLLECTED_REVIEW_REQUIRED"
        return 0
    except (Exception, KeyboardInterrupt) as error:
        report.update(status="FAILED", error=repr(error))
        raise
    finally:
        report["finished"] = stamp()
        write_json(target, report)
        (out / "SHA256SUMS").write_text("".join(digest(f) + "  " + str(f.relative_to(out)) + "\n"
            for f in sorted(out.rglob("*")) if f.is_file() and f.name != "SHA256SUMS"))


if __name__ == "__main__":
    raise SystemExit(main())
