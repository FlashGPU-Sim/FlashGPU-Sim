#!/usr/bin/env python3
"""Collect per-case clocks and NCU full without modifying application clocks."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import re
from collect_correctness import run, stamp, verify_package, write_json, digest


def cases(root):
    return [(name, row) for name in ("copy_timing", "mma_timing")
            for row in csv.DictReader((root / (name + "-cases.csv")).read_text().splitlines())]


def records(log, name):
    header = ("case,shape,bits,group,depth,control,iterations,rep,rank,sm,cycles,errors,first"
              if name == "copy_timing" else
              "case,kind,tmem_a,sparse,mode,serial,iterations,rep,sm,cycles,first_cycles,errors,first")
    lines = [line for line in log.read_text().splitlines()
             if len(line.split(",")) == len(header.split(",")) and
             all(field.isdigit() for field in line.split(","))]
    return [{k: int(v) for k, v in row.items()}
            for row in csv.DictReader([header, *lines])]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--ncu", default="ncu")
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--select", default=".*", help="Regex on binary:case; retry into a new result directory")
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    out = args.output.resolve()
    if out.is_relative_to(root) or args.repetitions < 1:
        p.error("Use an external result directory and a positive repeat count")
    out.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items()
           if k not in {"LD_LIBRARY_PATH", "LD_PRELOAD", "TCGEN05_PROBE_CASE"}
           and not k.startswith(("FLASHGPU_", "PTX_SIM_"))}
    report = dict(status="PREPARING", started=stamp(), package=str(root), cases=[])
    target = out / "report.json"
    try:
        report["verified_files"] = verify_package(root, ("copy_timing", "mma_timing",
            "copy_timing-cases.csv", "mma_timing-cases.csv"))
        pattern = re.compile(args.select)
        rows = [(name, row) for name, row in cases(root)
                if pattern.search(name + ":" + row["case"])]
        if not rows:
            raise RuntimeError("Empty timing selection")
        report["plan"] = rows
        if args.plan_only:
            report["status"] = "PLAN_ONLY_NO_GPU_ACCESSED"
            return 0
        ncu = shutil.which(args.ncu)
        if not ncu:
            raise RuntimeError("NCU not available")
        report["gpu_before"] = run(["nvidia-smi", "-q"], out / "gpu-before.txt", env, 30)
        report["ncu_version"] = run([ncu, "--version"], out / "ncu-version.txt", env, 30)
        if any(report[key]["returncode"] != 0 for key in ("gpu_before", "ncu_version")):
            raise RuntimeError("GPU/profiler inventory failed")
        report["status"] = "RUNNING"
        for name, row in rows:
            work = out / (name + "-" + row["case"])
            work.mkdir()
            ce = dict(env, TCGEN05_PROBE_CASE=row["case"])
            entry = dict(binary=name, case=row, native=[])
            report["cases"].append(entry)
            expected = int(row.get("group", 1))
            for repetition in range(args.repetitions):
                log = work / f"native-{repetition}.csv"
                result = run([str(root / name), "1", "64"], log, ce, 180)
                values = records(log, name)
                result["samples"] = values
                result["passed"] = (result["returncode"] == 0 and len(values) == expected
                    and all(v["errors"] == 0 and v["case"] == int(row["case"])
                            and v["iterations"] == int(row["iterations"]) and v["cycles"] > 0 for v in values)
                    and (name != "copy_timing" or {v["rank"] for v in values} == set(range(expected))))
                entry["native"].append(result)
                if not result["passed"]:
                    break
            # Short and long runs use the same compiled kernel. Collect both
            # clock slopes, but full profiler replay only for the long run.
            if int(row["iterations"]) == 256 and all(x["passed"] for x in entry["native"]):
                profile = work / "full"
                entry["ncu"] = run([ncu, "--set", "full", "--clock-control", "base",
                    "--cache-control", "all", "--export", str(profile), str(root / name), "1", "64"],
                    work / "ncu.log", ce, 900)
                rep = profile.with_suffix(".ncu-rep")
                if entry["ncu"]["returncode"] == 0 and rep.is_file():
                    entry["ncu_sha256"] = digest(rep)
                    entry["csv_export"] = run([ncu, "--import", str(rep), "--page", "raw", "--csv"],
                        work / "full.csv", env, 120)
            native_ok = all(x["passed"] for x in entry["native"])
            profile_ok = (int(row["iterations"]) != 256 or
                (bool(entry.get("ncu_sha256")) and entry.get("csv_export", {}).get("returncode") == 0))
            entry["status"] = ("PASS" if native_ok and profile_ok else
                               "NATIVE_FAILED" if not native_ok else "PROFILE_INCOMPLETE")
            write_json(target, report)
            print(name, row["case"], "native_pass=", all(x["passed"] for x in entry["native"]),
                  "ncu_returncode=", entry.get("ncu", {}).get("returncode"), flush=True)
        report["failed_cases"] = [x["binary"] + ":" + x["case"]["case"]
                                  for x in report["cases"] if x["status"] != "PASS"]
        report["status"] = ("COLLECTED_REVIEW_REQUIRED" if not report["failed_cases"]
                            else "COMPLETE_WITH_FAILURES")
        report["gpu_after"] = run(["nvidia-smi", "-q"], out / "gpu-after.txt", env, 30)
        return int(bool(report["failed_cases"]))
    except (Exception, KeyboardInterrupt) as error:
        report.update(status="INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED", error=repr(error))
        raise
    finally:
        report["finished"] = stamp()
        write_json(target, report)
        (out / "SHA256SUMS").write_text("".join(
            digest(f) + "  " + str(f.relative_to(out)) + "\n"
            for f in sorted(out.rglob("*")) if f.is_file() and f.name != "SHA256SUMS"))


if __name__ == "__main__":
    raise SystemExit(main())
