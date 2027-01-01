#!/usr/bin/env python3
"""Run a frozen ISA correctness matrix and NCU full profiles on B200.

Each GoogleTest case gets a fresh process. A failed experimental form must not
prevent collecting other forms during the same rented-server session. Timing
microbenchmarks are a separate part of the final package.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def verify_package(root, required=("correctness", "test-list.txt")):
    entries = []
    for line in (root / "SHA256SUMS").read_text().splitlines():
        expected, filename = line.split("  ", 1)
        path = (root / filename).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise RuntimeError(f"Invalid package entry: {filename}")
        if digest(path) != expected:
            raise RuntimeError(f"Package hash mismatch: {filename}")
        entries.append(filename)
    for name in required:
        if not any(Path(entry) == Path(name) for entry in entries):
            raise RuntimeError(f"Unhashed required package file: {name}")
    return entries


def test_cases(text):
    suite = None
    cases = []
    for line in text.splitlines():
        token = line.split("#", 1)[0].strip()
        if not token:
            continue
        if not line[0].isspace() and re.fullmatch(r"[A-Za-z0-9_/]+\.", token):
            suite = token
        elif line[0].isspace() and suite and re.fullmatch(r"[A-Za-z0-9_/]+", token):
            if "DISABLED_" not in suite + token:
                cases.append(suite + token)
    if not cases or len(cases) != len(set(cases)):
        raise RuntimeError("Empty or duplicate GoogleTest manifest")
    return cases


def stop_group(process):
    # NCU spawns the workload; killing only the profiler can leave GPU work
    # alive after a timeout. Bound and clean up this command's whole group.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def run(command, log, env, timeout):
    with log.open("w") as output:
        try:
            process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                                       env=env, start_new_session=True)
        except OSError as error:
            return {"command": command, "returncode": None, "error": str(error)}
        try:
            code = process.wait(timeout=timeout)
            if code != 0:
                stop_group(process)
            return {"command": command, "returncode": code}
        except subprocess.TimeoutExpired:
            stop_group(process)
            return {"command": command, "returncode": None, "timeout": timeout}
        except BaseException:
            stop_group(process)
            raise


def numerical_pass(xml):
    try:
        attributes = ET.parse(xml).getroot().attrib
        return (int(attributes.get("tests", 0)) > 0 and
                all(int(attributes.get(key, 0)) == 0 for key in ("failures", "errors", "skipped", "disabled")))
    except (OSError, ValueError, ET.ParseError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ncu", default=os.environ.get("NCU", "ncu"))
    parser.add_argument("--native-timeout", type=int, default=180)
    parser.add_argument("--profile-timeout", type=int, default=900)
    parser.add_argument("--plan-only", action="store_true",
                        help="Verify package and list cases without accessing a GPU")
    args = parser.parse_args()
    if min(args.native_timeout, args.profile_timeout) <= 0:
        parser.error("Timeouts must be positive")
    root = Path(__file__).resolve().parent
    out = args.output.resolve()
    if out.is_relative_to(root):
        parser.error("Use a result directory outside the immutable package")
    out.mkdir(parents=True, exist_ok=False)
    # Do not accidentally load the simulator or an inherited injection library.
    env = {k: v for k, v in os.environ.items() if k not in
           {"LD_PRELOAD", "LD_LIBRARY_PATH", "PTX_SIM_USE_PTX_FILE",
            "FLASHGPU_TEST_LIBRARY_DIR", "TCGEN05_RAW_DIR"}}
    report = {"started": stamp(), "status": "PREPARING", "package": str(root),
              "scope": "ISA correctness; NCU full/base-clock; not isolated instruction timing",
              "cases": []}
    report_path = out / "report.json"
    write_json(report_path, report)
    try:
        report["verified_files"] = verify_package(root)
        cases = test_cases((root / "test-list.txt").read_text())
        report["planned_cases"] = cases
        if args.plan_only:
            report["status"] = "PLAN_ONLY_NO_GPU_ACCESSED"
            return 0
        ncu = shutil.which(args.ncu)
        if not ncu:
            raise RuntimeError("NCU not found; provide --ncu with its path")
        report["gpu_before"] = run(["nvidia-smi", "-q"], out / "gpu-before.txt", env, 30)
        if report["gpu_before"]["returncode"] != 0:
            raise RuntimeError("GPU inventory failed")
        report["ncu_version"] = run([ncu, "--version"], out / "ncu-version.txt", env, 30)
        if report["ncu_version"]["returncode"] != 0:
            raise RuntimeError("NCU version query failed")
        report["status"] = "RUNNING"
        for index, name in enumerate(cases):
            case_dir = out / f"{index:03d}-{name.replace('/', '_')}"
            case_dir.mkdir()
            (case_dir / "raw").mkdir()
            case_env = dict(env, TCGEN05_RAW_DIR=str(case_dir / "raw"))
            entry = {"name": name, "started": stamp(), "directory": str(case_dir)}
            report["cases"].append(entry)
            entry["native"] = run([str(root / "correctness"), "--gtest_filter=" + name,
                                   "--gtest_output=xml:" + str(case_dir / "native.xml")],
                                  case_dir / "native.log", case_env, args.native_timeout)
            entry["numerical_pass"] = numerical_pass(case_dir / "native.xml")
            if entry["native"]["returncode"] == 0 and entry["numerical_pass"]:
                profile = case_dir / "full"
                entry["ncu"] = run([ncu, "--set", "full", "--clock-control", "base",
                                    "--cache-control", "all", "--export", str(profile),
                                    str(root / "correctness"), "--gtest_filter=" + name],
                                   case_dir / "ncu.log", env, args.profile_timeout)
                native_report = profile.with_suffix(".ncu-rep")
                if entry["ncu"]["returncode"] == 0 and native_report.is_file():
                    entry["csv"] = run([ncu, "--import", str(native_report), "--page", "raw", "--csv"],
                                       case_dir / "full.csv", env, args.profile_timeout)
                    entry["status"] = "PASS" if entry["csv"]["returncode"] == 0 else "CSV_FAILED"
                else:
                    entry["status"] = "NCU_FAILED"
            else:
                entry["status"] = "NATIVE_FAILED_PROFILE_SKIPPED"
            entry["completed"] = stamp()
            write_json(report_path, report)
            print(f"[{index + 1}/{len(cases)}] {name}: {entry['status']}", flush=True)
        report["gpu_after"] = run(["nvidia-smi", "-q"], out / "gpu-after.txt", env, 30)
        report["status"] = ("COMPLETE_ALL_PASS" if all(x["status"] == "PASS" for x in report["cases"])
                            else "COMPLETE_WITH_FAILURES")
        return 0 if report["status"] == "COMPLETE_ALL_PASS" else 1
    except (Exception, KeyboardInterrupt) as error:
        report["status"] = "INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "COLLECTION_ERROR"
        report["error"] = repr(error)
        return 1
    finally:
        report["completed"] = stamp()
        write_json(report_path, report)
        files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
        (out / "SHA256SUMS").write_text("".join(
            f"{digest(p)}  {p.relative_to(out)}\n" for p in files))


if __name__ == "__main__":
    sys.exit(main())
