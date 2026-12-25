#!/usr/bin/env python3
"""Blocking PTX/SASS launch qualification for the same Blackwell TMEM binary.

Called after the selected host component tests. CUDA 13.3 is pinned in jobs.toml.
Scratch configs disable PTX SASS-guided reorder: synthetic inline-PTX templates
have no complete line-anchor correspondence. Production presets stay unchanged.
"""
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile


def make_artifacts_readable(output):
    # mkstemp-created CUDA extraction files are mode 0600 even with a permissive
    # umask. The host uploader runs outside the root-owned test container.
    # Only expose this suite's artifacts; never follow runtime-library symlinks.
    for directory, directories, files in os.walk(output, followlinks=False):
        for path in [Path(directory), *(Path(directory) / name
                                       for name in directories + files)]:
            if not path.is_symlink():
                path.chmod(path.stat().st_mode | (0o555 if path.is_dir() else 0o444))


def run_suite(test_filter, tests, launches, timeout=300, cluster_validation=False, group="tcgen05", frontends=("ptx", "sass-timing"), config_overrides=""):
    root = Path(__file__).resolve().parents[2]
    subprocess.run(["make", "-C", str(root / "tests"), f"build-sm100-{group}",
                    "-j" + os.environ.get("CI_BUILD_JOBS", "2")], check=True)
    parent = root / "tests/logs/ci" / ("tmem" if group == "tcgen05" else group)
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="dual-", dir=parent))
    # Docker runs as root; the host artifact collector must traverse this
    # test-output directory even when a child times out. No secrets are stored.
    output.chmod(0o755)
    config_dir = root / "configs/SM100_B200"
    if config_overrides:
        config_dir = output / "input-config"
        shutil.copytree(root / "configs/SM100_B200", config_dir)
        with (config_dir / "gpgpusim.config").open("a") as config:
            config.write("\n" + config_overrides + "\n")
    command = [
        sys.executable, str(root / "tests/scripts/run_tcgen05_dual_frontend.py"),
        "--root", str(root),
        "--binary", str(root / f"tests/build/bin/sm100/{group}_tests"),
        "--config-dir", str(config_dir),
        "--cuda", os.environ["CUDA_INSTALL_PATH"],
        "--output", str(output), "--disable-ptx-reorder",
        "--runtime-library-dir", str(root / "lib" / os.environ["GPGPUSIM_CONFIG"]),
        "--filter", test_filter, "--expected-tests", str(tests),
        "--threads", os.environ.get("OMP_NUM_THREADS", "4"),
        "--timeout", str(timeout),
    ] + ["--frontends", *frontends] + (["--cluster-validation"] if cluster_validation else [])
    try:
        subprocess.run(command, check=True)
    finally:
        make_artifacts_readable(output)
    report = json.loads((output / "report.json").read_text())
    for frontend in frontends:
        assert report["runs"][frontend]["passed"]
        assert len(report["runs"][frontend]["gpu_sim_cycle"]) == launches
    print(f"PASS: identical executable, {tests} numerical tests / {launches} launches per frontend")
    print("Evidence:", output / "report.json")
