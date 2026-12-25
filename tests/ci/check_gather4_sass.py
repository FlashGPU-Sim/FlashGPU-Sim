#!/usr/bin/env python3
"""Qualify gather4's stored-barrier first use through executable SASS timing."""
import os
from pathlib import Path
import re
import subprocess
import sys

root = Path(__file__).resolve().parents[2]
env = {k: v for k, v in os.environ.items()
       if not k.startswith("FLASHGPU_SASS_") and k != "GTEST_OUTPUT"}
result = subprocess.run(
    [sys.executable, str(root / "tests/run_tests.py"), "run",
     "--arch", "sm100", "--group", "tma", "--sass-timing",
     "--gtest-filter", "TmaGather4Integration.*"],
    cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    text=True, timeout=300)
log = re.sub(r"\x1b\[[0-9;]*m", "", result.stdout)
if (result.returncode or "mode=execution-driven SASS timing simulation" not in log
        or not re.search(r"\[\s*PASSED\s*\] 1 test\.", log)
        or re.search(r"\[\s*SKIPPED\s*\]", log)):
    print(log[-24000:])
    raise SystemExit(result.returncode or 1)
print("Gather4 SASS timing passed both expect-before and expect-after copy variants.")
