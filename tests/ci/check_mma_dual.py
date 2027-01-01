#!/usr/bin/env python3
"""Qualify the same Blackwell MMA executable through PTX and SASS timing."""
from pathlib import Path
import subprocess
import sys
from tcgen05_dual import run_suite

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable, str(root / "tools/calibration/generate_tcgen05_recurrence.py"), "--check"], check=True)
    subprocess.run([sys.executable, str(root / "tests/scripts/test_tcgen05_collectors.py")], check=True)
    # Budget the complete 221-launch numerical suite, not a single kernel.
    # Hosted runs made forward progress but reached the old 600-second limit.
    run_suite("Tcgen05Mma.*:Tcgen05Nvfp4.*:Tcgen05IntegerMma.*:Tcgen05WsShape.*:Tcgen05WsTypes.*:Tcgen05ACollector.*:Tcgen05AShift.*-Tcgen05IntegerMma.Paired*", 71, 221, timeout=1800, cluster_validation=True)
