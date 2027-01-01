#!/usr/bin/env python3
"""Qualify the original TMEM suite independently of added MMA fixtures."""
from pathlib import Path
import subprocess
import sys
from tcgen05_dual import run_suite
if __name__ == "__main__":
    subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "scripts/generate_tmem_vectors.py"), "--check"], check=True)
    run_suite("Tcgen05Fragments.*:Tcgen05Copy.*:Tcgen05Shift.*:Tcgen05FenceHandoff.*:Tcgen05Allocation.*:Tcgen05TransferMatrix.*:Tcgen05CopyFormats.*", 35, 149,
              timeout=900, cluster_validation=True)
