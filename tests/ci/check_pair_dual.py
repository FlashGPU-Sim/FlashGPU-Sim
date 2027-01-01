#!/usr/bin/env python3
"""Qualify paired-CTA launches through both frontends and the shared backend."""
from tcgen05_dual import run_suite
if __name__ == "__main__":
    # The expanded SASS matrix takes about 570 seconds under concurrent local
    # regression; leave room for setup and shared CI runner contention.
    run_suite("Tcgen05Pair.*:Tcgen05ScaledPair.*:Tcgen05Nvfp4Pair.*:Tcgen05IntegerMma.Paired*:Tcgen05SparseByteMma.*:Tcgen05SparseHalfMma.*:Tcgen05SparseScaledMma.*", 58, 156, timeout=900, cluster_validation=True)
