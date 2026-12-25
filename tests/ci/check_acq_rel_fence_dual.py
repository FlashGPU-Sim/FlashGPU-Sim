#!/usr/bin/env python3
from tcgen05_dual import run_suite
from check_fence_visibility_dual import check_fence_visibility

if __name__ == "__main__":
    run_suite("AcqRelFence.*", 11, 11, group="acq_rel_fence", cluster_validation=True)
    check_fence_visibility()
