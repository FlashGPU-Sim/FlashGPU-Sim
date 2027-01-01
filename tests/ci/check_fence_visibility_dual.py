#!/usr/bin/env python3
from tcgen05_dual import run_suite


def check_fence_visibility():
    run_suite("SharedFenceVisibility.*", 4, 4, group="fence_visibility",
              config_overrides="-gpgpu_smem_store_visibility_latency 512")


if __name__ == "__main__":
    check_fence_visibility()
