#!/usr/bin/env python3
"""Cluster phase retirement must survive hardware warp-slot reuse."""
from tcgen05_dual import run_suite
if __name__ == '__main__':
    run_suite('ClusterLifecycle.*', 1, 12, cluster_validation=True, group='barrier')
