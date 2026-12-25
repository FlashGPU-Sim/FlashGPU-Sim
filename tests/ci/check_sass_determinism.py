#!/usr/bin/env python3
"""Require identical FA3 cycles and full O/LSE digests across cold runs."""

from pathlib import Path
import re
import sys

from check_sass_medium import check


def read_result(path):
    text = re.sub(r"\x1b\[[0-9;]*m", "", path.read_text())
    cases = re.findall(r"^\[ RUN      \] Fa3PrefillFp16MediumTest\.(\w+)$",
                       text, re.M)
    cycles = re.findall(r"^gpu_kernel_sim_cycle\[\d+\] = (\d+)$", text, re.M)
    digests = re.findall(
        r"^FA3 tensor digests: (\w+) O=([0-9a-f]{16}) LSE=([0-9a-f]{16})$",
        text, re.M)
    if (len(cases) != 1 or len(cycles) != 1 or len(digests) != 1
            or digests[0][0] != cases[0]
            or f"FA3 reference PASS: {cases[0]} O and LSE" not in text
            or "[  PASSED  ] 1 test." not in text or "[  FAILED  ]" in text
            or "mode=execution-driven SASS timing simulation" not in text):
        raise ValueError(f"{path}: incomplete successful native FA3 result")
    return cases[0], int(cycles[0]), digests[0][1:]


def compare(paths):
    expected = read_result(paths[0])
    for path in paths[1:]:
        actual = read_result(path)
        if actual != expected:
            raise ValueError(f"{path}: nondeterministic result: "
                             f"{actual}, expected {expected}")
    print(f"PASS: {len(paths)} cold FA3 runs match exactly: {expected}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(f"usage: {sys.argv[0]} REFERENCE CANDIDATE [CANDIDATE...]")
    paths = [Path(arg) for arg in sys.argv[1:]]
    for path in paths:
        check(path)  # Preserve the existing independent numerical/cycle gates.
    try:
        compare(paths)
    except (ValueError, OSError) as error:
        raise SystemExit(str(error))
