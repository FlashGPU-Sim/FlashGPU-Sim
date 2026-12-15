#!/usr/bin/env python3
"""Compare cold-process probe outputs within one frontend across host threads."""

import argparse
from pathlib import Path
import re


def read_result(path):
    text = path.read_text()
    rows = re.findall(r"^TICKET cta=(\d+) value=(\d+) checksum=(\d+)$", text, re.M)
    cycles = re.findall(r"^gpu_kernel_sim_cycle\[\d+\] = (\d+)$", text, re.M)
    tickets = {int(cta): (int(value), int(checksum))
               for cta, value, checksum in rows}
    if ("TICKET_VALID=1" not in text or len(cycles) != 1 or not rows
            or len(tickets) != len(rows)
            or sorted(tickets) != list(range(len(tickets)))):
        raise ValueError(f"{path}: missing or malformed complete probe result")
    return tickets, int(cycles[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidates", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        expected, expected_cycles = read_result(args.reference)
        failed = False
        for path in args.candidates:
            actual, cycles = read_result(path)
            differences = sum(expected.get(cta) != actual.get(cta)
                              for cta in expected.keys() | actual.keys())
            mismatch = differences != 0 or cycles != expected_cycles
            failed |= mismatch
            print(f"{'FAIL' if mismatch else 'PASS'} {path}: "
                  f"changed CTAs={differences}, "
                  f"cycles={cycles}, reference={expected_cycles}")
        return int(failed)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
