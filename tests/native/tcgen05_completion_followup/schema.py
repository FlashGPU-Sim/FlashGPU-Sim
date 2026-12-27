"""Shared native/replay validation; diagnostic images are not a math oracle."""
import re
from pathlib import Path
from collector_common import numerical_pass


def validate(case, log, work, iterations=None):
    text = Path(log).read_text(errors="replace")
    if case["schema"] == "raw":
        files = list((work / "raw").glob("*.bin"))
        m, n = map(int, re.search(r"M(\d+)N(\d+)", case["test"]).groups())
        return dict(passed=numerical_pass(work / "native.xml") and
                    len(files) == 1 and files[0].stat().st_size == 2 * m * n * 4,
                    diagnostic_only=True, raw=[str(f) for f in files])
    width, iteration, rank, cycle, errors = {
        "yield": (10, 4, 6, 8, 9), "cp": (13, 6, 8, 10, 11),
        "tmem": (7, 1, 3, 5, 6), "control": (9, 1, 3, 5, 6)}[case["schema"]]
    rows = [list(map(int, line.split(","))) for line in text.splitlines()
            if re.fullmatch(r"\d+(?:,\d+){" + str(width - 1) + "}", line)]
    expected_n = iterations if iterations is not None else case["iterations"]
    good = (len(rows) == case["samples"] and
            {r[rank] for r in rows} == set(range(case["samples"])) and
            all(r[iteration] == expected_n and r[cycle] > 0 and r[errors] == 0 for r in rows))
    if case["schema"] in ("cp", "tmem", "control"):
        good = good and all(r[0] == case["case"] for r in rows)
    if case["schema"] == "yield":
        variants = ((0, 1, 0, 1), (0, 1, 1, 1), (0, 0, 0, 1), (1, 1, 0, 1),
                    (4, 0, 0, 1), (2, 0, 0, 1), (3, 1, 0, 1), (3, 1, 1, 1),
                    (3, 1, 0, 8), (3, 1, 1, 8))
        good = good and all(tuple(r[:4]) == variants[case["case"] % 10] for r in rows)
    elif case["schema"] == "cp":
        dims = case["dimensions"]
        good = good and all(r[1:6] == [dims[k] for k in ("shape", "bits", "group", "depth", "control")]
                            for r in rows)
    else:
        good = good and all(r[2] == case["samples"] for r in rows)
    if case["schema"] == "control":
        dims = case["dimensions"]
        checksum = 0x1234
        for _ in range(expected_n):
            checksum = (checksum + 1) & 0xffffffff
            for _ in range(dims["gap"]):
                checksum = (checksum * 1664525 + 1013904223) & 0xffffffff
        good = good and all(r[8] == checksum and
                            (r[7] == 0 if dims["mode"] == 0 else r[7] >= expected_n)
                            for r in rows)
    return dict(passed=good, diagnostic_only=False, rows=rows)


def command(case, root, work, smoke=False):
    args = list(case["args"])
    n = None
    if case["schema"] == "raw":
        args += ["--gtest_output=xml:" + str(work / "native.xml")]
    elif smoke:
        if case["schema"] in ("tmem", "control"):
            args[-1] = "4"
            n = 4
        else:
            args[-1] = "2"
            n = 2 if case["iterations"] == 64 else 8
    return [str(root / (case["binary"] + ("-sim" if smoke else ""))), *args], n
