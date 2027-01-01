#!/usr/bin/env python3
"""Audit exact binary pairs and timing windows without touching a GPU."""
import argparse
import json
from pathlib import Path
import re
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("package", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    root = a.package.resolve()
    sys.path.insert(0, str(root))
    from collector_common import digest, verify_package, write_json
    verify_package(root, ("plan.json", "provenance.json"))
    plan = json.loads((root / "plan.json").read_text())
    binaries = sorted({c["binary"] for c in plan})
    pairs = {}
    for name in binaries:
        pairs[name] = dict(native_sha256=digest(root / name), replay_sha256=digest(root / (name + "-sim")),
                           sass_equal=(root / (name + ".sass")).read_bytes() == (root / (name + "-sim.sass")).read_bytes())
        assert pairs[name]["sass_equal"], name
    ablation = json.loads((root / "yield-ablation-manifest.json").read_text())
    for variant, key in (("original", "original_cubin_sha256"), ("noyield", "patched_cubin_sha256")):
        cubins = list((root / "cubins" / ("yield_" + variant)).glob("*.cubin"))
        assert len(cubins) == 1 and digest(cubins[0]) == ablation[key], variant
    assert all(c["frontends"] == ["sass-timing"] for c in plan if c["binary"] == "yield_noyield")
    forms = {c["form"]: c for c in json.loads((root / "tmem-cases.json").read_text())}
    windows = []
    for section in (root / "tmem_timing.sass").read_text().split("Function : ")[1:]:
        name = section.splitlines()[0].strip()
        instructions = []
        for line in section.splitlines():
            match = re.match(r"\s*/\*([0-9a-f]+)\*/\s+(.*?);", line)
            if match: instructions.append((match[1], match[2]))
        clocks = [i for i, (_, text) in enumerate(instructions) if "SR_CLOCKLO" in text]
        assert len(clocks) == 2, (name, clocks)
        window = instructions[clocks[0]:clocks[1] + 1]
        bad = [inst for inst in window if re.search(r"\b(?:LDG|STG|LDL|STL|CALL|YIELD)\b", inst[1])]
        assert not bad, (name, bad)
        specialization = re.search(r"probeILi(\d+)ELi(\d+)", name)
        form, mode = map(int, specialization.groups())
        # A final-only check can preserve the correct output while ptxas drops
        # most unrolled LDs. Validate actual work in the steady loop as well.
        loops = []
        for pc, op in window:
            branch = re.search(r"BRA 0x([0-9a-f]+)", op)
            if not branch or int(branch[1], 16) >= int(pc, 16):
                continue
            start, end = int(branch[1], 16), int(pc, 16)
            body = [text for address, text in window if start <= int(address, 16) <= end]
            increments = [int(m[1], 16) for text in body
                          if (m := re.search(r"^VIADD R\d+, R\d+, 0x([1248])\s*$", text))]
            assert len(increments) == 1, (name, increments)
            opcode = "STTM" if mode == 2 else "LDTM"
            actual = sum(opcode in text for text in body)
            split = 2 if forms[form]["shape"] == "16x32bx2" else 1
            expected = increments[0] * (1 if mode == 0 else 4) * split
            assert actual == expected, (name, "load/store elimination", actual, expected)
            loops.append(dict(unroll=increments[0], memory_instructions=actual))
        assert len(loops) == 1, (name, "unexpected steady-loop structure", loops)
        windows.append(dict(function=name, begin=window[0][0], end=window[-1][0],
                            static_instructions=len(window), loops=loops))
    assert len(windows) == 57, len(windows)
    build = (root / "tmem_timing-build.log").read_text()
    assert not re.search(r"\b[1-9][0-9]* bytes (?:stack|spill)", build)
    write_json(a.output, dict(status="PASS_STATIC_AUDIT", binaries=pairs, tmem_windows=windows,
               yield_opcodes_changed=len(ablation["changes"]), native_measured=False,
               scope="Static audit is not a GPU timing/semantic qualification."))
    print(f"PASS: {len(pairs)} native/replay SASS pairs; exact YIELD patch; 57 TMEM windows with verified loop work")


if __name__ == "__main__":
    main()
