#!/usr/bin/env python3
"""Fail closed if compilation drops measured work or changes the ablation."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def instructions(section):
    return [(int(m[1], 16), m[2].strip()) for line in section.splitlines()
            if (m := re.match(r"\s*/\*([0-9a-f]+)\*/\s+(.*?);", line))]


def clock_window(inst, name):
    clocks = [i for i, (_, op) in enumerate(inst) if "SR_CLOCKLO" in op]
    assert len(clocks) == 2, (name, clocks)
    return inst[clocks[0]:clocks[1] + 1]


def functions(path):
    return {s.splitlines()[0].strip(): instructions(s)
            for s in path.read_text().split("Function : ")[1:]}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("package", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args(); root = a.package
    pairs = {}
    for name in ("control_original", "control_noyield", "store_timing"):
        assert (root / (name + ".sass")).read_bytes() == (root / (name + "-sim.sass")).read_bytes(), name
        pairs[name] = dict(native=digest(root / name), replay=digest(root / (name + "-sim")), sass_equal=True)
    original = functions(root / "control_original.sass")
    patched = functions(root / "control_noyield.sass")
    ablation = json.loads((root / "yield-ablation.json").read_text())
    assert original.keys() == patched.keys()
    changed = {(e["function"], e["pc"]) for e in ablation["edits"]}
    for name, inst in original.items():
        assert len(inst) == len(patched[name])
        for (pc, op), (other_pc, other_op) in zip(inst, patched[name]):
            assert pc == other_pc
            assert other_op == ("NOP" if (name, pc) in changed else op), (name, pc, op, other_op)
    before = next((root / "cubins/control_original").glob("*.cubin")).read_bytes()
    after = next((root / "cubins/control_noyield").glob("*.cubin")).read_bytes()
    expected = bytearray(before)
    for edit in ablation["edits"]:
        offset = edit["elf_offset"]
        assert before[offset:offset + 8] == bytes.fromhex("4679000000000000")
        assert before[offset + 8:offset + 16].hex() == edit["control"]
        expected[offset:offset + 8] = bytes.fromhex("1879000000000000")
    assert after == expected
    plan = json.loads((root / "plan.json").read_text())
    assert all(c["frontends"] == ["sass-timing"] for c in plan if c["binary"] == "control_noyield")
    windows = []
    for name, inst in original.items():
        window = clock_window(inst, name)
        assert not [op for _, op in window if re.search(r"\b(?:LDG|STG|LDL|STL|CALL)\b", op)], name
        mode, shape, group, depth, wait, gap = map(int, re.findall(r"Lj(\d+)E", name))
        copies = sum("UTCCP" in op for _, op in window)
        assert copies == (depth if mode == 4 else 0), (name, copies)
        # The gap must survive compilation as dependent integer instructions.
        gaps = sum(op.startswith("IMAD ") and "0x3c6ef35f" in op for _, op in window)
        assert gaps == gap, (name, gaps, gap)
        windows.append(dict(function=name, begin=window[0][0], end=window[-1][0],
                            cp_instructions=copies, gap_instructions=gaps,
                            yield_count=sum(op == "YIELD" for _, op in window)))
    assert len(windows) == 62, len(windows)
    forms = {(c["form"], c["mode"]): c for c in json.loads((root / "store-cases.json").read_text())}
    store_windows = []
    for name, inst in functions(root / "store_timing.sass").items():
        window = clock_window(inst, name)
        assert not [op for _, op in window if re.search(r"\b(?:LDG|STG|LDL|STL|CALL|YIELD)\b", op)], name
        form, mode = map(int, re.search(r"probeILi(\d+)ELi(\d+)", name).groups())
        case = forms[form, mode]; loops = []
        for pc, op in window:
            branch = re.search(r"BRA 0x([0-9a-f]+)", op)
            if not branch or int(branch[1], 16) >= pc: continue
            body = [s for address, s in window if int(branch[1], 16) <= address <= pc]
            increments = [int(m[1], 16) for s in body
                          if (m := re.search(r"^VIADD R\d+, R\d+, 0x([1248])\s*$", s))]
            assert len(increments) == 1, (name, increments)
            stores = [s for s in body if "STTM" in s]
            assert len(stores) == case["depth"] * increments[0], (name, stores, increments)
            assert all(f"STTM.x{case['words']} " in s for s in stores), (name, stores)
            waits = sum("FENCE.VIEW.ASYNC.T" in s for s in body)
            assert waits == (case["depth"] if case["wait_each"] else 1) * increments[0], (name, waits)
            assert not any("IMAD.MOV" in s or "LDTM" in s for s in body), (name, "operand rematerialization in store loop")
            loops.append(dict(unroll=increments[0], stores=len(stores)))
        assert len(loops) == 1, (name, loops)
        store_windows.append(dict(function=name, dimensions=case, loops=loops,
                                  begin=window[0][0], end=window[-1][0]))
    assert len(store_windows) == 24, len(store_windows)
    for name in ("control_original", "store_timing"):
        assert not re.search(r"\b[1-9][0-9]* bytes (?:stack|spill)", (root / (name + "-build.log")).read_text()), name
    result = dict(status="PASS_STATIC_AUDIT", native_measured=False, pairs=pairs,
                  control_windows=windows, store_windows=store_windows, yield_edits=len(changed))
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS: three identical native/replay SASS pairs, 62 control and 24 store functions")


if __name__ == "__main__":
    main()
