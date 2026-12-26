#!/usr/bin/env python3
"""Inventory SM100a PTX lowering. Compile-only kernels MUST NOT be launched.

These kernels have no TMEM allocation or operand initialization. Their cubins
establish compiler spelling/encoding only, never numerical or hardware support.
Runnable qualification fixtures are a separate requirement for each form.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


def forms():
    result = {}
    mask = "{%r7,%r8,%r9,%r10}"
    for group in (1, 2):
        for kind in ("f16", "tf32", "f8f6f4", "i8"):
            for tmem in (False, True):
                a = "[%r1]" if tmem else "%rd0"
                stem = f"g{group}_{kind}_{'tmem' if tmem else 'shared'}"
                result[stem] = (f"tcgen05.mma.cta_group::{group}.kind::{kind} "
                                f"[%r0],{a},%rd1,%r2,%p;")
                result[stem + "_sparse"] = (
                    f"tcgen05.mma.sp.cta_group::{group}.kind::{kind} "
                    f"[%r0],{a},%rd1,[%r5],%r2,%p;")
        for kind, scale in (("mxf8f6f4", "block32"), ("mxf4", "block32"),
                            ("mxf4nvf4", "block16"), ("mxf4nvf4", "block32")):
            for tmem in (False, True):
                a = "[%r1]" if tmem else "%rd0"
                stem = f"g{group}_{kind}_{scale}_{'tmem' if tmem else 'shared'}"
                result[stem] = (
                    f"tcgen05.mma.cta_group::{group}.kind::{kind}.block_scale.{scale} "
                    f"[%r0],{a},%rd1,%r2,[%r3],[%r4],%p;")
                result[stem + "_sparse"] = (
                    f"tcgen05.mma.sp.cta_group::{group}.kind::{kind}.block_scale.{scale} "
                    f"[%r0],{a},%rd1,[%r5],%r2,[%r3],[%r4],%p;")
    for kind in ("f16", "tf32", "f8f6f4", "i8"):
        for tmem in (False, True):
            a = "[%r1]" if tmem else "%rd0"
            stem = f"ws_{kind}_{'tmem' if tmem else 'shared'}"
            result[stem] = (f"tcgen05.mma.ws.cta_group::1.kind::{kind}.collector::b2::fill "
                            f"[%r0],{a},%rd1,%r2,%p,%rd2;")
            result[stem + "_sparse"] = (
                f"tcgen05.mma.ws.sp.cta_group::1.kind::{kind}.collector::b2::fill "
                f"[%r0],{a},%rd1,[%r5],%r2,%p,%rd2;")
    for kind in ("f16", "tf32", "f8f6f4"):
        for modifier, a in (("ashift", "[%r1]"),
                            ("collector::a::fill", "%rd0"),
                            ("collector::a::use", "[%r1]"),
                            ("collector::a::lastuse", "[%r1]")):
            stem = f"{kind}_{modifier.replace('::', '_')}"
            result[stem] = (f"tcgen05.mma.cta_group::1.kind::{kind}.{modifier} "
                            f"[%r0],{a},%rd1,%r2,{mask},%p;")
        if kind in ("f16", "tf32"):
            for shift in (0, 1, 15):
                result[f"{kind}_scale_input_d_{shift}"] = (
                    f"tcgen05.mma.cta_group::1.kind::{kind} "
                    f"[%r0],%rd0,%rd1,%r2,{mask},%p,{shift};")
    for name, kind, scale in (("fp8_scale_d", "f8f6f4", "1"),
                              ("scale_d_register", "f16", "%r6"),
                              ("scale_d_range", "f16", "16")):
        result["reject_" + name] = (
            f"tcgen05.mma.cta_group::1.kind::{kind} "
            f"[%r0],%rd0,%rd1,%r2,{mask},%p,{scale};")
    return result


def a_collector_forms():
    """SM100 collector A surface, separately from WS numbered B buffers."""
    result = {}
    for group in (1, 2):
        for sparse in (False, True):
            for kind, scale in (("f16", ""), ("tf32", ""), ("f8f6f4", ""),
                                ("i8", ""), ("mxf8f6f4", "block32"),
                                ("mxf4", "block32"), ("mxf4nvf4", "block16"),
                                ("mxf4nvf4", "block32")):
                op = f"tcgen05.mma.{'sp.' if sparse else ''}cta_group::{group}.kind::{kind}"
                if scale:
                    op += f".block_scale.{scale}"
                suffix = "[%r5]," if sparse else ""
                suffix += "%r2,"
                if scale:
                    suffix += "[%r3],[%r4],"
                suffix += "%p;"
                stem = f"g{group}_{kind}_{scale or 'unscaled'}_{'sp' if sparse else 'dense'}"
                for control, a in (("fill", "%rd0"), ("fill", "[%r1]"),
                                   ("use", "[%r1]"), ("lastuse", "[%r1]"),
                                   ("discard", "[%r1]")):
                    name = stem + "_a_" + control + ("_shared" if a == "%rd0" else "_tmem")
                    result[name] = f"{op}.collector::a::{control} [%r0],{a},%rd1,{suffix}"
                if not scale:
                    result[stem + "_ashift"] = f"{op}.ashift [%r0],[%r1],%rd1,{suffix}"
                    result[stem + "_ashift_lastuse"] = f"{op}.ashift.collector::a::lastuse [%r0],[%r1],%rd1,{suffix}"
    for modifier, a in (("ashift.collector::a::fill", "[%r1]"),
                        ("ashift.collector::a::use", "[%r1]"),
                        ("ashift", "%rd0")):
        name = "reject_" + modifier.replace("::", "_") + ("_shared" if a == "%rd0" else "_tmem")
        result[name] = f"tcgen05.mma.cta_group::1.kind::f16.{modifier} [%r0],{a},%rd1,%r2,%p;"
    result["reject_ws_a_collector"] = "tcgen05.mma.ws.cta_group::1.kind::f16.collector::a::fill [%r0],%rd0,%rd1,%r2,%p;"
    result["reject_scaled_ashift"] = "tcgen05.mma.cta_group::1.kind::mxf4.block_scale.block32.ashift [%r0],[%r1],%rd1,%r2,[%r3],[%r4],%p;"
    return result


def copy_forms():
    result = {}
    for group in (1, 2):
        for shape in ("128x256b", "128x128b", "4x256b",
                      "64x128b.warpx2::02_13", "64x128b.warpx2::01_23",
                      "32x128b.warpx4"):
            for packing in ("", ".b8x16.b6x16_p32", ".b8x16.b4x16_p64"):
                name = f"g{group}_{shape}{packing}".replace("::", "_")
                result[name] = f"tcgen05.cp.cta_group::{group}.{shape}{packing} [%r0],%rd0;"
    return result


def ptx(body):
    loads = "\n".join(f"ld.param.b32 %r{i},[args+{i * 4}];" for i in range(7))
    zeros = "\n".join(f"mov.b32 %r{i},0;" for i in range(7, 15))
    return f""".version 9.0
.target sm_100a
.address_size 64
.visible .entry compile_only(.param .align 8 .b8 args[56]) {{
  .reg .pred %p;
  .reg .b32 %r<16>;
  .reg .b64 %rd<3>;
  {loads}
  {zeros}
  ld.param.b64 %rd0,[args+32];
  ld.param.b64 %rd1,[args+40];
  ld.param.b64 %rd2,[args+48];
  mov.pred %p,1;
  {body}
  ret;
}}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cuda", type=Path,
                        default=Path(os.environ.get("CUDA_INSTALL_PATH", "/usr/local/cuda-13.3")))
    parser.add_argument("--subset", choices=("base", "a-collector", "copy"), default="base")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    compiler = args.cuda / "bin/ptxas"
    version = subprocess.check_output([str(compiler), "--version"], text=True)
    (args.output / "compiler.txt").write_text(version)
    report = {"purpose": "COMPILE_ONLY_NOT_RUNNABLE", "target": "sm_100a",
              "compiler": version, "forms": {}}
    selected = {"base": forms, "a-collector": a_collector_forms,
                "copy": copy_forms}[args.subset]()
    report["subset"] = args.subset
    for name, instruction in selected.items():
        source = args.output / (name + ".ptx")
        binary = source.with_suffix(".cubin")
        source.write_text(ptx(instruction))
        run = subprocess.run([str(compiler), "-arch=sm_100a", str(source), "-o", str(binary)],
                             text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        source.with_suffix(".log").write_text(run.stdout)
        item = {"ptx": instruction, "compiled": run.returncode == 0,
                "expect_compile": not name.startswith("reject_"),
                "ptx_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
        item["as_expected"] = item["compiled"] == item["expect_compile"]
        if item["compiled"]:
            sass = subprocess.check_output([str(args.cuda / "bin/nvdisasm"), str(binary)], text=True)
            source.with_suffix(".sass").write_text(sass)
            item["sass_mma"] = re.findall(r"^.*UTC(?:[HQIO]MMA|CP).*$", sass, re.M)
            item["sass_sha256"] = hashlib.sha256(sass.encode()).hexdigest()
            item["as_expected"] &= len(item["sass_mma"]) == 1
            item["cubin_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
        else:
            item["diagnostic"] = run.stdout
        report["forms"][name] = item
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    files = sorted(p for p in args.output.iterdir() if p.is_file())
    (args.output / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files))
    accepted = sum(x["compiled"] for x in report["forms"].values())
    print(f"Compiled {accepted}/{len(report['forms'])} forms; no kernels executed")
    unexpected = [name for name, item in report["forms"].items() if not item["as_expected"]]
    for name in unexpected:
        print(name + ": " + report["forms"][name].get("diagnostic", "Unexpected acceptance"))
    if unexpected:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
