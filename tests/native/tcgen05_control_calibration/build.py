#!/usr/bin/env python3
"""Build native/static and replay/dynamic pairs locally; freeze source/config."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from generate import generate


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def patch_yields(cubin, obj, sass, output_cubin, output_obj):
    original = cubin.read_bytes()
    assert original[:6] == b'\x7fELF\x02\x01'
    shoff = struct.unpack_from('<Q', original, 40)[0]
    size, count, names = struct.unpack_from('<HHH', original, 58)
    sections = [struct.unpack_from('<IIQQQQIIQQ', original, shoff + i * size) for i in range(count)]
    ns = sections[names]; strings = original[ns[4]:ns[4] + ns[5]]
    mapping = {strings[s[0]:].split(b'\0', 1)[0].decode(): s for s in sections}
    from audit import instructions, clock_window
    changed = bytearray(original); edits = []; functions = []
    for section in sass.read_text().split('Function : ')[1:]:
        name = section.splitlines()[0].strip()
        window = clock_window(instructions(section), name)
        for pc, op in window:
            if op != 'YIELD': continue
            pos = mapping['.text.' + name][4] + pc
            assert struct.unpack_from('<Q', original, pos)[0] == 0x7946
            struct.pack_into('<Q', changed, pos, 0x7918)
            edits.append(dict(function=name, pc=pc, elf_offset=pos,
                              control=original[pos + 8:pos + 16].hex()))
        functions.append(name)
    assert edits and sum(a != b for a, b in zip(original, changed)) == len(edits)
    object_bytes = obj.read_bytes(); assert object_bytes.count(original) == 1
    output_cubin.write_bytes(changed)
    output_obj.write_bytes(object_bytes.replace(original, bytes(changed)))
    return dict(original_cubin_sha256=digest(cubin), patched_cubin_sha256=digest(output_cubin),
                edits=edits, functions=functions,
                scope='Only YIELD within the two clocks becomes NOP. Includes timed retry-loop YIELD if emitted. Allocation/preparation unchanged. SASS-only ablation; embedded PTX is original.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--cuda', type=Path, default=Path('/usr/local/cuda-13.3'))
    a = p.parse_args(); root = Path(__file__).resolve().parents[3]
    out = a.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    source = out / 'source'; source.mkdir()
    prior = root / 'tests/native/tcgen05_completion_followup'
    for f in Path(__file__).parent.iterdir():
        if f.is_file(): shutil.copy2(f, source / f.name)
    for name in ('collect.py', 'schema.py', 'replay.py', 'test_collection.py'):
        shutil.copy2(prior / name, out / name)
    shutil.copy2(root / 'tests/native/tcgen05_isa/collect_correctness.py', out / 'collector_common.py')
    shutil.copy2(root / 'tests/src/tcgen05/copy_test_ops.h', source / 'copy_test_ops.h')
    code = (prior / 'tmem_timing.cu').read_text()
    assert 'unsigned value = Packed ? 0x32 : 0x00320032;' in code
    code = code.replace('unsigned value = Packed ? 0x32 : 0x00320032;', 'unsigned value = 0; // Probe stores must change the initial value.')
    (source / 'store_timing.cu').write_text(code)
    controls, stores = generate(source)
    for name in ('control-cases.json', 'store-cases.json'): shutil.copy2(source / name, out / name)
    for folder in ('objects', 'cubins', 'ptx', 'replay-config'): (out / folder).mkdir()
    # Copy tracked config assets only; never copy simulator scratch files.
    names = subprocess.check_output(['git', '-C', str(root), 'ls-files', 'configs/SM100_B200'], text=True).splitlines()
    for name in names:
        src = root / name
        if src.is_file(): shutil.copy2(src, out / 'replay-config' / src.name)
    shutil.copytree(root / 'src/gpgpu-sim/flash/sass/tools', out / 'replay-decoder', ignore=shutil.ignore_patterns('__pycache__'))
    def run(cmd, name):
        with (out / name).open('w') as f: subprocess.run(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT, check=True)
    def link(name, obj):
        for suffix, library in (('', 'cudart_static'), ('-sim', 'cudart')):
            run(['c++', obj, '-pthread', '-L' + str(a.cuda / 'lib64'), '-l' + library,
                 '-ldl', '-lrt', '-o', out / (name + suffix)], name + suffix + '-link.log')
            run([a.cuda / 'bin/cuobjdump', '-sass', out / (name + suffix)], name + suffix + '.sass')
        assert (out / (name + '.sass')).read_bytes() == (out / (name + '-sim.sass')).read_bytes()
    for name, filename in [('control_original', 'control_timing.cu'), ('store_timing', 'store_timing.cu')]:
        obj = out / 'objects' / (name + '.o')
        run([a.cuda / 'bin/nvcc', '-std=c++17', '-O3', '-lineinfo', '--ptxas-options=-v',
             '-gencode', 'arch=compute_100a,code=sm_100a', '-gencode', 'arch=compute_100a,code=compute_100a',
             '-c', source / filename, '-o', obj], name + '-build.log')
        link(name, obj)
        for folder, option in [('cubins', '-xelf'), ('ptx', '-xptx')]:
            dest = out / folder / name; dest.mkdir()
            subprocess.run([str(a.cuda / 'bin/cuobjdump'), option, 'all', str(out / name)], cwd=dest, stdout=subprocess.DEVNULL, check=True)
    cubins = list((out / 'cubins/control_original').glob('*.cubin')); assert len(cubins) == 1
    patched_dir = out / 'cubins/control_noyield'; patched_dir.mkdir()
    manifest = patch_yields(cubins[0], out / 'objects/control_original.o', out / 'control_original.sass',
                            patched_dir / 'control_noyield.cubin', out / 'objects/control_noyield.o')
    (out / 'yield-ablation.json').write_text(json.dumps(manifest, indent=2) + '\n')
    link('control_noyield', out / 'objects/control_noyield.o')
    plan = []
    for variant in ('original', 'noyield'):
        for c in controls:
            for n in (64, 256):
                plan.append(dict(id=f"control-{variant}-{c['case']:03}-{n}", family='cp', schema='control',
                                 binary='control_' + variant, args=[str(c['case']), str(n)], env={},
                                 case=c['case'], iterations=n, samples=c['group'], ncu=n == 256,
                                 frontends=['ptx', 'sass-timing'] if variant == 'original' else ['sass-timing'],
                                 dimensions=c, smoke_skip=n == 64))
    for c in stores:
        for n in (64, 256):
            plan.append(dict(id=f"store-{c['case']:03}-{n}", family='tmem', schema='tmem',
                             binary='store_timing', args=[str(c['case']), str(n)], env={}, case=c['case'],
                             iterations=n, samples=c['warps'], ncu=n == 256, frontends=['ptx', 'sass-timing'], dimensions=c))
    (out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    head = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    (out / 'provenance.json').write_text(json.dumps(dict(source_head=head, native_measured=False,
                  sources={f.name: digest(f) for f in source.iterdir() if f.is_file()},
                  binaries={name: digest(out / name) for name in ['control_original', 'control_noyield', 'store_timing']}), indent=2) + '\n')
    (out / 'source.patch').write_bytes(subprocess.check_output(['git', '-C', str(root), 'diff', 'HEAD', '--binary']))
    run([a.cuda / 'bin/nvcc', '--version'], 'compiler.txt')
    shutil.copy2(source / 'README.md', out / 'README.md')
    def seal():
        (out / 'SHA256SUMS').write_text(''.join(digest(f) + '  ' + str(f.relative_to(out)) + '\n'
                  for f in sorted(out.rglob('*')) if f.is_file() and f.name != 'SHA256SUMS'))
    seal()
    try:
        subprocess.run([sys.executable, str(source / 'audit.py'), str(out), str(out / 'static-audit.json')], check=True)
    except subprocess.CalledProcessError:
        # A failed static gate must not look like a sealed deployment package.
        (out / 'SHA256SUMS').rename(out / 'FAILED-SHA256SUMS')
        raise
    seal()
    print(json.dumps(dict(cases=len(plan), ncu_full=sum(c['ncu'] for c in plan), native_measured=False)))


if __name__ == '__main__':
    main()
