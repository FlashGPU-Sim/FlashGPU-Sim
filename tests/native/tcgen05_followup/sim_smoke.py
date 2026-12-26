#!/usr/bin/env python3
"""Functional smoke for the exact timing device image, not B200 calibration."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=int)
    parser.add_argument('--package', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--runtime-library-dir', type=Path)
    parser.add_argument('--short-iterations', type=int, default=4)
    parser.add_argument('--timeout', type=int, default=900)
    args = parser.parse_args()
    if not 1 <= args.short_iterations <= 1024 or args.timeout < 1 or (args.case is not None and not 0 <= args.case < 20):
        parser.error('Invalid iteration, timeout or case range')
    root = Path(__file__).resolve().parents[3]
    package, output = args.package.resolve(), args.output.resolve()
    output.mkdir(exist_ok=False, parents=True)
    cuda = Path(os.environ['CUDA_INSTALL_PATH'])
    library = ((args.runtime_library_dir.resolve() if args.runtime_library_dir else
                root / 'lib' / os.environ['GPGPUSIM_CONFIG']) / 'libcudart.so')
    binary = package / 'timing-sim'
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    report = dict(binary_sha256=sha(binary), runtime_sha256=sha(library), runtime=str(library),
                  short_iterations=args.short_iterations, runs={})
    aliases = output / 'runtime'
    aliases.mkdir()
    for name in ('libcudart.so', 'libcudart.so.13'):
        (aliases / name).symlink_to(library)
    for frontend in ('ptx', 'sass-timing'):
        work = output / frontend
        shutil.copytree(root / 'configs/SM100_B200', work)
        with (work / 'gpgpusim.config').open('a') as config:
            config.write(f'\n-gpgpu_execution_frontend {frontend}\n'
                         '-gpgpu_ptx_reorder 0\n-gpgpu_ptx_reorder_sass_guided 0\n'
                         '-gpgpu_n_clusters 2\n-gpgpu_n_cores_per_cluster 4\n'
                         '-gpgpu_dsm_enable 1\n')
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(('FLASHGPU_SASS_', 'PTX_SIM_'))}
        env['LD_LIBRARY_PATH'] = str(aliases) + ':' + env.get('LD_LIBRARY_PATH', '')
        env['OMP_NUM_THREADS'] = '4'
        env.pop('TCGEN05_PROBE_CASE', None)
        if args.case is not None: env['TCGEN05_PROBE_CASE'] = str(args.case)
        if frontend == 'ptx':
            subprocess.run([str(cuda / 'bin/cuobjdump'), '-xptx', 'all', str(binary)],
                           cwd=work, check=True, stdout=subprocess.DEVNULL)
            env['PTX_SIM_USE_PTX_FILE'] = '1'
        else:
            env.update(FLASHGPU_SASS_AUTO='1', FLASHGPU_SASS_TIMING='1',
                       FLASHGPU_SASS_ARCH='sm100', FLASHGPU_SASS_BINARY=str(binary),
                       FLASHGPU_SASS_PYTHON=shutil.which('python3'),
                       FLASHGPU_SASS_NVDISASM=str(cuda / 'bin/nvdisasm'),
                       FLASHGPU_SASS_CUOBJDUMP=str(cuda / 'bin/cuobjdump'),
                       FLASHGPU_SASS_DECODE_TOOL=str(root / 'src/gpgpu-sim/flash/sass/tools/dump_kernel_sassir.py'))
        start = time.monotonic()
        log = output / f'{frontend}.log'
        command = ['bash', '-c', 'set -e; ulimit -c 0; cd "$1"; '
                   'source setup_environment release >/dev/null; cd "$2"; '
                   'export LD_LIBRARY_PATH="$3:$LD_LIBRARY_PATH"; shift 3; exec timeout "$@"',
                   'sim', str(root), str(work), str(aliases), str(args.timeout),
                   str(binary), '1', str(args.short_iterations)]
        (work / 'command.json').write_text(json.dumps(command, indent=2) + '\n')
        with log.open('w') as f:
            run = subprocess.run(command, cwd=work,
                                 env=env, stdout=f, stderr=subprocess.STDOUT)
        content = log.read_text()
        rows = [list(map(int, line.split(','))) for line in content.splitlines()
                if re.fullmatch(r'\d+(?:,\d+){9}', line)]
        cycles = re.findall(r'^gpu_sim_cycle = (\d+)', content, re.M)
        launches = 1 if args.case is not None else 20
        mode = ('mode=execution-driven SASS timing simulation' in content if frontend == 'sass-timing'
                else 'GPGPU-Sim PTX: Parsing' in content)
        passed = mode and run.returncode == 0 and len(rows) == 2 * launches and len(cycles) == launches and all(r[-1] == 0 for r in rows)
        report['runs'][frontend] = dict(passed=passed, returncode=run.returncode,
            rows=rows, cycles=cycles, seconds=time.monotonic() - start)
        assert sha(binary) == report['binary_sha256'] and sha(library) == report['runtime_sha256']
        (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        print(frontend, 'passed=', passed, flush=True)
    if not all(r['passed'] for r in report['runs'].values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
