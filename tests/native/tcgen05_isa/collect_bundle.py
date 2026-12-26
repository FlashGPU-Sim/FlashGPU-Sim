#!/usr/bin/env python3
"""Entry point installed at the root of a qualified B200 collection bundle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--ncu', default='ncu')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    out = args.output.resolve()
    if out.is_relative_to(root):
        parser.error('Keep collected data outside the immutable bundle')
    readiness = json.loads((root / 'PREPARATION.json').read_text())
    commands = [
        [sys.executable, str(root / 'correctness/collect_correctness.py'), str(out / 'correctness')],
        [sys.executable, str(root / 'timing/collect_timing.py'), str(out / 'timing')],
        [sys.executable, str(root / 'followup/collect_timing.py'), str(out / 'followup')],
    ]
    for command in commands:
        command += ['--ncu', args.ncu]
        if args.plan_only:
            command.append('--plan-only')
    if not args.plan_only and readiness['status'] != 'READY_FOR_B200':
        parser.error('Preparation gates are incomplete; do not start GPU collection yet')
    if not args.plan_only:
        for line in (root / 'SHA256SUMS').read_text().splitlines():
            expected, name = line.split('  ', 1)
            file = (root / name).resolve()
            if not file.is_relative_to(root) or digest(file) != expected:
                raise RuntimeError('Bundle hash mismatch: ' + name)
    out.mkdir(parents=True, exist_ok=False)
    report = dict(status='RUNNING', bundle=str(root), preparation=readiness, phases=[])

    def save():
        temp = out / 'report.tmp'
        temp.write_text(json.dumps(report, indent=2) + '\n')
        temp.replace(out / 'report.json')

    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('FLASHGPU_', 'PTX_SIM_')) and k not in ('LD_PRELOAD', 'LD_LIBRARY_PATH')}
    # Keep interpreter caches out of the versioned package on the remote host.
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    save()
    for index, command in enumerate(commands):
        # A failed experimental family must not discard the rest of the rented
        # GPU session. Each child bounds its own profiler/workload process group.
        with (out / f'phase-{index}.log').open('w') as log:
            code = subprocess.call(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        report['phases'].append(dict(command=command, returncode=code))
        save()
    report['status'] = ('PLAN_ONLY_NO_GPU_ACCESSED' if args.plan_only else 'COLLECTED_REVIEW_REQUIRED')
    save()
    (out / 'SHA256SUMS').write_text(''.join(digest(f) + '  ' + str(f.relative_to(out)) + '\n'
        for f in sorted(out.rglob('*')) if f.is_file() and f.name != 'SHA256SUMS'))
    return int(any(phase['returncode'] for phase in report['phases']))


if __name__ == '__main__':
    raise SystemExit(main())
