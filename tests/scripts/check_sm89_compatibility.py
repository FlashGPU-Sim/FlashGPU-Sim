#!/usr/bin/env python3
"""Build standalone SM89 probes and check BF16 bits and partition mapping.

Run from a shell configured with this checkout's setup_environment:
  python3 tests/scripts/check_sm89_compatibility.py --out /absolute/new/run-dir

Requires CUDA 12.8 and an SM89 GPU for the native BF16 reference. No model
captures, weights, NumPy or PyTorch are needed. Sources are compiled directly;
this entry point does not use the SM90+ integration architecture manifests.
The checks cover BF16 conversions/FMA and strided-copy correctness/mapping;
they do not isolate SIN/RCP latency or blocked-wait release timing.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    'bf16-probe': ROOT / 'tests/src/microbench/bf16/bf16_conversion_fma_probe.cu',
    'strided-copy': ROOT / 'tests/src/microbench/cp_async/cp_async_strided_copy_bench.cu',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command, cwd, env, log):
    with log.open('w') as output:
        subprocess.run([str(x) for x in command], cwd=cwd, env=env,
                       stdout=output, stderr=subprocess.STDOUT, check=True, timeout=1800)
    return log.read_text(errors='replace')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--threads', type=int, choices=range(1, 33), default=1,
                        metavar='1..32', help='simulator OpenMP threads (default: 1)')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    if Path(os.environ.get('GPGPUSIM_ROOT', '/')).resolve() != ROOT:
        raise RuntimeError('Source this checkout\'s setup_environment first')
    cuda = Path(os.environ['CUDA_INSTALL_PATH']).resolve()
    library = ROOT / 'lib' / os.environ['GPGPUSIM_CONFIG'] / 'libcudart.so'
    simenv = os.environ.copy()
    simenv['OMP_NUM_THREADS'] = str(args.threads)
    native = simenv.copy()
    native['LD_LIBRARY_PATH'] = str(cuda / 'lib64')
    native.pop('LD_PRELOAD', None)
    for key in list(native):
        if key.startswith(('GPGPUSIM_', 'PTX_SIM_')):
            native.pop(key)
    for name, source in SOURCES.items():
        run([cuda / 'bin/nvcc', '-std=c++17', '-O3', '-lineinfo', '--cudart', 'shared',
             '-gencode', 'arch=compute_89,code=sm_89',
             '-gencode', 'arch=compute_89,code=compute_89',
             source, '-o', out / name], out, simenv, out / (name + '-build.log'))
        linked = subprocess.check_output(['ldd', str(out / name)], env=simenv, text=True)
        loaded = re.findall(r'=> (\S+)', linked)
        if not any(Path(path).resolve() == library.resolve() for path in loaded):
            raise RuntimeError('Probe did not load the target simulator: ' + linked)
        (out / (name + '-ldd.txt')).write_text(linked)
    run([out / 'bf16-probe', out / 'native.bin'], out, native, out / 'native-bf16.log')
    config_dir = ROOT / 'configs/SM89_RTX4070_Laptop'
    base = (config_dir / 'gpgpusim.config').read_text()
    overlay = (config_dir / 'prefill-ipoly.config').read_text()
    result = {'simulator_sha256': sha(library), 'base_config_sha256': sha(config_dir / 'gpgpusim.config'),
              'overlay_sha256': sha(config_dir / 'prefill-ipoly.config'), 'cases': {}}
    for mode, config in [('baseline', base + '\n-gpgpu_ptx_register_allocator 0\n'),
                         ('ipoly', base + '\n' + overlay)]:
        case = {}
        for name, command in [('bf16', [out / 'bf16-probe', out / (mode + '.bin')]),
                              ('stride', [out / 'strided-copy', '4', '32', '1', '4', '36', '3072', '16', '1'])]:
            folder = out / mode / name
            folder.mkdir(parents=True)
            (folder / 'gpgpusim.config').write_text(config)
            log = run(command, folder, simenv, folder / 'simulation.log')
            cycles = re.findall(r'^gpu_tot_sim_cycle\s*=\s*(\d+)', log, re.M)
            if not cycles or int(cycles[-1]) <= 0:
                raise RuntimeError('No complete simulation cycles')
            case[name + '_cycles'] = int(cycles[-1])
            if name == 'stride':
                probe = re.search(r'^PROBE,.*$', log, re.M)
                if not probe:
                    raise RuntimeError('Missing checked strided-copy result')
                case['probe'] = probe.group(0)
                case['stride_clock64_median'] = int(probe.group(0).split(',')[10])
        if (out / (mode + '.bin')).read_bytes() != (out / 'native.bin').read_bytes():
            raise RuntimeError('BF16 native/simulator bit mismatch: ' + mode)
        case['bf16_native_bitwise_equal'] = True
        result['cases'][mode] = case
        (out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    if result['cases']['ipoly']['stride_clock64_median'] >= result['cases']['baseline']['stride_clock64_median']:
        raise RuntimeError('IPOLY did not reduce the strided-copy median')
    result['passed'] = True
    (out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
