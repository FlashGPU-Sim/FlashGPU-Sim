#!/usr/bin/env python3
"""Exercise real make/makedepend rules without a CUDA build or source mutation."""
import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]

class OpcodeBuildDependencies(unittest.TestCase):
    def test_generated_parser_objects_rebuild_after_opcode_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'src/cuda-sim'
            out = root / 'objects/cuda-sim'
            src.mkdir(parents=True)
            out.mkdir(parents=True)
            shutil.copy2(ROOT / 'version_detection.mk', root / 'version_detection.mk')
            for name in ['Makefile', 'ptx.y', 'ptx.l', 'opcodes.h', 'opcodes.def']:
                shutil.copy2(ROOT / 'src/cuda-sim' / name, src / name)
            (src / 'placeholder.cc').touch()
            (out / 'Makefile.makedepend').touch()
            stamp = time.time() - 100
            for file in src.iterdir():
                os.utime(file, (stamp - 10, stamp - 10))
            for stem in ['ptx.tab', 'lex.ptx_']:
                for ext in ['c', 'o']:
                    file = out / (stem + '.' + ext)
                    file.touch()
                    os.utime(file, (stamp, stamp))
            for header in [None, 'opcodes.h', 'opcodes.def']:
                with self.subTest(header=header or 'unchanged'):
                    if header:
                        os.utime(src / header, (stamp + 10, stamp + 10))
                    for stem in ['ptx.tab', 'lex.ptx_']:
                        result = subprocess.run([
                            'make', '-nr', '-o', 'depend', str(out / (stem + '.o')),
                            'SIM_OBJ_FILES_DIR=' + str(out.parent), 'CPP=echo',
                            # Dry-run fixtures need no compiler or CUDA toolkit.
                            'GPGPUSIM_ROOT=', 'CUDA_VERSION_STRING=12.8',
                            'CC_VERSION=0.0.0',
                            'CUDA_INSTALL_PATH=' + os.environ.get('CUDA_INSTALL_PATH', '/usr/local/cuda'),
                        ], cwd=src, text=True, capture_output=True)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        commands = [shlex.split(line) for line in result.stdout.splitlines()
                                    if ' -c ' in line]
                        if header:
                            self.assertEqual(len(commands), 1, result.stdout)
                            self.assertIn(str(out / (stem + '.c')), commands[0])
                            self.assertIn('-o', commands[0])
                            self.assertEqual(commands[0][commands[0].index('-o') + 1],
                                             str(out / (stem + '.o')))
                        else:
                            self.assertEqual(commands, [], result.stdout)
                    if header:
                        os.utime(src / header, (stamp - 10, stamp - 10))

    def test_flash_handler_transitive_opcode_dependencies(self):
        if not shutil.which('makedepend'):
            self.skipTest('makedepend is required by the simulator build')
        with tempfile.TemporaryDirectory() as tmp:
            for name in ['elect', 'ld_st_matrix', 'mbarrier', 'tensormap', 'tma']:
                with self.subTest(handler=name):
                    dep = Path(tmp) / (name + '.mk')
                    dep.touch()
                    result = subprocess.run([
                        'makedepend', '-f' + str(dep), 'flash/' + name + '.cc'
                    ], cwd=ROOT / 'src/gpgpu-sim', text=True, capture_output=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    text = dep.read_text()
                    prerequisites = []
                    for line in text.replace('\\\n', ' ').splitlines():
                        target, separator, dependencies = line.partition(':')
                        if separator and target.strip() == 'flash/' + name + '.o':
                            prerequisites.extend(Path(item).name for item in dependencies.split())
                    self.assertIn('opcodes.h', prerequisites, text)
                    self.assertIn('opcodes.def', prerequisites, text)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--require-tools', action='store_true',
                        help='fail instead of allowing missing build tools in CI')
    options, test_args = parser.parse_known_args()
    in_ci = any(os.environ.get(name, '').lower() == 'true'
                for name in ('CI', 'GITHUB_ACTIONS'))
    if options.require_tools or in_ci:
        missing = [tool for tool in ('make', 'makedepend') if not shutil.which(tool)]
        if missing:
            parser.error('required build tools not found: ' + ', '.join(missing))
        version = subprocess.run(['make', '--version'], text=True, capture_output=True)
        if version.returncode != 0 or not version.stdout.startswith('GNU Make'):
            parser.error('GNU make is required')
    unittest.main(argv=[sys.argv[0]] + test_args)
