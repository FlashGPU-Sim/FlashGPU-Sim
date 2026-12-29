#!/usr/bin/env python3
"""Compile tiny fixtures with the real standard-test rules; no GPU is needed."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class TestHeaderDependencies(unittest.TestCase):
    def check_compiler(self, suffix):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ('src/unit', 'external', 'arch'):
                (root / name).mkdir(parents=True)
            for name in ('arch/probe.toml', 'manifest.py'):
                (root / name).touch()
            source = f'src/unit/probe.{suffix}'
            (root / source).write_text('#include "outer.h"\nint probe() { return VALUE; }\n')
            outer = root / 'external/outer.h'
            inner = root / 'external/inner.h'
            outer.write_text('#include "inner.h"\n')
            inner.write_text('#define VALUE 17\n')
            obj = Path(f'obj/probe/unit/probe.{suffix}.o')
            (root / 'Makefile').write_text(f'''
.DEFAULT_GOAL := {obj}
ARCHITECTURES := probe
ARCH_TEST_GROUPS_probe := unit
TEST_GROUP_SOURCES_probe_unit := {source}
TEST_SRC_DIR := src
OBJ_DIR := obj
BIN_DIR := bin
TOP_MAKEFILE := Makefile
ARCH_MANIFEST_SCRIPT := manifest.py
CXX := g++
NVCC := nvcc
CXXFLAGS := -O2
BASE_NVCCFLAGS := -O2
INCLUDES := -Iexternal
include {ROOT / 'tests/make/build.mk'}
''')

            def build():
                run = subprocess.run(['make', '--no-print-directory', str(obj)],
                                     cwd=root, text=True, capture_output=True)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                return hashlib.sha256((root / obj).read_bytes()).hexdigest()

            first = build()
            stamp = (root / obj).stat().st_mtime_ns
            self.assertEqual(build(), first)
            self.assertEqual((root / obj).stat().st_mtime_ns, stamp)
            inner.write_text('#define VALUE 29\n')
            # Deterministic freshness without sleeping or relying on clock granularity.
            os.utime(inner, ns=(stamp + 1_000_000, stamp + 1_000_000))
            changed = build()
            self.assertNotEqual(changed, first, 'transitive header did not rebuild the object')
            self.assertTrue(Path(str(root / obj) + '.d').is_file())
            stamp = (root / obj).stat().st_mtime_ns
            (root / 'external/unrelated.h').write_text('// not included\n')
            self.assertEqual(build(), changed)
            self.assertEqual((root / obj).stat().st_mtime_ns, stamp)
            # Removed includes must not leave fatal prerequisites in the old depfile.
            outer.write_text('#define VALUE 31\n')
            inner.unlink()
            os.utime(outer, ns=(stamp + 1_000_000, stamp + 1_000_000))
            self.assertNotEqual(build(), changed)

    def test_cxx_transitive_headers(self):
        self.check_compiler('cc')

    @unittest.skipUnless(shutil.which('nvcc'), 'nvcc is required for CUDA dependency checks')
    def test_nvcc_transitive_headers(self):
        self.check_compiler('cu')


if __name__ == '__main__':
    if any(os.environ.get(key, '').lower() == 'true' for key in ('CI', 'GITHUB_ACTIONS')):
        missing = [tool for tool in ('make', 'g++', 'nvcc') if not shutil.which(tool)]
        if missing:
            raise SystemExit('Missing CI build tools: ' + ', '.join(missing))
    unittest.main()
