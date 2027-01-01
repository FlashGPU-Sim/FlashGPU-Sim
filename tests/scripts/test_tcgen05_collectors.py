#!/usr/bin/env python3
"""Exercise collection failure propagation without a GPU or NCU installation."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
ISA = ROOT / 'tests/native/tcgen05_isa'
sys.path.insert(0, str(ISA))


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class CollectionTests(unittest.TestCase):
    def exercise(self, followup, missing_profile=False, bad_native=False):
        directory = 'tcgen05_followup' if followup else 'tcgen05_isa'
        collector = module(ROOT / 'tests/native' / directory / 'collect_timing.py', directory)
        calls = []
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'results'

            def run(command, log, env, timeout):
                calls.append(command)
                index = int(env.get('TCGEN05_PROBE_CASE', 0))
                name = Path(command[0]).name
                contents = ''
                if name == 'copy_timing':
                    contents = f'{index},0,8,1,1,0,{64 if index == 0 else 256},0,0,0,100,0,0\n'
                elif name == 'timing':
                    n = 64 if index < 10 else 256
                    contents = ''.join(f'0,1,0,1,{n},0,{rank},0,100,0\n' for rank in (0, 1))
                elif name == 'allocation_pressure':
                    contents = ''.join(f'{col},{grid},10,0,{cta},{n},0,1,2,12,13\n'
                        for col in (128, 256, 512) for grid in (1, 4)
                        for cta in range(grid) for n in range(3))
                if '--export' in command and not missing_profile:
                    Path(command[command.index('--export') + 1] + '.ncu-rep').write_bytes(b'profile')
                log.write_text(contents)
                return dict(returncode=1 if bad_native and index == 0 and
                            name in ('timing', 'copy_timing') else 0)

            args = ['collect', str(output)]
            rows = [('copy_timing', {'case': str(i), 'iterations': str(n), 'group': '1'})
                    for i, n in enumerate((64, 256))]
            with patch.object(sys, 'argv', args), patch.object(collector, 'run', run), \
                 patch.object(collector, 'verify_package', return_value=[]), \
                 patch.object(collector.shutil, 'which', return_value='/mock/ncu'):
                if followup:
                    code = collector.main()
                else:
                    with patch.object(collector, 'cases', return_value=rows):
                        code = collector.main()
            import json
            result = json.loads((output / 'report.json').read_text())
            self.assertEqual(code, int(missing_profile or bad_native))
            self.assertEqual(len(result['cases']), 20 if followup else 2)
            self.assertEqual(result['status'], 'COMPLETE_WITH_FAILURES' if code else 'COLLECTED_REVIEW_REQUIRED')
            # A failure in the first case must not suppress later measurements.
            self.assertTrue(any(Path(c[0]).name == ('timing' if followup else 'copy_timing')
                                for c in calls[3:]))

    def test_complete_collection(self):
        for followup in (False, True):
            with self.subTest(followup=followup):
                self.exercise(followup)

    def test_successful_profiler_exit_without_report_is_failure(self):
        for followup in (False, True):
            with self.subTest(followup=followup):
                self.exercise(followup, missing_profile=True)

    def test_failed_native_case_keeps_collecting(self):
        for followup in (False, True):
            with self.subTest(followup=followup):
                self.exercise(followup, bad_native=True)

    def test_allocation_rejects_missing_round_and_unbounded_address(self):
        collector = module(ROOT / 'tests/native/tcgen05_followup/collect_timing.py', 'allocation')
        rows = [f'{col},{grid},10,0,{cta},{n},0,1,2,12,13\n'
                for col in (128, 256, 512) for grid in (1, 4)
                for cta in range(grid) for n in range(3)]
        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / 'allocation.csv'
            log.write_text(''.join(rows))
            self.assertTrue(collector.allocation_samples_valid(log))
            log.write_text(''.join(rows[:-1]))
            self.assertFalse(collector.allocation_samples_valid(log))
            rows[-1] = rows[-1].replace(',0,1,2,12,13', ',512,1,2,12,13')
            log.write_text(''.join(rows))
            self.assertFalse(collector.allocation_samples_valid(log))


if __name__ == '__main__':
    unittest.main()
