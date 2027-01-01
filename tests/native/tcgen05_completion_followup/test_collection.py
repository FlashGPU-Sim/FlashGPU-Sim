#!/usr/bin/env python3
"""No-GPU collector fault injection: keep failures, continue, reject fake success."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

class CollectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        location = os.environ.get("TCGEN05_TEST_PACKAGE")
        if not location:
            raise unittest.SkipTest("Set TCGEN05_TEST_PACKAGE to the built package")
        cls.package = Path(location).resolve()
        sys.path.insert(0, str(cls.package))
        from schema import validate
        cls.validate = staticmethod(validate)

    def test_incomplete_or_duplicate_cta_cannot_pass(self):
        with tempfile.TemporaryDirectory() as t:
            work = Path(t)
            log = work / "run.log"
            case = dict(schema="tmem", case=4, iterations=64, samples=2)
            log.write_text("4,64,2,0,0,100,0\n4,64,2,1,0,101,0\n")
            self.assertTrue(self.validate(case, log, work)["passed"])
            for text in ("4,64,2,0,0,100,0\n", "4,64,2,0,0,100,0\n" * 2,
                         "4,64,2,0,0,100,0\n4,64,2,1,0,101,1\n",
                         "4,64,2,0,0,100,0\n4,256,2,1,0,101,0\n"):
                log.write_text(text)
                self.assertFalse(self.validate(case, log, work)["passed"])

    def test_native_failure_continues_and_empty_ncu_report_fails(self):
        with tempfile.TemporaryDirectory() as t:
            parent = Path(t)
            root, tools = parent / "package", parent / "tools"
            root.mkdir(); tools.mkdir()
            for name in ("collect.py", "schema.py", "collector_common.py"):
                shutil.copy2(self.package / name, root / name)
            def executable(path, source):
                path.write_text("#!/usr/bin/env python3\n" + source)
                path.chmod(0o755)
            executable(tools / "nvidia-smi", "print('NVIDIA B200')\n")
            executable(tools / "ncu", "import os, sys\n"
                       "assert '--export' not in sys.argv or 'CUDA_DISABLE_PTX_JIT' not in os.environ\n"
                       "print('fake NCU: deliberately produces no report')\n")
            executable(root / "probe", "import os, sys\n"
                       "assert os.environ.get('CUDA_DISABLE_PTX_JIT') == '1'\n"
                       "print('0,64,1,0,0,100,0')\n"
                       "raise SystemExit(2 if sys.argv[1]=='bad' else 0)\n")
            plan = [dict(id=name, family="tmem", binary="probe", args=[arg], env={}, schema="tmem",
                         case=0, iterations=64, samples=1, ncu=ncu)
                    for name, arg, ncu in (("failure", "bad", False), ("good", "ok", False),
                                           ("missing-report", "ok", True))]
            (root / "plan.json").write_text(json.dumps(plan))
            (root / "provenance.json").write_text("{}")
            (root / "SHA256SUMS").write_text("".join(hashlib.sha256(f.read_bytes()).hexdigest() + "  " + f.name + "\n"
                for f in sorted(root.iterdir()) if f.is_file()))
            env = dict(os.environ, PATH=str(tools) + ":" + os.environ["PATH"])
            dry = parent / "dry"
            check = subprocess.run([sys.executable, str(root / "collect.py"), str(dry), "--plan-only"], env=env, capture_output=True)
            self.assertEqual(check.returncode, 0, check.stderr)
            self.assertEqual(json.loads((dry / "report.json").read_text())["status"], "PLAN_ONLY_NO_GPU_ACCESSED")
            out = parent / "result"
            check = subprocess.run([sys.executable, str(root / "collect.py"), str(out), "--repetitions", "1"],
                                   env=env, capture_output=True)
            self.assertEqual(check.returncode, 1, check.stderr)
            result = json.loads((out / "report.json").read_text())
            self.assertEqual([c["status"] for c in result["cases"]],
                             ["NATIVE_FAILED", "COLLECTED_REVIEW_REQUIRED", "PROFILE_INCOMPLETE"])
            self.assertEqual(result["cases"][2]["ncu"]["returncode"], 0)
            self.assertTrue((out / "SHA256SUMS").exists())

    def test_control_checks_work_not_just_errors_field(self):
        with tempfile.TemporaryDirectory() as t:
            work = Path(t); log = work / "run.log"
            case = dict(schema="control", case=0, iterations=4, samples=1,
                        dimensions=dict(mode=1, gap=0))
            log.write_text("0,4,1,0,0,100,0,4,4664\n")
            self.assertTrue(self.validate(case, log, work)["passed"])
            for text in ("0,4,1,0,0,100,0,0,4664\n",  # Queries eliminated.
                         "0,4,1,0,0,100,0,4,4660\n"):  # Work eliminated.
                log.write_text(text)
                self.assertFalse(self.validate(case, log, work)["passed"])


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        os.environ["TCGEN05_TEST_PACKAGE"] = sys.argv.pop(1)
    unittest.main()
