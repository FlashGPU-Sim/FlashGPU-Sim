"""Reject cycle or tensor drift even when both numerical checks pass."""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ci"))
from check_sass_determinism import compare


class SassDeterminismGateTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.reference, self.candidate = root / "reference", root / "candidate"
        self.text = (
            "[ RUN      ] Fa3PrefillFp16MediumTest.H16D128CausalB16S512\n"
            "mode=execution-driven SASS timing simulation\n"
            "gpu_kernel_sim_cycle[1] = 96905\n"
            "FA3 reference PASS: H16D128CausalB16S512 O and LSE\n"
            "FA3 tensor digests: H16D128CausalB16S512 "
            "O=0123456789abcdef LSE=fedcba9876543210\n"
            "[  PASSED  ] 1 test.\n")
        self.reference.write_text(self.text)

    def check(self, candidate):
        self.candidate.write_text(candidate)
        with contextlib.redirect_stdout(io.StringIO()):
            compare([self.reference, self.candidate])

    def test_accepts_identical_outputs(self):
        self.check(self.text)

    def test_rejects_single_cycle_drift(self):
        with self.assertRaisesRegex(ValueError, "nondeterministic"):
            self.check(self.text.replace("96905", "96906"))

    def test_rejects_changed_output_or_lse(self):
        for digest in ("0123456789abcdef", "fedcba9876543210"):
            with self.subTest(digest=digest), self.assertRaisesRegex(
                    ValueError, "nondeterministic"):
                self.check(self.text.replace(digest, "0000000000000001"))

    def test_rejects_missing_digest_or_failed_validation(self):
        for token in ("FA3 tensor digests:", "FA3 reference PASS:",
                      "[  PASSED  ] 1 test.", "execution-driven SASS"):
            with self.subTest(token=token), self.assertRaisesRegex(
                    ValueError, "incomplete"):
                self.check(self.text.replace(token, "missing"))

    def test_rejects_multiple_results(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.check(self.text + self.text)


if __name__ == "__main__":
    unittest.main()
