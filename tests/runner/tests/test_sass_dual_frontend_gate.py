"""Keep failed dual-frontend evidence readable without touching linked inputs."""

import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ci"))
import tcgen05_dual


class Tcgen05ArtifactsTest(unittest.TestCase):
    def test_private_outputs_are_readable_and_symlink_targets_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            output.mkdir(mode=0o700)
            work = output / "ptx"
            work.mkdir(mode=0o700)
            artifact = work / "_app_cuda_version"
            artifact.write_text("133")
            artifact.chmod(0o600)
            runtime = root / "runtime"
            runtime.mkdir(mode=0o700)
            library = runtime / "libcudart.so"
            library.write_text("external input")
            library.chmod(0o600)
            (output / "library-link").symlink_to(library)
            (output / "directory-link").symlink_to(runtime, target_is_directory=True)

            tcgen05_dual.make_artifacts_readable(output)

            self.assertEqual(stat.S_IMODE(artifact.stat().st_mode), 0o644)
            for path in (output, work):
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o755)
            self.assertEqual(stat.S_IMODE(library.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(runtime.stat().st_mode), 0o700)

    def test_failure_keeps_original_exception_and_exposes_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = None
            failure = subprocess.CalledProcessError(1, ["dual-frontend"])

            def run(command, **kwargs):
                nonlocal artifact
                if command[0] == "make":
                    return subprocess.CompletedProcess(command, 0)
                output = Path(command[command.index("--output") + 1])
                artifact = output / "private.log"
                artifact.write_text("numerical failure")
                artifact.chmod(0o600)
                raise failure

            with patch.object(tcgen05_dual, "__file__", str(root / "tests/ci/tcgen05_dual.py")), \
                    patch.dict(os.environ, CUDA_INSTALL_PATH="/cuda", GPGPUSIM_CONFIG="test"), \
                    patch.object(tcgen05_dual.subprocess, "run", side_effect=run):
                with self.assertRaises(subprocess.CalledProcessError) as caught:
                    tcgen05_dual.run_suite("Fixture.*", 1, 1)
            self.assertIs(caught.exception, failure)
            self.assertEqual(stat.S_IMODE(artifact.stat().st_mode), 0o644)


if __name__ == "__main__":
    unittest.main()
