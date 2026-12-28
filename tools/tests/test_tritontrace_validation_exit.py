"""Exercise generated harness validation and process exit status without a GPU."""

import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import os

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from TritonTrace.harness import HarnessGenerator
from TritonTrace.session import ArgumentInfo, KernelBinaryInfo, KernelLaunchInfo, TrackingSession


CUDA_STUBS = r"""
#pragma once
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#define CUDA_VERSION 12080
typedef int CUresult;
typedef int CUdevice;
typedef int CUcontext;
typedef int CUmodule;
typedef int CUfunction;
typedef int cudaError_t;
enum { CUDA_SUCCESS = 0, cudaSuccess = 0, cudaMemcpyDeviceToHost = 1,
       cudaMemcpyHostToDevice = 2 };
inline int cuInit(int) { return 0; }
inline int cuDeviceGet(CUdevice *d, int) { *d = 0; return 0; }
inline int cuCtxCreate(CUcontext *c, int, CUdevice) { *c = 0; return 0; }
inline int cuModuleLoad(CUmodule *m, const char *) { *m = 0; return 0; }
inline int cuModuleGetFunction(CUfunction *f, CUmodule, const char *) { *f = 0; return 0; }
inline int cuGetErrorString(int, const char **s) { *s = ""; return 0; }
inline int cuLaunchKernel(CUfunction, int, int, int, int, int, int, int, int,
                          void **, void **) { return 0; }
inline int cuCtxSynchronize() { return 0; }
inline int cuModuleUnload(CUmodule) { return 0; }
inline int cuCtxDestroy(CUcontext) { return 0; }
inline int cudaMalloc(void **p, size_t n) { *p = malloc(n); return *p ? 0 : 1; }
inline int cudaMemcpy(void *d, const void *s, size_t n, int) { memcpy(d, s, n); return 0; }
inline int cudaFree(void *p) { free(p); return 0; }
inline const char *cudaGetErrorString(int) { return ""; }
"""


class GeneratedHarnessExitTest(unittest.TestCase):
    def test_matching_mismatching_and_multiple_outputs(self):
        compiler = shutil.which("c++")
        if not compiler:
            self.skipTest("C++ compiler is unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = TrackingSession(root, save_binaries=True, capture_args=True,
                                      mode="online", target_name=None)
            ptx = root / "kernel.ptx"
            ptx.write_text(".version 8.0\n.target sm_90\n")
            arguments = []
            expected_files = []
            for index, value in enumerate((1.0, 2.0)):
                input_file = session.data_dir / f"input{index}.bin"
                expected_file = session.data_dir / f"output{index}.bin"
                input_file.write_bytes(struct.pack("f", value))
                expected_file.write_bytes(struct.pack("f", value))
                expected_files.append(expected_file)
                arguments.append(ArgumentInfo(index, f"arg{index}", "tensor",
                                              dtype="float32", shape=(1,),
                                              data_file=str(input_file),
                                              output_file=str(expected_file),
                                              size_bytes=4))
            kernel = KernelBinaryInfo("kernel", "12345678", str(ptx), str(ptx),
                                      "", {}, "")
            launch = KernelLaunchInfo("", "kernel", "12345678", (1, 1, 1),
                                      (1, 1, 1), 0, 1, 1, arguments, 1)
            HarnessGenerator(session).generate_launch_harness(
                kernel, launch, validate_outputs=True)

            headers = root / "headers"
            headers.mkdir()
            (headers / "cuda.h").write_text(CUDA_STUBS)
            (headers / "cuda_runtime.h").write_text('#include "cuda.h"\n')
            harness = session.launchers_dir / "kernel_launch1_harness.cu"
            executable = session.launchers_dir / "kernel_launch1"
            subprocess.run([compiler, "-std=c++17", "-I", str(headers), "-x",
                            "c++", str(harness), "-o", str(executable), "-lm"],
                           check=True, capture_output=True, text=True)

            def run():
                return subprocess.run([str(executable)], capture_output=True, text=True)

            result = run()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            expected_files[0].write_bytes(struct.pack("f", 99.0))
            result = run()
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("Validation FAILED for arg[0]", result.stdout)
            self.assertIn("Validation PASSED for arg[1]", result.stdout)

    def test_sweep_records_failed_launch_and_continues(self):
        script = (Path(__file__).resolve().parents[2] /
                  "tests/dsl/triton/validation/sweep_tests.sh")
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("Bash is unavailable")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            validation_dir = repo / "tests/dsl/triton/validation"
            validation_dir.mkdir(parents=True)
            script = validation_dir / "sweep_tests.sh"
            shutil.copy2(
                Path(__file__).resolve().parents[2] /
                "tests/dsl/triton/validation/sweep_tests.sh", script
            )
            config_dir = repo / "configs/SM120_RTX5090"
            config_dir.mkdir(parents=True)
            source_config_dir = (Path(__file__).resolve().parents[2] /
                                 "configs/SM120_RTX5090")
            for name in ("gpgpusim.config", "config_ampere_islip.icnt",
                         "sass_primary_hints.rules"):
                shutil.copy2(source_config_dir / name, config_dir / name)
            (repo / "setup_environment").write_text(
                "export GPGPUSIM_SETUP_ENVIRONMENT_WAS_RUN=1\n"
            )
            tracking = root / "tracking" / "test_tma_gemm"
            for value, body in (
                (128, "echo 'Validation FAILED for arg[0]'; exit 1"),
                (192, "echo 'Validation PASSED for arg[0]'; exit 1"),
                (256, "echo 'Validation PASSED for arg[0]'; exit 0"),
            ):
                launcher_dir = tracking / f"size_{value}" / "launchers"
                launcher_dir.mkdir(parents=True)
                launcher = launcher_dir / "kernel_tma_gemm_launch1"
                launcher.write_text(f"#!/usr/bin/env bash\n{body}\n")
                launcher.chmod(0o755)

            cuda = root / "cuda"
            cuda.mkdir()

            env = os.environ.copy()
            env["CUDA_INSTALL_PATH"] = str(cuda)
            env["TRITON_TRACKING_ROOT"] = str(root / "tracking")
            env.pop("GPGPUSIM_POWER_MODEL", None)
            result = subprocess.run(
                [bash, str(script), "tma_gemm", "run", "128", "192", "256"],
                env=env, capture_output=True, text=True, timeout=30,
            )

            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("Running GPGPU-Sim for size=256", result.stdout,
                          result.stdout + result.stderr)
            summary = tracking / "results" / "sim-log" / "summary.csv"
            self.assertTrue(summary.exists(), result.stdout + result.stderr)
            rows = summary.read_text().splitlines()
            self.assertTrue(any(row.startswith("128,128,128,") and row.endswith(",FAILED")
                                for row in rows), rows)
            self.assertTrue(any(row.startswith("192,192,192,") and row.endswith(",FAILED")
                                for row in rows), rows)
            self.assertTrue(any(row.startswith("256,256,256,") and row.endswith(",PASSED")
                                for row in rows), rows)


if __name__ == "__main__":
    unittest.main()
