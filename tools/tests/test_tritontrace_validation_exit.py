"""Exercise generated harness validation and process exit status without a GPU."""

import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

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


if __name__ == "__main__":
    unittest.main()
