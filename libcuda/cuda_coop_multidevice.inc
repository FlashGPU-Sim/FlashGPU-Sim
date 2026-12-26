// Cooperative kernel launch entry points.
//
// cuLaunchCooperativeKernel forwards to the regular driver launch
// path (the cooperative grid synchronisation barrier is provided by
// the runtime launch machinery).  The multi-device form is modelled
// for the single simulated device: a one-element launch list is
// launched exactly like cuLaunchCooperativeKernel, while a list
// naming several devices fails closed with
// CUDA_ERROR_NOT_SUPPORTED rather than launching on one device and
// silently dropping the rest.

extern "C" {

CUresult CUDAAPI cuLaunchCooperativeKernel(
    CUfunction f, unsigned int gridDimX, unsigned int gridDimY,
    unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY,
    unsigned int blockDimZ, unsigned int sharedMemBytes, CUstream hStream,
    void **kernelParams) {
  if (f == NULL) return CUDA_ERROR_INVALID_HANDLE;
  return cuLaunchKernelInternal(f, gridDimX, gridDimY, gridDimZ, blockDimX,
                                blockDimY, blockDimZ, sharedMemBytes, hStream,
                                kernelParams, NULL);
}

CUresult CUDAAPI cuLaunchCooperativeKernelMultiDevice(
    CUDA_LAUNCH_PARAMS *launchParamsList, unsigned int numDevices,
    unsigned int flags) {
  if (launchParamsList == NULL || numDevices == 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (flags != 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (numDevices != 1) {
    return CUDA_ERROR_NOT_SUPPORTED;
  }
  const CUDA_LAUNCH_PARAMS &params = launchParamsList[0];
  if (params.function == NULL) return CUDA_ERROR_INVALID_HANDLE;
  return cuLaunchKernelInternal(params.function, params.gridDimX,
                                params.gridDimY, params.gridDimZ,
                                params.blockDimX, params.blockDimY,
                                params.blockDimZ, params.sharedMemBytes,
                                params.hStream, params.kernelParams, NULL);
}

}  // extern "C"
