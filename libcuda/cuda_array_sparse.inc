// Sparse / plane / memory-requirement queries for CUDA arrays:
// cuArrayGetSparseProperties, cuArrayGetPlane,
// cuArrayGetMemoryRequirements and the cudaArray* runtime twins.
//
// Simulated arrays are dense allocations.  They are reported as a
// single mip tail covering the whole array (tile extent = array
// extent, miptailSize = array size, SingleMipTail flag), which is
// the sparse description a mapping of the entire array needs.
// Memory requirements round the array size up to the 64 KiB sparse
// mapping granule.  Arrays have one plane in this model, so plane 0
// is the array itself and any other plane index is invalid.

namespace {

const size_t kFlashArrayGranule = 64 * 1024;

// Layout-identical to CUDA_ARRAY_SPARSE_PROPERTIES /
// cudaArraySparseProperties (the vendored driver header predates the
// driver spelling).
struct FlashArraySparseProperties {
  struct {
    unsigned int width;
    unsigned int height;
    unsigned int depth;
  } tileExtent;
  unsigned int miptailFirstLevel;
  unsigned long long miptailSize;
  unsigned int flags;
  unsigned int reserved[4];
};

// Layout-identical to CUDA_ARRAY_MEMORY_REQUIREMENTS /
// cudaArrayMemoryRequirements.
struct FlashArrayMemoryRequirements {
  size_t size;
  size_t alignment;
  unsigned int reserved[4];
};

bool flash_array_sparse_properties(struct cudaArray *array,
                                   FlashArraySparseProperties *out) {
  if (array == NULL || out == NULL) return false;
  memset(out, 0, sizeof(*out));
  out->tileExtent.width = array->width > 0 ? (unsigned int)array->width : 1;
  out->tileExtent.height =
      array->height > 0 ? (unsigned int)array->height : 1;
  out->tileExtent.depth = 1;
  out->miptailFirstLevel = 0;
  out->miptailSize = array->size > 0 ? (unsigned long long)array->size : 0;
  out->flags = 0x1;  // SingleMipTail
  return true;
}

bool flash_array_memory_requirements(struct cudaArray *array,
                                     FlashArrayMemoryRequirements *out) {
  if (array == NULL || out == NULL) return false;
  memset(out, 0, sizeof(*out));
  size_t size = array->size > 0 ? (size_t)array->size : 0;
  out->alignment = kFlashArrayGranule;
  out->size = (size + kFlashArrayGranule - 1) / kFlashArrayGranule *
              kFlashArrayGranule;
  return true;
}

bool flash_array_plane(struct cudaArray **plane, struct cudaArray *array,
                       unsigned int plane_idx) {
  if (plane == NULL || array == NULL) return false;
  if (plane_idx != 0) return false;
  *plane = array;
  return true;
}

}  // namespace

extern "C" {

// Driver API.  CUarray is the same object as cudaArray_t here.
CUresult CUDAAPI cuArrayGetSparseProperties(
    FlashArraySparseProperties *sparseProperties, CUarray array) {
  if (!flash_array_sparse_properties((struct cudaArray *)array,
                                     sparseProperties)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuArrayGetPlane(CUarray *pPlaneArray, CUarray hArray,
                                 unsigned int planeIdx) {
  struct cudaArray *plane = NULL;
  if (!flash_array_plane(&plane, (struct cudaArray *)hArray, planeIdx)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *pPlaneArray = (CUarray)plane;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuArrayGetMemoryRequirements(
    FlashArrayMemoryRequirements *memoryRequirements, CUarray array,
    CUdevice device) {
  if (device != 0) return CUDA_ERROR_INVALID_DEVICE;
  if (!flash_array_memory_requirements((struct cudaArray *)array,
                                       memoryRequirements)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  return CUDA_SUCCESS;
}

// Runtime API.
cudaError_t CUDARTAPI cudaArrayGetSparseProperties(
    struct cudaArraySparseProperties *sparseProperties,
    cudaArray_t array) {
  if (!flash_array_sparse_properties(
          (struct cudaArray *)array,
          (FlashArraySparseProperties *)sparseProperties)) {
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaArrayGetPlane(cudaArray_t *pPlaneArray,
                                        cudaArray_t hArray,
                                        unsigned int planeIdx) {
  struct cudaArray *plane = NULL;
  if (pPlaneArray == NULL ||
      !flash_array_plane(&plane, (struct cudaArray *)hArray, planeIdx)) {
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  *pPlaneArray = (cudaArray_t)plane;
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaArrayGetMemoryRequirements(
    struct cudaArrayMemoryRequirements *memoryRequirements,
    cudaArray_t array, int device) {
  if (device != 0) return g_last_cudaError = cudaErrorInvalidDevice;
  if (!flash_array_memory_requirements(
          (struct cudaArray *)array,
          (FlashArrayMemoryRequirements *)memoryRequirements)) {
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  return g_last_cudaError = cudaSuccess;
}

}  // extern "C"
