// Texture and surface objects: PTX tex/tld4/txq and
// suld/sust/sured/suq through the runtime object APIs, plus CUDA
// array allocation/copy helpers.
#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <vector>

namespace {

__global__ void surf_write_kernel(cudaSurfaceObject_t surf, int w, int h) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < w && y < h) surf2Dwrite((float)(y * w + x), surf, x * 4, y);
}

__global__ void surf_read_kernel(cudaSurfaceObject_t surf, float *out, int w,
                                 int h) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < w && y < h) {
    float v;
    surf2Dread(&v, surf, x * 4, y);
    out[y * w + x] = v;
  }
}

__global__ void surf_boundary_kernel(cudaSurfaceObject_t surf, float *out) {
  float zero_v, clamp_v;
  surf2Dread(&zero_v, surf, -4, 0, cudaBoundaryModeZero);
  surf2Dread(&clamp_v, surf, -4, 0, cudaBoundaryModeClamp);
  out[0] = zero_v;
  out[1] = clamp_v;
  // Out-of-bounds zero-mode store must be dropped, clamp store lands
  // on the edge texel.
  surf2Dwrite(999.0f, surf, 1 << 20, 0, cudaBoundaryModeZero);
  surf2Dwrite(42.0f, surf, -4, 1, cudaBoundaryModeClamp);
}

__global__ void surf_ptx_kernel(cudaSurfaceObject_t surf, int *out) {
  // sured.b.add (typed .u32: .b32 is only valid for and/or), suq
  // queries, and suld.b boundary modes.  Surface loads have no
  // predicate-destination form in PTX; out-of-bounds behaviour is
  // selected by .trap/.clamp/.zero alone.
  asm volatile("sured.b.add.2d.u32.clamp [%0, {%1, %2}], %3;"
               :
               : "l"(surf), "r"(0), "r"(0), "r"(7u));
  asm volatile("suq.width.b32 %0, [%1];" : "=r"(out[0]) : "l"(surf));
  asm volatile("suq.height.b32 %0, [%1];" : "=r"(out[1]) : "l"(surf));
  asm volatile("suq.channel_order.b32 %0, [%1];" : "=r"(out[2]) : "l"(surf));
  unsigned int v;
  // In bounds under .trap: texel (0,0) now holds bit pattern 7.
  asm volatile("suld.b.2d.b32.trap %0, [%1, {%2, %3}];"
               : "=r"(v)
               : "l"(surf), "r"(0), "r"(0));
  out[3] = (int)v;
  // Out of bounds under .zero reads zero.
  asm volatile("suld.b.2d.b32.zero %0, [%1, {%2, %3}];"
               : "=r"(v)
               : "l"(surf), "r"(-4), "r"(0));
  out[4] = (int)v;
  // Out of bounds under .clamp reads the edge texel (0,0) == 7.
  asm volatile("suld.b.2d.b32.clamp %0, [%1, {%2, %3}];"
               : "=r"(v)
               : "l"(surf), "r"(-4), "r"(0));
  out[5] = (int)v;
  // sust.p is a formatted store: x is a sample (texel) offset, the
  // source vector maps to R,G,B,A, and elements with no matching
  // surface channel are ignored.  This surface has one float
  // channel, so only 9.0f lands, at texel (2,0); texel (3,0) keeps
  // its previous value instead of receiving the G element.
  asm volatile(
      "sust.p.2d.v4.b32.clamp [%0, {%1, %2}], {%3, %4, %5, %6};"
      :
      : "l"(surf), "r"(2), "r"(0), "f"(9.0f), "f"(8.0f), "f"(7.0f),
        "f"(6.0f));
  float f;
  surf2Dread(&f, surf, 2 * 4, 0);
  out[6] = (int)f;
  surf2Dread(&f, surf, 3 * 4, 0);
  out[7] = (int)f;
}

__global__ void surf_sured_p_kernel(cudaSurfaceObject_t surf) {
  // sured.p: sample-addressed reduction.  The .b32 data is
  // interpreted from the surface format; this surface is signed
  // int, so .min below is a signed minimum.
  asm volatile("sured.p.add.2d.b32.clamp [%0, {%1, %2}], %3;"
               :
               : "l"(surf), "r"(1), "r"(0), "r"(5));
  asm volatile("sured.p.min.2d.b32.clamp [%0, {%1, %2}], %3;"
               :
               : "l"(surf), "r"(2), "r"(0), "r"(-1));
}

__global__ void tex_point_kernel(cudaTextureObject_t tex, float4 *out,
                                 float u, float v) {
  out[0] = tex2D<float4>(tex, u, v);
}

__global__ void tex_fetch_kernel(cudaTextureObject_t tex, float *out,
                                 int index) {
  out[0] = tex1Dfetch<float>(tex, index);
}

__global__ void tex_query_kernel(cudaTextureObject_t tex, int *out) {
  asm volatile("txq.width.b32 %0, [%1];" : "=r"(out[0]) : "l"(tex));
  asm volatile("txq.height.b32 %0, [%1];" : "=r"(out[1]) : "l"(tex));
  asm volatile("txq.normalized_coords.b32 %0, [%1];"
               : "=r"(out[2])
               : "l"(tex));
  asm volatile("txq.filter_mode.b32 %0, [%1];" : "=r"(out[3]) : "l"(tex));
}

__global__ void tex_lod_kernel(cudaTextureObject_t tex, float4 *out, float u,
                               float v, float lod) {
  out[0] = tex2DLod<float4>(tex, u, v, lod);
}

__global__ void tex_gather_kernel(cudaTextureObject_t tex, float4 *out,
                                  float u, float v) {
  out[0] = tex2Dgather<float4>(tex, u, v);
}

__global__ void tex_layered_kernel(cudaTextureObject_t tex, float4 *out,
                                   float u, float v, int layer) {
  out[0] = tex2DLayered<float4>(tex, u, v, layer);
}

__global__ void surf_layered_kernel(cudaSurfaceObject_t surf, float value,
                                    int layer) {
  surf2DLayeredwrite(value, surf, 0, 0, layer);
}

__global__ void tex_cube_kernel(cudaTextureObject_t tex, float4 *out,
                                float x, float y, float z) {
  out[0] = texCubemap<float4>(tex, x, y, z);
}

__global__ void tex_3d_kernel(cudaTextureObject_t tex, float4 *out, float u,
                              float v, float w) {
  out[0] = tex3D<float4>(tex, u, v, w);
}

cudaTextureObject_t make_texture(cudaArray_t array,
                                 cudaTextureFilterMode filter,
                                 cudaTextureReadMode read_mode,
                                 int normalized) {
  cudaResourceDesc res{};
  res.resType = cudaResourceTypeArray;
  res.res.array.array = array;
  cudaTextureDesc tex{};
  tex.addressMode[0] = cudaAddressModeClamp;
  tex.addressMode[1] = cudaAddressModeClamp;
  tex.addressMode[2] = cudaAddressModeClamp;
  tex.filterMode = filter;
  tex.readMode = read_mode;
  tex.normalizedCoords = normalized;
  cudaTextureObject_t obj = 0;
  EXPECT_EQ(cudaCreateTextureObject(&obj, &res, &tex, nullptr), cudaSuccess);
  return obj;
}

cudaSurfaceObject_t make_surface(cudaArray_t array) {
  cudaResourceDesc res{};
  res.resType = cudaResourceTypeArray;
  res.res.array.array = array;
  cudaSurfaceObject_t obj = 0;
  EXPECT_EQ(cudaCreateSurfaceObject(&obj, &res), cudaSuccess);
  return obj;
}

}  // namespace

TEST(TextureSurfaceTest, SurfaceWriteReadAndBoundary) {
  const int w = 16, h = 8;
  cudaChannelFormatDesc desc = cudaCreateChannelDesc<float>();
  cudaArray_t array = nullptr;
  ASSERT_EQ(cudaMallocArray(&array, &desc, w, h,
                            cudaArraySurfaceLoadStore),
            cudaSuccess);
  cudaSurfaceObject_t surf = make_surface(array);
  dim3 block(16, 8);
  surf_write_kernel<<<1, block>>>(surf, w, h);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  float *d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, w * h * sizeof(float)), cudaSuccess);
  surf_read_kernel<<<1, block>>>(surf, d_out, w, h);
  std::vector<float> host(w * h);
  ASSERT_EQ(cudaMemcpy(host.data(), d_out, w * h * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int i = 0; i < w * h; i++) EXPECT_FLOAT_EQ(host[i], (float)i);

  float *d_b = nullptr;
  ASSERT_EQ(cudaMalloc(&d_b, 2 * sizeof(float)), cudaSuccess);
  surf_boundary_kernel<<<1, 1>>>(surf, d_b);
  float boundary[2];
  ASSERT_EQ(cudaMemcpy(boundary, d_b, sizeof(boundary),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_FLOAT_EQ(boundary[0], 0.0f);
  EXPECT_FLOAT_EQ(boundary[1], 0.0f);  // clamped to texel (0,0) == 0
  // Clamp store landed on (0,1); zero store was dropped.
  std::vector<float> after(w * h);
  ASSERT_EQ(cudaMemcpy2DFromArray(after.data(), w * sizeof(float), array, 0,
                                  0, w * sizeof(float), h,
                                  cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_FLOAT_EQ(after[w], 42.0f);
  EXPECT_FLOAT_EQ(after[0], 0.0f);

  int *d_q = nullptr;
  ASSERT_EQ(cudaMalloc(&d_q, 8 * sizeof(int)), cudaSuccess);
  surf_ptx_kernel<<<1, 1>>>(surf, d_q);
  int q[8];
  ASSERT_EQ(cudaMemcpy(q, d_q, sizeof(q), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(q[0], w);
  EXPECT_EQ(q[1], h);
  EXPECT_EQ(q[2], 0);  // one channel
  EXPECT_EQ(q[3], 7);  // sured.b.add.u32: 0 + 7, read back under .trap
  EXPECT_EQ(q[4], 0);  // suld.b.zero out of bounds
  EXPECT_EQ(q[5], 7);  // suld.b.clamp out of bounds reads edge texel
  EXPECT_EQ(q[6], 9);  // sust.p formatted store at sample x=2
  EXPECT_EQ(q[7], 3);  // G element ignored: texel (3,0) untouched

  // Sample-addressed reduction on a signed-int surface.
  cudaChannelFormatDesc idesc = cudaCreateChannelDesc<int>();
  cudaArray_t iarray = nullptr;
  ASSERT_EQ(cudaMallocArray(&iarray, &idesc, 4, 1,
                            cudaArraySurfaceLoadStore),
            cudaSuccess);
  int ihost[4] = {10, 20, 30, 40};
  ASSERT_EQ(cudaMemcpy2DToArray(iarray, 0, 0, ihost, sizeof(ihost),
                                sizeof(ihost), 1, cudaMemcpyHostToDevice),
            cudaSuccess);
  cudaSurfaceObject_t isurf = make_surface(iarray);
  surf_sured_p_kernel<<<1, 1>>>(isurf);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  int iback[4] = {};
  ASSERT_EQ(cudaMemcpy2DFromArray(iback, sizeof(iback), iarray, 0, 0,
                                  sizeof(iback), 1,
                                  cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(iback[0], 10);
  EXPECT_EQ(iback[1], 25);  // sured.p.add at sample x=1: 20 + 5
  EXPECT_EQ(iback[2], -1);  // sured.p.min, signed: min(30, -1)
  EXPECT_EQ(iback[3], 40);
  EXPECT_EQ(cudaDestroySurfaceObject(isurf), cudaSuccess);
  cudaFreeArray(iarray);

  cudaResourceDesc got{};
  ASSERT_EQ(cudaGetSurfaceObjectResourceDesc(&got, surf), cudaSuccess);
  EXPECT_EQ(got.resType, cudaResourceTypeArray);
  EXPECT_EQ(got.res.array.array, array);
  EXPECT_EQ(cudaDestroySurfaceObject(surf), cudaSuccess);
  EXPECT_EQ(cudaDestroySurfaceObject(surf), cudaErrorInvalidValue);
  cudaFree(d_out);
  cudaFree(d_b);
  cudaFree(d_q);
  cudaFreeArray(array);
}

TEST(TextureSurfaceTest, TexturePointLinearAndQuery) {
  const int w = 4, h = 4;
  cudaChannelFormatDesc desc = cudaCreateChannelDesc<uchar4>();
  cudaArray_t array = nullptr;
  ASSERT_EQ(cudaMallocArray(&array, &desc, w, h), cudaSuccess);
  std::vector<uchar4> host(w * h);
  for (int i = 0; i < w * h; i++)
    host[i] = make_uchar4((unsigned char)(i * 16), 255, 0, 255);
  ASSERT_EQ(cudaMemcpy2DToArray(array, 0, 0, host.data(),
                                w * sizeof(uchar4), w * sizeof(uchar4), h,
                                cudaMemcpyHostToDevice),
            cudaSuccess);

  float4 *d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, sizeof(float4)), cudaSuccess);
  cudaTextureObject_t point = make_texture(
      array, cudaFilterModePoint, cudaReadModeNormalizedFloat, 1);
  tex_point_kernel<<<1, 1>>>(point, d_out, 0.5f / w, 0.5f / h);
  float4 v;
  ASSERT_EQ(cudaMemcpy(&v, d_out, sizeof(v), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_FLOAT_EQ(v.x, 0.0f);
  EXPECT_FLOAT_EQ(v.y, 1.0f);
  EXPECT_FLOAT_EQ(v.w, 1.0f);
  tex_point_kernel<<<1, 1>>>(point, d_out, 1.5f / w, 0.5f / h);
  ASSERT_EQ(cudaMemcpy(&v, d_out, sizeof(v), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_NEAR(v.x, 16.0f / 255.0f, 1e-6f);

  int *d_q = nullptr;
  ASSERT_EQ(cudaMalloc(&d_q, 4 * sizeof(int)), cudaSuccess);
  tex_query_kernel<<<1, 1>>>(point, d_q);
  int q[4];
  ASSERT_EQ(cudaMemcpy(q, d_q, sizeof(q), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(q[0], w);
  EXPECT_EQ(q[1], h);
  EXPECT_EQ(q[2], 1);
  EXPECT_EQ(q[3], 0);

  cudaTextureDesc got_tex{};
  ASSERT_EQ(cudaGetTextureObjectTextureDesc(&got_tex, point), cudaSuccess);
  EXPECT_EQ(got_tex.normalizedCoords, 1);
  EXPECT_EQ(cudaDestroyTextureObject(point), cudaSuccess);

  // Linear filtering halfway between texel 0 (0) and texel 1 (16/255).
  cudaTextureObject_t linear = make_texture(
      array, cudaFilterModeLinear, cudaReadModeNormalizedFloat, 1);
  tex_point_kernel<<<1, 1>>>(linear, d_out, 1.0f / w, 0.5f / h);
  ASSERT_EQ(cudaMemcpy(&v, d_out, sizeof(v), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_NEAR(v.x, 8.0f / 255.0f, 1e-6f);

  // Gather returns the red channel of the 2x2 footprint.
  tex_gather_kernel<<<1, 1>>>(linear, d_out, 1.0f / w, 1.0f / h);
  ASSERT_EQ(cudaMemcpy(&v, d_out, sizeof(v), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_NEAR(v.x, 4 * 16.0f / 255.0f, 1e-6f);  // (0,1)
  EXPECT_NEAR(v.y, 5 * 16.0f / 255.0f, 1e-6f);  // (1,1)
  EXPECT_NEAR(v.z, 1 * 16.0f / 255.0f, 1e-6f);  // (1,0)
  EXPECT_NEAR(v.w, 0.0f, 1e-6f);                // (0,0)
  EXPECT_EQ(cudaDestroyTextureObject(linear), cudaSuccess);
  cudaFree(d_out);
  cudaFree(d_q);
  cudaFreeArray(array);
}

TEST(TextureSurfaceTest, LinearAndPitch2DResources) {
  float *d_data = nullptr;
  ASSERT_EQ(cudaMalloc(&d_data, 8 * sizeof(float)), cudaSuccess);
  float host[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  ASSERT_EQ(cudaMemcpy(d_data, host, sizeof(host), cudaMemcpyHostToDevice),
            cudaSuccess);
  cudaResourceDesc res{};
  res.resType = cudaResourceTypeLinear;
  res.res.linear.devPtr = d_data;
  res.res.linear.desc = cudaCreateChannelDesc<float>();
  res.res.linear.sizeInBytes = sizeof(host);
  cudaTextureDesc tex{};
  tex.filterMode = cudaFilterModePoint;
  tex.readMode = cudaReadModeElementType;
  cudaTextureObject_t obj = 0;
  ASSERT_EQ(cudaCreateTextureObject(&obj, &res, &tex, nullptr), cudaSuccess);
  float *d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, sizeof(float)), cudaSuccess);
  tex_fetch_kernel<<<1, 1>>>(obj, d_out, 5);
  float v = -1;
  ASSERT_EQ(cudaMemcpy(&v, d_out, sizeof(v), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_FLOAT_EQ(v, 5.0f);
  cudaResourceDesc got{};
  ASSERT_EQ(cudaGetTextureObjectResourceDesc(&got, obj), cudaSuccess);
  EXPECT_EQ(got.resType, cudaResourceTypeLinear);
  EXPECT_EQ(got.res.linear.sizeInBytes, sizeof(host));
  EXPECT_EQ(cudaDestroyTextureObject(obj), cudaSuccess);
  cudaFree(d_data);
  cudaFree(d_out);
}

TEST(TextureSurfaceTest, LayeredCubemap3DAndMipmap) {
  // 2D layered array, 4x4x3 float.
  cudaChannelFormatDesc desc = cudaCreateChannelDesc<float>();
  cudaArray_t layered = nullptr;
  cudaExtent extent = make_cudaExtent(4, 4, 3);
  ASSERT_EQ(cudaMalloc3DArray(&layered, &desc, extent,
                              cudaArrayLayered | cudaArraySurfaceLoadStore),
            cudaSuccess);
  cudaSurfaceObject_t surf = make_surface(layered);
  surf_layered_kernel<<<1, 1>>>(surf, 11.0f, 0);
  surf_layered_kernel<<<1, 1>>>(surf, 22.0f, 2);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  cudaTextureObject_t tex = make_texture(
      layered, cudaFilterModePoint, cudaReadModeElementType, 0);
  float4 *d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, sizeof(float4)), cudaSuccess);
  float4 v;
  tex_layered_kernel<<<1, 1>>>(tex, d_out, 0.0f, 0.0f, 2);
  ASSERT_EQ(cudaMemcpy(&v, d_out, sizeof(v), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_FLOAT_EQ(v.x, 22.0f);
  tex_layered_kernel<<<1, 1>>>(tex, d_out, 0.0f, 0.0f, 0);
  ASSERT_EQ(cudaMemcpy(&v, d_out, sizeof(v), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_FLOAT_EQ(v.x, 11.0f);
  cudaDestroyTextureObject(tex);
  cudaDestroySurfaceObject(surf);
  cudaFreeArray(layered);

  // Cubemap: face +X filled with 3, face -X with 4.
  cudaArray_t cube = nullptr;
  ASSERT_EQ(cudaMalloc3DArray(&cube, &desc, make_cudaExtent(2, 2, 6),
                              cudaArrayCubemap | cudaArraySurfaceLoadStore),
            cudaSuccess);
  std::vector<float> face(4, 3.0f);
  cudaMemcpy3DParms parms{};
  parms.srcPtr = make_cudaPitchedPtr(face.data(), 2 * sizeof(float), 2, 2);
  parms.dstArray = cube;
  parms.dstPos = make_cudaPos(0, 0, 0);
  parms.extent = make_cudaExtent(2 * sizeof(float), 2, 1);
  parms.kind = cudaMemcpyHostToDevice;
  ASSERT_EQ(cudaMemcpy3D(&parms), cudaSuccess);
  std::fill(face.begin(), face.end(), 4.0f);
  parms.dstPos = make_cudaPos(0, 0, 1);
  ASSERT_EQ(cudaMemcpy3D(&parms), cudaSuccess);
  cudaTextureObject_t cube_tex = make_texture(
      cube, cudaFilterModePoint, cudaReadModeElementType, 0);
  tex_cube_kernel<<<1, 1>>>(cube_tex, d_out, 1.0f, 0.0f, 0.0f);
  ASSERT_EQ(cudaMemcpy(&v, d_out, sizeof(v), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_FLOAT_EQ(v.x, 3.0f);
  tex_cube_kernel<<<1, 1>>>(cube_tex, d_out, -1.0f, 0.0f, 0.0f);
  ASSERT_EQ(cudaMemcpy(&v, d_out, sizeof(v), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_FLOAT_EQ(v.x, 4.0f);
  cudaDestroyTextureObject(cube_tex);
  cudaFreeArray(cube);

  // 3D array.
  cudaArray_t vol = nullptr;
  ASSERT_EQ(cudaMalloc3DArray(&vol, &desc, make_cudaExtent(2, 2, 2),
                              cudaArraySurfaceLoadStore),
            cudaSuccess);
  std::vector<float> vol_host(8);
  for (int i = 0; i < 8; i++) vol_host[i] = (float)i;
  cudaMemcpy3DParms vp{};
  vp.srcPtr = make_cudaPitchedPtr(vol_host.data(), 2 * sizeof(float), 2, 2);
  vp.dstArray = vol;
  vp.extent = make_cudaExtent(2 * sizeof(float), 2, 2);
  vp.kind = cudaMemcpyHostToDevice;
  ASSERT_EQ(cudaMemcpy3D(&vp), cudaSuccess);
  cudaTextureObject_t vol_tex = make_texture(
      vol, cudaFilterModePoint, cudaReadModeElementType, 1);
  tex_3d_kernel<<<1, 1>>>(vol_tex, d_out, 0.75f, 0.25f, 0.75f);
  ASSERT_EQ(cudaMemcpy(&v, d_out, sizeof(v), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_FLOAT_EQ(v.x, 5.0f);  // x=1,y=0,z=1
  cudaDestroyTextureObject(vol_tex);
  cudaFreeArray(vol);

  // Mipmapped array: level 0 = 1, level 1 = 2.
  cudaMipmappedArray_t mipmap = nullptr;
  ASSERT_EQ(cudaMallocMipmappedArray(&mipmap, &desc, make_cudaExtent(4, 4, 0),
                                     2),
            cudaSuccess);
  cudaArray_t level0 = nullptr, level1 = nullptr;
  ASSERT_EQ(cudaGetMipmappedArrayLevel(&level0, mipmap, 0), cudaSuccess);
  ASSERT_EQ(cudaGetMipmappedArrayLevel(&level1, mipmap, 1), cudaSuccess);
  std::vector<float> l0(16, 1.0f), l1(4, 2.0f);
  ASSERT_EQ(cudaMemcpy2DToArray(level0, 0, 0, l0.data(), 4 * sizeof(float),
                                4 * sizeof(float), 4,
                                cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy2DToArray(level1, 0, 0, l1.data(), 2 * sizeof(float),
                                2 * sizeof(float), 2,
                                cudaMemcpyHostToDevice),
            cudaSuccess);
  cudaResourceDesc res{};
  res.resType = cudaResourceTypeMipmappedArray;
  res.res.mipmap.mipmap = mipmap;
  cudaTextureDesc tdesc{};
  tdesc.addressMode[0] = cudaAddressModeClamp;
  tdesc.addressMode[1] = cudaAddressModeClamp;
  tdesc.filterMode = cudaFilterModePoint;
  tdesc.readMode = cudaReadModeElementType;
  tdesc.normalizedCoords = 1;
  cudaTextureObject_t mip_tex = 0;
  ASSERT_EQ(cudaCreateTextureObject(&mip_tex, &res, &tdesc, nullptr),
            cudaSuccess);
  tex_lod_kernel<<<1, 1>>>(mip_tex, d_out, 0.5f, 0.5f, 0.0f);
  ASSERT_EQ(cudaMemcpy(&v, d_out, sizeof(v), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_FLOAT_EQ(v.x, 1.0f);
  tex_lod_kernel<<<1, 1>>>(mip_tex, d_out, 0.5f, 0.5f, 1.0f);
  ASSERT_EQ(cudaMemcpy(&v, d_out, sizeof(v), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_FLOAT_EQ(v.x, 2.0f);
  cudaDestroyTextureObject(mip_tex);
  cudaFreeMipmappedArray(mipmap);
  cudaFree(d_out);
}

TEST(TextureSurfaceTest, ArrayCopyHelpers) {
  cudaChannelFormatDesc desc = cudaCreateChannelDesc<float>();
  cudaArray_t array = nullptr;
  ASSERT_EQ(cudaMallocArray(&array, &desc, 4, 2), cudaSuccess);
  float host[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  ASSERT_EQ(cudaMemcpyToArray(array, 0, 0, host, sizeof(host),
                              cudaMemcpyHostToDevice),
            cudaSuccess);
  float back[8] = {};
  ASSERT_EQ(cudaMemcpyFromArray(back, array, 0, 0, sizeof(back),
                                cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int i = 0; i < 8; i++) EXPECT_FLOAT_EQ(back[i], host[i]);
  cudaChannelFormatDesc got_desc;
  cudaExtent got_extent;
  unsigned int got_flags = 0;
  ASSERT_EQ(cudaArrayGetInfo(&got_desc, &got_extent, &got_flags, array),
            cudaSuccess);
  EXPECT_EQ(got_extent.width, 4u);
  EXPECT_EQ(got_extent.height, 2u);
  cudaFreeArray(array);
}
