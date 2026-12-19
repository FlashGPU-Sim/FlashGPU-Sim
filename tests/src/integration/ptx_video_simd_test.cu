#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <vector>

namespace {
// Scalar and SIMD video instructions: selectors, merge, saturation,
// secondary operations, vmad negation/.po/scaling, shift clamp/wrap, and
// vset comparisons. Expected values are computed from the PTX ISA
// semantics for the fixed runtime inputs below.
__global__ void video_ops(const unsigned *input, unsigned *output) {
  const unsigned a = input[0];
  const unsigned b = input[1];
  const unsigned c = input[2];
  const unsigned x = input[3];
  const unsigned y = input[4];
  const unsigned z = input[5];
  const unsigned w = input[6];
  unsigned d;
  unsigned *out = output + threadIdx.x * 49;
#define V3(index, text, lhs, rhs)                                   \
  asm volatile(text " %0, %1, %2;" : "=r"(d) : "r"(lhs), "r"(rhs)); \
  out[index] = d
#define V4(index, text, lhs, rhs, addend)          \
  asm volatile(text " %0, %1, %2, %3;"             \
               : "=r"(d)                           \
               : "r"(lhs), "r"(rhs), "r"(addend)); \
  out[index] = d
  V3(0, "vadd.u32.u32.u32", a, b);
  V3(1, "vadd.s32.s32.s32.sat", y, y);
  asm volatile("vsub.u32.u32.u32.sat %0, 1, %1;" : "=r"(d) : "r"(y));
  out[2] = d;
  V3(3, "vabsdiff.s32.s32.s32", x, y);
  V3(4, "vmin.s32.u32.s32", a, b);
  V3(5, "vmax.u32.s32.u32", a, b);
  asm volatile("vadd.s32.s32.s32.sat %0.b1, %1.b2, %2.h0, %3;"
               : "=r"(d)
               : "r"(a), "r"(b), "r"(c));
  out[6] = d;
  asm volatile("vsub.u32.u32.u32 %0.h0, %1.h1, %2.b3, %3;"
               : "=r"(d)
               : "r"(a), "r"(b), "r"(c));
  out[7] = d;
  V4(8, "vadd.s32.s32.s32.min", a, b, c);
  V4(9, "vadd.s32.s32.s32.sat.add", y, y, x);
  asm volatile("vshl.s32.s32.u32.sat.clamp %0, %1, 33;" : "=r"(d) : "r"(z));
  out[10] = d;
  asm volatile("vshl.u32.u32.u32.wrap %0, %1, 33;" : "=r"(d) : "r"(y));
  out[11] = d;
  asm volatile("vshr.s32.s32.u32.clamp %0, %1, 33;" : "=r"(d) : "r"(x));
  out[12] = d;
  asm volatile("vshr.u32.u32.u32.wrap %0, %1, 36;" : "=r"(d) : "r"(a));
  out[13] = d;
  asm volatile("vshr.s32.s32.u32.clamp %0, %1.b0, 1;" : "=r"(d) : "r"(w));
  out[14] = d;
  V4(15, "vmad.s32.s32.s32", a, b, c);
  V4(16, "vmad.u32.u32.u32.sat", z, z, c);
  asm volatile("vmad.s32.u32.u32 %0, -%1, %2, %3;"
               : "=r"(d)
               : "r"(a), "r"(b), "r"(c));
  out[17] = d;
  asm volatile("vmad.s32.u32.u32 %0, %1, %2, -%3;"
               : "=r"(d)
               : "r"(a), "r"(b), "r"(c));
  out[18] = d;
  asm volatile("vmad.s32.s32.s32.po.shr7 %0, %1.h0, %2.b1, %3;"
               : "=r"(d)
               : "r"(a), "r"(b), "r"(c));
  out[19] = d;
  asm volatile("vmad.u32.u32.u32.sat.shr15 %0, %1, %1, 0;" : "=r"(d) : "r"(y));
  out[20] = d;
  asm volatile("vmad.s32.s32.s32.sat %0, %1, -1, 0;" : "=r"(d) : "r"(x));
  out[21] = d;
  V3(22, "vset.s32.u32.lt", a, b);
  V3(23, "vset.u32.s32.ge", a, b);
  V4(24, "vset.s32.s32.eq.max", a, a, c);
  asm volatile("vset.u32.u32.ne %0.b2, %1, %2, %3;"
               : "=r"(d)
               : "r"(a), "r"(b), "r"(c));
  out[25] = d;
  V4(26, "vadd2.s32.s32.s32", a, b, c);
  asm volatile("vadd2.u32.u32.u32.sat %0.h0, %1.h21, %2.h03, %3;"
               : "=r"(d)
               : "r"(a), "r"(b), "r"(c));
  out[27] = d;
  asm volatile("vadd2.s32.s32.s32.add %0.h1, %1, %2, %3;"
               : "=r"(d)
               : "r"(a), "r"(b), "r"(c));
  out[28] = d;
  V4(29, "vsub2.s32.s32.s32.sat", a, b, c);
  V4(30, "vavrg2.s32.s32.s32", a, b, c);
  V4(31, "vabsdiff2.u32.s32.u32", a, b, c);
  V4(32, "vmin2.s32.s32.s32", a, b, c);
  V4(33, "vmax2.u32.u32.u32.add", a, b, c);
  V4(34, "vset2.s32.u32.lt", a, b, c);
  asm volatile("vset2.u32.u32.eq.add %0.h0, %1, %1, %2;"
               : "=r"(d)
               : "r"(a), "r"(c));
  out[35] = d;
  V4(36, "vadd4.s32.s32.s32", a, b, c);
  asm volatile("vadd4.u32.u32.u32.sat %0.b210, %1.b7654, %2.b3210, %3;"
               : "=r"(d)
               : "r"(a), "r"(b), "r"(c));
  out[37] = d;
  asm volatile("vsub4.s32.s32.s32.add %0.b32, %1, %2, %3;"
               : "=r"(d)
               : "r"(a), "r"(b), "r"(c));
  out[38] = d;
  V4(39, "vavrg4.s32.s32.s32", a, b, c);
  V4(40, "vabsdiff4.u32.u32.u32.sat", a, b, c);
  V4(41, "vmin4.s32.s32.u32", a, b, c);
  V4(42, "vmax4.u32.s32.u32", a, b, c);
  V4(43, "vset4.s32.s32.ge", a, b, c);
  V4(44, "vset4.u32.u32.ne.add", a, b, c);
  asm volatile("vadd.u32.u32.u32 %0, %1, 5;" : "=r"(d) : "r"(a));
  out[45] = d;
  V4(46, "vadd.s32.s32.s32", a, b, c);
  asm volatile("vmad.s32.u32.u32 %0, -%1, -%2, -%3;"
               : "=r"(d)
               : "r"(a), "r"(b), "r"(c));
  out[47] = d;
  asm volatile("vshl.u32.u32.u32.sat.wrap.add %0, %1, 1, %2;"
               : "=r"(d)
               : "r"(y), "r"(c));
  out[48] = d;
#undef V3
#undef V4
}
}  // namespace

TEST(PtxVideoSimd, ScalarAndSimdForms) {
  const unsigned inputs[] = {0xFF807F01u, 0x01020304u, 0xA5A5A5A5u, 0x80000000u,
                             0x7FFFFFFFu, 0xFFFFFFFFu, 0x80u};
  const unsigned expected[] = {
      0x00828205u, 0x7FFFFFFFu, 0x00000000u, 0xFFFFFFFFu, 0x01020304u,
      0x01020304u, 0xA5A57FA5u, 0xA5A5FF7Fu, 0xA5A5A5A5u, 0xFFFFFFFFu,
      0x80000000u, 0xFFFFFFFEu, 0xFFFFFFFFu, 0x0FF807F0u, 0xFFFFFFC0u,
      0x2426A4A9u, 0xFFFFFFFFu, 0x2724A6A1u, 0xD8DB595Fu, 0xFF4B4E45u,
      0xFFFFFFFFu, 0x7FFFFFFFu, 0x00000001u, 0x00000001u, 0xA5A5A5A5u,
      0xA501A5A5u, 0x00828205u, 0xA5A5FFFFu, 0xA5A5A627u, 0xFE7E7BFDu,
      0x00414103u, 0x01827BFDu, 0xFF800304u, 0xA5A72426u, 0x00010000u,
      0xA5A5A5A6u, 0x00828205u, 0xA5828205u, 0xA5A5A521u, 0x00C14103u,
      0xFE7E7C03u, 0xFF800301u, 0x01027F04u, 0x00000100u, 0xA5A5A5A9u,
      0xFF807F06u, 0x00828205u, 0xD8DB595Fu, 0xA5A5A5A3u};
  unsigned *source = nullptr, *destination = nullptr;
  std::vector<unsigned> values(32 * 49);
  ASSERT_EQ(cudaMalloc(&source, sizeof(inputs)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&destination, values.size() * sizeof(unsigned)),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(source, inputs, sizeof(inputs), cudaMemcpyHostToDevice),
            cudaSuccess);
  video_ops<<<1, 32>>>(source, destination);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(values.data(), destination, values.size() * sizeof(unsigned),
                 cudaMemcpyDeviceToHost),
      cudaSuccess);
  for (unsigned i = 0; i < values.size(); ++i)
    EXPECT_EQ(values[i], expected[i % 49])
        << "lane " << i / 49 << ", case " << i % 49;
  EXPECT_EQ(cudaFree(source), cudaSuccess);
  EXPECT_EQ(cudaFree(destination), cudaSuccess);
}
