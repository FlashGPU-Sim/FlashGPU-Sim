#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "libcuda/gpgpu_context.h"
#include "cuda-sim/cuda-sim.h"
#include "cuda-sim/ptx_ir.h"
#include "cuda-sim/memory.h"
#include "cuda-sim/ptx_sim.h"
#include "kernel_info.h"

extern CUctx_st *GPGPUSim_Context(gpgpu_context *);

namespace {

// Shared mat[512] + out[32]; lane in %r1, result in %r9.
std::vector<uint32_t> RunKernel(const std::string &name,
                                const std::string &body, unsigned load_id) {
  auto *ctx = GPGPU_Context();
  GPGPUSim_Context(ctx);
  ctx->ptx_reorder_enabled = ctx->ptx_reorder_sass_guided = false;
  unsetenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
  const std::string ptx =
      ".version 8.0\n.target sm_90\n.address_size 64\n"
      ".shared .align 16 .b8 mat[512];\n"
      ".shared .align 4 .b32 out[32];\n"
      ".visible .entry " +
      name +
      "() {\n"
      ".reg .b32 %r<24>;\n"
      ".reg .b64 %rd<4>;\n"
      ".reg .pred %p<4>;\n"
      "mov.u32 %r1, %tid.x;\n" +
      body +
      "mov.u32 %r3, out;\n"
      "shl.b32 %r4, %r1, 2;\n"
      "add.u32 %r3, %r3, %r4;\n"
      "st.shared.u32 [%r3], %r9;\n"
      "ret;\n}\n";
  auto *symbols =
      ctx->gpgpu_ptx_sim_load_ptx_from_string(ptx.c_str(), load_id);
  auto *entry = symbols->lookup_function(name);
  EXPECT_NE(entry, nullptr);
  if (!entry) return {};
  entry->do_pdom();
  kernel_info_t kernel(dim3(1), dim3(32), entry, 0);
  auto *gpu = GPGPU_Context()->the_gpgpusim->g_the_gpu;
  functionalCoreSim core(&kernel, gpu, 32);
  core.execute(0, 0);
  const auto *out = symbols->lookup("out");
  std::vector<uint32_t> values;
  for (unsigned lane = 0; lane < 32; ++lane) {
    auto *thread = core.get_thread_info()[lane];
    uint32_t value = 0;
    if (thread && out)
      thread->m_shared_mem->read(out->get_address() + lane * 4, 4, &value);
    values.push_back(value);
  }
  return values;
}

uint32_t Pack4(int a, int b, int c, int d) {
  return (a & 0xff) | ((b & 0xff) << 8) | ((c & 0xff) << 16) |
         ((unsigned)(d & 0xff) << 24);
}

void CheckLdmatrixWide() {
  // m8n16.b8x16.b4x16_p64: source nibble for column c is c.
  // Each lane writes bytes lane*4..lane*4+3 of the 128-byte matrix.
  const std::string fill_b4 =
      "mov.u32 %r5, mat;\n"
      "shl.b32 %r6, %r1, 2;\n"
      "add.u32 %r6, %r5, %r6;\n"  // &mat[lane*4]
      // Nibble for column c is c: bytes 0x10,0x32,...,0xFE per row.
      // Lanes with lane%4 in {0,2} write cols 0..7, {1,3} cols 8..15
      // (the second pair lands in the row padding).
      "and.b32 %r7, %r1, 1;\n"
      "mov.u32 %r10, 0x76543210;\n"
      "setp.eq.u32 %p1, %r7, 1;\n"
      "@%p1 mov.u32 %r10, 0xFEDCBA98;\n"
      "st.shared.u32 [%r6], %r10;\n"
      "and.b32 %r15, %r1, 7;\n"
      "shl.b32 %r15, %r15, 4;\n"
      "add.u32 %r15, %r5, %r15;\n"  // row address for lanes 0..7
      "ldmatrix.sync.aligned.m8n16.x1.shared::cta.b8x16.b4x16_p64 "
      "{%r9}, [%r15];\n";
  const auto b4 = RunKernel("ldm_m8n16_b4", fill_b4, 98841);
  EXPECT_EQ(b4.size(), 32u);
  for (unsigned lane = 0; lane < 32; ++lane) {
    const int col = (lane % 4) * 4;
    if (b4[lane] != Pack4(col, col + 1, col + 2, col + 3))
    if (b4[lane] != Pack4(col, col + 1, col + 2, col + 3))
    EXPECT_EQ(b4[lane], Pack4(col, col + 1, col + 2, col + 3))
        << "lane " << lane;
  }

  // m8n16.s8.s4: source nibble for column c is c-8 (signed), rows
  // identical; destination bytes are the sign-extended values.
  const std::string fill_s4 =
      "mov.u32 %r5, mat;\n"
      "shl.b32 %r6, %r1, 1;\n"
      "add.u32 %r6, %r5, %r6;\n"  // 2 bytes per lane, 64 bytes total
      "and.b32 %r7, %r1, 3;\n"
      "shl.b32 %r7, %r7, 2;\n"  // first column of this lane's pair*2
      // nibbles: col-8 for col, col+1, col+2, col+3 in two bytes
      "mov.u32 %r10, 0xBA98;\n"  // cols 0..3 -> -8,-7,-6,-5
      "mov.u32 %r11, 0xFEDC;\n"  // cols 4..7 -> -4,-3,-2,-1
      "mov.u32 %r12, 0x3210;\n"  // cols 8..11 -> 0,1,2,3
      "mov.u32 %r13, 0x7654;\n"  // cols 12..15 -> 4,5,6,7
      "setp.eq.u32 %p1, %r7, 0;\n"
      "@%p1 mov.u32 %r14, %r10;\n"
      "setp.eq.u32 %p1, %r7, 4;\n"
      "@%p1 mov.u32 %r14, %r11;\n"
      "setp.eq.u32 %p1, %r7, 8;\n"
      "@%p1 mov.u32 %r14, %r12;\n"
      "setp.eq.u32 %p1, %r7, 12;\n"
      "@%p1 mov.u32 %r14, %r13;\n"
      "st.shared.u16 [%r6], %r14;\n"
      "and.b32 %r15, %r1, 7;\n"
      "shl.b32 %r15, %r15, 3;\n"
      "add.u32 %r15, %r5, %r15;\n"  // 8-byte rows
      "ldmatrix.sync.aligned.m8n16.x1.shared::cta.s8.s4 {%r9}, [%r15];\n";
  const auto s4 = RunKernel("ldm_m8n16_s4", fill_s4, 98842);
  EXPECT_EQ(s4.size(), 32u);
  for (unsigned lane = 0; lane < 32; ++lane) {
    const int col = (lane % 4) * 4;
    if (s4[lane] != Pack4(col - 8, col - 7, col - 6, col - 5))
    if (s4[lane] != Pack4(col - 8, col - 7, col - 6, col - 5))
    EXPECT_EQ(s4[lane],
              Pack4(col - 8, col - 7, col - 6, col - 5))
        << "lane " << lane;
  }

  // m16n16.x1.trans.b8: memory byte at row c, offset r is (r<<4)|c.
  // Fragment (row, col) comes from source row col, offset row, so
  // lane (group g, col base cb) gets r0 = {(g<<4)|(cb+e)},
  // r1 = {((g+8)<<4)|(cb+e)}.
  const std::string fill_m16 =
      "mov.u32 %r5, mat;\n"
      "shl.b32 %r6, %r1, 3;\n"
      "add.u32 %r6, %r5, %r6;\n"  // 8 bytes per lane, 256 total
      "shr.u32 %r7, %r1, 1;\n"    // source row c = lane/2
      "and.b32 %r8, %r1, 1;\n"    // offsets 0..7 or 8..15
      "mov.u32 %r10, 0x30201000;\n"  // bytes (r<<4) for r=0..3
      "setp.eq.u32 %p1, %r8, 1;\n"
      "@%p1 mov.u32 %r10, 0xB0A09080;\n"  // r=8..11
      "mul.lo.u32 %r12, %r7, 0x01010101;\n"
      "add.u32 %r10, %r10, %r12;\n"  // byte = (r<<4)|c
      "st.shared.u32 [%r6], %r10;\n"
      "add.u32 %r10, %r10, 0x40404040;\n"
      "add.u32 %r6, %r6, 4;\n"
      "st.shared.u32 [%r6], %r10;\n"
      "and.b32 %r15, %r1, 15;\n"
      "shl.b32 %r15, %r15, 4;\n"
      "add.u32 %r15, %r5, %r15;\n"  // row address lanes 0..15
      "ldmatrix.sync.aligned.m16n16.x1.trans.shared::cta.b8 "
      "{%r16, %r17}, [%r15];\n";
  const auto m16lo =
      RunKernel("ldm_m16n16_lo", fill_m16 + "mov.u32 %r9, %r16;\n", 98843);
  const auto m16hi =
      RunKernel("ldm_m16n16_hi", fill_m16 + "mov.u32 %r9, %r17;\n", 98844);
  EXPECT_EQ(m16lo.size(), 32u);
  EXPECT_EQ(m16hi.size(), 32u);
  for (unsigned lane = 0; lane < 32; ++lane) {
    const int g = lane / 4, cb = (lane % 4) * 4;
    if (m16lo[lane] != Pack4((g << 4) | cb, (g << 4) | (cb + 1),
                             (g << 4) | (cb + 2), (g << 4) | (cb + 3)))
    if (m16hi[lane] != Pack4(((g + 8) << 4) | cb, ((g + 8) << 4) | (cb + 1),
                             ((g + 8) << 4) | (cb + 2),
                             ((g + 8) << 4) | (cb + 3)))
    if (m16lo[lane] != Pack4((g << 4) | cb, (g << 4) | (cb + 1),
                             (g << 4) | (cb + 2), (g << 4) | (cb + 3)))
    if (m16hi[lane] != Pack4(((g + 8) << 4) | cb, ((g + 8) << 4) | (cb + 1),
                             ((g + 8) << 4) | (cb + 2),
                             ((g + 8) << 4) | (cb + 3)))
    EXPECT_EQ(m16lo[lane], Pack4((g << 4) | cb, (g << 4) | (cb + 1),
                                 (g << 4) | (cb + 2), (g << 4) | (cb + 3)))
        << "lane " << lane;
    EXPECT_EQ(m16hi[lane],
              Pack4(((g + 8) << 4) | cb, ((g + 8) << 4) | (cb + 1),
                    ((g + 8) << 4) | (cb + 2), ((g + 8) << 4) | (cb + 3)))
        << "lane " << lane;
  }

  std::exit(testing::Test::HasFailure() ? 1 : 0);
}
}  // namespace

TEST(PtxLdmatrixWide, M8n16M16n16) {
  ASSERT_EXIT(CheckLdmatrixWide(), testing::ExitedWithCode(0), "");
}
