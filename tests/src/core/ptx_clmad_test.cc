#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "libcuda/gpgpu_context.h"
#include "cuda-sim/ptx_sim.h"
#include "kernel_info.h"

extern CUctx_st *GPGPUSim_Context(gpgpu_context *);
extern void clmad_impl(const ptx_instruction *, ptx_thread_info *);

namespace {
// Independent reference: carryless product built by shifting a instead
// of b, so a transposed implementation cannot agree by construction.
uint64_t RefClmad(bool hi, uint64_t a, uint64_t b, uint64_t c) {
  unsigned __int128 product = 0;
  for (unsigned i = 0; i < 64; i++) {
    if ((b >> i) & 1ULL) product ^= static_cast<unsigned __int128>(a) << i;
  }
  uint64_t half = hi ? static_cast<uint64_t>(product >> 64)
                     : static_cast<uint64_t>(product);
  return half ^ c;
}

void CheckClmad() {
  auto *ctx = GPGPU_Context();
  GPGPUSim_Context(ctx);
  ctx->ptx_reorder_enabled = ctx->ptx_reorder_sass_guided = false;
  unsetenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
  const std::string ptx =
      ".version 8.0\n.target sm_90\n.address_size 64\n"
      ".entry clmad_kernel() { .reg .b64 a,b,c,d; "
      "clmad.lo.u64 d,a,b,c; clmad.hi.u64 d,a,b,c; ret; }\n";
  auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(ptx.c_str(), 98771);
  auto *entry = symbols->lookup_function("clmad_kernel");
  ASSERT_NE(entry, nullptr);
  kernel_info_t kernel(dim3(1), dim3(32), entry, 0);
  ptx_thread_info thread(kernel);
  thread.init(GPGPU_Context()->the_gpgpusim->g_the_gpu, nullptr, 0, 0, 0, 0,
              true);
  thread.set_info(entry);

  const std::vector<std::pair<uint64_t, uint64_t>> cases = {
      {0, 0}, {1, 1}, {0xFULL, 0xFULL}, {~0ULL, ~0ULL},
      {1ULL << 63, 3}, {0x8000000000000000ULL, 0x8000000000000000ULL},
      {0x0123456789abcdefULL, 0xfedcba9876543210ULL},
      {0xaaaaaaaaaaaaaaaaULL, 0x5555555555555555ULL}};
  unsigned pc = entry->get_start_PC();
  for (bool hi : {false, true}) {
    const auto *inst = entry->get_dyn_inst(pc);
    ASSERT_NE(inst, nullptr);
    for (auto [a, b] : cases) {
      for (uint64_t c : {0ULL, 0xdeadbeefcafef00dULL}) {
        ptx_reg_t va, vb, vc;
        va.u64 = a;
        vb.u64 = b;
        vc.u64 = c;
        thread.set_reg(inst->src1().get_symbol(), va);
        thread.set_reg(inst->src2().get_symbol(), vb);
        thread.set_reg(inst->src3().get_symbol(), vc);
        clmad_impl(inst, &thread);
        EXPECT_EQ(thread.get_reg(inst->dst().get_symbol()).u64,
                  RefClmad(hi, a, b, c))
            << "hi=" << hi << " a=" << a << " b=" << b << " c=" << c;
      }
    }
    pc += inst->inst_size();
  }
  std::exit(testing::Test::HasFailure() ? 1 : 0);
}
}  // namespace

TEST(PtxClmad, LoHiCarrylessMultiplyAdd) {
  ASSERT_EXIT(CheckClmad(), testing::ExitedWithCode(0), "");
}
