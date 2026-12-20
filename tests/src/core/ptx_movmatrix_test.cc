#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>

#include "libcuda/gpgpu_context.h"
#include "cuda-sim/ptx_sim.h"
#include "kernel_info.h"
#include "gpgpu-sim/gpu-sim.h"
#include "gpgpu-sim/shader.h"

extern CUctx_st *GPGPUSim_Context(gpgpu_context *);
extern void movmatrix_impl(const ptx_instruction *, core_t *, warp_inst_t);

namespace {
struct GpuAccess : exec_gpgpu_sim {
  core_t *core0() { return m_cluster[0]->get_core(0); }
};

uint32_t Element(unsigned row, unsigned col) {
  return 0x100u + row * 8u + col;
}

void CheckMovmatrix() {
  auto *ctx = GPGPU_Context();
  GPGPUSim_Context(ctx);
  ctx->ptx_reorder_enabled = ctx->ptx_reorder_sass_guided = false;
  unsetenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
  const std::string ptx =
      ".version 8.0\n.target sm_90\n.address_size 64\n"
      ".visible .entry movmatrix_kernel() { "
      ".reg .b32 a; "
      "movmatrix.sync.aligned.m8n8.trans.b16 a, a; "
      "ret; }\n";
  auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(ptx.c_str(), 98777);
  auto *entry = symbols->lookup_function("movmatrix_kernel");
  ASSERT_NE(entry, nullptr);
  const auto *inst = entry->get_dyn_inst(entry->get_start_PC());
  ASSERT_NE(inst, nullptr);

  kernel_info_t kernel(dim3(1), dim3(32), entry, 0);
  auto *gpu = GPGPU_Context()->the_gpgpusim->g_the_gpu;
  core_t *core = static_cast<GpuAccess *>(gpu)->core0();
  ASSERT_EQ(core->get_warp_size(), 32u);

  std::array<std::unique_ptr<ptx_thread_info>, 32> threads;
  for (unsigned lane = 0; lane < 32; ++lane) {
    threads[lane] = std::make_unique<ptx_thread_info>(kernel);
    auto *thread = threads[lane].get();
    thread->init(gpu, core, 0, 0, 0, lane, true);
    thread->set_info(entry);
    thread->set_valid();
    core->get_thread_info()[lane] = thread;

    const unsigned row = lane / 4;
    const unsigned col = 2 * (lane % 4);
    ptx_reg_t value;
    value.u32 = Element(row, col) | (Element(row, col + 1) << 16);
    thread->set_reg(inst->src1().get_symbol(), value);
  }

  active_mask_t active;
  active.set();
  warp_inst_t warp_inst(gpu->getShaderCoreConfig());
  warp_inst.issue(active, 0, 0, 0, 0, 0);
  warp_inst.set_warp_id_func(0);
  for (unsigned lane = 0; lane < 32; ++lane) {
    warp_inst.set_current_lane(lane);
    movmatrix_impl(inst, core, warp_inst);
  }

  for (unsigned lane = 0; lane < 32; ++lane) {
    const unsigned col = lane / 4;
    const unsigned row = 2 * (lane % 4);
    const uint32_t expected =
        Element(row, col) | (Element(row + 1, col) << 16);
    EXPECT_EQ(threads[lane]->get_reg(inst->dst().get_symbol()).u32, expected)
        << "lane=" << lane;
  }
  std::exit(testing::Test::HasFailure() ? 1 : 0);
}
}  // namespace

TEST(PtxMovmatrix, TransposesM8n8B16InPlace) {
  ASSERT_EXIT(CheckMovmatrix(), testing::ExitedWithCode(0), "");
}
