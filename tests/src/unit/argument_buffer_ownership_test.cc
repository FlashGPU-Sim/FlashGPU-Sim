#include <gtest/gtest.h>
#include <array>
#include <cstring>
#include <list>
#include "../../../libcuda/gpgpu_context.h"
#include "cuda-sim/ptx_ir.h"
#include "kernel_info.h"
#include "ptx.tab.h"

CUctx_st *GPGPUSim_Context(gpgpu_context *ctx);

TEST(ArgumentBufferOwnership, CopiesSurviveSourceMutationAndDestruction) {
  auto *ctx = GPGPU_Context();
  type_info type(nullptr, type_info_key(param_space_local, B8_TYPE, 0, 1, 0, 32));
  symbol destination("payload", &type, "ownership-test", 32, ctx);
  operand_info source(ctx);
  const std::array<unsigned char, 4> expected{1, 2, 3, 4};
  std::list<arg_buffer_t> saved;
  arg_buffer_t assigned(ctx);
  {
    auto bytes = expected;
    arg_buffer_t original(&destination, source, bytes.data(), bytes.size());
    saved.push_back(original);
    assigned = original;
    assigned = assigned;  // Must not free its own source storage.
    bytes.fill(99);
    std::array<unsigned char, 32> replacement{};
    original = arg_buffer_t(&destination, source, replacement.data(), replacement.size());
  }
  for (const auto *copy : {&saved.front(), &assigned}) {
    ASSERT_EQ(copy->get_param_buffer_size(), expected.size());
    EXPECT_EQ(std::memcmp(copy->get_param_buffer(), expected.data(), expected.size()), 0);
    EXPECT_EQ(copy->get_dst(), &destination);
  }
  EXPECT_NE(saved.front().get_param_buffer(), assigned.get_param_buffer());
}

TEST(ArgumentBufferOwnership, RegisterReturnPreservesAdjacentLocal) {
  auto *ctx = GPGPU_Context();
  GPGPUSim_Context(ctx);
  function_info entry(1, ctx);
  kernel_info_t kernel(dim3(1), dim3(1), &entry, 0);
  for (int type : {B32_TYPE, B64_TYPE}) {
    const unsigned bytes = type == B32_TYPE ? 4 : 8;
    SCOPED_TRACE(bytes);
    type_info reg(nullptr, type_info_key(reg_space, type, 0, bytes, 0, 0));
    type_info param(nullptr,
                    type_info_key(param_space_local, type, 0, bytes, 0, 0));
    symbol src("retval", &reg, "return-test", bytes, ctx);
    symbol dst("result", &param, "return-test", bytes, ctx);
    dst.set_address(0);

    memory_space_impl<64> frame("local", 64);
    ptx_thread_info thread(kernel);
    thread.init(ctx->the_gpgpusim->g_the_gpu, nullptr, 0, 0, 0, 0, true);
    thread.m_local_mem = &frame;
    ptx_reg_t value;
    value.u64 = 0x1122334455667788ull;
    thread.set_reg(&src, value);
    const unsigned saved = 77;
    frame.write(bytes, sizeof(saved), &saved, nullptr, nullptr);

    const auto buffer = copy_arg_to_buffer(&thread, operand_info(&src, ctx), &dst);
    copy_buffer_to_frame(&thread, buffer);

    unsigned long long result = 0;
    unsigned adjacent = 0;
    frame.read(0, bytes, &result);
    frame.read(bytes, sizeof(adjacent), &adjacent);
    EXPECT_EQ(result, bytes == 4 ? 0x55667788u : value.u64);
    EXPECT_EQ(adjacent, saved);
  }
}
