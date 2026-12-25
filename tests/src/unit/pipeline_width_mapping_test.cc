#include <gtest/gtest.h>

#include "../../../libcuda/gpgpu_context.h"
#include "gpgpu-sim/shader.h"
#include "option_parser.h"

namespace {

TEST(PipelineWidthMappingTest, CompactListSkipsDisabledTmaBeforeCpAsync) {
  shader_core_config config(GPGPU_Context());
  option_parser_t options = option_parser_create();
  config.reg_options(options);

  const char *arguments[] = {
      "test",
      "-gpgpu_shader_core_pipeline", "2048:32",
      "-gpgpu_pipeline_widths", "4,4,4,4,4,4,4,4,4,4,8,4,4,4,4",
      "-gpgpu_tensor_core_avail", "1",
      "-gpgpu_num_tma_units", "0",
      "-gpgpu_num_cp_async_units", "1",
      "-gpgpu_num_tensormap_units", "0",
  };
  option_parser_cmdline(options, sizeof(arguments) / sizeof(arguments[0]),
                        arguments);
  config.parse_pipeline_widths();

  EXPECT_EQ(config.pipe_widths[ID_OC_TENSOR_CORE], 4);
  EXPECT_EQ(config.pipe_widths[OC_EX_TENSOR_CORE], 4);
  EXPECT_EQ(config.pipe_widths[ID_OC_TMA], 0);
  EXPECT_EQ(config.pipe_widths[OC_EX_TMA], 0);
  EXPECT_EQ(config.pipe_widths[ID_OC_CP_ASYNC], 4);
  EXPECT_EQ(config.pipe_widths[OC_EX_CP_ASYNC], 4);
  EXPECT_EQ(config.pipe_widths[ID_OC_TENSOR_MAP], 0);
  EXPECT_EQ(config.pipe_widths[OC_EX_TENSOR_MAP], 0);

  option_parser_destroy(options);
}

TEST(PipelineWidthMappingTest, FullListPreservesStageIndexes) {
  shader_core_config config(GPGPU_Context());
  option_parser_t options = option_parser_create();
  config.reg_options(options);

  const char *arguments[] = {
      "test",
      "-gpgpu_pipeline_widths", "4,4,4,4,4,4,4,4,4,4,8,4,4,0,0,3,2,0,0",
      "-gpgpu_tensor_core_avail", "1",
      "-gpgpu_num_tma_units", "0",
      "-gpgpu_num_cp_async_units", "1",
      "-gpgpu_num_tensormap_units", "0",
  };
  option_parser_cmdline(options, sizeof(arguments) / sizeof(arguments[0]),
                        arguments);
  config.parse_pipeline_widths();

  EXPECT_EQ(config.pipe_widths[ID_OC_TMA], 0);
  EXPECT_EQ(config.pipe_widths[OC_EX_TMA], 0);
  EXPECT_EQ(config.pipe_widths[ID_OC_CP_ASYNC], 3);
  EXPECT_EQ(config.pipe_widths[OC_EX_CP_ASYNC], 2);
  EXPECT_EQ(config.pipe_widths[ID_OC_TENSOR_MAP], 0);
  EXPECT_EQ(config.pipe_widths[OC_EX_TENSOR_MAP], 0);

  option_parser_destroy(options);
}

TEST(PipelineWidthMappingTest, DefaultWidthsAcceptEnabledStages) {
  shader_core_config config(GPGPU_Context());
  option_parser_t options = option_parser_create();
  config.reg_options(options);
  const char *arguments[] = {
      "test", "-gpgpu_tensor_core_avail", "1",
      "-gpgpu_num_tma_units", "1", "-gpgpu_num_cp_async_units", "1",
      "-gpgpu_num_tensormap_units", "1",
  };
  option_parser_cmdline(options, sizeof(arguments) / sizeof(arguments[0]),
                        arguments);
  config.parse_pipeline_widths();
  EXPECT_EQ(config.pipe_widths[ID_OC_CP_ASYNC], 1);
  EXPECT_EQ(config.pipe_widths[OC_EX_TENSOR_MAP], 1);
  option_parser_destroy(options);
}

TEST(PipelineWidthMappingTest, RejectsUnexpectedTokenCount) {
  shader_core_config config(GPGPU_Context());
  option_parser_t options = option_parser_create();
  config.reg_options(options);
  const char *arguments[] = {"test", "-gpgpu_pipeline_widths", "1,2"};
  option_parser_cmdline(options, sizeof(arguments) / sizeof(arguments[0]),
                        arguments);
  EXPECT_DEATH(config.parse_pipeline_widths(), "Invalid pipeline width count");
  option_parser_destroy(options);
}

TEST(PipelineWidthMappingTest, RejectsShortAndExtraCompactAndOverlongFull) {
  const char *invalid_widths[] = {
      "1,1,1,1,1,1,1,1,1,1,1,1,1,1",
      "1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1",
      "1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1",
  };
  for (const char *widths : invalid_widths) {
    shader_core_config config(GPGPU_Context());
    option_parser_t options = option_parser_create();
    config.reg_options(options);
    const char *arguments[] = {
        "test", "-gpgpu_pipeline_widths", widths,
        "-gpgpu_tensor_core_avail", "1", "-gpgpu_num_cp_async_units", "1",
    };
    option_parser_cmdline(options, sizeof(arguments) / sizeof(arguments[0]),
                          arguments);
    EXPECT_DEATH(config.parse_pipeline_widths(), "Invalid pipeline width count");
    option_parser_destroy(options);
  }
}

TEST(PipelineWidthMappingTest, RejectsNegativePartialEmptyAndOverflowValues) {
  const char *invalid_widths[] = {
      "4,4,4,4,4,4,4,4,4,4,8,4,4,-1,0,3,2,0,0",
      "4,4,4,4,4,4,4,4,4,4,8,4,4,4foo,0,3,2,0,0",
      "4,4,4,4,4,4,4,4,4,4,8,4,4,,0,3,2,0,0",
      "4,4,4,4,4,4,4,4,4,4,8,4,4,2147483648,0,3,2,0,0",
  };
  for (const char *widths : invalid_widths) {
    shader_core_config config(GPGPU_Context());
    option_parser_t options = option_parser_create();
    config.reg_options(options);
    const char *arguments[] = {
        "test", "-gpgpu_pipeline_widths", widths,
        "-gpgpu_num_tma_units", "0",
    };
    option_parser_cmdline(options, sizeof(arguments) / sizeof(arguments[0]),
                          arguments);
    EXPECT_DEATH(config.parse_pipeline_widths(),
                 "Invalid pipeline width value");
    option_parser_destroy(options);
  }
}

}  // namespace
