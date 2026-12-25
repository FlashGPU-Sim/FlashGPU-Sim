#include <gtest/gtest.h>

#include "../../../src/gpgpu-sim/pipeline_width_config.h"

namespace {

constexpr size_t kPipelineStages = 19;
constexpr size_t kTmaInputStage = 13;
constexpr size_t kTmaOutputStage = 14;
constexpr size_t kTensorMapInputStage = 17;
constexpr size_t kTensorMapOutputStage = 18;

std::vector<bool> optional_stages_disabled() {
  std::vector<bool> enabled(kPipelineStages, true);
  enabled[kTmaInputStage] = false;
  enabled[kTmaOutputStage] = false;
  enabled[kTensorMapInputStage] = false;
  enabled[kTensorMapOutputStage] = false;
  return enabled;
}

TEST(PipelineWidthMappingTest, CompactListSkipsDisabledStages) {
  std::vector<int> widths;
  std::string error;
  ASSERT_TRUE(pipeline_width_config::parse_and_map(
      "4,4,4,4,4,4,4,4,4,4,8,4,4,4,4", optional_stages_disabled(),
      &widths, &error)) << error;

  EXPECT_EQ(widths[10], 8);
  EXPECT_EQ(widths[kTmaInputStage], 0);
  EXPECT_EQ(widths[kTmaOutputStage], 0);
  EXPECT_EQ(widths[15], 4);
  EXPECT_EQ(widths[16], 4);
  EXPECT_EQ(widths[kTensorMapInputStage], 0);
  EXPECT_EQ(widths[kTensorMapOutputStage], 0);
}

TEST(PipelineWidthMappingTest, FullListPreservesStageIndexes) {
  std::vector<int> widths;
  std::string error;
  ASSERT_TRUE(pipeline_width_config::parse_and_map(
      "4,4,4,4,4,4,4,4,4,4,8,4,4,0,0,3,2,0,0",
      optional_stages_disabled(), &widths, &error)) << error;

  EXPECT_EQ(widths[kTmaInputStage], 0);
  EXPECT_EQ(widths[kTmaOutputStage], 0);
  EXPECT_EQ(widths[15], 3);
  EXPECT_EQ(widths[16], 2);
  EXPECT_EQ(widths[kTensorMapInputStage], 0);
  EXPECT_EQ(widths[kTensorMapOutputStage], 0);
}

TEST(PipelineWidthMappingTest, DefaultWidthsAcceptAllEnabledStages) {
  std::vector<int> widths;
  std::string error;
  ASSERT_TRUE(pipeline_width_config::parse_and_map(
      "1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1",
      std::vector<bool>(kPipelineStages, true), &widths, &error)) << error;
  EXPECT_EQ(widths.size(), kPipelineStages);
  EXPECT_EQ(widths[0], 1);
  EXPECT_EQ(widths[kPipelineStages - 1], 1);
}

TEST(PipelineWidthMappingTest, RejectsUnexpectedTokenCount) {
  std::vector<int> widths;
  std::string error;
  EXPECT_FALSE(pipeline_width_config::parse_and_map(
      "1,2", std::vector<bool>(kPipelineStages, true), &widths, &error));
  EXPECT_NE(error.find("Invalid pipeline width count"), std::string::npos);
}

TEST(PipelineWidthMappingTest, RejectsShortAndExtraCompactAndOverlongFull) {
  const char *invalid_widths[] = {
      "1,1,1,1,1,1,1,1,1,1,1,1,1,1",
      "1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1",
      "1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1",
  };
  for (const char *config : invalid_widths) {
    std::vector<int> widths;
    std::string error;
    EXPECT_FALSE(pipeline_width_config::parse_and_map(
        config, optional_stages_disabled(), &widths, &error));
    EXPECT_NE(error.find("Invalid pipeline width count"), std::string::npos);
  }
}

TEST(PipelineWidthMappingTest, RejectsNegativePartialEmptyAndOverflowValues) {
  const char *invalid_widths[] = {
      "4,4,4,4,4,4,4,4,4,4,8,4,4,-1,0,3,2,0,0",
      "4,4,4,4,4,4,4,4,4,4,8,4,4,4foo,0,3,2,0,0",
      "4,4,4,4,4,4,4,4,4,4,8,4,4,,0,3,2,0,0",
      "4,4,4,4,4,4,4,4,4,4,8,4,4,2147483648,0,3,2,0,0",
      "4,4,4,4,4,4,4,4,4,4,8,4,4,4,0,3,2,0,0,",
  };
  for (const char *config : invalid_widths) {
    std::vector<int> widths;
    std::string error;
    EXPECT_FALSE(pipeline_width_config::parse_and_map(
        config, optional_stages_disabled(), &widths, &error));
    EXPECT_NE(error.find("Invalid pipeline width value"), std::string::npos);
  }
}

}  // namespace
