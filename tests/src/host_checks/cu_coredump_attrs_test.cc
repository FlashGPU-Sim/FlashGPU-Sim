// Host checks for cuCoredump{Get,Set}Attribute{,Global}.
#include <gtest/gtest.h>
#include <cstring>
#include <string>

extern "C" {
int cuCoredumpGetAttribute(int attrib, void *value, size_t *size);
int cuCoredumpSetAttribute(int attrib, void *value, size_t *size);
int cuCoredumpGetAttributeGlobal(int attrib, void *value, size_t *size);
int cuCoredumpSetAttributeGlobal(int attrib, void *value, size_t *size);
}

namespace {
enum Attr {
  kEnableOnException = 1,
  kTriggerHost = 2,
  kLightweight = 3,
  kEnableUserTrigger = 4,
  kFile = 5,
  kPipe = 6,
  kGenerationFlags = 7,
  kMax = 8,
};
bool get_bool(int attr, bool global = false) {
  bool value = false;
  size_t size = sizeof(value);
  int rc = global ? cuCoredumpGetAttributeGlobal(attr, &value, &size)
                  : cuCoredumpGetAttribute(attr, &value, &size);
  EXPECT_EQ(rc, 0);
  EXPECT_EQ(size, sizeof(bool));
  return value;
}
void set_bool(int attr, bool value, bool global = false) {
  size_t size = sizeof(value);
  int rc = global ? cuCoredumpSetAttributeGlobal(attr, &value, &size)
                  : cuCoredumpSetAttribute(attr, &value, &size);
  EXPECT_EQ(rc, 0);
}
}  // namespace

TEST(CuCoredump, DefaultsAndSizeQuery) {
  size_t size = 0;
  EXPECT_EQ(cuCoredumpGetAttribute(kEnableOnException, nullptr, &size), 0);
  EXPECT_EQ(size, sizeof(bool));
  EXPECT_EQ(cuCoredumpGetAttribute(kGenerationFlags, nullptr, &size), 0);
  EXPECT_EQ(size, sizeof(unsigned int));
  EXPECT_EQ(cuCoredumpGetAttribute(kFile, nullptr, &size), 0);
  EXPECT_GT(size, 1u);
  std::string file(size, '\0');
  size_t file_size = size;
  ASSERT_EQ(cuCoredumpGetAttribute(kFile, &file[0], &file_size), 0);
  EXPECT_NE(file.find("core"), std::string::npos);
  EXPECT_TRUE(get_bool(kTriggerHost));
}

TEST(CuCoredump, LocalShadowsGlobal) {
  set_bool(kLightweight, true, /*global=*/true);
  EXPECT_TRUE(get_bool(kLightweight));
  EXPECT_TRUE(get_bool(kLightweight, true));
  set_bool(kLightweight, false);
  EXPECT_FALSE(get_bool(kLightweight));
  EXPECT_TRUE(get_bool(kLightweight, true));
  // Restore defaults for other tests.
  set_bool(kLightweight, false, true);
  set_bool(kLightweight, false);
}

TEST(CuCoredump, StringsAndFlags) {
  const char *path = "/tmp/flash-core-test";
  size_t size = std::strlen(path) + 1;
  ASSERT_EQ(cuCoredumpSetAttribute(kFile, (void *)path, &size), 0);
  char buffer[256] = {0};
  size = sizeof(buffer);
  ASSERT_EQ(cuCoredumpGetAttribute(kFile, buffer, &size), 0);
  EXPECT_STREQ(buffer, path);
  EXPECT_EQ(size, std::strlen(path) + 1);
  // Too-small buffer reports the needed size.
  size = 4;
  EXPECT_EQ(cuCoredumpGetAttribute(kFile, buffer, &size), 1);
  EXPECT_EQ(size, std::strlen(path) + 1);

  unsigned int flags = (1u << 1) | (1u << 3);
  size = sizeof(flags);
  ASSERT_EQ(cuCoredumpSetAttribute(kGenerationFlags, &flags, &size), 0);
  unsigned int read_back = 0;
  size = sizeof(read_back);
  ASSERT_EQ(cuCoredumpGetAttribute(kGenerationFlags, &read_back, &size), 0);
  EXPECT_EQ(read_back, flags);
  unsigned int bad_flags = 1u << 20;
  size = sizeof(bad_flags);
  EXPECT_EQ(cuCoredumpSetAttribute(kGenerationFlags, &bad_flags, &size), 1);
}

TEST(CuCoredump, Validation) {
  bool value = true;
  size_t size = sizeof(value);
  EXPECT_EQ(cuCoredumpGetAttribute(0, &value, &size), 1);
  EXPECT_EQ(cuCoredumpGetAttribute(kMax, &value, &size), 1);
  EXPECT_EQ(cuCoredumpGetAttribute(kEnableOnException, &value, nullptr), 1);
  EXPECT_EQ(cuCoredumpSetAttribute(kEnableOnException, nullptr, &size), 1);
  EXPECT_EQ(cuCoredumpSetAttributeGlobal(99, &value, &size), 1);
  size = 0;
  EXPECT_EQ(cuCoredumpSetAttribute(kFile, (void *)"x", &size), 1);
}
