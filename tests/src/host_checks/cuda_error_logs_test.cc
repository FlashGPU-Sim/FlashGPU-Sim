// Host checks for cuLogs* / cudaLogs* error log management.
#include <gtest/gtest.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>

extern "C" {
typedef void (*LogsCallback)(void *data, int level, char *message,
                             size_t length);
int cuLogsRegisterCallback(LogsCallback func, void *data, void **out);
int cuLogsUnregisterCallback(void *callback);
int cuLogsCurrent(unsigned int *iterator_out, unsigned int flags);
int cuLogsDumpToFile(unsigned int *iterator, const char *path,
                     unsigned int flags);
int cuLogsDumpToMemory(unsigned int *iterator, char *buffer, size_t *size,
                       unsigned int flags);
int cudaLogsRegisterCallback(LogsCallback func, void *data, void **out);
int cudaLogsUnregisterCallback(void *callback);
int cudaLogsCurrent(unsigned int *iterator_out, unsigned int flags);
int cudaLogsDumpToMemory(unsigned int *iterator, char *buffer, size_t *size,
                         unsigned int flags);
int cudaLogsDumpToFile(unsigned int *iterator, const char *path,
                       unsigned int flags);
}

namespace {
struct Sink {
  int calls = 0;
  int level = -1;
  std::string message;
};
void on_log(void *data, int level, char *message, size_t length) {
  Sink *sink = (Sink *)data;
  sink->calls++;
  sink->level = level;
  sink->message.assign(message, length);
}
}  // namespace

TEST(CudaLogs, ValidationAndCallback) {
  EXPECT_EQ(cuLogsRegisterCallback(nullptr, nullptr, nullptr), 1);
  EXPECT_EQ(cudaLogsRegisterCallback(nullptr, nullptr, nullptr), 1);
  unsigned int it = 0;
  EXPECT_EQ(cuLogsCurrent(nullptr, 0), 1);
  EXPECT_EQ(cuLogsCurrent(&it, 1), 1);
  EXPECT_EQ(cudaLogsCurrent(&it, 1), 1);
  EXPECT_EQ(cuLogsUnregisterCallback(nullptr), 1);

  Sink sink;
  void *handle = nullptr;
  ASSERT_EQ(cuLogsRegisterCallback(on_log, &sink, &handle), 0);
  ASSERT_NE(handle, nullptr);
  // An invalid call is itself logged and reaches the callback.
  unsigned int cur = 0;
  EXPECT_EQ(cuLogsCurrent(&cur, 99), 1);
  EXPECT_GE(sink.calls, 1);
  EXPECT_EQ(sink.level, 0);
  EXPECT_NE(sink.message.find("cuLogsCurrent"), std::string::npos);
  EXPECT_EQ(cuLogsUnregisterCallback(handle), 0);
  EXPECT_EQ(cuLogsUnregisterCallback(handle), 1);
}

TEST(CudaLogs, DumpToMemoryAdvancesIterator) {
  unsigned int it = 0;
  ASSERT_EQ(cudaLogsCurrent(&it, 0), 0);
  // Provoke one record after the iterator.
  unsigned int dummy = 0;
  EXPECT_EQ(cuLogsCurrent(&dummy, 7), 1);
  char buffer[4096];
  size_t size = sizeof(buffer);
  ASSERT_EQ(cudaLogsDumpToMemory(&it, buffer, &size, 0), 0);
  EXPECT_GT(size, 0u);
  EXPECT_EQ(std::strlen(buffer), size);
  EXPECT_NE(std::strstr(buffer, "cuLogsCurrent"), nullptr);
  // Iterator advanced: a second dump is empty.
  size = sizeof(buffer);
  ASSERT_EQ(cuLogsDumpToMemory(&it, buffer, &size, 0), 0);
  EXPECT_EQ(size, 0u);
  EXPECT_STREQ(buffer, "");
  // Null iterator dumps everything retained.
  size = sizeof(buffer);
  ASSERT_EQ(cuLogsDumpToMemory(nullptr, buffer, &size, 0), 0);
  EXPECT_GT(size, 0u);
  // Too-small buffer fails closed.
  unsigned int all = 1;
  size = 1;
  EXPECT_EQ(cuLogsDumpToMemory(&all, buffer, &size, 0), 1);
  EXPECT_EQ(size, 0u);
  EXPECT_EQ(cuLogsDumpToMemory(&all, buffer, nullptr, 0), 1);
  EXPECT_EQ(cuLogsDumpToMemory(&all, buffer, &size, 1), 1);
}

TEST(CudaLogs, DumpToFile) {
  char path[] = "/tmp/flash_logs_test_XXXXXX";
  int fd = mkstemp(path);
  ASSERT_GE(fd, 0);
  close(fd);
  unsigned int it = 0;
  ASSERT_EQ(cuLogsCurrent(&it, 0), 0);
  unsigned int dummy = 0;
  EXPECT_EQ(cudaLogsCurrent(&dummy, 3), 1);
  ASSERT_EQ(cudaLogsDumpToFile(&it, path, 0), 0);
  FILE *file = fopen(path, "r");
  ASSERT_NE(file, nullptr);
  char content[4096] = {0};
  size_t read = fread(content, 1, sizeof(content) - 1, file);
  fclose(file);
  unlink(path);
  EXPECT_GT(read, 0u);
  EXPECT_NE(std::strstr(content, "cudaLogsCurrent"), nullptr);
  EXPECT_EQ(cuLogsDumpToFile(nullptr, nullptr, 0), 1);
  EXPECT_EQ(cuLogsDumpToFile(nullptr, "/nonexistent-dir-xyz/log", 0), 1);
}
