#pragma once
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

// The native collector creates this directory per GTest. Keep complete output
// images even on a numerical failure, so hardware interpretation can be fixed
// without renting the server again. No file is written by ordinary CI runs.
template <typename T>
bool tcgen05_dump_raw(const std::string &name, const std::vector<T> &data) {
  const char *directory = std::getenv("TCGEN05_RAW_DIR");
  if (!directory) return true;
  const std::string path = std::string(directory) + "/" + name + ".bin";
  FILE *file = std::fopen(path.c_str(), "wb");
  if (!file) return false;
  const bool written =
      std::fwrite(data.data(), sizeof(T), data.size(), file) == data.size();
  const bool closed = std::fclose(file) == 0;
  return written && closed;
}
