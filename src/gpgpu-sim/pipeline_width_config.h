// Copyright (c) 2026 FlashGPU-Sim contributors.

#ifndef PIPELINE_WIDTH_CONFIG_H
#define PIPELINE_WIDTH_CONFIG_H

#include <cerrno>
#include <climits>
#include <cstdlib>
#include <string>
#include <vector>

namespace pipeline_width_config {

inline bool parse_and_map(const char *config, const std::vector<bool> &enabled,
                          std::vector<int> *mapped, std::string *error) {
  if (config == NULL) {
    *error = "Invalid pipeline width value: configuration is missing";
    return false;
  }
  std::vector<int> widths;
  const char *cursor = config;
  while (true) {
    char *end = NULL;
    errno = 0;
    long width = strtol(cursor, &end, 10);
    if (end == cursor || errno == ERANGE || width < 0 || width > INT_MAX) {
      *error = "Invalid pipeline width value near '" + std::string(cursor) +
               "': expected a non-negative integer";
      return false;
    }
    while (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r') {
      ++end;
    }
    if (*end != ',' && *end != '\0') {
      *error = "Invalid pipeline width value near '" + std::string(cursor) +
               "': expected a non-negative integer";
      return false;
    }
    widths.push_back(static_cast<int>(width));
    if (*end == '\0') break;
    cursor = end + 1;
  }

  size_t compact_count = 0;
  for (bool stage_enabled : enabled) compact_count += stage_enabled;
  if (widths.size() != enabled.size() && widths.size() != compact_count) {
    *error = "Invalid pipeline width count: " + std::to_string(widths.size()) +
             " (expected " + std::to_string(compact_count) + " or " +
             std::to_string(enabled.size()) + ")";
    return false;
  }

  const bool full_widths = widths.size() == enabled.size();
  mapped->assign(enabled.size(), 0);
  size_t cursor_index = 0;
  for (size_t stage = 0; stage < enabled.size(); ++stage) {
    if (full_widths || enabled[stage]) {
      (*mapped)[stage] = widths[cursor_index++];
    }
  }
  return true;
}

}  // namespace pipeline_width_config

#endif  // PIPELINE_WIDTH_CONFIG_H
