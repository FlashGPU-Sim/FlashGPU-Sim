// Coredump attribute control (cuCoredump{Get,Set}Attribute{,Global}).
//
// The simulator does not produce GPU coredumps; this implements the
// attribute store faithfully so applications can configure and read
// back the settings: per-context values shadow the global values,
// which shadow the documented defaults (including the
// CUDA_ENABLE_COREDUMP_ON_EXCEPTION / CUDA_COREDUMP_FILE /
// CUDA_COREDUMP_PIPE environment overrides).  Attribute ids match
// CUcoredumpSettings in cuda.h; the vendored driver header predates
// them, so they are spelled numerically here.

#include <mutex>
#include <unistd.h>

namespace {

enum FlashCoredumpAttr {
  kCoredumpEnableOnException = 1,
  kCoredumpTriggerHost = 2,
  kCoredumpLightweight = 3,
  kCoredumpEnableUserTrigger = 4,
  kCoredumpFile = 5,
  kCoredumpPipe = 6,
  kCoredumpGenerationFlags = 7,
  kCoredumpMax = 8,
};

struct FlashCoredumpSettings {
  bool enable_on_exception = false;
  bool trigger_host = true;
  bool lightweight = false;
  bool enable_user_trigger = false;
  std::string file;
  std::string pipe;
  unsigned int generation_flags = 0;
  // Which attributes were explicitly set at this level.
  bool set[8] = {false};
};

std::string flash_coredump_default_name(const char *prefix) {
  char hostname[256] = "localhost";
  gethostname(hostname, sizeof(hostname) - 1);
  char name[512];
  snprintf(name, sizeof(name), "./%s.cuda.%s.%d", prefix, hostname,
           (int)getpid());
  return name;
}

FlashCoredumpSettings flash_coredump_defaults() {
  FlashCoredumpSettings settings;
  const char *enable = getenv("CUDA_ENABLE_COREDUMP_ON_EXCEPTION");
  if (enable && (strcmp(enable, "1") == 0 || strcmp(enable, "true") == 0)) {
    settings.enable_on_exception = true;
  }
  const char *file = getenv("CUDA_COREDUMP_FILE");
  settings.file = file ? file : flash_coredump_default_name("core");
  const char *pipe = getenv("CUDA_COREDUMP_PIPE");
  settings.pipe = pipe ? pipe : flash_coredump_default_name("corepipe");
  return settings;
}

struct FlashCoredumpState {
  std::mutex mutex;
  FlashCoredumpSettings global = flash_coredump_defaults();
  FlashCoredumpSettings local = flash_coredump_defaults();
};

FlashCoredumpState &flash_coredump_state() {
  static FlashCoredumpState state;
  return state;
}

bool flash_coredump_is_string(int attr) {
  return attr == kCoredumpFile || attr == kCoredumpPipe;
}

size_t flash_coredump_value_size(int attr, const FlashCoredumpSettings &s) {
  switch (attr) {
    case kCoredumpFile:
      return s.file.size() + 1;
    case kCoredumpPipe:
      return s.pipe.size() + 1;
    case kCoredumpGenerationFlags:
      return sizeof(unsigned int);
    default:
      return sizeof(bool);
  }
}

// Effective settings: local explicit values over global over defaults.
FlashCoredumpSettings flash_coredump_effective(bool global_only) {
  FlashCoredumpState &state = flash_coredump_state();
  FlashCoredumpSettings out = state.global;
  if (!global_only) {
    const FlashCoredumpSettings &local = state.local;
    if (local.set[kCoredumpEnableOnException])
      out.enable_on_exception = local.enable_on_exception;
    if (local.set[kCoredumpTriggerHost]) out.trigger_host = local.trigger_host;
    if (local.set[kCoredumpLightweight]) out.lightweight = local.lightweight;
    if (local.set[kCoredumpEnableUserTrigger])
      out.enable_user_trigger = local.enable_user_trigger;
    if (local.set[kCoredumpFile]) out.file = local.file;
    if (local.set[kCoredumpPipe]) out.pipe = local.pipe;
    if (local.set[kCoredumpGenerationFlags])
      out.generation_flags = local.generation_flags;
  }
  return out;
}

CUresult flash_coredump_get(int attr, void *value, size_t *size,
                            bool global_only) {
  if (attr <= 0 || attr >= kCoredumpMax || size == NULL) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  FlashCoredumpState &state = flash_coredump_state();
  std::lock_guard<std::mutex> lock(state.mutex);
  FlashCoredumpSettings effective = flash_coredump_effective(global_only);
  size_t needed = flash_coredump_value_size(attr, effective);
  if (value == NULL) {
    *size = needed;
    return CUDA_SUCCESS;
  }
  if (*size < needed) {
    *size = needed;
    return CUDA_ERROR_INVALID_VALUE;
  }
  switch (attr) {
    case kCoredumpEnableOnException:
      *(bool *)value = effective.enable_on_exception;
      break;
    case kCoredumpTriggerHost:
      *(bool *)value = effective.trigger_host;
      break;
    case kCoredumpLightweight:
      *(bool *)value = effective.lightweight;
      break;
    case kCoredumpEnableUserTrigger:
      *(bool *)value = effective.enable_user_trigger;
      break;
    case kCoredumpFile:
      memcpy(value, effective.file.c_str(), needed);
      break;
    case kCoredumpPipe:
      memcpy(value, effective.pipe.c_str(), needed);
      break;
    case kCoredumpGenerationFlags:
      *(unsigned int *)value = effective.generation_flags;
      break;
  }
  *size = needed;
  return CUDA_SUCCESS;
}

CUresult flash_coredump_set(int attr, void *value, size_t *size,
                            bool global_only) {
  if (attr <= 0 || attr >= kCoredumpMax || value == NULL || size == NULL) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  FlashCoredumpState &state = flash_coredump_state();
  std::lock_guard<std::mutex> lock(state.mutex);
  FlashCoredumpSettings &target =
      global_only ? state.global : state.local;
  if (flash_coredump_is_string(attr)) {
    if (*size == 0 || *size > 1024) return CUDA_ERROR_INVALID_VALUE;
    std::string text((const char *)value,
                     strnlen((const char *)value, *size));
    if (text.empty()) return CUDA_ERROR_INVALID_VALUE;
    if (attr == kCoredumpFile) {
      target.file = text;
    } else {
      target.pipe = text;
    }
  } else if (attr == kCoredumpGenerationFlags) {
    if (*size < sizeof(unsigned int)) return CUDA_ERROR_INVALID_VALUE;
    unsigned int flags = *(unsigned int *)value;
    // Bits 0..5 are the documented generation flags.
    if (flags & ~0x3fu) return CUDA_ERROR_INVALID_VALUE;
    target.generation_flags = flags;
  } else {
    if (*size < sizeof(bool)) return CUDA_ERROR_INVALID_VALUE;
    bool flag = *(bool *)value;
    switch (attr) {
      case kCoredumpEnableOnException:
        target.enable_on_exception = flag;
        break;
      case kCoredumpTriggerHost:
        target.trigger_host = flag;
        break;
      case kCoredumpLightweight:
        target.lightweight = flag;
        break;
      case kCoredumpEnableUserTrigger:
        target.enable_user_trigger = flag;
        break;
    }
  }
  target.set[attr] = true;
  return CUDA_SUCCESS;
}

}  // namespace

extern "C" {

CUresult CUDAAPI cuCoredumpGetAttribute(int attrib, void *value,
                                        size_t *size) {
  return flash_coredump_get(attrib, value, size, false);
}

CUresult CUDAAPI cuCoredumpSetAttribute(int attrib, void *value,
                                        size_t *size) {
  return flash_coredump_set(attrib, value, size, false);
}

CUresult CUDAAPI cuCoredumpGetAttributeGlobal(int attrib, void *value,
                                              size_t *size) {
  return flash_coredump_get(attrib, value, size, true);
}

CUresult CUDAAPI cuCoredumpSetAttributeGlobal(int attrib, void *value,
                                              size_t *size) {
  return flash_coredump_set(attrib, value, size, true);
}

}  // extern "C"
