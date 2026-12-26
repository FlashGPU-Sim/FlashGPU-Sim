// Error log management (cuLogs* driver API and cudaLogs* runtime
// API, CUDA 13).  Both surfaces share one log buffer and one callback
// registry, as they do in the real driver/runtime pair.
//
// Model: a bounded ring of formatted records (25600 bytes of payload,
// matching the documented driver cap).  Each record carries a
// monotonically increasing sequence number; a log iterator is such a
// sequence number.  Dumping from an iterator emits every retained
// record at or after it and advances the iterator past the last
// record emitted.  If records the iterator pointed at have already
// been overwritten, a truncation indication is emitted first.
// Callbacks are invoked synchronously when a record is appended;
// records are appended for driver/runtime errors this library itself
// reports (for example an unimplemented API or an invalid logs call).

#include <deque>
#include <mutex>

namespace {

struct FlashLogRecord {
  unsigned int sequence;
  int level;  // 0 = error, 1 = warning
  std::string text;  // without trailing newline
};

struct FlashLogCallback {
  void (*func)(void *data, int level, char *message, size_t length);
  void *data;
};

struct FlashLogsState {
  std::mutex mutex;
  std::deque<FlashLogRecord> records;
  size_t payload_bytes = 0;
  unsigned int next_sequence = 1;
  std::map<void *, FlashLogCallback> callbacks;
};

FlashLogsState &flash_logs_state() {
  static FlashLogsState state;
  return state;
}

const size_t kFlashLogsCapacity = 25600;

std::string flash_logs_render(const FlashLogRecord &record) {
  return std::string(record.level == 0 ? "[error] " : "[warning] ") +
         record.text + "\n";
}

// Collect the dump text for records at/after `from` (0 = all
// retained).  Sets *next to the iterator value after the dump.
std::string flash_logs_collect(unsigned int from, unsigned int *next) {
  FlashLogsState &state = flash_logs_state();
  std::string out;
  if (!state.records.empty() && from != 0 &&
      from < state.records.front().sequence) {
    out += "[warning] log buffer truncated; oldest records overwritten\n";
  }
  for (const FlashLogRecord &record : state.records) {
    if (from == 0 || record.sequence >= from) {
      out += flash_logs_render(record);
    }
  }
  *next = state.next_sequence;
  return out;
}

bool flash_logs_dump_to_memory(unsigned int *iterator, char *buffer,
                               size_t *size) {
  if (size == NULL) return false;
  if (buffer == NULL && *size != 0) return false;
  FlashLogsState &state = flash_logs_state();
  std::lock_guard<std::mutex> lock(state.mutex);
  unsigned int from = iterator ? *iterator : 0;
  unsigned int next = from;
  std::string text = flash_logs_collect(from, &next);
  if (text.empty()) {
    if (buffer && *size > 0) buffer[0] = '\0';
    *size = 0;
    if (iterator) *iterator = next;
    return true;
  }
  if (*size < 2) {
    // Not even one message plus the terminator fits.
    *size = 0;
    return false;
  }
  size_t capacity = *size - 1;  // room for the null terminator
  std::string out = text;
  if (out.size() > capacity) {
    // Keep the most recent records that fit, preceded by a
    // truncation indication, per the documented behaviour.
    const std::string note =
        "[warning] log buffer truncated; oldest records omitted\n";
    std::string tail;
    for (auto it = state.records.rbegin(); it != state.records.rend();
         ++it) {
      if (from != 0 && it->sequence < from) break;
      std::string line = flash_logs_render(*it);
      if (note.size() + line.size() + tail.size() > capacity) break;
      tail = line + tail;
    }
    if (tail.empty()) {
      *size = 0;
      return false;
    }
    out = note + tail;
  }
  memcpy(buffer, out.data(), out.size());
  buffer[out.size()] = '\0';
  *size = out.size();
  if (iterator) *iterator = next;
  return true;
}

bool flash_logs_dump_to_file(unsigned int *iterator, const char *path) {
  if (path == NULL || path[0] == '\0') return false;
  FlashLogsState &state = flash_logs_state();
  std::string text;
  unsigned int next = 0;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    text = flash_logs_collect(iterator ? *iterator : 0, &next);
  }
  FILE *file = fopen(path, "w");
  if (file == NULL) return false;
  bool ok = text.empty() ||
            fwrite(text.data(), 1, text.size(), file) == text.size();
  ok = fclose(file) == 0 && ok;
  if (ok && iterator) *iterator = next;
  return ok;
}

}  // namespace

extern "C" void flash_logs_append(int level, const char *message) {
  if (message == NULL) return;
  FlashLogsState &state = flash_logs_state();
  std::vector<FlashLogCallback> callbacks;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    FlashLogRecord record;
    record.sequence = state.next_sequence++;
    record.level = level;
    record.text = message;
    state.payload_bytes += record.text.size() + 1;
    state.records.push_back(record);
    while (state.payload_bytes > kFlashLogsCapacity &&
           state.records.size() > 1) {
      state.payload_bytes -= state.records.front().text.size() + 1;
      state.records.pop_front();
    }
    for (const auto &entry : state.callbacks) {
      callbacks.push_back(entry.second);
    }
  }
  // Invoke outside the lock so a callback may itself use the logs API.
  std::string copy = message;
  for (const FlashLogCallback &callback : callbacks) {
    callback.func(callback.data, level, &copy[0], copy.size());
  }
}

namespace {

typedef void (*FlashLogsCallback)(void *data, int level, char *message,
                                  size_t length);

bool flash_logs_register(FlashLogsCallback func, void *data, void **out) {
  if (func == NULL) return false;
  FlashLogsState &state = flash_logs_state();
  std::lock_guard<std::mutex> lock(state.mutex);
  void *handle = (void *)new char;
  FlashLogCallback callback;
  callback.func = func;
  callback.data = data;
  state.callbacks[handle] = callback;
  if (out) *out = handle;
  return true;
}

bool flash_logs_unregister(void *handle) {
  if (handle == NULL) return false;
  FlashLogsState &state = flash_logs_state();
  std::lock_guard<std::mutex> lock(state.mutex);
  auto it = state.callbacks.find(handle);
  if (it == state.callbacks.end()) return false;
  state.callbacks.erase(it);
  delete (char *)handle;
  return true;
}

bool flash_logs_current(unsigned int *iterator_out, unsigned int flags) {
  if (iterator_out == NULL || flags != 0) return false;
  FlashLogsState &state = flash_logs_state();
  std::lock_guard<std::mutex> lock(state.mutex);
  *iterator_out = state.next_sequence;
  return true;
}

void flash_logs_report_invalid(const char *api) {
  char message[256];
  snprintf(message, sizeof(message), "%s: invalid argument", api);
  flash_logs_append(0, message);
}

}  // namespace

extern "C" {

// Driver API (CUresult / CUlogIterator / CUlogsCallbackHandle).
CUresult CUDAAPI cuLogsRegisterCallback(FlashLogsCallback callbackFunc,
                                        void *userData,
                                        void **callback_out) {
  if (!flash_logs_register(callbackFunc, userData, callback_out)) {
    flash_logs_report_invalid("cuLogsRegisterCallback");
    return CUDA_ERROR_INVALID_VALUE;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLogsUnregisterCallback(void *callback) {
  if (!flash_logs_unregister(callback)) {
    flash_logs_report_invalid("cuLogsUnregisterCallback");
    return CUDA_ERROR_INVALID_VALUE;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLogsCurrent(unsigned int *iterator_out,
                               unsigned int flags) {
  if (!flash_logs_current(iterator_out, flags)) {
    flash_logs_report_invalid("cuLogsCurrent");
    return CUDA_ERROR_INVALID_VALUE;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLogsDumpToFile(unsigned int *iterator,
                                  const char *pathToFile,
                                  unsigned int flags) {
  if (flags != 0 || !flash_logs_dump_to_file(iterator, pathToFile)) {
    flash_logs_report_invalid("cuLogsDumpToFile");
    return CUDA_ERROR_INVALID_VALUE;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLogsDumpToMemory(unsigned int *iterator, char *buffer,
                                    size_t *size, unsigned int flags) {
  if (flags != 0 || !flash_logs_dump_to_memory(iterator, buffer, size)) {
    flash_logs_report_invalid("cuLogsDumpToMemory");
    return CUDA_ERROR_INVALID_VALUE;
  }
  return CUDA_SUCCESS;
}

// Runtime API (cudaError_t / cudaLogIterator / cudaLogsCallbackHandle).
cudaError_t CUDARTAPI cudaLogsRegisterCallback(FlashLogsCallback callbackFunc,
                                               void *userData,
                                               void **callback_out) {
  if (!flash_logs_register(callbackFunc, userData, callback_out)) {
    flash_logs_report_invalid("cudaLogsRegisterCallback");
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaLogsUnregisterCallback(void *callback) {
  if (!flash_logs_unregister(callback)) {
    flash_logs_report_invalid("cudaLogsUnregisterCallback");
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaLogsCurrent(unsigned int *iterator_out,
                                      unsigned int flags) {
  if (!flash_logs_current(iterator_out, flags)) {
    flash_logs_report_invalid("cudaLogsCurrent");
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaLogsDumpToFile(unsigned int *iterator,
                                         const char *pathToFile,
                                         unsigned int flags) {
  if (flags != 0 || !flash_logs_dump_to_file(iterator, pathToFile)) {
    flash_logs_report_invalid("cudaLogsDumpToFile");
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaLogsDumpToMemory(unsigned int *iterator,
                                           char *buffer, size_t *size,
                                           unsigned int flags) {
  if (flags != 0 || !flash_logs_dump_to_memory(iterator, buffer, size)) {
    flash_logs_report_invalid("cudaLogsDumpToMemory");
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  return g_last_cudaError = cudaSuccess;
}

}  // extern "C"
