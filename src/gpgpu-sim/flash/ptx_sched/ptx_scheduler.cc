#include "ptx_scheduler.h"

#include "../../../../libcuda/gpgpu_context.h"
#include "../../../cuda-sim/opcodes.h"
#include "../../../cuda-sim/ptx_ir.h"
#include "ptx.tab.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dirent.h>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <vector>

namespace {

const char *k_ptx_reorder_dump_dir = "sass_ptxline";

enum class inst_class_t {
  tensor,
  ldmatrix,
  sfu,
  fp32,
  shfl,
  mem,
  intp,
  control,
  other,
  boundary
};

enum class pipe_t {
  tensor,
  sfu,
  ldst,
  fp32,
  xbar,
  intp,
  control,
  other,
  count
};

typedef std::set<const symbol *> reg_set_t;

struct sched_inst_t {
  ptx_instruction *inst;
  unsigned original_index;
  inst_class_t cls;
  reg_set_t defs;
  reg_set_t uses;
};

struct dep_edge_t {
  unsigned src;
  unsigned dst;
  unsigned latency;
  bool raw;
};

struct dep_graph_t {
  std::vector<std::set<unsigned>> succ;
  std::vector<unsigned> indeg;
  std::vector<dep_edge_t> edges;
};

struct scheduling_state_t {
  unsigned next_issue;
  std::map<const symbol *, unsigned> register_ready;

  scheduling_state_t() : next_issue(0) {}

  void reset_control_scope() {
    next_issue = 0;
    register_ready.clear();
  }
};

struct role_signature_t {
  char token;
  unsigned rank;
  int stage;
  int chain;
  unsigned pred_ld_count;
  std::vector<int> pred_ld_fanout;
  std::vector<int> pred_ld_stage;
  unsigned pred_tensor_count;
  unsigned succ_tensor_count;
  std::vector<int> succ_tensor_stage;
  std::vector<int> succ_tensor_chain;

  role_signature_t()
      : token('?'), rank(0), stage(-1), chain(-1), pred_ld_count(0),
        pred_tensor_count(0), succ_tensor_count(0) {}
};

struct guide_item_t {
  char token;
  role_signature_t sig;

  guide_item_t() : token('?') {}
};

struct reorder_stats_t {
  unsigned regions;
  unsigned segments;
  unsigned skipped_segments;
  unsigned total_insts;
  unsigned moved_slots;
  unsigned moved_distance;
  unsigned max_moved_distance;
  unsigned max_segment;
  unsigned edges;
  unsigned compiler_view_insts;
  unsigned compiler_view_roundtrips;
  unsigned compiler_pack_fusions;
  std::map<unsigned, unsigned> segment_length_histogram;
  unsigned sass_guided_segments;
  unsigned sass_guided_fallback_segments;
  unsigned sass_guide_cursor;
  std::string sass_guide_source;
  std::string sass_guide_head;

  reorder_stats_t()
      : regions(0), segments(0), skipped_segments(0), total_insts(0),
        moved_slots(0), moved_distance(0), max_moved_distance(0),
        max_segment(0), edges(0), compiler_view_insts(0),
        compiler_view_roundtrips(0), compiler_pack_fusions(0),
        sass_guided_segments(0), sass_guided_fallback_segments(0),
        sass_guide_cursor(0) {}
};

struct sass_function_guide_t {
  std::string name;
  std::string lt_stream;
  std::vector<guide_item_t> guide_items;
  unsigned tensor_count;
  unsigned ldmatrix_count;

  sass_function_guide_t() : tensor_count(0), ldmatrix_count(0) {}
};

struct sass_primary_rules_t {
  bool parsed;
  bool ok;
  std::string arch;
  std::string gpu;
  std::string toolchain;
  std::string error;
  std::map<std::string, std::set<std::string>> primary_opcode;
  std::map<std::string, std::set<std::string>> attached_opcode_allowlist;
  std::map<std::string, std::string> policy;

  sass_primary_rules_t() : parsed(false), ok(false) {}
};

struct sass_ptxline_inst_t {
  unsigned sass_index;
  unsigned sass_offset;
  unsigned ptx_line;
  std::string opcode;
  inst_class_t cls;
  char token;

  sass_ptxline_inst_t()
      : sass_index(0), sass_offset(0), ptx_line(0), cls(inst_class_t::other),
        token(0) {}
};

struct sass_ptxline_function_t {
  std::string name;
  std::vector<sass_ptxline_inst_t> insts;
};

struct sass_ptxline_file_t {
  bool parsed;
  bool ok;
  std::string error;
  std::vector<sass_ptxline_function_t> functions;

  sass_ptxline_file_t() : parsed(false), ok(false) {}
};

struct ptxline_inst_ref_t {
  const ptx_instruction *inst;
  unsigned original_index;
  std::string ptx_opcode;
  inst_class_t cls;

  ptxline_inst_ref_t()
      : inst(NULL), original_index(0), cls(inst_class_t::other) {}
};

struct ptxline_guide_item_t {
  unsigned ptx_line;
  unsigned original_index;
  std::string ptx_opcode;
  std::string sass_opcode;
  unsigned sass_offset;
  char token;

  ptxline_guide_item_t()
      : ptx_line(0), original_index(0), sass_offset(0), token('?') {}
};

struct ptxline_guide_t {
  std::string source;
  std::vector<ptxline_guide_item_t> items;
  unsigned matched_ptx_lines;

  ptxline_guide_t() : matched_ptx_lines(0) {}
};

inst_class_t classify_inst(const ptx_instruction *inst);
char class_token(inst_class_t cls);

bool mkdir_if_needed(const std::string &path) {
  if (path.empty())
    return false;

  struct stat st;
  if (stat(path.c_str(), &st) == 0)
    return S_ISDIR(st.st_mode);

  if (mkdir(path.c_str(), 0755) == 0)
    return true;

  if (errno == EEXIST && stat(path.c_str(), &st) == 0)
    return S_ISDIR(st.st_mode);

  return false;
}

bool ensure_directory(const std::string &path) {
  if (path.empty())
    return false;

  std::string partial;
  std::size_t pos = 0;
  if (path[0] == '/') {
    partial = "/";
    pos = 1;
  }

  while (pos < path.size()) {
    std::size_t next = path.find('/', pos);
    std::string part = path.substr(pos, next - pos);
    if (!part.empty()) {
      if (!partial.empty() && partial[partial.size() - 1] != '/')
        partial += "/";
      partial += part;
      if (!mkdir_if_needed(partial))
        return false;
    }
    if (next == std::string::npos)
      break;
    pos = next + 1;
  }

  return true;
}

std::string sanitize_filename_prefix(const std::string &name) {
  std::string out;
  out.reserve(std::min<std::size_t>(name.size(), 96));
  for (std::size_t i = 0; i < name.size() && out.size() < 96; ++i) {
    const unsigned char c = static_cast<unsigned char>(name[i]);
    if (std::isalnum(c) || c == '_' || c == '-' || c == '.')
      out += static_cast<char>(c);
    else
      out += '_';
  }
  if (out.empty())
    out = "function";
  return out;
}

const char *class_name(inst_class_t cls) {
  switch (cls) {
  case inst_class_t::tensor:
    return "tensor";
  case inst_class_t::ldmatrix:
    return "ldmatrix";
  case inst_class_t::sfu:
    return "sfu";
  case inst_class_t::fp32:
    return "fp32";
  case inst_class_t::shfl:
    return "shfl";
  case inst_class_t::mem:
    return "mem";
  case inst_class_t::intp:
    return "int";
  case inst_class_t::control:
    return "control";
  case inst_class_t::other:
    return "other";
  case inst_class_t::boundary:
    return "boundary";
  }
  return "unknown";
}

std::string trim_copy(const std::string &in) {
  std::size_t begin = 0;
  while (begin < in.size() &&
         std::isspace(static_cast<unsigned char>(in[begin])))
    ++begin;
  std::size_t end = in.size();
  while (end > begin && std::isspace(static_cast<unsigned char>(in[end - 1])))
    --end;
  return in.substr(begin, end - begin);
}

bool starts_with(const std::string &text, const char *prefix) {
  const std::size_t n = strlen(prefix);
  return text.size() >= n && text.compare(0, n, prefix) == 0;
}

std::string uppercase_copy(const std::string &in) {
  std::string out = in;
  for (std::size_t i = 0; i < out.size(); ++i)
    out[i] =
        static_cast<char>(std::toupper(static_cast<unsigned char>(out[i])));
  return out;
}

std::string lowercase_copy(const std::string &in) {
  std::string out = in;
  for (std::size_t i = 0; i < out.size(); ++i)
    out[i] =
        static_cast<char>(std::tolower(static_cast<unsigned char>(out[i])));
  return out;
}

void ptx_reorder_fatal(const char *fmt, ...) {
  fprintf(stderr, "GPGPU-Sim PTX: SASS-guided reorder fatal: ");
  va_list args;
  va_start(args, fmt);
  vfprintf(stderr, fmt, args);
  va_end(args);
  fprintf(stderr, "\n");
  std::abort();
}

bool string_ends_with(const std::string &text, const std::string &suffix) {
  return text.size() >= suffix.size() &&
         text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string join_strings(const std::vector<std::string> &values,
                         const char *separator) {
  std::ostringstream out;
  for (unsigned i = 0; i < values.size(); ++i) {
    if (i != 0)
      out << separator;
    out << values[i];
  }
  return out.str();
}

std::string find_unique_sass_primary_rules_file() {
  DIR *dir = opendir(".");
  if (dir == NULL) {
    ptx_reorder_fatal("failed to open current config directory for .rules "
                      "discovery: %s",
                      strerror(errno));
  }

  std::vector<std::string> matches;
  while (struct dirent *entry = readdir(dir)) {
    const std::string name = entry->d_name;
    if (name == "." || name == ".." || !string_ends_with(name, ".rules"))
      continue;

    struct stat st;
    if (stat(name.c_str(), &st) != 0 || !S_ISREG(st.st_mode))
      continue;
    matches.push_back(name);
  }
  closedir(dir);

  std::sort(matches.begin(), matches.end());
  if (matches.empty()) {
    ptx_reorder_fatal(
        "SASS PTX-line guide is enabled but no .rules file exists in the "
        "current config/run directory");
  }
  if (matches.size() != 1) {
    ptx_reorder_fatal(
        "SASS PTX-line guide requires exactly one .rules file in the current "
        "config/run directory, found: %s",
        join_strings(matches, ", ").c_str());
  }
  return matches[0];
}

std::string strip_rule_comment(const std::string &line) {
  const std::size_t comment = line.find('#');
  if (comment == std::string::npos)
    return trim_copy(line);
  return trim_copy(line.substr(0, comment));
}

std::vector<std::string> split_csv_values(const std::string &text,
                                          bool uppercase) {
  std::vector<std::string> values;
  std::size_t begin = 0;
  while (begin <= text.size()) {
    std::size_t comma = text.find(',', begin);
    const std::string raw = comma == std::string::npos
                                ? text.substr(begin)
                                : text.substr(begin, comma - begin);
    std::string value = trim_copy(raw);
    if (!value.empty())
      values.push_back(uppercase ? uppercase_copy(value)
                                 : lowercase_copy(value));
    if (comma == std::string::npos)
      break;
    begin = comma + 1;
  }
  return values;
}

std::string normalize_ptx_opcode_key(const std::string &opcode) {
  return lowercase_copy(trim_copy(opcode));
}

std::string normalize_sass_opcode_key(const std::string &opcode) {
  return uppercase_copy(trim_copy(opcode));
}

bool opcode_set_contains(const std::set<std::string> &values,
                         const std::string &opcode) {
  return values.find(normalize_sass_opcode_key(opcode)) != values.end();
}

std::string ptx_mnemonic_from_source(const ptx_instruction *inst) {
  if (inst == NULL)
    return std::string();
  if (inst->is_compiler_shift_add_mad())
    return "compiler.mad.lo.s32";

  std::string source = trim_copy(inst->get_source());
  std::size_t pos = 0;
  while (pos < source.size() &&
         (std::isspace(static_cast<unsigned char>(source[pos])) ||
          source[pos] == '{'))
    ++pos;

  if (pos < source.size() && source[pos] == '@') {
    while (pos < source.size() &&
           !std::isspace(static_cast<unsigned char>(source[pos])))
      ++pos;
    while (pos < source.size() &&
           (std::isspace(static_cast<unsigned char>(source[pos])) ||
            source[pos] == '{'))
      ++pos;
  }

  const std::size_t begin = pos;
  while (pos < source.size()) {
    const unsigned char c = static_cast<unsigned char>(source[pos]);
    if (std::isspace(c) || source[pos] == ';' || source[pos] == '}')
      break;
    ++pos;
  }

  if (pos == begin)
    return normalize_ptx_opcode_key(inst->get_opcode_cstr());
  return normalize_ptx_opcode_key(source.substr(begin, pos - begin));
}

inst_class_t classify_sass_opcode(const std::string &opcode) {
  const std::string op = uppercase_copy(opcode);
  if (starts_with(op, "LDSM"))
    return inst_class_t::ldmatrix;
  if (starts_with(op, "HMMA") || starts_with(op, "IMMA") ||
      starts_with(op, "DMMA") || starts_with(op, "WGMMA") ||
      starts_with(op, "MMA"))
    return inst_class_t::tensor;
  if (starts_with(op, "MUFU") || starts_with(op, "RRO"))
    return inst_class_t::sfu;
  if (starts_with(op, "FFMA") || starts_with(op, "FMUL") ||
      starts_with(op, "FADD") || starts_with(op, "FMNMX") ||
      starts_with(op, "FSET") || starts_with(op, "FSETP") ||
      starts_with(op, "F2F"))
    return inst_class_t::fp32;
  if (starts_with(op, "SHFL"))
    return inst_class_t::shfl;
  if (starts_with(op, "LDG") || starts_with(op, "LDC") ||
      starts_with(op, "ULDC") || starts_with(op, "LDS") ||
      starts_with(op, "STS") || starts_with(op, "STG") ||
      starts_with(op, "LDGSTS"))
    return inst_class_t::mem;
  if (starts_with(op, "BRA") || starts_with(op, "EXIT") ||
      starts_with(op, "RET") || starts_with(op, "BAR") ||
      starts_with(op, "DEPBAR") || starts_with(op, "LDGDEPBAR") ||
      starts_with(op, "NOP") || starts_with(op, "WARPSYNC") ||
      starts_with(op, "BSYNC"))
    return inst_class_t::control;
  if (starts_with(op, "I") || starts_with(op, "UI") ||
      starts_with(op, "UIMAD") || starts_with(op, "IMAD") ||
      starts_with(op, "LOP") || starts_with(op, "PLOP") ||
      starts_with(op, "MOV") || starts_with(op, "S2R") ||
      starts_with(op, "S2UR") || starts_with(op, "CS2R") ||
      starts_with(op, "LEA") || starts_with(op, "SHF") ||
      starts_with(op, "PRMT") || starts_with(op, "SEL") ||
      starts_with(op, "P2R") || starts_with(op, "R2P") ||
      starts_with(op, "VOTE"))
    return inst_class_t::intp;
  return inst_class_t::other;
}

bool parse_sass_instruction_line(const std::string &line, std::string *opcode,
                                 std::string *operands) {
  std::size_t pos = line.find("*/");
  if (pos == std::string::npos)
    return false;
  pos += 2;
  while (pos < line.size() &&
         std::isspace(static_cast<unsigned char>(line[pos])))
    ++pos;
  if (pos < line.size() && line[pos] == '@') {
    while (pos < line.size() &&
           !std::isspace(static_cast<unsigned char>(line[pos])))
      ++pos;
    while (pos < line.size() &&
           std::isspace(static_cast<unsigned char>(line[pos])))
      ++pos;
  }
  const std::size_t opcode_begin = pos;
  while (pos < line.size()) {
    const unsigned char c = static_cast<unsigned char>(line[pos]);
    if (std::isspace(c) || line[pos] == ';')
      break;
    ++pos;
  }
  if (pos == opcode_begin)
    return false;
  *opcode = line.substr(opcode_begin, pos - opcode_begin);
  while (pos < line.size() &&
         std::isspace(static_cast<unsigned char>(line[pos])))
    ++pos;
  const std::size_t operands_begin = pos;
  while (pos < line.size() && line[pos] != ';')
    ++pos;
  *operands = trim_copy(line.substr(operands_begin, pos - operands_begin));
  return true;
}

bool parse_sass_offset(const std::string &line, unsigned *offset) {
  const std::size_t begin = line.find("/*");
  if (begin == std::string::npos)
    return false;
  const std::size_t end = line.find("*/", begin + 2);
  if (end == std::string::npos || end <= begin + 2)
    return false;
  const std::string text = line.substr(begin + 2, end - begin - 2);
  char *parse_end = NULL;
  const unsigned long value = strtoul(text.c_str(), &parse_end, 16);
  if (parse_end == NULL || *parse_end != '\0')
    return false;
  *offset = static_cast<unsigned>(value);
  return true;
}

bool parse_sass_ptxline_marker(const std::string &line, unsigned *ptx_line) {
  const std::size_t marker = line.find("//##");
  if (marker == std::string::npos)
    return false;
  std::size_t line_pos = line.find("line ", marker);
  if (line_pos == std::string::npos)
    return false;
  line_pos += 5;
  while (line_pos < line.size() &&
         std::isspace(static_cast<unsigned char>(line[line_pos])))
    ++line_pos;
  if (line_pos == line.size() ||
      !std::isdigit(static_cast<unsigned char>(line[line_pos])))
    return false;
  char *parse_end = NULL;
  const unsigned long value = strtoul(line.c_str() + line_pos, &parse_end, 10);
  if (parse_end == NULL || parse_end == line.c_str() + line_pos)
    return false;
  *ptx_line = static_cast<unsigned>(value);
  return true;
}

bool parse_sass_function_name(const std::string &line, std::string *name) {
  const std::size_t text = line.find(".text.");
  if (text == std::string::npos)
    return false;
  std::size_t begin = text + 6;
  std::size_t end = begin;
  while (end < line.size()) {
    const unsigned char c = static_cast<unsigned char>(line[end]);
    if (std::isspace(c) || line[end] == ',' || line[end] == '"' ||
        line[end] == ':' || line[end] == '(')
      break;
    ++end;
  }
  if (end == begin)
    return false;
  *name = line.substr(begin, end - begin);
  return true;
}

bool parse_sass_typed_function_name(const std::string &line,
                                    std::string *name) {
  const std::size_t type = line.find(".type");
  if (type == std::string::npos)
    return false;
  const std::size_t function = line.find("@function", type + 5);
  if (function == std::string::npos)
    return false;
  const std::size_t comma = line.rfind(',', function);
  if (comma == std::string::npos)
    return false;
  std::size_t begin = type + 5;
  while (begin < comma && std::isspace(static_cast<unsigned char>(line[begin])))
    ++begin;
  std::size_t end = comma;
  while (end > begin && std::isspace(static_cast<unsigned char>(line[end - 1])))
    --end;
  if (end == begin)
    return false;
  *name = line.substr(begin, end - begin);
  return true;
}

sass_primary_rules_t parse_sass_primary_rules_from_file(const char *path) {
  sass_primary_rules_t rules;
  rules.parsed = true;
  if (path == NULL || path[0] == '\0') {
    rules.error = "empty primary hint file path";
    return rules;
  }

  std::ifstream in(path);
  if (!in.good()) {
    rules.error =
        std::string("failed to open primary hint file '") + path + "'";
    return rules;
  }

  std::string section;
  std::string line;
  unsigned lineno = 0;
  while (std::getline(in, line)) {
    ++lineno;
    line = strip_rule_comment(line);
    if (line.empty())
      continue;
    if (line[0] == '[' && line[line.size() - 1] == ']') {
      section = trim_copy(line.substr(1, line.size() - 2));
      continue;
    }

    const std::size_t equal = line.find('=');
    if (equal == std::string::npos) {
      std::ostringstream out;
      out << "invalid rule line " << lineno << ": " << line;
      rules.error = out.str();
      return rules;
    }

    const std::string key = trim_copy(line.substr(0, equal));
    const std::string value = trim_copy(line.substr(equal + 1));
    if (section == "metadata") {
      if (key == "arch")
        rules.arch = value;
      else if (key == "gpu")
        rules.gpu = value;
      else if (key == "toolchain")
        rules.toolchain = value;
    } else if (section == "primary_opcode") {
      const std::string ptx_opcode = normalize_ptx_opcode_key(key);
      const std::vector<std::string> values = split_csv_values(value, true);
      rules.primary_opcode[ptx_opcode].insert(values.begin(), values.end());
    } else if (section == "attached_opcode_allowlist") {
      const std::string ptx_opcode = normalize_ptx_opcode_key(key);
      const std::vector<std::string> values = split_csv_values(value, true);
      rules.attached_opcode_allowlist[ptx_opcode].insert(values.begin(),
                                                         values.end());
    } else if (section == "policy") {
      rules.policy[trim_copy(key)] = trim_copy(value);
    }
  }

  if (rules.primary_opcode.empty()) {
    rules.error = "primary hint file has no [primary_opcode] entries";
    return rules;
  }
  for (std::map<std::string, std::set<std::string>>::const_iterator it =
           rules.primary_opcode.begin();
       it != rules.primary_opcode.end(); ++it) {
    if (it->second.empty()) {
      rules.error =
          std::string("empty primary SASS opcode list for '") + it->first + "'";
      return rules;
    }
  }
  for (std::map<std::string, std::set<std::string>>::const_iterator it =
           rules.attached_opcode_allowlist.begin();
       it != rules.attached_opcode_allowlist.end(); ++it) {
    if (rules.primary_opcode.find(it->first) == rules.primary_opcode.end()) {
      rules.error =
          std::string("attached allowlist without primary rule for '") +
          it->first + "'";
      return rules;
    }
  }
  std::map<std::string, std::string>::const_iterator fallback =
      rules.policy.find("fallback");
  if (fallback != rules.policy.end() && fallback->second != "disabled") {
    rules.error = "SASS PTX-line guide requires policy fallback = disabled";
    return rules;
  }
  std::map<std::string, std::string>::const_iterator zero_primary =
      rules.policy.find("zero_primary_candidate");
  if (zero_primary != rules.policy.end() && zero_primary->second != "fatal" &&
      zero_primary->second != "plain") {
    rules.error = "policy zero_primary_candidate must be 'fatal' or 'plain'";
    return rules;
  }
  std::map<std::string, std::string>::const_iterator duplicate_primary =
      rules.policy.find("duplicate_identical_primary_candidates");
  if (duplicate_primary != rules.policy.end() &&
      duplicate_primary->second != "fatal" &&
      duplicate_primary->second != "plain") {
    rules.error = "policy duplicate_identical_primary_candidates must be "
                  "'fatal' or 'plain'";
    return rules;
  }

  rules.ok = true;
  return rules;
}

const sass_primary_rules_t &get_sass_primary_rules(const char *path) {
  static std::map<std::string, sass_primary_rules_t> cache;
  const std::string key = path == NULL ? std::string() : std::string(path);
  std::map<std::string, sass_primary_rules_t>::iterator found = cache.find(key);
  if (found != cache.end())
    return found->second;

  sass_primary_rules_t parsed = parse_sass_primary_rules_from_file(path);
  std::pair<std::map<std::string, sass_primary_rules_t>::iterator, bool>
      inserted = cache.insert(std::make_pair(key, parsed));
  return inserted.first->second;
}

sass_ptxline_file_t parse_sass_ptxline_file(const char *path) {
  sass_ptxline_file_t result;
  result.parsed = true;
  if (path == NULL || path[0] == '\0') {
    result.error = "empty SASS PTX-line file path";
    return result;
  }

  std::ifstream in(path);
  if (!in.good()) {
    result.error =
        std::string("failed to open SASS PTX-line file '") + path + "'";
    return result;
  }

  sass_ptxline_function_t current;
  bool have_function = false;
  unsigned current_ptx_line = 0;
  std::string line;
  while (std::getline(in, line)) {
    std::string function_name;
    if (parse_sass_function_name(line, &function_name)) {
      if (!have_function || function_name != current.name) {
        if (have_function && !current.insts.empty())
          result.functions.push_back(current);
        current = sass_ptxline_function_t();
        current.name = function_name;
        have_function = true;
        current_ptx_line = 0;
      }
      continue;
    }

    if (!have_function)
      continue;

    // ptxas can place a callable device function in its caller's .text section
    // under a local $caller$callee symbol. Keep it as a separate guide record;
    // helpers without line markers remain empty and are discarded below.
    std::string typed_function_name;
    if (parse_sass_typed_function_name(line, &typed_function_name) &&
        typed_function_name != current.name) {
      if (!current.insts.empty())
        result.functions.push_back(current);
      current = sass_ptxline_function_t();
      current.name = typed_function_name;
      have_function = true;
      current_ptx_line = 0;
      continue;
    }

    unsigned marked_line = 0;
    if (parse_sass_ptxline_marker(line, &marked_line)) {
      current_ptx_line = marked_line;
      continue;
    }

    std::string opcode;
    std::string operands;
    if (!parse_sass_instruction_line(line, &opcode, &operands))
      continue;

    unsigned sass_offset = 0;
    if (!parse_sass_offset(line, &sass_offset))
      continue;
    if (current_ptx_line == 0)
      continue;

    sass_ptxline_inst_t inst;
    inst.sass_index = current.insts.size();
    inst.sass_offset = sass_offset;
    inst.ptx_line = current_ptx_line;
    inst.opcode = normalize_sass_opcode_key(opcode);
    inst.cls = classify_sass_opcode(inst.opcode);
    inst.token = class_token(inst.cls);
    current.insts.push_back(inst);
  }

  if (have_function && !current.insts.empty())
    result.functions.push_back(current);

  if (result.functions.empty()) {
    result.error = "SASS PTX-line file has no parsed function records";
    return result;
  }
  result.ok = true;
  return result;
}

const sass_ptxline_file_t &get_sass_ptxline_file(const char *path) {
  static std::map<std::string, sass_ptxline_file_t> cache;
  const std::string key = path == NULL ? std::string() : std::string(path);
  std::map<std::string, sass_ptxline_file_t>::iterator found = cache.find(key);
  if (found != cache.end())
    return found->second;

  sass_ptxline_file_t parsed = parse_sass_ptxline_file(path);
  std::pair<std::map<std::string, sass_ptxline_file_t>::iterator, bool>
      inserted = cache.insert(std::make_pair(key, parsed));
  return inserted.first->second;
}

void sort_int_vector(std::vector<int> &values) {
  std::sort(values.begin(), values.end());
}

// Two caller-local copies of one PTX device function carry the same guide
// evidence when their PTX-line/opcode sequences match. SASS offsets differ
// per copy and do not affect anchor selection.
bool sass_ptxline_guides_equivalent(const sass_ptxline_function_t &a,
                                    const sass_ptxline_function_t &b) {
  if (a.insts.size() != b.insts.size())
    return false;
  for (std::size_t i = 0; i < a.insts.size(); ++i) {
    if (a.insts[i].ptx_line != b.insts[i].ptx_line ||
        a.insts[i].opcode != b.insts[i].opcode)
      return false;
  }
  return true;
}

const sass_ptxline_function_t *
select_sass_ptxline_function(const sass_ptxline_file_t &guides,
                             const std::string &function_name,
                             bool *ambiguous_local) {
  if (ambiguous_local != NULL)
    *ambiguous_local = false;
  if (!guides.ok)
    return NULL;

  for (std::vector<sass_ptxline_function_t>::const_iterator it =
           guides.functions.begin();
       it != guides.functions.end(); ++it) {
    if (!it->insts.empty() && it->name == function_name)
      return &(*it);
  }

  // ptxas clones a callable device function into each caller under a local
  // $caller$callee symbol (libdevice helpers such as
  // __internal_trig_reduction_slowpathd are the common case), so one PTX
  // function can have several local SASS copies. Identical copies are
  // interchangeable guides; copies that were scheduled differently per
  // caller give no unique evidence and are reported ambiguous so the
  // caller can fall back to plain reorder for this function.
  const std::string local_suffix = "$" + function_name;
  const sass_ptxline_function_t *local = NULL;
  for (std::vector<sass_ptxline_function_t>::const_iterator it =
           guides.functions.begin();
       it != guides.functions.end(); ++it) {
    if (it->insts.empty() || !string_ends_with(it->name, local_suffix))
      continue;
    if (local != NULL) {
      if (!sass_ptxline_guides_equivalent(*local, *it)) {
        if (ambiguous_local != NULL)
          *ambiguous_local = true;
        return NULL;
      }
      continue;
    }
    local = &(*it);
  }
  if (local != NULL)
    return local;

  for (std::vector<sass_ptxline_function_t>::const_iterator it =
           guides.functions.begin();
       it != guides.functions.end(); ++it) {
    if (!it->insts.empty() && guides.functions.size() == 1 &&
        (it->name.find(function_name) != std::string::npos ||
         function_name.find(it->name) != std::string::npos))
      return &(*it);
  }

  return NULL;
}

std::map<unsigned, std::vector<ptxline_inst_ref_t>>
build_ptxline_inst_refs(const std::list<ptx_instruction *> &instructions) {
  std::map<unsigned, std::vector<ptxline_inst_ref_t>> refs;
  unsigned original_index = 0;
  for (std::list<ptx_instruction *>::const_iterator it = instructions.begin();
       it != instructions.end(); ++it, ++original_index) {
    const ptx_instruction *inst = *it;
    if (inst == NULL || inst->is_label())
      continue;

    ptxline_inst_ref_t ref;
    ref.inst = inst;
    ref.original_index = original_index;
    ref.ptx_opcode = ptx_mnemonic_from_source(inst);
    ref.cls = classify_inst(inst);
    refs[inst->source_line()].push_back(ref);
  }
  return refs;
}

struct ptxline_build_state_t {
  bool initialized;
  ptxline_inst_ref_t ref;
  std::vector<sass_ptxline_inst_t> primary_candidates;

  ptxline_build_state_t() : initialized(false) {}
};

std::string format_sass_offsets(const std::vector<sass_ptxline_inst_t> &insts) {
  std::ostringstream out;
  for (unsigned i = 0; i < insts.size(); ++i) {
    if (i != 0)
      out << ",";
    out << "0x" << std::hex << insts[i].sass_offset << std::dec << ":"
        << insts[i].opcode;
  }
  return out.str();
}

bool have_identical_sass_opcodes(
    const std::vector<sass_ptxline_inst_t> &insts) {
  if (insts.empty())
    return false;
  for (unsigned i = 1; i < insts.size(); ++i) {
    if (insts[i].opcode != insts[0].opcode)
      return false;
  }
  return true;
}

ptxline_guide_t
build_sass_ptxline_guide(const std::string &function_name,
                         const std::list<ptx_instruction *> &instructions,
                         const sass_ptxline_function_t &sass_func,
                         const sass_primary_rules_t &rules) {
  if (!rules.ok)
    ptx_reorder_fatal("invalid primary SASS hint rules for function '%s': %s",
                      function_name.c_str(), rules.error.c_str());

  const std::map<unsigned, std::vector<ptxline_inst_ref_t>> ptx_by_line =
      build_ptxline_inst_refs(instructions);
  std::map<unsigned, std::vector<ptxline_inst_ref_t>> ruled_ptx_by_line;
  for (std::map<unsigned, std::vector<ptxline_inst_ref_t>>::const_iterator
           line = ptx_by_line.begin();
       line != ptx_by_line.end(); ++line) {
    std::vector<ptxline_inst_ref_t> ruled_ptx;
    for (std::vector<ptxline_inst_ref_t>::const_iterator ref =
             line->second.begin();
         ref != line->second.end(); ++ref) {
      if (rules.primary_opcode.find(ref->ptx_opcode) !=
          rules.primary_opcode.end())
        ruled_ptx.push_back(*ref);
    }
    if (ruled_ptx.empty())
      continue;
    if (ruled_ptx.size() != 1) {
      ptx_reorder_fatal(
          "function '%s' PTX line %u has %zu rule-covered PTX "
          "instructions; add a line-disambiguation rule before using it",
          function_name.c_str(), line->first, ruled_ptx.size());
    }
    ruled_ptx_by_line[line->first] = ruled_ptx;
  }
  std::map<unsigned, ptxline_build_state_t> states;

  for (std::vector<sass_ptxline_inst_t>::const_iterator sass =
           sass_func.insts.begin();
       sass != sass_func.insts.end(); ++sass) {
    std::map<unsigned, std::vector<ptxline_inst_ref_t>>::const_iterator
        ptx_line = ruled_ptx_by_line.find(sass->ptx_line);
    if (ptx_line == ruled_ptx_by_line.end())
      continue;

    ptxline_build_state_t &state = states[sass->ptx_line];
    if (!state.initialized) {
      state.initialized = true;
      state.ref = ptx_line->second[0];
    } else if (state.ref.original_index != ptx_line->second[0].original_index) {
      ptx_reorder_fatal(
          "function '%s' PTX line %u maps to multiple PTX instructions "
          "(orig=%u and orig=%u)",
          function_name.c_str(), sass->ptx_line, state.ref.original_index,
          ptx_line->second[0].original_index);
    }

    const std::set<std::string> &primary =
        rules.primary_opcode.find(state.ref.ptx_opcode)->second;
    if (opcode_set_contains(primary, sass->opcode))
      state.primary_candidates.push_back(*sass);
  }

  // Plain fallback is valid only when the function has no rule-covered PTX.
  // Once one anchor maps, other covered instructions without guide evidence
  // retain the conservative crossing constraints exercised below.
  if (states.empty() && !ruled_ptx_by_line.empty()) {
    const std::map<unsigned, std::vector<ptxline_inst_ref_t>>::const_iterator
        line = ruled_ptx_by_line.begin();
    ptx_reorder_fatal(
        "function '%s' rule-covered PTX line %u opcode '%s' has no SASS "
        "PTX-line mapping in guide '%s'",
        function_name.c_str(), line->first, line->second[0].ptx_opcode.c_str(),
        sass_func.name.c_str());
  }

  ptxline_guide_t guide;
  guide.source = sass_func.name;
  guide.matched_ptx_lines = states.size();

  for (std::map<unsigned, ptxline_build_state_t>::const_iterator state =
           states.begin();
       state != states.end(); ++state) {
    const unsigned ptx_line = state->first;
    const ptxline_build_state_t &entry = state->second;
    if (entry.primary_candidates.empty()) {
      ptx_reorder_fatal(
          "function '%s' PTX line %u opcode '%s' has no primary SASS "
          "candidate in guide '%s'",
          function_name.c_str(), ptx_line, entry.ref.ptx_opcode.c_str(),
          sass_func.name.c_str());
    }
    if (entry.primary_candidates.size() != 1) {
      const std::map<std::string, std::string>::const_iterator policy =
          rules.policy.find("duplicate_identical_primary_candidates");
      if (have_identical_sass_opcodes(entry.primary_candidates) &&
          policy != rules.policy.end() && policy->second == "plain") {
        // Multiple copies do not identify which SASS position represents the
        // PTX instruction. Leave it unanchored instead of choosing a copy.
        continue;
      }
      ptx_reorder_fatal(
          "function '%s' PTX line %u opcode '%s' has multiple primary "
          "SASS candidates: %s",
          function_name.c_str(), ptx_line, entry.ref.ptx_opcode.c_str(),
          format_sass_offsets(entry.primary_candidates).c_str());
    }
    const sass_ptxline_inst_t &primary = entry.primary_candidates[0];
    ptxline_guide_item_t item;
    item.ptx_line = ptx_line;
    item.original_index = entry.ref.original_index;
    item.ptx_opcode = entry.ref.ptx_opcode;
    item.sass_opcode = primary.opcode;
    item.sass_offset = primary.sass_offset;
    item.token = class_token(entry.ref.cls);
    guide.items.push_back(item);
  }

  std::sort(guide.items.begin(), guide.items.end(),
            [](const ptxline_guide_item_t &a, const ptxline_guide_item_t &b) {
              if (a.sass_offset != b.sass_offset)
                return a.sass_offset < b.sass_offset;
              return a.original_index < b.original_index;
            });

  if (guide.items.empty()) {
    const std::map<std::string, std::string>::const_iterator policy =
        rules.policy.find("zero_primary_candidate");
    if (policy != rules.policy.end() && policy->second == "plain")
      return guide;
    ptx_reorder_fatal(
        "function '%s' matched SASS PTX-line guide '%s' but produced no "
        "primary guide items",
        function_name.c_str(), sass_func.name.c_str());
  }
  return guide;
}

std::string build_ptxline_guide_head(const ptxline_guide_t &guide,
                                     unsigned limit) {
  std::ostringstream out;
  for (unsigned i = 0; i < guide.items.size() && i < limit; ++i) {
    if (i != 0)
      out << " ";
    out << guide.items[i].token << "@" << guide.items[i].ptx_line << "/0x"
        << std::hex << guide.items[i].sass_offset << std::dec;
  }
  return out.str();
}

void dump_ptx_reorder_result(
    const std::string &function_name,
    const std::list<ptx_instruction *> &instructions,
    const std::map<const ptx_instruction *, unsigned> &original_indices,
    const reorder_stats_t &stats, int ready_slack, const char *dump_dir) {
  if (dump_dir == NULL || dump_dir[0] == '\0')
    return;

  const std::string dir(dump_dir);
  if (!ensure_directory(dir)) {
    fprintf(stderr,
            "GPGPU-Sim PTX: failed to create ptx reorder dump directory '%s': "
            "%s\n",
            dir.c_str(), strerror(errno));
    return;
  }

  const std::size_t hash = std::hash<std::string>()(function_name);
  char hash_buf[32];
  snprintf(hash_buf, sizeof(hash_buf), "%016zx", hash);

  std::string path = dir + "/ptx_sched_" + hash_buf + "_" +
                     sanitize_filename_prefix(function_name) + ".txt";
  FILE *fp = fopen(path.c_str(), "w");
  if (fp == NULL) {
    fprintf(stderr, "GPGPU-Sim PTX: failed to open ptx reorder dump '%s': %s\n",
            path.c_str(), strerror(errno));
    return;
  }

  fprintf(fp, "# ptx_sched dump\n");
  fprintf(fp, "# function: %s\n", function_name.c_str());
  fprintf(fp,
          "# stats: regions=%u segments=%u skipped=%u insts=%u "
          "moved_slots=%u moved_distance=%u max_moved_distance=%u "
          "max_segment=%u edges=%u compiler_view_insts=%u "
          "compiler_view_roundtrips=%u compiler_pack_fusions=%u "
          "plain_priority=ready_first slack=%d sass_guided=%u "
          "sass_guided_fallback=%u sass_cursor=%u\n",
          stats.regions, stats.segments, stats.skipped_segments,
          stats.total_insts, stats.moved_slots, stats.moved_distance,
          stats.max_moved_distance, stats.max_segment, stats.edges,
          stats.compiler_view_insts, stats.compiler_view_roundtrips,
          stats.compiler_pack_fusions, ready_slack, stats.sass_guided_segments,
          stats.sass_guided_fallback_segments, stats.sass_guide_cursor);
  fprintf(fp, "# segment_length_histogram:");
  for (std::map<unsigned, unsigned>::const_iterator it =
           stats.segment_length_histogram.begin();
       it != stats.segment_length_histogram.end(); ++it)
    fprintf(fp, " %u:%u", it->first, it->second);
  fprintf(fp, "\n");
  if (!stats.sass_guide_source.empty() || !stats.sass_guide_head.empty()) {
    fprintf(fp, "# sass_guide: source=%s head=%s\n",
            stats.sass_guide_source.empty() ? "<none>"
                                            : stats.sass_guide_source.c_str(),
            stats.sass_guide_head.c_str());
  }
  fprintf(fp,
          "# columns: sched_index original_index source_file source_line uid "
          "class_token class_name opcode source\n");

  unsigned sched_index = 0;
  for (std::list<ptx_instruction *>::const_iterator it = instructions.begin();
       it != instructions.end(); ++it, ++sched_index) {
    const ptx_instruction *inst = *it;
    unsigned original_index = sched_index;
    std::map<const ptx_instruction *, unsigned>::const_iterator found =
        original_indices.find(inst);
    if (found != original_indices.end())
      original_index = found->second;

    const inst_class_t cls = classify_inst(inst);
    fprintf(fp, "%06u orig=%06u src=%s:%u uid=%u class=%c/%s opcode=%s | %s\n",
            sched_index, original_index, inst->source_file(),
            inst->source_line(), inst->uid(), class_token(cls), class_name(cls),
            inst->get_opcode_cstr(), inst->get_source());
  }

  fclose(fp);
}

bool ptx_opcode_has_dst(int opcode) {
  switch (opcode) {
#define OP_DEF(OP, FUNC, STR, DST, CLASSIFICATION)                             \
  case OP:                                                                     \
    return DST != 0;
#define OP_W_DEF(OP, FUNC, STR, DST, CLASSIFICATION)                           \
  case OP:                                                                     \
    return DST != 0;
#include "../../../cuda-sim/opcodes.def"
#undef OP_DEF
#undef OP_W_DEF
  default:
    return false;
  }
}

void add_reg(reg_set_t &regs, const symbol *sym) {
  if (sym == NULL)
    return;
  if (!sym->is_reg() || sym->is_non_arch_reg())
    return;
  if (sym->name() == "_")
    return;
  regs.insert(sym);
}

void collect_operand_regs(const operand_info &op, reg_set_t &regs) {
  if (op.is_vector()) {
    for (unsigned i = 0; i < op.get_vect_nelem(); ++i)
      add_reg(regs, op.vec_symbol_or_null(i));
    return;
  }

  if (op.is_memory_operand()) {
    add_reg(regs, op.get_symbol());
    return;
  }

  if (op.get_type() == reg_t || op.get_type() == symbolic_t ||
      op.get_type() == address_t)
    add_reg(regs, op.get_symbol());
}

void collect_inst_regs(const ptx_instruction *inst, reg_set_t &uses,
                       reg_set_t &defs) {
  if (inst == NULL || inst->is_label())
    return;

  if (inst->has_pred())
    collect_operand_regs(inst->get_pred(), uses);

  const std::vector<operand_info> &operands = inst->get_operands();
  if (inst->get_opcode() == SETP_OP && !operands.empty()) {
    collect_operand_regs(operands[0], defs);
    for (unsigned i = 1; i < operands.size(); ++i)
      collect_operand_regs(operands[i], uses);
    return;
  }

  const bool has_dst = ptx_opcode_has_dst(inst->get_opcode());
  const bool dst_is_accumulator = inst->get_opcode() == MMA_OP ||
                                  inst->get_opcode() == TENSOR_MMA_OP ||
                                  inst->get_opcode() == WGMMA_MMA_ASYNC_OP ||
                                  inst->get_opcode() == WGMMA_MMA_ASYNC_SP_OP;

  for (unsigned i = 0; i < operands.size(); ++i) {
    const operand_info &op = operands[i];
    if (has_dst && i == 0) {
      collect_operand_regs(op, defs);
      if (dst_is_accumulator || op.get_operand_lohi() != 0 ||
          op.get_double_operand_type() != 0)
        collect_operand_regs(op, uses);
      continue;
    }

    collect_operand_regs(op, uses);
    if (op.is_memory_operand2() && (op.get_double_operand_type() == 2 ||
                                    op.get_double_operand_type() == 3))
      collect_operand_regs(op, defs);
  }
}

bool has_floating_scalar_type(const ptx_instruction *inst) {
  if (inst == NULL)
    return false;

  const std::list<int> types = inst->get_scalar_type();
  for (std::list<int>::const_iterator type = types.begin(); type != types.end();
       ++type) {
    switch (*type) {
    case F16_TYPE:
    case F16X2_TYPE:
    case BF16_TYPE:
    case TF32_TYPE:
    case E4M3_TYPE:
    case E5M2_TYPE:
    case F32_TYPE:
    case F32X2_TYPE:
    case F64_TYPE:
    case FF64_TYPE:
      return true;
    default:
      break;
    }
  }
  return false;
}

inst_class_t classify_inst(const ptx_instruction *inst) {
  if (inst == NULL || inst->is_label())
    return inst_class_t::boundary;

  // Timing special registers are observable side effects. In particular,
  // moving register-only work across a clock read invalidates dependency
  // microbenchmarks even when all ordinary register edges remain satisfied.
  const std::vector<operand_info> &operands = inst->get_operands();
  for (unsigned i = 0; i < operands.size(); ++i) {
    if (!operands[i].is_builtin())
      continue;
    const int builtin = operands[i].get_int() & 0xFFFF;
    if (builtin == CLOCK_REG || builtin == CLOCK64_REG ||
        builtin == GLOBALTIMER_REG)
      return inst_class_t::boundary;
  }

  switch (inst->get_opcode()) {
  case MMA_OP:
  case TENSOR_MMA_OP:
    return inst_class_t::tensor;

  case LDMATRIX_OP:
  case STMATRIX_OP:
    return inst_class_t::ldmatrix;

  case EX2_OP:
  case LG2_OP:
  case RCP_OP:
  case RSQRT_OP:
  case SQRT_OP:
  case SIN_OP:
  case COS_OP:
  case TANH_OP:
    return inst_class_t::sfu;

  case DIV_OP:
    return has_floating_scalar_type(inst) ? inst_class_t::sfu
                                          : inst_class_t::intp;

  case FMA_OP:
    return inst_class_t::fp32;

  case MAD_OP:
  case MUL_OP:
  case ADD_OP:
  case SUB_OP:
  case MAX_OP:
  case MIN_OP:
  case CVT_OP:
  case ABS_OP:
  case NEG_OP:
  case SETP_OP:
  case SET_OP:
  case SLCT_OP:
    return has_floating_scalar_type(inst) ? inst_class_t::fp32
                                          : inst_class_t::intp;

  case SHFL_OP:
    return inst_class_t::shfl;

  case NOP_OP:
    return inst_class_t::boundary;

  case LD_OP:
  case LDU_OP:
  case ST_OP:
  case ATOM_OP:
  case RED_OP:
  case MMA_LD_OP:
  case MMA_ST_OP:
  case TENSOR_MMA_LD_OP:
  case TENSOR_MMA_ST_OP:
  case PREFETCH_OP:
  case PREFETCHU_OP:
  case CP_ASYNC_OP:
  case TMA_OP:
  case TMA_PREFETCH_OP:
  case TENSORMAP_OP:
  case SULD_OP:
  case SURED_OP:
  case SUST_OP:
  case SUQ_OP:
  case TEX_OP:
    return inst_class_t::mem;

  case BRA_OP:
  case BRX_OP:
  case BRKPT_OP:
  case BREAK_OP:
  case BREAKADDR_OP:
  case CALL_OP:
  case CALLP_OP:
  case RET_OP:
  case RETP_OP:
  case EXIT_OP:
  case TRAP_OP:
  case SSY_OP:
  case SST_OP:
  case PMEVENT_OP:
  case BAR_OP:
  case MBAR_OP:
  case MEMBAR_OP:
  case FENCE_OP:
  case CP_ASYNC_COMMIT_OP:
  case CP_ASYNC_WAIT_OP:
  case CP_ASYNC_MBARRIER_ARRIVE_OP:
  case WGMMA_MMA_ASYNC_OP:
  case WGMMA_MMA_ASYNC_SP_OP:
  case WGMMA_FENCE_OP:
  case WGMMA_COMMIT_GROUP_OP:
  case WGMMA_WAIT_GROUP_OP:
  case SETMAXNREG_OP:
  case GRIDDEPCONTROL_OP:
  case TCGEN05_ALLOC_OP:
  case TCGEN05_DEALLOC_OP:
  case TCGEN05_RELINQUISH_ALLOC_PERMIT_OP:
  case TCGEN05_MMA_OP:
  case TCGEN05_COMMIT_OP:
  case TCGEN05_LD_OP:
  case TCGEN05_ST_OP:
  case TCGEN05_WAIT_OP:
  case TCGEN05_CP_OP:
  case TCGEN05_SHIFT_OP:
  case TCGEN05_FENCE_OP:
    return inst_class_t::control;

  case ADDP_OP:
  case ADDC_OP:
  case AND_OP:
  case ANDN_OP:
  case BFE_OP:
  case BFI_OP:
  case BFIND_OP:
  case BREV_OP:
  case CLZ_OP:
  case CNOT_OP:
  case CVTA_OP:
  case DP4A_OP:
  case ISSPACEP_OP:
  case MAPA_OP:
  case MOV_OP:
  case MUL24_OP:
  case MAD24_OP:
  case MADC_OP:
  case MADP_OP:
  case NANDN_OP:
  case NORN_OP:
  case NOT_OP:
  case OR_OP:
  case ORN_OP:
  case POPC_OP:
  case PRMT_OP:
  case REM_OP:
  case SAD_OP:
  case SELP_OP:
  case SHF_OP:
  case SHL_OP:
  case SHR_OP:
  case SUBC_OP:
  case VOTE_OP:
  case ACTIVEMASK_OP:
  case XOR_OP:
  case ELECT_OP:
    return inst_class_t::intp;

  default:
    // Newly added or legacy opcodes must opt in to reordering after their
    // operand semantics are represented above.
    return inst_class_t::boundary;
  }
}

bool has_unsupported_operand_form(const ptx_instruction *inst,
                                  bool allow_ldmatrix_memory_operand) {
  if (inst == NULL || inst->is_label())
    return false;
  const bool allow_memory_operand =
      allow_ldmatrix_memory_operand && inst->get_opcode() == LDMATRIX_OP;
  const std::vector<operand_info> &operands = inst->get_operands();
  for (unsigned i = 0; i < operands.size(); ++i) {
    if (operands[i].is_memory_operand() && !allow_memory_operand)
      return true;
  }
  return false;
}

bool is_segment_boundary(const ptx_instruction *inst,
                         bool allow_ldmatrix_memory_operand = false) {
  inst_class_t cls = classify_inst(inst);
  return cls == inst_class_t::boundary || cls == inst_class_t::control ||
         cls == inst_class_t::mem ||
         has_unsupported_operand_form(inst, allow_ldmatrix_memory_operand);
}

bool has_option(const ptx_instruction *inst, int option) {
  if (inst == NULL)
    return false;
  const std::list<int> options = inst->get_options();
  return std::find(options.begin(), options.end(), option) != options.end();
}

// These operations are ordered side-effect anchors, but they do not stop the
// surrounding scalar register pipelines on Blackwell. Keeping them inside a
// dependency-checked scheduling region lets independent register work that
// originally precedes an anchor move after it. Explicit graph edges preserve
// observable TCGen05/mbarrier order and prevent code originally after an
// anchor from moving back across it.
//
// mbarrier.arrive.expect_tx is intentionally excluded: unlike a plain arrive,
// it also changes the barrier's outstanding transaction count and is commonly
// coupled to a TMA pipeline boundary.
bool is_ordered_register_transparent_anchor(const ptx_instruction *inst) {
  if (inst == NULL || inst->is_label())
    return false;

  if (inst->get_opcode() == TCGEN05_ST_OP)
    return true;
  if (inst->get_opcode() == TCGEN05_WAIT_OP)
    return has_option(inst, TCGEN05_WAIT_ST_OPTION);
  if (inst->get_opcode() != MBAR_OP)
    return false;

  return has_option(inst, ARRIVE_OPTION) && !has_option(inst, EXPECT_TX_OPTION);
}

bool is_pure_register_class(inst_class_t cls) {
  return cls == inst_class_t::sfu || cls == inst_class_t::fp32 ||
         cls == inst_class_t::shfl || cls == inst_class_t::intp;
}

bool is_tma_pipeline_boundary(const ptx_instruction *inst) {
  return inst != NULL &&
         (inst->get_opcode() == MBAR_OP || inst->get_opcode() == TMA_OP);
}

struct compiler_view_inst_info_t {
  ptx_instruction *inst;
  unsigned index;
  unsigned region;
  bool boundary;
  reg_set_t uses;
  reg_set_t defs;
};

struct compiler_view_candidate_t {
  ptx_instruction *unpack;
  ptx_instruction *pack;
  const symbol *dest[2];
  const symbol *source[2];
  bool roundtrip;

  compiler_view_candidate_t() : unpack(NULL), pack(NULL), roundtrip(false) {
    dest[0] = dest[1] = source[0] = source[1] = NULL;
  }
};

struct compiler_pack_candidate_t {
  ptx_instruction *pack;
  const symbol *dest;
  const symbol *low;
  const symbol *high;

  compiler_pack_candidate_t() : pack(NULL), dest(NULL), low(NULL), high(NULL) {}
};

bool decode_brace_unpack(const ptx_instruction *inst, const symbol **scalar,
                         const symbol **low, const symbol **high) {
  if (inst == NULL || inst->get_opcode() != MOV_OP || inst->has_pred() ||
      inst->get_type() != B64_TYPE || inst->get_num_operands() != 2)
    return false;

  const operand_info &dst = inst->dst();
  const operand_info &src = inst->src1();
  if (!dst.is_vector() || dst.get_vect_nelem() != 2 ||
      dst.vector_has_literal() || src.is_vector() || !src.is_reg() ||
      src.is_non_arch_reg())
    return false;

  const symbol *decoded_scalar = src.get_symbol();
  const symbol *decoded_low = dst.vec_symbol_or_null(0);
  const symbol *decoded_high = dst.vec_symbol_or_null(1);
  if (decoded_scalar == NULL || decoded_low == NULL || decoded_high == NULL ||
      decoded_low == decoded_high || decoded_scalar->get_size_in_bytes() != 8 ||
      decoded_low->get_size_in_bytes() != 4 ||
      decoded_high->get_size_in_bytes() != 4 || !decoded_scalar->is_reg() ||
      !decoded_low->is_reg() || !decoded_high->is_reg() ||
      decoded_scalar->is_non_arch_reg() || decoded_low->is_non_arch_reg() ||
      decoded_high->is_non_arch_reg())
    return false;

  *scalar = decoded_scalar;
  *low = decoded_low;
  *high = decoded_high;
  return true;
}

struct compiler_scalar_copy_candidate_t {
  ptx_instruction *move;
  const symbol *destination;
  const symbol *source;

  compiler_scalar_copy_candidate_t()
      : move(NULL), destination(NULL), source(NULL) {}
};

bool decode_scalar_reg_move(const ptx_instruction *inst, const symbol **dst,
                            const operand_info **src) {
  if (inst == NULL || inst->get_opcode() != MOV_OP || inst->has_pred() ||
      inst->get_type() != B32_TYPE || inst->get_num_operands() != 2 ||
      !inst->get_options().empty() || !inst->dst().is_reg() ||
      !inst->src1().is_reg())
    return false;
  *dst = inst->dst().get_symbol();
  *src = &inst->src1();
  return *dst != NULL && (*src)->get_symbol() != NULL;
}

bool decode_word_shift(const operand_info &operand, unsigned *value) {
  if (!operand.is_literal() || operand.get_literal_value().u64 >= 32)
    return false;
  *value = static_cast<unsigned>(operand.get_literal_value().u64);
  return true;
}

bool decode_packed_f32x2_literal_move(const ptx_instruction *inst,
                                      const symbol **dst,
                                      const operand_info **literal) {
  if (inst == NULL || inst->get_opcode() != MOV_OP || inst->has_pred() ||
      inst->get_type() != B64_TYPE || inst->get_num_operands() != 2 ||
      !inst->get_options().empty() || !inst->dst().is_reg() ||
      !inst->src1().is_literal())
    return false;
  *dst = inst->dst().get_symbol();
  *literal = &inst->src1();
  return *dst != NULL;
}

bool packed_f32x2_consumer_uses_direct_source(const ptx_instruction *inst,
                                              const symbol *source) {
  if (inst == NULL || inst->has_pred() ||
      (inst->get_opcode() != ADD_OP && inst->get_opcode() != SUB_OP &&
       inst->get_opcode() != FMA_OP) ||
      inst->get_type() != F32X2_TYPE)
    return false;

  bool found = false;
  const std::vector<operand_info> &operands = inst->get_operands();
  for (unsigned i = 1; i < operands.size(); ++i) {
    reg_set_t operand_regs;
    collect_operand_regs(operands[i], operand_regs);
    if (operand_regs.find(source) == operand_regs.end())
      continue;
    if (!operands[i].is_reg() || operands[i].get_symbol() != source)
      return false;
    found = true;
  }
  return found;
}

// ptxas can encode a packed-f32 constant directly in FADD2/FFMA2, while PTX
// materializes it in a b64 register.  Propagate the literal only when the move
// is the register's unique definition, every static use is a supported direct
// source operand, and all uses remain in the same straight-line scheduling
// region.  These conditions make removing the materialization independent of
// register names and prevent the value from crossing control, memory, or
// synchronization boundaries.
void fuse_compiler_packed_f32x2_literals(
    std::list<ptx_instruction *> &instructions) {
  std::map<const symbol *, unsigned> def_count;
  std::map<const symbol *, unsigned> use_count;
  for (std::list<ptx_instruction *>::const_iterator it = instructions.begin();
       it != instructions.end(); ++it) {
    reg_set_t uses;
    reg_set_t defs;
    collect_inst_regs(*it, uses, defs);
    for (reg_set_t::const_iterator reg = uses.begin(); reg != uses.end(); ++reg)
      ++use_count[*reg];
    for (reg_set_t::const_iterator reg = defs.begin(); reg != defs.end(); ++reg)
      ++def_count[*reg];
  }

  std::list<ptx_instruction *>::iterator candidate = instructions.begin();
  while (candidate != instructions.end()) {
    const symbol *destination = NULL;
    const operand_info *literal = NULL;
    if (!decode_packed_f32x2_literal_move(*candidate, &destination, &literal) ||
        def_count[destination] != 1 || use_count[destination] == 0) {
      ++candidate;
      continue;
    }

    std::vector<std::list<ptx_instruction *>::iterator> consumers;
    unsigned matched_uses = 0;
    bool valid = true;
    std::list<ptx_instruction *>::iterator scan = candidate;
    while (++scan != instructions.end() &&
           matched_uses < use_count[destination]) {
      if (is_segment_boundary(*scan)) {
        valid = false;
        break;
      }

      reg_set_t uses;
      reg_set_t defs;
      collect_inst_regs(*scan, uses, defs);
      if (defs.find(destination) != defs.end()) {
        valid = false;
        break;
      }
      if (uses.find(destination) == uses.end())
        continue;
      if (!packed_f32x2_consumer_uses_direct_source(*scan, destination)) {
        valid = false;
        break;
      }
      consumers.push_back(scan);
      ++matched_uses;
    }

    if (!valid || matched_uses != use_count[destination]) {
      ++candidate;
      continue;
    }

    for (unsigned i = 0; i < consumers.size(); ++i) {
      *consumers[i] =
          (*consumers[i])
              ->make_with_packed_f32x2_literal(destination, *literal);
    }
    candidate = instructions.erase(candidate);
  }
}

bool decode_zero_b32_move(const ptx_instruction *inst,
                          const symbol **destination) {
  if (inst == NULL || inst->get_opcode() != MOV_OP || inst->has_pred() ||
      inst->get_type() != B32_TYPE || inst->get_num_operands() != 2 ||
      !inst->get_options().empty() || !inst->dst().is_reg() ||
      !inst->src1().is_literal() || inst->src1().get_literal_value().u64 != 0)
    return false;
  *destination = inst->dst().get_symbol();
  return *destination != NULL;
}

// Other rounding modes, saturation and FTZ require separate lowering rules.
bool is_plain_rn_f32(const ptx_instruction *inst) {
  for (int option : inst->get_options())
    if (option != RN_OPTION)
      return false;
  return inst->rounding_mode() == RN_OPTION;
}

// ptxas lowers this NVVM idiom to one FFMA with a negate source modifier:
//
//   mul.f32 product, a, b;
//   mov.b32 zero, 0f00000000;
//   sub.f32 dst, zero, product;
//
// Keep the original rounded multiply and zero subtraction in functional
// execution; model the chain as one instruction for timing. Restrict to a
// contiguous, unpredicated chain whose two temporaries each have one static
// definition and one static use, so removing either producer cannot discard a
// visible value or cross a scheduling boundary.
void fuse_compiler_negated_multiply(
    std::list<ptx_instruction *> &instructions) {
  std::map<const symbol *, unsigned> def_count;
  std::map<const symbol *, unsigned> use_count;
  for (std::list<ptx_instruction *>::const_iterator it = instructions.begin();
       it != instructions.end(); ++it) {
    reg_set_t uses;
    reg_set_t defs;
    collect_inst_regs(*it, uses, defs);
    for (reg_set_t::const_iterator reg = uses.begin(); reg != uses.end(); ++reg)
      ++use_count[*reg];
    for (reg_set_t::const_iterator reg = defs.begin(); reg != defs.end(); ++reg)
      ++def_count[*reg];
  }

  std::list<ptx_instruction *>::iterator mul_it = instructions.begin();
  while (mul_it != instructions.end()) {
    std::list<ptx_instruction *>::iterator zero_it = mul_it;
    if (++zero_it == instructions.end())
      break;
    std::list<ptx_instruction *>::iterator sub_it = zero_it;
    if (++sub_it == instructions.end())
      break;

    ptx_instruction *mul = *mul_it;
    ptx_instruction *sub = *sub_it;
    const symbol *zero = NULL;
    if (mul == NULL || mul->get_opcode() != MUL_OP || mul->has_pred() ||
        mul->get_type() != F32_TYPE || mul->get_num_operands() != 3 ||
        !mul->dst().is_reg() || !mul->src1().is_reg() ||
        !mul->src2().is_reg() || !decode_zero_b32_move(*zero_it, &zero) ||
        sub == NULL || sub->get_opcode() != SUB_OP || sub->has_pred() ||
        sub->get_type() != F32_TYPE || sub->get_num_operands() != 3 ||
        !sub->dst().is_reg() || !sub->src1().is_reg() ||
        !sub->src2().is_reg() || !is_plain_rn_f32(mul) ||
        !is_plain_rn_f32(sub)) {
      ++mul_it;
      continue;
    }

    const symbol *product = mul->dst().get_symbol();
    if (product == NULL || zero == NULL || product == zero ||
        sub->src1().get_symbol() != zero ||
        sub->src2().get_symbol() != product || def_count[product] != 1 ||
        use_count[product] != 1 || def_count[zero] != 1 ||
        use_count[zero] != 1) {
      ++mul_it;
      continue;
    }

    *sub_it = mul->make_negated_mul_f32(sub->dst(), *sub);
    instructions.erase(mul_it);
    instructions.erase(zero_it);
    mul_it = sub_it;
    ++mul_it;
  }
}

// Fold the compiler idiom
//
//   mov.b32 t0, x; mov.b32 t1, y; shl.b32 t2, t0, shift;
//   add.s32 t3, t2, t1; mov.b32 dst, t3;
//
// into mad.lo.s32 dst, x, 1<<shift, y for a literal word-sized shift.  Low
// signed multiply-add and the
// shift/add chain are identical modulo 2^32.  Requiring a contiguous,
// unpredicated chain and single-definition/single-use intermediates makes the
// transform independent of source names and prevents hidden side effects or
// control-flow uses from being discarded.
void fuse_compiler_shift_add_mad(std::list<ptx_instruction *> &instructions) {
  std::map<const symbol *, unsigned> def_count;
  std::map<const symbol *, unsigned> use_count;
  for (std::list<ptx_instruction *>::const_iterator it = instructions.begin();
       it != instructions.end(); ++it) {
    reg_set_t uses;
    reg_set_t defs;
    collect_inst_regs(*it, uses, defs);
    for (reg_set_t::const_iterator reg = uses.begin(); reg != uses.end(); ++reg)
      ++use_count[*reg];
    for (reg_set_t::const_iterator reg = defs.begin(); reg != defs.end(); ++reg)
      ++def_count[*reg];
  }

  std::list<ptx_instruction *>::iterator first = instructions.begin();
  while (first != instructions.end()) {
    std::list<ptx_instruction *>::iterator second = first;
    if (++second == instructions.end())
      break;
    std::list<ptx_instruction *>::iterator third = second;
    if (++third == instructions.end())
      break;
    std::list<ptx_instruction *>::iterator fourth = third;
    if (++fourth == instructions.end())
      break;
    std::list<ptx_instruction *>::iterator fifth = fourth;
    if (++fifth == instructions.end())
      break;

    const symbol *copy_x = NULL;
    const symbol *copy_y = NULL;
    const symbol *copy_out = NULL;
    const operand_info *x = NULL;
    const operand_info *y = NULL;
    const operand_info *out_source = NULL;
    ptx_instruction *shift = *third;
    ptx_instruction *add = *fourth;
    unsigned shift_amount = 0;
    const bool moves_match =
        decode_scalar_reg_move(*first, &copy_x, &x) &&
        decode_scalar_reg_move(*second, &copy_y, &y) &&
        decode_scalar_reg_move(*fifth, &copy_out, &out_source);
    const bool arithmetic_matches =
        shift != NULL && shift->get_opcode() == SHL_OP && !shift->has_pred() &&
        shift->get_type() == B32_TYPE && shift->get_num_operands() == 3 &&
        shift->get_options().empty() && shift->dst().is_reg() &&
        shift->src1().is_reg() &&
        decode_word_shift(shift->src2(), &shift_amount) && add != NULL &&
        add->get_opcode() == ADD_OP && !add->has_pred() &&
        add->get_type() == S32_TYPE && add->get_num_operands() == 3 &&
        add->get_options().empty() && add->dst().is_reg() &&
        add->src1().is_reg() && add->src2().is_reg();

    if (!moves_match || !arithmetic_matches) {
      ++first;
      continue;
    }

    const symbol *shift_out = shift->dst().get_symbol();
    const symbol *add_out = add->dst().get_symbol();
    const symbol *final_out = (*fifth)->dst().get_symbol();
    if (copy_x == NULL || copy_y == NULL || copy_out == NULL ||
        shift_out == NULL || add_out == NULL || final_out == NULL ||
        copy_x == copy_y || copy_x == shift_out || copy_x == add_out ||
        copy_y == shift_out || copy_y == add_out || shift_out == add_out ||
        shift->src1().get_symbol() != copy_x ||
        add->src1().get_symbol() != shift_out ||
        add->src2().get_symbol() != copy_y ||
        out_source->get_symbol() != add_out || def_count[copy_x] != 1 ||
        use_count[copy_x] != 1 || def_count[copy_y] != 1 ||
        use_count[copy_y] != 1 || def_count[shift_out] != 1 ||
        use_count[shift_out] != 1 || def_count[add_out] != 1 ||
        use_count[add_out] != 1) {
      ++first;
      continue;
    }

    // The native scaled integer operation (IMAD or LEA) is attributed to the
    // add, not either compiler-emitted copy. Preserve that primary source
    // location so a SASS PTX-line guide can place the fused instruction on the
    // compiler's actual schedule.
    ptx_instruction *replacement =
        add->make_mad_lo_s32((*fifth)->dst(), *x, 1u << shift_amount, *y);
    *first = replacement;
    instructions.erase(second, ++fifth);
    ++first;
  }
}

// PTX materializes predicate inversion as an instruction, while SASS can
// encode the inversion directly on a guarded instruction.  Fold only the
// adjacent, single-definition/single-use form so replacing the guard cannot
// observe a redefinition of the source predicate or cross control flow:
//
//   not.pred inverted, source;
//   @inverted instruction;
//
// becomes an instruction guarded by @!source (and vice versa for an already
// negated consumer guard).
void fuse_compiler_predicate_not_guards(
    std::list<ptx_instruction *> &instructions) {
  std::map<const symbol *, unsigned> def_count;
  std::map<const symbol *, unsigned> use_count;
  for (std::list<ptx_instruction *>::const_iterator it = instructions.begin();
       it != instructions.end(); ++it) {
    reg_set_t uses;
    reg_set_t defs;
    collect_inst_regs(*it, uses, defs);
    for (reg_set_t::const_iterator reg = uses.begin(); reg != uses.end(); ++reg)
      ++use_count[*reg];
    for (reg_set_t::const_iterator reg = defs.begin(); reg != defs.end(); ++reg)
      ++def_count[*reg];
  }

  std::list<ptx_instruction *>::iterator it = instructions.begin();
  while (it != instructions.end()) {
    std::list<ptx_instruction *>::iterator consumer = it;
    ++consumer;
    ptx_instruction *invert = *it;
    if (consumer == instructions.end() || invert == NULL ||
        invert->get_opcode() != NOT_OP || invert->has_pred() ||
        invert->get_type() != PRED_TYPE || invert->get_num_operands() != 2 ||
        !invert->get_options().empty() || !invert->dst().is_reg() ||
        !invert->src1().is_reg() || *consumer == NULL ||
        !(*consumer)->has_pred()) {
      ++it;
      continue;
    }

    const symbol *dest = invert->dst().get_symbol();
    const symbol *source = invert->src1().get_symbol();
    const symbol *guard = (*consumer)->get_pred().get_symbol();
    if (dest == NULL || source == NULL || dest == source || guard != dest ||
        def_count[dest] != 1 || use_count[dest] != 1) {
      ++it;
      continue;
    }

    // use_count counts instructions, not operand occurrences. The consumer
    // must use the removed predicate only as its guard.
    reg_set_t operand_regs;
    for (const operand_info &operand : (*consumer)->get_operands())
      collect_operand_regs(operand, operand_regs);
    if (operand_regs.count(dest)) {
      ++it;
      continue;
    }

    (*consumer)->rewrite_predicate(source, !(*consumer)->get_pred_neg());
    it = instructions.erase(it);
  }
}

// Blackwell R2P extracts the low seven bits of any register byte into the
// seven predicate registers of a predicate bank.  NVCC lowers the same source
// operation to seven adjacent AND/SETP/SELP triples in PTX.  Replace exactly
// that byte-aligned form with one internal multi-destination SETP operation;
// the SELP instructions remain in place.  Equality-to-zero comparisons are
// recorded per destination because SASS can consume either predicate sense.
//
// Requiring a complete group of seven, byte alignment, contiguous triples,
// one-definition/one-use temporaries and predicates, and an unchanged source
// across every SELP prevents this target-specific lowering from accepting
// general collections of bit tests.
void fuse_compiler_predicate_byte_extracts(
    std::list<ptx_instruction *> &instructions) {
  std::map<const symbol *, unsigned> def_count;
  std::map<const symbol *, unsigned> use_count;
  for (std::list<ptx_instruction *>::const_iterator it = instructions.begin();
       it != instructions.end(); ++it) {
    reg_set_t uses;
    reg_set_t defs;
    collect_inst_regs(*it, uses, defs);
    for (reg_set_t::const_iterator reg = uses.begin(); reg != uses.end(); ++reg)
      ++use_count[*reg];
    for (reg_set_t::const_iterator reg = defs.begin(); reg != defs.end(); ++reg)
      ++def_count[*reg];
  }

  typedef std::list<ptx_instruction *>::iterator inst_iterator;
  inst_iterator first = instructions.begin();
  while (first != instructions.end()) {
    std::vector<inst_iterator> and_iters;
    std::vector<inst_iterator> setp_iters;
    std::vector<const symbol *> predicate_destinations;
    std::vector<unsigned long long> encoded_masks;
    const symbol *common_source = NULL;
    unsigned byte_base = 0;
    bool matches = true;
    inst_iterator cursor = first;

    for (unsigned bit = 0; bit < 7 && matches; ++bit) {
      if (cursor == instructions.end()) {
        matches = false;
        break;
      }
      inst_iterator and_it = cursor;
      inst_iterator setp_it = and_it;
      if (++setp_it == instructions.end()) {
        matches = false;
        break;
      }
      inst_iterator selp_it = setp_it;
      if (++selp_it == instructions.end()) {
        matches = false;
        break;
      }
      cursor = selp_it;
      ++cursor;

      ptx_instruction *bit_and = *and_it;
      ptx_instruction *compare = *setp_it;
      ptx_instruction *select = *selp_it;
      if (bit_and == NULL || bit_and->get_opcode() != AND_OP ||
          bit_and->has_pred() || bit_and->get_type() != B32_TYPE ||
          bit_and->get_num_operands() != 3 || !bit_and->get_options().empty() ||
          !bit_and->dst().is_reg() || !bit_and->src1().is_reg() ||
          bit_and->src1().is_non_arch_reg() || !bit_and->src2().is_literal() ||
          compare == NULL || compare->get_opcode() != SETP_OP ||
          compare->has_pred() ||
          (compare->get_type() != B32_TYPE &&
           compare->get_type() != S32_TYPE) ||
          compare->get_num_operands() != 3 || !compare->dst().is_reg() ||
          !compare->src1().is_reg() || !compare->src2().is_literal() ||
          compare->src2().get_literal_value().u64 != 0 || select == NULL ||
          select->get_opcode() != SELP_OP || select->has_pred() ||
          select->get_num_operands() != 4 || !select->get_options().empty() ||
          !select->src3().is_reg() || select->src3().is_neg_pred()) {
        matches = false;
        break;
      }

      const unsigned cmp = compare->get_cmpop();
      const std::list<int> compare_options = compare->get_options();
      if ((cmp != EQ_OPTION && cmp != NE_OPTION) ||
          compare_options.size() != 1 || compare_options.front() != int(cmp)) {
        matches = false;
        break;
      }

      const unsigned long long mask64 = bit_and->src2().get_literal_value().u64;
      if (mask64 == 0 || mask64 > 0x7fffffffULL) {
        matches = false;
        break;
      }
      const unsigned mask = static_cast<unsigned>(mask64);
      if (bit == 0) {
        if (mask == 1u)
          byte_base = 0;
        else if (mask == (1u << 8))
          byte_base = 8;
        else if (mask == (1u << 16))
          byte_base = 16;
        else if (mask == (1u << 24))
          byte_base = 24;
        else
          matches = false;
      }
      if (!matches || mask != (1u << (byte_base + bit))) {
        matches = false;
        break;
      }

      const symbol *temporary = bit_and->dst().get_symbol();
      const symbol *source = bit_and->src1().get_symbol();
      const symbol *predicate = compare->dst().get_symbol();
      if (bit == 0)
        common_source = source;
      reg_set_t select_uses;
      reg_set_t select_defs;
      collect_inst_regs(select, select_uses, select_defs);
      if (temporary == NULL || source == NULL || predicate == NULL ||
          source != common_source || source == temporary ||
          source == predicate || compare->src1().get_symbol() != temporary ||
          select->src3().get_symbol() != predicate ||
          def_count[temporary] != 1 || use_count[temporary] != 1 ||
          def_count[predicate] != 1 || use_count[predicate] != 1 ||
          select_defs.find(source) != select_defs.end()) {
        matches = false;
        break;
      }

      and_iters.push_back(and_it);
      setp_iters.push_back(setp_it);
      predicate_destinations.push_back(predicate);
      encoded_masks.push_back(static_cast<unsigned long long>(mask) |
                              (cmp == EQ_OPTION ? (1ULL << 32) : 0));
    }

    if (!matches || common_source == NULL ||
        common_source->get_size_in_bytes() != 4 ||
        predicate_destinations.size() != 7) {
      ++first;
      continue;
    }

    ptx_instruction *replacement =
        (*and_iters[0])
            ->make_predicate_byte_extract(
                predicate_destinations, (*and_iters[0])->src1(), encoded_masks);
    *and_iters[0] = replacement;
    const inst_iterator next = cursor;
    for (unsigned bit = 0; bit < 7; ++bit) {
      instructions.erase(setp_iters[bit]);
      if (bit != 0)
        instructions.erase(and_iters[bit]);
    }
    first = next;
  }
}

bool decode_brace_pack(const ptx_instruction *inst, const symbol **scalar,
                       const symbol **low, const symbol **high) {
  if (inst == NULL || inst->get_opcode() != MOV_OP || inst->has_pred() ||
      inst->get_type() != B64_TYPE || inst->get_num_operands() != 2)
    return false;

  const operand_info &dst = inst->dst();
  const operand_info &src = inst->src1();
  if (dst.is_vector() || !dst.is_reg() || dst.is_non_arch_reg() ||
      !src.is_vector() || src.get_vect_nelem() != 2 || src.vector_has_literal())
    return false;

  const symbol *decoded_scalar = dst.get_symbol();
  const symbol *decoded_low = src.vec_symbol_or_null(0);
  const symbol *decoded_high = src.vec_symbol_or_null(1);
  if (decoded_scalar == NULL || decoded_low == NULL || decoded_high == NULL ||
      decoded_low == decoded_high || decoded_scalar->get_size_in_bytes() != 8 ||
      decoded_low->get_size_in_bytes() != 4 ||
      decoded_high->get_size_in_bytes() != 4 || !decoded_scalar->is_reg() ||
      !decoded_low->is_reg() || !decoded_high->is_reg() ||
      decoded_scalar->is_non_arch_reg() || decoded_low->is_non_arch_reg() ||
      decoded_high->is_non_arch_reg())
    return false;

  *scalar = decoded_scalar;
  *low = decoded_low;
  *high = decoded_high;
  return true;
}

bool is_supported_compiler_view_consumer(
    const compiler_view_inst_info_t &info) {
  if (info.inst == NULL || info.boundary)
    return false;
  switch (classify_inst(info.inst)) {
  case inst_class_t::intp:
  case inst_class_t::fp32:
  case inst_class_t::sfu:
  case inst_class_t::shfl:
  case inst_class_t::other:
    return !has_unsupported_operand_form(info.inst, false);
  default:
    return false;
  }
}

bool compiler_view_source_is_local_or_boundary(
    const symbol *source, unsigned consumer_index, unsigned consumer_region,
    const std::map<const symbol *, unsigned> &def_count,
    const std::map<const symbol *, const compiler_view_inst_info_t *>
        &def_inst) {
  std::map<const symbol *, unsigned>::const_iterator count =
      def_count.find(source);
  if (count == def_count.end() || count->second != 1)
    return false;
  std::map<const symbol *, const compiler_view_inst_info_t *>::const_iterator
      producer = def_inst.find(source);
  if (producer == def_inst.end() || producer->second == NULL ||
      producer->second->index >= consumer_index)
    return false;
  return producer->second->boundary ||
         producer->second->region == consumer_region;
}

bool is_compiler_pack_control_flow_boundary(const ptx_instruction *inst) {
  if (inst == NULL || inst->is_label())
    return true;
  switch (inst->get_opcode()) {
  case BRA_OP:
  case BRX_OP:
  case BRKPT_OP:
  case BREAK_OP:
  case BREAKADDR_OP:
  case CALL_OP:
  case CALLP_OP:
  case RET_OP:
  case RETP_OP:
  case EXIT_OP:
  case TRAP_OP:
  case SSY_OP:
  case SST_OP:
    return true;
  default:
    return false;
  }
}

std::vector<compiler_view_candidate_t> analyze_compiler_register_views(
    const std::list<ptx_instruction *> &instructions) {
  std::vector<compiler_view_inst_info_t> infos;
  infos.reserve(instructions.size());
  unsigned index = 0;
  unsigned region = 0;
  for (std::list<ptx_instruction *>::const_iterator it = instructions.begin();
       it != instructions.end(); ++it, ++index) {
    compiler_view_inst_info_t info;
    info.inst = *it;
    info.index = index;
    info.region = region;
    info.boundary = is_segment_boundary(info.inst);
    collect_inst_regs(info.inst, info.uses, info.defs);
    infos.push_back(info);
    if (info.boundary)
      ++region;
  }

  std::map<const symbol *, unsigned> def_count;
  std::map<const symbol *, const compiler_view_inst_info_t *> def_inst;
  for (unsigned i = 0; i < infos.size(); ++i) {
    for (reg_set_t::const_iterator def = infos[i].defs.begin();
         def != infos[i].defs.end(); ++def) {
      ++def_count[*def];
      def_inst[*def] = &infos[i];
    }
  }

  std::vector<compiler_view_candidate_t> candidates;
  std::set<const ptx_instruction *> claimed;
  for (unsigned i = 0; i < infos.size(); ++i) {
    const symbol *scalar = NULL;
    const symbol *low = NULL;
    const symbol *high = NULL;
    if (!decode_brace_unpack(infos[i].inst, &scalar, &low, &high) ||
        def_count[scalar] != 1 || def_count[low] != 1 || def_count[high] != 1 ||
        !compiler_view_source_is_local_or_boundary(
            scalar, infos[i].index, infos[i].region, def_count, def_inst))
      continue;

    bool consumers_valid = true;
    bool have_consumer = false;
    unsigned scalar_consumer_count = 0;
    for (unsigned j = 0; j < infos.size(); ++j) {
      if (infos[j].uses.find(scalar) != infos[j].uses.end())
        ++scalar_consumer_count;
      const bool uses_view = infos[j].uses.find(low) != infos[j].uses.end() ||
                             infos[j].uses.find(high) != infos[j].uses.end();
      if (!uses_view)
        continue;
      have_consumer = true;
      if (infos[j].index <= infos[i].index ||
          infos[j].region != infos[i].region ||
          !is_supported_compiler_view_consumer(infos[j])) {
        consumers_valid = false;
        break;
      }
    }
    if (!consumers_valid || !have_consumer)
      continue;

    compiler_view_candidate_t candidate;
    candidate.unpack = infos[i].inst;
    candidate.dest[0] = low;
    candidate.dest[1] = high;
    candidate.source[0] = scalar;
    candidate.source[1] = scalar;

    const compiler_view_inst_info_t *producer = def_inst[scalar];
    const symbol *pack_scalar = NULL;
    const symbol *pack_low = NULL;
    const symbol *pack_high = NULL;
    if (scalar_consumer_count == 1 && producer != NULL &&
        producer->region == infos[i].region &&
        decode_brace_pack(producer->inst, &pack_scalar, &pack_low,
                          &pack_high) &&
        pack_scalar == scalar && def_count[pack_low] == 1 &&
        def_count[pack_high] == 1 &&
        compiler_view_source_is_local_or_boundary(
            pack_low, producer->index, producer->region, def_count, def_inst) &&
        compiler_view_source_is_local_or_boundary(pack_high, producer->index,
                                                  producer->region, def_count,
                                                  def_inst) &&
        claimed.find(producer->inst) == claimed.end()) {
      candidate.pack = producer->inst;
      candidate.source[0] = pack_low;
      candidate.source[1] = pack_high;
      candidate.roundtrip = true;
    }

    if (claimed.find(candidate.unpack) != claimed.end())
      continue;
    claimed.insert(candidate.unpack);
    if (candidate.pack != NULL)
      claimed.insert(candidate.pack);
    candidates.push_back(candidate);
  }
  return candidates;
}

std::vector<compiler_scalar_copy_candidate_t> analyze_compiler_scalar_copies(
    const std::list<ptx_instruction *> &instructions) {
  std::vector<compiler_view_inst_info_t> infos;
  infos.reserve(instructions.size());
  unsigned index = 0;
  unsigned region = 0;
  for (std::list<ptx_instruction *>::const_iterator it = instructions.begin();
       it != instructions.end(); ++it, ++index) {
    compiler_view_inst_info_t info;
    info.inst = *it;
    info.index = index;
    info.region = region;
    info.boundary = is_segment_boundary(info.inst);
    collect_inst_regs(info.inst, info.uses, info.defs);
    infos.push_back(info);
    if (is_compiler_pack_control_flow_boundary(info.inst))
      ++region;
  }

  std::map<const symbol *, unsigned> def_count;
  std::map<const symbol *, unsigned> use_count;
  std::map<const symbol *, const compiler_view_inst_info_t *> def_inst;
  for (unsigned i = 0; i < infos.size(); ++i) {
    for (reg_set_t::const_iterator use = infos[i].uses.begin();
         use != infos[i].uses.end(); ++use)
      ++use_count[*use];
    for (reg_set_t::const_iterator def = infos[i].defs.begin();
         def != infos[i].defs.end(); ++def) {
      ++def_count[*def];
      def_inst[*def] = &infos[i];
    }
  }

  std::vector<compiler_scalar_copy_candidate_t> candidates;
  for (unsigned i = 0; i < infos.size(); ++i) {
    const symbol *destination = NULL;
    const operand_info *source_operand = NULL;
    if (!decode_scalar_reg_move(infos[i].inst, &destination, &source_operand) ||
        source_operand == NULL)
      continue;
    const symbol *source = source_operand->get_symbol();
    if (source == NULL || source == destination || source->is_non_arch_reg() ||
        destination->is_non_arch_reg() || source->get_size_in_bytes() != 4 ||
        destination->get_size_in_bytes() != 4 || def_count[destination] != 1 ||
        use_count[destination] == 0 || def_count[source] != 1 ||
        def_inst.find(source) == def_inst.end() || def_inst[source] == NULL ||
        def_inst[source]->index >= infos[i].index ||
        def_inst[source]->region != infos[i].region)
      continue;

    bool valid = true;
    unsigned matched_uses = 0;
    for (unsigned j = 0; j < infos.size(); ++j) {
      if (infos[j].uses.find(destination) == infos[j].uses.end())
        continue;
      ++matched_uses;
      if (infos[j].index <= infos[i].index ||
          infos[j].region != infos[i].region) {
        valid = false;
        break;
      }
    }
    if (!valid || matched_uses != use_count[destination])
      continue;

    compiler_scalar_copy_candidate_t candidate;
    candidate.move = infos[i].inst;
    candidate.destination = destination;
    candidate.source = source;
    candidates.push_back(candidate);
  }
  return candidates;
}

std::vector<compiler_pack_candidate_t> analyze_compiler_register_packs(
    const std::list<ptx_instruction *> &instructions,
    const std::set<ptx_instruction *> &claimed) {
  std::vector<compiler_view_inst_info_t> infos;
  infos.reserve(instructions.size());
  unsigned index = 0;
  unsigned region = 0;
  for (std::list<ptx_instruction *>::const_iterator it = instructions.begin();
       it != instructions.end(); ++it, ++index) {
    compiler_view_inst_info_t info;
    info.inst = *it;
    info.index = index;
    info.region = region;
    info.boundary = is_segment_boundary(info.inst);
    collect_inst_regs(info.inst, info.uses, info.defs);
    infos.push_back(info);
    if (info.boundary)
      ++region;
  }

  std::map<const symbol *, unsigned> def_count;
  std::map<const symbol *, const compiler_view_inst_info_t *> def_inst;
  for (unsigned i = 0; i < infos.size(); ++i) {
    for (reg_set_t::const_iterator def = infos[i].defs.begin();
         def != infos[i].defs.end(); ++def) {
      ++def_count[*def];
      def_inst[*def] = &infos[i];
    }
  }

  std::vector<compiler_pack_candidate_t> candidates;
  for (unsigned i = 0; i < infos.size(); ++i) {
    const symbol *scalar = NULL;
    const symbol *low = NULL;
    const symbol *high = NULL;
    if (claimed.find(infos[i].inst) != claimed.end() ||
        !decode_brace_pack(infos[i].inst, &scalar, &low, &high) ||
        scalar->name().compare(0, 3, "%rd") != 0 || def_count[scalar] != 1 ||
        def_count[low] != 1 || def_count[high] != 1 ||
        def_inst.find(low) == def_inst.end() ||
        def_inst.find(high) == def_inst.end() || def_inst.at(low) == NULL ||
        def_inst.at(high) == NULL || def_inst.at(low)->inst == NULL ||
        def_inst.at(high)->inst == NULL ||
        def_inst.at(low)->index >= infos[i].index ||
        def_inst.at(high)->index >= infos[i].index ||
        def_inst.at(low)->inst->has_pred() ||
        def_inst.at(high)->inst->has_pred())
      continue;

    bool have_consumer = false;
    bool consumers_valid = true;
    for (unsigned j = 0; j < infos.size(); ++j) {
      if (infos[j].uses.find(scalar) == infos[j].uses.end())
        continue;
      have_consumer = true;
      bool crosses_unsafe_boundary = false;
      if (infos[j].index > infos[i].index) {
        for (unsigned k = i + 1; k < j; ++k) {
          if (is_compiler_pack_control_flow_boundary(infos[k].inst)) {
            crosses_unsafe_boundary = true;
            break;
          }
        }
      }
      // The pack snapshots two uniquely-defined 32-bit sources. Their
      // definitions may precede timing or control-flow boundaries because no
      // instruction can redefine them before the pack. After removing the
      // pack, however, every use reads those sources directly, so retain a
      // straight-line requirement from the pack to each consumer.
      if (infos[j].index <= infos[i].index || crosses_unsafe_boundary ||
          !is_supported_compiler_view_consumer(infos[j])) {
        consumers_valid = false;
        break;
      }
    }
    if (!have_consumer || !consumers_valid)
      continue;

    compiler_pack_candidate_t candidate;
    candidate.pack = infos[i].inst;
    candidate.dest = scalar;
    candidate.low = low;
    candidate.high = high;
    candidates.push_back(candidate);
  }
  return candidates;
}

void canonicalize_compiler_view_regs(const function_info *func,
                                     reg_set_t &regs) {
  reg_set_t canonical;
  for (reg_set_t::const_iterator reg = regs.begin(); reg != regs.end(); ++reg) {
    const symbol *low = NULL;
    const symbol *high = NULL;
    if (func != NULL &&
        func->expand_compiler_register_pack(*reg, &low, &high)) {
      canonical.insert(func->canonicalize_compiler_register_view(low));
      canonical.insert(func->canonicalize_compiler_register_view(high));
    } else {
      canonical.insert(func == NULL
                           ? *reg
                           : func->canonicalize_compiler_register_view(*reg));
    }
  }
  regs.swap(canonical);
}

bool is_memory_like(inst_class_t cls) {
  return cls == inst_class_t::mem || cls == inst_class_t::ldmatrix;
}

bool is_barrier_inst(const sched_inst_t &inst) {
  return inst.inst != NULL && inst.inst->get_opcode() == BAR_OP;
}

bool is_barrier_sensitive(const sched_inst_t &inst) {
  return inst.cls == inst_class_t::ldmatrix || inst.cls == inst_class_t::mem ||
         inst.cls == inst_class_t::control ||
         inst.cls == inst_class_t::boundary;
}

char class_token(inst_class_t cls) {
  switch (cls) {
  case inst_class_t::tensor:
    return 'T';
  case inst_class_t::ldmatrix:
    return 'L';
  case inst_class_t::sfu:
    return 'S';
  case inst_class_t::fp32:
    return 'F';
  case inst_class_t::shfl:
    return 'H';
  case inst_class_t::mem:
    return 'M';
  case inst_class_t::intp:
    return 'I';
  case inst_class_t::control:
    return 'C';
  case inst_class_t::other:
    return '.';
  case inst_class_t::boundary:
    return 'B';
  }
  return '?';
}

pipe_t inst_pipe(inst_class_t cls) {
  switch (cls) {
  case inst_class_t::tensor:
    return pipe_t::tensor;
  case inst_class_t::sfu:
    return pipe_t::sfu;
  case inst_class_t::ldmatrix:
  case inst_class_t::mem:
    return pipe_t::ldst;
  case inst_class_t::fp32:
    return pipe_t::fp32;
  case inst_class_t::shfl:
    return pipe_t::xbar;
  case inst_class_t::intp:
    return pipe_t::intp;
  case inst_class_t::control:
    return pipe_t::control;
  default:
    return pipe_t::other;
  }
}

unsigned inst_latency(const sched_inst_t &inst) {
  if (inst.inst->get_opcode() == CP_ASYNC_OP)
    return 1;

  switch (inst.cls) {
  case inst_class_t::tensor:
    return 32;
  case inst_class_t::sfu:
    return 28;
  case inst_class_t::ldmatrix:
    return 8;
  case inst_class_t::mem: {
    const enum _memory_space_t space = inst.inst->get_space().get_type();
    // The sm_100 ptxas fill probes keep up to 64 dependent integer PTX
    // operations between an LDG and its consumer.  With the four-cycle
    // integer dependency used by this compiler model, 256 issue-time units
    // reproduce that architecture-level scheduling horizon.  Memory remains
    // a fixed ordering boundary; this value only controls destination ready
    // time in the following safe region.
    if (space == global_space || space == local_space)
      return 256;
    return 8;
  }
  case inst_class_t::fp32:
  case inst_class_t::shfl:
  case inst_class_t::intp:
    return 4;
  default:
    return 1;
  }
}

unsigned inst_initiation(const sched_inst_t &inst) {
  if (inst.inst->get_opcode() == CP_ASYNC_OP)
    return 1;

  switch (inst.cls) {
  case inst_class_t::tensor:
  case inst_class_t::sfu:
    return 8;
  default:
    return 1;
  }
}

void add_edge(dep_graph_t &graph,
              std::map<std::pair<unsigned, unsigned>, unsigned> &edge_index,
              unsigned src, unsigned dst, unsigned latency, bool raw = false) {
  if (src == dst)
    return;

  std::pair<unsigned, unsigned> key(src, dst);
  std::map<std::pair<unsigned, unsigned>, unsigned>::iterator found =
      edge_index.find(key);
  if (found != edge_index.end()) {
    dep_edge_t &edge = graph.edges[found->second];
    edge.latency = std::max(edge.latency, latency);
    edge.raw = edge.raw || raw;
    return;
  }

  edge_index[key] = graph.edges.size();
  graph.succ[src].insert(dst);
  ++graph.indeg[dst];
  dep_edge_t edge;
  edge.src = src;
  edge.dst = dst;
  edge.latency = latency;
  edge.raw = raw;
  graph.edges.push_back(edge);
}

dep_graph_t build_dependency_graph(const std::vector<sched_inst_t> &chunk,
                                   bool relax_ldmatrix_order,
                                   bool relax_barrier_reg) {
  dep_graph_t graph;
  graph.succ.resize(chunk.size());
  graph.indeg.assign(chunk.size(), 0);
  std::map<std::pair<unsigned, unsigned>, unsigned> edge_index;

  std::map<const symbol *, unsigned> last_def;
  std::map<const symbol *, std::set<unsigned>> last_uses;
  bool have_last_mem = false;
  unsigned last_mem = 0;
  bool have_last_barrier = false;
  unsigned last_barrier = 0;
  std::vector<unsigned> barrier_sensitive_since_last;
  bool have_last_ordered_anchor = false;
  unsigned last_ordered_anchor = 0;

  for (unsigned i = 0; i < chunk.size(); ++i) {
    const sched_inst_t &inst = chunk[i];
    const bool ordered_anchor =
        is_ordered_register_transparent_anchor(inst.inst);
    if (ordered_anchor) {
      if (have_last_ordered_anchor)
        add_edge(graph, edge_index, last_ordered_anchor, i, 0);
      have_last_ordered_anchor = true;
      last_ordered_anchor = i;
    } else if (have_last_ordered_anchor) {
      add_edge(graph, edge_index, last_ordered_anchor, i, 0);
    }
    if (relax_barrier_reg && is_barrier_inst(inst)) {
      for (std::vector<unsigned>::const_iterator prior =
               barrier_sensitive_since_last.begin();
           prior != barrier_sensitive_since_last.end(); ++prior)
        add_edge(graph, edge_index, *prior, i, 0);
      have_last_barrier = true;
      last_barrier = i;
      barrier_sensitive_since_last.clear();
    }

    for (reg_set_t::const_iterator use = inst.uses.begin();
         use != inst.uses.end(); ++use) {
      std::map<const symbol *, unsigned>::const_iterator def =
          last_def.find(*use);
      if (def != last_def.end())
        add_edge(graph, edge_index, def->second, i,
                 inst_latency(chunk[def->second]), true);
      last_uses[*use].insert(i);
    }

    for (reg_set_t::const_iterator def = inst.defs.begin();
         def != inst.defs.end(); ++def) {
      std::map<const symbol *, unsigned>::const_iterator old_def =
          last_def.find(*def);
      if (old_def != last_def.end())
        add_edge(graph, edge_index, old_def->second, i, 0);

      std::map<const symbol *, std::set<unsigned>>::const_iterator uses =
          last_uses.find(*def);
      if (uses != last_uses.end()) {
        for (std::set<unsigned>::const_iterator use = uses->second.begin();
             use != uses->second.end(); ++use)
          add_edge(graph, edge_index, *use, i, 0);
      }

      last_def[*def] = i;
      last_uses[*def].clear();
    }

    if (is_memory_like(inst.cls)) {
      if (have_last_mem &&
          !(relax_ldmatrix_order && inst.cls == inst_class_t::ldmatrix &&
            chunk[last_mem].cls == inst_class_t::ldmatrix))
        add_edge(graph, edge_index, last_mem, i, 0);
      if (!(relax_ldmatrix_order && inst.cls == inst_class_t::ldmatrix)) {
        have_last_mem = true;
        last_mem = i;
      }
    }

    if (relax_barrier_reg && !is_barrier_inst(inst) &&
        is_barrier_sensitive(inst)) {
      if (have_last_barrier)
        add_edge(graph, edge_index, last_barrier, i, 0);
      barrier_sensitive_since_last.push_back(i);
    }
  }

  return graph;
}

std::vector<role_signature_t>
compute_ptx_role_signatures(const std::vector<sched_inst_t> &chunk,
                            const dep_graph_t &graph) {
  std::vector<role_signature_t> out(chunk.size());
  std::map<char, unsigned> class_seen;
  for (unsigned i = 0; i < chunk.size(); ++i) {
    const char token = class_token(chunk[i].cls);
    out[i].token = token;
    out[i].rank = class_seen[token]++;
  }

  std::vector<std::set<unsigned>> ldmatrix_tensor_succ(chunk.size());
  std::vector<std::set<unsigned>> tensor_ldmatrix_pred(chunk.size());
  std::vector<std::set<unsigned>> tensor_tensor_pred(chunk.size());
  for (unsigned i = 0; i < graph.edges.size(); ++i) {
    const dep_edge_t &edge = graph.edges[i];
    if (!edge.raw)
      continue;
    if (chunk[edge.src].cls == inst_class_t::ldmatrix &&
        chunk[edge.dst].cls == inst_class_t::tensor) {
      ldmatrix_tensor_succ[edge.src].insert(edge.dst);
      tensor_ldmatrix_pred[edge.dst].insert(edge.src);
    } else if (chunk[edge.src].cls == inst_class_t::tensor &&
               chunk[edge.dst].cls == inst_class_t::tensor) {
      tensor_tensor_pred[edge.dst].insert(edge.src);
    }
  }

  std::map<unsigned, int> tensor_stage;
  std::map<unsigned, int> tensor_chain;
  int next_chain = 0;
  for (unsigned i = 0; i < chunk.size(); ++i) {
    if (chunk[i].cls != inst_class_t::tensor)
      continue;
    int stage = 0;
    bool have_stage = false;
    int chain = -1;
    for (std::set<unsigned>::const_iterator pred =
             tensor_tensor_pred[i].begin();
         pred != tensor_tensor_pred[i].end(); ++pred) {
      std::map<unsigned, int>::const_iterator pred_stage =
          tensor_stage.find(*pred);
      if (pred_stage != tensor_stage.end()) {
        stage = std::max(stage, pred_stage->second + 1);
        have_stage = true;
      }
      std::map<unsigned, int>::const_iterator pred_chain =
          tensor_chain.find(*pred);
      if (pred_chain != tensor_chain.end())
        chain = chain < 0 ? pred_chain->second
                          : std::min(chain, pred_chain->second);
    }
    tensor_stage[i] = have_stage ? stage : 0;
    if (chain < 0)
      chain = next_chain++;
    tensor_chain[i] = chain;
  }

  std::map<unsigned, int> ldmatrix_stage;
  for (unsigned i = 0; i < chunk.size(); ++i) {
    if (ldmatrix_tensor_succ[i].empty())
      continue;
    int stage = -1;
    for (std::set<unsigned>::const_iterator succ =
             ldmatrix_tensor_succ[i].begin();
         succ != ldmatrix_tensor_succ[i].end(); ++succ) {
      std::map<unsigned, int>::const_iterator found = tensor_stage.find(*succ);
      if (found != tensor_stage.end())
        stage = stage < 0 ? found->second : std::min(stage, found->second);
    }
    if (stage >= 0)
      ldmatrix_stage[i] = stage;
  }

  for (unsigned i = 0; i < chunk.size(); ++i) {
    role_signature_t &sig = out[i];
    std::map<unsigned, int>::const_iterator ts = tensor_stage.find(i);
    std::map<unsigned, int>::const_iterator ls = ldmatrix_stage.find(i);
    std::map<unsigned, int>::const_iterator tc = tensor_chain.find(i);
    sig.stage = ts != tensor_stage.end()
                    ? ts->second
                    : (ls != ldmatrix_stage.end() ? ls->second : -1);
    sig.chain = tc != tensor_chain.end() ? tc->second : -1;
    sig.pred_ld_count = tensor_ldmatrix_pred[i].size();
    sig.pred_tensor_count = tensor_tensor_pred[i].size();
    sig.succ_tensor_count = ldmatrix_tensor_succ[i].size();
    for (std::set<unsigned>::const_iterator pred =
             tensor_ldmatrix_pred[i].begin();
         pred != tensor_ldmatrix_pred[i].end(); ++pred) {
      sig.pred_ld_fanout.push_back(ldmatrix_tensor_succ[*pred].size());
      std::map<unsigned, int>::const_iterator pred_stage =
          ldmatrix_stage.find(*pred);
      sig.pred_ld_stage.push_back(
          pred_stage == ldmatrix_stage.end() ? -1 : pred_stage->second);
    }
    for (std::set<unsigned>::const_iterator succ =
             ldmatrix_tensor_succ[i].begin();
         succ != ldmatrix_tensor_succ[i].end(); ++succ) {
      std::map<unsigned, int>::const_iterator succ_stage =
          tensor_stage.find(*succ);
      std::map<unsigned, int>::const_iterator succ_chain =
          tensor_chain.find(*succ);
      sig.succ_tensor_stage.push_back(
          succ_stage == tensor_stage.end() ? -1 : succ_stage->second);
      sig.succ_tensor_chain.push_back(
          succ_chain == tensor_chain.end() ? -1 : succ_chain->second);
    }
    sort_int_vector(sig.pred_ld_fanout);
    sort_int_vector(sig.pred_ld_stage);
    sort_int_vector(sig.succ_tensor_stage);
    sort_int_vector(sig.succ_tensor_chain);
  }

  return out;
}

double tuple_overlap_score(const std::vector<int> &a, const std::vector<int> &b,
                           double weight) {
  if (a.empty() && b.empty())
    return weight;
  if (a == b)
    return weight;

  std::map<int, unsigned> ca;
  std::map<int, unsigned> cb;
  for (unsigned i = 0; i < a.size(); ++i)
    ++ca[a[i]];
  for (unsigned i = 0; i < b.size(); ++i)
    ++cb[b[i]];

  unsigned intersection = 0;
  unsigned union_count = 0;
  std::set<int> keys;
  for (std::map<int, unsigned>::const_iterator it = ca.begin(); it != ca.end();
       ++it)
    keys.insert(it->first);
  for (std::map<int, unsigned>::const_iterator it = cb.begin(); it != cb.end();
       ++it)
    keys.insert(it->first);

  for (std::set<int>::const_iterator key = keys.begin(); key != keys.end();
       ++key) {
    const unsigned av = ca[*key];
    const unsigned bv = cb[*key];
    intersection += std::min(av, bv);
    union_count += std::max(av, bv);
  }
  return union_count == 0 ? 0.0
                          : weight * static_cast<double>(intersection) /
                                static_cast<double>(union_count);
}

double role_signature_similarity(const role_signature_t &candidate,
                                 const role_signature_t &guide) {
  if (candidate.token != guide.token)
    return -1000.0;

  double score = 4.0;
  if (candidate.stage >= 0 && guide.stage >= 0) {
    if (candidate.stage == guide.stage)
      score += 4.0;
    else
      score -= std::min(
          4.0, static_cast<double>(std::abs(candidate.stage - guide.stage)));
  }

  if (candidate.token == 'L') {
    score +=
        candidate.succ_tensor_count == guide.succ_tensor_count
            ? 4.0
            : -2.0 * std::abs(static_cast<int>(candidate.succ_tensor_count) -
                              static_cast<int>(guide.succ_tensor_count));
    score += tuple_overlap_score(candidate.succ_tensor_stage,
                                 guide.succ_tensor_stage, 4.0);
    score += tuple_overlap_score(candidate.succ_tensor_chain,
                                 guide.succ_tensor_chain, 10.0);
  } else if (candidate.token == 'T') {
    if (candidate.chain >= 0 && guide.chain >= 0) {
      if (candidate.chain == guide.chain)
        score += 12.0;
      else
        score -= std::min(8.0, 0.5 * std::abs(candidate.chain - guide.chain));
    }
    score += candidate.pred_ld_count == guide.pred_ld_count
                 ? 4.0
                 : -2.0 * std::abs(static_cast<int>(candidate.pred_ld_count) -
                                   static_cast<int>(guide.pred_ld_count));
    score +=
        candidate.pred_tensor_count == guide.pred_tensor_count
            ? 2.0
            : -1.0 * std::abs(static_cast<int>(candidate.pred_tensor_count) -
                              static_cast<int>(guide.pred_tensor_count));
    score += tuple_overlap_score(candidate.pred_ld_fanout, guide.pred_ld_fanout,
                                 3.0);
    score +=
        tuple_overlap_score(candidate.pred_ld_stage, guide.pred_ld_stage, 3.0);
  }

  score -= 0.02 * std::abs(static_cast<int>(candidate.rank) -
                           static_cast<int>(guide.rank));
  return score;
}

std::vector<sched_inst_t>
schedule_switch(const std::vector<sched_inst_t> &chunk,
                const scheduling_state_t &entry_state,
                scheduling_state_t *exit_state, unsigned *edge_count,
                bool *valid) {
  *valid = true;
  dep_graph_t graph = build_dependency_graph(chunk, false, false);
  *edge_count = graph.edges.size();

  std::vector<std::vector<dep_edge_t>> edge_by_src(chunk.size());
  for (unsigned i = 0; i < graph.edges.size(); ++i)
    edge_by_src[graph.edges[i].src].push_back(graph.edges[i]);

  std::vector<unsigned> height(chunk.size(), 1);
  for (int i = static_cast<int>(chunk.size()) - 1; i >= 0; --i) {
    height[i] = inst_latency(chunk[i]);
    for (std::vector<dep_edge_t>::const_iterator edge = edge_by_src[i].begin();
         edge != edge_by_src[i].end(); ++edge) {
      height[i] = std::max(height[i], edge->latency + height[edge->dst]);
    }
  }

  std::set<unsigned> ready;
  for (unsigned i = 0; i < graph.indeg.size(); ++i) {
    if (graph.indeg[i] == 0)
      ready.insert(i);
  }

  std::vector<unsigned> dep_ready(chunk.size(), entry_state.next_issue);
  reg_set_t local_defs;
  for (unsigned i = 0; i < chunk.size(); ++i) {
    for (reg_set_t::const_iterator use = chunk[i].uses.begin();
         use != chunk[i].uses.end(); ++use) {
      if (local_defs.find(*use) != local_defs.end())
        continue;
      std::map<const symbol *, unsigned>::const_iterator ready_time =
          entry_state.register_ready.find(*use);
      if (ready_time != entry_state.register_ready.end())
        dep_ready[i] = std::max(dep_ready[i], ready_time->second);
    }
    local_defs.insert(chunk[i].defs.begin(), chunk[i].defs.end());
  }
  std::vector<unsigned> pipe_ready(static_cast<unsigned>(pipe_t::count),
                                   entry_state.next_issue);
  unsigned warp_issue_ready = entry_state.next_issue;
  std::vector<unsigned> emitted;
  std::vector<unsigned> emitted_issue;

  while (!ready.empty()) {
    std::map<unsigned, unsigned> issues;
    for (std::set<unsigned>::const_iterator it = ready.begin();
         it != ready.end(); ++it) {
      const sched_inst_t &inst = chunk[*it];
      const unsigned pipe_index = static_cast<unsigned>(inst_pipe(inst.cls));
      unsigned issue = std::max(dep_ready[*it], pipe_ready[pipe_index]);
      issue = std::max(issue, warp_issue_ready);
      issues[*it] = issue;
    }

    bool have_pick = false;
    unsigned pick = 0;
    unsigned best_height = 0;
    unsigned best_issue = std::numeric_limits<unsigned>::max();
    unsigned best_index = std::numeric_limits<unsigned>::max();

    // Selecting the earliest estimated issue time prevents a dependency-ready
    // node with a future operand or pipeline-ready time from blocking work that
    // can issue now. Remaining critical-path latency then favors useful work
    // among equally ready nodes, and source order keeps ties deterministic.
    for (std::set<unsigned>::const_iterator it = ready.begin();
         it != ready.end(); ++it) {
      const unsigned idx = *it;
      const unsigned issue = issues[idx];
      const unsigned original_index = chunk[idx].original_index;
      const flash_gpgpu_sim::detail::ptx_schedule_priority_t candidate = {
          issue, height[idx], original_index};
      const flash_gpgpu_sim::detail::ptx_schedule_priority_t incumbent = {
          best_issue, best_height, best_index};
      const bool better =
          !have_pick || flash_gpgpu_sim::detail::ptx_schedule_priority_precedes(
                            candidate, incumbent);
      if (better) {
        have_pick = true;
        pick = idx;
        best_height = height[idx];
        best_issue = issue;
        best_index = original_index;
      }
    }

    if (!have_pick) {
      *valid = false;
      return chunk;
    }

    ready.erase(pick);
    emitted.push_back(pick);
    emitted_issue.push_back(issues[pick]);

    const sched_inst_t &inst = chunk[pick];
    const unsigned issue = issues[pick];
    const unsigned pipe_index = static_cast<unsigned>(inst_pipe(inst.cls));
    pipe_ready[pipe_index] = issue + inst_initiation(inst);
    warp_issue_ready = issue + 1;

    for (std::vector<dep_edge_t>::const_iterator edge =
             edge_by_src[pick].begin();
         edge != edge_by_src[pick].end(); ++edge) {
      dep_ready[edge->dst] =
          std::max(dep_ready[edge->dst], issue + edge->latency);
      if (graph.indeg[edge->dst] == 0) {
        *valid = false;
        return chunk;
      }
      --graph.indeg[edge->dst];
      if (graph.indeg[edge->dst] == 0)
        ready.insert(edge->dst);
    }
  }

  if (emitted.size() != chunk.size()) {
    *valid = false;
    return chunk;
  }

  std::vector<sched_inst_t> scheduled;
  scheduled.reserve(chunk.size());
  for (unsigned i = 0; i < emitted.size(); ++i)
    scheduled.push_back(chunk[emitted[i]]);

  if (exit_state != NULL) {
    *exit_state = entry_state;
    exit_state->next_issue = warp_issue_ready;
    for (unsigned i = 0; i < emitted.size(); ++i) {
      const sched_inst_t &inst = chunk[emitted[i]];
      for (reg_set_t::const_iterator def = inst.defs.begin();
           def != inst.defs.end(); ++def)
        exit_state->register_ready[*def] =
            emitted_issue[i] + inst_latency(inst);
    }
  }
  return scheduled;
}

bool contains_class(const std::vector<sched_inst_t> &chunk, inst_class_t cls) {
  for (unsigned i = 0; i < chunk.size(); ++i) {
    if (chunk[i].cls == cls)
      return true;
  }
  return false;
}

bool contains_barrier_inst(const std::vector<sched_inst_t> &chunk) {
  for (unsigned i = 0; i < chunk.size(); ++i) {
    if (is_barrier_inst(chunk[i]))
      return true;
  }
  return false;
}

void advance_timing_in_order(const std::vector<sched_inst_t> &instructions,
                             scheduling_state_t &state) {
  for (unsigned i = 0; i < instructions.size(); ++i) {
    const sched_inst_t &inst = instructions[i];
    unsigned issue = state.next_issue;
    for (reg_set_t::const_iterator use = inst.uses.begin();
         use != inst.uses.end(); ++use) {
      std::map<const symbol *, unsigned>::const_iterator ready_time =
          state.register_ready.find(*use);
      if (ready_time != state.register_ready.end())
        issue = std::max(issue, ready_time->second);
    }
    state.next_issue = issue + 1;
    for (reg_set_t::const_iterator def = inst.defs.begin();
         def != inst.defs.end(); ++def)
      state.register_ready[*def] = issue + inst_latency(inst);
  }
}

void advance_boundary_timing(ptx_instruction *inst, scheduling_state_t &state) {
  sched_inst_t boundary;
  boundary.inst = inst;
  boundary.original_index = 0;
  boundary.cls = classify_inst(inst);

  if (!is_memory_like(boundary.cls)) {
    // Branch label operands are symbolic but are not register operands.  Do
    // not send them through register collection; a control boundary starts a
    // new timing scope in all cases.
    state.reset_control_scope();
    return;
  }

  collect_inst_regs(inst, boundary.uses, boundary.defs);

  unsigned issue = state.next_issue;
  for (reg_set_t::const_iterator use = boundary.uses.begin();
       use != boundary.uses.end(); ++use) {
    std::map<const symbol *, unsigned>::const_iterator ready_time =
        state.register_ready.find(*use);
    if (ready_time != state.register_ready.end())
      issue = std::max(issue, ready_time->second);
  }
  state.next_issue = issue + 1;

  const int opcode = inst == NULL ? -1 : inst->get_opcode();
  const bool supported_load = (opcode == LD_OP || opcode == LDU_OP) &&
                              !inst->has_pred() && !boundary.defs.empty();
  if (!supported_load) {
    if (opcode == ST_OP && boundary.defs.empty())
      return;

    // Only ordinary, unconditional LD/LDU producers have a reviewed compiler
    // latency policy.  Atomics, texture/surface operations, async copies,
    // tensor-memory operations, and predicated loads stop carry propagation
    // until their destination and completion semantics are modelled.
    state.register_ready.clear();
    return;
  }
  for (reg_set_t::const_iterator def = boundary.defs.begin();
       def != boundary.defs.end(); ++def)
    state.register_ready[*def] = issue + inst_latency(boundary);
}

double sass_guide_target_score(const std::string &guide, unsigned cursor,
                               unsigned lookahead, char token,
                               unsigned *next_cursor) {
  if (next_cursor != NULL)
    *next_cursor = cursor;
  if (guide.empty() || (token != 'T' && token != 'L'))
    return 0.0;

  const unsigned end = std::min<unsigned>(
      guide.size(), cursor + std::max<unsigned>(1, lookahead));
  for (unsigned i = cursor; i < end; ++i) {
    if (guide[i] == token) {
      if (next_cursor != NULL)
        *next_cursor = i + 1;
      return -static_cast<double>(i - cursor);
    }
  }
  return -static_cast<double>(std::max<unsigned>(1, lookahead));
}

std::vector<sched_inst_t>
schedule_sass_guided(const std::vector<sched_inst_t> &chunk,
                     const sass_function_guide_t &guide, unsigned lookahead,
                     unsigned *guide_cursor, unsigned *edge_count,
                     bool *valid) {
  *valid = true;
  if (guide.lt_stream.empty() || guide.guide_items.empty() ||
      guide_cursor == NULL) {
    *valid = false;
    return chunk;
  }

  dep_graph_t graph = build_dependency_graph(chunk, true, false);
  *edge_count = graph.edges.size();

  std::vector<std::vector<dep_edge_t>> edge_by_src(chunk.size());
  std::vector<std::vector<unsigned>> pred_by_dst(chunk.size());
  for (unsigned i = 0; i < graph.edges.size(); ++i) {
    edge_by_src[graph.edges[i].src].push_back(graph.edges[i]);
    pred_by_dst[graph.edges[i].dst].push_back(graph.edges[i].src);
  }

  std::vector<unsigned> height(chunk.size(), 1);
  for (int i = static_cast<int>(chunk.size()) - 1; i >= 0; --i) {
    height[i] = inst_latency(chunk[i]);
    for (std::vector<dep_edge_t>::const_iterator edge = edge_by_src[i].begin();
         edge != edge_by_src[i].end(); ++edge) {
      height[i] = std::max(height[i], edge->latency + height[edge->dst]);
    }
  }

  std::set<unsigned> ready;
  for (unsigned i = 0; i < graph.indeg.size(); ++i) {
    if (graph.indeg[i] == 0)
      ready.insert(i);
  }

  std::vector<unsigned> emitted;
  std::vector<bool> emitted_flag(chunk.size(), false);
  std::deque<inst_class_t> recent;
  unsigned cursor = *guide_cursor;
  std::map<char, unsigned> remaining_guided;
  for (unsigned i = 0; i < chunk.size(); ++i) {
    const char token = class_token(chunk[i].cls);
    if (token == 'T' || token == 'L')
      ++remaining_guided[token];
  }
  const std::vector<role_signature_t> role_sigs =
      compute_ptx_role_signatures(chunk, graph);

  struct guide_skipper_t {
    const sass_function_guide_t &guide;
    const std::map<char, unsigned> &remaining;
    void operator()(unsigned &cursor) const {
      while (cursor < guide.guide_items.size()) {
        const char token = guide.guide_items[cursor].token;
        std::map<char, unsigned>::const_iterator found = remaining.find(token);
        if (found != remaining.end() && found->second != 0)
          break;
        ++cursor;
      }
    }
  } skip_unavailable = {guide, remaining_guided};
  skip_unavailable(cursor);

  while (!ready.empty()) {
    skip_unavailable(cursor);
    const guide_item_t *current_guide =
        cursor < guide.guide_items.size() ? &guide.guide_items[cursor] : NULL;
    bool have_desired_node = false;
    unsigned desired_node = 0;
    double best_identity = -std::numeric_limits<double>::infinity();
    if (current_guide != NULL) {
      for (unsigned i = 0; i < chunk.size(); ++i) {
        if (emitted_flag[i] ||
            class_token(chunk[i].cls) != current_guide->token)
          continue;
        const double identity =
            role_signature_similarity(role_sigs[i], current_guide->sig);
        if (!have_desired_node || identity > best_identity) {
          have_desired_node = true;
          desired_node = i;
          best_identity = identity;
        }
      }
    }

    std::set<unsigned> desired_ready_ancestors;
    if (have_desired_node && ready.find(desired_node) == ready.end()) {
      std::vector<unsigned> stack = pred_by_dst[desired_node];
      std::set<unsigned> seen;
      while (!stack.empty()) {
        const unsigned pred = stack.back();
        stack.pop_back();
        if (seen.find(pred) != seen.end() || emitted_flag[pred])
          continue;
        seen.insert(pred);
        if (ready.find(pred) != ready.end()) {
          desired_ready_ancestors.insert(pred);
        } else {
          const std::vector<unsigned> &preds = pred_by_dst[pred];
          stack.insert(stack.end(), preds.begin(), preds.end());
        }
      }
    }

    bool have_pick = false;
    unsigned pick = 0;
    double best_score = -std::numeric_limits<double>::infinity();
    double best_target_score = -std::numeric_limits<double>::infinity();
    unsigned best_height = 0;
    int best_neg_index = std::numeric_limits<int>::min();

    for (std::set<unsigned>::const_iterator it = ready.begin();
         it != ready.end(); ++it) {
      const unsigned idx = *it;
      const sched_inst_t &inst = chunk[idx];
      const char token = class_token(inst.cls);
      const bool guided_token = token == 'T' || token == 'L';
      double target_score = 0.0;
      if (current_guide != NULL && guided_token &&
          token == current_guide->token) {
        const double identity = std::max(
            0.0, role_signature_similarity(role_sigs[idx], current_guide->sig));
        if (have_desired_node && idx == desired_node)
          target_score = 100000.0 + 0.25 * identity;
        else
          target_score = 90000.0 + 0.25 * identity;
      } else if (current_guide != NULL && have_desired_node &&
                 desired_ready_ancestors.find(idx) !=
                     desired_ready_ancestors.end()) {
        target_score = 50000.0 + 0.001 * static_cast<double>(height[idx]);
      } else if (current_guide != NULL && guided_token) {
        target_score = -100000.0;
      } else if (guided_token) {
        target_score = sass_guide_target_score(guide.lt_stream, cursor,
                                               lookahead, token, NULL);
      }

      unsigned same_recent = 0;
      for (std::deque<inst_class_t>::const_iterator r = recent.begin();
           r != recent.end(); ++r) {
        if (*r == inst.cls)
          ++same_recent;
      }
      const double age = -static_cast<double>(inst.original_index);
      const double score =
          32.0 * target_score + 0.05 * static_cast<double>(height[idx]) +
          0.002 * age - 0.25 * static_cast<double>(same_recent);

      const int neg_index = -static_cast<int>(inst.original_index);
      const bool better =
          !have_pick || score > best_score + 1e-12 ||
          (std::fabs(score - best_score) <= 1e-12 &&
           (target_score > best_target_score + 1e-12 ||
            (std::fabs(target_score - best_target_score) <= 1e-12 &&
             (height[idx] > best_height ||
              (height[idx] == best_height && neg_index > best_neg_index)))));
      if (better) {
        have_pick = true;
        pick = idx;
        best_score = score;
        best_target_score = target_score;
        best_height = height[idx];
        best_neg_index = neg_index;
      }
    }

    if (!have_pick) {
      *valid = false;
      return chunk;
    }

    ready.erase(pick);
    emitted.push_back(pick);
    emitted_flag[pick] = true;

    const sched_inst_t &inst = chunk[pick];
    const char token = class_token(inst.cls);
    if (token == 'T' || token == 'L') {
      if (remaining_guided[token] != 0)
        --remaining_guided[token];
      if (cursor < guide.guide_items.size() &&
          token == guide.guide_items[cursor].token) {
        ++cursor;
      } else {
        unsigned next_cursor = cursor;
        sass_guide_target_score(guide.lt_stream, cursor, lookahead, token,
                                &next_cursor);
        cursor = next_cursor;
      }
    }

    recent.push_back(inst.cls);
    if (recent.size() > 16)
      recent.pop_front();

    for (std::vector<dep_edge_t>::const_iterator edge =
             edge_by_src[pick].begin();
         edge != edge_by_src[pick].end(); ++edge) {
      if (graph.indeg[edge->dst] == 0) {
        *valid = false;
        return chunk;
      }
      --graph.indeg[edge->dst];
      if (graph.indeg[edge->dst] == 0)
        ready.insert(edge->dst);
    }
  }

  if (emitted.size() != chunk.size()) {
    *valid = false;
    return chunk;
  }

  *guide_cursor = cursor;

  std::vector<sched_inst_t> scheduled;
  scheduled.reserve(chunk.size());
  for (unsigned i = 0; i < emitted.size(); ++i)
    scheduled.push_back(chunk[emitted[i]]);
  return scheduled;
}

std::vector<ptxline_guide_item_t>
filter_ptxline_guide_for_segment(const std::vector<sched_inst_t> &chunk,
                                 const ptxline_guide_t &guide) {
  std::set<unsigned> segment_indices;
  for (unsigned i = 0; i < chunk.size(); ++i)
    segment_indices.insert(chunk[i].original_index);

  std::vector<ptxline_guide_item_t> out;
  for (std::vector<ptxline_guide_item_t>::const_iterator item =
           guide.items.begin();
       item != guide.items.end(); ++item) {
    if (segment_indices.find(item->original_index) != segment_indices.end())
      out.push_back(*item);
  }
  return out;
}

void constrain_anchor_crossings_to_guide(
    const std::vector<sched_inst_t> &chunk,
    const std::vector<ptxline_guide_item_t> &segment_guide,
    dep_graph_t &graph) {
  std::map<unsigned, unsigned> sass_offset_by_original;
  for (std::vector<ptxline_guide_item_t>::const_iterator item =
           segment_guide.begin();
       item != segment_guide.end(); ++item) {
    sass_offset_by_original[item->original_index] = item->sass_offset;
  }

  std::map<std::pair<unsigned, unsigned>, unsigned> edge_index;
  for (unsigned i = 0; i < graph.edges.size(); ++i) {
    edge_index[std::make_pair(graph.edges[i].src, graph.edges[i].dst)] = i;
  }

  for (unsigned anchor = 0; anchor < chunk.size(); ++anchor) {
    if (!is_ordered_register_transparent_anchor(chunk[anchor].inst))
      continue;

    const std::map<unsigned, unsigned>::const_iterator anchor_guide =
        sass_offset_by_original.find(chunk[anchor].original_index);
    if (anchor_guide == sass_offset_by_original.end()) {
      ptx_reorder_fatal(
          "ordered anchor '%s' at original index %u has no primary SASS "
          "guide item",
          chunk[anchor].inst->get_opcode_cstr(), chunk[anchor].original_index);
    }

    for (unsigned prior = 0; prior < anchor; ++prior) {
      const std::map<unsigned, unsigned>::const_iterator prior_guide =
          sass_offset_by_original.find(chunk[prior].original_index);
      const bool compiler_places_after =
          prior_guide != sass_offset_by_original.end() &&
          prior_guide->second > anchor_guide->second;
      if (!compiler_places_after)
        add_edge(graph, edge_index, prior, anchor, 0);
    }
  }
}

std::vector<sched_inst_t> schedule_sass_ptxline_guided(
    const std::vector<sched_inst_t> &chunk,
    const std::vector<ptxline_guide_item_t> &segment_guide,
    unsigned *edge_count, bool *valid) {
  *valid = true;
  if (segment_guide.empty()) {
    *valid = false;
    return chunk;
  }

  dep_graph_t graph = build_dependency_graph(chunk, true, false);
  constrain_anchor_crossings_to_guide(chunk, segment_guide, graph);
  *edge_count = graph.edges.size();

  std::vector<std::vector<dep_edge_t>> edge_by_src(chunk.size());
  std::vector<std::vector<unsigned>> pred_by_dst(chunk.size());
  for (unsigned i = 0; i < graph.edges.size(); ++i) {
    edge_by_src[graph.edges[i].src].push_back(graph.edges[i]);
    pred_by_dst[graph.edges[i].dst].push_back(graph.edges[i].src);
  }

  std::vector<unsigned> height(chunk.size(), 1);
  for (int i = static_cast<int>(chunk.size()) - 1; i >= 0; --i) {
    height[i] = inst_latency(chunk[i]);
    for (std::vector<dep_edge_t>::const_iterator edge = edge_by_src[i].begin();
         edge != edge_by_src[i].end(); ++edge) {
      height[i] = std::max(height[i], edge->latency + height[edge->dst]);
    }
  }

  std::map<unsigned, unsigned> chunk_by_original;
  for (unsigned i = 0; i < chunk.size(); ++i)
    chunk_by_original[chunk[i].original_index] = i;

  std::vector<unsigned> guide_nodes;
  std::set<unsigned> guided_node_set;
  for (std::vector<ptxline_guide_item_t>::const_iterator item =
           segment_guide.begin();
       item != segment_guide.end(); ++item) {
    std::map<unsigned, unsigned>::const_iterator found =
        chunk_by_original.find(item->original_index);
    if (found == chunk_by_original.end()) {
      *valid = false;
      return chunk;
    }
    guide_nodes.push_back(found->second);
    guided_node_set.insert(found->second);
  }

  std::set<unsigned> ready;
  for (unsigned i = 0; i < graph.indeg.size(); ++i) {
    if (graph.indeg[i] == 0)
      ready.insert(i);
  }

  std::vector<unsigned> emitted;
  std::vector<bool> emitted_flag(chunk.size(), false);
  std::deque<inst_class_t> recent;
  unsigned guide_pos = 0;

  while (!ready.empty()) {
    while (guide_pos < guide_nodes.size() &&
           emitted_flag[guide_nodes[guide_pos]])
      ++guide_pos;

    const bool have_current_guide = guide_pos < guide_nodes.size();
    const unsigned desired_node =
        have_current_guide ? guide_nodes[guide_pos] : 0;
    std::set<unsigned> desired_ready_ancestors;
    if (have_current_guide && ready.find(desired_node) == ready.end()) {
      std::vector<unsigned> stack = pred_by_dst[desired_node];
      std::set<unsigned> seen;
      while (!stack.empty()) {
        const unsigned pred = stack.back();
        stack.pop_back();
        if (seen.find(pred) != seen.end() || emitted_flag[pred])
          continue;
        seen.insert(pred);
        if (ready.find(pred) != ready.end()) {
          desired_ready_ancestors.insert(pred);
        } else {
          const std::vector<unsigned> &preds = pred_by_dst[pred];
          stack.insert(stack.end(), preds.begin(), preds.end());
        }
      }
      if (desired_ready_ancestors.empty()) {
        *valid = false;
        return chunk;
      }
    }

    bool have_pick = false;
    unsigned pick = 0;
    double best_score = -std::numeric_limits<double>::infinity();
    double best_target_score = -std::numeric_limits<double>::infinity();
    unsigned best_height = 0;
    int best_neg_index = std::numeric_limits<int>::min();

    for (std::set<unsigned>::const_iterator it = ready.begin();
         it != ready.end(); ++it) {
      const unsigned idx = *it;
      const sched_inst_t &inst = chunk[idx];
      double target_score = 0.0;
      if (have_current_guide && idx == desired_node) {
        target_score = 100000.0;
      } else if (have_current_guide && desired_ready_ancestors.find(idx) !=
                                           desired_ready_ancestors.end()) {
        target_score = 50000.0 + 0.001 * static_cast<double>(height[idx]);
      } else if (have_current_guide &&
                 guided_node_set.find(idx) != guided_node_set.end()) {
        target_score = -100000.0;
      }

      unsigned same_recent = 0;
      for (std::deque<inst_class_t>::const_iterator r = recent.begin();
           r != recent.end(); ++r) {
        if (*r == inst.cls)
          ++same_recent;
      }

      const double age = -static_cast<double>(inst.original_index);
      const double score =
          32.0 * target_score + 0.05 * static_cast<double>(height[idx]) +
          0.002 * age - 0.25 * static_cast<double>(same_recent);

      const int neg_index = -static_cast<int>(inst.original_index);
      const bool better =
          !have_pick || score > best_score + 1e-12 ||
          (std::fabs(score - best_score) <= 1e-12 &&
           (target_score > best_target_score + 1e-12 ||
            (std::fabs(target_score - best_target_score) <= 1e-12 &&
             (height[idx] > best_height ||
              (height[idx] == best_height && neg_index > best_neg_index)))));
      if (better) {
        have_pick = true;
        pick = idx;
        best_score = score;
        best_target_score = target_score;
        best_height = height[idx];
        best_neg_index = neg_index;
      }
    }

    if (!have_pick) {
      *valid = false;
      return chunk;
    }

    ready.erase(pick);
    emitted.push_back(pick);
    emitted_flag[pick] = true;

    recent.push_back(chunk[pick].cls);
    if (recent.size() > 16)
      recent.pop_front();

    for (std::vector<dep_edge_t>::const_iterator edge =
             edge_by_src[pick].begin();
         edge != edge_by_src[pick].end(); ++edge) {
      if (graph.indeg[edge->dst] == 0) {
        *valid = false;
        return chunk;
      }
      --graph.indeg[edge->dst];
      if (graph.indeg[edge->dst] == 0)
        ready.insert(edge->dst);
    }
  }

  if (emitted.size() != chunk.size()) {
    *valid = false;
    return chunk;
  }

  std::vector<sched_inst_t> scheduled;
  scheduled.reserve(chunk.size());
  for (unsigned i = 0; i < emitted.size(); ++i)
    scheduled.push_back(chunk[emitted[i]]);
  return scheduled;
}

void flush_segment(std::vector<sched_inst_t> &segment,
                   std::list<ptx_instruction *> &out, int ready_slack,
                   reorder_stats_t &stats, scheduling_state_t &timing_state,
                   const ptx_instruction *previous_boundary,
                   const ptx_instruction *next_boundary, bool sass_guided,
                   const sass_function_guide_t *sass_guide,
                   unsigned guide_lookahead, unsigned *sass_guide_cursor,
                   const ptxline_guide_t *sass_ptxline_guide) {
  if (segment.empty())
    return;

  ++stats.regions;
  ++stats.segment_length_histogram[segment.size()];
  stats.total_insts += segment.size();
  stats.max_segment =
      std::max(stats.max_segment, static_cast<unsigned>(segment.size()));

  unsigned ordered_anchor_count = 0;
  for (unsigned i = 0; i < segment.size(); ++i) {
    if (is_ordered_register_transparent_anchor(segment[i].inst))
      ++ordered_anchor_count;
  }
  if (ordered_anchor_count != 0) {
    for (unsigned i = 0; i < segment.size(); ++i) {
      if (!is_ordered_register_transparent_anchor(segment[i].inst) &&
          !is_pure_register_class(segment[i].cls)) {
        ptx_reorder_fatal(
            "ordered-anchor segment contains non-register instruction %s",
            segment[i].inst->get_opcode_cstr());
      }
    }
  }

  if (segment.size() == 1) {
    advance_timing_in_order(segment, timing_state);
    out.push_back(segment[0].inst);
    segment.clear();
    return;
  }

  unsigned edge_count = 0;
  bool valid = true;
  bool timing_from_plain_schedule = false;
  const bool is_tma_pipeline_segment =
      is_tma_pipeline_boundary(previous_boundary) ||
      is_tma_pipeline_boundary(next_boundary);
  scheduling_state_t candidate_timing = timing_state;
  std::vector<sched_inst_t> scheduled;
  std::vector<ptxline_guide_item_t> segment_ptxline_guide;
  if (sass_ptxline_guide != NULL)
    segment_ptxline_guide =
        filter_ptxline_guide_for_segment(segment, *sass_ptxline_guide);
  const bool use_sass_ptxline_guide =
      !is_tma_pipeline_segment && !segment_ptxline_guide.empty();
  const bool use_sass_guide =
      sass_guided && sass_guide != NULL && !sass_guide->lt_stream.empty() &&
      !sass_guide->guide_items.empty() && sass_guide_cursor != NULL &&
      !use_sass_ptxline_guide &&
      (contains_class(segment, inst_class_t::tensor) ||
       contains_class(segment, inst_class_t::ldmatrix));
  const bool has_relaxed_barrier = contains_barrier_inst(segment);
  if (use_sass_ptxline_guide) {
    scheduled = schedule_sass_ptxline_guided(segment, segment_ptxline_guide,
                                             &edge_count, &valid);
    if (!valid) {
      ptx_reorder_fatal(
          "SASS PTX-line guide failed to schedule a segment with %zu "
          "instructions and %zu guide anchors",
          segment.size(), segment_ptxline_guide.size());
    }
    ++stats.sass_guided_segments;
    stats.sass_guide_cursor += segment_ptxline_guide.size();
  } else if (use_sass_guide) {
    scheduled = schedule_sass_guided(segment, *sass_guide, guide_lookahead,
                                     sass_guide_cursor, &edge_count, &valid);
    if (valid)
      ++stats.sass_guided_segments;
    else
      ++stats.sass_guided_fallback_segments;
  }
  if (!use_sass_ptxline_guide && (!use_sass_guide || !valid) &&
      is_tma_pipeline_segment) {
    scheduled = segment;
    valid = true;
    edge_count = 0;
  } else if ((!use_sass_ptxline_guide && (!use_sass_guide || !valid)) &&
             has_relaxed_barrier) {
    scheduled = segment;
    valid = false;
    edge_count = 0;
  } else if (!use_sass_ptxline_guide && (!use_sass_guide || !valid)) {
    bool switch_valid = true;
    scheduled = schedule_switch(segment, timing_state, &candidate_timing,
                                &edge_count, &switch_valid);
    valid = switch_valid;
    timing_from_plain_schedule = valid;
  }
  stats.edges += edge_count;
  ++stats.segments;

  if (!valid) {
    ++stats.skipped_segments;
    scheduled = segment;
  }

  if (timing_from_plain_schedule) {
    timing_state = candidate_timing;
  } else {
    advance_timing_in_order(scheduled, timing_state);
  }

  for (unsigned i = 0; i < scheduled.size(); ++i) {
    const unsigned scheduled_original = scheduled[i].original_index;
    const unsigned slot_original = segment[i].original_index;
    const unsigned distance = scheduled_original > slot_original
                                  ? scheduled_original - slot_original
                                  : slot_original - scheduled_original;
    if (distance != 0) {
      ++stats.moved_slots;
      stats.moved_distance += distance;
      stats.max_moved_distance = std::max(stats.max_moved_distance, distance);
    }
    out.push_back(scheduled[i].inst);
  }
  segment.clear();
}

} // namespace

namespace flash_gpgpu_sim {

void run_ptx_reorder(function_info *func) {
  if (func == NULL || func->gpgpu_ctx == NULL ||
      !func->gpgpu_ctx->ptx_reorder_enabled)
    return;
  if (func->m_ptx_reorder_completed)
    return;

  std::list<ptx_instruction *> reordered;
  std::vector<sched_inst_t> segment;
  std::map<const ptx_instruction *, unsigned> original_indices;
  reorder_stats_t stats;
  scheduling_state_t timing_state;
  unsigned original_index = 0;
  const sass_function_guide_t *sass_guide = NULL;
  ptxline_guide_t sass_ptxline_guide_storage;
  const ptxline_guide_t *sass_ptxline_guide = NULL;
  unsigned sass_guide_cursor = 0;
  const int ready_slack = 0;
  const bool sass_ptxline_guided =
      func->gpgpu_ctx->ptx_reorder_sass_guided ||
      !func->gpgpu_ctx->ptx_reorder_sass_ptxline_file.empty();

  func->m_compiler_register_views.clear();
  func->m_compiler_register_packs.clear();
  fuse_compiler_predicate_not_guards(func->m_instructions);
  fuse_compiler_predicate_byte_extracts(func->m_instructions);
  fuse_compiler_packed_f32x2_literals(func->m_instructions);
  fuse_compiler_negated_multiply(func->m_instructions);
  fuse_compiler_shift_add_mad(func->m_instructions);
  const std::vector<compiler_view_candidate_t> compiler_views =
      analyze_compiler_register_views(func->m_instructions);
  std::set<ptx_instruction *> removed;
  for (unsigned i = 0; i < compiler_views.size(); ++i) {
    const compiler_view_candidate_t &view = compiler_views[i];
    bool installed = true;
    for (unsigned lane = 0; lane < 2; ++lane) {
      if (view.dest[lane] == NULL || view.source[lane] == NULL ||
          view.dest[lane] == view.source[lane] ||
          func->m_compiler_register_views.find(view.dest[lane]) !=
              func->m_compiler_register_views.end()) {
        installed = false;
        break;
      }
    }
    if (!installed)
      continue;

    for (unsigned lane = 0; lane < 2; ++lane) {
      func->m_compiler_register_views[view.dest[lane]] =
          std::make_pair(view.source[lane], view.roundtrip ? 0u : lane);
      symbol *destination = const_cast<symbol *>(view.dest[lane]);
      const unsigned view_arch_reg = destination->arch_reg_num();
      func->m_pre_view_register_ids.emplace(
          destination, std::make_pair(destination->reg_num(), view_arch_reg));
      destination->set_regno(view.source[lane]->reg_num(),
                             view.roundtrip ? view.source[lane]->arch_reg_num()
                                            : view_arch_reg);
    }
    removed.insert(view.unpack);
    if (view.pack != NULL)
      removed.insert(view.pack);
    if (view.roundtrip)
      ++stats.compiler_view_roundtrips;
  }

  stats.compiler_view_insts = removed.size();
  const std::vector<compiler_pack_candidate_t> compiler_packs =
      analyze_compiler_register_packs(func->m_instructions, removed);
  for (unsigned i = 0; i < compiler_packs.size(); ++i) {
    const compiler_pack_candidate_t &pack = compiler_packs[i];
    if (pack.dest == NULL || pack.low == NULL || pack.high == NULL ||
        pack.dest == pack.low || pack.dest == pack.high ||
        func->m_compiler_register_packs.find(pack.dest) !=
            func->m_compiler_register_packs.end())
      continue;
    func->m_compiler_register_packs[pack.dest] =
        std::make_pair(pack.low, pack.high);
    removed.insert(pack.pack);
    ++stats.compiler_pack_fusions;
  }

  for (std::list<ptx_instruction *>::iterator it = func->m_instructions.begin();
       it != func->m_instructions.end();) {
    if (removed.find(*it) != removed.end())
      it = func->m_instructions.erase(it);
    else
      ++it;
  }

  const std::vector<compiler_scalar_copy_candidate_t> scalar_copies =
      analyze_compiler_scalar_copies(func->m_instructions);
  std::set<ptx_instruction *> removed_scalar_copies;
  for (unsigned i = 0; i < scalar_copies.size(); ++i) {
    const compiler_scalar_copy_candidate_t &copy = scalar_copies[i];
    if (copy.move == NULL || copy.destination == NULL || copy.source == NULL ||
        copy.destination == copy.source ||
        func->m_compiler_register_views.find(copy.destination) !=
            func->m_compiler_register_views.end())
      continue;
    func->m_compiler_register_views[copy.destination] =
        std::make_pair(copy.source, 0u);
    symbol *destination = const_cast<symbol *>(copy.destination);
    func->m_pre_view_register_ids.emplace(
        destination,
        std::make_pair(destination->reg_num(), destination->arch_reg_num()));
    destination->set_regno(copy.source->reg_num(), copy.source->arch_reg_num());
    removed_scalar_copies.insert(copy.move);
  }
  for (std::list<ptx_instruction *>::iterator it = func->m_instructions.begin();
       it != func->m_instructions.end();) {
    if (removed_scalar_copies.find(*it) != removed_scalar_copies.end())
      it = func->m_instructions.erase(it);
    else
      ++it;
  }

  if (sass_ptxline_guided) {
    if (func->gpgpu_ctx->ptx_reorder_sass_ptxline_file.empty())
      ptx_reorder_fatal("PTX loader did not prepare a SASS PTX-line guide");
    const std::string primary_rules_file =
        find_unique_sass_primary_rules_file();
    const sass_primary_rules_t &rules =
        get_sass_primary_rules(primary_rules_file.c_str());
    if (!rules.ok) {
      ptx_reorder_fatal("failed to parse primary SASS hint rules '%s': %s",
                        primary_rules_file.c_str(), rules.error.c_str());
    }
    const sass_ptxline_file_t &guides = get_sass_ptxline_file(
        func->gpgpu_ctx->ptx_reorder_sass_ptxline_file.c_str());
    if (!guides.ok) {
      ptx_reorder_fatal("failed to parse SASS PTX-line guide '%s': %s",
                        func->gpgpu_ctx->ptx_reorder_sass_ptxline_file.c_str(),
                        guides.error.c_str());
    }
    bool ambiguous_local = false;
    const sass_ptxline_function_t *sass_func =
        select_sass_ptxline_function(guides, func->m_name, &ambiguous_local);
    if (sass_func == NULL && !ambiguous_local) {
      ptx_reorder_fatal(
          "auto full SASS guide '%s' has no .text section for function '%s'",
          func->gpgpu_ctx->ptx_reorder_sass_ptxline_file.c_str(),
          func->m_name.c_str());
    }
    if (sass_func != NULL) {
      sass_ptxline_guide_storage = build_sass_ptxline_guide(
          func->m_name, func->m_instructions, *sass_func, rules);
    }
    if (ambiguous_local) {
      // The guide is scheduling evidence, not a correctness input: with no
      // unique copy to trust, keep the conservative plain reorder for this
      // function instead of aborting the whole module load.
      printf("GPGPU-Sim PTX: SASS PTX-line guide function '%s': multiple "
             "local SASS copies differ; using plain reorder\n",
             func->m_name.c_str());
    } else if (sass_ptxline_guide_storage.items.empty()) {
      printf("GPGPU-Sim PTX: SASS PTX-line guide function '%s': no "
             "rule-covered anchors; using plain reorder\n",
             func->m_name.c_str());
    } else {
      sass_ptxline_guide = &sass_ptxline_guide_storage;
      stats.sass_guide_source = sass_ptxline_guide->source;
      const unsigned guide_head_limit = std::min<unsigned>(
          32, static_cast<unsigned>(sass_ptxline_guide->items.size()));
      stats.sass_guide_head =
          build_ptxline_guide_head(*sass_ptxline_guide, guide_head_limit);
      printf("GPGPU-Sim PTX: SASS PTX-line guide function '%s': "
             "anchors=%zu matched_lines=%u source=%s\n",
             func->m_name.c_str(), sass_ptxline_guide->items.size(),
             sass_ptxline_guide->matched_ptx_lines,
             sass_ptxline_guide->source.c_str());
    }
  }

  const ptx_instruction *previous_boundary = NULL;
  bool segment_has_ordered_anchor = false;
  bool segment_has_non_register_inst = false;
  for (std::list<ptx_instruction *>::iterator it = func->m_instructions.begin();
       it != func->m_instructions.end(); ++it, ++original_index) {
    ptx_instruction *inst = *it;
    original_indices[inst] = original_index;
    const bool guide_relaxed_ldmatrix = sass_ptxline_guide != NULL &&
                                        inst != NULL &&
                                        inst->get_opcode() == LDMATRIX_OP;
    // Crossing a side-effect anchor is enabled only when a compiler-order
    // guide covers this function. Plain reorder retains the conservative hard
    // boundaries used by workloads without architecture/toolchain evidence.
    const bool ordered_anchor = sass_ptxline_guide != NULL &&
                                is_ordered_register_transparent_anchor(inst);
    const inst_class_t cls = classify_inst(inst);
    const bool pure_register_inst = is_pure_register_class(cls);

    // An anchor may join only scalar-register work. This keeps tensor,
    // ldmatrix, memory, and unreviewed side effects under the original hard
    // boundary policy while allowing reviewed anchors and scalar work on both
    // sides to share one dependency graph.
    if (ordered_anchor && segment_has_non_register_inst) {
      flush_segment(segment, reordered, ready_slack, stats, timing_state,
                    previous_boundary, NULL, false, sass_guide, 1,
                    &sass_guide_cursor, sass_ptxline_guide);
      segment_has_ordered_anchor = false;
      segment_has_non_register_inst = false;
    } else if (!ordered_anchor && !pure_register_inst &&
               segment_has_ordered_anchor) {
      flush_segment(segment, reordered, ready_slack, stats, timing_state,
                    previous_boundary, NULL, false, sass_guide, 1,
                    &sass_guide_cursor, sass_ptxline_guide);
      segment_has_ordered_anchor = false;
      segment_has_non_register_inst = false;
    }

    if (is_segment_boundary(inst, guide_relaxed_ldmatrix) && !ordered_anchor) {
      const ptx_instruction *next_boundary = inst;
      if (inst != NULL && inst->is_label()) {
        std::list<ptx_instruction *>::iterator next = it;
        while (++next != func->m_instructions.end() && (*next)->is_label()) {
        }
        if (next != func->m_instructions.end())
          next_boundary = *next;
      }
      flush_segment(segment, reordered, ready_slack, stats, timing_state,
                    previous_boundary, next_boundary, false, sass_guide, 1,
                    &sass_guide_cursor, sass_ptxline_guide);
      reordered.push_back(inst);
      advance_boundary_timing(inst, timing_state);
      if (inst != NULL && !inst->is_label())
        previous_boundary = inst;
      segment_has_ordered_anchor = false;
      segment_has_non_register_inst = false;
      continue;
    }

    sched_inst_t sched_inst;
    sched_inst.inst = inst;
    sched_inst.original_index = original_index;
    sched_inst.cls = cls;
    collect_inst_regs(inst, sched_inst.uses, sched_inst.defs);
    canonicalize_compiler_view_regs(func, sched_inst.uses);
    canonicalize_compiler_view_regs(func, sched_inst.defs);
    segment.push_back(sched_inst);
    segment_has_ordered_anchor = segment_has_ordered_anchor || ordered_anchor;
    segment_has_non_register_inst = segment_has_non_register_inst ||
                                    (!ordered_anchor && !pure_register_inst);
  }
  flush_segment(segment, reordered, ready_slack, stats, timing_state,
                previous_boundary, NULL, false, sass_guide, 1,
                &sass_guide_cursor, sass_ptxline_guide);

  if (reordered.size() != func->m_instructions.size()) {
    ptx_reorder_fatal(
        "internal instruction permutation size mismatch for function '%s' "
        "(%zu vs %zu)",
        func->m_name.c_str(), reordered.size(), func->m_instructions.size());
  }

  func->m_instructions.swap(reordered);
  func->m_ptx_reorder_completed = true;

  dump_ptx_reorder_result(func->m_name, func->m_instructions, original_indices,
                          stats, ready_slack, k_ptx_reorder_dump_dir);

  const std::size_t guide_total =
      sass_ptxline_guide != NULL ? sass_ptxline_guide->items.size() : 0;
  printf("GPGPU-Sim PTX: reorder function '%s': mode=%s regions=%u "
         "segments=%u skipped=%u insts=%u moved_slots=%u "
         "moved_distance=%u max_moved_distance=%u max_segment=%u edges=%u "
         "compiler_view_insts=%u compiler_view_roundtrips=%u "
         "compiler_pack_fusions=%u plain_priority=ready_first slack=%d "
         "sass_guided=%u sass_guided_fallback=%u "
         "sass_cursor=%u/%zu\n",
         func->m_name.c_str(),
         sass_ptxline_guide != NULL ? "sass_ptxline" : "plain", stats.regions,
         stats.segments, stats.skipped_segments, stats.total_insts,
         stats.moved_slots, stats.moved_distance, stats.max_moved_distance,
         stats.max_segment, stats.edges, stats.compiler_view_insts,
         stats.compiler_view_roundtrips, stats.compiler_pack_fusions,
         ready_slack, stats.sass_guided_segments,
         stats.sass_guided_fallback_segments, stats.sass_guide_cursor,
         guide_total);
}

} // namespace flash_gpgpu_sim
