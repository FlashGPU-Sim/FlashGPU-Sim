// Copyright (c) 2009-2011, Tor M. Aamodt
// The University of British Columbia
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// Redistributions of source code must retain the above copyright notice, this
// list of conditions and the following disclaimer.
// Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution. Neither the name of
// The University of British Columbia nor the names of its contributors may be
// used to endorse or promote products derived from this software without
// specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#include "ptx_loader.h"
#include <dirent.h>
#include <cerrno>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <fstream>
#include <sstream>
#include <vector>
#include "../../libcuda/gpgpu_context.h"
#include "cuda-sim.h"
#include "ptx_ir.h"
#include "ptx_parser.h"

/// extern prototypes

extern int ptx_error(yyscan_t yyscanner, ptx_recognizer *recognizer,
                     const char *s);
extern int ptx_lex_init(yyscan_t *scanner);
extern void ptx_set_in(FILE *_in_str, yyscan_t yyscanner);
extern int ptx_parse(yyscan_t scanner, ptx_recognizer *recognizer);
extern int ptx_lex_destroy(yyscan_t scanner);
extern int ptx__scan_string(const char *, yyscan_t scanner);

extern std::map<unsigned, const char *> get_duplicate();

typedef void *yyscan_t;
extern int ptxinfo_lex_init(yyscan_t *scanner);
extern void ptxinfo_set_in(FILE *_in_str, yyscan_t yyscanner);
extern int ptxinfo_parse(yyscan_t scanner, ptxinfo_data *ptxinfo);
extern int ptxinfo_lex_destroy(yyscan_t scanner);

static bool g_save_embedded_ptx;
static int g_occupancy_sm_number;

static const char *ptxas_clean_env_prefix() {
  return "LD_PRELOAD= HEAPPROFILE= HEAPPROFILESIGNAL= HEAPCHECK= "
         "HEAP_PROFILE_TIME_INTERVAL= HEAP_PROFILE_INUSE_INTERVAL= "
         "HEAP_PROFILE_ALLOCATION_INTERVAL= HEAP_PROFILE_DEALLOCATION_INTERVAL= "
         "HEAP_PROFILE_MMAP= HEAP_PROFILE_MMAP_LOG= HEAP_PROFILE_ONLY_MMAP= "
         "HEAP_PROFILE_CLEANUP= CPUPROFILE= CPUPROFILESIGNAL= "
         "CPUPROFILE_REALTIME= CPUPROFILE_FREQUENCY= ";
}

static bool copy_ptxinfo_sidecar(const std::string &ptx_file,
                                 const std::string &dst_file) {
  std::vector<std::string> candidates;
  candidates.push_back(ptx_file + "info");
  candidates.push_back(ptx_file + ".ptxinfo");

  const std::string ptx_suffix = ".ptx";
  if (ptx_file.size() > ptx_suffix.size() &&
      ptx_file.compare(ptx_file.size() - ptx_suffix.size(),
                       ptx_suffix.size(), ptx_suffix) == 0) {
    const std::string no_ptx = ptx_file.substr(0, ptx_file.size() -
                                                        ptx_suffix.size());
    candidates.push_back(no_ptx + ".ptxinfo");

    // cuobjdump extracts fatbin PTX as <base>.<idx>.sm_<target>.ptx.
    // Triton traces keep a sidecar at <base>.ptxinfo.
    const size_t sm_pos = no_ptx.rfind(".sm_");
    if (sm_pos != std::string::npos && sm_pos > 0) {
      const size_t idx_pos = no_ptx.rfind('.', sm_pos - 1);
      if (idx_pos != std::string::npos) {
        candidates.push_back(no_ptx.substr(0, idx_pos) + ".ptxinfo");
      }
    }
  }

  for (const auto &candidate : candidates) {
    std::ifstream in(candidate, std::ios::binary);
    if (!in.good()) {
      continue;
    }
    std::ofstream out(dst_file, std::ios::binary);
    out << in.rdbuf();
    if (out.good()) {
      printf("GPGPU-Sim PTX: using ptxinfo sidecar %s\n",
             candidate.c_str());
      return true;
    }
  }
  return false;
}

bool ptxinfo_data::keep_intermediate_files() {
  return g_keep_intermediate_files;
}

void gpgpu_context::ptx_reg_options(option_parser_t opp) {
  option_parser_register(opp, "-save_embedded_ptx", OPT_BOOL,
                         &g_save_embedded_ptx,
                         "saves ptx files embedded in binary as <n>.ptx", "0");
  option_parser_register(opp, "-keep", OPT_BOOL,
                         &(ptxinfo->g_keep_intermediate_files),
                         "keep intermediate files created by GPGPU-Sim when "
                         "interfacing with external programs",
                         "0");
  option_parser_register(opp, "-gpgpu_ptx_save_converted_ptxplus", OPT_BOOL,
                         &(ptxinfo->m_ptx_save_converted_ptxplus),
                         "Saved converted ptxplus to a file", "0");
  option_parser_register(opp, "-gpgpu_occupancy_sm_number", OPT_INT32,
                         &g_occupancy_sm_number,
                         "The SM number to pass to ptxas when getting register "
                         "usage for computing GPU occupancy. "
                         "This parameter is required in the config.",
                         "0");
  option_parser_register(opp, "-gpgpu_ptx_register_allocator", OPT_BOOL,
                         &ptx_register_allocator_enabled,
                         "Enable conservative PTX virtual register aliasing.",
                         "0");
  option_parser_register(opp, "-gpgpu_ptx_register_allocator_stats", OPT_BOOL,
                         &ptx_register_allocator_stats,
                         "Print PTX virtual register allocator statistics.",
                         "0");
  option_parser_register(opp, "-gpgpu_ptx_reorder", OPT_BOOL,
                         &ptx_reorder_enabled,
                         "Enable conservative PTX instruction reordering.",
                         "0");
  option_parser_register(opp, "-gpgpu_ptx_reorder_sass_guided", OPT_BOOL,
                         &ptx_reorder_sass_guided,
                         "Generate SASS PTX-line anchors from each loaded PTX "
                         "to guide "
                         "PTX instruction reordering.",
                         "0");
}

void gpgpu_context::print_ptx_file(const char *p, unsigned source_num,
                                   const char *filename) {
  printf("\nGPGPU-Sim PTX: file _%u.ptx contents:\n\n", source_num);
  char *s = strdup(p);
  char *t = s;
  unsigned n = 1;
  while (*t != '\0') {
    char *u = t;
    while ((*u != '\n') && (*u != '\0')) u++;
    unsigned last = (*u == '\0');
    *u = '\0';
    const ptx_instruction *pI = ptx_parser->ptx_instruction_lookup(filename, n);
    char pc[64];
    if (pI && pI->get_PC())
      snprintf(pc, 64, "%4llu", pI->get_PC());
    else
      snprintf(pc, 64, "    ");
    printf("    _%u.ptx  %4u (pc=%s):  %s\n", source_num, n, pc, t);
    if (last) break;
    t = u + 1;
    n++;
  }
  free(s);
  fflush(stdout);
}

char *ptxinfo_data::gpgpu_ptx_sim_convert_ptx_and_sass_to_ptxplus(
    const std::string ptxfilename, const std::string elffilename,
    const std::string sassfilename) {
  printf("GPGPU-Sim PTX: converting EMBEDDED .ptx file to ptxplus \n");

  char fname_ptxplus[1024];
  snprintf(fname_ptxplus, sizeof(fname_ptxplus), "_ptxplus_XXXXXX");
  int fd4 = mkstemp(fname_ptxplus);
  close(fd4);

  // Run cuobjdump_to_ptxplus
  char commandline[2048];
  int result;
  snprintf(commandline, sizeof(commandline),
           "$GPGPUSIM_ROOT/build/$GPGPUSIM_CONFIG/cuobjdump_to_ptxplus/"
           "cuobjdump_to_ptxplus %s %s %s %s",
           ptxfilename.c_str(), sassfilename.c_str(), elffilename.c_str(),
           fname_ptxplus);
  fflush(stdout);
  printf("GPGPU-Sim PTX: calling cuobjdump_to_ptxplus\ncommandline: %s\n",
         commandline);
  result = system(commandline);
  if (result) {
    fprintf(stderr, "GPGPU-Sim PTX: ERROR ** could not execute %s\n",
            commandline);
    exit(1);
  }

  // Get ptxplus from file
  std::ifstream fileStream(fname_ptxplus, std::ios::in);
  std::string text, line;
  while (getline(fileStream, line)) {
    text += (line + "\n");
  }
  fileStream.close();

  char *ptxplus_str = new char[strlen(text.c_str()) + 1];
  strcpy(ptxplus_str, text.c_str());

  if (!m_ptx_save_converted_ptxplus) {
    char rm_commandline[2048];

    snprintf(rm_commandline, sizeof(rm_commandline), "rm -f %s", fname_ptxplus);

    printf("GPGPU-Sim PTX: removing temporary files using \"%s\"\n",
           rm_commandline);
    int rm_result = system(rm_commandline);
    if (rm_result != 0) {
      fprintf(stderr,
              "GPGPU-Sim PTX: ERROR ** while removing temporary files %d\n",
              rm_result);
      exit(1);
    }
  }
  printf("GPGPU-Sim PTX: DONE converting EMBEDDED .ptx file to ptxplus \n");

  return ptxplus_str;
}

namespace {
std::string quote_guide_argument(const std::string &text) {
  std::string out = "'";
  for (char c : text) out += c == '\'' ? "'\\''" : std::string(1, c);
  return out + "'";
}

// Both file-backed modules (including fatbins) and in-memory PTX come here
// before parsing can assemble/reorder any function. Never reuse another
// module's guide: line numbers alone do not identify a PTX module.
std::string prepare_sass_ptxline_guide(gpgpu_context *ctx, const char *source,
                               const char *filename) {
  ctx->ptx_reorder_sass_ptxline_file.clear();
  if (!ctx->ptx_reorder_enabled) {
    if (ctx->ptx_reorder_sass_guided) {
      fprintf(stderr, "GPGPU-Sim PTX: -gpgpu_ptx_reorder_sass_guided "
                      "requires -gpgpu_ptx_reorder\n");
      abort();
    }
    return "";
  }
  const char *override_path = getenv("GPGPUSIM_SASS_PTXLINE_GUIDE");
  if (override_path && override_path[0]) {
    ctx->ptx_reorder_sass_ptxline_file = override_path;
    return "";
  }
  if (!ctx->ptx_reorder_sass_guided) return "";

  const char *root = getenv("GPGPUSIM_ROOT");
  const char *cuda = getenv("PTXAS_CUDA_INSTALL_PATH");
  if (!cuda || !cuda[0]) cuda = getenv("CUDA_INSTALL_PATH");
  if (!root || !root[0] || !cuda || !cuda[0]) {
    fprintf(stderr, "GPGPU-Sim PTX: guide generation requires GPGPUSIM_ROOT "
                    "and PTXAS_CUDA_INSTALL_PATH or CUDA_INSTALL_PATH\n");
    abort();
  }
  if (mkdir("sass_ptxline", 0775) != 0 && errno != EEXIST) {
    perror("GPGPU-Sim PTX: cannot create sass_ptxline");
    abort();
  }
  char directory[] = "sass_ptxline/module-XXXXXX";
  if (!mkdtemp(directory)) {
    perror("GPGPU-Sim PTX: cannot create guide directory");
    abort();
  }
  const std::string prefix = std::string(directory) + "/guide";
  std::string input = filename ? filename : "";
  if (source) {
    input = std::string(directory) + "/input.ptx";
    std::ofstream out(input);
    out << source;
    out.close();
    if (!out) {
      fprintf(stderr, "GPGPU-Sim PTX: cannot write guide input %s\n", input.c_str());
      abort();
    }
  }
  const std::string command = std::string(ptxas_clean_env_prefix()) +
      "python3 " + quote_guide_argument(std::string(root) +
          "/scripts/generate_sass_ptxline_guide.py") + " " +
      quote_guide_argument(input) + " " + quote_guide_argument(prefix) +
      " --ptxas " + quote_guide_argument(std::string(cuda) + "/bin/ptxas") +
      " --nvdisasm " + quote_guide_argument(std::string(cuda) + "/bin/nvdisasm");
  const int guide_status = system(command.c_str());
  if (guide_status != -1 && WIFEXITED(guide_status) &&
      WEXITSTATUS(guide_status) == 3) {
    printf("GPGPU-Sim PTX: no function-body instructions in %s; "
           "skipping SASS guide generation\n",
           input.c_str());
    return "";
  }
  if (guide_status != 0) {
    fprintf(stderr, "GPGPU-Sim PTX: SASS guide generation failed for %s\n",
            input.c_str());
    abort();
  }
  ctx->ptx_reorder_sass_ptxline_file = prefix + ".sass";
  return prefix + ".input.ptx";
}
}  // namespace

symbol_table *gpgpu_context::gpgpu_ptx_sim_load_ptx_from_string(
    const char *p, unsigned source_num) {
  const std::string normalized = prepare_sass_ptxline_guide(this, p, nullptr);
  if (!normalized.empty()) return init_parser(normalized.c_str());
  char buf[1024];
  snprintf(buf, 1024, "_%u.ptx", source_num);
  if (g_save_embedded_ptx) {
    FILE *fp = fopen(buf, "w");
    fprintf(fp, "%s", p);
    fclose(fp);
  }
  symbol_table *symtab = init_parser(buf, false);
  ptx_lex_init(&(ptx_parser->scanner));
  ptx__scan_string(p, ptx_parser->scanner);
  int errors = ptx_parse(ptx_parser->scanner, ptx_parser);
  ptx_lex_destroy(ptx_parser->scanner);
  if (errors || ptx_parser->g_error_detected) {
    char fname[1024];
    snprintf(fname, 1024, "_ptx_errors_XXXXXX");
    int fd = mkstemp(fname);
    close(fd);
    fprintf(
        stderr,
        "GPGPU-Sim PTX: parser error detected, exiting... but first extracting "
        ".ptx to \"%s\"\n",
        fname);
    FILE *ptxfile = fopen(fname, "w");
    fprintf(ptxfile, "%s", p);
    fclose(ptxfile);
    abort();
    exit(40);
  }
  if (g_debug_execution >= 100) print_ptx_file(p, source_num, buf);

  printf("GPGPU-Sim PTX: finished parsing EMBEDDED .ptx file %s\n", buf);
  return symtab;
}

symbol_table *gpgpu_context::gpgpu_ptx_sim_load_ptx_from_filename(
    const char *filename) {
  const std::string normalized =
      prepare_sass_ptxline_guide(this, nullptr, filename);
  symbol_table *symtab =
      init_parser(normalized.empty() ? filename : normalized.c_str());
  printf("GPGPU-Sim PTX: finished parsing EMBEDDED .ptx file %s\n", filename);
  return symtab;
}

symbol_table *gpgpu_context::gpgpu_ptx_sim_load_ptx_from_filename_isolated(
    const char *filename) {
  if (g_global_allfiles_symbol_table == NULL) {
    g_global_allfiles_symbol_table =
        new symbol_table("global_allfiles", 0, NULL, this);
  }
  ptx_parser->g_global_symbol_table = ptx_parser->g_current_symbol_table =
      new symbol_table(filename, 0, g_global_allfiles_symbol_table, this);
  return gpgpu_ptx_sim_load_ptx_from_filename(filename);
}

void fix_duplicate_errors(char fname2[1024]) {
  char tempfile[1024] = "_temp_ptx";
  char commandline[1024];

  // change the name of the ptx file to _temp_ptx
  snprintf(commandline, 1024, "mv %s %s", fname2, tempfile);
  printf("Running: %s\n", commandline);
  int result = system(commandline);
  if (result != 0) {
    fprintf(stderr,
            "GPGPU-Sim PTX: ERROR ** while changing filename from %s to %s",
            fname2, tempfile);
    exit(1);
  }

  // store all of the ptx into a char array
  FILE *ptxsource = fopen(tempfile, "r");
  fseek(ptxsource, 0, SEEK_END);
  long filesize = ftell(ptxsource);
  rewind(ptxsource);
  char *ptxdata = (char *)malloc((filesize + 1) * sizeof(char));
  // Fail if we do not read the file
  assert(fread(ptxdata, filesize, 1, ptxsource) == 1);
  fclose(ptxsource);

  FILE *ptxdest = fopen(fname2, "w");
  std::map<unsigned, const char *> duplicate = get_duplicate();
  unsigned offset;
  unsigned oldlinenum = 1;
  unsigned linenum;
  char *startptr = ptxdata;
  char *funcptr = NULL;
  char *tempptr = ptxdata - 1;
  char *lineptr = ptxdata - 1;

  // recreate the ptx file without duplications
  for (std::map<unsigned, const char *>::iterator iter = duplicate.begin();
       iter != duplicate.end(); iter++) {
    // find the line of the next error
    linenum = iter->first;
    for (int i = oldlinenum; i < linenum; i++) {
      lineptr = strchr(lineptr + 1, '\n');
    }

    // find the end of the current section to be copied over
    // then find the start of the next section that will be copied
    if (strcmp("function", iter->second) == 0) {
      // get location of most recent .func
      while (tempptr < lineptr && tempptr != NULL) {
        funcptr = tempptr;
        tempptr = strstr(funcptr + 1, ".func");
      }

      // get the start of the previous line
      offset = 0;
      while (*(funcptr - offset) != '\n') offset++;

      fwrite(startptr, sizeof(char), funcptr - offset + 1 - startptr, ptxdest);

      // find next location of startptr
      if (*(lineptr + 3) == ';') {
        // for function definitions
        startptr = lineptr + 5;
      } else if (*(lineptr + 3) == '{') {
        // for functions enclosed with curly brackets
        offset = 5;
        unsigned bracket = 1;
        while (bracket != 0) {
          if (*(lineptr + offset) == '{')
            bracket++;
          else if (*(lineptr + offset) == '}')
            bracket--;
          offset++;
        }
        startptr = lineptr + offset + 1;
      } else {
        printf("GPGPU-Sim PTX: ERROR ** Unrecognized function format\n");
        abort();
      }
    } else if (strcmp("variable", iter->second) == 0) {
      fwrite(startptr, sizeof(char), (int)(lineptr + 1 - startptr), ptxdest);

      // find next location of startptr
      offset = 1;
      while (*(lineptr + offset) != '\n') offset++;
      startptr = lineptr + offset + 1;
    } else {
      printf("GPGPU-Sim PTX: ERROR ** Unsupported duplicate type: %s\n",
             iter->second);
    }

    oldlinenum = linenum;
  }
  // copy over the rest of the file
  fwrite(startptr, sizeof(char), ptxdata + filesize - startptr, ptxdest);

  // cleanup
  free(ptxdata);
  fclose(ptxdest);
  snprintf(commandline, 1024, "rm -f %s", tempfile);
  printf("Running: %s\n", commandline);
  result = system(commandline);
  if (result != 0) {
    fprintf(stderr, "GPGPU-Sim PTX: ERROR ** while deleting %s", tempfile);
    exit(1);
  }
}

// we need the application name here too.
char *get_app_binary_name() {
  char exe_path[1025];
  char *self_exe_path = NULL;
#ifdef __APPLE__
  // AMRUTH:  get apple device and check the result.
  printf("WARNING: not tested for Apple-mac devices \n");
  abort();
#else
  std::stringstream exec_link;
  exec_link << "/proc/self/exe";
  ssize_t path_length = readlink(exec_link.str().c_str(), exe_path, 1024);
  assert(path_length != -1);
  exe_path[path_length] = '\0';

  char *token = strtok(exe_path, "/");
  while (token != NULL) {
    self_exe_path = token;
    token = strtok(NULL, "/");
  }
#endif
  self_exe_path = strtok(self_exe_path, ".");
  printf("self exe links to: %s\n", self_exe_path);
  return self_exe_path;
}

void gpgpu_context::gpgpu_ptx_info_load_from_filename(const char *filename,
                                                      const char *arch_str) {
  std::string ptxas_filename(std::string(filename) + "as");
  char buff[4096], extra_flags[1024];
  extra_flags[0] = 0;
  if (!device_runtime->g_cdp_enabled)
    snprintf(extra_flags, 1024, "--gpu-name=%s", arch_str);
  else
    snprintf(extra_flags, 1024, "--compile-only --gpu-name=%s", arch_str);
  snprintf(
      buff, sizeof(buff),
      "%s${PTXAS_CUDA_INSTALL_PATH:-$CUDA_INSTALL_PATH}/bin/ptxas %s -v %s --output-file  /dev/null 2> %s",
      ptxas_clean_env_prefix(), extra_flags, filename, ptxas_filename.c_str());
  int result = system(buff);
  if (result != 0) {
    if (!copy_ptxinfo_sidecar(filename, ptxas_filename)) {
      printf("GPGPU-Sim PTX: WARNING ** ptxas ptxinfo failed for %s (status %d); "
             "skipping register-usage info for this module\n",
             filename, result);
      return;
    }
  }

  FILE *ptxinfo_in;
  ptxinfo->g_ptxinfo_filename = strdup(ptxas_filename.c_str());
  ptxinfo_in = fopen(ptxinfo->g_ptxinfo_filename, "r");
  ptxinfo_lex_init(&(ptxinfo->scanner));
  ptxinfo_set_in(ptxinfo_in, ptxinfo->scanner);
  ptxinfo_parse(ptxinfo->scanner, ptxinfo);
  ptxinfo_lex_destroy(ptxinfo->scanner);
  fclose(ptxinfo_in);
}

void gpgpu_context::gpgpu_ptxinfo_load_from_string(const char *p_for_info,
                                                   unsigned source_num,
                                                   unsigned sm_version,
                                                   int no_of_ptx) {
  // do ptxas for individual files instead of one big embedded ptx. This
  // prevents the duplicate defs and declarations.
  char ptx_file[1000];
  char *name = get_app_binary_name();
  char commandline[4096], fname[1024], fname2[1024],
      final_tempfile_ptxinfo[1024], tempfile_ptxinfo[1030];
  for (int index = 1; index <= no_of_ptx; index++) {
    snprintf(ptx_file, 1000, "%s.%d.sm_%u.ptx", name, index, sm_version);
    snprintf(fname, 1024, "_ptx_XXXXXX");
    int fd = mkstemp(fname);
    close(fd);

    printf("GPGPU-Sim PTX: extracting embedded .ptx to temporary file \"%s\"\n",
           fname);
    snprintf(commandline, 4096, "cat %s > %s", ptx_file, fname);
    if (system(commandline) != 0) {
      printf("ERROR: %s command failed\n", commandline);
      exit(0);
    }

    snprintf(fname2, 1024, "_ptx2_XXXXXX");
    fd = mkstemp(fname2);
    close(fd);
    char commandline2[4096];
    snprintf(commandline2, 4096,
             "cat %s | sed 's/.version 1.5/.version 1.4/' | sed 's/, "
             "texmode_independent//' | sed 's/\\(\\.extern \\.const\\[1\\] .b8 "
             "\\w\\+\\)\\[\\]/\\1\\[1\\]/' | sed "
             "'s/const\\[.\\]/const\\[0\\]/g' > %s",
             fname, fname2);
    printf("Running: %s\n", commandline2);
    int result = system(commandline2);
    if (result != 0) {
      printf("GPGPU-Sim PTX: ERROR ** while loading PTX (a) %d\n", result);
      printf(
          "               Ensure you have write access to simulation "
          "directory\n");
      printf("               and have \'cat\' and \'sed\' in your path.\n");
      exit(1);
    }

    snprintf(tempfile_ptxinfo, sizeof(tempfile_ptxinfo), "%sinfo", fname);
    char extra_flags[1024];
    extra_flags[0] = 0;

#if CUDART_VERSION >= 3000
    if (g_occupancy_sm_number == 0) {
      fprintf(
          stderr,
          "gpgpusim.config must specify the sm version for the GPU that you "
          "use to compute occupancy \"-gpgpu_occupancy_sm_number XX\".\n"
          "The register file size is specifically tied to the sm version used "
          "to querry ptxas for register usage.\n"
          "A register size/SM mismatch may result in occupancy differences.");
      exit(1);
    }
    if (!device_runtime->g_cdp_enabled)
      snprintf(extra_flags, sizeof(extra_flags), "--gpu-name=sm_%u", g_occupancy_sm_number);
    else
      snprintf(extra_flags, sizeof(extra_flags), "--compile-only --gpu-name=sm_%u",
               g_occupancy_sm_number);
#endif

    snprintf(commandline, sizeof(commandline),
             "%s${PTXAS_CUDA_INSTALL_PATH:-$CUDA_INSTALL_PATH}/bin/ptxas %s -v %s --output-file  "
             "/dev/null 2> %s",
             ptxas_clean_env_prefix(), extra_flags, fname2, tempfile_ptxinfo);
    printf("GPGPU-Sim PTX: generating ptxinfo using \"%s\"\n", commandline);
    result = system(commandline);
    if (result != 0) {
      if (copy_ptxinfo_sidecar(ptx_file, tempfile_ptxinfo)) {
        result = 0;
      }
    }
    if (result != 0) {
      // 65280 = duplicate errors
      if (result == 65280) {
        FILE *ptxinfo_in;
        ptxinfo_in = fopen(tempfile_ptxinfo, "r");
        ptxinfo->g_ptxinfo_filename = tempfile_ptxinfo;
        ptxinfo_lex_init(&(ptxinfo->scanner));
        ptxinfo_set_in(ptxinfo_in, ptxinfo->scanner);
        ptxinfo_parse(ptxinfo->scanner, ptxinfo);
        ptxinfo_lex_destroy(ptxinfo->scanner);
        fclose(ptxinfo_in);

        fix_duplicate_errors(fname2);
        snprintf(commandline, sizeof(commandline),
                 "%s${PTXAS_CUDA_INSTALL_PATH:-$CUDA_INSTALL_PATH}/bin/ptxas %s -v %s --output-file  "
                 "/dev/null 2> %s",
                 ptxas_clean_env_prefix(), extra_flags, fname2, tempfile_ptxinfo);
        printf("GPGPU-Sim PTX: regenerating ptxinfo using \"%s\"\n",
               commandline);
        result = system(commandline);
      }
      if (result != 0) {
        printf("GPGPU-Sim PTX: ERROR ** while loading PTX (b) %d\n", result);
        printf("               Ensure ptxas is in your path.\n");
        exit(1);
      }
    }
  }

  // TODO: duplicate code! move it into a function so that it can be reused!
  if (no_of_ptx == 0) {
    // For CDP, we dump everything. So no_of_ptx will be 0.
    snprintf(fname, 1024, "_ptx_XXXXXX");
    int fd = mkstemp(fname);
    close(fd);

    printf("GPGPU-Sim PTX: extracting embedded .ptx to temporary file \"%s\"\n",
           fname);
    FILE *ptxfile = fopen(fname, "w");
    fprintf(ptxfile, "%s", p_for_info);
    fclose(ptxfile);

    snprintf(fname2, 1024, "_ptx2_XXXXXX");
    fd = mkstemp(fname2);
    close(fd);
    char commandline2[4096];
    snprintf(commandline2, 4096,
             "cat %s | sed 's/.version 1.5/.version 1.4/' | sed 's/, "
             "texmode_independent//' | sed 's/\\(\\.extern \\.const\\[1\\] .b8 "
             "\\w\\+\\)\\[\\]/\\1\\[1\\]/' | sed "
             "'s/const\\[.\\]/const\\[0\\]/g' > %s",
             fname, fname2);
    printf("Running: %s\n", commandline2);
    int result = system(commandline2);
    if (result != 0) {
      printf("GPGPU-Sim PTX: ERROR ** while loading PTX (a) %d\n", result);
      printf(
          "               Ensure you have write access to simulation "
          "directory\n");
      printf("               and have \'cat\' and \'sed\' in your path.\n");
      exit(1);
    }
    // char tempfile_ptxinfo[1024];
    snprintf(tempfile_ptxinfo, sizeof(tempfile_ptxinfo), "%sinfo", fname);
    char extra_flags[1024];
    extra_flags[0] = 0;

#if CUDART_VERSION >= 3000
    if (sm_version == 0) sm_version = 20;
    if (!device_runtime->g_cdp_enabled)
      snprintf(extra_flags, sizeof(extra_flags), "--gpu-name=sm_%u", sm_version);
    else
      snprintf(extra_flags, sizeof(extra_flags), "--compile-only --gpu-name=sm_%u",
               sm_version);
#endif

    snprintf(
        commandline, sizeof(commandline),
        "%s${PTXAS_CUDA_INSTALL_PATH:-$CUDA_INSTALL_PATH}/bin/ptxas %s -v %s --output-file  /dev/null 2> %s",
        ptxas_clean_env_prefix(), extra_flags, fname2, tempfile_ptxinfo);
    printf("GPGPU-Sim PTX: generating ptxinfo using \"%s\"\n", commandline);
    fflush(stdout);
    result = system(commandline);
    if (result != 0) {
      if (!copy_ptxinfo_sidecar(fname2, tempfile_ptxinfo)) {
        printf("GPGPU-Sim PTX: ERROR ** while loading PTX (b) %d\n", result);
        printf("               Ensure ptxas is in your path.\n");
        exit(1);
      }
    }
  }

  // Now that we got resource usage per kernel in a ptx file, we dump all into
  // one file and pass it to rest of the code as usual.
  if (no_of_ptx > 0) {
    char commandline3[4096];
    snprintf(final_tempfile_ptxinfo, 1024, "f_tempfile_ptx");
    snprintf(commandline3, 4096, "cat *info > %s", final_tempfile_ptxinfo);
    if (system(commandline3) != 0) {
      printf("ERROR: Either we dont have info files or cat is not working \n");
      printf("ERROR: %s command failed\n", commandline3);
      exit(1);
    }
  }

  if (no_of_ptx > 0)
    ptxinfo->g_ptxinfo_filename = final_tempfile_ptxinfo;
  else
    ptxinfo->g_ptxinfo_filename = tempfile_ptxinfo;
  FILE *ptxinfo_in;
  ptxinfo_in = fopen(ptxinfo->g_ptxinfo_filename, "r");

  ptxinfo_lex_init(&(ptxinfo->scanner));
  ptxinfo_set_in(ptxinfo_in, ptxinfo->scanner);
  ptxinfo_parse(ptxinfo->scanner, ptxinfo);
  ptxinfo_lex_destroy(ptxinfo->scanner);
  fclose(ptxinfo_in);

  snprintf(commandline, sizeof(commandline), "rm -f *info");
  if (system(commandline) != 0) {
    printf("GPGPU-Sim PTX: ERROR ** while removing temporary info files\n");
    exit(1);
  }
  if (!g_save_embedded_ptx) {
    if (no_of_ptx > 0)
      snprintf(commandline, sizeof(commandline), "rm -f %s %s %s", fname, fname2,
               final_tempfile_ptxinfo);
    else
      snprintf(commandline, sizeof(commandline), "rm -f %s %s %s", fname, fname2,
               tempfile_ptxinfo);
    printf("GPGPU-Sim PTX: removing ptxinfo using \"%s\"\n", commandline);
    if (system(commandline) != 0) {
      printf("GPGPU-Sim PTX: ERROR ** while removing temporary files\n");
      exit(1);
    }
  }
}
