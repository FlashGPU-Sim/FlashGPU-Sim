/*
Copyright (c) 2009-2021, Tor M. Aamodt, Vijay Kandiah, Nikos Hardavellas, 
Mahmoud Khairy, Junrui Pan, Timothy G. Rogers
The University of British Columbia, Northwestern University, Purdue University
All rights reserved.
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer;
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution;
3. Neither the names of The University of British Columbia, Northwestern 
   University nor the names of their contributors may be used to
   endorse or promote products derived from this software without specific
   prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
*/


%option nounput
%option noyywrap
%option yylineno
%option prefix="ptx_"

%option bison-bridge
%option reentrant

%{
#include "opcodes.h"
#include "ptx_parser.h"
#include "ptx.tab.h"
#include <cstdlib>
#include <cerrno>
#include <limits>
#include <string.h>
#include "../../libcuda/gpgpu_context.h"

#define LINEBUF_SIZE (4*1024)
#define TC recognizer->col+=strlen(yytext);
#define YY_DECL int ptx_lex \
	       (YYSTYPE * yylval_param , yyscan_t yyscanner, ptx_recognizer* recognizer)
int ptx_error( yyscan_t yyscanner, ptx_recognizer* recognizer, const char *s );

// YYSTYPE keeps a signed carrier, but PTX immediates may use all 64 bits.
// Negation is modulo 2^64, never a host signed-overflow operation. Constant
// expressions are not evaluated here; instruction type determines conversion.
static long long parse_integer_literal(const char *text, int base) {
  const bool negative = text[0] == '-';
  const char *digits = text + (negative ? 1 : 0);
  if (base == 2) digits += 2;  // strtoull need not understand the 0b prefix.
  errno = 0;
  char *end = nullptr;
  unsigned long long bits = strtoull(digits, &end, base);
  if (errno == ERANGE || end == digits ||
      (*end != '\0' && !(end[0] == 'U' && end[1] == '\0'))) {
    fprintf(stderr, "GPGPU-Sim: integer literal out of range: %s\n", text);
    abort();
  }
  if (negative) bits = 0ULL - bits;
  static_assert(std::numeric_limits<unsigned long long>::digits == 64,
                "PTX requires 64-bit integer literals");
  long long result;
  memcpy(&result, &bits, sizeof(result));
  return result;
}

static int parse_wgmma_shape_option(const char *text) {
  int n = 0;
  int k = 0;
  if (sscanf(text, ".m64n%dk%d", &n, &k) != 2) {
    printf("GPGPU-Sim: ERROR ** malformed WGMMA shape '%s'\n", text);
    abort();
  }
  if (n < 8 || n > 256 || (n % 8) != 0 ||
      !(k == 8 || k == 16 || k == 32 || k == 64 || k == 256)) {
    printf("GPGPU-Sim: ERROR ** unsupported WGMMA shape '%s'\n", text);
    abort();
  }
  return make_wgmma_shape_option(n, k);
}
%}

%s IN_STRING
%s IN_COMMENT
%x IN_FUNC_DECL
%x NOT_OPCODE
%x IN_DEBUG_SECTION
%%

abs	TC; yylval->int_value = ABS_OP; return OPCODE;
add	TC; yylval->int_value = ADD_OP; return OPCODE;
addp	TC; yylval->int_value = ADDP_OP; return OPCODE;
addc    TC; yylval->int_value = ADDC_OP; return OPCODE;
and	TC; yylval->int_value = AND_OP; return OPCODE;
andn	TC; yylval->int_value = ANDN_OP; return OPCODE;
atom	TC; yylval->int_value = ATOM_OP; return OPCODE;
bar.warp 	TC; yylval->int_value = NOP_OP; return OPCODE;
bar 	TC; yylval->int_value = BAR_OP; return OPCODE;
barrier	TC; yylval->int_value = BAR_OP; return OPCODE;
mbarrier 	TC; yylval->int_value = MBAR_OP; return OPCODE;
cp\.reduce\.async\.bulk TC; yylval->int_value = TMA_OP; return OPCODE;
cp\.async\.bulk\.prefetch TC; yylval->int_value = TMA_PREFETCH_OP; return OPCODE;
cp\.async\.bulk TC; yylval->int_value = TMA_OP; return OPCODE;
cp\.async\.mbarrier\.arrive TC; yylval->int_value = CP_ASYNC_MBARRIER_ARRIVE_OP; return OPCODE;
cp\.async\.commit_group TC; yylval->int_value = CP_ASYNC_COMMIT_OP; return OPCODE;
cp\.async\.wait_all TC; yylval->int_value = CP_ASYNC_WAIT_OP; return OPCODE;
cp\.async 		TC; yylval->int_value = CP_ASYNC_OP; return OPCODE;
bfe     TC; yylval->int_value = BFE_OP; return OPCODE;
bfi     TC; yylval->int_value = BFI_OP; return OPCODE;
bfind   TC; yylval->int_value = BFIND_OP; return OPCODE;
bra     TC; yylval->int_value = BRA_OP; return OPCODE;
brx     TC; yylval->int_value = BRX_OP; return OPCODE;
brev    TC; yylval->int_value = BREV_OP; return OPCODE;
brkpt   TC; yylval->int_value = BRKPT_OP; return OPCODE;

wmma	TC; yylval->int_value = MMA_OP; return OPCODE;
wmma\.load	TC; yylval->int_value = MMA_LD_OP; return OPCODE;
wmma\.store 	TC; yylval->int_value = MMA_ST_OP; return OPCODE;

mma\.sync\.aligned	TC; yylval->int_value = TENSOR_MMA_OP; return OPCODE;
mma\.sync	TC; yylval->int_value = TENSOR_MMA_OP; return OPCODE;
wgmma\.mma_async\.sp	TC; yylval->int_value = WGMMA_MMA_ASYNC_SP_OP; return OPCODE;
wgmma\.mma_async	TC; yylval->int_value = WGMMA_MMA_ASYNC_OP; return OPCODE;
wgmma\.fence	TC; yylval->int_value = WGMMA_FENCE_OP; return OPCODE;
wgmma\.commit_group	TC; yylval->int_value = WGMMA_COMMIT_GROUP_OP; return OPCODE;
wgmma\.wait_group	TC; yylval->int_value = WGMMA_WAIT_GROUP_OP; return OPCODE;

call	TC; BEGIN(NOT_OPCODE); yylval->int_value = CALL_OP; return OPCODE; // blocking opcode token in case the callee has the same name as an opcode
callp   TC; BEGIN(NOT_OPCODE); yylval->int_value = CALLP_OP; return OPCODE;
clz	TC; yylval->int_value = CLZ_OP; return OPCODE;
cnot	TC; yylval->int_value = CNOT_OP; return OPCODE;
cos	TC; yylval->int_value = COS_OP; return OPCODE;
cvt	TC; yylval->int_value = CVT_OP; return OPCODE;
cvta	TC; yylval->int_value = CVTA_OP; return OPCODE;
div	TC; yylval->int_value = DIV_OP; return OPCODE;
dp4a	TC; yylval->int_value = DP4A_OP; return OPCODE;
ex2	TC; yylval->int_value = EX2_OP; return OPCODE;
exit	TC; yylval->int_value = EXIT_OP; return OPCODE;
fma     TC; yylval->int_value = FMA_OP; return OPCODE;
isspacep TC; yylval->int_value = ISSPACEP_OP; return OPCODE;
ld      TC; yylval->int_value = LD_OP; return OPCODE;
ld.volatile TC; yylval->int_value = LD_OP; return OPCODE;
ldu     TC; yylval->int_value = LDU_OP; return OPCODE;
lg2	TC; yylval->int_value = LG2_OP; return OPCODE;
griddepcontrol TC; yylval->int_value = GRIDDEPCONTROL_OP; return OPCODE;
mad24   TC; yylval->int_value = MAD24_OP; return OPCODE;
mad     TC; yylval->int_value = MAD_OP; return OPCODE;
madc	TC; yylval->int_value = MADC_OP; return OPCODE;
madp	TC; yylval->int_value = MADP_OP; return OPCODE;
mapa	TC; yylval->int_value = MAPA_OP; return OPCODE;
getctarank TC; yylval->int_value = GETCTARANK_OP; return OPCODE;
max     TC; yylval->int_value = MAX_OP; return OPCODE;
membar  TC; yylval->int_value = MEMBAR_OP; return OPCODE;
min     TC; yylval->int_value = MIN_OP; return OPCODE;
mov     TC; yylval->int_value = MOV_OP; return OPCODE;
mul24   TC; yylval->int_value = MUL24_OP; return OPCODE;
mul     TC; yylval->int_value = MUL_OP; return OPCODE;
neg     TC; yylval->int_value = NEG_OP; return OPCODE;
nandn   TC; yylval->int_value = NANDN_OP; return OPCODE;
norn    TC; yylval->int_value = NORN_OP; return OPCODE;
not     TC; yylval->int_value = NOT_OP; return OPCODE;
or      TC; yylval->int_value = OR_OP; return OPCODE;
orn     TC; yylval->int_value = ORN_OP; return OPCODE;
pmevent TC; yylval->int_value = PMEVENT_OP; return OPCODE;
popc    TC; yylval->int_value = POPC_OP; return OPCODE;
prefetch TC; yylval->int_value = PREFETCH_OP; return OPCODE;
prefetchu TC; yylval->int_value = PREFETCHU_OP; return OPCODE;
prmt    TC; yylval->int_value = PRMT_OP; return OPCODE;
rcp	TC; yylval->int_value = RCP_OP; return OPCODE;
red     TC; yylval->int_value = RED_OP; return OPCODE;
rem	TC; yylval->int_value = REM_OP; return OPCODE;
ret	TC; yylval->int_value = RET_OP; return OPCODE;
retp     TC; yylval->int_value = RETP_OP; return OPCODE;
rsqrt	TC; yylval->int_value = RSQRT_OP; return OPCODE;
sad     TC; yylval->int_value = SAD_OP; return OPCODE;
selp	TC; yylval->int_value = SELP_OP; return OPCODE;
setp    TC; yylval->int_value = SETP_OP; return OPCODE;
set	TC; yylval->int_value = SET_OP; return OPCODE;
setmaxnreg	TC; yylval->int_value = SETMAXNREG_OP; return OPCODE;
shfl	TC; yylval->int_value = SHFL_OP; return OPCODE;
shf	TC; yylval->int_value = SHF_OP; return OPCODE;
shl     TC; yylval->int_value = SHL_OP; return OPCODE;
shr     TC; yylval->int_value = SHR_OP; return OPCODE;
sin	TC; yylval->int_value = SIN_OP; return OPCODE;
slct	TC; yylval->int_value = SLCT_OP; return OPCODE;
sqrt	TC; yylval->int_value = SQRT_OP; return OPCODE;
sst	TC; yylval->int_value = SST_OP; return OPCODE;
ssy     TC; yylval->int_value = SSY_OP; return OPCODE;
st      TC; yylval->int_value = ST_OP; return OPCODE;
st.volatile TC; yylval->int_value = ST_OP; return OPCODE;
sub	TC; yylval->int_value = SUB_OP; return OPCODE;
subc	TC; yylval->int_value = SUBC_OP; return OPCODE;
suld	TC; yylval->int_value = SULD_OP; return OPCODE;
sured	TC; yylval->int_value = SURED_OP; return OPCODE;
surst	TC; yylval->int_value = SUST_OP; return OPCODE;
suq	TC; yylval->int_value = SUQ_OP; return OPCODE;
tanh	TC; yylval->int_value = TANH_OP; return OPCODE;
tex	TC; BEGIN(NOT_OPCODE); yylval->int_value = TEX_OP; return OPCODE;
txq	TC; yylval->int_value = TEX_OP; return OPCODE;
tensormap	TC; yylval->int_value = TENSORMAP_OP; return OPCODE;
fence	TC; yylval->int_value = FENCE_OP; return OPCODE;
elect	TC; yylval->int_value = ELECT_OP; return OPCODE;
ldmatrix	TC; yylval->int_value = LDMATRIX_OP; return OPCODE;
stmatrix	TC; yylval->int_value = STMATRIX_OP; return OPCODE;
tcgen05\.relinquish_alloc_permit TC; yylval->int_value = TCGEN05_RELINQUISH_ALLOC_PERMIT_OP; return OPCODE;
tcgen05\.alloc TC; yylval->int_value = TCGEN05_ALLOC_OP; return OPCODE;
tcgen05\.dealloc TC; yylval->int_value = TCGEN05_DEALLOC_OP; return OPCODE;
tcgen05\.mma TC; yylval->int_value = TCGEN05_MMA_OP; return OPCODE;
tcgen05\.commit TC; yylval->int_value = TCGEN05_COMMIT_OP; return OPCODE;
tcgen05\.ld\.red TC; recognizer->add_option(TCGEN05_LD_RED_OPTION); yylval->int_value = TCGEN05_LD_OP; return OPCODE;
tcgen05\.ld TC; yylval->int_value = TCGEN05_LD_OP; return OPCODE;
tcgen05\.st TC; yylval->int_value = TCGEN05_ST_OP; return OPCODE;
tcgen05\.wait::st TC; recognizer->add_option(TCGEN05_WAIT_ST_OPTION); yylval->int_value = TCGEN05_WAIT_OP; return OPCODE;
tcgen05\.wait::ld TC; recognizer->add_option(TCGEN05_WAIT_LD_OPTION); yylval->int_value = TCGEN05_WAIT_OP; return OPCODE;
tcgen05\.cp TC; yylval->int_value = TCGEN05_CP_OP; return OPCODE;
tcgen05\.shift TC; yylval->int_value = TCGEN05_SHIFT_OP; return OPCODE;
tcgen05\.fence TC; yylval->int_value = TCGEN05_FENCE_OP; return OPCODE;
trap	TC; yylval->int_value = TRAP_OP; return OPCODE;
vabsdiff TC; yylval->int_value = VABSDIFF_OP; return OPCODE;
vadd    TC; yylval->int_value = VADD_OP; return OPCODE;
vmad    TC; yylval->int_value = VMAD_OP; return OPCODE;
vmax    TC; yylval->int_value = VMAX_OP; return OPCODE;
vmin    TC; yylval->int_value = VMIN_OP; return OPCODE;
vset    TC; yylval->int_value = VSET_OP; return OPCODE;
vshl    TC; yylval->int_value = VSHL_OP; return OPCODE;
vshr    TC; yylval->int_value = VSHR_OP; return OPCODE;
vsub    TC; yylval->int_value = VSUB_OP; return OPCODE;
vote	TC; yylval->int_value = VOTE_OP; return OPCODE;
activemask TC; yylval->int_value = ACTIVEMASK_OP; return OPCODE;
xor     TC; yylval->int_value = XOR_OP; return OPCODE;
nop     TC; yylval->int_value = NOP_OP; return OPCODE;
break  TC; yylval->int_value = BREAK_OP; return OPCODE;
breakaddr  TC; yylval->int_value = BREAKADDR_OP; return OPCODE;

"CPTX_END"	printf("ENDING CUSTOM PTX.\n"); BEGIN(IN_COMMENT);

<INITIAL,NOT_OPCODE,IN_INST,IN_FUNC_DECL>{
\.a\.sync\.aligned TC; yylval->int_value = LOAD_A; return WMMA_DIRECTIVE;
\.b\.sync\.aligned TC; yylval->int_value = LOAD_B; return WMMA_DIRECTIVE;
\.c\.sync\.aligned TC; yylval->int_value = LOAD_C; return WMMA_DIRECTIVE;
\.d\.sync\.aligned TC; yylval->int_value = STORE_D; return WMMA_DIRECTIVE;
\.mma\.sync\.aligned TC;yylval->int_value=MMA; return WMMA_DIRECTIVE;

\.row TC; yylval->int_value = ROW; return LAYOUT;
\.col TC; yylval->int_value = COL; return LAYOUT;
\.m16n16k16\.global TC; yylval->int_value = M16N16K16; return CONFIGURATION;
\.m32n8k16\.global TC; yylval->int_value = M32N8K16; return CONFIGURATION;
\.m8n32k16\.global TC;  yylval->int_value = M8N32K16; return CONFIGURATION;

\.m16n16k16\.shared TC; yylval->int_value = M16N16K16; return CONFIGURATION;
\.m32n8k16\.shared TC; yylval->int_value = M32N8K16; return CONFIGURATION;
\.m8n32k16\.shared TC;  yylval->int_value = M8N32K16; return CONFIGURATION;

\.m16n16k16 TC; yylval->int_value = M16N16K16; return CONFIGURATION;
\.m32n8k16 TC; yylval->int_value = M32N8K16; return CONFIGURATION;
\.m8n32k16 TC;  yylval->int_value = M8N32K16; return CONFIGURATION;

\.m16n8k8 TC; yylval->int_value = MMA_M16N8K8; return CONFIGURATION;
\.m16n8k4 TC; yylval->int_value = MMA_M16N8K4; return CONFIGURATION;
\.m16n8k16 TC; yylval->int_value = MMA_M16N8K16; return CONFIGURATION;
\.m16n8k32 TC; yylval->int_value = MMA_M16N8K32; return CONFIGURATION;
\.m16n8k64 TC; yylval->int_value = MMA_M16N8K64; return CONFIGURATION;
\.m8n8k4 TC; yylval->int_value = MMA_M8N8K4; return CONFIGURATION;
\.m8n8k16 TC; yylval->int_value = MMA_M8N8K16; return CONFIGURATION;
\.m64n[0-9]+k(8|16|32|64|256) TC; yylval->int_value = parse_wgmma_shape_option(yytext); return WGMMA_SHAPE;

\.f4e TC;  return PRMT_F4E_MODE;
\.b4e TC;  return PRMT_B4E_MODE;
\.rc8 TC;  return PRMT_RC8_MODE;
\.ecl TC;  return PRMT_ECL_MODE;
\.ecr TC;  return PRMT_ECR_MODE;
\.rc16 TC; return PRMT_RC16_MODE;

\.align TC; return ALIGN_DIRECTIVE;
\.branchtargets TC; return BRANCHTARGETS_DIRECTIVE;
\.byte	TC; return BYTE_DIRECTIVE; /* not in PTX 2.1 */
\.callprototype TC; return CALLPROTOTYPE_DIRECTIVE;
\.calltargets TC; return CALLTARGETS_DIRECTIVE;
\.const\[[0-9]+\] TC; yylval->int_value = atoi(yytext+7); return CONST_DIRECTIVE;
\.const TC; yylval->int_value = 0; return CONST_DIRECTIVE;
\.entry TC; return ENTRY_DIRECTIVE;
\.extern TC; return EXTERN_DIRECTIVE;
\.file	 TC; BEGIN(INITIAL); return FILE_DIRECTIVE;
\.func   TC; BEGIN(IN_FUNC_DECL); return FUNC_DIRECTIVE; // blocking opcode parsing in case the function has the same name as an opcode (e.g. sin(), cos())
\.global TC; return GLOBAL_DIRECTIVE;
\.global.volatile TC; return GLOBAL_DIRECTIVE; //TODO: fix this!
\.local  TC; return LOCAL_DIRECTIVE;
\.loc[ \t][^\n]*  TC; /* skip .loc debug directive */
\.maxnctapersm TC; return MAXNCTAPERSM_DIRECTIVE;
\.maxnreg TC; return MAXNNREG_DIRECTIVE;
\.maxntid TC; return MAXNTID_DIRECTIVE;
\.minnctapersm TC; return MINNCTAPERSM_DIRECTIVE;
\.param  TC; return PARAM_DIRECTIVE;
\.pragma TC; return PRAGMA_DIRECTIVE;
\.reg    TC; return REG_DIRECTIVE;
\.reqntid TC; return REQNTID_DIRECTIVE;
\.explicitcluster TC; return EXPLICITCLUSTER_DIRECTIVE;
\.reqnctapercluster TC; return REQNCTAPERCLUSTER_DIRECTIVE;
\.section TC; return SECTION_DIRECTIVE;
\.section[ \t]+\.debug_[a-z]+ TC; BEGIN(IN_DEBUG_SECTION); /* skip debug sections */
\.debug_abbrev TC; return DEBUG_DIRECTIVE;
\.debug_info TC; return DEBUG_DIRECTIVE;
\.debug_line TC; return DEBUG_DIRECTIVE;
\.shared  TC; return SHARED_DIRECTIVE;
\.sreg   TC; return SREG_DIRECTIVE;
\.sstarr TC; return SSTARR_DIRECTIVE;
\.struct TC; return STRUCT_DIRECTIVE;
\.surf   TC; return SURF_DIRECTIVE;   /* not in PTX 2.1 */
\.target  TC; return TARGET_DIRECTIVE;
\.tex   TC; BEGIN(NOT_OPCODE); return TEX_DIRECTIVE;
\.union  TC; return UNION_DIRECTIVE; /* not in PTX 2.1 */
\.version TC; return VERSION_DIRECTIVE;
\.visible TC; return VISIBLE_DIRECTIVE;
\.weak TC; return WEAK_DIRECTIVE;
\.address_size TC; return ADDRESS_SIZE_DIRECTIVE;
\.weak	TC; return WEAK_DIRECTIVE;
\.mbarrier::complete_tx::bytes TC; return TMA_MBAR_COMPLETE_BYTES;

\.constptr TC; return CONSTPTR_DIRECTIVE; /* Ptx plus directive for pointer to constant memory */
\.ptr TC; return PTR_DIRECTIVE; /* Added for new OpenCL genrated code */

"%clock" TC; yylval->int_value = CLOCK_REG; return SPECIAL_REGISTER;
"%halfclock" TC; yylval->int_value = HALFCLOCK_ID; return SPECIAL_REGISTER;
"%clock64" TC; yylval->int_value = CLOCK64_REG; return SPECIAL_REGISTER;
"%globaltimer" TC; yylval->int_value = GLOBALTIMER_REG; return SPECIAL_REGISTER;
"%ctaid" TC; yylval->int_value = CTAID_REG; return SPECIAL_REGISTER;
"%cluster_ctaid" TC; yylval->int_value = CLUSTER_CTAID_REG; return SPECIAL_REGISTER;
"%cluster_nctaid" TC; yylval->int_value = CLUSTER_NCTAID_REG; return SPECIAL_REGISTER;
"%cluster_ctarank" TC; yylval->int_value = CLUSTER_CTA_RANK_REG; return SPECIAL_REGISTER;
"%cluster_nctarank" TC; yylval->int_value = CLUSTER_NCTARANK_REG; return SPECIAL_REGISTER;
"%clusterid" TC; yylval->int_value = CLUSTERID_REG; return SPECIAL_REGISTER;
"%nclusterid" TC; yylval->int_value = NCLUSTERID_REG; return SPECIAL_REGISTER;
"%is_explicit_cluster" TC; yylval->int_value = IS_EXPLICIT_CLUSTER_REG; return SPECIAL_REGISTER;
"%envreg"[0-9]+ TC; {
  unsigned reg = 0;
  sscanf(yytext+7,"%u",&reg);
  yylval->int_value = (static_cast<long long>(reg) << 16) + ENVREG_REG;
  return SPECIAL_REGISTER;
}
"%gridid" TC; yylval->int_value = GRIDID_REG; return SPECIAL_REGISTER;
"%laneid"  TC; yylval->int_value = LANEID_REG; return SPECIAL_REGISTER;
"%lanemask_eq"  TC; yylval->int_value = LANEMASK_EQ_REG; return SPECIAL_REGISTER;
"%lanemask_le"  TC; yylval->int_value = LANEMASK_LE_REG; return SPECIAL_REGISTER;
"%lanemask_lt"  TC; yylval->int_value = LANEMASK_LT_REG; return SPECIAL_REGISTER;
"%lanemask_ge"  TC; yylval->int_value = LANEMASK_GE_REG; return SPECIAL_REGISTER;
"%lanemask_gt"  TC; yylval->int_value = LANEMASK_GT_REG; return SPECIAL_REGISTER;
"%nctaid" TC; yylval->int_value = NCTAID_REG; return SPECIAL_REGISTER;
"%ntid"  TC; yylval->int_value = NTID_REG; return SPECIAL_REGISTER;
"%nsmid"  TC; yylval->int_value = NSMID_REG; return SPECIAL_REGISTER;
"%nwarpid"  TC; yylval->int_value = NWARPID_REG; return SPECIAL_REGISTER;
"%pm"[0-3]  TC; {
  unsigned reg = 0;
  sscanf(yytext+3,"%u",&reg);
  yylval->int_value = (static_cast<long long>(reg) << 16) + PM_REG;
  return SPECIAL_REGISTER;
}
"%smid"  TC; yylval->int_value = SMID_REG; return SPECIAL_REGISTER;
"%tid"  TC; yylval->int_value = TID_REG; return SPECIAL_REGISTER;
"%warpid"  TC; yylval->int_value = WARPID_REG; return SPECIAL_REGISTER;
"WARP_SZ"  TC; yylval->int_value = WARPSZ_REG; return SPECIAL_REGISTER;

[a-zA-Z_][a-zA-Z0-9_$]*  TC; yylval->string_value = strdup(yytext); return IDENTIFIER;
[$%][a-zA-Z0-9_$]+  TC; yylval->string_value = strdup(yytext); return IDENTIFIER;

[0-9]+\.[0-9]+ 	 TC; sscanf(yytext,"%lf", &yylval->double_value); return DOUBLE_OPERAND;
	
[-]?0[xX][0-9a-fA-F]+U? TC; yylval->int_value = parse_integer_literal(yytext, 16); return INT_OPERAND;
[-]?0[0-9]+U?           TC; yylval->int_value = parse_integer_literal(yytext, 8); return INT_OPERAND;
[-]?0[bB][01]+U?        TC; yylval->int_value = parse_integer_literal(yytext, 2); return INT_OPERAND;
[-]?[0-9]+U?        TC; yylval->int_value = parse_integer_literal(yytext, 10); return INT_OPERAND;

0[fF][0-9a-fA-F]{8}  TC; sscanf(yytext+2,"%x", (unsigned*)(void*)&yylval->float_value); return FLOAT_OPERAND;
0[dD][0-9a-fA-F]{16}  TC; sscanf(yytext+2,"%Lx", (unsigned long long*)(void*)&yylval->double_value); return DOUBLE_OPERAND;

\.s8   TC;  return S8_TYPE;
\.s16  TC;  return S16_TYPE;
\.s32  TC;  return S32_TYPE;
\.s64  TC;  return S64_TYPE;
\.u8   TC;  return U8_TYPE;
\.u16  TC;  return U16_TYPE;
\.u32  TC;  return U32_TYPE;
\.u64  TC;  return U64_TYPE;
\.f16  TC;  return F16_TYPE;
\.f16x2  TC;  return F16X2_TYPE;
\.bf16  TC;  return BF16_TYPE;
\.tf32  TC;  return TF32_TYPE;
\.e4m3  TC;  return E4M3_TYPE;
\.e5m2  TC;  return E5M2_TYPE;
\.bf16x2 TC; return BF16X2_TYPE;
\.e4m3x2 TC; return E4M3X2_TYPE;
\.e5m2x2 TC; return E5M2X2_TYPE;
\.e2m1x2 TC; return E2M1X2_TYPE;
\.e2m3x2 TC; return E2M3X2_TYPE;
\.e3m2x2 TC; return E3M2X2_TYPE;
\.e4m3x4 TC; return E4M3X4_TYPE;
\.e5m2x4 TC; return E5M2X4_TYPE;
\.e2m1x4 TC; return E2M1X4_TYPE;
\.e2m3x4 TC; return E2M3X4_TYPE;
\.e3m2x4 TC; return E3M2X4_TYPE;
\.ue8m0x2 TC; return UE8M0X2_TYPE;
\.f32x2  TC;  return F32X2_TYPE;
\.f32  TC;  return F32_TYPE;
\.f64  TC;  return F64_TYPE;
\.ff64 TC;  return FF64_TYPE;
\.b1   TC;  return B1_TYPE;
\.b8   TC;  return B8_TYPE;
\.b16  TC;  return B16_TYPE;
\.b32  TC;  return B32_TYPE;
\.b64  TC;  return B64_TYPE;
\.bb64  TC;  return BB64_TYPE;
\.bb128  TC;  return BB128_TYPE;
\.pred TC;  return PRED_TYPE;

\.texref TC; BEGIN(NOT_OPCODE); return TEXREF_TYPE;
\.samplerref TC;  return SAMPLERREF_TYPE;
\.surfref TC;  return SURFREF_TYPE;

\.v2	TC; return V2_TYPE;
\.v3	TC; return V3_TYPE;
\.v4	TC; return V4_TYPE;
\.v8	TC; return V8_TYPE;

\.half  TC; return HALF_OPTION; /* ptxplus */
\.cc	TC; return EXTP_OPTION; /* extended precision option */

\.equ	TC; return EQU_OPTION;
\.neu	TC; return NEU_OPTION;
\.ltu	TC; return LTU_OPTION;
\.leu	TC; return LEU_OPTION;
\.gtu	TC; return GTU_OPTION;
\.geu	TC; return GEU_OPTION;
\.num	TC; return NUM_OPTION;
\.nan	TC; return NAN_OPTION;

\.satfinite	TC; return SATFINITE_OPTION;
\.sat	TC; return SAT_OPTION;

\.l		TC; return LEFT_OPTION;
\.r		TC; return RIGHT_OPTION;

\.eq    TC; return EQ_OPTION;
\.ne    TC; return NE_OPTION;
\.lt    TC; return LT_OPTION;
\.le    TC; return LE_OPTION;
\.gt    TC; return GT_OPTION;
\.ge    TC; return GE_OPTION;
\.cf    TC; return CF_OPTION;
\.sf    TC; return SF_OPTION;
\.nsf    TC; return NSF_OPTION;

\.lo    TC; return LO_OPTION;
\.ls    TC; return LS_OPTION;
\.hi    TC; return HI_OPTION;
\.hs    TC; return HS_OPTION;


\.rni	TC; return RNI_OPTION;
\.rzi	TC; return RZI_OPTION;
\.rmi	TC; return RMI_OPTION;
\.rpi	TC; return RPI_OPTION;

\.rn	TC; return RN_OPTION;
\.rz	TC; return RZ_OPTION;
\.rm	TC; return RM_OPTION;
\.rp	TC; return RP_OPTION;
\.rs	TC; return RS_OPTION;
\.relu	TC; return RELU_OPTION;
\.scaled::n2::ue8m0 TC; return SCALED_N2_UE8M0_OPTION;

\.ftz	TC; return FTZ_OPTION;

\.neg	TC; return NEG_OPTION;

\.wide  TC; return WIDE_OPTION;
\.uni	TC; return UNI_OPTION;

\.sync TC; return SYNC_OPTION;
\.arrive TC; return ARRIVE_OPTION;
\.noinc TC; return NOINC_OPTION;
\.expect_tx TC; return EXPECT_TX_OPTION;
\.complete_tx TC; return COMPLETE_TX_OPTION;
\.red TC; return RED_OPTION;

\.clamp	TC; return CLAMP_OPTION;
\.wrap	TC; return WRAP_OPTION;

\.approx TC; return APPROX_OPTION;
\.full  TC; return FULL_OPTION;

\.any	TC; return ANY_OPTION;
\.all	TC; return ALL_OPTION;
\.ballot	TC; return BALLOT_OPTION;
\.gl    TC; return GLOBAL_OPTION;
\.cta   TC; return CTA_OPTION;
\.sys   TC; return SYS_OPTION;
\.sc    TC; return SC_OPTION;

\.exit   TC; return EXIT_OPTION;

\.abs   TC; return ABS_OPTION;

\.init  TC; return INIT_OPTION;
\.inval TC; return INVAL_OPTION;
\.m8n8 TC; return M8N8_OPTION;
\.trans TC; return TRANS_OPTION;
\.x1 TC; return X1_OPTION;
\.x2 TC; return X2_OPTION;
\.x4 TC; return X4_OPTION;
\.x8 TC; return X8_OPTION;
\.x16 TC; return X16_OPTION;
\.x32 TC; return X32_OPTION;
\.cta_group::1 TC; return TCGEN05_CTA_GROUP_1_OPTION;
\.cta_group::2 TC; return TCGEN05_CTA_GROUP_2_OPTION;
\.kind::f16 TC; return TCGEN05_KIND_F16_OPTION;
\.kind::tf32 TC; return TCGEN05_KIND_TF32_OPTION;
\.kind::i8 TC; return TCGEN05_KIND_I8_OPTION;
\.kind::f8f6f4 TC; return TCGEN05_KIND_F8F6F4_OPTION;
\.kind::mxf8f6f4 TC; return TCGEN05_KIND_MXF8F6F4_OPTION;
\.kind::mxf4 TC; return TCGEN05_KIND_MXF4_OPTION;
\.kind::mxf4nvf4 TC; return TCGEN05_KIND_MXF4NVF4_OPTION;
\.block_scale TC; return TCGEN05_BLOCK_SCALE_OPTION;
\.scale_vec::1X TC; return TCGEN05_SCALE_VEC_1X_OPTION;
\.scale_vec::2X TC; return TCGEN05_SCALE_VEC_2X_OPTION;
\.scale_vec::4X TC; return TCGEN05_SCALE_VEC_4X_OPTION;
\.block16 TC; return TCGEN05_BLOCK16_OPTION;
\.block32 TC; return TCGEN05_BLOCK32_OPTION;
\.kind::ti16 TC; return TCGEN05_KIND_TI16_OPTION;
\.ws TC; return TCGEN05_WS_OPTION;
\.sp TC; return TCGEN05_SP_OPTION;
\.ashift TC; return TCGEN05_ASHIFT_OPTION;
\.mbarrier::arrive::one TC; return TCGEN05_MBARRIER_ARRIVE_ONE_OPTION;
\.collector::a0::fill TC; recognizer->add_option(10000); return TCGEN05_COLLECTOR_OPTION;
\.collector::a0::use TC; recognizer->add_option(10001); return TCGEN05_COLLECTOR_OPTION;
\.collector::a0::lastuse TC; recognizer->add_option(10002); return TCGEN05_COLLECTOR_OPTION;
\.collector::a0::discard TC; recognizer->add_option(10003); return TCGEN05_COLLECTOR_OPTION;
\.collector::a1::fill TC; recognizer->add_option(10004); return TCGEN05_COLLECTOR_OPTION;
\.collector::a1::use TC; recognizer->add_option(10005); return TCGEN05_COLLECTOR_OPTION;
\.collector::a1::lastuse TC; recognizer->add_option(10006); return TCGEN05_COLLECTOR_OPTION;
\.collector::a1::discard TC; recognizer->add_option(10007); return TCGEN05_COLLECTOR_OPTION;
\.collector::a2::fill TC; recognizer->add_option(10008); return TCGEN05_COLLECTOR_OPTION;
\.collector::a2::use TC; recognizer->add_option(10009); return TCGEN05_COLLECTOR_OPTION;
\.collector::a2::lastuse TC; recognizer->add_option(10010); return TCGEN05_COLLECTOR_OPTION;
\.collector::a2::discard TC; recognizer->add_option(10011); return TCGEN05_COLLECTOR_OPTION;
\.collector::a3::fill TC; recognizer->add_option(10012); return TCGEN05_COLLECTOR_OPTION;
\.collector::a3::use TC; recognizer->add_option(10013); return TCGEN05_COLLECTOR_OPTION;
\.collector::a3::lastuse TC; recognizer->add_option(10014); return TCGEN05_COLLECTOR_OPTION;
\.collector::a3::discard TC; recognizer->add_option(10015); return TCGEN05_COLLECTOR_OPTION;
\.collector::b0::fill TC; recognizer->add_option(10016); return TCGEN05_COLLECTOR_OPTION;
\.collector::b0::use TC; recognizer->add_option(10017); return TCGEN05_COLLECTOR_OPTION;
\.collector::b0::lastuse TC; recognizer->add_option(10018); return TCGEN05_COLLECTOR_OPTION;
\.collector::b0::discard TC; recognizer->add_option(10019); return TCGEN05_COLLECTOR_OPTION;
\.collector::b1::fill TC; recognizer->add_option(10020); return TCGEN05_COLLECTOR_OPTION;
\.collector::b1::use TC; recognizer->add_option(10021); return TCGEN05_COLLECTOR_OPTION;
\.collector::b1::lastuse TC; recognizer->add_option(10022); return TCGEN05_COLLECTOR_OPTION;
\.collector::b1::discard TC; recognizer->add_option(10023); return TCGEN05_COLLECTOR_OPTION;
\.collector::b2::fill TC; recognizer->add_option(10024); return TCGEN05_COLLECTOR_OPTION;
\.collector::b2::use TC; recognizer->add_option(10025); return TCGEN05_COLLECTOR_OPTION;
\.collector::b2::lastuse TC; recognizer->add_option(10026); return TCGEN05_COLLECTOR_OPTION;
\.collector::b2::discard TC; recognizer->add_option(10027); return TCGEN05_COLLECTOR_OPTION;
\.collector::b3::fill TC; recognizer->add_option(10028); return TCGEN05_COLLECTOR_OPTION;
\.collector::b3::use TC; recognizer->add_option(10029); return TCGEN05_COLLECTOR_OPTION;
\.collector::b3::lastuse TC; recognizer->add_option(10030); return TCGEN05_COLLECTOR_OPTION;
\.collector::b3::discard TC; recognizer->add_option(10031); return TCGEN05_COLLECTOR_OPTION;
\.32x32b TC; return TCGEN05_32X32B_OPTION;
\.128x256b TC; return TCGEN05_128X256B_OPTION;
\.128x128b TC; return TCGEN05_128X128B_OPTION;
\.64x128b TC; return TCGEN05_64X128B_OPTION;
\.32x128b TC; return TCGEN05_32X128B_OPTION;
\.16x256b TC; return TCGEN05_16X256B_OPTION;
\.16x128b TC; return TCGEN05_16X128B_OPTION;
\.16x64b TC; return TCGEN05_16X64B_OPTION;
\.16x32bx2 TC; return TCGEN05_16X32BX2_OPTION;
\.4x256b TC; return TCGEN05_4X256B_OPTION;
\.warpx4 TC; return TCGEN05_WARPX4_OPTION;
\.warpx2::02_13 TC; return TCGEN05_WARPX2_02_13_OPTION;
\.warpx2::01_23 TC; return TCGEN05_WARPX2_01_23_OPTION;
\.pack::16b TC; return TCGEN05_PACK_16B_OPTION;
\.unpack::16b TC; return TCGEN05_UNPACK_16B_OPTION;
::before_thread_sync TC; return TCGEN05_BEFORE_THREAD_SYNC_OPTION;
::after_thread_sync TC; return TCGEN05_AFTER_THREAD_SYNC_OPTION;
\.before_thread_sync TC; return TCGEN05_BEFORE_THREAD_SYNC_OPTION;
\.after_thread_sync TC; return TCGEN05_AFTER_THREAD_SYNC_OPTION;
\.try_wait TC; return TRY_WAIT_OPTION;
\.wait TC; return WAIT_OPTION;
\.parity TC; return PARITY_OPTION;
\.mbarrier_init TC; return MBARRIER_INIT_OPTION;
\.shared::cta TC; return CTA_OPTION;
\.shared::cluster TC; return CLUSTER_OPTION;
\.cluster TC; return CLUSTER_OPTION;
\.multicast::cluster TC; return MULTICAST_CLUSTER_OPTION;
\.tensor TC; return TENSOR_OPTION;
\.1d	TC; return DIM_1D_OPTION;
\.2d	TC; return DIM_2D_OPTION;
\.3d	TC; return DIM_3D_OPTION;
\.4d	TC; return DIM_4D_OPTION;
\.5d	TC; return DIM_5D_OPTION;

\.replace TC; return REPLACE_OPTION;
\.tile::gather4 TC; return TMA_TILE_GATHER4_OPTION;
\.tile::scatter4 TC; return TMA_TILE_SCATTER4_OPTION;
\.im2col::w::128 TC; return TMA_IM2COL_W128_OPTION;
\.im2col::w TC; return TMA_IM2COL_W_OPTION;
\.im2col_no_offs::w TC; return TMA_IM2COL_NO_OFFS_W_OPTION;
\.im2col_no_offs TC; return TMA_IM2COL_NO_OFFS_OPTION;
\.im2col TC; return TMA_IM2COL_OPTION;
\.tile TC; return TILE_OPTION;
\.global_address TC; return GLOBAL_ADDRESS_OPTION;
\.rank TC; return RANK_OPTION;
\.box_dim TC; return BOX_DIM_OPTION;
\.global_dim TC; return GLOBAL_DIM_OPTION;
\.global_stride TC; return GLOBAL_STRIDE_OPTION;
\.element_stride TC; return ELEMENT_STRIDE_OPTION;
\.elemtype TC; return ELEMTYPE_OPTION;
\.interleave_layout TC; return INTERLEAVE_LAYOUT_OPTION;
\.swizzle_mode TC; return SWIZZLE_MODE_OPTION;
\.swizzle_atomicity TC; return SWIZZLE_ATOMICITY_OPTION;
\.fill_mode TC; return FILL_MODE_OPTION;
\.cp_fenceproxy TC; return CP_FENCEPROXY_OPTION;
\.acq_rel TC; return ACQ_REL_OPTION;
\.release TC; return RELEASE_OPTION;
\.relaxed TC; return RELAXED_OPTION;
\.acquire TC; return ACQUIRE_OPTION;
\.gpu TC; return GPU_OPTION;
\.L2::128B TC; return L2_OPTION;
\.L2::cache_hint TC; return L2_CACHE_HINT_OPTION;
\.L2 TC; return L2_OPTION;
\.aligned TC; return ALIGNED_OPTION;
\.b1024 TC; return B1024_TYPE;
::generic TC; return GENERIC_OPTION;
\.proxy TC; return PROXY_OPTION;
\.async TC; return ASYNC_OPTION;
\.tensormap TC; return TENSORMAP_OPTION;
\.read TC; return READ_OPTION;
\.bulk_group TC; return BULK_GROUP_OPTION;

\.commit_group TC; return COMMIT_GROUP_OPTION;
\.wait_group TC; return WAIT_GROUP_OPTION;
\.launch_dependents TC; return LAUNCH_DEPENDENTS_OPTION;

\.to	TC; return TO_OPTION;

\.ca    TC; return CA_OPTION;
\.cg    TC; return CG_OPTION;
\.cs    TC; return CS_OPTION;
\.lu    TC; return LU_OPTION;
\.cv    TC; return CV_OPTION;

\.wb	TC; return WB_OPTION;
\.wt	TC; return WT_OPTION;

\.nc	TC; return NC_OPTION;

\.up	TC; return UP_OPTION;
\.down	TC; return DOWN_OPTION;
\.bfly	TC; return BFLY_OPTION;
\.idx	TC; return IDX_OPTION;

\.popc	TC; return ATOMIC_POPC;
\.and	TC; return ATOMIC_AND;
\.or	TC; return ATOMIC_OR;
\.xor	TC; return ATOMIC_XOR;
\.cas	TC; return ATOMIC_CAS;
\.exch	TC; return ATOMIC_EXCH;
\.add	TC; return ATOMIC_ADD;
\.inc	TC; return ATOMIC_INC;
\.dec	TC; return ATOMIC_DEC;
\.min	TC; return ATOMIC_MIN;
\.max	TC; return ATOMIC_MAX;



\.1d	TC; return GEOM_MODIFIER_1D;
\.2d	TC; return GEOM_MODIFIER_2D;
\.3d	TC; return GEOM_MODIFIER_3D;

\.0	TC; yylval->int_value = 0; return DIMENSION_MODIFIER;
\.1	TC; yylval->int_value = 1; return DIMENSION_MODIFIER;
\.2	TC; yylval->int_value = 2; return DIMENSION_MODIFIER;
\.x	TC; yylval->int_value = 0; return DIMENSION_MODIFIER;
\.y	TC; yylval->int_value = 1; return DIMENSION_MODIFIER;
\.z	TC; yylval->int_value = 2; return DIMENSION_MODIFIER;

"-"	TC; return MINUS;
"+"	TC; return PLUS;
","     TC; return COMMA;
"@" 	TC; return PRED;
"|" 	TC; return PIPE;
"["     TC; return LEFT_SQUARE_BRACKET;
"]"	TC; return RIGHT_SQUARE_BRACKET;
"<"     TC; return LEFT_ANGLE_BRACKET;
">"	TC; return RIGHT_ANGLE_BRACKET;
"("	TC; return LEFT_PAREN;
")"	TC; return RIGHT_PAREN;
":"	TC; BEGIN(INITIAL); return COLON;
";"	TC; BEGIN(INITIAL); return SEMI_COLON;
"!"	TC; return EXCLAMATION;
"=" 	TC; return EQUALS;
"}"	TC; return RIGHT_BRACE;
\.	TC; return PERIOD;
"/"	TC; return BACKSLASH;

"//"[^\n]* TC;	// eat single

\n.*  recognizer->col=0; strncpy(recognizer->linebuf, yytext + 1, LINEBUF_SIZE - 1); recognizer->linebuf[LINEBUF_SIZE - 1] = '\0'; yyless( 1 );

" " TC;
"\t" TC;


}

<IN_FUNC_DECL>"{"	TC; BEGIN(INITIAL); return LEFT_BRACE; // starting a statement block (allow next token to be parsed as an opcode)
<INITIAL,NOT_OPCODE>"{"	TC; return LEFT_BRACE; // starting a vector operand (next token cannot be opcode)

<INITIAL>{
"/*"  BEGIN(IN_COMMENT);
}
<IN_COMMENT>{
"*/"      BEGIN(INITIAL);
"CPTX_BEGIN" printf("BEGINNING CUSTOM PTX.\n"); BEGIN(INITIAL);
[^C*\n]+	// eat comment in chunks
"C"			// eat the lone C 
"*"			// eat the lone star
\n        TC; 
}

<INITIAL>{
"\""  BEGIN(IN_STRING);
}
<IN_STRING>{
"\"" 	TC; BEGIN(INITIAL); return STRING;
[^\"]*	TC; yylval->string_value = strdup(yytext);
}

<IN_DEBUG_SECTION>{
"}"      BEGIN(INITIAL);
[^}]+    /* eat debug section content */
}

<*>\t@@DWARF.*\n

<INITIAL,NOT_OPCODE,IN_FUNC_DECL>.  TC; ptx_error(yyscanner, recognizer, (const char*)NULL);
%%

int ptx_error( yyscan_t yyscanner, ptx_recognizer* recognizer, const char *s )
{
    struct yyguts_t * yyg = (struct yyguts_t*)yyscanner;
	int i;
	recognizer->g_error_detected = 1;
	fflush(stdout);
	if( s != NULL )
		printf("%s:%u Syntax error:\n\n", recognizer->gpgpu_ctx->g_filename, yylineno );
	printf("   %s\n", recognizer->linebuf );
	printf("   ");
	for( i=0; i < recognizer->col-1; i++ ) {
		if( recognizer->linebuf[i] == '\t' ) printf("\t");
		else printf(" ");
	}
			
	printf("^\n\n");
	fflush(stdout);
	//exit(1);
	return 0;
}
