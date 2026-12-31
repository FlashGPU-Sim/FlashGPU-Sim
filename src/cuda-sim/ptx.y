/*
Copyright (c) 2009-2011, Tor M. Aamodt
The University of British Columbia
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

Redistributions of source code must retain the above copyright notice, this
list of conditions and the following disclaimer.
Redistributions in binary form must reproduce the above copyright notice, this
list of conditions and the following disclaimer in the documentation and/or
other materials provided with the distribution.
Neither the name of The University of British Columbia nor the names of its
contributors may be used to endorse or promote products derived from this
software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

%{
typedef void * yyscan_t;
class ptx_recognizer;
#include "../../libcuda/gpgpu_context.h"
%}

%define api.pure full
%parse-param {yyscan_t scanner}
%parse-param {ptx_recognizer* recognizer}
%lex-param {yyscan_t scanner}
%lex-param {ptx_recognizer* recognizer}

%union {
  double double_value;
  float  float_value;
  long long int_value;
  char * string_value;
  void * ptr_value;
}

%token <string_value> STRING
%token <int_value>  OPCODE
%token <int_value>  WMMA_DIRECTIVE
%token <int_value>  LAYOUT 
%token <int_value>  CONFIGURATION 
%token  ALIGN_DIRECTIVE
%token  BRANCHTARGETS_DIRECTIVE
%token  BYTE_DIRECTIVE
%token  CALLPROTOTYPE_DIRECTIVE
%token  CALLTARGETS_DIRECTIVE
%token  <int_value> CONST_DIRECTIVE
%token  CONSTPTR_DIRECTIVE
%token  PTR_DIRECTIVE
%token  ENTRY_DIRECTIVE
%token  EXTERN_DIRECTIVE
%token  FILE_DIRECTIVE
%token  FUNC_DIRECTIVE
%token  GLOBAL_DIRECTIVE
%token  LOCAL_DIRECTIVE
%token  LOC_DIRECTIVE
%token  MAXNCTAPERSM_DIRECTIVE
%token  MAXNNREG_DIRECTIVE
%token  MAXNTID_DIRECTIVE
%token  MINNCTAPERSM_DIRECTIVE
%token  PARAM_DIRECTIVE
%token  PRAGMA_DIRECTIVE
%token  REG_DIRECTIVE
%token  REQNTID_DIRECTIVE
%token  EXPLICITCLUSTER_DIRECTIVE
%token  REQNCTAPERCLUSTER_DIRECTIVE
%token  MAXCLUSTERRANK_DIRECTIVE
%token  SECTION_DIRECTIVE
%token  DEBUG_DIRECTIVE
%token  SHARED_DIRECTIVE
%token  SREG_DIRECTIVE
%token	SSTARR_DIRECTIVE
%token  STRUCT_DIRECTIVE
%token  SURF_DIRECTIVE
%token  TARGET_DIRECTIVE
%token  TEX_DIRECTIVE
%token  UNION_DIRECTIVE
%token  VERSION_DIRECTIVE
%token  ADDRESS_SIZE_DIRECTIVE
%token  VISIBLE_DIRECTIVE
%token  WEAK_DIRECTIVE
%token  <string_value> IDENTIFIER
%token  <int_value> INT_OPERAND
%token  <float_value> FLOAT_OPERAND
%token  <double_value> DOUBLE_OPERAND
%token  S8_TYPE
%token  S16_TYPE
%token  S32_TYPE
%token  S64_TYPE
%token  U8_TYPE
%token  U16_TYPE
%token  U32_TYPE
%token  U64_TYPE
%token  F16_TYPE
%token  F16X2_TYPE
%token E4M3X2_TYPE UE8M0X2_TYPE E2M1X2_TYPE
%token BF16X2_TYPE
%token  BF16_TYPE
%token  TF32_TYPE
%token  E4M3_TYPE
%token  E5M2_TYPE
%token  F32_TYPE
%token  F32X2_TYPE
%token  F64_TYPE
%token  FF64_TYPE
%token  B1_TYPE
%token  B8_TYPE
%token  B16_TYPE
%token  B32_TYPE
%token  B64_TYPE
%token  BB64_TYPE
%token  BB128_TYPE
%token  PRED_TYPE
%token  TEXREF_TYPE
%token  SAMPLERREF_TYPE
%token  SURFREF_TYPE
%token  V2_TYPE
%token  V3_TYPE
%token  V4_TYPE
%token  V8_TYPE
%token  COMMA
%token  PRED
%token  HALF_OPTION
%token  EXTP_OPTION
%token  EQ_OPTION
%token  NE_OPTION
%token  LT_OPTION
%token  LE_OPTION
%token  GT_OPTION
%token  GE_OPTION
%token  LO_OPTION
%token  LS_OPTION
%token  HI_OPTION
%token  HS_OPTION
%token  EQU_OPTION
%token  NEU_OPTION
%token  LTU_OPTION
%token  LEU_OPTION
%token  GTU_OPTION
%token  GEU_OPTION
%token  NUM_OPTION
%token  NAN_OPTION
%token  CF_OPTION
%token  SF_OPTION
%token  NSF_OPTION
%token  LEFT_SQUARE_BRACKET
%token  RIGHT_SQUARE_BRACKET
%token  WIDE_OPTION
%token  <int_value> SPECIAL_REGISTER
%token  MINUS
%token  PLUS
%token  COLON
%token  SEMI_COLON
%token  EXCLAMATION
%token  PIPE
%token	RIGHT_BRACE
%token	LEFT_BRACE
%token	EQUALS
%token  PERIOD
%token  BACKSLASH
%token <int_value> DIMENSION_MODIFIER
%token <int_value> WGMMA_SHAPE
%token RN_OPTION
%token RZ_OPTION
%token RM_OPTION
%token RP_OPTION
%token RNI_OPTION
%token RZI_OPTION
%token RMI_OPTION
%token RPI_OPTION
%token UNI_OPTION
%token GEOM_MODIFIER_1D
%token GEOM_MODIFIER_2D
%token GEOM_MODIFIER_3D
%token SAT_OPTION
%token RELU_OPTION
%token SATFINITE_OPTION
%token FTZ_OPTION
%token NEG_OPTION
%token SYNC_OPTION
%token RED_OPTION
%token ARRIVE_OPTION
%token NOINC_OPTION
%token EXPECT_TX_OPTION
%token COMPLETE_TX_OPTION
%token INIT_OPTION
%token TRY_WAIT_OPTION
%token TEST_WAIT_OPTION
%token WAIT_OPTION
%token PARITY_OPTION
%token TMA_MBAR_COMPLETE_BYTES
%token RELAXED_OPTION
%token COMMIT_GROUP_OPTION
%token WAIT_GROUP_OPTION
%token LAUNCH_DEPENDENTS_OPTION
%token ATOMIC_POPC
%token ATOMIC_AND
%token ATOMIC_OR
%token ATOMIC_XOR
%token ATOMIC_CAS
%token ATOMIC_EXCH
%token ATOMIC_ADD
%token ATOMIC_INC
%token ATOMIC_DEC
%token ATOMIC_MIN
%token ATOMIC_MAX
%token  LEFT_ANGLE_BRACKET
%token  RIGHT_ANGLE_BRACKET
%token  LEFT_PAREN
%token  RIGHT_PAREN
%token  APPROX_OPTION
%token  FULL_OPTION
%token  ANY_OPTION
%token  ALL_OPTION
%token  BALLOT_OPTION
%token  GLOBAL_OPTION
%token  CTA_OPTION
%token  SYS_OPTION
%token  SC_OPTION
%token  EXIT_OPTION
%token  ABS_OPTION
%token  TO_OPTION
%token  CA_OPTION;
%token  CG_OPTION;
%token  CS_OPTION;
%token  LU_OPTION;
%token  CV_OPTION;
%token  WB_OPTION;
%token  WT_OPTION;
%token	NC_OPTION;
%token	UP_OPTION;
%token	DOWN_OPTION;
%token	BFLY_OPTION;
%token	IDX_OPTION;
%token	PRMT_F4E_MODE;
%token	PRMT_B4E_MODE;
%token	PRMT_RC8_MODE;
%token	PRMT_RC16_MODE;
%token	PRMT_ECL_MODE;
%token	PRMT_ECR_MODE;
%token	SHIFTAMT_OPTION;
%token	WRAP_OPTION;
%token	CLAMP_OPTION;
%token	LEFT_OPTION;
%token	RIGHT_OPTION;
%token	TENSOR_OPTION;
%token 	DIM_1D_OPTION;
%token	DIM_2D_OPTION;
%token	DIM_3D_OPTION;
%token	DIM_4D_OPTION;
%token	DIM_5D_OPTION;
%token	REPLACE_OPTION;
%token GATHER4_OPTION;
%token	TILE_OPTION;
%token	GLOBAL_ADDRESS_OPTION;
%token	RANK_OPTION;
%token	BOX_DIM_OPTION;
%token	GLOBAL_DIM_OPTION;
%token	GLOBAL_STRIDE_OPTION;
%token	ELEMENT_STRIDE_OPTION;
%token	ELEMTYPE_OPTION;
%token	INTERLEAVE_LAYOUT_OPTION;
%token	SWIZZLE_MODE_OPTION;
%token	SWIZZLE_ATOMICITY_OPTION;
%token	FILL_MODE_OPTION;
%token	CP_FENCEPROXY_OPTION;
%token	RELEASE_OPTION;
%token	ACQ_REL_OPTION;
%token	ACQUIRE_OPTION;
%token	GPU_OPTION;
%token	L2_CACHE_HINT_OPTION;
%token	L2_OPTION;
%token L1_NO_ALLOCATE_OPTION;
%token	ALIGNED_OPTION;
%token	B1024_TYPE;
%token	GENERIC_OPTION;
%token	PROXY_OPTION;
%token	ASYNC_OPTION;
%token	TENSORMAP_OPTION;
%token	READ_OPTION;
%token	BULK_GROUP_OPTION;
%token	CLUSTER_OPTION;
%token	MULTICAST_CLUSTER_OPTION;
%token CLC_MULTICAST_ALL_OPTION;
%token CLC_IS_CANCELED_OPTION;
%token CLC_GET_X_OPTION;
%token CLC_GET_Y_OPTION;
%token CLC_GET_Z_OPTION;
%token CLC_GET_XYZ_OPTION;
%token	INVAL_OPTION;
%token	MBARRIER_INIT_OPTION;
%token	M16N8_OPTION;
%token	M8N8_OPTION;
%token	TRANS_OPTION;
%token	X1_OPTION;
%token	X2_OPTION;
%token	X4_OPTION;
%token	X16_OPTION;
%token	X32_OPTION;
%token	X8_OPTION;
%token	X64_OPTION;
%token	X128_OPTION;
%token	TCGEN05_SP_OPTION;
%token	TCGEN05_WS_OPTION;
%token	TCGEN05_ASHIFT_OPTION;
%token	TCGEN05_COLLECTOR_A_DISCARD_OPTION;
%token	TCGEN05_COLLECTOR_A_FILL_OPTION;
%token	TCGEN05_COLLECTOR_A_USE_OPTION;
%token	TCGEN05_COLLECTOR_A_LASTUSE_OPTION;
%token	TCGEN05_COLLECTOR_B0_DISCARD_OPTION;
%token	TCGEN05_COLLECTOR_B0_FILL_OPTION;
%token	TCGEN05_COLLECTOR_B0_USE_OPTION;
%token	TCGEN05_COLLECTOR_B0_LASTUSE_OPTION;
%token	TCGEN05_COLLECTOR_B1_DISCARD_OPTION;
%token	TCGEN05_COLLECTOR_B1_FILL_OPTION;
%token	TCGEN05_COLLECTOR_B1_USE_OPTION;
%token	TCGEN05_COLLECTOR_B1_LASTUSE_OPTION;
%token	TCGEN05_COLLECTOR_B2_DISCARD_OPTION;
%token	TCGEN05_COLLECTOR_B2_FILL_OPTION;
%token	TCGEN05_COLLECTOR_B2_USE_OPTION;
%token	TCGEN05_COLLECTOR_B2_LASTUSE_OPTION;
%token	TCGEN05_COLLECTOR_B3_DISCARD_OPTION;
%token	TCGEN05_COLLECTOR_B3_FILL_OPTION;
%token	TCGEN05_COLLECTOR_B3_USE_OPTION;
%token	TCGEN05_COLLECTOR_B3_LASTUSE_OPTION;
%token	TCGEN05_BLOCK_SCALE_OPTION;
%token	TCGEN05_BLOCK32_OPTION;
%token	TCGEN05_SCALE_VEC_1X_OPTION;
%token	TCGEN05_SCALE_VEC_2X_OPTION;
%token	TCGEN05_SCALE_VEC_4X_OPTION;
%token	TCGEN05_BLOCK16_OPTION;
%token	TCGEN05_CTA_GROUP_1_OPTION;
%token	TCGEN05_CTA_GROUP_2_OPTION;
%token	TCGEN05_KIND_F16_OPTION;
%token	TCGEN05_KIND_TF32_OPTION;
%token	TCGEN05_KIND_I8_OPTION;
%token	TCGEN05_KIND_F8F6F4_OPTION;
%token	TCGEN05_KIND_MXF8F6F4_OPTION;
%token	TCGEN05_KIND_MXF4_OPTION;
%token	TCGEN05_KIND_MXF4NVF4_OPTION;
%token	TCGEN05_MBARRIER_ARRIVE_ONE_OPTION;
%token	TCGEN05_32X32B_OPTION;
%token	TCGEN05_128X256B_OPTION;
%token	TCGEN05_128X128B_OPTION;
%token	TCGEN05_64X128B_OPTION;
%token	TCGEN05_32X128B_OPTION;
%token	TCGEN05_16X256B_OPTION;
%token	TCGEN05_16X128B_OPTION;
%token	TCGEN05_16X64B_OPTION;
%token	TCGEN05_16X32BX2_OPTION;
%token	TCGEN05_4X256B_OPTION;
%token	TCGEN05_B8X16_OPTION;
%token	TCGEN05_B6X16_P32_OPTION;
%token	TCGEN05_B4X16_P64_OPTION;
%token	TCGEN05_WARPX4_OPTION;
%token	TCGEN05_WARPX2_02_13_OPTION;
%token	TCGEN05_WARPX2_01_23_OPTION;
%token	TCGEN05_PACK_16B_OPTION;
%token	TCGEN05_UNPACK_16B_OPTION;
%token	TCGEN05_BEFORE_THREAD_SYNC_OPTION;
%token	TCGEN05_AFTER_THREAD_SYNC_OPTION;
%token	TCGEN05_WAIT_LD_OPTION;
%token	TCGEN05_WAIT_ST_OPTION;
%type <int_value> function_decl_header
%type <ptr_value> function_decl

%{
  	#include "ptx_parser.h"
	#include <stdlib.h>
	#include <string.h>
	#include <math.h>
	#include <vector>
	void syntax_not_implemented(yyscan_t yyscanner, ptx_recognizer* recognizer);
	int ptx_lex(YYSTYPE * yylval_param, yyscan_t yyscanner, ptx_recognizer* recognizer);
	int ptx_error( yyscan_t yyscanner, ptx_recognizer* recognizer, const char *s );
%}

%%

input:	/* empty */
	| input directive_statement
	| input function_defn
	| input function_decl
	;

function_defn: function_decl { recognizer->set_symtab($1); recognizer->func_header(".skip"); } statement_block { recognizer->end_function(); }
	| function_decl { recognizer->set_symtab($1); } block_spec_list { recognizer->func_header(".skip"); } statement_block { recognizer->end_function(); }
	;

block_spec: MAXNTID_DIRECTIVE INT_OPERAND {
                    recognizer->func_header_info_int(".maxntid", $2);
                    recognizer->maxnt_id($2, 1, 1); }
	| MAXNTID_DIRECTIVE INT_OPERAND COMMA INT_OPERAND {
                    recognizer->func_header_info_int(".maxntid", $2);
                    recognizer->func_header_info_int(",", $4);
                    recognizer->maxnt_id($2, $4, 1); }
	| MAXNTID_DIRECTIVE INT_OPERAND COMMA INT_OPERAND COMMA INT_OPERAND {recognizer->func_header_info_int(".maxntid", $2);
										recognizer->func_header_info_int(",", $4);
										recognizer->func_header_info_int(",", $6);
                                                                                recognizer->maxnt_id($2, $4, $6);}
	| MINNCTAPERSM_DIRECTIVE INT_OPERAND { recognizer->func_header_info_int(".minnctapersm", $2); printf("GPGPU-Sim PTX: Warning: .minnctapersm ignored. \n"); }
	| MAXNCTAPERSM_DIRECTIVE INT_OPERAND { recognizer->func_header_info_int(".maxnctapersm", $2); printf("GPGPU-Sim PTX: Warning: .maxnctapersm ignored. \n"); }
	| REQNTID_DIRECTIVE INT_OPERAND { recognizer->func_header_info_int(".reqntid", $2); printf("GPGPU-Sim PTX: Warning: .reqntid ignored. \n"); }
	| REQNTID_DIRECTIVE INT_OPERAND COMMA INT_OPERAND COMMA INT_OPERAND { recognizer->func_header_info_int(".reqntid", $2); printf("GPGPU-Sim PTX: Warning: .reqntid ignored. \n"); }
	| EXPLICITCLUSTER_DIRECTIVE { recognizer->func_header_info(".explicitcluster"); recognizer->set_explicit_cluster(); }
	| MAXCLUSTERRANK_DIRECTIVE INT_OPERAND {
	    recognizer->func_header_info_int(".maxclusterrank", $2);
	    recognizer->set_max_cluster_rank($2);
	  }
	| REQNCTAPERCLUSTER_DIRECTIVE INT_OPERAND {
	    recognizer->func_header_info_int(".reqnctapercluster", $2);
	    recognizer->set_req_cluster_dim($2, 1, 1);
	  }
	| REQNCTAPERCLUSTER_DIRECTIVE INT_OPERAND COMMA INT_OPERAND COMMA INT_OPERAND {
	    recognizer->func_header_info_int(".reqnctapercluster", $2);
	    recognizer->func_header_info_int(",", $4);
	    recognizer->func_header_info_int(",", $6);
	    recognizer->set_req_cluster_dim($2, $4, $6);
	  }
	;

block_spec_list: block_spec
	| block_spec_list block_spec
	;

function_decl: function_decl_header LEFT_PAREN { recognizer->start_function($1); recognizer->func_header_info("(");} param_entry RIGHT_PAREN {recognizer->func_header_info(")");} function_ident_param { $$ = recognizer->reset_symtab(); }
	| function_decl_header { recognizer->start_function($1); } function_ident_param { $$ = recognizer->reset_symtab(); }
	| function_decl_header { recognizer->start_function($1); recognizer->add_function_name(""); recognizer->g_func_decl=0; $$ = recognizer->reset_symtab(); }
	;

function_ident_param: IDENTIFIER { recognizer->add_function_name($1); } LEFT_PAREN {recognizer->func_header_info("(");} param_list RIGHT_PAREN { recognizer->g_func_decl=0; recognizer->func_header_info(")"); }
	| IDENTIFIER { recognizer->add_function_name($1); recognizer->g_func_decl=0; }
	;

function_decl_header: ENTRY_DIRECTIVE { $$ = 1; recognizer->g_func_decl=1; recognizer->func_header(".entry"); }
	| VISIBLE_DIRECTIVE ENTRY_DIRECTIVE { $$ = 1; recognizer->g_func_decl=1; recognizer->func_header(".entry"); }
	| WEAK_DIRECTIVE ENTRY_DIRECTIVE { $$ = 1; recognizer->g_func_decl=1; recognizer->func_header(".entry"); }
	| FUNC_DIRECTIVE { $$ = 0; recognizer->g_func_decl=1; recognizer->func_header(".func"); }
	| VISIBLE_DIRECTIVE FUNC_DIRECTIVE { $$ = 0; recognizer->g_func_decl=1; recognizer->func_header(".func"); }
	| WEAK_DIRECTIVE FUNC_DIRECTIVE { $$ = 0; recognizer->g_func_decl=1; recognizer->func_header(".func"); }
	| EXTERN_DIRECTIVE FUNC_DIRECTIVE { $$ = 2; recognizer->g_func_decl=1; recognizer->func_header(".func"); }
	| WEAK_DIRECTIVE FUNC_DIRECTIVE { $$ = 0; recognizer->g_func_decl=1; recognizer->func_header(".func"); }
	;

param_list: /*empty*/
	| param_entry { recognizer->add_directive(); }
	| param_list COMMA {recognizer->func_header_info(",");} param_entry { recognizer->add_directive(); }

param_entry: PARAM_DIRECTIVE { recognizer->add_space_spec(param_space_unclassified,0); } variable_spec ptr_spec identifier_spec { recognizer->add_function_arg(); }
	| REG_DIRECTIVE { recognizer->add_space_spec(reg_space,0); } variable_spec identifier_spec { recognizer->add_function_arg(); }

ptr_spec: /*empty*/
        | PTR_DIRECTIVE ptr_space_spec ptr_align_spec
        | PTR_DIRECTIVE ptr_align_spec

ptr_space_spec: GLOBAL_DIRECTIVE { recognizer->add_ptr_spec(global_space); }
              | LOCAL_DIRECTIVE  { recognizer->add_ptr_spec(local_space); }
              | SHARED_DIRECTIVE { recognizer->add_ptr_spec(shared_space); }
			  | CONST_DIRECTIVE { recognizer->add_ptr_spec(global_space); }

ptr_align_spec: ALIGN_DIRECTIVE INT_OPERAND

statement_block: LEFT_BRACE statement_list RIGHT_BRACE 

statement_list: directive_statement { recognizer->add_directive(); }
    | statement_list prototype_block {printf("Prototype statement detected. WARNING: this is not supported yet on GPGPU-SIM\n"); }
	| instruction_statement { recognizer->add_instruction(); }
	| statement_list directive_statement { recognizer->add_directive(); }
	| statement_list instruction_statement { recognizer->add_instruction(); }
	| statement_list {recognizer->start_inst_group();} statement_block {recognizer->end_inst_group();}
	| {recognizer->start_inst_group();} statement_block {recognizer->end_inst_group();}
	;

directive_statement: variable_declaration SEMI_COLON
	| VERSION_DIRECTIVE DOUBLE_OPERAND { recognizer->add_version_info($2, 0); }
	| VERSION_DIRECTIVE DOUBLE_OPERAND PLUS { recognizer->add_version_info($2,1); }
	| ADDRESS_SIZE_DIRECTIVE INT_OPERAND {
		// CRITICAL: 32-bit address size is no longer supported
		// Modern GPU configurations require 64-bit addressing due to:
		// - GLOBAL_HEAP_START = 0xC00000000 (48 GB)
		// - Large SM counts (e.g., RTX 5090 with 170 SMs)
		// - Expanded shared memory (1 MB per SM)
		// See docs/addressing_mode.md for details
		if ($2 != 64) {
			fprintf(stderr, "\n");
			fprintf(stderr, "================================================================================\n");
			fprintf(stderr, "GPGPU-Sim PTX: ERROR - 32-bit address size is not supported.\n");
			fprintf(stderr, "================================================================================\n");
			fprintf(stderr, "\n");
			fprintf(stderr, "Modern GPU configurations require .address_size 64 in PTX files.\n");
			fprintf(stderr, "\n");
			fprintf(stderr, "Found: .address_size %lld\n", $2);
			fprintf(stderr, "\n");
			fprintf(stderr, "Reason:\n");
			fprintf(stderr, "  - GLOBAL_HEAP_START = 0xC00000000 exceeds 32-bit range\n");
			fprintf(stderr, "  - Generic addressing with 170+ SMs requires 64-bit addresses\n");
			fprintf(stderr, "  - All ld/st/mma instructions use 64-bit address operands\n");
			fprintf(stderr, "\n");
			fprintf(stderr, "To fix: Recompile your CUDA code with nvcc (sm_70+) to generate 64-bit PTX\n");
			fprintf(stderr, "\n");
			fprintf(stderr, "See docs/addressing_mode.md for detailed explanation.\n");
			fprintf(stderr, "================================================================================\n");
			fflush(stderr);
			abort();
		}
	}
	| TARGET_DIRECTIVE IDENTIFIER COMMA IDENTIFIER { recognizer->target_header2($2,$4); }
	| TARGET_DIRECTIVE IDENTIFIER COMMA IDENTIFIER COMMA IDENTIFIER { recognizer->target_header3($2,$4,$6); }
	| TARGET_DIRECTIVE IDENTIFIER { recognizer->target_header($2); }
	| FILE_DIRECTIVE INT_OPERAND STRING { recognizer->add_file($2,$3); }
	| FILE_DIRECTIVE INT_OPERAND STRING COMMA INT_OPERAND COMMA INT_OPERAND { recognizer->add_file($2,$3); }
	| PRAGMA_DIRECTIVE STRING SEMI_COLON { recognizer->add_pragma($2); }
	| SECTION_DIRECTIVE DEBUG_DIRECTIVE { /* ignore debug sections */ }
	| function_decl SEMI_COLON {/*Do nothing*/}
	;

variable_declaration: variable_spec identifier_list { recognizer->add_variables(); }
	| variable_spec identifier_spec EQUALS initializer_list { recognizer->add_variables(); }
	| variable_spec identifier_spec EQUALS literal_operand { recognizer->add_variables(); }
	| CONSTPTR_DIRECTIVE IDENTIFIER COMMA IDENTIFIER COMMA INT_OPERAND { recognizer->add_constptr($2, $4, $6); }
	;

variable_spec: var_spec_list { recognizer->set_variable_type(); }

identifier_list: identifier_spec
	| identifier_list COMMA identifier_spec;

identifier_spec: IDENTIFIER { recognizer->add_identifier($1,0,NON_ARRAY_IDENTIFIER); recognizer->func_header_info($1);}
	| IDENTIFIER LEFT_ANGLE_BRACKET INT_OPERAND RIGHT_ANGLE_BRACKET { recognizer->func_header_info($1); recognizer->func_header_info_int("<", $3); recognizer->func_header_info(">");
		int i,lbase,l;
		char *id = NULL;
		lbase = strlen($1);
		for( i=0; i < $3; i++ ) { 
			l = lbase + (int)log10(i+1)+10;
			id = (char*) malloc(l);
			snprintf(id,l,"%s%u",$1,i);
			recognizer->add_identifier(id,0,NON_ARRAY_IDENTIFIER);
		}
		free($1);
	}
	| IDENTIFIER LEFT_SQUARE_BRACKET RIGHT_SQUARE_BRACKET { recognizer->add_identifier($1,0,ARRAY_IDENTIFIER_NO_DIM); recognizer->func_header_info($1); recognizer->func_header_info("["); recognizer->func_header_info("]");}
	| IDENTIFIER LEFT_SQUARE_BRACKET INT_OPERAND RIGHT_SQUARE_BRACKET { recognizer->add_identifier($1,$3,ARRAY_IDENTIFIER); recognizer->func_header_info($1); recognizer->func_header_info_int("[",$3); recognizer->func_header_info("]");}
	;

var_spec_list: var_spec 
	 | var_spec_list var_spec;

var_spec: space_spec 
	| variable_type_spec
	| align_spec
	| VISIBLE_DIRECTIVE
	| EXTERN_DIRECTIVE { recognizer->add_extern_spec(); }
    | WEAK_DIRECTIVE
	;

align_spec: ALIGN_DIRECTIVE INT_OPERAND { recognizer->add_alignment_spec($2); }

space_spec: REG_DIRECTIVE {  recognizer->add_space_spec(reg_space,0); }
	| SREG_DIRECTIVE  {  recognizer->add_space_spec(reg_space,0); }
	| addressable_spec
	;

addressable_spec: CONST_DIRECTIVE {  recognizer->add_space_spec(const_space,$1); }
	| GLOBAL_DIRECTIVE 	  {  recognizer->add_space_spec(global_space,0); }
	| LOCAL_DIRECTIVE 	  {  recognizer->add_space_spec(local_space,0); }
	| PARAM_DIRECTIVE 	  {  recognizer->add_space_spec(param_space_unclassified,0); }
	| SHARED_DIRECTIVE 	  {  recognizer->add_space_spec(shared_space,0); }
	| SSTARR_DIRECTIVE    {  recognizer->add_space_spec(sstarr_space,0); }
	| SURF_DIRECTIVE 	  {  recognizer->add_space_spec(surf_space,0); }
	| TEX_DIRECTIVE 	  {  recognizer->add_space_spec(tex_space,0); }
	;

// Declaration vectors belong to the type, not the next instruction's options.
variable_type_spec: scalar_type
	| variable_vector_spec scalar_type
	| scalar_type variable_vector_spec
	;

variable_vector_spec: V2_TYPE { recognizer->add_vector_spec(V2_TYPE); recognizer->func_header_info(".v2"); }
	| V4_TYPE { recognizer->add_vector_spec(V4_TYPE); recognizer->func_header_info(".v4"); }
	;

type_spec: scalar_type 
	|  vector_spec scalar_type 
	|  scalar_type vector_spec
	;

vector_spec:  V2_TYPE {  recognizer->add_option(V2_TYPE); recognizer->func_header_info(".v2");}
	| V3_TYPE     {  recognizer->add_option(V3_TYPE); recognizer->func_header_info(".v3");}
	| V4_TYPE     {  recognizer->add_option(V4_TYPE); recognizer->func_header_info(".v4");}
	| V8_TYPE     {  recognizer->add_option(V8_TYPE); recognizer->func_header_info(".v8");}
	;

scalar_type: S8_TYPE { recognizer->add_scalar_type_spec( S8_TYPE ); }
	| S16_TYPE   { recognizer->add_scalar_type_spec( S16_TYPE ); }
	| S32_TYPE   { recognizer->add_scalar_type_spec( S32_TYPE ); }
	| S64_TYPE   { recognizer->add_scalar_type_spec( S64_TYPE ); }
	| U8_TYPE    { recognizer->add_scalar_type_spec( U8_TYPE ); }
	| U16_TYPE   { recognizer->add_scalar_type_spec( U16_TYPE ); }
	| U32_TYPE   { recognizer->add_scalar_type_spec( U32_TYPE ); }
	| U64_TYPE   { recognizer->add_scalar_type_spec( U64_TYPE ); }
	| F16_TYPE   { recognizer->add_scalar_type_spec( F16_TYPE ); }
	| F16X2_TYPE { recognizer->add_scalar_type_spec( F16X2_TYPE ); }
	| BF16X2_TYPE { recognizer->add_scalar_type_spec( BF16X2_TYPE ); }
	| E4M3X2_TYPE { recognizer->add_scalar_type_spec(E4M3X2_TYPE); }
	| UE8M0X2_TYPE { recognizer->add_scalar_type_spec(UE8M0X2_TYPE); }
	| E2M1X2_TYPE { recognizer->add_scalar_type_spec(E2M1X2_TYPE); }
	| BF16_TYPE  { recognizer->add_scalar_type_spec( BF16_TYPE ); }
	| TF32_TYPE  { recognizer->add_scalar_type_spec( TF32_TYPE ); }
	| E4M3_TYPE  { recognizer->add_scalar_type_spec( E4M3_TYPE ); }
	| E5M2_TYPE  { recognizer->add_scalar_type_spec( E5M2_TYPE ); }
	| F32_TYPE   { recognizer->add_scalar_type_spec( F32_TYPE ); }
	| F32X2_TYPE { recognizer->add_scalar_type_spec( F32X2_TYPE ); }
	| F64_TYPE   { recognizer->add_scalar_type_spec( F64_TYPE ); }
	| FF64_TYPE   { recognizer->add_scalar_type_spec( FF64_TYPE ); }
	| B1_TYPE    { recognizer->add_scalar_type_spec( B1_TYPE );  }
	| B8_TYPE    { recognizer->add_scalar_type_spec( B8_TYPE );  }
	| B16_TYPE   { recognizer->add_scalar_type_spec( B16_TYPE ); }
	| B32_TYPE   { recognizer->add_scalar_type_spec( B32_TYPE ); }
	| B64_TYPE   { recognizer->add_scalar_type_spec( B64_TYPE ); }
	| BB64_TYPE   { recognizer->add_scalar_type_spec( BB64_TYPE ); }
	| BB128_TYPE   { recognizer->add_scalar_type_spec( BB128_TYPE ); }
	| PRED_TYPE  { recognizer->add_scalar_type_spec( PRED_TYPE ); }
	| TEXREF_TYPE  { recognizer->add_scalar_type_spec( TEXREF_TYPE ); }
	| SAMPLERREF_TYPE  { recognizer->add_scalar_type_spec( SAMPLERREF_TYPE ); }
	| SURFREF_TYPE  { recognizer->add_scalar_type_spec( SURFREF_TYPE ); }
	;

initializer_list: LEFT_BRACE literal_list RIGHT_BRACE { recognizer->add_array_initializer(); }
	| LEFT_BRACE initializer_list RIGHT_BRACE { syntax_not_implemented(scanner, recognizer); }

literal_list: literal_operand
	| literal_list COMMA literal_operand;

// TODO: This is currently hardcoded to handle and ignore one specific case
// that all prototype statements follow in the PTX from Pytorch. As a
// workaround, this parses and ignores both the prototype declaration 
// and calling of the prototype (which conveniently comes right after the 
// declaration for all cases.) This should be changed to handle both 
// declaring the prototype, and actually calling it.
prototype_block: prototype_decl prototype_call

prototype_decl: IDENTIFIER COLON CALLPROTOTYPE_DIRECTIVE LEFT_PAREN prototype_param RIGHT_PAREN IDENTIFIER LEFT_PAREN prototype_param RIGHT_PAREN SEMI_COLON 
	      
prototype_call: OPCODE LEFT_PAREN IDENTIFIER RIGHT_PAREN COMMA operand COMMA LEFT_PAREN IDENTIFIER RIGHT_PAREN COMMA IDENTIFIER SEMI_COLON
	      | OPCODE IDENTIFIER COMMA LEFT_PAREN IDENTIFIER RIGHT_PAREN COMMA IDENTIFIER SEMI_COLON

prototype_param: /* empty */
	       | PARAM_DIRECTIVE B64_TYPE IDENTIFIER
	       | PARAM_DIRECTIVE B32_TYPE IDENTIFIER

instruction_statement:  instruction SEMI_COLON
	| IDENTIFIER COLON { recognizer->add_label($1); }
	| pred_spec instruction SEMI_COLON;

instruction: opcode_spec LEFT_PAREN operand RIGHT_PAREN { recognizer->set_return(); } COMMA operand COMMA LEFT_PAREN operand_list RIGHT_PAREN
	| opcode_spec operand COMMA LEFT_PAREN operand_list RIGHT_PAREN
	| opcode_spec operand COMMA LEFT_PAREN RIGHT_PAREN
	| opcode_spec operand_list 
	| opcode_spec
	;

opcode_spec: OPCODE { recognizer->add_opcode($1); } option_list
	| OPCODE { recognizer->add_opcode($1); }

pred_spec: PRED IDENTIFIER  { recognizer->add_pred($2,0, -1); }
	| PRED EXCLAMATION IDENTIFIER { recognizer->add_pred($3,1, -1); }
	| PRED IDENTIFIER LT_OPTION  { recognizer->add_pred($2,0,1); }
	| PRED IDENTIFIER EQ_OPTION  { recognizer->add_pred($2,0,2); }
	| PRED IDENTIFIER LE_OPTION  { recognizer->add_pred($2,0,3); }
	| PRED IDENTIFIER NE_OPTION  { recognizer->add_pred($2,0,5); }
	| PRED IDENTIFIER GE_OPTION  { recognizer->add_pred($2,0,6); }
	| PRED IDENTIFIER EQU_OPTION  { recognizer->add_pred($2,0,10); }
	| PRED IDENTIFIER GTU_OPTION  { recognizer->add_pred($2,0,12); }
	| PRED IDENTIFIER NEU_OPTION  { recognizer->add_pred($2,0,13); }
	| PRED IDENTIFIER CF_OPTION  { recognizer->add_pred($2,0,17); }
	| PRED IDENTIFIER SF_OPTION  { recognizer->add_pred($2,0,19); }
	| PRED IDENTIFIER NSF_OPTION  { recognizer->add_pred($2,0,28); }
	;

option_list: option
	| option option_list ;

option: type_spec
	// Special rules for TMA to recognize .global as option, not directive.
	// TODO: Find clever way to do this.
	| CTA_OPTION GLOBAL_DIRECTIVE {
		recognizer->add_option(CTA_OPTION);
		recognizer->add_option(GLOBAL_OPTION);
	}
	| CLUSTER_OPTION GLOBAL_DIRECTIVE {
		recognizer->add_option(CLUSTER_OPTION);
		recognizer->add_option(GLOBAL_OPTION);
	}
	| GLOBAL_DIRECTIVE CTA_OPTION {
		recognizer->add_option(GLOBAL_OPTION);
		recognizer->add_option(CTA_OPTION);
	}
	| compare_spec
	| addressable_spec
	| rounding_mode
	| wmma_spec
	| mma_spec
	| prmt_spec 
	| SYNC_OPTION { recognizer->add_option(SYNC_OPTION); }
	| ARRIVE_OPTION { recognizer->add_option(ARRIVE_OPTION); }
	| NOINC_OPTION { recognizer->add_option(NOINC_OPTION); }
	| EXPECT_TX_OPTION { recognizer->add_option(EXPECT_TX_OPTION); }
	| COMPLETE_TX_OPTION { recognizer->add_option(COMPLETE_TX_OPTION); }
	| RED_OPTION { recognizer->add_option(RED_OPTION); }
	| INIT_OPTION { recognizer->add_option(INIT_OPTION); }
	| TRY_WAIT_OPTION { recognizer->add_option(TRY_WAIT_OPTION); }
	| TEST_WAIT_OPTION { recognizer->add_option(TEST_WAIT_OPTION); }
	| WAIT_OPTION { recognizer->add_option(WAIT_OPTION); }
	| PARITY_OPTION { recognizer->add_option(PARITY_OPTION); }
	| TMA_MBAR_COMPLETE_BYTES { recognizer->add_option(TMA_MBAR_COMPLETE_BYTES); }
	| COMMIT_GROUP_OPTION { recognizer->add_option(COMMIT_GROUP_OPTION); }
	| WAIT_GROUP_OPTION { recognizer->add_option(WAIT_GROUP_OPTION); }
	| LAUNCH_DEPENDENTS_OPTION { recognizer->add_option(LAUNCH_DEPENDENTS_OPTION); }
	| UNI_OPTION { recognizer->add_option(UNI_OPTION); }
	| WIDE_OPTION { recognizer->add_option(WIDE_OPTION); }
	| ANY_OPTION { recognizer->add_option(ANY_OPTION); }
	| ALL_OPTION { recognizer->add_option(ALL_OPTION); }
	| BALLOT_OPTION { recognizer->add_option(BALLOT_OPTION); }
	| GLOBAL_OPTION { recognizer->add_option(GLOBAL_OPTION); }
	| CTA_OPTION { recognizer->add_option(CTA_OPTION); }
	| SYS_OPTION { recognizer->add_option(SYS_OPTION); }
	| SC_OPTION { recognizer->add_option(SC_OPTION); }
	| GEOM_MODIFIER_1D { recognizer->add_option(GEOM_MODIFIER_1D); }
	| GEOM_MODIFIER_2D { recognizer->add_option(GEOM_MODIFIER_2D); }
	| GEOM_MODIFIER_3D { recognizer->add_option(GEOM_MODIFIER_3D); }
	| SAT_OPTION { recognizer->add_option(SAT_OPTION); }
	| RELU_OPTION { recognizer->add_option(RELU_OPTION); }
	| SATFINITE_OPTION { recognizer->add_option(SATFINITE_OPTION); recognizer->add_wgmma_option(SATFINITE_OPTION); }
	| WGMMA_SHAPE { recognizer->add_wgmma_option($1); }
	| FTZ_OPTION { recognizer->add_option(FTZ_OPTION); }
	| NEG_OPTION { recognizer->add_option(NEG_OPTION); }
	| APPROX_OPTION { recognizer->add_option(APPROX_OPTION); }
	| FULL_OPTION { recognizer->add_option(FULL_OPTION); }
	| EXIT_OPTION { recognizer->add_option(EXIT_OPTION); }
	| ABS_OPTION { recognizer->add_option(ABS_OPTION); }
	| atomic_operation_spec ;
	| TO_OPTION { recognizer->add_option(TO_OPTION); }
	| HALF_OPTION { recognizer->add_option(HALF_OPTION); }
	| EXTP_OPTION { recognizer->add_option(EXTP_OPTION); }
	| CA_OPTION { recognizer->add_option(CA_OPTION); }
	| CG_OPTION { recognizer->add_option(CG_OPTION); }
	| TENSOR_OPTION { recognizer->add_option(TENSOR_OPTION); }
	| DIM_1D_OPTION	{ recognizer->add_option(DIM_1D_OPTION); }
	| DIM_2D_OPTION { recognizer->add_option(DIM_2D_OPTION); }
	| DIM_3D_OPTION { recognizer->add_option(DIM_3D_OPTION); }
	| DIM_4D_OPTION { recognizer->add_option(DIM_4D_OPTION); }
	| DIM_5D_OPTION { recognizer->add_option(DIM_5D_OPTION); }
	| CS_OPTION { recognizer->add_option(CS_OPTION); }
	| LU_OPTION { recognizer->add_option(LU_OPTION); }
	| CV_OPTION { recognizer->add_option(CV_OPTION); }
	| WB_OPTION { recognizer->add_option(WB_OPTION); }
	| WT_OPTION { recognizer->add_option(WT_OPTION); }
	| NC_OPTION { recognizer->add_option(NC_OPTION); }
	| UP_OPTION { recognizer->add_option(UP_OPTION); }
	| DOWN_OPTION { recognizer->add_option(DOWN_OPTION); }
	| BFLY_OPTION { recognizer->add_option(BFLY_OPTION); }
	| IDX_OPTION { recognizer->add_option(IDX_OPTION); }
	| SHIFTAMT_OPTION { recognizer->add_option(SHIFTAMT_OPTION); }
	| WRAP_OPTION { recognizer->add_option(WRAP_OPTION); }
	| CLAMP_OPTION { recognizer->add_option(CLAMP_OPTION); }
	| LEFT_OPTION { recognizer->add_option(LEFT_OPTION); }
	| RIGHT_OPTION { recognizer->add_option(RIGHT_OPTION); }
	| REPLACE_OPTION { recognizer->add_option(REPLACE_OPTION); }
	| GATHER4_OPTION { recognizer->add_option(GATHER4_OPTION); }
	| TILE_OPTION { recognizer->add_option(TILE_OPTION); }
	| GLOBAL_ADDRESS_OPTION { recognizer->add_option(GLOBAL_ADDRESS_OPTION); }
	| RANK_OPTION { recognizer->add_option(RANK_OPTION); }
	| BOX_DIM_OPTION { recognizer->add_option(BOX_DIM_OPTION); }
	| GLOBAL_DIM_OPTION { recognizer->add_option(GLOBAL_DIM_OPTION); }
	| GLOBAL_STRIDE_OPTION { recognizer->add_option(GLOBAL_STRIDE_OPTION); }
	| ELEMENT_STRIDE_OPTION { recognizer->add_option(ELEMENT_STRIDE_OPTION); }
	| ELEMTYPE_OPTION { recognizer->add_option(ELEMTYPE_OPTION); }
	| INTERLEAVE_LAYOUT_OPTION { recognizer->add_option(INTERLEAVE_LAYOUT_OPTION); }
	| SWIZZLE_MODE_OPTION { recognizer->add_option(SWIZZLE_MODE_OPTION); }
	| SWIZZLE_ATOMICITY_OPTION { recognizer->add_option(SWIZZLE_ATOMICITY_OPTION); }
	| FILL_MODE_OPTION { recognizer->add_option(FILL_MODE_OPTION); }
	| CP_FENCEPROXY_OPTION { recognizer->add_option(CP_FENCEPROXY_OPTION); }
	| RELEASE_OPTION { recognizer->add_option(RELEASE_OPTION); }
	| RELAXED_OPTION { recognizer->add_option(RELAXED_OPTION); }
	| ACQ_REL_OPTION { recognizer->add_option(ACQ_REL_OPTION); }
	| ACQUIRE_OPTION { recognizer->add_option(ACQUIRE_OPTION); }
	| GPU_OPTION { recognizer->add_option(GPU_OPTION); }
	| L2_CACHE_HINT_OPTION { recognizer->add_option(L2_CACHE_HINT_OPTION); }
	| L2_OPTION { recognizer->add_option(L2_OPTION); }
	| L1_NO_ALLOCATE_OPTION { recognizer->add_option(L1_NO_ALLOCATE_OPTION); }
	| ALIGNED_OPTION { recognizer->add_option(ALIGNED_OPTION); }
	| B1024_TYPE { recognizer->add_option(B1024_TYPE); }
	| GENERIC_OPTION { recognizer->add_option(GENERIC_OPTION); }
	| PROXY_OPTION { recognizer->add_option(PROXY_OPTION); }
	| ASYNC_OPTION { recognizer->add_option(ASYNC_OPTION); }
	| WEAK_DIRECTIVE { recognizer->add_option(WEAK_DIRECTIVE); }
	| TENSORMAP_OPTION { recognizer->add_option(TENSORMAP_OPTION); }
	| READ_OPTION { recognizer->add_option(READ_OPTION); }
	| BULK_GROUP_OPTION { recognizer->add_option(BULK_GROUP_OPTION); }
	| CLUSTER_OPTION { recognizer->add_option(CLUSTER_OPTION); }
	| MULTICAST_CLUSTER_OPTION { recognizer->add_option(MULTICAST_CLUSTER_OPTION); }
	| CLC_MULTICAST_ALL_OPTION { recognizer->add_option(CLC_MULTICAST_ALL_OPTION); }
	| CLC_IS_CANCELED_OPTION { recognizer->add_option(CLC_IS_CANCELED_OPTION); }
	| CLC_GET_X_OPTION { recognizer->add_option(CLC_GET_X_OPTION); }
	| CLC_GET_Y_OPTION { recognizer->add_option(CLC_GET_Y_OPTION); }
	| CLC_GET_Z_OPTION { recognizer->add_option(CLC_GET_Z_OPTION); }
	| CLC_GET_XYZ_OPTION { recognizer->add_option(CLC_GET_XYZ_OPTION); }
	| INVAL_OPTION { recognizer->add_option(INVAL_OPTION); }
	| MBARRIER_INIT_OPTION { recognizer->add_option(MBARRIER_INIT_OPTION); }
	| M16N8_OPTION { recognizer->add_option(M16N8_OPTION); }
	| M8N8_OPTION { recognizer->add_option(M8N8_OPTION); }
	| TRANS_OPTION { recognizer->add_option(TRANS_OPTION); }
	| X1_OPTION { recognizer->add_option(X1_OPTION); }
	| X2_OPTION { recognizer->add_option(X2_OPTION); }
	| X4_OPTION { recognizer->add_option(X4_OPTION); }
	| X16_OPTION { recognizer->add_option(X16_OPTION); }
	| X32_OPTION { recognizer->add_option(X32_OPTION); }
	| X8_OPTION { recognizer->add_option(X8_OPTION); }
	| X64_OPTION { recognizer->add_option(X64_OPTION); }
	| X128_OPTION { recognizer->add_option(X128_OPTION); }
	| TCGEN05_SP_OPTION { recognizer->add_option(TCGEN05_SP_OPTION); }
	| TCGEN05_WS_OPTION { recognizer->add_option(TCGEN05_WS_OPTION); }
	| TCGEN05_ASHIFT_OPTION { recognizer->add_option(TCGEN05_ASHIFT_OPTION); }
	| TCGEN05_COLLECTOR_A_DISCARD_OPTION { recognizer->add_option(TCGEN05_COLLECTOR_A_DISCARD_OPTION); }
	| TCGEN05_COLLECTOR_A_FILL_OPTION { recognizer->add_option(TCGEN05_COLLECTOR_A_FILL_OPTION); }
	| TCGEN05_COLLECTOR_A_USE_OPTION { recognizer->add_option(TCGEN05_COLLECTOR_A_USE_OPTION); }
	| TCGEN05_COLLECTOR_A_LASTUSE_OPTION { recognizer->add_option(TCGEN05_COLLECTOR_A_LASTUSE_OPTION); }
	| TCGEN05_COLLECTOR_B0_DISCARD_OPTION { recognizer->add_option(TCGEN05_COLLECTOR_B0_DISCARD_OPTION); }
	| TCGEN05_COLLECTOR_B0_FILL_OPTION { recognizer->add_option(TCGEN05_COLLECTOR_B0_FILL_OPTION); }
	| TCGEN05_COLLECTOR_B0_USE_OPTION { recognizer->add_option(TCGEN05_COLLECTOR_B0_USE_OPTION); }
	| TCGEN05_COLLECTOR_B0_LASTUSE_OPTION { recognizer->add_option(TCGEN05_COLLECTOR_B0_LASTUSE_OPTION); }
	| TCGEN05_COLLECTOR_B1_DISCARD_OPTION { recognizer->add_option(TCGEN05_COLLECTOR_B1_DISCARD_OPTION); }
	| TCGEN05_COLLECTOR_B1_FILL_OPTION { recognizer->add_option(TCGEN05_COLLECTOR_B1_FILL_OPTION); }
	| TCGEN05_COLLECTOR_B1_USE_OPTION { recognizer->add_option(TCGEN05_COLLECTOR_B1_USE_OPTION); }
	| TCGEN05_COLLECTOR_B1_LASTUSE_OPTION { recognizer->add_option(TCGEN05_COLLECTOR_B1_LASTUSE_OPTION); }
	| TCGEN05_COLLECTOR_B2_DISCARD_OPTION { recognizer->add_option(TCGEN05_COLLECTOR_B2_DISCARD_OPTION); }
	| TCGEN05_COLLECTOR_B2_FILL_OPTION { recognizer->add_option(TCGEN05_COLLECTOR_B2_FILL_OPTION); }
	| TCGEN05_COLLECTOR_B2_USE_OPTION { recognizer->add_option(TCGEN05_COLLECTOR_B2_USE_OPTION); }
	| TCGEN05_COLLECTOR_B2_LASTUSE_OPTION { recognizer->add_option(TCGEN05_COLLECTOR_B2_LASTUSE_OPTION); }
	| TCGEN05_COLLECTOR_B3_DISCARD_OPTION { recognizer->add_option(TCGEN05_COLLECTOR_B3_DISCARD_OPTION); }
	| TCGEN05_COLLECTOR_B3_FILL_OPTION { recognizer->add_option(TCGEN05_COLLECTOR_B3_FILL_OPTION); }
	| TCGEN05_COLLECTOR_B3_USE_OPTION { recognizer->add_option(TCGEN05_COLLECTOR_B3_USE_OPTION); }
	| TCGEN05_COLLECTOR_B3_LASTUSE_OPTION { recognizer->add_option(TCGEN05_COLLECTOR_B3_LASTUSE_OPTION); }
	| TCGEN05_BLOCK_SCALE_OPTION { recognizer->add_option(TCGEN05_BLOCK_SCALE_OPTION); }
	| TCGEN05_BLOCK32_OPTION { recognizer->add_option(TCGEN05_BLOCK32_OPTION); }
	| TCGEN05_SCALE_VEC_1X_OPTION { recognizer->add_option(TCGEN05_SCALE_VEC_1X_OPTION); }
	| TCGEN05_SCALE_VEC_2X_OPTION { recognizer->add_option(TCGEN05_SCALE_VEC_2X_OPTION); }
	| TCGEN05_SCALE_VEC_4X_OPTION { recognizer->add_option(TCGEN05_SCALE_VEC_4X_OPTION); }
	| TCGEN05_BLOCK16_OPTION { recognizer->add_option(TCGEN05_BLOCK16_OPTION); }
	| TCGEN05_CTA_GROUP_1_OPTION { recognizer->add_option(TCGEN05_CTA_GROUP_1_OPTION); }
	| TCGEN05_CTA_GROUP_2_OPTION { recognizer->add_option(TCGEN05_CTA_GROUP_2_OPTION); }
	| TCGEN05_KIND_F16_OPTION { recognizer->add_option(TCGEN05_KIND_F16_OPTION); }
	| TCGEN05_KIND_TF32_OPTION { recognizer->add_option(TCGEN05_KIND_TF32_OPTION); }
	| TCGEN05_KIND_I8_OPTION { recognizer->add_option(TCGEN05_KIND_I8_OPTION); }
	| TCGEN05_KIND_F8F6F4_OPTION { recognizer->add_option(TCGEN05_KIND_F8F6F4_OPTION); }
	| TCGEN05_KIND_MXF8F6F4_OPTION { recognizer->add_option(TCGEN05_KIND_MXF8F6F4_OPTION); }
	| TCGEN05_KIND_MXF4_OPTION { recognizer->add_option(TCGEN05_KIND_MXF4_OPTION); }
	| TCGEN05_KIND_MXF4NVF4_OPTION { recognizer->add_option(TCGEN05_KIND_MXF4NVF4_OPTION); }
	| TCGEN05_MBARRIER_ARRIVE_ONE_OPTION { recognizer->add_option(TCGEN05_MBARRIER_ARRIVE_ONE_OPTION); }
	| TCGEN05_32X32B_OPTION { recognizer->add_option(TCGEN05_32X32B_OPTION); }
	| TCGEN05_128X256B_OPTION { recognizer->add_option(TCGEN05_128X256B_OPTION); }
	| TCGEN05_128X128B_OPTION { recognizer->add_option(TCGEN05_128X128B_OPTION); }
	| TCGEN05_64X128B_OPTION { recognizer->add_option(TCGEN05_64X128B_OPTION); }
	| TCGEN05_32X128B_OPTION { recognizer->add_option(TCGEN05_32X128B_OPTION); }
	| TCGEN05_16X256B_OPTION { recognizer->add_option(TCGEN05_16X256B_OPTION); }
	| TCGEN05_16X128B_OPTION { recognizer->add_option(TCGEN05_16X128B_OPTION); }
	| TCGEN05_16X64B_OPTION { recognizer->add_option(TCGEN05_16X64B_OPTION); }
	| TCGEN05_16X32BX2_OPTION { recognizer->add_option(TCGEN05_16X32BX2_OPTION); }
	| TCGEN05_4X256B_OPTION { recognizer->add_option(TCGEN05_4X256B_OPTION); }
	| TCGEN05_B8X16_OPTION { recognizer->add_option(TCGEN05_B8X16_OPTION); }
	| TCGEN05_B6X16_P32_OPTION { recognizer->add_option(TCGEN05_B6X16_P32_OPTION); }
	| TCGEN05_B4X16_P64_OPTION { recognizer->add_option(TCGEN05_B4X16_P64_OPTION); }
	| TCGEN05_WARPX4_OPTION { recognizer->add_option(TCGEN05_WARPX4_OPTION); }
	| TCGEN05_WARPX2_02_13_OPTION { recognizer->add_option(TCGEN05_WARPX2_02_13_OPTION); }
	| TCGEN05_WARPX2_01_23_OPTION { recognizer->add_option(TCGEN05_WARPX2_01_23_OPTION); }
	| TCGEN05_PACK_16B_OPTION { recognizer->add_option(TCGEN05_PACK_16B_OPTION); }
	| TCGEN05_UNPACK_16B_OPTION { recognizer->add_option(TCGEN05_UNPACK_16B_OPTION); }
	| TCGEN05_BEFORE_THREAD_SYNC_OPTION { recognizer->add_option(TCGEN05_BEFORE_THREAD_SYNC_OPTION); }
	| TCGEN05_AFTER_THREAD_SYNC_OPTION { recognizer->add_option(TCGEN05_AFTER_THREAD_SYNC_OPTION); }
	;

atomic_operation_spec: ATOMIC_AND { recognizer->add_option(ATOMIC_AND); }
	| ATOMIC_POPC { recognizer->add_option(ATOMIC_POPC); }
	| ATOMIC_OR { recognizer->add_option(ATOMIC_OR); }
	| ATOMIC_XOR { recognizer->add_option(ATOMIC_XOR); }
	| ATOMIC_CAS { recognizer->add_option(ATOMIC_CAS); }
	| ATOMIC_EXCH { recognizer->add_option(ATOMIC_EXCH); }
	| ATOMIC_ADD { recognizer->add_option(ATOMIC_ADD); }
	| ATOMIC_INC { recognizer->add_option(ATOMIC_INC); }
	| ATOMIC_DEC { recognizer->add_option(ATOMIC_DEC); }
	| ATOMIC_MIN { recognizer->add_option(ATOMIC_MIN); }
	| ATOMIC_MAX { recognizer->add_option(ATOMIC_MAX); }
	;

rounding_mode: floating_point_rounding_mode
	| integer_rounding_mode;


floating_point_rounding_mode: RN_OPTION { recognizer->add_option(RN_OPTION); }
	| RZ_OPTION { recognizer->add_option(RZ_OPTION); }
	| RM_OPTION { recognizer->add_option(RM_OPTION); }
	| RP_OPTION { recognizer->add_option(RP_OPTION); }
	;

integer_rounding_mode: RNI_OPTION { recognizer->add_option(RNI_OPTION); }
	| RZI_OPTION { recognizer->add_option(RZI_OPTION); }
	| RMI_OPTION { recognizer->add_option(RMI_OPTION); }
	| RPI_OPTION { recognizer->add_option(RPI_OPTION); }
	;

compare_spec:EQ_OPTION { recognizer->add_option(EQ_OPTION); }
	| NE_OPTION { recognizer->add_option(NE_OPTION); }
	| LT_OPTION { recognizer->add_option(LT_OPTION); }
	| LE_OPTION { recognizer->add_option(LE_OPTION); }
	| GT_OPTION { recognizer->add_option(GT_OPTION); }
	| GE_OPTION { recognizer->add_option(GE_OPTION); }
	| LO_OPTION { recognizer->add_option(LO_OPTION); }
	| LS_OPTION { recognizer->add_option(LS_OPTION); }
	| HI_OPTION { recognizer->add_option(HI_OPTION); }
	| HS_OPTION  { recognizer->add_option(HS_OPTION); }
	| EQU_OPTION { recognizer->add_option(EQU_OPTION); }
	| NEU_OPTION { recognizer->add_option(NEU_OPTION); }
	| LTU_OPTION { recognizer->add_option(LTU_OPTION); }
	| LEU_OPTION { recognizer->add_option(LEU_OPTION); }
	| GTU_OPTION { recognizer->add_option(GTU_OPTION); }
	| GEU_OPTION { recognizer->add_option(GEU_OPTION); }
	| NUM_OPTION { recognizer->add_option(NUM_OPTION); }
	| NAN_OPTION { recognizer->add_option(NAN_OPTION); }
	;

prmt_spec: PRMT_F4E_MODE { recognizer->add_option( PRMT_F4E_MODE); }
	|  PRMT_B4E_MODE { recognizer->add_option( PRMT_B4E_MODE); }
	|  PRMT_RC8_MODE { recognizer->add_option( PRMT_RC8_MODE); }
	|  PRMT_RC16_MODE{ recognizer->add_option( PRMT_RC16_MODE);}
	|  PRMT_ECL_MODE { recognizer->add_option( PRMT_ECL_MODE); }
	|  PRMT_ECR_MODE { recognizer->add_option( PRMT_ECR_MODE); }
	;

wmma_spec: WMMA_DIRECTIVE LAYOUT CONFIGURATION{recognizer->add_space_spec(global_space,0);recognizer->add_ptr_spec(global_space); recognizer->add_wmma_option($1);recognizer->add_wmma_option($2);recognizer->add_wmma_option($3);}
	| WMMA_DIRECTIVE LAYOUT LAYOUT CONFIGURATION{recognizer->add_wmma_option($1);recognizer->add_wmma_option($2);recognizer->add_wmma_option($3);recognizer->add_wmma_option($4);}
	;

mma_spec: CONFIGURATION LAYOUT LAYOUT scalar_type scalar_type scalar_type scalar_type{recognizer->add_mma_option($1);recognizer->add_mma_option($2);recognizer->add_mma_option($3);}
	;

vp_spec: WMMA_DIRECTIVE LAYOUT CONFIGURATION{recognizer->add_space_spec(global_space,0);recognizer->add_ptr_spec(global_space);recognizer->add_wmma_option($1);recognizer->add_wmma_option($2);recognizer->add_wmma_option($3);}
	| WMMA_DIRECTIVE LAYOUT LAYOUT CONFIGURATION{recognizer->add_wmma_option($1);recognizer->add_wmma_option($2);recognizer->add_wmma_option($3);recognizer->add_wmma_option($4);}
	;



operand_list: operand
	| operand COMMA operand_list;

operand: IDENTIFIER  { recognizer->add_scalar_operand( $1 ); }
	| EXCLAMATION IDENTIFIER { recognizer->add_neg_pred_operand( $2 ); }
	| MINUS IDENTIFIER  { recognizer->add_scalar_operand( $2 ); recognizer->change_operand_neg(); }
	| memory_operand
	| literal_operand
	| builtin_operand
	| vector_operand
	| MINUS vector_operand { recognizer->change_operand_neg(); }
	| tex_operand
	| IDENTIFIER PLUS INT_OPERAND { recognizer->add_address_operand($1,$3); }
	| IDENTIFIER LO_OPTION { recognizer->add_scalar_operand( $1 ); recognizer->change_operand_lohi(1);}
	| MINUS IDENTIFIER LO_OPTION { recognizer->add_scalar_operand( $2 ); recognizer->change_operand_lohi(1); recognizer->change_operand_neg();}
	| IDENTIFIER HI_OPTION { recognizer->add_scalar_operand( $1 ); recognizer->change_operand_lohi(2);}
	| MINUS IDENTIFIER HI_OPTION { recognizer->add_scalar_operand( $2 ); recognizer->change_operand_lohi(2); recognizer->change_operand_neg();}
	| IDENTIFIER PIPE IDENTIFIER { recognizer->add_2vector_operand($1,$3); recognizer->change_double_operand_type(-1);}
	| IDENTIFIER PIPE IDENTIFIER LO_OPTION { recognizer->add_2vector_operand($1,$3); recognizer->change_double_operand_type(-1); recognizer->change_operand_lohi(1);}
	| IDENTIFIER PIPE IDENTIFIER HI_OPTION { recognizer->add_2vector_operand($1,$3); recognizer->change_double_operand_type(-1); recognizer->change_operand_lohi(2);}
	| IDENTIFIER BACKSLASH IDENTIFIER { recognizer->add_2vector_operand($1,$3); recognizer->change_double_operand_type(-3);}
	| IDENTIFIER BACKSLASH IDENTIFIER LO_OPTION { recognizer->add_2vector_operand($1,$3); recognizer->change_double_operand_type(-3); recognizer->change_operand_lohi(1);}
	| IDENTIFIER BACKSLASH IDENTIFIER HI_OPTION { recognizer->add_2vector_operand($1,$3); recognizer->change_double_operand_type(-3); recognizer->change_operand_lohi(2);}
	;

vector_operand: LEFT_BRACE { recognizer->begin_vector_operand(); }
		vector_component vector_component_tail RIGHT_BRACE {
			recognizer->end_vector_operand();
		}
	;

vector_component: IDENTIFIER { recognizer->add_scalar_operand($1); }
		| INT_OPERAND { recognizer->add_literal_int($1); }
		| FLOAT_OPERAND { recognizer->add_literal_float($1); }
		| DOUBLE_OPERAND { recognizer->add_literal_double($1); }
	;

vector_component_tail: /* empty */
		| COMMA vector_component vector_component_tail
	;

tex_vector_operand: vector_operand;

tex_operand: LEFT_SQUARE_BRACKET IDENTIFIER COMMA { recognizer->add_scalar_operand($2); }
		tex_vector_operand 
	     RIGHT_SQUARE_BRACKET
	;

builtin_operand: SPECIAL_REGISTER DIMENSION_MODIFIER { recognizer->add_builtin_operand($1,$2); }
        | SPECIAL_REGISTER { recognizer->add_builtin_operand($1,-1); }
	;

memory_operand : LEFT_SQUARE_BRACKET address_expression RIGHT_SQUARE_BRACKET { recognizer->add_memory_operand(); }
	| IDENTIFIER LEFT_SQUARE_BRACKET address_expression RIGHT_SQUARE_BRACKET { recognizer->add_memory_operand(); recognizer->change_memory_addr_space($1); }
	| IDENTIFIER LEFT_SQUARE_BRACKET literal_operand RIGHT_SQUARE_BRACKET { recognizer->change_memory_addr_space($1); }
	| IDENTIFIER LEFT_SQUARE_BRACKET twin_operand RIGHT_SQUARE_BRACKET { recognizer->change_memory_addr_space($1); recognizer->add_memory_operand();}
        | MINUS memory_operand { recognizer->change_operand_neg(); }
	;

twin_operand : IDENTIFIER PLUS IDENTIFIER { recognizer->add_double_operand($1,$3); recognizer->change_double_operand_type(1); }
	| IDENTIFIER PLUS IDENTIFIER LO_OPTION { recognizer->add_double_operand($1,$3); recognizer->change_double_operand_type(1); recognizer->change_operand_lohi(1); }
	| IDENTIFIER PLUS IDENTIFIER HI_OPTION { recognizer->add_double_operand($1,$3); recognizer->change_double_operand_type(1); recognizer->change_operand_lohi(2); }
	| IDENTIFIER PLUS EQUALS IDENTIFIER  { recognizer->add_double_operand($1,$4); recognizer->change_double_operand_type(2); }
	| IDENTIFIER PLUS EQUALS IDENTIFIER LO_OPTION { recognizer->add_double_operand($1,$4); recognizer->change_double_operand_type(2); recognizer->change_operand_lohi(1); }
	| IDENTIFIER PLUS EQUALS IDENTIFIER HI_OPTION { recognizer->add_double_operand($1,$4); recognizer->change_double_operand_type(2); recognizer->change_operand_lohi(2); }
	| IDENTIFIER PLUS EQUALS INT_OPERAND  { recognizer->add_address_operand($1,$4); recognizer->change_double_operand_type(3); }
	;

literal_operand : INT_OPERAND { recognizer->add_literal_int($1); }
	| FLOAT_OPERAND { recognizer->add_literal_float($1); }
	| DOUBLE_OPERAND { recognizer->add_literal_double($1); }
	;

address_expression: IDENTIFIER { recognizer->add_address_operand($1,0); }
	| IDENTIFIER LO_OPTION { recognizer->add_address_operand($1,0); recognizer->change_operand_lohi(1);}
	| IDENTIFIER HI_OPTION { recognizer->add_address_operand($1,0); recognizer->change_operand_lohi(2); }
	| IDENTIFIER PLUS INT_OPERAND { recognizer->add_address_operand($1,$3); }
	| INT_OPERAND { recognizer->add_address_operand2($1); }
	;

%%

void syntax_not_implemented(yyscan_t yyscanner, ptx_recognizer* recognizer)
{
	printf("Parse error (%s): this syntax is not (yet) implemented:\n", recognizer->gpgpu_ctx->g_filename);
	ptx_error(yyscanner, recognizer, NULL);
	abort();
}
