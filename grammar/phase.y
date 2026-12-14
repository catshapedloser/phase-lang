/* Phase Programming Language — Official GNU Bison 2.3 LALR(1) Grammar
 * Matches docs/GRAMMAR.md 1:1. Zero shift/reduce, zero reduce/reduce conflicts.
 */

%{
#include <stdio.h>
int yylex(void);
void yyerror(const char *s);
%}

%token IDENT INT_LIT FLOAT_LIT STR_LIT CHAR_LIT
%token KW_TRUE KW_FALSE KW_MOD KW_USE KW_PUB KW_FN KW_LET KW_MUT KW_STRUCT KW_ENUM KW_TYPE
%token KW_CONST KW_EXTERN KW_IF KW_ELSE KW_MATCH KW_FOR KW_IN KW_WHILE KW_PAR KW_REDUCE
%token KW_REGION KW_RETURN KW_BREAK KW_CONTINUE KW_REQUIRES KW_ENSURES KW_INVARIANT
%token KW_ASSERT KW_UNSAFE KW_LIN KW_AFF KW_COPY KW_TENSOR KW_MPS KW_QREG KW_QBIT
%token KW_QKERNEL KW_ALLOC KW_CONTRACT KW_AS KW_SOA KW_TABLE
%token ARROW FAT_ARROW DOTDOT DOTDOTEQ COLONCOLON
%token PLUS_EQ MINUS_EQ STAR_EQ SLASH_EQ
%token OR_OR AND_AND EQ_EQ NEQ LE GE LSHIFT RSHIFT
%token SEMI

%nonassoc DOTDOT DOTDOTEQ
%left OR_OR
%left AND_AND
%nonassoc EQ_EQ NEQ '<' LE '>' GE
%left '|'
%left '^'
%left '&'
%left LSHIFT RSHIFT
%left '+' '-'
%left '*' '/' '%' '@'
%right UNARY_PREC

%start program

%%

program
    : items
    ;

items
    : /* empty */
    | items item
    | items SEMI
    ;

item
    : opt_attrs opt_pub item_body
    ;

opt_attrs
    : /* empty */
    | attr_list
    ;

attr_list
    : attr
    | attr_list attr
    ;

attr
    : '#' attr_name opt_attr_args
    ;

attr_name
    : IDENT
    | KW_MPS
    | KW_SOA
    ;

opt_attr_args
    : /* empty */
    | '(' arg_list ')'
    ;

opt_pub
    : /* empty */
    | KW_PUB
    ;

item_body
    : KW_MOD IDENT SEMI
    | KW_USE use_path SEMI
    | KW_CONST IDENT ':' type '=' expr SEMI
    | KW_TYPE IDENT opt_type_params '=' type SEMI
    | opt_mode KW_STRUCT IDENT opt_type_params '{' opt_fields '}'
    | opt_mode KW_SOA KW_TABLE IDENT opt_type_params '{' opt_soa_fields '}'
    | opt_mode KW_ENUM IDENT opt_type_params '{' opt_variants '}'
    | fn_decl
    | qkernel_decl
    | extern_decl
    ;

use_path
    : path
    | path COLONCOLON '{' ident_list '}'
    ;

path
    : IDENT
    | path COLONCOLON IDENT
    ;

ident_list
    : IDENT
    | ident_list ',' IDENT
    ;

opt_ident_list
    : /* empty */
    | ident_list
    ;

opt_mode
    : /* empty */
    | KW_LIN
    | KW_AFF
    | KW_COPY
    ;

opt_type_params
    : /* empty */
    | '<' type_param_list '>'
    ;

type_param_list
    : type_param
    | type_param_list ',' type_param
    ;

type_param
    : opt_mode IDENT opt_bound
    | '@' IDENT
    ;

opt_bound
    : /* empty */
    | ':' IDENT
    ;

sep
    : ','
    | SEMI
    ;

opt_sep
    : /* empty */
    | sep
    ;

opt_fields
    : /* empty */
    | field_list opt_sep
    ;

field_list
    : field
    | field_list sep field
    ;

field
    : opt_attrs opt_pub IDENT ':' type
    ;

opt_soa_fields
    : /* empty */
    | soa_field_list opt_sep
    ;

soa_field_list
    : soa_field
    | soa_field_list sep soa_field
    ;

soa_field
    : opt_soa_locality opt_pub IDENT ':' type
    ;

opt_soa_locality
    : /* empty */
    | '@' IDENT
    ;

opt_variants
    : /* empty */
    | variant_list opt_sep
    ;

variant_list
    : variant
    | variant_list sep variant
    ;

variant
    : IDENT
    | IDENT '(' type_list ')'
    ;

opt_comma
    : /* empty */
    | ','
    ;

extern_decl
    : KW_EXTERN STR_LIT fn_sig SEMI
    | KW_EXTERN STR_LIT '{' extern_sigs '}'
    ;

extern_sigs
    : /* empty */
    | extern_sigs fn_sig SEMI
    | extern_sigs SEMI
    ;

fn_decl
    : fn_sig opt_contracts block
    ;

fn_sig
    : KW_FN IDENT opt_type_params '(' opt_params ')' opt_in_region opt_ret_type
    ;

qkernel_decl
    : KW_QKERNEL IDENT '(' opt_params ')' opt_ret_type opt_contracts block
    ;

opt_params
    : /* empty */
    | param_list opt_comma
    ;

param_list
    : param
    | param_list ',' param
    ;

param
    : opt_mut IDENT ':' type
    ;

opt_mut
    : /* empty */
    | KW_MUT
    ;

opt_ret_type
    : /* empty */
    | ARROW type
    ;

opt_fn_ret_type
    : /* empty */
    | ARROW inner_type
    ;

opt_region_tag
    : /* empty */
    | '@' IDENT
    ;

opt_contracts
    : /* empty */
    | opt_contracts contract_clause
    ;

contract_clause
    : KW_REQUIRES expr
    | KW_ENSURES expr
    ;

const_dim
    : INT_LIT
    | IDENT
    | '(' expr ')'
    ;

type
    : opt_mode base_type opt_region_tag
    ;

base_type
    : path opt_type_args
    | KW_QBIT
    | KW_QREG '<' const_dim '>'
    | KW_TENSOR '<' type '>' '[' expr_list ']'
    | KW_MPS '<' type '>' '[' expr SEMI expr ']'
    | '&' ref_inner
    | '&' KW_MUT ref_inner
    | '*' inner_type
    | '*' KW_MUT inner_type
    | '[' type SEMI expr ']'
    | '(' ')'
    | '(' type_list ')'
    | KW_FN opt_region_tag '(' opt_type_list ')' opt_fn_ret_type
    ;

inner_type
    : opt_mode base_type
    ;

ref_inner
    : '[' type opt_array_len ']'
    | opt_mode non_bracket_base_type
    ;

non_bracket_base_type
    : path opt_type_args
    | KW_QBIT
    | KW_QREG '<' const_dim '>'
    | KW_TENSOR '<' type '>' '[' expr_list ']'
    | KW_MPS '<' type '>' '[' expr SEMI expr ']'
    | '&' ref_inner
    | '&' KW_MUT ref_inner
    | '*' inner_type
    | '*' KW_MUT inner_type
    | '(' ')'
    | '(' type_list ')'
    | KW_FN opt_region_tag '(' opt_type_list ')' opt_fn_ret_type
    ;

opt_array_len
    : /* empty */
    | SEMI expr
    ;

opt_type_args
    : /* empty */
    | '<' type_list '>'
    ;

opt_type_list
    : /* empty */
    | type_list
    ;

type_list
    : type
    | type_list ',' type
    ;

cast_type
    : path
    | '*' cast_type
    | '*' KW_MUT cast_type
    | '(' type ')'
    ;

block
    : '{' block_stmts '}'
    ;

block_stmts
    : /* empty */
    | stmt_seq
    | stmt_seq tail_stmt
    | tail_stmt
    ;

stmt_seq
    : stmt
    | stmt_seq stmt
    ;

stmt
    : SEMI
    | tail_stmt SEMI
    | attr_list loop_or_par_stmt
    | loop_or_par_stmt
    | KW_WHILE expr block
    | KW_UNSAFE block
    ;

tail_stmt
    : KW_LET opt_mut pattern opt_type_annot '=' expr
    | attr_list KW_LET opt_mut pattern opt_type_annot '=' expr
    | unary_expr assign_op expr
    | KW_RETURN opt_expr
    | KW_BREAK opt_expr
    | KW_CONTINUE
    | KW_INVARIANT expr
    | KW_ASSERT expr
    | expr
    ;

loop_or_par_stmt
    : KW_PAR block
    | KW_PAR KW_FOR IDENT KW_IN expr block
    | KW_FOR IDENT KW_IN expr block
    ;

opt_type_annot
    : /* empty */
    | ':' type
    ;

opt_expr
    : /* empty */
    | expr
    ;

pattern
    : path
    | path '(' pattern_list ')'
    | '(' pattern_list ')'
    | '_'
    | INT_LIT
    | CHAR_LIT
    | KW_TRUE
    | KW_FALSE
    ;

pattern_list
    : pattern
    | pattern_list ',' pattern
    ;

assign_op
    : '='
    | PLUS_EQ
    | MINUS_EQ
    | STAR_EQ
    | SLASH_EQ
    ;

expr
    : bin_expr
    | if_expr
    | match_expr
    | par_reduce_expr
    | closure_expr
    ;

bin_expr
    : cast_expr
    | bin_expr DOTDOT bin_expr
    | bin_expr DOTDOTEQ bin_expr
    | bin_expr OR_OR bin_expr
    | bin_expr AND_AND bin_expr
    | bin_expr EQ_EQ bin_expr
    | bin_expr NEQ bin_expr
    | bin_expr '<' bin_expr
    | bin_expr LE bin_expr
    | bin_expr '>' bin_expr
    | bin_expr GE bin_expr
    | bin_expr '|' bin_expr
    | bin_expr '^' bin_expr
    | bin_expr '&' bin_expr
    | bin_expr LSHIFT bin_expr
    | bin_expr RSHIFT bin_expr
    | bin_expr '+' bin_expr
    | bin_expr '-' bin_expr
    | bin_expr '*' bin_expr
    | bin_expr '/' bin_expr
    | bin_expr '%' bin_expr
    | bin_expr '@' bin_expr
    ;

cast_expr
    : unary_expr
    | cast_expr KW_AS cast_type
    ;

unary_expr
    : postfix_expr
    | '!' unary_expr %prec UNARY_PREC
    | '-' unary_expr %prec UNARY_PREC
    | '*' unary_expr %prec UNARY_PREC
    | '&' unary_expr %prec UNARY_PREC
    | '&' KW_MUT unary_expr %prec UNARY_PREC
    ;

postfix_expr
    : primary_expr
    | postfix_expr '.' IDENT
    | postfix_expr '(' opt_arg_list ')'
    | postfix_expr '(' opt_arg_list ')' KW_IN IDENT
    | postfix_expr '[' expr_list ']'
    ;

primary_expr
    : INT_LIT
    | FLOAT_LIT
    | STR_LIT
    | CHAR_LIT
    | KW_TRUE
    | KW_FALSE
    | path
    | '(' ')'
    | '(' expr ')'
    | '(' expr ',' expr_list ')'
    | '[' opt_expr_list ']'
    | block
    | KW_REGION IDENT block
    | KW_ALLOC '<' type '>' '(' expr ')' opt_in_region
    | KW_QREG '<' const_dim '>' '(' ')'
    | KW_TENSOR '<' type '>' '[' expr_list ']' '(' opt_arg_list ')'
    | KW_MPS '<' type '>' '[' expr SEMI expr ']' '(' opt_arg_list ')'
    | KW_CONTRACT '(' contract_terms ARROW '[' opt_ident_list ']' ')'
    ;

opt_in_region
    : /* empty */
    | KW_IN IDENT
    ;

contract_terms
    : contract_term
    | contract_terms '*' contract_term
    ;

contract_term
    : IDENT '[' ident_list ']'
    ;

if_expr
    : KW_IF expr block
    | KW_IF expr block KW_ELSE block
    | KW_IF expr block KW_ELSE if_expr
    ;

match_expr
    : KW_MATCH expr '{' opt_match_arms '}'
    ;

opt_match_arms
    : /* empty */
    | match_arm_list opt_sep
    ;

match_arm_list
    : match_arm
    | match_arm_list sep match_arm
    ;

match_arm
    : pattern FAT_ARROW expr
    ;

par_reduce_expr
    : KW_PAR KW_REDUCE '(' reduce_op ',' expr ')' KW_FOR IDENT KW_IN expr block
    ;

reduce_op
    : '+'
    | '*'
    | '&'
    | '|'
    | '^'
    | IDENT
    ;

closure_expr
    : OR_OR expr
    | '|' closure_param_list '|' expr
    ;

closure_param_list
    : IDENT
    | closure_param_list ',' IDENT
    ;

opt_arg_list
    : /* empty */
    | arg_list opt_comma
    ;

arg_list
    : arg
    | arg_list ',' arg
    ;

arg
    : expr
    | IDENT ':' expr
    ;

opt_expr_list
    : /* empty */
    | expr_list opt_comma
    ;

expr_list
    : expr
    | expr_list ',' expr
    ;

%%
