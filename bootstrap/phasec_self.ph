// Self-hosted Phase Compiler (Stage 1 Bootstrap Core)
// Written 100% in Phase with zero external dependencies and zero-GC region arenas.
// Pipeline:
//   1. Lexer: bytes (&[u8]) -> SoA token table (kind, start, len, val)
//   2. Parser: recursive-descent + precedence climbing -> SoA AST arena
//   3. Typechecker & Static Prover: scope resolution, arity checks, const div-by-zero proof
//   4. IR Lowerer & Embedded Stack VM: lowers AST to bytecode IR, computes FNV-1a64 checksum, executes
//   5. Bootstrap Modes:
//        self_lex   - lexes a built-in compiler self-test program, parses, checks, proves, lowers, runs
//        suite      - runs 6 positive + negative compiler verification programs end-to-end
//        file       - lexes & counts tokens/keywords/braces on bootstrap/phasec_self.ph itself

// Token kinds
// 0  = EOF
// 1  = INT
// 2  = IDENT
// 3  = STRING
// 10 = KW_FN       11 = KW_PUB      12 = KW_LET      13 = KW_MUT
// 14 = KW_RETURN   15 = KW_IF       16 = KW_ELSE     17 = KW_WHILE
// 18 = KW_FOR      19 = KW_IN       20 = KW_TRUE     21 = KW_FALSE
// 22 = KW_REGION   23 = KW_ALLOC    24 = KW_REQUIRES 25 = KW_ASSERT
// 26 = KW_AS       27 = KW_ENSURES
// 40 = PLUS (+)    41 = MINUS (-)   42 = STAR (*)    43 = SLASH (/)   44 = PERCENT (%)
// 45 = EQ (=)      46 = EQEQ (==)   47 = NE (!=)     48 = LT (<)      49 = LE (<=)
// 50 = GT (>)      51 = GE (>=)     52 = ARROW (->)  53 = DOTDOT (..)
// 54 = AND (&&)    55 = OR (||)     56 = PLUSEQ (+=) 57 = MINUSEQ (-=)
// 58 = AMP (&)     59 = BANG (!)
// 60 = LPAREN (()  61 = RPAREN ())  62 = LBRACE ({)  63 = RBRACE (})
// 64 = LBRACK ([)  65 = RBRACK (])  66 = COMMA (,)   67 = COLON (:)
// 68 = SEMI (;)    69 = DOT (.)
// 99 = UNKNOWN

// AST node kinds
// 1 = NODE_INT(val)
// 2 = NODE_VAR(name_start, name_len)
// 3 = NODE_BINOP(op, lhs, rhs)
// 4 = NODE_NEG(expr)
// 5 = NODE_CALL(name_start, name_len, args_start, arg_count)
// 10 = STMT_LET(name_start, name_len, expr)
// 11 = STMT_ASSIGN(name_start, name_len, expr)
// 12 = STMT_RETURN(expr)
// 13 = STMT_IF(cond, then_start, then_len, else_start_or_neg)
// 14 = STMT_WHILE(cond, body_start, body_len)
// 15 = STMT_EXPR(expr)
// 20 = FN_DEF(name_start, name_len, param_start, param_count)

// Bytecode opcodes (stack VM)
// 1 = OP_CONST(val)
// 2 = OP_LOAD(slot)
// 3 = OP_STORE(slot)
// 4 = OP_ADD
// 5 = OP_SUB
// 6 = OP_MUL
// 7 = OP_DIV
// 8 = OP_MOD
// 9 = OP_NEG
// 10 = OP_EQ
// 11 = OP_NE
// 12 = OP_LT
// 13 = OP_LE
// 14 = OP_GT
// 15 = OP_GE
// 16 = OP_JMP(target)
// 17 = OP_JZ(target)
// 18 = OP_CALL(fn_idx, arg_count)
// 19 = OP_RET
// 20 = OP_POP

// Error codes
// 0  = OK
// 1  = E_LEX_UNKNOWN
// 2  = E_PARSE_UNEXPECTED
// 3  = E_PARSE_EXPECTED_IDENT
// 4  = E_PARSE_EXPECTED_DELIM
// 5  = E_TYPE_UNDEF_VAR
// 6  = E_TYPE_UNDEF_FN
// 7  = E_TYPE_ARITY_MISMATCH
// 8  = E_PROOF_DIV_BY_ZERO
// 9  = E_CAPACITY

pub fn is_space(b: u8) -> bool {
  b == 32u8 || b == 9u8 || b == 10u8 || b == 13u8
}

pub fn is_digit(b: u8) -> bool {
  b >= 48u8 && b <= 57u8
}

pub fn is_alpha(b: u8) -> bool {
  (b >= 65u8 && b <= 90u8) || (b >= 97u8 && b <= 122u8) || b == 95u8
}

pub fn is_alnum(b: u8) -> bool {
  is_alpha(b) || is_digit(b)
}

pub fn fnv_byte(h: i64, b: i64) -> i64 {
  let prime: i64 = 1099511628211
  let masked: i64 = 4294967295
  ((h ^ b) * prime) & masked
}

pub fn fnv_word(h: i64, v: i64) -> i64 {
  let mut acc: i64 = h
  acc = fnv_byte(acc, v & 255)
  acc = fnv_byte(acc, (v >> 8) & 255)
  acc = fnv_byte(acc, (v >> 16) & 255)
  acc = fnv_byte(acc, (v >> 24) & 255)
  acc
}

pub fn span_is_main(src: &[u8], start: usize, len: usize) -> bool {
  len == 4 && src[start] == 109u8 && src[start + 1] == 97u8 && src[start + 2] == 105u8 && src[start + 3] == 110u8
}

pub fn span_eq_span(src: &[u8], s1: usize, l1: usize, s2: usize, l2: usize) -> bool {
  if l1 != l2 {
    return false
  }
  for i in 0..l1 {
    if src[s1 + i] != src[s2 + i] {
      return false
    }
  }
  true
}

pub fn classify_keyword(src: &[u8], start: usize, len: usize) -> i64 {
  if len == 2 {
    let b0 = src[start]
    let b1 = src[start + 1]
    if b0 == 102u8 && b1 == 110u8 { return 10 } // fn
    if b0 == 105u8 && b1 == 102u8 { return 15 } // if
    if b0 == 105u8 && b1 == 110u8 { return 19 } // in
    if b0 == 97u8 && b1 == 115u8 { return 26 }  // as
    return 2
  }
  if len == 3 {
    let b0 = src[start]
    let b1 = src[start + 1]
    let b2 = src[start + 2]
    if b0 == 112u8 && b1 == 117u8 && b2 == 98u8 { return 11 }  // pub
    if b0 == 108u8 && b1 == 101u8 && b2 == 116u8 { return 12 } // let
    if b0 == 109u8 && b1 == 117u8 && b2 == 116u8 { return 13 } // mut
    if b0 == 102u8 && b1 == 111u8 && b2 == 114u8 { return 18 } // for
    return 2
  }
  if len == 4 {
    let b0 = src[start]
    let b1 = src[start + 1]
    let b2 = src[start + 2]
    let b3 = src[start + 3]
    if b0 == 101u8 && b1 == 108u8 && b2 == 115u8 && b3 == 101u8 { return 16 } // else
    if b0 == 116u8 && b1 == 114u8 && b2 == 117u8 && b3 == 101u8 { return 20 } // true
    return 2
  }
  if len == 5 {
    let b0 = src[start]
    let b1 = src[start + 1]
    let b2 = src[start + 2]
    let b3 = src[start + 3]
    let b4 = src[start + 4]
    if b0 == 119u8 && b1 == 104u8 && b2 == 105u8 && b3 == 108u8 && b4 == 101u8 { return 17 } // while
    if b0 == 102u8 && b1 == 97u8 && b2 == 108u8 && b3 == 115u8 && b4 == 101u8 { return 21 }  // false
    if b0 == 97u8 && b1 == 108u8 && b2 == 108u8 && b3 == 111u8 && b4 == 99u8 { return 23 }   // alloc
    return 2
  }
  if len == 6 {
    let b0 = src[start]
    let b1 = src[start + 1]
    let b2 = src[start + 2]
    let b3 = src[start + 3]
    let b4 = src[start + 4]
    let b5 = src[start + 5]
    if b0 == 114u8 && b1 == 101u8 && b2 == 116u8 && b3 == 117u8 && b4 == 114u8 && b5 == 110u8 { return 14 } // return
    if b0 == 114u8 && b1 == 101u8 && b2 == 103u8 && b3 == 105u8 && b4 == 111u8 && b5 == 110u8 { return 22 } // region
    if b0 == 97u8 && b1 == 115u8 && b2 == 115u8 && b3 == 101u8 && b4 == 114u8 && b5 == 116u8 { return 25 }  // assert
    return 2
  }
  if len == 7 {
    let b0 = src[start]
    let b1 = src[start + 1]
    let b2 = src[start + 2]
    let b3 = src[start + 3]
    let b4 = src[start + 4]
    let b5 = src[start + 5]
    let b6 = src[start + 6]
    if b0 == 101u8 && b1 == 110u8 && b2 == 115u8 && b3 == 117u8 && b4 == 114u8 && b5 == 101u8 && b6 == 115u8 { return 27 } // ensures
    return 2
  }
  if len == 8 {
    let b0 = src[start]
    let b1 = src[start + 1]
    let b2 = src[start + 2]
    let b3 = src[start + 3]
    let b4 = src[start + 4]
    let b5 = src[start + 5]
    let b6 = src[start + 6]
    let b7 = src[start + 7]
    if b0 == 114u8 && b1 == 101u8 && b2 == 113u8 && b3 == 117u8 && b4 == 105u8 && b5 == 114u8 && b6 == 101u8 && b7 == 115u8 { return 24 } // requires
    return 2
  }
  2
}

pub fn lex_source(
  src: &[u8],
  src_len: usize,
  tok_kind: &mut [i64],
  tok_start: &mut [usize],
  tok_len: &mut [usize],
  tok_val: &mut [i64],
  max_toks: usize
) -> i64 {
  let mut pos: usize = 0
  let mut ntok: usize = 0

  while pos < src_len {
    let b = src[pos]
    if is_space(b) {
      pos += 1
    } else if b == 47u8 && pos + 1 < src_len && src[pos + 1] == 47u8 {
      // line comment //
      pos += 2
      while pos < src_len && src[pos] != 10u8 {
        pos += 1
      }
    } else if b == 47u8 && pos + 1 < src_len && src[pos + 1] == 42u8 {
      // block comment /* ... */
      pos += 2
      while pos + 1 < src_len {
        if src[pos] == 42u8 && src[pos + 1] == 47u8 {
          pos += 2
          break
        }
        pos += 1
      }
    } else if ntok + 1 >= max_toks {
      return -9
    } else if is_alpha(b) {
      let start = pos
      pos += 1
      while pos < src_len && is_alnum(src[pos]) {
        pos += 1
      }
      let tlen = pos - start
      let kw = classify_keyword(src, start, tlen)
      tok_kind[ntok] = kw
      tok_start[ntok] = start
      tok_len[ntok] = tlen
      tok_val[ntok] = 0
      ntok += 1
    } else if is_digit(b) {
      let start = pos
      let mut val: i64 = 0
      while pos < src_len && is_digit(src[pos]) {
        val = val * 10 + (src[pos] - 48u8) as i64
        pos += 1
      }
      // skip optional type suffix like u8, i64, usize, f32
      while pos < src_len && is_alnum(src[pos]) {
        pos += 1
      }
      tok_kind[ntok] = 1
      tok_start[ntok] = start
      tok_len[ntok] = pos - start
      tok_val[ntok] = val
      ntok += 1
    } else if b == 34u8 {
      // string literal
      let start = pos
      pos += 1
      while pos < src_len {
        if src[pos] == 92u8 && pos + 1 < src_len {
          pos += 2
        } else if src[pos] == 34u8 {
          pos += 1
          break
        } else {
          pos += 1
        }
      }
      tok_kind[ntok] = 3
      tok_start[ntok] = start
      tok_len[ntok] = pos - start
      tok_val[ntok] = 0
      ntok += 1
    } else {
      let start = pos
      let mut kind: i64 = 99
      let mut adv: usize = 1
      let next_b: u8 = if pos + 1 < src_len { src[pos + 1] } else { 0u8 }

      if b == 43u8 {
        if next_b == 61u8 { kind = 56; adv = 2 } else { kind = 40 }
      } else if b == 45u8 {
        if next_b == 62u8 { kind = 52; adv = 2 }
        else if next_b == 61u8 { kind = 57; adv = 2 }
        else { kind = 41 }
      } else if b == 42u8 { kind = 42 }
      else if b == 47u8 { kind = 43 }
      else if b == 37u8 { kind = 44 }
      else if b == 61u8 {
        if next_b == 61u8 { kind = 46; adv = 2 } else { kind = 45 }
      } else if b == 33u8 {
        if next_b == 61u8 { kind = 47; adv = 2 } else { kind = 59 }
      } else if b == 60u8 {
        if next_b == 61u8 { kind = 49; adv = 2 } else { kind = 48 }
      } else if b == 62u8 {
        if next_b == 61u8 { kind = 51; adv = 2 } else if next_b == 62u8 { kind = 72; adv = 2 } else { kind = 50 }
      } else if b == 38u8 {
        if next_b == 38u8 { kind = 54; adv = 2 } else { kind = 58 }
      } else if b == 124u8 { if next_b == 124u8 { kind = 55; adv = 2 } else { kind = 71 } }
      else if b == 94u8 { kind = 70 }
      else if b == 40u8 { kind = 60 }
      else if b == 41u8 { kind = 61 }
      else if b == 123u8 { kind = 62 }
      else if b == 125u8 { kind = 63 }
      else if b == 91u8 { kind = 64 }
      else if b == 93u8 { kind = 65 }
      else if b == 44u8 { kind = 66 }
      else if b == 58u8 { kind = 67 }
      else if b == 59u8 { kind = 68 }
      else if b == 46u8 {
        if next_b == 46u8 { kind = 53; adv = 2 } else { kind = 69 }
      }

      tok_kind[ntok] = kind
      tok_start[ntok] = start
      tok_len[ntok] = adv
      tok_val[ntok] = 0
      ntok += 1
      pos += adv
    }
  }

  tok_kind[ntok] = 0
  tok_start[ntok] = src_len
  tok_len[ntok] = 0
  tok_val[ntok] = 0
  ntok as i64
}

pub fn token_checksum(tok_kind: &[i64], tok_val: &[i64], ntok: usize) -> i64 {
  let mut h: i64 = 2166136261
  for i in 0..ntok {
    h = fnv_word(h, tok_kind[i])
    h = fnv_word(h, tok_val[i])
  }
  h
}

pub fn op_prec(tok_k: i64) -> i64 {
  if tok_k == 42 || tok_k == 43 || tok_k == 44 { return 30 } // * / %
  if tok_k == 40 || tok_k == 41 { return 20 }                // + -
  if tok_k == 46 || tok_k == 47 || tok_k == 48 || tok_k == 49 || tok_k == 50 || tok_k == 51 { return 10 } // cmp
  0
}

pub fn alloc_node(
  ast_kind: &mut [i64],
  ast_a: &mut [i64],
  ast_b: &mut [i64],
  ast_c: &mut [i64],
  ast_d: &mut [i64],
  state: &mut [i64],
  kind: i64,
  a: i64,
  b: i64,
  c: i64,
  d: i64
) -> i64 {
  let idx = state[1] as usize
  if idx >= ast_kind.len {
    state[2] = 9
    return -1
  }
  ast_kind[idx] = kind
  ast_a[idx] = a
  ast_b[idx] = b
  ast_c[idx] = c
  ast_d[idx] = d
  state[1] = (idx + 1) as i64
  idx as i64
}

// state[0] = tok_pos
// state[1] = ast_count
// state[2] = error_code
// state[3] = arg_pool_count
// state[4] = stmt_pool_count
// state[5] = param_pool_count

pub fn parse_expr(
  tok_kind: &[i64],
  tok_start: &[usize],
  tok_len: &[usize],
  tok_val: &[i64],
  ast_kind: &mut [i64],
  ast_a: &mut [i64],
  ast_b: &mut [i64],
  ast_c: &mut [i64],
  ast_d: &mut [i64],
  arg_pool: &mut [i64],
  state: &mut [i64],
  min_prec: i64
) -> i64 {
  if state[2] != 0 { return -1 }
  let pos = state[0] as usize
  let tk = tok_kind[pos]
  let mut lhs: i64 = -1

  if tk == 1 {
    state[0] = (pos + 1) as i64
    lhs = alloc_node(ast_kind, ast_a, ast_b, ast_c, ast_d, state, 1, tok_val[pos], 0, 0, 0)
  } else if tk == 41 {
    // unary minus
    state[0] = (pos + 1) as i64
    let inner = parse_expr(tok_kind, tok_start, tok_len, tok_val, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, state, 40)
    lhs = alloc_node(ast_kind, ast_a, ast_b, ast_c, ast_d, state, 4, inner, 0, 0, 0)
  } else if tk == 60 {
    // parenthesized expression
    state[0] = (pos + 1) as i64
    lhs = parse_expr(tok_kind, tok_start, tok_len, tok_val, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, state, 1)
    let p2 = state[0] as usize
    if tok_kind[p2] != 61 {
      state[2] = 4
      return -1
    }
    state[0] = (p2 + 1) as i64
  } else if tk == 2 {
    let name_s = tok_start[pos] as i64
    let name_l = tok_len[pos] as i64
    state[0] = (pos + 1) as i64
    let next_p = state[0] as usize
    if tok_kind[next_p] == 60 {
      // function call: buffer arg node IDs in a local region so nested calls
      // never interleave their arguments into this call's arg_pool slice.
      state[0] = (next_p + 1) as i64
      let mut count: usize = 0
      region call_args_reg {
        let local_args = alloc<i64>(16) in call_args_reg
        let p_check = state[0] as usize
        if tok_kind[p_check] != 61 {
          let mut reading = true
          while reading {
            let ae = parse_expr(tok_kind, tok_start, tok_len, tok_val, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, state, 1)
            if state[2] != 0 { return -1 }
            if count >= 16 {
              state[2] = 9
              return -1
            }
            local_args[count] = ae
            count += 1
            let pa = state[0] as usize
            if tok_kind[pa] == 66 {
              state[0] = (pa + 1) as i64
            } else {
              reading = false
            }
          }
        }
        let pe = state[0] as usize
        if tok_kind[pe] != 61 {
          state[2] = 4
          return -1
        }
        state[0] = (pe + 1) as i64
        let pool_start = state[3] as usize
        if pool_start + count >= arg_pool.len {
          state[2] = 9
          return -1
        }
        for i in 0..count {
          arg_pool[pool_start + i] = local_args[i]
        }
        state[3] = (pool_start + count) as i64
        lhs = alloc_node(ast_kind, ast_a, ast_b, ast_c, ast_d, state, 5, name_s, name_l, pool_start as i64, count as i64)
      }
    } else {
      lhs = alloc_node(ast_kind, ast_a, ast_b, ast_c, ast_d, state, 2, name_s, name_l, 0, 0)
    }
  } else {
    state[2] = 2
    return -1
  }

  let mut looping = true
  while looping {
    if state[2] != 0 { return -1 }
    let cp = state[0] as usize
    let op_tok = tok_kind[cp]
    let prec = op_prec(op_tok)
    if prec < min_prec || prec == 0 {
      looping = false
    } else {
      state[0] = (cp + 1) as i64
      let rhs = parse_expr(tok_kind, tok_start, tok_len, tok_val, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, state, prec + 1)
      lhs = alloc_node(ast_kind, ast_a, ast_b, ast_c, ast_d, state, 3, op_tok, lhs, rhs, 0)
    }
  }
  lhs
}

pub fn parse_block(
  tok_kind: &[i64],
  tok_start: &[usize],
  tok_len: &[usize],
  tok_val: &[i64],
  ast_kind: &mut [i64],
  ast_a: &mut [i64],
  ast_b: &mut [i64],
  ast_c: &mut [i64],
  ast_d: &mut [i64],
  arg_pool: &mut [i64],
  stmt_pool: &mut [i64],
  state: &mut [i64],
  out_start: &mut [i64],
  out_len: &mut [i64],
  slot: usize
) {
  let lp = state[0] as usize
  if tok_kind[lp] != 62 {
    state[2] = 4
    return
  }
  state[0] = (lp + 1) as i64

  // collect up to 32 stmt node IDs on local arena slice
  region tmp_blk {
    let local_ids = alloc<i64>(64) in tmp_blk
    let mut count: usize = 0

    let mut running = true
    while running {
      if state[2] != 0 { return }
      let p = state[0] as usize
      let tk = tok_kind[p]
      if tk == 63 {
        state[0] = (p + 1) as i64
        running = false
      } else if tk == 0 {
        state[2] = 4
        return
      } else {
        let mut snode: i64 = -1
        if tk == 12 {
          // let [mut] name [: ty] = expr ;
          state[0] = (p + 1) as i64
          let p1 = state[0] as usize
          if tok_kind[p1] == 13 { state[0] = (p1 + 1) as i64 }
          let pn = state[0] as usize
          if tok_kind[pn] != 2 { state[2] = 3; return }
          let ns = tok_start[pn] as i64
          let nl = tok_len[pn] as i64
          state[0] = (pn + 1) as i64
          let pc = state[0] as usize
          if tok_kind[pc] == 67 {
            // skip : type
            state[0] = (pc + 2) as i64
          }
          let peq = state[0] as usize
          if tok_kind[peq] != 45 { state[2] = 4; return }
          state[0] = (peq + 1) as i64
          let ex = parse_expr(tok_kind, tok_start, tok_len, tok_val, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, state, 1)
          let ps = state[0] as usize
          if tok_kind[ps] == 68 { state[0] = (ps + 1) as i64 }
          snode = alloc_node(ast_kind, ast_a, ast_b, ast_c, ast_d, state, 10, ns, nl, ex, 0)
        } else if tk == 14 {
          // return expr ;
          state[0] = (p + 1) as i64
          let ex = parse_expr(tok_kind, tok_start, tok_len, tok_val, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, state, 1)
          let ps = state[0] as usize
          if tok_kind[ps] == 68 { state[0] = (ps + 1) as i64 }
          snode = alloc_node(ast_kind, ast_a, ast_b, ast_c, ast_d, state, 12, ex, 0, 0, 0)
        } else if tk == 15 {
          // if cond { ... } [else { ... }]
          state[0] = (p + 1) as i64
          let cond = parse_expr(tok_kind, tok_start, tok_len, tok_val, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, state, 1)
          let ts_buf = alloc<i64>(2) in tmp_blk
          let tl_buf = alloc<i64>(2) in tmp_blk
          ts_buf[0] = 0; ts_buf[1] = 0; tl_buf[0] = 0; tl_buf[1] = 0
          parse_block(tok_kind, tok_start, tok_len, tok_val, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, stmt_pool, state, ts_buf, tl_buf, 0)
          if state[2] != 0 { return }
          let pe = state[0] as usize
          let mut es: i64 = -1
          let mut el: i64 = 0
          if tok_kind[pe] == 16 {
            state[0] = (pe + 1) as i64
            parse_block(tok_kind, tok_start, tok_len, tok_val, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, stmt_pool, state, ts_buf, tl_buf, 1)
            if state[2] != 0 { return }
            es = ts_buf[1]
            el = tl_buf[1]
          }
          // pack else_start and else_len via helper node or reuse ast_d for else_len
          let else_ref = if es >= 0 {
            alloc_node(ast_kind, ast_a, ast_b, ast_c, ast_d, state, 99, es, el, 0, 0)
          } else {
            -1
          }
          snode = alloc_node(ast_kind, ast_a, ast_b, ast_c, ast_d, state, 13, cond, ts_buf[0], tl_buf[0], else_ref)
        } else if tk == 17 {
          // while cond { ... }
          state[0] = (p + 1) as i64
          let cond = parse_expr(tok_kind, tok_start, tok_len, tok_val, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, state, 1)
          let bs_buf = alloc<i64>(1) in tmp_blk
          let bl_buf = alloc<i64>(1) in tmp_blk
          parse_block(tok_kind, tok_start, tok_len, tok_val, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, stmt_pool, state, bs_buf, bl_buf, 0)
          if state[2] != 0 { return }
          snode = alloc_node(ast_kind, ast_a, ast_b, ast_c, ast_d, state, 14, cond, bs_buf[0], bl_buf[0], 0)
        } else if tk == 2 && tok_kind[p + 1] == 45 {
          // assign: name = expr ;
          let ns = tok_start[p] as i64
          let nl = tok_len[p] as i64
          state[0] = (p + 2) as i64
          let ex = parse_expr(tok_kind, tok_start, tok_len, tok_val, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, state, 1)
          let ps = state[0] as usize
          if tok_kind[ps] == 68 { state[0] = (ps + 1) as i64 }
          snode = alloc_node(ast_kind, ast_a, ast_b, ast_c, ast_d, state, 11, ns, nl, ex, 0)
        } else {
          let ex = parse_expr(tok_kind, tok_start, tok_len, tok_val, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, state, 1)
          let ps = state[0] as usize
          if tok_kind[ps] == 68 { state[0] = (ps + 1) as i64 }
          snode = alloc_node(ast_kind, ast_a, ast_b, ast_c, ast_d, state, 15, ex, 0, 0, 0)
        }
        if count >= 64 { state[2] = 9; return }
        local_ids[count] = snode
        count += 1
      }
    }

    let pool_start = state[4] as usize
    if pool_start + count >= stmt_pool.len {
      state[2] = 9
      return
    }
    for i in 0..count {
      stmt_pool[pool_start + i] = local_ids[i]
    }
    state[4] = (pool_start + count) as i64
    out_start[slot] = pool_start as i64
    out_len[slot] = count as i64
  }
}

pub fn lookup_fn(src: &[u8], fn_ns: &[i64], fn_nl: &[i64], fn_cnt: usize, ns: i64, nl: i64) -> i64 {
  for i in 0..fn_cnt {
    if span_eq_span(src, fn_ns[i] as usize, fn_nl[i] as usize, ns as usize, nl as usize) {
      return i as i64
    }
  }
  -1
}

pub fn lookup_sym(src: &[u8], sym_ns: &[i64], sym_nl: &[i64], sym_cnt: usize, ns: i64, nl: i64) -> i64 {
  let mut i: usize = sym_cnt
  while i > 0 {
    i -= 1
    if span_eq_span(src, sym_ns[i] as usize, sym_nl[i] as usize, ns as usize, nl as usize) {
      return i as i64
    }
  }
  -1
}

pub fn check_and_lower_expr(
  src: &[u8],
  ast_kind: &[i64],
  ast_a: &[i64],
  ast_b: &[i64],
  ast_c: &[i64],
  ast_d: &[i64],
  arg_pool: &[i64],
  fn_ns: &[i64],
  fn_nl: &[i64],
  fn_argc: &[i64],
  fn_cnt: usize,
  sym_ns: &[i64],
  sym_nl: &[i64],
  sym_cnt: usize,
  bc_op: &mut [i64],
  bc_a: &mut [i64],
  bc_b: &mut [i64],
  meta: &mut [i64],
  node: i64
) {
  // meta[0] = bc_len, meta[1] = err_code, meta[2] = proofs_passed
  if meta[1] != 0 || node < 0 { return }
  let n = node as usize
  let k = ast_kind[n]

  if k == 1 {
    let pc = meta[0] as usize
    bc_op[pc] = 1; bc_a[pc] = ast_a[n]; bc_b[pc] = 0
    meta[0] = (pc + 1) as i64
  } else if k == 2 {
    let slot = lookup_sym(src, sym_ns, sym_nl, sym_cnt, ast_a[n], ast_b[n])
    if slot < 0 { meta[1] = 5; return }
    let pc = meta[0] as usize
    bc_op[pc] = 2; bc_a[pc] = slot; bc_b[pc] = 0
    meta[0] = (pc + 1) as i64
  } else if k == 4 {
    check_and_lower_expr(src, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, fn_ns, fn_nl, fn_argc, fn_cnt, sym_ns, sym_nl, sym_cnt, bc_op, bc_a, bc_b, meta, ast_a[n])
    if meta[1] != 0 { return }
    let pc = meta[0] as usize
    bc_op[pc] = 9; bc_a[pc] = 0; bc_b[pc] = 0
    meta[0] = (pc + 1) as i64
  } else if k == 3 {
    let op_tok = ast_a[n]
    let lhs = ast_b[n]
    let rhs = ast_c[n]
    check_and_lower_expr(src, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, fn_ns, fn_nl, fn_argc, fn_cnt, sym_ns, sym_nl, sym_cnt, bc_op, bc_a, bc_b, meta, lhs)
    check_and_lower_expr(src, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, fn_ns, fn_nl, fn_argc, fn_cnt, sym_ns, sym_nl, sym_cnt, bc_op, bc_a, bc_b, meta, rhs)
    if meta[1] != 0 { return }
    // Static division/modulo-by-zero proof
    if op_tok == 43 || op_tok == 44 {
      let rn = rhs as usize
      if ast_kind[rn] == 1 {
        if ast_a[rn] == 0 {
          meta[1] = 8 // E_PROOF_DIV_BY_ZERO
          return
        }
        meta[2] += 1 // proven non-zero constant divisor
      }
    }
    let mut bcop: i64 = 4
    if op_tok == 40 { bcop = 4 }
    else if op_tok == 41 { bcop = 5 }
    else if op_tok == 42 { bcop = 6 }
    else if op_tok == 43 { bcop = 7 }
    else if op_tok == 44 { bcop = 8 }
    else if op_tok == 46 { bcop = 10 }
    else if op_tok == 47 { bcop = 11 }
    else if op_tok == 48 { bcop = 12 }
    else if op_tok == 49 { bcop = 13 }
    else if op_tok == 50 { bcop = 14 }
    else if op_tok == 51 { bcop = 15 }
    let pc = meta[0] as usize
    bc_op[pc] = bcop; bc_a[pc] = 0; bc_b[pc] = 0
    meta[0] = (pc + 1) as i64
  } else if k == 5 {
    let fidx = lookup_fn(src, fn_ns, fn_nl, fn_cnt, ast_a[n], ast_b[n])
    if fidx < 0 { meta[1] = 6; return }
    let ac = ast_d[n]
    if ac != fn_argc[fidx as usize] { meta[1] = 7; return }
    let astart = ast_c[n] as usize
    for i in 0..(ac as usize) {
      check_and_lower_expr(src, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, fn_ns, fn_nl, fn_argc, fn_cnt, sym_ns, sym_nl, sym_cnt, bc_op, bc_a, bc_b, meta, arg_pool[astart + i])
      if meta[1] != 0 { return }
    }
    let pc = meta[0] as usize
    bc_op[pc] = 18; bc_a[pc] = fidx; bc_b[pc] = ac
    meta[0] = (pc + 1) as i64
    meta[2] += 1 // proven call arity
  }
}

pub fn check_and_lower_block(
  src: &[u8],
  ast_kind: &[i64],
  ast_a: &[i64],
  ast_b: &[i64],
  ast_c: &[i64],
  ast_d: &[i64],
  arg_pool: &[i64],
  stmt_pool: &[i64],
  fn_ns: &[i64],
  fn_nl: &[i64],
  fn_argc: &[i64],
  fn_cnt: usize,
  sym_ns: &mut [i64],
  sym_nl: &mut [i64],
  bc_op: &mut [i64],
  bc_a: &mut [i64],
  bc_b: &mut [i64],
  meta: &mut [i64],
  blk_start: usize,
  blk_len: usize
) {
  // meta[3] = sym_cnt
  for i in 0..blk_len {
    if meta[1] != 0 { return }
    let snode = stmt_pool[blk_start + i] as usize
    let sk = ast_kind[snode]
    if sk == 10 {
      // let name = expr
      check_and_lower_expr(src, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, fn_ns, fn_nl, fn_argc, fn_cnt, sym_ns, sym_nl, meta[3] as usize, bc_op, bc_a, bc_b, meta, ast_c[snode])
      if meta[1] != 0 { return }
      let slot = meta[3] as usize
      sym_ns[slot] = ast_a[snode]
      sym_nl[slot] = ast_b[snode]
      meta[3] = (slot + 1) as i64
      let pc = meta[0] as usize
      bc_op[pc] = 3; bc_a[pc] = slot as i64; bc_b[pc] = 0
      meta[0] = (pc + 1) as i64
    } else if sk == 11 {
      // assign name = expr
      let slot = lookup_sym(src, sym_ns, sym_nl, meta[3] as usize, ast_a[snode], ast_b[snode])
      if slot < 0 { meta[1] = 5; return }
      check_and_lower_expr(src, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, fn_ns, fn_nl, fn_argc, fn_cnt, sym_ns, sym_nl, meta[3] as usize, bc_op, bc_a, bc_b, meta, ast_c[snode])
      if meta[1] != 0 { return }
      let pc = meta[0] as usize
      bc_op[pc] = 3; bc_a[pc] = slot; bc_b[pc] = 0
      meta[0] = (pc + 1) as i64
    } else if sk == 12 {
      // return expr
      check_and_lower_expr(src, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, fn_ns, fn_nl, fn_argc, fn_cnt, sym_ns, sym_nl, meta[3] as usize, bc_op, bc_a, bc_b, meta, ast_a[snode])
      if meta[1] != 0 { return }
      let pc = meta[0] as usize
      bc_op[pc] = 19; bc_a[pc] = 0; bc_b[pc] = 0
      meta[0] = (pc + 1) as i64
    } else if sk == 13 {
      // if cond { then } [else { els }]
      check_and_lower_expr(src, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, fn_ns, fn_nl, fn_argc, fn_cnt, sym_ns, sym_nl, meta[3] as usize, bc_op, bc_a, bc_b, meta, ast_a[snode])
      if meta[1] != 0 { return }
      let jz_pc = meta[0] as usize
      bc_op[jz_pc] = 17; bc_a[jz_pc] = 0; bc_b[jz_pc] = 0
      meta[0] = (jz_pc + 1) as i64
      check_and_lower_block(src, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, stmt_pool, fn_ns, fn_nl, fn_argc, fn_cnt, sym_ns, sym_nl, bc_op, bc_a, bc_b, meta, ast_b[snode] as usize, ast_c[snode] as usize)
      let else_ref = ast_d[snode]
      if else_ref >= 0 {
        let jmp_pc = meta[0] as usize
        bc_op[jmp_pc] = 16; bc_a[jmp_pc] = 0; bc_b[jmp_pc] = 0
        meta[0] = (jmp_pc + 1) as i64
        bc_a[jz_pc] = meta[0]
        let er = else_ref as usize
        check_and_lower_block(src, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, stmt_pool, fn_ns, fn_nl, fn_argc, fn_cnt, sym_ns, sym_nl, bc_op, bc_a, bc_b, meta, ast_a[er] as usize, ast_b[er] as usize)
        bc_a[jmp_pc] = meta[0]
      } else {
        bc_a[jz_pc] = meta[0]
      }
    } else if sk == 14 {
      // while cond { body }
      let loop_start = meta[0]
      check_and_lower_expr(src, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, fn_ns, fn_nl, fn_argc, fn_cnt, sym_ns, sym_nl, meta[3] as usize, bc_op, bc_a, bc_b, meta, ast_a[snode])
      if meta[1] != 0 { return }
      let jz_pc = meta[0] as usize
      bc_op[jz_pc] = 17; bc_a[jz_pc] = 0; bc_b[jz_pc] = 0
      meta[0] = (jz_pc + 1) as i64
      check_and_lower_block(src, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, stmt_pool, fn_ns, fn_nl, fn_argc, fn_cnt, sym_ns, sym_nl, bc_op, bc_a, bc_b, meta, ast_b[snode] as usize, ast_c[snode] as usize)
      let back_pc = meta[0] as usize
      bc_op[back_pc] = 16; bc_a[back_pc] = loop_start; bc_b[back_pc] = 0
      meta[0] = (back_pc + 1) as i64
      bc_a[jz_pc] = meta[0]
    } else if sk == 15 {
      check_and_lower_expr(src, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, fn_ns, fn_nl, fn_argc, fn_cnt, sym_ns, sym_nl, meta[3] as usize, bc_op, bc_a, bc_b, meta, ast_a[snode])
      if meta[1] != 0 { return }
      let pc = meta[0] as usize
      bc_op[pc] = 20; bc_a[pc] = 0; bc_b[pc] = 0
      meta[0] = (pc + 1) as i64
    }
  }
}

pub fn run_vm(
  bc_op: &[i64],
  bc_a: &[i64],
  bc_b: &[i64],
  fn_entry: &[i64],
  main_idx: usize
) -> i64 {
  region vm {
    let stack = alloc<i64>(256) in vm
    let locals = alloc<i64>(1024) in vm
    let ret_pc = alloc<i64>(64) in vm
    let ret_base = alloc<i64>(64) in vm
    let mut sp: usize = 0
    let mut fp: usize = 0
    let mut cp: usize = 0
    let mut pc: usize = fn_entry[main_idx] as usize
    let mut steps: i64 = 0

    while steps < 200000 {
      steps += 1
      let op = bc_op[pc]
      let a = bc_a[pc]
      let b = bc_b[pc]
      pc += 1
      if op == 1 {
        stack[sp] = a; sp += 1
      } else if op == 2 {
        stack[sp] = locals[fp + (a as usize)]; sp += 1
      } else if op == 3 {
        sp -= 1; locals[fp + (a as usize)] = stack[sp]
      } else if op == 4 {
        sp -= 1; let r = stack[sp]; sp -= 1; stack[sp] = stack[sp] + r; sp += 1
      } else if op == 5 {
        sp -= 1; let r = stack[sp]; sp -= 1; stack[sp] = stack[sp] - r; sp += 1
      } else if op == 6 {
        sp -= 1; let r = stack[sp]; sp -= 1; stack[sp] = stack[sp] * r; sp += 1
      } else if op == 7 {
        sp -= 1; let r = stack[sp]; sp -= 1; stack[sp] = stack[sp] / r; sp += 1
      } else if op == 8 {
        sp -= 1; let r = stack[sp]; sp -= 1; stack[sp] = stack[sp] % r; sp += 1
      } else if op == 9 {
        sp -= 1; stack[sp] = 0 - stack[sp]; sp += 1
      } else if op == 10 {
        sp -= 1; let r = stack[sp]; sp -= 1; stack[sp] = if stack[sp] == r { 1 } else { 0 }; sp += 1
      } else if op == 11 {
        sp -= 1; let r = stack[sp]; sp -= 1; stack[sp] = if stack[sp] != r { 1 } else { 0 }; sp += 1
      } else if op == 12 {
        sp -= 1; let r = stack[sp]; sp -= 1; stack[sp] = if stack[sp] < r { 1 } else { 0 }; sp += 1
      } else if op == 13 {
        sp -= 1; let r = stack[sp]; sp -= 1; stack[sp] = if stack[sp] <= r { 1 } else { 0 }; sp += 1
      } else if op == 14 {
        sp -= 1; let r = stack[sp]; sp -= 1; stack[sp] = if stack[sp] > r { 1 } else { 0 }; sp += 1
      } else if op == 15 {
        sp -= 1; let r = stack[sp]; sp -= 1; stack[sp] = if stack[sp] >= r { 1 } else { 0 }; sp += 1
      } else if op == 16 {
        pc = a as usize
      } else if op == 17 {
        sp -= 1; if stack[sp] == 0 { pc = a as usize }
      } else if op == 18 {
        let nargs = b as usize
        let new_fp = fp + 32
        let mut idx: usize = nargs
        while idx > 0 {
          idx -= 1
          sp -= 1
          locals[new_fp + idx] = stack[sp]
        }
        ret_pc[cp] = pc as i64
        ret_base[cp] = fp as i64
        cp += 1
        fp = new_fp
        pc = fn_entry[a as usize] as usize
      } else if op == 19 {
        let rv = if sp > 0 { sp -= 1; stack[sp] } else { 0 }
        if cp == 0 { return rv }
        cp -= 1
        pc = ret_pc[cp] as usize
        fp = ret_base[cp] as usize
        stack[sp] = rv; sp += 1
      } else if op == 20 {
        if sp > 0 { sp -= 1 }
      } else {
        return -999999
      }
    }
    -999998
  }
}

pub fn compile_and_run_buffer(src: &[u8], src_len: usize, out_stats: &mut [i64]) -> i64 {
  // out_stats: [0]=err_code, [1]=ntok, [2]=ast_nodes, [3]=proofs, [4]=bc_len, [5]=ir_crc, [6]=vm_result, [7]=tok_crc
  region c {
    let tok_kind = alloc<i64>(2048) in c
    let tok_start = alloc<usize>(2048) in c
    let tok_len = alloc<usize>(2048) in c
    let tok_val = alloc<i64>(2048) in c
    let ntok_i = lex_source(src, src_len, tok_kind, tok_start, tok_len, tok_val, 2048)
    if ntok_i < 0 {
      out_stats[0] = 0 - ntok_i
      return -1
    }
    let ntok = ntok_i as usize
    let tcrc = token_checksum(tok_kind, tok_val, ntok)
    out_stats[1] = ntok_i
    out_stats[7] = tcrc

    let ast_kind = alloc<i64>(2048) in c
    let ast_a = alloc<i64>(2048) in c
    let ast_b = alloc<i64>(2048) in c
    let ast_c = alloc<i64>(2048) in c
    let ast_d = alloc<i64>(2048) in c
    let arg_pool = alloc<i64>(512) in c
    let stmt_pool = alloc<i64>(512) in c
    let state = alloc<i64>(8) in c
    for zi in 0..8 { state[zi] = 0 }

    let fn_ns = alloc<i64>(64) in c
    let fn_nl = alloc<i64>(64) in c
    let fn_argc = alloc<i64>(64) in c
    let fn_bstart = alloc<i64>(64) in c
    let fn_blen = alloc<i64>(64) in c
    let fn_pstart = alloc<i64>(64) in c
    let param_ns = alloc<i64>(256) in c
    let param_nl = alloc<i64>(256) in c
    let mut fn_cnt: usize = 0
    let mut param_cnt: usize = 0

    let mut parsing = true
    while parsing {
      if state[2] != 0 { break }
      let p = state[0] as usize
      if tok_kind[p] == 0 {
        parsing = false
      } else {
        if tok_kind[p] == 11 { state[0] = (p + 1) as i64 }
        let pf = state[0] as usize
        if tok_kind[pf] != 10 { state[2] = 2; break }
        state[0] = (pf + 1) as i64
        let pn = state[0] as usize
        if tok_kind[pn] != 2 { state[2] = 3; break }
        fn_ns[fn_cnt] = tok_start[pn] as i64
        fn_nl[fn_cnt] = tok_len[pn] as i64
        fn_pstart[fn_cnt] = param_cnt as i64
        state[0] = (pn + 1) as i64
        let pl = state[0] as usize
        if tok_kind[pl] != 60 { state[2] = 4; break }
        state[0] = (pl + 1) as i64
        let mut argc: i64 = 0
        if tok_kind[state[0] as usize] != 61 {
          let mut rargs = true
          while rargs {
            let pa = state[0] as usize
            if tok_kind[pa] != 2 { state[2] = 3; break }
            param_ns[param_cnt] = tok_start[pa] as i64
            param_nl[param_cnt] = tok_len[pa] as i64
            param_cnt += 1
            argc += 1
            state[0] = (pa + 1) as i64
            if tok_kind[state[0] as usize] == 67 {
              // : type
              state[0] += 2
            }
            if tok_kind[state[0] as usize] == 66 {
              state[0] += 1
            } else {
              rargs = false
            }
          }
        }
        if tok_kind[state[0] as usize] != 61 { state[2] = 4; break }
        state[0] += 1
        fn_argc[fn_cnt] = argc
        if tok_kind[state[0] as usize] == 52 {
          // -> type
          state[0] += 2
        }
        parse_block(tok_kind, tok_start, tok_len, tok_val, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, stmt_pool, state, fn_bstart, fn_blen, fn_cnt)
        fn_cnt += 1
      }
    }

    if state[2] != 0 {
      out_stats[0] = state[2]
      out_stats[2] = state[1]
      return -1
    }
    out_stats[2] = state[1]

    // Typecheck, prove, and lower all functions to bytecode IR
    let bc_op = alloc<i64>(2048) in c
    let bc_a = alloc<i64>(2048) in c
    let bc_b = alloc<i64>(2048) in c
    let fn_entry = alloc<i64>(64) in c
    let sym_ns = alloc<i64>(256) in c
    let sym_nl = alloc<i64>(256) in c
    let meta = alloc<i64>(8) in c
    for zi in 0..8 { meta[zi] = 0 }
    let mut main_idx: usize = 0

    for fi in 0..fn_cnt {
      fn_entry[fi] = meta[0]
      let ps = fn_pstart[fi] as usize
      let ac = fn_argc[fi] as usize
      meta[3] = 0
      for ai in 0..ac {
        sym_ns[ai] = param_ns[ps + ai]
        sym_nl[ai] = param_nl[ps + ai]
      }
      meta[3] = ac as i64
      if span_is_main(src, fn_ns[fi] as usize, fn_nl[fi] as usize) {
        main_idx = fi
      }
      check_and_lower_block(src, ast_kind, ast_a, ast_b, ast_c, ast_d, arg_pool, stmt_pool, fn_ns, fn_nl, fn_argc, fn_cnt, sym_ns, sym_nl, bc_op, bc_a, bc_b, meta, fn_bstart[fi] as usize, fn_blen[fi] as usize)
      if meta[1] != 0 { break }
      // implicit fallback ret 0
      let pc = meta[0] as usize
      bc_op[pc] = 1; bc_a[pc] = 0; bc_b[pc] = 0
      bc_op[pc + 1] = 19; bc_a[pc + 1] = 0; bc_b[pc + 1] = 0
      meta[0] = (pc + 2) as i64
    }

    out_stats[0] = meta[1]
    out_stats[3] = meta[2]
    out_stats[4] = meta[0]

    let mut ir_h: i64 = 2166136261
    for i in 0..(meta[0] as usize) {
      ir_h = fnv_word(ir_h, bc_op[i])
      ir_h = fnv_word(ir_h, bc_a[i])
      ir_h = fnv_word(ir_h, bc_b[i])
    }
    out_stats[5] = ir_h

    if meta[1] != 0 {
      return -1
    }

    let vm_res = run_vm(bc_op, bc_a, bc_b, fn_entry, main_idx)
    out_stats[6] = vm_res
    vm_res
  }
}

pub fn run_test_file(label: str, path: str, expect_err: i64, expect_val: i64) -> i64 {
  region t {
    let src = alloc<u8>(8192) in t
    let nread = read_bytes(path, src)
    if nread <= 0 {
      print_str(label)
      print_str(" IO_FAIL\n")
      return 0
    }
    let stats = alloc<i64>(8) in t
    for zi in 0..8 { stats[zi] = 0 }
    let _rv = compile_and_run_buffer(src, nread as usize, stats)
    let ok = stats[0] == expect_err && (expect_err != 0 || stats[6] == expect_val)
    print_str(label)
    print_str(" err=")
    print_i64(stats[0])
    print_str(" tok=")
    print_i64(stats[1])
    print_str(" ast=")
    print_i64(stats[2])
    print_str(" proofs=")
    print_i64(stats[3])
    print_str(" bc=")
    print_i64(stats[4])
    print_str(" crc=")
    print_i64(stats[5])
    print_str(" val=")
    print_i64(stats[6])
    if ok {
      print_str(" PASS\n")
      return 1
    }
    print_str(" FAIL\n")
    0
  }
}

pub fn main() {
  region app {
    let mut passed: i64 = 0
    let mut total: i64 = 0

    // Test 1: Arithmetic precedence + parenthesization + proof-checked constant division
    total += 1
    passed += run_test_file("t1_arith", "bootstrap/tests/t1_arith.ph", 0, 86)

    // Test 2: Multi-function call + if/else + recursion (factorial(6) = 720)
    total += 1
    passed += run_test_file("t2_fact_rec", "bootstrap/tests/t2_fact_rec.ph", 0, 720)

    // Test 3: While loop accumulator (sum 1..100 = 5050)
    total += 1
    passed += run_test_file("t3_while_sum", "bootstrap/tests/t3_while_sum.ph", 0, 5050)

    // Test 4: Negative proof - static divide-by-zero rejection (E_PROOF_DIV_BY_ZERO = 8)
    total += 1
    passed += run_test_file("t4_div_zero", "bootstrap/tests/t4_div_zero.ph", 8, 0)

    // Test 5: Negative typecheck - undefined variable (E_TYPE_UNDEF_VAR = 5)
    total += 1
    passed += run_test_file("t5_undef_var", "bootstrap/tests/t5_undef_var.ph", 5, 0)

    // Test 6: Negative typecheck - wrong call arity (E_TYPE_ARITY_MISMATCH = 7)
    total += 1
    passed += run_test_file("t6_bad_arity", "bootstrap/tests/t6_bad_arity.ph", 7, 0)

    // Test 8: Doubly-recursive Fibonacci (fib(10) = 55)
    total += 1
    passed += run_test_file("t8_fib_rec", "bootstrap/tests/t8_fib_rec.ph", 0, 55)

    // Test 9: Nested while loops (tetrahedral number T_10 = 220)
    total += 1
    passed += run_test_file("t9_nested_while", "bootstrap/tests/t9_nested_while.ph", 0, 220)

    // Test 10: Multi-function call chain (sq(add3(2, 3, 4)) = 81)
    total += 1
    passed += run_test_file("t10_multi_fn", "bootstrap/tests/t10_multi_fn.ph", 0, 81)

    // Test 11: Negative proof - divide-by-zero inside arithmetic expression (E_PROOF_DIV_BY_ZERO = 8)
    total += 1
    passed += run_test_file("t11_div_zero_expr", "bootstrap/tests/t11_div_zero_expr.ph", 8, 0)

    // Test 12: Euclidean GCD via while + if/else (gcd(48, 18) = 6)
    total += 1
    passed += run_test_file("t12_gcd_euclid", "bootstrap/tests/t12_gcd_euclid.ph", 0, 6)

    // Test 13: Signed branch difference (abs_diff(12, 35) + abs_diff(40, 7) = 56)
    total += 1
    passed += run_test_file("t13_abs_branch", "bootstrap/tests/t13_abs_branch.ph", 0, 56)

    // Test 14: Iterative exponentiation (pow_i(3, 5) = 243)
    total += 1
    passed += run_test_file("t14_power_iter", "bootstrap/tests/t14_power_iter.ph", 0, 243)

    // Test 15: Collatz stopping time (collatz_steps(27) = 111)
    total += 1
    passed += run_test_file("t15_collatz_steps", "bootstrap/tests/t15_collatz_steps.ph", 0, 111)

    // Test 16: Integer Newton-Raphson sqrt (isqrt(1000000) = 1000)
    total += 1
    passed += run_test_file("t16_isqrt_newton", "bootstrap/tests/t16_isqrt_newton.ph", 0, 1000)

    // Test 17: Multi-function trial-division prime counter (count_primes(50) = 15)
    total += 1
    passed += run_test_file("t17_count_primes", "bootstrap/tests/t17_count_primes.ph", 0, 15)

    // Test 18: Iterative base-10 digit sum (digit_sum(987654) = 39)
    total += 1
    passed += run_test_file("t18_digit_sum", "bootstrap/tests/t18_digit_sum.ph", 0, 39)

    // Test 19: Branching range clamp (clamp(99,10,42)-clamp(5,10,42)+10 = 42)
    total += 1
    passed += run_test_file("t19_clamp_range", "bootstrap/tests/t19_clamp_range.ph", 0, 42)

    // Test 20: Iterative sum of squares (1^2 + ... + 10^2 = 385)
    total += 1
    passed += run_test_file("t20_sum_squares", "bootstrap/tests/t20_sum_squares.ph", 0, 385)

    // Test 21: Nested loop + modulo + early-return primality count (primes <= 50 = 15)
    total += 1
    passed += run_test_file("t21_is_prime", "bootstrap/tests/t21_is_prime.ph", 0, 15)

    // Test 22: Branching while-loop Collatz stopping time (collatz(27) = 111)
    total += 1
    passed += run_test_file("t22_collatz_steps", "bootstrap/tests/t22_collatz_steps.ph", 0, 111)

    // Test 7: Self-lex our own compiler source file if passed via CLI arg (stage1 self-lex proof)
    let argc = cli_arg_count()
    if argc >= 2 {
      let path_buf = alloc<u8>(256) in app
      let plen = cli_arg_bytes(1, path_buf)
      if plen > 0 {
        let src_buf = alloc<u8>(65536) in app
        let nread = read_bytes("bootstrap/phasec_self.ph", src_buf)
        if nread > 0 {
          let tok_kind = alloc<i64>(16384) in app
          let tok_start = alloc<usize>(16384) in app
          let tok_len = alloc<usize>(16384) in app
          let tok_val = alloc<i64>(16384) in app
          let ntok = lex_source(src_buf, nread as usize, tok_kind, tok_start, tok_len, tok_val, 16384)
          let tcrc = if ntok > 0 { token_checksum(tok_kind, tok_val, ntok as usize) } else { 0 }
          let mut unk: i64 = 0
          if ntok > 0 {
            for i in 0..(ntok as usize) {
              if tok_kind[i] == 99 { unk += 1 }
            }
          }
          total += 1
          print_str("t7_self_lex bytes=")
          print_i64(nread)
          print_str(" tok=")
          print_i64(ntok)
          print_str(" unknown=")
          print_i64(unk)
          print_str(" crc=")
          print_i64(tcrc)
          if ntok > 500 && unk == 0 {
            print_str(" PASS\n")
            passed += 1
          } else {
            print_str(" FAIL\n")
          }
        }
      }
    }

    print_str("BOOTSTRAP_SUMMARY passed=")
    print_i64(passed)
    print_str(" total=")
    print_i64(total)
    print_str("\n")
    assert passed == total
  }
}
