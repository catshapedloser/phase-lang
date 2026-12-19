use phase_hir::check_program;
use phase_lexer::{LexError, Span, tokenize};
use phase_parser::parse_program;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagSeverity {
    Error,
    Warning,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagStage {
    Lexer,
    Parser,
    Hir,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagSpan {
    pub file_id: u32,
    pub start: u32,
    pub end: u32,
    pub line: u32,
    pub col: u32,
}

impl From<Span> for DiagSpan {
    fn from(s: Span) -> Self {
        Self {
            file_id: s.file_id,
            start: s.start,
            end: s.end,
            line: s.line,
            col: s.col,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentDiag {
    pub code: String,
    pub severity: DiagSeverity,
    pub stage: DiagStage,
    pub message: String,
    pub span: DiagSpan,
    pub node_id: Option<u32>,
    pub suggested_fix: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticsReport {
    pub schema_version: u32,
    pub path: String,
    pub ok: bool,
    pub diagnostics: Vec<AgentDiag>,
}

pub fn to_pretty_json(report: &DiagnosticsReport) -> Result<String, serde_json::Error> {
    serde_json::to_string_pretty(report)
}

pub fn check_source_json(file_id: u32, path: &str, src: &str) -> DiagnosticsReport {
    let tokens = match tokenize(file_id, src) {
        Ok(toks) => toks,
        Err(lex_err) => {
            return DiagnosticsReport {
                schema_version: 1,
                path: path.to_string(),
                ok: false,
                diagnostics: vec![map_lex_error(file_id, src, &lex_err)],
            };
        }
    };

    let mut prog = match parse_program(&tokens) {
        Ok(p) => p,
        Err(parse_diags) => {
            let diagnostics = parse_diags
                .into_iter()
                .map(|pd| AgentDiag {
                    suggested_fix: suggest_parse_fix(&pd.code, &pd.message),
                    code: pd.code,
                    severity: DiagSeverity::Error,
                    stage: DiagStage::Parser,
                    message: pd.message,
                    span: pd.span.into(),
                    node_id: None,
                })
                .collect();
            return DiagnosticsReport {
                schema_version: 1,
                path: path.to_string(),
                ok: false,
                diagnostics,
            };
        }
    };
    phase_ast::renumber_preorder(&mut prog);

    match check_program(&prog) {
        Ok(_) => DiagnosticsReport {
            schema_version: 1,
            path: path.to_string(),
            ok: true,
            diagnostics: Vec::new(),
        },
        Err(hir_diags) => {
            let diagnostics = hir_diags
                .into_iter()
                .map(|hd| AgentDiag {
                    suggested_fix: suggest_hir_fix(&hd.code, &hd.message),
                    code: hd.code,
                    severity: DiagSeverity::Error,
                    stage: DiagStage::Hir,
                    message: hd.message,
                    span: hd.span.into(),
                    node_id: hd.node_id.map(|id| id.0),
                })
                .collect();
            DiagnosticsReport {
                schema_version: 1,
                path: path.to_string(),
                ok: false,
                diagnostics,
            }
        }
    }
}

fn map_lex_error(file_id: u32, src: &str, err: &LexError) -> AgentDiag {
    let (code, line, col, offset, len, fix) = match err {
        LexError::UnexpectedChar {
            ch,
            line,
            col,
            offset,
        } => (
            "E_LEX_UNEXPECTED_CHAR",
            *line,
            *col,
            *offset,
            ch.len_utf8() as u32,
            Some(format!("remove or replace unexpected character '{ch}'")),
        ),
        LexError::UnterminatedString { line, col, offset } => (
            "E_LEX_UNTERMINATED_STRING",
            *line,
            *col,
            *offset,
            1,
            Some("close the string literal with a matching '\"'".to_string()),
        ),
        LexError::UnterminatedChar { line, col, offset } => (
            "E_LEX_UNTERMINATED_CHAR",
            *line,
            *col,
            *offset,
            1,
            Some("close the character literal with a matching '\\''".to_string()),
        ),
        LexError::InvalidCharLiteral {
            line, col, offset, ..
        } => (
            "E_LEX_INVALID_CHAR",
            *line,
            *col,
            *offset,
            1,
            Some("character literals must contain exactly one Unicode scalar or escape".to_string()),
        ),
        LexError::UnterminatedBlockComment { line, col, offset } => (
            "E_LEX_UNTERMINATED_COMMENT",
            *line,
            *col,
            *offset,
            2,
            Some("add a matching '*/' to close the nested block comment".to_string()),
        ),
        LexError::InvalidEscape {
            ch,
            line,
            col,
            offset,
        } => (
            "E_LEX_INVALID_ESCAPE",
            *line,
            *col,
            *offset,
            2,
            Some(format!(
                "replace invalid escape '\\{ch}' with a valid escape (\\n, \\r, \\t, \\\\, \\\", \\', \\0, \\xHH, \\u{{...}})"
            )),
        ),
        LexError::InvalidNumber {
            raw,
            line,
            col,
            offset,
            ..
        } => (
            "E_LEX_INVALID_NUMBER",
            *line,
            *col,
            *offset,
            raw.len().max(1) as u32,
            Some(format!("fix numeric literal syntax near '{raw}'")),
        ),
    };
    let end = (offset.saturating_add(len)).min(src.len() as u32);
    AgentDiag {
        code: code.to_string(),
        severity: DiagSeverity::Error,
        stage: DiagStage::Lexer,
        message: err.to_string(),
        span: DiagSpan {
            file_id,
            start: offset,
            end,
            line,
            col,
        },
        node_id: None,
        suggested_fix: fix,
    }
}

fn suggest_parse_fix(code: &str, message: &str) -> Option<String> {
    match code {
        "E_PARSE_SEMI" => Some("insert ';' or newline before the next statement, or close the block with '}'".to_string()),
        "E_PARSE_ATTR" => Some("remove empty `()` from attribute or supply at least one argument".to_string()),
        "E_PARSE_ASSIGN" => Some("assign only to an lvalue (variable, field, deref, or indexed element); wrap complex lvalues if intended".to_string()),
        "E_PARSE_IDENT" => Some("provide a valid identifier here".to_string()),
        "E_PARSE_TYPE" => Some("provide a valid Phase type expression (e.g. f64, &[f32], tensor<f32>[M, N], qreg<N>)".to_string()),
        "E_PARSE_DIM" => Some("use an integer literal, identifier, or parenthesized expression `(expr)` for `qreg<...>`".to_string()),
        "E_PARSE_EXTERN" => Some("specify an ABI string literal such as `extern \"C\"`".to_string()),
        "E_PARSE_REDUCE" => Some("use a valid reduction operator (+, *, &, |, ^, or identifier) in `par reduce(op, init)`".to_string()),
        "E_PARSE_SOA_LOCALITY" => Some("annotate soa table columns with `@cold` or `@hot` (or omit for default hot)".to_string()),
        "E_PARSE_EXPR" => Some("replace the unexpected token with a valid expression (literal, identifier, call, block, or parenthesized expr)".to_string()),
        "E_PARSE_ITEM" => Some("top-level items must start with `fn`, `struct`, `enum`, `soa`, `extern`, `type`, `qkernel`, or an attribute `#...`".to_string()),
        "E_PARSE_PATTERN" => Some("use a valid pattern (identifier, `_`, literal, tuple, or enum variant constructor)".to_string()),
        "E_PARSE_STMT" => Some("start statements with `let`, `return`, `region`, `par for`, `if`, `match`, `while`, `for`, or an expression".to_string()),
        "E_PARSE_UNEXPECTED" => Some("remove the unexpected token or insert the delimiter expected at this span".to_string()),
        _ => {
            if message.contains("expected '}'") {
                Some("insert missing closing '}'".to_string())
            } else if message.contains("expected ')'") {
                Some("insert missing closing ')'".to_string())
            } else if message.contains("expected ']'") {
                Some("insert missing closing ']'".to_string())
            } else if message.contains("expected '>'") {
                Some("insert missing closing '>' for generic or tensor/qreg type arguments".to_string())
            } else if message.contains("expected ','") {
                Some("insert ',' between arguments, fields, or tuple elements".to_string())
            } else if message.contains("expected ';'") {
                Some("insert ';' to terminate the previous statement".to_string())
            } else {
                Some("check syntax against docs/GRAMMAR.md".to_string())
            }
        }
    }
}

fn suggest_hir_fix(code: &str, message: &str) -> Option<String> {
    match code {
        "E_USE_AFTER_MOVE" => Some("bind/return the value once, or explicitly call `dup(...)` on `T: Dup` (non-`lin`) values before reusing".to_string()),
        "E_LIN_LEAK" => Some("consume the linear value (`qbit`/`qreg`/`lin struct`) via `measure`/`measure_all`, move, or return on every control-flow path".to_string()),
        "E_LIN_BRANCH_MISMATCH" => Some("ensure every `if`/`else` or `match` arm leaves the linear binding in the exact same consumed/owned state".to_string()),
        "E_QUANTUM_CLONE" => Some("quantum types (`qbit`, `qreg<N>`) are strictly linear (no-cloning); pass `&mut` borrows or move ownership instead of `dup`".to_string()),
        "E_QUANTUM_SHARED_BORROW" => Some("quantum qubits require exclusive `&mut` access; replace shared `&q` borrow with `&mut q`".to_string()),
        "E_REGION_ESCAPE" => Some("allocate or copy the returned value into an outer/caller region (e.g. `fn f(...) in r -> ...`) rather than returning a local region reference".to_string()),
        "E_BORROW_ALIAS" => Some("avoid overlapping `&mut` and `&`/`&mut` borrows of the same binding or pass distinct indices in a single call".to_string()),
        "E_PAR_ALIAS" => Some("index mutated slices inside `par for`/`par reduce` strictly at the loop induction variable (e.g. `out[i]`)".to_string()),
        "E_NO_ACTIVE_REGION" => Some("wrap non-scalar `grad(...)` or `alloc<T>(n)` inside a `region r { ... }` block".to_string()),
        "E_HIDDEN_ALLOC" => Some("replace heap/implicit allocation with a lexical `region r { alloc<T>(n) in r }` slab".to_string()),
        "E_MODE_MISMATCH" => Some("promote the enclosing struct/enum mode to match its strictest field/variant mode (`copy < aff < lin`)".to_string()),
        "E_UNKNOWN_FIELD" => Some("check the struct or soa table definition and use a declared field/column name".to_string()),
        "E_RESERVED_FIELD" => Some("rename the column; `len` is reserved for the soa table's length property".to_string()),
        "E_DUPLICATE_FIELD" => Some("remove or rename the duplicate column in the soa table declaration".to_string()),
        "E_SOA_COLUMN_TYPE" => Some("use zero-initializable Copy/POD column types (scalars, b1, t2, Copy POD structs/arrays) in soa table declarations".to_string()),
        "E_UNKNOWN_METHOD" => Some("use a valid built-in method for the receiver type or a declared callable struct field".to_string()),
        "E_NOT_CALLABLE" => Some("access the struct field as a value rather than invoking it with `(...)`".to_string()),
        "E_ARG_COUNT" => Some("adjust the call arguments to match the callee parameter count and signature".to_string()),
        "E_DEREF_NON_PTR" => Some("remove the `*` dereference or ensure the operand has a reference/pointer type (`&T`, `&mut T`, or `*T`)".to_string()),
        "E_IMMUT_ASSIGN" => Some("declare the binding with `let mut` (or take `&mut`) before assigning to it".to_string()),
        "E_IMMUT_BORROW" => Some("declare the binding with `let mut` before taking a mutable borrow `&mut`".to_string()),
        "E_INT_LITERAL_OVERFLOW" => Some("use a smaller literal value or widen the integer type suffix (e.g. `i64`/`u64`)".to_string()),
        "E_INVALID_ATTR" => Some("use a recognized Phase attribute (e.g. `#test`, `#repr(C)`, `#kernel`) with valid arguments".to_string()),
        "E_INVALID_LITERAL_SUFFIX" => Some("use a supported numeric suffix (`i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`, `u64`, `f32`, `f64`)".to_string()),
        "E_LIN_IN_REGION_ALLOC" => Some("do not allocate linear values (`qbit`, `qreg`, `lin struct`) inside a region slab; bind them directly in scope".to_string()),
        "E_NOT_DUP" => Some("avoid calling `dup(...)` on non-`Dup` or linear values; move ownership or pass a borrow instead".to_string()),
        "E_PAR_IMPURE" => Some("move I/O, barriers, or side-effecting calls outside `par for`/`par reduce` loop bodies".to_string()),
        "E_TYPE_MISMATCH" => Some("convert, annotate, or replace the expression so its type matches the expected type stated in `message`".to_string()),
        "E_UNBOUND_VAR" => Some("declare the binding with `let` in an enclosing scope or fix the variable spelling".to_string()),
        "E_UNRESOLVED" => Some("declare or import the missing symbol before referencing it".to_string()),
        "E_UNSUPPORTED_GENERIC_SOA" => Some("replace generic type parameters in `soa` table declarations with concrete Copy/POD column types".to_string()),
        "E_DIV_ZERO" => Some("prove the divisor is non-zero (e.g. `if d != 0 { x / d } else { ... }`) or use a non-zero refined type".to_string()),
        "E_OVERFLOW" => Some("widen the integer type or use wrapping/saturating ops (`wrapping_add`, `saturating_add`) to satisfy the proof".to_string()),
        "E_NAN" => Some("guard floating-point inputs with `is_finite()` / clamping before division, `sqrt`, or `log`".to_string()),
        "E_INDEX_OOB" => Some("prove `i < arr.len()` via a range loop (`for i in 0..arr.len()`) or an explicit bounds guard".to_string()),
        _ => {
            if message.contains("undefined") || message.contains("unresolved") {
                Some("declare or import the missing symbol before use".to_string())
            } else {
                Some("adjust types, lifetimes/regions, or linearity modes to satisfy HIR checks".to_string())
            }
        }
    }
}


#[cfg(test)]
mod diag_ux_tests {
    use super::*;

    #[test]
    fn parse_delimiter_fallbacks_are_specific() {
        assert_eq!(suggest_parse_fix("E_PARSE_OTHER", "expected ']'").as_deref(), Some("insert missing closing ']'"));
        assert!(suggest_parse_fix("E_PARSE_OTHER", "expected '>'").unwrap().contains("'>'"));
        assert!(suggest_parse_fix("E_PARSE_OTHER", "expected ','").unwrap().contains("','"));
        assert!(suggest_parse_fix("E_PARSE_OTHER", "expected ';'").unwrap().contains("';'"));
        assert_eq!(suggest_parse_fix("E_PARSE_OTHER", "expected '}'").as_deref(), Some("insert missing closing '}'"));
        assert_eq!(suggest_parse_fix("E_PARSE_OTHER", "expected ')'").as_deref(), Some("insert missing closing ')'"));
    }

    #[test]
    fn proof_safety_hir_fixes_are_actionable() {
        for code in ["E_DIV_ZERO", "E_OVERFLOW", "E_NAN", "E_INDEX_OOB"] {
            let hint = suggest_hir_fix(code, "proof obligation failed").expect("hint");
            assert!(
                !hint.starts_with("adjust types"),
                "expected specific fix-it hint for {code}, got generic fallback: {hint}"
            );
        }
    }
}
