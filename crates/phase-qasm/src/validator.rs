use std::collections::{HashMap, HashSet};
use std::f64::consts::{E, PI, TAU};

use serde::{Deserialize, Serialize};

use crate::{AngleValue, GateOp, QasmError, QuantumCircuit, SymbolicAngle};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QasmDiagnostic {
    pub line: usize,
    pub col: usize,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidatedGate {
    pub name: String,
    pub angles: Vec<AngleValue>,
    pub qubits: Vec<(String, usize)>,
    #[serde(default)]
    pub cbits: Vec<(String, usize)>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidatedProgram {
    pub version: String,
    pub includes: Vec<String>,
    pub inputs: Vec<String>,
    pub qubit_regs: Vec<(String, usize)>,
    pub bit_regs: Vec<(String, usize)>,
    pub gates: Vec<ValidatedGate>,
    pub num_measurements: usize,
}

impl ValidatedProgram {
    pub fn total_qubits(&self) -> usize {
        self.qubit_regs.iter().map(|(_, w)| *w).sum()
    }

    pub fn total_cbits(&self) -> usize {
        self.bit_regs.iter().map(|(_, w)| *w).sum()
    }

    /// Converts a validated single-register or multi-register OpenQASM 3.0 program into a `QuantumCircuit`
    /// for simulation / round-trip differential verification.
    pub fn to_circuit(&self, name: &str) -> Result<QuantumCircuit, QasmError> {
        let mut reg_offsets = HashMap::new();
        let mut total_q = 0usize;
        for (rname, w) in &self.qubit_regs {
            reg_offsets.insert(rname.clone(), total_q);
            total_q += *w;
        }
        let mut creg_offsets = HashMap::new();
        let mut total_c = 0usize;
        for (cname, w) in &self.bit_regs {
            creg_offsets.insert(cname.clone(), total_c);
            total_c += *w;
        }
        let mut c = QuantumCircuit::new(name, total_q);
        c.num_cbits = total_c;
        c.params = self.inputs.clone();

        let flat_q = |(reg, idx): &(String, usize)| -> usize {
            reg_offsets[reg] + *idx
        };
        let flat_c = |(reg, idx): &(String, usize)| -> usize {
            creg_offsets[reg] + *idx
        };

        for g in &self.gates {
            match g.name.as_str() {
                "h" => c.ops.push(GateOp::H(flat_q(&g.qubits[0]))),
                "x" => c.ops.push(GateOp::X(flat_q(&g.qubits[0]))),
                "y" => c.ops.push(GateOp::Y(flat_q(&g.qubits[0]))),
                "z" => c.ops.push(GateOp::Z(flat_q(&g.qubits[0]))),
                "s" => c.ops.push(GateOp::S(flat_q(&g.qubits[0]))),
                "sdg" => c.ops.push(GateOp::Sdg(flat_q(&g.qubits[0]))),
                "t" => c.ops.push(GateOp::T(flat_q(&g.qubits[0]))),
                "tdg" => c.ops.push(GateOp::Tdg(flat_q(&g.qubits[0]))),
                "rx" => c.ops.push(GateOp::Rx(flat_q(&g.qubits[0]), g.angles[0].clone())),
                "ry" => c.ops.push(GateOp::Ry(flat_q(&g.qubits[0]), g.angles[0].clone())),
                "rz" => c.ops.push(GateOp::Rz(flat_q(&g.qubits[0]), g.angles[0].clone())),
                "cx" | "cnot" => c.ops.push(GateOp::Cnot(flat_q(&g.qubits[0]), flat_q(&g.qubits[1]))),
                "cz" => c.ops.push(GateOp::Cz(flat_q(&g.qubits[0]), flat_q(&g.qubits[1]))),
                "swap" => c.ops.push(GateOp::Swap(flat_q(&g.qubits[0]), flat_q(&g.qubits[1]))),
                "reset" => c.ops.push(GateOp::Reset(flat_q(&g.qubits[0]))),
                "measure" => c.ops.push(GateOp::Measure {
                    qubit: flat_q(&g.qubits[0]),
                    cbit: flat_c(&g.cbits[0]),
                }),
                other => {
                    return Err(QasmError::Validation(format!(
                        "gate `{other}` cannot be converted to basic QuantumCircuit"
                    )));
                }
            }
        }
        if total_q > 0
            && total_c == total_q
            && c.ops.len() >= total_q
            && c.ops[c.ops.len() - total_q..]
                .iter()
                .enumerate()
                .all(|(i, op)| matches!(op, GateOp::Measure { qubit, cbit } if *qubit == i && *cbit == i))
            && c.ops[..c.ops.len() - total_q]
                .iter()
                .all(|op| !matches!(op, GateOp::Measure { .. }))
        {
            c.measure_all = true;
        }
        Ok(c)
    }
}

#[derive(Debug, Clone, PartialEq)]
enum TokKind {
    Ident(String),
    Int(i64),
    Float(f64),
    Str(String),
    LBracket,
    RBracket,
    LParen,
    RParen,
    LBrace,
    RBrace,
    Comma,
    Semi,
    Eq,
    EqEq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    Bang,
    AndAnd,
    OrOr,
    Arrow,
    Plus,
    Minus,
    Star,
    Slash,
}

#[derive(Debug, Clone)]
struct Tok {
    kind: TokKind,
    line: usize,
    col: usize,
}

fn lex_qasm3(src: &str) -> Result<Vec<Tok>, QasmDiagnostic> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;
    let mut toks = Vec::new();

    let err = |line: usize, col: usize, msg: String| QasmDiagnostic {
        line,
        col,
        message: msg,
    };

    while i < len {
        let b = bytes[i];
        if b == b'\n' {
            i += 1;
            line += 1;
            col = 1;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            col += 1;
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            col += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
                col += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            let start_line = line;
            let start_col = col;
            i += 2;
            col += 2;
            let mut closed = false;
            while i + 1 < len {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    col += 2;
                    closed = true;
                    break;
                }
                if bytes[i] == b'\n' {
                    line += 1;
                    col = 1;
                } else {
                    col += 1;
                }
                i += 1;
            }
            if !closed {
                return Err(err(start_line, start_col, "unterminated block comment".into()));
            }
            continue;
        }

        let start_col = col;
        match b {
            b'[' => {
                toks.push(Tok { kind: TokKind::LBracket, line, col: start_col });
                i += 1; col += 1;
            }
            b']' => {
                toks.push(Tok { kind: TokKind::RBracket, line, col: start_col });
                i += 1; col += 1;
            }
            b'(' => {
                toks.push(Tok { kind: TokKind::LParen, line, col: start_col });
                i += 1; col += 1;
            }
            b')' => {
                toks.push(Tok { kind: TokKind::RParen, line, col: start_col });
                i += 1; col += 1;
            }
            b'{' => {
                toks.push(Tok { kind: TokKind::LBrace, line, col: start_col });
                i += 1; col += 1;
            }
            b'}' => {
                toks.push(Tok { kind: TokKind::RBrace, line, col: start_col });
                i += 1; col += 1;
            }
            b',' => {
                toks.push(Tok { kind: TokKind::Comma, line, col: start_col });
                i += 1; col += 1;
            }
            b';' => {
                toks.push(Tok { kind: TokKind::Semi, line, col: start_col });
                i += 1; col += 1;
            }
            b'=' => {
                if i + 1 < len && bytes[i + 1] == b'=' {
                    toks.push(Tok { kind: TokKind::EqEq, line, col: start_col });
                    i += 2; col += 2;
                } else {
                    toks.push(Tok { kind: TokKind::Eq, line, col: start_col });
                    i += 1; col += 1;
                }
            }
            b'!' => {
                if i + 1 < len && bytes[i + 1] == b'=' {
                    toks.push(Tok { kind: TokKind::Neq, line, col: start_col });
                    i += 2; col += 2;
                } else {
                    toks.push(Tok { kind: TokKind::Bang, line, col: start_col });
                    i += 1; col += 1;
                }
            }
            b'<' => {
                if i + 1 < len && bytes[i + 1] == b'=' {
                    toks.push(Tok { kind: TokKind::Le, line, col: start_col });
                    i += 2; col += 2;
                } else {
                    toks.push(Tok { kind: TokKind::Lt, line, col: start_col });
                    i += 1; col += 1;
                }
            }
            b'>' => {
                if i + 1 < len && bytes[i + 1] == b'=' {
                    toks.push(Tok { kind: TokKind::Ge, line, col: start_col });
                    i += 2; col += 2;
                } else {
                    toks.push(Tok { kind: TokKind::Gt, line, col: start_col });
                    i += 1; col += 1;
                }
            }
            b'&' if i + 1 < len && bytes[i + 1] == b'&' => {
                toks.push(Tok { kind: TokKind::AndAnd, line, col: start_col });
                i += 2; col += 2;
            }
            b'|' if i + 1 < len && bytes[i + 1] == b'|' => {
                toks.push(Tok { kind: TokKind::OrOr, line, col: start_col });
                i += 2; col += 2;
            }
            b'+' => {
                toks.push(Tok { kind: TokKind::Plus, line, col: start_col });
                i += 1; col += 1;
            }
            b'*' => {
                toks.push(Tok { kind: TokKind::Star, line, col: start_col });
                i += 1; col += 1;
            }
            b'/' => {
                toks.push(Tok { kind: TokKind::Slash, line, col: start_col });
                i += 1; col += 1;
            }
            b'-' => {
                if i + 1 < len && bytes[i + 1] == b'>' {
                    toks.push(Tok { kind: TokKind::Arrow, line, col: start_col });
                    i += 2; col += 2;
                } else {
                    toks.push(Tok { kind: TokKind::Minus, line, col: start_col });
                    i += 1; col += 1;
                }
            }
            b'"' => {
                i += 1;
                col += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < len {
                    let c = bytes[i];
                    if c == b'"' {
                        i += 1;
                        col += 1;
                        closed = true;
                        break;
                    }
                    if c == b'\n' {
                        return Err(err(line, start_col, "unterminated string literal".into()));
                    }
                    s.push(c as char);
                    i += 1;
                    col += 1;
                }
                if !closed {
                    return Err(err(line, start_col, "unterminated string literal".into()));
                }
                toks.push(Tok { kind: TokKind::Str(s), line, col: start_col });
            }
            b'0'..=b'9' => {
                let start = i;
                let mut is_float = false;
                while i < len && bytes[i].is_ascii_digit() {
                    i += 1;
                    col += 1;
                }
                if i < len && bytes[i] == b'.' && i + 1 < len && bytes[i + 1].is_ascii_digit() {
                    is_float = true;
                    i += 1;
                    col += 1;
                    while i < len && bytes[i].is_ascii_digit() {
                        i += 1;
                        col += 1;
                    }
                }
                if i < len && (bytes[i] == b'e' || bytes[i] == b'E') {
                    is_float = true;
                    i += 1;
                    col += 1;
                    if i < len && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                        col += 1;
                    }
                    if i >= len || !bytes[i].is_ascii_digit() {
                        return Err(err(line, start_col, "malformed exponent in float literal".into()));
                    }
                    while i < len && bytes[i].is_ascii_digit() {
                        i += 1;
                        col += 1;
                    }
                }
                let raw = &src[start..i];
                if is_float {
                    let v: f64 = raw.parse().map_err(|_| {
                        err(line, start_col, format!("invalid float literal `{raw}`"))
                    })?;
                    if !v.is_finite() {
                        return Err(err(line, start_col, format!("non-finite float literal `{raw}`")));
                    }
                    toks.push(Tok { kind: TokKind::Float(v), line, col: start_col });
                } else {
                    let v: i64 = raw.parse().map_err(|_| {
                        err(line, start_col, format!("invalid integer literal `{raw}`"))
                    })?;
                    toks.push(Tok { kind: TokKind::Int(v), line, col: start_col });
                }
            }
            _ if b.is_ascii_alphabetic() || b == b'_' => {
                let start = i;
                while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                    col += 1;
                }
                let ident = src[start..i].to_string();
                toks.push(Tok { kind: TokKind::Ident(ident), line, col: start_col });
            }
            _ => {
                return Err(err(
                    line,
                    start_col,
                    format!("unexpected character `{}`", b as char),
                ));
            }
        }
    }

    Ok(toks)
}

fn gate_signature(name: &str) -> Option<(usize, usize)> {
    match name {
        // (num_angle_params, num_qubits)
        "id" | "h" | "x" | "y" | "z" | "s" | "sdg" | "t" | "tdg" | "sx" | "sxdg" => Some((0, 1)),
        "rx" | "ry" | "rz" | "p" | "u1" => Some((1, 1)),
        "u2" => Some((2, 1)),
        "u" | "u3" => Some((3, 1)),
        "cx" | "cnot" | "cy" | "cz" | "ch" | "swap" | "iswap" | "ecr" => Some((0, 2)),
        "crx" | "cry" | "crz" | "cp" | "cu1" | "rxx" | "ryy" | "rzz" => Some((1, 2)),
        "ccx" | "toffoli" | "cswap" | "fredkin" => Some((0, 3)),
        _ => None,
    }
}

struct Parser<'a> {
    toks: &'a [Tok],
    pos: usize,
    qubit_regs: HashMap<String, usize>,
    bit_regs: HashMap<String, usize>,
    qubit_reg_order: Vec<(String, usize)>,
    bit_reg_order: Vec<(String, usize)>,
    inputs: HashSet<String>,
    input_order: Vec<String>,
    includes: Vec<String>,
    gates: Vec<ValidatedGate>,
    num_measurements: usize,
}

impl<'a> Parser<'a> {
    fn new(toks: &'a [Tok]) -> Self {
        Self {
            toks,
            pos: 0,
            qubit_regs: HashMap::new(),
            bit_regs: HashMap::new(),
            qubit_reg_order: Vec::new(),
            bit_reg_order: Vec::new(),
            inputs: HashSet::new(),
            input_order: Vec::new(),
            includes: Vec::new(),
            gates: Vec::new(),
            num_measurements: 0,
        }
    }

    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn cur_loc(&self) -> (usize, usize) {
        self.peek()
            .map(|t| (t.line, t.col))
            .or_else(|| self.toks.last().map(|t| (t.line, t.col + 1)))
            .unwrap_or((1, 1))
    }

    fn err(&self, msg: impl Into<String>) -> QasmDiagnostic {
        let (line, col) = self.cur_loc();
        QasmDiagnostic {
            line,
            col,
            message: msg.into(),
        }
    }

    fn err_at(&self, tok: &Tok, msg: impl Into<String>) -> QasmDiagnostic {
        QasmDiagnostic {
            line: tok.line,
            col: tok.col,
            message: msg.into(),
        }
    }

    fn next(&mut self) -> Option<&Tok> {
        let t = self.toks.get(self.pos)?;
        self.pos += 1;
        Some(t)
    }

    fn expect_semi(&mut self) -> Result<(), QasmDiagnostic> {
        match self.peek() {
            Some(Tok { kind: TokKind::Semi, .. }) => {
                self.pos += 1;
                Ok(())
            }
            Some(t) => Err(self.err_at(t, format!("expected `;` (missing semicolon before `{:?}`)", t.kind))),
            None => Err(self.err("expected `;` before end of file (missing semicolon)")),
        }
    }

    fn expect_ident(&mut self, desc: &str) -> Result<String, QasmDiagnostic> {
        match self.next().cloned() {
            Some(Tok { kind: TokKind::Ident(s), .. }) => Ok(s),
            Some(t) => Err(self.err_at(&t, format!("expected {desc}, found `{:?}`", t.kind))),
            None => Err(self.err(format!("expected {desc}, found EOF"))),
        }
    }

    fn parse_program(mut self) -> Result<ValidatedProgram, QasmDiagnostic> {
        // Must start with `OPENQASM 3.0;`
        let hdr = self.expect_ident("`OPENQASM` header")?;
        if hdr != "OPENQASM" {
            return Err(self.err(format!("expected `OPENQASM 3.0;` header, got `{hdr}`")));
        }
        let version = match self.next().cloned() {
            Some(Tok { kind: TokKind::Float(v), line, col }) => {
                if (v - 3.0).abs() > 1e-9 {
                    return Err(QasmDiagnostic {
                        line,
                        col,
                        message: format!("unsupported OpenQASM version {v}; expected `OPENQASM 3.0;`"),
                    });
                }
                "3.0".to_string()
            }
            Some(Tok { kind: TokKind::Int(v), line, col }) => {
                if v != 3 {
                    return Err(QasmDiagnostic {
                        line,
                        col,
                        message: format!("unsupported OpenQASM version {v}; expected `OPENQASM 3.0;`"),
                    });
                }
                "3".to_string()
            }
            Some(t) => return Err(self.err_at(&t, "expected version `3.0` after `OPENQASM`")),
            None => return Err(self.err("expected version `3.0` after `OPENQASM`")),
        };
        self.expect_semi()?;

        while let Some(_) = self.peek() {
            self.parse_stmt(false)?;
        }

        if self.qubit_regs.is_empty() {
            return Err(self.err("no `qubit` register declared"));
        }

        Ok(ValidatedProgram {
            version,
            includes: self.includes,
            inputs: self.input_order,
            qubit_regs: self.qubit_reg_order,
            bit_regs: self.bit_reg_order,
            gates: self.gates,
            num_measurements: self.num_measurements,
        })
    }

    fn parse_stmt(&mut self, in_control_flow: bool) -> Result<(), QasmDiagnostic> {
        let tok = match self.peek().cloned() {
            Some(t) => t,
            None => return Err(self.err("unexpected EOF while parsing statement")),
        };
        match &tok.kind {
            TokKind::Ident(kw) => match kw.as_str() {
                "include" => {
                    if in_control_flow {
                        return Err(self.err_at(&tok, "`include` not allowed inside control-flow block"));
                    }
                    self.pos += 1;
                    let path = match self.next().cloned() {
                        Some(Tok { kind: TokKind::Str(s), .. }) => s,
                        Some(t) => return Err(self.err_at(&t, "expected string path in `include`")),
                        None => return Err(self.err("expected string path in `include`")),
                    };
                    self.expect_semi()?;
                    self.includes.push(path);
                    Ok(())
                }
                "input" => {
                    if in_control_flow {
                        return Err(self.err_at(&tok, "`input` declaration not allowed inside control-flow block"));
                    }
                    self.pos += 1;
                    self.parse_input_decl()
                }
                "qubit" => {
                    if in_control_flow {
                        return Err(self.err_at(&tok, "`qubit` declaration not allowed inside control-flow block"));
                    }
                    self.pos += 1;
                    self.parse_reg_decl(true)
                }
                "bit" => {
                    if in_control_flow {
                        return Err(self.err_at(&tok, "`bit` declaration not allowed inside control-flow block"));
                    }
                    self.pos += 1;
                    self.parse_reg_decl(false)
                }
                "if" => {
                    self.pos += 1;
                    self.parse_if_stmt()
                }
                "reset" => {
                    self.pos += 1;
                    self.parse_reset()
                }
                "barrier" => {
                    self.pos += 1;
                    self.parse_barrier()
                }
                "measure" => {
                    self.pos += 1;
                    self.parse_arrow_measure()
                }
                _ => {
                    if self.is_assignment_measure() {
                        self.parse_assign_measure()
                    } else {
                        self.parse_gate_call()
                    }
                }
            },
            _ => Err(self.err_at(
                &tok,
                format!("unexpected token `{:?}` at statement start", tok.kind),
            )),
        }
    }

    fn parse_if_stmt(&mut self) -> Result<(), QasmDiagnostic> {
        match self.next().cloned() {
            Some(Tok { kind: TokKind::LParen, .. }) => {}
            Some(t) => return Err(self.err_at(&t, "expected `(` after `if`")),
            None => return Err(self.err("expected `(` after `if`")),
        }
        self.parse_bool_or()?;
        match self.next().cloned() {
            Some(Tok { kind: TokKind::RParen, .. }) => {}
            Some(t) => return Err(self.err_at(&t, "expected `)` after `if` condition")),
            None => return Err(self.err("expected `)` after `if` condition")),
        }
        self.parse_stmt_or_block()?;
        if matches!(
            self.peek(),
            Some(Tok { kind: TokKind::Ident(s), .. }) if s == "else"
        ) {
            self.pos += 1;
            self.parse_stmt_or_block()?;
        }
        Ok(())
    }

    fn parse_stmt_or_block(&mut self) -> Result<(), QasmDiagnostic> {
        if matches!(self.peek(), Some(Tok { kind: TokKind::LBrace, .. })) {
            self.pos += 1;
            while let Some(t) = self.peek() {
                if matches!(t.kind, TokKind::RBrace) {
                    self.pos += 1;
                    return Ok(());
                }
                self.parse_stmt(true)?;
            }
            Err(self.err("unterminated `{` block (missing `}`)"))
        } else {
            self.parse_stmt(true)
        }
    }

    fn parse_bool_or(&mut self) -> Result<(), QasmDiagnostic> {
        self.parse_bool_and()?;
        while matches!(self.peek(), Some(Tok { kind: TokKind::OrOr, .. })) {
            self.pos += 1;
            self.parse_bool_and()?;
        }
        Ok(())
    }

    fn parse_bool_and(&mut self) -> Result<(), QasmDiagnostic> {
        self.parse_bool_cmp()?;
        while matches!(self.peek(), Some(Tok { kind: TokKind::AndAnd, .. })) {
            self.pos += 1;
            self.parse_bool_cmp()?;
        }
        Ok(())
    }

    fn parse_bool_cmp(&mut self) -> Result<(), QasmDiagnostic> {
        if matches!(self.peek(), Some(Tok { kind: TokKind::Bang, .. })) {
            self.pos += 1;
            return self.parse_bool_cmp();
        }
        if matches!(self.peek(), Some(Tok { kind: TokKind::LParen, .. })) {
            self.pos += 1;
            self.parse_bool_or()?;
            match self.next().cloned() {
                Some(Tok { kind: TokKind::RParen, .. }) => {}
                Some(t) => return Err(self.err_at(&t, "expected `)` in condition")),
                None => return Err(self.err("expected `)` in condition")),
            }
            return Ok(());
        }
        self.parse_bool_atom()?;
        if matches!(
            self.peek(),
            Some(Tok {
                kind: TokKind::EqEq
                    | TokKind::Neq
                    | TokKind::Lt
                    | TokKind::Le
                    | TokKind::Gt
                    | TokKind::Ge,
                ..
            })
        ) {
            self.pos += 1;
            self.parse_bool_atom()?;
        }
        Ok(())
    }

    fn parse_bool_atom(&mut self) -> Result<(), QasmDiagnostic> {
        match self.peek().cloned() {
            Some(Tok { kind: TokKind::Int(_), .. }) => {
                self.pos += 1;
                Ok(())
            }
            Some(Tok { kind: TokKind::Ident(s), .. }) => {
                if s == "true" || s == "false" {
                    self.pos += 1;
                    Ok(())
                } else if self.inputs.contains(&s) {
                    self.pos += 1;
                    Ok(())
                } else {
                    let _ = self.parse_reg_ref(false)?;
                    Ok(())
                }
            }
            Some(t) => Err(self.err_at(
                &t,
                format!("expected classical bit or literal in condition, found `{:?}`", t.kind),
            )),
            None => Err(self.err("expected condition operand before EOF")),
        }
    }

    fn is_assignment_measure(&self) -> bool {
        // Look ahead within current statement for `=` before `;`
        let mut idx = self.pos + 1;
        while let Some(t) = self.toks.get(idx) {
            match t.kind {
                TokKind::Eq => return true,
                TokKind::Semi => return false,
                _ => idx += 1,
            }
        }
        false
    }

    fn parse_input_decl(&mut self) -> Result<(), QasmDiagnostic> {
        let ty = self.expect_ident("type (`float` or `angle`) after `input`")?;
        if ty != "float" && ty != "angle" {
            return Err(self.err(format!("unsupported `input` scalar type `{ty}`")));
        }
        if matches!(self.peek(), Some(Tok { kind: TokKind::LBracket, .. })) {
            self.pos += 1;
            match self.next().cloned() {
                Some(Tok { kind: TokKind::Int(w), line, col }) if w == 32 || w == 64 => {
                    let _ = (line, col);
                }
                Some(t) => return Err(self.err_at(&t, "expected bit width `32` or `64` in float/angle type")),
                None => return Err(self.err("expected bit width in float/angle type")),
            }
            match self.next().cloned() {
                Some(Tok { kind: TokKind::RBracket, .. }) => {}
                Some(t) => return Err(self.err_at(&t, "expected `]` after scalar bit width")),
                None => return Err(self.err("expected `]` after scalar bit width")),
            }
        }
        let name = self.expect_ident("parameter identifier in `input` declaration")?;
        if is_reserved_non_ident(&name) {
            return Err(self.err(format!("cannot use reserved constant `{name}` as input name")));
        }
        if self.inputs.contains(&name) || self.qubit_regs.contains_key(&name) || self.bit_regs.contains_key(&name) {
            return Err(self.err(format!("duplicate declaration `{name}`")));
        }
        self.expect_semi()?;
        self.inputs.insert(name.clone());
        self.input_order.push(name);
        Ok(())
    }

    fn parse_reg_decl(&mut self, is_qubit: bool) -> Result<(), QasmDiagnostic> {
        let kind_name = if is_qubit { "qubit" } else { "bit" };
        let width: usize = if matches!(self.peek(), Some(Tok { kind: TokKind::LBracket, .. })) {
            self.pos += 1;
            let w = match self.next().cloned() {
                Some(Tok { kind: TokKind::Int(v), line, col }) => {
                    if v <= 0 {
                        return Err(QasmDiagnostic {
                            line,
                            col,
                            message: format!("{kind_name} register width must be >= 1, got {v}"),
                        });
                    }
                    v as usize
                }
                Some(t) => {
                    return Err(self.err_at(
                        &t,
                        format!("malformed {kind_name} register width `{:?}`", t.kind),
                    ));
                }
                None => return Err(self.err(format!("expected width in {kind_name} declaration"))),
            };
            match self.next().cloned() {
                Some(Tok { kind: TokKind::RBracket, .. }) => {}
                Some(t) => return Err(self.err_at(&t, format!("expected `]` in {kind_name} declaration"))),
                None => return Err(self.err(format!("expected `]` in {kind_name} declaration"))),
            }
            w
        } else {
            1
        };

        let name = self.expect_ident(&format!("{kind_name} register name"))?;
        if is_reserved_non_ident(&name) {
            return Err(self.err(format!("cannot use reserved OpenQASM 3.0 keyword/constant `{name}` as register name")));
        }
        if self.qubit_regs.contains_key(&name) || self.bit_regs.contains_key(&name) || self.inputs.contains(&name) {
            return Err(self.err(format!("duplicate register declaration `{name}`")));
        }
        self.expect_semi()?;
        if is_qubit {
            self.qubit_regs.insert(name.clone(), width);
            self.qubit_reg_order.push((name, width));
        } else {
            self.bit_regs.insert(name.clone(), width);
            self.bit_reg_order.push((name, width));
        }
        Ok(())
    }

    fn parse_reg_ref(&mut self, is_qubit: bool) -> Result<(String, Option<usize>), QasmDiagnostic> {
        let name = self.expect_ident("register identifier")?;
        let width = if is_qubit {
            self.qubit_regs.get(&name).copied().ok_or_else(|| {
                self.err(format!("undeclared qubit register `{name}`"))
            })?
        } else {
            self.bit_regs.get(&name).copied().ok_or_else(|| {
                self.err(format!("undeclared classical bit register `{name}`"))
            })?
        };
        if matches!(self.peek(), Some(Tok { kind: TokKind::LBracket, .. })) {
            self.pos += 1;
            let idx = match self.next().cloned() {
                Some(Tok { kind: TokKind::Int(v), line, col }) => {
                    if v < 0 || (v as usize) >= width {
                        return Err(QasmDiagnostic {
                            line,
                            col,
                            message: format!(
                                "{} index {v} out of range for `{name}[{width}]`",
                                if is_qubit { "qubit" } else { "bit" }
                            ),
                        });
                    }
                    v as usize
                }
                Some(t) => return Err(self.err_at(&t, "expected non-negative integer register index")),
                None => return Err(self.err("expected register index before EOF")),
            };
            match self.next().cloned() {
                Some(Tok { kind: TokKind::RBracket, .. }) => {}
                Some(t) => return Err(self.err_at(&t, "expected `]` after register index")),
                None => return Err(self.err("expected `]` after register index")),
            }
            Ok((name, Some(idx)))
        } else {
            Ok((name, None))
        }
    }

    fn parse_qubit_operand(&mut self) -> Result<(String, usize), QasmDiagnostic> {
        let (reg, idx_opt) = self.parse_reg_ref(true)?;
        let width = self.qubit_regs[&reg];
        match idx_opt {
            Some(idx) => Ok((reg, idx)),
            None if width == 1 => Ok((reg, 0)),
            None => Err(self.err(format!(
                "whole-register operand `{reg}` (width {width}) not allowed on gate; expected `{reg}[i]`"
            ))),
        }
    }

    fn validate_measure_pair(
        &mut self,
        qreg: (String, Option<usize>),
        creg: (String, Option<usize>),
    ) -> Result<(), QasmDiagnostic> {
        let qw = self.qubit_regs[&qreg.0];
        let cw = self.bit_regs[&creg.0];
        match (qreg.1, creg.1) {
            (None, None) => {
                if qw != cw {
                    return Err(self.err(format!(
                        "bit-register width mismatch in measure: `{}[{cw}]` vs `{}[{qw}]`",
                        creg.0, qreg.0
                    )));
                }
                for idx in 0..qw {
                    self.gates.push(ValidatedGate {
                        name: "measure".to_string(),
                        angles: Vec::new(),
                        qubits: vec![(qreg.0.clone(), idx)],
                        cbits: vec![(creg.0.clone(), idx)],
                    });
                }
                self.num_measurements += qw;
            }
            (Some(qi), Some(ci)) => {
                self.gates.push(ValidatedGate {
                    name: "measure".to_string(),
                    angles: Vec::new(),
                    qubits: vec![(qreg.0, qi)],
                    cbits: vec![(creg.0, ci)],
                });
                self.num_measurements += 1;
            }
            _ => {
                return Err(self.err(
                    "cannot mix whole-register and single-index operands in `measure`",
                ));
            }
        }
        Ok(())
    }

    fn parse_assign_measure(&mut self) -> Result<(), QasmDiagnostic> {
        let creg = self.parse_reg_ref(false)?;
        match self.next().cloned() {
            Some(Tok { kind: TokKind::Eq, .. }) => {}
            Some(t) => return Err(self.err_at(&t, "expected `=` in measurement assignment")),
            None => return Err(self.err("expected `=` in measurement assignment")),
        }
        let mkw = self.expect_ident("`measure`")?;
        if mkw != "measure" {
            return Err(self.err(format!("expected `measure`, found `{mkw}`")));
        }
        let qreg = self.parse_reg_ref(true)?;
        self.expect_semi()?;
        self.validate_measure_pair(qreg, creg)
    }

    fn parse_arrow_measure(&mut self) -> Result<(), QasmDiagnostic> {
        let qreg = self.parse_reg_ref(true)?;
        match self.next().cloned() {
            Some(Tok { kind: TokKind::Arrow, .. }) => {}
            Some(t) => return Err(self.err_at(&t, "expected `->` in `measure` statement")),
            None => return Err(self.err("expected `->` in `measure` statement")),
        }
        let creg = self.parse_reg_ref(false)?;
        self.expect_semi()?;
        self.validate_measure_pair(qreg, creg)
    }

    fn parse_reset(&mut self) -> Result<(), QasmDiagnostic> {
        let (reg, idx_opt) = self.parse_reg_ref(true)?;
        self.expect_semi()?;
        let width = self.qubit_regs[&reg];
        match idx_opt {
            Some(idx) => {
                self.gates.push(ValidatedGate {
                    name: "reset".to_string(),
                    angles: Vec::new(),
                    qubits: vec![(reg, idx)],
                    cbits: Vec::new(),
                });
            }
            None => {
                for idx in 0..width {
                    self.gates.push(ValidatedGate {
                        name: "reset".to_string(),
                        angles: Vec::new(),
                        qubits: vec![(reg.clone(), idx)],
                        cbits: Vec::new(),
                    });
                }
            }
        }
        Ok(())
    }

    fn parse_barrier(&mut self) -> Result<(), QasmDiagnostic> {
        loop {
            let _ = self.parse_reg_ref(true)?;
            if matches!(self.peek(), Some(Tok { kind: TokKind::Comma, .. })) {
                self.pos += 1;
            } else {
                break;
            }
        }
        self.expect_semi()
    }

    fn parse_gate_call(&mut self) -> Result<(), QasmDiagnostic> {
        let name_tok = self.peek().cloned().ok_or_else(|| self.err("expected gate"))?;
        let name = self.expect_ident("gate name")?;
        let (exp_params, exp_qubits) = gate_signature(&name).ok_or_else(|| {
            self.err_at(&name_tok, format!("unknown OpenQASM 3.0 gate `{name}`"))
        })?;

        let mut angles = Vec::new();
        if matches!(self.peek(), Some(Tok { kind: TokKind::LParen, .. })) {
            self.pos += 1;
            if !matches!(self.peek(), Some(Tok { kind: TokKind::RParen, .. })) {
                loop {
                    angles.push(self.parse_angle_expr()?);
                    if matches!(self.peek(), Some(Tok { kind: TokKind::Comma, .. })) {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
            }
            match self.next().cloned() {
                Some(Tok { kind: TokKind::RParen, .. }) => {}
                Some(t) => return Err(self.err_at(&t, "expected `)` closing gate parameters")),
                None => return Err(self.err("expected `)` closing gate parameters")),
            }
        }

        if angles.len() != exp_params {
            return Err(self.err_at(
                &name_tok,
                format!(
                    "gate `{name}` expects {exp_params} angle parameter(s), got {}",
                    angles.len()
                ),
            ));
        }

        let mut qubits = Vec::new();
        if matches!(
            self.peek(),
            Some(Tok {
                kind: TokKind::Ident(_),
                ..
            })
        ) {
            loop {
                qubits.push(self.parse_qubit_operand()?);
                if matches!(self.peek(), Some(Tok { kind: TokKind::Comma, .. })) {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }

        if qubits.len() != exp_qubits {
            return Err(self.err_at(
                &name_tok,
                format!(
                    "gate `{name}` arity mismatch: expected {exp_qubits} qubit operand(s), got {}",
                    qubits.len()
                ),
            ));
        }

        for i in 0..qubits.len() {
            for j in (i + 1)..qubits.len() {
                if qubits[i] == qubits[j] {
                    return Err(self.err_at(
                        &name_tok,
                        format!(
                            "gate `{name}` cannot use duplicate qubit `{}[{}]`",
                            qubits[i].0, qubits[i].1
                        ),
                    ));
                }
            }
        }

        self.expect_semi()?;
        self.gates.push(ValidatedGate {
            name,
            angles,
            qubits,
            cbits: Vec::new(),
        });
        Ok(())
    }

    fn parse_angle_expr(&mut self) -> Result<AngleValue, QasmDiagnostic> {
        let sym = self.parse_angle_add()?;
        if let Some(v) = sym.try_eval(&HashMap::new()) {
            if !v.is_finite() {
                return Err(self.err(format!("non-finite gate angle `{v}`")));
            }
            Ok(AngleValue::Concrete(v))
        } else {
            Ok(AngleValue::Symbolic(sym))
        }
    }

    fn parse_angle_add(&mut self) -> Result<SymbolicAngle, QasmDiagnostic> {
        let mut lhs = self.parse_angle_mul()?;
        while let Some(t) = self.peek() {
            match t.kind {
                TokKind::Plus => {
                    self.pos += 1;
                    let rhs = self.parse_angle_mul()?;
                    lhs = SymbolicAngle::Add(Box::new(lhs), Box::new(rhs));
                }
                TokKind::Minus => {
                    self.pos += 1;
                    let rhs = self.parse_angle_mul()?;
                    lhs = SymbolicAngle::Sub(Box::new(lhs), Box::new(rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_angle_mul(&mut self) -> Result<SymbolicAngle, QasmDiagnostic> {
        let mut lhs = self.parse_angle_unary()?;
        while let Some(t) = self.peek() {
            match t.kind {
                TokKind::Star => {
                    self.pos += 1;
                    let rhs = self.parse_angle_unary()?;
                    lhs = SymbolicAngle::Mul(Box::new(lhs), Box::new(rhs));
                }
                TokKind::Slash => {
                    let slash_tok = t.clone();
                    self.pos += 1;
                    let rhs = self.parse_angle_unary()?;
                    if let Some(rv) = rhs.try_eval(&HashMap::new()) {
                        if rv == 0.0 {
                            return Err(self.err_at(&slash_tok, "division by zero in gate angle"));
                        }
                    }
                    lhs = SymbolicAngle::Div(Box::new(lhs), Box::new(rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_angle_unary(&mut self) -> Result<SymbolicAngle, QasmDiagnostic> {
        if matches!(self.peek(), Some(Tok { kind: TokKind::Minus, .. })) {
            self.pos += 1;
            let inner = self.parse_angle_unary()?;
            return Ok(SymbolicAngle::Neg(Box::new(inner)));
        }
        if matches!(self.peek(), Some(Tok { kind: TokKind::Plus, .. })) {
            self.pos += 1;
            return self.parse_angle_unary();
        }
        self.parse_angle_primary()
    }

    fn parse_angle_primary(&mut self) -> Result<SymbolicAngle, QasmDiagnostic> {
        match self.next().cloned() {
            Some(Tok { kind: TokKind::Float(v), line, col }) => {
                if !v.is_finite() {
                    return Err(QasmDiagnostic {
                        line,
                        col,
                        message: format!("non-finite gate angle `{v}`"),
                    });
                }
                Ok(SymbolicAngle::Const(v))
            }
            Some(Tok { kind: TokKind::Int(v), .. }) => Ok(SymbolicAngle::Const(v as f64)),
            Some(Tok { kind: TokKind::LParen, .. }) => {
                let inner = self.parse_angle_add()?;
                match self.next().cloned() {
                    Some(Tok { kind: TokKind::RParen, .. }) => Ok(inner),
                    Some(t) => Err(self.err_at(&t, "expected `)` in angle expression")),
                    None => Err(self.err("expected `)` in angle expression")),
                }
            }
            Some(Tok { kind: TokKind::Ident(s), line, col }) => match s.as_str() {
                "pi" => Ok(SymbolicAngle::Const(PI)),
                "tau" => Ok(SymbolicAngle::Const(TAU)),
                "euler" => Ok(SymbolicAngle::Const(E)),
                _ if is_non_finite_keyword(&s) => Err(QasmDiagnostic {
                    line,
                    col,
                    message: format!("non-finite gate angle `{s}` is forbidden"),
                }),
                _ if self.inputs.contains(&s) => Ok(SymbolicAngle::Param(s)),
                _ => Err(QasmDiagnostic {
                    line,
                    col,
                    message: format!("undeclared identifier `{s}` in gate angle"),
                }),
            },
            Some(t) => Err(self.err_at(&t, format!("expected angle expression, found `{:?}`", t.kind))),
            None => Err(self.err("expected angle expression before EOF")),
        }
    }
}

fn is_non_finite_keyword(s: &str) -> bool {
    matches!(
        s.to_ascii_lowercase().as_str(),
        "nan" | "inf" | "infinity"
    )
}

fn is_reserved_non_ident(s: &str) -> bool {
    crate::qasm3::is_qasm3_reserved(s)
}

/// Strictly lexes, parses, and type-checks OpenQASM 3.0 source.
pub fn validate_openqasm3_detailed(src: &str) -> Result<ValidatedProgram, QasmDiagnostic> {
    let toks = lex_qasm3(src)?;
    if toks.is_empty() {
        return Err(QasmDiagnostic {
            line: 1,
            col: 1,
            message: "empty OpenQASM 3.0 source".to_string(),
        });
    }
    Parser::new(&toks).parse_program()
}

/// Strictly validates OpenQASM 3.0 source, returning `Ok(())` or a `QasmError::Validation`.
pub fn validate_openqasm3(src: &str) -> Result<(), QasmError> {
    validate_openqasm3_detailed(src)
        .map(|_| ())
        .map_err(|d| QasmError::Validation(format!("{}:{}: {}", d.line, d.col, d.message)))
}
