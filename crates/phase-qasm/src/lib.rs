pub mod cudaq;
pub mod gridsynth;
pub mod qasm3;
pub mod validator;
pub mod verify_equiv;
pub mod zx_graph;
pub mod zx_opt;

use std::collections::HashMap;
use std::f64::consts::PI;

use phase_ast::{
    AssignOp, BaseType, BinOp, Block, CastType, ConstDim, ElseBranch, Expr, ExprKind, ItemBody,
    Literal, PatternKind, Program, QKernelDecl, RefInner, Stmt, TailStmt, TypeExpr, UnaryOp,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use cudaq::{circuit_to_cudaq, emit_cudaq, emit_cudaq_with_options};
pub use gridsynth::{
    CircuitSynthReport, GridSynthResult, synthesize_circuit_clifford_t,
    synthesize_circuit_clifford_t_with_raw, synthesize_rz_clifford_t,
};
pub use qasm3::{
    circuit_to_openqasm3, circuits_to_openqasm3, emit_openqasm3, emit_openqasm3_with_params,
};
pub use validator::{
    QasmDiagnostic, ValidatedGate, ValidatedProgram, validate_openqasm3,
    validate_openqasm3_detailed,
};
pub use verify_equiv::{EquivProofMethod, EquivReceipt, verify_circuit_equivalence};
pub use zx_graph::{CtGate, FastZxGraph, zx_graph_optimize_clifford_t};
pub use zx_opt::{
    optimize_circuit, optimize_circuit_clifford_t, try_optimize_circuit,
    try_optimize_circuit_clifford_t,
};

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum QasmError {
    #[error("no `qkernel` items found in program")]
    NoQKernels,
    #[error("unsupported quantum construct in `{kernel}`: {detail}")]
    Unsupported { kernel: String, detail: String },
    #[error("invalid qubit index {index} for register of size {width} in `{kernel}`")]
    QubitOutOfRange {
        kernel: String,
        index: isize,
        width: usize,
    },
    #[error("gate `{gate}` in `{kernel}` received wrong arity: expected {expected}, got {got}")]
    GateArityMismatch {
        kernel: String,
        gate: String,
        expected: usize,
        got: usize,
    },
    #[error("two-qubit gate `{gate}` in `{kernel}` uses duplicate qubit index {qubit}")]
    DuplicateQubit {
        kernel: String,
        gate: String,
        qubit: usize,
    },
    #[error("non-finite floating-point angle in `{kernel}`: {detail}")]
    NonFiniteAngle { kernel: String, detail: String },
    #[error("non-constant integer expression in `{kernel}`: {detail}")]
    NonConstantInt { kernel: String, detail: String },
    #[error("unresolved symbol `{name}` in `{kernel}`")]
    UnresolvedSymbol { kernel: String, name: String },
    #[error("OpenQASM 3.0 validation error: {0}")]
    Validation(String),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SymbolicAngle {
    Const(f64),
    Param(String),
    Neg(Box<SymbolicAngle>),
    Add(Box<SymbolicAngle>, Box<SymbolicAngle>),
    Sub(Box<SymbolicAngle>, Box<SymbolicAngle>),
    Mul(Box<SymbolicAngle>, Box<SymbolicAngle>),
    Div(Box<SymbolicAngle>, Box<SymbolicAngle>),
}

impl SymbolicAngle {
    pub fn try_eval(&self, env: &HashMap<String, f64>) -> Option<f64> {
        match self {
            SymbolicAngle::Const(v) => Some(*v),
            SymbolicAngle::Param(name) => env.get(name).copied(),
            SymbolicAngle::Neg(inner) => inner.try_eval(env).map(|v| -v),
            SymbolicAngle::Add(a, b) => Some(a.try_eval(env)? + b.try_eval(env)?),
            SymbolicAngle::Sub(a, b) => Some(a.try_eval(env)? - b.try_eval(env)?),
            SymbolicAngle::Mul(a, b) => Some(a.try_eval(env)? * b.try_eval(env)?),
            SymbolicAngle::Div(a, b) => {
                let rhs = b.try_eval(env)?;
                if rhs == 0.0 {
                    None
                } else {
                    Some(a.try_eval(env)? / rhs)
                }
            }
        }
    }

    pub fn is_finite_const(&self) -> bool {
        match self {
            SymbolicAngle::Const(v) => v.is_finite(),
            SymbolicAngle::Param(_) => true,
            SymbolicAngle::Neg(a) => a.is_finite_const(),
            SymbolicAngle::Add(a, b)
            | SymbolicAngle::Sub(a, b)
            | SymbolicAngle::Mul(a, b)
            | SymbolicAngle::Div(a, b) => a.is_finite_const() && b.is_finite_const(),
        }
    }

    pub fn to_expr_string(&self) -> String {
        self.to_expr_string_mapped(&HashMap::new())
    }

    pub fn to_expr_string_mapped(&self, rename: &HashMap<String, String>) -> String {
        match self {
            SymbolicAngle::Const(v) => format_f64(*v),
            SymbolicAngle::Param(name) => rename.get(name).cloned().unwrap_or_else(|| name.clone()),
            SymbolicAngle::Neg(a) => match a.as_ref() {
                SymbolicAngle::Param(_) | SymbolicAngle::Const(_) => {
                    format!("-{}", a.to_expr_string_mapped(rename))
                }
                _ => format!("-({})", a.to_expr_string_mapped(rename)),
            },
            SymbolicAngle::Add(a, b) => format!(
                "({} + {})",
                a.to_expr_string_mapped(rename),
                b.to_expr_string_mapped(rename)
            ),
            SymbolicAngle::Sub(a, b) => format!(
                "({} - {})",
                a.to_expr_string_mapped(rename),
                b.to_expr_string_mapped(rename)
            ),
            SymbolicAngle::Mul(a, b) => format!(
                "({} * {})",
                a.to_expr_string_mapped(rename),
                b.to_expr_string_mapped(rename)
            ),
            SymbolicAngle::Div(a, b) => format!(
                "({} / {})",
                a.to_expr_string_mapped(rename),
                b.to_expr_string_mapped(rename)
            ),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AngleValue {
    Concrete(f64),
    Symbolic(SymbolicAngle),
}

impl AngleValue {
    pub fn as_concrete(&self) -> Option<f64> {
        match self {
            AngleValue::Concrete(v) => Some(*v),
            AngleValue::Symbolic(s) => s.try_eval(&HashMap::new()),
        }
    }

    pub fn bind(&self, env: &HashMap<String, f64>) -> Result<AngleValue, QasmError> {
        match self {
            AngleValue::Concrete(v) => Ok(AngleValue::Concrete(*v)),
            AngleValue::Symbolic(s) => {
                if let Some(v) = s.try_eval(env) {
                    if !v.is_finite() {
                        return Err(QasmError::NonFiniteAngle {
                            kernel: "<bind>".to_string(),
                            detail: format!("evaluated angle is non-finite: {v}"),
                        });
                    }
                    Ok(AngleValue::Concrete(v))
                } else {
                    Ok(AngleValue::Symbolic(s.clone()))
                }
            }
        }
    }

    pub fn is_zero_concrete(&self) -> bool {
        if let Some(v) = self.as_concrete() {
            if !v.is_finite() {
                return false;
            }
            let m = v.rem_euclid(2.0 * PI);
            m < 1e-11 || (2.0 * PI - m) < 1e-11
        } else {
            false
        }
    }

    pub fn to_expr_string(&self) -> String {
        self.to_expr_string_mapped(&HashMap::new())
    }

    pub fn to_expr_string_mapped(&self, rename: &HashMap<String, String>) -> String {
        match self {
            AngleValue::Concrete(v) => format_f64(*v),
            AngleValue::Symbolic(s) => s.to_expr_string_mapped(rename),
        }
    }
}

pub(crate) fn format_f64(v: f64) -> String {
    if !v.is_finite() {
        return format!("{v}");
    }
    if v == 0.0 {
        "0.0".to_string()
    } else {
        let s = format!("{v:.15}");
        let trimmed = s.trim_end_matches('0');
        if trimmed.ends_with('.') {
            format!("{trimmed}0")
        } else {
            trimmed.to_string()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GateOp {
    H(usize),
    X(usize),
    Y(usize),
    Z(usize),
    S(usize),
    Sdg(usize),
    T(usize),
    Tdg(usize),
    Rx(usize, AngleValue),
    Ry(usize, AngleValue),
    Rz(usize, AngleValue),
    Cnot(usize, usize),
    Cz(usize, usize),
    Swap(usize, usize),
    Reset(usize),
    Measure { qubit: usize, cbit: usize },
}

impl GateOp {
    pub fn is_two_qubit(&self) -> bool {
        matches!(self, GateOp::Cnot(_, _) | GateOp::Cz(_, _) | GateOp::Swap(_, _))
    }

    pub fn is_measurement_or_reset(&self) -> bool {
        matches!(self, GateOp::Measure { .. } | GateOp::Reset(_))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantumCircuit {
    pub name: String,
    pub num_qubits: usize,
    pub num_cbits: usize,
    pub params: Vec<String>,
    pub ops: Vec<GateOp>,
    pub measure_all: bool,
}

impl QuantumCircuit {
    pub fn new(name: impl Into<String>, num_qubits: usize) -> Self {
        Self {
            name: name.into(),
            num_qubits,
            num_cbits: 0,
            params: Vec::new(),
            ops: Vec::new(),
            measure_all: false,
        }
    }

    pub fn bind_params(&self, bindings: &HashMap<String, f64>) -> Result<Self, QasmError> {
        let mut ops = Vec::with_capacity(self.ops.len());
        for op in &self.ops {
            let bound = match op {
                GateOp::Rx(q, a) => GateOp::Rx(*q, a.bind(bindings)?),
                GateOp::Ry(q, a) => GateOp::Ry(*q, a.bind(bindings)?),
                GateOp::Rz(q, a) => GateOp::Rz(*q, a.bind(bindings)?),
                other => other.clone(),
            };
            ops.push(bound);
        }
        let remaining_params: Vec<String> = self
            .params
            .iter()
            .filter(|p| !bindings.contains_key(p.as_str()))
            .cloned()
            .collect();
        Ok(Self {
            name: self.name.clone(),
            num_qubits: self.num_qubits,
            num_cbits: self.num_cbits,
            params: remaining_params,
            ops,
            measure_all: self.measure_all,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SimBackend {
    CliffordTableau,
    StatevectorFcma,
    MpsTensorNet,
    QpuExport,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceEstimate {
    pub num_qubits: usize,
    pub num_cbits: usize,
    pub gate_1q: usize,
    pub gate_2q: usize,
    pub t_count: usize,
    pub depth: usize,
    pub is_clifford: bool,
    pub recommended_backend: SimBackend,
}

fn is_pi_multiple(theta: f64, step: f64) -> Option<i64> {
    if !theta.is_finite() {
        return None;
    }
    let m = theta.rem_euclid(2.0 * PI);
    let q = (m / step).round();
    if (m - q * step).abs() < 1e-11 {
        Some(q as i64)
    } else {
        None
    }
}

/// Estimates qubit, classical-bit, 1Q/2Q gate counts, T-count, circuit depth,
/// Cliffordness, and recommended simulation/execution backend for a lowered circuit.
pub fn estimate_resources(circuit: &QuantumCircuit) -> ResourceEstimate {
    let mut gate_1q = 0usize;
    let mut gate_2q = 0usize;
    let mut t_count = 0usize;
    let mut is_clifford = true;
    let mut layers = vec![0usize; circuit.num_qubits.max(1)];

    for op in &circuit.ops {
        match op {
            GateOp::H(q)
            | GateOp::X(q)
            | GateOp::Y(q)
            | GateOp::Z(q)
            | GateOp::S(q)
            | GateOp::Sdg(q) => {
                gate_1q += 1;
                if *q < layers.len() {
                    layers[*q] += 1;
                }
            }
            GateOp::T(q) | GateOp::Tdg(q) => {
                gate_1q += 1;
                t_count += 1;
                is_clifford = false;
                if *q < layers.len() {
                    layers[*q] += 1;
                }
            }
            GateOp::Rx(q, ang) | GateOp::Ry(q, ang) | GateOp::Rz(q, ang) => {
                if ang.is_zero_concrete() {
                    continue;
                }
                gate_1q += 1;
                if *q < layers.len() {
                    layers[*q] += 1;
                }
                match ang.as_concrete() {
                    Some(theta) => {
                        if let Some(k) = is_pi_multiple(theta, PI * 0.25) {
                            let k_mod8 = k.rem_euclid(8);
                            if k_mod8 % 2 == 1 {
                                t_count += 1;
                                is_clifford = false;
                            }
                        } else {
                            is_clifford = false;
                        }
                    }
                    None => {
                        is_clifford = false;
                    }
                }
            }
            GateOp::Cnot(a, b) | GateOp::Cz(a, b) | GateOp::Swap(a, b) => {
                gate_2q += 1;
                let da = layers.get(*a).copied().unwrap_or(0);
                let db = layers.get(*b).copied().unwrap_or(0);
                let d = da.max(db) + 1;
                if *a < layers.len() {
                    layers[*a] = d;
                }
                if *b < layers.len() {
                    layers[*b] = d;
                }
            }
            GateOp::Reset(q) => {
                if *q < layers.len() {
                    layers[*q] += 1;
                }
            }
            GateOp::Measure { qubit, .. } => {
                if *qubit < layers.len() {
                    layers[*qubit] += 1;
                }
            }
        }
    }

    let depth = if circuit.num_qubits == 0 {
        0
    } else {
        layers.into_iter().max().unwrap_or(0)
    };

    let recommended_backend = if is_clifford {
        SimBackend::CliffordTableau
    } else if circuit.num_qubits <= 22 {
        SimBackend::StatevectorFcma
    } else if circuit.num_qubits <= 100 {
        SimBackend::MpsTensorNet
    } else {
        SimBackend::QpuExport
    };

    ResourceEstimate {
        num_qubits: circuit.num_qubits,
        num_cbits: circuit.num_cbits,
        gate_1q,
        gate_2q,
        t_count,
        depth,
        is_clifford,
        recommended_backend,
    }
}

pub fn estimate_program_resources(
    prog: &Program,
) -> Result<Vec<(String, ResourceEstimate)>, QasmError> {
    let circuits = lower_program_to_circuits(prog)?;
    Ok(circuits
        .into_iter()
        .map(|c| {
            let est = estimate_resources(&c);
            (c.name, est)
        })
        .collect())
}

#[derive(Debug, Clone)]
enum LocalVal {
    Int(i64),
    Float(SymbolicAngle),
    QReg { offset: usize, len: usize },
    QBit(usize),
}

struct LowerCtx {
    kernel: String,
    consts_int: HashMap<String, i64>,
    consts_float: HashMap<String, f64>,
    env: HashMap<String, LocalVal>,
    scope_stack: Vec<HashMap<String, Option<LocalVal>>>,
    params: Vec<String>,
    num_qubits: usize,
    num_cbits: usize,
    ops: Vec<GateOp>,
    measure_all: bool,
    returned: bool,
}

impl LowerCtx {
    fn new(kernel: String, consts_int: HashMap<String, i64>, consts_float: HashMap<String, f64>) -> Self {
        Self {
            kernel,
            consts_int,
            consts_float,
            env: HashMap::new(),
            scope_stack: Vec::new(),
            params: Vec::new(),
            num_qubits: 0,
            num_cbits: 0,
            ops: Vec::new(),
            measure_all: false,
            returned: false,
        }
    }

    fn is_int_type_name(name: &str) -> bool {
        matches!(
            name,
            "i8" | "i16" | "i32" | "i64" | "isize" | "u8" | "u16" | "u32" | "u64" | "usize"
        )
    }

    fn is_float_type_name(name: &str) -> bool {
        matches!(name, "f16" | "f32" | "f64")
    }

    fn is_int_cast_type(ty: &CastType) -> bool {
        match ty {
            CastType::Path(p) => Self::is_int_type_name(&p.as_joined()),
            CastType::Paren(t) => matches!(
                &t.base,
                BaseType::Named { path, type_args }
                    if type_args.is_empty() && Self::is_int_type_name(&path.as_joined())
            ),
            CastType::Ptr { .. } => false,
        }
    }

    fn is_float_type_expr(ty: &TypeExpr) -> bool {
        matches!(
            &ty.base,
            BaseType::Named { path, type_args }
                if type_args.is_empty() && Self::is_float_type_name(&path.as_joined())
        )
    }

    fn bind_scoped(&mut self, name: String, val: Option<LocalVal>) {
        if let Some(frame) = self.scope_stack.last_mut() {
            frame
                .entry(name.clone())
                .or_insert_with(|| self.env.get(&name).cloned());
        }
        match val {
            Some(v) => {
                self.env.insert(name, v);
            }
            None => {
                self.env.remove(&name);
            }
        }
    }

    fn alloc_qreg(&mut self, len: usize) -> Result<usize, QasmError> {
        if len == 0 {
            return Err(QasmError::Unsupported {
                kernel: self.kernel.clone(),
                detail: "zero-width qreg<0> is invalid".to_string(),
            });
        }
        let off = self.num_qubits;
        self.num_qubits += len;
        Ok(off)
    }

    fn eval_int(&self, expr: &Expr) -> Result<i64, QasmError> {
        let overflow_err = |detail: String| QasmError::NonConstantInt {
            kernel: self.kernel.clone(),
            detail,
        };
        match &expr.kind {
            ExprKind::Literal(Literal::Int { value, .. }) => i64::try_from(*value)
                .map_err(|_| overflow_err(format!("integer literal `{value}` overflows i64"))),
            ExprKind::Path(p) => {
                let name = p.as_joined();
                if let Some(LocalVal::Int(v)) = self.env.get(&name) {
                    return Ok(*v);
                }
                if let Some(v) = self.consts_int.get(&name) {
                    return Ok(*v);
                }
                Err(QasmError::NonConstantInt {
                    kernel: self.kernel.clone(),
                    detail: format!("unknown integer symbol `{name}`"),
                })
            }
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => {
                if let ExprKind::Literal(Literal::Int { value, .. }) = &inner.kind {
                    if *value == (i64::MAX as u64) + 1 {
                        return Ok(i64::MIN);
                    }
                }
                self.eval_int(inner)?
                    .checked_neg()
                    .ok_or_else(|| overflow_err("integer negation overflow".to_string()))
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let l = self.eval_int(lhs)?;
                let r = self.eval_int(rhs)?;
                match op {
                    BinOp::Add => l
                        .checked_add(r)
                        .ok_or_else(|| overflow_err(format!("integer addition overflow: {l} + {r}"))),
                    BinOp::Sub => l
                        .checked_sub(r)
                        .ok_or_else(|| overflow_err(format!("integer subtraction overflow: {l} - {r}"))),
                    BinOp::Mul => l
                        .checked_mul(r)
                        .ok_or_else(|| overflow_err(format!("integer multiplication overflow: {l} * {r}"))),
                    BinOp::Div => {
                        if r == 0 {
                            Err(overflow_err("division by zero in index/bound".to_string()))
                        } else {
                            l.checked_div(r).ok_or_else(|| {
                                overflow_err(format!("integer division overflow: {l} / {r}"))
                            })
                        }
                    }
                    BinOp::Rem => {
                        if r == 0 {
                            Err(overflow_err("modulo by zero in index/bound".to_string()))
                        } else {
                            l.checked_rem(r).ok_or_else(|| {
                                overflow_err(format!("integer remainder overflow: {l} % {r}"))
                            })
                        }
                    }
                    BinOp::BitAnd => Ok(l & r),
                    BinOp::BitOr => Ok(l | r),
                    BinOp::BitXor => Ok(l ^ r),
                    BinOp::Shl => u32::try_from(r)
                        .ok()
                        .and_then(|s| l.checked_shl(s))
                        .ok_or_else(|| {
                            overflow_err(format!("invalid left shift count `{r}` for i64"))
                        }),
                    BinOp::Shr => u32::try_from(r)
                        .ok()
                        .and_then(|s| l.checked_shr(s))
                        .ok_or_else(|| {
                            overflow_err(format!("invalid right shift count `{r}` for i64"))
                        }),
                    _ => Err(overflow_err(format!(
                        "unsupported binary operator `{}` in integer expr",
                        op.as_str()
                    ))),
                }
            }
            ExprKind::Cast { expr: inner, ty } => {
                if Self::is_int_cast_type(ty) {
                    self.eval_int(inner)
                } else {
                    Err(overflow_err(format!(
                        "non-integer cast `{ty:?}` cannot evaluate as compile-time integer"
                    )))
                }
            }
            other => Err(overflow_err(format!(
                "cannot evaluate `{other:?}` as compile-time integer"
            ))),
        }
    }

    fn eval_const_dim(&self, dim: &ConstDim) -> Result<usize, QasmError> {
        let v = match dim {
            ConstDim::Int { value, .. } => i64::try_from(*value).map_err(|_| {
                QasmError::NonConstantInt {
                    kernel: self.kernel.clone(),
                    detail: format!("qreg dimension `{value}` overflows i64"),
                }
            })?,
            ConstDim::Ident { name, .. } => {
                if let Some(LocalVal::Int(iv)) = self.env.get(name) {
                    *iv
                } else if let Some(iv) = self.consts_int.get(name) {
                    *iv
                } else {
                    return Err(QasmError::UnresolvedSymbol {
                        kernel: self.kernel.clone(),
                        name: name.clone(),
                    });
                }
            }
            ConstDim::Expr(e) => self.eval_int(e)?,
        };
        if v <= 0 {
            return Err(QasmError::Unsupported {
                kernel: self.kernel.clone(),
                detail: format!("qreg dimension must be >= 1, got {v}"),
            });
        }
        Ok(v as usize)
    }

    fn eval_angle(&self, expr: &Expr) -> Result<AngleValue, QasmError> {
        let sym = self.eval_sym_angle(expr)?;
        if !sym.is_finite_const() {
            return Err(QasmError::NonFiniteAngle {
                kernel: self.kernel.clone(),
                detail: "non-finite float literal in gate angle".to_string(),
            });
        }
        if let Some(v) = sym.try_eval(&HashMap::new()) {
            if !v.is_finite() {
                return Err(QasmError::NonFiniteAngle {
                    kernel: self.kernel.clone(),
                    detail: format!("gate angle evaluated to non-finite {v}"),
                });
            }
            Ok(AngleValue::Concrete(v))
        } else {
            Ok(AngleValue::Symbolic(sym))
        }
    }

    fn eval_sym_angle(&self, expr: &Expr) -> Result<SymbolicAngle, QasmError> {
        match &expr.kind {
            ExprKind::Literal(Literal::Float { value, .. }) => {
                if !value.is_finite() {
                    return Err(QasmError::NonFiniteAngle {
                        kernel: self.kernel.clone(),
                        detail: format!("non-finite float literal `{value}`"),
                    });
                }
                Ok(SymbolicAngle::Const(*value))
            }
            ExprKind::Literal(Literal::Int { value, .. }) => Ok(SymbolicAngle::Const(*value as f64)),
            ExprKind::Path(p) => {
                let name = p.as_joined();
                match self.env.get(&name) {
                    Some(LocalVal::Float(s)) => Ok(s.clone()),
                    Some(LocalVal::Int(i)) => Ok(SymbolicAngle::Const(*i as f64)),
                    _ => {
                        if let Some(f) = self.consts_float.get(&name) {
                            Ok(SymbolicAngle::Const(*f))
                        } else if let Some(i) = self.consts_int.get(&name) {
                            Ok(SymbolicAngle::Const(*i as f64))
                        } else {
                            Err(QasmError::UnresolvedSymbol {
                                kernel: self.kernel.clone(),
                                name,
                            })
                        }
                    }
                }
            }
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => {
                let s = self.eval_sym_angle(inner)?;
                if let SymbolicAngle::Const(v) = s {
                    Ok(SymbolicAngle::Const(-v))
                } else {
                    Ok(SymbolicAngle::Neg(Box::new(s)))
                }
            }
            ExprKind::Cast { expr: inner, ty } => {
                if Self::is_int_cast_type(ty) {
                    if let Ok(iv) = self.eval_int(inner) {
                        Ok(SymbolicAngle::Const(iv as f64))
                    } else if let Ok(SymbolicAngle::Const(fv)) = self.eval_sym_angle(inner) {
                        if !fv.is_finite() {
                            return Err(QasmError::NonFiniteAngle {
                                kernel: self.kernel.clone(),
                                detail: format!("non-finite float `{fv}` cast to integer"),
                            });
                        }
                        Ok(SymbolicAngle::Const((fv as i64) as f64))
                    } else {
                        Err(QasmError::Unsupported {
                            kernel: self.kernel.clone(),
                            detail: format!("unsupported symbolic cast to integer `{ty:?}`"),
                        })
                    }
                } else if let Ok(iv) = self.eval_int(inner) {
                    Ok(SymbolicAngle::Const(iv as f64))
                } else {
                    self.eval_sym_angle(inner)
                }
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let l = self.eval_sym_angle(lhs)?;
                let r = self.eval_sym_angle(rhs)?;
                if let (SymbolicAngle::Const(lv), SymbolicAngle::Const(rv)) = (&l, &r) {
                    let v = match op {
                        BinOp::Add => lv + rv,
                        BinOp::Sub => lv - rv,
                        BinOp::Mul => lv * rv,
                        BinOp::Div => {
                            if *rv == 0.0 {
                                return Err(QasmError::NonFiniteAngle {
                                    kernel: self.kernel.clone(),
                                    detail: "division by zero in gate angle".to_string(),
                                });
                            }
                            lv / rv
                        }
                        _ => {
                            return Err(QasmError::Unsupported {
                                kernel: self.kernel.clone(),
                                detail: format!("unsupported op `{}` in angle", op.as_str()),
                            });
                        }
                    };
                    if !v.is_finite() {
                        return Err(QasmError::NonFiniteAngle {
                            kernel: self.kernel.clone(),
                            detail: format!("non-finite gate angle {v}"),
                        });
                    }
                    return Ok(SymbolicAngle::Const(v));
                }
                match op {
                    BinOp::Add => Ok(SymbolicAngle::Add(Box::new(l), Box::new(r))),
                    BinOp::Sub => Ok(SymbolicAngle::Sub(Box::new(l), Box::new(r))),
                    BinOp::Mul => Ok(SymbolicAngle::Mul(Box::new(l), Box::new(r))),
                    BinOp::Div => Ok(SymbolicAngle::Div(Box::new(l), Box::new(r))),
                    _ => Err(QasmError::Unsupported {
                        kernel: self.kernel.clone(),
                        detail: format!("unsupported op `{}` in angle", op.as_str()),
                    }),
                }
            }
            other => Err(QasmError::Unsupported {
                kernel: self.kernel.clone(),
                detail: format!("unsupported angle expression `{other:?}`"),
            }),
        }
    }

    fn resolve_qubit_expr(&self, expr: &Expr) -> Result<usize, QasmError> {
        match &expr.kind {
            ExprKind::Unary {
                op: UnaryOp::Ref | UnaryOp::RefMut,
                expr: inner,
            } => self.resolve_qubit_expr(inner),
            ExprKind::Path(p) => {
                let name = p.as_joined();
                match self.env.get(&name) {
                    Some(LocalVal::QBit(idx)) => Ok(*idx),
                    Some(_) => Err(QasmError::Unsupported {
                        kernel: self.kernel.clone(),
                        detail: format!("`{name}` is not a `qbit`"),
                    }),
                    None => Err(QasmError::UnresolvedSymbol {
                        kernel: self.kernel.clone(),
                        name,
                    }),
                }
            }
            ExprKind::Index { target, indices } => {
                if indices.len() != 1 {
                    return Err(QasmError::Unsupported {
                        kernel: self.kernel.clone(),
                        detail: "qreg indexing requires exactly 1 index".to_string(),
                    });
                }
                let idx_val = self.eval_int(&indices[0])?;
                let (offset, len) = match &target.kind {
                    ExprKind::Path(p) => {
                        let name = p.as_joined();
                        match self.env.get(&name) {
                            Some(LocalVal::QReg { offset, len }) => (*offset, *len),
                            _ => {
                                return Err(QasmError::UnresolvedSymbol {
                                    kernel: self.kernel.clone(),
                                    name,
                                });
                            }
                        }
                    }
                    _ => {
                        return Err(QasmError::Unsupported {
                            kernel: self.kernel.clone(),
                            detail: "complex qreg target in indexing".to_string(),
                        });
                    }
                };
                if idx_val < 0 || (idx_val as usize) >= len {
                    return Err(QasmError::QubitOutOfRange {
                        kernel: self.kernel.clone(),
                        index: idx_val as isize,
                        width: len,
                    });
                }
                Ok(offset + idx_val as usize)
            }
            other => Err(QasmError::Unsupported {
                kernel: self.kernel.clone(),
                detail: format!("expected qubit operand, got `{other:?}`"),
            }),
        }
    }

    fn resolve_qreg_expr(&self, expr: &Expr) -> Result<(usize, usize), QasmError> {
        match &expr.kind {
            ExprKind::Path(p) => {
                let name = p.as_joined();
                match self.env.get(&name) {
                    Some(LocalVal::QReg { offset, len }) => Ok((*offset, *len)),
                    _ => Err(QasmError::UnresolvedSymbol {
                        kernel: self.kernel.clone(),
                        name,
                    }),
                }
            }
            _ => Err(QasmError::Unsupported {
                kernel: self.kernel.clone(),
                detail: "expected qreg identifier".to_string(),
            }),
        }
    }

    fn lower_block(&mut self, block: &Block) -> Result<(), QasmError> {
        if self.returned {
            return Ok(());
        }
        self.scope_stack.push(HashMap::new());
        let res = (|| {
            for stmt in &block.stmts {
                if self.returned {
                    break;
                }
                self.lower_stmt(stmt)?;
            }
            if !self.returned {
                if let Some(tail) = &block.tail {
                    self.lower_tail(tail)?;
                }
            }
            Ok(())
        })();
        if let Some(saved) = self.scope_stack.pop() {
            for (name, prev) in saved {
                if let Some(v) = prev {
                    self.env.insert(name, v);
                } else {
                    self.env.remove(&name);
                }
            }
        }
        res
    }

    fn lower_stmt(&mut self, stmt: &Stmt) -> Result<(), QasmError> {
        match stmt {
            Stmt::Tail(tail) => self.lower_tail(tail),
            Stmt::For {
                var, iter, body, ..
            }
            | Stmt::ParFor {
                var, iter, body, ..
            } => {
                let (start, end, inclusive) = match &iter.kind {
                    ExprKind::Range {
                        inclusive,
                        start,
                        end,
                    } => (self.eval_int(start)?, self.eval_int(end)?, *inclusive),
                    _ => {
                        return Err(QasmError::Unsupported {
                            kernel: self.kernel.clone(),
                            detail: "qkernel `for` loop requires a constant `start..end` or `start..=end` range".to_string(),
                        });
                    }
                };
                const MAX_STATIC_UNROLL_ITERS: u128 = 65_536;
                let count: u128 = if inclusive {
                    if end < start {
                        0
                    } else {
                        (end as i128 - start as i128 + 1) as u128
                    }
                } else if end <= start {
                    0
                } else {
                    (end as i128 - start as i128) as u128
                };
                if count > MAX_STATIC_UNROLL_ITERS {
                    return Err(QasmError::Unsupported {
                        kernel: self.kernel.clone(),
                        detail: format!(
                            "for-loop iteration count {count} exceeds static unroll limit ({MAX_STATIC_UNROLL_ITERS})"
                        ),
                    });
                }
                let prev = self.env.get(var).cloned();
                for offset in 0..count {
                    if self.returned {
                        break;
                    }
                    let v = (start as i128 + offset as i128) as i64;
                    self.env.insert(var.clone(), LocalVal::Int(v));
                    self.lower_block(body)?;
                }
                if let Some(p) = prev {
                    self.env.insert(var.clone(), p);
                } else {
                    self.env.remove(var);
                }
                Ok(())
            }
            Stmt::ParBlock { body, .. } | Stmt::Unsafe { body, .. } => self.lower_block(body),
            Stmt::While { .. } => Err(QasmError::Unsupported {
                kernel: self.kernel.clone(),
                detail: "`while` loops with dynamic bounds cannot be unrolled statically".to_string(),
            }),
        }
    }

    fn lower_tail(&mut self, tail: &TailStmt) -> Result<(), QasmError> {
        match tail {
            TailStmt::Let {
                pattern, ty, init, ..
            } => {
                let val = if ty.as_ref().is_some_and(Self::is_float_type_expr) {
                    Some(LocalVal::Float(self.eval_sym_angle(init)?))
                } else {
                    self.eval_let_init(init)?
                };
                match &pattern.kind {
                    PatternKind::Path(p) => {
                        self.bind_scoped(p.as_joined(), val);
                        Ok(())
                    }
                    PatternKind::Wildcard => Ok(()),
                    other => Err(QasmError::Unsupported {
                        kernel: self.kernel.clone(),
                        detail: format!(
                            "destructuring `let` pattern `{other:?}` is not supported in static qkernel lowering"
                        ),
                    }),
                }
            }
            TailStmt::Assign { op, lhs, rhs, .. } => {
                let ExprKind::Path(p) = &lhs.kind else {
                    return Err(QasmError::Unsupported {
                        kernel: self.kernel.clone(),
                        detail: "indexed or non-identifier assignment is not supported in static qkernel lowering"
                            .to_string(),
                    });
                };
                let name = p.as_joined();
                if *op == AssignOp::Assign {
                    if matches!(self.env.get(&name), Some(LocalVal::Float(_))) {
                        let ang = self.eval_sym_angle(rhs)?;
                        self.env.insert(name, LocalVal::Float(ang));
                        return Ok(());
                    }
                    if self.expr_is_pure_int(rhs) {
                        let iv = self.eval_int(rhs)?;
                        self.env.insert(name, LocalVal::Int(iv));
                        return Ok(());
                    }
                    if let Ok(iv) = self.eval_int(rhs) {
                        self.env.insert(name, LocalVal::Int(iv));
                        return Ok(());
                    }
                    if let Ok(ang) = self.eval_sym_angle(rhs) {
                        self.env.insert(name, LocalVal::Float(ang));
                        return Ok(());
                    }
                    return Err(QasmError::Unsupported {
                        kernel: self.kernel.clone(),
                        detail: format!(
                            "unsupported RHS expression in assignment to `{name}` in static qkernel lowering"
                        ),
                    });
                } else if let Some(&LocalVal::Int(cur)) = self.env.get(&name) {
                    let rv = self.eval_int(rhs)?;
                    let next = match op {
                        AssignOp::AddAssign => cur.checked_add(rv),
                        AssignOp::SubAssign => cur.checked_sub(rv),
                        AssignOp::MulAssign => cur.checked_mul(rv),
                        AssignOp::DivAssign if rv != 0 => cur.checked_div(rv),
                        _ => None,
                    }
                    .ok_or_else(|| QasmError::NonConstantInt {
                        kernel: self.kernel.clone(),
                        detail: format!("compound assign `{}` overflow/div0 on `{name}`", op.as_str()),
                    })?;
                    self.env.insert(name, LocalVal::Int(next));
                    return Ok(());
                } else if let Some(LocalVal::Float(cur)) = self.env.get(&name).cloned() {
                    let rv = self.eval_sym_angle(rhs)?;
                    let next = match op {
                        AssignOp::AddAssign => SymbolicAngle::Add(Box::new(cur), Box::new(rv)),
                        AssignOp::SubAssign => SymbolicAngle::Sub(Box::new(cur), Box::new(rv)),
                        AssignOp::MulAssign => SymbolicAngle::Mul(Box::new(cur), Box::new(rv)),
                        AssignOp::DivAssign => SymbolicAngle::Div(Box::new(cur), Box::new(rv)),
                        AssignOp::Assign => unreachable!(),
                    };
                    self.env.insert(name, LocalVal::Float(next));
                    return Ok(());
                } else {
                    return Err(QasmError::Unsupported {
                        kernel: self.kernel.clone(),
                        detail: format!(
                            "compound assignment `{}` to unknown local `{name}`",
                            op.as_str()
                        ),
                    });
                }
            }
            TailStmt::Return { value, .. } => {
                if let Some(e) = value {
                    self.lower_expr(e)?;
                }
                self.returned = true;
                Ok(())
            }
            TailStmt::Expr(e) => self.lower_expr(e),
            TailStmt::Assert { cond, .. } | TailStmt::Invariant { cond, .. } => {
                if !self.eval_const_bool(cond)? {
                    return Err(QasmError::Unsupported {
                        kernel: self.kernel.clone(),
                        detail: "compile-time `assert`/`invariant` evaluated to false inside qkernel"
                            .to_string(),
                    });
                }
                Ok(())
            }
            TailStmt::Break { .. } | TailStmt::Continue { .. } => Err(QasmError::Unsupported {
                kernel: self.kernel.clone(),
                detail: "`break`/`continue` in qkernel not supported".to_string(),
            }),
        }
    }

    fn eval_let_init(&mut self, init: &Expr) -> Result<Option<LocalVal>, QasmError> {
        match &init.kind {
            ExprKind::QRegNew { dim } => {
                let len = self.eval_const_dim(dim)?;
                let offset = self.alloc_qreg(len)?;
                Ok(Some(LocalVal::QReg { offset, len }))
            }
            ExprKind::Unary {
                op: UnaryOp::Ref | UnaryOp::RefMut,
                expr: inner,
            } => {
                if let Ok(idx) = self.resolve_qubit_expr(inner) {
                    return Ok(Some(LocalVal::QBit(idx)));
                }
                self.lower_expr(init)?;
                Ok(None)
            }
            ExprKind::Call { callee, args, .. } => {
                if let ExprKind::Path(p) = &callee.kind {
                    let name = p.as_joined();
                    if name == "qreg" && args.len() == 1 {
                        let len = self.eval_int(&args[0].value)?;
                        if len <= 0 {
                            return Err(QasmError::Unsupported {
                                kernel: self.kernel.clone(),
                                detail: format!("qreg size must be >= 1, got {len}"),
                            });
                        }
                        let offset = self.alloc_qreg(len as usize)?;
                        return Ok(Some(LocalVal::QReg {
                            offset,
                            len: len as usize,
                        }));
                    }
                }
                self.lower_expr(init)?;
                Ok(None)
            }
            _ => {
                if self.expr_is_pure_int(init) {
                    let iv = self.eval_int(init)?;
                    return Ok(Some(LocalVal::Int(iv)));
                }
                if let Ok(iv) = self.eval_int(init) {
                    return Ok(Some(LocalVal::Int(iv)));
                }
                if let Ok(ang) = self.eval_sym_angle(init) {
                    return Ok(Some(LocalVal::Float(ang)));
                }
                self.lower_expr(init)?;
                Ok(None)
            }
        }
    }

    fn expr_is_pure_int(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Literal(Literal::Int { .. }) => true,
            ExprKind::Path(p) => {
                let name = p.as_joined();
                matches!(self.env.get(&name), Some(LocalVal::Int(_)))
                    || self.consts_int.contains_key(&name)
            }
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => self.expr_is_pure_int(inner),
            ExprKind::Binary { op, lhs, rhs } => {
                matches!(
                    op,
                    BinOp::Add
                        | BinOp::Sub
                        | BinOp::Mul
                        | BinOp::Div
                        | BinOp::Rem
                        | BinOp::BitAnd
                        | BinOp::BitOr
                        | BinOp::BitXor
                        | BinOp::Shl
                        | BinOp::Shr
                ) && self.expr_is_pure_int(lhs)
                    && self.expr_is_pure_int(rhs)
            }
            _ => false,
        }
    }

    fn lower_expr(&mut self, expr: &Expr) -> Result<(), QasmError> {
        match &expr.kind {
            ExprKind::Block(b) => self.lower_block(b),
            ExprKind::Region { body, .. } => self.lower_block(body),
            ExprKind::If { .. } => {
                let mut cur = expr;
                loop {
                    let ExprKind::If {
                        cond,
                        then_block,
                        else_branch,
                    } = &cur.kind
                    else {
                        break self.lower_expr(cur);
                    };
                    let cond_val = self.eval_const_bool(cond)?;
                    if cond_val {
                        break self.lower_block(then_block);
                    } else if let Some(eb) = else_branch {
                        match eb {
                            ElseBranch::Block(b) => break self.lower_block(b),
                            ElseBranch::If(e) => cur = e,
                        }
                    } else {
                        break Ok(());
                    }
                }
            }
            ExprKind::Call { callee, args, .. } => {
                let name = match &callee.kind {
                    ExprKind::Path(p) => p.as_joined(),
                    _ => {
                        return Err(QasmError::Unsupported {
                            kernel: self.kernel.clone(),
                            detail: "indirect call in qkernel".to_string(),
                        });
                    }
                };
                match name.as_str() {
                    "h" | "x" | "y" | "z" | "s" | "sdg" | "t" | "tdg" => {
                        if args.len() != 1 {
                            return Err(QasmError::GateArityMismatch {
                                kernel: self.kernel.clone(),
                                gate: name,
                                expected: 1,
                                got: args.len(),
                            });
                        }
                        let q = self.resolve_qubit_expr(&args[0].value)?;
                        let op = match name.as_str() {
                            "h" => GateOp::H(q),
                            "x" => GateOp::X(q),
                            "y" => GateOp::Y(q),
                            "z" => GateOp::Z(q),
                            "s" => GateOp::S(q),
                            "sdg" => GateOp::Sdg(q),
                            "t" => GateOp::T(q),
                            _ => GateOp::Tdg(q),
                        };
                        self.ops.push(op);
                        Ok(())
                    }
                    "rx" | "ry" | "rz" => {
                        if args.len() != 2 {
                            return Err(QasmError::GateArityMismatch {
                                kernel: self.kernel.clone(),
                                gate: name,
                                expected: 2,
                                got: args.len(),
                            });
                        }
                        let q = self.resolve_qubit_expr(&args[0].value)?;
                        let ang = self.eval_angle(&args[1].value)?;
                        let op = match name.as_str() {
                            "rx" => GateOp::Rx(q, ang),
                            "ry" => GateOp::Ry(q, ang),
                            _ => GateOp::Rz(q, ang),
                        };
                        self.ops.push(op);
                        Ok(())
                    }
                    "cnot" | "cx" | "cz" | "swap" => {
                        if args.len() != 2 {
                            return Err(QasmError::GateArityMismatch {
                                kernel: self.kernel.clone(),
                                gate: name,
                                expected: 2,
                                got: args.len(),
                            });
                        }
                        let q0 = self.resolve_qubit_expr(&args[0].value)?;
                        let q1 = self.resolve_qubit_expr(&args[1].value)?;
                        if q0 == q1 {
                            return Err(QasmError::DuplicateQubit {
                                kernel: self.kernel.clone(),
                                gate: name,
                                qubit: q0,
                            });
                        }
                        let op = match name.as_str() {
                            "cnot" | "cx" => GateOp::Cnot(q0, q1),
                            "cz" => GateOp::Cz(q0, q1),
                            _ => GateOp::Swap(q0, q1),
                        };
                        self.ops.push(op);
                        Ok(())
                    }
                    "measure" | "mz" => {
                        if args.len() != 1 {
                            return Err(QasmError::GateArityMismatch {
                                kernel: self.kernel.clone(),
                                gate: name,
                                expected: 1,
                                got: args.len(),
                            });
                        }
                        let q = self.resolve_qubit_expr(&args[0].value)?;
                        let c = self.num_cbits;
                        self.num_cbits += 1;
                        self.ops.push(GateOp::Measure { qubit: q, cbit: c });
                        Ok(())
                    }
                    "measure_all" => {
                        if args.len() != 1 {
                            return Err(QasmError::GateArityMismatch {
                                kernel: self.kernel.clone(),
                                gate: name,
                                expected: 1,
                                got: args.len(),
                            });
                        }
                        let (off, len) = self.resolve_qreg_expr(&args[0].value)?;
                        if off == 0 && len == self.num_qubits && self.num_cbits == 0 {
                            self.measure_all = true;
                        }
                        for i in 0..len {
                            let c = self.num_cbits;
                            self.num_cbits += 1;
                            self.ops.push(GateOp::Measure {
                                qubit: off + i,
                                cbit: c,
                            });
                        }
                        Ok(())
                    }
                    "reset" | "reset_q" => {
                        if args.len() != 1 {
                            return Err(QasmError::GateArityMismatch {
                                kernel: self.kernel.clone(),
                                gate: name,
                                expected: 1,
                                got: args.len(),
                            });
                        }
                        if let Ok(q) = self.resolve_qubit_expr(&args[0].value) {
                            self.ops.push(GateOp::Reset(q));
                        } else if let Ok((off, len)) = self.resolve_qreg_expr(&args[0].value) {
                            for i in 0..len {
                                self.ops.push(GateOp::Reset(off + i));
                            }
                        } else {
                            return Err(QasmError::Unsupported {
                                kernel: self.kernel.clone(),
                                detail: "reset() requires qubit or qreg".to_string(),
                            });
                        }
                        Ok(())
                    }
                    "drop" => {
                        if args.len() != 1 {
                            return Err(QasmError::GateArityMismatch {
                                kernel: self.kernel.clone(),
                                gate: name,
                                expected: 1,
                                got: args.len(),
                            });
                        }
                        match &args[0].value.kind {
                            ExprKind::Path(p) => {
                                let target = p.as_joined();
                                if self.env.contains_key(&target) {
                                    Ok(())
                                } else {
                                    Err(QasmError::UnresolvedSymbol {
                                        kernel: self.kernel.clone(),
                                        name: target,
                                    })
                                }
                            }
                            other => Err(QasmError::Unsupported {
                                kernel: self.kernel.clone(),
                                detail: format!(
                                    "unsupported `drop(...)` argument `{other:?}` in static qkernel lowering"
                                ),
                            }),
                        }
                    }
                    _ => Err(QasmError::Unsupported {
                        kernel: self.kernel.clone(),
                        detail: format!("unknown quantum operation `{name}`"),
                    }),
                }
            }
            ExprKind::Tuple(elems) | ExprKind::Array(elems) => {
                for e in elems {
                    self.lower_expr(e)?;
                }
                Ok(())
            }
            ExprKind::Literal(_) | ExprKind::Path(_) | ExprKind::Unit => Ok(()),
            other => Err(QasmError::Unsupported {
                kernel: self.kernel.clone(),
                detail: format!("unsupported expression in qkernel: `{other:?}`"),
            }),
        }
    }

    fn eval_const_bool(&self, expr: &Expr) -> Result<bool, QasmError> {
        match &expr.kind {
            ExprKind::Literal(Literal::Bool(b)) => Ok(*b),
            ExprKind::Unary {
                op: UnaryOp::Not,
                expr: inner,
            } => Ok(!self.eval_const_bool(inner)?),
            ExprKind::Binary { op, lhs, rhs } => match op {
                BinOp::Eq | BinOp::Neq | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                    if let (Ok(l), Ok(r)) = (self.eval_int(lhs), self.eval_int(rhs)) {
                        Ok(match op {
                            BinOp::Eq => l == r,
                            BinOp::Neq => l != r,
                            BinOp::Lt => l < r,
                            BinOp::Le => l <= r,
                            BinOp::Gt => l > r,
                            BinOp::Ge => l >= r,
                            _ => unreachable!(),
                        })
                    } else if let (Ok(AngleValue::Concrete(l)), Ok(AngleValue::Concrete(r))) =
                        (self.eval_angle(lhs), self.eval_angle(rhs))
                    {
                        Ok(match op {
                            BinOp::Eq => l == r,
                            BinOp::Neq => l != r,
                            BinOp::Lt => l < r,
                            BinOp::Le => l <= r,
                            BinOp::Gt => l > r,
                            BinOp::Ge => l >= r,
                            _ => unreachable!(),
                        })
                    } else {
                        Err(QasmError::Unsupported {
                            kernel: self.kernel.clone(),
                            detail: "dynamic boolean condition in qkernel is not supported"
                                .to_string(),
                        })
                    }
                }
                BinOp::AndAnd => Ok(self.eval_const_bool(lhs)? && self.eval_const_bool(rhs)?),
                BinOp::OrOr => Ok(self.eval_const_bool(lhs)? || self.eval_const_bool(rhs)?),
                _ => Err(QasmError::Unsupported {
                    kernel: self.kernel.clone(),
                    detail: format!("non-constant boolean op `{}`", op.as_str()),
                }),
            },
            _ => Err(QasmError::Unsupported {
                kernel: self.kernel.clone(),
                detail: "dynamic boolean condition in qkernel is not supported".to_string(),
            }),
        }
    }
}

fn collect_program_consts(prog: &Program) -> (HashMap<String, i64>, HashMap<String, f64>) {
    let mut ints = HashMap::new();
    let mut floats = HashMap::new();
    for item in &prog.items {
        if let ItemBody::Const { name, ty, value, .. } = &item.body {
            let ctx = LowerCtx::new(name.clone(), ints.clone(), floats.clone());
            if LowerCtx::is_float_type_expr(ty) {
                if let Ok(AngleValue::Concrete(fv)) = ctx.eval_angle(value) {
                    floats.insert(name.clone(), fv);
                }
            } else if let Ok(iv) = ctx.eval_int(value) {
                ints.insert(name.clone(), iv);
            } else if let Ok(AngleValue::Concrete(fv)) = ctx.eval_angle(value) {
                floats.insert(name.clone(), fv);
            }
        }
    }
    (ints, floats)
}

fn type_is_float(ty: &TypeExpr) -> bool {
    match &ty.base {
        BaseType::Named { path, .. } => {
            matches!(path.as_joined().as_str(), "f32" | "f64")
        }
        _ => false,
    }
}

fn extract_qreg_param_dim(ty: &TypeExpr) -> Option<&ConstDim> {
    match &ty.base {
        BaseType::QReg { dim } => Some(dim),
        BaseType::Ref { inner, .. } => match inner.as_ref() {
            RefInner::Type(t) => extract_qreg_param_dim(t),
            RefInner::Slice { .. } => None,
        },
        _ => None,
    }
}

fn type_is_qbit_param(ty: &TypeExpr) -> bool {
    match &ty.base {
        BaseType::QBit => true,
        BaseType::Ref { inner, .. } => match inner.as_ref() {
            RefInner::Type(t) => type_is_qbit_param(t),
            RefInner::Slice { .. } => false,
        },
        _ => false,
    }
}

pub fn lower_qkernel(
    qk: &QKernelDecl,
    consts_int: &HashMap<String, i64>,
    consts_float: &HashMap<String, f64>,
) -> Result<QuantumCircuit, QasmError> {
    let mut ctx = LowerCtx::new(qk.name.clone(), consts_int.clone(), consts_float.clone());

    for param in &qk.params {
        if let Some(dim) = extract_qreg_param_dim(&param.ty) {
            let len = ctx.eval_const_dim(dim)?;
            let offset = ctx.alloc_qreg(len)?;
            ctx.env
                .insert(param.name.clone(), LocalVal::QReg { offset, len });
        } else if type_is_qbit_param(&param.ty) {
            let idx = ctx.alloc_qreg(1)?;
            ctx.env.insert(param.name.clone(), LocalVal::QBit(idx));
        } else if type_is_float(&param.ty) {
            ctx.params.push(param.name.clone());
            ctx.env.insert(
                param.name.clone(),
                LocalVal::Float(SymbolicAngle::Param(param.name.clone())),
            );
        } else {
            return Err(QasmError::Unsupported {
                kernel: qk.name.clone(),
                detail: format!("unsupported qkernel parameter `{}`", param.name),
            });
        }
    }

    ctx.lower_block(&qk.body)?;

    Ok(QuantumCircuit {
        name: qk.name.clone(),
        num_qubits: ctx.num_qubits,
        num_cbits: ctx.num_cbits,
        params: ctx.params,
        ops: ctx.ops,
        measure_all: ctx.measure_all,
    })
}

pub fn lower_program_to_circuits(prog: &Program) -> Result<Vec<QuantumCircuit>, QasmError> {
    let (consts_int, consts_float) = collect_program_consts(prog);
    let mut circuits = Vec::new();
    for item in &prog.items {
        if let ItemBody::QKernel(qk) = &item.body {
            circuits.push(lower_qkernel(qk, &consts_int, &consts_float)?);
        }
    }
    if circuits.is_empty() {
        return Err(QasmError::NoQKernels);
    }
    Ok(circuits)
}
