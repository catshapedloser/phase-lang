use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

use phase_ast::Program;

use crate::{
    AngleValue, GateOp, QasmError, QuantumCircuit, format_f64, lower_program_to_circuits,
    try_optimize_circuit,
};

fn emit_concrete_rz(out: &mut String, reg: &str, q: usize, theta: f64) {
    if !theta.is_finite() {
        out.push_str(&format!("rz({}) {reg}[{q}];\n", format_f64(theta)));
        return;
    }
    let two_pi = 2.0 * PI;
    let t = theta.rem_euclid(two_pi);
    let step = PI * 0.25;
    let k = (t / step).round();
    if (t - k * step).abs() < 1e-11 {
        match (k as i32).rem_euclid(8) {
            0 => {}
            1 => out.push_str(&format!("t {reg}[{q}];\n")),
            2 => out.push_str(&format!("s {reg}[{q}];\n")),
            3 => {
                out.push_str(&format!("s {reg}[{q}];\n"));
                out.push_str(&format!("t {reg}[{q}];\n"));
            }
            4 => out.push_str(&format!("z {reg}[{q}];\n")),
            5 => {
                out.push_str(&format!("z {reg}[{q}];\n"));
                out.push_str(&format!("t {reg}[{q}];\n"));
            }
            6 => out.push_str(&format!("sdg {reg}[{q}];\n")),
            7 => out.push_str(&format!("tdg {reg}[{q}];\n")),
            _ => unreachable!(),
        }
    } else {
        out.push_str(&format!("rz({}) {reg}[{q}];\n", format_f64(t)));
    }
}

fn emit_concrete_rx(out: &mut String, reg: &str, q: usize, theta: f64) {
    if !theta.is_finite() {
        out.push_str(&format!("rx({}) {reg}[{q}];\n", format_f64(theta)));
        return;
    }
    let two_pi = 2.0 * PI;
    let t = theta.rem_euclid(two_pi);
    if t < 1e-11 || (two_pi - t).abs() < 1e-11 {
        return;
    }
    if (t - PI).abs() < 1e-11 {
        out.push_str(&format!("x {reg}[{q}];\n"));
    } else {
        out.push_str(&format!("rx({}) {reg}[{q}];\n", format_f64(t)));
    }
}

fn emit_concrete_ry(out: &mut String, reg: &str, q: usize, theta: f64) {
    if !theta.is_finite() {
        out.push_str(&format!("ry({}) {reg}[{q}];\n", format_f64(theta)));
        return;
    }
    let two_pi = 2.0 * PI;
    let t = theta.rem_euclid(two_pi);
    if t < 1e-11 || (two_pi - t).abs() < 1e-11 {
        return;
    }
    out.push_str(&format!("ry({}) {reg}[{q}];\n", format_f64(t)));
}

fn emit_ops_to_reg(
    out: &mut String,
    circuit: &QuantumCircuit,
    qreg_name: &str,
    creg_name: &str,
    param_map: &HashMap<String, String>,
) {
    // Check if trailing ops form a complete `measure_all`
    let n = circuit.num_qubits;
    let can_bulk_measure = n > 0
        && circuit.measure_all
        && circuit.num_cbits == n
        && circuit.ops.len() >= n
        && circuit.ops[circuit.ops.len() - n..]
            .iter()
            .enumerate()
            .all(|(i, op)| matches!(op, GateOp::Measure { qubit, cbit } if *qubit == i && *cbit == i));

    let op_limit = if can_bulk_measure {
        circuit.ops.len() - n
    } else {
        circuit.ops.len()
    };

    for op in &circuit.ops[..op_limit] {
        match op {
            GateOp::H(q) => out.push_str(&format!("h {qreg_name}[{q}];\n")),
            GateOp::X(q) => out.push_str(&format!("x {qreg_name}[{q}];\n")),
            GateOp::Y(q) => out.push_str(&format!("y {qreg_name}[{q}];\n")),
            GateOp::Z(q) => out.push_str(&format!("z {qreg_name}[{q}];\n")),
            GateOp::S(q) => out.push_str(&format!("s {qreg_name}[{q}];\n")),
            GateOp::Sdg(q) => out.push_str(&format!("sdg {qreg_name}[{q}];\n")),
            GateOp::T(q) => out.push_str(&format!("t {qreg_name}[{q}];\n")),
            GateOp::Tdg(q) => out.push_str(&format!("tdg {qreg_name}[{q}];\n")),
            GateOp::Rx(q, ang) => match ang {
                AngleValue::Concrete(v) => emit_concrete_rx(out, qreg_name, *q, *v),
                AngleValue::Symbolic(s) => {
                    if let Some(v) = s.try_eval(&HashMap::new()) {
                        emit_concrete_rx(out, qreg_name, *q, v);
                    } else {
                        out.push_str(&format!(
                            "rx({}) {qreg_name}[{q}];\n",
                            s.to_expr_string_mapped(param_map)
                        ));
                    }
                }
            },
            GateOp::Ry(q, ang) => match ang {
                AngleValue::Concrete(v) => emit_concrete_ry(out, qreg_name, *q, *v),
                AngleValue::Symbolic(s) => {
                    if let Some(v) = s.try_eval(&HashMap::new()) {
                        emit_concrete_ry(out, qreg_name, *q, v);
                    } else {
                        out.push_str(&format!(
                            "ry({}) {qreg_name}[{q}];\n",
                            s.to_expr_string_mapped(param_map)
                        ));
                    }
                }
            },
            GateOp::Rz(q, ang) => match ang {
                AngleValue::Concrete(v) => emit_concrete_rz(out, qreg_name, *q, *v),
                AngleValue::Symbolic(s) => {
                    if let Some(v) = s.try_eval(&HashMap::new()) {
                        emit_concrete_rz(out, qreg_name, *q, v);
                    } else {
                        out.push_str(&format!(
                            "rz({}) {qreg_name}[{q}];\n",
                            s.to_expr_string_mapped(param_map)
                        ));
                    }
                }
            },
            GateOp::Cnot(c, t) => out.push_str(&format!("cx {qreg_name}[{c}], {qreg_name}[{t}];\n")),
            GateOp::Cz(a, b) => out.push_str(&format!("cz {qreg_name}[{a}], {qreg_name}[{b}];\n")),
            GateOp::Swap(a, b) => out.push_str(&format!("swap {qreg_name}[{a}], {qreg_name}[{b}];\n")),
            GateOp::Reset(q) => out.push_str(&format!("reset {qreg_name}[{q}];\n")),
            GateOp::Measure { qubit, cbit } => {
                out.push_str(&format!("{creg_name}[{cbit}] = measure {qreg_name}[{qubit}];\n"));
            }
        }
    }

    if can_bulk_measure {
        out.push_str(&format!("{creg_name} = measure {qreg_name};\n"));
    }
}

pub(crate) fn pick_free_ident(
    preferred: &str,
    fallback_base: &str,
    forbidden: &HashSet<String>,
) -> String {
    if !forbidden.contains(preferred) {
        return preferred.to_string();
    }
    if !forbidden.contains(fallback_base) {
        return fallback_base.to_string();
    }
    let mut idx = 0usize;
    loop {
        let cand = format!("{fallback_base}_{idx}");
        if !forbidden.contains(&cand) {
            return cand;
        }
        idx += 1;
    }
}

pub(crate) fn is_qasm3_reserved(name: &str) -> bool {
    if matches!(
        name.to_ascii_lowercase().as_str(),
        "nan" | "inf" | "infinity"
    ) {
        return true;
    }
    matches!(
        name,
        "OPENQASM"
            | "include"
            | "input"
            | "output"
            | "qubit"
            | "bit"
            | "creg"
            | "qreg"
            | "measure"
            | "reset"
            | "barrier"
            | "if"
            | "else"
            | "for"
            | "while"
            | "gate"
            | "def"
            | "let"
            | "const"
            | "return"
            | "true"
            | "false"
            | "float"
            | "angle"
            | "int"
            | "uint"
            | "bool"
            | "void"
            | "pi"
            | "tau"
            | "euler"
            // OpenQASM 3.0 `stdgates.inc` gate identifiers (cannot be shadowed by parameters/registers)
            | "U"
            | "gphase"
            | "phase"
            | "p"
            | "x"
            | "y"
            | "z"
            | "h"
            | "s"
            | "sdg"
            | "t"
            | "tdg"
            | "sx"
            | "sxdg"
            | "id"
            | "rx"
            | "ry"
            | "rz"
            | "u"
            | "u1"
            | "u2"
            | "u3"
            | "cx"
            | "cnot"
            | "cy"
            | "cz"
            | "cp"
            | "crx"
            | "cry"
            | "crz"
            | "ch"
            | "cu"
            | "cu1"
            | "cu3"
            | "swap"
            | "cswap"
            | "ccx"
            | "rxx"
            | "ryy"
            | "rzz"
            | "rccx"
            | "rc3x"
            | "c3x"
            | "c3sqrtx"
            | "c4x"
            | "dcx"
            | "ecr"
            | "iswap"
            | "xx_minus_yy"
            | "xx_plus_yy"
    )
}

fn default_qasm_forbidden() -> HashSet<String> {
    let mut set = HashSet::new();
    for kw in [
        "OPENQASM", "include", "input", "output", "qubit", "bit", "creg", "qreg",
        "measure", "reset", "barrier", "if", "else", "for", "while", "gate", "def",
        "let", "const", "return", "true", "false", "float", "angle", "int", "uint",
        "bool", "void", "pi", "tau", "euler", "nan", "NaN", "inf", "Inf", "infinity",
        "U", "gphase", "phase", "p", "x", "y", "z", "h", "s", "sdg", "t", "tdg",
        "sx", "sxdg", "id", "rx", "ry", "rz", "u", "u1", "u2", "u3", "cx", "cnot",
        "cy", "cz", "cp", "crx", "cry", "crz", "ch", "cu", "cu1", "cu3", "swap",
        "cswap", "ccx", "rxx", "ryy", "rzz", "rccx", "rc3x", "c3x", "c3sqrtx",
        "c4x", "dcx", "ecr", "iswap", "xx_minus_yy", "xx_plus_yy",
    ] {
        set.insert(kw.to_string());
    }
    set
}

fn build_qasm3_param_map<'a>(
    params: impl IntoIterator<Item = &'a String>,
    forbidden: &mut HashSet<String>,
) -> (HashMap<String, String>, Vec<String>) {
    let mut unique = Vec::new();
    let mut seen = HashSet::new();
    for p in params {
        if seen.insert(p.clone()) {
            unique.push(p.clone());
        }
    }

    let mut map = HashMap::new();
    // Pass 1: preserve non-reserved user names first so they never get displaced.
    for p in &unique {
        if !is_qasm3_reserved(p) && !forbidden.contains(p) {
            forbidden.insert(p.clone());
            map.insert(p.clone(), p.clone());
        }
    }
    // Pass 2: mangle any reserved/colliding parameter names.
    for p in &unique {
        if !map.contains_key(p) {
            let safe = pick_free_ident(&format!("p_{p}"), &format!("p_{p}"), forbidden);
            forbidden.insert(safe.clone());
            map.insert(p.clone(), safe);
        }
    }

    let ordered = unique.into_iter().map(|p| map[&p].clone()).collect();
    (map, ordered)
}

pub fn circuit_to_openqasm3(circuit: &QuantumCircuit) -> String {
    let mut out = String::new();
    out.push_str("OPENQASM 3.0;\n");
    out.push_str("include \"stdgates.inc\";\n");
    let mut forbidden = default_qasm_forbidden();
    let (param_map, ordered_params) = build_qasm3_param_map(circuit.params.iter(), &mut forbidden);
    for p in &ordered_params {
        out.push_str(&format!("input float[64] {p};\n"));
    }
    let qreg = pick_free_ident("q", "q_reg", &forbidden);
    forbidden.insert(qreg.clone());
    let creg = pick_free_ident("c", "c_reg", &forbidden);
    forbidden.insert(creg.clone());
    if circuit.num_qubits > 0 {
        out.push_str(&format!("qubit[{}] {qreg};\n", circuit.num_qubits));
    }
    if circuit.num_cbits > 0 {
        out.push_str(&format!("bit[{}] {creg};\n", circuit.num_cbits));
    }
    emit_ops_to_reg(&mut out, circuit, &qreg, &creg, &param_map);
    out
}

/// Formats one or more lowered `QuantumCircuit`s into a single valid OpenQASM 3.0 program
/// with collision-free parameter and register identifiers.
pub fn circuits_to_openqasm3(circuits: &[QuantumCircuit]) -> Result<String, QasmError> {
    if circuits.is_empty() {
        return Err(QasmError::NoQKernels);
    }
    if circuits.len() == 1 {
        let c = &circuits[0];
        if c.num_qubits == 0 {
            return Err(QasmError::Unsupported {
                kernel: c.name.clone(),
                detail: "qkernel declares 0 qubits".to_string(),
            });
        }
        return Ok(circuit_to_openqasm3(c));
    }

    let mut out = String::new();
    out.push_str("OPENQASM 3.0;\n");
    out.push_str("include \"stdgates.inc\";\n");
    for c in circuits {
        if c.num_qubits == 0 {
            return Err(QasmError::Unsupported {
                kernel: c.name.clone(),
                detail: "qkernel declares 0 qubits".to_string(),
            });
        }
    }

    let mut forbidden = default_qasm_forbidden();
    let (param_map, ordered_params) = build_qasm3_param_map(
        circuits.iter().flat_map(|c| c.params.iter()),
        &mut forbidden,
    );
    for p in &ordered_params {
        out.push_str(&format!("input float[64] {p};\n"));
    }

    for c in circuits {
        let pref_q = format!("q_{}", c.name);
        let qreg = pick_free_ident(&pref_q, &pref_q, &forbidden);
        forbidden.insert(qreg.clone());
        let pref_c = format!("c_{}", c.name);
        let creg = pick_free_ident(&pref_c, &pref_c, &forbidden);
        forbidden.insert(creg.clone());

        out.push_str(&format!("// qkernel {}\n", c.name));
        out.push_str(&format!("qubit[{}] {qreg};\n", c.num_qubits));
        if c.num_cbits > 0 {
            out.push_str(&format!("bit[{}] {creg};\n", c.num_cbits));
        }
        emit_ops_to_reg(&mut out, c, &qreg, &creg, &param_map);
    }
    Ok(out)
}

/// Lowers all `qkernel` items in `prog` to canonical OpenQASM 3.0 source.
pub fn emit_openqasm3(prog: &Program) -> Result<String, QasmError> {
    emit_openqasm3_with_params(prog, &HashMap::new())
}

pub fn emit_openqasm3_with_params(
    prog: &Program,
    params: &HashMap<String, f64>,
) -> Result<String, QasmError> {
    let circuits = lower_program_to_circuits(prog)?;
    let mut opt_circuits = Vec::with_capacity(circuits.len());
    for c in circuits {
        let bound = c.bind_params(params)?;
        if bound.num_qubits == 0 {
            return Err(QasmError::Unsupported {
                kernel: bound.name,
                detail: "qkernel declares 0 qubits".to_string(),
            });
        }
        opt_circuits.push(try_optimize_circuit(&bound)?);
    }
    circuits_to_openqasm3(&opt_circuits)
}
