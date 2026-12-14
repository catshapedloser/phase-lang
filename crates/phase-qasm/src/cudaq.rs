use std::collections::{HashMap, HashSet};

use phase_ast::Program;

use crate::qasm3::pick_free_ident;
use crate::{GateOp, QasmError, QuantumCircuit, lower_program_to_circuits, try_optimize_circuit};

fn is_cpp_impl_reserved_ident(name: &str) -> bool {
    // C++20 [lex.name]/3: identifiers containing `__` or starting with `_` + uppercase letter
    // are reserved to the implementation (and macOS `<_ctype.h>` defines `_T`, `_S`, `_C`, etc.).
    name.contains("__")
        || (name.starts_with('_')
            && name.as_bytes().get(1).is_some_and(|b| b.is_ascii_uppercase()))
}

fn is_valid_cpp_ident(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn is_cudaq_cpp_reserved(name: &str) -> bool {
    if is_cpp_impl_reserved_ident(name) {
        return true;
    }
    matches!(
        name,
        "alignas"
            | "alignof"
            | "and"
            | "and_eq"
            | "asm"
            | "auto"
            | "bitand"
            | "bitor"
            | "bool"
            | "break"
            | "case"
            | "catch"
            | "char"
            | "char8_t"
            | "char16_t"
            | "char32_t"
            | "class"
            | "compl"
            | "concept"
            | "const"
            | "consteval"
            | "constexpr"
            | "constinit"
            | "const_cast"
            | "continue"
            | "co_await"
            | "co_return"
            | "co_yield"
            | "decltype"
            | "default"
            | "delete"
            | "do"
            | "double"
            | "dynamic_cast"
            | "else"
            | "enum"
            | "explicit"
            | "export"
            | "extern"
            | "false"
            | "float"
            | "for"
            | "friend"
            | "goto"
            | "if"
            | "inline"
            | "int"
            | "long"
            | "mutable"
            | "namespace"
            | "new"
            | "noexcept"
            | "not"
            | "not_eq"
            | "nullptr"
            | "operator"
            | "or"
            | "or_eq"
            | "private"
            | "protected"
            | "public"
            | "register"
            | "reinterpret_cast"
            | "requires"
            | "return"
            | "short"
            | "signed"
            | "sizeof"
            | "static"
            | "static_assert"
            | "static_cast"
            | "struct"
            | "switch"
            | "template"
            | "this"
            | "thread_local"
            | "throw"
            | "true"
            | "try"
            | "typedef"
            | "typeid"
            | "typename"
            | "union"
            | "unsigned"
            | "using"
            | "virtual"
            | "void"
            | "volatile"
            | "wchar_t"
            | "while"
            | "xor"
            | "xor_eq"
            | "final"
            | "override"
            | "import"
            | "module"
            | "NULL"
            | "std"
            | "main"
            | "__qpu__"
            | "cudaq"
            | "qvector"
            | "qreg"
            | "qview"
            | "qspan"
            | "measure"
            | "sample"
            | "observe"
            | "spin_op"
            | "ctrl"
            | "adj"
            | "mz"
            | "mx"
            | "my"
            | "reset"
            | "h"
            | "x"
            | "y"
            | "z"
            | "s"
            | "t"
            | "rx"
            | "ry"
            | "rz"
            | "r1"
            | "u3"
            | "ch"
            | "cy"
            | "ccx"
            | "cswap"
            | "swap"
            | "cnot"
            | "cx"
            | "cz"
            | "sdg"
            | "tdg"
    )
}

fn normalize_mangle_stem(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_us = false;
    for ch in raw.chars() {
        let c = if ch.is_ascii_alphanumeric() || ch == '_' {
            ch
        } else {
            '_'
        };
        if c == '_' {
            if !prev_us && !out.is_empty() {
                out.push('_');
                prev_us = true;
            }
        } else {
            out.push(c);
            prev_us = false;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    if out.is_empty() {
        "id".to_string()
    } else {
        out
    }
}

fn mangle_cudaq_struct_name(raw: &str, used: &HashSet<String>) -> String {
    if is_valid_cpp_ident(raw) && !is_cudaq_cpp_reserved(raw) && !used.contains(raw) {
        raw.to_string()
    } else {
        let pref = format!("k_{}", normalize_mangle_stem(raw));
        pick_free_ident(&pref, &pref, used)
    }
}

pub fn circuit_to_cudaq(circuit: &QuantumCircuit) -> String {
    let struct_name = mangle_cudaq_struct_name(&circuit.name, &HashSet::new());
    circuit_to_cudaq_with_struct_name(circuit, &struct_name)
}

fn circuit_to_cudaq_with_struct_name(circuit: &QuantumCircuit, struct_name: &str) -> String {
    let mut forbidden = HashSet::new();
    let mut param_map = HashMap::new();
    // Pass 1: preserve valid non-reserved user parameter names first.
    for p in &circuit.params {
        if is_valid_cpp_ident(p) && !is_cudaq_cpp_reserved(p) && !forbidden.contains(p) {
            forbidden.insert(p.clone());
            param_map.insert(p.clone(), p.clone());
        }
    }
    // Pass 2: mangle any invalid, reserved (`__`, `_A.._Z`), C++, or CUDA-Q colliding params.
    for p in &circuit.params {
        if !param_map.contains_key(p) {
            let pref = format!("p_{}", normalize_mangle_stem(p));
            let safe = pick_free_ident(&pref, &pref, &forbidden);
            forbidden.insert(safe.clone());
            param_map.insert(p.clone(), safe);
        }
    }

    let mut out = String::new();
    let sig_params: Vec<String> = circuit
        .params
        .iter()
        .map(|p| format!("double {}", param_map[p]))
        .collect();
    out.push_str(&format!("struct {struct_name} {{\n"));
    out.push_str(&format!(
        "  auto operator()({}) __qpu__ {{\n",
        sig_params.join(", ")
    ));
    let qvec = pick_free_ident("q", "q_reg", &forbidden);
    forbidden.insert(qvec.clone());

    let n = circuit.num_qubits;
    if n > 0 {
        out.push_str(&format!("    cudaq::qvector {qvec}({n});\n"));
    }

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
            GateOp::H(q) => out.push_str(&format!("    h({qvec}[{q}]);\n")),
            GateOp::X(q) => out.push_str(&format!("    x({qvec}[{q}]);\n")),
            GateOp::Y(q) => out.push_str(&format!("    y({qvec}[{q}]);\n")),
            GateOp::Z(q) => out.push_str(&format!("    z({qvec}[{q}]);\n")),
            GateOp::S(q) => out.push_str(&format!("    s({qvec}[{q}]);\n")),
            GateOp::Sdg(q) => out.push_str(&format!("    s<cudaq::adj>({qvec}[{q}]);\n")),
            GateOp::T(q) => out.push_str(&format!("    t({qvec}[{q}]);\n")),
            GateOp::Tdg(q) => out.push_str(&format!("    t<cudaq::adj>({qvec}[{q}]);\n")),
            GateOp::Rx(q, ang) => {
                if !ang.is_zero_concrete() {
                    out.push_str(&format!(
                        "    rx({}, {qvec}[{q}]);\n",
                        ang.to_expr_string_mapped(&param_map)
                    ));
                }
            }
            GateOp::Ry(q, ang) => {
                if !ang.is_zero_concrete() {
                    out.push_str(&format!(
                        "    ry({}, {qvec}[{q}]);\n",
                        ang.to_expr_string_mapped(&param_map)
                    ));
                }
            }
            GateOp::Rz(q, ang) => {
                if !ang.is_zero_concrete() {
                    out.push_str(&format!(
                        "    rz({}, {qvec}[{q}]);\n",
                        ang.to_expr_string_mapped(&param_map)
                    ));
                }
            }
            GateOp::Cnot(c, t) => out.push_str(&format!("    x<cudaq::ctrl>({qvec}[{c}], {qvec}[{t}]);\n")),
            GateOp::Cz(a, b) => out.push_str(&format!("    z<cudaq::ctrl>({qvec}[{a}], {qvec}[{b}]);\n")),
            GateOp::Swap(a, b) => out.push_str(&format!("    swap({qvec}[{a}], {qvec}[{b}]);\n")),
            GateOp::Reset(q) => out.push_str(&format!("    reset({qvec}[{q}]);\n")),
            GateOp::Measure { qubit, cbit } => {
                let mvar = pick_free_ident(&format!("c_{cbit}"), &format!("c_reg_{cbit}"), &forbidden);
                forbidden.insert(mvar.clone());
                out.push_str(&format!("    [[maybe_unused]] auto {mvar} = mz({qvec}[{qubit}]);\n"));
            }
        }
    }

    if can_bulk_measure {
        out.push_str(&format!("    mz({qvec});\n"));
    }

    out.push_str("  }\n");
    out.push_str("};\n");
    out
}

/// Emits CUDA-Q C++ (`#include <cudaq.h>` `__qpu__` kernels) for all `qkernel` items in `prog`
/// without applying ZX circuit optimization (use `emit_cudaq_with_options(prog, true)` to optimize).
pub fn emit_cudaq(prog: &Program) -> Result<String, QasmError> {
    emit_cudaq_with_options(prog, false)
}

/// Emits CUDA-Q C++ (`#include <cudaq.h>` `__qpu__` kernels) for all `qkernel` items in `prog`,
/// optionally applying ZX / gate-identity optimization when `optimize == true`.
pub fn emit_cudaq_with_options(prog: &Program, optimize: bool) -> Result<String, QasmError> {
    let circuits = lower_program_to_circuits(prog)?;
    let mut out = String::from("#include <cudaq.h>\n\n");
    let mut used_structs = HashSet::new();
    let mut resolved_names: Vec<Option<String>> = vec![None; circuits.len()];
    // Pass 1: reserve valid non-reserved kernel struct names so mangled names avoid collisions.
    for (idx, c) in circuits.iter().enumerate() {
        if is_valid_cpp_ident(&c.name)
            && !is_cudaq_cpp_reserved(&c.name)
            && !used_structs.contains(&c.name)
        {
            used_structs.insert(c.name.clone());
            resolved_names[idx] = Some(c.name.clone());
        }
    }
    // Pass 2: assign mangled/unique struct names to invalid, reserved, or colliding kernel names.
    for (idx, c) in circuits.iter().enumerate() {
        if resolved_names[idx].is_none() {
            let safe = mangle_cudaq_struct_name(&c.name, &used_structs);
            used_structs.insert(safe.clone());
            resolved_names[idx] = Some(safe);
        }
    }
    for (idx, c) in circuits.iter().enumerate() {
        if c.num_qubits == 0 {
            return Err(QasmError::Unsupported {
                kernel: c.name.clone(),
                detail: "qkernel declares 0 qubits".to_string(),
            });
        }
        if idx > 0 {
            out.push('\n');
        }
        let sname = resolved_names[idx].as_deref().unwrap_or(&c.name);
        if optimize {
            let opt = try_optimize_circuit(c)?;
            out.push_str(&circuit_to_cudaq_with_struct_name(&opt, sname));
        } else {
            out.push_str(&circuit_to_cudaq_with_struct_name(c, sname));
        }
    }
    Ok(out)
}
