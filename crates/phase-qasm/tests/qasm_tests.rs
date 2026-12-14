use std::collections::HashMap;
use std::f64::consts::PI;

use phase_hir::check_program;
use phase_lexer::tokenize;
use phase_parser::parse_program;
use phase_qasm::zx_opt::{simulate_dense, state_distance_up_to_global_phase};
use phase_qasm::{
    AngleValue, GateOp, QasmError, QuantumCircuit, SimBackend, SymbolicAngle, circuit_to_cudaq,
    circuit_to_openqasm3, circuits_to_openqasm3, emit_cudaq, emit_cudaq_with_options,
    emit_openqasm3, emit_openqasm3_with_params, estimate_program_resources, estimate_resources,
    optimize_circuit, try_optimize_circuit, validate_openqasm3, validate_openqasm3_detailed,
};

struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn next_bit(&mut self) -> bool {
        (self.next_u64() & 1) != 0
    }
}

fn random_normalized_state(n_qubits: usize, seed: u64) -> Vec<(f64, f64)> {
    let dim = 1usize << n_qubits;
    let mut rng = SplitMix64(seed);
    let mut st = Vec::with_capacity(dim);
    let mut norm2 = 0.0f64;
    for _ in 0..dim {
        let re = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0;
        let im = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0;
        norm2 += re * re + im * im;
        st.push((re, im));
    }
    let inv = 1.0 / norm2.sqrt();
    for v in &mut st {
        v.0 *= inv;
        v.1 *= inv;
    }
    st
}

fn parse_and_check_phase(src: &str) -> phase_ast::Program {
    let tokens = tokenize(0, src).expect("lex failed");
    let prog = parse_program(&tokens).expect("parse failed");
    let _hir = check_program(&prog).expect("hir check failed");
    prog
}

#[test]
fn test_05_vqe_hybrid_end_to_end_qasm3_cudaq_and_resources() {
    let src = include_str!("../../../examples/side_by_side/05_vqe_hybrid/phase.ph");
    let prog = parse_and_check_phase(src);

    // 1. Symbolic OpenQASM 3.0 emission & strict validation
    let qasm = emit_openqasm3(&prog).expect("emit_openqasm3 failed");
    assert!(qasm.starts_with("OPENQASM 3.0;\ninclude \"stdgates.inc\";\n"));
    assert!(qasm.contains("input float[64] theta;"));
    assert!(qasm.contains("qubit[2] q;"));
    assert!(qasm.contains("bit[2] c;"));
    assert!(qasm.contains("rz(theta) q[0];"));
    assert!(qasm.contains("cx q[0], q[1];"));
    assert!(qasm.contains("c = measure q;"));

    let validated = validate_openqasm3_detailed(&qasm).expect("05_vqe_hybrid QASM3 must validate");
    assert_eq!(validated.total_qubits(), 2);
    assert_eq!(validated.total_cbits(), 2);
    assert_eq!(validated.inputs, vec!["theta"]);

    // 2. Concrete bound parameter emission & unitary check
    let mut bindings = HashMap::new();
    bindings.insert("theta".to_string(), 0.75);
    let qasm_bound = emit_openqasm3_with_params(&prog, &bindings).expect("bound emit failed");
    let val_bound = validate_openqasm3_detailed(&qasm_bound).expect("bound QASM3 must validate");
    let circuit = val_bound.to_circuit("vqe_bound").expect("to_circuit");
    let psi = simulate_dense(&circuit, &[(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]);
    let norm2: f64 = psi.iter().map(|(r, i)| r * r + i * i).sum();
    assert!((norm2 - 1.0).abs() < 1e-12);

    // 3. CUDA-Q C++ emission
    let cudaq = emit_cudaq(&prog).expect("emit_cudaq failed");
    assert!(cudaq.contains("#include <cudaq.h>"));
    assert!(cudaq.contains("struct vqe_ansatz"));
    assert!(cudaq.contains("auto operator()(double theta) __qpu__"));
    assert!(cudaq.contains("cudaq::qvector q(2);"));
    assert!(cudaq.contains("rz(theta, q[0]);"));
    assert!(cudaq.contains("x<cudaq::ctrl>(q[0], q[1]);"));
    assert!(cudaq.contains("mz(q);"));

    // 4. Resource estimation
    let res = estimate_program_resources(&prog).expect("resource estimate");
    assert_eq!(res.len(), 1);
    let (kname, est) = &res[0];
    assert_eq!(kname, "vqe_ansatz");
    assert_eq!(est.num_qubits, 2);
    assert_eq!(est.num_cbits, 2);
    assert_eq!(est.gate_1q, 4);
    assert_eq!(est.gate_2q, 1);
    assert!(!est.is_clifford);
    assert_eq!(est.recommended_backend, SimBackend::StatevectorFcma);
}

#[test]
fn test_qkernel_loops_all_gates_and_cudaq_lowering() {
    let src = r#"
const N: usize = 4

pub qkernel full_ansatz(alpha: f64, beta: f64) -> [bool; 4] {
  let mut q = qreg<N>()
  for i in 0..N {
    h(&mut q[i])
  }
  x(&mut q[0])
  y(&mut q[1])
  z(&mut q[2])
  s(&mut q[3])
  t(&mut q[0])
  rx(&mut q[1], alpha)
  ry(&mut q[2], beta * 0.5)
  rz(&mut q[3], 0.25)
  for j in 0..3 {
    cnot(&mut q[j], &mut q[j + 1])
  }
  cz(&mut q[0], &mut q[2])
  swap(&mut q[1], &mut q[3])
  measure_all(q)
}
"#;
    let prog = parse_and_check_phase(src);
    let qasm = emit_openqasm3(&prog).expect("emit_openqasm3");
    validate_openqasm3(&qasm).expect("must validate loops & all gates");
    assert!(qasm.contains("qubit[4] q;"));
    assert!(qasm.contains("input float[64] alpha;"));
    assert!(qasm.contains("input float[64] beta;"));
    assert!(qasm.contains("cz q[0], q[2];"));
    assert!(qasm.contains("swap q[1], q[3];"));

    let cudaq = emit_cudaq(&prog).expect("emit_cudaq");
    assert!(cudaq.contains("auto operator()(double alpha, double beta) __qpu__"));
    assert!(cudaq.contains("z<cudaq::ctrl>(q[0], q[2]);"));
    assert!(cudaq.contains("swap(q[1], q[3]);"));
}

#[test]
fn test_resource_estimator_backends_and_t_count() {
    // 1. Large Clifford circuit -> CliffordTableau
    let mut cliff = QuantumCircuit::new("surface_like", 1057);
    cliff.h(0);
    for q in 0..1056 {
        cliff.ops.push(GateOp::Cnot(q, q + 1));
    }
    cliff.ops.push(GateOp::S(500));
    cliff.ops.push(GateOp::Cz(10, 20));
    let est_cliff = estimate_resources(&cliff);
    assert!(est_cliff.is_clifford);
    assert_eq!(est_cliff.t_count, 0);
    assert_eq!(est_cliff.recommended_backend, SimBackend::CliffordTableau);

    // 2. Non-Clifford N <= 20 -> StatevectorFcma
    let mut vqe16 = QuantumCircuit::new("vqe16", 16);
    vqe16.ops.push(GateOp::T(0));
    vqe16.ops.push(GateOp::Rz(1, AngleValue::Concrete(0.37)));
    vqe16.ops.push(GateOp::Cnot(0, 1));
    let est16 = estimate_resources(&vqe16);
    assert!(!est16.is_clifford);
    assert_eq!(est16.t_count, 1);
    assert_eq!(est16.recommended_backend, SimBackend::StatevectorFcma);

    // 3. Non-Clifford N = 24 -> MpsTensorNet
    let mut mps24 = QuantumCircuit::new("mps24", 24);
    mps24.ops.push(GateOp::Rz(0, AngleValue::Concrete(PI * 0.25)));
    mps24.ops.push(GateOp::Cnot(0, 1));
    let est24 = estimate_resources(&mps24);
    assert!(!est24.is_clifford);
    assert_eq!(est24.t_count, 1);
    assert_eq!(est24.recommended_backend, SimBackend::MpsTensorNet);

    // 4. Non-Clifford N = 120 -> QpuExport
    let mut qpu = QuantumCircuit::new("qpu120", 120);
    qpu.ops.push(GateOp::T(0));
    let est120 = estimate_resources(&qpu);
    assert!(!est120.is_clifford);
    assert_eq!(est120.recommended_backend, SimBackend::QpuExport);
}

trait PushHExt {
    fn h(&mut self, q: usize);
}
impl PushHExt for QuantumCircuit {
    fn h(&mut self, q: usize) {
        self.ops.push(GateOp::H(q));
    }
}

#[test]
fn test_zx_peephole_identities_and_measurement_barriers() {
    // Self-inverses & rotation merges
    let mut c = QuantumCircuit::new("identities", 3);
    c.ops = vec![
        GateOp::H(0),
        GateOp::H(0),
        GateOp::X(1),
        GateOp::X(1),
        GateOp::Y(2),
        GateOp::Y(2),
        GateOp::Z(0),
        GateOp::Z(0),
        GateOp::Cnot(0, 1),
        GateOp::Cnot(0, 1),
        GateOp::Cz(1, 2),
        GateOp::Cz(1, 2),
        GateOp::Swap(0, 2),
        GateOp::Swap(0, 2),
        GateOp::Rz(0, AngleValue::Concrete(0.0)),
        GateOp::Rx(1, AngleValue::Concrete(0.3)),
        GateOp::Rx(1, AngleValue::Concrete(0.4)),
        GateOp::Ry(2, AngleValue::Concrete(0.25)),
        GateOp::Ry(2, AngleValue::Concrete(-0.25)),
    ];
    let opt = optimize_circuit(&c);
    assert_eq!(opt.ops.len(), 1);
    match &opt.ops[0] {
        GateOp::Rx(1, AngleValue::Concrete(v)) => assert!((*v - 0.7).abs() < 1e-12),
        other => panic!("expected merged Rx(1, 0.7), got {other:?}"),
    }

    // Measurement acts as optimization barrier
    let mut meas = QuantumCircuit::new("barrier", 1);
    meas.num_cbits = 1;
    meas.ops = vec![
        GateOp::H(0),
        GateOp::Measure { qubit: 0, cbit: 0 },
        GateOp::H(0),
    ];
    let opt_meas = optimize_circuit(&meas);
    assert_eq!(opt_meas.ops.len(), 3);

    // Symbolic cancellation: Rz(theta) + Rz(-theta) and H(0); Rz(1, theta); H(0)
    let mut sym = QuantumCircuit::new("sym", 2);
    sym.params = vec!["theta".to_string()];
    sym.ops = vec![
        GateOp::H(0),
        GateOp::Rz(1, AngleValue::Symbolic(SymbolicAngle::Param("theta".into()))),
        GateOp::Rz(
            1,
            AngleValue::Symbolic(SymbolicAngle::Neg(Box::new(SymbolicAngle::Param(
                "theta".into(),
            )))),
        ),
        GateOp::H(0),
    ];
    let opt_sym = optimize_circuit(&sym);
    assert!(opt_sym.ops.is_empty());
}

#[test]
fn test_zx_optimizer_250_randomized_differential_statevector_fuzz() {
    let mut rng = SplitMix64(0xFA55_2026_1213);
    for trial in 0..250 {
        let nq = 4 + (trial % 2);
        let mut c = QuantumCircuit::new(format!("fuzz_{trial}"), nq);
        let n_ops = 16 + (rng.next_u64() as usize % 28);
        for _ in 0..n_ops {
            let kind = rng.next_u64() % 14;
            let a = (rng.next_u64() as usize) % nq;
            let mut b = (rng.next_u64() as usize) % (nq - 1);
            if b >= a {
                b += 1;
            }
            match kind {
                0 => c.ops.push(GateOp::H(a)),
                1 => c.ops.push(GateOp::X(a)),
                2 => c.ops.push(GateOp::Y(a)),
                3 => c.ops.push(GateOp::Z(a)),
                4 => c.ops.push(GateOp::S(a)),
                5 => c.ops.push(GateOp::Sdg(a)),
                6 => c.ops.push(GateOp::T(a)),
                7 => c.ops.push(GateOp::Tdg(a)),
                8 => c.ops.push(GateOp::Rz(
                    a,
                    AngleValue::Concrete(((rng.next_u64() % 13) as f64) * 0.29),
                )),
                9 => c.ops.push(GateOp::Rx(
                    a,
                    AngleValue::Concrete(((rng.next_u64() % 11) as f64) * 0.31),
                )),
                10 => c.ops.push(GateOp::Ry(
                    a,
                    AngleValue::Concrete(((rng.next_u64() % 17) as f64) * 0.37),
                )),
                11 => c.ops.push(GateOp::Cnot(a, b)),
                12 => c.ops.push(GateOp::Cz(a, b)),
                _ => {
                    // Phase gadget with optional interleaved disjoint gate
                    c.ops.push(GateOp::Cnot(a, b));
                    if rng.next_bit() {
                        let c_other = (0..nq).find(|&q| q != a && q != b).unwrap();
                        if rng.next_bit() {
                            c.ops.push(GateOp::H(c_other));
                        } else {
                            c.ops.push(GateOp::Rz(c_other, AngleValue::Concrete(PI * 0.25)));
                        }
                    }
                    c.ops.push(GateOp::Rz(b, AngleValue::Concrete(PI * 0.25)));
                    c.ops.push(GateOp::Cnot(a, b));
                }
            }
        }

        let opt = optimize_circuit(&c);
        let qasm = circuit_to_openqasm3(&opt);
        let parsed = validate_openqasm3_detailed(&qasm)
            .unwrap_or_else(|e| panic!("trial {trial} invalid OpenQASM 3.0: {e:?}\n{qasm}"));
        let roundtrip = parsed.to_circuit("rt").expect("to_circuit");

        let init = random_normalized_state(nq, 77_000 + trial as u64);
        let psi_orig = simulate_dense(&c, &init);
        let psi_opt = simulate_dense(&opt, &init);
        let psi_qasm = simulate_dense(&roundtrip, &init);

        let d1 = state_distance_up_to_global_phase(&psi_orig, &psi_opt);
        let d2 = state_distance_up_to_global_phase(&psi_orig, &psi_qasm);
        assert!(d1 < 1e-11, "trial {trial} optimize_circuit mismatch: {d1:.3e}");
        assert!(d2 < 1e-11, "trial {trial} QASM3 round-trip mismatch: {d2:.3e}");
    }
}

#[test]
fn test_openqasm3_validator_positive_cases() {
    let valid_cases = [
        // Basic Bell state
        "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nbit[2] c;\nh q[0];\ncx q[0], q[1];\nc = measure q;\n",
        // Unitary only (no measurement) with pi/tau expressions and comments
        "OPENQASM 3.0;\n// comment\ninclude \"stdgates.inc\";\n/* block */\nqubit[3] q;\nrz(pi / 4) q[0];\nrx(-tau / 8) q[1];\nccx q[0], q[1], q[2];\n",
        // Parameterized input float
        "OPENQASM 3.0;\ninclude \"stdgates.inc\";\ninput float[64] theta;\nqubit[2] q;\nbit[2] c;\nrz(0.5 * theta + 1.0) q[0];\nc[0] = measure q[0];\nc[1] = measure q[1];\n",
    ];
    for (idx, src) in valid_cases.iter().enumerate() {
        validate_openqasm3(src).unwrap_or_else(|e| panic!("valid case {idx} rejected: {e}"));
    }
}

#[test]
fn test_openqasm3_validator_negative_rejections_all_classes() {
    let invalid_cases: &[(&str, &str)] = &[
        // 1. Unknown gates
        (
            "unknown_gate_foo",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nfoo q[0];\n",
        ),
        (
            "unknown_gate_u4",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nu4(0.1) q[0];\n",
        ),
        // 2. Gate arity mismatches (both qubit count and angle parameter count)
        (
            "h_two_qubits",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nh q[0], q[1];\n",
        ),
        (
            "cx_one_qubit",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\ncx q[0];\n",
        ),
        (
            "cx_three_qubits",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[3] q;\ncx q[0], q[1], q[2];\n",
        ),
        (
            "rz_missing_angle",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nrz q[0];\n",
        ),
        (
            "h_unexpected_angle",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nh(0.5) q[0];\n",
        ),
        (
            "rz_extra_angle",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nrz(0.1, 0.2) q[0];\n",
        ),
        // 3. Out-of-range qubit indices
        (
            "qubit_oob_99",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nh q[99];\n",
        ),
        (
            "qubit_oob_exact_width",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\ncx q[0], q[2];\n",
        ),
        (
            "undeclared_qreg",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nh r[0];\n",
        ),
        // 4. Self-controlled / duplicate qubit 2Q gates
        (
            "self_cx",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\ncx q[0], q[0];\n",
        ),
        (
            "self_cz",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\ncz q[1], q[1];\n",
        ),
        (
            "self_swap",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nswap q[0], q[0];\n",
        ),
        // 5. Bit-register width mismatches
        (
            "c_measure_width_mismatch_assign",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nbit[3] c;\nc = measure q;\n",
        ),
        (
            "c_measure_width_mismatch_arrow",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[3] q;\nbit[2] c;\nmeasure q -> c;\n",
        ),
        (
            "cbit_oob_index",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nbit[2] c;\nc[2] = measure q[0];\n",
        ),
        // 6. Zero-width declarations
        (
            "zero_width_qubit",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[0] q;\n",
        ),
        (
            "zero_width_bit",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nbit[0] c;\n",
        ),
        // 7. NaN / Inf gate angles
        (
            "nan_angle",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nrz(NaN) q[0];\n",
        ),
        (
            "inf_angle",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nrx(inf) q[0];\n",
        ),
        (
            "neg_inf_angle",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nry(-Inf) q[0];\n",
        ),
        (
            "div_zero_angle",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nrz(1.0 / 0.0) q[0];\n",
        ),
        (
            "overflow_inf_literal",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nrz(1e500) q[0];\n",
        ),
        // 8. Missing semicolons / malformed headers or declarations
        (
            "missing_semi_gate",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nh q[0]\n",
        ),
        (
            "missing_semi_decl",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q\nh q[0];\n",
        ),
        (
            "bad_version_2_0",
            "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\n",
        ),
        (
            "missing_header",
            "qubit[2] q;\nh q[0];\n",
        ),
        (
            "malformed_bit_decl",
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nbit[garbage] foo;\n",
        ),
        (
            "unterminated_comment",
            "OPENQASM 3.0;\n/* oops\nqubit[2] q;\n",
        ),
    ];

    for &(label, bad_src) in invalid_cases {
        let res = validate_openqasm3(bad_src);
        assert!(
            res.is_err(),
            "negative case `{label}` was unexpectedly accepted:\n{bad_src}"
        );
    }
}

#[test]
fn test_multi_qkernel_individual_measure_reset_and_inclusive_loop() {
    let src = r#"
pub qkernel bell_pair() -> (bool, bool) {
  let mut q = qreg<2>()
  let q0 = &mut q[0]
  h(q0)
  cnot(&mut q[0], &mut q[1])
  let b0 = measure(q[0])
  let b1 = measure(q[1])
  (b0, b1)
}

pub qkernel ghz_3() -> [bool; 3] {
  let mut q = qreg<3>()
  h(&mut q[0])
  for i in 0..=1 {
    cnot(&mut q[i], &mut q[i + 1])
  }
  measure_all(q)
}
"#;
    let tokens = tokenize(0, src).expect("lex");
    let prog = parse_program(&tokens).expect("parse");

    let qasm = emit_openqasm3(&prog).expect("emit_openqasm3 multi");
    let val = validate_openqasm3_detailed(&qasm).expect("multi-kernel QASM3 must validate");
    assert_eq!(val.total_qubits(), 5);
    assert_eq!(val.total_cbits(), 5);

    let cudaq = emit_cudaq(&prog).expect("emit_cudaq multi");
    assert!(cudaq.contains("struct bell_pair"));
    assert!(cudaq.contains("struct ghz_3"));

    let ests = estimate_program_resources(&prog).expect("estimates");
    assert_eq!(ests.len(), 2);
    assert!(ests[0].1.is_clifford);
    assert_eq!(ests[0].1.recommended_backend, SimBackend::CliffordTableau);
    assert!(ests[1].1.is_clifford);
    assert_eq!(ests[1].1.depth, 4); // H(0) -> CNOT(0,1) -> CNOT(1,2) -> measure(2)
}

#[test]
fn test_zx_color_change_and_cnot_bridge_reduction() {
    let mut c = QuantumCircuit::new("zx_rules", 3);
    c.ops = vec![
        // H(0); Rz(0, 0.3); H(0) -> Rx(0, 0.3)
        GateOp::H(0),
        GateOp::Rz(0, AngleValue::Concrete(0.3)),
        GateOp::H(0),
        // H(1); CNOT(0, 1); H(1) -> CZ(0, 1)
        GateOp::H(1),
        GateOp::Cnot(0, 1),
        GateOp::H(1),
        // CNOT 4 -> 1 bridge: CNOT(0,1); CNOT(1,2); CNOT(0,1); CNOT(1,2) == CNOT(0,2)
        GateOp::Cnot(0, 1),
        GateOp::Cnot(1, 2),
        GateOp::Cnot(0, 1),
        GateOp::Cnot(1, 2),
    ];
    let opt = optimize_circuit(&c);
    assert_eq!(opt.ops.len(), 3, "expected 10 gates reduced to 3 (Rx, Cz, Cnot), got {:?}", opt.ops);
    let init = random_normalized_state(3, 987654);
    let err = state_distance_up_to_global_phase(&simulate_dense(&c, &init), &simulate_dense(&opt, &init));
    assert!(err < 1e-12, "ZX color-change/bridge mismatch: {err}");
}

#[test]
fn test_regression_checked_int_eval_and_unroll_bounds() {
    // 1. i64::MIN / -1 must return QasmError::NonConstantInt instead of panicking (exit 101)
    let src_min_div = r#"
pub qkernel div_overflow() -> [bool; 2] {
  let mut q = qreg<2>()
  let idx = (-9223372036854775807 - 1) / -1
  h(&mut q[idx])
  measure_all(q)
}
"#;
    let prog_div = parse_program(&tokenize(0, src_min_div).expect("lex")).expect("parse");
    let err_div = emit_openqasm3(&prog_div).expect_err("i64::MIN / -1 must return Err, not panic");
    assert!(
        matches!(err_div, QasmError::NonConstantInt { .. }),
        "expected NonConstantInt for i64::MIN / -1, got {err_div:?}"
    );

    // 2. 1 << 64 must return QasmError::NonConstantInt instead of silently wrapping
    let src_shl = r#"
pub qkernel shl_overflow() -> [bool; 2] {
  let mut q = qreg<2>()
  let idx = 1 << 64
  h(&mut q[idx])
  measure_all(q)
}
"#;
    let prog_shl = parse_program(&tokenize(0, src_shl).expect("lex")).expect("parse");
    let err_shl = emit_openqasm3(&prog_shl).expect_err("1 << 64 must return Err, not wrap");
    assert!(
        matches!(err_shl, QasmError::NonConstantInt { .. }),
        "expected NonConstantInt for 1 << 64, got {err_shl:?}"
    );

    // 3. Huge `for` unroll must return QasmError::Unsupported cleanly without OOM/hang
    let src_huge_for = r#"
pub qkernel huge_loop() -> [bool; 2] {
  let mut q = qreg<2>()
  for i in 0..1000000 {
    h(&mut q[0])
  }
  measure_all(q)
}
"#;
    let prog_for = parse_program(&tokenize(0, src_huge_for).expect("lex")).expect("parse");
    let err_for = emit_openqasm3(&prog_for).expect_err("huge loop unroll must be rejected");
    assert!(
        matches!(err_for, QasmError::Unsupported { .. }),
        "expected Unsupported for huge unroll, got {err_for:?}"
    );
}

#[test]
fn test_regression_non_finite_angles_rejected_without_nan_corruption() {
    // 1. Inf / NaN in QuantumCircuit passed to try_optimize_circuit must error cleanly
    for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let mut c = QuantumCircuit::new("bad_angle", 1);
        c.ops.push(GateOp::Rz(0, AngleValue::Concrete(bad)));
        let err = try_optimize_circuit(&c).expect_err("non-finite angle must fail try_optimize_circuit");
        assert!(matches!(err, QasmError::NonFiniteAngle { .. }));

        // Infallible optimize_circuit must preserve Inf (NOT turn Inf into NaN via rem_euclid),
        // and validator must reject emitted QASM3
        let untouched = optimize_circuit(&c);
        let qasm = circuit_to_openqasm3(&untouched);
        if bad.is_infinite() {
            assert!(
                qasm.contains("inf"),
                "optimize_circuit must not corrupt Inf into NaN: {qasm}"
            );
        }
        assert!(validate_openqasm3(&qasm).is_err());
    }

    // 2. Non-finite angle in Phase source (1.0 / 0.0) rejected during lowering
    let src_inf = r#"
pub qkernel inf_angle() -> [bool; 1] {
  let mut q = qreg<1>()
  rz(&mut q[0], 1.0 / 0.0)
  measure_all(q)
}
"#;
    let prog_inf = parse_program(&tokenize(0, src_inf).expect("lex")).expect("parse");
    let err_inf = emit_openqasm3(&prog_inf).expect_err("1.0 / 0.0 angle must fail");
    assert!(matches!(err_inf, QasmError::NonFiniteAngle { .. }));
}

#[test]
fn test_cudaq_emit_respects_optimize_flag() {
    let src = r#"
pub qkernel redundant_hh() -> [bool; 1] {
  let mut q = qreg<1>()
  h(&mut q[0])
  h(&mut q[0])
  measure_all(q)
}
"#;
    let prog = parse_and_check_phase(src);

    let unopt_default = emit_cudaq(&prog).expect("emit_cudaq");
    let unopt_false = emit_cudaq_with_options(&prog, false).expect("emit_cudaq_with_options(false)");
    assert_eq!(unopt_default, unopt_false);
    assert_eq!(
        unopt_default.matches("h(q[0]);").count(),
        2,
        "H; H must be preserved when optimize == false:\n{unopt_default}"
    );

    let opt_true = emit_cudaq_with_options(&prog, true).expect("emit_cudaq_with_options(true)");
    assert_eq!(
        opt_true.matches("h(q[0]);").count(),
        0,
        "H; H must be cancelled when optimize == true:\n{opt_true}"
    );
}

#[test]
fn test_audit_zero_qubit_guard_assert_checking_and_multi_qkernel() {
    // 1. Zero-qubit guard consistency between circuit_to_cudaq and circuit_to_openqasm3
    let empty = QuantumCircuit::new("empty_k", 0);
    let cudaq_empty = circuit_to_cudaq(&empty);
    assert!(
        !cudaq_empty.contains("qvector q(0)"),
        "must not emit zero-width qvector: {cudaq_empty}"
    );
    let qasm_empty = circuit_to_openqasm3(&empty);
    assert!(
        !qasm_empty.contains("qubit[0]"),
        "must not emit zero-width qubit[0]: {qasm_empty}"
    );

    let src_zero_qk = r#"
pub qkernel no_qubits() {
  let x = 1
}
"#;
    let prog_zero = parse_program(&tokenize(0, src_zero_qk).expect("lex")).expect("parse");
    assert!(matches!(
        emit_cudaq(&prog_zero),
        Err(QasmError::Unsupported { .. })
    ));
    assert!(matches!(
        emit_openqasm3(&prog_zero),
        Err(QasmError::Unsupported { .. })
    ));

    // 2. Assert evaluation inside qkernel: constant true OK, constant false & dynamic rejected
    let src_assert_true = r#"
pub qkernel assert_ok() -> [bool; 1] {
  let mut q = qreg<1>()
  assert(1 + 1 == 2)
  h(&mut q[0])
  measure_all(q)
}
"#;
    let prog_at = parse_and_check_phase(src_assert_true);
    validate_openqasm3(&emit_openqasm3(&prog_at).expect("assert true")).expect("valid");

    let src_assert_false = r#"
pub qkernel assert_fail() -> [bool; 1] {
  let mut q = qreg<1>()
  assert(false)
  h(&mut q[0])
  measure_all(q)
}
"#;
    let prog_af = parse_program(&tokenize(0, src_assert_false).expect("lex")).expect("parse");
    assert!(matches!(
        emit_openqasm3(&prog_af),
        Err(QasmError::Unsupported { .. })
    ));

    let src_assert_dyn = r#"
pub qkernel assert_dyn(theta: f64) -> [bool; 1] {
  let mut q = qreg<1>()
  assert(theta > 0.0)
  rz(&mut q[0], theta)
  measure_all(q)
}
"#;
    let prog_ad = parse_program(&tokenize(0, src_assert_dyn).expect("lex")).expect("parse");
    assert!(matches!(
        emit_openqasm3(&prog_ad),
        Err(QasmError::Unsupported { .. })
    ));

    // 3. Multi-qkernel emission with shared float parameter + mixed measurement registers
    let src_multi = r#"
pub qkernel prep_only(theta: f64) {
  let mut q = qreg<2>()
  rz(&mut q[0], theta)
  cnot(&mut q[0], &mut q[1])
  drop(q)
}

pub qkernel rot_meas(theta: f64) -> [bool; 3] {
  let mut q = qreg<3>()
  h(&mut q[0])
  ry(&mut q[1], theta)
  measure_all(q)
}
"#;
    let prog_m = parse_program(&tokenize(0, src_multi).expect("lex")).expect("parse");
    let qasm_m = emit_openqasm3(&prog_m).expect("multi emit_openqasm3");
    let val_m = validate_openqasm3_detailed(&qasm_m).expect("multi QASM3 must validate");
    assert_eq!(val_m.inputs, vec!["theta"]);
    assert_eq!(val_m.total_qubits(), 5);
    assert_eq!(val_m.total_cbits(), 3);
    assert!(qasm_m.contains("qubit[2] q_prep_only;"));
    assert!(qasm_m.contains("qubit[3] q_rot_meas;"));
    assert!(qasm_m.contains("c_rot_meas = measure q_rot_meas;"));
}

#[test]
fn test_regression_param_q_c_collision_and_multi_qkernel_ending_in_c() {
    // 1. qkernel with float parameters literally named `q` and `c`
    let src = r#"
pub qkernel k(q: f64, c: f64) -> [bool; 2] {
  let mut qr = qreg<2>()
  rz(&mut qr[0], q)
  rx(&mut qr[1], c)
  cnot(&mut qr[0], &mut qr[1])
  measure_all(qr)
}
"#;
    let prog = parse_and_check_phase(src);
    let qasm = emit_openqasm3(&prog).expect("emit_openqasm3 with q/c params");
    let val = validate_openqasm3_detailed(&qasm).expect("must validate without q/c collision");
    assert_eq!(val.inputs, vec!["q", "c"]);
    assert!(qasm.contains("qubit[2] q_reg;"));
    assert!(qasm.contains("bit[2] c_reg;"));
    assert!(qasm.contains("rz(q) q_reg[0];"));
    assert!(qasm.contains("rx(c) q_reg[1];"));
    assert!(qasm.contains("c_reg = measure q_reg;"));

    let cudaq = emit_cudaq(&prog).expect("emit_cudaq with q/c params");
    assert!(cudaq.contains("auto operator()(double q, double c) __qpu__"));
    assert!(cudaq.contains("cudaq::qvector q_reg(2);"));
    assert!(cudaq.contains("rz(q, q_reg[0]);"));
    assert!(cudaq.contains("rx(c, q_reg[1]);"));
    assert!(cudaq.contains("mz(q_reg);"));

    // Direct circuit_to_openqasm3 and circuit_to_cudaq with params ["q", "c", "c_0"] and single measure
    let mut direct = QuantumCircuit::new("direct_qc", 1);
    direct.params = vec!["q".into(), "c".into(), "c_0".into()];
    direct.num_cbits = 1;
    direct.ops = vec![
        GateOp::Rz(0, AngleValue::Symbolic(SymbolicAngle::Param("q".into()))),
        GateOp::Measure { qubit: 0, cbit: 0 },
    ];
    let direct_qasm = circuit_to_openqasm3(&direct);
    validate_openqasm3(&direct_qasm).expect("direct circuit_to_openqasm3 must validate");
    let direct_cudaq = circuit_to_cudaq(&direct);
    assert!(direct_cudaq.contains("cudaq::qvector q_reg(1);"));
    assert!(direct_cudaq.contains("auto c_reg_0 = mz(q_reg[0]);"));

    // 2. Multi-qkernel emission where kernel names end in 'c' (`qec`, `vqc`)
    let src_multi_c = r#"
pub qkernel qec(theta: f64) -> [bool; 2] {
  let mut qr = qreg<2>()
  h(&mut qr[0])
  rz(&mut qr[0], theta)
  cnot(&mut qr[0], &mut qr[1])
  measure_all(qr)
}

pub qkernel vqc(theta: f64) -> [bool; 2] {
  let mut qr = qreg<2>()
  rx(&mut qr[0], theta)
  measure_all(qr)
}
"#;
    let prog_mc = parse_and_check_phase(src_multi_c);
    let qasm_mc = emit_openqasm3(&prog_mc).expect("multi-kernel qec/vqc");
    let val_mc = validate_openqasm3_detailed(&qasm_mc).expect("qec/vqc QASM3 must validate");
    assert_eq!(val_mc.total_qubits(), 4);
    assert_eq!(val_mc.total_cbits(), 4);
    assert!(qasm_mc.contains("// qkernel qec\n"));
    assert!(qasm_mc.contains("qubit[2] q_qec;\n"));
    assert!(qasm_mc.contains("c_qec = measure q_qec;\n"));
    assert!(qasm_mc.contains("// qkernel vqc\n"));
    assert!(qasm_mc.contains("qubit[2] q_vqc;\n"));
    assert!(qasm_mc.contains("c_vqc = measure q_vqc;\n"));

    let mut c1 = QuantumCircuit::new("qec", 2);
    c1.num_cbits = 2;
    c1.ops = vec![GateOp::H(0), GateOp::Measure { qubit: 0, cbit: 0 }];
    let mut c2 = QuantumCircuit::new("vqc", 2);
    c2.num_cbits = 2;
    c2.ops = vec![GateOp::X(1), GateOp::Measure { qubit: 1, cbit: 1 }];
    let combined = circuits_to_openqasm3(&[c1, c2]).expect("circuits_to_openqasm3");
    validate_openqasm3(&combined).expect("combined circuits_to_openqasm3 must validate");
    assert!(combined.contains("c_vqc[1] = measure q_vqc[1];\n"));
}

#[test]
fn test_validator_feedforward_if_else_and_custom_registers() {
    let valid_ff = r#"
OPENQASM 3.0;
include "stdgates.inc";
qubit[2] my_qubits;
bit[2] my_bits;
h my_qubits[0];
my_bits[0] = measure my_qubits[0];
if (my_bits[0] == 1) {
  x my_qubits[1];
} else {
  z my_qubits[1];
}
if (my_bits[0] != 0 && !(my_bits[1] == 1)) x my_qubits[0];
"#;
    let val = validate_openqasm3_detailed(valid_ff).expect("feedforward if/else must validate");
    assert_eq!(val.total_qubits(), 2);
    assert_eq!(val.total_cbits(), 2);

    // Invalid bit index inside `if` condition
    let bad_if_oob = r#"
OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
if (c[2] == 1) {
  x q[0];
}
"#;
    assert!(validate_openqasm3(bad_if_oob).is_err());

    // Invalid gate inside `if` body
    let bad_if_gate = r#"
OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
if (c[0] == 1) {
  bogus q[0];
}
"#;
    assert!(validate_openqasm3(bad_if_gate).is_err());

    // Unclosed brace
    let bad_if_brace = r#"
OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
if (c[0] == 1) {
  x q[0];
"#;
    assert!(validate_openqasm3(bad_if_brace).is_err());
}

#[test]
fn test_regression_qasm5_qasm6_reserved_keyword_param_mangling() {
    // 1. Parse & check a real Phase qkernel whose parameters collide with OpenQASM 3.0 & C++/CUDA-Q keywords
    let src = r#"
pub qkernel kw(qubit: f64, input: f64, pi: f64, tau: f64, euler: f64, double: f64, h: f64) -> [bool; 2] {
  let mut qr = qreg<2>()
  rz(&mut qr[0], qubit + input)
  rx(&mut qr[1], pi + tau + euler)
  ry(&mut qr[0], double + h)
  cnot(&mut qr[0], &mut qr[1])
  measure_all(qr)
}
"#;
    let prog = parse_and_check_phase(src);

    // OpenQASM 3.0 single-kernel emission + strict validation
    let qasm = emit_openqasm3(&prog).expect("emit_openqasm3 kw");
    let val = validate_openqasm3_detailed(&qasm).expect("mangled kw QASM3 must validate");
    assert_eq!(val.total_qubits(), 2);
    assert_eq!(val.total_cbits(), 2);
    assert!(qasm.contains("input float[64] p_qubit;"));
    assert!(qasm.contains("input float[64] p_input;"));
    assert!(qasm.contains("input float[64] p_pi;"));
    assert!(qasm.contains("input float[64] p_tau;"));
    assert!(qasm.contains("input float[64] p_euler;"));
    assert!(qasm.contains("input float[64] p_h;"));
    assert!(qasm.contains("rz((p_qubit + p_input)) q[0];"));
    assert!(qasm.contains("rx(((p_pi + p_tau) + p_euler)) q[1];"));
    assert!(qasm.contains("ry((double + p_h)) q[0];"));

    // CUDA-Q emission: C++ / gate-name colliding params (`double`, `h`) must be mangled consistently
    let cudaq = emit_cudaq(&prog).expect("emit_cudaq kw");
    assert!(cudaq.contains(
        "auto operator()(double qubit, double input, double pi, double tau, double euler, double p_double, double p_h) __qpu__"
    ));
    assert!(cudaq.contains("ry((p_double + p_h), q[0]);"));

    // 2. Multi-kernel `circuits_to_openqasm3` + `circuit_to_openqasm3` + `circuit_to_cudaq`
    // covering full OpenQASM 3.0 & C++/CUDA-Q keyword matrices
    let qasm_kws = [
        "qubit", "input", "pi", "tau", "euler", "bit", "measure", "reset", "barrier",
        "if", "else", "gate", "def", "let", "const", "nan", "inf", "infinity",
        "true", "false", "OPENQASM", "include",
    ];
    let mut c_qasm = QuantumCircuit::new("kw_all_qasm", 2);
    c_qasm.params = qasm_kws.iter().map(|s| (*s).to_string()).collect();
    c_qasm.num_cbits = 2;
    c_qasm.measure_all = true;
    for kw in &qasm_kws {
        c_qasm.ops.push(GateOp::Rz(
            0,
            AngleValue::Symbolic(SymbolicAngle::Param((*kw).to_string())),
        ));
    }
    c_qasm.ops.push(GateOp::Measure { qubit: 0, cbit: 0 });
    c_qasm.ops.push(GateOp::Measure { qubit: 1, cbit: 1 });

    let single_qasm = circuit_to_openqasm3(&c_qasm);
    validate_openqasm3(&single_qasm).expect("circuit_to_openqasm3 all reserved keywords must validate");

    let mut c_other = QuantumCircuit::new("kw_second", 1);
    c_other.params = vec!["pi".into(), "qubit".into(), "p_pi".into()];
    c_other.ops = vec![GateOp::Rx(
        0,
        AngleValue::Symbolic(SymbolicAngle::Add(
            Box::new(SymbolicAngle::Param("pi".into())),
            Box::new(SymbolicAngle::Param("p_pi".into())),
        )),
    )];
    let multi_qasm = circuits_to_openqasm3(&[c_qasm, c_other]).expect("circuits_to_openqasm3");
    let multi_val = validate_openqasm3_detailed(&multi_qasm)
        .expect("circuits_to_openqasm3 with reserved keywords must validate");
    assert!(multi_val.inputs.contains(&"p_pi".to_string()));
    assert!(multi_val.inputs.contains(&"p_qubit".to_string()));
    // Non-reserved user `p_pi` stays `p_pi`, and reserved `pi` doesn't collide with it
    assert!(multi_qasm.contains("rx((p_pi_0 + p_pi))") || multi_qasm.contains("rx((p_pi + p_pi_0))"));

    // Validator must reject raw unmangled reserved keywords in `input` declarations
    assert!(
        validate_openqasm3("OPENQASM 3.0;\ninclude \"stdgates.inc\";\ninput float[64] qubit;\nqubit[1] q;\n").is_err()
    );
    assert!(
        validate_openqasm3("OPENQASM 3.0;\ninclude \"stdgates.inc\";\ninput float[64] pi;\nqubit[1] q;\n").is_err()
    );

    // CUDA-Q full C++ / gate-name keyword matrix
    let cpp_kws = [
        "double", "h", "x", "y", "z", "rx", "ry", "rz", "cx", "cnot",
        "float", "int", "auto", "struct", "class", "return", "cudaq",
    ];
    let mut c_cuda = QuantumCircuit::new("kw_all_cuda", 1);
    c_cuda.params = cpp_kws.iter().map(|s| (*s).to_string()).collect();
    for kw in &cpp_kws {
        c_cuda.ops.push(GateOp::Rz(
            0,
            AngleValue::Symbolic(SymbolicAngle::Param((*kw).to_string())),
        ));
    }
    let cuda_out = circuit_to_cudaq(&c_cuda);
    for kw in &cpp_kws {
        assert!(
            cuda_out.contains(&format!("double p_{kw}")),
            "expected mangled `double p_{kw}` in:\n{cuda_out}"
        );
        assert!(
            cuda_out.contains(&format!("rz(p_{kw}, q[0]);")),
            "expected mangled `rz(p_{kw}, q[0]);` in:\n{cuda_out}"
        );
    }
}

#[test]
fn test_regression_r8v5_r8_new_7_cudaq_struct_name_and_param_mangling() {
    // 1. Real Phase source with reserved C++/CUDA-Q qkernel name (`class`) + colliding `k_class`
    //    AND reserved params (`std`, `measure`, `class`, `double`, `int`, `auto`, `h`)
    let src = r#"
pub qkernel class(std: f64, measure: f64, class: f64, double: f64, int: f64, auto: f64, h: f64) -> [bool; 2] {
  let mut qr = qreg<2>()
  rz(&mut qr[0], std + measure + class)
  rx(&mut qr[1], double + int + auto + h)
  cnot(&mut qr[0], &mut qr[1])
  measure_all(qr)
}

pub qkernel k_class(theta: f64) -> [bool; 1] {
  let mut qr = qreg<1>()
  ry(&mut qr[0], theta)
  measure_all(qr)
}
"#;
    let prog = parse_and_check_phase(src);
    let cudaq = emit_cudaq(&prog).expect("emit_cudaq reserved circuit.name + params");
    assert!(
        !cudaq.contains("struct class "),
        "R8V-5: unmangled `struct class` emitted:\n{cudaq}"
    );
    assert!(
        cudaq.contains("struct k_class {"),
        "expected non-reserved `k_class` preserved:\n{cudaq}"
    );
    assert!(
        cudaq.contains("struct k_class_0 {"),
        "expected `class` mangled uniquely without colliding with `k_class`:\n{cudaq}"
    );
    for kw in ["std", "measure", "class", "double", "int", "auto", "h"] {
        assert!(
            cudaq.contains(&format!("double p_{kw}")),
            "R8-NEW-7: expected mangled param `double p_{kw}` in:\n{cudaq}"
        );
    }
    assert!(cudaq.contains("rz(((p_std + p_measure) + p_class), q[0]);"));
    assert!(cudaq.contains("rx((((p_double + p_int) + p_auto) + p_h), q[1]);"));

    // 2. Direct circuit_to_cudaq with reserved struct names (`class`, `std`, `qreg`, `measure`)
    //    and `qreg` parameter (which is a Phase keyword, possible in programmatic QuantumCircuit)
    for bad_name in ["class", "struct", "int", "double", "std", "qreg", "measure", "auto", "h"] {
        let mut c = QuantumCircuit::new(bad_name, 1);
        c.params = vec![
            "std".into(),
            "qreg".into(),
            "measure".into(),
            "class".into(),
            "double".into(),
            "int".into(),
            "auto".into(),
            "h".into(),
        ];
        c.ops.push(GateOp::Rz(
            0,
            AngleValue::Symbolic(SymbolicAngle::Add(
                Box::new(SymbolicAngle::Param("std".into())),
                Box::new(SymbolicAngle::Param("qreg".into())),
            )),
        ));
        let out = circuit_to_cudaq(&c);
        assert!(
            out.contains(&format!("struct k_{bad_name} {{")),
            "expected `struct k_{bad_name} {{` in:\n{out}"
        );
        assert!(out.contains("double p_std, double p_qreg, double p_measure, double p_class, double p_double, double p_int, double p_auto, double p_h"));
        assert!(out.contains("rz((p_std + p_qreg), q[0]);"));
    }

    // 3. Syntax-check emitted CUDA-Q C++ with real `clang++ -std=c++20 -fsyntax-only` against a minimal cudaq.h stub
    if let Ok(ver) = std::process::Command::new("clang++").arg("--version").output() {
        if ver.status.success() {
            let tmp_dir = std::env::temp_dir().join(format!(
                "phase_cudaq_r8_check_{}",
                std::process::id()
            ));
            let _ = std::fs::create_dir_all(&tmp_dir);
            let stub_h = r#"
#pragma once
#define __qpu__
namespace cudaq {
struct adj {};
struct ctrl {};
struct qubit {};
struct qvector {
  explicit qvector(int) {}
  qubit& operator[](int) { static qubit q; return q; }
};
}
inline void h(cudaq::qubit&) {}
inline void x(cudaq::qubit&) {}
template<typename T> inline void x(cudaq::qubit&, cudaq::qubit&) {}
inline void y(cudaq::qubit&) {}
inline void z(cudaq::qubit&) {}
template<typename T> inline void z(cudaq::qubit&, cudaq::qubit&) {}
inline void s(cudaq::qubit&) {}
template<typename T> inline void s(cudaq::qubit&) {}
inline void t(cudaq::qubit&) {}
template<typename T> inline void t(cudaq::qubit&) {}
inline void rx(double, cudaq::qubit&) {}
inline void ry(double, cudaq::qubit&) {}
inline void rz(double, cudaq::qubit&) {}
inline void swap(cudaq::qubit&, cudaq::qubit&) {}
inline void reset(cudaq::qubit&) {}
inline bool mz(cudaq::qubit&) { return false; }
inline void mz(cudaq::qvector&) {}
"#;
            std::fs::write(tmp_dir.join("cudaq.h"), stub_h).unwrap();
            let cpp_path = tmp_dir.join("kernel.cpp");
            std::fs::write(&cpp_path, &cudaq).unwrap();
            let out = std::process::Command::new("clang++")
                .args(["-std=c++20", "-fsyntax-only", "-I"])
                .arg(&tmp_dir)
                .arg(&cpp_path)
                .output()
                .expect("run clang++");
            let _ = std::fs::remove_dir_all(&tmp_dir);
            assert!(
                out.status.success(),
                "emitted CUDA-Q C++ failed clang++ -std=c++20 -fsyntax-only!\nstderr:\n{}\ncode:\n{cudaq}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}

#[test]
fn test_regression_r8_cudaq_cpp_impl_reserved_underscores_and_invalid_params() {
    // 1. Real Phase qkernel with C++20 implementation-reserved identifiers (`_T`, `_S`, `__x`, `__qpu__`),
    //    which collide with macOS `<_ctype.h>` macros (`#define _T ...`, `#define _S ...`) and `__` rules.
    let src = r#"
pub qkernel _T(_T: f64, _S: f64, __x: f64, __qpu__: f64) -> [bool; 1] {
  let mut qr = qreg<1>()
  rz(&mut qr[0], _T + _S + __x + __qpu__)
  measure_all(qr)
}
"#;
    let prog = parse_and_check_phase(src);
    let cudaq = emit_cudaq(&prog).expect("emit_cudaq reserved _T/__x");
    assert!(!cudaq.contains("struct _T "), "must mangle `struct _T`:\n{cudaq}");
    assert!(cudaq.contains("struct k_T {"), "expected `struct k_T {{`:\n{cudaq}");
    assert!(
        !cudaq.contains("double _T") && !cudaq.contains("double _S") && !cudaq.contains("double __x"),
        "must mangle reserved `_T`, `_S`, `__x` params:\n{cudaq}"
    );
    // No emitted identifier other than `__qpu__` attribute may contain `__`.
    let without_qpu_attr = cudaq.replace(" __qpu__", "");
    assert!(
        !without_qpu_attr.contains("__"),
        "mangled CUDA-Q identifiers must not retain `__`:\n{cudaq}"
    );

    // 2. Programmatic QuantumCircuit with invalid C++ param names (`1a`, `a-b`, ``)
    let mut c = QuantumCircuit::new("1bad-name", 1);
    c.params = vec!["1a".into(), "a-b".into(), "".into(), "__foo".into()];
    c.ops.push(GateOp::Rx(
        0,
        AngleValue::Symbolic(SymbolicAngle::Add(
            Box::new(SymbolicAngle::Param("1a".into())),
            Box::new(SymbolicAngle::Param("a-b".into())),
        )),
    ));
    c.ops.push(GateOp::Rz(
        0,
        AngleValue::Symbolic(SymbolicAngle::Param("__foo".into())),
    ));
    let prog_cudaq = format!("#include <cudaq.h>\n\n{}", circuit_to_cudaq(&c));
    assert!(prog_cudaq.contains("struct k_1bad_name {"));
    assert!(prog_cudaq.contains("double p_1a, double p_a_b, double p_id, double p_foo"));

    // 3. Compile BOTH emitted files with `clang++ -std=c++20 -fsyntax-only` AND `#include <cctype>`
    //    so real macOS `<_ctype.h>` macros (`_T`, `_S`, `_C`, etc.) are active!
    if let Ok(ver) = std::process::Command::new("clang++").arg("--version").output() {
        if ver.status.success() {
            let tmp_dir = std::env::temp_dir().join(format!(
                "phase_cudaq_r8_cctype_{}",
                std::process::id()
            ));
            let _ = std::fs::create_dir_all(&tmp_dir);
            let stub_h = r#"
#pragma once
#include <cctype>
#define __qpu__
namespace cudaq {
struct adj {};
struct ctrl {};
struct qubit {};
struct qvector {
  explicit qvector(int) {}
  qubit& operator[](int) { static qubit q; return q; }
};
}
inline void rx(double, cudaq::qubit&) {}
inline void rz(double, cudaq::qubit&) {}
inline void mz(cudaq::qvector&) {}
"#;
            std::fs::write(tmp_dir.join("cudaq.h"), stub_h).unwrap();
            for (fname, code) in [("cctype_reserved.cpp", &cudaq), ("prog_invalid.cpp", &prog_cudaq)] {
                let cpp_path = tmp_dir.join(fname);
                std::fs::write(&cpp_path, code).unwrap();
                let out = std::process::Command::new("clang++")
                    .args(["-std=c++20", "-fsyntax-only", "-I"])
                    .arg(&tmp_dir)
                    .arg(&cpp_path)
                    .output()
                    .expect("run clang++");
                assert!(
                    out.status.success(),
                    "emitted CUDA-Q C++ ({fname}) failed clang++ with <cctype>!\nstderr:\n{}\ncode:\n{code}",
                    String::from_utf8_lossy(&out.stderr)
                );
            }
            let _ = std::fs::remove_dir_all(&tmp_dir);
        }
    }
}

#[test]
fn test_v2_graph_state_zx_phase_teleportation_and_feynman_path_sum() {
    use phase_qasm::{EquivProofMethod, lower_program_to_circuits, verify_circuit_equivalence};

    // Two back-to-back Toffoli-like Clifford+T phase-gadget bridges separated by Clifford conjugation:
    // Local peephole alone cannot cancel the T gates across the middle Hadamard/CNOT ladder,
    // whereas Graph-State ZX (Local Complementation + Pivoting + Phase Teleportation) eliminates them!
    let src = r#"
pub qkernel clifford_t_teleport() -> [bool; 4] {
  let mut q = qreg<4>()
  // Standard 7-T Toffoli on (0, 1, 2) followed by commuting bridge + inverse Toffoli T-layer
  h(&mut q[2])
  cnot(&mut q[1], &mut q[2])
  tdg(&mut q[2])
  cnot(&mut q[0], &mut q[2])
  t(&mut q[2])
  cnot(&mut q[1], &mut q[2])
  tdg(&mut q[2])
  cnot(&mut q[0], &mut q[2])
  t(&mut q[1])
  t(&mut q[2])
  h(&mut q[2])
  cnot(&mut q[0], &mut q[1])
  t(&mut q[0])
  tdg(&mut q[1])
  cnot(&mut q[0], &mut q[1])
  // Second Toffoli on (0, 1, 2) separated by commuting CNOT(0, 3) + S(3)
  cnot(&mut q[0], &mut q[3])
  s(&mut q[3])
  h(&mut q[2])
  cnot(&mut q[1], &mut q[2])
  tdg(&mut q[2])
  cnot(&mut q[0], &mut q[2])
  t(&mut q[2])
  cnot(&mut q[1], &mut q[2])
  tdg(&mut q[2])
  cnot(&mut q[0], &mut q[2])
  t(&mut q[1])
  t(&mut q[2])
  h(&mut q[2])
  cnot(&mut q[0], &mut q[1])
  t(&mut q[0])
  tdg(&mut q[1])
  cnot(&mut q[0], &mut q[1])
  measure_all(q)
}
"#;
    let prog = parse_and_check_phase(src);
    let raw = lower_program_to_circuits(&prog).expect("lower").pop().unwrap();
    let opt = optimize_circuit(&raw);
    let est_raw = estimate_resources(&raw);
    let est_opt = estimate_resources(&opt);
    assert_eq!(est_raw.t_count, 14);
    assert!(
        est_opt.t_count < est_raw.t_count,
        "Graph-State ZX must strictly reduce T-count (raw={} -> opt={})",
        est_raw.t_count,
        est_opt.t_count
    );

    // Independent zero-ZX Feynman Path-Sum must certify EXACT equivalence!
    let receipt = verify_circuit_equivalence(&raw, &opt).expect("Feynman Path-Sum must pass");
    assert_eq!(receipt.method, EquivProofMethod::ExactCliffordTPathSum);

    // Negative check: tampering with a single T gate MUST fail Feynman Path-Sum verification!
    let mut bad = opt.clone();
    bad.ops.insert(0, GateOp::T(0));
    assert!(
        verify_circuit_equivalence(&raw, &bad).is_err(),
        "tampered circuit must be rejected by Feynman Path-Sum verifier"
    );
}

#[test]
fn test_v2_untruncated_qft16_diagonal_merge_and_continuous_feynman_proof() {
    use phase_qasm::{EquivProofMethod, lower_program_to_circuits, verify_circuit_equivalence};

    // Authentic untruncated QFT-16 (k = 2..=16) written in pure Phase `.ph` syntax!
    let src = r#"
pub qkernel qft_16() -> [bool; 16] {
  let mut q = qreg<16>()
  for j in 0..16 {
    h(&mut q[j])
    for k in 2..=(16 - j) {
      let denom = (1 << k) as f64
      let half = 3.14159265358979323846 / denom
      let ctrl = j + k - 1
      rz(&mut q[ctrl], half)
      rz(&mut q[j], half)
      cnot(&mut q[ctrl], &mut q[j])
      rz(&mut q[j], -half)
      cnot(&mut q[ctrl], &mut q[j])
    }
  }
  for i in 0..8 {
    swap(&mut q[i], &mut q[15 - i])
  }
  measure_all(q)
}
"#;
    let prog = parse_and_check_phase(src);
    let raw = lower_program_to_circuits(&prog).expect("lower qft_16").pop().unwrap();
    let opt = optimize_circuit(&raw);
    assert_eq!(raw.num_qubits, 16);

    let count_rz = |c: &QuantumCircuit| {
        c.ops
            .iter()
            .filter(|op| matches!(op, GateOp::Rz(_, _) | GateOp::S(_) | GateOp::Sdg(_) | GateOp::T(_) | GateOp::Tdg(_) | GateOp::Z(_)))
            .count()
    };
    let rz_raw = count_rz(&raw);
    let rz_opt = count_rz(&opt);
    assert_eq!(rz_raw, 360, "unmerged untruncated QFT-16 has 120 * 3 = 360 Z-rotations");
    assert!(
        rz_opt <= 155,
        "Pre-Synthesis Diagonal Merge must collapse control & target Rz rotations (360 -> <=155, got {rz_opt})"
    );

    // Exact Continuous Feynman Path-Sum proves unitary identity across ALL 2^16 x 2^16 entries!
    let receipt = verify_circuit_equivalence(&raw, &opt).expect("QFT-16 Feynman Path-Sum must pass");
    assert_eq!(receipt.method, EquivProofMethod::ContinuousPhasePolyPathSum);
    assert_eq!(receipt.qubits, 16);

    // OpenQASM 3.0 validation must succeed cleanly on the optimized QFT-16
    let qasm = circuit_to_openqasm3(&opt);
    validate_openqasm3(&qasm).expect("optimized QFT-16 OpenQASM 3.0 must validate");

    // Negative check: corrupting a single smallest-angle rotation pi/2^16 MUST be rejected!
    let mut bad = opt.clone();
    bad.ops.insert(1, GateOp::Rz(15, AngleValue::Concrete(std::f64::consts::PI / 65536.0)));
    assert!(
        verify_circuit_equivalence(&raw, &bad).is_err(),
        "corrupted QFT-16 must fail Continuous Feynman Path-Sum verification"
    );
}

#[test]
fn test_v2_bigint_gridsynth_zomega_k3_to_k16_and_exact_kmm() {
    use phase_qasm::{
        EquivProofMethod, lower_program_to_circuits, synthesize_circuit_clifford_t_with_raw,
        synthesize_rz_clifford_t, verify_circuit_equivalence,
    };

    // Synthesize exact QFT-16 angles Rz(pi / 2^k) for k = 3..=16 at eps = 1e-5
    for k in [3u32, 6, 10, 14, 16] {
        let theta = std::f64::consts::PI / ((1u64 << k) as f64);
        let res = synthesize_rz_clifford_t(0, theta, 1e-5).expect("GridSynth must succeed");
        assert!(res.exact_kmm_verified, "KMM exact Z[omega] check failed at k={k}");
        assert!(
            res.proj_dist <= 1e-5,
            "GridSynth proj_dist {:.3e} > 1e-5 at k={k}",
            res.proj_dist
        );
        assert!(res.t_count > 0 && res.t_count <= 90, "unexpected T-count {} at k={k}", res.t_count);
    }

    // End-to-end circuit synthesis on a 4-qubit QFT + exact mod-8 Feynman Path-Sum after Clifford+T ZX
    let src = r#"
pub qkernel qft_4() -> [bool; 4] {
  let mut q = qreg<4>()
  for j in 0..4 {
    h(&mut q[j])
    for k in 2..=(4 - j) {
      let denom = (1 << k) as f64
      let half = 3.14159265358979323846 / denom
      let ctrl = j + k - 1
      rz(&mut q[ctrl], half)
      rz(&mut q[j], half)
      cnot(&mut q[ctrl], &mut q[j])
      rz(&mut q[j], -half)
      cnot(&mut q[ctrl], &mut q[j])
    }
  }
  measure_all(q)
}
"#;
    let prog = parse_and_check_phase(src);
    let raw = lower_program_to_circuits(&prog).expect("lower qft_4").pop().unwrap();
    let merged = optimize_circuit(&raw);
    let (raw_ct, ct_circ, rep) =
        synthesize_circuit_clifford_t_with_raw(&merged, 1e-4).expect("synthesize qft_4");
    assert!(rep.all_kmm_verified);
    assert!(rep.max_proj_dist <= 1e-4);
    assert!(rep.total_t_count > 0);
    // Verify synthesized Clifford+T circuit matches continuous QFT-4 closely on dense statevector!
    let mut init = vec![(0.0, 0.0); 16];
    init[5] = (1.0, 0.0);
    let out_cont = phase_qasm::zx_opt::simulate_dense(&raw, &init);
    let out_ct = phase_qasm::zx_opt::simulate_dense(&ct_circ, &init);
    let dist = phase_qasm::zx_opt::state_distance_up_to_global_phase(&out_cont, &out_ct);
    assert!(dist < 2e-3, "synthesized QFT-4 state dist too high: {dist:.3e}");

    // Non-tautological exact mod-8 Feynman Path-Sum equivalence across raw_ct -> ct_circ!
    assert!(
        raw_ct.ops.len() > ct_circ.ops.len(),
        "expected Clifford+T ZX pass to strictly reduce gate count: {} -> {}",
        raw_ct.ops.len(),
        ct_circ.ops.len()
    );
    let ct_rec = verify_circuit_equivalence(&raw_ct, &ct_circ)
        .expect("non-tautological Clifford+T Feynman Path-Sum must pass");
    assert_eq!(ct_rec.method, EquivProofMethod::ExactCliffordTPathSum);
}

#[test]
fn test_v2_verify_equiv_negative_rejects_corrupted_circuits_and_compound_assign() {
    use phase_qasm::{lower_program_to_circuits, verify_circuit_equivalence};
    // 1. Corrupted Clifford+T circuit (swapped CNOT / dropped T) must FAIL verify_circuit_equivalence
    let mut base_ct = QuantumCircuit::new("ct_neg", 4);
    base_ct.ops = vec![
        GateOp::H(0),
        GateOp::Cnot(0, 1),
        GateOp::T(1),
        GateOp::Cnot(1, 2),
        GateOp::S(2),
        GateOp::H(2),
    ];
    let mut bad_cnot = base_ct.clone();
    bad_cnot.ops[1] = GateOp::Cnot(1, 0);
    assert!(
        verify_circuit_equivalence(&base_ct, &bad_cnot).is_err(),
        "swapped CNOT direction must be rejected by FeynmanPathSum"
    );

    let mut bad_drop_t = base_ct.clone();
    bad_drop_t.ops.remove(2);
    assert!(
        verify_circuit_equivalence(&base_ct, &bad_drop_t).is_err(),
        "dropped T gate must be rejected by FeynmanPathSum"
    );

    // 2. Corrupted continuous 12Q circuit (angle perturbed by 1e-3) must FAIL ContinuousFeynmanPathSum
    let mut base_cont = QuantumCircuit::new("cont_neg", 12);
    for q in 0..12 {
        base_cont.ops.push(GateOp::H(q));
    }
    base_cont.ops.push(GateOp::Cnot(0, 11));
    base_cont
        .ops
        .push(GateOp::Rz(11, AngleValue::Concrete(std::f64::consts::PI / 16.0)));
    base_cont.ops.push(GateOp::Cnot(0, 11));
    let mut bad_cont = base_cont.clone();
    bad_cont.ops[13] = GateOp::Rz(
        11,
        AngleValue::Concrete(std::f64::consts::PI / 16.0 + 1e-3),
    );
    assert!(
        verify_circuit_equivalence(&base_cont, &bad_cont).is_err(),
        "perturbed continuous Rz angle must be rejected by ContinuousFeynmanPathSum"
    );

    // 3. Corrupted measurement barrier must FAIL
    let mut base_m = base_ct.clone();
    base_m.num_cbits = 1;
    base_m.ops.push(GateOp::Measure { qubit: 0, cbit: 0 });
    let mut bad_m = base_m.clone();
    *bad_m.ops.last_mut().unwrap() = GateOp::Measure { qubit: 1, cbit: 0 };
    assert!(
        verify_circuit_equivalence(&base_m, &bad_m).is_err(),
        "changed measurement qubit must be rejected"
    );

    // 4. Corrupted parametric circuit must FAIL 3-probe equivalence
    let mut base_p = QuantumCircuit::new("sym_neg", 2);
    base_p.params = vec!["theta".into()];
    base_p.ops = vec![
        GateOp::H(0),
        GateOp::Rz(0, AngleValue::Symbolic(phase_qasm::SymbolicAngle::Param("theta".into()))),
        GateOp::Cnot(0, 1),
    ];
    let mut bad_p = base_p.clone();
    bad_p.ops[1] = GateOp::Rz(
        0,
        AngleValue::Symbolic(phase_qasm::SymbolicAngle::Mul(
            Box::new(phase_qasm::SymbolicAngle::Const(2.0)),
            Box::new(phase_qasm::SymbolicAngle::Param("theta".into())),
        )),
    );
    assert!(
        verify_circuit_equivalence(&base_p, &bad_p).is_err(),
        "wrong parametric angle multiplier must fail multi-probe verification"
    );

    // 5. Compound assign `+=` in qkernel lowers exact accumulated qubit index
    let src_ca = r#"
pub qkernel compound_idx() -> [bool; 4] {
  let mut q = qreg<4>()
  let mut idx: i64 = 1
  idx += 2
  x(&mut q[idx])
  measure_all(q)
}
"#;
    let prog = parse_and_check_phase(src_ca);
    let circ = lower_program_to_circuits(&prog).expect("lower compound assign").pop().unwrap();
    assert!(
        matches!(circ.ops.first(), Some(GateOp::X(3))),
        "expected X(3) after idx=1; idx+=2, got {:?}",
        circ.ops
    );
}

#[test]
fn test_v21_blind_audit_qasm_regressions() {
    use phase_qasm::{
        CtGate, EquivProofMethod, lower_program_to_circuits, synthesize_circuit_clifford_t_with_raw,
        synthesize_rz_clifford_t, verify_circuit_equivalence, zx_graph_optimize_clifford_t,
    };

    // [NEW-V21-A]: Clifford+T synthesis + ZX optimization MUST NEVER emit rx(...), ry(...), or rz(...)
    let src_ct = r#"
const PI: f64 = 3.14159265358979323846;
pub qkernel rot_ct() -> [bool; 3] {
  let mut q = qreg<3>()
  h(&mut q[0])
  rz(&mut q[0], 0.37)
  rx(&mut q[1], 0.71)
  ry(&mut q[2], 1.13)
  cnot(&mut q[0], &mut q[1])
  rz(&mut q[1], PI / 8.0)
  cnot(&mut q[0], &mut q[1])
  h(&mut q[0])
  t(&mut q[0])
  h(&mut q[0])
  measure_all(q)
}
"#;
    let prog_ct = parse_and_check_phase(src_ct);
    let raw_in = lower_program_to_circuits(&prog_ct).expect("lower").pop().unwrap();
    let merged_in = optimize_circuit(&raw_in);
    let (raw_ct, opt_ct, rep) =
        synthesize_circuit_clifford_t_with_raw(&merged_in, 1e-4).expect("synth ct");
    assert!(rep.all_kmm_verified);
    let ct_qasm = circuit_to_openqasm3(&opt_ct);
    assert!(
        !ct_qasm.contains("rx(") && !ct_qasm.contains("ry(") && !ct_qasm.contains("rz("),
        "Clifford+T QASM must NEVER contain continuous rx/ry/rz gates:\n{ct_qasm}"
    );
    validate_openqasm3(&ct_qasm).expect("Clifford+T QASM must validate");
    let eq_ct = verify_circuit_equivalence(&raw_ct, &opt_ct).expect("raw_ct == opt_ct");
    assert_eq!(eq_ct.method, EquivProofMethod::ExactCliffordTPathSum);

    // [NEW-V21-B]: Float casts must NOT truncate via eval_int; float `let` annotations honored;
    // indexed Assign, tuple Let, and bad `drop(...)` args return Err (never silently dropped).
    let src_cast = r#"
pub qkernel float_casts() -> [bool; 2] {
  let mut q = qreg<2>()
  let a = (1 as f64) / (2 as f64)
  let mut b: f64 = 1
  b = b / 2
  rz(&mut q[0], a)
  rz(&mut q[1], b)
  measure_all(q)
}
"#;
    let prog_cast = parse_program(&tokenize(0, src_cast).expect("lex")).expect("parse");
    let c_cast = lower_program_to_circuits(&prog_cast).expect("lower float_casts").pop().unwrap();
    match (&c_cast.ops[0], &c_cast.ops[1]) {
        (GateOp::Rz(0, AngleValue::Concrete(v0)), GateOp::Rz(1, AngleValue::Concrete(v1))) => {
            assert!((v0 - 0.5).abs() < 1e-12, "expected (1 as f64)/(2 as f64) == 0.5, got {v0}");
            assert!((v1 - 0.5).abs() < 1e-12, "expected let b: f64 = 1; b = b / 2 == 0.5, got {v1}");
        }
        other => panic!("unexpected ops: {other:?}"),
    }

    for bad_src in [
        // Indexed assignment cannot be silently dropped
        r#"pub qkernel bad_idx_assign() -> [bool; 1] { let mut q = qreg<1>(); let mut a = [0]; a[0] = 1; measure_all(q) }"#,
        // Tuple let destructuring cannot be silently dropped
        r#"pub qkernel bad_tup_let() -> [bool; 1] { let mut q = qreg<1>(); let (a, b) = (1, 2); measure_all(q) }"#,
        // `drop(...)` on non-local / side-effecting expression must error
        r#"pub qkernel bad_drop_expr() -> [bool; 1] { let mut q = qreg<1>(); drop(mz(&mut q[0])); measure_all(q) }"#,
        r#"pub qkernel bad_drop_unknown() -> [bool; 1] { let mut q = qreg<1>(); drop(no_such_var); measure_all(q) }"#,
    ] {
        let p = parse_program(&tokenize(0, bad_src).expect("lex")).expect("parse");
        assert!(
            lower_program_to_circuits(&p).is_err(),
            "expected Err for unsupported qkernel construct:\n{bad_src}"
        );
    }

    // [NEW-V21-C]: GridSynth eps < 1e-25 must return Err cleanly (never divide-by-zero panic)
    for tiny_eps in [1e-26, 1e-30, 1e-40, 0.0, -1e-5, f64::NAN, f64::INFINITY] {
        assert!(
            synthesize_rz_clifford_t(0, 0.37, tiny_eps).is_err(),
            "expected Err for eps={tiny_eps}"
        );
    }

    // [NEW-V21-D]: validator::to_circuit preserves GateOp::Measure; DenseStatevectorCrossCheck locks 1 shared phase
    let qasm_meas = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nbit[2] c;\nh q[0];\ncx q[0], q[1];\nc[1] = measure q[0];\nc[0] = measure q[1];\n";
    let val_m = validate_openqasm3_detailed(qasm_meas).expect("validate");
    let rt_m = val_m.to_circuit("meas_rt").expect("to_circuit");
    assert_eq!(
        rt_m.ops.iter().filter(|op| matches!(op, GateOp::Measure { .. })).count(),
        2,
        "to_circuit must preserve GateOp::Measure ops: {:?}",
        rt_m.ops
    );
    assert!(rt_m.ops.contains(&GateOp::Measure { qubit: 0, cbit: 1 }));
    assert!(rt_m.ops.contains(&GateOp::Measure { qubit: 1, cbit: 0 }));

    // Non-phase-poly continuous circuits forcing DenseStatevectorCrossCheck fallback:
    // H(0); Rx(0.3, 0); H(0) == Rz(0.3, 0) (equivalent), while Z(0); Rz(0.3, 0) != Rz(0.3, 0) (relative phase diff!)
    let mut c_euler_a = QuantumCircuit::new("euler", 2);
    c_euler_a.ops = vec![
        GateOp::H(0),
        GateOp::Rx(0, AngleValue::Concrete(0.37)),
        GateOp::H(0),
        GateOp::Ry(1, AngleValue::Concrete(0.51)),
    ];
    let mut c_euler_ok = QuantumCircuit::new("euler", 2);
    c_euler_ok.ops = vec![
        GateOp::Rz(0, AngleValue::Concrete(0.37)),
        GateOp::Ry(1, AngleValue::Concrete(0.51)),
    ];
    verify_circuit_equivalence(&c_euler_a, &c_euler_ok).expect("true Euler equiv must pass");

    let mut c_euler_bad = c_euler_ok.clone();
    c_euler_bad.ops.push(GateOp::Z(0));
    assert!(
        verify_circuit_equivalence(&c_euler_a, &c_euler_bad).is_err(),
        "relative-phase corrupted circuit must fail shared-phase DenseStatevectorCrossCheck"
    );

    // [V21-3]: Inner-block shadowing must NOT leak angle bindings out of scope; outer mutation MUST persist
    let src_scope = r#"
pub qkernel scope_shadow() -> [bool; 3] {
  let mut q = qreg<3>()
  let mut theta: f64 = 0.25
  if true {
    let theta: f64 = 1.5
    rz(&mut q[0], theta)
  }
  rz(&mut q[1], theta)
  if true {
    theta = 0.75
  }
  rz(&mut q[2], theta)
  measure_all(q)
}
"#;
    let prog_sc = parse_and_check_phase(src_scope);
    let c_sc = lower_program_to_circuits(&prog_sc).expect("lower scope_shadow").pop().unwrap();
    match (&c_sc.ops[0], &c_sc.ops[1], &c_sc.ops[2]) {
        (
            GateOp::Rz(0, AngleValue::Concrete(a0)),
            GateOp::Rz(1, AngleValue::Concrete(a1)),
            GateOp::Rz(2, AngleValue::Concrete(a2)),
        ) => {
            assert!((a0 - 1.5).abs() < 1e-12, "inner shadowed theta expected 1.5, got {a0}");
            assert!((a1 - 0.25).abs() < 1e-12, "outer theta leaked! expected 0.25, got {a1}");
            assert!((a2 - 0.75).abs() < 1e-12, "outer mutation expected 0.75, got {a2}");
        }
        other => panic!("unexpected ops: {other:?}"),
    }

    // [V21-7]: ZX graph phase-2 / phase-6 gadget leaf must terminate (no gad_q infinite loop!)
    // Two identical-target T-gadgets fuse to phase 2 (S) on the gadget leaf `g` -> previously looped forever!
    let ct_loop_trigger = vec![
        CtGate::H(0),
        CtGate::H(1),
        CtGate::Cnot(0, 1),
        CtGate::Rz(1, 1), // T
        CtGate::Cnot(0, 1),
        CtGate::Cnot(0, 1),
        CtGate::Rz(1, 1), // T -> fuses with first gadget to phase 2 on leaf!
        CtGate::Cnot(0, 1),
        CtGate::H(0),
        CtGate::Rz(0, 1),
        CtGate::Cnot(0, 1),
        CtGate::Rz(1, 2), // S gadget directly creating phase-2 leaf
        CtGate::Cnot(0, 1),
        CtGate::Rz(0, 7),
        CtGate::H(0),
    ];
    let ct_opt = zx_graph_optimize_clifford_t(2, &ct_loop_trigger);
    assert!(!ct_opt.is_empty());

    // [V21-9]: stdgates.inc parameter shadowing prevented + CUDA-Q zero -Wunused-variable warnings
    let src_stdgates = r#"
pub qkernel std_params(rx: f64, cx: f64, swap: f64, p: f64, id: f64) -> bool {
  let mut q = qreg<2>()
  rz(&mut q[0], rx + cx + swap + p + id)
  cnot(&mut q[0], &mut q[1])
  let b = mz(&mut q[0])
  reset(q)
  b
}
"#;
    let prog_sg = parse_and_check_phase(src_stdgates);
    let qasm_sg = emit_openqasm3(&prog_sg).expect("emit std_params QASM");
    validate_openqasm3(&qasm_sg).expect("mangled stdgates params must validate");
    for name in ["rx", "cx", "swap", "p", "id"] {
        assert!(
            qasm_sg.contains(&format!("input float[64] p_{name};")),
            "expected stdgates param `{name}` to be mangled to `p_{name}`:\n{qasm_sg}"
        );
        let bad = format!(
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\ninput float[64] {name};\nqubit[1] q;\n"
        );
        assert!(
            validate_openqasm3(&bad).is_err(),
            "validator must reject unmangled stdgates.inc parameter `{name}`"
        );
    }

    let cudaq_sg = emit_cudaq(&prog_sg).expect("emit std_params CUDA-Q");
    assert!(
        cudaq_sg.contains("[[maybe_unused]] auto c_0 = mz(q[0]);"),
        "expected [[maybe_unused]] on single-qubit CUDA-Q mz:\n{cudaq_sg}"
    );
    // Compile CUDA-Q output with clang++ -std=c++20 -Wall -Wextra -Werror -fsyntax-only!
    let tmp_dir = std::env::temp_dir().join(format!(
        "phase_qasm_v21_cudaq_{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let hdr = r#"
#pragma once
#include <cstddef>
#define __qpu__
namespace cudaq {
struct adj {};
struct ctrl {};
struct qubit {};
struct qvector {
  explicit qvector(std::size_t) {}
  qubit q;
  qubit& operator[](std::size_t) { return q; }
};
}
inline void h(cudaq::qubit&) {}
inline void x(cudaq::qubit&) {}
inline void y(cudaq::qubit&) {}
inline void z(cudaq::qubit&) {}
inline void s(cudaq::qubit&) {}
inline void t(cudaq::qubit&) {}
template <typename Mod> inline void s(cudaq::qubit&) {}
template <typename Mod> inline void t(cudaq::qubit&) {}
template <typename Mod> inline void x(cudaq::qubit&, cudaq::qubit&) {}
template <typename Mod> inline void z(cudaq::qubit&, cudaq::qubit&) {}
inline void rx(double, cudaq::qubit&) {}
inline void ry(double, cudaq::qubit&) {}
inline void rz(double, cudaq::qubit&) {}
inline void swap(cudaq::qubit&, cudaq::qubit&) {}
inline void reset(cudaq::qubit&) {}
inline bool mz(cudaq::qubit&) { return false; }
inline void mz(cudaq::qvector&) {}
"#;
    std::fs::write(tmp_dir.join("cudaq.h"), hdr).expect("write mock cudaq.h");
    let cpp_path = tmp_dir.join("std_params.cpp");
    std::fs::write(&cpp_path, &cudaq_sg).expect("write cpp");
    let out = std::process::Command::new("clang++")
        .args(["-std=c++20", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-I"])
        .arg(&tmp_dir)
        .arg(&cpp_path)
        .output()
        .expect("clang++");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    assert!(
        out.status.success(),
        "CUDA-Q output must compile with -Wall -Wextra -Werror:\n{}\n{}",
        String::from_utf8_lossy(&out.stderr),
        cudaq_sg
    );

    // [V21-REVIEW]: Early `return` in qkernel MUST halt static lowering (no trailing unreachable gates/measures),
    // and `const X: f64 = 1;` MUST be stored as a float constant (not truncated via eval_int)!
    let src_early_ret = r#"
const ONE_F: f64 = 1;
const HALF_F: f64 = ONE_F / 2;
pub qkernel early_ret_and_const() -> [bool; 1] {
  let mut q = qreg<1>()
  if true {
    rz(&mut q[0], HALF_F)
    x(&mut q[0])
    return measure_all(q)
  }
  x(&mut q[0])
  measure_all(q)
}
"#;
    let prog_er = parse_program(&tokenize(0, src_early_ret).expect("lex")).expect("parse");
    let c_er = lower_program_to_circuits(&prog_er).expect("lower early_ret").pop().unwrap();
    assert_eq!(c_er.num_cbits, 1, "early return must stop lowering before unreachable measure_all");
    assert_eq!(c_er.ops.len(), 3, "expected [Rz(0.5), X(0), Measure(0,0)], got {:?}", c_er.ops);
    match &c_er.ops[0] {
        GateOp::Rz(0, AngleValue::Concrete(v)) => {
            assert!((v - 0.5).abs() < 1e-12, "const f64 = 1; ONE_F / 2 expected 0.5, got {v}");
        }
        other => panic!("expected Rz(0, 0.5), got {other:?}"),
    }
    assert_eq!(c_er.ops[1], GateOp::X(0));
    assert_eq!(c_er.ops[2], GateOp::Measure { qubit: 0, cbit: 0 });
}



