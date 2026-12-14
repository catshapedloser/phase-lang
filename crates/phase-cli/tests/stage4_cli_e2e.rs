use std::fs;
use std::path::PathBuf;
use std::process::Command;

use phase_qasm::validate_openqasm3;

fn phasec_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_phasec"))
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

#[test]
fn test_phasec_qasm_subcommand_05_vqe_and_stage4_examples() {
    let phasec = phasec_bin();
    let root = repo_root();
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. examples/side_by_side/05_vqe_hybrid/phase.ph -> OpenQASM 3.0 (--opt --validate --resources)
    let vqe_ph = root.join("examples/side_by_side/05_vqe_hybrid/phase.ph");
    let qasm_out = tmp.path().join("vqe05.qasm");
    let out1 = Command::new(&phasec)
        .args([
            "qasm",
            vqe_ph.to_str().unwrap(),
            "--emit",
            "qasm",
            "--opt",
            "--validate",
            "--resources",
            "-o",
            qasm_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out1.status.success(),
        "qasm 05_vqe_hybrid failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out1.stdout),
        String::from_utf8_lossy(&out1.stderr)
    );
    let qasm_text = fs::read_to_string(&qasm_out).unwrap();
    assert!(qasm_text.starts_with("OPENQASM 3.0;\n"));
    assert!(qasm_text.contains("input float[64] theta;"));
    assert!(qasm_text.contains("rz(theta) q[0];"));
    validate_openqasm3(&qasm_text).expect("emitted vqe05.qasm must validate");
    let stdout1 = String::from_utf8_lossy(&out1.stdout);
    assert!(stdout1.contains("qkernel vqe_ansatz: qubits=2"));

    // 2. examples/side_by_side/05_vqe_hybrid/phase.ph -> CUDA-Q (--emit cudaq --opt --validate --resources)
    let cudaq_out = tmp.path().join("vqe05_cudaq.cpp");
    let out2 = Command::new(&phasec)
        .args([
            "qasm",
            vqe_ph.to_str().unwrap(),
            "--emit",
            "cudaq",
            "--opt",
            "--validate",
            "--resources",
            "-o",
            cudaq_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out2.status.success(),
        "cudaq 05_vqe_hybrid failed:\nstderr={}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let cudaq_text = fs::read_to_string(&cudaq_out).unwrap();
    assert!(cudaq_text.contains("#include <cudaq.h>"));
    assert!(cudaq_text.contains("struct vqe_ansatz"));
    assert!(cudaq_text.contains("x<cudaq::ctrl>(q[0], q[1]);"));

    // 3. Multi-qubit Stage 4 VQE example -> OpenQASM 3.0 + CUDA-Q on stdout
    let ex3_ph = root.join("examples/stage4/03_vqe_qasm_and_mps_grad.ph");
    let out3 = Command::new(&phasec)
        .args([
            "qasm",
            ex3_ph.to_str().unwrap(),
            "--emit",
            "qasm",
            "--opt",
            "--validate",
            "--resources",
        ])
        .output()
        .unwrap();
    assert!(
        out3.status.success(),
        "ex3 qasm failed:\nstderr={}",
        String::from_utf8_lossy(&out3.stderr)
    );
    let stdout3 = String::from_utf8_lossy(&out3.stdout);
    assert!(stdout3.contains("qubit[4] q;"));
    assert!(stdout3.contains("input float[64] theta0;"));
    assert!(stdout3.contains("// qkernel vqe_4q: qubits=4"));
    validate_openqasm3(&stdout3).expect("stdout with resource comments must validate");

    // 4. --opt vs unoptimized gate count reduction on redundant multi-kernel program
    let red_ph = tmp.path().join("redundant.ph");
    fs::write(
        &red_ph,
        r#"
pub qkernel k1(a: f64) -> [bool; 2] {
  let mut q = qreg<2>()
  h(&mut q[0])
  h(&mut q[0])
  rz(&mut q[1], 0.25)
  rz(&mut q[1], 0.25)
  cnot(&mut q[0], &mut q[1])
  rz(&mut q[1], a)
  measure_all(q)
}

pub qkernel k2() -> [bool; 1] {
  let mut q = qreg<1>()
  x(&mut q[0])
  measure_all(q)
}
"#,
    )
    .unwrap();
    let out_noopt = Command::new(&phasec)
        .args(["qasm", red_ph.to_str().unwrap(), "--validate", "--resources"])
        .output()
        .unwrap();
    let out_opt = Command::new(&phasec)
        .args([
            "qasm",
            red_ph.to_str().unwrap(),
            "--opt",
            "--validate",
            "--resources",
        ])
        .output()
        .unwrap();
    assert!(
        out_noopt.status.success(),
        "noopt stderr={}",
        String::from_utf8_lossy(&out_noopt.stderr)
    );
    assert!(
        out_opt.status.success(),
        "opt stderr={}",
        String::from_utf8_lossy(&out_opt.stderr)
    );
    let s_noopt = String::from_utf8_lossy(&out_noopt.stdout);
    let s_opt = String::from_utf8_lossy(&out_opt.stdout);
    validate_openqasm3(&s_noopt).expect("multi-kernel unopt must validate");
    validate_openqasm3(&s_opt).expect("multi-kernel opt must validate");
    assert!(s_noopt.contains("gate_1q=5"));
    assert!(s_opt.contains("gate_1q=2"), "expected H;H removed and Rz merged:\n{s_opt}");

    // 5. Negative test: file with no qkernels must exit nonzero
    let noqk = root.join("examples/stage4/01_mps_ghz_and_brickwall.ph");
    let out_err = Command::new(&phasec)
        .args(["qasm", noqk.to_str().unwrap(), "--validate"])
        .output()
        .unwrap();
    assert!(!out_err.status.success(), "expected failure when no qkernel present");
}

#[test]
fn test_phasec_stage4_build_run_sanitize_and_leaks() {
    let phasec = phasec_bin();
    let root = repo_root();
    let tmp = tempfile::tempdir().expect("tempdir");

    for (name, rel_path) in [
        ("ex1", "examples/stage4/01_mps_ghz_and_brickwall.ph"),
        ("ex2", "examples/stage4/02_mps_autodiff_training.ph"),
        ("ex3", "examples/stage4/03_vqe_qasm_and_mps_grad.ph"),
    ] {
        let ph = root.join(rel_path);
        let bin = tmp.path().join(format!("s4_{name}"));
        let b = Command::new(&phasec)
            .args([
                "build",
                ph.to_str().unwrap(),
                "--opt-level",
                "3",
                "-o",
                bin.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            b.status.success(),
            "build {name} failed: {}",
            String::from_utf8_lossy(&b.stderr)
        );
        let run = Command::new(&bin).output().unwrap();
        assert!(
            run.status.success(),
            "release run {name} failed:\nstderr={}",
            String::from_utf8_lossy(&run.stderr)
        );
        if std::env::var("PHASE_RUN_MACOS_LEAKS").as_deref() == Ok("1") {
            let leaks = Command::new("leaks")
                .args(["--atExit", "--", bin.to_str().unwrap()])
                .output()
                .unwrap();
            assert!(
                String::from_utf8_lossy(&leaks.stdout).contains("0 leaks for 0 total leaked bytes"),
                "leaks on {name}:\n{}",
                String::from_utf8_lossy(&leaks.stdout)
            );
        }

        let san = Command::new(&phasec)
            .args(["run", ph.to_str().unwrap(), "--sanitize"])
            .output()
            .unwrap();
        assert!(
            san.status.success(),
            "sanitize run {name} failed:\nstderr={}",
            String::from_utf8_lossy(&san.stderr)
        );
    }
}

#[test]
fn test_phasec_qasm_multi_qkernel_names_ending_in_c_or_q_no_token_corruption() {
    let phasec = phasec_bin();
    let tmp = tempfile::tempdir().expect("tempdir");
    let ph = tmp.path().join("multi_ec.ph");
    fs::write(
        &ph,
        r#"
pub qkernel qec() -> [bool; 2] {
  let mut q = qreg<2>()
  h(&mut q[0])
  cnot(&mut q[0], &mut q[1])
  measure_all(q)
}

pub qkernel vqc(c: f64) -> [bool; 2] {
  let mut q = qreg<2>()
  rz(&mut q[0], c)
  cnot(&mut q[0], &mut q[1])
  measure_all(q)
}

pub qkernel calc(q_ang: f64) -> [bool; 1] {
  let mut q = qreg<1>()
  rx(&mut q[0], q_ang)
  measure_all(q)
}
"#,
    )
    .unwrap();

    let out = Command::new(&phasec)
        .args([
            "qasm",
            ph.to_str().unwrap(),
            "--emit",
            "qasm",
            "--opt",
            "--validate",
            "--resources",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "qasm multi-qkernel (qec, vqc, calc) failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let txt = String::from_utf8_lossy(&out.stdout);
    assert!(txt.contains("qubit[2] q_qec;"));
    assert!(txt.contains("bit[2] c_qec;"));
    assert!(txt.contains("qubit[2] q_vqc;"));
    assert!(txt.contains("bit[2] c_vqc;"));
    assert!(txt.contains("qubit[1] q_calc;"));
    assert!(txt.contains("bit[1] c_calc;"));
    assert!(txt.contains("c_calc = measure q_calc;"));
    assert!(txt.contains("c_qec = measure q_qec;"));
    assert!(txt.contains("rz(c) q_vqc[0];"));
    assert!(!txt.contains("q_qec_qec"));
    assert!(!txt.contains("c_qec_qec"));
    assert!(!txt.contains("q_vqc_vqc"));
    validate_openqasm3(&txt).expect("multi-qkernel OpenQASM 3.0 output must validate cleanly");
}

#[test]
fn test_phasec_qasm_cudaq_opt_flag_respects_optimization() {
    let phasec = phasec_bin();
    let tmp = tempfile::tempdir().expect("tempdir");
    let ph = tmp.path().join("cudaq_opt.ph");
    fs::write(
        &ph,
        r#"
pub qkernel test_k(a: f64) -> [bool; 2] {
  let mut q = qreg<2>()
  h(&mut q[0])
  h(&mut q[0])
  rz(&mut q[1], 0.25)
  rz(&mut q[1], 0.25)
  cnot(&mut q[0], &mut q[1])
  rz(&mut q[1], a)
  measure_all(q)
}
"#,
    )
    .unwrap();

    let noopt = Command::new(&phasec)
        .args(["qasm", ph.to_str().unwrap(), "--emit", "cudaq"])
        .output()
        .unwrap();
    assert!(noopt.status.success(), "cudaq noopt failed: {}", String::from_utf8_lossy(&noopt.stderr));
    let s_noopt = String::from_utf8_lossy(&noopt.stdout);
    assert!(s_noopt.contains("h(q[0]);"), "unoptimized CUDA-Q should retain h(q[0])");
    assert!(s_noopt.contains("rz(0.25, q[1]);"), "unoptimized CUDA-Q should retain unmerged rz(0.25)");

    let opt = Command::new(&phasec)
        .args(["qasm", ph.to_str().unwrap(), "--emit", "cudaq", "--opt"])
        .output()
        .unwrap();
    assert!(opt.status.success(), "cudaq opt failed: {}", String::from_utf8_lossy(&opt.stderr));
    let s_opt = String::from_utf8_lossy(&opt.stdout);
    assert!(!s_opt.contains("h(q[0]);"), "optimized CUDA-Q must cancel H;H:\n{s_opt}");
    assert!(s_opt.contains("rz(0.5, q[1]);"), "optimized CUDA-Q must merge Rz(0.25)+Rz(0.25):\n{s_opt}");
}

#[test]
fn test_v2_phasec_qasm_verify_equiv_and_qft16_gridsynth_cudaq() {
    let phasec = phasec_bin();
    let tmp = tempfile::tempdir().expect("tempdir");
    let ph = tmp.path().join("qft16_v2.ph");
    fs::write(
        &ph,
        r#"
pub qkernel qft16() -> [bool; 16] {
  let mut q = qreg<16>()
  let pi: f64 = 3.14159265358979323846
  for i in 0..16 {
    h(&mut q[i])
    for k in 2..=16 {
      let j = i + k - 1
      if j < 16 {
        let half = pi / ((1 << k) as f64)
        rz(&mut q[j], half)
        rz(&mut q[i], half)
        cnot(&mut q[j], &mut q[i])
        rz(&mut q[i], -half)
        cnot(&mut q[j], &mut q[i])
      }
    }
  }
  for i in 0..8 {
    swap(&mut q[i], &mut q[15 - i])
  }
  measure_all(q)
}
"#,
    )
    .unwrap();

    // 1. OpenQASM 3.0 + --opt + --verify-equiv + --validate + --resources
    let qasm_out = tmp.path().join("qft16_opt.qasm");
    let out1 = Command::new(&phasec)
        .args([
            "qasm",
            ph.to_str().unwrap(),
            "--emit",
            "qasm",
            "--opt",
            "--verify-equiv",
            "--validate",
            "--resources",
            "-o",
            qasm_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out1.status.success(),
        "QFT-16 --opt --verify-equiv failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out1.stdout),
        String::from_utf8_lossy(&out1.stderr)
    );
    let stdout1 = String::from_utf8_lossy(&out1.stdout);
    assert!(
        stdout1.contains("verify-equiv qft16: PASS"),
        "expected verify-equiv PASS receipt in stdout:\n{stdout1}"
    );
    let qasm_txt = fs::read_to_string(&qasm_out).unwrap();
    validate_openqasm3(&qasm_txt).expect("emitted QFT-16 OpenQASM 3.0 must validate");

    // 2. CUDA-Q + --opt + --verify-equiv
    let cudaq_out = tmp.path().join("qft16_opt.cpp");
    let out2 = Command::new(&phasec)
        .args([
            "qasm",
            ph.to_str().unwrap(),
            "--emit",
            "cudaq",
            "--opt",
            "--verify-equiv",
            "--validate",
            "--resources",
            "-o",
            cudaq_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out2.status.success(),
        "QFT-16 CUDA-Q failed:\nstderr={}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let cudaq_txt = fs::read_to_string(&cudaq_out).unwrap();
    assert!(cudaq_txt.contains("#include <cudaq.h>"));
    assert!(cudaq_txt.contains("struct qft16"));

    // 3. Exact BigInt Z[omega] GridSynth Clifford+T synthesis + Graph-State ZX + Feynman Path-Sum!
    let ct_out = tmp.path().join("qft16_ct.qasm");
    let out3 = Command::new(&phasec)
        .args([
            "qasm",
            ph.to_str().unwrap(),
            "--emit",
            "qasm",
            "--opt",
            "--clifford-t",
            "--synth-eps",
            "1e-5",
            "--verify-equiv",
            "--validate",
            "--resources",
            "-o",
            ct_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out3.status.success(),
        "QFT-16 --clifford-t --verify-equiv failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out3.stdout),
        String::from_utf8_lossy(&out3.stderr)
    );
    let ct_stdout = String::from_utf8_lossy(&out3.stdout);
    assert!(
        ct_stdout.contains("verify-equiv qft16: PASS")
            && ct_stdout.contains("gridsynth qft16: PASS")
            && ct_stdout.contains("pathsum_gates="),
        "expected non-tautological GridSynth + verify-equiv PASS:\n{ct_stdout}"
    );
    let ct_txt = fs::read_to_string(&ct_out).unwrap();
    assert!(
        !ct_txt.contains("rx(") && !ct_txt.contains("ry(") && !ct_txt.contains("rz("),
        "Clifford+T output must have zero continuous rx()/ry()/rz() gates!"
    );
    assert!(ct_txt.contains("t q["), "Clifford+T output must contain synthesized T gates!");
    validate_openqasm3(&ct_txt).expect("emitted QFT-16 Clifford+T OpenQASM 3.0 must validate");
}
