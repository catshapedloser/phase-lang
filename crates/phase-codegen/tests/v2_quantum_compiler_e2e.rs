use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;

use phase_codegen::{
    compile_to_executable, emit_llvm_ir_with_options, CompileOptions, Target,
};
use phase_hir::check_program;
use phase_lexer::tokenize;
use phase_parser::parse_program;

static LEAKS_MUTEX: Mutex<()> = Mutex::new(());

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

fn compile_and_run_v2(src: &str, sanitize: bool, opt_level: u8, check_leaks: bool) -> (i32, String, String, String) {
    let toks = tokenize(0, src).expect("lex");
    let prog = parse_program(&toks).expect("parse");
    let hir = check_program(&prog).expect("hir");
    let ir = emit_llvm_ir_with_options(&prog, &hir, Target::NativeArm64, "v2_e2e.ph", sanitize, opt_level)
        .expect("emit ir");

    let tmp = tempfile::tempdir().expect("tempdir");
    let exe = tmp.path().join("v2_prog");
    let opts = CompileOptions {
        target: Target::NativeArm64,
        opt_level,
        sanitize,
        emit_obj: false,
        extra_c_sources: vec![],
        runtime_c_path: Some(repo_root().join("runtime/phase_rt.c")),
    };
    compile_to_executable(&ir, &opts, &exe).expect("compile");

    let do_leaks = check_leaks && std::env::var("PHASE_RUN_MACOS_LEAKS").as_deref() == Ok("1");
    let out = if do_leaks {
        let _guard = LEAKS_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        Command::new("leaks")
            .args(["--atExit", "--", exe.to_str().unwrap()])
            .output()
            .expect("leaks")
    } else {
        Command::new(&exe).output().expect("run")
    };
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    if do_leaks {
        assert!(
            stdout.contains("0 leaks for 0 total leaked bytes") || stderr.contains("0 leaks for 0 total leaked bytes"),
            "leaks detected!\nstdout={stdout}\nstderr={stderr}"
        );
    }
    (code, stdout, stderr, ir)
}

#[test]
fn test_v2_dynamic_1057q_clifford_qkernel_auto_tableau_san_and_leaks() {
    // Dynamic 1,057-qubit Clifford qkernel using runtime slices + mz + reset_q + reset(q),
    // with ZERO manual extern "C" quantum FFI!
    let src = r#"
pub qkernel surface_syndrome_1057(
    err_x: &[u8],
    err_z: &[u8],
    syn_z: &mut [u8],
    syn_x: &mut [u8]
) -> i64 {
  let mut q = qreg<1057>()
  // Real d=23 rotated surface code checkerboard plaquettes on 23x23 data grid (0..529)
  // with ancillas 529..1057: (r + c) % 2 == 0 -> Z-stabilizer, (r + c) % 2 == 1 -> X-stabilizer!
  // Every Z and X plaquette shares 0 or 2 data qubits -> exact commuting CSS code!
  let mut r: usize = 0
  while r < 4 {
    let mut c: usize = 0
    while c < 4 {
      let idx: usize = r * 4 + c
      let anc: usize = 529 + idx
      let d0: usize = r * 23 + c
      let d1: usize = r * 23 + c + 1
      let d2: usize = (r + 1) * 23 + c
      let d3: usize = (r + 1) * 23 + c + 1
      if (r + c) % 2usize == 0usize {
        cnot(&mut q[d0], &mut q[anc])
        cnot(&mut q[d1], &mut q[anc])
        cnot(&mut q[d2], &mut q[anc])
        cnot(&mut q[d3], &mut q[anc])
        let bz = mz(&mut q[anc])
        syn_z[idx] = if bz { 1u8 } else { 0u8 }
        reset_q(&mut q[anc])
      } else {
        h(&mut q[anc])
        cnot(&mut q[anc], &mut q[d0])
        cnot(&mut q[anc], &mut q[d1])
        cnot(&mut q[anc], &mut q[d2])
        cnot(&mut q[anc], &mut q[d3])
        h(&mut q[anc])
        let bx = mz(&mut q[anc])
        syn_x[idx] = if bx { 1u8 } else { 0u8 }
        reset_q(&mut q[anc])
      }
      c += 1
    }
    r += 1
  }

  // Inject dynamic Pauli X and Z errors from runtime slices
  for i in 0usize..529usize {
    if err_x[i] != 0u8 {
      x(&mut q[i])
    }
    if err_z[i] != 0u8 {
      z(&mut q[i])
    }
  }

  // Round 2: detect Z-syndrome flips (X errors) and X-syndrome flips (Z errors)
  let mut detected: i64 = 0
  r = 0
  while r < 4 {
    let mut c: usize = 0
    while c < 4 {
      let idx: usize = r * 4 + c
      let anc: usize = 529 + idx
      let d0: usize = r * 23 + c
      let d1: usize = r * 23 + c + 1
      let d2: usize = (r + 1) * 23 + c
      let d3: usize = (r + 1) * 23 + c + 1
      if (r + c) % 2usize == 0usize {
        cnot(&mut q[d0], &mut q[anc])
        cnot(&mut q[d1], &mut q[anc])
        cnot(&mut q[d2], &mut q[anc])
        cnot(&mut q[d3], &mut q[anc])
        let bz = mz(&mut q[anc])
        let flipped: bool = bz != (syn_z[idx] != 0u8)
        syn_z[idx] = if flipped { 1u8 } else { 0u8 }
        if flipped { detected += 1 }
        reset_q(&mut q[anc])
      } else {
        h(&mut q[anc])
        cnot(&mut q[anc], &mut q[d0])
        cnot(&mut q[anc], &mut q[d1])
        cnot(&mut q[anc], &mut q[d2])
        cnot(&mut q[anc], &mut q[d3])
        h(&mut q[anc])
        let bx = mz(&mut q[anc])
        let flipped: bool = bx != (syn_x[idx] != 0u8)
        syn_x[idx] = if flipped { 1u8 } else { 0u8 }
        if flipped { detected += 10 }
        reset_q(&mut q[anc])
      }
      c += 1
    }
    r += 1
  }

  reset(q)
  detected
}

pub fn main() {
  region scratch {
    let err_x = alloc<u8>(529) in scratch
    let err_z = alloc<u8>(529) in scratch
    let syn_z = alloc<u8>(16) in scratch
    let syn_x = alloc<u8>(16) in scratch
    for i in 0usize..529usize {
      err_x[i] = 0u8
      err_z[i] = 0u8
    }
    for i in 0usize..16usize {
      syn_z[i] = 0u8
      syn_x[i] = 0u8
    }
    // Single X error on interior data qubit (1, 1) -> touches 2 Z-plaquettes: (0,0)[idx 0] and (1,1)[idx 5]!
    err_x[1 * 23 + 1] = 1u8
    // Single Z error on interior data qubit (2, 2) -> touches 2 X-plaquettes: (1,2)[idx 6] and (2,1)[idx 9]!
    err_z[2 * 23 + 2] = 1u8
    let det = surface_syndrome_1057(err_x, err_z, syn_z, syn_x)
    assert det == 22
    assert syn_z[0] == 1u8 && syn_z[5] == 1u8 && syn_z[2] == 0u8
    assert syn_x[6] == 1u8 && syn_x[9] == 1u8 && syn_x[1] == 0u8
    print_i64(det)
  }
}
"#;
    let (cs, os, es, ir) = compile_and_run_v2(src, true, 1, false);
    assert_eq!(cs, 0, "1057q Clifford ASan failed:\nstdout={os}\nstderr={es}");
    assert!(
        ir.contains("@phase_clifford_new(i32 1057)"),
        "expected automatic Clifford Tableau lowering for 1057q:\n{ir}"
    );
    assert!(
        !ir.contains("call ptr @phase_qreg_new"),
        "1057q Clifford qkernel must NOT call dense @phase_qreg_new"
    );
    assert_eq!(os.trim(), "22");

    let (cr, or_, er, _) = compile_and_run_v2(src, false, 3, true);
    assert_eq!(cr, 0, "1057q Clifford O3+leaks failed:\nstdout={or_}\nstderr={er}");
    assert!(or_.contains("22"));
}

#[test]
fn test_v2_qlicm_walker_vose_hoisting_edges_and_strict_negative_rejections() {
    // Tests:
    // 1. Pure loop-invariant 6-qubit VQE ansatz inside `for shot in 0..8000` AND `par reduce`
    //    -> MUST hoist `@__phase_qlicm_prep_vqe6` and sample via `@phase_wv_sampler_draw`!
    // 2. Zero-trip `0..0` and early `break` / early `return` -> ZERO memory leaks!
    // 3. Loop-variant argument `vqe6(theta + (s as f64) * 0.01)` -> MUST NOT hoist!
    // 4. Mid-circuit adaptive measurement `if mz(&mut q[0]) { x(&mut q[1]) }` -> MUST NOT hoist
    //    and MUST preserve exact conditional flip correlation `b[0] == b[1]`!
    let src = r#"
pub qkernel vqe6(theta: f64) -> [bool; 6] {
  let mut q = qreg<6>()
  for i in 0..6 {
    h(&mut q[i])
  }
  for i in 0..6 {
    ry(&mut q[i], theta)
  }
  for i in 0..5 {
    cnot(&mut q[i], &mut q[i + 1])
  }
  measure_all(q)
}

pub qkernel adaptive_bell_corr(theta: f64) -> [bool; 2] {
  let mut q = qreg<2>()
  ry(&mut q[0], theta)
  let m0 = mz(&mut q[0])
  if m0 {
    x(&mut q[1])
  }
  let m1 = mz(&mut q[1])
  reset(q)
  [m0, m1]
}

pub fn check_early_return(theta: f64) -> i64 {
  for s in 0..1000 {
    let bits = vqe6(theta)
    if s == 7 {
      return if bits[0] { 1 } else { 0 }
    }
  }
  -1
}

pub fn check_variant_loop(theta: f64) -> i64 {
  let mut c: i64 = 0
  for s in 0..8 {
    let bits = vqe6(theta + (s as f64) * 0.01)
    if bits[0] { c += 1 }
  }
  c
}

pub fn main() {
  // With H then Ry(pi/2) on q0: |0> -> |+> -> |1> (exact probability 1.0 of q0==1!)
  let theta: f64 = 1.5707963267948966
  let mut ones: i64 = 0
  for _shot in 0..4000 {
    let bits = vqe6(theta)
    if bits[0] {
      ones += 1
    }
  }
  assert ones == 4000

  // Also test par reduce hoisting with Ry(0.0) -> H|0> = |+>, P(q0==1) = 0.5
  let half_cnt: f64 = par reduce(+, 0.0) for _s in 0..4000 {
    let bits = vqe6(0.0)
    if bits[0] { 1.0 } else { 0.0 }
  }
  assert half_cnt > 1750.0 && half_cnt < 2250.0

  // Zero-trip loop with runtime 0 bound (must not prep or leak)
  let zero_n: i64 = 0
  for _z in 0..zero_n {
    let _b = vqe6(theta)
  }

  // Early break from hoisted loop (must free sampler cleanly)
  let mut brk_hit: i64 = 0
  for s in 0..500 {
    let bits = vqe6(theta)
    if s == 3 && bits[0] {
      brk_hit = 1
      break
    }
  }
  assert brk_hit == 1

  // Early return from hoisted loop
  let er = check_early_return(theta)
  assert er == 1

  // Loop-variant call (not hoisted)
  let vc = check_variant_loop(0.3)
  assert vc >= 0 && vc <= 8

  // Mid-circuit adaptive measurement (non-Clifford ry + conditional x, NOT hoisted, exact correlation m0 == m1 across 200 shots)
  let mut adaptive_matches: i64 = 0
  for _a in 0..200 {
    let ab = adaptive_bell_corr(1.2)
    if ab[0] == ab[1] {
      adaptive_matches += 1
    }
  }
  assert adaptive_matches == 200
  print_i64(ones + adaptive_matches)
}
"#;
    let (cs, os, es, ir) = compile_and_run_v2(src, true, 2, false);
    assert_eq!(cs, 0, "Q-LICM Walker-Vose ASan failed:\nstdout={os}\nstderr={es}");
    assert_eq!(os.trim(), "4200");

    // Verify Q-LICM & pooled FCMA IR invariants!
    assert!(
        ir.contains("@phase_qreg_v4_fused_perm_pooled"),
        "expected pooled FCMA kernel in IR"
    );
    assert!(
        ir.contains("define internal ptr @__phase_qlicm_prep_vqe6("),
        "expected companion Q-LICM prep function for vqe6"
    );
    assert!(
        ir.contains("@phase_wv_sampler_draw("),
        "expected O(1) Walker-Vose draw inside hoisted shot loops"
    );
    assert!(
        !ir.contains("__phase_qlicm_prep_adaptive_bell_corr"),
        "adaptive mid-circuit measurement qkernel MUST NOT get a Q-LICM prep function!"
    );
    // Verify check_variant_loop calls @vqe6 directly (NOT hoisted to @phase_wv_sampler_draw)
    let variant_fn_start = ir.find("define i64 @check_variant_loop(").expect("check_variant_loop IR");
    let variant_fn_end = ir[variant_fn_start..].find("\n}\n").unwrap() + variant_fn_start;
    let variant_fn_ir = &ir[variant_fn_start..variant_fn_end];
    assert!(
        variant_fn_ir.contains("call [6 x i1] @vqe6("),
        "loop-variant call must call @vqe6 directly:\n{variant_fn_ir}"
    );
    assert!(
        !variant_fn_ir.contains("@phase_wv_sampler_draw"),
        "loop-variant call MUST NOT be hoisted:\n{variant_fn_ir}"
    );

    let (cr, or_, er, _) = compile_and_run_v2(src, false, 3, true);
    assert_eq!(cr, 0, "Q-LICM O3+leaks failed:\nstdout={or_}\nstderr={er}");
    assert!(or_.contains("4200"));
}

#[test]
fn test_v2_wide_non_clifford_mps_backend_and_frobenius_certificate() {
    // Tests BOTH explicit `#mps(16)` (on N=8) AND automatic `N=26` (> 22) non-Clifford MPS lowering,
    // verifying Frobenius truncation error cert + bond dimension + exact deterministic Ry(pi) state!
    let src = r#"
#mps(16)
pub qkernel mps_chain_8(theta: f64) -> [bool; 8] {
  let mut q = qreg<8>()
  for i in 0..8 {
    ry(&mut q[i], theta)
  }
  for i in 0..7 {
    cnot(&mut q[i], &mut q[i + 1])
  }
  measure_all(q)
}

pub qkernel auto_wide_26(theta: f64) -> [bool; 26] {
  let mut q = qreg<26>()
  ry(&mut q[0], theta)
  for i in 0..25 {
    cnot(&mut q[i], &mut q[i + 1])
  }
  measure_all(q)
}

pub fn main() {
  // Ry(pi) on q0..q7 followed by CNOT chain 0->1->...->7 gives deterministic alternating pattern:
  // q0=1, q1=0, q2=1, q3=0, q4=1, q5=0, q6=1, q7=0!
  let pi: f64 = 3.14159265358979323846
  let b8 = mps_chain_8(pi)
  let err8 = mps_last_truncation_error()
  let chi8 = mps_last_max_bond_dim()
  assert b8[0] && !b8[1] && b8[2] && !b8[3] && b8[4] && !b8[5] && b8[6] && !b8[7]
  assert err8 < 1e-12
  assert chi8 >= 1usize && chi8 <= 16usize

  // Auto-MPS N=26 GHZ-like state with Ry(pi) on q0 -> all 26 qubits flipped to |111...1>!
  let b26 = auto_wide_26(pi)
  let err26 = mps_last_truncation_error()
  let chi26 = mps_last_max_bond_dim()
  let mut ones: i64 = 0
  for i in 0..26 {
    if b26[i] { ones += 1 }
  }
  assert ones == 26
  assert err26 < 1e-12
  assert chi26 >= 1usize && chi26 <= 32usize
  print_i64(ones)
}
"#;
    let (cs, os, es, ir) = compile_and_run_v2(src, true, 1, false);
    assert_eq!(cs, 0, "Wide MPS ASan failed:\nstdout={os}\nstderr={es}");
    assert_eq!(os.trim(), "26");
    assert!(ir.contains("@phase_mps_zeros(i64 8, i64 16)"));
    assert!(ir.contains("@phase_mps_zeros(i64 26, i64 32)"));
    assert!(ir.contains("@phase_mps_record_last_cert("));
    assert!(ir.contains("@phase_mps_last_truncation_error()"));

    let (cr, or_, er, _) = compile_and_run_v2(src, false, 3, true);
    assert_eq!(cr, 0, "Wide MPS O3+leaks failed:\nstdout={or_}\nstderr={er}");
    assert!(or_.contains("26"));
}

#[test]
fn test_v2_adversarial_qkernel_returns_qlicm_mutref_dyn_mps_clifford_reject_and_egraph_shadow() {
    // 1. Non-trivial qkernel returns ([b, a], second_bit, const_false, negated bit),
    //    Q-LICM non-hoisting across `&mut Params`, dynamic `#mps(16)` 26Q + auto-MPS N=24,
    //    and -O3 e-graph block/region/tuple shadowing soundness — verified under ASan+UBSan and -O3!
    let src = r#"
struct Params {
    theta: f64,
}

pub qkernel reversed_ret() -> [bool; 2] {
    let mut q = qreg<2>()
    x(&mut q[0])
    let a = mz(&mut q[0])
    let b = mz(&mut q[1])
    reset(q)
    [b, a]
}

pub qkernel second_bit() -> bool {
    let mut q = qreg<2>()
    x(&mut q[0])
    let a = mz(&mut q[0])
    let b = mz(&mut q[1])
    reset(q)
    b
}

pub qkernel const_false() -> bool {
    let mut q = qreg<1>()
    x(&mut q[0])
    let _a = mz(&mut q[0])
    reset(q)
    false
}

pub qkernel negated_bit() -> bool {
    let mut q = qreg<1>()
    x(&mut q[0])
    let a = mz(&mut q[0])
    reset(q)
    !a
}

pub qkernel flip_q(theta: f64) -> [bool; 1] {
    let mut q = qreg<1>()
    rx(&mut q[0], theta)
    measure_all(q)
}

fn set_pi(p: &mut Params) {
    p.theta = 3.14159265358979323846
}

fn run_mutref_loop(p: &mut Params) -> i64 {
    let mut ones: i64 = 0
    for i in 0..10 {
        let b = flip_q(p.theta)
        if b[0] { ones += 1 }
        if i == 0 {
            set_pi(p)
        }
    }
    ones
}

#mps(16)
pub qkernel dyn_mps_26(layers: i64, theta: f64) -> [bool; 26] {
    let mut q = qreg<26>()
    let mut l: i64 = 0
    while l < layers {
        for i in 0..26 {
            ry(&mut q[i], theta)
        }
        for i in 0..25 {
            cnot(&mut q[i], &mut q[i + 1])
        }
        l += 1
    }
    measure_all(q)
}

pub qkernel auto_dyn_mps_24(layers: i64, theta: f64) -> [bool; 24] {
    let mut q = qreg<24>()
    let mut l: i64 = 0
    while l < layers {
        ry(&mut q[0], theta)
        for i in 0..23 {
            cnot(&mut q[i], &mut q[i + 1])
        }
        l += 1
    }
    measure_all(q)
}

pub fn shadow_zero_transitive(z: i64) -> i64 {
    let x: i64 = 10
    let _u: i64 = {
        let x: i64 = 0
        x + z
    }
    let y: i64 = x * 2
    y + 1
}

pub fn tuple_zero_transitive() -> i64 {
    let a: i64 = 0
    let (a, _b): (i64, i64) = (55, 2)
    let y: i64 = a * 2
    y + 1
}

pub fn region_zero_transitive(z: i64) -> i64 {
    let x: i64 = 10
    region r {
        let x: i64 = 0
        let _y = x + z
    }
    let y: i64 = x * 2
    y + 1
}

pub fn main() {
    let r = reversed_ret()
    assert !r[0] && r[1]
    assert !second_bit()
    assert !const_false()
    assert !negated_bit()

    let mut p = Params(0.0)
    let ones = run_mutref_loop(&mut p)
    assert ones == 9

    let pi: f64 = 3.14159265358979323846
    let b26 = dyn_mps_26(1, pi)
    assert b26[0] && !b26[1] && b26[24] && !b26[25]
    assert mps_last_truncation_error() < 1e-12
    assert mps_last_max_bond_dim() >= 1usize

    let _b_ent = dyn_mps_26(1, 0.7)
    let chi_ent = mps_last_max_bond_dim()
    assert chi_ent >= 2usize && chi_ent <= 16usize

    let b24 = auto_dyn_mps_24(1, pi)
    let mut cnt24: i64 = 0
    for i in 0..24 {
        if b24[i] { cnt24 += 1 }
    }
    assert cnt24 == 24

    assert shadow_zero_transitive(5) == 21
    assert tuple_zero_transitive() == 111
    assert region_zero_transitive(5) == 21
    print_i64(ones + cnt24 + (chi_ent as i64))
}
"#;
    let (cs, os, es, ir_san) = compile_and_run_v2(src, true, 1, false);
    assert_eq!(cs, 0, "Adversarial V2 ASan failed:\nstdout={os}\nstderr={es}");
    assert!(os.trim().parse::<i64>().unwrap_or(0) >= 35, "unexpected stdout={os}");

    let (cr, or_, er, ir_o3) = compile_and_run_v2(src, false, 3, false);
    assert_eq!(cr, 0, "Adversarial V2 -O3 failed:\nstdout={or_}\nstderr={er}");
    assert!(or_.trim().parse::<i64>().unwrap_or(0) >= 35, "unexpected stdout={or_}");

    // Confirm run_mutref_loop calls @flip_q directly (NOT hoisted across &mut Params!)
    let fn_start = ir_o3.find("define i64 @run_mutref_loop(").expect("run_mutref_loop IR");
    let fn_end = ir_o3[fn_start..].find("\n}\n").unwrap() + fn_start;
    let fn_ir = &ir_o3[fn_start..fn_end];
    assert!(
        fn_ir.contains("call [1 x i1] @flip_q(") && !fn_ir.contains("@phase_wv_sampler_draw"),
        "Q-LICM must NOT hoist flip_q(p.theta) through `&mut Params`:\n{fn_ir}"
    );
    assert!(ir_san.contains("@phase_mps_zeros(i64 26, i64 16)"));
    assert!(ir_san.contains("@phase_mps_zeros(i64 24, i64 32)"));

    // 2. Dynamic `#clifford` containing non-Clifford `rx` MUST be rejected at compile time (never SEGV!)
    let bad_cliff = r#"
#clifford
pub qkernel bad_cliff_dyn(n: i64, theta: f64) -> bool {
    let mut q = qreg<4>()
    let mut i: i64 = 0
    while i < n {
        rx(&mut q[0], theta)
        i += 1
    }
    let m = mz(&mut q[0])
    reset(q)
    m
}
pub fn main() { let _ = bad_cliff_dyn(1, 0.5) }
"#;
    let toks = tokenize(0, bad_cliff).unwrap();
    let prog = parse_program(&toks).unwrap();
    let hir = check_program(&prog).unwrap();
    let err = emit_llvm_ir_with_options(&prog, &hir, Target::NativeArm64, "bad_cliff.ph", false, 1)
        .expect_err("dynamic #clifford with rx must fail at compile time");
    assert!(
        err.to_string().contains("non-Clifford"),
        "expected non-Clifford error, got: {err}"
    );

    // 3. Invalid `#mps(0)` MUST be rejected cleanly at compile time
    let bad_mps = r#"
#mps(0)
pub qkernel bad_mps0(theta: f64) -> [bool; 4] {
    let mut q = qreg<4>()
    ry(&mut q[0], theta)
    measure_all(q)
}
pub fn main() { let _ = bad_mps0(0.5) }
"#;
    let toks2 = tokenize(0, bad_mps).unwrap();
    let prog2 = parse_program(&toks2).unwrap();
    let hir2 = check_program(&prog2).unwrap();
    let err2 = emit_llvm_ir_with_options(&prog2, &hir2, Target::NativeArm64, "bad_mps.ph", false, 1)
        .expect_err("#mps(0) must fail at compile time");
    assert!(
        err2.to_string().contains("#mps"),
        "expected #mps validation error, got: {err2}"
    );
}

#[test]
fn test_v21_blind_audit_codegen_regressions() {
    // Tests [V21-1], [V21-2], [V21-4], [V21-5], [V21-6], and [V21-8] end-to-end under ASan+UBSan and -O3!
    let pos_src = r#"
const HALF: i64 = 2;

struct QHolder {
    q: qreg<2>,
}

// [V21-5]: `&mut qbit` helper ABI (`ptr` vs `{ ptr, i32 }`)
fn apply_bell_helper(a: &mut qbit, b: &mut qbit) {
    h(a)
    cnot(a, b)
}

// [V21-1]: External `qreg` ref param + struct-wrapped `qreg` return MUST stay in DefaultDense (never CliffordTableau!)
pub qkernel mutate_ext_qreg(qr: &mut qreg<2>) {
    h(&mut qr[0])
    cnot(&mut qr[0], &mut qr[1])
}

pub qkernel make_wrapped_qreg() -> QHolder {
    let mut q = qreg<2>()
    h(&mut q[0])
    cnot(&mut q[0], &mut q[1])
    QHolder(q)
}

// [V21-1] + [V21-5]: qkernel calling `&mut qbit` helper MUST stay in DefaultDense & match ABI
pub qkernel bell_via_helper() -> [bool; 2] {
    let mut q = qreg<2>()
    apply_bell_helper(&mut q[0], &mut q[1])
    measure_all(q)
}

// [V21-2]: qkernel with classical mutation / side-effect block MUST NOT be miscompiled by fast path
pub qkernel classical_mut_override() -> bool {
    let mut q = qreg<1>()
    let mut b = mz(&mut q[0])
    if true {
        b = true
    }
    reset(q)
    b
}

// [V21-8]: ConstDim::Expr in qreg<(HALF + 2)> across DefaultDense, #clifford, and #mps(8)
#clifford
pub qkernel expr_dim_cliff() -> [bool; 4] {
    let mut q = qreg<(HALF + 2)>()
    x(&mut q[0])
    cnot(&mut q[0], &mut q[3])
    measure_all(q)
}

#mps(8)
pub qkernel expr_dim_mps(theta: f64) -> [bool; 4] {
    let mut q = qreg<(HALF + 2)>()
    ry(&mut q[0], theta)
    cnot(&mut q[0], &mut q[1])
    measure_all(q)
}

pub qkernel single_rot(theta: f64) -> [bool; 1] {
    let mut q = qreg<1>()
    rx(&mut q[0], theta)
    measure_all(q)
}

fn maybe_trap_guard(x: i64) -> i64 {
    if x < 0 { 0 } else { x }
}

// [V21-6]: Q-LICM MUST NOT hoist across earlier trapping guards (index / div / call) or non-const shift
fn no_hoist_after_div(d: i64) -> i64 {
    let mut acc: i64 = 0
    for _i in 0..8 {
        let _q = 100 / d
        let b = single_rot(3.14159265358979323846)
        if b[0] { acc += 1 }
    }
    acc
}

fn no_hoist_after_call(n: i64) -> i64 {
    let mut acc: i64 = 0
    for i in 0..n {
        let _g = maybe_trap_guard(i)
        let b = single_rot(3.14159265358979323846)
        if b[0] { acc += 1 }
    }
    acc
}

fn no_hoist_nonconst_shift(sh: i64) -> i64 {
    let mut acc: i64 = 0
    for _i in 0..8 {
        let b = single_rot(((1i64 << sh) as f64) * 0.1)
        if b[0] { acc += 1 }
    }
    acc
}

pub fn main() {
    // [V21-1] external &mut qreg<2>
    let mut qext = qreg<2>()
    mutate_ext_qreg(&mut qext)
    let ext_b = measure_all(qext)
    assert ext_b[0] == ext_b[1]

    // [V21-1] struct-wrapped qreg<2>
    let wh = make_wrapped_qreg()
    let wb = measure_all(wh.q)
    assert wb[0] == wb[1]

    // [V21-5] `&mut qbit` helper called from both main and qkernel
    for _s in 0..20 {
        let hb = bell_via_helper()
        assert hb[0] == hb[1]
    }
    let mut qm = qreg<2>()
    apply_bell_helper(&mut qm[0], &mut qm[1])
    let mb = measure_all(qm)
    assert mb[0] == mb[1]

    // [V21-2] classical mutation override must return true (|0> measured as false, overwritten to true!)
    assert classical_mut_override()

    // [V21-8] ConstDim::Expr
    let ec = expr_dim_cliff()
    assert ec[0] && !ec[1] && !ec[2] && ec[3]
    let em = expr_dim_mps(3.14159265358979323846)
    assert em[0] && em[1] && !em[2] && !em[3]

    // [V21-6] execution check
    assert no_hoist_after_div(2) == 8
    assert no_hoist_after_call(4) == 4
    let _ns = no_hoist_nonconst_shift(2)
    print_i64(42)
}
"#;
    let (cs, os, es, ir_san) = compile_and_run_v2(pos_src, true, 1, false);
    assert_eq!(cs, 0, "V21 blind-audit ASan+UBSan failed:\nstdout={os}\nstderr={es}");
    assert_eq!(os.trim(), "42");

    let (cr, or_, er, ir_o3) = compile_and_run_v2(pos_src, false, 3, false);
    assert_eq!(cr, 0, "V21 blind-audit -O3 failed:\nstdout={or_}\nstderr={er}");
    assert_eq!(or_.trim(), "42");

    // [V21-8] Verify Born CDF uses strict `fcmp ogt double %c1, %u01` (never `fcmp oge`) and `%last_nz`
    assert!(
        ir_san.contains("%hit = fcmp ogt double %c1, %u01")
            && !ir_san.contains("%hit = fcmp oge double %c1, %u01")
            && ir_san.contains("%last_nz = alloca"),
        "Born CDF must use `fcmp ogt` and `%last_nz` fallback"
    );

    // [V21-6] Verify none of the 3 guarded/non-const-shift loops hoisted `@phase_wv_sampler_draw`
    for fn_name in ["no_hoist_after_div", "no_hoist_after_call", "no_hoist_nonconst_shift"] {
        let marker = format!("define i64 @{fn_name}(");
        let start = ir_o3.find(&marker).unwrap_or_else(|| panic!("missing {fn_name} in IR"));
        let end = ir_o3[start..].find("\n}\n").unwrap() + start;
        let body_ir = &ir_o3[start..end];
        assert!(
            !body_ir.contains("@phase_wv_sampler_draw"),
            "Q-LICM MUST NOT hoist in `{fn_name}`:\n{body_ir}"
        );
    }

    // [V21-8] Verify temp qreg in dynamic #clifford & #mps registers drop tree (`df_tmp`) for cleanup!
    let temp_qreg_src = r#"
#clifford
pub qkernel temp_cliff(cond: bool) -> [bool; 4] {
    let mut q = if cond { qreg<4>() } else { qreg<4>() }
    x(&mut q[0])
    measure_all(q)
}
#mps(8)
pub qkernel temp_mps(cond: bool, theta: f64) -> [bool; 4] {
    let mut q = if cond { qreg<4>() } else { qreg<4>() }
    ry(&mut q[0], theta)
    measure_all(q)
}
pub fn main() {
    let c = temp_cliff(true)
    assert c[0] && !c[1]
    let m = temp_mps(false, 3.14159265358979323846)
    assert m[0] && !m[1]
}
"#;
    let toks_t = tokenize(0, temp_qreg_src).unwrap();
    let prog_t = parse_program(&toks_t).unwrap();
    let hir_t = check_program(&prog_t).unwrap();
    let ir_t = emit_llvm_ir_with_options(&prog_t, &hir_t, Target::NativeArm64, "temp_q.ph", true, 1)
        .expect("emit temp_cliff");
    assert!(
        ir_t.contains("@phase_clifford_free(")
            && ir_t.contains("@phase_mps_free(")
            && ir_t.contains("df_tmp"),
        "temp Clifford/MPS qreg must register drop tree for cleanup on branch/trap:\n{ir_t}"
    );
    let (ct, _, et, _) = compile_and_run_v2(temp_qreg_src, true, 1, false);
    assert_eq!(ct, 0, "temp_cliff/temp_mps ASan failed:\n{et}");

    // [V21-1] Compile-time rejection when `#clifford` returns struct-wrapped qreg or calls `&mut qbit` helper
    for bad_ext_src in [
        r#"
struct QWrap { q: qreg<2> }
#clifford
pub qkernel bad_wrap() -> QWrap {
    let mut q = qreg<2>()
    h(&mut q[0])
    QWrap(q)
}
pub fn main() { let w = bad_wrap(); let _ = measure_all(w.q) }
"#,
        r#"
fn h_helper(q: &mut qbit) { h(q) }
#clifford
pub qkernel bad_helper_call() -> [bool; 2] {
    let mut q = qreg<2>()
    h_helper(&mut q[0])
    measure_all(q)
}
pub fn main() { let _ = bad_helper_call() }
"#,
    ] {
        let toks = tokenize(0, bad_ext_src).unwrap();
        let prog = parse_program(&toks).unwrap();
        let hir = check_program(&prog).unwrap();
        assert!(
            emit_llvm_ir_with_options(&prog, &hir, Target::NativeArm64, "bad_ext.ph", false, 1)
                .is_err(),
            "#clifford with external quantum I/O must be rejected:\n{bad_ext_src}"
        );
    }

    // [V21-4] Cross-register 2Q gate (`cnot(&mut qr0[0], &mut qr1[1])`) and aliased `&mut qbit` helper trap cleanly BEFORE ASan!
    let cross_reg_src = r#"
pub fn main() {
    let mut qr0 = qreg<1>()
    let mut qr1 = qreg<2>()
    cnot(&mut qr0[0], &mut qr1[1])
    let _ = measure_all(qr0)
    let _ = measure_all(qr1)
}
"#;
    let (cc, _oc, ec, _) = compile_and_run_v2(cross_reg_src, true, 1, false);
    assert_ne!(cc, 0, "cross-register cnot must trap!");
    assert!(
        ec.contains("two-qubit gate operands must belong to the same qreg")
            && !ec.contains("AddressSanitizer"),
        "cross-register cnot must trap cleanly before ASan, got:\n{ec}"
    );
}

