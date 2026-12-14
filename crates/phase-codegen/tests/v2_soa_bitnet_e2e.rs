use std::process::Command;

use phase_codegen::{compile_to_executable, emit_llvm_ir, CompileOptions, Target};
use phase_hir::check_program;
use phase_lexer::tokenize;
use phase_parser::parse_program;

fn compile_and_run_phase(src: &str, sanitize: bool, name: &str) -> (String, String, Vec<String>) {
    let toks = tokenize(0, src).expect("tokenize");
    let prog = parse_program(&toks).expect("parse");
    let hir = check_program(&prog).expect("hir check");
    let ir = emit_llvm_ir(&prog, &hir, Target::NativeArm64, &format!("{name}.ph"))
        .expect("emit llvm ir");

    let tmp = tempfile::tempdir().expect("tempdir");
    let bin = tmp.path().join(name);
    let opts = CompileOptions {
        target: Target::NativeArm64,
        opt_level: if sanitize { 1 } else { 3 },
        sanitize,
        emit_obj: false,
        runtime_c_path: None,
        extra_c_sources: Vec::new(),
    };
    compile_to_executable(&ir, &opts, &bin).expect("compile_to_executable");

    let otool = Command::new("otool")
        .arg("-L")
        .arg(&bin)
        .output()
        .expect("otool -L");
    assert!(otool.status.success(), "otool -L failed");
    let linked_libs: Vec<String> = String::from_utf8_lossy(&otool.stdout)
        .lines()
        .skip(1)
        .map(|l| l.trim().to_string())
        .collect();

    let run = Command::new(&bin).output().expect("run binary");
    let stdout = String::from_utf8_lossy(&run.stdout).to_string();
    let stderr = String::from_utf8_lossy(&run.stderr).to_string();
    assert!(
        run.status.success(),
        "binary `{name}` failed (code {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        run.status.code()
    );
    (ir, stdout, linked_libs)
}

#[test]
fn soa_table_positive_hot_cold_noalias_and_zero_vector_memcheck() {
    let src = r#"
soa table Bodies {
  px: f32,
  py: f32,
  vx: f32,
  @cold tag: u64,
  @cold label_id: u64,
}

fn add_disjoint(a: &mut [f32], b: &mut [f32], v: &[f32]) {
  for i in 0usize..a.len {
    a[i] = a[i] + v[i]
    b[i] = b[i] + v[i] * 2.0f32
  }
}

#fast_math
fn step(b: &mut Bodies, dt: f32) {
  par for i in 0..b.len {
    b.px[i] = b.px[i] + b.vx[i] * dt
    b.py[i] = b.py[i] + b.vx[i] * dt * 0.5f32
  }
}

fn main() -> i32 {
  let n: usize = 2048usize
  region r {
    let mut b = Bodies::new(n) in r
    for i in 0usize..b.len {
      b.px[i] = i as f32
      b.py[i] = 1.0f32
      b.vx[i] = 2.0f32
      b.tag[i] = i as u64 * 7u64
      b.label_id[i] = 99u64
    }
    // Simultaneous disjoint column borrows (`&mut b.px`, `&mut b.py`, `&b.vx`)
    add_disjoint(&mut b.px, &mut b.py, &b.vx)
    // Tuple of simultaneous disjoint column borrows inside inner lexical scope
    if true {
      let (px_ref, py_ref) = (&mut b.px, &mut b.py)
      px_ref[0usize] = px_ref[0usize] + 10.0f32
      py_ref[0usize] = py_ref[0usize] + 20.0f32
    }
    // Parallel `par for` & `par reduce` over native `soa table`
    step(&mut b, 0.5f32)
    let total = par reduce(+, 0.0) for i in 0..b.len {
      b.px[i] as f64
    }
    print_f64(total)
    print_i64((b.tag[10usize] + b.label_id[10usize]) as i64)
  }
  0i32
}
"#;

    let (ir, stdout, linked_libs) =
        compile_and_run_phase(src, false, "test_soa_positive");

    // 1. Verify separate 128B-aligned hot & cold slabs + `ptr noalias align 128` + `!alias.scope`
    assert!(
        ir.contains("%soa.Bodies = type { i64, ptr, ptr, ptr, ptr, ptr }"),
        "expected %soa.Bodies struct type in IR"
    );
    let slab_allocs = ir
        .matches("@phase_region_alloc(ptr")
        .filter(|_| true)
        .count();
    assert!(
        slab_allocs >= 2,
        "expected separate hot and @cold 128B slabs, found {slab_allocs}"
    );
    assert!(
        ir.contains("ptr noalias align 128 %cap_0_c0"),
        "expected `ptr noalias align 128` on par worker column params"
    );
    assert!(
        ir.contains("!alias.scope") && ir.contains("!noalias"),
        "expected LLVM !alias.scope / !noalias metadata on column accesses"
    );

    // 2. Optimize IR with clang -O3 and prove ZERO `vector.memcheck` blocks!
    let tmp = tempfile::tempdir().expect("tempdir");
    let unopt_ll = tmp.path().join("soa_unopt.ll");
    let opt_ll = tmp.path().join("soa_opt.ll");
    std::fs::write(&unopt_ll, &ir).expect("write unopt ll");
    let opt_out = Command::new("clang")
        .args(["-x", "ir", "-O3", "-mcpu=native", "-Wno-override-module", "-S", "-emit-llvm"])
        .arg(&unopt_ll)
        .arg("-o")
        .arg(&opt_ll)
        .output()
        .expect("clang opt");
    assert!(opt_out.status.success(), "clang opt failed");
    let opt_ir = std::fs::read_to_string(&opt_ll).expect("read opt ll");
    assert_eq!(
        opt_ir.matches("vector.memcheck").count(),
        0,
        "expected ZERO vector.memcheck blocks in optimized soa table IR"
    );

    // 3. Pure-CPU binary must NEVER link Metal or Foundation!
    assert!(
        !linked_libs.iter().any(|l| l.contains("Metal") || l.contains("Foundation")),
        "pure-CPU soa table binary must not link Metal/Foundation: {linked_libs:?}"
    );

    // 4. Verify numerical output:
    // px[i] = i + 2 (add_disjoint) + 1 (step: 2*0.5) = i + 3, plus +10 at i=0
    // sum_{i=0..2047} (i + 3) + 10 = 2048*2047/2 + 2048*3 + 10 = 2096128 + 6144 + 10 = 2102282
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2, "unexpected stdout: {stdout}");
    let total: f64 = lines[0].trim().parse().expect("parse total");
    let cold_val: i64 = lines[1].trim().parse().expect("parse cold_val");
    assert!((total - 2_102_282.0).abs() < 1e-3, "wrong total: {total}");
    assert_eq!(cold_val, 169, "wrong @cold value: {cold_val}");

    // 5. Verify ASan + UBSan clean!
    let (_ir_san, stdout_san, _) =
        compile_and_run_phase(src, true, "test_soa_positive_san");
    assert_eq!(stdout_san, stdout);
}

#[test]
fn soa_table_negative_compile_time_checks() {
    let check_err = |src: &str, expected_code: &str| {
        let toks = tokenize(0, src).expect("lex");
        let prog = parse_program(&toks).expect("parse");
        let err = check_program(&prog).expect_err("expected HIR error");
        let codes: Vec<String> = err.iter().map(|d| d.code.clone()).collect();
        assert!(
            codes.iter().any(|c| c == expected_code),
            "expected error `{expected_code}`, got {codes:?} for:\n{src}"
        );
    };

    // 1. Aliased double mutable borrow of SAME column in tuple
    check_err(
        r#"
soa table T { px: f32, py: f32 }
fn main() -> i32 {
  region r {
    let mut t = T::new(8usize) in r
    let _p = (&mut t.px, &mut t.px)
  }
  0i32
}
"#,
        "E_BORROW_ALIAS",
    );

    // 2. Aliased double mutable borrow of SAME column in call arguments
    check_err(
        r#"
soa table T { px: f32, py: f32 }
fn takes_two(a: &mut [f32], b: &mut [f32]) {}
fn main() -> i32 {
  region r {
    let mut t = T::new(8usize) in r
    takes_two(&mut t.px, &mut t.px)
  }
  0i32
}
"#,
        "E_BORROW_ALIAS",
    );

    // 3. Shared + mutable borrow of SAME column in call arguments
    check_err(
        r#"
soa table T { px: f32, py: f32 }
fn takes_mix(a: &[f32], b: &mut [f32]) {}
fn main() -> i32 {
  region r {
    let mut t = T::new(8usize) in r
    takes_mix(&t.px, &mut t.px)
  }
  0i32
}
"#,
        "E_BORROW_ALIAS",
    );

    // 3b. Holding a column borrow while mutably borrowing the whole table -> E_BORROW_ALIAS
    check_err(
        r#"
soa table T { px: f32, py: f32 }
fn touch_all(t: &mut T) {}
fn main() -> i32 {
  region r {
    let mut t = T::new(8usize) in r
    let px = &mut t.px
    touch_all(&mut t)
    px[0usize] = 1.0f32
  }
  0i32
}
"#,
        "E_BORROW_ALIAS",
    );

    // 4. Nonexistent column -> E_UNKNOWN_FIELD
    check_err(
        r#"
soa table T { px: f32, @cold id: u64 }
fn main() -> i32 {
  region r {
    let t = T::new(8usize) in r
    let _x = t.does_not_exist[0usize]
  }
  0i32
}
"#,
        "E_UNKNOWN_FIELD",
    );

    // 5. Attempting to mutate `.len` -> rejected
    let len_mut_src = r#"
soa table T { px: f32 }
fn main() -> i32 {
  region r {
    let mut t = T::new(8usize) in r
    t.len = 16usize
  }
  0i32
}
"#;
    let toks = tokenize(0, len_mut_src).expect("lex");
    let prog = parse_program(&toks).expect("parse");
    assert!(
        check_program(&prog).is_err(),
        "mutating soa table `.len` must be rejected"
    );

    // 6. Region escape -> E_REGION_ESCAPE
    check_err(
        r#"
soa table T { px: f32 }
fn bad() -> T {
  region r {
    let t = T::new(8usize) in r
    return t
  }
}
fn main() -> i32 { 0i32 }
"#,
        "E_REGION_ESCAPE",
    );

    // 7. Unknown locality tag `@warm` -> E_PARSE_SOA_LOCALITY
    let bad_tag_src = "soa table T { @warm px: f32 }\nfn main() -> i32 { 0i32 }\n";
    let toks = tokenize(0, bad_tag_src).expect("lex");
    let perr = parse_program(&toks).expect_err("expected parse error for @warm");
    assert!(
        perr.iter().any(|d| d.code == "E_PARSE_SOA_LOCALITY"),
        "expected E_PARSE_SOA_LOCALITY, got {perr:?}"
    );

    // 8. Non-POD / reference / drop-requiring column types in `soa table` -> E_SOA_COLUMN_TYPE
    check_err(
        "soa table BadRef { r: &f32 }\nfn main() -> i32 { 0i32 }\n",
        "E_SOA_COLUMN_TYPE",
    );
    check_err(
        "soa table BadDrop { w: tensor<f32>[4] }\nfn main() -> i32 { 0i32 }\n",
        "E_SOA_COLUMN_TYPE",
    );

    // 9. Reading a column directly while `&mut t.px` is active -> E_BORROW_ALIAS
    check_err(
        r#"
soa table T { px: f32, py: f32 }
fn main() -> i32 {
  region r {
    let mut t = T::new(8usize) in r
    let a = &mut t.px
    let x = t.px[0usize]
    a[0usize] = x + 1.0f32
  }
  0i32
}
"#,
        "E_BORROW_ALIAS",
    );

    // 10. Mutating through a slice borrow while an element borrow is active -> E_BORROW_ALIAS
    check_err(
        r#"
soa table T { px: f32 }
fn main() -> i32 {
  region r {
    let mut t = T::new(8usize) in r
    let a = &mut t.px
    let b = &a[0usize]
    a[0usize] = 1.0f32
    print_f64(*b as f64)
  }
  0i32
}
"#,
        "E_BORROW_ALIAS",
    );

    // 11. Data race in `par for` via helper reading whole `&T` while mutating `t.px` -> E_PAR_ALIAS
    check_err(
        r#"
soa table T { px: f32, py: f32 }
fn read_neighbor(t: &T, i: usize) -> f32 {
  if i + 1usize < t.len { t.px[i + 1usize] } else { 0.0f32 }
}
fn race(t: &mut T) {
  par for i in 0..t.len {
    t.px[i] = read_neighbor(t, i)
  }
}
fn main() -> i32 { 0i32 }
"#,
        "E_PAR_ALIAS",
    );

    // 12. Overlapping reborrows through local `&mut T` variable -> E_BORROW_ALIAS
    check_err(
        r#"
soa table T { px: f32, py: f32 }
fn main() -> i32 {
  region r {
    let mut t = T::new(8usize) in r
    let r1 = &mut t
    let a = &mut r1.px
    let b = &mut r1.px
    a[0usize] = 1.0f32
    b[0usize] = 2.0f32
  }
  0i32
}
"#,
        "E_BORROW_ALIAS",
    );
}

#[test]
fn bitnet_pure_cpu_zero_metal_link_and_exact_parity() {
    let src = r#"
fn run_cpu_tensors(m: usize, k: usize) {
  let w_t2 = tensor<t2>[m, k](42u64)
  let w_b1 = tensor<b1>[m, k](77u64)
  let mut xm = tensor<f32>[k, 3usize]()
  let xm_sl = xm.as_flat_mut()
  for i in 0usize..xm_sl.len {
    xm_sl[i] = (prng_f64(11u64, i as u64) * 2.0 - 1.0) as f32
  }
  let y_mm_t2 = w_t2 @ xm
  let y_mm_b1 = w_b1 @ xm
  print_i64(y_mm_t2.rows() as i64)
  print_i64(y_mm_b1.cols() as i64)

  region r {
    let mut x = alloc<f32>(k) in r
    let mut y_ref = alloc<f32>(m) in r
    let mut y_sme = alloc<f32>(m) in r
    for i in 0usize..k {
      x[i] = (prng_f64(55u64, i as u64) * 2.0 - 1.0) as f32
    }
    bitnet_ref_gemv_t2(&w_t2, x, y_ref, 0.25f32)
    bitnet_gemv_t2_cpu(&w_t2, x, y_sme, 0.25f32)
    let mut max_t2: f64 = 0.0
    for i in 0usize..m {
      let mut d = y_ref[i] as f64 - y_sme[i] as f64
      if d < 0.0 { d = -d }
      if d > max_t2 { max_t2 = d }
    }
    bitnet_ref_gemv_b1(&w_b1, x, y_ref, 0.25f32)
    bitnet_gemv_b1_cpu(&w_b1, x, y_sme, 0.25f32)
    let mut max_b1: f64 = 0.0
    for i in 0usize..m {
      let mut d = y_ref[i] as f64 - y_sme[i] as f64
      if d < 0.0 { d = -d }
      if d > max_b1 { max_b1 = d }
    }
    print_f64(max_t2)
    print_f64(max_b1)
  }
}

fn main() -> i32 {
  run_cpu_tensors(129usize, 127usize)
  // All tensors dropped on function exit -> deterministic 0 live allocs & bytes!
  print_i64(bitnet_live_allocs())
  print_i64(bitnet_live_bytes())
  0i32
}
"#;

    let (ir, stdout, linked_libs) =
        compile_and_run_phase(src, false, "test_bitnet_cpu_only");
    assert!(
        ir.contains("@phase_bitnet_cpu_"),
        "expected @phase_bitnet_cpu_ symbols in IR"
    );
    assert!(
        !ir.contains("@phase_bitnet_gpu_") && !ir.contains("@phase_metal_"),
        "pure-CPU BitNet IR must NOT reference GPU or Metal symbols"
    );
    assert!(
        !linked_libs.iter().any(|l| l.contains("Metal") || l.contains("Foundation")),
        "pure-CPU BitNet binary must NOT link Metal or Foundation: {linked_libs:?}"
    );
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 6, "unexpected stdout: {stdout}");
    assert_eq!(lines[0].trim(), "129");
    assert_eq!(lines[1].trim(), "3");
    assert_eq!(lines[2].trim().parse::<f64>().unwrap(), 0.0);
    assert_eq!(lines[3].trim().parse::<f64>().unwrap(), 0.0);
    assert_eq!(lines[4].trim(), "0", "live_allocs must be 0 after RAII drop");
    assert_eq!(lines[5].trim(), "0", "live_bytes must be 0 after RAII drop");

    // Also verify ASan + UBSan clean!
    let (_ir_san, stdout_san, _) =
        compile_and_run_phase(src, true, "test_bitnet_cpu_only_san");
    assert_eq!(stdout_san, stdout);
}

#[test]
fn bitnet_gpu_metal4_e2e_and_asan_clean() {
    let src = r#"
#gpu
fn mm_t2_gpu(w: &tensor<t2>[64, 96], x: &tensor<f32>[96, 2]) -> tensor<f32>[64, 2] {
  w @ x
}

fn mm_t2_cpu(w: &tensor<t2>[64, 96], x: &tensor<f32>[96, 2]) -> tensor<f32>[64, 2] {
  w @ x
}

fn main() -> i32 {
  {
    let w = tensor<t2>[64usize, 96usize](123u64)
    let mut x = tensor<f32>[96usize, 2usize]()
    let xs = x.as_flat_mut()
    for i in 0usize..xs.len {
      xs[i] = (prng_f64(7u64, i as u64) * 2.0 - 1.0) as f32
    }
    let yc = mm_t2_cpu(&w, &x)
    let yg = mm_t2_gpu(&w, &x)
    let mut mx: f64 = 0.0
    let ycs = yc.as_flat()
    let ygs = yg.as_flat()
    for i in 0usize..ycs.len {
      let mut d = ycs[i] as f64 - ygs[i] as f64
      if d < 0.0 { d = -d }
      if d > mx { mx = d }
    }
    if mx > 0.00001 {
      return 1i32
    }
  }

  let llm = bitnet_llm_init(2usize, 256usize, 4usize, 1usize, 64usize, 512usize, 2048usize, 64usize, 96usize, 2026u64)
  if llm == 0u64 {
    return 2i32
  }
  let p0 = bitnet_vocab_encode("phase")
  region r {
    let mut metrics = alloc<f64>(8usize) in r
    let verr = bitnet_llm_verify_numerics(llm, p0, 65usize, metrics)
    if verr != 0i64 {
      bitnet_llm_free(llm)
      return 3i32
    }
    let mut t160 = alloc<u32>(16usize) in r
    bitnet_llm_reset_kv(llm)
    let mut cur = p0
    for s in 0usize..16usize {
      cur = bitnet_decode_step(llm, cur, 65usize + s, 0u32)
      t160[s] = cur
    }
    bitnet_llm_reset_kv(llm)
    cur = p0
    for s in 0usize..16usize {
      cur = bitnet_decode_step(llm, cur, 65usize + s, 1u32)
      if cur != t160[s] {
        bitnet_llm_free(llm)
        return 4i32
      }
    }
    bitnet_llm_reset_kv(llm)
    cur = p0
    for s in 0usize..16usize {
      cur = bitnet_decode_step(llm, cur, 65usize + s, 3u32)
      if cur != t160[s] {
        bitnet_llm_free(llm)
        return 5i32
      }
    }
  }
  bitnet_llm_free(llm)

  print_i64(bitnet_live_allocs())
  print_i64(bitnet_live_bytes())
  0i32
}
"#;

    let (ir, stdout, linked_libs) =
        compile_and_run_phase(src, false, "test_bitnet_gpu_e2e");
    assert!(ir.contains("@phase_bitnet_gpu_"));
    assert!(
        linked_libs.iter().any(|l| l.contains("Metal")),
        "GPU BitNet binary must link Metal: {linked_libs:?}"
    );
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines, vec!["0", "0"], "expected zero live allocs/bytes");

    // Also run under ASan + UBSan!
    let (_ir_san, stdout_san, _) =
        compile_and_run_phase(src, true, "test_bitnet_gpu_e2e_san");
    assert_eq!(stdout_san, stdout);
}

#[test]
fn v2_2_adversarial_soa_par_ref_in_region_wasm_and_bitnet_bounds_traps() {
    // 1. Disjoint reborrows via `let r1 = &mut t`, `par for` & `par reduce` calling helper(t: &T, i),
    //    `fn make(n) in r -> T`, edge tables (len=0, only-cold, only-hot, empty), struct column
    let pos_src = r#"
struct Vec2 { x: f32, y: f32 }
soa table T { px: f32, py: f32, pos: Vec2, @cold id: u64 }
soa table OnlyCold { @cold tag: u64 }
soa table Empty {}

fn helper_read(t: &T, i: usize) -> f32 {
  t.px[i] + t.pos[i].x
}

fn run_par_ref(t: &T, out: &mut [f32]) {
  par for i in 0..t.len {
    out[i] = helper_read(t, i)
  }
}

fn sum_par_ref(t: &T) -> f64 {
  par reduce(+, 0.0) for i in 0..t.len {
    helper_read(t, i) as f64
  }
}

fn make_t(n: usize) in r -> T {
  let mut t = T::new(n) in r
  t.px[0usize] = 10.0f32
  t.pos[0usize] = Vec2(5.0f32, 2.0f32)
  t.id[0usize] = 77u64
  t
}

fn main() -> i32 {
  region r {
    let mut t = make_t(8usize) in r
    if true {
      let r1 = &mut t
      let (a, b) = (&mut r1.px, &mut r1.py)
      a[1usize] = 3.0f32
      b[1usize] = 4.0f32
    }
    let mut out = alloc<f32>(8usize) in r
    run_par_ref(&t, out)
    let s = sum_par_ref(&t)
    let oc = OnlyCold::new(0usize) in r
    let em = Empty::new(3usize) in r
    print_f64(out[0usize] as f64)
    print_f64(s)
    print_i64((t.id[0usize] + oc.len + em.len) as i64)
  }
  0i32
}
"#;
    let (_ir, stdout, _) = compile_and_run_phase(pos_src, false, "test_v22_adv_pos");
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines, vec!["15", "18", "80"], "unexpected output: {stdout}");
    let (_ir_san, stdout_san, _) = compile_and_run_phase(pos_src, true, "test_v22_adv_pos_san");
    assert_eq!(stdout_san, stdout);

    // 2. Wasm32 target emits valid target-width `@llvm.memset.p0.i32` object
    let wasm_src = r#"
soa table W { px: f32, @cold id: u64 }
fn main() -> i32 {
  region r {
    let mut w = W::new(4usize) in r
    w.px[0usize] = 1.0f32
    w.id[0usize] = 7u64
  }
  0i32
}
"#;
    let toks = tokenize(0, wasm_src).expect("lex");
    let prog = parse_program(&toks).expect("parse");
    let hir = check_program(&prog).expect("hir");
    let wasm_ir = emit_llvm_ir(&prog, &hir, Target::Wasm32, "wasm_soa.ph").expect("emit wasm ir");
    assert!(
        wasm_ir.contains("@llvm.memset.p0.i32"),
        "Wasm32 soa table must emit i32 memset"
    );
    let tmp = tempfile::tempdir().expect("tempdir");
    let wasm_obj = tmp.path().join("wasm_soa.o");
    let wasm_opts = CompileOptions {
        target: Target::Wasm32,
        opt_level: 2,
        sanitize: false,
        emit_obj: true,
        runtime_c_path: None,
        extra_c_sources: Vec::new(),
    };
    compile_to_executable(&wasm_ir, &wasm_opts, &wasm_obj).expect("wasm32 compile_to_object");

    // 3. Runtime trap checks: negative signed length, bitnet gemv OOB slice, flash_gqa OOB slice
    let trap_cases = [
        (
            "neg_len",
            r#"
soa table Empty {}
fn main() -> i32 {
  region r {
    let n: i64 = -5i64
    let _e = Empty::new(n) in r
  }
  0i32
}
"#,
            "soa table length cannot be negative",
        ),
        (
            "bitnet_gemv_oob",
            r#"
fn main() -> i32 {
  let w = tensor<t2>[64usize, 64usize](1u64)
  region r {
    let x = alloc<f32>(4usize) in r
    let mut y = alloc<f32>(4usize) in r
    bitnet_gemv_t2_cpu(&w, x, y, 1.0f32)
  }
  0i32
}
"#,
            "bitnet gemv x/y slice shorter than weight dimensions",
        ),
        (
            "flash_gqa_oob",
            r#"
fn main() -> i32 {
  region r {
    let q = alloc<f32>(4usize) in r
    let k = alloc<f32>(4usize) in r
    let v = alloc<f32>(4usize) in r
    let mut o = alloc<f32>(4usize) in r
    let _rc = flash_gqa_decode_cpu(q, k, v, o, 4usize, 1usize, 64usize, 16usize, 16usize, 0usize)
  }
  0i32
}
"#,
            "flash_gqa_decode slice shorter than required dimensions",
        ),
    ];

    for (name, src, expected_msg) in trap_cases {
        let toks = tokenize(0, src).expect("lex");
        let prog = parse_program(&toks).expect("parse");
        let hir = check_program(&prog).expect("hir");
        let ir = emit_llvm_ir(&prog, &hir, Target::NativeArm64, &format!("{name}.ph"))
            .expect("emit ir");
        let bin = tmp.path().join(name);
        let opts = CompileOptions {
            target: Target::NativeArm64,
            opt_level: 1,
            sanitize: true,
            emit_obj: false,
            runtime_c_path: None,
            extra_c_sources: Vec::new(),
        };
        compile_to_executable(&ir, &opts, &bin).expect("compile trap test");
        let run = Command::new(&bin)
            .env("ASAN_OPTIONS", "symbolize=0")
            .output()
            .expect("run trap test");
        assert!(!run.status.success(), "{name} must trap, not succeed");
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(
            stderr.contains(expected_msg),
            "{name} expected trap `{expected_msg}`, got:\n{stderr}"
        );
        assert!(
            !stderr.contains("AddressSanitizer"),
            "{name} must trap cleanly BEFORE ASan memory corruption:\n{stderr}"
        );
    }

    // 4. V2.2 BitNet & FlashGQA strict element-type & mutability HIR compile-time rejections + negative-dim trap
    let bad_hir_cases = [
        // bitnet_pack_t2 expects &[i8], NOT &[f32]
        r#"
fn main() -> i32 {
  region r {
    let x = alloc<f32>(16usize) in r
    let _w = bitnet_pack_t2(x, 4usize, 4usize)
  }
  0i32
}
"#,
        // bitnet_gemv_t2_cpu expects &tensor<t2>, NOT &tensor<b1>
        r#"
fn main() -> i32 {
  let wb = tensor<b1>[16usize, 16usize](1u64)
  region r {
    let x = alloc<f32>(16usize) in r
    let mut y = alloc<f32>(16usize) in r
    bitnet_gemv_t2_cpu(&wb, x, y, 1.0f32)
  }
  0i32
}
"#,
        // bitnet_gemv_t2_cpu output y must be mutable (&mut [f32]), NOT immutable &[f32]
        r#"
fn bad_imm_y(w: &tensor<t2>[16, 16], x: &[f32], y: &[f32]) {
  bitnet_gemv_t2_cpu(w, x, y, 1.0f32)
}
fn main() -> i32 { 0i32 }
"#,
        // flash_gqa_decode_cpu expects &[f32] for q, NOT &[i32]
        r#"
fn main() -> i32 {
  region r {
    let q = alloc<i32>(64usize) in r
    let k = alloc<f32>(64usize) in r
    let v = alloc<f32>(64usize) in r
    let mut o = alloc<f32>(64usize) in r
    let _rc = flash_gqa_decode_cpu(q, k, v, o, 1usize, 1usize, 64usize, 1usize, 1usize, 0usize)
  }
  0i32
}
"#,
        // flash_gqa_decode_cpu output must be mutable
        r#"
fn bad_imm_out(q: &[f32], k: &[f32], v: &[f32], o: &[f32]) {
  let _rc = flash_gqa_decode_cpu(q, k, v, o, 1usize, 1usize, 64usize, 1usize, 1usize, 0usize)
}
fn main() -> i32 { 0i32 }
"#,
        // bitnet_llm_verify_numerics expects &mut [f64], NOT &mut [f32]
        r#"
fn main() -> i32 {
  region r {
    let mut m = alloc<f32>(8usize) in r
    let _rc = bitnet_llm_verify_numerics(0u64, 0u32, 1usize, m)
  }
  0i32
}
"#,
    ];
    for bad_src in bad_hir_cases {
        let toks = tokenize(0, bad_src).expect("lex");
        let prog = parse_program(&toks).expect("parse");
        let errs = check_program(&prog).expect_err("expected E_TYPE_MISMATCH on bad BitNet call");
        assert!(
            errs.iter().any(|d| d.code == "E_TYPE_MISMATCH"),
            "expected E_TYPE_MISMATCH, got {errs:?} for:\n{bad_src}"
        );
    }

    // Negative rows runtime trap on bitnet_pack_t2
    let neg_pack_src = r#"
fn main() -> i32 {
  region r {
    let s = alloc<i8>(16usize) in r
    let neg: i64 = -4i64
    let _w = bitnet_pack_t2(s, neg, 4usize)
  }
  0i32
}
"#;
    let toks = tokenize(0, neg_pack_src).expect("lex");
    let prog = parse_program(&toks).expect("parse");
    let hir = check_program(&prog).expect("hir");
    let ir = emit_llvm_ir(&prog, &hir, Target::NativeArm64, "neg_pack.ph").expect("emit ir");
    let bin = tmp.path().join("neg_pack");
    let opts = CompileOptions {
        target: Target::NativeArm64,
        opt_level: 1,
        sanitize: true,
        emit_obj: false,
        runtime_c_path: None,
        extra_c_sources: Vec::new(),
    };
    compile_to_executable(&ir, &opts, &bin).expect("compile neg_pack");
    let run = Command::new(&bin)
        .env("ASAN_OPTIONS", "symbolize=0")
        .output()
        .expect("run neg_pack");
    assert!(!run.status.success(), "neg_pack must trap");
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        stderr.contains("bitnet pack rows cannot be negative") && !stderr.contains("AddressSanitizer"),
        "expected clean negative-rows trap, got:\n{stderr}"
    );

    // Regression: `bitnet_vocab_encode(&str)` (reference to `str`) must compile & execute cleanly
    // matching `phase-hir::check_v23_str` (previously crashed LLVM IR on `extractvalue` of `ptr`!)
    let str_ref_src = r#"
fn enc_ref(s: &str) -> u32 {
  bitnet_vocab_encode(s)
}
fn main() -> i32 {
  let w: str = "phase"
  let id1: u32 = bitnet_vocab_encode(w)
  let id2: u32 = enc_ref(&w)
  if id1 != id2 {
    return 1i32
  }
  print_i64(id2 as i64)
  0i32
}
"#;
    let (_ir_sr, out_sr, _) = compile_and_run_phase(str_ref_src, true, "test_bitnet_vocab_str_ref");
    assert!(
        out_sr.trim().parse::<u32>().is_ok(),
        "expected numeric vocab id from bitnet_vocab_encode(&str), got: {out_sr}"
    );
}
