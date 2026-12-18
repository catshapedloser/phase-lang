mod emit;
mod types;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use phase_ast::Program;
use phase_egraph::{HardwareCostModel, optimize_hir};
use phase_hir::TypedHir;
use phase_par::analyze_parallel;
use thiserror::Error;

pub use types::Target;

#[derive(Debug, Error)]
pub enum CodegenError {
    #[error("unsupported construct in Stage 2 codegen: {0}")]
    Unsupported(String),
    #[error("undefined symbol in codegen: {0}")]
    Undefined(String),
    #[error("internal codegen error: {0}")]
    Internal(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("clang invocation failed: {0}")]
    ClangFailed(String),
    #[error("LLVM IR validation failed: {0}")]
    InvalidIr(String),
}

#[derive(Debug, Clone)]
pub struct CompileOptions {
    pub target: Target,
    pub opt_level: u8,
    pub sanitize: bool,
    pub emit_obj: bool,
    pub extra_c_sources: Vec<PathBuf>,
    pub runtime_c_path: Option<PathBuf>,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            target: Target::NativeArm64,
            opt_level: 2,
            sanitize: false,
            emit_obj: false,
            extra_c_sources: Vec::new(),
            runtime_c_path: None,
        }
    }
}

pub fn emit_llvm_ir(
    prog: &Program,
    hir: &TypedHir,
    target: Target,
    source_name: &str,
) -> Result<String, CodegenError> {
    emit_llvm_ir_with_options(prog, hir, target, source_name, false, 2)
}

pub fn emit_llvm_ir_with_sanitize(
    prog: &Program,
    hir: &TypedHir,
    target: Target,
    source_name: &str,
    sanitize: bool,
) -> Result<String, CodegenError> {
    emit_llvm_ir_with_options(prog, hir, target, source_name, sanitize, if sanitize { 1 } else { 2 })
}

pub fn emit_llvm_ir_with_options(
    prog: &Program,
    hir: &TypedHir,
    target: Target,
    source_name: &str,
    sanitize: bool,
    opt_level: u8,
) -> Result<String, CodegenError> {
    emit_llvm_ir_with_dylib(prog, hir, target, source_name, sanitize, opt_level, false)
}

pub fn emit_llvm_ir_with_dylib(
    prog: &Program,
    hir: &TypedHir,
    target: Target,
    source_name: &str,
    sanitize: bool,
    opt_level: u8,
    dylib: bool,
) -> Result<String, CodegenError> {
    emit_llvm_ir_with_egraph_toggle(prog, hir, target, source_name, sanitize, opt_level, dylib, true)
}

pub fn emit_llvm_ir_with_egraph_toggle(
    prog: &Program,
    hir: &TypedHir,
    target: Target,
    source_name: &str,
    sanitize: bool,
    opt_level: u8,
    dylib: bool,
    enable_egraph: bool,
) -> Result<String, CodegenError> {
    if opt_level >= 2 && enable_egraph {
        let cost_model = HardwareCostModel::m5_pro();
        let mut hir_opt = hir.clone();
        let egraph_report = optimize_hir(prog, &mut hir_opt, &cost_model);
        let par_plan = analyze_parallel(prog, &hir_opt, &egraph_report.plan, &cost_model);
        emit::emit_module_with_plans_dylib(
            prog,
            &hir_opt,
            target,
            source_name,
            sanitize,
            opt_level,
            Some(egraph_report.plan),
            Some(par_plan),
            dylib,
        )
    } else if opt_level >= 2 {
        let cost_model = HardwareCostModel::m5_pro();
        let empty_plan = phase_egraph::OptimizationPlan::default();
        let par_plan = analyze_parallel(prog, hir, &empty_plan, &cost_model);
        emit::emit_module_with_plans_dylib(
            prog,
            hir,
            target,
            source_name,
            sanitize,
            opt_level,
            None,
            Some(par_plan),
            dylib,
        )
    } else {
        emit::emit_module_with_plans_dylib(
            prog,
            hir,
            target,
            source_name,
            sanitize,
            opt_level,
            None,
            None,
            dylib,
        )
    }
}

fn apply_sanitize_attr(ll_ir: &str, sanitize: bool) -> String {
    if !sanitize {
        return ll_ir.to_string();
    }
    if ll_ir.contains("attributes #0 = { nounwind sanitize_address }") {
        ll_ir.to_string()
    } else if ll_ir.contains("attributes #0 = { nounwind }") {
        ll_ir.replace(
            "attributes #0 = { nounwind }",
            "attributes #0 = { nounwind sanitize_address }",
        )
    } else {
        ll_ir.to_string()
    }
}

pub fn locate_runtime_c(explicit: Option<&Path>) -> Result<PathBuf, CodegenError> {
    if let Some(p) = explicit {
        if p.exists() {
            return Ok(p.to_path_buf());
        }
        return Err(CodegenError::InvalidIr(format!(
            "runtime C file not found: {}",
            p.display()
        )));
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        PathBuf::from("runtime/phase_rt.c"),
        manifest_dir.join("../../runtime/phase_rt.c"),
    ];
    for c in candidates {
        if c.exists() {
            return Ok(c);
        }
    }
    Err(CodegenError::InvalidIr(
        "could not locate runtime/phase_rt.c".to_string(),
    ))
}

fn locate_runtime_sibling(rt_c: &Path, filename: &str) -> Result<PathBuf, CodegenError> {
    if let Some(parent) = rt_c.parent() {
        let p = parent.join(filename);
        if p.exists() {
            return Ok(p);
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        PathBuf::from("runtime").join(filename),
        manifest_dir.join("../../runtime").join(filename),
    ];
    for c in candidates {
        if c.exists() {
            return Ok(c);
        }
    }
    Err(CodegenError::InvalidIr(format!(
        "could not locate runtime/{filename}"
    )))
}

fn clang_resource_libclang_rt() -> Option<PathBuf> {
    let out = Command::new("clang").arg("--print-resource-dir").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let res_dir = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let candidate = PathBuf::from(res_dir)
        .join("lib")
        .join("darwin")
        .join("libclang_rt.osx.a");
    if candidate.exists() {
        Some(candidate)
    } else {
        None
    }
}

pub fn verify_nvptx64_ir(ll_ir: &str) -> Result<(), CodegenError> {
    if !ll_ir.contains("target triple = \"nvptx64-nvidia-cuda\"") {
        return Err(CodegenError::InvalidIr(
            "missing nvptx64-nvidia-cuda target triple".to_string(),
        ));
    }
    if !ll_ir.contains("target datalayout = \"e-i64:64-i128:128-v16:16-v32:32-n16:32:64\"") {
        return Err(CodegenError::InvalidIr(
            "missing nvptx64 target datalayout".to_string(),
        ));
    }
    if !ll_ir.contains("define ") {
        return Err(CodegenError::InvalidIr(
            "nvptx64 IR module contains no function definitions".to_string(),
        ));
    }
    let host_symbols = [
        "@phase_region_",
        "@phase_qreg_",
        "@phase_print_",
        "@phase_trap",
        "@phase_now_ns",
        "@phase_splitmix64",
        "@phase_prng_f64",
        "@calloc",
        "@free",
    ];
    for sym in host_symbols {
        if ll_ir.contains(sym) {
            return Err(CodegenError::InvalidIr(format!(
                "nvptx64 device IR must not reference host symbol `{sym}`"
            )));
        }
    }
    // Basic structural check: balanced braces and defined function closures
    let open_braces = ll_ir.bytes().filter(|&b| b == b'{').count();
    let close_braces = ll_ir.bytes().filter(|&b| b == b'}').count();
    if open_braces != close_braces || open_braces == 0 {
        return Err(CodegenError::InvalidIr(format!(
            "unbalanced braces in nvptx64 IR ({open_braces} vs {close_braces})"
        )));
    }
    Ok(())
}

pub fn compile_to_object(
    ll_ir: &str,
    target: Target,
    out_obj: &Path,
    opt_level: u8,
    sanitize: bool,
) -> Result<(), CodegenError> {
    if target == Target::Nvptx64 {
        verify_nvptx64_ir(ll_ir)?;
        return Err(CodegenError::Unsupported(
            "nvptx64-nvidia-cuda machine object emission is unsupported on Apple Clang; emit .ll IR instead".to_string(),
        ));
    }
    let tmp = tempfile::tempdir()?;
    let ll_path = tmp.path().join("module.ll");
    let final_ir = apply_sanitize_attr(ll_ir, sanitize);
    fs::write(&ll_path, final_ir)?;

    let mut cmd = Command::new("clang");
    cmd.arg("-x")
        .arg("ir")
        .arg(&ll_path)
        .arg("-c")
        .arg("-Wno-override-module")
        .arg(format!("--target={}", target.triple()));

    if sanitize {
        let san_opt = opt_level.min(1);
        cmd.arg(format!("-O{san_opt}")).arg("-g").arg("-fsanitize=address,undefined");
    } else {
        let opt = opt_level.min(3);
        cmd.arg(format!("-O{opt}"));
        if target == Target::NativeArm64 && opt >= 2 {
            cmd.arg(if cfg!(target_arch = "aarch64") { "-mcpu=native" } else { "-march=native" });
        }
    }

    if let Some(parent) = out_obj.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    cmd.arg("-o").arg(out_obj);

    let output = cmd.output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(CodegenError::ClangFailed(stderr.trim().to_string()));
    }
    Ok(())
}

pub fn compile_to_executable(
    ll_ir: &str,
    opts: &CompileOptions,
    out_path: &Path,
) -> Result<(), CodegenError> {
    compile_native_artifact(ll_ir, opts, out_path, false)
}

pub fn compile_to_dylib(
    ll_ir: &str,
    opts: &CompileOptions,
    out_path: &Path,
) -> Result<(), CodegenError> {
    if opts.emit_obj || opts.target != Target::NativeArm64 {
        return Err(CodegenError::Unsupported(
            "`phasec build --dylib` is supported only for native arm64 builds".to_string(),
        ));
    }
    compile_native_artifact(ll_ir, opts, out_path, true)
}

fn compile_native_artifact(
    ll_ir: &str,
    opts: &CompileOptions,
    out_path: &Path,
    is_dylib: bool,
) -> Result<(), CodegenError> {
    if opts.emit_obj || opts.target != Target::NativeArm64 {
        return compile_to_object(ll_ir, opts.target, out_path, opts.opt_level, opts.sanitize);
    }

    let rt_c = locate_runtime_c(opts.runtime_c_path.as_deref())?;
    // [V23-1]: Host executables that use hot-reload export the single shared runtime to
    // dynamically loaded plugins (`-Wl,-export_dynamic`). Always include the zero-framework
    // pure-CPU runtime units (tensor, quantum, SME2, BitNet CPU, SB CPU) in hot-reload hosts so
    // any plugin calling those builtins resolves them directly from the host's single runtime
    // without linking Metal or Accelerate into CPU-only hosts.
    let host_exports_cpu_rt = !is_dylib && ll_ir.contains("@phase_hotreload_");
    let uses_tensor_rt = ll_ir.contains("@phase_tensor_")
        || ll_ir.contains("@phase_mps_")
        || ll_ir.contains("@phase_mpo_")
        || ll_ir.contains("@phase_plan_contraction")
        || host_exports_cpu_rt;
    let uses_quantum_rt = ll_ir.contains("@phase_qreg_v4_")
        || ll_ir.contains("@phase_qreg_pool_")
        || ll_ir.contains("@phase_sv_")
        || ll_ir.contains("@phase_wv_")
        || ll_ir.contains("@phase_clifford_")
        || host_exports_cpu_rt;
    let uses_sme2 = ll_ir.contains("@phase_sme2_") || uses_tensor_rt;
    let uses_bitnet_gpu = ll_ir.contains("@phase_bitnet_gpu_");
    let uses_bitnet_cpu =
        ll_ir.contains("@phase_bitnet_cpu_") || uses_bitnet_gpu || host_exports_cpu_rt;
    let uses_sb_gpu = ll_ir.contains("@phase_sb_gpu_");
    let uses_sb_cpu = ll_ir.contains("@phase_sb_cpu_") || uses_sb_gpu || host_exports_cpu_rt;
    let uses_qtt_gpu = ll_ir.contains("@phase_qtt_gpu_");
    let uses_qtt_cpu = ll_ir.contains("@phase_qtt_cpu_") || uses_qtt_gpu;
    let uses_hotreload = ll_ir.contains("@phase_hotreload_") || is_dylib;
    let uses_metal = ll_ir.contains("@phase_metal_");
    let uses_gfx_metal = ll_ir.contains("@phase_gfx_metal_");
    let needs_metal_fw =
        uses_metal || uses_bitnet_gpu || uses_sb_gpu || uses_qtt_gpu || uses_gfx_metal;
    let needs_accelerate_fw = uses_qtt_cpu;
    let needs_sme2_rt = uses_sme2 || uses_bitnet_cpu || uses_sb_cpu;
    let tensor_rt_c = if uses_tensor_rt {
        Some(locate_runtime_sibling(&rt_c, "phase_tensor_rt.c")?)
    } else {
        None
    };
    let quantum_rt_c = if uses_quantum_rt {
        Some(locate_runtime_sibling(&rt_c, "phase_quantum_rt.c")?)
    } else {
        None
    };
    let sme2_c = if uses_sme2 {
        Some(locate_runtime_sibling(&rt_c, "phase_sme2.c")?)
    } else {
        None
    };
    let bitnet_c = if uses_bitnet_cpu {
        Some(locate_runtime_sibling(&rt_c, "phase_bitnet.c")?)
    } else {
        None
    };
    let bitnet_m = if uses_bitnet_gpu {
        Some(locate_runtime_sibling(&rt_c, "phase_bitnet.m")?)
    } else {
        None
    };
    let sb_c = if uses_sb_cpu {
        Some(locate_runtime_sibling(&rt_c, "phase_sb.c")?)
    } else {
        None
    };
    let sb_m = if uses_sb_gpu {
        Some(locate_runtime_sibling(&rt_c, "phase_sb.m")?)
    } else {
        None
    };
    let qtt_c = if uses_qtt_cpu {
        Some(locate_runtime_sibling(&rt_c, "phase_qtt.c")?)
    } else {
        None
    };
    let qtt_m = if uses_qtt_gpu {
        Some(locate_runtime_sibling(&rt_c, "phase_qtt.m")?)
    } else {
        None
    };
    let hotreload_c = if uses_hotreload {
        Some(locate_runtime_sibling(&rt_c, "phase_hotreload.c")?)
    } else {
        None
    };
    let plugin_entry_c = if is_dylib {
        Some(locate_runtime_sibling(&rt_c, "phase_plugin_entry.c")?)
    } else {
        None
    };
    let metal_m = if uses_metal {
        Some(locate_runtime_sibling(&rt_c, "phase_metal_bridge.m")?)
    } else {
        None
    };
    let gfx_metal_m = if uses_gfx_metal {
        Some(locate_runtime_sibling(&rt_c, "phase_gfx_metal.m")?)
    } else {
        None
    };

    let tmp = tempfile::tempdir()?;
    let ll_path = tmp.path().join("module.ll");
    let final_ir = apply_sanitize_attr(ll_ir, opts.sanitize);
    fs::write(&ll_path, final_ir)?;

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    // [V23-1]: Plugins (`--dylib`) MUST NOT compile/link duplicate static copies of the Phase
    // runtime (which caused split-brain QTT/SB/HotReload/BitNet/MPO handle tables and separate
    // `g_live_allocs` counters between host and plugin!). Instead:
    //   - Plugins link ONLY `phase_plugin_entry.c` + their LLVM IR with `-Wl,-undefined,dynamic_lookup`
    //     so every `phase_*` runtime symbol resolves dynamically against the host's single runtime.
    //   - Host binaries that use hot-reload export their linked runtime symbols via `-Wl,-export_dynamic`.
    let mut cmd = Command::new("clang");
    if is_dylib {
        cmd.arg("-dynamiclib");
        cmd.arg("-Wl,-undefined,dynamic_lookup");
    } else if uses_hotreload {
        cmd.arg("-Wl,-export_dynamic");
    }
    if opts.sanitize {
        let san_opt = opts.opt_level.min(1);
        cmd.arg(format!("-O{san_opt}")).arg("-g").arg("-fsanitize=address,undefined");
        if is_dylib {
            // Avoid macOS dyld VA-reuse false-positive global redzone collisions across dlclose/dlopen
            cmd.arg("-mllvm").arg("-asan-globals=0");
        }
        if !is_dylib && (needs_sme2_rt || uses_quantum_rt) {
            cmd.arg(if cfg!(target_arch = "aarch64") { "-mcpu=native" } else { "-march=native" });
        }
    } else {
        let opt = opts.opt_level.min(3);
        cmd.arg(format!("-O{opt}"));
        if opt >= 2 || (!is_dylib && (needs_sme2_rt || uses_quantum_rt)) {
            cmd.arg(if cfg!(target_arch = "aarch64") { "-mcpu=native" } else { "-march=native" });
        }
    }
    cmd.arg("-Wno-override-module");
    if let Some(rt_dir) = rt_c.parent() {
        if !rt_dir.as_os_str().is_empty() {
            cmd.arg("-I").arg(rt_dir);
        }
    }
    if is_dylib {
        if let Some(ref pec) = plugin_entry_c {
            cmd.arg(pec);
        }
    } else {
        cmd.arg(&rt_c);
        if let Some(ref sc) = sme2_c {
            cmd.arg(sc);
        }
        if let Some(ref tc) = tensor_rt_c {
            cmd.arg(tc);
        }
        if let Some(ref qc) = quantum_rt_c {
            cmd.arg(qc);
        }
        if let Some(ref bc) = bitnet_c {
            cmd.arg(bc);
        }
        if let Some(ref bm) = bitnet_m {
            cmd.arg("-fobjc-arc").arg(bm);
        }
        if let Some(ref sbc) = sb_c {
            cmd.arg(sbc);
        }
        if let Some(ref sbm) = sb_m {
            cmd.arg("-fobjc-arc").arg(sbm);
        }
        if let Some(ref qtc) = qtt_c {
            cmd.arg(qtc);
        }
        if let Some(ref qtm) = qtt_m {
            cmd.arg("-fobjc-arc").arg(qtm);
        }
        if let Some(ref hrc) = hotreload_c {
            cmd.arg(hrc);
        }
        if let Some(ref mm) = metal_m {
            cmd.arg("-fobjc-arc").arg(mm);
        }
        if let Some(ref gm) = gfx_metal_m {
            cmd.arg("-fobjc-arc").arg(gm);
        }
    }

    for extra_c in &opts.extra_c_sources {
        cmd.arg(extra_c);
    }

    cmd.arg("-x")
        .arg("ir")
        .arg(&ll_path)
        .arg("-x")
        .arg("none")
        .arg("-lm");

    if is_dylib || uses_hotreload || uses_sb_cpu || uses_qtt_cpu || uses_tensor_rt {
        cmd.arg("-lpthread");
    }
    if !is_dylib && needs_accelerate_fw {
        cmd.arg("-framework").arg("Accelerate");
    }
    if !is_dylib && needs_metal_fw {
        cmd.arg("-framework")
            .arg("Metal")
            .arg("-framework")
            .arg("Foundation");
    }
    if !is_dylib && needs_sme2_rt {
        if let Some(rt_lib) = clang_resource_libclang_rt() {
            cmd.arg(rt_lib);
        }
    }
    cmd.arg("-o").arg(out_path);

    let output = cmd.output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(CodegenError::ClangFailed(stderr.trim().to_string()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use phase_hir::check_program;
    use phase_lexer::tokenize;
    use phase_parser::parse_program;

    fn compile_src(src: &str, target: Target) -> String {
        let toks = tokenize(0, src).expect("lex");
        let prog = parse_program(&toks).expect("parse");
        let hir = check_program(&prog).expect("hir");
        emit_llvm_ir(&prog, &hir, target, "test.ph").expect("codegen")
    }

    #[test]
    fn test_zero_ub_ir_rules() {
        let src = r#"
pub fn add_wrap(a: i64, b: i64) -> i64 {
    a + b - 1
}

pub fn dot(a: &[f64], b: &[f64]) -> f64
  requires a.len == b.len
{
  par reduce(+, 0.0) for i in 0..a.len {
    a[i] * b[i]
  }
}

pub fn bump(x: &mut i64) {
  *x = *x + 1
}
"#;
        let ir = compile_src(src, Target::NativeArm64);
        assert!(!ir.contains("add nsw"), "user arithmetic must not emit nsw:\n{ir}");
        assert!(!ir.contains("add nuw"), "user arithmetic must not emit nuw:\n{ir}");
        assert!(!ir.contains("sub nsw"), "user arithmetic must not emit nsw:\n{ir}");
        assert!(!ir.contains("mul nsw"), "user arithmetic must not emit nsw:\n{ir}");
        assert!(ir.contains("define void @bump(ptr noalias"));
        let dot_sig = ir
            .lines()
            .find(|l| l.starts_with("define double @dot("))
            .expect("dot def");
        assert!(!dot_sig.contains("noalias"), "shared slices must never have noalias: {dot_sig}");
        assert!(ir.contains("call void @phase_trap"));
        assert!(ir.contains("getelementptr inbounds"));
    }

    #[test]
    fn test_cross_target_ir_and_objects() {
        let src = include_str!("../../../examples/side_by_side/01_parallel_reduce/phase.ph");
        let tmp = tempfile::tempdir().unwrap();

        let x64_ir = compile_src(src, Target::X86_64);
        assert!(x64_ir.contains("target triple = \"x86_64-apple-macos11\""));
        let x64_obj = tmp.path().join("out_x64.o");
        compile_to_object(&x64_ir, Target::X86_64, &x64_obj, 2, false).expect("x64 obj");
        assert!(x64_obj.exists());

        let wasm_ir = compile_src(src, Target::Wasm32);
        assert!(wasm_ir.contains("target triple = \"wasm32-unknown-unknown\""));
        let wasm_obj = tmp.path().join("out_wasm.o");
        compile_to_object(&wasm_ir, Target::Wasm32, &wasm_obj, 2, false).expect("wasm obj");
        assert!(wasm_obj.exists());

        let nv_ir = compile_src(src, Target::Nvptx64);
        verify_nvptx64_ir(&nv_ir).expect("nvptx64 IR valid");
    }

    #[test]
    fn test_scalar_codegen_optimizations_and_safety() {
        let src = r#"
pub fn fma_step(a: f64, b: f64, c: f64) -> f64 {
  a * b + c
}

pub fn select_fill(i: usize) -> u8 {
  let m = i % 16
  if m == 0 { 10 } else if m == 5 { 58 } else { (65 + (i % 26)) as u8 }
}

pub fn dynamic_div(a: i64, b: i64) -> i64 {
  a / b
}

pub fn guarded_if(a: i64, b: i64) -> i64 {
  if b != 0 { a / b } else { 0 }
}
"#;
        let ir = compile_src(src, Target::NativeArm64);

        // 1. Standard FP contraction at O2+
        let fma_fn = ir
            .split("define double @fma_step(")
            .nth(1)
            .and_then(|s| s.split("
}
").next())
            .expect("fma_step fn");
        assert!(fma_fn.contains("fmul contract double"), "expected fmul contract:
{fma_fn}");
        assert!(fma_fn.contains("fadd contract double"), "expected fadd contract:
{fma_fn}");
        assert!(!fma_fn.contains("reassoc"), "scalar float must not emit reassoc:
{fma_fn}");

        // 2. Pure scalar if-else lowers to select, and constant non-zero div elides trap guard
        let sel_fn = ir
            .split("define i8 @select_fill(")
            .nth(1)
            .and_then(|s| s.split("
}
").next())
            .expect("select_fill fn");
        assert!(sel_fn.contains(" = select i1 "), "expected branchless select:
{sel_fn}");
        assert!(!sel_fn.contains("div_zero"), "const non-zero urem must elide div_zero guard:
{sel_fn}");
        assert!(!sel_fn.contains("bb.then_"), "pure if-else should not emit branch diamond:
{sel_fn}");

        // 3. Dynamic division MUST still emit zero + INT_MIN/-1 trap guards
        let dyn_fn = ir
            .split("define i64 @dynamic_div(")
            .nth(1)
            .and_then(|s| s.split("
}
").next())
            .expect("dynamic_div fn");
        assert!(dyn_fn.contains("div_zero"), "dynamic div must keep div_zero trap:
{dyn_fn}");
        assert!(dyn_fn.contains("div_ovf_trap"), "dynamic signed div must keep INT_MIN/-1 trap:
{dyn_fn}");

        // 4. Potentially trapping if-else MUST NOT speculate into select
        let guard_fn = ir
            .split("define i64 @guarded_if(")
            .nth(1)
            .and_then(|s| s.split("
}
").next())
            .expect("guarded_if fn");
        assert!(!guard_fn.contains(" = select i1 "), "trapping branch must not be speculated:
{guard_fn}");
        assert!(guard_fn.contains("bb.then_"), "trapping branch must keep control flow:
{guard_fn}");
    }
}
