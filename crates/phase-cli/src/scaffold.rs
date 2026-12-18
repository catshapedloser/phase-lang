use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Instant;

use phase_ast::{BaseType, ItemBody};
use phase_codegen::{CompileOptions, Target, compile_to_executable, emit_llvm_ir_with_options};
use phase_hir::check_program;
use phase_lexer::tokenize;
use phase_parser::parse_program;

pub fn cmd_new(project_dir: &Path) -> ExitCode {
    let raw_name = project_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("phase_app");
    let pkg_name: String = raw_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();

    if project_dir.exists() {
        let is_empty = fs::read_dir(project_dir)
            .map(|mut rd| rd.next().is_none())
            .unwrap_or(false);
        if !is_empty {
            eprintln!(
                "error: destination `{}` already exists and is not empty",
                project_dir.display()
            );
            return ExitCode::from(1);
        }
    }

    let src_dir = project_dir.join("src");
    let tests_dir = project_dir.join("tests");
    if let Err(e) = fs::create_dir_all(&src_dir).and_then(|_| fs::create_dir_all(&tests_dir)) {
        eprintln!("error: failed to create project directories: {e}");
        return ExitCode::from(1);
    }

    let manifest = format!(
        "[package]\nname = \"{pkg_name}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[build]\nopt_level = 2\ntarget = \"native\"\n"
    );
    let main_ph = format!(
        "// {pkg_name} — scaffolded by `phasec new`\n\npub fn compute_sum(n: i64) -> i64\n  requires n >= 0\n{{\n  let mut acc: i64 = 0\n  for i in 0..n {{\n    acc += i\n  }}\n  acc\n}}\n\npub fn main() {{\n  let ans: i64 = compute_sum(10)\n  print_str(\"{pkg_name}: sum(0..10) = \")\n  print_i64(ans)\n}}\n"
    );
    let basic_test = format!(
        "// Basic tests for {pkg_name} — run with `phasec test`\n\n#test\npub fn check_wrapping_re_ops() {{\n  let w: u32 = wrapping_add(4294967295u32, 1u32)\n  assert(w == 0u32)\n  assert(rotl32(0x12345678u32, 8u32) == 0x34567812u32)\n}}\n\npub fn test_region_alloc_sum() {{\n  region scratch {{\n    let mut buf = alloc<i64>(8) in scratch\n    let mut s: i64 = 0\n    for i in 0..8 {{\n      buf[i] = (i as i64) * 3\n      s += buf[i]\n    }}\n    assert(s == 84)\n  }}\n}}\n"
    );

    if let Err(e) = fs::write(project_dir.join("Phase.toml"), manifest)
        .and_then(|_| fs::write(src_dir.join("main.ph"), main_ph))
        .and_then(|_| fs::write(tests_dir.join("basic.ph"), basic_test))
    {
        eprintln!("error: failed to write scaffold files: {e}");
        return ExitCode::from(1);
    }

    println!("Created Phase project `{pkg_name}` at {}", project_dir.display());
    println!("  {}/Phase.toml", project_dir.display());
    println!("  {}/src/main.ph", project_dir.display());
    println!("  {}/tests/basic.ph", project_dir.display());
    ExitCode::SUCCESS
}

fn collect_test_files(root: &Path, out: &mut Vec<PathBuf>) {
    if root.is_file() {
        if root.extension().and_then(|s| s.to_str()) == Some("ph") {
            out.push(root.to_path_buf());
        }
        return;
    }
    if !root.is_dir() {
        return;
    }
    // If project root has `tests/` or `src/`, scan those cleanly (avoiding `target/` or `.phase/`)
    let tests_sub = root.join("tests");
    let src_sub = root.join("src");
    if tests_sub.is_dir() || src_sub.is_dir() {
        if tests_sub.is_dir() {
            walk_ph_dir(&tests_sub, out);
        }
        if src_sub.is_dir() {
            walk_ph_dir(&src_sub, out);
        }
    } else {
        walk_ph_dir(root, out);
    }
}

fn walk_ph_dir(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if !name.starts_with('.') && name != "target" {
                walk_ph_dir(&p, out);
            }
        } else if p.extension().and_then(|s| s.to_str()) == Some("ph") {
            out.push(p);
        }
    }
}

/// Strips any existing top-level `fn main(...) { ... }` from source text so the generated
/// test harness can inject its own `pub fn main()`.
fn strip_existing_main_fn(src: &str, prog: &phase_ast::Program) -> String {
    let mut main_spans: Vec<(usize, usize)> = Vec::new();
    for item in &prog.items {
        if let ItemBody::Fn(f) = &item.body {
            if f.sig.name == "main" {
                main_spans.push((item.span.start as usize, item.span.end as usize));
            }
        }
    }
    if main_spans.is_empty() {
        return src.to_string();
    }
    main_spans.sort_by_key(|&(s, _)| s);
    let mut out = String::with_capacity(src.len());
    let mut cursor = 0usize;
    for (s, e) in main_spans {
        let s = s.min(src.len());
        let e = e.min(src.len());
        if s > cursor {
            out.push_str(&src[cursor..s]);
        }
        cursor = e.max(cursor);
    }
    if cursor < src.len() {
        out.push_str(&src[cursor..]);
    }
    out
}

pub fn cmd_test(path: Option<&Path>, sanitize: bool) -> ExitCode {
    let search_root = path
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let mut files = Vec::new();
    collect_test_files(&search_root, &mut files);
    if files.is_empty() {
        eprintln!(
            "error: no `.ph` files found under `{}`",
            search_root.display()
        );
        return ExitCode::from(1);
    }

    let tmp_dir = match tempfile::tempdir() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("error: failed to create test scratch dir: {e}");
            return ExitCode::from(1);
        }
    };

    let t_all = Instant::now();
    let mut total_tests = 0usize;
    let mut passed_tests = 0usize;
    let mut failed_tests = 0usize;

    for file in &files {
        let src = match fs::read_to_string(file) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("FAIL {} — read error: {e}", file.display());
                failed_tests += 1;
                continue;
            }
        };
        let toks = match tokenize(0, &src) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("FAIL {} — lex error: {e}", file.display());
                failed_tests += 1;
                continue;
            }
        };
        let prog = match parse_program(&toks) {
            Ok(p) => p,
            Err(diags) => {
                eprintln!("FAIL {} — parse error: {:?}", file.display(), diags);
                failed_tests += 1;
                continue;
            }
        };

        // Discover all `#test` or `test_*` zero-arg functions and their return kind
        #[derive(Clone, Copy)]
        enum TestRetKind {
            Unit,
            I32,
            Bool,
            Other,
        }
        let mut test_fns: Vec<(String, TestRetKind)> = Vec::new();
        for item in &prog.items {
            if let ItemBody::Fn(f) = &item.body {
                let is_test_attr = item.attrs.iter().any(|a| a.name == "test");
                let is_test_name = f.sig.name.starts_with("test_");
                if (is_test_attr || is_test_name) && f.sig.params.is_empty() {
                    let rkind = match &f.sig.ret_type {
                        None => TestRetKind::Unit,
                        Some(te) => match &te.base {
                            BaseType::Unit => TestRetKind::Unit,
                            BaseType::Named { path, .. } if path.as_joined() == "i32" => {
                                TestRetKind::I32
                            }
                            BaseType::Named { path, .. } if path.as_joined() == "bool" => {
                                TestRetKind::Bool
                            }
                            _ => TestRetKind::Other,
                        },
                    };
                    test_fns.push((f.sig.name.clone(), rkind));
                }
            }
        }
        if test_fns.is_empty() {
            continue;
        }

        let base_src = strip_existing_main_fn(&src, &prog);
        let disp = file.display();

        // Run each discovered test function in isolation so one failure never skips remaining tests
        // and each test gets exact per-test timing!
        for (tfn, rkind) in &test_fns {
            total_tests += 1;
            let harness = match rkind {
                TestRetKind::Unit => {
                    format!("{base_src}\n\npub fn main() {{\n  {tfn}()\n}}\n")
                }
                TestRetKind::I32 => {
                    format!("{base_src}\n\npub fn main() -> i32 {{\n  return {tfn}()\n}}\n")
                }
                TestRetKind::Bool => {
                    format!("{base_src}\n\npub fn main() {{\n  assert({tfn}())\n}}\n")
                }
                TestRetKind::Other => {
                    format!("{base_src}\n\npub fn main() {{\n  let _test_res = {tfn}()\n}}\n")
                }
            };
            let t0 = Instant::now();
            let res: Result<(), String> = (|| {
                let htoks = tokenize(0, &harness).map_err(|e| format!("lex: {e}"))?;
                let hprog = parse_program(&htoks)
                    .map_err(|ds| format!("parse: {:?}", ds))?;
                let hhir = check_program(&hprog).map_err(|ds| {
                    ds.iter()
                        .map(|d| format!("{}: {}", d.code, d.message))
                        .collect::<Vec<_>>()
                        .join("; ")
                })?;
                let ir = emit_llvm_ir_with_options(
                    &hprog,
                    &hhir,
                    Target::NativeArm64,
                    &file.to_string_lossy(),
                    sanitize,
                    1,
                )
                .map_err(|e| format!("codegen: {e}"))?;
                let bin = tmp_dir.path().join(format!("test_{total_tests}_{tfn}"));
                let runtime_c_path = crate::rt_cache::cached_runtime_object(
                    Target::NativeArm64,
                    1,
                    sanitize,
                    true,
                );
                let opts = CompileOptions {
                    target: Target::NativeArm64,
                    opt_level: 1,
                    sanitize,
                    emit_obj: false,
                    runtime_c_path,
                    extra_c_sources: Vec::new(),
                };
                compile_to_executable(&ir, &opts, &bin).map_err(|e| format!("link: {e}"))?;
                let mut cmd = Command::new(&bin);
                if sanitize {
                    cmd.env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0");
                }
                let out = cmd.output().map_err(|e| format!("exec: {e}"))?;
                if !out.status.success() {
                    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
                    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
                    return Err(format!(
                        "exit={:?}{}{}",
                        out.status.code(),
                        if stderr.is_empty() {
                            String::new()
                        } else {
                            format!(" stderr={stderr}")
                        },
                        if stdout.is_empty() {
                            String::new()
                        } else {
                            format!(" stdout={stdout}")
                        }
                    ));
                }
                Ok(())
            })();

            let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
            match res {
                Ok(()) => {
                    passed_tests += 1;
                    println!("  PASS  {disp}::{tfn}  ({elapsed_ms:.1} ms)");
                }
                Err(e) => {
                    failed_tests += 1;
                    println!("  FAIL  {disp}::{tfn}  ({elapsed_ms:.1} ms) — {e}");
                }
            }
        }
    }

    let total_ms = t_all.elapsed().as_secs_f64() * 1e3;
    println!(
        "\nphasec test summary: {passed_tests} passed, {failed_tests} failed, {total_tests} total ({total_ms:.1} ms)"
    );
    if failed_tests > 0 || total_tests == 0 {
        if total_tests == 0 {
            eprintln!("error: no `#test` or `test_*` functions discovered");
        }
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}
