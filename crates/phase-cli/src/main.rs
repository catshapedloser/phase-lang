mod agent_spec;
mod bindgen;
mod evolve_cmd;
mod lift;
mod migrate;
mod rt_cache;
mod scaffold;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use clap::{Parser, Subcommand, ValueEnum};
use phase_agent::autotune::{AutotuneConfig, autotune_source};
use phase_agent::diagnostics::{check_source_json, to_pretty_json};
use phase_agent::fmt::{format_program, format_source};
use phase_agent::patch::{
    DecodedPhpt, PatchOp, PatchRequest, PhptPatch, PhptSourcePatch, apply_patch, apply_phpt,
    apply_phpt_source, crc32c, decode_phpt_any, encode_phpt_patch, encode_phpt_source,
    resolve_graph_node_to_ast_id,
};
use phase_agent::verify::verify_program;
use phase_agent::{BackendKind, ScheduleConfig};
use phase_ast::{
    Attr, BaseType, Block, CastType, ConstDim, ContractKind, ElseBranch, Expr, ExprKind, FnDecl,
    FnSig, Item, ItemBody, NodeId, Pattern, PatternKind, Program, RefInner, Stmt, TailStmt,
    TypeExpr, TypeParam, TypeParamKind, renumber_preorder,
};
use phase_codegen::{
    CompileOptions, Target, compile_to_dylib, compile_to_executable, emit_llvm_ir_with_dylib,
    emit_llvm_ir_with_options, verify_nvptx64_ir,
};
use phase_graph::{NodeKind, ast_to_graph, ast_to_graph_with_hir, encode_binary, encode_json};
use phase_hir::{TypedHir, check_program};
use phase_lexer::tokenize;
use phase_parser::parse_program;
use phase_qasm::{
    EquivProofMethod, SimBackend, circuit_to_cudaq, circuits_to_openqasm3, estimate_resources,
    lower_program_to_circuits, optimize_circuit, synthesize_circuit_clifford_t_with_raw,
    validate_openqasm3, verify_circuit_equivalence,
};
use serde::Serialize;

#[derive(Parser)]
#[command(name = "phasec", version, about = "Phase compiler & autonomous agent CLI (Stage 5)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum OutputFormat {
    Text,
    Json,
}

#[derive(Clone, Copy, ValueEnum)]
enum GraphFormat {
    Json,
    Phir,
}

#[derive(Clone, Copy, ValueEnum)]
enum QasmEmitFormat {
    Qasm,
    Cudaq,
}

#[derive(Subcommand)]
enum Cmd {
    /// Lex, parse, and type/linearity/region check a .ph file
    Check {
        file: PathBuf,
        #[arg(long, value_enum, default_value_t = OutputFormat::Text)]
        format: OutputFormat,
    },
    /// Deterministically format a .ph file (idempotent AST & Graph IR invariant)
    Fmt {
        file: PathBuf,
        #[arg(long, conflicts_with = "write")]
        check: bool,
        #[arg(long, conflicts_with = "check")]
        write: bool,
        #[arg(short = 'o', long, conflicts_with_all = ["check", "write"])]
        out: Option<PathBuf>,
    },
    /// Apply a JSON AST/HIR patch or binary PHPT patch to a .ph file
    Patch {
        #[arg(value_name = "FILE", required_unless_present = "input")]
        file: Option<PathBuf>,
        #[arg(long = "input", conflicts_with = "file")]
        input: Option<PathBuf>,
        #[arg(long)]
        patch: PathBuf,
        #[arg(short = 'o', long)]
        out: Option<PathBuf>,
        #[arg(long = "emit-phpt")]
        emit_phpt: Option<PathBuf>,
    },
    /// Inspect AST/HIR nodes, contracts, attributes, and types using unified preorder NodeIds
    Query {
        file: PathBuf,
        #[arg(long)]
        node: Option<u32>,
        #[arg(long, value_enum, default_value_t = OutputFormat::Json)]
        format: OutputFormat,
    },
    /// Statically verify contracts, elided bounds checks, and SHA-256 witnesses
    Verify {
        file: PathBuf,
        #[arg(long, value_enum, default_value_t = OutputFormat::Text)]
        format: OutputFormat,
    },
    /// Run live native M5 Pro PGO superoptimization via Contextual LinTS + PHPT rollback
    Autotune {
        file: PathBuf,
        #[arg(long, default_value_t = 6)]
        iters: usize,
        #[arg(long, default_value_t = 5)]
        runs: usize,
        #[arg(long = "target-fn")]
        target_fn: Option<String>,
        #[arg(long = "no-gpu")]
        no_gpu: bool,
        #[arg(long = "no-fast-math")]
        no_fast_math: bool,
        #[arg(short = 'o', long)]
        out: Option<PathBuf>,
        #[arg(long)]
        report: Option<PathBuf>,
    },
    /// Emit Dual-Representation Graph IR (.json or binary .phir)
    EmitGraph {
        file: PathBuf,
        #[arg(long, value_enum, default_value_t = GraphFormat::Json)]
        format: GraphFormat,
        #[arg(short = 'o', long)]
        out: PathBuf,
    },
    /// Emit LLVM IR (.ll) for a target
    EmitIr {
        file: PathBuf,
        #[arg(long, default_value = "native")]
        target: String,
        #[arg(long = "opt-level", default_value_t = 2, value_parser = clap::value_parser!(u8).range(0..=3))]
        opt_level: u8,
        #[arg(long)]
        dylib: bool,
        #[arg(short = 'o', long)]
        out: PathBuf,
    },
    /// Compile a .ph file to native executable, object file, or ABI-hashed hot-reload .dylib via clang
    Build {
        file: PathBuf,
        #[arg(short = 'o', long)]
        out: PathBuf,
        #[arg(long, default_value = "native")]
        target: String,
        #[arg(long)]
        sanitize: bool,
        #[arg(long = "opt-level", default_value_t = 2, value_parser = clap::value_parser!(u8).range(0..=3))]
        opt_level: u8,
        #[arg(long, conflicts_with = "dylib")]
        emit_obj: bool,
        #[arg(long, conflicts_with = "emit_obj")]
        dylib: bool,
        #[arg(long = "link-c")]
        link_c: Vec<PathBuf>,
    },
    /// Build and run a .ph program natively
    Run {
        file: PathBuf,
        #[arg(long)]
        sanitize: bool,
        #[arg(long = "opt-level", default_value_t = 2, value_parser = clap::value_parser!(u8).range(0..=3))]
        opt_level: u8,
        #[arg(long = "link-c")]
        link_c: Vec<PathBuf>,
        #[arg(last = true)]
        args: Vec<String>,
    },
    /// Lower qkernels to OpenQASM 3.0 or CUDA-Q with optional ZX optimization, validation, equivalence verification, Clifford+T synthesis, and resource estimates
    Qasm {
        file: PathBuf,
        #[arg(long, value_enum, default_value_t = QasmEmitFormat::Qasm)]
        emit: QasmEmitFormat,
        #[arg(long)]
        opt: bool,
        #[arg(long)]
        verify_equiv: bool,
        #[arg(long)]
        clifford_t: bool,
        #[arg(long, default_value_t = 1e-5)]
        synth_eps: f64,
        #[arg(long)]
        resources: bool,
        #[arg(long)]
        validate: bool,
        #[arg(short = 'o', long)]
        out: Option<PathBuf>,
    },
    /// Scaffold a new runnable Phase project (Phase.toml, src/main.ph, tests/basic.ph)
    New {
        name: PathBuf,
    },
    /// Discover and execute `#test` and `test_*` functions with pass/fail timing summary
    Test {
        path: Option<PathBuf>,
        #[arg(long)]
        sanitize: bool,
    },
    /// Generate Phase `extern "C"` and layout-matched `#repr(C)` struct bindings from a C header
    Bindgen {
        header: PathBuf,
        #[arg(short = 'o', long)]
        out: Option<PathBuf>,
    },
    /// Emit machine-readable agent JSON specification and/or authoritative PURE-GBNF grammar
    AgentSpec {
        #[arg(long, value_enum, default_value_t = OutputFormat::Json)]
        format: OutputFormat,
        #[arg(long)]
        gbnf: Option<PathBuf>,
        #[arg(long)]
        workspace: Option<PathBuf>,
    },
    /// Translate C, C++, Rust, or Python numerical/systems code into Phase `.ph` (+ optional `.phir` and differential equivalence verification)
    Migrate {
        file: PathBuf,
        #[arg(short = 'o', long)]
        out: Option<PathBuf>,
        #[arg(long)]
        lossless: bool,
        #[arg(long = "verify-equiv")]
        verify_equiv: bool,
    },
    /// Lossless static lifter from LLVM IR (`.ll`), Mach-O ARM64 object (`.o`), or ARM64 assembly (`.s`) to compilable Phase `.ph`
    Lift {
        file: PathBuf,
        #[arg(short = 'o', long)]
        out: Option<PathBuf>,
        #[arg(long = "verify-equiv")]
        verify_equiv: bool,
    },
    /// Proof-checked 4-gate self-evolving capability engine (`.phcap.json`, Bison, witness_v6, candidate GBNF, M5 Pro perf)
    Evolve {
        #[command(subcommand)]
        sub: evolve_cmd::EvolveCmd,
    },
}

fn load_and_check(path: &Path) -> Result<(Program, TypedHir), String> {
    let src = fs::read_to_string(path)
        .map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
    let toks = tokenize(0, &src).map_err(|e| format!("lex error: {e}"))?;
    let prog = parse_program(&toks).map_err(|diags| {
        diags
            .into_iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join("\n")
    })?;
    let hir = check_program(&prog).map_err(|diags| {
        diags
            .into_iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join("\n")
    })?;
    Ok((prog, hir))
}

fn parse_target(s: &str) -> Result<Target, String> {
    Target::from_str(s).ok_or_else(|| {
        format!("unknown target `{s}` (expected native|arm64|x86_64|wasm32|nvptx64)")
    })
}

fn run_cli() -> Result<i32, String> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Check { file, format } => match format {
            OutputFormat::Text => {
                let (_prog, _hir) = load_and_check(&file)?;
                println!("ok: {}", file.display());
                Ok(0)
            }
            OutputFormat::Json => {
                let src = fs::read_to_string(&file)
                    .map_err(|e| format!("failed to read `{}`: {e}", file.display()))?;
                let rep = check_source_json(0, &file.display().to_string(), &src);
                let json = to_pretty_json(&rep).map_err(|e| e.to_string())?;
                println!("{json}");
                Ok(if rep.ok { 0 } else { 1 })
            }
        },
        Cmd::Fmt {
            file,
            check,
            write,
            out,
        } => {
            let src = fs::read_to_string(&file)
                .map_err(|e| format!("failed to read `{}`: {e}", file.display()))?;
            let formatted = format_source(&src).map_err(|e| format!("format error: {e}"))?;
            if check {
                if formatted == src {
                    Ok(0)
                } else {
                    eprintln!("not formatted: {}", file.display());
                    Ok(1)
                }
            } else if write {
                fs::write(&file, &formatted).map_err(|e| e.to_string())?;
                Ok(0)
            } else if let Some(out_path) = out {
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                }
                fs::write(&out_path, &formatted).map_err(|e| e.to_string())?;
                Ok(0)
            } else {
                print!("{formatted}");
                Ok(0)
            }
        }
        Cmd::Patch {
            file,
            input,
            patch,
            out,
            emit_phpt,
        } => {
            let file = file
                .or(input)
                .ok_or_else(|| "missing input .ph file (pass <FILE> or --input <FILE>)".to_string())?;
            let src = fs::read_to_string(&file)
                .map_err(|e| format!("failed to read `{}`: {e}", file.display()))?;
            let patch_bytes = fs::read(&patch)
                .map_err(|e| format!("failed to read patch `{}`: {e}", patch.display()))?;
            let is_phpt = patch.extension().and_then(|e| e.to_str()) == Some("phpt")
                || patch_bytes.starts_with(b"PHPT");

            let mod_name = file
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("main")
                .to_string();

            let (result, phpt_wire) = if is_phpt {
                let decoded = decode_phpt_any(&patch_bytes).map_err(|e| e.to_string())?;
                let res = match &decoded {
                    DecodedPhpt::Source(_) => {
                        apply_phpt_source(&src, Some(&mod_name), &patch_bytes)
                            .map_err(|e| e.to_string())?
                    }
                    DecodedPhpt::Compact(cp) => {
                        let toks = tokenize(0, &src).map_err(|e| format!("lex error: {e}"))?;
                        let mut prog = parse_program(&toks).map_err(|diags| {
                            diags
                                .into_iter()
                                .map(|d| d.to_string())
                                .collect::<Vec<_>>()
                                .join("\n")
                        })?;
                        renumber_preorder(&mut prog);
                        let mut ir = ast_to_graph(&prog);
                        apply_phpt(&mut ir, &patch_bytes).map_err(|e| e.to_string())?;
                        match cp {
                            PhptPatch::SwapSchedule { .. }
                            | PhptPatch::SwapScheduleFastMath { .. }
                            | PhptPatch::DeleteNode { .. } => {
                                apply_phpt_source(&src, Some(&mod_name), &patch_bytes)
                                    .map_err(|e| e.to_string())?
                            }
                            _ => {
                                let op = phpt_to_patch_op(&decoded, &src)?;
                                let req = PatchRequest {
                                    module_name: Some(mod_name),
                                    ops: vec![op],
                                };
                                apply_patch(&src, &req).map_err(|e| e.to_string())?
                            }
                        }
                    }
                };
                (res, patch_bytes)
            } else {
                let req: PatchRequest = serde_json::from_slice(&patch_bytes)
                    .map_err(|e| format!("invalid JSON patch `{}`: {e}", patch.display()))?;
                let res = apply_patch(&src, &req).map_err(|e| e.to_string())?;
                let wire = if emit_phpt.is_some() {
                    let toks = tokenize(0, &src).map_err(|e| format!("lex error: {e}"))?;
                    let mut prog = parse_program(&toks).map_err(|diags| {
                        diags
                            .into_iter()
                            .map(|d| d.to_string())
                            .collect::<Vec<_>>()
                            .join("\n")
                    })?;
                    renumber_preorder(&mut prog);
                    patch_req_to_phpt(&prog, &req)?
                } else {
                    Vec::new()
                };
                (res, wire)
            };

            if let Some(phpt_out) = emit_phpt {
                if let Some(parent) = phpt_out.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                }
                fs::write(&phpt_out, &phpt_wire).map_err(|e| e.to_string())?;
            }

            if let Some(out_path) = out {
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                }
                fs::write(&out_path, &result.formatted_source).map_err(|e| e.to_string())?;
                if !phpt_wire.is_empty() {
                    let crc = crc32c(&phpt_wire[..phpt_wire.len() - 4]);
                    println!(
                        "patched {} -> {} (graph_ir_sha256={}, nodes={}, edges={}, phpt={}B, crc32c=0x{:08x})",
                        file.display(),
                        out_path.display(),
                        result.graph_ir_sha256,
                        result.node_count,
                        result.edge_count,
                        phpt_wire.len(),
                        crc
                    );
                } else {
                    println!(
                        "patched {} -> {} (graph_ir_sha256={}, nodes={}, edges={})",
                        file.display(),
                        out_path.display(),
                        result.graph_ir_sha256,
                        result.node_count,
                        result.edge_count
                    );
                }
            } else {
                print!("{}", result.formatted_source);
            }
            Ok(0)
        }
        Cmd::Query { file, node, format } => {
            let src = fs::read_to_string(&file)
                .map_err(|e| format!("failed to read `{}`: {e}", file.display()))?;
            let report = build_query_report(&file.display().to_string(), &src, node)?;
            match format {
                OutputFormat::Json => {
                    let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
                    println!("{json}");
                }
                OutputFormat::Text => {
                    println!("query: {} (hir_ok={})", report.path, report.hir_ok);
                    for n in &report.nodes {
                        println!(
                            "  node_id={} kind={} name={} attrs={:?} hir_type={} line={}",
                            n.node_id,
                            n.kind,
                            n.name.as_deref().unwrap_or("-"),
                            n.attrs,
                            n.hir_type.as_deref().unwrap_or("-"),
                            n.span.line
                        );
                    }
                    if !report.hir_diagnostics.is_empty() {
                        println!("  hir_diagnostics ({}):", report.hir_diagnostics.len());
                        for d in &report.hir_diagnostics {
                            println!("    - {d}");
                        }
                    }
                }
            }
            Ok(0)
        }
        Cmd::Verify { file, format } => {
            let src = fs::read_to_string(&file)
                .map_err(|e| format!("failed to read `{}`: {e}", file.display()))?;
            let rep = verify_program(&src).map_err(|e| e.to_string())?;
            match format {
                OutputFormat::Json => {
                    let json = serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?;
                    println!("{json}");
                }
                OutputFormat::Text => {
                    println!(
                        "verify: {} ({})",
                        file.display(),
                        if rep.ok { "VERIFIED" } else { "UNPROVEN" }
                    );
                    println!(
                        "  discharged_contracts ({}):",
                        rep.discharged_contracts.len()
                    );
                    for c in &rep.discharged_contracts {
                        println!("    - [{}] {}: {}", c.fn_name, c.kind, c.description);
                    }
                    println!(
                        "  unproven_contracts ({}):",
                        rep.unproven_contracts.len()
                    );
                    for c in &rep.unproven_contracts {
                        println!("    - [{}] {}: {}", c.fn_name, c.kind, c.description);
                    }
                    println!(
                        "  elided_bounds_checks ({}): {}",
                        rep.elided_bounds_checks.len(),
                        if rep.elided_bounds_checks.is_empty() {
                            "none".to_string()
                        } else {
                            rep.elided_bounds_checks.join(", ")
                        }
                    );
                    println!(
                        "  checked_bounds_checks ({})",
                        rep.checked_bounds_checks.len()
                    );
                    println!("  proven_no_overflow_ops: {}", rep.proven_no_overflow_ops);
                    println!("  witness_sha256: {}", rep.witness_sha256);
                    println!("  proof_latency_ms: {:.3}", rep.proof_latency_ms);
                }
            }
            Ok(if rep.ok { 0 } else { 1 })
        }
        Cmd::Autotune {
            file,
            iters,
            runs,
            target_fn,
            no_gpu,
            no_fast_math,
            out,
            report,
        } => {
            let src = fs::read_to_string(&file)
                .map_err(|e| format!("failed to read `{}`: {e}", file.display()))?;
            let mut cfg = AutotuneConfig::default();
            cfg.budget = iters;
            cfg.runs_per_candidate = runs.max(1);
            cfg.target_fn = target_fn;
            cfg.allow_gpu = !no_gpu;
            cfg.allow_fast_math = !no_fast_math;
            cfg.measure_pmu = true;

            let res = autotune_source(&src, &cfg).map_err(|e| e.to_string())?;

            if let Some(out_path) = out {
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                }
                fs::write(&out_path, &res.best_source).map_err(|e| e.to_string())?;
            }
            if let Some(rep_path) = report {
                if let Some(parent) = rep_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                }
                let json = serde_json::to_string_pretty(&res).map_err(|e| e.to_string())?;
                fs::write(&rep_path, json).map_err(|e| e.to_string())?;
            }

            println!(
                "autotune: {} (target_fn={})",
                file.display(),
                res.target_fn
            );
            println!(
                "  baseline: {:.3} ms | pmu_instructions_retired: {}",
                res.baseline_ms,
                res.baseline_instructions
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "n/a".into())
            );
            println!(
                "  best:     {:.3} ms | pmu_instructions_retired: {} | schedule: {}",
                res.best_ms,
                res.best_instructions
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "n/a".into()),
                res.best_schedule.label()
            );
            println!(
                "  speedup: {:.3}x | verified_win: {} | crc_rejects: {} | oracle_rejects: {} | rollbacks: {}",
                res.speedup,
                res.verified_win,
                res.crc_rejects,
                res.oracle_rejects,
                res.rollbacks
            );
            for (idx, tr) in res.trials.iter().enumerate() {
                println!(
                    "  trial #{}: {} | phpt={}B | accepted={} | ms={} | insts={}",
                    idx + 1,
                    tr.label,
                    tr.phpt_bytes,
                    tr.accepted,
                    tr.median_ms
                        .map(|m| format!("{m:.3}"))
                        .unwrap_or_else(|| "n/a".into()),
                    tr.instructions_retired
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "n/a".into())
                );
            }
            Ok(0)
        }
        Cmd::EmitGraph { file, format, out } => {
            let (prog, hir) = load_and_check(&file)?;
            let mod_name = file
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("main");
            let gir = ast_to_graph_with_hir(&prog, Some(&hir), mod_name);
            if let Some(parent) = out.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
            }
            match format {
                GraphFormat::Json => {
                    let json = encode_json(&gir).map_err(|e| e.to_string())?;
                    fs::write(&out, json).map_err(|e| e.to_string())?;
                }
                GraphFormat::Phir => {
                    let bytes = encode_binary(&gir).map_err(|e| e.to_string())?;
                    fs::write(&out, bytes).map_err(|e| e.to_string())?;
                }
            }
            Ok(0)
        }
        Cmd::EmitIr {
            file,
            target,
            opt_level,
            dylib,
            out,
        } => {
            let (prog, hir) = load_and_check(&file)?;
            let tgt = parse_target(&target)?;
            let ir = emit_llvm_ir_with_dylib(
                &prog,
                &hir,
                tgt,
                &file.display().to_string(),
                false,
                opt_level,
                dylib,
            )
            .map_err(|e| e.to_string())?;
            if tgt == Target::Nvptx64 {
                verify_nvptx64_ir(&ir).map_err(|e| e.to_string())?;
            }
            if let Some(parent) = out.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
            }
            fs::write(&out, ir).map_err(|e| e.to_string())?;
            Ok(0)
        }
        Cmd::Build {
            file,
            out,
            target,
            sanitize,
            opt_level,
            emit_obj,
            dylib,
            link_c,
        } => {
            let (prog, hir) = load_and_check(&file)?;
            let tgt = parse_target(&target)?;
            let ir = emit_llvm_ir_with_dylib(
                &prog,
                &hir,
                tgt,
                &file.display().to_string(),
                sanitize,
                opt_level,
                dylib,
            )
            .map_err(|e| e.to_string())?;
            let runtime_c_path = if !dylib && !emit_obj {
                rt_cache::cached_runtime_object(tgt, opt_level, sanitize, link_c.is_empty())
            } else {
                None
            };
            let opts = CompileOptions {
                target: tgt,
                opt_level,
                sanitize,
                emit_obj,
                extra_c_sources: link_c,
                runtime_c_path,
            };
            if dylib {
                compile_to_dylib(&ir, &opts, &out).map_err(|e| e.to_string())?;
            } else {
                compile_to_executable(&ir, &opts, &out).map_err(|e| e.to_string())?;
            }
            Ok(0)
        }
        Cmd::Run {
            file,
            sanitize,
            opt_level,
            link_c,
            args,
        } => {
            let (prog, hir) = load_and_check(&file)?;
            let ir = emit_llvm_ir_with_options(
                &prog,
                &hir,
                Target::NativeArm64,
                &file.display().to_string(),
                sanitize,
                opt_level,
            )
            .map_err(|e| e.to_string())?;
            let tmp = tempfile::tempdir().map_err(|e| e.to_string())?;
            let bin = tmp.path().join("phase_run_bin");
            let runtime_c_path = rt_cache::cached_runtime_object(
                Target::NativeArm64,
                opt_level,
                sanitize,
                link_c.is_empty(),
            );
            let opts = CompileOptions {
                target: Target::NativeArm64,
                opt_level,
                sanitize,
                emit_obj: false,
                extra_c_sources: link_c,
                runtime_c_path,
            };
            compile_to_executable(&ir, &opts, &bin).map_err(|e| e.to_string())?;
            let status = Command::new(&bin)
                .args(&args)
                .status()
                .map_err(|e| format!("failed to execute `{}`: {e}", bin.display()))?;
            Ok(status.code().unwrap_or(1))
        }
        Cmd::Qasm {
            file,
            emit,
            opt,
            verify_equiv,
            clifford_t,
            synth_eps,
            resources,
            validate,
            out,
        } => {
            let (prog, _hir) = load_and_check(&file)?;
            let orig_circuits = lower_program_to_circuits(&prog).map_err(|e| e.to_string())?;
            for c in &orig_circuits {
                if c.num_qubits == 0 {
                    return Err(format!("qkernel `{}` declares 0 qubits", c.name));
                }
            }
            let mut circuits = if opt {
                orig_circuits
                    .iter()
                    .map(optimize_circuit)
                    .collect::<Vec<_>>()
            } else {
                orig_circuits.clone()
            };

            let mut equiv_lines: Vec<String> = Vec::new();
            if verify_equiv {
                for (orig_c, opt_c) in orig_circuits.iter().zip(circuits.iter()) {
                    let receipt = verify_circuit_equivalence(orig_c, opt_c)
                        .map_err(|e| e.to_string())?;
                    let m_str = match receipt.method {
                        EquivProofMethod::ExactCliffordTPathSum => "ExactCliffordTPathSum",
                        EquivProofMethod::ContinuousPhasePolyPathSum => "ContinuousPhasePolyPathSum",
                        EquivProofMethod::ParametricMultiProbePathSum { probes } => {
                            if probes == 3 {
                                "ParametricMultiProbePathSum(3)"
                            } else {
                                "ParametricMultiProbePathSum"
                            }
                        }
                        EquivProofMethod::DenseStatevectorCrossCheck => "DenseStatevectorCrossCheck",
                    };
                    equiv_lines.push(format!(
                        "verify-equiv {}: PASS (method={}, qubits={}, segments={}, gates={}->{})",
                        receipt.kernel,
                        m_str,
                        receipt.qubits,
                        receipt.segments_verified,
                        receipt.orig_gates,
                        receipt.opt_gates
                    ));
                }
            }

            if clifford_t {
                let mut synth_circuits = Vec::with_capacity(circuits.len());
                for c in &circuits {
                    let (raw_ct, opt_ct, rep) = synthesize_circuit_clifford_t_with_raw(c, synth_eps)
                        .map_err(|e| e.to_string())?;
                    if verify_equiv {
                        // Prove non-tautological Clifford+T ZX exact equivalence (`raw_ct -> opt_ct`)
                        // with our independent exact mod-8 Feynman Path-Sum verifier!
                        let ct_rec = verify_circuit_equivalence(&raw_ct, &opt_ct)
                            .map_err(|e| e.to_string())?;
                        equiv_lines.push(format!(
                            "gridsynth {}: PASS (rotations={}, unique_angles={}, T={}, max_proj_dist={:.3e}, kmm_exact={}, pathsum_gates={}->{}, pathsum_segments={})",
                            c.name,
                            rep.rotations_synthesized,
                            rep.unique_angles_synthesized,
                            rep.total_t_count,
                            rep.max_proj_dist,
                            rep.all_kmm_verified,
                            ct_rec.orig_gates,
                            ct_rec.opt_gates,
                            ct_rec.segments_verified
                        ));
                    } else {
                        equiv_lines.push(format!(
                            "gridsynth {}: OK (rotations={}, unique_angles={}, T={}, max_proj_dist={:.3e}, kmm_exact={})",
                            c.name,
                            rep.rotations_synthesized,
                            rep.unique_angles_synthesized,
                            rep.total_t_count,
                            rep.max_proj_dist,
                            rep.all_kmm_verified
                        ));
                    }
                    synth_circuits.push(opt_ct);
                }
                circuits = synth_circuits;
            }

            let qasm_text = circuits_to_openqasm3(&circuits).map_err(|e| e.to_string())?;
            if validate {
                validate_openqasm3(&qasm_text).map_err(|e| e.to_string())?;
            }

            let emitted = match emit {
                QasmEmitFormat::Qasm => qasm_text,
                QasmEmitFormat::Cudaq => {
                    let mut buf = String::from("#include <cudaq.h>\n\n");
                    let mut used_names = std::collections::HashSet::new();
                    for c in &circuits {
                        let snippet = circuit_to_cudaq(c);
                        let mut body = snippet
                            .strip_prefix("#include <cudaq.h>\n\n")
                            .unwrap_or(&snippet)
                            .to_string();
                        if let Some(rest) = body.strip_prefix("struct ") {
                            if let Some(sp_idx) = rest.find(|ch: char| ch.is_whitespace() || ch == '{') {
                                let base = rest[..sp_idx].to_string();
                                if !used_names.insert(base.clone()) {
                                    let mut suffix = 2usize;
                                    let mut cand = format!("{base}_{suffix}");
                                    while !used_names.insert(cand.clone()) {
                                        suffix += 1;
                                        cand = format!("{base}_{suffix}");
                                    }
                                    body = format!("struct {cand}{}", &rest[sp_idx..]);
                                }
                            }
                        }
                        buf.push_str(&body);
                        buf.push('\n');
                    }
                    buf
                }
            };

            let resource_lines: Vec<String> = circuits
                .iter()
                .map(|c| {
                    let est = estimate_resources(c);
                    let backend = match est.recommended_backend {
                        SimBackend::CliffordTableau => "CliffordTableau",
                        SimBackend::StatevectorFcma => "StatevectorFcma",
                        SimBackend::MpsTensorNet => "MpsTensorNet",
                        SimBackend::QpuExport => "QpuExport",
                    };
                    format!(
                        "qkernel {}: qubits={}, cbits={}, gate_1q={}, gate_2q={}, t_count={}, depth={}, is_clifford={}, backend={}",
                        c.name,
                        est.num_qubits,
                        est.num_cbits,
                        est.gate_1q,
                        est.gate_2q,
                        est.t_count,
                        est.depth,
                        est.is_clifford,
                        backend
                    )
                })
                .collect();

            if let Some(out_path) = out {
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                }
                fs::write(&out_path, &emitted).map_err(|e| e.to_string())?;
                for line in &equiv_lines {
                    println!("{line}");
                }
                if resources {
                    for line in &resource_lines {
                        println!("{line}");
                    }
                }
            } else {
                print!("{emitted}");
                for line in &equiv_lines {
                    println!("// {line}");
                }
                if resources {
                    for line in &resource_lines {
                        println!("// {line}");
                    }
                }
            }
            Ok(0)
        }
        Cmd::New { name } => Ok(if scaffold::cmd_new(&name) == ExitCode::SUCCESS {
            0
        } else {
            1
        }),
        Cmd::Test { path, sanitize } => {
            Ok(if scaffold::cmd_test(path.as_deref(), sanitize) == ExitCode::SUCCESS {
                0
            } else {
                1
            })
        }
        Cmd::Bindgen { header, out } => {
            Ok(if bindgen::cmd_bindgen(&header, out.as_deref()) == ExitCode::SUCCESS {
                0
            } else {
                1
            })
        }
        Cmd::AgentSpec {
            format,
            gbnf,
            workspace,
        } => Ok(
            if agent_spec::cmd_agent_spec(format, gbnf.as_deref(), workspace.as_deref())
                == ExitCode::SUCCESS
            {
                0
            } else {
                1
            },
        ),
        Cmd::Migrate {
            file,
            out,
            lossless,
            verify_equiv,
        } => Ok(
            if migrate::cmd_migrate(&file, out.as_deref(), lossless, verify_equiv)
                == ExitCode::SUCCESS
            {
                0
            } else {
                1
            },
        ),
        Cmd::Lift {
            file,
            out,
            verify_equiv,
        } => Ok(
            if lift::cmd_lift(&file, out.as_deref(), verify_equiv) == ExitCode::SUCCESS {
                0
            } else {
                1
            },
        ),
        Cmd::Evolve { sub } => Ok(if evolve_cmd::cmd_evolve(sub) == ExitCode::SUCCESS {
            0
        } else {
            1
        }),
    }
}

fn phpt_to_patch_op(decoded: &DecodedPhpt, src: &str) -> Result<PatchOp, String> {
    match decoded {
        DecodedPhpt::Source(sp) => sp.to_patch_op().map_err(|e| e.to_string()),
        DecodedPhpt::Compact(cp) => match cp {
            PhptPatch::SwapSchedule { node_id, schedule } => {
                let ast_id = resolve_graph_node_to_ast_id(src, *node_id).ok_or_else(|| {
                    format!("PHPT SwapSchedule node_id {node_id} did not resolve to any AST node")
                })?;
                Ok(PatchOp::SwapSchedule {
                    target_id: Some(ast_id),
                    target_fn: None,
                    attrs: schedule.to_phase_attrs(),
                })
            }
            PhptPatch::SwapScheduleFastMath { node_id, schedule } => {
                let ast_id = resolve_graph_node_to_ast_id(src, *node_id).ok_or_else(|| {
                    format!("PHPT SwapScheduleFastMath node_id {node_id} did not resolve to any AST node")
                })?;
                let mut attrs = schedule.to_phase_attrs();
                attrs.push("#fast_math".to_string());
                Ok(PatchOp::SwapSchedule {
                    target_id: Some(ast_id),
                    target_fn: None,
                    attrs,
                })
            }
            PhptPatch::InsertAttr {
                node_id,
                attr_code,
                arg0,
                arg1,
            } => {
                let ast_id = resolve_graph_node_to_ast_id(src, *node_id).ok_or_else(|| {
                    format!("PHPT InsertAttr node_id {node_id} did not resolve to any AST node")
                })?;
                let attr_src = match *attr_code {
                    1 => "#inline".to_string(),
                    2 => format!("#tile({arg0}, {arg1})"),
                    3 => "#simd".to_string(),
                    4 => "#gpu".to_string(),
                    5 => "#fast_math".to_string(),
                    6 => format!("#unroll({arg0})"),
                    code => return Err(format!("unknown PHPT attr_code: {code}")),
                };
                Ok(PatchOp::InsertAttr {
                    target_id: Some(ast_id),
                    target_fn: None,
                    attr_src,
                })
            }
            PhptPatch::DeleteNode { node_id, .. } => {
                let ast_id = resolve_graph_node_to_ast_id(src, *node_id).ok_or_else(|| {
                    format!("PHPT DeleteNode node_id {node_id} did not resolve to any AST node")
                })?;
                Ok(PatchOp::DeleteNode {
                    target_id: Some(ast_id),
                    target_fn: None,
                })
            }
            PhptPatch::ReplaceNode { .. } | PhptPatch::AddContract { .. } => Err(
                "compact 20-24B PHPT ReplaceNode/AddContract lacks source payload; use source-payload PHPT (`encode_phpt_source`)".to_string(),
            ),
        },
    }
}

fn resolve_graph_node_id(
    prog: &Program,
    target_id: Option<u32>,
    target_fn: Option<&str>,
) -> Result<u32, String> {
    let mut p = prog.clone();
    renumber_preorder(&mut p);
    let ir = ast_to_graph(&p);
    if let Some(name) = target_fn {
        return ir
            .nodes
            .iter()
            .find(|n| {
                matches!(n.kind, NodeKind::FnDecl | NodeKind::QKernelDecl)
                    && n.op_or_name_str
                        .and_then(|sid| ir.strings.get(sid as usize))
                        .map(String::as_str)
                        == Some(name)
            })
            .map(|n| n.id)
            .ok_or_else(|| format!("target function `{name}` not found in Graph IR"));
    }
    if let Some(tid) = target_id {
        if (tid as usize) < ir.nodes.len() {
            return Ok(tid);
        }
        return Err(format!(
            "target node_id {tid} out of bounds (Graph IR has {} nodes)",
            ir.nodes.len()
        ));
    }
    Err("patch operation missing both target_id and target_fn".to_string())
}

fn validate_op_target(prog: &Program, op: &PatchOp) -> Result<(), String> {
    match op {
        PatchOp::InsertNode {
            position: phase_agent::InsertPosition::TopLevel,
            target_id: None,
            target_fn: None,
            ..
        } => Ok(()),
        PatchOp::ReplaceNode {
            target_id,
            target_fn,
            ..
        }
        | PatchOp::InsertNode {
            target_id,
            target_fn,
            ..
        }
        | PatchOp::DeleteNode {
            target_id,
            target_fn,
        }
        | PatchOp::InsertAttr {
            target_id,
            target_fn,
            ..
        }
        | PatchOp::SwapSchedule {
            target_id,
            target_fn,
            ..
        } => {
            if let Some(tid) = target_id {
                let mut p = prog.clone();
                renumber_preorder(&mut p);
                if !ast_contains_node_id(&p, *tid) {
                    return Err(format!("AST target_id {tid} not found"));
                }
                return Ok(());
            }
            if let Some(name) = target_fn.as_deref() {
                let _ = resolve_graph_node_id(prog, None, Some(name))?;
                return Ok(());
            }
            Err("patch operation missing target_id and target_fn".to_string())
        }
        PatchOp::AddContract { target_fn, .. } => {
            let _ = resolve_graph_node_id(prog, None, Some(target_fn.as_str()))?;
            Ok(())
        }
    }
}

fn ast_contains_node_id(prog: &Program, target_id: u32) -> bool {
    build_query_nodes(prog, None)
        .into_iter()
        .any(|n| n.node_id == target_id)
}

fn can_encode_compact_schedule(attrs: &[String]) -> bool {
    let mut tile_ok = true;
    let mut unroll_ok = true;
    let mut all_known = true;
    for raw in attrs {
        let s = raw.trim().trim_start_matches('#');
        if matches!(s, "gpu" | "simd" | "fast_math") {
            continue;
        } else if let Some(rest) = s.strip_prefix("tile(").and_then(|x| x.strip_suffix(')')) {
            let parts: Vec<&str> = rest.split(',').collect();
            if parts.len() == 1 {
                tile_ok &= parts[0].trim().parse::<u16>().is_ok_and(|v| v >= 1);
            } else if parts.len() == 2 {
                let a = parts[0].trim().parse::<u16>().ok();
                let b = parts[1].trim().parse::<u16>().ok();
                tile_ok &= matches!((a, b), (Some(x), Some(y)) if x >= 1 && x == y);
            } else {
                tile_ok = false;
            }
        } else if let Some(rest) = s.strip_prefix("unroll(").and_then(|x| x.strip_suffix(')')) {
            unroll_ok &= rest
                .trim()
                .parse::<u8>()
                .is_ok_and(|v| matches!(v, 1 | 2 | 4));
        } else {
            all_known = false;
        }
    }
    tile_ok && unroll_ok && all_known
}

fn parse_schedule_from_attrs(attrs: &[String]) -> (ScheduleConfig, bool) {
    let mut has_gpu = false;
    let mut has_simd = false;
    let mut has_fast = false;
    let mut has_assume = false;
    let mut tile: u16 = 1;
    let mut unroll: u8 = 1;
    let mut soa_fuse: Option<u8> = None;
    let mut explicit_backend: Option<BackendKind> = None;

    for raw in attrs {
        let s = raw.trim().trim_start_matches('#');
        if s == "gpu" {
            has_gpu = true;
        } else if s == "simd" || s.starts_with("simd(") {
            has_simd = true;
        } else if s == "fast_math" {
            has_fast = true;
        } else if s == "assume_contracts" {
            has_assume = true;
        } else if let Some(rest) = s.strip_prefix("schedule(").and_then(|x| x.strip_suffix(')')) {
            match rest.trim().trim_matches('"') {
                "cpu_gcd" => explicit_backend = Some(BackendKind::CpuGcd),
                "sme2_1t" => explicit_backend = Some(BackendKind::CpuSme2_1T),
                "sme2_gcd" => explicit_backend = Some(BackendKind::CpuSme2Gcd),
                "metal_gpu" => explicit_backend = Some(BackendKind::MetalGpu),
                "metal_msl" => explicit_backend = Some(BackendKind::MetalMsl),
                "metal_mps" | "metal_mpsgraph" => explicit_backend = Some(BackendKind::MetalMps),
                _ => {}
            }
        } else if let Some(rest) = s.strip_prefix("fuse(").and_then(|x| x.strip_suffix(')')) {
            if let Ok(v) = rest.trim().parse::<u8>() {
                if v <= 3 {
                    soa_fuse = Some(v);
                }
            }
        } else if let Some(rest) = s.strip_prefix("tile(").and_then(|x| x.strip_suffix(')')) {
            if let Some(first) = rest.split(',').next() {
                if let Ok(v) = first.trim().parse::<u16>() {
                    tile = v.max(1);
                }
            }
        } else if let Some(rest) = s.strip_prefix("unroll(").and_then(|x| x.strip_suffix(')')) {
            if let Ok(v) = rest.trim().parse::<u8>() {
                if matches!(v, 1 | 2 | 4) {
                    unroll = v;
                }
            }
        }
    }

    let backend = explicit_backend.unwrap_or_else(|| {
        if has_gpu {
            BackendKind::MetalGpu
        } else if has_simd {
            BackendKind::Neon1T
        } else {
            BackendKind::ScalarBaseline
        }
    });

    (
        ScheduleConfig {
            backend,
            tile,
            unroll,
            soa_fuse: soa_fuse.unwrap_or(0),
            requires_assume: has_assume,
            faulty_inject: false,
        },
        has_fast,
    )
}

fn patch_req_to_phpt(prog: &Program, req: &PatchRequest) -> Result<Vec<u8>, String> {
    if req.ops.is_empty() {
        return Err("cannot emit PHPT from empty PatchRequest".to_string());
    }
    if req.ops.len() > 1 {
        return Err(format!(
            "--emit-phpt expects a single-op PatchRequest (got {} ops)",
            req.ops.len()
        ));
    }
    let op = &req.ops[0];
    validate_op_target(prog, op)?;

    if let PatchOp::SwapSchedule {
        target_id,
        target_fn,
        attrs,
    } = op
    {
        if can_encode_compact_schedule(attrs) {
            let node_id = resolve_graph_node_id(prog, *target_id, target_fn.as_deref())?;
            let (schedule, has_fast_math) = parse_schedule_from_attrs(attrs);
            let phpt = if has_fast_math {
                PhptPatch::SwapScheduleFastMath { node_id, schedule }
            } else {
                PhptPatch::SwapSchedule { node_id, schedule }
            };
            return Ok(encode_phpt_patch(&phpt));
        }
    }

    let sp = PhptSourcePatch::from_patch_op(op);
    encode_phpt_source(&sp).map_err(|e| e.to_string())
}

#[derive(Serialize)]
struct QuerySpan {
    line: u32,
    col: u32,
    start: u32,
    end: u32,
}

#[derive(Serialize)]
struct QueryContract {
    kind: String,
    expr: String,
}

#[derive(Serialize)]
struct QueryNode {
    node_id: u32,
    kind: String,
    name: Option<String>,
    parent_fn: Option<String>,
    attrs: Vec<String>,
    contracts: Vec<QueryContract>,
    hir_type: Option<String>,
    span: QuerySpan,
}

#[derive(Serialize)]
struct QueryReport {
    schema_version: u32,
    path: String,
    hir_ok: bool,
    hir_diagnostics: Vec<String>,
    total_nodes: usize,
    nodes: Vec<QueryNode>,
}

fn type_param_name(tp: &TypeParam) -> String {
    match &tp.kind {
        TypeParamKind::Type { name, .. } | TypeParamKind::Region { name } => name.clone(),
    }
}

fn format_phase_expr(expr: &Expr) -> String {
    let dummy_prog = Program {
        id: NodeId(0),
        span: expr.span,
        items: vec![Item {
            id: NodeId(0),
            span: expr.span,
            attrs: Vec::new(),
            is_pub: false,
            body: ItemBody::Fn(FnDecl {
                sig: FnSig {
                    id: NodeId(0),
                    span: expr.span,
                    name: "_q".to_string(),
                    type_params: Vec::new(),
                    params: Vec::new(),
                    in_region: None,
                    ret_type: None,
                },
                contracts: Vec::new(),
                body: Block {
                    id: NodeId(0),
                    span: expr.span,
                    stmts: Vec::new(),
                    tail: Some(Box::new(TailStmt::Expr(expr.clone()))),
                },
            }),
        }],
    };
    let s = format_program(&dummy_prog);
    if let Some(inner) = s
        .strip_prefix("fn _q() {\n")
        .and_then(|rest| rest.strip_suffix("\n}\n"))
    {
        inner
            .lines()
            .map(|l| l.strip_prefix("  ").unwrap_or(l))
            .collect::<Vec<_>>()
            .join(" ")
    } else {
        s.trim().to_string()
    }
}

fn format_attr_compact(a: &Attr) -> String {
    if a.args.is_empty() {
        format!("#{}", a.name)
    } else {
        let args: Vec<String> = a
            .args
            .iter()
            .map(|arg| format_phase_expr(&arg.value))
            .collect();
        format!("#{}({})", a.name, args.join(", "))
    }
}

fn build_query_report(
    path: &str,
    src: &str,
    filter_node: Option<u32>,
) -> Result<QueryReport, String> {
    let toks = tokenize(0, src).map_err(|e| format!("lex error: {e}"))?;
    let mut prog = parse_program(&toks).map_err(|diags| {
        diags
            .into_iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join("\n")
    })?;
    renumber_preorder(&mut prog);

    let (hir_opt, hir_diagnostics) = match check_program(&prog) {
        Ok(h) => (Some(h), Vec::new()),
        Err(diags) => (None, diags.into_iter().map(|d| d.to_string()).collect()),
    };

    let all_nodes = build_query_nodes(&prog, hir_opt.as_ref());
    let total_nodes = all_nodes.len();
    let nodes = if let Some(target_nid) = filter_node {
        let found: Vec<QueryNode> = all_nodes
            .into_iter()
            .filter(|n| n.node_id == target_nid)
            .collect();
        if found.is_empty() {
            return Err(format!("node_id {target_nid} not found in `{path}`"));
        }
        found
    } else {
        all_nodes
    };

    Ok(QueryReport {
        schema_version: 1,
        path: path.to_string(),
        hir_ok: hir_opt.is_some(),
        hir_diagnostics,
        total_nodes,
        nodes,
    })
}

fn build_query_nodes(prog: &Program, hir: Option<&TypedHir>) -> Vec<QueryNode> {
    let mut out = Vec::new();
    let hir_ty = |id: NodeId| -> Option<String> {
        hir.and_then(|h| h.node_types.get(&id))
            .map(|t| format!("{t:?}"))
    };
    let mk_span = |sp: phase_lexer::Span| QuerySpan {
        line: sp.line,
        col: sp.col,
        start: sp.start,
        end: sp.end,
    };

    out.push(QueryNode {
        node_id: prog.id.0,
        kind: "Program".to_string(),
        name: None,
        parent_fn: None,
        attrs: Vec::new(),
        contracts: Vec::new(),
        hir_type: hir_ty(prog.id),
        span: mk_span(prog.span),
    });

    for item in &prog.items {
        let item_attrs: Vec<String> = item.attrs.iter().map(format_attr_compact).collect();
        let (kind, name, contracts) = match &item.body {
            ItemBody::Mod { name } => ("Mod", Some(name.clone()), Vec::new()),
            ItemBody::Use(u) => ("Use", Some(u.path.as_joined()), Vec::new()),
            ItemBody::Const { name, .. } => ("Const", Some(name.clone()), Vec::new()),
            ItemBody::TypeAlias { name, .. } => ("TypeAlias", Some(name.clone()), Vec::new()),
            ItemBody::Struct(s) => ("StructDecl", Some(s.name.clone()), Vec::new()),
            ItemBody::SoaTable(s) => ("SoaTableDecl", Some(s.name.clone()), Vec::new()),
            ItemBody::Enum(e) => ("EnumDecl", Some(e.name.clone()), Vec::new()),
            ItemBody::Extern(ext) => ("ExternDecl", Some(ext.abi.clone()), Vec::new()),
            ItemBody::Fn(f) => {
                let cs = f
                    .contracts
                    .iter()
                    .map(|c| QueryContract {
                        kind: match c.kind {
                            ContractKind::Requires => "requires".to_string(),
                            ContractKind::Ensures => "ensures".to_string(),
                        },
                        expr: format_phase_expr(&c.expr),
                    })
                    .collect();
                ("FnDecl", Some(f.sig.name.clone()), cs)
            }
            ItemBody::QKernel(q) => {
                let cs = q
                    .contracts
                    .iter()
                    .map(|c| QueryContract {
                        kind: match c.kind {
                            ContractKind::Requires => "requires".to_string(),
                            ContractKind::Ensures => "ensures".to_string(),
                        },
                        expr: format_phase_expr(&c.expr),
                    })
                    .collect();
                ("QKernelDecl", Some(q.name.clone()), cs)
            }
        };

        out.push(QueryNode {
            node_id: item.id.0,
            kind: kind.to_string(),
            name: name.clone(),
            parent_fn: None,
            attrs: item_attrs,
            contracts,
            hir_type: hir_ty(item.id),
            span: mk_span(item.span),
        });

        let parent_fn = name.as_deref();
        for attr in &item.attrs {
            collect_query_attr(attr, parent_fn, hir, &mut out);
        }

        match &item.body {
            ItemBody::Mod { .. } | ItemBody::Use(_) => {}
            ItemBody::Const { ty, value, .. } => {
                collect_query_type_expr(ty, parent_fn, hir, &mut out);
                collect_query_expr(value, parent_fn, hir, &mut out);
            }
            ItemBody::TypeAlias {
                type_params, ty, ..
            } => {
                for tp in type_params {
                    out.push(QueryNode {
                        node_id: tp.id.0,
                        kind: "TypeParam".to_string(),
                        name: Some(type_param_name(tp)),
                        parent_fn: parent_fn.map(ToString::to_string),
                        attrs: Vec::new(),
                        contracts: Vec::new(),
                        hir_type: hir_ty(tp.id),
                        span: mk_span(tp.span),
                    });
                }
                collect_query_type_expr(ty, parent_fn, hir, &mut out);
            }
            ItemBody::Struct(s) => {
                for tp in &s.type_params {
                    out.push(QueryNode {
                        node_id: tp.id.0,
                        kind: "TypeParam".to_string(),
                        name: Some(type_param_name(tp)),
                        parent_fn: parent_fn.map(ToString::to_string),
                        attrs: Vec::new(),
                        contracts: Vec::new(),
                        hir_type: hir_ty(tp.id),
                        span: mk_span(tp.span),
                    });
                }
                for f in &s.fields {
                    out.push(QueryNode {
                        node_id: f.id.0,
                        kind: "Field".to_string(),
                        name: Some(f.name.clone()),
                        parent_fn: parent_fn.map(ToString::to_string),
                        attrs: Vec::new(),
                        contracts: Vec::new(),
                        hir_type: hir_ty(f.id),
                        span: mk_span(f.span),
                    });
                    collect_query_type_expr(&f.ty, parent_fn, hir, &mut out);
                }
            }
            ItemBody::SoaTable(s) => {
                for tp in &s.type_params {
                    out.push(QueryNode {
                        node_id: tp.id.0,
                        kind: "TypeParam".to_string(),
                        name: Some(type_param_name(tp)),
                        parent_fn: parent_fn.map(ToString::to_string),
                        attrs: Vec::new(),
                        contracts: Vec::new(),
                        hir_type: hir_ty(tp.id),
                        span: mk_span(tp.span),
                    });
                }
                for f in &s.fields {
                    out.push(QueryNode {
                        node_id: f.id.0,
                        kind: "SoaField".to_string(),
                        name: Some(f.name.clone()),
                        parent_fn: parent_fn.map(ToString::to_string),
                        attrs: if f.is_cold {
                            vec!["@cold".to_string()]
                        } else {
                            vec!["@hot".to_string()]
                        },
                        contracts: Vec::new(),
                        hir_type: hir_ty(f.id),
                        span: mk_span(f.span),
                    });
                    collect_query_type_expr(&f.ty, parent_fn, hir, &mut out);
                }
            }
            ItemBody::Enum(e) => {
                for tp in &e.type_params {
                    out.push(QueryNode {
                        node_id: tp.id.0,
                        kind: "TypeParam".to_string(),
                        name: Some(type_param_name(tp)),
                        parent_fn: parent_fn.map(ToString::to_string),
                        attrs: Vec::new(),
                        contracts: Vec::new(),
                        hir_type: hir_ty(tp.id),
                        span: mk_span(tp.span),
                    });
                }
                for v in &e.variants {
                    out.push(QueryNode {
                        node_id: v.id.0,
                        kind: "Variant".to_string(),
                        name: Some(v.name.clone()),
                        parent_fn: parent_fn.map(ToString::to_string),
                        attrs: Vec::new(),
                        contracts: Vec::new(),
                        hir_type: hir_ty(v.id),
                        span: mk_span(v.span),
                    });
                    for p in &v.payload {
                        collect_query_type_expr(p, parent_fn, hir, &mut out);
                    }
                }
            }
            ItemBody::Fn(f) => {
                for tp in &f.sig.type_params {
                    out.push(QueryNode {
                        node_id: tp.id.0,
                        kind: "TypeParam".to_string(),
                        name: Some(type_param_name(tp)),
                        parent_fn: parent_fn.map(ToString::to_string),
                        attrs: Vec::new(),
                        contracts: Vec::new(),
                        hir_type: hir_ty(tp.id),
                        span: mk_span(tp.span),
                    });
                }
                for p in &f.sig.params {
                    out.push(QueryNode {
                        node_id: p.id.0,
                        kind: "Param".to_string(),
                        name: Some(p.name.clone()),
                        parent_fn: parent_fn.map(ToString::to_string),
                        attrs: Vec::new(),
                        contracts: Vec::new(),
                        hir_type: hir_ty(p.id),
                        span: mk_span(p.span),
                    });
                    collect_query_type_expr(&p.ty, parent_fn, hir, &mut out);
                }
                if let Some(r) = &f.sig.ret_type {
                    collect_query_type_expr(r, parent_fn, hir, &mut out);
                }
                for cl in &f.contracts {
                    out.push(QueryNode {
                        node_id: cl.id.0,
                        kind: "Contract".to_string(),
                        name: Some(match cl.kind {
                            ContractKind::Requires => "requires".to_string(),
                            ContractKind::Ensures => "ensures".to_string(),
                        }),
                        parent_fn: parent_fn.map(ToString::to_string),
                        attrs: Vec::new(),
                        contracts: vec![QueryContract {
                            kind: match cl.kind {
                                ContractKind::Requires => "requires".to_string(),
                                ContractKind::Ensures => "ensures".to_string(),
                            },
                            expr: format_phase_expr(&cl.expr),
                        }],
                        hir_type: hir_ty(cl.id),
                        span: mk_span(cl.span),
                    });
                    collect_query_expr(&cl.expr, parent_fn, hir, &mut out);
                }
                collect_query_block(&f.body, parent_fn, hir, &mut out);
            }
            ItemBody::QKernel(q) => {
                for p in &q.params {
                    out.push(QueryNode {
                        node_id: p.id.0,
                        kind: "Param".to_string(),
                        name: Some(p.name.clone()),
                        parent_fn: parent_fn.map(ToString::to_string),
                        attrs: Vec::new(),
                        contracts: Vec::new(),
                        hir_type: hir_ty(p.id),
                        span: mk_span(p.span),
                    });
                    collect_query_type_expr(&p.ty, parent_fn, hir, &mut out);
                }
                if let Some(r) = &q.ret_type {
                    collect_query_type_expr(r, parent_fn, hir, &mut out);
                }
                for cl in &q.contracts {
                    out.push(QueryNode {
                        node_id: cl.id.0,
                        kind: "Contract".to_string(),
                        name: Some(match cl.kind {
                            ContractKind::Requires => "requires".to_string(),
                            ContractKind::Ensures => "ensures".to_string(),
                        }),
                        parent_fn: parent_fn.map(ToString::to_string),
                        attrs: Vec::new(),
                        contracts: vec![QueryContract {
                            kind: match cl.kind {
                                ContractKind::Requires => "requires".to_string(),
                                ContractKind::Ensures => "ensures".to_string(),
                            },
                            expr: format_phase_expr(&cl.expr),
                        }],
                        hir_type: hir_ty(cl.id),
                        span: mk_span(cl.span),
                    });
                    collect_query_expr(&cl.expr, parent_fn, hir, &mut out);
                }
                collect_query_block(&q.body, parent_fn, hir, &mut out);
            }
            ItemBody::Extern(ext) => {
                for sig in &ext.sigs {
                    out.push(QueryNode {
                        node_id: sig.id.0,
                        kind: "FnSig".to_string(),
                        name: Some(sig.name.clone()),
                        parent_fn: parent_fn.map(ToString::to_string),
                        attrs: Vec::new(),
                        contracts: Vec::new(),
                        hir_type: hir_ty(sig.id),
                        span: mk_span(sig.span),
                    });
                    for tp in &sig.type_params {
                        out.push(QueryNode {
                            node_id: tp.id.0,
                            kind: "TypeParam".to_string(),
                            name: Some(type_param_name(tp)),
                            parent_fn: parent_fn.map(ToString::to_string),
                            attrs: Vec::new(),
                            contracts: Vec::new(),
                            hir_type: hir_ty(tp.id),
                            span: mk_span(tp.span),
                        });
                    }
                    for p in &sig.params {
                        out.push(QueryNode {
                            node_id: p.id.0,
                            kind: "Param".to_string(),
                            name: Some(p.name.clone()),
                            parent_fn: parent_fn.map(ToString::to_string),
                            attrs: Vec::new(),
                            contracts: Vec::new(),
                            hir_type: hir_ty(p.id),
                            span: mk_span(p.span),
                        });
                        collect_query_type_expr(&p.ty, parent_fn, hir, &mut out);
                    }
                    if let Some(r) = &sig.ret_type {
                        collect_query_type_expr(r, parent_fn, hir, &mut out);
                    }
                }
            }
        }
    }
    out
}

fn collect_query_attr(
    attr: &Attr,
    parent_fn: Option<&str>,
    hir: Option<&TypedHir>,
    out: &mut Vec<QueryNode>,
) {
    let hir_ty = |id: NodeId| -> Option<String> {
        hir.and_then(|h| h.node_types.get(&id))
            .map(|t| format!("{t:?}"))
    };
    let mk_span = |sp: phase_lexer::Span| QuerySpan {
        line: sp.line,
        col: sp.col,
        start: sp.start,
        end: sp.end,
    };

    out.push(QueryNode {
        node_id: attr.id.0,
        kind: "Attr".to_string(),
        name: Some(attr.name.clone()),
        parent_fn: parent_fn.map(ToString::to_string),
        attrs: Vec::new(),
        contracts: Vec::new(),
        hir_type: hir_ty(attr.id),
        span: mk_span(attr.span),
    });
    for arg in &attr.args {
        out.push(QueryNode {
            node_id: arg.id.0,
            kind: "Arg".to_string(),
            name: arg.name.clone(),
            parent_fn: parent_fn.map(ToString::to_string),
            attrs: Vec::new(),
            contracts: Vec::new(),
            hir_type: hir_ty(arg.id),
            span: mk_span(arg.span),
        });
        collect_query_expr(&arg.value, parent_fn, hir, out);
    }
}

fn collect_query_type_expr(
    ty: &TypeExpr,
    parent_fn: Option<&str>,
    hir: Option<&TypedHir>,
    out: &mut Vec<QueryNode>,
) {
    let hir_ty = |id: NodeId| -> Option<String> {
        hir.and_then(|h| h.node_types.get(&id))
            .map(|t| format!("{t:?}"))
    };
    let mk_span = |sp: phase_lexer::Span| QuerySpan {
        line: sp.line,
        col: sp.col,
        start: sp.start,
        end: sp.end,
    };

    out.push(QueryNode {
        node_id: ty.id.0,
        kind: "TypeExpr".to_string(),
        name: None,
        parent_fn: parent_fn.map(ToString::to_string),
        attrs: Vec::new(),
        contracts: Vec::new(),
        hir_type: hir_ty(ty.id),
        span: mk_span(ty.span),
    });
    match &ty.base {
        BaseType::Named { type_args, .. } => {
            for t in type_args {
                collect_query_type_expr(t, parent_fn, hir, out);
            }
        }
        BaseType::QReg { dim: ConstDim::Expr(e) } => {
            collect_query_expr(e, parent_fn, hir, out);
        }
        BaseType::Tensor { elem, dims } => {
            collect_query_type_expr(elem, parent_fn, hir, out);
            for d in dims {
                collect_query_expr(d, parent_fn, hir, out);
            }
        }
        BaseType::Mps { elem, length, chi } => {
            collect_query_type_expr(elem, parent_fn, hir, out);
            collect_query_expr(length, parent_fn, hir, out);
            collect_query_expr(chi, parent_fn, hir, out);
        }
        BaseType::Ref { inner, .. } => match inner.as_ref() {
            RefInner::Slice { elem, len } => {
                collect_query_type_expr(elem, parent_fn, hir, out);
                if let Some(l) = len {
                    collect_query_expr(l, parent_fn, hir, out);
                }
            }
            RefInner::Type(t) => collect_query_type_expr(t, parent_fn, hir, out),
        },
        BaseType::Ptr { inner, .. } => collect_query_type_expr(inner, parent_fn, hir, out),
        BaseType::Array { elem, len } => {
            collect_query_type_expr(elem, parent_fn, hir, out);
            collect_query_expr(len, parent_fn, hir, out);
        }
        BaseType::Tuple(ts) => {
            for t in ts {
                collect_query_type_expr(t, parent_fn, hir, out);
            }
        }
        BaseType::Fn { params, ret, .. } => {
            for p in params {
                collect_query_type_expr(p, parent_fn, hir, out);
            }
            if let Some(r) = ret {
                collect_query_type_expr(r, parent_fn, hir, out);
            }
        }
        BaseType::QBit | BaseType::QReg { .. } | BaseType::Unit => {}
    }
}

fn collect_query_cast_type(
    ct: &CastType,
    parent_fn: Option<&str>,
    hir: Option<&TypedHir>,
    out: &mut Vec<QueryNode>,
) {
    match ct {
        CastType::Path(_) => {}
        CastType::Ptr { inner, .. } => collect_query_cast_type(inner, parent_fn, hir, out),
        CastType::Paren(t) => collect_query_type_expr(t, parent_fn, hir, out),
    }
}

fn collect_query_pattern(
    pat: &Pattern,
    parent_fn: Option<&str>,
    hir: Option<&TypedHir>,
    out: &mut Vec<QueryNode>,
) {
    let hir_ty = |id: NodeId| -> Option<String> {
        hir.and_then(|h| h.node_types.get(&id))
            .map(|t| format!("{t:?}"))
    };
    let mk_span = |sp: phase_lexer::Span| QuerySpan {
        line: sp.line,
        col: sp.col,
        start: sp.start,
        end: sp.end,
    };

    let nm = match &pat.kind {
        PatternKind::Path(p) => Some(p.as_joined()),
        PatternKind::VariantTuple { path, .. } => Some(path.as_joined()),
        PatternKind::Wildcard => Some("_".to_string()),
        PatternKind::Int { raw, .. } => Some(raw.clone()),
        PatternKind::Char(c) => Some(format!("'{c}'")),
        PatternKind::Bool(b) => Some(b.to_string()),
        PatternKind::Tuple(_) => None,
    };
    out.push(QueryNode {
        node_id: pat.id.0,
        kind: "Pattern".to_string(),
        name: nm,
        parent_fn: parent_fn.map(ToString::to_string),
        attrs: Vec::new(),
        contracts: Vec::new(),
        hir_type: hir_ty(pat.id),
        span: mk_span(pat.span),
    });
    match &pat.kind {
        PatternKind::VariantTuple { patterns, .. } | PatternKind::Tuple(patterns) => {
            for p in patterns {
                collect_query_pattern(p, parent_fn, hir, out);
            }
        }
        _ => {}
    }
}

fn collect_query_block(
    blk: &Block,
    parent_fn: Option<&str>,
    hir: Option<&TypedHir>,
    out: &mut Vec<QueryNode>,
) {
    let hir_ty = |id: phase_ast::NodeId| -> Option<String> {
        hir.and_then(|h| h.node_types.get(&id))
            .map(|t| format!("{t:?}"))
    };
    let mk_span = |sp: phase_lexer::Span| QuerySpan {
        line: sp.line,
        col: sp.col,
        start: sp.start,
        end: sp.end,
    };

    out.push(QueryNode {
        node_id: blk.id.0,
        kind: "Block".to_string(),
        name: None,
        parent_fn: parent_fn.map(ToString::to_string),
        attrs: Vec::new(),
        contracts: Vec::new(),
        hir_type: hir_ty(blk.id),
        span: mk_span(blk.span),
    });
    for s in &blk.stmts {
        collect_query_stmt(s, parent_fn, hir, out);
    }
    if let Some(t) = &blk.tail {
        collect_query_tail(t, parent_fn, hir, out);
    }
}

fn collect_query_stmt(
    stmt: &Stmt,
    parent_fn: Option<&str>,
    hir: Option<&TypedHir>,
    out: &mut Vec<QueryNode>,
) {
    let hir_ty = |id: phase_ast::NodeId| -> Option<String> {
        hir.and_then(|h| h.node_types.get(&id))
            .map(|t| format!("{t:?}"))
    };
    let mk_span = |sp: phase_lexer::Span| QuerySpan {
        line: sp.line,
        col: sp.col,
        start: sp.start,
        end: sp.end,
    };

    match stmt {
        Stmt::Tail(t) => collect_query_tail(t, parent_fn, hir, out),
        Stmt::ParBlock {
            id,
            span,
            attrs,
            body,
        } => {
            out.push(QueryNode {
                node_id: id.0,
                kind: "ParBlock".to_string(),
                name: None,
                parent_fn: parent_fn.map(ToString::to_string),
                attrs: attrs.iter().map(format_attr_compact).collect(),
                contracts: Vec::new(),
                hir_type: hir_ty(*id),
                span: mk_span(*span),
            });
            for a in attrs {
                collect_query_attr(a, parent_fn, hir, out);
            }
            collect_query_block(body, parent_fn, hir, out);
        }
        Stmt::ParFor {
            id,
            span,
            attrs,
            var,
            var_id,
            iter,
            body,
            ..
        } => {
            out.push(QueryNode {
                node_id: id.0,
                kind: "ParFor".to_string(),
                name: Some(var.clone()),
                parent_fn: parent_fn.map(ToString::to_string),
                attrs: attrs.iter().map(format_attr_compact).collect(),
                contracts: Vec::new(),
                hir_type: hir_ty(*id),
                span: mk_span(*span),
            });
            for a in attrs {
                collect_query_attr(a, parent_fn, hir, out);
            }
            out.push(QueryNode {
                node_id: var_id.0,
                kind: "LoopVar".to_string(),
                name: Some(var.clone()),
                parent_fn: parent_fn.map(ToString::to_string),
                attrs: Vec::new(),
                contracts: Vec::new(),
                hir_type: hir_ty(*var_id),
                span: mk_span(*span),
            });
            collect_query_expr(iter, parent_fn, hir, out);
            collect_query_block(body, parent_fn, hir, out);
        }
        Stmt::For {
            id,
            span,
            attrs,
            var,
            var_id,
            iter,
            body,
            ..
        } => {
            out.push(QueryNode {
                node_id: id.0,
                kind: "For".to_string(),
                name: Some(var.clone()),
                parent_fn: parent_fn.map(ToString::to_string),
                attrs: attrs.iter().map(format_attr_compact).collect(),
                contracts: Vec::new(),
                hir_type: hir_ty(*id),
                span: mk_span(*span),
            });
            for a in attrs {
                collect_query_attr(a, parent_fn, hir, out);
            }
            out.push(QueryNode {
                node_id: var_id.0,
                kind: "LoopVar".to_string(),
                name: Some(var.clone()),
                parent_fn: parent_fn.map(ToString::to_string),
                attrs: Vec::new(),
                contracts: Vec::new(),
                hir_type: hir_ty(*var_id),
                span: mk_span(*span),
            });
            collect_query_expr(iter, parent_fn, hir, out);
            collect_query_block(body, parent_fn, hir, out);
        }
        Stmt::While {
            id,
            span,
            cond,
            body,
        } => {
            out.push(QueryNode {
                node_id: id.0,
                kind: "While".to_string(),
                name: None,
                parent_fn: parent_fn.map(ToString::to_string),
                attrs: Vec::new(),
                contracts: Vec::new(),
                hir_type: hir_ty(*id),
                span: mk_span(*span),
            });
            collect_query_expr(cond, parent_fn, hir, out);
            collect_query_block(body, parent_fn, hir, out);
        }
        Stmt::Unsafe { id, span, body } => {
            out.push(QueryNode {
                node_id: id.0,
                kind: "Unsafe".to_string(),
                name: None,
                parent_fn: parent_fn.map(ToString::to_string),
                attrs: Vec::new(),
                contracts: Vec::new(),
                hir_type: hir_ty(*id),
                span: mk_span(*span),
            });
            collect_query_block(body, parent_fn, hir, out);
        }
    }
}

fn collect_query_tail(
    t: &TailStmt,
    parent_fn: Option<&str>,
    hir: Option<&TypedHir>,
    out: &mut Vec<QueryNode>,
) {
    let hir_ty = |id: phase_ast::NodeId| -> Option<String> {
        hir.and_then(|h| h.node_types.get(&id))
            .map(|t| format!("{t:?}"))
    };
    let mk_span = |sp: phase_lexer::Span| QuerySpan {
        line: sp.line,
        col: sp.col,
        start: sp.start,
        end: sp.end,
    };

    match t {
        TailStmt::Let {
            id,
            span,
            attrs,
            pattern,
            ty,
            init,
            ..
        } => {
            out.push(QueryNode {
                node_id: id.0,
                kind: "Let".to_string(),
                name: None,
                parent_fn: parent_fn.map(ToString::to_string),
                attrs: attrs.iter().map(format_attr_compact).collect(),
                contracts: Vec::new(),
                hir_type: hir_ty(*id),
                span: mk_span(*span),
            });
            for a in attrs {
                collect_query_attr(a, parent_fn, hir, out);
            }
            collect_query_pattern(pattern, parent_fn, hir, out);
            if let Some(t) = ty {
                collect_query_type_expr(t, parent_fn, hir, out);
            }
            collect_query_expr(init, parent_fn, hir, out);
        }
        TailStmt::Assign { id, span, lhs, rhs, .. } => {
            out.push(QueryNode {
                node_id: id.0,
                kind: "Assign".to_string(),
                name: None,
                parent_fn: parent_fn.map(ToString::to_string),
                attrs: Vec::new(),
                contracts: Vec::new(),
                hir_type: hir_ty(*id),
                span: mk_span(*span),
            });
            collect_query_expr(lhs, parent_fn, hir, out);
            collect_query_expr(rhs, parent_fn, hir, out);
        }
        TailStmt::Return { id, span, value } => {
            out.push(QueryNode {
                node_id: id.0,
                kind: "Return".to_string(),
                name: None,
                parent_fn: parent_fn.map(ToString::to_string),
                attrs: Vec::new(),
                contracts: Vec::new(),
                hir_type: hir_ty(*id),
                span: mk_span(*span),
            });
            if let Some(v) = value {
                collect_query_expr(v, parent_fn, hir, out);
            }
        }
        TailStmt::Break { id, span, value } => {
            out.push(QueryNode {
                node_id: id.0,
                kind: "Break".to_string(),
                name: None,
                parent_fn: parent_fn.map(ToString::to_string),
                attrs: Vec::new(),
                contracts: Vec::new(),
                hir_type: hir_ty(*id),
                span: mk_span(*span),
            });
            if let Some(v) = value {
                collect_query_expr(v, parent_fn, hir, out);
            }
        }
        TailStmt::Continue { id, span } => out.push(QueryNode {
            node_id: id.0,
            kind: "Continue".to_string(),
            name: None,
            parent_fn: parent_fn.map(ToString::to_string),
            attrs: Vec::new(),
            contracts: Vec::new(),
            hir_type: hir_ty(*id),
            span: mk_span(*span),
        }),
        TailStmt::Invariant { id, span, cond } => {
            out.push(QueryNode {
                node_id: id.0,
                kind: "Invariant".to_string(),
                name: None,
                parent_fn: parent_fn.map(ToString::to_string),
                attrs: Vec::new(),
                contracts: Vec::new(),
                hir_type: hir_ty(*id),
                span: mk_span(*span),
            });
            collect_query_expr(cond, parent_fn, hir, out);
        }
        TailStmt::Assert { id, span, cond } => {
            out.push(QueryNode {
                node_id: id.0,
                kind: "Assert".to_string(),
                name: None,
                parent_fn: parent_fn.map(ToString::to_string),
                attrs: Vec::new(),
                contracts: Vec::new(),
                hir_type: hir_ty(*id),
                span: mk_span(*span),
            });
            collect_query_expr(cond, parent_fn, hir, out);
        }
        TailStmt::Expr(e) => collect_query_expr(e, parent_fn, hir, out),
    }
}

fn collect_query_expr(
    e: &Expr,
    parent_fn: Option<&str>,
    hir: Option<&TypedHir>,
    out: &mut Vec<QueryNode>,
) {
    if let ExprKind::Block(b) = &e.kind {
        collect_query_block(b, parent_fn, hir, out);
        return;
    }

    let hir_ty = |id: NodeId| -> Option<String> {
        hir.and_then(|h| h.node_types.get(&id))
            .map(|t| format!("{t:?}"))
    };
    let mk_span = |sp: phase_lexer::Span| QuerySpan {
        line: sp.line,
        col: sp.col,
        start: sp.start,
        end: sp.end,
    };

    let (kind_name, nm) = match &e.kind {
        ExprKind::Literal(_) => ("Literal", Some(format_phase_expr(e))),
        ExprKind::Path(p) => ("Path", Some(p.as_joined())),
        ExprKind::Unit => ("Unit", None),
        ExprKind::Tuple(_) => ("Tuple", None),
        ExprKind::Array(_) => ("Array", None),
        ExprKind::Block(_) => unreachable!(),
        ExprKind::Region { name, .. } => ("Region", Some(name.clone())),
        ExprKind::Alloc { .. } => ("Alloc", None),
        ExprKind::QRegNew { .. } => ("QRegNew", None),
        ExprKind::TensorNew { .. } => ("TensorNew", None),
        ExprKind::MpsNew { .. } => ("MpsNew", None),
        ExprKind::TensorContract { .. } => ("TensorContract", None),
        ExprKind::Unary { .. } => ("Unary", None),
        ExprKind::Binary { .. } => ("Binary", None),
        ExprKind::Range { .. } => ("Range", None),
        ExprKind::Cast { .. } => ("Cast", None),
        ExprKind::FieldAccess { field, .. } => ("FieldAccess", Some(field.clone())),
        ExprKind::Index { .. } => ("Index", None),
        ExprKind::Call { .. } => ("Call", None),
        ExprKind::If { .. } => ("If", None),
        ExprKind::Match { .. } => ("Match", None),
        ExprKind::ParReduce { var, .. } => ("ParReduce", Some(var.clone())),
        ExprKind::Closure { .. } => ("Closure", None),
    };
    out.push(QueryNode {
        node_id: e.id.0,
        kind: kind_name.to_string(),
        name: nm,
        parent_fn: parent_fn.map(ToString::to_string),
        attrs: Vec::new(),
        contracts: Vec::new(),
        hir_type: hir_ty(e.id),
        span: mk_span(e.span),
    });

    match &e.kind {
        ExprKind::Literal(_) | ExprKind::Path(_) | ExprKind::Unit => {}
        ExprKind::Block(_) => unreachable!(),
        ExprKind::Region { body, .. } => {
            collect_query_block(body, parent_fn, hir, out);
        }
        ExprKind::QRegNew {
            dim: ConstDim::Expr(d),
        } => {
            collect_query_expr(d, parent_fn, hir, out);
        }
        ExprKind::QRegNew { .. } => {}
        ExprKind::ParReduce {
            init,
            var,
            var_id,
            iter,
            body,
            ..
        } => {
            collect_query_expr(init, parent_fn, hir, out);
            out.push(QueryNode {
                node_id: var_id.0,
                kind: "LoopVar".to_string(),
                name: Some(var.clone()),
                parent_fn: parent_fn.map(ToString::to_string),
                attrs: Vec::new(),
                contracts: Vec::new(),
                hir_type: hir_ty(*var_id),
                span: mk_span(e.span),
            });
            collect_query_expr(iter, parent_fn, hir, out);
            collect_query_block(body, parent_fn, hir, out);
        }
        ExprKind::If { .. } => {
            let mut cur = e;
            let mut first = true;
            loop {
                let ExprKind::If {
                    cond,
                    then_block,
                    else_branch,
                } = &cur.kind
                else {
                    collect_query_expr(cur, parent_fn, hir, out);
                    break;
                };
                if !first {
                    out.push(QueryNode {
                        node_id: cur.id.0,
                        kind: "If".to_string(),
                        name: None,
                        parent_fn: parent_fn.map(ToString::to_string),
                        attrs: Vec::new(),
                        contracts: Vec::new(),
                        hir_type: hir_ty(cur.id),
                        span: mk_span(cur.span),
                    });
                }
                first = false;
                collect_query_expr(cond, parent_fn, hir, out);
                collect_query_block(then_block, parent_fn, hir, out);
                match else_branch {
                    Some(ElseBranch::Block(b)) => {
                        collect_query_block(b, parent_fn, hir, out);
                        break;
                    }
                    Some(ElseBranch::If(ie)) => {
                        cur = ie;
                    }
                    None => break,
                }
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_query_expr(scrutinee, parent_fn, hir, out);
            for a in arms {
                out.push(QueryNode {
                    node_id: a.id.0,
                    kind: "MatchArm".to_string(),
                    name: None,
                    parent_fn: parent_fn.map(ToString::to_string),
                    attrs: Vec::new(),
                    contracts: Vec::new(),
                    hir_type: hir_ty(a.id),
                    span: mk_span(a.span),
                });
                collect_query_pattern(&a.pattern, parent_fn, hir, out);
                collect_query_expr(&a.body, parent_fn, hir, out);
            }
        }
        ExprKind::Call { callee, args, .. } => {
            collect_query_expr(callee, parent_fn, hir, out);
            for a in args {
                out.push(QueryNode {
                    node_id: a.id.0,
                    kind: "Arg".to_string(),
                    name: a.name.clone(),
                    parent_fn: parent_fn.map(ToString::to_string),
                    attrs: Vec::new(),
                    contracts: Vec::new(),
                    hir_type: hir_ty(a.id),
                    span: mk_span(a.span),
                });
                collect_query_expr(&a.value, parent_fn, hir, out);
            }
        }
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Range { start: lhs, end: rhs, .. } => {
            collect_query_expr(lhs, parent_fn, hir, out);
            collect_query_expr(rhs, parent_fn, hir, out);
        }
        ExprKind::Unary { expr: inner, .. } | ExprKind::FieldAccess { target: inner, .. } => {
            collect_query_expr(inner, parent_fn, hir, out);
        }
        ExprKind::Cast { expr: inner, ty } => {
            collect_query_expr(inner, parent_fn, hir, out);
            collect_query_cast_type(ty, parent_fn, hir, out);
        }
        ExprKind::Alloc { ty, size, .. } => {
            collect_query_type_expr(ty, parent_fn, hir, out);
            collect_query_expr(size, parent_fn, hir, out);
        }
        ExprKind::Closure { params, body, .. } => {
            for p in params {
                out.push(QueryNode {
                    node_id: p.id.0,
                    kind: "ClosureParam".to_string(),
                    name: Some(p.name.clone()),
                    parent_fn: parent_fn.map(ToString::to_string),
                    attrs: Vec::new(),
                    contracts: Vec::new(),
                    hir_type: hir_ty(p.id),
                    span: mk_span(p.span),
                });
            }
            collect_query_expr(body, parent_fn, hir, out);
        }
        ExprKind::Index { target, indices } => {
            collect_query_expr(target, parent_fn, hir, out);
            for idx in indices {
                collect_query_expr(idx, parent_fn, hir, out);
            }
        }
        ExprKind::Tuple(es) | ExprKind::Array(es) => {
            for item in es {
                collect_query_expr(item, parent_fn, hir, out);
            }
        }
        ExprKind::TensorNew {
            elem_ty,
            dims,
            args,
        } => {
            collect_query_type_expr(elem_ty, parent_fn, hir, out);
            for d in dims {
                collect_query_expr(d, parent_fn, hir, out);
            }
            for a in args {
                out.push(QueryNode {
                    node_id: a.id.0,
                    kind: "Arg".to_string(),
                    name: a.name.clone(),
                    parent_fn: parent_fn.map(ToString::to_string),
                    attrs: Vec::new(),
                    contracts: Vec::new(),
                    hir_type: hir_ty(a.id),
                    span: mk_span(a.span),
                });
                collect_query_expr(&a.value, parent_fn, hir, out);
            }
        }
        ExprKind::MpsNew {
            elem_ty,
            length,
            chi,
            args,
        } => {
            collect_query_type_expr(elem_ty, parent_fn, hir, out);
            collect_query_expr(length, parent_fn, hir, out);
            collect_query_expr(chi, parent_fn, hir, out);
            for a in args {
                out.push(QueryNode {
                    node_id: a.id.0,
                    kind: "Arg".to_string(),
                    name: a.name.clone(),
                    parent_fn: parent_fn.map(ToString::to_string),
                    attrs: Vec::new(),
                    contracts: Vec::new(),
                    hir_type: hir_ty(a.id),
                    span: mk_span(a.span),
                });
                collect_query_expr(&a.value, parent_fn, hir, out);
            }
        }
        ExprKind::TensorContract { terms, .. } => {
            for t in terms {
                out.push(QueryNode {
                    node_id: t.id.0,
                    kind: "TensorTerm".to_string(),
                    name: Some(t.tensor.clone()),
                    parent_fn: parent_fn.map(ToString::to_string),
                    attrs: Vec::new(),
                    contracts: Vec::new(),
                    hir_type: hir_ty(t.id),
                    span: mk_span(t.span),
                });
            }
        }
    }
}

fn main() -> ExitCode {
    match run_cli() {
        Ok(code) => ExitCode::from(code as u8),
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
