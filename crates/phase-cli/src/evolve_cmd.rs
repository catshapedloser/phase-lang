use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Subcommand;
use phase_agent::evolve::{
    CapPackage, EvolveWorkspace, execute_capability_gates, load_or_init_registry,
    propose_capability, rollback_latest,
};

use crate::OutputFormat;
use crate::agent_spec::locate_workspace_root;

#[derive(Subcommand)]
pub enum EvolveCmd {
    /// Validate & stage a `.phcap.json` capability proposal into `.phase/proposals/`
    Propose {
        file: PathBuf,
        #[arg(long)]
        workspace: Option<PathBuf>,
    },
    /// Dry-run all 4 gates (Bison 0/0, witness_v6, candidate GBNF+corpus, M5 Pro perf) without mutating registry
    Verify {
        file: PathBuf,
        #[arg(long)]
        workspace: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = OutputFormat::Text)]
        format: OutputFormat,
    },
    /// Verify all 4 gates and atomically install capability into `.phase/evolution_registry.json` (or rollback cleanly on failure)
    Install {
        file: PathBuf,
        #[arg(long)]
        workspace: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = OutputFormat::Text)]
        format: OutputFormat,
    },
    /// List active evolved capabilities and registry SHA-256 hashes
    List {
        #[arg(long)]
        workspace: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = OutputFormat::Text)]
        format: OutputFormat,
    },
    /// Atomically rollback the latest promoted capability to its pre-install snapshot
    Rollback {
        #[arg(long = "cap-id")]
        cap_id: Option<String>,
        #[arg(long)]
        workspace: Option<PathBuf>,
    },
}

fn build_workspace(ws_arg: Option<&Path>) -> Result<EvolveWorkspace, String> {
    let repo_root = locate_workspace_root()
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let state_root = ws_arg.map(PathBuf::from).unwrap_or_else(|| repo_root.clone());

    let grammar_y_path = if state_root.join("grammar/phase.y").exists() {
        state_root.join("grammar/phase.y")
    } else {
        repo_root.join("grammar/phase.y")
    };
    let lexer_rs_path = if state_root.join("crates/phase-lexer/src/lib.rs").exists() {
        state_root.join("crates/phase-lexer/src/lib.rs")
    } else {
        repo_root.join("crates/phase-lexer/src/lib.rs")
    };
    let gbnf_out_path = if state_root.join("grammar/phase.gbnf").exists() {
        state_root.join("grammar/phase.gbnf")
    } else {
        repo_root.join("grammar/phase.gbnf")
    };
    let corpus_roots = if state_root.join("demos").exists() || state_root.join("examples").exists() {
        vec![state_root.join("demos"), state_root.join("examples")]
    } else {
        vec![repo_root.join("demos"), repo_root.join("examples")]
    };
    let phasec_bin = std::env::current_exe().ok();

    Ok(EvolveWorkspace {
        state_root,
        grammar_y_path,
        lexer_rs_path,
        gbnf_out_path,
        corpus_roots,
        phasec_bin,
        update_repo_grammar_files: false,
    })
}

fn load_cap_package(path: &Path) -> Result<CapPackage, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
    serde_json::from_str(&raw)
        .map_err(|e| format!("failed to parse `.phcap.json` `{}`: {e}", path.display()))
}

pub fn cmd_evolve(sub: EvolveCmd) -> ExitCode {
    match sub {
        EvolveCmd::Propose { file, workspace } => {
            let ws = match build_workspace(workspace.as_deref()) {
                Ok(w) => w,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
            };
            let cap = match load_cap_package(&file) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
            };
            match propose_capability(&ws, &cap) {
                Ok(dest) => {
                    println!("PROPOSED {} -> {}", cap.cap_id, dest.display());
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: propose failed: {e}");
                    ExitCode::from(1)
                }
            }
        }
        EvolveCmd::Verify {
            file,
            workspace,
            format,
        } => {
            let ws = match build_workspace(workspace.as_deref()) {
                Ok(w) => w,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
            };
            let cap = match load_cap_package(&file) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
            };
            match execute_capability_gates(&ws, &cap, false) {
                Ok(rep) => {
                    match format {
                        OutputFormat::Json => {
                            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
                        }
                        OutputFormat::Text => {
                            println!(
                                "[{}] {} @ {} | {} | staging_cleaned={}",
                                if rep.passed { "VERIFY_PASS" } else { "VERIFY_FAIL" },
                                rep.cap_id,
                                rep.gate_reached,
                                rep.reason,
                                rep.staging_cleaned
                            );
                        }
                    }
                    if rep.passed {
                        ExitCode::SUCCESS
                    } else {
                        ExitCode::from(1)
                    }
                }
                Err(e) => {
                    eprintln!("error: verify failed: {e}");
                    ExitCode::from(1)
                }
            }
        }
        EvolveCmd::Install {
            file,
            workspace,
            format,
        } => {
            let ws = match build_workspace(workspace.as_deref()) {
                Ok(w) => w,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
            };
            let cap = match load_cap_package(&file) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
            };
            match execute_capability_gates(&ws, &cap, true) {
                Ok(rep) => {
                    match format {
                        OutputFormat::Json => {
                            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
                        }
                        OutputFormat::Text => {
                            println!(
                                "[{}] {} @ {} | {} | pre={} post={} staging_cleaned={}",
                                if rep.passed { "PROMOTED" } else { "ROLLED_BACK" },
                                rep.cap_id,
                                rep.gate_reached,
                                rep.reason,
                                &rep.pre_registry_sha256[..12],
                                &rep.post_registry_sha256[..12],
                                rep.staging_cleaned
                            );
                        }
                    }
                    if rep.passed {
                        ExitCode::SUCCESS
                    } else {
                        ExitCode::from(1)
                    }
                }
                Err(e) => {
                    eprintln!("error: install failed: {e}");
                    ExitCode::from(1)
                }
            }
        }
        EvolveCmd::List { workspace, format } => {
            let ws = match build_workspace(workspace.as_deref()) {
                Ok(w) => w,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
            };
            match load_or_init_registry(&ws) {
                Ok(reg) => {
                    match format {
                        OutputFormat::Json => {
                            println!("{}", serde_json::to_string_pretty(&reg).unwrap());
                        }
                        OutputFormat::Text => {
                            println!(
                                "Phase Evolution Registry: generation={} grammar_sha256={} gbnf_sha256={} registry_sha256={}",
                                reg.generation,
                                &reg.grammar_sha256[..12],
                                &reg.gbnf_sha256[..12],
                                &reg.registry_sha256[..12]
                            );
                            if reg.active_capabilities.is_empty() {
                                println!("  (no active promoted capabilities)");
                            } else {
                                for c in &reg.active_capabilities {
                                    println!(
                                        "  - {} v{} [{}] bison={}/{} gbnf={}rules corpus={}/{} perf={:+.2}% witness={}",
                                        c.cap_id,
                                        c.semver,
                                        c.state,
                                        c.bison_sr_conflicts,
                                        c.bison_rr_conflicts,
                                        c.candidate_gbnf_rules,
                                        c.corpus_passed,
                                        c.corpus_total,
                                        c.perf_delta_pct,
                                        &c.witness_receipt_sha256[..12]
                                    );
                                }
                            }
                        }
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: list failed: {e}");
                    ExitCode::from(1)
                }
            }
        }
        EvolveCmd::Rollback { cap_id, workspace } => {
            let ws = match build_workspace(workspace.as_deref()) {
                Ok(w) => w,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
            };
            match rollback_latest(&ws, cap_id.as_deref()) {
                Ok(restored) => {
                    println!(
                        "ROLLED_BACK -> generation={} grammar_sha256={} gbnf_sha256={} registry_sha256={}",
                        restored.generation,
                        &restored.grammar_sha256[..12],
                        &restored.gbnf_sha256[..12],
                        &restored.registry_sha256[..12]
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: rollback failed: {e}");
                    ExitCode::from(1)
                }
            }
        }
    }
}
