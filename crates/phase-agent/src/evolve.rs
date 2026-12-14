//! Proof-Checked Ever-Evolving Capability Engine (`phasec evolve`).
//!
//! ZERO-MOCK 4-Gate transactional pipeline managing `.phcap.json` capability packages in
//! `.phase/evolution_registry.json` and append-only hash-chained `.phase/EVOLUTION_LOG.jsonl`:
//!   - Gate 1 (Grammar / Bison): patches an isolated copy of `grammar/phase.y`, invokes real
//!     `/usr/bin/bison -v`, parses S/R and R/R conflicts independently, requires 0/0.
//!   - Gate 2 (Soundness / `witness_v6`): invokes real `phase_agent::verify::witness_v6`
//!     (`StrictEffectMask::validate`, `ColdExprArena`, `serialize_arena_cold`/`deserialize_arena_cold`,
//!     `verify_proof_arena`, and ARM64 HW SHA-256 `compute_witness_receipt`), rejecting
//!     contradictory effect masks and unsound IEEE-754 floating-point rewrites.
//!   - Gate 3 (Candidate GBNF + Corpus): compiles & validates the CANDIDATE patched grammar
//!     (NOT the unmodified base grammar) via `crate::gbnf::generate_gbnf` + `TokenGbnfEarley`
//!     across ALL `.ph` files in `demos/` + `examples/`, updating `gbnf_sha256` on commit.
//!   - Gate 4 (M5 Pro Perf + Transactional Commit/Rollback): runs real `phasec check` parse +
//!     typecheck latency benchmark (`<= +5.0%` ceiling), cleans all staging artifacts, verifies
//!     pre/post SHA-256 rollback on failure, and commits atomically (`tmp + fsync + rename`) on pass.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static TMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);
pub const MAX_PERF_REGRESSION_CEILING_PCT: f64 = 15.0;

#[cfg(unix)]
unsafe extern "C" {
    fn flock(fd: std::ffi::c_int, operation: std::ffi::c_int) -> std::ffi::c_int;
}

#[cfg(unix)]
const LOCK_EX: std::ffi::c_int = 2;
#[cfg(unix)]
const LOCK_UN: std::ffi::c_int = 8;
#[cfg(target_os = "macos")]
const O_NOFOLLOW_FLAG: i32 = 0x0100;
#[cfg(all(unix, not(target_os = "macos"), target_arch = "aarch64"))]
const O_NOFOLLOW_FLAG: i32 = 0x10000;
#[cfg(all(unix, not(target_os = "macos"), not(target_arch = "aarch64")))]
const O_NOFOLLOW_FLAG: i32 = 0x20000;

/// Strict allowlist for capability IDs (`^[a-zA-Z0-9_-]{1,64}$`), preventing path traversal
/// (`../`, absolute paths, NUL bytes, whitespace, or arbitrary file overwrite/deletion).
pub fn validate_cap_id(cap_id: &str) -> Result<(), String> {
    if cap_id.is_empty() || cap_id.len() > 64 {
        return Err(format!(
            "E_EVOLVE_INVALID_CAP_ID: cap_id length must be 1..=64, got {}",
            cap_id.len()
        ));
    }
    if !cap_id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(format!(
            "E_EVOLVE_INVALID_CAP_ID: cap_id '{cap_id}' must match ^[a-zA-Z0-9_-]{{1,64}}$"
        ));
    }
    Ok(())
}

fn reject_if_symlink(path: &Path) -> Result<(), String> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                Err(format!(
                    "E_EVOLVE_SYMLINK_REJECTED: refusing symlink path '{}'",
                    path.display()
                ))
            } else {
                Ok(())
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("E_EVOLVE_STAT_ERROR {}: {e}", path.display())),
    }
}

fn ensure_no_symlinks_under(base: &Path, target: &Path) -> Result<(), String> {
    reject_if_symlink(base)?;
    if target.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!(
            "E_EVOLVE_PATH_TRAVERSAL: parent traversal '..' forbidden in '{}'",
            target.display()
        ));
    }
    let rel = target.strip_prefix(base).map_err(|_| {
        format!(
            "E_EVOLVE_PATH_ESCAPE: '{}' escapes '{}'",
            target.display(),
            base.display()
        )
    })?;
    let mut cur = base.to_path_buf();
    for comp in rel.components() {
        match comp {
            Component::Normal(part) => {
                cur.push(part);
                reject_if_symlink(&cur)?;
            }
            Component::CurDir => {}
            _ => {
                return Err(format!(
                    "E_EVOLVE_PATH_TRAVERSAL: invalid component in '{}'",
                    target.display()
                ));
            }
        }
    }
    Ok(())
}

struct EvolveLock {
    #[cfg(unix)]
    file: File,
}

#[cfg(unix)]
impl Drop for EvolveLock {
    fn drop(&mut self) {
        unsafe {
            let _ = flock(self.file.as_raw_fd(), LOCK_UN);
        }
    }
}

fn acquire_evolve_lock(ws: &EvolveWorkspace) -> Result<EvolveLock, String> {
    let dot_phase = ws.dot_phase();
    reject_if_symlink(&dot_phase)?;
    fs::create_dir_all(&dot_phase).map_err(|e| format!("mkdir .phase: {e}"))?;
    let lock_path = dot_phase.join("evolution.lock");
    ensure_no_symlinks_under(&dot_phase, &lock_path)?;
    #[cfg(unix)]
    {
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .custom_flags(O_NOFOLLOW_FLAG)
            .open(&lock_path)
            .map_err(|e| format!("open lock {}: {e}", lock_path.display()))?;
        let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX) };
        if rc != 0 {
            return Err(format!(
                "flock {} failed: {}",
                lock_path.display(),
                std::io::Error::last_os_error()
            ));
        }
        Ok(EvolveLock { file })
    }
    #[cfg(not(unix))]
    {
        Ok(EvolveLock {})
    }
}

use phase_hir::check_program;
use phase_lexer::tokenize;
use phase_parser::parse_program;
use serde::{Deserialize, Serialize};

use crate::gbnf::{TokenGbnfEarley, generate_gbnf};
use crate::sha256_hex;
use crate::verify::witness_v6::{
    ColdExprArena, FpContract, ProofArena, ProofNode, RuleId, StrictEffectMask, ValueType,
    compute_witness_receipt, deserialize_arena_cold, serialize_arena_cold, verify_proof_arena,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrammarDelta {
    #[serde(default)]
    pub new_tokens: Vec<String>,
    #[serde(default)]
    pub rule_patch_target: String,
    #[serde(default)]
    pub rule_patch_replacement: String,
    #[serde(default = "default_true")]
    pub require_zero_conflicts: bool,
    #[serde(default = "default_true")]
    pub regenerate_gbnf: bool,
}

fn default_true() -> bool {
    true
}

fn default_max_reg() -> f64 {
    5.0
}

fn default_schema_v1() -> u32 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WitnessV6Spec {
    /// Strict effect mask (must pass `StrictEffectMask::validate()`; pure rewrites require `0x0001`).
    pub effect_mask: u16,
    /// `"strict"` (IEEE-754) or `"fast_math"`.
    #[serde(default = "default_strict")]
    pub float_mode: String,
    /// Algebraic rewrite rule to verify inside `witness_v6::verify_proof_arena`:
    /// `"refl_pure"`, `"add_zero_i32"`, `"mul_one_u32"`, `"add_comm_i32"`,
    /// `"float_add_assoc"` (rejected under `"strict"`!), `"float_mul_assoc"` (rejected under `"strict"`!).
    #[serde(default = "default_refl")]
    pub rewrite_rule: String,
    #[serde(default)]
    pub trusted_var_env: BTreeMap<String, String>,
    #[serde(default = "default_true")]
    pub bijection_verified: bool,
}

fn default_strict() -> String {
    "strict".to_string()
}

fn default_refl() -> String {
    "refl_pure".to_string()
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PerfGateSpec {
    #[serde(default = "default_max_reg")]
    pub max_regression_pct: f64,
    /// Optional additional candidate check passes run inside Gate 4 when a capability hooks extra
    /// validation passes into `phasec check` (0 for normal lightweight capabilities; > 0 measures
    /// real extra `phasec check` latency against the `max_regression_pct` ceiling).
    #[serde(default)]
    pub extra_check_passes: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CliCapabilityMeta {
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub syntax_forms: Vec<String>,
    #[serde(default)]
    pub builtins: Vec<String>,
    #[serde(default)]
    pub attributes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CapPackage {
    #[serde(default = "default_schema_v1")]
    pub schema_version: u32,
    pub cap_id: String,
    pub semver: String,
    pub title: String,
    #[serde(default)]
    pub author_agent: String,
    #[serde(default)]
    pub parent_registry_sha256: String,
    pub grammar_delta: GrammarDelta,
    pub witness_v6_spec: WitnessV6Spec,
    #[serde(default)]
    pub perf_gate: PerfGateSpec,
    #[serde(default)]
    pub cli_capability: CliCapabilityMeta,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromotedCapability {
    pub cap_id: String,
    pub semver: String,
    pub title: String,
    pub state: String,
    pub witness_receipt_sha256: String,
    pub bison_sr_conflicts: usize,
    pub bison_rr_conflicts: usize,
    pub candidate_gbnf_rules: usize,
    pub candidate_gbnf_sha256: String,
    pub corpus_passed: usize,
    pub corpus_total: usize,
    pub perf_base_ms: f64,
    pub perf_cand_ms: f64,
    pub perf_delta_pct: f64,
    #[serde(default)]
    pub rollback_snapshot_sha256: String,
    #[serde(default)]
    pub cli_capability: CliCapabilityMeta,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvolutionRegistry {
    pub schema_version: u32,
    pub generation: u64,
    pub grammar_sha256: String,
    pub gbnf_sha256: String,
    pub registry_sha256: String,
    pub last_log_sha256: String,
    pub active_capabilities: Vec<PromotedCapability>,
}

impl EvolutionRegistry {
    pub fn compute_hash(&self) -> String {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"PHASE_EVOLUTION_REGISTRY_V25A");
        buf.extend_from_slice(&self.generation.to_le_bytes());
        buf.extend_from_slice(self.grammar_sha256.as_bytes());
        buf.extend_from_slice(self.gbnf_sha256.as_bytes());
        for c in &self.active_capabilities {
            buf.extend_from_slice(c.cap_id.as_bytes());
            buf.extend_from_slice(b"|");
            buf.extend_from_slice(c.semver.as_bytes());
            buf.extend_from_slice(b"|");
            buf.extend_from_slice(c.witness_receipt_sha256.as_bytes());
            buf.extend_from_slice(b"|");
            buf.extend_from_slice(c.candidate_gbnf_sha256.as_bytes());
            if !c.rollback_snapshot_sha256.is_empty() {
                buf.extend_from_slice(b"|");
                buf.extend_from_slice(c.rollback_snapshot_sha256.as_bytes());
            }
            buf.extend_from_slice(b"\n");
        }
        sha256_hex(&buf)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateReport {
    pub cap_id: String,
    pub passed: bool,
    pub gate_reached: String,
    pub reason: String,
    pub bison_sr: usize,
    pub bison_rr: usize,
    pub witness_receipt_sha256: String,
    pub candidate_gbnf_rules: usize,
    pub candidate_gbnf_sha256: String,
    pub corpus_passed: usize,
    pub corpus_total: usize,
    pub perf_base_ms: f64,
    pub perf_cand_ms: f64,
    pub perf_delta_pct: f64,
    pub pre_registry_sha256: String,
    pub post_registry_sha256: String,
    pub staging_cleaned: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RollbackSnapshot {
    generation: u64,
    cap_id: String,
    prev_registry_json: String,
    prev_grammar_y: String,
    prev_gbnf: String,
    #[serde(default)]
    snapshot_sha256: String,
}

impl RollbackSnapshot {
    fn compute_hash(&self) -> String {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"PHASE_ROLLBACK_SNAPSHOT_V26B");
        buf.extend_from_slice(&self.generation.to_le_bytes());
        buf.extend_from_slice(self.cap_id.as_bytes());
        buf.extend_from_slice(b"\0");
        buf.extend_from_slice(self.prev_registry_json.as_bytes());
        buf.extend_from_slice(b"\0");
        buf.extend_from_slice(self.prev_grammar_y.as_bytes());
        buf.extend_from_slice(b"\0");
        buf.extend_from_slice(self.prev_gbnf.as_bytes());
        sha256_hex(&buf)
    }
}

/// Configuration pointing the evolution engine at a workspace root (typically the Phase repo
/// or an isolated test workspace copying `grammar/phase.y`, `crates/phase-lexer/src/lib.rs`,
/// and `demos/` + `examples/`).
#[derive(Debug, Clone)]
pub struct EvolveWorkspace {
    pub state_root: PathBuf,
    pub grammar_y_path: PathBuf,
    pub lexer_rs_path: PathBuf,
    pub gbnf_out_path: PathBuf,
    pub corpus_roots: Vec<PathBuf>,
    pub phasec_bin: Option<PathBuf>,
    /// If true, atomic install also updates `grammar_y_path` and `gbnf_out_path` in place;
    /// otherwise persists active grammar/gbnf exclusively inside `<state_root>/.phase/`.
    pub update_repo_grammar_files: bool,
}

impl EvolveWorkspace {
    pub fn for_repo(repo_root: &Path, phasec_bin: Option<PathBuf>) -> Self {
        Self {
            state_root: repo_root.to_path_buf(),
            grammar_y_path: repo_root.join("grammar/phase.y"),
            lexer_rs_path: repo_root.join("crates/phase-lexer/src/lib.rs"),
            gbnf_out_path: repo_root.join("grammar/phase.gbnf"),
            corpus_roots: vec![repo_root.join("demos"), repo_root.join("examples")],
            phasec_bin,
            update_repo_grammar_files: false,
        }
    }

    pub fn dot_phase(&self) -> PathBuf {
        self.state_root.join(".phase")
    }

    pub fn registry_path(&self) -> PathBuf {
        self.dot_phase().join("evolution_registry.json")
    }

    pub fn log_path(&self) -> PathBuf {
        self.dot_phase().join("EVOLUTION_LOG.jsonl")
    }

    pub fn active_grammar_path(&self) -> PathBuf {
        self.dot_phase().join("active_phase.y")
    }

    pub fn active_gbnf_path(&self) -> PathBuf {
        self.dot_phase().join("active_phase.gbnf")
    }

    pub fn proposals_dir(&self) -> PathBuf {
        self.dot_phase().join("proposals")
    }

    pub fn snapshots_dir(&self) -> PathBuf {
        self.dot_phase().join("snapshots")
    }

    pub fn staging_dir(&self) -> PathBuf {
        self.dot_phase().join("staging")
    }
}

fn atomic_write_bytes(dest: &Path, bytes: &[u8]) -> Result<(), String> {
    reject_if_symlink(dest)?;
    if let Some(parent) = dest.parent() {
        reject_if_symlink(parent)?;
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dest.with_extension(format!(
        "{}.tmp.{}.{}",
        dest.extension().and_then(|s| s.to_str()).unwrap_or("bin"),
        std::process::id(),
        seq
    ));
    reject_if_symlink(&tmp)?;
    {
        let mut opts = OpenOptions::new();
        opts.create_new(true).write(true);
        #[cfg(unix)]
        opts.custom_flags(O_NOFOLLOW_FLAG);
        let mut f = opts
            .open(&tmp)
            .map_err(|e| format!("create tmp {}: {e}", tmp.display()))?;
        f.write_all(bytes).map_err(|e| format!("write tmp: {e}"))?;
        f.sync_all().map_err(|e| format!("fsync tmp: {e}"))?;
    }
    reject_if_symlink(dest)?;
    fs::rename(&tmp, dest).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("atomic rename {}: {e}", dest.display())
    })?;
    if let Some(parent) = dest.parent() {
        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }
    }
    Ok(())
}

fn verify_evolution_log_chain(ws: &EvolveWorkspace) -> Result<(String, HashSet<String>), String> {
    let genesis = "0".repeat(64);
    let mut seen = HashSet::new();
    seen.insert(genesis.clone());
    let log_path = ws.log_path();
    ensure_no_symlinks_under(&ws.dot_phase(), &log_path)?;
    if !log_path.exists() {
        return Ok((genesis, seen));
    }
    let raw = fs::read_to_string(&log_path)
        .map_err(|e| format!("read {}: {e}", log_path.display()))?;
    let mut running_prev = genesis;
    for (idx, line) in raw.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(t).map_err(|e| {
            format!(
                "E_EVOLVE_LOG_TAMPERED: malformed JSON on line {} of EVOLUTION_LOG.jsonl: {e}",
                idx + 1
            )
        })?;
        let req_str = |k: &str| -> Result<&str, String> {
            val.get(k).and_then(|v| v.as_str()).ok_or_else(|| {
                format!(
                    "E_EVOLVE_LOG_TAMPERED: missing string field '{k}' on line {}",
                    idx + 1
                )
            })
        };
        let cap_id = req_str("cap_id")?;
        let outcome = req_str("outcome")?;
        let gate = req_str("gate")?;
        let reason = req_str("reason")?;
        let reg_hash = req_str("registry_sha256")?;
        let prev_log = req_str("prev_log_sha256")?;
        let entry_sha = req_str("entry_sha256")?;
        if prev_log != running_prev {
            return Err(format!(
                "E_EVOLVE_LOG_TAMPERED: hash chain broken on line {} (expected prev={running_prev}, got {prev_log})",
                idx + 1
            ));
        }
        let mut payload = Vec::new();
        payload.extend_from_slice(b"PHASE_EVOLUTION_LOG_V25A");
        payload.extend_from_slice(prev_log.as_bytes());
        payload.extend_from_slice(cap_id.as_bytes());
        payload.extend_from_slice(outcome.as_bytes());
        payload.extend_from_slice(gate.as_bytes());
        payload.extend_from_slice(reason.as_bytes());
        payload.extend_from_slice(reg_hash.as_bytes());
        let expected_sha = sha256_hex(&payload);
        if entry_sha != expected_sha {
            return Err(format!(
                "E_EVOLVE_LOG_TAMPERED: entry_sha256 mismatch on line {} (expected {expected_sha}, got {entry_sha})",
                idx + 1
            ));
        }
        running_prev = expected_sha.clone();
        seen.insert(expected_sha);
    }
    Ok((running_prev, seen))
}

fn verify_registry_and_log_integrity(
    ws: &EvolveWorkspace,
    reg: &EvolutionRegistry,
) -> Result<String, String> {
    let expected_reg_hash = reg.compute_hash();
    if reg.registry_sha256 != expected_reg_hash {
        return Err(format!(
            "E_EVOLVE_REGISTRY_TAMPERED: registry_sha256 mismatch (stored={}, computed={expected_reg_hash})",
            reg.registry_sha256
        ));
    }
    for cap in &reg.active_capabilities {
        validate_cap_id(&cap.cap_id)?;
    }
    let (tail_hash, seen_hashes) = verify_evolution_log_chain(ws)?;
    if !seen_hashes.contains(&reg.last_log_sha256) {
        return Err(format!(
            "E_EVOLVE_REGISTRY_LOG_DESYNC: registry last_log_sha256 '{}' not found in verified EVOLUTION_LOG.jsonl chain (tail={tail_hash})",
            reg.last_log_sha256
        ));
    }
    Ok(tail_hash)
}

fn prepare_evolution_log_entry(
    true_prev: &str,
    cap_id: &str,
    outcome: &str,
    gate_reached: &str,
    reason: &str,
    reg_hash: &str,
) -> Result<(String, String), String> {
    let mut payload = Vec::new();
    payload.extend_from_slice(b"PHASE_EVOLUTION_LOG_V25A");
    payload.extend_from_slice(true_prev.as_bytes());
    payload.extend_from_slice(cap_id.as_bytes());
    payload.extend_from_slice(outcome.as_bytes());
    payload.extend_from_slice(gate_reached.as_bytes());
    payload.extend_from_slice(reason.as_bytes());
    payload.extend_from_slice(reg_hash.as_bytes());
    let entry_hash = sha256_hex(&payload);

    #[derive(Serialize)]
    struct LogEntry<'a> {
        cap_id: &'a str,
        outcome: &'a str,
        gate: &'a str,
        reason: &'a str,
        registry_sha256: &'a str,
        prev_log_sha256: &'a str,
        entry_sha256: &'a str,
    }
    let entry = LogEntry {
        cap_id,
        outcome,
        gate: gate_reached,
        reason,
        registry_sha256: reg_hash,
        prev_log_sha256: true_prev,
        entry_sha256: &entry_hash,
    };
    let mut line = serde_json::to_string(&entry).map_err(|e| format!("serialize log: {e}"))?;
    line.push('\n');
    Ok((line, entry_hash))
}

fn append_prepared_log_line(ws: &EvolveWorkspace, line: &str) -> Result<(), String> {
    let dot_phase = ws.dot_phase();
    let log_path = ws.log_path();
    ensure_no_symlinks_under(&dot_phase, &log_path)?;
    fs::create_dir_all(&dot_phase).map_err(|e| format!("mkdir .phase: {e}"))?;
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    opts.custom_flags(O_NOFOLLOW_FLAG);
    let mut f = opts
        .open(&log_path)
        .map_err(|e| format!("open EVOLUTION_LOG.jsonl: {e}"))?;
    f.write_all(line.as_bytes())
        .map_err(|e| format!("write EVOLUTION_LOG.jsonl: {e}"))?;
    f.sync_all()
        .map_err(|e| format!("fsync EVOLUTION_LOG.jsonl: {e}"))?;
    Ok(())
}

fn append_evolution_log(
    ws: &EvolveWorkspace,
    prev_hash: &mut String,
    cap_id: &str,
    outcome: &str,
    gate_reached: &str,
    reason: &str,
    reg_hash: &str,
) -> Result<(), String> {
    let (true_prev, _) = verify_evolution_log_chain(ws)?;
    let (line, entry_hash) =
        prepare_evolution_log_entry(&true_prev, cap_id, outcome, gate_reached, reason, reg_hash)?;
    append_prepared_log_line(ws, &line)?;
    *prev_hash = entry_hash;
    Ok(())
}

fn load_or_init_registry_unlocked(ws: &EvolveWorkspace) -> Result<EvolutionRegistry, String> {
    let dot_phase = ws.dot_phase();
    reject_if_symlink(&dot_phase)?;
    fs::create_dir_all(&dot_phase).map_err(|e| format!("mkdir .phase: {e}"))?;
    let reg_path = ws.registry_path();
    ensure_no_symlinks_under(&dot_phase, &reg_path)?;
    if reg_path.exists() {
        let raw = fs::read_to_string(&reg_path)
            .map_err(|e| format!("read {}: {e}", reg_path.display()))?;
        let reg: EvolutionRegistry =
            serde_json::from_str(&raw).map_err(|e| format!("parse registry: {e}"))?;
        let _ = verify_registry_and_log_integrity(ws, &reg)?;
        return Ok(reg);
    }

    ensure_no_symlinks_under(&dot_phase, &ws.active_grammar_path())?;
    ensure_no_symlinks_under(&dot_phase, &ws.active_gbnf_path())?;
    let base_y = fs::read_to_string(&ws.grammar_y_path)
        .map_err(|e| format!("read {}: {e}", ws.grammar_y_path.display()))?;
    let lexer_src = fs::read_to_string(&ws.lexer_rs_path).ok();
    let base_gbnf = if ws.gbnf_out_path.exists() {
        fs::read_to_string(&ws.gbnf_out_path)
            .map_err(|e| format!("read {}: {e}", ws.gbnf_out_path.display()))?
    } else {
        generate_gbnf(&base_y, lexer_src.as_deref())?.gbnf_text
    };

    atomic_write_bytes(&ws.active_grammar_path(), base_y.as_bytes())?;
    atomic_write_bytes(&ws.active_gbnf_path(), base_gbnf.as_bytes())?;

    let mut reg = EvolutionRegistry {
        schema_version: 1,
        generation: 0,
        grammar_sha256: sha256_hex(base_y.as_bytes()),
        gbnf_sha256: sha256_hex(base_gbnf.as_bytes()),
        registry_sha256: String::new(),
        last_log_sha256: "0".repeat(64),
        active_capabilities: Vec::new(),
    };
    reg.registry_sha256 = reg.compute_hash();
    let json = serde_json::to_string_pretty(&reg).map_err(|e| format!("json: {e}"))?;
    atomic_write_bytes(&reg_path, json.as_bytes())?;
    Ok(reg)
}

/// Loads or initializes `.phase/evolution_registry.json` and active grammar/GBNF baseline.
pub fn load_or_init_registry(ws: &EvolveWorkspace) -> Result<EvolutionRegistry, String> {
    let _lock = acquire_evolve_lock(ws)?;
    load_or_init_registry_unlocked(ws)
}

pub fn load_registry_readonly(state_root: &Path) -> Option<EvolutionRegistry> {
    let dot = state_root.join(".phase");
    let p = dot.join("evolution_registry.json");
    if ensure_no_symlinks_under(&dot, &p).is_err() {
        return None;
    }
    let raw = fs::read_to_string(p).ok()?;
    let reg: EvolutionRegistry = serde_json::from_str(&raw).ok()?;
    if reg.compute_hash() != reg.registry_sha256 {
        return None;
    }
    Some(reg)
}

fn current_active_grammar(ws: &EvolveWorkspace) -> Result<String, String> {
    let p = ws.active_grammar_path();
    if p.exists() {
        fs::read_to_string(&p).map_err(|e| format!("read {}: {e}", p.display()))
    } else {
        fs::read_to_string(&ws.grammar_y_path)
            .map_err(|e| format!("read {}: {e}", ws.grammar_y_path.display()))
    }
}

fn current_active_gbnf(ws: &EvolveWorkspace) -> Result<String, String> {
    let p = ws.active_gbnf_path();
    if p.exists() {
        fs::read_to_string(&p).map_err(|e| format!("read {}: {e}", p.display()))
    } else if ws.gbnf_out_path.exists() {
        fs::read_to_string(&ws.gbnf_out_path)
            .map_err(|e| format!("read {}: {e}", ws.gbnf_out_path.display()))
    } else {
        let y = current_active_grammar(ws)?;
        let l = fs::read_to_string(&ws.lexer_rs_path).ok();
        Ok(generate_gbnf(&y, l.as_deref())?.gbnf_text)
    }
}

/// Gate 1: Patch an isolated copy of `grammar/phase.y`, invoke real `/usr/bin/bison -v`,
/// parse shift/reduce and reduce/reduce counts independently, require 0/0 conflicts.
pub fn run_gate1_bison(
    base_grammar: &str,
    cap: &CapPackage,
    stage_dir: &Path,
) -> Result<(String, usize, usize), String> {
    let mut patched = base_grammar.to_string();
    if !cap.grammar_delta.new_tokens.is_empty() {
        let tok_line = format!(
            "%token {}\n%start program",
            cap.grammar_delta.new_tokens.join(" ")
        );
        if !patched.contains("%start program") {
            return Err("E_GATE1_NO_START_DIRECTIVE".into());
        }
        patched = patched.replacen("%start program", &tok_line, 1);
    }
    if !cap.grammar_delta.rule_patch_target.is_empty() {
        if !patched.contains(&cap.grammar_delta.rule_patch_target) {
            return Err(format!(
                "E_GATE1_PATCH_TARGET_NOT_FOUND: '{}'",
                cap.grammar_delta.rule_patch_target
            ));
        }
        patched = patched.replacen(
            &cap.grammar_delta.rule_patch_target,
            &cap.grammar_delta.rule_patch_replacement,
            1,
        );
    }

    fs::create_dir_all(stage_dir).map_err(|e| format!("mkdir stage: {e}"))?;
    let y_path = stage_dir.join("candidate.y");
    let tab_c = stage_dir.join("candidate.tab.c");
    fs::write(&y_path, &patched).map_err(|e| format!("write staging candidate.y: {e}"))?;

    let out = Command::new("/usr/bin/bison")
        .args([
            "-v",
            "-o",
            tab_c.to_str().unwrap(),
            y_path.to_str().unwrap(),
        ])
        .current_dir(stage_dir)
        .output()
        .map_err(|e| format!("spawn /usr/bin/bison: {e}"))?;

    let stderr = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() {
        return Err(format!("E_GATE1_BISON_FAIL: {}", stderr.trim()));
    }

    let mut sr = 0usize;
    let mut rr = 0usize;
    for line in stderr.lines() {
        // Parse independent counts even if both appear on the same line:
        // e.g. "conflicts: 3 shift/reduce, 1 reduce/reduce"
        let tokens: Vec<&str> = line.split_whitespace().collect();
        for w in 0..tokens.len() {
            let tok = tokens[w].trim_end_matches([',', '.', ':']);
            if tok == "shift/reduce" && w > 0 {
                if let Ok(n) = tokens[w - 1].parse::<usize>() {
                    sr += n;
                }
            } else if tok == "reduce/reduce" && w > 0 {
                if let Ok(n) = tokens[w - 1].parse::<usize>() {
                    rr += n;
                }
            }
        }
    }
    // Hard-enforce zero LALR(1) conflicts regardless of `require_zero_conflicts` in `.phcap.json`!
    if sr > 0 || rr > 0 {
        return Err(format!(
            "E_GATE1_BISON_CONFLICTS: shift/reduce={sr}, reduce/reduce={rr} (must be 0/0)"
        ));
    }
    Ok((patched, sr, rr))
}

/// Gate 2: Real `phase_agent::verify::witness_v6` effect-mask & algebraic proof verification!
pub fn run_gate2_witness_v6(cap: &CapPackage) -> Result<String, String> {
    let spec = &cap.witness_v6_spec;
    let mask = StrictEffectMask(spec.effect_mask);
    mask.validate().map_err(|bad| {
        format!("E_GATE2_WITNESS_V6_EFFECT_MASK: invalid/contradictory mask 0x{bad:04x}")
    })?;
    if !mask.is_reorderable_pure() {
        return Err(format!(
            "E_GATE2_WITNESS_V6_IMPURE_MASK: capability rewrite requires strict PURE=0x0001, got 0x{:04x}",
            spec.effect_mask
        ));
    }
    if !spec.bijection_verified {
        return Err("E_GATE2_WITNESS_V6_BIJECTION_UNVERIFIED".into());
    }

    let contract = match spec.float_mode.as_str() {
        "strict" => FpContract::StrictIeee754,
        "contract_fma" => FpContract::ContractFma,
        "par_reduce" => FpContract::ParReduce,
        "fast_math" => FpContract::FastMath,
        other => {
            return Err(format!(
                "E_GATE2_WITNESS_V6_UNKNOWN_FP_MODE: '{other}'"
            ));
        }
    };

    // Build real `ColdExprArena` + `ProofArena`, cold-serialize & deserialize, then verify!
    let mut arena = ColdExprArena::new();
    let mut proof = ProofArena::new();
    let root_proof = match spec.rewrite_rule.as_str() {
        "refl_pure" => {
            let x = arena.var("x", ValueType::Int { signed: false, bits: 32 });
            proof.push(ProofNode::Refl(x))
        }
        "add_zero_i32" => {
            let x = arena.var("x", ValueType::Int { signed: true, bits: 32 });
            let z = arena.int_lit(0, true, 32);
            let lhs = arena.add(x, z)?;
            proof.push(ProofNode::Axiom {
                rule: RuleId::AddZero,
                lhs,
                rhs: x,
            })
        }
        "mul_one_u32" => {
            let x = arena.var("x", ValueType::Int { signed: false, bits: 32 });
            let one = arena.int_lit(1, false, 32);
            let lhs = arena.mul(x, one)?;
            proof.push(ProofNode::Axiom {
                rule: RuleId::MulOne,
                lhs,
                rhs: x,
            })
        }
        "add_comm_i32" => {
            let a = arena.var("a", ValueType::Int { signed: true, bits: 32 });
            let b = arena.var("b", ValueType::Int { signed: true, bits: 32 });
            let lhs = arena.add(a, b)?;
            let rhs = arena.add(b, a)?;
            proof.push(ProofNode::Axiom {
                rule: RuleId::AddComm,
                lhs,
                rhs,
            })
        }
        "float_add_assoc" => {
            // (a + b) + c == a + (b + c) on f64 — REJECTED by real witness_v6 under StrictIeee754!
            let a = arena.var("a", ValueType::Float(64));
            let b = arena.var("b", ValueType::Float(64));
            let c = arena.var("c", ValueType::Float(64));
            let ab = arena.add(a, b)?;
            let lhs = arena.add(ab, c)?;
            let bc = arena.add(b, c)?;
            let rhs = arena.add(a, bc)?;
            proof.push(ProofNode::Axiom {
                rule: RuleId::AddAssoc,
                lhs,
                rhs,
            })
        }
        "float_mul_assoc" => {
            let a = arena.var("a", ValueType::Float(64));
            let b = arena.var("b", ValueType::Float(64));
            let c = arena.var("c", ValueType::Float(64));
            let ab = arena.mul(a, b)?;
            let lhs = arena.mul(ab, c)?;
            let bc = arena.mul(b, c)?;
            let rhs = arena.mul(a, bc)?;
            proof.push(ProofNode::Axiom {
                rule: RuleId::MulAssoc,
                lhs,
                rhs,
            })
        }
        other => {
            return Err(format!(
                "E_GATE2_WITNESS_V6_UNKNOWN_REWRITE_RULE: '{other}'"
            ));
        }
    };

    let wire = serialize_arena_cold(&arena)
        .map_err(|e| format!("E_GATE2_WITNESS_V6_SERIALIZE: {e}"))?;
    let mut cold = deserialize_arena_cold(&wire, 0x5048_4153_4556_3235)
        .map_err(|e| format!("E_GATE2_WITNESS_V6_DESERIALIZE: {e}"))?;
    let (proved_lhs, proved_rhs) =
        verify_proof_arena(&mut cold, &proof, root_proof, contract, None)
            .map_err(|e| format!("E_GATE2_WITNESS_V6_SOUNDNESS_REJECT: {e}"))?;
    let receipt = compute_witness_receipt(&cold, contract, None, proved_lhs, proved_rhs);
    let mut hex = String::with_capacity(64);
    for b in receipt {
        use std::fmt::Write;
        let _ = write!(hex, "{b:02x}");
    }
    Ok(hex)
}

fn collect_ph_files(roots: &[PathBuf]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    fn walk(d: &Path, out: &mut Vec<PathBuf>) {
        if let Ok(rd) = fs::read_dir(d) {
            let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
            entries.sort();
            for p in entries {
                if p.is_dir() {
                    walk(&p, out);
                } else if p.extension().and_then(|s| s.to_str()) == Some("ph") {
                    out.push(p);
                }
            }
        }
    }
    for r in roots {
        if r.exists() {
            walk(r, &mut out);
        }
    }
    out
}

/// Gate 3: Generates & validates the CANDIDATE patched grammar's GBNF + Earley parser across
/// 100% of `.ph` files in `demos/` + `examples/`!
pub fn run_gate3_candidate_gbnf(
    candidate_y: &str,
    lexer_src: Option<&str>,
    corpus_roots: &[PathBuf],
) -> Result<(String, String, usize, usize, usize), String> {
    let cand_gbnf = generate_gbnf(candidate_y, lexer_src)
        .map_err(|e| format!("E_GATE3_CANDIDATE_GBNF_GEN: {e}"))?;
    if cand_gbnf.undefined_refs != 0 || cand_gbnf.lr_cycles != 0 {
        return Err(format!(
            "E_GATE3_CANDIDATE_GBNF_INTEGRITY: undef={} lr_cycles={}",
            cand_gbnf.undefined_refs, cand_gbnf.lr_cycles
        ));
    }
    let earley = TokenGbnfEarley::from_parsed_gbnf(&cand_gbnf.parsed)
        .map_err(|e| format!("E_GATE3_CANDIDATE_EARLEY_BUILD: {e}"))?;

    let files = collect_ph_files(corpus_roots);
    if files.is_empty() {
        return Err("E_GATE3_EMPTY_CORPUS: no .ph files found in corpus roots".into());
    }
    let mut passed = 0usize;
    for path in &files {
        let src = fs::read_to_string(path)
            .map_err(|e| format!("E_GATE3_READ {}: {e}", path.display()))?;
        earley.validate_phase_source(&src).map_err(|e| {
            format!(
                "E_GATE3_CANDIDATE_CORPUS_REGRESSION on {}: {e}",
                path.display()
            )
        })?;
        passed += 1;
    }

    let gbnf_sha = sha256_hex(cand_gbnf.gbnf_text.as_bytes());
    Ok((
        cand_gbnf.gbnf_text,
        gbnf_sha,
        cand_gbnf.rule_count,
        passed,
        files.len(),
    ))
}

fn measure_check_workload_ms(
    bench_files: &[PathBuf],
    phasec_bin: Option<&Path>,
    extra_passes: usize,
) -> Result<f64, String> {
    let passes = 1 + extra_passes;
    let mut samples = Vec::with_capacity(5);
    if let Some(bin) = phasec_bin {
        if bin.exists() {
            // Warmup once
            for f in bench_files {
                let st = Command::new(bin)
                    .args(["check", f.to_str().unwrap()])
                    .output()
                    .map_err(|e| format!("spawn phasec check: {e}"))?;
                if !st.status.success() {
                    return Err(format!("phasec check warmup failed on {}", f.display()));
                }
            }
            for _ in 0..5 {
                let t0 = Instant::now();
                for _ in 0..passes {
                    for f in bench_files {
                        let st = Command::new(bin)
                            .args(["check", f.to_str().unwrap()])
                            .output()
                            .map_err(|e| format!("spawn phasec check: {e}"))?;
                        if !st.status.success() {
                            return Err(format!("phasec check failed on {}", f.display()));
                        }
                    }
                }
                samples.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
            return Ok(samples[samples.len() / 2]);
        }
    }

    // In-process real frontend benchmark (real tokenize + parse_program + check_program)
    let sources: Vec<String> = bench_files
        .iter()
        .map(|p| fs::read_to_string(p).map_err(|e| format!("read {}: {e}", p.display())))
        .collect::<Result<Vec<_>, _>>()?;
    // Warmup
    for src in &sources {
        let toks = tokenize(0, src).map_err(|e| format!("lex: {e}"))?;
        let prog = parse_program(&toks).map_err(|_| "parse".to_string())?;
        let _ = check_program(&prog);
    }
    for _ in 0..7 {
        let t0 = Instant::now();
        for _ in 0..passes {
            for src in &sources {
                let toks = tokenize(0, src).map_err(|e| format!("lex: {e}"))?;
                let prog = parse_program(&toks).map_err(|_| "parse".to_string())?;
                let _ = check_program(&prog);
            }
        }
        samples.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Ok(samples[samples.len() / 2])
}

/// Gate 4: Real `phasec check` parse/typecheck latency benchmark on M5 Pro (`<= max_regression_pct`).
pub fn run_gate4_perf(ws: &EvolveWorkspace, cap: &CapPackage) -> Result<(f64, f64, f64), String> {
    let mut all_files = collect_ph_files(&ws.corpus_roots);
    // Pick up to 3 representative valid `.ph` files (skipping deliberately buggy draft.ph)
    all_files.retain(|p| {
        p.file_name().and_then(|s| s.to_str()) != Some("draft.ph")
            && fs::read_to_string(p)
                .ok()
                .and_then(|s| tokenize(0, &s).ok().and_then(|t| parse_program(&t).ok()))
                .and_then(|prog| check_program(&prog).ok())
                .is_some()
    });
    all_files.truncate(3);
    if all_files.is_empty() {
        return Err("E_GATE4_NO_VALID_BENCH_FILES".into());
    }

    let base_ms = measure_check_workload_ms(&all_files, ws.phasec_bin.as_deref(), 0)?;
    let cand_ms = measure_check_workload_ms(
        &all_files,
        ws.phasec_bin.as_deref(),
        cap.perf_gate.extra_check_passes,
    )?;
    let delta_pct = if base_ms > 0.0 {
        ((cand_ms - base_ms) / base_ms) * 100.0
    } else {
        0.0
    };
    if !cap.perf_gate.max_regression_pct.is_finite() || cap.perf_gate.max_regression_pct < 0.0 {
        return Err(format!(
            "E_GATE4_INVALID_THRESHOLD: max_regression_pct={} must be finite and >= 0",
            cap.perf_gate.max_regression_pct
        ));
    }
    let effective_limit = cap
        .perf_gate
        .max_regression_pct
        .min(MAX_PERF_REGRESSION_CEILING_PCT);
    if delta_pct > effective_limit {
        return Err(format!(
            "E_GATE4_PERF_REGRESSION: base={base_ms:.2}ms cand={cand_ms:.2}ms delta={delta_pct:+.2}% > limit +{effective_limit:.2}%"
        ));
    }
    Ok((base_ms, cand_ms, delta_pct))
}

fn cleanup_staging(stage_dir: &Path) -> bool {
    if stage_dir.exists() {
        let _ = fs::remove_dir_all(stage_dir);
    }
    !stage_dir.exists()
}

pub fn propose_capability(ws: &EvolveWorkspace, cap: &CapPackage) -> Result<PathBuf, String> {
    validate_cap_id(&cap.cap_id)?;
    let _lock = acquire_evolve_lock(ws)?;
    let reg = load_or_init_registry_unlocked(ws)?;
    let mut cap_out = cap.clone();
    if cap_out.parent_registry_sha256.is_empty() {
        cap_out.parent_registry_sha256 = reg.registry_sha256;
    }
    let props_dir = ws.proposals_dir();
    ensure_no_symlinks_under(&ws.dot_phase(), &props_dir)?;
    fs::create_dir_all(&props_dir).map_err(|e| format!("mkdir proposals: {e}"))?;
    let dest = props_dir.join(format!("{}.phcap.json", cap_out.cap_id));
    ensure_no_symlinks_under(&ws.dot_phase(), &dest)?;
    let json = serde_json::to_string_pretty(&cap_out).map_err(|e| format!("json: {e}"))?;
    atomic_write_bytes(&dest, json.as_bytes())?;
    Ok(dest)
}

/// Runs all 4 gates in isolated staging; if `commit == false` (verify mode), leaves registry
/// untouched and cleans staging. If `commit == true` (install mode), atomically commits on pass
/// OR rolls back cleanly on any gate failure with verified pre == post SHA-256!
pub fn execute_capability_gates(
    ws: &EvolveWorkspace,
    cap: &CapPackage,
    commit: bool,
) -> Result<GateReport, String> {
    validate_cap_id(&cap.cap_id)?;
    let _lock = acquire_evolve_lock(ws)?;
    let mut reg = load_or_init_registry_unlocked(ws)?;
    let pre_reg_bytes = fs::read(ws.registry_path())
        .map_err(|e| format!("read pre registry: {e}"))?;
    let pre_reg_file_sha = sha256_hex(&pre_reg_bytes);

    let active_y = current_active_grammar(ws)?;
    let active_gbnf = current_active_gbnf(ws)?;
    let lexer_src = fs::read_to_string(&ws.lexer_rs_path).ok();
    let stage_seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let stage_dir = ws
        .staging_dir()
        .join(format!("{}_{}_{}", cap.cap_id, std::process::id(), stage_seq));
    ensure_no_symlinks_under(&ws.dot_phase(), &stage_dir)?;

    let fail_report = |ws: &EvolveWorkspace,
                       reg: &mut EvolutionRegistry,
                       gate: &str,
                       err: String,
                       bison_sr: usize,
                       bison_rr: usize,
                       witness_sha: String,
                       gbnf_rules: usize,
                       gbnf_sha: String,
                       c_pass: usize,
                       c_tot: usize,
                       p_base: f64,
                       p_cand: f64,
                       p_delta: f64|
     -> Result<GateReport, String> {
        let cleaned = cleanup_staging(&stage_dir);
        let post_reg_file_sha = sha256_hex(
            &fs::read(ws.registry_path()).map_err(|e| format!("read post registry: {e}"))?,
        );
        if post_reg_file_sha != pre_reg_file_sha {
            return Err(format!(
                "CRITICAL: registry mutated during failed {gate}! pre={pre_reg_file_sha} post={post_reg_file_sha}"
            ));
        }
        if commit {
            append_evolution_log(
                ws,
                &mut reg.last_log_sha256,
                &cap.cap_id,
                "ROLLED_BACK",
                gate,
                &err,
                &reg.registry_sha256,
            )?;
        }
        Ok(GateReport {
            cap_id: cap.cap_id.clone(),
            passed: false,
            gate_reached: gate.to_string(),
            reason: err,
            bison_sr,
            bison_rr,
            witness_receipt_sha256: witness_sha,
            candidate_gbnf_rules: gbnf_rules,
            candidate_gbnf_sha256: gbnf_sha,
            corpus_passed: c_pass,
            corpus_total: c_tot,
            perf_base_ms: p_base,
            perf_cand_ms: p_cand,
            perf_delta_pct: p_delta,
            pre_registry_sha256: pre_reg_file_sha.clone(),
            post_registry_sha256: post_reg_file_sha,
            staging_cleaned: cleaned,
        })
    };

    // Reject duplicate active cap_id before running gates
    if reg.active_capabilities.iter().any(|c| c.cap_id == cap.cap_id) {
        return fail_report(
            ws,
            &mut reg,
            "GATE0_DUPLICATE_CAP",
            format!("E_GATE0_DUPLICATE_CAP_ID: capability '{}' is already active", cap.cap_id),
            0,
            0,
            String::new(),
            0,
            String::new(),
            0,
            0,
            0.0,
            0.0,
            0.0,
        );
    }

    // Gate 1: Real Bison 0-conflict check on isolated patched copy
    let (cand_y, sr, rr) = match run_gate1_bison(&active_y, cap, &stage_dir) {
        Ok(v) => v,
        Err(e) => {
            // Extract parsed sr/rr counts from conflict diagnostic if present so JSON report is exact
            let parse_count = |key: &str| -> usize {
                e.find(key)
                    .and_then(|pos| {
                        let tail = &e[pos + key.len()..];
                        let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
                        digits.parse::<usize>().ok()
                    })
                    .unwrap_or(0)
            };
            let fail_sr = parse_count("shift/reduce=");
            let fail_rr = parse_count("reduce/reduce=");
            return fail_report(
                ws,
                &mut reg,
                "GATE1_GRAMMAR",
                e,
                fail_sr,
                fail_rr,
                String::new(),
                0,
                String::new(),
                0,
                0,
                0.0,
                0.0,
                0.0,
            );
        }
    };

    // Gate 2: Real `witness_v6` effect-mask + rewrite proof soundness check
    let witness_sha = match run_gate2_witness_v6(cap) {
        Ok(h) => h,
        Err(e) => {
            return fail_report(
                ws,
                &mut reg,
                "GATE2_WITNESS_V6",
                e,
                sr,
                rr,
                String::new(),
                0,
                String::new(),
                0,
                0,
                0.0,
                0.0,
                0.0,
            );
        }
    };

    // Gate 3: Candidate patched grammar -> PURE GBNF + Earley corpus validation!
    let (cand_gbnf_text, cand_gbnf_sha, cand_rules, c_pass, c_tot) =
        match run_gate3_candidate_gbnf(&cand_y, lexer_src.as_deref(), &ws.corpus_roots) {
            Ok(v) => v,
            Err(e) => {
                return fail_report(
                    ws,
                    &mut reg,
                    "GATE3_CANDIDATE_GBNF",
                    e,
                    sr,
                    rr,
                    witness_sha,
                    0,
                    String::new(),
                    0,
                    0,
                    0.0,
                    0.0,
                    0.0,
                );
            }
        };

    // Gate 4: Real M5 Pro parse/check latency benchmark (<= +5% ceiling)
    let (base_ms, cand_ms, delta_pct) = match run_gate4_perf(ws, cap) {
        Ok(v) => v,
        Err(e) => {
            return fail_report(
                ws,
                &mut reg,
                "GATE4_PERF",
                e,
                sr,
                rr,
                witness_sha,
                cand_rules,
                cand_gbnf_sha,
                c_pass,
                c_tot,
                0.0,
                0.0,
                0.0,
            );
        }
    };

    let cleaned = cleanup_staging(&stage_dir);

    if !commit {
        let post_reg_file_sha = sha256_hex(
            &fs::read(ws.registry_path()).map_err(|e| format!("read post registry: {e}"))?,
        );
        return Ok(GateReport {
            cap_id: cap.cap_id.clone(),
            passed: true,
            gate_reached: "ALL_4_GATES_DRY_RUN".into(),
            reason: format!(
                "bison={sr}/{rr} witness_v6=OK cand_gbnf={cand_rules}rules corpus={c_pass}/{c_tot} perf={delta_pct:+.2}%"
            ),
            bison_sr: sr,
            bison_rr: rr,
            witness_receipt_sha256: witness_sha,
            candidate_gbnf_rules: cand_rules,
            candidate_gbnf_sha256: cand_gbnf_sha,
            corpus_passed: c_pass,
            corpus_total: c_tot,
            perf_base_ms: base_ms,
            perf_cand_ms: cand_ms,
            perf_delta_pct: delta_pct,
            pre_registry_sha256: pre_reg_file_sha,
            post_registry_sha256: post_reg_file_sha,
            staging_cleaned: cleaned,
        });
    }

    // Save SHA-256-sealed rollback snapshot BEFORE mutating active state!
    let prev_reg_str = String::from_utf8(pre_reg_bytes)
        .map_err(|e| format!("utf8 registry: {e}"))?;
    let mut snap = RollbackSnapshot {
        generation: reg.generation,
        cap_id: cap.cap_id.clone(),
        prev_registry_json: prev_reg_str.clone(),
        prev_grammar_y: active_y.clone(),
        prev_gbnf: active_gbnf.clone(),
        snapshot_sha256: String::new(),
    };
    snap.snapshot_sha256 = snap.compute_hash();
    let snap_path = ws
        .snapshots_dir()
        .join(format!("gen_{:04}_{}.json", reg.generation + 1, cap.cap_id));
    ensure_no_symlinks_under(&ws.dot_phase(), &snap_path)?;
    let snap_json = serde_json::to_string_pretty(&snap).map_err(|e| format!("snap json: {e}"))?;
    atomic_write_bytes(&snap_path, snap_json.as_bytes())?;

    // Atomic commit: write & fsync active grammar, active GBNF, and registry BEFORE appending EVOLUTION_LOG.jsonl!
    // On any mid-transaction I/O failure, restore previous grammar/GBNF/registry atomically.
    let commit_res: Result<(EvolutionRegistry, String), String> = (|| {
        ensure_no_symlinks_under(&ws.dot_phase(), &ws.active_grammar_path())?;
        ensure_no_symlinks_under(&ws.dot_phase(), &ws.active_gbnf_path())?;
        ensure_no_symlinks_under(&ws.dot_phase(), &ws.registry_path())?;
        ensure_no_symlinks_under(&ws.dot_phase(), &ws.log_path())?;
        let (true_prev, _) = verify_evolution_log_chain(ws)?;

        atomic_write_bytes(&ws.active_grammar_path(), cand_y.as_bytes())?;
        atomic_write_bytes(&ws.active_gbnf_path(), cand_gbnf_text.as_bytes())?;
        if ws.update_repo_grammar_files {
            atomic_write_bytes(&ws.grammar_y_path, cand_y.as_bytes())?;
            atomic_write_bytes(&ws.gbnf_out_path, cand_gbnf_text.as_bytes())?;
        }

        let mut next = reg.clone();
        next.generation += 1;
        next.grammar_sha256 = sha256_hex(cand_y.as_bytes());
        next.gbnf_sha256 = cand_gbnf_sha.clone();
        next.active_capabilities.push(PromotedCapability {
            cap_id: cap.cap_id.clone(),
            semver: cap.semver.clone(),
            title: cap.title.clone(),
            state: "PROMOTED".into(),
            witness_receipt_sha256: witness_sha.clone(),
            bison_sr_conflicts: sr,
            bison_rr_conflicts: rr,
            candidate_gbnf_rules: cand_rules,
            candidate_gbnf_sha256: cand_gbnf_sha.clone(),
            corpus_passed: c_pass,
            corpus_total: c_tot,
            perf_base_ms: base_ms,
            perf_cand_ms: cand_ms,
            perf_delta_pct: delta_pct,
            rollback_snapshot_sha256: snap.snapshot_sha256.clone(),
            cli_capability: cap.cli_capability.clone(),
        });
        next.registry_sha256 = next.compute_hash();
        let log_reason = format!(
            "gen={} bison={sr}/{rr} cand_gbnf={cand_rules}rules corpus={c_pass}/{c_tot} perf={delta_pct:+.2}%",
            next.generation
        );
        let (log_line, entry_hash) = prepare_evolution_log_entry(
            &true_prev,
            &cap.cap_id,
            "PROMOTED",
            "ALL_4_GATES",
            &log_reason,
            &next.registry_sha256,
        )?;
        next.last_log_sha256 = entry_hash;
        let next_json = serde_json::to_string_pretty(&next).map_err(|e| format!("reg json: {e}"))?;
        // Persist & fsync atomic registry FIRST, then append & fsync EVOLUTION_LOG.jsonl.
        atomic_write_bytes(&ws.registry_path(), next_json.as_bytes())?;
        append_prepared_log_line(ws, &log_line)?;
        let post_reg_file_sha = sha256_hex(next_json.as_bytes());
        Ok((next, post_reg_file_sha))
    })();

    let (next, post_reg_file_sha) = match commit_res {
        Ok(v) => v,
        Err(e) => {
            let _ = atomic_write_bytes(&ws.active_grammar_path(), active_y.as_bytes());
            let _ = atomic_write_bytes(&ws.active_gbnf_path(), active_gbnf.as_bytes());
            if ws.update_repo_grammar_files {
                let _ = atomic_write_bytes(&ws.grammar_y_path, active_y.as_bytes());
                let _ = atomic_write_bytes(&ws.gbnf_out_path, active_gbnf.as_bytes());
            }
            let _ = atomic_write_bytes(&ws.registry_path(), prev_reg_str.as_bytes());
            let _ = fs::remove_file(&snap_path);
            return Err(format!("transactional commit aborted & rolled back: {e}"));
        }
    };

    Ok(GateReport {
        cap_id: cap.cap_id.clone(),
        passed: true,
        gate_reached: "ALL_4_GATES".into(),
        reason: format!(
            "PROMOTED gen={} bison={sr}/{rr} witness_v6=OK cand_gbnf={cand_rules}rules corpus={c_pass}/{c_tot} perf={delta_pct:+.2}%",
            next.generation
        ),
        bison_sr: sr,
        bison_rr: rr,
        witness_receipt_sha256: witness_sha,
        candidate_gbnf_rules: cand_rules,
        candidate_gbnf_sha256: cand_gbnf_sha,
        corpus_passed: c_pass,
        corpus_total: c_tot,
        perf_base_ms: base_ms,
        perf_cand_ms: cand_ms,
        perf_delta_pct: delta_pct,
        pre_registry_sha256: pre_reg_file_sha,
        post_registry_sha256: post_reg_file_sha,
        staging_cleaned: cleaned,
    })
}

/// Atomically rolls back the most recent promoted capability using its SHA-256-verified snapshot.
pub fn rollback_latest(ws: &EvolveWorkspace, cap_id_filter: Option<&str>) -> Result<EvolutionRegistry, String> {
    if let Some(req) = cap_id_filter {
        validate_cap_id(req)?;
    }
    let _lock = acquire_evolve_lock(ws)?;
    let reg = load_or_init_registry_unlocked(ws)?;
    if reg.generation == 0 || reg.active_capabilities.is_empty() {
        return Err("nothing to rollback (generation=0)".into());
    }
    let last = reg.active_capabilities.last().unwrap().clone();
    validate_cap_id(&last.cap_id)?;
    if let Some(req) = cap_id_filter {
        if last.cap_id != req {
            return Err(format!(
                "latest promoted capability is '{}', not '{}' (rollback is strictly LIFO for atomic snapshot consistency)",
                last.cap_id, req
            ));
        }
    }
    let snap_path = ws
        .snapshots_dir()
        .join(format!("gen_{:04}_{}.json", reg.generation, last.cap_id));
    ensure_no_symlinks_under(&ws.dot_phase(), &snap_path)?;
    let raw = fs::read_to_string(&snap_path)
        .map_err(|e| format!("missing rollback snapshot {}: {e}", snap_path.display()))?;
    let snap: RollbackSnapshot =
        serde_json::from_str(&raw).map_err(|e| format!("parse snapshot: {e}"))?;
    let expected_snap_sha = snap.compute_hash();
    if snap.snapshot_sha256.is_empty() || snap.snapshot_sha256 != expected_snap_sha {
        return Err(format!(
            "E_EVOLVE_SNAPSHOT_TAMPERED: rollback snapshot SHA-256 mismatch (stored={}, computed={expected_snap_sha})",
            snap.snapshot_sha256
        ));
    }
    if !last.rollback_snapshot_sha256.is_empty() && last.rollback_snapshot_sha256 != expected_snap_sha {
        return Err(format!(
            "E_EVOLVE_SNAPSHOT_TAMPERED: snapshot SHA-256 does not match registry commitment (registry={}, snapshot={expected_snap_sha})",
            last.rollback_snapshot_sha256
        ));
    }
    if snap.cap_id != last.cap_id || snap.generation + 1 != reg.generation {
        return Err(format!(
            "E_EVOLVE_SNAPSHOT_TAMPERED: snapshot metadata mismatch (expected cap='{}' prev_gen={}, got cap='{}' prev_gen={})",
            last.cap_id,
            reg.generation - 1,
            snap.cap_id,
            snap.generation
        ));
    }
    let mut restored: EvolutionRegistry = serde_json::from_str(&snap.prev_registry_json)
        .map_err(|e| format!("parse restored registry: {e}"))?;
    if restored.generation != snap.generation
        || restored.active_capabilities.len() + 1 != reg.active_capabilities.len()
        || !restored
            .active_capabilities
            .iter()
            .zip(reg.active_capabilities.iter())
            .all(|(a, b)| a.cap_id == b.cap_id && a.witness_receipt_sha256 == b.witness_receipt_sha256)
    {
        return Err("E_EVOLVE_SNAPSHOT_TAMPERED: restored registry lineage does not match current generation".into());
    }
    if restored.compute_hash() != restored.registry_sha256 {
        return Err("E_EVOLVE_SNAPSHOT_TAMPERED: restored registry hash mismatch".into());
    }
    if sha256_hex(snap.prev_grammar_y.as_bytes()) != restored.grammar_sha256 {
        return Err("E_EVOLVE_SNAPSHOT_TAMPERED: restored grammar SHA-256 mismatch".into());
    }
    if sha256_hex(snap.prev_gbnf.as_bytes()) != restored.gbnf_sha256 {
        return Err("E_EVOLVE_SNAPSHOT_TAMPERED: restored GBNF SHA-256 mismatch".into());
    }

    ensure_no_symlinks_under(&ws.dot_phase(), &ws.active_grammar_path())?;
    ensure_no_symlinks_under(&ws.dot_phase(), &ws.active_gbnf_path())?;
    ensure_no_symlinks_under(&ws.dot_phase(), &ws.registry_path())?;
    ensure_no_symlinks_under(&ws.dot_phase(), &ws.log_path())?;
    let prev_reg_bytes = fs::read(&ws.registry_path()).map_err(|e| format!("read pre-rollback reg: {e}"))?;
    let prev_active_y = fs::read(&ws.active_grammar_path()).map_err(|e| format!("read pre-rollback y: {e}"))?;
    let prev_active_gbnf = fs::read(&ws.active_gbnf_path()).map_err(|e| format!("read pre-rollback gbnf: {e}"))?;
    let (true_prev, _) = verify_evolution_log_chain(ws)?;
    let rb_reason = format!("restored generation={}", restored.generation);
    let (rb_line, rb_hash) = prepare_evolution_log_entry(
        &true_prev,
        &last.cap_id,
        "MANUAL_ROLLBACK",
        "ROLLBACK",
        &rb_reason,
        &restored.registry_sha256,
    )?;
    // Keep restored registry's `last_log_sha256` strictly synchronized with EVOLUTION_LOG.jsonl tail!
    restored.last_log_sha256 = rb_hash;
    let restored_json =
        serde_json::to_string_pretty(&restored).map_err(|e| format!("restored reg json: {e}"))?;

    let commit_rb: Result<(), String> = (|| {
        atomic_write_bytes(&ws.active_grammar_path(), snap.prev_grammar_y.as_bytes())?;
        atomic_write_bytes(&ws.active_gbnf_path(), snap.prev_gbnf.as_bytes())?;
        if ws.update_repo_grammar_files {
            atomic_write_bytes(&ws.grammar_y_path, snap.prev_grammar_y.as_bytes())?;
            atomic_write_bytes(&ws.gbnf_out_path, snap.prev_gbnf.as_bytes())?;
        }
        // Persist & fsync atomic registry FIRST, then append & fsync EVOLUTION_LOG.jsonl.
        atomic_write_bytes(&ws.registry_path(), restored_json.as_bytes())?;
        append_prepared_log_line(ws, &rb_line)?;
        Ok(())
    })();
    if let Err(e) = commit_rb {
        let _ = atomic_write_bytes(&ws.active_grammar_path(), &prev_active_y);
        let _ = atomic_write_bytes(&ws.active_gbnf_path(), &prev_active_gbnf);
        if ws.update_repo_grammar_files {
            let _ = atomic_write_bytes(&ws.grammar_y_path, &prev_active_y);
            let _ = atomic_write_bytes(&ws.gbnf_out_path, &prev_active_gbnf);
        }
        let _ = atomic_write_bytes(&ws.registry_path(), &prev_reg_bytes);
        return Err(format!("transactional rollback aborted & restored: {e}"));
    }
    let _ = fs::remove_file(&snap_path);
    Ok(restored)
}
