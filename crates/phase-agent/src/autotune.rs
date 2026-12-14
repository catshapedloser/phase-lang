use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use phase_ast::*;
use phase_codegen::{CompileOptions, Target, compile_to_executable, emit_llvm_ir_with_options};
use phase_hir::{TypedHir, check_program};
use phase_lexer::tokenize;
use phase_parser::parse_program;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::patch::{PatchOp, PatchRequest, apply_patch, decode_phpt, encode_phpt};
use crate::verify::verify_program;

#[derive(Debug, Error)]
pub enum AutotuneError {
    #[error("lexer error: {0}")]
    Lex(String),
    #[error("parse error: {0}")]
    Parse(String),
    #[error("HIR error: {0}")]
    Hir(String),
    #[error("verification error: {0}")]
    Verify(String),
    #[error("codegen error: {0}")]
    Codegen(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("baseline execution failed: {0}")]
    BaselineFailed(String),
}

// ============================================================================
// ScheduleConfig, BackendKind & Transactional PHPT Runtime Module
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum BackendKind {
    ScalarBaseline = 0,
    Neon1T = 1,
    CpuGcd = 2,
    CpuSme2_1T = 3,
    CpuSme2Gcd = 4,
    MetalMsl = 5,
    MetalMps = 6,
    MetalGpu = 7,
}

impl BackendKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::ScalarBaseline),
            1 => Some(Self::Neon1T),
            2 => Some(Self::CpuGcd),
            3 => Some(Self::CpuSme2_1T),
            4 => Some(Self::CpuSme2Gcd),
            5 => Some(Self::MetalMsl),
            6 => Some(Self::MetalMps),
            7 => Some(Self::MetalGpu),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduleConfig {
    pub backend: BackendKind,
    pub tile: u16,
    pub unroll: u8,
    pub soa_fuse: u8,
    pub requires_assume: bool,
    pub faulty_inject: bool,
}

impl ScheduleConfig {
    pub fn to_phase_attrs(&self) -> Vec<String> {
        let mut attrs = Vec::new();
        match self.backend {
            BackendKind::ScalarBaseline => {}
            BackendKind::Neon1T => {
                attrs.push("#simd(4)".to_string());
            }
            BackendKind::CpuGcd => {
                attrs.push("#simd".to_string());
                attrs.push("#schedule(\"cpu_gcd\")".to_string());
            }
            BackendKind::CpuSme2_1T => {
                attrs.push("#simd".to_string());
                attrs.push("#schedule(\"sme2_1t\")".to_string());
            }
            BackendKind::CpuSme2Gcd => {
                attrs.push("#simd".to_string());
                attrs.push("#schedule(\"sme2_gcd\")".to_string());
            }
            BackendKind::MetalMsl => {
                attrs.push("#gpu".to_string());
                attrs.push("#schedule(\"metal_msl\")".to_string());
            }
            BackendKind::MetalMps => {
                attrs.push("#gpu".to_string());
                attrs.push("#schedule(\"metal_mps\")".to_string());
            }
            BackendKind::MetalGpu => {
                attrs.push("#gpu".to_string());
                attrs.push("#schedule(\"metal_gpu\")".to_string());
            }
        }
        if self.tile > 1 {
            attrs.push(format!("#tile({}, {})", self.tile, self.tile));
        }
        if self.unroll > 1 {
            attrs.push(format!("#unroll({})", self.unroll));
        }
        if self.soa_fuse > 0 {
            attrs.push(format!("#fuse({})", self.soa_fuse));
        }
        if self.requires_assume {
            attrs.push("#assume_contracts".to_string());
        }
        attrs
    }

    pub fn label(&self) -> String {
        let b = match self.backend {
            BackendKind::ScalarBaseline => "Scalar",
            BackendKind::Neon1T => "NEON-1T",
            BackendKind::CpuGcd => "CPU-GCD",
            BackendKind::CpuSme2_1T => "SME2-1T",
            BackendKind::CpuSme2Gcd => "SME2-GCD",
            BackendKind::MetalMsl => "Metal-MSL",
            BackendKind::MetalMps => "Metal-MPS",
            BackendKind::MetalGpu => "Metal-GPU",
        };
        format!(
            "{b}(t={},u={},f={},asm={})",
            self.tile,
            self.unroll,
            self.soa_fuse,
            u8::from(self.requires_assume)
        )
    }
}

pub struct PhirRuntimeModule {
    pub node_id: u32,
    pub active: ScheduleConfig,
    pub commits: usize,
    pub rollbacks: usize,
    pub crc_rejects: usize,
    pub oracle_rejects: usize,
}

impl PhirRuntimeModule {
    pub fn new(node_id: u32, initial: ScheduleConfig) -> Self {
        Self {
            node_id,
            active: initial,
            commits: 0,
            rollbacks: 0,
            crc_rejects: 0,
            oracle_rejects: 0,
        }
    }

    /// Applies a 23-byte `PHPT` wire patch transactionally:
    /// - Rejects invalid/corrupted CRC-32C patches without mutating `active`.
    /// - Rolls back `active` to `prev` if `eval_and_oracle` returns `Err`.
    pub fn transact_patch<F>(&mut self, wire_patch: &[u8], eval_and_oracle: F) -> Result<f64, String>
    where
        F: FnOnce(ScheduleConfig) -> Result<f64, String>,
    {
        let (nid, cand) = match decode_phpt(wire_patch) {
            Ok(v) => v,
            Err(e) => {
                self.crc_rejects += 1;
                return Err(e.to_string());
            }
        };
        if nid != self.node_id {
            self.crc_rejects += 1;
            return Err(format!(
                "PHPT node_id mismatch: expected {}, got {nid}",
                self.node_id
            ));
        }
        let prev = self.active;
        self.active = cand;
        match eval_and_oracle(cand) {
            Ok(ms) => {
                self.commits += 1;
                Ok(ms)
            }
            Err(e) => {
                self.active = prev;
                self.rollbacks += 1;
                self.oracle_rejects += 1;
                Err(e)
            }
        }
    }
}

// ============================================================================
// Static-IR-Prior Optimistic Contextual LinTS (25-dim Conjugate Gaussian)
// ============================================================================

pub const FEAT_DIM: usize = 25;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StaticIrProfile {
    pub work_ops: f64,
    pub is_gemm: bool,
    pub has_soa: bool,
    pub has_indirect_index: bool,
    pub is_quantum: bool,
    pub is_tensor_mpo: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkloadContext {
    pub log_work_norm: f64,
    pub parallel_viable: f64,
    pub is_gemm: f64,
    pub has_soa: f64,
    pub has_indirect_index: f64,
    pub is_quantum: f64,
    pub is_tensor_mpo: f64,
}

impl WorkloadContext {
    pub fn from_static_ir(ir: StaticIrProfile) -> Self {
        let log2_ops = ir.work_ops.max(1.0).log2();
        let log10_ops = ir.work_ops.max(1.0).log10();
        Self {
            log_work_norm: ((log2_ops - 27.0) / 6.0).clamp(-2.0, 2.0),
            parallel_viable: ((log10_ops - 4.0) / 2.0).clamp(0.0, 1.0),
            is_gemm: if ir.is_gemm { 1.0 } else { 0.0 },
            has_soa: if ir.has_soa { 1.0 } else { 0.0 },
            has_indirect_index: if ir.has_indirect_index { 1.0 } else { 0.0 },
            is_quantum: if ir.is_quantum { 1.0 } else { 0.0 },
            is_tensor_mpo: if ir.is_tensor_mpo { 1.0 } else { 0.0 },
        }
    }
}

pub fn build_features(ctx: WorkloadContext, cfg: ScheduleConfig) -> [f64; FEAT_DIM] {
    let is_scalar = if cfg.backend == BackendKind::ScalarBaseline { 1.0 } else { 0.0 };
    let is_neon1t = if cfg.backend == BackendKind::Neon1T { 1.0 } else { 0.0 };
    let is_cpu_gcd = if cfg.backend == BackendKind::CpuGcd { 1.0 } else { 0.0 };
    let is_sme2_1t = if cfg.backend == BackendKind::CpuSme2_1T { 1.0 } else { 0.0 };
    let is_sme2_gcd = if cfg.backend == BackendKind::CpuSme2Gcd { 1.0 } else { 0.0 };
    let is_msl = if cfg.backend == BackendKind::MetalMsl { 1.0 } else { 0.0 };
    let is_metal_gpu = if cfg.backend == BackendKind::MetalGpu { 1.0 } else { 0.0 };
    let is_mps_pure = if cfg.backend == BackendKind::MetalMps && cfg.soa_fuse == 3 { 1.0 } else { 0.0 };
    let is_mps_hybrid = if cfg.backend == BackendKind::MetalMps && cfg.soa_fuse != 3 { 1.0 } else { 0.0 };

    let small_gemm = if ctx.log_work_norm < 0.0 { ctx.is_gemm } else { 0.0 };
    let large_gemm = if ctx.log_work_norm >= 0.0 { ctx.is_gemm } else { 0.0 };
    let non_gemm = 1.0 - ctx.is_gemm;

    let tile_log = (cfg.tile.max(1) as f64).log2() / 4.0;
    let unroll_log = (cfg.unroll.max(1) as f64).log2() / 2.0;
    let fuse_norm = (cfg.soa_fuse as f64) / 3.0;
    let assume_f = if cfg.requires_assume { 1.0 } else { 0.0 };

    [
        ctx.is_gemm,
        is_scalar,
        is_neon1t,
        is_cpu_gcd * non_gemm * ctx.parallel_viable,
        is_cpu_gcd * (ctx.is_gemm + 0.1 * non_gemm * (1.0 - ctx.parallel_viable)),
        is_sme2_1t * small_gemm,
        is_sme2_gcd * small_gemm,
        (is_msl + 0.5 * is_metal_gpu + 0.75 * (is_mps_pure + is_mps_hybrid)) * small_gemm,
        is_sme2_1t * (large_gemm + 0.25 * non_gemm),
        is_sme2_gcd * (large_gemm + 0.25 * non_gemm),
        is_msl * (large_gemm + 0.05 * small_gemm + 0.5 * non_gemm),
        is_mps_pure * (large_gemm + 0.05 * small_gemm + 0.25 * non_gemm)
            + is_mps_hybrid * (0.5 * large_gemm + 0.03 * small_gemm + 0.15 * non_gemm),
        is_metal_gpu * (large_gemm + 0.05 * small_gemm + 0.5 * non_gemm),
        tile_log * (non_gemm * ctx.parallel_viable.max(0.1) + 0.25 * ctx.is_gemm),
        tile_log * is_sme2_gcd * large_gemm,
        unroll_log * (non_gemm + 0.5 * ctx.is_gemm),
        fuse_norm * (non_gemm + 0.25 * ctx.is_gemm),
        fuse_norm * (is_sme2_1t + is_sme2_gcd) * large_gemm,
        ctx.has_indirect_index.max(0.1) * assume_f,
        ctx.has_soa * fuse_norm,
        ctx.is_tensor_mpo * 0.5 * (fuse_norm + is_cpu_gcd),
        ctx.is_quantum * 0.5 * (fuse_norm + is_cpu_gcd),
        (tile_log * tile_log) * (non_gemm * ctx.parallel_viable.max(0.1) + 0.25 * ctx.is_gemm),
        non_gemm,
        (is_msl + 0.75 * is_metal_gpu + is_mps_pure + is_mps_hybrid) * large_gemm * ctx.log_work_norm,
    ]
}

pub fn static_ir_prior_mu0() -> [f64; FEAT_DIM] {
    [
        0.00,  // 0: GEMM domain intercept
        -0.25, // 1: unoptimized scalar baseline
        0.10,  // 2: 1T SIMD vectorization
        0.35,  // 3: multi-core GCD parallelism on large non-GEMM loops
        0.15,  // 4: multi-core portable CPU GEMM
        0.45,  // 5: 1T matrix engine on small GEMM
        0.30,  // 6: multi-core matrix engine on small GEMM
        -0.10, // 7: GPU launch overhead on tiny GEMM
        0.25,  // 8: 1T matrix engine on large GEMM
        0.45,  // 9: multi-core matrix engine on large GEMM
        0.40,  // 10: custom GPU shader on large GEMM
        0.60,  // 11: vendor GPU matrix engine on large GEMM
        0.30,  // 12: heterogeneous row-split GPU+CPU on large GEMM
        0.28,  // 13: linear multi-core concurrency gain (Amdahl/Roofline slope)
        0.08,  // 14: multi-core SME2 chunking
        0.05,  // 15: loop unrolling ILP
        0.15,  // 16: general pass fusion
        0.08,  // 17: specialized fixed-SVL SME2 fast path
        0.25,  // 18: `requires -> llvm.assume` indirect gather SIMD unlock
        0.30,  // 19: Hot/Cold SoA + pass fusion for ECS memory-bandwidth loops
        0.30,  // 20: zero-pack tensor-train contraction + parallelism
        0.30,  // 21: fused quantum statevector permutation/FCMA + parallelism
        -0.22, // 22: quadratic concurrency saturation curvature (Roofline BW/contention knee)
        0.00,  // 23: non-GEMM domain intercept
        0.20,  // 24: Roofline arithmetic-intensity GPU scaling above 512^3 crossover
    ]
}

#[derive(Clone, Copy)]
struct Rng64 {
    s: u64,
}

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self { s: seed }
    }
    fn next_u64(&mut self) -> u64 {
        self.s = self.s.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        (((self.next_u64() >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
    }
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

pub struct ContextualLinTS {
    a_mat: [[f64; FEAT_DIM]; FEAT_DIM],
    b_vec: [f64; FEAT_DIM],
    pub nu: f64,
    rng: Rng64,
}

impl ContextualLinTS {
    pub fn new(lambda: f64, nu: f64, seed: u64) -> Self {
        let mut a_mat = [[0.0f64; FEAT_DIM]; FEAT_DIM];
        for i in 0..FEAT_DIM {
            a_mat[i][i] = lambda;
        }
        Self {
            a_mat,
            b_vec: [0.0; FEAT_DIM],
            nu,
            rng: Rng64::new(seed),
        }
    }

    pub fn with_static_ir_prior(lambda: f64, nu: f64, seed: u64) -> Self {
        let mu0 = static_ir_prior_mu0();
        let mut a_mat = [[0.0f64; FEAT_DIM]; FEAT_DIM];
        let mut b_vec = [0.0f64; FEAT_DIM];
        for i in 0..FEAT_DIM {
            a_mat[i][i] = lambda;
            b_vec[i] = lambda * mu0[i];
        }
        Self {
            a_mat,
            b_vec,
            nu,
            rng: Rng64::new(seed),
        }
    }

    pub fn observe(&mut self, phi: &[f64; FEAT_DIM], reward: f64) {
        if !reward.is_finite() || phi.iter().any(|x| !x.is_finite()) {
            return;
        }
        for i in 0..FEAT_DIM {
            self.b_vec[i] += reward * phi[i];
            for j in 0..FEAT_DIM {
                self.a_mat[i][j] += phi[i] * phi[j];
            }
        }
    }

    fn cholesky(&self) -> [[f64; FEAT_DIM]; FEAT_DIM] {
        let mut l = [[0.0f64; FEAT_DIM]; FEAT_DIM];
        for i in 0..FEAT_DIM {
            for j in 0..=i {
                let mut sum = self.a_mat[i][j];
                for k in 0..j {
                    sum -= l[i][k] * l[j][k];
                }
                if i == j {
                    l[i][j] = sum.max(1e-12).sqrt();
                } else {
                    l[i][j] = sum / l[j][j];
                }
            }
        }
        l
    }

    fn sample_mu_and_theta(&mut self) -> ([f64; FEAT_DIM], [f64; FEAT_DIM]) {
        let l = self.cholesky();
        let mut y = [0.0f64; FEAT_DIM];
        for i in 0..FEAT_DIM {
            let mut s = self.b_vec[i];
            for k in 0..i {
                s -= l[i][k] * y[k];
            }
            y[i] = s / l[i][i];
        }
        let mut mu = [0.0f64; FEAT_DIM];
        for i in (0..FEAT_DIM).rev() {
            let mut s = y[i];
            for k in (i + 1)..FEAT_DIM {
                s -= l[k][i] * mu[k];
            }
            mu[i] = s / l[i][i];
        }
        for i in 0..FEAT_DIM {
            y[i] += self.nu * self.rng.next_normal();
        }
        let mut theta = [0.0f64; FEAT_DIM];
        for i in (0..FEAT_DIM).rev() {
            let mut s = y[i];
            for k in (i + 1)..FEAT_DIM {
                s -= l[k][i] * theta[k];
            }
            theta[i] = s / l[i][i];
        }
        (mu, theta)
    }

    pub fn select_next(
        &mut self,
        ctx: WorkloadContext,
        candidates: &[ScheduleConfig],
        tried_or_banned: &[bool],
    ) -> Option<usize> {
        let (mu, theta) = self.sample_mu_and_theta();
        let mut best_idx = None;
        let mut best_score = f64::NEG_INFINITY;
        for (idx, &cfg) in candidates.iter().enumerate() {
            if tried_or_banned[idx] {
                continue;
            }
            let phi = build_features(ctx, cfg);
            let mut mean_s = 0.0f64;
            let mut ts_s = 0.0f64;
            for d in 0..FEAT_DIM {
                mean_s += mu[d] * phi[d];
                ts_s += theta[d] * phi[d];
            }
            let score = mean_s.max(ts_s);
            if score > best_score {
                best_score = score;
                best_idx = Some(idx);
            }
        }
        best_idx
    }
}

// ============================================================================
// Static IR Feature Extraction from Phase AST + TypedHir
// ============================================================================

pub fn extract_static_ir_profile(prog: &Program, hir: &TypedHir) -> StaticIrProfile {
    let mut is_gemm = false;
    let mut has_soa = false;
    let mut has_indirect_index = false;
    let mut is_quantum = false;
    let mut is_tensor_mpo = false;
    let mut has_par = false;
    let mut alloc_count = 0usize;
    let mut loop_depth_max = 0usize;
    let mut total_resolved_work = 0.0f64;

    for ty in hir.node_types.values() {
        if ty.is_quantum() {
            is_quantum = true;
        }
        if matches!(ty, phase_hir::HirType::Mps { .. }) {
            is_tensor_mpo = true;
        }
    }

    let mut consts: HashMap<String, f64> = HashMap::new();
    let mut fn_map: HashMap<String, &FnDecl> = HashMap::new();
    for item in &prog.items {
        match &item.body {
            ItemBody::Const { name, value, .. } => {
                if let Some(v) = eval_static_const_f64(value, &consts) {
                    consts.insert(name.clone(), v);
                }
            }
            ItemBody::Fn(f) => {
                fn_map.insert(f.sig.name.clone(), f);
            }
            ItemBody::QKernel(_) => is_quantum = true,
            ItemBody::SoaTable(_) => has_soa = true,
            _ => {}
        }
    }

    let mut called_fns: HashSet<String> = HashSet::new();
    for item in &prog.items {
        if let ItemBody::Fn(f) = &item.body {
            let mut env = consts.clone();
            let mut idx_vars = HashSet::new();
            let mut visited = HashSet::new();
            visited.insert(f.sig.name.clone());
            let slice_params = f
                .sig
                .params
                .iter()
                .filter(|p| {
                    matches!(
                        &p.ty.base,
                        BaseType::Ref { inner, .. }
                            if matches!(inner.as_ref(), RefInner::Slice { .. })
                    )
                })
                .count();
            if slice_params >= 3 {
                has_soa = true;
            }
            let _ops = inspect_block_ir(
                &f.body,
                0,
                &mut env,
                &mut idx_vars,
                &fn_map,
                &mut visited,
                &mut Some(&mut called_fns),
                &mut is_gemm,
                &mut has_indirect_index,
                &mut is_quantum,
                &mut is_tensor_mpo,
                &mut has_par,
                &mut alloc_count,
                &mut loop_depth_max,
            );
        }
    }
    if alloc_count >= 3 {
        has_soa = true;
    }

    for item in &prog.items {
        if let ItemBody::Fn(f) = &item.body {
            if called_fns.contains(&f.sig.name) && f.sig.name != "main" {
                continue;
            }
            let mut env = consts.clone();
            let mut idx_vars = HashSet::new();
            let mut visited = HashSet::new();
            visited.insert(f.sig.name.clone());
            let mut dummy_gemm = false;
            let mut dummy_ind = false;
            let mut dummy_q = false;
            let mut dummy_mpo = false;
            let mut dummy_par = false;
            let mut dummy_allocs = 0usize;
            let mut dummy_depth = 0usize;
            let ops = inspect_block_ir(
                &f.body,
                0,
                &mut env,
                &mut idx_vars,
                &fn_map,
                &mut visited,
                &mut None,
                &mut dummy_gemm,
                &mut dummy_ind,
                &mut dummy_q,
                &mut dummy_mpo,
                &mut dummy_par,
                &mut dummy_allocs,
                &mut dummy_depth,
            );
            total_resolved_work += ops;
        }
    }

    if loop_depth_max >= 3 && !is_quantum {
        is_gemm = true;
    }
    let work_ops = if total_resolved_work > 0.0 {
        total_resolved_work
    } else if is_gemm {
        512.0 * 512.0 * 512.0
    } else if has_par {
        1_000_000.0
    } else {
        1_000_000.0
    };

    StaticIrProfile {
        work_ops,
        is_gemm,
        has_soa,
        has_indirect_index,
        is_quantum,
        is_tensor_mpo,
    }
}

fn eval_static_const_f64(e: &Expr, env: &HashMap<String, f64>) -> Option<f64> {
    match &e.kind {
        ExprKind::Literal(Literal::Int { value, .. }) => Some(*value as f64),
        ExprKind::Literal(Literal::Float { value, .. }) => Some(*value),
        ExprKind::Path(p) if p.segments.len() == 1 => env.get(&p.segments[0]).copied(),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => eval_static_const_f64(expr, env).map(|v| -v),
        ExprKind::Cast { expr, .. } => eval_static_const_f64(expr, env),
        ExprKind::Binary { op, lhs, rhs } => {
            let l = eval_static_const_f64(lhs, env)?;
            let r = eval_static_const_f64(rhs, env)?;
            match op {
                BinOp::Add => Some(l + r),
                BinOp::Sub => Some(l - r),
                BinOp::Mul => Some(l * r),
                BinOp::Div if r != 0.0 => Some(l / r),
                _ => None,
            }
        }
        _ => None,
    }
}

fn expr_contains_index(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Index { .. } => true,
        ExprKind::Unary { expr, .. } | ExprKind::Cast { expr, .. } => expr_contains_index(expr),
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Range { start: lhs, end: rhs, .. } => {
            expr_contains_index(lhs) || expr_contains_index(rhs)
        }
        ExprKind::Call { callee, args, .. } => {
            expr_contains_index(callee) || args.iter().any(|a| expr_contains_index(&a.value))
        }
        _ => false,
    }
}

fn expr_references_any(e: &Expr, vars: &HashSet<String>) -> bool {
    match &e.kind {
        ExprKind::Path(p) if p.segments.len() == 1 => vars.contains(&p.segments[0]),
        ExprKind::Index { .. } => true,
        ExprKind::Unary { expr, .. } | ExprKind::Cast { expr, .. } => {
            expr_references_any(expr, vars)
        }
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Range { start: lhs, end: rhs, .. } => {
            expr_references_any(lhs, vars) || expr_references_any(rhs, vars)
        }
        ExprKind::Call { callee, args, .. } => {
            expr_references_any(callee, vars)
                || args.iter().any(|a| expr_references_any(&a.value, vars))
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn inspect_block_ir(
    blk: &Block,
    depth: usize,
    env: &mut HashMap<String, f64>,
    idx_vars: &mut HashSet<String>,
    fn_map: &HashMap<String, &FnDecl>,
    visited_fns: &mut HashSet<String>,
    called_out: &mut Option<&mut HashSet<String>>,
    is_gemm: &mut bool,
    has_indirect: &mut bool,
    is_quantum: &mut bool,
    is_tensor_mpo: &mut bool,
    has_par: &mut bool,
    allocs: &mut usize,
    max_depth: &mut usize,
) -> f64 {
    *max_depth = (*max_depth).max(depth);
    let mut ops = 0.0f64;
    for s in &blk.stmts {
        match s {
            Stmt::ParFor { iter, body, .. } | Stmt::For { iter, body, .. } => {
                if matches!(s, Stmt::ParFor { .. }) {
                    *has_par = true;
                }
                let iter_ops = inspect_expr_ir(
                    iter,
                    depth,
                    env,
                    idx_vars,
                    fn_map,
                    visited_fns,
                    called_out,
                    is_gemm,
                    has_indirect,
                    is_quantum,
                    is_tensor_mpo,
                    has_par,
                    allocs,
                    max_depth,
                );
                let trip = match &iter.kind {
                    ExprKind::Range { start, end, .. } => {
                        let lo = eval_static_const_f64(start, env).unwrap_or(0.0);
                        if let Some(hi) = eval_static_const_f64(end, env) {
                            (hi - lo).max(0.0)
                        } else if depth > 0 {
                            16.0
                        } else {
                            0.0
                        }
                    }
                    _ => 0.0,
                };
                let body_ops = inspect_block_ir(
                    body,
                    depth + 1,
                    env,
                    idx_vars,
                    fn_map,
                    visited_fns,
                    called_out,
                    is_gemm,
                    has_indirect,
                    is_quantum,
                    is_tensor_mpo,
                    has_par,
                    allocs,
                    max_depth,
                );
                ops += iter_ops + trip * body_ops.max(1.0);
            }
            Stmt::ParBlock { body, .. } | Stmt::Unsafe { body, .. } | Stmt::While { body, .. } => {
                if matches!(s, Stmt::ParBlock { .. }) {
                    *has_par = true;
                }
                ops += inspect_block_ir(
                    body,
                    depth + 1,
                    env,
                    idx_vars,
                    fn_map,
                    visited_fns,
                    called_out,
                    is_gemm,
                    has_indirect,
                    is_quantum,
                    is_tensor_mpo,
                    has_par,
                    allocs,
                    max_depth,
                );
            }
            Stmt::Tail(ts) => {
                ops += inspect_tail_ir(
                    ts,
                    depth,
                    env,
                    idx_vars,
                    fn_map,
                    visited_fns,
                    called_out,
                    is_gemm,
                    has_indirect,
                    is_quantum,
                    is_tensor_mpo,
                    has_par,
                    allocs,
                    max_depth,
                );
            }
        }
    }
    if let Some(t) = &blk.tail {
        ops += inspect_tail_ir(
            t,
            depth,
            env,
            idx_vars,
            fn_map,
            visited_fns,
            called_out,
            is_gemm,
            has_indirect,
            is_quantum,
            is_tensor_mpo,
            has_par,
            allocs,
            max_depth,
        );
    }
    ops
}

#[allow(clippy::too_many_arguments)]
fn inspect_tail_ir(
    ts: &TailStmt,
    depth: usize,
    env: &mut HashMap<String, f64>,
    idx_vars: &mut HashSet<String>,
    fn_map: &HashMap<String, &FnDecl>,
    visited_fns: &mut HashSet<String>,
    called_out: &mut Option<&mut HashSet<String>>,
    is_gemm: &mut bool,
    has_indirect: &mut bool,
    is_quantum: &mut bool,
    is_tensor_mpo: &mut bool,
    has_par: &mut bool,
    allocs: &mut usize,
    max_depth: &mut usize,
) -> f64 {
    match ts {
        TailStmt::Let { pattern, init, .. } => {
            let ops = inspect_expr_ir(
                init,
                depth,
                env,
                idx_vars,
                fn_map,
                visited_fns,
                called_out,
                is_gemm,
                has_indirect,
                is_quantum,
                is_tensor_mpo,
                has_par,
                allocs,
                max_depth,
            );
            if let PatternKind::Path(p) = &pattern.kind {
                if p.segments.len() == 1 {
                    let vname = &p.segments[0];
                    if let Some(val) = eval_static_const_f64(init, env) {
                        env.insert(vname.clone(), val);
                    } else {
                        env.remove(vname);
                    }
                    if expr_contains_index(init) {
                        idx_vars.insert(vname.clone());
                    } else {
                        idx_vars.remove(vname);
                    }
                }
            }
            ops
        }
        TailStmt::Assign { lhs, rhs, .. } => {
            let l_ops = inspect_expr_ir(
                lhs,
                depth,
                env,
                idx_vars,
                fn_map,
                visited_fns,
                called_out,
                is_gemm,
                has_indirect,
                is_quantum,
                is_tensor_mpo,
                has_par,
                allocs,
                max_depth,
            );
            let r_ops = inspect_expr_ir(
                rhs,
                depth,
                env,
                idx_vars,
                fn_map,
                visited_fns,
                called_out,
                is_gemm,
                has_indirect,
                is_quantum,
                is_tensor_mpo,
                has_par,
                allocs,
                max_depth,
            );
            if let ExprKind::Path(p) = &lhs.kind {
                if p.segments.len() == 1 {
                    env.remove(&p.segments[0]);
                    if expr_contains_index(rhs) {
                        idx_vars.insert(p.segments[0].clone());
                    }
                }
            }
            l_ops + r_ops
        }
        TailStmt::Return { value: Some(v), .. } | TailStmt::Break { value: Some(v), .. } => {
            inspect_expr_ir(
                v,
                depth,
                env,
                idx_vars,
                fn_map,
                visited_fns,
                called_out,
                is_gemm,
                has_indirect,
                is_quantum,
                is_tensor_mpo,
                has_par,
                allocs,
                max_depth,
            )
        }
        TailStmt::Expr(e) => inspect_expr_ir(
            e,
            depth,
            env,
            idx_vars,
            fn_map,
            visited_fns,
            called_out,
            is_gemm,
            has_indirect,
            is_quantum,
            is_tensor_mpo,
            has_par,
            allocs,
            max_depth,
        ),
        _ => 0.0,
    }
}

#[allow(clippy::too_many_arguments)]
fn inspect_expr_ir(
    e: &Expr,
    depth: usize,
    env: &mut HashMap<String, f64>,
    idx_vars: &mut HashSet<String>,
    fn_map: &HashMap<String, &FnDecl>,
    visited_fns: &mut HashSet<String>,
    called_out: &mut Option<&mut HashSet<String>>,
    is_gemm: &mut bool,
    has_indirect: &mut bool,
    is_quantum: &mut bool,
    is_tensor_mpo: &mut bool,
    has_par: &mut bool,
    allocs: &mut usize,
    max_depth: &mut usize,
) -> f64 {
    match &e.kind {
        ExprKind::Alloc { .. } => {
            *allocs += 1;
            0.0
        }
        ExprKind::QRegNew { .. } => {
            *is_quantum = true;
            0.0
        }
        ExprKind::MpsNew { .. } | ExprKind::TensorContract { .. } => {
            *is_tensor_mpo = true;
            0.0
        }
        ExprKind::Binary { op, lhs, rhs } => {
            if *op == BinOp::MatMul {
                *is_gemm = true;
            }
            inspect_expr_ir(
                lhs,
                depth,
                env,
                idx_vars,
                fn_map,
                visited_fns,
                called_out,
                is_gemm,
                has_indirect,
                is_quantum,
                is_tensor_mpo,
                has_par,
                allocs,
                max_depth,
            ) + inspect_expr_ir(
                rhs,
                depth,
                env,
                idx_vars,
                fn_map,
                visited_fns,
                called_out,
                is_gemm,
                has_indirect,
                is_quantum,
                is_tensor_mpo,
                has_par,
                allocs,
                max_depth,
            )
        }
        ExprKind::Index { target, indices } => {
            let mut ops = 0.0;
            for idx in indices {
                if expr_references_any(idx, idx_vars) {
                    *has_indirect = true;
                }
                ops += inspect_expr_ir(
                    idx,
                    depth,
                    env,
                    idx_vars,
                    fn_map,
                    visited_fns,
                    called_out,
                    is_gemm,
                    has_indirect,
                    is_quantum,
                    is_tensor_mpo,
                    has_par,
                    allocs,
                    max_depth,
                );
            }
            ops + inspect_expr_ir(
                target,
                depth,
                env,
                idx_vars,
                fn_map,
                visited_fns,
                called_out,
                is_gemm,
                has_indirect,
                is_quantum,
                is_tensor_mpo,
                has_par,
                allocs,
                max_depth,
            )
        }
        ExprKind::Block(b) | ExprKind::Region { body: b, .. } => inspect_block_ir(
            b,
            depth,
            env,
            idx_vars,
            fn_map,
            visited_fns,
            called_out,
            is_gemm,
            has_indirect,
            is_quantum,
            is_tensor_mpo,
            has_par,
            allocs,
            max_depth,
        ),
        ExprKind::If { .. } => {
            let mut frames = Vec::new();
            let mut cur = e;
            let mut e_ops = loop {
                let ExprKind::If {
                    cond,
                    then_block,
                    else_branch,
                } = &cur.kind
                else {
                    break inspect_expr_ir(
                        cur,
                        depth,
                        env,
                        idx_vars,
                        fn_map,
                        visited_fns,
                        called_out,
                        is_gemm,
                        has_indirect,
                        is_quantum,
                        is_tensor_mpo,
                        has_par,
                        allocs,
                        max_depth,
                    );
                };
                let c_ops = inspect_expr_ir(
                    cond,
                    depth,
                    env,
                    idx_vars,
                    fn_map,
                    visited_fns,
                    called_out,
                    is_gemm,
                    has_indirect,
                    is_quantum,
                    is_tensor_mpo,
                    has_par,
                    allocs,
                    max_depth,
                );
                let t_ops = inspect_block_ir(
                    then_block,
                    depth,
                    env,
                    idx_vars,
                    fn_map,
                    visited_fns,
                    called_out,
                    is_gemm,
                    has_indirect,
                    is_quantum,
                    is_tensor_mpo,
                    has_par,
                    allocs,
                    max_depth,
                );
                frames.push((c_ops, t_ops));
                match else_branch {
                    Some(ElseBranch::Block(b)) => {
                        break inspect_block_ir(
                            b,
                            depth,
                            env,
                            idx_vars,
                            fn_map,
                            visited_fns,
                            called_out,
                            is_gemm,
                            has_indirect,
                            is_quantum,
                            is_tensor_mpo,
                            has_par,
                            allocs,
                            max_depth,
                        );
                    }
                    Some(ElseBranch::If(e2)) => {
                        cur = e2;
                    }
                    None => break 0.0,
                }
            };
            for (c_ops, t_ops) in frames.into_iter().rev() {
                e_ops = c_ops + t_ops.max(e_ops);
            }
            e_ops
        }
        ExprKind::ParReduce { init, iter, body, .. } => {
            *has_par = true;
            let i_ops = inspect_expr_ir(
                init,
                depth,
                env,
                idx_vars,
                fn_map,
                visited_fns,
                called_out,
                is_gemm,
                has_indirect,
                is_quantum,
                is_tensor_mpo,
                has_par,
                allocs,
                max_depth,
            );
            let it_ops = inspect_expr_ir(
                iter,
                depth,
                env,
                idx_vars,
                fn_map,
                visited_fns,
                called_out,
                is_gemm,
                has_indirect,
                is_quantum,
                is_tensor_mpo,
                has_par,
                allocs,
                max_depth,
            );
            let trip = match &iter.kind {
                ExprKind::Range { start, end, .. } => {
                    let lo = eval_static_const_f64(start, env).unwrap_or(0.0);
                    eval_static_const_f64(end, env)
                        .map(|hi| (hi - lo).max(0.0))
                        .unwrap_or(if depth > 0 { 16.0 } else { 0.0 })
                }
                _ => 0.0,
            };
            let b_ops = inspect_block_ir(
                body,
                depth + 1,
                env,
                idx_vars,
                fn_map,
                visited_fns,
                called_out,
                is_gemm,
                has_indirect,
                is_quantum,
                is_tensor_mpo,
                has_par,
                allocs,
                max_depth,
            );
            i_ops + it_ops + trip * b_ops.max(1.0)
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::FieldAccess { target: inner, .. }
        | ExprKind::Closure { body: inner, .. } => inspect_expr_ir(
            inner,
            depth,
            env,
            idx_vars,
            fn_map,
            visited_fns,
            called_out,
            is_gemm,
            has_indirect,
            is_quantum,
            is_tensor_mpo,
            has_par,
            allocs,
            max_depth,
        ),
        ExprKind::Call { callee, args, .. } => {
            let mut ops = inspect_expr_ir(
                callee,
                depth,
                env,
                idx_vars,
                fn_map,
                visited_fns,
                called_out,
                is_gemm,
                has_indirect,
                is_quantum,
                is_tensor_mpo,
                has_par,
                allocs,
                max_depth,
            );
            for a in args {
                ops += inspect_expr_ir(
                    &a.value,
                    depth,
                    env,
                    idx_vars,
                    fn_map,
                    visited_fns,
                    called_out,
                    is_gemm,
                    has_indirect,
                    is_quantum,
                    is_tensor_mpo,
                    has_par,
                    allocs,
                    max_depth,
                );
            }
            if let ExprKind::Path(p) = &callee.kind {
                if p.segments.len() == 1 {
                    let fname = &p.segments[0];
                    if let Some(co) = called_out.as_deref_mut() {
                        co.insert(fname.clone());
                    }
                    if let Some(&callee_fn) = fn_map.get(fname) {
                        if visited_fns.insert(fname.clone()) {
                            let mut callee_env = HashMap::new();
                            for (param, arg) in callee_fn.sig.params.iter().zip(args.iter()) {
                                if let Some(val) = eval_static_const_f64(&arg.value, env) {
                                    callee_env.insert(param.name.clone(), val);
                                }
                            }
                            let mut callee_idx_vars = HashSet::new();
                            ops += inspect_block_ir(
                                &callee_fn.body,
                                0,
                                &mut callee_env,
                                &mut callee_idx_vars,
                                fn_map,
                                visited_fns,
                                called_out,
                                is_gemm,
                                has_indirect,
                                is_quantum,
                                is_tensor_mpo,
                                has_par,
                                allocs,
                                max_depth,
                            );
                            visited_fns.remove(fname);
                        }
                    }
                }
            }
            ops
        }
        ExprKind::Tuple(es) | ExprKind::Array(es) => es
            .iter()
            .map(|x| {
                inspect_expr_ir(
                    x,
                    depth,
                    env,
                    idx_vars,
                    fn_map,
                    visited_fns,
                    called_out,
                    is_gemm,
                    has_indirect,
                    is_quantum,
                    is_tensor_mpo,
                    has_par,
                    allocs,
                    max_depth,
                )
            })
            .sum(),
        _ => 0.0,
    }
}

// ============================================================================
// NaN-Safe Differential Output Oracle & Live Native Autotuner
// ============================================================================

fn is_nonfinite_token(tok: &str) -> bool {
    let lower = tok.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "nan" | "+nan" | "-nan" | "inf" | "+inf" | "-inf" | "infinity" | "+infinity" | "-infinity"
    ) {
        return true;
    }
    if let Ok(v) = tok.parse::<f64>() {
        return !v.is_finite();
    }
    false
}

fn split_output_tokens(line: &str) -> Vec<&str> {
    line.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                ':' | ',' | ';' | '=' | '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | '|'
            )
    })
    .filter(|t| !t.is_empty())
    .collect()
}

fn check_output_finite(output: &str, label: &str) -> Result<(), String> {
    for (idx, line) in output.lines().enumerate() {
        for tok in split_output_tokens(line) {
            if is_nonfinite_token(tok) {
                return Err(format!(
                    "Differential Oracle: non-finite/NaN token `{tok}` in {label} at line {}: `{}`",
                    idx + 1,
                    line.trim()
                ));
            }
        }
    }
    Ok(())
}

/// Compares baseline and candidate program outputs line-by-line, strictly rejecting
/// any `NaN`, `Inf` (even inside labeled lines like `"result: NaN"`), line count mismatch,
/// or numeric divergence exceeding `atol + rtol * |b|`.
pub fn compare_outputs_nan_safe(
    baseline: &str,
    candidate: &str,
    rtol: f64,
    atol: f64,
) -> Result<(), String> {
    check_output_finite(baseline, "baseline")?;
    check_output_finite(candidate, "candidate")?;
    let blines: Vec<&str> = baseline.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let clines: Vec<&str> = candidate.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    if blines.len() != clines.len() {
        return Err(format!(
            "Differential Oracle: output line count mismatch ({} vs {})",
            blines.len(),
            clines.len()
        ));
    }
    for (idx, (bl, cl)) in blines.iter().zip(clines.iter()).enumerate() {
        if let (Ok(bv), Ok(cv)) = (bl.parse::<f64>(), cl.parse::<f64>()) {
            if !bv.is_finite() || !cv.is_finite() {
                return Err(format!(
                    "Differential Oracle: non-finite/NaN output at line {}: baseline={bl}, cand={cl}",
                    idx + 1
                ));
            }
            let diff = (bv - cv).abs();
            let tol = atol + rtol * bv.abs();
            if !diff.is_finite() || diff > tol {
                return Err(format!(
                    "Differential Oracle: numeric divergence at line {}: baseline={bv}, cand={cv}, diff={diff:.3e} > tol={tol:.3e}",
                    idx + 1
                ));
            }
        } else if bl != cl {
            let btoks = split_output_tokens(bl);
            let ctoks = split_output_tokens(cl);
            if btoks.len() != ctoks.len() {
                return Err(format!(
                    "Differential Oracle: text mismatch at line {}: baseline=`{bl}`, cand=`{cl}`",
                    idx + 1
                ));
            }
            for (bt, ct) in btoks.iter().zip(ctoks.iter()) {
                if let (Ok(bv), Ok(cv)) = (bt.parse::<f64>(), ct.parse::<f64>()) {
                    let diff = (bv - cv).abs();
                    let tol = atol + rtol * bv.abs();
                    if !diff.is_finite() || diff > tol {
                        return Err(format!(
                            "Differential Oracle: numeric divergence at line {}: baseline={bv}, cand={cv}, diff={diff:.3e} > tol={tol:.3e}",
                            idx + 1
                        ));
                    }
                } else if bt != ct {
                    return Err(format!(
                        "Differential Oracle: text mismatch at line {}: baseline=`{bl}`, cand=`{cl}`",
                        idx + 1
                    ));
                }
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutotuneConfig {
    pub budget: usize,
    pub seed: u64,
    pub runs_per_candidate: usize,
    pub rtol: f64,
    pub atol: f64,
    pub allow_gpu: bool,
    pub allow_fast_math: bool,
    pub measure_pmu: bool,
    pub target_fn: Option<String>,
}

impl Default for AutotuneConfig {
    fn default() -> Self {
        Self {
            budget: 6,
            seed: 0xA070_7011_2026,
            runs_per_candidate: 3,
            rtol: 1e-4,
            atol: 1e-5,
            allow_gpu: false,
            allow_fast_math: false,
            measure_pmu: true,
            target_fn: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutotuneTrial {
    pub label: String,
    pub phpt_bytes: usize,
    pub accepted: bool,
    pub reject_reason: Option<String>,
    pub median_ms: Option<f64>,
    pub instructions_retired: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutotuneResult {
    pub target_fn: String,
    pub static_ir: StaticIrProfile,
    pub baseline_ms: f64,
    pub best_ms: f64,
    pub speedup: f64,
    pub baseline_instructions: Option<u64>,
    pub best_instructions: Option<u64>,
    pub baseline_output: String,
    pub best_schedule: ScheduleConfig,
    pub best_source: String,
    pub verified_win: bool,
    pub oracle_rejects: usize,
    pub crc_rejects: usize,
    pub rollbacks: usize,
    pub trials: Vec<AutotuneTrial>,
}

pub fn autotune_source(src: &str, cfg: &AutotuneConfig) -> Result<AutotuneResult, AutotuneError> {
    let tokens = tokenize(0, src).map_err(|e| AutotuneError::Lex(e.to_string()))?;
    let prog = parse_program(&tokens).map_err(|e| AutotuneError::Parse(format!("{e:?}")))?;
    let hir = check_program(&prog).map_err(|e| AutotuneError::Hir(format!("{e:?}")))?;
    let rep = verify_program(src).map_err(|e| AutotuneError::Verify(e.to_string()))?;
    if !rep.ok {
        return Err(AutotuneError::Verify(format!(
            "baseline failed contract verification: {:?}",
            rep.unproven_contracts
        )));
    }

    let static_ir = extract_static_ir_profile(&prog, &hir);
    let wctx = WorkloadContext::from_static_ir(static_ir);

    // Choose target function (prefer explicitly specified, or first non-main fn, or main)
    let (target_fn, target_node_id) = select_target_fn(&prog, cfg.target_fn.as_deref())?;

    let tmp = tempfile::tempdir()?;
    let base_bin = tmp.path().join("phase_base");
    let (base_ms, base_insts, baseline_output, _base_ir) =
        compile_and_measure(&prog, &hir, &base_bin, 3, cfg.runs_per_candidate, cfg.measure_pmu)
            .map_err(AutotuneError::BaselineFailed)?;
    check_output_finite(&baseline_output, "baseline").map_err(AutotuneError::BaselineFailed)?;

    let base_sched = ScheduleConfig {
        backend: BackendKind::ScalarBaseline,
        tile: 1,
        unroll: 1,
        soa_fuse: 0,
        requires_assume: false,
        faulty_inject: false,
    };

    let candidates = generate_schedule_candidates(cfg, &static_ir);
    let mut rt_mod = PhirRuntimeModule::new(target_node_id, base_sched);

    let mut bandit = ContextualLinTS::with_static_ir_prior(0.30, 0.20, cfg.seed);
    let mut tried = vec![false; candidates.len()];
    let mut best_ms = base_ms;
    let mut best_insts = base_insts;
    let mut best_sched = base_sched;
    let mut best_source = src.to_string();
    let mut trials = Vec::new();
    let mut valid_evals = 0usize;
    let mut attempts = 0usize;

    while valid_evals < cfg.budget && attempts < candidates.len() {
        let Some(pick) = bandit.select_next(wctx, &candidates, &tried) else {
            break;
        };
        tried[pick] = true;
        attempts += 1;
        let cand = candidates[pick];
        let wire = encode_phpt(target_node_id, &cand);
        let phpt_bytes = wire.len();

        let mut cand_insts_out = None;
        let mut cand_src_out = None;
        let mut observed_sched = cand;

        let res = rt_mod.transact_patch(&wire, |c| {
            let patch_req = PatchRequest {
                module_name: Some("autotune".into()),
                ops: vec![PatchOp::SwapSchedule {
                    target_id: None,
                    target_fn: Some(target_fn.clone()),
                    attrs: c.to_phase_attrs(),
                }],
            };
            let patched = apply_patch(src, &patch_req).map_err(|e| e.to_string())?;
            let vrep = verify_program(&patched.formatted_source).map_err(|e| e.to_string())?;
            if !vrep.ok {
                return Err(format!(
                    "candidate failed verification: {:?}",
                    vrep.unproven_contracts
                ));
            }
            let c_toks = tokenize(0, &patched.formatted_source).map_err(|e| e.to_string())?;
            let c_prog = parse_program(&c_toks).map_err(|e| format!("{e:?}"))?;
            let c_hir = check_program(&c_prog).map_err(|e| format!("{e:?}"))?;
            let opt_lvl = 3u8;
            let cand_bin = tmp.path().join(format!("phase_cand_{attempts}"));
            let (ms, insts, out, ll_ir) = compile_and_measure(
                &c_prog,
                &c_hir,
                &cand_bin,
                opt_lvl,
                cfg.runs_per_candidate,
                cfg.measure_pmu,
            )?;
            compare_outputs_nan_safe(&baseline_output, &out, cfg.rtol, cfg.atol)?;
            observed_sched.backend = honest_backend_from_ir(c.backend, &ll_ir);
            cand_insts_out = insts;
            cand_src_out = Some(patched.formatted_source);
            Ok(ms)
        });

        match res {
            Ok(ms) => {
                valid_evals += 1;
                let reward = (base_ms / ms.max(1e-6)).log2() / 6.0;
                bandit.observe(&build_features(wctx, observed_sched), reward);
                if ms < best_ms {
                    best_ms = ms;
                    best_insts = cand_insts_out;
                    best_sched = observed_sched;
                    if let Some(cs) = cand_src_out {
                        best_source = cs;
                    }
                }
                trials.push(AutotuneTrial {
                    label: observed_sched.label(),
                    phpt_bytes,
                    accepted: true,
                    reject_reason: None,
                    median_ms: Some(ms),
                    instructions_retired: cand_insts_out,
                });
            }
            Err(reason) => {
                trials.push(AutotuneTrial {
                    label: cand.label(),
                    phpt_bytes,
                    accepted: false,
                    reject_reason: Some(reason),
                    median_ms: None,
                    instructions_retired: None,
                });
            }
        }
    }

    if cfg.allow_fast_math {
        let fm_sched = if best_sched.backend == BackendKind::ScalarBaseline {
            ScheduleConfig {
                backend: BackendKind::CpuGcd,
                tile: 1,
                unroll: 4,
                soa_fuse: 2,
                requires_assume: true,
                faulty_inject: false,
            }
        } else {
            best_sched
        };
        let wire = encode_phpt(target_node_id, &fm_sched);
        let phpt_bytes = wire.len();
        let mut fm_insts_out = None;
        let mut fm_src_out = None;
        let mut fm_observed = fm_sched;
        let res = rt_mod.transact_patch(&wire, |c| {
            let mut attrs = c.to_phase_attrs();
            if !attrs.iter().any(|a| a == "#fast_math") {
                attrs.push("#fast_math".to_string());
            }
            let patch_req = PatchRequest {
                module_name: Some("autotune".into()),
                ops: vec![PatchOp::SwapSchedule {
                    target_id: None,
                    target_fn: Some(target_fn.clone()),
                    attrs,
                }],
            };
            let patched = apply_patch(src, &patch_req).map_err(|e| e.to_string())?;
            let vrep = verify_program(&patched.formatted_source).map_err(|e| e.to_string())?;
            if !vrep.ok {
                return Err(format!(
                    "fast_math candidate failed verification: {:?}",
                    vrep.unproven_contracts
                ));
            }
            let c_toks = tokenize(0, &patched.formatted_source).map_err(|e| e.to_string())?;
            let c_prog = parse_program(&c_toks).map_err(|e| format!("{e:?}"))?;
            let c_hir = check_program(&c_prog).map_err(|e| format!("{e:?}"))?;
            let cand_bin = tmp.path().join("phase_cand_fast_math");
            let (ms, insts, out, ll_ir) = compile_and_measure(
                &c_prog,
                &c_hir,
                &cand_bin,
                3u8,
                cfg.runs_per_candidate,
                cfg.measure_pmu,
            )?;
            compare_outputs_nan_safe(&baseline_output, &out, cfg.rtol, cfg.atol)?;
            fm_observed.backend = honest_backend_from_ir(c.backend, &ll_ir);
            fm_insts_out = insts;
            fm_src_out = Some(patched.formatted_source);
            Ok(ms)
        });
        match res {
            Ok(ms) => {
                if ms < best_ms {
                    best_ms = ms;
                    best_insts = fm_insts_out;
                    best_sched = fm_observed;
                    if let Some(cs) = fm_src_out {
                        best_source = cs;
                    }
                }
                trials.push(AutotuneTrial {
                    label: format!("{}+fast_math", fm_observed.label()),
                    phpt_bytes,
                    accepted: true,
                    reject_reason: None,
                    median_ms: Some(ms),
                    instructions_retired: fm_insts_out,
                });
            }
            Err(reason) => {
                trials.push(AutotuneTrial {
                    label: format!("{}+fast_math", fm_sched.label()),
                    phpt_bytes,
                    accepted: false,
                    reject_reason: Some(reason),
                    median_ms: None,
                    instructions_retired: None,
                });
            }
        }
    }

    if rt_mod.active != best_sched {
        let best_wire = encode_phpt(target_node_id, &best_sched);
        let _ = rt_mod.transact_patch(&best_wire, |_| Ok(best_ms));
    }

    let verified_win = best_ms < base_ms;
    let speedup = base_ms / best_ms.max(1e-9);

    Ok(AutotuneResult {
        target_fn,
        static_ir,
        baseline_ms: base_ms,
        best_ms,
        speedup,
        baseline_instructions: base_insts,
        best_instructions: best_insts,
        baseline_output,
        best_schedule: best_sched,
        best_source,
        verified_win,
        oracle_rejects: rt_mod.oracle_rejects,
        crc_rejects: rt_mod.crc_rejects,
        rollbacks: rt_mod.rollbacks,
        trials,
    })
}

fn select_target_fn(prog: &Program, preferred: Option<&str>) -> Result<(String, u32), AutotuneError> {
    if let Some(name) = preferred {
        for item in &prog.items {
            if let ItemBody::Fn(f) = &item.body {
                if f.sig.name == name {
                    return Ok((f.sig.name.clone(), item.id.0));
                }
            }
        }
        return Err(AutotuneError::Parse(format!(
            "target function `{name}` not found"
        )));
    }
    let mut fallback = None;
    for item in &prog.items {
        if let ItemBody::Fn(f) = &item.body {
            if f.sig.name != "main" {
                return Ok((f.sig.name.clone(), item.id.0));
            }
            fallback = Some((f.sig.name.clone(), item.id.0));
        }
    }
    fallback.ok_or_else(|| AutotuneError::Parse("no function found to autotune".into()))
}

fn honest_backend_from_ir(proposed: BackendKind, ll_ir: &str) -> BackendKind {
    let uses_sme2 = ll_ir.contains("@phase_sme2_");
    let uses_metal = ll_ir.contains("@phase_metal_");
    let uses_par = ll_ir.contains("@phase_par_");

    if uses_metal {
        return match proposed {
            BackendKind::MetalMps => BackendKind::MetalMps,
            BackendKind::MetalMsl => BackendKind::MetalMsl,
            _ => BackendKind::MetalGpu,
        };
    }
    if uses_sme2 {
        return match proposed {
            BackendKind::CpuSme2_1T => BackendKind::CpuSme2_1T,
            _ => BackendKind::CpuSme2Gcd,
        };
    }
    // Never claim SME2 when the lowered LLVM IR does not call `@phase_sme2_`
    match proposed {
        BackendKind::CpuSme2Gcd | BackendKind::CpuGcd => BackendKind::CpuGcd,
        BackendKind::CpuSme2_1T => {
            if uses_par {
                BackendKind::CpuGcd
            } else {
                BackendKind::Neon1T
            }
        }
        BackendKind::MetalGpu | BackendKind::MetalMsl | BackendKind::MetalMps => {
            if uses_par {
                BackendKind::CpuGcd
            } else {
                BackendKind::Neon1T
            }
        }
        other => other,
    }
}

fn generate_schedule_candidates(
    cfg: &AutotuneConfig,
    static_ir: &StaticIrProfile,
) -> Vec<ScheduleConfig> {
    let mut cands = Vec::new();
    let fuse_vals: &[u8] = &[0, 1, 2, 3];
    for &tile in &[1u16, 16, 32, 64, 128] {
        for &unroll in &[1u8, 2, 4] {
            for &soa_fuse in fuse_vals {
                if tile == 1 && unroll == 1 && soa_fuse == 0 {
                    // Identical to ScalarBaseline schedule
                    continue;
                }
                let backend = if static_ir.is_gemm && soa_fuse >= 2 {
                    BackendKind::CpuSme2Gcd
                } else if soa_fuse >= 2 || tile > 1 {
                    BackendKind::CpuGcd
                } else {
                    BackendKind::Neon1T
                };
                cands.push(ScheduleConfig {
                    backend,
                    tile,
                    unroll,
                    soa_fuse,
                    requires_assume: true,
                    faulty_inject: false,
                });
            }
        }
    }
    if cfg.allow_gpu {
        cands.push(ScheduleConfig {
            backend: BackendKind::MetalGpu,
            tile: 64,
            unroll: 1,
            soa_fuse: 2,
            requires_assume: true,
            faulty_inject: false,
        });
    }
    cands
}

fn compile_and_measure(
    prog: &Program,
    hir: &TypedHir,
    out_bin: &Path,
    opt_level: u8,
    runs: usize,
    measure_pmu: bool,
) -> Result<(f64, Option<u64>, String, String), String> {
    let ll_ir = emit_llvm_ir_with_options(
        prog,
        hir,
        Target::NativeArm64,
        "autotune.ph",
        false,
        opt_level,
    )
    .map_err(|e| e.to_string())?;
    let opts = CompileOptions {
        target: Target::NativeArm64,
        opt_level,
        sanitize: false,
        emit_obj: false,
        extra_c_sources: Vec::new(),
        runtime_c_path: None,
    };
    compile_to_executable(&ll_ir, &opts, out_bin).map_err(|e| e.to_string())?;

    let reps = runs.max(1);
    let mut times_ms = Vec::with_capacity(reps);
    let mut pmu_insts = None;

    // Warmup run + capture stdout
    let warm = Command::new(out_bin).output().map_err(|e| e.to_string())?;
    if !warm.status.success() {
        return Err(format!(
            "binary exited with status {}: {}",
            warm.status,
            String::from_utf8_lossy(&warm.stderr)
        ));
    }
    let last_stdout = String::from_utf8_lossy(&warm.stdout).to_string();

    for r in 0..reps {
        if measure_pmu && r == 0 && Path::new("/usr/bin/time").exists() {
            let t0 = Instant::now();
            let out = Command::new("/usr/bin/time")
                .arg("-l")
                .arg(out_bin)
                .output()
                .map_err(|e| e.to_string())?;
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            if !out.status.success() {
                return Err(format!("binary failed under /usr/bin/time -l: {}", out.status));
            }
            let stderr_s = String::from_utf8_lossy(&out.stderr);
            pmu_insts = parse_time_l_instructions(&stderr_s);
            let _ = dt;
        }
        let t0 = Instant::now();
        let out = Command::new(out_bin).output().map_err(|e| e.to_string())?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        if !out.status.success() {
            return Err(format!("binary exited with status {}", out.status));
        }
        let s = String::from_utf8_lossy(&out.stdout).to_string();
        if s != last_stdout {
            compare_outputs_nan_safe(&last_stdout, &s, 1e-12, 1e-12)?;
        }
        times_ms.push(ms);
    }

    times_ms.sort_by(|a, b| a.total_cmp(b));
    Ok((times_ms[times_ms.len() / 2], pmu_insts, last_stdout, ll_ir))
}

fn parse_time_l_instructions(stderr: &str) -> Option<u64> {
    for line in stderr.lines() {
        let trimmed = line.trim();
        if trimmed.contains("instructions retired") {
            let num_str = trimmed.split_whitespace().next()?;
            if let Ok(n) = num_str.parse::<u64>() {
                return Some(n);
            }
        }
    }
    None
}
