use serde::{Deserialize, Serialize};

use crate::ir::{ENode, PhaseOp, ValueType};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExecutionTarget {
    Scalar,
    NeonSimd,
    Sme2Fmopa32x32,
    GcdParallel,
    Metal4Gpu,
}

/// Hardware execution regime used by the 0-trig Discrete-Regime Real TN-BP extractor.
/// `Neutral` and `Scalar` are strictly orthogonal to the symmetric 3-accelerator triad
/// `{Sme2, Metal4, NeonSoa}`, ensuring exact `S_3` permutation symmetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum HwRegime {
    Neutral = 0,
    Sme2 = 1,
    Metal4 = 2,
    NeonSoa = 3,
    Scalar = 4,
}

pub const ACCEL_REGIMES: [HwRegime; 3] = [HwRegime::Sme2, HwRegime::Metal4, HwRegime::NeonSoa];

impl HwRegime {
    #[inline]
    pub const fn from_target_and_op(target: ExecutionTarget, op: &PhaseOp) -> Self {
        match op {
            PhaseOp::ConstInt { .. }
            | PhaseOp::ConstFloat { .. }
            | PhaseOp::ConstBool(_)
            | PhaseOp::Var(_)
            | PhaseOp::Opaque(_)
            | PhaseOp::RootList => Self::Neutral,
            _ => match target {
                ExecutionTarget::Sme2Fmopa32x32 => Self::Sme2,
                ExecutionTarget::Metal4Gpu => Self::Metal4,
                ExecutionTarget::NeonSimd | ExecutionTarget::GcdParallel => Self::NeonSoa,
                ExecutionTarget::Scalar => Self::Scalar,
            },
        }
    }

    #[inline]
    pub const fn permute_accel(self, perm: [HwRegime; 3]) -> Self {
        match self {
            Self::Sme2 => perm[0],
            Self::Metal4 => perm[1],
            Self::NeonSoa => perm[2],
            other => other,
        }
    }

    #[inline]
    pub const fn is_accel(self) -> bool {
        matches!(self, Self::Sme2 | Self::Metal4 | Self::NeonSoa)
    }
}

impl ExecutionTarget {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::NeonSimd => "neon_simd",
            Self::Sme2Fmopa32x32 => "sme2_fmopa_32x32",
            Self::GcdParallel => "gcd_parallel",
            Self::Metal4Gpu => "metal4_gpu",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct KernelHints {
    pub fast_math: bool,
    pub gpu_attr: bool,
    pub simd_attr: bool,
    pub tile: Option<(u32, u32)>,
    pub shape: Option<(usize, usize, usize)>,
    pub parallel_trip_count: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareCostModel {
    pub arch_name: String,
    pub cache_line: usize,
    pub l1d_super: usize,
    pub l1d_perf: usize,
    pub l2_super: usize,
    pub l2_perf: usize,
    pub l2_clusters: usize,
    pub super_cores: usize,
    pub perf_cores: usize,
    pub neon_width_bytes: usize,
    pub sme2_svl_bytes: usize,
    pub dram_gbps: f64,
    pub gpu_crossover_flops: u64,
    pub sme2_crossover_flops: u64,
    pub gcd_crossover_elements: usize,
    pub metal_dispatch_overhead_cost: u64,
    pub gcd_dispatch_overhead_cost: u64,
}

impl Default for HardwareCostModel {
    fn default() -> Self {
        Self::m5_pro()
    }
}

impl HardwareCostModel {
    /// Calibrated Apple M5 Pro hardware cost model (15 cores: 5 Super + 10 Perf,
    /// 128B cache line, 128 KiB Super L1D / 64 KiB Perf L1D, 3 L2 clusters,
    /// 64B (512-bit) SME2 SVL, 232 GB/s UMA DRAM bandwidth, Metal 4 GPU crossover).
    pub fn m5_pro() -> Self {
        Self {
            arch_name: "apple-m5-pro".to_string(),
            cache_line: 128,
            l1d_super: 128 * 1024,
            l1d_perf: 64 * 1024,
            l2_super: 16 * 1024 * 1024,
            l2_perf: 8 * 1024 * 1024,
            l2_clusters: 3,
            super_cores: 5,
            perf_cores: 10,
            neon_width_bytes: 16,
            sme2_svl_bytes: 64,
            dram_gbps: 232.0,
            // Metal 4 #gpu crossover for dense tensor FLOPs when not explicitly hinted,
            // or lower when `#gpu` is set on the kernel.
            gpu_crossover_flops: 8_000_000_000,
            // SME2 32x32 FMOPA beats NEON starting at small tiles (e.g. >= 32x32x32 = 65536 FLOPs).
            sme2_crossover_flops: 16_384,
            // GCD dispatch beats single-thread once array sweep exceeds L1D cacheline fanout.
            gcd_crossover_elements: 4096,
            metal_dispatch_overhead_cost: 450,
            gcd_dispatch_overhead_cost: 60,
        }
    }

    pub fn estimate_node_flops(&self, node: &ENode) -> u64 {
        let (m, n, k) = node.shape_hint.unwrap_or((64, 64, 64));
        match &node.op {
            PhaseOp::MatMul | PhaseOp::FusedMatMulBiasRelu => {
                2u64.saturating_mul(m as u64)
                    .saturating_mul(n as u64)
                    .saturating_mul(k as u64)
            }
            PhaseOp::Contract { .. } => {
                2u64.saturating_mul(m as u64)
                    .saturating_mul(n as u64)
                    .saturating_mul(k as u64)
            }
            PhaseOp::BiasAdd | PhaseOp::BiasRelu => (m as u64).saturating_mul(n as u64),
            PhaseOp::Fma => 2,
            PhaseOp::ParReduce { .. } | PhaseOp::ParFor { .. } => {
                (m as u64).saturating_mul(n as u64).max(1024)
            }
            _ => 1,
        }
    }

    pub fn select_target(&self, op: &PhaseOp, hints: &KernelHints) -> ExecutionTarget {
        let (m, n, k) = hints.shape.unwrap_or((64, 64, 64));
        let dense_flops = 2u64
            .saturating_mul(m as u64)
            .saturating_mul(n as u64)
            .saturating_mul(k as u64);

        match op {
            PhaseOp::FusedMatMulBiasRelu | PhaseOp::MatMul | PhaseOp::Contract { .. } => {
                if hints.gpu_attr && dense_flops >= self.gpu_crossover_flops / 16 {
                    ExecutionTarget::Metal4Gpu
                } else if !hints.gpu_attr && dense_flops >= self.gpu_crossover_flops {
                    ExecutionTarget::Metal4Gpu
                } else if dense_flops >= self.sme2_crossover_flops && self.sme2_svl_bytes >= 64 {
                    ExecutionTarget::Sme2Fmopa32x32
                } else if self.neon_width_bytes >= 16 {
                    ExecutionTarget::NeonSimd
                } else {
                    ExecutionTarget::Scalar
                }
            }
            PhaseOp::ParFor { gpu_hint, simd_hint, .. } => {
                let trip = hints.parallel_trip_count.unwrap_or(16_384);
                if *gpu_hint || (hints.gpu_attr && trip >= self.gcd_crossover_elements) {
                    ExecutionTarget::Metal4Gpu
                } else if trip >= self.gcd_crossover_elements {
                    ExecutionTarget::GcdParallel
                } else if *simd_hint || hints.simd_attr {
                    ExecutionTarget::NeonSimd
                } else {
                    ExecutionTarget::Scalar
                }
            }
            PhaseOp::ParReduce { .. } => {
                let trip = hints.parallel_trip_count.unwrap_or(16_384);
                if hints.gpu_attr && trip >= self.gcd_crossover_elements * 16 {
                    ExecutionTarget::Metal4Gpu
                } else if trip >= self.gcd_crossover_elements {
                    ExecutionTarget::GcdParallel
                } else {
                    ExecutionTarget::NeonSimd
                }
            }
            PhaseOp::Fma
            | PhaseOp::Fms
            | PhaseOp::Fnma
            | PhaseOp::BiasRelu
            | PhaseOp::BiasAdd
            | PhaseOp::Relu => {
                if hints.simd_attr || hints.tile.is_some() {
                    ExecutionTarget::NeonSimd
                } else {
                    ExecutionTarget::Scalar
                }
            }
            PhaseOp::SoaLoad { .. } | PhaseOp::SoaStore { .. } => {
                if hints.simd_attr {
                    ExecutionTarget::NeonSimd
                } else {
                    ExecutionTarget::Scalar
                }
            }
            _ => ExecutionTarget::Scalar,
        }
    }

    pub fn node_cost(&self, node: &ENode) -> u64 {
        if let Some(c) = node.cost_override {
            return c;
        }
        let is_float = matches!(node.ty, ValueType::Float(_))
            || matches!(node.ty, ValueType::Tensor { is_float: true, .. });

        match &node.op {
            PhaseOp::ConstInt { .. }
            | PhaseOp::ConstFloat { .. }
            | PhaseOp::ConstBool(_)
            | PhaseOp::Var(_) => 1,
            PhaseOp::Opaque(_) | PhaseOp::RootList => 1,

            PhaseOp::Shl
            | PhaseOp::Shr
            | PhaseOp::Rotl
            | PhaseOp::Rotr
            | PhaseOp::BitAnd
            | PhaseOp::BitOr
            | PhaseOp::BitXor => 1,
            PhaseOp::Not | PhaseOp::Neg => 1,
            PhaseOp::Add | PhaseOp::Sub => {
                if is_float { 3 } else { 2 }
            }
            PhaseOp::Mul => {
                if is_float { 4 } else { 3 }
            }
            PhaseOp::Fma | PhaseOp::Fms | PhaseOp::Fnma => 4, // Single FP FMA/FMS/FNMA vs Mul(4) + Add/Sub(3) = 7
            PhaseOp::Div | PhaseOp::Rem => {
                if is_float { 12 } else { 10 }
            }
            PhaseOp::Eq | PhaseOp::Neq | PhaseOp::Lt | PhaseOp::Le | PhaseOp::Gt | PhaseOp::Ge => 2,
            PhaseOp::And | PhaseOp::Or | PhaseOp::Select => 2,
            PhaseOp::Relu => 4,
            PhaseOp::BiasAdd => 12,
            PhaseOp::BiasRelu => 14,

            // Unfused MatMul pays full outer-product + memory writeback + reread penalty if chained
            PhaseOp::MatMul => {
                let flops = self.estimate_node_flops(node);
                let sme2_lanes = (self.sme2_svl_bytes / 4).max(1) as u64;
                // Cost in scaled M5 Pro cycles: SME2 does 4x 32x32 FMOPA tiles per step,
                // plus DRAM store/drain cost (~35 units)
                (flops / (sme2_lanes * 64)).clamp(40, 10_000) + 35
            }

            // Fused MatMul + Bias + ReLU drains ZA tile directly through Bias + max(0, x) in registers,
            // saving 2 full cache-line DRAM sweeps compared to MatMul(40+) + BiasAdd(12) + Relu(4)
            PhaseOp::FusedMatMulBiasRelu => {
                let flops = self.estimate_node_flops(node);
                let sme2_lanes = (self.sme2_svl_bytes / 4).max(1) as u64;
                (flops / (sme2_lanes * 64)).clamp(30, 9_500) + 12
            }

            PhaseOp::Contract { .. } => {
                let flops = self.estimate_node_flops(node);
                let sme2_lanes = (self.sme2_svl_bytes / 4).max(1) as u64;
                (flops / (sme2_lanes * 64)).clamp(35, 10_000) + 25
            }

            PhaseOp::ParReduce { .. } => {
                let bw_factor = (232.0 / self.dram_gbps).max(0.5);
                ((20.0 * bw_factor) as u64).max(8)
            }
            PhaseOp::ParFor { tile, gpu_hint, .. } => {
                let base = if *gpu_hint {
                    self.metal_dispatch_overhead_cost / 10
                } else {
                    self.gcd_dispatch_overhead_cost / 3
                };
                if tile.is_some() {
                    base.saturating_sub(5).max(8)
                } else {
                    base.max(12)
                }
            }
            PhaseOp::LoopNest { tile, parallel } => {
                let mut c: u64 = if *parallel { 16 } else { 28 };
                if tile.is_some() {
                    c = c.saturating_sub(6);
                }
                c
            }

            PhaseOp::SoaLoad { .. } => {
                // 128B cache-line aligned SoA load cost
                if self.cache_line >= 128 { 3 } else { 5 }
            }
            PhaseOp::SoaStore { .. } => 4,

            PhaseOp::Barrier { .. } | PhaseOp::EffectNode { .. } => 10,
            PhaseOp::Call { .. } => 15,
        }
    }
}
