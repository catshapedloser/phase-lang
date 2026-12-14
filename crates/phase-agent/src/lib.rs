pub mod autotune;
pub mod diagnostics;
pub mod evolve;
pub mod fmt;
pub mod gbnf;
pub mod patch;
pub mod verify;

pub use autotune::{
    AutotuneConfig, AutotuneError, AutotuneResult, AutotuneTrial, BackendKind, ContextualLinTS,
    PhirRuntimeModule, ScheduleConfig, StaticIrProfile, WorkloadContext, autotune_source,
    build_features, compare_outputs_nan_safe, extract_static_ir_profile, static_ir_prior_mu0,
};
pub use diagnostics::{
    AgentDiag, DiagSeverity, DiagSpan, DiagStage, DiagnosticsReport, check_source_json,
    to_pretty_json,
};
pub use fmt::{
    FormatError, ast_structurally_eq, format_program, format_source,
    format_source_preserving_comments, graph_structurally_eq,
};
pub use patch::{
    DecodedPhpt, InsertPosition, PatchContractKind, PatchError, PatchOp, PatchRequest, PatchResult,
    PhptOpTag, PhptPatch, PhptSourcePatch, apply_patch, apply_phpt, apply_phpt_source, crc32c,
    decode_phpt, decode_phpt_any, decode_phpt_patch, decode_phpt_source, encode_phpt,
    encode_phpt_op, encode_phpt_patch, encode_phpt_source, resolve_graph_node_to_ast_id,
};
pub use verify::{
    AlgebraicRule, BufferBinding, ContractObligation, ExprArena, ExprNode, FloatMode,
    HirWitnessV6Report, KernelWitness, LowerEcsStepExact, VerificationReport, VerifyError,
    align_uma_f32_split, check_total_pure, is_uma_128b_aligned_f32, verify_program,
    verify_program_hir_witness_v6, verify_witness, witness_v6,
};

/// Hardware-accelerated (ARM64 SHA-256 crypto extensions) + portable SW fallback
/// FIPS 180-4 SHA-256 digest (no external crypto dependencies).
pub fn sha256(data: &[u8]) -> [u8; 32] {
    verify::witness_v6::Sha256::digest(data)
}

pub fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256(data);
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(s, "{b:02x}");
    }
    s
}
