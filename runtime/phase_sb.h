#ifndef PHASE_SB_H
#define PHASE_SB_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Phase v2 Milestone V2.3 — First-Class Native Adaptive Simulated Bifurcation
 * (`qubo` / `sb_solve` Quantum-Inspired Symplectic Solver)
 *
 * Linking Architecture (Conditional Metal Linking Guarantee):
 *   - Pure-CPU binaries link ONLY `runtime/phase_sb.c` (`@phase_sb_cpu_*`),
 *     with ZERO `-framework Metal -framework Foundation` dependency.
 *   - `#gpu` binaries additionally link `runtime/phase_sb.m` + Metal/Foundation,
 *     referencing `@phase_sb_gpu_*` symbols.
 * ============================================================================ */

/* Backend selection codes reported by `phase_sb_cpu_last_backend()` */
#define PHASE_SB_BACKEND_NONE         (-1)
#define PHASE_SB_BACKEND_CPU_DSB       0
#define PHASE_SB_BACKEND_CPU_BSB_I8    1
#define PHASE_SB_BACKEND_GPU_DSB       2
#define PHASE_SB_BACKEND_GPU_BSB_I8    3

/* Hard validation limits */
#define PHASE_SB_MIN_PLANES            2u
#define PHASE_SB_MAX_PLANES            8u
#define PHASE_SB_CPU_MAX_N             4096u
#define PHASE_SB_GPU_MAX_N             512u
#define PHASE_SB_MAX_REPLICAS          16384u
#define PHASE_SB_MAX_STEPS             16777216u /* 2^24: exact FP32 annealing ramp, prevents DoS hang */

/* Hamiltonian invariant summary computed by Adaptive-SB router */
typedef struct {
    float sigma_j;
    float sqrt_n_sigma;
    float eig_est;
    float rho_bias;
    float kappa_j;
    float a0;
    float c0;
    float dt;
    float damp;
    float x_bias;
    float x_amp;
    int   selected_mode; /* 0 = dSB-BMOPA, 1 = bSB-SMOPA */
} phase_sb_invariants_t;

/* Atomic allocation-balance counters (deterministic zero-leak verification) */
int64_t phase_sb_cpu_live_allocs(void);
int64_t phase_sb_cpu_live_bytes(void);
void   *phase_sb_cpu_alloc128(size_t bytes);
void    phase_sb_cpu_free(void *ptr, size_t bytes);

/* Thread-local diagnostic: last backend executed on this thread */
int32_t phase_sb_cpu_last_backend(void);
void    phase_sb_cpu_set_last_backend(int32_t backend);

/* Runtime SME2 probe (`16` when ARMv9 SME2 512-bit SVL is active, else `0`) */
uint64_t phase_sb_cpu_sme2_vl_f32(void);

/* Exact QUBO objective evaluator:
 *   E(x) = sum_i Q[i,i]*x_i + sum_{i<j} 0.5*(Q[i,j]+Q[j,i])*x_i*x_j, x_i in {0, 1}.
 * Returns NaN on invalid args or non-finite entries. */
double phase_sb_cpu_qubo_energy(
    const float *q_mat,
    const int32_t *bits,
    size_t N
);

/* Compute Hamiltonian invariants (`rho_bias`, `kappa_j`, `N`) and Adaptive-SB route.
 * Returns 0 on success, negative error code on invalid inputs / non-finite QUBO. */
int phase_sb_cpu_analyze_qubo(
    const float *q_mat,
    size_t N,
    float *j_sym_out,
    float *h_pad_out,
    phase_sb_invariants_t *inv_out
);

/* Pack symmetric `J` into `P`-plane bit-sliced `dSB` layout `[W][P][W][32]` (P in 2..=8).
 * Returns 0 on success, -2 on invalid `P` or `N`. */
int phase_sb_cpu_pack_j_planes(
    const float *j_sym,
    size_t N,
    size_t P,
    uint32_t *j_planes_out,
    float *j_scale_out
);

/* Pack symmetric `J` into SME2 `SMOPA` INT8 layout `[W][K4][2][16][4]`.
 * Returns 0 on success, -2 on invalid `N`. */
int phase_sb_cpu_pack_j_i8(
    const float *j_sym,
    size_t N,
    int8_t *j_i8_out,
    float *j_i8_scale_out
);

/* Low-level deterministic batched solvers (exposed for direct parity & sanitizer tests) */
int phase_sb_cpu_dsb_solve_batched(
    const uint32_t *j_planes,
    const float *h_pad,
    uint32_t *out_spins_blk32, /* [n_batches * W * 32] */
    size_t N,
    size_t P,
    size_t n_batches,
    size_t n_steps,
    uint64_t seed,
    float a0,
    float c0,
    float dt,
    float j_scale,
    float damp,
    float x_bias,
    float x_amp,
    int force_portable
);

int phase_sb_cpu_bsb_i8_solve_batched(
    const int8_t *j_i8_packed,
    const float *h_pad,
    uint32_t *out_spins_blk32, /* [n_batches * W * 32] */
    size_t N,
    size_t n_batches,
    size_t n_steps,
    uint64_t seed,
    float a0,
    float c0,
    float dt,
    float j_i8_scale,
    float damp,
    float x_bias,
    float x_amp,
    int force_portable
);

/* ============================================================================
 * High-Level Native Phase Builtin Entrypoints (CPU)
 * ============================================================================ */

/* Solve general dense QUBO `q_mat[N*N]` using Adaptive-SB (`rho_bias`, `kappa_j`, `N`).
 * Writes lowest-energy binary assignment `{0,1}` to `out_bits[0..N]` and returns exact energy.
 * `mode`: -1 = Adaptive-SB auto, 0 = force dSB-BMOPA, 1 = force bSB-SMOPA.
 * `p_planes`: must be in `2..=8` (checked even when auto/bSB selected!).
 * Returns `NAN` on invalid arguments / guard failure. */
double phase_sb_cpu_solve_qubo_ex(
    const float *q_mat,
    int32_t *out_bits,
    size_t N,
    size_t n_steps,
    size_t n_replicas,
    size_t p_planes,
    int32_t mode,
    uint64_t seed
);

double phase_sb_cpu_solve_qubo(
    const float *q_mat,
    int32_t *out_bits,
    size_t N,
    size_t n_steps,
    size_t n_replicas,
    uint64_t seed
);

/* Real-time `< 1.3 ms` tactical squad QUBO replanner (`N = num_squads * 4`,
 * 1-of-4 one-hot stance constraints + flanking synergy/anti-crowding + live GI threat).
 * Writes exact decoded stance `0..=3` per squad to `out_stances[0..num_squads]` (0 violations)
 * and returns exact QUBO energy. Zero steady-state leaks (`live_allocs == 0` on return). */
double phase_sb_cpu_replan_tactical(
    const float *gi_squad,
    int32_t *out_stances,
    size_t num_squads,
    size_t n_steps,
    uint64_t frame_id,
    uint64_t seed
);

/* ============================================================================
 * Metal 4 GPU Entrypoints (`runtime/phase_sb.m` + `runtime/phase_sb.metal`)
 * Only linked when `@phase_sb_gpu_*` symbols appear in emitted LLVM IR!
 * ============================================================================ */

int phase_sb_gpu_available(void);
void phase_sb_gpu_shutdown(void);

int phase_sb_gpu_run_dsb(
    const uint32_t *j_planes,
    const float *h_pad,
    uint32_t *out_spins_rep_major, /* [n_replicas * W] */
    size_t N,
    size_t P,
    size_t n_replicas,
    size_t n_steps,
    uint64_t seed,
    float a0,
    float c0,
    float dt,
    float j_scale,
    float damp,
    float x_bias,
    float x_amp,
    double *gpu_ms_out
);

int phase_sb_gpu_run_bsb_i8(
    const int8_t *j_i8_packed,
    const float *h_pad,
    uint32_t *out_spins_rep_major, /* [n_replicas * W] */
    size_t N,
    size_t n_replicas,
    size_t n_steps,
    uint64_t seed,
    float a0,
    float c0,
    float dt,
    float j_i8_scale,
    float damp,
    float x_bias,
    float x_amp,
    double *gpu_ms_out
);

double phase_sb_gpu_solve_qubo_ex(
    const float *q_mat,
    int32_t *out_bits,
    size_t N,
    size_t n_steps,
    size_t n_replicas,
    size_t p_planes,
    int32_t mode,
    uint64_t seed
);

double phase_sb_gpu_solve_qubo(
    const float *q_mat,
    int32_t *out_bits,
    size_t N,
    size_t n_steps,
    size_t n_replicas,
    uint64_t seed
);

double phase_sb_gpu_replan_tactical(
    const float *gi_squad,
    int32_t *out_stances,
    size_t num_squads,
    size_t n_steps,
    uint64_t frame_id,
    uint64_t seed
);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_SB_H */
