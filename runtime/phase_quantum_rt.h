#ifndef PHASE_QUANTUM_RT_H
#define PHASE_QUANTUM_RT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PHASE_QUANTUM_MAX_QUBITS 24u

/* =========================================================================
 * 1. Dense Statevector V4 Fused-Permutation + ARMv8.3 FCMA Engine
 *    - Zero-pass algebraic Gray-code CNOT fusion
 *    - L1D-fused qubit-permutation schedule
 *    - Lock-free hoisted 128B-aligned slot pool (288 B worker stack)
 *    - Supports 1 <= N <= 24 qubits (layers == 0 applies initial H layer)
 *    - psi and tmp each hold 2 * (1 << n_qubits) interleaved [re, im] doubles
 * ========================================================================= */

typedef struct phase_qreg_pool phase_qreg_pool_t;

phase_qreg_pool_t *phase_qreg_pool_create(uint32_t max_qubits, size_t max_slots);
void phase_qreg_pool_destroy(phase_qreg_pool_t *pool);

void phase_qreg_v4_fused_perm_pooled(
    double *restrict psi,
    double *restrict tmp,
    uint32_t n_qubits,
    uint32_t layers,
    const double *restrict angles,
    int use_gcd,
    phase_qreg_pool_t *external_pool
);

void phase_qreg_v4_fused_perm(
    double *restrict psi,
    double *restrict tmp,
    uint32_t n_qubits,
    uint32_t layers,
    const double *restrict angles,
    int use_gcd
);

/* =========================================================================
 * 1B. General 128B-Aligned ARMv8.3 FCMA + GCD Statevector Operations
 *     - Operates on interleaved [re, im] double psi[2 * (1 << n_qubits)]
 *     - Feeds directly into 2-Level Hierarchical Walker-Vose O(1) Sampler
 * ========================================================================= */

double *phase_sv_alloc(uint32_t n_qubits);
void phase_sv_free(double *psi);
void phase_sv_apply_u2(double *restrict psi, uint32_t n_qubits, uint32_t q, const double u8[8], int use_gcd);
void phase_sv_apply_h(double *restrict psi, uint32_t n_qubits, uint32_t q, int use_gcd);
void phase_sv_apply_x(double *restrict psi, uint32_t n_qubits, uint32_t q, int use_gcd);
void phase_sv_apply_y(double *restrict psi, uint32_t n_qubits, uint32_t q, int use_gcd);
void phase_sv_apply_z(double *restrict psi, uint32_t n_qubits, uint32_t q, int use_gcd);
void phase_sv_apply_rx(double *restrict psi, uint32_t n_qubits, uint32_t q, double theta, int use_gcd);
void phase_sv_apply_ry(double *restrict psi, uint32_t n_qubits, uint32_t q, double theta, int use_gcd);
void phase_sv_apply_rz(double *restrict psi, uint32_t n_qubits, uint32_t q, double theta, int use_gcd);
void phase_sv_apply_cnot(double *restrict psi, uint32_t n_qubits, uint32_t ctrl, uint32_t targ, int use_gcd);
void phase_sv_apply_cz(double *restrict psi, uint32_t n_qubits, uint32_t a, uint32_t b, int use_gcd);
void phase_sv_apply_swap(double *restrict psi, uint32_t n_qubits, uint32_t a, uint32_t b, int use_gcd);
bool phase_sv_measure_z(double *restrict psi, uint32_t n_qubits, uint32_t q, double u01);
double phase_sv_exp_zz(const double *restrict psi, uint32_t n_qubits, uint32_t q0, uint32_t q1);

/* =========================================================================
 * 1C. 2-Level Block-Parallel Hierarchical Walker-Vose O(1) Shot Sampler
 *     - 16-block GCD parallel Vose table build for N >= 12 (4,096..4M states)
 *     - Exact O(1) per-shot sampling, thread-safe read-only after build
 * ========================================================================= */

typedef struct phase_wv_sampler phase_wv_sampler_t;

phase_wv_sampler_t *phase_wv_sampler_build_from_psi(
    const double *restrict psi,
    uint32_t n_qubits,
    int use_gcd
);
uint64_t phase_wv_sampler_draw(const phase_wv_sampler_t *s, uint64_t *rng_state);
void phase_wv_sampler_draw_batch(
    const phase_wv_sampler_t *s,
    size_t n_shots,
    uint64_t *rng_state,
    uint32_t *out_shots
);
void phase_wv_sampler_free(phase_wv_sampler_t *s);

/* =========================================================================
 * 2. Column-Major (Stim-Style) Bit-Packed Clifford Stabilizer Tableau
 *    - O(N^2) exact simulation for Clifford circuits (H, S, Sdg, X, Y, Z,
 *      CNOT, CZ, SWAP, projective Z-measurement, syndrome sampling)
 *    - Supports N = 1..1057+ qubits (rotated surface code d=23 in ~1-2 ms)
 * ========================================================================= */

typedef struct phase_clifford phase_clifford_t;

phase_clifford_t *phase_clifford_new(uint32_t num_qubits);
void phase_clifford_free(phase_clifford_t *tab);
void phase_clifford_reset(phase_clifford_t *tab);

uint32_t phase_clifford_num_qubits(const phase_clifford_t *tab);
size_t phase_clifford_memory_bytes(const phase_clifford_t *tab);

void phase_clifford_h(phase_clifford_t *tab, uint32_t q);
void phase_clifford_s(phase_clifford_t *tab, uint32_t q);
void phase_clifford_sdg(phase_clifford_t *tab, uint32_t q);
void phase_clifford_x(phase_clifford_t *tab, uint32_t q);
void phase_clifford_y(phase_clifford_t *tab, uint32_t q);
void phase_clifford_z(phase_clifford_t *tab, uint32_t q);
void phase_clifford_cnot(phase_clifford_t *tab, uint32_t ctrl, uint32_t targ);
void phase_clifford_cz(phase_clifford_t *tab, uint32_t a, uint32_t b);
void phase_clifford_swap(phase_clifford_t *tab, uint32_t a, uint32_t b);

/* Exact <psi | Z_q | psi> in {-1, 0, +1} without collapsing the state */
int32_t phase_clifford_expect_z(const phase_clifford_t *tab, uint32_t q);

/* Projective Z-basis measurement. Returns outcome bit (false=0, true=1).
 * If out_is_deterministic != NULL, stores whether the outcome was deterministic. */
bool phase_clifford_measure_z_forced(
    phase_clifford_t *tab,
    uint32_t q,
    bool forced_random_bit,
    bool *out_is_deterministic
);

bool phase_clifford_measure_z(
    phase_clifford_t *tab,
    uint32_t q,
    uint64_t *rng_state,
    bool *out_is_deterministic
);

void phase_clifford_reset_z(
    phase_clifford_t *tab,
    uint32_t q,
    uint64_t *rng_state
);

/* Measures each qubit in ancillas[0..num_ancillas], writes 0/1 to out_bits (if non-NULL),
 * optionally resets ancillas to |0> after measurement, and returns count of 1 outcomes. */
size_t phase_clifford_sample_syndrome(
    phase_clifford_t *tab,
    const uint32_t *ancillas,
    size_t num_ancillas,
    uint64_t *rng_state,
    uint8_t *out_bits,
    bool reset_ancillas
);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_QUANTUM_RT_H */
