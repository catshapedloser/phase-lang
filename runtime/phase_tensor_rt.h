#ifndef PHASE_TENSOR_RT_H
#define PHASE_TENSOR_RT_H

#include "phase_rt.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------
 * Complex Double & Self-Contained Linear Algebra Kernels (C11/NEON/SME2)
 * ------------------------------------------------------------------------- */
typedef struct {
    double re;
    double im;
} phase_c64_t;

/* Self-contained FP32 GEMM with optional transpose (100% Phase SME2/NEON, no Accelerate) */
void phase_tensor_sgemm_tn(
    int trans_a,
    int trans_b,
    const float *A,
    const float *B,
    float *C,
    size_t M,
    size_t N,
    size_t K
);

/* Complex FP64 row-major GEMM: C (M x N) = A (M x K) * B (K x N) */
void phase_tensor_c64_gemm(
    const phase_c64_t *A,
    const phase_c64_t *B,
    phase_c64_t *C,
    size_t M,
    size_t N,
    size_t K
);

/* Scale-safe Complex Householder QR for row-major A (m x n).
 * Q_out: (m x r), R_out: (r x n) where r = min(m, n). Returns 0 on success. */
int phase_tensor_c64_qr(
    const phase_c64_t *A,
    size_t m,
    size_t n,
    phase_c64_t *Q_out,
    phase_c64_t *R_out
);

/* Scale-safe One-sided Complex Jacobi SVD for row-major A (m x n).
 * U_out: (m x r), S_out: (r), Vt_out: (r x n) where r = min(m, n). Returns 0 on success. */
int phase_tensor_c64_svd(
    const phase_c64_t *A,
    size_t m,
    size_t n,
    phase_c64_t *U_out,
    double *S_out,
    phase_c64_t *Vt_out
);

/* -------------------------------------------------------------------------
 * Dense Row-Major Tensor (Region-Allocated or Heap-Owned)
 * ------------------------------------------------------------------------- */
typedef struct {
    void *data;
    size_t *dims;
    size_t *strides;
    uint32_t rank;
    uint32_t elem_size;
    size_t numel;
    uint8_t in_region;
} phase_tensor_t;

phase_tensor_t phase_tensor_alloc_in_region(
    phase_region_t *reg,
    const size_t *dims,
    uint32_t rank,
    uint32_t elem_size
);
phase_tensor_t phase_tensor_alloc(
    const size_t *dims,
    uint32_t rank,
    uint32_t elem_size
);
void phase_tensor_free(phase_tensor_t *t);
int phase_tensor_reshape(
    const phase_tensor_t *src,
    const size_t *new_dims,
    uint32_t new_rank,
    phase_tensor_t *out
);
int phase_tensor_contract_f32(
    phase_region_t *reg,
    const phase_tensor_t *A,
    const uint32_t *axes_a,
    const phase_tensor_t *B,
    const uint32_t *axes_b,
    uint32_t n_contract,
    phase_tensor_t *out
);
int phase_tensor_contract_f64(
    phase_region_t *reg,
    const phase_tensor_t *A,
    const uint32_t *axes_a,
    const phase_tensor_t *B,
    const uint32_t *axes_b,
    uint32_t n_contract,
    phase_tensor_t *out
);

/* -------------------------------------------------------------------------
 * Mixed-Canonical Matrix Product State (mps<Complex<f64>>[N; chi])
 * ------------------------------------------------------------------------- */
typedef struct phase_mps phase_mps_t;

phase_mps_t *phase_mps_zeros(size_t n_qubits, size_t max_chi);
phase_mps_t *phase_mps_from_product(
    size_t n_qubits,
    size_t max_chi,
    const phase_c64_t *qubit_states_2xn
);
phase_mps_t *phase_mps_from_bits(
    size_t n_qubits,
    size_t max_chi,
    const uint8_t *bits
);
phase_mps_t *phase_mps_clone(const phase_mps_t *mps);
void phase_mps_free(phase_mps_t *mps);

void phase_mps_move_center(phase_mps_t *mps, size_t target);
void phase_mps_apply_1q(phase_mps_t *mps, size_t site, const phase_c64_t u2x2[4]);
void phase_mps_apply_2q_svd(
    phase_mps_t *mps,
    size_t site,
    const phase_c64_t u4x4[16],
    size_t chi_max,
    double eps_tol
);
void phase_mps_apply_2q_pair(
    phase_mps_t *mps,
    size_t q0,
    size_t q1,
    const phase_c64_t u4x4[16],
    size_t chi_max,
    double eps_tol
);

double phase_mps_expectation_local(
    const phase_mps_t *mps,
    size_t site,
    const phase_c64_t op2x2[4]
);
double phase_mps_exp_zz(const phase_mps_t *mps, size_t q0, size_t q1);
double phase_mps_bond_entropy(const phase_mps_t *mps, size_t bond);
double phase_mps_truncation_error(const phase_mps_t *mps);
size_t phase_mps_max_bond_dim(const phase_mps_t *mps);
size_t phase_mps_peak_bytes(const phase_mps_t *mps);
size_t phase_mps_n_qubits(const phase_mps_t *mps);
bool phase_mps_measure_z(phase_mps_t *mps, size_t site, double u01);
void phase_mps_reset_z(phase_mps_t *mps, size_t site, double u01);
void phase_mps_record_last_cert(double trunc_err, size_t max_chi);
double phase_mps_last_truncation_error(void);
size_t phase_mps_last_max_bond_dim(void);
phase_c64_t phase_mps_inner_product(const phase_mps_t *bra, const phase_mps_t *ket);
int phase_mps_to_dense(
    const phase_mps_t *mps,
    phase_c64_t *out_amps,
    size_t max_amps
);

/* -------------------------------------------------------------------------
 * MPS VQE Reverse-Mode Adjoint AD (chi_lam >= 3 * chi_psi + N<=26 fallback)
 * ------------------------------------------------------------------------- */
typedef enum {
    PHASE_GATE_H = 0,
    PHASE_GATE_X = 1,
    PHASE_GATE_RX = 2,
    PHASE_GATE_RY = 3,
    PHASE_GATE_RZ = 4,
    PHASE_GATE_CNOT = 5,
    PHASE_GATE_CZ = 6,
    PHASE_GATE_RZZ = 7
} phase_vqe_gate_kind_t;

typedef struct {
    phase_vqe_gate_kind_t kind;
    size_t q0;
    size_t q1;
    int32_t param_idx; /* -1 if fixed gate, >= 0 index into theta[] */
} phase_vqe_gate_t;

typedef struct {
    size_t n_qubits;
    const double *hx;  /* len n_qubits (nullable) */
    const double *hz;  /* len n_qubits (nullable) */
    const double *jzz; /* len n_qubits - 1 (nullable) */
} phase_ising_ham_t;

typedef struct {
    double *grads; /* allocated inside caller's phase_region_t */
    size_t n_params;
    double energy;
    size_t chi_psi;
    size_t chi_lam; /* guaranteed >= 3 * chi_psi */
    double initial_trunc_err;
    double trunc_err;
    bool fallback_triggered;
    char warning[256];
} phase_mps_ad_result_t;

double phase_mps_ising_energy(
    const phase_mps_t *psi,
    const phase_ising_ham_t *ham
);
phase_mps_t *phase_mps_apply_ising_mpo(
    const phase_mps_t *psi,
    const phase_ising_ham_t *ham,
    size_t chi_lam
);
int phase_mps_vqe_grad(
    phase_region_t *reg,
    size_t n_qubits,
    size_t chi_psi,
    const phase_vqe_gate_t *gates,
    size_t n_gates,
    const double *theta,
    size_t n_params,
    const phase_ising_ham_t *ham,
    phase_mps_ad_result_t *out
);

/* -------------------------------------------------------------------------
 * Zero-Pack RTL GCD MpoLinear + Region-Scoped Reverse-Mode AD
 * ------------------------------------------------------------------------- */
typedef struct phase_mpo_linear phase_mpo_linear_t;
typedef struct phase_mpo_ad_region phase_mpo_ad_region_t;

typedef struct {
    float *dx;        /* [batch * d_tot] allocated in caller's grad_reg */
    float *dg[4];     /* LTR gradients allocated in caller's grad_reg */
    float *dw_rtl[4]; /* RTL gradients allocated in caller's grad_reg */
    size_t dx_len;
    size_t core_len[4];
} phase_mpo_grads_t;

phase_mpo_linear_t *phase_mpo_linear_create(
    const size_t dims[4],
    const size_t ranks[5],
    uint64_t seed
);
phase_mpo_linear_t *phase_mpo_linear_from_cores(
    const size_t dims[4],
    const size_t ranks[5],
    const float *const cores_ltr[4]
);
void phase_mpo_linear_free(phase_mpo_linear_t *mpo);

size_t phase_mpo_linear_total_params(const phase_mpo_linear_t *mpo);
size_t phase_mpo_linear_dim_total(const phase_mpo_linear_t *mpo);
size_t phase_mpo_linear_core_len(const phase_mpo_linear_t *mpo, size_t k);
void phase_mpo_linear_get_core_ltr(const phase_mpo_linear_t *mpo, size_t k, float *out);
void phase_mpo_linear_set_core_ltr(phase_mpo_linear_t *mpo, size_t k, const float *in);

void phase_mpo_linear_forward_ltr(
    const phase_mpo_linear_t *mpo,
    const float *x,
    float *y,
    size_t batch,
    phase_region_t *scratch_reg
);
void phase_mpo_linear_forward_fast(
    const phase_mpo_linear_t *mpo,
    const float *x,
    float *y,
    size_t batch
);
void phase_mpo_linear_to_dense(const phase_mpo_linear_t *mpo, float *out_dxd);

phase_mpo_ad_region_t *phase_mpo_ad_region_create(phase_region_t *reg);
void phase_mpo_ad_region_free(phase_mpo_ad_region_t *ad);
size_t phase_mpo_ad_region_tape_bytes(
    const phase_mpo_linear_t *mpo,
    size_t batch
);
void phase_mpo_ad_forward(
    const phase_mpo_linear_t *mpo,
    phase_mpo_ad_region_t *ad,
    const float *x,
    float *y,
    size_t batch
);
int phase_mpo_ad_backward(
    const phase_mpo_linear_t *mpo,
    phase_mpo_ad_region_t *ad,
    phase_region_t *grad_reg,
    const float *x,
    const float *dy,
    size_t batch,
    phase_mpo_grads_t *out_grads
);

/* Generational-handle, thread-safe, leak-tracked native Phase `mpo_*` API */
int64_t phase_mpo_handle_create(
    size_t d0,
    size_t d1,
    size_t d2,
    size_t d3,
    size_t chi,
    uint64_t seed
);
int32_t phase_mpo_handle_forward(
    int64_t handle,
    const float *x,
    size_t x_len,
    float *y,
    size_t y_len,
    size_t batch
);
double phase_mpo_handle_backward_adamw(
    int64_t handle,
    const float *x,
    size_t x_len,
    const float *dy,
    size_t dy_len,
    float *dx,
    size_t dx_len,
    size_t batch,
    float lr,
    float weight_decay
);
double phase_mpo_handle_verify_fd(
    int64_t handle,
    const float *x,
    size_t x_len,
    const float *dy,
    size_t dy_len,
    size_t batch,
    size_t samples_per_core
);
int64_t phase_mpo_handle_total_params(int64_t handle);
int64_t phase_mpo_handle_dim_total(int64_t handle);
int64_t phase_mpo_handle_export_f32(int64_t handle, float *out_buf, size_t out_len);
int64_t phase_mpo_handle_import_f32(int64_t handle, const float *in_buf, size_t in_len);
int32_t phase_mpo_handle_free(int64_t handle);
int64_t phase_mpo_live_allocs(void);
int64_t phase_mpo_live_bytes(void);

/* -------------------------------------------------------------------------
 * Fused NEON CPU Neural Ops (Sprint V2.6B Native ML Builtins)
 * ------------------------------------------------------------------------- */
int32_t phase_tensor_rmsnorm_f32(
    const float *x,
    size_t x_len,
    const float *weight,
    size_t w_len,
    float *out,
    size_t out_len,
    size_t rows,
    size_t dim,
    float eps
);
int32_t phase_tensor_silu_mul_f32(
    const float *gate,
    size_t gate_len,
    const float *up,
    size_t up_len,
    float *out,
    size_t out_len,
    size_t n
);
int32_t phase_tensor_softmax_f32(
    const float *x,
    size_t x_len,
    float *out,
    size_t out_len,
    size_t rows,
    size_t cols
);
int32_t phase_tensor_rope_f32(
    float *q,
    size_t q_len,
    float *k,
    size_t k_len,
    size_t n_heads,
    size_t n_kv_heads,
    size_t head_dim,
    size_t pos,
    float theta
);
double phase_tensor_kl_div_f32(
    const float *student_logits,
    size_t s_len,
    const float *teacher_logits,
    size_t t_len,
    float *grad_student,
    size_t g_len,
    size_t rows,
    size_t vocab,
    float temp
);
int32_t phase_tensor_adamw_f32(
    float *params,
    size_t p_len,
    const float *grads,
    size_t g_len,
    float *m,
    size_t m_len,
    float *v,
    size_t v_len,
    size_t n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float wd,
    uint64_t step
);

/* -------------------------------------------------------------------------
 * Contraction Order Planner
 * ------------------------------------------------------------------------- */
typedef struct {
    size_t left;
    size_t right;
    size_t out_id;
    uint64_t flops;
    size_t out_bytes;
} phase_contraction_step_t;

typedef struct {
    phase_contraction_step_t *steps;
    size_t n_steps;
    uint64_t total_flops;
    size_t peak_bytes;
} phase_contraction_plan_t;

int phase_plan_contraction(
    phase_region_t *reg,
    size_t n_tensors,
    const uint32_t *ranks,
    const uint32_t *const *tensor_axes,
    const size_t *const *tensor_dims,
    const uint32_t *out_axes,
    uint32_t out_rank,
    int minimize_memory,
    phase_contraction_plan_t *out_plan
);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_TENSOR_RT_H */
