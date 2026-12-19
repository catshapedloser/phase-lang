#ifndef PHASE_BIO_CTRL_SIMD_H
#define PHASE_BIO_CTRL_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_MSC_VER)
#define PHASE_ALIGN64 __declspec(align(64))
#else
#define PHASE_ALIGN64 _Alignas(64)
#endif

#if defined(PHASE_FORCE_SCALAR)
#define PHASE_BACKEND_SCALAR 1
#elif defined(__AVX512F__)
#define PHASE_BACKEND_AVX512 1
#elif defined(__AVX2__) && defined(__FMA__)
#define PHASE_BACKEND_AVX2 1
#elif defined(__ARM_NEON) || defined(__aarch64__)
#define PHASE_BACKEND_NEON 1
#else
#define PHASE_BACKEND_SCALAR 1
#endif

/* Returns active SIMD backend name: "AVX-512F", "AVX2+FMA", "ARM64-NEON", or "SCALAR". */
const char *phase_bio_ctrl_backend_name(void);

/* Returns default worker thread count for the current host. */
int phase_bio_ctrl_default_threads(void);

/* Cleanly stops the static POSIX worker pool (no-op on Apple GCD). */
void phase_bio_ctrl_pool_shutdown(void);

/* Setup/teardown helpers for 64-byte aligned buffers (never called inside kernels). */
void *phase_aligned_alloc64(size_t bytes);
void phase_aligned_free64(void *ptr);

/* --------------------------------------------------------------------------
 * Kernel A: Batch 6-State Extended Kalman Filter Predict + Scalar Update
 * -------------------------------------------------------------------------- */
typedef struct {
    size_t count;
    float *px;
    float *py;
    float *pz;
    float *vx;
    float *vy;
    float *vz;
    float *p_pos;
    float *p_vel;
    const float *mx;
    const float *my;
    const float *mz;
    float dt;
    float q_pos;
    float q_vel;
    float r_meas;
} phase_ekf6_soa_t;

void phase_ekf6_batch_scalar(phase_ekf6_soa_t *state, size_t ticks);
void phase_ekf6_batch_simd(phase_ekf6_soa_t *state, size_t ticks, int num_threads);

/* --------------------------------------------------------------------------
 * Kernel B: Bioinformatics DNA Base-Count + GC/CpG + 2-Bit Rolling 16-mer Hash
 * -------------------------------------------------------------------------- */
typedef struct {
    uint64_t count_a;
    uint64_t count_c;
    uint64_t count_g;
    uint64_t count_t;
    uint64_t count_cpg;
    uint64_t kmer_xor_hash;
    double gc_fraction;
} phase_dna_stats_t;

void phase_dna_scan_scalar(const uint8_t *seq, size_t n, phase_dna_stats_t *out);
void phase_dna_scan_simd(const uint8_t *seq, size_t n, phase_dna_stats_t *out, int num_threads);

/* --------------------------------------------------------------------------
 * Kernel C: Quantum Controlled-Phase (CP) 2-Qubit Statevector Butterfly
 * -------------------------------------------------------------------------- */
typedef struct {
    size_t num_qubits;
    double *re;
    double *im;
} phase_quantum_state_t;

typedef struct {
    size_t control_q;
    size_t target_q;
    double theta;
} phase_cphase_gate_t;

void phase_quantum_cphase_scalar(phase_quantum_state_t *state,
                                 const phase_cphase_gate_t *gates,
                                 size_t num_gates);

void phase_quantum_cphase_simd(phase_quantum_state_t *state,
                               const phase_cphase_gate_t *gates,
                               size_t num_gates,
                               int num_threads);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_BIO_CTRL_SIMD_H */
