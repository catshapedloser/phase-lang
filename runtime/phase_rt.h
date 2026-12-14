#ifndef PHASE_RT_H
#define PHASE_RT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__cplusplus)
#define PHASE_NORETURN [[noreturn]]
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define PHASE_NORETURN _Noreturn
#else
#define PHASE_NORETURN
#endif

#define PHASE_SLAB_INITIAL_CAP ((size_t)65536u)
#define PHASE_CACHELINE_ALIGN ((size_t)128u)
#define PHASE_QREG_MAX_QUBITS 24u

/* 16-byte C FFI slice ABI matching &[T] and &mut [T] */
typedef struct {
    const void *ptr;
    size_t len;
} phase_slice_t;

typedef struct {
    void *ptr;
    size_t len;
} phase_mut_slice_t;

/* Opaque slab region arena */
typedef struct phase_region phase_region_t;

/* Opaque dense classical quantum register (1 <= N <= 24) */
typedef struct phase_qreg phase_qreg_t;

/* -------------------------------------------------------------------------
 * Slab Region Arena (zero-GC, O(1) bulk free at lexical region exit)
 * ------------------------------------------------------------------------- */
phase_region_t *phase_region_enter(void);
void *phase_region_alloc(phase_region_t *r, size_t size, size_t align);
void phase_region_reset(phase_region_t *r);
void phase_region_exit(phase_region_t *r);
size_t phase_region_allocated_bytes(const phase_region_t *r);

/* -------------------------------------------------------------------------
 * Trap / Runtime Contract & Disjointness Guards
 * ------------------------------------------------------------------------- */
PHASE_NORETURN void phase_trap(const char *msg, const char *file, uint32_t line);

/* -------------------------------------------------------------------------
 * Deterministic SplitMix64 PRNG (lock-free parallel shot sampling)
 * ------------------------------------------------------------------------- */
uint64_t phase_splitmix64(uint64_t *state);
double phase_prng_f64(uint64_t seed, uint64_t iter);
void phase_prng_tls_seed(uint64_t seed);
uint64_t phase_prng_tls_u64(void);

/* -------------------------------------------------------------------------
 * Basic I/O & Monotonic Timing Helpers
 * ------------------------------------------------------------------------- */
void phase_print_i64(int64_t val);
void phase_print_f64(double val);
void phase_print_str(const char *ptr, size_t len);
int32_t phase_write_ppm(
    const char *path,
    size_t path_len,
    size_t width,
    size_t height,
    const uint8_t *rgb,
    size_t rgb_len
);
int64_t phase_write_bytes(
    const char *path,
    size_t path_len,
    const uint8_t *data,
    size_t data_len
);
int64_t phase_read_bytes(
    const char *path,
    size_t path_len,
    uint8_t *buf,
    size_t buf_len
);
int64_t phase_write_stdout_bytes(const uint8_t *data, size_t data_len);
void phase_rt_init_args(int32_t argc, char **argv);
int64_t phase_cli_arg_count(void);
int64_t phase_cli_arg_bytes(size_t idx, uint8_t *out, size_t out_len);
uint64_t phase_now_ns(void);

/* -------------------------------------------------------------------------
 * Dense Classical Statevector Quantum Register (N <= 24 hard cap)
 * ------------------------------------------------------------------------- */
phase_qreg_t *phase_qreg_new(uint32_t num_qubits);
void phase_qreg_free(phase_qreg_t *qr);
void phase_qreg_h(phase_qreg_t *qr, uint32_t q);
void phase_qreg_x(phase_qreg_t *qr, uint32_t q);
void phase_qreg_rx(phase_qreg_t *qr, uint32_t q, double theta);
void phase_qreg_ry(phase_qreg_t *qr, uint32_t q, double theta);
void phase_qreg_rz(phase_qreg_t *qr, uint32_t q, double theta);
void phase_qreg_cnot(phase_qreg_t *qr, uint32_t ctrl, uint32_t targ);
bool phase_qreg_measure_z(phase_qreg_t *qr, uint32_t q, double u01);
double phase_qreg_exp_zz(const phase_qreg_t *qr, uint32_t q0, uint32_t q1);

/* -------------------------------------------------------------------------
 * Stage 3: Hardware Topology, 128B-Aligned Buffers & GCD Parallel Workpool
 * ------------------------------------------------------------------------- */
uint32_t phase_hw_num_cpus(void);
size_t phase_hw_cacheline_bytes(void);
size_t phase_hw_page_bytes(void);

void *phase_aligned_alloc(size_t align, size_t size);
void phase_aligned_free(void *ptr);

size_t phase_par_default_chunks(size_t total, size_t min_items_per_chunk);
void phase_par_for(size_t count, void *ctx, void (*fn)(void *ctx, size_t idx));
void phase_par_for_ranges(
    size_t total,
    size_t num_chunks,
    void *ctx,
    void (*fn)(void *ctx, size_t chunk_id, size_t start, size_t end)
);

double phase_par_reduce_f64(
    size_t total,
    size_t num_chunks,
    double identity,
    void *ctx,
    double (*chunk_fn)(void *ctx, size_t start, size_t end),
    double (*combine_fn)(double a, double b)
);
float phase_par_reduce_f32(
    size_t total,
    size_t num_chunks,
    float identity,
    void *ctx,
    float (*chunk_fn)(void *ctx, size_t start, size_t end),
    float (*combine_fn)(float a, float b)
);
int64_t phase_par_reduce_i64(
    size_t total,
    size_t num_chunks,
    int64_t identity,
    void *ctx,
    int64_t (*chunk_fn)(void *ctx, size_t start, size_t end),
    int64_t (*combine_fn)(int64_t a, int64_t b)
);

double phase_par_sum_f64(const double *data, size_t len);
float phase_par_sum_f32(const float *data, size_t len);
int64_t phase_par_sum_i64(const int64_t *data, size_t len);

/* -------------------------------------------------------------------------
 * Stage 3: SME2 FMOPA Kernels (implemented in runtime/phase_sme2.c)
 * ------------------------------------------------------------------------- */
int phase_sme2_available(void);
uint64_t phase_sme2_vl_f32(void);
uint64_t phase_sme2_vl_f64(void);

size_t phase_sme2_sgemm_scratch_floats(void);
size_t phase_sme2_dgemm_scratch_doubles(void);

void phase_sme2_sgemm_range(
    const float *A,
    const float *B,
    float *C,
    const float *bias,
    int apply_relu,
    size_t M,
    size_t N,
    size_t K,
    size_t m_start,
    size_t m_end,
    float *scratch
);
void phase_sme2_sgemm(
    const float *A,
    const float *B,
    float *C,
    size_t M,
    size_t N,
    size_t K
);
void phase_sme2_sgemm_bias_relu(
    const float *A,
    const float *B,
    float *C,
    const float *bias,
    int apply_relu,
    size_t M,
    size_t N,
    size_t K
);

void phase_sme2_dgemm_range(
    const double *A,
    const double *B,
    double *C,
    size_t M,
    size_t N,
    size_t K,
    size_t m_start,
    size_t m_end,
    double *scratch
);
void phase_sme2_dgemm(
    const double *A,
    const double *B,
    double *C,
    size_t M,
    size_t N,
    size_t K
);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_RT_H */
