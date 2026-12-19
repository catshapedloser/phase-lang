#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "phase_rt.h"

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* Guard against absurd slab sizes that exceed virtual address space or ASan limits */
#define PHASE_MAX_SLAB_BYTES ((size_t)1u << 34)

typedef struct phase_slab {
    struct phase_slab *next;
    size_t cap;
    size_t offset;
    _Alignas(128) uint8_t data[];
} phase_slab_t;

_Static_assert(sizeof(phase_slab_t) == 128, "phase_slab_t header must be 128 bytes");
_Static_assert(sizeof(phase_slice_t) == 16, "phase_slice_t ABI must be 16 bytes");
_Static_assert(sizeof(phase_mut_slice_t) == 16, "phase_mut_slice_t ABI must be 16 bytes");

struct phase_region {
    phase_slab_t *head;
    phase_slab_t *initial;
    size_t next_slab_cap;
};

struct phase_qreg {
    uint32_t num_qubits;
    size_t num_amps;
    double *re;
    double *im;
};

static phase_slab_t *phase_slab_new(size_t min_cap) {
    if (min_cap == 0u) {
        min_cap = PHASE_CACHELINE_ALIGN;
    }
    if (min_cap > PHASE_MAX_SLAB_BYTES) {
        return NULL;
    }
    if (min_cap > SIZE_MAX - sizeof(phase_slab_t) - (PHASE_CACHELINE_ALIGN - 1u)) {
        return NULL;
    }
    size_t raw = sizeof(phase_slab_t) + min_cap;
    size_t total = (raw + (PHASE_CACHELINE_ALIGN - 1u)) & ~(PHASE_CACHELINE_ALIGN - 1u);
    phase_slab_t *slab = (phase_slab_t *)aligned_alloc(PHASE_CACHELINE_ALIGN, total);
    if (slab == NULL) {
        return NULL;
    }
    slab->next = NULL;
    slab->cap = total - sizeof(phase_slab_t);
    slab->offset = 0u;
    return slab;
}

phase_region_t *phase_region_enter(void) {
    phase_region_t *r = (phase_region_t *)malloc(sizeof(phase_region_t));
    if (r == NULL) {
        return NULL;
    }
    phase_slab_t *initial = phase_slab_new(PHASE_SLAB_INITIAL_CAP);
    if (initial == NULL) {
        free(r);
        return NULL;
    }
    r->head = initial;
    r->initial = initial;
    r->next_slab_cap = PHASE_SLAB_INITIAL_CAP * 2u;
    return r;
}

void *phase_region_alloc(phase_region_t *r, size_t size, size_t align) {
    if (r == NULL) {
        return NULL;
    }
    if (align == 0u) {
        align = PHASE_CACHELINE_ALIGN;
    }
    if ((align & (align - 1u)) != 0u) {
        return NULL;
    }

    size_t eff_align = align < PHASE_CACHELINE_ALIGN ? PHASE_CACHELINE_ALIGN : align;
    size_t eff_size = size == 0u ? 1u : size;

    size_t align_slack = eff_align - PHASE_CACHELINE_ALIGN;
    if (eff_size > SIZE_MAX - align_slack) {
        return NULL;
    }
    size_t needed_cap = eff_size + align_slack;
    if (needed_cap > PHASE_MAX_SLAB_BYTES) {
        return NULL;
    }

    /* Fast path: bump allocate from current head slab */
    phase_slab_t *head = r->head;
    if (head != NULL) {
        uintptr_t base = (uintptr_t)head->data;
        uintptr_t cur = base + head->offset;
        uintptr_t mask = (uintptr_t)(eff_align - 1u);
        if (cur <= UINTPTR_MAX - mask) {
            uintptr_t aligned = (cur + mask) & ~mask;
            size_t padding = (size_t)(aligned - cur);
            size_t avail = head->cap - head->offset;
            if (padding <= avail && eff_size <= avail - padding) {
                head->offset += padding + eff_size;
                return (void *)aligned;
            }
        }
    }

    /* Slow path: allocate a new chained slab */
    if (needed_cap <= r->next_slab_cap) {
        phase_slab_t *slab = phase_slab_new(r->next_slab_cap);
        if (slab == NULL) {
            return NULL;
        }
        slab->next = r->head;
        r->head = slab;
        if (r->next_slab_cap <= PHASE_MAX_SLAB_BYTES / 2u) {
            r->next_slab_cap *= 2u;
        }
        uintptr_t base = (uintptr_t)slab->data;
        uintptr_t mask = (uintptr_t)(eff_align - 1u);
        if (base > UINTPTR_MAX - mask) {
            return NULL;
        }
        uintptr_t aligned = (base + mask) & ~mask;
        size_t padding = (size_t)(aligned - base);
        slab->offset = padding + eff_size;
        return (void *)aligned;
    } else {
        /* Oversized allocation: insert behind head to keep head's remaining space usable */
        phase_slab_t *slab = phase_slab_new(needed_cap);
        if (slab == NULL) {
            return NULL;
        }
        if (r->head != NULL) {
            slab->next = r->head->next;
            r->head->next = slab;
        } else {
            slab->next = NULL;
            r->head = slab;
        }
        uintptr_t base = (uintptr_t)slab->data;
        uintptr_t mask = (uintptr_t)(eff_align - 1u);
        if (base > UINTPTR_MAX - mask) {
            return NULL;
        }
        uintptr_t aligned = (base + mask) & ~mask;
        size_t padding = (size_t)(aligned - base);
        slab->offset = padding + eff_size;
        return (void *)aligned;
    }
}

void phase_region_reset(phase_region_t *r) {
    if (r == NULL) {
        return;
    }
    phase_slab_t *cur = r->head;
    while (cur != NULL) {
        phase_slab_t *next = cur->next;
        if (cur != r->initial) {
            free(cur);
        }
        cur = next;
    }
    if (r->initial != NULL) {
        r->initial->next = NULL;
        r->initial->offset = 0u;
    }
    r->head = r->initial;
    r->next_slab_cap = PHASE_SLAB_INITIAL_CAP * 2u;
}

void phase_region_exit(phase_region_t *r) {
    if (r == NULL) {
        return;
    }
    phase_slab_t *cur = r->head;
    while (cur != NULL) {
        phase_slab_t *next = cur->next;
        free(cur);
        cur = next;
    }
    r->head = NULL;
    r->initial = NULL;
    free(r);
}

size_t phase_region_allocated_bytes(const phase_region_t *r) {
    if (r == NULL) {
        return 0u;
    }
    size_t total = sizeof(phase_region_t);
    const phase_slab_t *cur = r->head;
    while (cur != NULL) {
        size_t slab_bytes = sizeof(phase_slab_t) + cur->cap;
        if (total > SIZE_MAX - slab_bytes) {
            return SIZE_MAX;
        }
        total += slab_bytes;
        cur = cur->next;
    }
    return total;
}

PHASE_NORETURN void phase_trap(const char *msg, const char *file, uint32_t line) {
    const char *safe_msg = msg != NULL ? msg : "(null trap message)";
    const char *safe_file = file != NULL ? file : "(unknown)";
    fprintf(stderr, "phase runtime trap at %s:%u: %s\n", safe_file, (unsigned)line, safe_msg);
    fflush(stderr);
    abort();
}

static _Thread_local uint64_t g_phase_tls_rng_state = 6364136223846793005ULL;

static inline uint64_t phase_splitmix64_mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

uint64_t phase_splitmix64(uint64_t *state) {
    if (state == NULL) {
        phase_trap("phase_splitmix64: NULL state pointer", __FILE__, __LINE__);
    }
    uint64_t z = __atomic_add_fetch(state, 0x9e3779b97f4a7c15ULL, __ATOMIC_RELAXED);
    return phase_splitmix64_mix(z);
}

void phase_prng_tls_seed(uint64_t seed) {
    g_phase_tls_rng_state = seed;
}

uint64_t phase_prng_tls_u64(void) {
    uint64_t z = (g_phase_tls_rng_state += 0x9e3779b97f4a7c15ULL);
    return phase_splitmix64_mix(z);
}

double phase_prng_f64(uint64_t seed, uint64_t iter) {
    uint64_t s = seed ^ 0x9e3779b97f4a7c15ULL;
    s += 0x9e3779b97f4a7c15ULL;
    (void)phase_splitmix64_mix(s);
    s += iter * 0xbf58476d1ce4e5b9ULL;
    s += 0x9e3779b97f4a7c15ULL;
    uint64_t r = phase_splitmix64_mix(s);
    return (double)(r >> 11) * 0x1.0p-53;
}

void phase_print_i64(int64_t val) {
    printf("%" PRId64 "\n", val);
}

void phase_print_f64(double val) {
    printf("%.15g\n", val);
}

void phase_print_str(const char *ptr, size_t len) {
    if (ptr != NULL && len > 0u) {
        (void)fwrite(ptr, 1u, len, stdout);
    }
    putchar('\n');
}

int32_t phase_write_ppm(
    const char *path,
    size_t path_len,
    size_t width,
    size_t height,
    const uint8_t *rgb,
    size_t rgb_len
) {
    if (path == NULL || path_len == 0u || path_len >= 4096u) {
        return -1;
    }
    if (width == 0u || height == 0u || rgb == NULL) {
        return -2;
    }
    if (width > SIZE_MAX / height) {
        return -3;
    }
    size_t pixels = width * height;
    if (pixels > SIZE_MAX / 3u) {
        return -3;
    }
    size_t need = pixels * 3u;
    if (rgb_len < need) {
        return -4;
    }
    for (size_t i = 0u; i < path_len; ++i) {
        if (path[i] == '\0') {
            return -5;
        }
    }
    char path_buf[4096];
    memcpy(path_buf, path, path_len);
    path_buf[path_len] = '\0';

    FILE *fp = fopen(path_buf, "wb");
    if (fp == NULL) {
        return -6;
    }
    int hdr = fprintf(fp, "P6\n%zu %zu\n255\n", width, height);
    if (hdr < 0) {
        fclose(fp);
        return -7;
    }
    size_t wrote = fwrite(rgb, 1u, need, fp);
    int rc = fclose(fp);
    if (wrote != need || rc != 0) {
        return -8;
    }
    return 0;
}

int64_t phase_write_bytes(
    const char *path,
    size_t path_len,
    const uint8_t *data,
    size_t data_len
) {
    if (path == NULL || path_len == 0u || path_len >= 4096u) {
        return -1;
    }
    if (data_len > 0u && data == NULL) {
        return -2;
    }
    if (data_len > (size_t)INT64_MAX) {
        return -3;
    }
    for (size_t i = 0u; i < path_len; ++i) {
        if (path[i] == '\0') {
            return -5;
        }
    }
    char path_buf[4096];
    memcpy(path_buf, path, path_len);
    path_buf[path_len] = '\0';

    FILE *fp = fopen(path_buf, "wb");
    if (fp == NULL) {
        return -6;
    }
    size_t total = 0u;
    while (total < data_len) {
        size_t w = fwrite(data + total, 1u, data_len - total, fp);
        if (w == 0u) {
            (void)fclose(fp);
            return -7;
        }
        total += w;
    }
    int rc = fclose(fp);
    if (rc != 0) {
        return -8;
    }
    return (int64_t)total;
}

int64_t phase_read_bytes(
    const char *path,
    size_t path_len,
    uint8_t *buf,
    size_t buf_len
) {
    if (path == NULL || path_len == 0u || path_len >= 4096u) {
        return -1;
    }
    if (buf_len > 0u && buf == NULL) {
        return -2;
    }
    if (buf_len > (size_t)INT64_MAX) {
        return -3;
    }
    for (size_t i = 0u; i < path_len; ++i) {
        if (path[i] == '\0') {
            return -5;
        }
    }
    char path_buf[4096];
    memcpy(path_buf, path, path_len);
    path_buf[path_len] = '\0';

    FILE *fp = fopen(path_buf, "rb");
    if (fp == NULL) {
        return -6;
    }
    struct stat st;
    if (fstat(fileno(fp), &st) != 0 || S_ISDIR(st.st_mode)) {
        (void)fclose(fp);
        return -6;
    }
    size_t total = 0u;
    while (total < buf_len) {
        size_t r = fread(buf + total, 1u, buf_len - total, fp);
        if (r == 0u) {
            if (ferror(fp)) {
                (void)fclose(fp);
                return -7;
            }
            break;
        }
        total += r;
    }
    int rc = fclose(fp);
    if (rc != 0) {
        return -8;
    }
    return (int64_t)total;
}

int64_t phase_write_stdout_bytes(const uint8_t *data, size_t data_len) {
    if (data_len > 0u && data == NULL) {
        return -2;
    }
    if (data_len > (size_t)INT64_MAX) {
        return -3;
    }
    if (data_len == 0u) {
        return 0;
    }
    size_t total = 0u;
    while (total < data_len) {
        size_t w = fwrite(data + total, 1u, data_len - total, stdout);
        if (w == 0u) {
            return -7;
        }
        total += w;
    }
    if (fflush(stdout) != 0) {
        return -8;
    }
    return (int64_t)total;
}

static int32_t g_phase_cli_argc = 0;
static char **g_phase_cli_argv = NULL;

void phase_rt_init_args(int32_t argc, char **argv) {
    if (argc <= 0 || argv == NULL) {
        g_phase_cli_argc = 0;
        g_phase_cli_argv = NULL;
        return;
    }
    g_phase_cli_argc = argc;
    g_phase_cli_argv = argv;
}

int64_t phase_cli_arg_count(void) {
    return (g_phase_cli_argc > 0 && g_phase_cli_argv != NULL) ? (int64_t)g_phase_cli_argc : 0;
}

int64_t phase_cli_arg_bytes(size_t idx, uint8_t *out, size_t out_len) {
    if (g_phase_cli_argc <= 0 || g_phase_cli_argv == NULL || idx >= (size_t)g_phase_cli_argc) {
        return -1;
    }
    const char *arg = g_phase_cli_argv[idx];
    if (arg == NULL) {
        return -1;
    }
    if (out_len > 0u && out == NULL) {
        return -2;
    }
    size_t slen = strlen(arg);
    if (slen > (size_t)INT64_MAX) {
        return -3;
    }
    size_t ncopy = slen < out_len ? slen : out_len;
    if (ncopy > 0u) {
        memcpy(out, arg, ncopy);
    }
    return (int64_t)ncopy;
}

uint64_t phase_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0u;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void phase_qreg_check_qubit(const phase_qreg_t *qr, uint32_t q, const char *op) {
    if (qr == NULL) {
        phase_trap(op != NULL ? op : "qreg: NULL qreg", __FILE__, __LINE__);
    }
    if (q >= qr->num_qubits) {
        phase_trap("qreg: qubit index out of bounds", __FILE__, __LINE__);
    }
}

phase_qreg_t *phase_qreg_new(uint32_t num_qubits) {
    if (num_qubits == 0u || num_qubits > PHASE_QREG_MAX_QUBITS) {
        phase_trap("phase_qreg_new: num_qubits must satisfy 1 <= N <= 24", __FILE__, __LINE__);
    }
    size_t num_amps = (size_t)1u << num_qubits;
    size_t pad_amps =
        ((num_amps * sizeof(double) + (PHASE_CACHELINE_ALIGN - 1u)) &
         ~(PHASE_CACHELINE_ALIGN - 1u)) /
        sizeof(double);
    size_t total_bytes = pad_amps * sizeof(double) * 2u;

    phase_qreg_t *qr = (phase_qreg_t *)malloc(sizeof(phase_qreg_t));
    if (qr == NULL) {
        phase_trap("phase_qreg_new: out of memory allocating qreg header", __FILE__, __LINE__);
    }
    double *buf = (double *)aligned_alloc(PHASE_CACHELINE_ALIGN, total_bytes);
    if (buf == NULL) {
        free(qr);
        phase_trap("phase_qreg_new: out of memory allocating statevector", __FILE__, __LINE__);
    }
    memset(buf, 0, total_bytes);
    qr->num_qubits = num_qubits;
    qr->num_amps = num_amps;
    qr->re = buf;
    qr->im = buf + pad_amps;
    qr->re[0] = 1.0;
    return qr;
}

void phase_qreg_free(phase_qreg_t *qr) {
    if (qr == NULL) {
        return;
    }
    free(qr->re);
    qr->re = NULL;
    qr->im = NULL;
    free(qr);
}

void phase_qreg_h(phase_qreg_t *qr, uint32_t q) {
    phase_qreg_check_qubit(qr, q, "phase_qreg_h: NULL qreg");
    const double inv_sqrt2 = 0.70710678118654752440;
    const size_t num_amps = qr->num_amps;
    double * restrict re = qr->re;
    double * restrict im = qr->im;

    if (q == 0u) {
        for (size_t i0 = 0u; i0 < num_amps; i0 += 2u) {
            size_t i1 = i0 + 1u;
            double r0 = re[i0], m0 = im[i0];
            double r1 = re[i1], m1 = im[i1];
            re[i0] = inv_sqrt2 * (r0 + r1);
            im[i0] = inv_sqrt2 * (m0 + m1);
            re[i1] = inv_sqrt2 * (r0 - r1);
            im[i1] = inv_sqrt2 * (m0 - m1);
        }
        return;
    }

    const size_t step = (size_t)1u << q;
    const size_t stride = step << 1u;
    for (size_t base = 0u; base < num_amps; base += stride) {
        for (size_t off = 0u; off < step; ++off) {
            size_t i0 = base + off;
            size_t i1 = i0 + step;
            double r0 = re[i0], m0 = im[i0];
            double r1 = re[i1], m1 = im[i1];
            re[i0] = inv_sqrt2 * (r0 + r1);
            im[i0] = inv_sqrt2 * (m0 + m1);
            re[i1] = inv_sqrt2 * (r0 - r1);
            im[i1] = inv_sqrt2 * (m0 - m1);
        }
    }
}

void phase_qreg_x(phase_qreg_t *qr, uint32_t q) {
    phase_qreg_check_qubit(qr, q, "phase_qreg_x: NULL qreg");
    const size_t num_amps = qr->num_amps;
    double * restrict re = qr->re;
    double * restrict im = qr->im;

    if (q == 0u) {
        for (size_t i0 = 0u; i0 < num_amps; i0 += 2u) {
            size_t i1 = i0 + 1u;
            double tr = re[i0], tm = im[i0];
            re[i0] = re[i1];
            im[i0] = im[i1];
            re[i1] = tr;
            im[i1] = tm;
        }
        return;
    }

    const size_t step = (size_t)1u << q;
    const size_t stride = step << 1u;
    for (size_t base = 0u; base < num_amps; base += stride) {
        for (size_t off = 0u; off < step; ++off) {
            size_t i0 = base + off;
            size_t i1 = i0 + step;
            double tr = re[i0], tm = im[i0];
            re[i0] = re[i1];
            im[i0] = im[i1];
            re[i1] = tr;
            im[i1] = tm;
        }
    }
}

void phase_qreg_rx(phase_qreg_t *qr, uint32_t q, double theta) {
    phase_qreg_check_qubit(qr, q, "phase_qreg_rx: NULL qreg");
    const double half = 0.5 * theta;
    const double c = cos(half);
    const double s = sin(half);
    const size_t num_amps = qr->num_amps;
    double * restrict re = qr->re;
    double * restrict im = qr->im;

    if (q == 0u) {
        for (size_t i0 = 0u; i0 < num_amps; i0 += 2u) {
            size_t i1 = i0 + 1u;
            double r0 = re[i0], m0 = im[i0];
            double r1 = re[i1], m1 = im[i1];
            re[i0] = c * r0 + s * m1;
            im[i0] = c * m0 - s * r1;
            re[i1] = c * r1 + s * m0;
            im[i1] = c * m1 - s * r0;
        }
        return;
    }

    const size_t step = (size_t)1u << q;
    const size_t stride = step << 1u;
    for (size_t base = 0u; base < num_amps; base += stride) {
        for (size_t off = 0u; off < step; ++off) {
            size_t i0 = base + off;
            size_t i1 = i0 + step;
            double r0 = re[i0], m0 = im[i0];
            double r1 = re[i1], m1 = im[i1];
            re[i0] = c * r0 + s * m1;
            im[i0] = c * m0 - s * r1;
            re[i1] = c * r1 + s * m0;
            im[i1] = c * m1 - s * r0;
        }
    }
}

void phase_qreg_ry(phase_qreg_t *qr, uint32_t q, double theta) {
    phase_qreg_check_qubit(qr, q, "phase_qreg_ry: NULL qreg");
    const double half = 0.5 * theta;
    const double c = cos(half);
    const double s = sin(half);
    const size_t num_amps = qr->num_amps;
    double * restrict re = qr->re;
    double * restrict im = qr->im;

    if (q == 0u) {
        for (size_t i0 = 0u; i0 < num_amps; i0 += 2u) {
            size_t i1 = i0 + 1u;
            double r0 = re[i0], m0 = im[i0];
            double r1 = re[i1], m1 = im[i1];
            re[i0] = c * r0 - s * r1;
            im[i0] = c * m0 - s * m1;
            re[i1] = s * r0 + c * r1;
            im[i1] = s * m0 + c * m1;
        }
        return;
    }

    const size_t step = (size_t)1u << q;
    const size_t stride = step << 1u;
    for (size_t base = 0u; base < num_amps; base += stride) {
        for (size_t off = 0u; off < step; ++off) {
            size_t i0 = base + off;
            size_t i1 = i0 + step;
            double r0 = re[i0], m0 = im[i0];
            double r1 = re[i1], m1 = im[i1];
            re[i0] = c * r0 - s * r1;
            im[i0] = c * m0 - s * m1;
            re[i1] = s * r0 + c * r1;
            im[i1] = s * m0 + c * m1;
        }
    }
}

void phase_qreg_rz(phase_qreg_t *qr, uint32_t q, double theta) {
    phase_qreg_check_qubit(qr, q, "phase_qreg_rz: NULL qreg");
    const double half = 0.5 * theta;
    const double c = cos(half);
    const double s = sin(half);
    const size_t num_amps = qr->num_amps;
    double * restrict re = qr->re;
    double * restrict im = qr->im;

    if (q == 0u) {
        for (size_t i0 = 0u; i0 < num_amps; i0 += 2u) {
            size_t i1 = i0 + 1u;
            double r0 = re[i0], m0 = im[i0];
            double r1 = re[i1], m1 = im[i1];
            re[i0] = c * r0 + s * m0;
            im[i0] = c * m0 - s * r0;
            re[i1] = c * r1 - s * m1;
            im[i1] = c * m1 + s * r1;
        }
        return;
    }

    const size_t step = (size_t)1u << q;
    const size_t stride = step << 1u;
    for (size_t base = 0u; base < num_amps; base += stride) {
        for (size_t off = 0u; off < step; ++off) {
            size_t i0 = base + off;
            size_t i1 = i0 + step;
            double r0 = re[i0], m0 = im[i0];
            double r1 = re[i1], m1 = im[i1];
            re[i0] = c * r0 + s * m0;
            im[i0] = c * m0 - s * r0;
            re[i1] = c * r1 - s * m1;
            im[i1] = c * m1 + s * r1;
        }
    }
}

void phase_qreg_cnot(phase_qreg_t *qr, uint32_t ctrl, uint32_t targ) {
    phase_qreg_check_qubit(qr, ctrl, "phase_qreg_cnot: NULL qreg");
    phase_qreg_check_qubit(qr, targ, "phase_qreg_cnot: NULL qreg");
    if (ctrl == targ) {
        phase_trap("phase_qreg_cnot: control and target qubits must be disjoint (i != j)",
                   __FILE__, __LINE__);
    }
    const size_t num_amps = qr->num_amps;
    const size_t ctrl_mask = (size_t)1u << ctrl;
    const size_t targ_mask = (size_t)1u << targ;
    double * restrict re = qr->re;
    double * restrict im = qr->im;

    for (size_t i = 0u; i < num_amps; ++i) {
        if ((i & ctrl_mask) != 0u && (i & targ_mask) == 0u) {
            size_t j = i | targ_mask;
            double tr = re[i];
            double tm = im[i];
            re[i] = re[j];
            im[i] = im[j];
            re[j] = tr;
            im[j] = tm;
        }
    }
}

bool phase_qreg_measure_z(phase_qreg_t *qr, uint32_t q, double u01) {
    phase_qreg_check_qubit(qr, q, "phase_qreg_measure_z: NULL qreg");
    const size_t num_amps = qr->num_amps;
    const size_t mask = (size_t)1u << q;
    const double * restrict re_c = qr->re;
    const double * restrict im_c = qr->im;

    double p0 = 0.0;
    double p1 = 0.0;
    for (size_t i = 0u; i < num_amps; ++i) {
        double prob = re_c[i] * re_c[i] + im_c[i] * im_c[i];
        if ((i & mask) != 0u) {
            p1 += prob;
        } else {
            p0 += prob;
        }
    }

    double total = p0 + p1;
    double threshold = total > 0.0 ? (p1 / total) : 0.0;
    if (!(u01 >= 0.0)) {
        u01 = 0.0;
    } else if (u01 >= 1.0) {
        u01 = 1.0 - 0x1.0p-53;
    }

    bool outcome = (u01 < threshold);
    double kept_prob = outcome ? p1 : p0;
    double inv_norm = kept_prob > 0.0 ? (1.0 / sqrt(kept_prob)) : 0.0;

    double * restrict re = qr->re;
    double * restrict im = qr->im;
    for (size_t i = 0u; i < num_amps; ++i) {
        bool bit = ((i & mask) != 0u);
        if (bit == outcome) {
            re[i] *= inv_norm;
            im[i] *= inv_norm;
        } else {
            re[i] = 0.0;
            im[i] = 0.0;
        }
    }
    return outcome;
}

double phase_qreg_exp_zz(const phase_qreg_t *qr, uint32_t q0, uint32_t q1) {
    phase_qreg_check_qubit(qr, q0, "phase_qreg_exp_zz: NULL qreg");
    phase_qreg_check_qubit(qr, q1, "phase_qreg_exp_zz: NULL qreg");
    if (q0 == q1) {
        phase_trap("phase_qreg_exp_zz: qubits must be disjoint (i != j)", __FILE__, __LINE__);
    }
    const size_t num_amps = qr->num_amps;
    const double * restrict re = qr->re;
    const double * restrict im = qr->im;
    double acc = 0.0;
    for (size_t i = 0u; i < num_amps; ++i) {
        uint32_t b0 = (uint32_t)((i >> q0) & 1u);
        uint32_t b1 = (uint32_t)((i >> q1) & 1u);
        double sign = (b0 == b1) ? 1.0 : -1.0;
        double prob = re[i] * re[i] + im[i] * im[i];
        acc += sign * prob;
    }
    return acc;
}


/* =========================================================================
 * Stage 3: Hardware Topology, 128B-Aligned Buffers & GCD Parallel Workpool
 * ========================================================================= */

uint32_t phase_hw_num_cpus(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1L) {
        return 1u;
    }
    if (n > 256L) {
        return 256u;
    }
    return (uint32_t)n;
}

size_t phase_hw_cacheline_bytes(void) {
    return PHASE_CACHELINE_ALIGN;
}

size_t phase_hw_page_bytes(void) {
    long p = sysconf(_SC_PAGESIZE);
    if (p <= 0L) {
        return (size_t)16384u;
    }
    return (size_t)p;
}

void *phase_aligned_alloc(size_t align, size_t size) {
    if (align == 0u) {
        align = PHASE_CACHELINE_ALIGN;
    }
    if ((align & (align - 1u)) != 0u) {
        return NULL;
    }
    size_t eff_align = align < sizeof(void *) ? sizeof(void *) : align;
    size_t eff_size = size == 0u ? eff_align : size;
    if (eff_size > SIZE_MAX - (eff_align - 1u)) {
        return NULL;
    }
    size_t rounded = (eff_size + (eff_align - 1u)) & ~(eff_align - 1u);
    return aligned_alloc(eff_align, rounded);
}

void phase_aligned_free(void *ptr) {
    free(ptr);
}

#define PHASE_POOL_MAX_WORKERS 64u

static size_t phase_resolve_nthreads(void) {
    size_t ncpu = (size_t)phase_hw_num_cpus();
    const char *env = getenv("PHASE_THREADS");
    if (env != NULL && env[0] != '\0') {
        char *end = NULL;
        long parsed = strtol(env, &end, 10);
        if (end != env && parsed >= 1L) {
            ncpu = (size_t)parsed;
        }
    }
    if (ncpu < 1u) {
        ncpu = 1u;
    }
    if (ncpu > PHASE_POOL_MAX_WORKERS) {
        ncpu = PHASE_POOL_MAX_WORKERS;
    }
    return ncpu;
}

size_t phase_par_default_chunks(size_t total, size_t min_items_per_chunk) {
    if (total == 0u) {
        return 0u;
    }
    if (total < 256u) {
        return 1u;
    }
    size_t min_items = min_items_per_chunk == 0u ? 1u : min_items_per_chunk;
    size_t max_by_work = (total + min_items - 1u) / min_items;
    size_t nthreads = phase_resolve_nthreads();
    size_t target = nthreads * 4u;
    if (target > PHASE_POOL_MAX_WORKERS) {
        target = PHASE_POOL_MAX_WORKERS;
    }
    if (total < target) {
        target = total;
    }
    if (max_by_work < target) {
        size_t min_core_chunks = (total >= nthreads * 64u) ? nthreads : max_by_work;
        if (min_core_chunks < 1u) {
            min_core_chunks = 1u;
        }
        target = max_by_work > min_core_chunks ? max_by_work : min_core_chunks;
    }
    if (target < 1u) {
        target = 1u;
    }
    if (target > total) {
        target = total;
    }
    return target;
}

#ifdef __APPLE__
static int phase_use_gcd_env(void) {
    static _Atomic int g_use_gcd = -1;
    int v = atomic_load_explicit(&g_use_gcd, memory_order_relaxed);
    if (v < 0) {
        /* Evidence-driven Wave 36 default on Apple Silicon (M5 Pro 18c):
         * Apple GCD dispatch_apply_f = 0.65 us/barrier (156.5x vs pthread_create)
         * vs pthread spin pool = 47.58 us/barrier (2.12x). Keep GCD default on
         * macOS; opt into persistent pthread pool with PHASE_USE_POOL=1. */
        const char *env_pool = getenv("PHASE_USE_POOL");
        int use_pool = (env_pool != NULL && env_pool[0] == '1' && env_pool[1] == '\0') ? 1 : 0;
        v = use_pool ? 0 : 1;
        atomic_store_explicit(&g_use_gcd, v, memory_order_relaxed);
    }
    return v;
}
#endif

#define PHASE_POOL_SPIN_ITERS 4096u

typedef struct {
    pthread_once_t init_once;
    pthread_mutex_t caller_mu;
    pthread_mutex_t wake_mu;
    pthread_cond_t wake_cv;

    size_t nthreads;
    size_t num_workers;
    size_t worker_ids[PHASE_POOL_MAX_WORKERS - 1u];
    pthread_t workers[PHASE_POOL_MAX_WORKERS - 1u];

    _Alignas(128) _Atomic uint64_t work_gen;
    _Alignas(128) _Atomic size_t next_idx;
    _Alignas(128) _Atomic size_t active_done;
    _Alignas(128) _Atomic size_t sleeping_workers;

    size_t count;
    size_t batch_size;
    void *ctx;
    void (*fn)(void *, size_t);
    _Atomic int shutdown;
} phase_static_pool_t;

static phase_static_pool_t g_phase_pool = {
    .init_once = PTHREAD_ONCE_INIT,
    .caller_mu = PTHREAD_MUTEX_INITIALIZER,
    .wake_mu = PTHREAD_MUTEX_INITIALIZER,
    .wake_cv = PTHREAD_COND_INITIALIZER,
};

static _Thread_local int g_in_phase_worker = 0;

static inline void phase_cpu_relax(void) {
#if defined(__x86_64__) || defined(_M_X64)
    __asm__ volatile("pause" ::: "memory");
#elif defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#else
    atomic_signal_fence(memory_order_seq_cst);
#endif
}

static inline void phase_pool_execute(
    size_t tid,
    size_t count,
    size_t batch,
    void *ctx,
    void (*fn)(void *, size_t)
) {
    /* Zero-atomic fast path: batch == 0 means count <= active_nthreads */
    if (batch == 0u) {
        if (tid < count) {
            fn(ctx, tid);
        }
        return;
    }

    /* Batched work-stealing path: claim contiguous [start, end) ranges */
    for (;;) {
        size_t start = atomic_fetch_add_explicit(&g_phase_pool.next_idx, batch, memory_order_relaxed);
        if (start >= count) {
            break;
        }
        size_t rem = count - start;
        size_t end = start + (rem < batch ? rem : batch);
        for (size_t i = start; i < end; ++i) {
            fn(ctx, i);
        }
    }
}

static void *phase_pool_worker_main(void *arg) {
#ifdef __APPLE__
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    const size_t tid = *(const size_t *)arg;
    g_in_phase_worker = 1;
    uint64_t seen_gen = 0u;

    for (;;) {
        uint64_t gen = atomic_load_explicit(&g_phase_pool.work_gen, memory_order_acquire);
        if (gen == seen_gen) {
            for (unsigned s = 0u; s < PHASE_POOL_SPIN_ITERS; ++s) {
                phase_cpu_relax();
                gen = atomic_load_explicit(&g_phase_pool.work_gen, memory_order_acquire);
                if (gen != seen_gen) {
                    break;
                }
            }
        }

        if (gen == seen_gen) {
            pthread_mutex_lock(&g_phase_pool.wake_mu);
            atomic_fetch_add_explicit(&g_phase_pool.sleeping_workers, 1u, memory_order_seq_cst);
            while ((gen = atomic_load_explicit(&g_phase_pool.work_gen, memory_order_seq_cst)) == seen_gen &&
                   !atomic_load_explicit(&g_phase_pool.shutdown, memory_order_acquire)) {
                pthread_cond_wait(&g_phase_pool.wake_cv, &g_phase_pool.wake_mu);
            }
            atomic_fetch_sub_explicit(&g_phase_pool.sleeping_workers, 1u, memory_order_relaxed);
            pthread_mutex_unlock(&g_phase_pool.wake_mu);
        }

        if (atomic_load_explicit(&g_phase_pool.shutdown, memory_order_acquire) && gen == seen_gen) {
            break;
        }

        seen_gen = gen;

        size_t count = g_phase_pool.count;
        size_t batch = g_phase_pool.batch_size;
        void *ctx = g_phase_pool.ctx;
        void (*fn)(void *, size_t) = g_phase_pool.fn;

        phase_pool_execute(tid, count, batch, ctx, fn);

        atomic_fetch_add_explicit(&g_phase_pool.active_done, 1u, memory_order_release);
    }

    g_in_phase_worker = 0;
    return NULL;
}

static void phase_pool_shutdown(void) {
    pthread_mutex_lock(&g_phase_pool.wake_mu);
    atomic_store_explicit(&g_phase_pool.shutdown, 1, memory_order_release);
    pthread_cond_broadcast(&g_phase_pool.wake_cv);
    pthread_mutex_unlock(&g_phase_pool.wake_mu);

    for (size_t t = 0u; t < g_phase_pool.num_workers; ++t) {
        pthread_join(g_phase_pool.workers[t], NULL);
    }
    g_phase_pool.num_workers = 0u;
}

static void phase_pool_init_once(void) {
    atomic_init(&g_phase_pool.work_gen, 0u);
    atomic_init(&g_phase_pool.next_idx, 0u);
    atomic_init(&g_phase_pool.active_done, 0u);
    atomic_init(&g_phase_pool.sleeping_workers, 0u);
    atomic_init(&g_phase_pool.shutdown, 0);

    size_t nthreads = phase_resolve_nthreads();
    g_phase_pool.nthreads = nthreads;

    size_t spawned = 0u;
    for (size_t t = 0u; t + 1u < nthreads; ++t) {
        g_phase_pool.worker_ids[spawned] = spawned;
        if (pthread_create(&g_phase_pool.workers[spawned], NULL, phase_pool_worker_main,
                           &g_phase_pool.worker_ids[spawned]) == 0) {
            spawned++;
        }
    }
    g_phase_pool.num_workers = spawned;
    if (spawned > 0u) {
        atexit(phase_pool_shutdown);
    }
}

static void phase_dispatch_apply(size_t count, void *ctx, void (*fn)(void *, size_t)) {
    if (count == 0u) {
        return;
    }
    if (count == 1u) {
        fn(ctx, 0u);
        return;
    }
#ifdef __APPLE__
    if (phase_use_gcd_env()) {
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_apply_f(count, q, ctx, fn);
        return;
    }
#endif
    /* Re-entrant call from inside a worker or active dispatch: run inline to prevent deadlock */
    if (g_in_phase_worker) {
        for (size_t i = 0u; i < count; ++i) {
            fn(ctx, i);
        }
        return;
    }

    pthread_once(&g_phase_pool.init_once, phase_pool_init_once);

    size_t active_workers = g_phase_pool.num_workers;
    if (active_workers == 0u) {
        for (size_t i = 0u; i < count; ++i) {
            fn(ctx, i);
        }
        return;
    }

    size_t active_nthreads = active_workers + 1u;
    size_t batch = 0u;
    if (count > active_nthreads) {
        batch = count / (active_nthreads * 4u);
        if (batch < 1u) {
            batch = 1u;
        }
        if (batch > 64u) {
            batch = 64u;
        }
    }

    pthread_mutex_lock(&g_phase_pool.caller_mu);

    g_phase_pool.count = count;
    g_phase_pool.batch_size = batch;
    g_phase_pool.ctx = ctx;
    g_phase_pool.fn = fn;
    atomic_store_explicit(&g_phase_pool.next_idx, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_phase_pool.active_done, 0u, memory_order_relaxed);

    uint64_t next_gen = atomic_load_explicit(&g_phase_pool.work_gen, memory_order_relaxed) + 1u;
    atomic_store_explicit(&g_phase_pool.work_gen, next_gen, memory_order_seq_cst);

    if (atomic_load_explicit(&g_phase_pool.sleeping_workers, memory_order_seq_cst) > 0u) {
        pthread_mutex_lock(&g_phase_pool.wake_mu);
        pthread_cond_broadcast(&g_phase_pool.wake_cv);
        pthread_mutex_unlock(&g_phase_pool.wake_mu);
    }

    int prev_in_worker = g_in_phase_worker;
    g_in_phase_worker = 1;
    phase_pool_execute(active_workers, count, batch, ctx, fn);
    g_in_phase_worker = prev_in_worker;

    while (atomic_load_explicit(&g_phase_pool.active_done, memory_order_acquire) < active_workers) {
        phase_cpu_relax();
    }

    pthread_mutex_unlock(&g_phase_pool.caller_mu);
}

void phase_par_for(size_t count, void *ctx, void (*fn)(void *ctx, size_t idx)) {
    if (count == 0u) {
        return;
    }
    if (fn == NULL) {
        phase_trap("phase_par_for: NULL callback", __FILE__, __LINE__);
    }
    if (count == 1u) {
        fn(ctx, 0u);
        return;
    }
    phase_dispatch_apply(count, ctx, fn);
}

typedef struct {
    size_t total;
    size_t chunks;
    void *user_ctx;
    void (*user_fn)(void *ctx, size_t chunk_id, size_t start, size_t end);
} phase_par_ranges_ctx_t;

static void phase_par_ranges_trampoline(void *raw_ctx, size_t chunk_id) {
    phase_par_ranges_ctx_t *rc = (phase_par_ranges_ctx_t *)raw_ctx;
    size_t base = rc->total / rc->chunks;
    size_t rem = rc->total % rc->chunks;
    size_t start = chunk_id * base + (chunk_id < rem ? chunk_id : rem);
    size_t end = start + base + (chunk_id < rem ? 1u : 0u);
    rc->user_fn(rc->user_ctx, chunk_id, start, end);
}

void phase_par_for_ranges(
    size_t total,
    size_t num_chunks,
    void *ctx,
    void (*fn)(void *ctx, size_t chunk_id, size_t start, size_t end)
) {
    if (total == 0u) {
        return;
    }
    if (fn == NULL) {
        phase_trap("phase_par_for_ranges: NULL callback", __FILE__, __LINE__);
    }
    size_t chunks = num_chunks == 0u ? phase_par_default_chunks(total, 1024u) : num_chunks;
    if (chunks > total) {
        chunks = total;
    }
    if (chunks <= 1u) {
        fn(ctx, 0u, 0u, total);
        return;
    }
    phase_par_ranges_ctx_t rc;
    rc.total = total;
    rc.chunks = chunks;
    rc.user_ctx = ctx;
    rc.user_fn = fn;
    phase_dispatch_apply(chunks, &rc, phase_par_ranges_trampoline);
}

#define PHASE_PAR_STACK_CHUNKS 64u

typedef struct {
    _Alignas(PHASE_CACHELINE_ALIGN) double val;
    uint8_t pad[PHASE_CACHELINE_ALIGN - sizeof(double)];
} phase_par_slot_f64_t;
_Static_assert(sizeof(phase_par_slot_f64_t) == 128, "phase_par_slot_f64_t must be 128B");

typedef struct {
    _Alignas(PHASE_CACHELINE_ALIGN) float val;
    uint8_t pad[PHASE_CACHELINE_ALIGN - sizeof(float)];
} phase_par_slot_f32_t;
_Static_assert(sizeof(phase_par_slot_f32_t) == 128, "phase_par_slot_f32_t must be 128B");

typedef struct {
    _Alignas(PHASE_CACHELINE_ALIGN) int64_t val;
    uint8_t pad[PHASE_CACHELINE_ALIGN - sizeof(int64_t)];
} phase_par_slot_i64_t;
_Static_assert(sizeof(phase_par_slot_i64_t) == 128, "phase_par_slot_i64_t must be 128B");

typedef struct {
    size_t total;
    size_t chunks;
    void *user_ctx;
    double (*chunk_fn)(void *ctx, size_t start, size_t end);
    phase_par_slot_f64_t *slots;
} phase_par_reduce_f64_ctx_t;

static void phase_par_reduce_f64_worker(void *raw_ctx, size_t chunk_id) {
    phase_par_reduce_f64_ctx_t *rc = (phase_par_reduce_f64_ctx_t *)raw_ctx;
    size_t base = rc->total / rc->chunks;
    size_t rem = rc->total % rc->chunks;
    size_t start = chunk_id * base + (chunk_id < rem ? chunk_id : rem);
    size_t end = start + base + (chunk_id < rem ? 1u : 0u);
    rc->slots[chunk_id].val = rc->chunk_fn(rc->user_ctx, start, end);
}

double phase_par_reduce_f64(
    size_t total,
    size_t num_chunks,
    double identity,
    void *ctx,
    double (*chunk_fn)(void *ctx, size_t start, size_t end),
    double (*combine_fn)(double a, double b)
) {
    if (total == 0u) {
        return identity;
    }
    if (chunk_fn == NULL || combine_fn == NULL) {
        phase_trap("phase_par_reduce_f64: NULL callback", __FILE__, __LINE__);
    }
    size_t chunks = num_chunks == 0u ? phase_par_default_chunks(total, 1024u) : num_chunks;
    if (chunks > total) {
        chunks = total;
    }
    if (chunks <= 1u) {
        return combine_fn(identity, chunk_fn(ctx, 0u, total));
    }

    _Alignas(PHASE_CACHELINE_ALIGN) phase_par_slot_f64_t stack_slots[PHASE_PAR_STACK_CHUNKS];
    phase_par_slot_f64_t *slots = stack_slots;
    int heap_alloc = 0;
    if (chunks > PHASE_PAR_STACK_CHUNKS) {
        slots = (phase_par_slot_f64_t *)phase_aligned_alloc(
            PHASE_CACHELINE_ALIGN, chunks * sizeof(phase_par_slot_f64_t)
        );
        if (slots == NULL) {
            phase_trap("phase_par_reduce_f64: OOM allocating slots", __FILE__, __LINE__);
        }
        heap_alloc = 1;
    }

    phase_par_reduce_f64_ctx_t rc;
    rc.total = total;
    rc.chunks = chunks;
    rc.user_ctx = ctx;
    rc.chunk_fn = chunk_fn;
    rc.slots = slots;

    phase_dispatch_apply(chunks, &rc, phase_par_reduce_f64_worker);

    double acc = identity;
    for (size_t c = 0u; c < chunks; ++c) {
        acc = combine_fn(acc, slots[c].val);
    }
    if (heap_alloc) {
        phase_aligned_free(slots);
    }
    return acc;
}

typedef struct {
    size_t total;
    size_t chunks;
    void *user_ctx;
    float (*chunk_fn)(void *ctx, size_t start, size_t end);
    phase_par_slot_f32_t *slots;
} phase_par_reduce_f32_ctx_t;

static void phase_par_reduce_f32_worker(void *raw_ctx, size_t chunk_id) {
    phase_par_reduce_f32_ctx_t *rc = (phase_par_reduce_f32_ctx_t *)raw_ctx;
    size_t base = rc->total / rc->chunks;
    size_t rem = rc->total % rc->chunks;
    size_t start = chunk_id * base + (chunk_id < rem ? chunk_id : rem);
    size_t end = start + base + (chunk_id < rem ? 1u : 0u);
    rc->slots[chunk_id].val = rc->chunk_fn(rc->user_ctx, start, end);
}

float phase_par_reduce_f32(
    size_t total,
    size_t num_chunks,
    float identity,
    void *ctx,
    float (*chunk_fn)(void *ctx, size_t start, size_t end),
    float (*combine_fn)(float a, float b)
) {
    if (total == 0u) {
        return identity;
    }
    if (chunk_fn == NULL || combine_fn == NULL) {
        phase_trap("phase_par_reduce_f32: NULL callback", __FILE__, __LINE__);
    }
    size_t chunks = num_chunks == 0u ? phase_par_default_chunks(total, 1024u) : num_chunks;
    if (chunks > total) {
        chunks = total;
    }
    if (chunks <= 1u) {
        return combine_fn(identity, chunk_fn(ctx, 0u, total));
    }

    _Alignas(PHASE_CACHELINE_ALIGN) phase_par_slot_f32_t stack_slots[PHASE_PAR_STACK_CHUNKS];
    phase_par_slot_f32_t *slots = stack_slots;
    int heap_alloc = 0;
    if (chunks > PHASE_PAR_STACK_CHUNKS) {
        slots = (phase_par_slot_f32_t *)phase_aligned_alloc(
            PHASE_CACHELINE_ALIGN, chunks * sizeof(phase_par_slot_f32_t)
        );
        if (slots == NULL) {
            phase_trap("phase_par_reduce_f32: OOM allocating slots", __FILE__, __LINE__);
        }
        heap_alloc = 1;
    }

    phase_par_reduce_f32_ctx_t rc;
    rc.total = total;
    rc.chunks = chunks;
    rc.user_ctx = ctx;
    rc.chunk_fn = chunk_fn;
    rc.slots = slots;

    phase_dispatch_apply(chunks, &rc, phase_par_reduce_f32_worker);

    float acc = identity;
    for (size_t c = 0u; c < chunks; ++c) {
        acc = combine_fn(acc, slots[c].val);
    }
    if (heap_alloc) {
        phase_aligned_free(slots);
    }
    return acc;
}

typedef struct {
    size_t total;
    size_t chunks;
    void *user_ctx;
    int64_t (*chunk_fn)(void *ctx, size_t start, size_t end);
    phase_par_slot_i64_t *slots;
} phase_par_reduce_i64_ctx_t;

static void phase_par_reduce_i64_worker(void *raw_ctx, size_t chunk_id) {
    phase_par_reduce_i64_ctx_t *rc = (phase_par_reduce_i64_ctx_t *)raw_ctx;
    size_t base = rc->total / rc->chunks;
    size_t rem = rc->total % rc->chunks;
    size_t start = chunk_id * base + (chunk_id < rem ? chunk_id : rem);
    size_t end = start + base + (chunk_id < rem ? 1u : 0u);
    rc->slots[chunk_id].val = rc->chunk_fn(rc->user_ctx, start, end);
}

int64_t phase_par_reduce_i64(
    size_t total,
    size_t num_chunks,
    int64_t identity,
    void *ctx,
    int64_t (*chunk_fn)(void *ctx, size_t start, size_t end),
    int64_t (*combine_fn)(int64_t a, int64_t b)
) {
    if (total == 0u) {
        return identity;
    }
    if (chunk_fn == NULL || combine_fn == NULL) {
        phase_trap("phase_par_reduce_i64: NULL callback", __FILE__, __LINE__);
    }
    size_t chunks = num_chunks == 0u ? phase_par_default_chunks(total, 1024u) : num_chunks;
    if (chunks > total) {
        chunks = total;
    }
    if (chunks <= 1u) {
        return combine_fn(identity, chunk_fn(ctx, 0u, total));
    }

    _Alignas(PHASE_CACHELINE_ALIGN) phase_par_slot_i64_t stack_slots[PHASE_PAR_STACK_CHUNKS];
    phase_par_slot_i64_t *slots = stack_slots;
    int heap_alloc = 0;
    if (chunks > PHASE_PAR_STACK_CHUNKS) {
        slots = (phase_par_slot_i64_t *)phase_aligned_alloc(
            PHASE_CACHELINE_ALIGN, chunks * sizeof(phase_par_slot_i64_t)
        );
        if (slots == NULL) {
            phase_trap("phase_par_reduce_i64: OOM allocating slots", __FILE__, __LINE__);
        }
        heap_alloc = 1;
    }

    phase_par_reduce_i64_ctx_t rc;
    rc.total = total;
    rc.chunks = chunks;
    rc.user_ctx = ctx;
    rc.chunk_fn = chunk_fn;
    rc.slots = slots;

    phase_dispatch_apply(chunks, &rc, phase_par_reduce_i64_worker);

    int64_t acc = identity;
    for (size_t c = 0u; c < chunks; ++c) {
        acc = combine_fn(acc, slots[c].val);
    }
    if (heap_alloc) {
        phase_aligned_free(slots);
    }
    return acc;
}

static double phase_sum_f64_chunk(void *ctx, size_t start, size_t end) {
    const double * restrict d = (const double *)ctx;
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    size_t i = start;
    for (; i + 4u <= end; i += 4u) {
        s0 += d[i];
        s1 += d[i + 1u];
        s2 += d[i + 2u];
        s3 += d[i + 3u];
    }
    for (; i < end; ++i) {
        s0 += d[i];
    }
    return (s0 + s1) + (s2 + s3);
}

static double phase_combine_add_f64(double a, double b) {
    return a + b;
}

double phase_par_sum_f64(const double *data, size_t len) {
    if (len == 0u) {
        return 0.0;
    }
    if (data == NULL) {
        phase_trap("phase_par_sum_f64: NULL data pointer", __FILE__, __LINE__);
    }
    if (len < 4096u) {
        return phase_sum_f64_chunk((void *)(uintptr_t)data, 0u, len);
    }
    return phase_par_reduce_f64(
        len,
        phase_par_default_chunks(len, 4096u),
        0.0,
        (void *)(uintptr_t)data,
        phase_sum_f64_chunk,
        phase_combine_add_f64
    );
}

static float phase_sum_f32_chunk(void *ctx, size_t start, size_t end) {
    const float * restrict d = (const float *)ctx;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    size_t i = start;
    for (; i + 4u <= end; i += 4u) {
        s0 += d[i];
        s1 += d[i + 1u];
        s2 += d[i + 2u];
        s3 += d[i + 3u];
    }
    for (; i < end; ++i) {
        s0 += d[i];
    }
    return (s0 + s1) + (s2 + s3);
}

static float phase_combine_add_f32(float a, float b) {
    return a + b;
}

float phase_par_sum_f32(const float *data, size_t len) {
    if (len == 0u) {
        return 0.0f;
    }
    if (data == NULL) {
        phase_trap("phase_par_sum_f32: NULL data pointer", __FILE__, __LINE__);
    }
    if (len < 8192u) {
        return phase_sum_f32_chunk((void *)(uintptr_t)data, 0u, len);
    }
    return phase_par_reduce_f32(
        len,
        phase_par_default_chunks(len, 8192u),
        0.0f,
        (void *)(uintptr_t)data,
        phase_sum_f32_chunk,
        phase_combine_add_f32
    );
}

static int64_t phase_sum_i64_chunk(void *ctx, size_t start, size_t end) {
    const int64_t * restrict d = (const int64_t *)ctx;
    uint64_t s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u;
    size_t i = start;
    for (; i + 4u <= end; i += 4u) {
        s0 += (uint64_t)d[i];
        s1 += (uint64_t)d[i + 1u];
        s2 += (uint64_t)d[i + 2u];
        s3 += (uint64_t)d[i + 3u];
    }
    for (; i < end; ++i) {
        s0 += (uint64_t)d[i];
    }
    return (int64_t)((s0 + s1) + (s2 + s3));
}

static int64_t phase_combine_add_i64(int64_t a, int64_t b) {
    return (int64_t)((uint64_t)a + (uint64_t)b);
}

int64_t phase_par_sum_i64(const int64_t *data, size_t len) {
    if (len == 0u) {
        return 0;
    }
    if (data == NULL) {
        phase_trap("phase_par_sum_i64: NULL data pointer", __FILE__, __LINE__);
    }
    if (len < 4096u) {
        return phase_sum_i64_chunk((void *)(uintptr_t)data, 0u, len);
    }
    return phase_par_reduce_i64(
        len,
        phase_par_default_chunks(len, 4096u),
        0,
        (void *)(uintptr_t)data,
        phase_sum_i64_chunk,
        phase_combine_add_i64
    );
}
