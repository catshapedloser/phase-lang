#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_rt.h"

#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static uint64_t fnv1a_u64_arr(const uint64_t *arr, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0u; i < n; ++i) {
        uint64_t v = arr[i];
        for (unsigned b = 0u; b < 8u; ++b) {
            h ^= (v >> (b * 8u)) & 0xFFULL;
            h *= 1099511628211ULL;
        }
    }
    return h;
}

static uint64_t mix_hash(uint64_t x, uint64_t pass) {
    x ^= pass * 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

/* -------------------------------------------------------------------------
 * Reference "BEFORE" implementation: per-call pthread_create + pthread_join
 * ------------------------------------------------------------------------- */
typedef struct {
    size_t count;
    _Atomic size_t next_idx;
    void *ctx;
    void (*fn)(void *, size_t);
} ref_spawn_pool_t;

static void *ref_spawn_worker(void *raw) {
    ref_spawn_pool_t *p = (ref_spawn_pool_t *)raw;
    for (;;) {
        size_t i = atomic_fetch_add_explicit(&p->next_idx, 1u, memory_order_relaxed);
        if (i >= p->count) {
            break;
        }
        p->fn(p->ctx, i);
    }
    return NULL;
}

static void ref_spawn_dispatch_apply(size_t count, void *ctx, void (*fn)(void *, size_t)) {
    if (count == 0u) {
        return;
    }
    if (count == 1u) {
        fn(ctx, 0u);
        return;
    }
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    size_t nthreads = (ncpu > 1L) ? (size_t)ncpu : 1u;
    if (nthreads > count) {
        nthreads = count;
    }
    if (nthreads > 64u) {
        nthreads = 64u;
    }
    if (nthreads <= 1u) {
        for (size_t i = 0u; i < count; ++i) {
            fn(ctx, i);
        }
        return;
    }
    ref_spawn_pool_t pool;
    pool.count = count;
    atomic_init(&pool.next_idx, 0u);
    pool.ctx = ctx;
    pool.fn = fn;
    pthread_t tids[63];
    size_t spawned = 0u;
    for (size_t t = 0u; t + 1u < nthreads; ++t) {
        if (pthread_create(&tids[spawned], NULL, ref_spawn_worker, &pool) == 0) {
            spawned++;
        }
    }
    ref_spawn_worker(&pool);
    for (size_t t = 0u; t < spawned; ++t) {
        pthread_join(tids[t], NULL);
    }
}

typedef struct {
    size_t total;
    size_t chunks;
    void *user_ctx;
    void (*user_fn)(void *, size_t, size_t, size_t);
} ref_ranges_ctx_t;

static void ref_ranges_trampoline(void *raw, size_t chunk_id) {
    ref_ranges_ctx_t *rc = (ref_ranges_ctx_t *)raw;
    size_t base = rc->total / rc->chunks;
    size_t rem = rc->total % rc->chunks;
    size_t start = chunk_id * base + (chunk_id < rem ? chunk_id : rem);
    size_t end = start + base + (chunk_id < rem ? 1u : 0u);
    rc->user_fn(rc->user_ctx, chunk_id, start, end);
}

static void ref_par_for_ranges(
    size_t total,
    size_t num_chunks,
    void *ctx,
    void (*fn)(void *, size_t, size_t, size_t)
) {
    if (total == 0u) {
        return;
    }
    size_t chunks = num_chunks == 0u ? phase_par_default_chunks(total, 1024u) : num_chunks;
    if (chunks > total) {
        chunks = total;
    }
    if (chunks <= 1u) {
        fn(ctx, 0u, 0u, total);
        return;
    }
    ref_ranges_ctx_t rc;
    rc.total = total;
    rc.chunks = chunks;
    rc.user_ctx = ctx;
    rc.user_fn = fn;
    ref_spawn_dispatch_apply(chunks, &rc, ref_ranges_trampoline);
}

/* -------------------------------------------------------------------------
 * Correctness tests
 * ------------------------------------------------------------------------- */
typedef struct {
    uint64_t *out;
    uint64_t pass;
} work_ctx_t;

static void par_for_cb(void *raw, size_t idx) {
    work_ctx_t *w = (work_ctx_t *)raw;
    w->out[idx] = mix_hash((uint64_t)idx + 1ULL, w->pass);
}

static void par_range_cb(void *raw, size_t chunk_id, size_t start, size_t end) {
    (void)chunk_id;
    work_ctx_t *w = (work_ctx_t *)raw;
    for (size_t i = start; i < end; ++i) {
        w->out[i] = mix_hash((uint64_t)i + 1ULL, w->pass);
    }
}

static void par_range_medium_cb(void *raw, size_t chunk_id, size_t start, size_t end) {
    (void)chunk_id;
    work_ctx_t *w = (work_ctx_t *)raw;
    uint64_t pass = w->pass;
    for (size_t i = start; i < end; ++i) {
        uint64_t v = w->out[i];
        v = mix_hash(v ^ (uint64_t)i, pass);
        v = mix_hash(v + 31ULL, pass ^ 0x55AAULL);
        w->out[i] = v;
    }
}

typedef struct {
    uint64_t *grid;
    size_t inner_n;
} nested_outer_ctx_t;

typedef struct {
    uint64_t *row;
    size_t outer_idx;
} nested_inner_ctx_t;

static void nested_inner_cb(void *raw, size_t j) {
    nested_inner_ctx_t *ic = (nested_inner_ctx_t *)raw;
    ic->row[j] = mix_hash((uint64_t)(ic->outer_idx * 1009u + j + 1u), 0xCAFEBABEULL);
}

static void nested_outer_cb(void *raw, size_t i) {
    nested_outer_ctx_t *oc = (nested_outer_ctx_t *)raw;
    nested_inner_ctx_t ic;
    ic.row = oc->grid + i * oc->inner_n;
    ic.outer_idx = i;
    phase_par_for(oc->inner_n, &ic, nested_inner_cb);
}

static size_t active_nthreads_for_test(void) {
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
    if (ncpu > 64u) {
        ncpu = 64u;
    }
    return ncpu;
}

static int verify_one_count(size_t n, const size_t *explicit_chunks, size_t num_exp_chunks) {
    size_t alloc_n = n == 0u ? 1u : n;
    uint64_t *expected = (uint64_t *)calloc(alloc_n, sizeof(uint64_t));
    uint64_t *actual = (uint64_t *)calloc(alloc_n, sizeof(uint64_t));
    if (expected == NULL || actual == NULL) {
        fprintf(stderr, "FAIL: OOM\n");
        free(expected);
        free(actual);
        return 1;
    }
    for (size_t i = 0u; i < n; ++i) {
        expected[i] = mix_hash((uint64_t)i + 1ULL, 42ULL);
    }
    uint64_t exp_sum = fnv1a_u64_arr(expected, n);

    work_ctx_t wc = { .out = actual, .pass = 42ULL };
    phase_par_for(n, &wc, par_for_cb);
    uint64_t got_sum = fnv1a_u64_arr(actual, n);
    if (got_sum != exp_sum) {
        fprintf(stderr, "FAIL: phase_par_for count=%zu exp=%" PRIx64 " got=%" PRIx64 "\n",
                n, exp_sum, got_sum);
        free(expected);
        free(actual);
        return 1;
    }

    for (size_t ki = 0u; ki < num_exp_chunks; ++ki) {
        size_t ch = explicit_chunks[ki];
        memset(actual, 0, alloc_n * sizeof(uint64_t));
        phase_par_for_ranges(n, ch, &wc, par_range_cb);
        got_sum = fnv1a_u64_arr(actual, n);
        if (got_sum != exp_sum) {
            fprintf(stderr, "FAIL: phase_par_for_ranges count=%zu chunks=%zu exp=%" PRIx64 " got=%" PRIx64 "\n",
                    n, ch, exp_sum, got_sum);
            free(expected);
            free(actual);
            return 1;
        }
    }

    free(expected);
    free(actual);
    return 0;
}

static int verify_correctness(size_t nthreads) {
    const size_t explicit_chunks[] = {0u, 1u, 2u, 4u, 7u, 16u, 64u};
    const size_t num_exp_chunks = sizeof(explicit_chunks) / sizeof(explicit_chunks[0]);

    /* Zero-atomic fast path: count == 1, count < nthreads, count == nthreads */
    const size_t fast_counts[] = {
        0u,
        1u,
        nthreads > 2u ? nthreads - 1u : 2u,
        nthreads > 1u ? nthreads / 2u : 1u,
        nthreads,
    };
    for (size_t i = 0u; i < sizeof(fast_counts) / sizeof(fast_counts[0]); ++i) {
        if (verify_one_count(fast_counts[i], explicit_chunks, num_exp_chunks) != 0) {
            return 1;
        }
    }
    printf("TEST_FAST_PATH: PASS (nthreads=%zu)\n", nthreads);

    /* Batched work-stealing path: 254, prime 997, 10000, plus mixed edge sizes */
    const size_t batched_counts[] = {
        nthreads + 1u,
        7u,
        15u,
        16u,
        17u,
        65u,
        254u,
        997u,
        1024u,
        10000u,
        16384u,
    };
    for (size_t i = 0u; i < sizeof(batched_counts) / sizeof(batched_counts[0]); ++i) {
        if (verify_one_count(batched_counts[i], explicit_chunks, num_exp_chunks) != 0) {
            return 1;
        }
    }
    printf("TEST_BATCHED_PATH: PASS (counts=254,997,10000+edges)\n");

    /* Nested re-entrant phase_par_for inside phase_par_for */
    const size_t outer_n = 32u;
    const size_t inner_n = 32u;
    uint64_t *grid = (uint64_t *)calloc(outer_n * inner_n, sizeof(uint64_t));
    uint64_t *ref_grid = (uint64_t *)calloc(outer_n * inner_n, sizeof(uint64_t));
    if (grid == NULL || ref_grid == NULL) {
        fprintf(stderr, "FAIL: OOM nested\n");
        free(grid);
        free(ref_grid);
        return 1;
    }
    uint64_t exp_total_sum = 0u;
    for (size_t i = 0u; i < outer_n; ++i) {
        for (size_t j = 0u; j < inner_n; ++j) {
            uint64_t v = mix_hash((uint64_t)(i * 1009u + j + 1u), 0xCAFEBABEULL);
            ref_grid[i * inner_n + j] = v;
            exp_total_sum += v;
        }
    }
    nested_outer_ctx_t oc = { .grid = grid, .inner_n = inner_n };
    phase_par_for(outer_n, &oc, nested_outer_cb);
    uint64_t got_total_sum = 0u;
    for (size_t k = 0u; k < outer_n * inner_n; ++k) {
        got_total_sum += grid[k];
    }
    uint64_t exp_nested = fnv1a_u64_arr(ref_grid, outer_n * inner_n);
    uint64_t got_nested = fnv1a_u64_arr(grid, outer_n * inner_n);
    free(grid);
    free(ref_grid);

    if (got_nested != exp_nested || got_total_sum != exp_total_sum) {
        fprintf(stderr, "FAIL: nested phase_par_for exp=%" PRIx64 " got=%" PRIx64
                " sum_exp=%" PRIu64 " sum_got=%" PRIu64 "\n",
                exp_nested, got_nested, exp_total_sum, got_total_sum);
        return 1;
    }

    printf("CORRECTNESS: PASS (nested_fnv1a=0x%016" PRIx64 " nested_sum=%" PRIu64 ")\n",
           got_nested, got_total_sum);
    return 0;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static uint64_t median5(uint64_t vals[5]) {
    qsort(vals, 5u, sizeof(uint64_t), cmp_u64);
    return vals[2];
}

static int run_barrier_bench(const char *label, size_t count, size_t barriers) {
    uint64_t *buf = (uint64_t *)calloc(count, sizeof(uint64_t));
    if (buf == NULL) {
        return 1;
    }

    uint64_t before_ns[5];
    uint64_t after_ns[5];
    uint64_t chk_before = 0u;
    uint64_t chk_after = 0u;

    for (int r = 0; r < 5; ++r) {
        memset(buf, 0, count * sizeof(uint64_t));
        uint64_t t0 = phase_now_ns();
        for (size_t it = 0u; it < barriers; ++it) {
            work_ctx_t wc = { .out = buf, .pass = (uint64_t)it };
            ref_spawn_dispatch_apply(count, &wc, par_for_cb);
        }
        uint64_t t1 = phase_now_ns();
        before_ns[r] = t1 - t0;
        chk_before = fnv1a_u64_arr(buf, count);

        memset(buf, 0, count * sizeof(uint64_t));
        t0 = phase_now_ns();
        for (size_t it = 0u; it < barriers; ++it) {
            work_ctx_t wc = { .out = buf, .pass = (uint64_t)it };
            phase_par_for(count, &wc, par_for_cb);
        }
        t1 = phase_now_ns();
        after_ns[r] = t1 - t0;
        chk_after = fnv1a_u64_arr(buf, count);

        if (chk_before != chk_after) {
            fprintf(stderr, "FAIL: %s checksum mismatch!\n", label);
            free(buf);
            return 1;
        }
    }
    free(buf);

    uint64_t b_med = median5(before_ns);
    uint64_t a_med = median5(after_ns);
    double b_us = (double)b_med / (1e3 * (double)barriers);
    double a_us = (double)a_med / (1e3 * (double)barriers);

    printf("%s (%zu barriers, count=%zu): PTHREAD_CREATE=%.2f us/barrier PHASE_POOL=%.2f us/barrier SPEEDUP=%.2fx checksum=0x%016" PRIx64 "\n",
           label, barriers, count, b_us, a_us,
           a_us > 0.0 ? b_us / a_us : 0.0, chk_after);
    return 0;
}

int main(void) {
    size_t nthreads = active_nthreads_for_test();
    const char *use_gcd_env = getenv("PHASE_USE_GCD");
    int use_gcd = (use_gcd_env != NULL && use_gcd_env[0] == '1' && use_gcd_env[1] == '\0');
    printf("cpus=%u nthreads=%zu mode=%s default_chunks(4096,1024)=%zu default_chunks(16384,1024)=%zu\n",
           phase_hw_num_cpus(),
           nthreads,
           use_gcd ? "gcd_requested" : "persistent_pool",
           phase_par_default_chunks(4096u, 1024u),
           phase_par_default_chunks(16384u, 1024u));

    if (verify_correctness(nthreads) != 0) {
        return 1;
    }

    /* Warm up persistent pool */
    {
        uint64_t tmp[4096];
        work_ctx_t wc = { .out = tmp, .pass = 0ULL };
        phase_par_for_ranges(4096u, 0u, &wc, par_range_cb);
    }

    /* Bench 1A & 1B: 1,000-barrier micro-latency benchmark (count=nthreads and count=256) */
    if (run_barrier_bench("BENCH_BARRIER_FAST", nthreads, 1000u) != 0) {
        return 1;
    }
    if (run_barrier_bench("BENCH_BARRIER_BATCHED", 256u, 1000u) != 0) {
        return 1;
    }

    /* Bench 2: Medium workload throughput (200 passes of total=16384) */
    const size_t med_iters = 200u;
    const size_t med_total = 16384u;
    uint64_t *med_buf = (uint64_t *)calloc(med_total, sizeof(uint64_t));
    if (med_buf == NULL) {
        return 1;
    }

    uint64_t med_before_ns[5];
    uint64_t med_after_ns[5];
    uint64_t med_chk_before = 0u;
    uint64_t med_chk_after = 0u;

    for (int r = 0; r < 5; ++r) {
        for (size_t i = 0u; i < med_total; ++i) {
            med_buf[i] = (uint64_t)(i + 1u);
        }
        uint64_t t0 = phase_now_ns();
        for (size_t it = 0u; it < med_iters; ++it) {
            work_ctx_t wc = { .out = med_buf, .pass = (uint64_t)it };
            ref_par_for_ranges(med_total, 0u, &wc, par_range_medium_cb);
        }
        uint64_t t1 = phase_now_ns();
        med_before_ns[r] = t1 - t0;
        med_chk_before = fnv1a_u64_arr(med_buf, med_total);

        for (size_t i = 0u; i < med_total; ++i) {
            med_buf[i] = (uint64_t)(i + 1u);
        }
        t0 = phase_now_ns();
        for (size_t it = 0u; it < med_iters; ++it) {
            work_ctx_t wc = { .out = med_buf, .pass = (uint64_t)it };
            phase_par_for_ranges(med_total, 0u, &wc, par_range_medium_cb);
        }
        t1 = phase_now_ns();
        med_after_ns[r] = t1 - t0;
        med_chk_after = fnv1a_u64_arr(med_buf, med_total);

        if (med_chk_before != med_chk_after) {
            fprintf(stderr, "FAIL: medium bench checksum mismatch!\n");
            free(med_buf);
            return 1;
        }
    }
    free(med_buf);

    uint64_t med_b_med = median5(med_before_ns);
    uint64_t med_a_med = median5(med_after_ns);
    double med_b_ms = (double)med_b_med / 1e6;
    double med_a_ms = (double)med_a_med / 1e6;
    double med_b_us = (double)med_b_med / (1e3 * (double)med_iters);
    double med_a_us = (double)med_a_med / (1e3 * (double)med_iters);

    printf("BENCH_MEDIUM (200 x total=16384): BEFORE=%.3f ms (%.2f us/dispatch) AFTER=%.3f ms (%.2f us/dispatch) SPEEDUP=%.2fx checksum=0x%016" PRIx64 "\n",
           med_b_ms, med_b_us, med_a_ms, med_a_us,
           med_a_ms > 0.0 ? med_b_ms / med_a_ms : 0.0, med_chk_after);

    return 0;
}
