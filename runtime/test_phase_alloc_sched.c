#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_alloc_sched.h"
#include "phase_rt.h"

#include <assert.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static uint64_t pct_u64(uint64_t *sorted, size_t n, double p) {
    if (n == 0u) return 0u;
    size_t idx = (size_t)(p * (double)(n - 1u));
    return sorted[idx];
}

static void test_fast_arena(void) {
    phase_fast_arena_t *a = phase_fast_arena_enter();
    assert(a != NULL);

    void *p8 = phase_fast_arena_alloc(a, 13u, 8u);
    void *p16 = phase_fast_arena_alloc(a, 24u, 16u);
    void *p64 = phase_fast_arena_alloc(a, 64u, 64u);
    void *p256 = phase_fast_arena_alloc(a, 100u, 256u);
    assert(((uintptr_t)p8 % 8u) == 0u);
    assert(((uintptr_t)p16 % 16u) == 0u);
    assert(((uintptr_t)p64 % 64u) == 0u);
    assert(((uintptr_t)p256 % 256u) == 0u);

    assert(phase_fast_arena_alloc(a, 16u, 3u) == NULL);
    assert(phase_fast_arena_alloc(a, 16u, 8192u) == NULL);
    assert(phase_fast_arena_alloc(a, SIZE_MAX, 8u) == NULL);

    phase_fast_mark_t m = phase_fast_arena_mark(a);
    size_t used_before = phase_fast_arena_bytes_used(a);
    for (int i = 0; i < 200; ++i) {
        void *tmp = phase_fast_arena_alloc(a, 1024u, 16u);
        assert(tmp != NULL);
        memset(tmp, 0xAB, 1024u);
    }
    assert(phase_fast_arena_bytes_used(a) > used_before);
    phase_fast_arena_rewind(a, m);
    assert(phase_fast_arena_bytes_used(a) == used_before);

    phase_fast_arena_reset(a);
    for (int i = 0; i < 1000; ++i) {
        void *q = phase_fast_arena_alloc(a, 16u, 16u);
        assert(q != NULL);
    }
    size_t fast_bytes = phase_fast_arena_bytes_used(a);

    phase_region_t *old_r = phase_region_enter();
    for (int i = 0; i < 1000; ++i) {
        void *q = phase_region_alloc(old_r, 16u, 16u);
        assert(q != NULL);
    }
    size_t old_bytes = phase_region_allocated_bytes(old_r);
    phase_region_exit(old_r);

    assert(fast_bytes == 16000u);
    assert(old_bytes >= 128000u);
    printf("[PASS] fast_arena: exact align, mark/rewind, footprint %zu B vs legacy %zu B (%.2fx smaller)\n",
           fast_bytes, old_bytes, (double)old_bytes / (double)fast_bytes);

    phase_fast_arena_exit(a);
}

static void test_pool(void) {
    phase_pool_t p;
    phase_pool_init(&p);
    enum { N = 4096 };
    void *ptrs[N];
    for (size_t i = 0u; i < N; ++i) {
        size_t sz = (i % 2u == 0u) ? 16u : 64u;
        ptrs[i] = phase_pool_alloc(&p, sz);
        assert(ptrs[i] != NULL);
        memset(ptrs[i], (int)(i & 0xFFu), sz);
    }
    assert(phase_pool_live_blocks(&p) == N);
    for (size_t i = 0u; i < N; ++i) {
        size_t sz = (i % 2u == 0u) ? 16u : 64u;
        phase_pool_free(&p, ptrs[i], sz);
    }
    assert(phase_pool_live_blocks(&p) == 0u);
    void *r1 = phase_pool_alloc(&p, 32u);
    assert(r1 != NULL);
    phase_pool_free(&p, r1, 32u);
    phase_pool_destroy(&p);
    printf("[PASS] slab_pool: 4096 alloc/free + reuse + clean destroy\n");
}

typedef struct work_ctx {
    uint64_t id;
    uint64_t iters;
    _Atomic uint64_t *checksum;
} work_ctx_t;

static void work_fn(void *raw) {
    work_ctx_t *c = (work_ctx_t *)raw;
    uint64_t x = c->id * 0x9E3779B97F4A7C15ULL + 1u;
    for (uint64_t i = 0u; i < c->iters; ++i) {
        x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
        x = x ^ (x >> 31u);
    }
    atomic_fetch_add_explicit(c->checksum, x, memory_order_relaxed);
}

static void test_ws_sched(void) {
    enum { NTASKS = 20000, ITERS = 64 };
    uint32_t nw = phase_hw_num_cpus();
    if (nw > 16u) nw = 16u;
    phase_ws_sched_t *s = phase_ws_sched_create(nw, 4096u);
    assert(s != NULL);

    _Atomic uint64_t got_sum;
    atomic_init(&got_sum, 0u);
    uint64_t expected_sum = 0u;

    work_ctx_t *ctxs = (work_ctx_t *)malloc(NTASKS * sizeof(work_ctx_t));
    phase_ws_task_t *tasks = (phase_ws_task_t *)malloc(NTASKS * sizeof(phase_ws_task_t));
    assert(ctxs != NULL && tasks != NULL);

    for (size_t i = 0u; i < NTASKS; ++i) {
        ctxs[i].id = (uint64_t)i;
        ctxs[i].iters = ITERS;
        ctxs[i].checksum = &got_sum;
        tasks[i].fn = work_fn;
        tasks[i].ctx = &ctxs[i];

        uint64_t x = (uint64_t)i * 0x9E3779B97F4A7C15ULL + 1u;
        for (uint64_t k = 0u; k < ITERS; ++k) {
            x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
            x = x ^ (x >> 31u);
        }
        expected_sum += x;
    }

    phase_ws_sched_run_batch(s, tasks, NTASKS);
    uint64_t actual = atomic_load(&got_sum);
    assert(actual == expected_sum);
    assert(phase_ws_sched_completed_count(s) == NTASKS);
    printf("[PASS] ws_sched (%u workers): %d tasks, checksum 0x%016" PRIx64 " (EXACT), steals=%" PRIu64 "\n",
           nw, NTASKS, actual, phase_ws_sched_steal_count(s));

    free(ctxs);
    free(tasks);
    phase_ws_sched_destroy(s);
}

static void run_benchmarks(void) {
    printf("\n=== M5 Pro Runtime & Memory Benchmarks ===\n");
    enum { NALLOC = 1000000 };
    volatile uintptr_t sink = 0u;

    uint64_t t0 = now_ns();
    void **m_ptrs = (void **)malloc((size_t)1024u * sizeof(void *));
    for (int i = 0; i < NALLOC; ++i) {
        int slot = i & 1023;
        void *p = malloc(16u);
        sink ^= (uintptr_t)p;
        if (i >= 1024) free(m_ptrs[slot]);
        m_ptrs[slot] = p;
    }
    for (int i = 0; i < 1024; ++i) free(m_ptrs[i]);
    uint64_t dt_malloc = now_ns() - t0;
    free(m_ptrs);

    phase_pool_t pool;
    phase_pool_init(&pool);
    void **p_ptrs = (void **)malloc((size_t)1024u * sizeof(void *));
    t0 = now_ns();
    for (int i = 0; i < NALLOC; ++i) {
        int slot = i & 1023;
        void *p = phase_pool_alloc(&pool, 16u);
        sink ^= (uintptr_t)p;
        if (i >= 1024) phase_pool_free(&pool, p_ptrs[slot], 16u);
        p_ptrs[slot] = p;
    }
    for (int i = 0; i < 1024; ++i) phase_pool_free(&pool, p_ptrs[i], 16u);
    uint64_t dt_pool = now_ns() - t0;
    free(p_ptrs);
    phase_pool_destroy(&pool);

    phase_fast_arena_t *a = phase_fast_arena_enter();
    t0 = now_ns();
    for (int i = 0; i < NALLOC; ++i) {
        if ((i & 4095) == 0) phase_fast_arena_reset(a);
        void *p = phase_fast_arena_alloc(a, 16u, 16u);
        sink ^= (uintptr_t)p;
    }
    uint64_t dt_arena = now_ns() - t0;
    phase_fast_arena_exit(a);

    phase_region_t *leg = phase_region_enter();
    t0 = now_ns();
    for (int i = 0; i < NALLOC; ++i) {
        if ((i & 4095) == 0) phase_region_reset(leg);
        void *p = phase_region_alloc(leg, 16u, 16u);
        sink ^= (uintptr_t)p;
    }
    uint64_t dt_legacy = now_ns() - t0;
    phase_region_exit(leg);

    printf("Alloc 1M x 16B (sink=%" PRIxPTR "):\n", sink);
    printf("  libmalloc/free      : %.2f ns/op (%.2f ms)\n", (double)dt_malloc / NALLOC, (double)dt_malloc / 1e6);
    printf("  phase_region (128B) : %.2f ns/op (%.2f ms) [%.2fx vs malloc]\n",
           (double)dt_legacy / NALLOC, (double)dt_legacy / 1e6, (double)dt_malloc / (double)dt_legacy);
    printf("  phase_pool (16B)    : %.2f ns/op (%.2f ms) [%.2fx vs malloc]\n",
           (double)dt_pool / NALLOC, (double)dt_pool / 1e6, (double)dt_malloc / (double)dt_pool);
    printf("  phase_fast_arena    : %.2f ns/op (%.2f ms) [%.2fx vs malloc, %.2fx vs legacy]\n",
           (double)dt_arena / NALLOC, (double)dt_arena / 1e6,
           (double)dt_malloc / (double)dt_arena, (double)dt_legacy / (double)dt_arena);

    enum { NSCOPES = 100000 };
    t0 = now_ns();
    for (int i = 0; i < NSCOPES; ++i) {
        phase_region_t *r = phase_region_enter();
        void *p = phase_region_alloc(r, 64u, 16u);
        sink ^= (uintptr_t)p;
        phase_region_exit(r);
    }
    uint64_t dt_leg_scope = now_ns() - t0;

    t0 = now_ns();
    for (int i = 0; i < NSCOPES; ++i) {
        phase_fast_arena_t *r = phase_fast_arena_enter();
        void *p = phase_fast_arena_alloc(r, 64u, 16u);
        sink ^= (uintptr_t)p;
        phase_fast_arena_exit(r);
    }
    uint64_t dt_fast_scope = now_ns() - t0;

    printf("Region enter+alloc+exit (100k scopes):\n");
    printf("  legacy phase_region : %.2f ns/scope (%.2f ms)\n", (double)dt_leg_scope / NSCOPES, (double)dt_leg_scope / 1e6);
    printf("  fast_arena (TLS)    : %.2f ns/scope (%.2f ms) [%.2fx speedup]\n",
           (double)dt_fast_scope / NSCOPES, (double)dt_fast_scope / 1e6,
           (double)dt_leg_scope / (double)dt_fast_scope);

    enum { ROUNDS = 500, BATCH = 64 };
    uint32_t nw = phase_hw_num_cpus();
    phase_ws_sched_t *s = phase_ws_sched_create(nw, 4096u);
    assert(s != NULL);
    _Atomic uint64_t csum;
    atomic_init(&csum, 0u);
    work_ctx_t ctxs[BATCH];
    phase_ws_task_t tasks[BATCH];
    for (int i = 0; i < BATCH; ++i) {
        ctxs[i].id = (uint64_t)i;
        ctxs[i].iters = 16u;
        ctxs[i].checksum = &csum;
        tasks[i].fn = work_fn;
        tasks[i].ctx = &ctxs[i];
    }
    uint64_t lat[ROUNDS];
    for (int r = 0; r < 20; ++r) phase_ws_sched_run_batch(s, tasks, BATCH);
    for (int r = 0; r < ROUNDS; ++r) {
        uint64_t b0 = now_ns();
        phase_ws_sched_run_batch(s, tasks, BATCH);
        lat[r] = now_ns() - b0;
    }
    qsort(lat, ROUNDS, sizeof(uint64_t), cmp_u64);
    printf("WS scheduler batch latency (%u workers, %d tasks/batch, %d rounds):\n", nw, BATCH, ROUNDS);
    printf("  p50=%.2f us  p95=%.2f us  p99=%.2f us  p99.9=%.2f us  steals=%" PRIu64 "\n",
           (double)pct_u64(lat, ROUNDS, 0.50) / 1e3,
           (double)pct_u64(lat, ROUNDS, 0.95) / 1e3,
           (double)pct_u64(lat, ROUNDS, 0.99) / 1e3,
           (double)pct_u64(lat, ROUNDS, 0.999) / 1e3,
           phase_ws_sched_steal_count(s));
    phase_ws_sched_destroy(s);
}

int main(void) {
    test_fast_arena();
    test_pool();
    test_ws_sched();
    if (getenv("PHASE_SKIP_BENCH") == NULL) {
        run_benchmarks();
    }
    return 0;
}
