#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_alloc_sched.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* =========================================================================
 * 1. Cache-Aware Linear Region Arena
 * ========================================================================= */
#define PHASE_FAST_MAX_SLAB_BYTES ((size_t)1u << 32)
#define PHASE_TLS_SLAB_CACHE_MAX  16u
#define PHASE_FAST_SLAB_HDR_ALIGN ((size_t)64u)

struct phase_fast_slab {
    struct phase_fast_slab *next;
    size_t cap;
    size_t offset;
    size_t reserved;
    _Alignas(64) uint8_t data[];
};

_Static_assert(sizeof(phase_fast_slab_t) == 64, "phase_fast_slab_t header must be 64 bytes");

typedef struct phase_tls_slab_cache {
    phase_fast_slab_t *slabs[PHASE_TLS_SLAB_CACHE_MAX];
    size_t count;
} phase_tls_slab_cache_t;

static _Thread_local phase_tls_slab_cache_t g_tls_slab_cache = { { NULL }, 0u };

typedef struct phase_tls_arena_cache {
    phase_fast_arena_t *arenas[PHASE_TLS_SLAB_CACHE_MAX];
    size_t count;
} phase_tls_arena_cache_t;

static _Thread_local phase_tls_arena_cache_t g_tls_arena_cache = { { NULL }, 0u };

static void *phase_alloc_aligned_raw(size_t align, size_t size) {
    if (align < sizeof(void *)) {
        align = sizeof(void *);
    }
    if ((align & (align - 1u)) != 0u) {
        return NULL;
    }
    void *ptr = NULL;
    if (posix_memalign(&ptr, align, size) != 0) {
        return NULL;
    }
    return ptr;
}

static phase_fast_slab_t *phase_fast_slab_acquire(size_t min_cap) {
    if (min_cap <= PHASE_FAST_SLAB_DEFAULT_CAP && g_tls_slab_cache.count > 0u) {
        phase_fast_slab_t *cached = g_tls_slab_cache.slabs[--g_tls_slab_cache.count];
        cached->next = NULL;
        cached->offset = 0u;
        return cached;
    }
    if (min_cap == 0u) {
        min_cap = PHASE_FAST_SLAB_HDR_ALIGN;
    }
    if (min_cap > PHASE_FAST_MAX_SLAB_BYTES) {
        return NULL;
    }
    if (min_cap > SIZE_MAX - sizeof(phase_fast_slab_t) - (PHASE_FAST_SLAB_HDR_ALIGN - 1u)) {
        return NULL;
    }
    size_t raw = sizeof(phase_fast_slab_t) + min_cap;
    size_t total = (raw + (PHASE_FAST_SLAB_HDR_ALIGN - 1u)) & ~(PHASE_FAST_SLAB_HDR_ALIGN - 1u);
    phase_fast_slab_t *slab = (phase_fast_slab_t *)phase_alloc_aligned_raw(PHASE_FAST_SLAB_HDR_ALIGN, total);
    if (slab == NULL) {
        return NULL;
    }
    slab->next = NULL;
    slab->cap = total - sizeof(phase_fast_slab_t);
    slab->offset = 0u;
    slab->reserved = 0u;
    return slab;
}

static void phase_fast_slab_release(phase_fast_slab_t *slab) {
    if (slab == NULL) {
        return;
    }
    if (slab->cap == PHASE_FAST_SLAB_DEFAULT_CAP && g_tls_slab_cache.count < PHASE_TLS_SLAB_CACHE_MAX) {
        slab->next = NULL;
        slab->offset = 0u;
        g_tls_slab_cache.slabs[g_tls_slab_cache.count++] = slab;
        return;
    }
    free(slab);
}

phase_fast_arena_t *phase_fast_arena_enter(void) {
    phase_fast_arena_t *a = NULL;
    if (g_tls_arena_cache.count > 0u) {
        a = g_tls_arena_cache.arenas[--g_tls_arena_cache.count];
    } else {
        a = (phase_fast_arena_t *)malloc(sizeof(phase_fast_arena_t));
        if (a == NULL) {
            return NULL;
        }
    }
    phase_fast_slab_t *initial = phase_fast_slab_acquire(PHASE_FAST_SLAB_DEFAULT_CAP);
    if (initial == NULL) {
        free(a);
        return NULL;
    }
    a->head = initial;
    a->initial = initial;
    a->next_slab_cap = PHASE_FAST_SLAB_DEFAULT_CAP * 2u;
    a->total_allocated = 0u;
    a->total_slabs = 1u;
    return a;
}

void *phase_fast_arena_alloc(phase_fast_arena_t *a, size_t size, size_t align) {
    if (a == NULL) {
        return NULL;
    }
    if (align == 0u) {
        align = 8u;
    }
    if ((align & (align - 1u)) != 0u || align > 4096u) {
        return NULL;
    }
    size_t eff_size = (size == 0u) ? 1u : size;
    if (eff_size > PHASE_FAST_MAX_SLAB_BYTES) {
        return NULL;
    }

    phase_fast_slab_t *head = a->head;
    if (head != NULL) {
        uintptr_t base = (uintptr_t)head->data;
        uintptr_t cur = base + head->offset;
        uintptr_t mask = (uintptr_t)(align - 1u);
        if (cur <= UINTPTR_MAX - mask) {
            uintptr_t aligned = (cur + mask) & ~mask;
            size_t pad = (size_t)(aligned - cur);
            if (eff_size <= head->cap && head->offset <= head->cap - pad &&
                eff_size <= head->cap - pad - head->offset) {
                head->offset += pad + eff_size;
                a->total_allocated += pad + eff_size;
                return (void *)aligned;
            }
        }
    }

    size_t align_slack = (align > PHASE_FAST_SLAB_HDR_ALIGN) ? (align - PHASE_FAST_SLAB_HDR_ALIGN) : 0u;
    if (eff_size > SIZE_MAX - align_slack) {
        return NULL;
    }
    size_t needed = eff_size + align_slack;
    size_t cap = a->next_slab_cap;
    if (cap < needed) {
        cap = needed;
    }
    if (cap > PHASE_FAST_MAX_SLAB_BYTES) {
        cap = needed;
    }
    phase_fast_slab_t *slab = phase_fast_slab_acquire(cap);
    if (slab == NULL) {
        return NULL;
    }
    slab->next = a->head;
    a->head = slab;
    a->total_slabs += 1u;
    if (a->next_slab_cap <= (PHASE_FAST_MAX_SLAB_BYTES >> 1u)) {
        a->next_slab_cap *= 2u;
    }

    uintptr_t base = (uintptr_t)slab->data;
    uintptr_t mask = (uintptr_t)(align - 1u);
    uintptr_t aligned = (base + mask) & ~mask;
    size_t pad = (size_t)(aligned - base);
    if (pad + eff_size > slab->cap) {
        return NULL;
    }
    slab->offset = pad + eff_size;
    a->total_allocated += pad + eff_size;
    return (void *)aligned;
}

phase_fast_mark_t phase_fast_arena_mark(const phase_fast_arena_t *a) {
    phase_fast_mark_t m = { NULL, 0u, 0u };
    if (a != NULL) {
        m.slab = a->head;
        m.offset = (a->head != NULL) ? a->head->offset : 0u;
        m.total_allocated = a->total_allocated;
    }
    return m;
}

void phase_fast_arena_rewind(phase_fast_arena_t *a, phase_fast_mark_t mark) {
    if (a == NULL || mark.slab == NULL) {
        return;
    }
    while (a->head != NULL && a->head != mark.slab) {
        phase_fast_slab_t *old = a->head;
        a->head = old->next;
        a->total_slabs -= 1u;
        phase_fast_slab_release(old);
    }
    if (a->head == mark.slab) {
        a->head->offset = mark.offset;
        a->total_allocated = mark.total_allocated;
    }
}

void phase_fast_arena_reset(phase_fast_arena_t *a) {
    if (a == NULL) {
        return;
    }
    while (a->head != NULL && a->head != a->initial) {
        phase_fast_slab_t *old = a->head;
        a->head = old->next;
        a->total_slabs -= 1u;
        phase_fast_slab_release(old);
    }
    if (a->initial != NULL) {
        a->initial->offset = 0u;
        a->head = a->initial;
    }
    a->total_allocated = 0u;
    a->next_slab_cap = PHASE_FAST_SLAB_DEFAULT_CAP * 2u;
}

void phase_fast_arena_exit(phase_fast_arena_t *a) {
    if (a == NULL) {
        return;
    }
    phase_fast_slab_t *cur = a->head;
    while (cur != NULL) {
        phase_fast_slab_t *next = cur->next;
        phase_fast_slab_release(cur);
        cur = next;
    }
    if (g_tls_arena_cache.count < PHASE_TLS_SLAB_CACHE_MAX) {
        g_tls_arena_cache.arenas[g_tls_arena_cache.count++] = a;
        return;
    }
    free(a);
}

size_t phase_fast_arena_bytes_used(const phase_fast_arena_t *a) {
    return (a != NULL) ? a->total_allocated : 0u;
}

size_t phase_fast_arena_bytes_capacity(const phase_fast_arena_t *a) {
    if (a == NULL) {
        return 0u;
    }
    size_t sum = 0u;
    for (const phase_fast_slab_t *s = a->head; s != NULL; s = s->next) {
        sum += s->cap;
    }
    return sum;
}

/* =========================================================================
 * 2. Thread-Local Segregated Small-Block Slab Pool (16..1024 B)
 * ========================================================================= */
#define PHASE_POOL_PAGE_BYTES ((size_t)65536u)

struct phase_pool_page {
    struct phase_pool_page *next;
    _Alignas(64) uint8_t data[];
};

static const size_t k_pool_sizes[PHASE_POOL_NUM_CLASSES] = {
    16u, 32u, 64u, 128u, 256u, 512u, 1024u
};

static inline int phase_pool_class_index(size_t size) {
    if (size <= 16u) return 0;
    if (size <= 32u) return 1;
    if (size <= 64u) return 2;
    if (size <= 128u) return 3;
    if (size <= 256u) return 4;
    if (size <= 512u) return 5;
    if (size <= 1024u) return 6;
    return -1;
}

void phase_pool_init(phase_pool_t *p) {
    if (p == NULL) {
        return;
    }
    memset(p, 0, sizeof(*p));
}

static bool phase_pool_grow(phase_pool_t *p, int cls) {
    size_t blk = k_pool_sizes[cls];
    phase_pool_page_t *page = (phase_pool_page_t *)phase_alloc_aligned_raw(64u, PHASE_POOL_PAGE_BYTES);
    if (page == NULL) {
        return false;
    }
    page->next = p->pages[cls];
    p->pages[cls] = page;
    p->total_pages += 1u;

    size_t usable = PHASE_POOL_PAGE_BYTES - offsetof(phase_pool_page_t, data);
    size_t count = usable / blk;
    uint8_t *base = page->data;
    void *head = p->freelists[cls];
    for (size_t i = count; i > 0u; --i) {
        void *slot = base + (i - 1u) * blk;
        *(void **)slot = head;
        head = slot;
    }
    p->freelists[cls] = head;
    return true;
}

void *phase_pool_alloc(phase_pool_t *p, size_t size) {
    if (p == NULL) {
        return NULL;
    }
    int cls = phase_pool_class_index(size);
    if (cls < 0) {
        return malloc(size);
    }
    if (p->freelists[cls] == NULL) {
        if (!phase_pool_grow(p, cls)) {
            return NULL;
        }
    }
    void *slot = p->freelists[cls];
    p->freelists[cls] = *(void **)slot;
    p->live_count[cls] += 1u;
    return slot;
}

void phase_pool_free(phase_pool_t *p, void *ptr, size_t size) {
    if (ptr == NULL) {
        return;
    }
    if (p == NULL) {
        free(ptr);
        return;
    }
    int cls = phase_pool_class_index(size);
    if (cls < 0) {
        free(ptr);
        return;
    }
    *(void **)ptr = p->freelists[cls];
    p->freelists[cls] = ptr;
    if (p->live_count[cls] > 0u) {
        p->live_count[cls] -= 1u;
    }
}

void phase_pool_destroy(phase_pool_t *p) {
    if (p == NULL) {
        return;
    }
    for (size_t c = 0u; c < PHASE_POOL_NUM_CLASSES; ++c) {
        phase_pool_page_t *cur = p->pages[c];
        while (cur != NULL) {
            phase_pool_page_t *next = cur->next;
            free(cur);
            cur = next;
        }
        p->pages[c] = NULL;
        p->freelists[c] = NULL;
        p->live_count[c] = 0u;
    }
    p->total_pages = 0u;
}

size_t phase_pool_live_blocks(const phase_pool_t *p) {
    if (p == NULL) {
        return 0u;
    }
    size_t sum = 0u;
    for (size_t c = 0u; c < PHASE_POOL_NUM_CLASSES; ++c) {
        sum += p->live_count[c];
    }
    return sum;
}

/* =========================================================================
 * 3. Lock-Free Chase-Lev Work-Stealing Task/Fiber Scheduler
 * ========================================================================= */
typedef struct phase_ws_deque {
    _Alignas(128) _Atomic int64_t top;
    _Alignas(128) _Atomic int64_t bottom;
    size_t cap;
    size_t mask;
    _Atomic(phase_ws_task_t *) *buf;
} phase_ws_deque_t;

typedef struct phase_ws_worker_arg {
    phase_ws_sched_t *sched;
    uint32_t id;
} phase_ws_worker_arg_t;

struct phase_ws_sched {
    uint32_t num_workers;
    _Atomic bool stop;
    _Atomic uint64_t pending;
    _Atomic uint64_t completed;
    _Atomic uint64_t steals;
    _Atomic uint32_t submit_rr;
    pthread_mutex_t wake_mu;
    pthread_cond_t wake_cv;
    pthread_mutex_t done_mu;
    pthread_cond_t done_cv;
    phase_ws_deque_t *deques;
    pthread_t *threads;
    phase_ws_worker_arg_t *args;
    pthread_mutex_t submit_mu;
};

static bool phase_ws_deque_init(phase_ws_deque_t *q, size_t cap_pow2) {
    size_t cap = (cap_pow2 < 16u) ? 16u : cap_pow2;
    size_t p = 1u;
    while (p < cap) {
        p <<= 1u;
    }
    q->buf = (_Atomic(phase_ws_task_t *) *)calloc(p, sizeof(_Atomic(phase_ws_task_t *)));
    if (q->buf == NULL) {
        return false;
    }
    for (size_t i = 0u; i < p; ++i) {
        atomic_init(&q->buf[i], NULL);
    }
    atomic_init(&q->top, 0);
    atomic_init(&q->bottom, 0);
    q->cap = p;
    q->mask = p - 1u;
    return true;
}

static void phase_ws_deque_destroy(phase_ws_deque_t *q) {
    free(q->buf);
    q->buf = NULL;
    q->cap = 0u;
    q->mask = 0u;
}

static bool phase_ws_deque_push(phase_ws_deque_t *q, phase_ws_task_t *task) {
    int64_t b = atomic_load_explicit(&q->bottom, memory_order_relaxed);
    int64_t t = atomic_load_explicit(&q->top, memory_order_acquire);
    if ((size_t)(b - t) >= q->cap) {
        return false;
    }
    atomic_store_explicit(&q->buf[(size_t)b & q->mask], task, memory_order_relaxed);
    atomic_thread_fence(memory_order_release);
    atomic_store_explicit(&q->bottom, b + 1, memory_order_relaxed);
    return true;
}

static phase_ws_task_t *phase_ws_deque_steal(phase_ws_deque_t *q) {
    int64_t t = atomic_load_explicit(&q->top, memory_order_acquire);
    atomic_thread_fence(memory_order_seq_cst);
    int64_t b = atomic_load_explicit(&q->bottom, memory_order_acquire);
    if (t < b) {
        phase_ws_task_t *task = atomic_load_explicit(&q->buf[(size_t)t & q->mask], memory_order_acquire);
        if (atomic_compare_exchange_strong_explicit(
                &q->top, &t, t + 1, memory_order_seq_cst, memory_order_relaxed)) {
            return task;
        }
    }
    return NULL;
}

static void phase_ws_complete_one(phase_ws_sched_t *s) {
    atomic_fetch_add_explicit(&s->completed, 1u, memory_order_relaxed);
    uint64_t prev = atomic_fetch_sub_explicit(&s->pending, 1u, memory_order_acq_rel);
    if (prev == 1u) {
        pthread_mutex_lock(&s->done_mu);
        pthread_cond_broadcast(&s->done_cv);
        pthread_mutex_unlock(&s->done_mu);
    }
}

static void *phase_ws_worker_main(void *raw) {
    phase_ws_worker_arg_t *arg = (phase_ws_worker_arg_t *)raw;
    phase_ws_sched_t *s = arg->sched;
    uint32_t self = arg->id;
    uint32_t nw = s->num_workers;
    uint32_t rng = 0x9E3779B9u ^ (self + 1u);
    uint32_t idle_spins = 0u;

    for (;;) {
        if (atomic_load_explicit(&s->stop, memory_order_acquire) &&
            atomic_load_explicit(&s->pending, memory_order_acquire) == 0u) {
            break;
        }

        phase_ws_task_t *task = phase_ws_deque_steal(&s->deques[self]);

        if (task == NULL && nw > 1u) {
            rng ^= rng << 13u;
            rng ^= rng >> 17u;
            rng ^= rng << 5u;
            uint32_t start = rng % nw;
            for (uint32_t i = 0u; i < nw; ++i) {
                uint32_t victim = (start + i) % nw;
                if (victim == self) {
                    continue;
                }
                task = phase_ws_deque_steal(&s->deques[victim]);
                if (task != NULL) {
                    atomic_fetch_add_explicit(&s->steals, 1u, memory_order_relaxed);
                    break;
                }
            }
        }

        if (task != NULL) {
            idle_spins = 0u;
            if (task->fn != NULL) {
                task->fn(task->ctx);
            }
            phase_ws_complete_one(s);
            continue;
        }

        if (idle_spins < 64u) {
            idle_spins += 1u;
#if defined(__aarch64__) || defined(__arm64__)
            __asm__ volatile("yield");
#elif defined(__x86_64__)
            __asm__ volatile("pause");
#endif
            continue;
        }

        pthread_mutex_lock(&s->wake_mu);
        if (!atomic_load_explicit(&s->stop, memory_order_acquire) &&
            atomic_load_explicit(&s->pending, memory_order_acquire) == 0u) {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_nsec += 500000L;
            if (ts.tv_nsec >= 1000000000L) {
                ts.tv_sec += 1;
                ts.tv_nsec -= 1000000000L;
            }
            pthread_cond_timedwait(&s->wake_cv, &s->wake_mu, &ts);
        }
        pthread_mutex_unlock(&s->wake_mu);
        idle_spins = 0u;
    }
    return NULL;
}

phase_ws_sched_t *phase_ws_sched_create(uint32_t num_workers, size_t deque_cap_pow2) {
    if (num_workers == 0u) {
        num_workers = 1u;
    }
    if (num_workers > PHASE_WS_MAX_WORKERS) {
        num_workers = PHASE_WS_MAX_WORKERS;
    }
    if (deque_cap_pow2 == 0u) {
        deque_cap_pow2 = 4096u;
    }

    phase_ws_sched_t *s = (phase_ws_sched_t *)calloc(1u, sizeof(phase_ws_sched_t));
    if (s == NULL) {
        return NULL;
    }
    s->num_workers = num_workers;
    atomic_init(&s->stop, false);
    atomic_init(&s->pending, 0u);
    atomic_init(&s->completed, 0u);
    atomic_init(&s->steals, 0u);
    atomic_init(&s->submit_rr, 0u);

    pthread_mutex_init(&s->wake_mu, NULL);
    pthread_cond_init(&s->wake_cv, NULL);
    pthread_mutex_init(&s->done_mu, NULL);
    pthread_cond_init(&s->done_cv, NULL);
    pthread_mutex_init(&s->submit_mu, NULL);

    s->deques = (phase_ws_deque_t *)calloc(num_workers, sizeof(phase_ws_deque_t));
    s->threads = (pthread_t *)calloc(num_workers, sizeof(pthread_t));
    s->args = (phase_ws_worker_arg_t *)calloc(num_workers, sizeof(phase_ws_worker_arg_t));
    if (s->deques == NULL || s->threads == NULL || s->args == NULL) {
        free(s->deques);
        free(s->threads);
        free(s->args);
        free(s);
        return NULL;
    }

    for (uint32_t i = 0u; i < num_workers; ++i) {
        if (!phase_ws_deque_init(&s->deques[i], deque_cap_pow2)) {
            for (uint32_t j = 0u; j < i; ++j) {
                phase_ws_deque_destroy(&s->deques[j]);
            }
            free(s->deques);
            free(s->threads);
            free(s->args);
            free(s);
            return NULL;
        }
    }

    for (uint32_t i = 0u; i < num_workers; ++i) {
        s->args[i].sched = s;
        s->args[i].id = i;
        if (pthread_create(&s->threads[i], NULL, phase_ws_worker_main, &s->args[i]) != 0) {
            atomic_store_explicit(&s->stop, true, memory_order_release);
            pthread_mutex_lock(&s->wake_mu);
            pthread_cond_broadcast(&s->wake_cv);
            pthread_mutex_unlock(&s->wake_mu);
            for (uint32_t j = 0u; j < i; ++j) {
                pthread_join(s->threads[j], NULL);
            }
            for (uint32_t j = 0u; j < num_workers; ++j) {
                phase_ws_deque_destroy(&s->deques[j]);
            }
            free(s->deques);
            free(s->threads);
            free(s->args);
            free(s);
            return NULL;
        }
    }

    return s;
}

void phase_ws_sched_destroy(phase_ws_sched_t *s) {
    if (s == NULL) {
        return;
    }
    phase_ws_sched_wait(s);
    atomic_store_explicit(&s->stop, true, memory_order_release);
    pthread_mutex_lock(&s->wake_mu);
    pthread_cond_broadcast(&s->wake_cv);
    pthread_mutex_unlock(&s->wake_mu);
    for (uint32_t i = 0u; i < s->num_workers; ++i) {
        pthread_join(s->threads[i], NULL);
        phase_ws_deque_destroy(&s->deques[i]);
    }
    pthread_mutex_destroy(&s->wake_mu);
    pthread_cond_destroy(&s->wake_cv);
    pthread_mutex_destroy(&s->done_mu);
    pthread_cond_destroy(&s->done_cv);
    pthread_mutex_destroy(&s->submit_mu);
    free(s->deques);
    free(s->threads);
    free(s->args);
    free(s);
}

bool phase_ws_sched_submit(phase_ws_sched_t *s, phase_ws_task_t *task) {
    if (s == NULL || task == NULL) {
        return false;
    }
    atomic_fetch_add_explicit(&s->pending, 1u, memory_order_relaxed);
    pthread_mutex_lock(&s->submit_mu);
    uint32_t start = atomic_fetch_add_explicit(&s->submit_rr, 1u, memory_order_relaxed) % s->num_workers;
    bool pushed = false;
    for (uint32_t i = 0u; i < s->num_workers; ++i) {
        uint32_t qid = (start + i) % s->num_workers;
        if (phase_ws_deque_push(&s->deques[qid], task)) {
            pushed = true;
            break;
        }
    }
    pthread_mutex_unlock(&s->submit_mu);

    if (!pushed) {
        if (task->fn != NULL) {
            task->fn(task->ctx);
        }
        phase_ws_complete_one(s);
        return true;
    }

    pthread_mutex_lock(&s->wake_mu);
    pthread_cond_signal(&s->wake_cv);
    pthread_mutex_unlock(&s->wake_mu);
    return true;
}

void phase_ws_sched_run_batch(phase_ws_sched_t *s, phase_ws_task_t *tasks, size_t count) {
    if (s == NULL || tasks == NULL || count == 0u) {
        return;
    }
    atomic_fetch_add_explicit(&s->pending, (uint64_t)count, memory_order_relaxed);
    uint32_t nw = s->num_workers;
    uint32_t start = atomic_fetch_add_explicit(&s->submit_rr, (uint32_t)count, memory_order_relaxed) % nw;
    size_t inline_count = 0u;

    pthread_mutex_lock(&s->submit_mu);
    size_t *overflow_idx = NULL;
    size_t overflow_cap = 0u;
    for (size_t i = 0u; i < count; ++i) {
        bool pushed = false;
        uint32_t base = (start + (uint32_t)i) % nw;
        for (uint32_t k = 0u; k < nw; ++k) {
            if (phase_ws_deque_push(&s->deques[(base + k) % nw], &tasks[i])) {
                pushed = true;
                break;
            }
        }
        if (!pushed) {
            if (inline_count == overflow_cap) {
                size_t new_cap = (overflow_cap == 0u) ? 64u : (overflow_cap * 2u);
                size_t *grown = (size_t *)realloc(overflow_idx, new_cap * sizeof(size_t));
                if (grown != NULL) {
                    overflow_idx = grown;
                    overflow_cap = new_cap;
                }
            }
            if (inline_count < overflow_cap) {
                overflow_idx[inline_count++] = i;
            } else {
                pthread_mutex_unlock(&s->submit_mu);
                if (tasks[i].fn != NULL) {
                    tasks[i].fn(tasks[i].ctx);
                }
                phase_ws_complete_one(s);
                pthread_mutex_lock(&s->submit_mu);
            }
        }
    }
    pthread_mutex_unlock(&s->submit_mu);

    if (inline_count < count) {
        pthread_mutex_lock(&s->wake_mu);
        pthread_cond_broadcast(&s->wake_cv);
        pthread_mutex_unlock(&s->wake_mu);
    }

    for (size_t i = 0u; i < inline_count; ++i) {
        phase_ws_task_t *t = &tasks[overflow_idx[i]];
        if (t->fn != NULL) {
            t->fn(t->ctx);
        }
        phase_ws_complete_one(s);
    }
    free(overflow_idx);
    phase_ws_sched_wait(s);
}

void phase_ws_sched_wait(phase_ws_sched_t *s) {
    if (s == NULL) {
        return;
    }
    while (atomic_load_explicit(&s->pending, memory_order_acquire) != 0u) {
        pthread_mutex_lock(&s->done_mu);
        if (atomic_load_explicit(&s->pending, memory_order_acquire) != 0u) {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_nsec += 500000L;
            if (ts.tv_nsec >= 1000000000L) {
                ts.tv_sec += 1;
                ts.tv_nsec -= 1000000000L;
            }
            pthread_cond_timedwait(&s->done_cv, &s->done_mu, &ts);
        }
        pthread_mutex_unlock(&s->done_mu);
    }
}

uint32_t phase_ws_sched_worker_count(const phase_ws_sched_t *s) {
    return (s != NULL) ? s->num_workers : 0u;
}

uint64_t phase_ws_sched_steal_count(const phase_ws_sched_t *s) {
    return (s != NULL) ? atomic_load_explicit(&s->steals, memory_order_relaxed) : 0u;
}

uint64_t phase_ws_sched_completed_count(const phase_ws_sched_t *s) {
    return (s != NULL) ? atomic_load_explicit(&s->completed, memory_order_relaxed) : 0u;
}
