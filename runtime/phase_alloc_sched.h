#ifndef PHASE_ALLOC_SCHED_H
#define PHASE_ALLOC_SCHED_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phase Core Runtime: Cache-Aware Linear Region Arena, Segregated Small-Block
 * Slab Pool, and Lock-Free Chase-Lev Work-Stealing Task/Fiber Scheduler.
 *
 * Strictly zero-GC, deterministic memory bounds, pure C11 atomics.
 */

#define PHASE_FAST_SLAB_DEFAULT_CAP ((size_t)65536u)
#define PHASE_FAST_ALIGN_CACHELINE  ((size_t)128u)
#define PHASE_POOL_NUM_CLASSES      7u
#define PHASE_POOL_MAX_SIZE         ((size_t)1024u)
#define PHASE_WS_MAX_WORKERS        64u

/* -------------------------------------------------------------------------
 * 1. Cache-Aware Linear Region Arena (Exact Align + Mark/Rewind + TLS Recycle)
 * ------------------------------------------------------------------------- */
typedef struct phase_fast_slab phase_fast_slab_t;

typedef struct phase_fast_arena {
    phase_fast_slab_t *head;
    phase_fast_slab_t *initial;
    size_t next_slab_cap;
    size_t total_allocated;
    size_t total_slabs;
} phase_fast_arena_t;

typedef struct phase_fast_mark {
    phase_fast_slab_t *slab;
    size_t offset;
    size_t total_allocated;
} phase_fast_mark_t;

phase_fast_arena_t *phase_fast_arena_enter(void);
void *phase_fast_arena_alloc(phase_fast_arena_t *a, size_t size, size_t align);
phase_fast_mark_t phase_fast_arena_mark(const phase_fast_arena_t *a);
void phase_fast_arena_rewind(phase_fast_arena_t *a, phase_fast_mark_t mark);
void phase_fast_arena_reset(phase_fast_arena_t *a);
void phase_fast_arena_exit(phase_fast_arena_t *a);
size_t phase_fast_arena_bytes_used(const phase_fast_arena_t *a);
size_t phase_fast_arena_bytes_capacity(const phase_fast_arena_t *a);

/* -------------------------------------------------------------------------
 * 2. Thread-Local Segregated Small-Block Slab Pool (16..1024 B, O(1) Freelist)
 * ------------------------------------------------------------------------- */
typedef struct phase_pool_page phase_pool_page_t;

typedef struct phase_pool {
    void *freelists[PHASE_POOL_NUM_CLASSES];
    phase_pool_page_t *pages[PHASE_POOL_NUM_CLASSES];
    size_t live_count[PHASE_POOL_NUM_CLASSES];
    size_t total_pages;
} phase_pool_t;

void phase_pool_init(phase_pool_t *p);
void *phase_pool_alloc(phase_pool_t *p, size_t size);
void phase_pool_free(phase_pool_t *p, void *ptr, size_t size);
void phase_pool_destroy(phase_pool_t *p);
size_t phase_pool_live_blocks(const phase_pool_t *p);

/* -------------------------------------------------------------------------
 * 3. Lock-Free Chase-Lev Work-Stealing Task/Fiber Scheduler
 * ------------------------------------------------------------------------- */
typedef void (*phase_ws_fn_t)(void *ctx);

typedef struct phase_ws_task {
    phase_ws_fn_t fn;
    void *ctx;
} phase_ws_task_t;

typedef struct phase_ws_sched phase_ws_sched_t;

phase_ws_sched_t *phase_ws_sched_create(uint32_t num_workers, size_t deque_cap_pow2);
void phase_ws_sched_destroy(phase_ws_sched_t *s);

/* Submit a task whose descriptor remains valid until phase_ws_sched_wait(). */
bool phase_ws_sched_submit(phase_ws_sched_t *s, phase_ws_task_t *task);

/* Parallel batch helper: executes tasks[0..count-1] across workers and waits. */
void phase_ws_sched_run_batch(phase_ws_sched_t *s, phase_ws_task_t *tasks, size_t count);

/* Block until all currently submitted tasks finish. */
void phase_ws_sched_wait(phase_ws_sched_t *s);

uint32_t phase_ws_sched_worker_count(const phase_ws_sched_t *s);
uint64_t phase_ws_sched_steal_count(const phase_ws_sched_t *s);
uint64_t phase_ws_sched_completed_count(const phase_ws_sched_t *s);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_ALLOC_SCHED_H */
