#ifndef PHASE_EMBEDDED_RTOS_H
#define PHASE_EMBEDDED_RTOS_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phase Bare-Metal Embedded, RTOS & Safe Driver Primitives
 * Pure C11, zero heap allocation, zero external deps, deterministic O(1) WCET.
 *   1. 32-level static priority bitmap scheduler (O(1) pick via ctz)
 *   2. Bounds- and alignment-checked MMIO register accessors
 *   3. Lock-free SPSC ISR-safe byte ring buffer (C11 acquire/release atomics)
 */

/* 1. O(1) Static Priority Bitmap Scheduler (priority 0 = highest, 31 = lowest) */
typedef struct phase_rtos_sched {
    uint32_t ready_bitmap;
    uint32_t task_mask[32]; /* optional active task count/flags per level */
} phase_rtos_sched_t;

void phase_rtos_sched_init(phase_rtos_sched_t *s);
bool phase_rtos_set_ready(phase_rtos_sched_t *s, uint32_t prio);
bool phase_rtos_clear_ready(phase_rtos_sched_t *s, uint32_t prio);
int  phase_rtos_pick_highest(const phase_rtos_sched_t *s); /* -1 if idle */

/* 2. Bounds- & Alignment-Checked MMIO Region */
typedef struct phase_mmio_region {
    volatile uint8_t *base;
    size_t size_bytes;
    uint64_t rejected_accesses;
} phase_mmio_region_t;

void phase_mmio_init(phase_mmio_region_t *r, volatile void *base, size_t size_bytes);
bool phase_mmio_read32(phase_mmio_region_t *r, size_t offset, uint32_t *out_val);
bool phase_mmio_write32(phase_mmio_region_t *r, size_t offset, uint32_t val);
bool phase_mmio_modify32(phase_mmio_region_t *r, size_t offset, uint32_t clear_mask, uint32_t set_mask);

/* 3. Lock-Free SPSC ISR-Safe Byte Ring Buffer (power-of-two capacity) */
typedef struct phase_isr_ring {
    uint8_t *buf;
    size_t mask; /* cap - 1 */
    _Atomic size_t head;
    _Atomic size_t tail;
    _Atomic size_t drops;
} phase_isr_ring_t;

bool phase_isr_ring_init(phase_isr_ring_t *q, uint8_t *backing, size_t cap_pow2);
bool phase_isr_ring_push(phase_isr_ring_t *q, uint8_t byte);
bool phase_isr_ring_pop(phase_isr_ring_t *q, uint8_t *out_byte);
size_t phase_isr_ring_push_batch(phase_isr_ring_t *q, const uint8_t *data, size_t len);
size_t phase_isr_ring_pop_batch(phase_isr_ring_t *q, uint8_t *out, size_t max_len);
size_t phase_isr_ring_len(const phase_isr_ring_t *q);


/* 4. O(1) Deterministic Fixed-Block Static Slab Allocator (up to 64 blocks) */
typedef struct phase_rtos_slab {
    uint8_t *base;
    size_t block_size;
    size_t block_count;
    uint64_t valid_mask;   /* bits 0..block_count-1 set */
    uint64_t used_mask;    /* bit i = 1 iff block i is allocated */
    uint64_t rejected_frees;
} phase_rtos_slab_t;

bool   phase_rtos_slab_init(phase_rtos_slab_t *p, uint8_t *backing, size_t block_size, size_t block_count);
void  *phase_rtos_slab_alloc(phase_rtos_slab_t *p);
bool   phase_rtos_slab_free(phase_rtos_slab_t *p, void *ptr);
size_t phase_rtos_slab_in_use(const phase_rtos_slab_t *p);


/* 5. O(1) Deterministic Multi-Task Deadline Watchdog Supervisor (up to 64 tasks)
 * Uses signed tick deltas so uint64_t monotonic wrap-around never false-triggers. */
typedef struct phase_rtos_watchdog {
    uint64_t armed_mask;
    uint64_t deadline_ticks[64];
    uint64_t missed_count;
} phase_rtos_watchdog_t;

void phase_rtos_wdog_init(phase_rtos_watchdog_t *w);
bool phase_rtos_wdog_kick(phase_rtos_watchdog_t *w, uint32_t task_id, uint64_t now_ticks, uint64_t timeout_ticks);
bool phase_rtos_wdog_disarm(phase_rtos_watchdog_t *w, uint32_t task_id);
bool phase_rtos_wdog_check(phase_rtos_watchdog_t *w, uint64_t now_ticks, uint64_t *out_expired_mask);


/* 6. O(1) Lock-Free 32-Bit RTOS Event Flags Group (ISR-safe, zero heap).
 * Supports wait-all / wait-any polling with optional atomic auto-clear. */
typedef struct phase_rtos_events {
    _Atomic uint32_t bits;
} phase_rtos_events_t;

void     phase_rtos_events_init(phase_rtos_events_t *e);
uint32_t phase_rtos_events_set(phase_rtos_events_t *e, uint32_t mask);
uint32_t phase_rtos_events_clear(phase_rtos_events_t *e, uint32_t mask);
bool     phase_rtos_events_poll(
    phase_rtos_events_t *e,
    uint32_t wait_mask,
    bool wait_all,
    bool auto_clear,
    uint32_t *out_matched
);


/* 7. O(1) Lock-Free 32-Bit Counting Semaphore (ISR-safe, zero heap).
 * Uses hardware lock-free _Atomic uint32_t for Cortex-M4F/RV32 compatibility
 * with strict max_count overflow rejection and zero-underflow try_take. */
typedef struct phase_rtos_sem {
    _Atomic uint32_t count;
    uint32_t max_count;
    _Atomic uint32_t rejected_gives;
} phase_rtos_sem_t;

bool     phase_rtos_sem_init(phase_rtos_sem_t *s, uint32_t initial, uint32_t max_count);
bool     phase_rtos_sem_give(phase_rtos_sem_t *s);
bool     phase_rtos_sem_try_take(phase_rtos_sem_t *s);
uint32_t phase_rtos_sem_count(const phase_rtos_sem_t *s);


/* 8. O(1) Lock-Free Ownership Mutex (zero heap, Cortex-M4F/RV32 compatible).
 * owner == 0 means unlocked; valid task_id is 1..UINT32_MAX.
 * Rejects task_id == 0, double-lock/self-lock, and non-owner unlock() safely. */
typedef struct phase_rtos_mutex {
    _Atomic uint32_t owner;
    _Atomic uint32_t bad_unlocks;
} phase_rtos_mutex_t;

void     phase_rtos_mutex_init(phase_rtos_mutex_t *m);
bool     phase_rtos_mutex_try_lock(phase_rtos_mutex_t *m, uint32_t task_id);
bool     phase_rtos_mutex_unlock(phase_rtos_mutex_t *m, uint32_t task_id);
uint32_t phase_rtos_mutex_owner(const phase_rtos_mutex_t *m);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_EMBEDDED_RTOS_H */
