#include "phase_embedded_rtos.h"

#if defined(__STDC_HOSTED__) && __STDC_HOSTED__
#include <string.h>
#define PHASE_RTOS_MEMSET memset
#define PHASE_RTOS_MEMCPY memcpy
#else
static void *phase_rtos_memset(void *dst, int val, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    uint8_t b = (uint8_t)val;
    for (size_t i = 0; i < n; ++i) d[i] = b;
    return dst;
}
static void *phase_rtos_memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0; i < n; ++i) d[i] = s[i];
    return dst;
}
#define PHASE_RTOS_MEMSET phase_rtos_memset
#define PHASE_RTOS_MEMCPY phase_rtos_memcpy
#endif

void phase_rtos_sched_init(phase_rtos_sched_t *s) {
    if (s == NULL) return;
    PHASE_RTOS_MEMSET(s, 0, sizeof(*s));
}

bool phase_rtos_set_ready(phase_rtos_sched_t *s, uint32_t prio) {
    if (s == NULL || prio >= 32u) return false;
    s->ready_bitmap |= (1u << prio);
    s->task_mask[prio] += 1u;
    return true;
}

bool phase_rtos_clear_ready(phase_rtos_sched_t *s, uint32_t prio) {
    if (s == NULL || prio >= 32u) return false;
    if (s->task_mask[prio] > 0u) s->task_mask[prio] -= 1u;
    if (s->task_mask[prio] == 0u) s->ready_bitmap &= ~(1u << prio);
    return true;
}

int phase_rtos_pick_highest(const phase_rtos_sched_t *s) {
    if (s == NULL || s->ready_bitmap == 0u) return -1;
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(s->ready_bitmap);
#else
    uint32_t bm = s->ready_bitmap;
    int idx = 0;
    while ((bm & 1u) == 0u) {
        bm >>= 1u;
        idx++;
    }
    return idx;
#endif
}

static bool mmio_valid_offset32(const phase_mmio_region_t *r, size_t offset) {
    if (r == NULL || r->base == NULL) return false;
    if ((offset & 3u) != 0u) return false;
    if (offset > r->size_bytes || (r->size_bytes - offset) < 4u) return false;
    return true;
}

void phase_mmio_init(phase_mmio_region_t *r, volatile void *base, size_t size_bytes) {
    if (r == NULL) return;
    r->base = (volatile uint8_t *)base;
    r->size_bytes = size_bytes;
    r->rejected_accesses = 0u;
}

bool phase_mmio_read32(phase_mmio_region_t *r, size_t offset, uint32_t *out_val) {
    if (out_val == NULL || !mmio_valid_offset32(r, offset)) {
        if (r != NULL) r->rejected_accesses += 1u;
        return false;
    }
    volatile const uint32_t *reg = (volatile const uint32_t *)(r->base + offset);
    *out_val = *reg;
    return true;
}

bool phase_mmio_write32(phase_mmio_region_t *r, size_t offset, uint32_t val) {
    if (!mmio_valid_offset32(r, offset)) {
        if (r != NULL) r->rejected_accesses += 1u;
        return false;
    }
    volatile uint32_t *reg = (volatile uint32_t *)(r->base + offset);
    *reg = val;
    return true;
}

bool phase_mmio_modify32(phase_mmio_region_t *r, size_t offset, uint32_t clear_mask, uint32_t set_mask) {
    uint32_t cur = 0u;
    if (!phase_mmio_read32(r, offset, &cur)) return false;
    return phase_mmio_write32(r, offset, (cur & ~clear_mask) | set_mask);
}

bool phase_isr_ring_init(phase_isr_ring_t *q, uint8_t *backing, size_t cap_pow2) {
    if (q == NULL || backing == NULL || cap_pow2 < 2u || (cap_pow2 & (cap_pow2 - 1u)) != 0u) {
        return false;
    }
    q->buf = backing;
    q->mask = cap_pow2 - 1u;
    atomic_init(&q->head, 0u);
    atomic_init(&q->tail, 0u);
    atomic_init(&q->drops, 0u);
    return true;
}

bool phase_isr_ring_push(phase_isr_ring_t *q, uint8_t byte) {
    if (q == NULL || q->buf == NULL) return false;
    size_t head = atomic_load_explicit(&q->head, memory_order_relaxed);
    size_t tail = atomic_load_explicit(&q->tail, memory_order_acquire);
    if ((head - tail) > q->mask) {
        atomic_fetch_add_explicit(&q->drops, 1u, memory_order_relaxed);
        return false;
    }
    q->buf[head & q->mask] = byte;
    atomic_store_explicit(&q->head, head + 1u, memory_order_release);
    return true;
}

bool phase_isr_ring_pop(phase_isr_ring_t *q, uint8_t *out_byte) {
    if (q == NULL || q->buf == NULL || out_byte == NULL) return false;
    size_t tail = atomic_load_explicit(&q->tail, memory_order_relaxed);
    size_t head = atomic_load_explicit(&q->head, memory_order_acquire);
    if (tail == head) return false;
    *out_byte = q->buf[tail & q->mask];
    atomic_store_explicit(&q->tail, tail + 1u, memory_order_release);
    return true;
}


size_t phase_isr_ring_push_batch(phase_isr_ring_t *q, const uint8_t *data, size_t len) {
    if (q == NULL || q->buf == NULL || data == NULL || len == 0u) return 0u;
    size_t head = atomic_load_explicit(&q->head, memory_order_relaxed);
    size_t tail = atomic_load_explicit(&q->tail, memory_order_acquire);
    size_t cap = q->mask + 1u;
    size_t used = head - tail;
    size_t free_space = (used >= cap) ? 0u : (cap - used);
    size_t n = (len <= free_space) ? len : free_space;
    if (n < len) {
        atomic_fetch_add_explicit(&q->drops, (size_t)(len - n), memory_order_relaxed);
    }
    if (n == 0u) return 0u;
    size_t idx = head & q->mask;
    size_t first = cap - idx;
    if (first > n) first = n;
    PHASE_RTOS_MEMCPY(q->buf + idx, data, first);
    if (n > first) {
        PHASE_RTOS_MEMCPY(q->buf, data + first, n - first);
    }
    atomic_store_explicit(&q->head, head + n, memory_order_release);
    return n;
}

size_t phase_isr_ring_pop_batch(phase_isr_ring_t *q, uint8_t *out, size_t max_len) {
    if (q == NULL || q->buf == NULL || out == NULL || max_len == 0u) return 0u;
    size_t tail = atomic_load_explicit(&q->tail, memory_order_relaxed);
    size_t head = atomic_load_explicit(&q->head, memory_order_acquire);
    size_t avail = head - tail;
    size_t n = (max_len <= avail) ? max_len : avail;
    if (n == 0u) return 0u;
    size_t cap = q->mask + 1u;
    size_t idx = tail & q->mask;
    size_t first = cap - idx;
    if (first > n) first = n;
    PHASE_RTOS_MEMCPY(out, q->buf + idx, first);
    if (n > first) {
        PHASE_RTOS_MEMCPY(out + first, q->buf, n - first);
    }
    atomic_store_explicit(&q->tail, tail + n, memory_order_release);
    return n;
}

size_t phase_isr_ring_len(const phase_isr_ring_t *q) {
    if (q == NULL) return 0u;
    size_t head = atomic_load_explicit(&q->head, memory_order_acquire);
    size_t tail = atomic_load_explicit(&q->tail, memory_order_acquire);
    return head - tail;
}

/* 4. O(1) Deterministic Fixed-Block Static Slab Allocator */
bool phase_rtos_slab_init(phase_rtos_slab_t *p, uint8_t *backing, size_t block_size, size_t block_count) {
    if (!p || !backing || block_size == 0u || block_count == 0u || block_count > 64u) {
        return false;
    }
    p->base = backing;
    p->block_size = block_size;
    p->block_count = block_count;
    p->valid_mask = (block_count == 64u) ? ~0ULL : ((1ULL << block_count) - 1ULL);
    p->used_mask = 0ULL;
    p->rejected_frees = 0ULL;
    return true;
}

void *phase_rtos_slab_alloc(phase_rtos_slab_t *p) {
    if (!p || !p->base) return NULL;
    uint64_t free_mask = p->valid_mask & ~p->used_mask;
    if (free_mask == 0ULL) return NULL;
    unsigned idx = (unsigned)__builtin_ctzll(free_mask);
    p->used_mask |= (1ULL << idx);
    return (void *)(p->base + (size_t)idx * p->block_size);
}

bool phase_rtos_slab_free(phase_rtos_slab_t *p, void *ptr) {
    if (!p || !p->base || !ptr) {
        if (p) p->rejected_frees++;
        return false;
    }
    uintptr_t base_addr = (uintptr_t)p->base;
    uintptr_t addr = (uintptr_t)ptr;
    size_t total = p->block_size * p->block_count;
    if (addr < base_addr || addr >= base_addr + total) {
        p->rejected_frees++;
        return false;
    }
    size_t off = (size_t)(addr - base_addr);
    if ((off % p->block_size) != 0u) {
        p->rejected_frees++;
        return false;
    }
    size_t idx = off / p->block_size;
    uint64_t bit = 1ULL << idx;
    if ((p->used_mask & bit) == 0ULL) {
        p->rejected_frees++; /* double-free rejected */
        return false;
    }
    p->used_mask &= ~bit;
    return true;
}

size_t phase_rtos_slab_in_use(const phase_rtos_slab_t *p) {
    if (!p) return 0u;
    return (size_t)__builtin_popcountll(p->used_mask);
}

/* 5. O(1) Deterministic Multi-Task Deadline Watchdog Supervisor */
void phase_rtos_wdog_init(phase_rtos_watchdog_t *w) {
    if (!w) return;
    w->armed_mask = 0u;
    w->missed_count = 0u;
    for (size_t i = 0; i < 64u; ++i) {
        w->deadline_ticks[i] = 0u;
    }
}

bool phase_rtos_wdog_kick(phase_rtos_watchdog_t *w, uint32_t task_id, uint64_t now_ticks, uint64_t timeout_ticks) {
    if (!w || task_id >= 64u || timeout_ticks == 0u) return false;
    w->deadline_ticks[task_id] = now_ticks + timeout_ticks;
    w->armed_mask |= (1ull << task_id);
    return true;
}

bool phase_rtos_wdog_disarm(phase_rtos_watchdog_t *w, uint32_t task_id) {
    if (!w || task_id >= 64u) return false;
    w->armed_mask &= ~(1ull << task_id);
    w->deadline_ticks[task_id] = 0u;
    return true;
}

bool phase_rtos_wdog_check(phase_rtos_watchdog_t *w, uint64_t now_ticks, uint64_t *out_expired_mask) {
    if (!w) {
        if (out_expired_mask) *out_expired_mask = 0u;
        return false;
    }
    uint64_t rem = w->armed_mask;
    uint64_t expired = 0u;
    while (rem != 0u) {
        uint32_t bit = (uint32_t)__builtin_ctzll(rem);
        rem &= (rem - 1u);
        if ((int64_t)(now_ticks - w->deadline_ticks[bit]) >= 0) {
            expired |= (1ull << bit);
        }
    }
    if (out_expired_mask) *out_expired_mask = expired;
    if (expired != 0u) {
        w->missed_count += (uint64_t)__builtin_popcountll(expired);
        return true;
    }
    return false;
}

void phase_rtos_events_init(phase_rtos_events_t *e) {
    if (!e) return;
    atomic_store_explicit(&e->bits, 0u, memory_order_relaxed);
}

uint32_t phase_rtos_events_set(phase_rtos_events_t *e, uint32_t mask) {
    if (!e) return 0u;
    return atomic_fetch_or_explicit(&e->bits, mask, memory_order_release) | mask;
}

uint32_t phase_rtos_events_clear(phase_rtos_events_t *e, uint32_t mask) {
    if (!e) return 0u;
    return atomic_fetch_and_explicit(&e->bits, ~mask, memory_order_release) & ~mask;
}

bool phase_rtos_events_poll(
    phase_rtos_events_t *e,
    uint32_t wait_mask,
    bool wait_all,
    bool auto_clear,
    uint32_t *out_matched
) {
    if (!e || wait_mask == 0u) return false;
    uint32_t cur = atomic_load_explicit(&e->bits, memory_order_acquire);
    for (;;) {
        uint32_t matched = cur & wait_mask;
        bool ok = wait_all ? (matched == wait_mask) : (matched != 0u);
        if (!ok) return false;
        if (!auto_clear) {
            if (out_matched) *out_matched = matched;
            return true;
        }
        uint32_t next = cur & ~wait_mask;
        if (atomic_compare_exchange_weak_explicit(
                &e->bits, &cur, next, memory_order_acq_rel, memory_order_acquire)) {
            if (out_matched) *out_matched = matched;
            return true;
        }
    }
}

bool phase_rtos_sem_init(phase_rtos_sem_t *s, uint32_t initial, uint32_t max_count) {
    if (!s || max_count == 0u || initial > max_count) return false;
    atomic_store_explicit(&s->count, initial, memory_order_relaxed);
    s->max_count = max_count;
    atomic_store_explicit(&s->rejected_gives, 0u, memory_order_relaxed);
    return true;
}

bool phase_rtos_sem_give(phase_rtos_sem_t *s) {
    if (!s) return false;
    uint32_t cur = atomic_load_explicit(&s->count, memory_order_relaxed);
    for (;;) {
        if (cur >= s->max_count) {
            atomic_fetch_add_explicit(&s->rejected_gives, 1u, memory_order_relaxed);
            return false;
        }
        if (atomic_compare_exchange_weak_explicit(
                &s->count, &cur, cur + 1u, memory_order_release, memory_order_relaxed)) {
            return true;
        }
    }
}

bool phase_rtos_sem_try_take(phase_rtos_sem_t *s) {
    if (!s) return false;
    uint32_t cur = atomic_load_explicit(&s->count, memory_order_acquire);
    for (;;) {
        if (cur == 0u) return false;
        if (atomic_compare_exchange_weak_explicit(
                &s->count, &cur, cur - 1u, memory_order_acquire, memory_order_acquire)) {
            return true;
        }
    }
}

uint32_t phase_rtos_sem_count(const phase_rtos_sem_t *s) {
    if (!s) return 0u;
    return atomic_load_explicit(&s->count, memory_order_acquire);
}

void phase_rtos_mutex_init(phase_rtos_mutex_t *m) {
    if (!m) return;
    atomic_store_explicit(&m->owner, 0u, memory_order_relaxed);
    atomic_store_explicit(&m->bad_unlocks, 0u, memory_order_relaxed);
}

bool phase_rtos_mutex_try_lock(phase_rtos_mutex_t *m, uint32_t task_id) {
    if (!m || task_id == 0u) return false;
    uint32_t expected = 0u;
    return atomic_compare_exchange_strong_explicit(
        &m->owner, &expected, task_id,
        memory_order_acquire, memory_order_relaxed);
}

bool phase_rtos_mutex_unlock(phase_rtos_mutex_t *m, uint32_t task_id) {
    if (!m || task_id == 0u) return false;
    uint32_t expected = task_id;
    if (atomic_compare_exchange_strong_explicit(
            &m->owner, &expected, 0u,
            memory_order_release, memory_order_relaxed)) {
        return true;
    }
    atomic_fetch_add_explicit(&m->bad_unlocks, 1u, memory_order_relaxed);
    return false;
}

uint32_t phase_rtos_mutex_owner(const phase_rtos_mutex_t *m) {
    if (!m) return 0u;
    return atomic_load_explicit(&m->owner, memory_order_relaxed);
}
