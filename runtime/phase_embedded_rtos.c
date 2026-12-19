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
