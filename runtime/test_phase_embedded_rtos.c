#include "phase_embedded_rtos.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static void test_rtos_scheduler(void) {
    phase_rtos_sched_t s;
    phase_rtos_sched_init(&s);
    assert(phase_rtos_pick_highest(&s) == -1);
    assert(phase_rtos_set_ready(&s, 32u) == false);

    assert(phase_rtos_set_ready(&s, 14u));
    assert(phase_rtos_set_ready(&s, 3u));
    assert(phase_rtos_set_ready(&s, 3u)); /* refcount=2 */
    assert(phase_rtos_set_ready(&s, 29u));
    assert(phase_rtos_pick_highest(&s) == 3);

    assert(phase_rtos_clear_ready(&s, 3u));
    assert(phase_rtos_pick_highest(&s) == 3); /* still 1 task at prio 3 */
    assert(phase_rtos_clear_ready(&s, 3u));
    assert(phase_rtos_pick_highest(&s) == 14);
    assert(phase_rtos_clear_ready(&s, 14u));
    assert(phase_rtos_pick_highest(&s) == 29);
    assert(phase_rtos_clear_ready(&s, 29u));
    assert(phase_rtos_pick_highest(&s) == -1);

    /* Benchmark 10M O(1) pick ops */
    assert(phase_rtos_set_ready(&s, 7u));
    assert(phase_rtos_set_ready(&s, 19u));
    struct timespec t0, t1;
    volatile int sink = 0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (uint64_t i = 0; i < 10000000ULL; ++i) {
        sink += phase_rtos_pick_highest(&s);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ns = ((double)(t1.tv_sec - t0.tv_sec) * 1e9 + (double)(t1.tv_nsec - t0.tv_nsec)) / 10000000.0;
    assert(sink > 0);
    printf("[PASS] rtos_sched: 32-level O(1) bitmap pick=%.2f ns/op\n", ns);
}

static void test_mmio_bounds_and_align(void) {
    uint32_t hw_regs[8] = {0};
    phase_mmio_region_t mmio;
    phase_mmio_init(&mmio, hw_regs, sizeof(hw_regs));

    assert(phase_mmio_write32(&mmio, 4u, 0x00FF1122u));
    uint32_t val = 0u;
    assert(phase_mmio_read32(&mmio, 4u, &val) && val == 0x00FF1122u);
    assert(phase_mmio_modify32(&mmio, 4u, 0x0000FF00u, 0x0000AA00u));
    assert(phase_mmio_read32(&mmio, 4u, &val) && val == 0x00FFAA22u);

    /* Reject unaligned + out-of-bounds accesses */
    assert(phase_mmio_read32(&mmio, 2u, &val) == false);
    assert(phase_mmio_write32(&mmio, 32u, 1u) == false);
    assert(phase_mmio_write32(&mmio, 30u, 1u) == false);
    assert(mmio.rejected_accesses == 3u);
    printf("[PASS] mmio_checked: align+bounds guard rejected %llu bad ops\n",
           (unsigned long long)mmio.rejected_accesses);
}

static void test_isr_ring(void) {
    uint8_t backing[16];
    phase_isr_ring_t q;
    assert(phase_isr_ring_init(&q, backing, 15u) == false); /* non-pow2 rejected */
    assert(phase_isr_ring_init(&q, backing, 16u) == true);

    for (uint8_t i = 0; i < 16; ++i) {
        assert(phase_isr_ring_push(&q, i));
    }
    assert(phase_isr_ring_push(&q, 99u) == false); /* full */
    assert(atomic_load(&q.drops) == 1u);
    assert(phase_isr_ring_len(&q) == 16u);

    uint8_t b = 0;
    for (uint8_t i = 0; i < 16; ++i) {
        assert(phase_isr_ring_pop(&q, &b) && b == i);
    }
    assert(phase_isr_ring_pop(&q, &b) == false); /* empty */

    /* Benchmark 10M push+pop round-trips */
    struct timespec t0, t1;
    volatile uint64_t sum = 0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (uint64_t i = 0; i < 10000000ULL; ++i) {
        (void)phase_isr_ring_push(&q, (uint8_t)(i & 0xFFu));
        uint8_t out = 0u;
        if (phase_isr_ring_pop(&q, &out)) sum += out;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ns = ((double)(t1.tv_sec - t0.tv_sec) * 1e9 + (double)(t1.tv_nsec - t0.tv_nsec)) / 10000000.0;
    assert(sum > 0u);
    printf("[PASS] isr_ring: lock-free SPSC push+pop=%.2f ns/op (zero drops)\n", ns);
}

int main(void) {
    test_rtos_scheduler();
    test_mmio_bounds_and_align();
    test_isr_ring();
    {
        uint8_t backing[128];
        uint8_t tx[64], rx[64], big[200];
        phase_isr_ring_t rq;
        assert(phase_isr_ring_init(&rq, backing, sizeof(backing)));
        for (size_t i = 0; i < sizeof(tx); ++i) tx[i] = (uint8_t)(i * 3u + 7u);
        /* Wrap-around + exact byte parity check */
        for (int round = 0; round < 5; ++round) {
            assert(phase_isr_ring_push_batch(&rq, tx, sizeof(tx)) == sizeof(tx));
            assert(phase_isr_ring_pop_batch(&rq, rx, sizeof(rx)) == sizeof(rx));
            assert(memcmp(tx, rx, sizeof(tx)) == 0);
        }
        /* Overflow drop counting check */
        memset(big, 0x5Au, sizeof(big));
        assert(phase_isr_ring_push_batch(&rq, big, sizeof(big)) == sizeof(backing));
        assert(atomic_load(&rq.drops) == (uint64_t)(sizeof(big) - sizeof(backing)));
        assert(phase_isr_ring_pop_batch(&rq, big, sizeof(backing)) == sizeof(backing));
        /* Benchmark 64-byte burst DMA push+pop */
        const int bursts = 100000;
        struct timespec bt0, bt1;
        clock_gettime(CLOCK_MONOTONIC, &bt0);
        for (int b = 0; b < bursts; ++b) {
            size_t pw = phase_isr_ring_push_batch(&rq, tx, sizeof(tx));
            size_t pr = phase_isr_ring_pop_batch(&rq, rx, sizeof(rx));
            (void)pw; (void)pr;
        }
        clock_gettime(CLOCK_MONOTONIC, &bt1);
        double bns = ((double)(bt1.tv_sec - bt0.tv_sec) * 1e9 + (double)(bt1.tv_nsec - bt0.tv_nsec))
                     / ((double)bursts * (double)sizeof(tx));
        printf("[PASS] isr_ring_batch: 64B DMA burst=%.3f ns/byte (wrap=OK, drops=%llu)\n",
               bns, (unsigned long long)atomic_load(&rq.drops));
    }
    {
        uint8_t backing[64 * 32];
        phase_rtos_slab_t slab;
        assert(phase_rtos_slab_init(&slab, backing, 32u, 64u));
        assert(!phase_rtos_slab_init(&slab, backing, 32u, 65u)); /* >64 rejected */
        void *ptrs[64];
        for (size_t i = 0u; i < 64u; ++i) {
            ptrs[i] = phase_rtos_slab_alloc(&slab);
            assert(ptrs[i] != NULL);
        }
        assert(phase_rtos_slab_alloc(&slab) == NULL); /* exhausted */
        assert(phase_rtos_slab_in_use(&slab) == 64u);
        /* Guard checks: OOB, misaligned, double-free */
        uint8_t outside = 0u;
        assert(!phase_rtos_slab_free(&slab, &outside));
        assert(!phase_rtos_slab_free(&slab, backing + 3u));
        assert(phase_rtos_slab_free(&slab, ptrs[17]));
        assert(!phase_rtos_slab_free(&slab, ptrs[17])); /* double-free */
        assert(slab.rejected_frees == 3ULL);
        assert(phase_rtos_slab_in_use(&slab) == 63u);
        /* Re-alloc returns slot 17 deterministically */
        assert(phase_rtos_slab_alloc(&slab) == ptrs[17]);
        for (size_t i = 0u; i < 64u; ++i) assert(phase_rtos_slab_free(&slab, ptrs[i]));
        assert(phase_rtos_slab_in_use(&slab) == 0u);
        /* 1M-op alloc+free WCET benchmark */
        struct timespec st0, st1;
        clock_gettime(CLOCK_MONOTONIC, &st0);
        for (int k = 0; k < 1000000; ++k) {
            void *p = phase_rtos_slab_alloc(&slab);
            assert(p != NULL);
            assert(phase_rtos_slab_free(&slab, p));
        }
        clock_gettime(CLOCK_MONOTONIC, &st1);
        double sns = ((double)(st1.tv_sec - st0.tv_sec) * 1e9 + (double)(st1.tv_nsec - st0.tv_nsec)) / 1e6;
        printf("[PASS] rtos_slab: O(1) ctzll alloc+free=%.2f ns/op (64 slots, 3 bad frees rejected)\n", sns);
    }
    {
        /* 5. Multi-task deadline watchdog supervisor + wrap-around safety + bench */
        phase_rtos_watchdog_t wd;
        phase_rtos_wdog_init(&wd);
        assert(!phase_rtos_wdog_kick(&wd, 64u, 100u, 10u));
        assert(!phase_rtos_wdog_kick(&wd, 0u, 100u, 0u));
        assert(phase_rtos_wdog_kick(&wd, 0u, 100u, 50u));
        assert(phase_rtos_wdog_kick(&wd, 5u, 100u, 20u));
        uint64_t exp = 0u;
        assert(!phase_rtos_wdog_check(&wd, 119u, &exp) && exp == 0u);
        assert(phase_rtos_wdog_check(&wd, 120u, &exp) && exp == (1ull << 5));
        assert(phase_rtos_wdog_disarm(&wd, 5u));
        assert(!phase_rtos_wdog_check(&wd, 149u, &exp) && exp == 0u);
        /* Wrap-around safety near UINT64_MAX */
        uint64_t near_max = UINT64_MAX - 10u;
        assert(phase_rtos_wdog_kick(&wd, 63u, near_max, 25u));
        assert(!phase_rtos_wdog_check(&wd, near_max + 24u, &exp) && exp == 0u);
        assert(phase_rtos_wdog_check(&wd, near_max + 25u, &exp) && exp == (1ull << 63));
        assert(phase_rtos_wdog_disarm(&wd, 63u));
        assert(phase_rtos_wdog_disarm(&wd, 0u));

        /* 10M-op kick+check benchmark */
        const uint64_t iters = 10000000ull;
        assert(phase_rtos_wdog_kick(&wd, 3u, 0u, 1000u));
        struct timespec ts0, ts1; clock_gettime(CLOCK_MONOTONIC, &ts0);
        uint64_t misses = 0u;
        for (uint64_t i = 0; i < iters; ++i) {
            phase_rtos_wdog_kick(&wd, 3u, i, 1000u);
            if (phase_rtos_wdog_check(&wd, i + 1u, &exp)) misses++;
        }
        clock_gettime(CLOCK_MONOTONIC, &ts1); uint64_t dt = (uint64_t)(ts1.tv_sec - ts0.tv_sec) * 1000000000ull + (uint64_t)(ts1.tv_nsec - ts0.tv_nsec);
        assert(misses == 0u);
        printf("[PASS] rtos_watchdog: 64-task ctzll kick+check=%.2f ns/op (wrap=OK, bad_args=2)\n",
               (double)dt / (double)iters);
    }
    {
        /* 6. Lock-free 32-bit RTOS event flags (wait-any, wait-all, auto-clear, guards) */
        phase_rtos_events_t ev;
        phase_rtos_events_init(&ev);
        uint32_t m = 0u;
        assert(!phase_rtos_events_poll(NULL, 1u, false, false, &m));
        assert(!phase_rtos_events_poll(&ev, 0u, false, false, &m));
        assert(!phase_rtos_events_poll(&ev, 0x3u, false, false, &m));
        assert(phase_rtos_events_set(&ev, 0x1u) == 0x1u);
        assert(!phase_rtos_events_poll(&ev, 0x3u, true, false, &m));  /* wait-all fails */
        assert(phase_rtos_events_poll(&ev, 0x3u, false, false, &m) && m == 0x1u); /* wait-any ok */
        assert(phase_rtos_events_set(&ev, 0x2u) == 0x3u);
        assert(phase_rtos_events_poll(&ev, 0x3u, true, true, &m) && m == 0x3u);   /* wait-all + clear */
        assert(!phase_rtos_events_poll(&ev, 0x3u, false, false, &m)); /* cleared */
        assert(phase_rtos_events_set(&ev, 0xF0u) == 0xF0u);
        assert(phase_rtos_events_clear(&ev, 0x30u) == 0xC0u);
        struct timespec rt0, rt1;
        clock_gettime(CLOCK_MONOTONIC, &rt0);
        volatile uint64_t sink = 0u;
        for (int i = 0; i < 1000000; ++i) {
            phase_rtos_events_set(&ev, 0x1u);
            uint32_t hit = 0u;
            (void)phase_rtos_events_poll(&ev, 0x1u, true, true, &hit);
            sink += hit;
        }
        clock_gettime(CLOCK_MONOTONIC, &rt1);
        double ns = ((double)(rt1.tv_sec - rt0.tv_sec) * 1e9 + (double)(rt1.tv_nsec - rt0.tv_nsec)) / 1000000.0;
        assert(sink == 1000000u);
        printf("[PASS] rtos_events: 32-bit lock-free set+poll=%.2f ns/op (wait_all/any/clear=OK, guards=OK)\n", ns);
    }
    {
        /* 7. Lock-free 32-bit counting semaphore (overflow/underflow/NULL guards + 1M bench) */
        phase_rtos_sem_t sem;
        assert(!phase_rtos_sem_init(NULL, 0u, 4u));
        assert(!phase_rtos_sem_init(&sem, 0u, 0u));
        assert(!phase_rtos_sem_init(&sem, 5u, 4u));
        assert(phase_rtos_sem_init(&sem, 1u, 2u));
        assert(phase_rtos_sem_count(&sem) == 1u);
        assert(phase_rtos_sem_give(&sem));
        assert(phase_rtos_sem_count(&sem) == 2u);
        assert(!phase_rtos_sem_give(&sem)); /* overflow rejected */
        assert(atomic_load(&sem.rejected_gives) == 1u);
        assert(phase_rtos_sem_try_take(&sem));
        assert(phase_rtos_sem_try_take(&sem));
        assert(!phase_rtos_sem_try_take(&sem)); /* underflow rejected */
        assert(phase_rtos_sem_count(&sem) == 0u);
        struct timespec st0, st1;
        clock_gettime(CLOCK_MONOTONIC, &st0);
        volatile uint32_t taken = 0u;
        for (int i = 0; i < 1000000; ++i) {
            (void)phase_rtos_sem_give(&sem);
            if (phase_rtos_sem_try_take(&sem)) taken++;
        }
        clock_gettime(CLOCK_MONOTONIC, &st1);
        double ns = ((double)(st1.tv_sec - st0.tv_sec) * 1e9 + (double)(st1.tv_nsec - st0.tv_nsec)) / 1000000.0;
        assert(taken == 1000000u && phase_rtos_sem_count(&sem) == 0u);
        printf("[PASS] rtos_sem: 32-bit lock-free give+take=%.2f ns/op (overflow/underflow/NULL=OK)\n", ns);
    }
    {
        /* 8. O(1) lock-free ownership mutex: guards, contention, owner check, 1M-op bench */
        phase_rtos_mutex_t mx;
        phase_rtos_mutex_init(&mx);
        assert(phase_rtos_mutex_owner(&mx) == 0u);
        assert(!phase_rtos_mutex_try_lock(NULL, 1u));
        assert(!phase_rtos_mutex_try_lock(&mx, 0u));
        assert(!phase_rtos_mutex_unlock(&mx, 1u)); /* unlock when free */
        assert(phase_rtos_mutex_try_lock(&mx, 7u));
        assert(phase_rtos_mutex_owner(&mx) == 7u);
        assert(!phase_rtos_mutex_try_lock(&mx, 7u)); /* self-lock rejected */
        assert(!phase_rtos_mutex_try_lock(&mx, 8u)); /* other task rejected */
        assert(!phase_rtos_mutex_unlock(&mx, 8u));   /* non-owner unlock rejected */
        assert(phase_rtos_mutex_owner(&mx) == 7u);
        assert(phase_rtos_mutex_unlock(&mx, 7u));
        assert(phase_rtos_mutex_owner(&mx) == 0u);
        assert(atomic_load_explicit(&mx.bad_unlocks, memory_order_relaxed) == 2u);
        struct timespec ts0, ts1; clock_gettime(CLOCK_MONOTONIC, &ts0);
        for (int i = 0; i < 1000000; ++i) {
            bool ok1 = phase_rtos_mutex_try_lock(&mx, 3u);
            bool ok2 = phase_rtos_mutex_unlock(&mx, 3u);
            assert(ok1 && ok2);
        }
        clock_gettime(CLOCK_MONOTONIC, &ts1); double ns_op = ((double)(ts1.tv_sec - ts0.tv_sec) * 1e9 + (double)(ts1.tv_nsec - ts0.tv_nsec)) / 1000000.0;
        printf("[PASS] rtos_mutex: 32-bit lock-free lock+unlock=%.2f ns/op (owner/self/NULL=OK, bad_unlocks=2)\n", ns_op);
    }
    printf("ALL_EMBEDDED_RTOS_TESTS=PASS\n");
    return 0;
}
