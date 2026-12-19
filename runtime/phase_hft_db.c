#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_hft_db.h"

#include <string.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define PHASE_HFT_HAS_NEON 1
#endif

void phase_lob_init(phase_lob_t *lob) {
    if (lob == NULL) return;
    memset(lob, 0, sizeof(*lob));
    lob->best_bid = -1;
    lob->best_ask = -1;
}

static int32_t find_best_bid(const uint64_t *map) {
    for (int32_t w = (int32_t)PHASE_LOB_WORDS - 1; w >= 0; --w) {
        if (map[w] != 0ULL) {
            return (w << 6) + (63 - __builtin_clzll(map[w]));
        }
    }
    return -1;
}

static int32_t find_best_ask(const uint64_t *map) {
    for (uint32_t w = 0u; w < PHASE_LOB_WORDS; ++w) {
        if (map[w] != 0ULL) {
            return ((int32_t)w << 6) + __builtin_ctzll(map[w]);
        }
    }
    return -1;
}

bool phase_lob_add(phase_lob_t *lob, bool is_bid, uint32_t tick, uint64_t qty) {
    if (lob == NULL || tick >= PHASE_LOB_TICKS || qty == 0ULL) return false;
    uint32_t w = tick >> 6u;
    uint64_t bit = 1ULL << (tick & 63u);
    if (is_bid) {
        lob->bid_qty[tick] += qty;
        lob->bid_map[w] |= bit;
        if ((int32_t)tick > lob->best_bid) lob->best_bid = (int32_t)tick;
    } else {
        lob->ask_qty[tick] += qty;
        lob->ask_map[w] |= bit;
        if (lob->best_ask < 0 || (int32_t)tick < lob->best_ask) lob->best_ask = (int32_t)tick;
    }
    return true;
}

bool phase_lob_cancel(phase_lob_t *lob, bool is_bid, uint32_t tick, uint64_t qty) {
    if (lob == NULL || tick >= PHASE_LOB_TICKS || qty == 0ULL) return false;
    uint32_t w = tick >> 6u;
    uint64_t bit = 1ULL << (tick & 63u);
    if (is_bid) {
        uint64_t cur = lob->bid_qty[tick];
        if (cur == 0ULL) return false;
        lob->bid_qty[tick] = (qty >= cur) ? 0ULL : (cur - qty);
        if (lob->bid_qty[tick] == 0ULL) {
            lob->bid_map[w] &= ~bit;
            if ((int32_t)tick == lob->best_bid) {
                lob->best_bid = find_best_bid(lob->bid_map);
            }
        }
    } else {
        uint64_t cur = lob->ask_qty[tick];
        if (cur == 0ULL) return false;
        lob->ask_qty[tick] = (qty >= cur) ? 0ULL : (cur - qty);
        if (lob->ask_qty[tick] == 0ULL) {
            lob->ask_map[w] &= ~bit;
            if ((int32_t)tick == lob->best_ask) {
                lob->best_ask = find_best_ask(lob->ask_map);
            }
        }
    }
    return true;
}

int32_t phase_lob_spread(const phase_lob_t *lob) {
    if (lob == NULL || lob->best_bid < 0 || lob->best_ask < 0) return -1;
    return lob->best_ask - lob->best_bid;
}

bool phase_hft_spsc_init(phase_hft_spsc_t *q, uint64_t *backing, size_t cap_pow2) {
    if (q == NULL || backing == NULL || cap_pow2 < 2u || (cap_pow2 & (cap_pow2 - 1u)) != 0u) {
        return false;
    }
    q->buf = backing;
    q->mask = cap_pow2 - 1u;
    atomic_init(&q->head, 0u);
    atomic_init(&q->tail, 0u);
    q->head_cache = 0u;
    q->tail_cache = 0u;
    return true;
}

bool phase_hft_spsc_push(phase_hft_spsc_t *q, uint64_t val) {
    size_t tail = atomic_load_explicit(&q->tail, memory_order_relaxed);
    if (tail - q->head_cache > q->mask) {
        q->head_cache = atomic_load_explicit(&q->head, memory_order_acquire);
        if (tail - q->head_cache > q->mask) return false;
    }
    q->buf[tail & q->mask] = val;
    atomic_store_explicit(&q->tail, tail + 1u, memory_order_release);
    return true;
}

bool phase_hft_spsc_pop(phase_hft_spsc_t *q, uint64_t *out) {
    size_t head = atomic_load_explicit(&q->head, memory_order_relaxed);
    if (head == q->tail_cache) {
        q->tail_cache = atomic_load_explicit(&q->tail, memory_order_acquire);
        if (head == q->tail_cache) return false;
    }
    *out = q->buf[head & q->mask];
    atomic_store_explicit(&q->head, head + 1u, memory_order_release);
    return true;
}

size_t phase_hft_spsc_push_batch(phase_hft_spsc_t *q, const uint64_t *vals, size_t n) {
    if (q == NULL || vals == NULL || n == 0u) return 0u;
    size_t cap = q->mask + 1u;
    size_t tail = atomic_load_explicit(&q->tail, memory_order_relaxed);
    size_t free_slots = cap - (tail - q->head_cache);
    if (free_slots < n) {
        q->head_cache = atomic_load_explicit(&q->head, memory_order_acquire);
        free_slots = cap - (tail - q->head_cache);
    }
    size_t k = (n < free_slots) ? n : free_slots;
    if (k == 0u) return 0u;
    size_t idx = tail & q->mask;
    size_t first = cap - idx;
    if (first > k) first = k;
    memcpy(q->buf + idx, vals, first * sizeof(uint64_t));
    if (k > first) {
        memcpy(q->buf, vals + first, (k - first) * sizeof(uint64_t));
    }
    atomic_store_explicit(&q->tail, tail + k, memory_order_release);
    return k;
}

size_t phase_hft_spsc_pop_batch(phase_hft_spsc_t *q, uint64_t *out, size_t max_n) {
    if (q == NULL || out == NULL || max_n == 0u) return 0u;
    size_t cap = q->mask + 1u;
    size_t head = atomic_load_explicit(&q->head, memory_order_relaxed);
    size_t avail = q->tail_cache - head;
    if (avail < max_n) {
        q->tail_cache = atomic_load_explicit(&q->tail, memory_order_acquire);
        avail = q->tail_cache - head;
    }
    size_t k = (max_n < avail) ? max_n : avail;
    if (k == 0u) return 0u;
    size_t idx = head & q->mask;
    size_t first = cap - idx;
    if (first > k) first = k;
    memcpy(out, q->buf + idx, first * sizeof(uint64_t));
    if (k > first) {
        memcpy(out + first, q->buf, (k - first) * sizeof(uint64_t));
    }
    atomic_store_explicit(&q->head, head + k, memory_order_release);
    return k;
}

double phase_col_filter_sum_scalar(const float *price, const float *qty, size_t n, float thresh) {
    double acc = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        if (price[i] > thresh) {
            acc += (double)price[i] * (double)qty[i];
        }
    }
    return acc;
}

double phase_col_filter_sum_simd(const float *price, const float *qty, size_t n, float thresh) {
    size_t i = 0u;
    double acc = 0.0;
#if defined(PHASE_HFT_HAS_NEON)
    float32x4_t vth = vdupq_n_f32(thresh);
    float32x4_t vzero = vdupq_n_f32(0.0f);
    float32x4_t vacc0 = vzero;
    float32x4_t vacc1 = vzero;
    float32x4_t vacc2 = vzero;
    float32x4_t vacc3 = vzero;
    /* 16-wide 4-acc unroll for higher MLP; fold f32 accumulators into f64 per chunk */
    const size_t chunk = 65536u;
    while (i + 16u <= n) {
        size_t end = i + chunk;
        if (end > n) end = n;
        for (; i + 16u <= end; i += 16u) {
            float32x4_t p0 = vld1q_f32(price + i);
            float32x4_t q0 = vld1q_f32(qty + i);
            float32x4_t p1 = vld1q_f32(price + i + 4u);
            float32x4_t q1 = vld1q_f32(qty + i + 4u);
            float32x4_t p2 = vld1q_f32(price + i + 8u);
            float32x4_t q2 = vld1q_f32(qty + i + 8u);
            float32x4_t p3 = vld1q_f32(price + i + 12u);
            float32x4_t q3 = vld1q_f32(qty + i + 12u);
            vacc0 = vfmaq_f32(vacc0, p0, vbslq_f32(vcgtq_f32(p0, vth), q0, vzero));
            vacc1 = vfmaq_f32(vacc1, p1, vbslq_f32(vcgtq_f32(p1, vth), q1, vzero));
            vacc2 = vfmaq_f32(vacc2, p2, vbslq_f32(vcgtq_f32(p2, vth), q2, vzero));
            vacc3 = vfmaq_f32(vacc3, p3, vbslq_f32(vcgtq_f32(p3, vth), q3, vzero));
        }
        float32x4_t sum4 = vaddq_f32(vaddq_f32(vacc0, vacc1), vaddq_f32(vacc2, vacc3));
        acc += (double)vaddvq_f32(sum4);
        vacc0 = vzero;
        vacc1 = vzero;
        vacc2 = vzero;
        vacc3 = vzero;
    }
#endif
    for (; i < n; ++i) {
        if (price[i] > thresh) {
            acc += (double)price[i] * (double)qty[i];
        }
    }
    return acc;
}

bool phase_lob_microprice_imbalance(
    const phase_lob_t *lob,
    double *out_microprice,
    double *out_imbalance
) {
    if (!lob || lob->best_bid < 0 || lob->best_ask < 0) return false;
    uint64_t bq = lob->bid_qty[lob->best_bid];
    uint64_t aq = lob->ask_qty[lob->best_ask];
    uint64_t total = bq + aq;
    if (total == 0u) return false;
    double dt = (double)total;
    if (out_microprice) {
        *out_microprice = ((double)lob->best_bid * (double)aq +
                           (double)lob->best_ask * (double)bq) / dt;
    }
    if (out_imbalance) {
        *out_imbalance = ((double)bq - (double)aq) / dt;
    }
    return true;
}

uint64_t phase_lob_match_ioc(
    phase_lob_t *lob,
    bool is_buy,
    uint32_t limit_tick,
    uint64_t qty,
    uint64_t *out_notional
) {
    uint64_t filled = 0u;
    uint64_t notional = 0u;
    if (!lob || qty == 0u) {
        if (out_notional) *out_notional = 0u;
        return 0u;
    }
    uint64_t rem = qty;
    if (is_buy) {
        while (rem > 0u && lob->best_ask >= 0 && (uint32_t)lob->best_ask <= limit_tick) {
            uint32_t tk = (uint32_t)lob->best_ask;
            uint64_t avail = lob->ask_qty[tk];
            uint64_t take = (rem < avail) ? rem : avail;
            phase_lob_cancel(lob, false, tk, take);
            filled += take;
            notional += take * (uint64_t)tk;
            rem -= take;
        }
    } else {
        while (rem > 0u && lob->best_bid >= 0 && (uint32_t)lob->best_bid >= limit_tick) {
            uint32_t tk = (uint32_t)lob->best_bid;
            uint64_t avail = lob->bid_qty[tk];
            uint64_t take = (rem < avail) ? rem : avail;
            phase_lob_cancel(lob, true, tk, take);
            filled += take;
            notional += take * (uint64_t)tk;
            rem -= take;
        }
    }
    if (out_notional) *out_notional = notional;
    return filled;
}

static inline uint32_t phase_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) |
           ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  |
           ((uint32_t)p[3]);
}

bool phase_itch5_dispatch(phase_lob_t *lob, const uint8_t *msg, size_t len, uint64_t *out_notional) {
    if (out_notional) *out_notional = 0u;
    if (!lob || !msg || len < 1u) return false;
    uint8_t type = msg[0];
    if (type == 'A') {
        /* Add Order (36 B): [0]='A', [19]='B'|'S', [20..23]=shares BE, [32..35]=tick BE */
        if (len < 36u) return false;
        uint8_t side = msg[19];
        if (side != 'B' && side != 'S') return false;
        uint32_t shares = phase_be32(msg + 20);
        uint32_t tick = phase_be32(msg + 32);
        if (shares == 0u || tick >= PHASE_LOB_TICKS) return false;
        return phase_lob_add(lob, side == 'B', tick, (uint64_t)shares);
    }
    if (type == 'X') {
        /* Cancel Order (23 B stateless L2 layout): [0]='X', [11]='B'|'S', [12..15]=shares BE, [19..22]=tick BE */
        if (len < 23u) return false;
        uint8_t side = msg[11];
        if (side != 'B' && side != 'S') return false;
        uint32_t shares = phase_be32(msg + 12);
        uint32_t tick = phase_be32(msg + 19);
        if (shares == 0u || tick >= PHASE_LOB_TICKS) return false;
        return phase_lob_cancel(lob, side == 'B', tick, (uint64_t)shares);
    }
    if (type == 'E') {
        /* Aggressive Execute / IOC (31 B stateless L2 layout): [0]='E', [11]='B'|'S', [12..15]=shares BE, [27..30]=limit_tick BE */
        if (len < 31u) return false;
        uint8_t side = msg[11];
        if (side != 'B' && side != 'S') return false;
        uint32_t shares = phase_be32(msg + 12);
        uint32_t limit_tick = phase_be32(msg + 27);
        if (shares == 0u || limit_tick >= PHASE_LOB_TICKS) return false;
        uint64_t filled = phase_lob_match_ioc(lob, side == 'B', limit_tick, (uint64_t)shares, out_notional);
        return filled > 0u;
    }
    return false;
}

bool phase_lob_vwap_depth(
    const phase_lob_t *lob,
    bool is_bid,
    uint64_t target_qty,
    uint64_t *out_filled_qty,
    uint64_t *out_notional,
    uint32_t *out_levels_touched,
    double *out_vwap
) {
    if (!lob || target_qty == 0u) return false;
    const uint64_t *qty = is_bid ? lob->bid_qty : lob->ask_qty;
    const uint64_t *map = is_bid ? lob->bid_map : lob->ask_map;
    uint64_t rem = target_qty;
    uint64_t filled = 0u;
    uint64_t notional = 0u;
    uint32_t levels = 0u;
    if (is_bid) {
        if (lob->best_bid < 0) return false;
        int w_start = lob->best_bid / 64;
        for (int w = w_start; w >= 0 && rem > 0u; --w) {
            uint64_t word = map[w];
            while (word != 0u && rem > 0u) {
                uint32_t b = 63u - (uint32_t)__builtin_clzll(word);
                word &= ~(1ull << b);
                uint32_t tick = (uint32_t)(w * 64) + b;
                uint64_t avail = qty[tick];
                if (avail == 0u) continue;
                uint64_t take = (avail < rem) ? avail : rem;
                filled += take;
                notional += take * (uint64_t)tick;
                rem -= take;
                levels++;
            }
        }
    } else {
        if (lob->best_ask < 0) return false;
        int w_start = lob->best_ask / 64;
        for (int w = w_start; w < (int)PHASE_LOB_WORDS && rem > 0u; ++w) {
            uint64_t word = map[w];
            while (word != 0u && rem > 0u) {
                uint32_t b = (uint32_t)__builtin_ctzll(word);
                word &= (word - 1u);
                uint32_t tick = (uint32_t)(w * 64) + b;
                uint64_t avail = qty[tick];
                if (avail == 0u) continue;
                uint64_t take = (avail < rem) ? avail : rem;
                filled += take;
                notional += take * (uint64_t)tick;
                rem -= take;
                levels++;
            }
        }
    }
    if (filled == 0u) return false;
    if (out_filled_qty) *out_filled_qty = filled;
    if (out_notional) *out_notional = notional;
    if (out_levels_touched) *out_levels_touched = levels;
    if (out_vwap) *out_vwap = (double)notional / (double)filled;
    return true;
}

bool phase_lob_mid_spread_bps(
    const phase_lob_t *lob,
    double *out_mid,
    int32_t *out_spread_ticks,
    double *out_spread_bps
) {
    if (!lob || !out_mid || !out_spread_ticks || !out_spread_bps) return false;
    if (lob->best_bid < 0 || lob->best_ask < 0) return false;
    if (lob->best_ask <= lob->best_bid) return false;
    int32_t sp = lob->best_ask - lob->best_bid;
    double mid = 0.5 * ((double)lob->best_bid + (double)lob->best_ask);
    if (mid <= 0.0) return false;
    *out_mid = mid;
    *out_spread_ticks = sp;
    *out_spread_bps = 10000.0 * ((double)sp / mid);
    return true;
}

bool phase_lob_microprice_skew(
    const phase_lob_t *lob,
    double *out_microprice,
    double *out_imbalance,
    double *out_skew_ticks
) {
    if (!lob) return false;
    int32_t bid = lob->best_bid;
    int32_t ask = lob->best_ask;
    if (bid < 0 || ask < 0 || ask <= bid) return false;
    uint64_t qb = lob->bid_qty[bid];
    uint64_t qa = lob->ask_qty[ask];
    uint64_t qsum = qb + qa;
    if (qsum == 0u) return false;
    double dsum = (double)qsum;
    double dqb = (double)qb;
    double dqa = (double)qa;
    double db = (double)bid;
    double da = (double)ask;
    double mp = (da * dqb + db * dqa) / dsum;
    double imb = (dqb - dqa) / dsum;
    double mid = 0.5 * (db + da);
    if (out_microprice) *out_microprice = mp;
    if (out_imbalance)  *out_imbalance = imb;
    if (out_skew_ticks) *out_skew_ticks = mp - mid;
    return true;
}

bool phase_lob_depth_imbalance(
    const phase_lob_t *lob,
    uint32_t top_n,
    uint64_t *out_bid_sum,
    uint64_t *out_ask_sum,
    double *out_imbalance
) {
    if (!lob || top_n == 0u) return false;
    uint64_t bid_sum = 0u;
    uint64_t ask_sum = 0u;
    uint32_t n = 0u;
    if (lob->best_bid >= 0) {
        int w_start = lob->best_bid / 64;
        for (int w = w_start; w >= 0 && n < top_n; --w) {
            uint64_t word = lob->bid_map[w];
            while (word != 0u && n < top_n) {
                uint32_t b = 63u - (uint32_t)__builtin_clzll(word);
                word &= ~(1ull << b);
                uint32_t tick = (uint32_t)(w * 64) + b;
                uint64_t avail = lob->bid_qty[tick];
                if (avail == 0u) continue;
                bid_sum += avail;
                n++;
            }
        }
    }
    n = 0u;
    if (lob->best_ask >= 0) {
        int w_start = lob->best_ask / 64;
        for (int w = w_start; w < (int)PHASE_LOB_WORDS && n < top_n; ++w) {
            uint64_t word = lob->ask_map[w];
            while (word != 0u && n < top_n) {
                uint32_t b = (uint32_t)__builtin_ctzll(word);
                word &= ~(1ull << b);
                uint32_t tick = (uint32_t)(w * 64) + b;
                uint64_t avail = lob->ask_qty[tick];
                if (avail == 0u) continue;
                ask_sum += avail;
                n++;
            }
        }
    }
    uint64_t total = bid_sum + ask_sum;
    if (total == 0u) return false;
    if (out_bid_sum) *out_bid_sum = bid_sum;
    if (out_ask_sum) *out_ask_sum = ask_sum;
    if (out_imbalance) *out_imbalance = ((double)bid_sum - (double)ask_sum) / (double)total;
    return true;
}
