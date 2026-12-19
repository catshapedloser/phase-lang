#ifndef PHASE_HFT_DB_H
#define PHASE_HFT_DB_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phase Language - Finance, HFT, and Columnar DB Runtime
 *
 * Pure C11, zero GC, zero heap allocation in hot paths.
 *   1. O(1) Bitmap-Indexed L2 Limit Order Book (best bid/ask via clz/ctz)
 *   2. Cache-Line-Padded Lock-Free SPSC Event Queue
 *   3. Branchless ARM64-NEON Columnar Query (SUM(price*qty) WHERE price > thresh)
 */

#define PHASE_LOB_TICKS   4096u
#define PHASE_LOB_WORDS   (PHASE_LOB_TICKS / 64u)

typedef struct phase_lob {
    uint64_t bid_qty[PHASE_LOB_TICKS];
    uint64_t ask_qty[PHASE_LOB_TICKS];
    uint64_t bid_map[PHASE_LOB_WORDS];
    uint64_t ask_map[PHASE_LOB_WORDS];
    int32_t  best_bid; /* -1 if empty */
    int32_t  best_ask; /* -1 if empty */
} phase_lob_t;

void    phase_lob_init(phase_lob_t *lob);
bool    phase_lob_add(phase_lob_t *lob, bool is_bid, uint32_t tick, uint64_t qty);
bool    phase_lob_cancel(phase_lob_t *lob, bool is_bid, uint32_t tick, uint64_t qty);
int32_t phase_lob_spread(const phase_lob_t *lob);

/* Cache-line padded SPSC ring buffer for fixed-size 64-bit order messages */
typedef struct phase_hft_spsc {
    _Alignas(64) _Atomic size_t head;
    size_t tail_cache;
    _Alignas(64) _Atomic size_t tail;
    size_t head_cache;
    _Alignas(64) uint64_t *buf;
    size_t mask;
} phase_hft_spsc_t;

bool phase_hft_spsc_init(phase_hft_spsc_t *q, uint64_t *backing, size_t cap_pow2);
bool phase_hft_spsc_push(phase_hft_spsc_t *q, uint64_t val);
bool phase_hft_spsc_pop(phase_hft_spsc_t *q, uint64_t *out);
size_t phase_hft_spsc_push_batch(phase_hft_spsc_t *q, const uint64_t *vals, size_t n);
size_t phase_hft_spsc_pop_batch(phase_hft_spsc_t *q, uint64_t *out, size_t max_n);

/* Branchless columnar filter-multiply-accumulate: SUM(price*qty) WHERE price > thresh */
double phase_col_filter_sum_scalar(const float *price, const float *qty, size_t n, float thresh);
double phase_col_filter_sum_simd(const float *price, const float *qty, size_t n, float thresh);


/* Top-of-book HFT microstructure signals: microprice and imbalance in [-1, +1]. */
bool phase_lob_microprice_imbalance(
    const phase_lob_t *lob,
    double *out_microprice,
    double *out_imbalance
);

/* Immediate-Or-Cancel (IOC) aggressive matcher sweeping occupied levels via O(1) best_bid/best_ask. */
uint64_t phase_lob_match_ioc(
    phase_lob_t *lob,
    bool is_buy,
    uint32_t limit_tick,
    uint64_t qty,
    uint64_t *out_notional
);


/* Zero-alloc Nasdaq ITCH 5.0 binary decoder -> direct L2 orderbook dispatch.
 * Supports:
 *   'A' (36 B): Add Order (side @ 19, shares @ 20..23 BE, price_tick @ 32..35 BE)
 *   'X' (23 B): Order Cancel (side @ 19, shares @ 11..14 BE? No: pass explicit tick/side for stateless L2)
 *   'E' (31 B): Aggressive IOC Fill / Executed ('B'/'S' side @ 19, shares @ 19..22 BE, tick @ 27..30 BE)
 * Note: For stateless L2 without an OrderID hash table, 'A' adds liquidity,
 *       'X' cancels at encoded tick, and 'E' triggers aggressive IOC matching.
 * Returns false on NULL, truncated buffer, zero qty, or out-of-range tick/type.
 */
bool phase_itch5_dispatch(phase_lob_t *lob, const uint8_t *msg, size_t len, uint64_t *out_notional);


/* O(occupied levels) multi-level VWAP & depth-sweep estimator (zero empty-tick scan).
 * Walks bid_map (descending via clzll) or ask_map (ascending via ctzll) up to target_qty.
 * Returns false on NULL, target_qty == 0, or empty book side. */
bool phase_lob_vwap_depth(
    const phase_lob_t *lob,
    bool is_bid,
    uint64_t target_qty,
    uint64_t *out_filled_qty,
    uint64_t *out_notional,
    uint32_t *out_levels_touched,
    double *out_vwap
);


/* Zero-alloc O(1) top-of-book mid-price, integer tick spread, and relative spread in bps.
 * Returns false on NULL, empty bid/ask side, or crossed/locked book (ask <= bid). */
bool phase_lob_mid_spread_bps(
    const phase_lob_t *lob,
    double *out_mid,
    int32_t *out_spread_ticks,
    double *out_spread_bps
);


/* Zero-alloc O(1) top-of-book Stoikov microprice, imbalance [-1, +1], and skew vs mid (ticks).
 * microprice = (ask * bid_qty + bid * ask_qty) / (bid_qty + ask_qty)
 * imbalance  = (bid_qty - ask_qty) / (bid_qty + ask_qty)
 * skew_ticks = microprice - 0.5 * (bid + ask)
 * Returns false on NULL, empty bid/ask side, zero top volume, or crossed/locked book (ask <= bid). */
bool phase_lob_microprice_skew(
    const phase_lob_t *lob,
    double *out_microprice,
    double *out_imbalance,
    double *out_skew_ticks
);


/* O(occupied levels) top-N cumulative order-book imbalance (zero empty-tick scan).
 * Walks up to top_n occupied levels on bid_map (descending via clzll) and
 * ask_map (ascending via ctzll), returning:
 *   imbalance = (bid_sum - ask_sum) / (bid_sum + ask_sum) in [-1, +1].
 * Returns false on NULL, top_n == 0, or zero cumulative volume on both sides. */
bool phase_lob_depth_imbalance(
    const phase_lob_t *lob,
    uint32_t top_n,
    uint64_t *out_bid_sum,
    uint64_t *out_ask_sum,
    double *out_imbalance
);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_HFT_DB_H */
