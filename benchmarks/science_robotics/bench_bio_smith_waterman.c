#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define N_PAIRS 2048
#define SEQ_LEN 128
#define ROW_LEN 129
#define DP_STRIDE 258

static int64_t align_pair(const uint8_t *q, const uint8_t *r, int64_t *dp) {
    for (int j = 0; j < ROW_LEN; j++) {
        dp[j] = 0;
        dp[ROW_LEN + j] = 0;
    }

    int64_t best = 0;
    for (int i = 0; i < SEQ_LEN; i++) {
        uint8_t qb = q[i];
        int prev_base = (i & 1) == 0 ? 0 : ROW_LEN;
        int curr_base = (i & 1) == 0 ? ROW_LEN : 0;
        dp[curr_base] = 0;
        int64_t left = 0;

        for (int j = 0; j < SEQ_LEN; j++) {
            int64_t sub = (qb == r[j]) ? 2 : -1;
            int64_t diag = dp[prev_base + j] + sub;
            int64_t up = dp[prev_base + j + 1] - 2;
            int64_t lf = left - 2;

            int64_t val = 0;
            if (diag > val) val = diag;
            if (up > val) val = up;
            if (lf > val) val = lf;

            dp[curr_base + j + 1] = val;
            left = val;
            if (val > best) best = val;
        }
    }
    return best;
}

int main(void) {
    const size_t total_bases = (size_t)N_PAIRS * (size_t)SEQ_LEN;
    const size_t dp_total = (size_t)N_PAIRS * (size_t)DP_STRIDE;

    uint8_t *queries = (uint8_t *)malloc(total_bases * sizeof(uint8_t));
    uint8_t *refs = (uint8_t *)malloc(total_bases * sizeof(uint8_t));
    int64_t *dp_buf = (int64_t *)malloc(dp_total * sizeof(int64_t));
    int64_t *best_scores = (int64_t *)malloc((size_t)N_PAIRS * sizeof(int64_t));

    if (!queries || !refs || !dp_buf || !best_scores) {
        free(queries);
        free(refs);
        free(dp_buf);
        free(best_scores);
        return 1;
    }

    int64_t s = 305419896LL;
    for (size_t i = 0; i < total_bases; i++) {
        s = (s * 1664525LL + 1013904223LL) % 4294967296LL;
        queries[i] = (uint8_t)((s >> 24) & 3);
    }
    for (size_t i = 0; i < total_bases; i++) {
        s = (s * 1664525LL + 1013904223LL) % 4294967296LL;
        refs[i] = (uint8_t)((s >> 24) & 3);
    }

    for (int p = 0; p < N_PAIRS; p++) {
        size_t seq_base = (size_t)p * (size_t)SEQ_LEN;
        size_t dp_base = (size_t)p * (size_t)DP_STRIDE;
        best_scores[p] = align_pair(queries + seq_base, refs + seq_base, dp_buf + dp_base);
    }

    int64_t checksum = 0;
    for (int p = 0; p < N_PAIRS; p++) {
        checksum += best_scores[p] * (int64_t)(p + 1);
    }

    printf("%lld\n", (long long)checksum);

    free(queries);
    free(refs);
    free(dp_buf);
    free(best_scores);
    return 0;
}
