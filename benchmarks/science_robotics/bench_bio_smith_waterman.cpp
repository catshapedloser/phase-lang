#include <cstdint>
#include <iostream>
#include <vector>

namespace {

constexpr int kNPairs = 2048;
constexpr int kSeqLen = 128;
constexpr int kRowLen = 129;
constexpr int kDpStride = 258;

int64_t align_pair(const uint8_t* q, const uint8_t* r, int64_t* dp) {
    for (int j = 0; j < kRowLen; ++j) {
        dp[j] = 0;
        dp[kRowLen + j] = 0;
    }

    int64_t best = 0;
    for (int i = 0; i < kSeqLen; ++i) {
        const uint8_t qb = q[i];
        const int prev_base = (i & 1) == 0 ? 0 : kRowLen;
        const int curr_base = (i & 1) == 0 ? kRowLen : 0;
        dp[curr_base] = 0;
        int64_t left = 0;

        for (int j = 0; j < kSeqLen; ++j) {
            const int64_t sub = (qb == r[j]) ? 2 : -1;
            const int64_t diag = dp[prev_base + j] + sub;
            const int64_t up = dp[prev_base + j + 1] - 2;
            const int64_t lf = left - 2;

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

}  // namespace

int main() {
    const size_t total_bases = static_cast<size_t>(kNPairs) * static_cast<size_t>(kSeqLen);
    const size_t dp_total = static_cast<size_t>(kNPairs) * static_cast<size_t>(kDpStride);

    std::vector<uint8_t> queries(total_bases);
    std::vector<uint8_t> refs(total_bases);
    std::vector<int64_t> dp_buf(dp_total);
    std::vector<int64_t> best_scores(kNPairs);

    int64_t s = 305419896LL;
    for (size_t i = 0; i < total_bases; ++i) {
        s = (s * 1664525LL + 1013904223LL) % 4294967296LL;
        queries[i] = static_cast<uint8_t>((s >> 24) & 3);
    }
    for (size_t i = 0; i < total_bases; ++i) {
        s = (s * 1664525LL + 1013904223LL) % 4294967296LL;
        refs[i] = static_cast<uint8_t>((s >> 24) & 3);
    }

    for (int p = 0; p < kNPairs; ++p) {
        const size_t seq_base = static_cast<size_t>(p) * static_cast<size_t>(kSeqLen);
        const size_t dp_base = static_cast<size_t>(p) * static_cast<size_t>(kDpStride);
        best_scores[p] = align_pair(queries.data() + seq_base, refs.data() + seq_base, dp_buf.data() + dp_base);
    }

    int64_t checksum = 0;
    for (int p = 0; p < kNPairs; ++p) {
        checksum += best_scores[p] * static_cast<int64_t>(p + 1);
    }

    std::cout << checksum << '\n';
    return 0;
}
