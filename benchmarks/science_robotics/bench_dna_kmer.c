#include <stdint.h>
#include <stdio.h>

int main(void) {
    const size_t chunks = 64, chunk_len = 524288;
    int64_t total_chk = 0;

    for (size_t c = 0; c < chunks; ++c) {
        uint64_t state = ((uint64_t)c + 1ULL) * 6364136223846793005ULL + 1442695040888963407ULL;
        uint64_t kmer = 0, prev = 0, prev2 = 0;
        int64_t gc_cnt = 0, cpg_cnt = 0, atg_cnt = 0, kmer_sig = 0;

        for (size_t i = 0; i < chunk_len; ++i) {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            uint64_t base = (state >> 62) & 3ULL;

            kmer = ((kmer << 2) | base) & 16777215ULL;
            if (base == 1 || base == 2) gc_cnt++;
            if (prev == 1 && base == 2) cpg_cnt++;
            if (prev2 == 0 && prev == 3 && base == 2) atg_cnt++;
            if (i >= 11 && (kmer & 63ULL) == 0) kmer_sig += (int64_t)(kmer & 4095ULL);

            prev2 = prev;
            prev = base;
        }
        total_chk += gc_cnt + cpg_cnt * 3 + atg_cnt * 7 + (kmer_sig & 65535);
    }
    printf("%lld\n", (long long)total_chk);
    return 0;
}
