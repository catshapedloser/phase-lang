#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int64_t scan_json_csv_structural(const uint8_t *buf, size_t n) {
    int64_t in_str = 0;
    int64_t escaped = 0;
    int64_t structural_count = 0;
    int64_t line_count = 0;
    int64_t quote_count = 0;
    uint64_t hash = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        uint8_t b = buf[i];
        if (in_str != 0) {
            if (escaped != 0) {
                escaped = 0;
            } else if (b == 92) {
                escaped = 1;
            } else if (b == 34) {
                in_str = 0;
                quote_count += 1;
                hash = (hash ^ ((uint64_t)i & 0xFFULL)) * 1099511628211ULL;
            }
        } else {
            if (b == 34) {
                in_str = 1;
                quote_count += 1;
            } else if (b == 123 || b == 125 || b == 91 || b == 93 || b == 58 || b == 44) {
                structural_count += 1;
                hash = (hash ^ (uint64_t)b) * 1099511628211ULL;
            } else if (b == 10) {
                line_count += 1;
                structural_count += 1;
                hash = (hash ^ 10ULL) * 1099511628211ULL;
            }
        }
    }
    return (int64_t)(hash & 0x3FFFFFFFULL) + structural_count + quote_count + line_count;
}

int main(void) {
    const size_t n = 33554432u;
    uint8_t *buf = (uint8_t *)malloc(n);
    if (!buf) return 1;
    for (size_t i = 0; i < n; ++i) {
        size_t m = i & 63u;
        uint8_t v;
        if (m == 0) v = 123;
        else if (m == 1) v = 34;
        else if (m == 2) v = 105;
        else if (m == 3) v = 100;
        else if (m == 4) v = 34;
        else if (m == 5) v = 58;
        else if (m == 10) v = 44;
        else if (m == 11) v = 34;
        else if (m == 12) v = 107;
        else if (m == 13) v = 34;
        else if (m == 14) v = 58;
        else if (m == 15) v = 34;
        else if (m == 19) v = 92;
        else if (m == 20) v = 34;
        else if (m == 23) v = 34;
        else if (m == 24) v = 44;
        else if (m == 25) v = 34;
        else if (m == 29) v = 34;
        else if (m == 30) v = 58;
        else if (m == 31) v = 34;
        else if (m == 33) v = 44;
        else if (m == 35) v = 44;
        else if (m == 37) v = 34;
        else if (m == 38) v = 44;
        else if (m == 45) v = 91;
        else if (m == 47) v = 44;
        else if (m == 49) v = 44;
        else if (m == 51) v = 93;
        else if (m == 52) v = 44;
        else if (m == 56) v = 58;
        else if (m == 62) v = 125;
        else if (m == 63) v = 10;
        else v = (uint8_t)(97u + (m % 26u));
        buf[i] = v;
    }
    int64_t out = scan_json_csv_structural(buf, n);
    printf("%lld\n", (long long)out);
    free(buf);
    return 0;
}
