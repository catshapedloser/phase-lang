#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

static int64_t scan_http_tokens(const uint8_t *buf, size_t n) {
    uint64_t hash = 14695981039346656037ULL;
    int64_t tokens = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t b = buf[i];
        hash = (hash ^ (uint64_t)b) * 1099511628211ULL;
        if (b == 10 || b == 32 || b == 58) tokens++;
    }
    return (int64_t)(hash & 0x7FFFFFFFULL) + tokens;
}

int main(void) {
    size_t n = 32000000;
    uint8_t *buf = malloc(n);
    for (size_t i = 0; i < n; i++) {
        size_t m = i % 16;
        buf[i] = (m == 0) ? 10 : (m == 5) ? 58 : (m == 9) ? 32 : (uint8_t)(65 + (i % 26));
    }
    printf("%lld\n", (long long)scan_http_tokens(buf, n));
    free(buf);
    return 0;
}
