#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    const size_t sx = 256, sy = 64, sz = 256;
    const size_t total = sx * sy * sz;
    uint8_t * restrict blocks = (uint8_t *)malloc(total);
    if (!blocks) return 1;

    for (size_t z = 0; z < sz; ++z) {
        for (size_t x = 0; x < sx; ++x) {
            int64_t h1 = (((int64_t)x * 7 + (int64_t)z * 13) % 19) - 9;
            int64_t h2 = ((((int64_t)x ^ (int64_t)z) * 3) % 11) - 5;
            int64_t surface = 32 + (h1 + h2) / 2;
            for (size_t y = 0; y < sy; ++y) {
                int64_t yi = (int64_t)y;
                size_t idx = (z * sy + y) * sx + x;
                uint8_t b = 0;
                if (yi == 0) b = 1;
                else if (yi < surface - 3) {
                    int64_t cave = ((int64_t)x * 31 + yi * 17 + (int64_t)z * 43) % 29;
                    b = (cave < 4 && yi > 4) ? 0 : 2;
                } else if (yi < surface) b = 3;
                else if (yi == surface) b = 4;
                else if (yi <= 30) b = 5;
                blocks[idx] = b;
            }
        }
    }

    int64_t total_score = 0;
    for (size_t z = 1; z + 1 < sz; ++z) {
        for (size_t y = 1; y + 1 < sy; ++y) {
            for (size_t x = 1; x + 1 < sx; ++x) {
                size_t idx = (z * sy + y) * sx + x;
                uint8_t b = blocks[idx];
                if (b != 0 && b != 5) {
                    int64_t vis = 0;
                    if (blocks[idx - 1] == 0 || blocks[idx - 1] == 5) vis++;
                    if (blocks[idx + 1] == 0 || blocks[idx + 1] == 5) vis++;
                    if (blocks[idx - sx] == 0 || blocks[idx - sx] == 5) vis++;
                    if (blocks[idx + sx] == 0 || blocks[idx + sx] == 5) vis++;
                    if (blocks[idx - sx * sy] == 0 || blocks[idx - sx * sy] == 5) vis++;
                    if (blocks[idx + sx * sy] == 0 || blocks[idx + sx * sy] == 5) vis++;
                    if (vis > 0) total_score += vis * ((int64_t)b + 1);
                }
            }
        }
    }
    printf("%lld\n", (long long)total_score);
    free(blocks);
    return 0;
}
