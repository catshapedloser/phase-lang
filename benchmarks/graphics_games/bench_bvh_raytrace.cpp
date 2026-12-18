#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
    constexpr std::size_t w = 512;
    constexpr std::size_t h = 512;
    constexpr std::size_t nrays = w * h;
    constexpr std::size_t nboxes = 128;

    std::array<float, 128> min_x{}, min_y{}, min_z{};
    std::array<float, 128> max_x{}, max_y{}, max_z{};
    std::vector<int64_t> hit_depth(nrays, 0);

    for (std::size_t b = 0; b < nboxes; ++b) {
        float bx = (static_cast<float>(b & 7u) - 3.5f) * 2.2f;
        float by = (static_cast<float>((b >> 3u) & 3u) - 1.5f) * 2.2f;
        float bz = static_cast<float>((b >> 5u) & 3u) * 3.0f + 6.0f;
        min_x[b] = bx - 0.75f; min_y[b] = by - 0.75f; min_z[b] = bz - 0.75f;
        max_x[b] = bx + 0.75f; max_y[b] = by + 0.75f; max_z[b] = bz + 0.75f;
    }

    for (std::size_t py = 0; py < h; ++py) {
        float dy_base = (static_cast<float>(py) / 512.0f) * 2.0f - 1.0f;
        for (std::size_t px = 0; px < w; ++px) {
            float dx = (static_cast<float>(px) / 512.0f) * 2.0f - 1.0f;
            float dy = dy_base;
            float dz = 1.5f;

            float inv_x = (dx > -0.0001f && dx < 0.0001f) ? 10000.0f : (1.0f / dx);
            float inv_y = (dy > -0.0001f && dy < 0.0001f) ? 10000.0f : (1.0f / dy);
            float inv_z = 1.0f / dz;

            float best_t = 1000.0f;
            int64_t hits = 0;

            for (std::size_t b = 0; b < nboxes; ++b) {
                float tx1 = min_x[b] * inv_x;
                float tx2 = max_x[b] * inv_x;
                float txmin = tx1 < tx2 ? tx1 : tx2;
                float txmax = tx1 > tx2 ? tx1 : tx2;

                float ty1 = min_y[b] * inv_y;
                float ty2 = max_y[b] * inv_y;
                float tymin = ty1 < ty2 ? ty1 : ty2;
                float tymax = ty1 > ty2 ? ty1 : ty2;

                float tz1 = min_z[b] * inv_z;
                float tz2 = max_z[b] * inv_z;
                float tzmin = tz1 < tz2 ? tz1 : tz2;
                float tzmax = tz1 > tz2 ? tz1 : tz2;

                float t0 = txmin > tymin ? txmin : tymin;
                float t_enter = t0 > tzmin ? t0 : tzmin;
                float t1 = txmax < tymax ? txmax : tymax;
                float t_exit = t1 < tzmax ? t1 : tzmax;

                if (t_exit >= t_enter && t_exit > 0.0f && t_enter < best_t) {
                    best_t = t_enter > 0.0f ? t_enter : t_exit;
                    hits += 1;
                }
            }
            hit_depth[py * w + px] = hits * 1000 + static_cast<int64_t>(best_t * 10.0f);
        }
    }

    int64_t chk = 0;
    for (int64_t v : hit_depth) {
        chk += v;
    }
    std::printf("%lld\n", static_cast<long long>(chk));
    return 0;
}
