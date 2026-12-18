#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

inline float clamp01(float x) noexcept {
    float a = x < 0.0f ? 0.0f : x;
    return a > 1.0f ? 1.0f : a;
}

} // namespace

int main() {
    constexpr std::size_t width = 1280;
    constexpr std::size_t height = 720;
    constexpr std::size_t total_px = width * height;
    constexpr std::size_t lut_len = 64;
    constexpr std::size_t frames = 20;

    std::vector<float> nx(total_px), ny(total_px), nz(total_px);
    std::vector<float> rough(total_px), metal(total_px), shadow(total_px);
    std::vector<std::size_t> mat_id(total_px);
    std::vector<float> out_rgb(total_px, 0.0f);

    std::array<float, 64> ambient_lut{}, diffuse_lut{}, spec_lut{};
    for (std::size_t m = 0; m < lut_len; ++m) {
        float mf = static_cast<float>(m) * 0.015625f;
        ambient_lut[m] = 0.04f + mf * 0.08f;
        diffuse_lut[m] = 0.25f + mf * 0.65f;
        spec_lut[m] = 0.50f + mf * 0.48f;
    }

    for (std::size_t i = 0; i < total_px; ++i) {
        std::size_t x = i % width;
        std::size_t y = i / width;
        float fx = (static_cast<float>(x) / static_cast<float>(width)) * 2.0f - 1.0f;
        float fy = (static_cast<float>(y) / static_cast<float>(height)) * 2.0f - 1.0f;
        float z2 = 1.0f - fx * fx * 0.35f - fy * fy * 0.35f;
        float fz = z2 > 0.05f ? z2 : 0.05f;
        float inv_len = 1.0f / (fx * fx + fy * fy + fz * fz + 0.0001f);
        nx[i] = fx * inv_len;
        ny[i] = fy * inv_len;
        nz[i] = fz * inv_len;
        rough[i] = 0.12f + static_cast<float>((x + y) & 31) * 0.025f;
        metal[i] = (((x ^ y) & 3) == 0) ? 0.85f : 0.10f;
        shadow[i] = (((x * 7 + y * 13) & 15) < 4) ? 0.0f : 1.0f;
        mat_id[i] = (x * 3 + y * 5) & 63;
    }

    int64_t total_chk = 0;
    for (std::size_t f = 0; f < frames; ++f) {
        float ff = static_cast<float>(f) * 0.04f;
        float lx = 0.577f - ff * 0.2f;
        float ly = 0.577f + ff * 0.1f;
        float lz = 0.577f;
        float hx = lx * 0.5f;
        float hy = ly * 0.5f;
        float hz = (lz + 1.0f) * 0.5f;

        for (std::size_t i = 0; i < total_px; ++i) {
            float nxi = nx[i], nyi = ny[i], nzi = nz[i];
            float ndotl = clamp01(nxi * lx + nyi * ly + nzi * lz);
            float ndoth = clamp01(nxi * hx + nyi * hy + nzi * hz);
            float rgh = rough[i];
            float met = metal[i];
            float shd = shadow[i];
            std::size_t mid = mat_id[i];

            float a2 = rgh * rgh;
            float denom = ndoth * ndoth * (a2 - 1.0f) + 1.0f;
            float spec_term = a2 / (denom * denom * 3.14159265f + 0.001f);

            float mat_gain;
            if (shd < 0.5f) {
                mat_gain = ambient_lut[mid & 63];
            } else if (met > 0.5f) {
                mat_gain = spec_lut[mid & 63];
            } else {
                mat_gain = diffuse_lut[mid & 63];
            }
            out_rgb[i] = mat_gain * (ndotl + spec_term * 0.35f) + 0.02f;
        }
        for (std::size_t p = 0; p < total_px; p += 997) {
            total_chk += static_cast<int64_t>(out_rgb[p] * 1000.0f);
        }
    }
    std::printf("%lld\n", static_cast<long long>(total_chk));
    return 0;
}
