// Phase v2.5B Flagship Demo 6B — Fair C++20 Reference Baseline for 4K Stencil + Histogram Pipeline
// Compiled with: clang++ -std=c++20 -O3 -mcpu=native -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror
#include <dispatch/dispatch.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

static constexpr size_t kW = 4096;
static constexpr size_t kH = 4096;
static constexpr size_t kN = kW * kH;

static inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static void eval_row_range(const double *__restrict img, double *__restrict row_scores, size_t y0, size_t y1) {
    for (size_t y = y0; y < y1; ++y) {
        const size_t r1 = y * kW;
        double b0 = 0.0, b1 = 0.0, b2 = 0.0, b3 = 0.0;
        for (size_t x = 0; x < kW; ++x) {
            double v = img[r1 + x];
            double av = v < 0.0 ? -v : v;
            if (av < 0.25) b0 += 1.0;
            else if (av < 0.5) b1 += 1.0;
            else if (av < 0.75) b2 += 1.0;
            else b3 += 1.0;
        }
        double hscore = b0 * 0.125 + b1 * 0.375 + b2 * 0.625 + b3 * 0.875;
        double sscore = 0.0;
        if (y >= 1 && y + 1 < kH) {
            const size_t r0 = (y - 1) * kW;
            const size_t r2 = (y + 1) * kW;
            double edge_energy = 0.0, bright_weighted = 0.0;
            for (size_t x = 1; x < kW - 1; ++x) {
                double p00 = img[r0 + x - 1], p01 = img[r0 + x], p02 = img[r0 + x + 1];
                double p10 = img[r1 + x - 1], p11 = img[r1 + x], p12 = img[r1 + x + 1];
                double p20 = img[r2 + x - 1], p21 = img[r2 + x], p22 = img[r2 + x + 1];
                double blur = (p00 + 2.0 * p01 + p02 + 2.0 * p10 + 4.0 * p11 + 2.0 * p12 + p20 + 2.0 * p21 + p22) * 0.0625;
                double gx = (p02 + 2.0 * p12 + p22) - (p00 + 2.0 * p10 + p20);
                double gy = (p20 + 2.0 * p21 + p22) - (p00 + 2.0 * p01 + p02);
                double agx = gx < 0.0 ? -gx : gx;
                double agy = gy < 0.0 ? -gy : gy;
                double out_px = blur + (agx + agy) * 0.125;
                edge_energy += out_px;
                if (out_px > 0.75) bright_weighted += out_px * 1.5;
            }
            sscore = edge_energy + bright_weighted;
        }
        row_scores[y] = sscore + hscore;
    }
}

int main() {
    std::vector<double> img(kN), row_scores(kH, 0.0);
    for (size_t i = 0; i < kN; ++i) {
        uint32_t m = mix32((uint32_t)i + 0x51a7u);
        img[i] = (double)((m >> 16) & 1023u) * (1.0 / 1024.0);
    }
    const double *imgp = img.data();
    double *rsp = row_scores.data();
    const int warmup = 2, reps = 7;
    std::vector<double> t1_v, tp_v;
    double tot_1t = 0.0, tot_par = 0.0;
    for (int r = -warmup; r < reps; ++r) {
        double t0 = now_ms();
        eval_row_range(imgp, rsp, 0, kH);
        double acc = 0.0;
        for (size_t y = 0; y < kH; ++y) acc += rsp[y];
        double t1 = now_ms();
        if (r >= 0) t1_v.push_back(t1 - t0);
        tot_1t = acc;
    }
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    constexpr size_t kT = 15;
    for (int r = -warmup; r < reps; ++r) {
        double t0 = now_ms();
        dispatch_apply(kT, q, ^(size_t t) {
            size_t y0 = kH * t / kT, y1 = kH * (t + 1) / kT;
            eval_row_range(imgp, rsp, y0, y1);
        });
        double acc = 0.0;
        for (size_t y = 0; y < kH; ++y) acc += rsp[y];
        double t1 = now_ms();
        if (r >= 0) tp_v.push_back(t1 - t0);
        tot_par = acc;
    }
    std::sort(t1_v.begin(), t1_v.end());
    std::sort(tp_v.begin(), tp_v.end());
    std::printf("CPP_1T_MS %.4f\nCPP_1T_TOTAL %.15g\nCPP_PAR_MS %.4f\nCPP_PAR_TOTAL %.15g\n",
                t1_v[t1_v.size() / 2], tot_1t, tp_v[tp_v.size() / 2], tot_par);
    return 0;
}
