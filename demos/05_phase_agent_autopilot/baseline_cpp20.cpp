// Fair C++20 (-O3 -mcpu=native) Baseline for Phase v2 Flagship Demo 5
// Implements the EXACT same SoA ParticleSwarm + 8-substep symplectic physics + 2-layer MLP
// scoring workload (N = 131,072 particles, 192 frames) in BOTH standard single-threaded C++20
// and multi-core Apple GCD C++20 (standard IEEE-754 float semantics).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <dispatch/dispatch.h>
#include <vector>

struct ParticleSwarmSoA {
    std::vector<float> px, py, pz, vx, vy, vz, mass, score;
    std::vector<uint64_t> entity_id, faction;
    explicit ParticleSwarmSoA(size_t n)
        : px(n), py(n), pz(n), vx(n), vy(n), vz(n), mass(n), score(n), entity_id(n), faction(n) {}
};

static void init_swarm(ParticleSwarmSoA& s, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float fi = static_cast<float>(i % 256u);
        s.px[i] = (fi - 128.0f) * 0.03125f;
        s.py[i] = (fi * 0.5f + 8.0f) * 0.0625f;
        s.pz[i] = static_cast<float>(256u - (i % 256u)) * 0.03125f;
        s.vx[i] = 0.25f;
        s.vy[i] = -0.125f;
        s.vz[i] = 0.1875f;
        s.mass[i] = 1.0f + fi * 0.00390625f;
        s.score[i] = 0.0f;
        s.entity_id[i] = i;
        s.faction[i] = i & 3u;
    }
}

static inline void step_range(
    ParticleSwarmSoA& s, const float* __restrict w, float dt, float damping, size_t lo, size_t hi
) {
    const float sub_dt = dt * 0.125f;
    float* __restrict px = s.px.data();
    float* __restrict py = s.py.data();
    float* __restrict pz = s.pz.data();
    float* __restrict vx = s.vx.data();
    float* __restrict vy = s.vy.data();
    float* __restrict vz = s.vz.data();
    const float* __restrict mass = s.mass.data();
    float* __restrict score = s.score.data();
    for (size_t i = lo; i < hi; ++i) {
        float x = px[i], y = py[i], z = pz[i];
        float cvx = vx[i], cvy = vy[i], cvz = vz[i];
        float m_i = mass[i];
        float inv_m = 1.0f / m_i;
        for (int sub = 0; sub < 8; ++sub) {
            float r2 = x * x + y * y + z * z + 0.35f;
            float inv_r = 1.0f / (r2 * 0.5f + 1.0f);
            float inv_r2 = inv_r * inv_r;
            float fx = -0.22f * x * inv_r2 - 0.035f * cvx;
            float fy = -0.22f * y * inv_r2 - 9.81f * m_i * 0.008f - 0.035f * cvy;
            float fz = -0.22f * z * inv_r2 - 0.035f * cvz;
            cvx = (cvx + fx * inv_m * sub_dt) * damping;
            cvy = (cvy + fy * inv_m * sub_dt) * damping;
            cvz = (cvz + fz * inv_m * sub_dt) * damping;
            x += cvx * sub_dt;
            y += cvy * sub_dt;
            z += cvz * sub_dt;
        }
        vx[i] = cvx; vy[i] = cvy; vz[i] = cvz;
        px[i] = x;   py[i] = y;   pz[i] = z;
        float h0 = w[0] * x + w[1] * y + w[2] * cvx + w[3] * cvy + w[12];
        float h1 = w[4] * y + w[5] * z + w[6] * cvy + w[7] * cvz + w[13];
        float h2 = w[8] * x + w[9] * z + w[10] * cvx + w[11] * cvz + w[14];
        float a0 = h0 > 0.0f ? h0 : 0.0f;
        float a1 = h1 > 0.0f ? h1 : 0.0f;
        float a2 = h2 > 0.0f ? h2 : 0.0f;
        float l2 = a0 * 0.45f + a1 * 0.35f + a2 * 0.20f + w[15];
        score[i] = l2 / (1.0f + l2 * l2 * 0.05f);
    }
}

static double run_workload(bool parallel) {
    constexpr size_t N = 131072;
    ParticleSwarmSoA s(N);
    init_swarm(s, N);
    const float w[16] = {
        0.25f, -0.125f, 0.5f, 0.125f,
        -0.25f, 0.375f, -0.125f, 0.625f,
        0.125f, -0.375f, 0.25f, -0.125f,
        0.05f, 0.1f, -0.05f, 0.025f
    };
    double checksum = 0.0;
    const size_t chunks = 16;
    const size_t per = N / chunks;
    std::vector<double> partials(chunks, 0.0);
    ParticleSwarmSoA* sp = &s;
    const float* wp = w;
    double* pp = partials.data();
    for (int f = 0; f < 192; ++f) {
        float dt = 0.016f + static_cast<float>(f % 4) * 0.0005f;
        if (!parallel) {
            step_range(s, w, dt, 0.995f, 0, N);
            for (size_t i = 0; i < N; ++i) checksum += static_cast<double>(s.score[i]);
        } else {
            dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
                size_t lo = c * per;
                size_t hi = lo + per;
                step_range(*sp, wp, dt, 0.995f, lo, hi);
                double acc = 0.0;
                for (size_t i = lo; i < hi; ++i) acc += static_cast<double>(sp->score[i]);
                pp[c] = acc;
            });
            for (double p : partials) checksum += p;
        }
    }
    return checksum;
}

int main() {
    std::vector<double> st_ms, mt_ms;
    double chk_st = 0.0, chk_mt = 0.0;
    for (int r = 0; r < 5; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        chk_st = run_workload(false);
        auto t1 = std::chrono::steady_clock::now();
        st_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

        auto t2 = std::chrono::steady_clock::now();
        chk_mt = run_workload(true);
        auto t3 = std::chrono::steady_clock::now();
        mt_ms.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
    }
    std::sort(st_ms.begin(), st_ms.end());
    std::sort(mt_ms.begin(), mt_ms.end());
    std::printf("cpp20_1t_median_ms=%.4f\n", st_ms[2]);
    std::printf("cpp20_gcd_median_ms=%.4f\n", mt_ms[2]);
    std::printf("cpp20_1t_checksum=%.10f\n", chk_st);
    std::printf("cpp20_gcd_checksum=%.10f\n", chk_mt);
    return 0;
}
