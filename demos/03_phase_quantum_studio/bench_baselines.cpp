// Fair C++20 -O3 -mcpu=native + Apple GCD baselines for Flagship Demo 3 (Apple M5 Pro)
//   1. d=23 (1,057Q, 528 stabilizers) Column-Major Bitpacked Clifford Stabilizer Tableau
//   2. N=20 (2^20 amps, 4 layers) 16-Chunk GCD Fused-1Q VQE Statevector (unhoisted & manually hoisted CDF)
//
// Compile:
//   clang++ -std=c++20 -O3 -mcpu=native bench_baselines.cpp -o /tmp/demo3_bench_baselines

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <mach/mach_time.h>
#include <vector>

static uint64_t now_ns() {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (mach_absolute_time() * tb.numer) / tb.denom;
}

static inline uint64_t splitmix64(uint64_t &state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// ============================================================================
// Baseline 1: Column-Major Bitpacked Clifford Tableau (d=23, 1,057 qubits)
// ============================================================================
struct CppCliffordTableau {
    uint32_t n;
    uint32_t words;
    std::vector<uint64_t> x;
    std::vector<uint64_t> z;
    std::vector<uint64_t> r;

    explicit CppCliffordTableau(uint32_t nq)
        : n(nq), words((2 * nq + 63) / 64), x(nq * words, 0), z(nq * words, 0), r(words, 0) {
        for (uint32_t i = 0; i < n; ++i) {
            x[i * words + (i >> 6)] |= (1ULL << (i & 63));
            uint32_t sr = n + i;
            z[i * words + (sr >> 6)] |= (1ULL << (sr & 63));
        }
    }

    inline void h(uint32_t q) {
        uint64_t *xq = &x[q * words];
        uint64_t *zq = &z[q * words];
        for (uint32_t w = 0; w < words; ++w) {
            uint64_t xv = xq[w], zv = zq[w];
            r[w] ^= xv & zv;
            xq[w] = zv;
            zq[w] = xv;
        }
    }

    inline void x_gate(uint32_t q) {
        const uint64_t *zq = &z[q * words];
        for (uint32_t w = 0; w < words; ++w) r[w] ^= zq[w];
    }

    inline void z_gate(uint32_t q) {
        const uint64_t *xq = &x[q * words];
        for (uint32_t w = 0; w < words; ++w) r[w] ^= xq[w];
    }

    inline void cnot(uint32_t c, uint32_t t) {
        const uint64_t *xc = &x[c * words];
        uint64_t *zc = &z[c * words];
        uint64_t *xt = &x[t * words];
        const uint64_t *zt = &z[t * words];
        for (uint32_t w = 0; w < words; ++w) {
            uint64_t xcv = xc[w], zcv = zc[w], xtv = xt[w], ztv = zt[w];
            r[w] ^= xcv & ztv & (xtv ^ zcv ^ ~0ULL);
            xt[w] = xtv ^ xcv;
            zc[w] = zcv ^ ztv;
        }
    }

    inline bool get_bit(const uint64_t *col, uint32_t row) const {
        return ((col[row >> 6] >> (row & 63)) & 1ULL) != 0;
    }

    inline void set_bit(uint64_t *col, uint32_t row, bool v) {
        uint64_t m = 1ULL << (row & 63);
        if (v) col[row >> 6] |= m; else col[row >> 6] &= ~m;
    }

    void rowmult_broadcast(uint32_t p, const uint64_t *mask_words) {
        bool rp = get_bit(r.data(), p);
        std::vector<uint64_t> acc1(words, 0), acc2(words, 0);
        for (uint32_t q = 0; q < n; ++q) {
            uint64_t *xq = &x[q * words];
            uint64_t *zq = &z[q * words];
            bool xp = get_bit(xq, p);
            bool zp = get_bit(zq, p);
            if (!xp && !zp) continue;
            uint64_t xp_m = xp ? ~0ULL : 0ULL;
            uint64_t zp_m = zp ? ~0ULL : 0ULL;
            for (uint32_t w = 0; w < words; ++w) {
                uint64_t m = mask_words[w];
                if (!m) continue;
                uint64_t xh = xq[w], zh = zq[w];
                // Pauli phase contribution mod 4: +1 or -1 encoded in (b1, b0)
                uint64_t pos = (xp_m & zp_m & (~xh & zh)) | (xp_m & ~zp_m & (xh & zh)) | (~xp_m & zp_m & (xh & ~zh));
                uint64_t neg = (xp_m & zp_m & (xh & ~zh)) | (xp_m & ~zp_m & (~xh & zh)) | (~xp_m & zp_m & (xh & zh));
                uint64_t add0 = (pos | neg) & m;
                uint64_t add1 = neg & m;
                uint64_t c0 = acc1[w] & add0;
                acc1[w] ^= add0;
                acc2[w] ^= add1 ^ c0;
                xq[w] = xh ^ (xp_m & m);
                zq[w] = zh ^ (zp_m & m);
            }
        }
        uint64_t rp_m = rp ? ~0ULL : 0ULL;
        for (uint32_t w = 0; w < words; ++w) {
            uint64_t m = mask_words[w];
            if (!m) continue;
            r[w] ^= (acc2[w] ^ (rp_m & m)) & m;
        }
    }

    bool measure_z(uint32_t a, uint64_t &rng) {
        const uint64_t *xa = &x[a * words];
        uint32_t p = UINT32_MAX;
        uint32_t w0 = n >> 6, b0 = n & 63;
        for (uint32_t w = w0; w < words; ++w) {
            uint64_t word = xa[w];
            if (w == w0 && b0 > 0) word &= ~((1ULL << b0) - 1ULL);
            if (word) {
                uint32_t cand = (w << 6) + (uint32_t)__builtin_ctzll(word);
                if (cand < 2 * n) { p = cand; break; }
            }
        }
        if (p != UINT32_MAX) {
            std::vector<uint64_t> mask(words, 0);
            for (uint32_t w = 0; w < words; ++w) mask[w] = xa[w];
            mask[p >> 6] &= ~(1ULL << (p & 63));
            if (2 * n < words * 64) {
                uint32_t rem = (2 * n) & 63;
                if (rem) mask[words - 1] &= (1ULL << rem) - 1ULL;
            }
            rowmult_broadcast(p, mask.data());
            uint32_t dp = p - n;
            for (uint32_t q = 0; q < n; ++q) {
                set_bit(&x[q * words], dp, get_bit(&x[q * words], p));
                set_bit(&z[q * words], dp, get_bit(&z[q * words], p));
                set_bit(&x[q * words], p, false);
                set_bit(&z[q * words], p, q == a);
            }
            set_bit(r.data(), dp, get_bit(r.data(), p));
            bool outcome = (splitmix64(rng) & 1ULL) != 0;
            set_bit(r.data(), p, outcome);
            return outcome;
        } else {
            // Deterministic outcome via scratch product over destabilizers with x[a][i] == 1
            std::vector<uint32_t> active;
            for (uint32_t w = 0; w < ((n + 63) >> 6); ++w) {
                uint64_t word = xa[w];
                if ((w + 1) * 64 > n) {
                    uint32_t rem = n - w * 64;
                    if (rem < 64) word &= (1ULL << rem) - 1ULL;
                }
                while (word) {
                    uint32_t tz = (uint32_t)__builtin_ctzll(word);
                    active.push_back((w << 6) + tz);
                    word &= word - 1;
                }
            }
            if (active.empty()) return false;
            std::vector<uint8_t> sx(n, 0), sz(n, 0);
            int32_t phase_mod4 = 0;
            for (uint32_t i : active) {
                uint32_t s = n + i;
                if (get_bit(r.data(), s)) phase_mod4 += 2;
                for (uint32_t q = 0; q < n; ++q) {
                    bool x1 = get_bit(&x[q * words], s);
                    bool z1 = get_bit(&z[q * words], s);
                    if (!x1 && !z1) continue;
                    int x2 = sx[q], z2 = sz[q];
                    if (x1 && z1) phase_mod4 += z2 - x2;
                    else if (x1) phase_mod4 += z2 * (2 * x2 - 1);
                    else phase_mod4 += x2 * (1 - 2 * z2);
                    sx[q] ^= (uint8_t)x1;
                    sz[q] ^= (uint8_t)z1;
                }
            }
            return ((phase_mod4 & 3) == 2);
        }
    }

    inline void reset_z(uint32_t a, uint64_t &rng) {
        if (measure_z(a, rng)) x_gate(a);
    }
};

static int64_t run_cpp_surface_code_d23_cycles(int cycles) {
    CppCliffordTableau tab(1057);
    uint64_t rng = 0x123456789abcdef0ULL;
    int64_t ones = 0;
    for (int cyc = 0; cyc < cycles; ++cyc) {
        if (cyc & 1) {
            tab.x_gate(11 * 23 + 11);
            tab.z_gate(11 * 23 + 13);
        }
        for (uint32_t r = 0; r < 22; ++r) {
            for (uint32_t c = 0; c < 22; ++c) {
                uint32_t anc = 529 + r * 22 + c;
                uint32_t d0 = r * 23 + c, d1 = d0 + 1, d2 = d0 + 23, d3 = d2 + 1;
                if (((r + c) & 1u) == 0u) {
                    tab.cnot(d0, anc); tab.cnot(d1, anc); tab.cnot(d2, anc); tab.cnot(d3, anc);
                    if (tab.measure_z(anc, rng)) { ones++; tab.x_gate(anc); }
                } else {
                    tab.h(anc);
                    tab.cnot(anc, d0); tab.cnot(anc, d1); tab.cnot(anc, d2); tab.cnot(anc, d3);
                    tab.h(anc);
                    if (tab.measure_z(anc, rng)) { ones++; tab.x_gate(anc); }
                }
            }
        }
        for (uint32_t b = 0; b < 11; ++b) {
            uint32_t ct = b * 2 + 1, at = 1013 + b * 2;
            tab.cnot(ct, at); tab.cnot(ct + 1, at);
            if (tab.measure_z(at, rng)) { ones++; tab.x_gate(at); }

            uint32_t cb = b * 2, ab = 1013 + b * 2 + 1;
            tab.cnot(22 * 23 + cb, ab); tab.cnot(22 * 23 + cb + 1, ab);
            if (tab.measure_z(ab, rng)) { ones++; tab.x_gate(ab); }

            uint32_t rl = b * 2, al = 1035 + b * 2;
            tab.h(al); tab.cnot(al, rl * 23); tab.cnot(al, (rl + 1) * 23); tab.h(al);
            if (tab.measure_z(al, rng)) { ones++; tab.x_gate(al); }

            uint32_t rr = b * 2 + 1, ar = 1035 + b * 2 + 1;
            tab.h(ar); tab.cnot(ar, rr * 23 + 22); tab.cnot(ar, (rr + 1) * 23 + 22); tab.h(ar);
            if (tab.measure_z(ar, rng)) { ones++; tab.x_gate(ar); }
        }
    }
    return ones;
}

// ============================================================================
// Baseline 2: N=20 4-Layer VQE 16-Chunk GCD Fused-1Q Statevector (C++20 -O3)
// ============================================================================
struct C64 { double re, im; };
struct Mat2 { C64 u00, u01, u10, u11; };

static inline C64 cmul(C64 a, C64 b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
static inline C64 cadd(C64 a, C64 b) { return {a.re + b.re, a.im + b.im}; }

static Mat2 m_mul(Mat2 a, Mat2 b) {
    return {
        cadd(cmul(a.u00, b.u00), cmul(a.u01, b.u10)),
        cadd(cmul(a.u00, b.u01), cmul(a.u01, b.u11)),
        cadd(cmul(a.u10, b.u00), cmul(a.u11, b.u10)),
        cadd(cmul(a.u10, b.u01), cmul(a.u11, b.u11))
    };
}
static Mat2 fuse_layer_u2(double ty, double tz, double tx, bool prepend_h) {
    double sy = std::sin(0.5 * ty), cy = std::cos(0.5 * ty);
    Mat2 m = {{cy, 0}, {-sy, 0}, {sy, 0}, {cy, 0}};
    if (prepend_h) {
        double s = 0.70710678118654752440;
        Mat2 mh = {{s, 0}, {s, 0}, {s, 0}, {-s, 0}};
        m = m_mul(m, mh);
    }
    double sz = std::sin(0.5 * tz), cz = std::cos(0.5 * tz);
    Mat2 mz = {{cz, -sz}, {0, 0}, {0, 0}, {cz, sz}};
    double sx = std::sin(0.5 * tx), cx = std::cos(0.5 * tx);
    Mat2 mx = {{cx, 0}, {0, -sx}, {0, -sx}, {cx, 0}};
    return m_mul(mx, m_mul(mz, m));
}

static void cpp_vqe_20q_prep_gcd(double *psi, double t0, double t1) {
    constexpr uint32_t N = 20;
    constexpr size_t M = 1ULL << N;
    std::memset(psi, 0, M * 2 * sizeof(double));
    psi[0] = 1.0;

    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    for (int l = 0; l < 4; ++l) {
        double sc = (l < 3) ? (0.25 / double(l + 1)) : 1.0;
        for (uint32_t qb = 0; qb < N; ++qb) {
            double ty = (l < 3) ? (t1 * sc) : t0;
            double tz = (l < 3) ? (0.2 * t1 * sc) : (0.1 * t1);
            double tx = (l < 3) ? (0.1 * t1 * sc) : (0.05 * t1);
            Mat2 u = fuse_layer_u2(ty, tz, tx, l == 0);
            size_t step = 1ULL << qb;
            size_t pairs = M >> 1;
            constexpr size_t CHUNKS = 16;
            dispatch_apply(CHUNKS, q, ^(size_t cid) {
                size_t p0 = (pairs * cid) / CHUNKS;
                size_t p1 = (pairs * (cid + 1)) / CHUNKS;
                for (size_t p = p0; p < p1; ++p) {
                    size_t lo = p & (step - 1);
                    size_t hi = (p - lo) << 1;
                    size_t i0 = hi | lo;
                    size_t i1 = i0 | step;
                    double r0 = psi[2 * i0], m0 = psi[2 * i0 + 1];
                    double r1 = psi[2 * i1], m1 = psi[2 * i1 + 1];
                    psi[2 * i0]     = (u.u00.re * r0 - u.u00.im * m0) + (u.u01.re * r1 - u.u01.im * m1);
                    psi[2 * i0 + 1] = (u.u00.re * m0 + u.u00.im * r0) + (u.u01.re * m1 + u.u01.im * r1);
                    psi[2 * i1]     = (u.u10.re * r0 - u.u10.im * m0) + (u.u11.re * r1 - u.u11.im * m1);
                    psi[2 * i1 + 1] = (u.u10.re * m0 + u.u10.im * r0) + (u.u11.re * m1 + u.u11.im * r1);
                }
            });
        }
        for (uint32_t c = 0; c < N - 1; ++c) {
            uint32_t t = c + 1;
            size_t cmask = 1ULL << c;
            size_t tmask = 1ULL << t;
            constexpr size_t CHUNKS = 16;
            dispatch_apply(CHUNKS, q, ^(size_t cid) {
                size_t s0 = (M * cid) / CHUNKS;
                size_t s1 = (M * (cid + 1)) / CHUNKS;
                for (size_t i = s0; i < s1; ++i) {
                    if ((i & cmask) && !(i & tmask)) {
                        size_t j = i | tmask;
                        std::swap(psi[2 * i], psi[2 * j]);
                        std::swap(psi[2 * i + 1], psi[2 * j + 1]);
                    }
                }
            });
        }
    }
}

static inline double energy_20q(uint64_t shot) {
    double e = 0.0;
    for (uint32_t q = 0; q < 20; ++q) {
        double zq = ((shot >> q) & 1ULL) ? -1.0 : 1.0;
        e += ((q & 1u) == 0u ? 0.5 : -0.5) * zq;
        if (q < 19) {
            double zn = ((shot >> (q + 1)) & 1ULL) ? -1.0 : 1.0;
            e += zq * zn;
        }
    }
    return e;
}

int main() {
    // 1. Surface code d=23 baseline (median of 3 runs x 20 cycles)
    (void)run_cpp_surface_code_d23_cycles(2);
    double sc_times[3];
    int64_t sc_ones = 0;
    for (int r = 0; r < 3; ++r) {
        uint64_t t0 = now_ns();
        sc_ones = run_cpp_surface_code_d23_cycles(20);
        uint64_t t1 = now_ns();
        sc_times[r] = double(t1 - t0) / 20e6;
    }
    std::sort(sc_times, sc_times + 3);
    std::printf("[C++20 -O3 Baseline] d=23 (1,057Q, 528 stabs) Clifford Tableau ms/cycle = %.3f (ones=%lld)\n",
                sc_times[1], (long long)sc_ones);

    // 2. VQE 20Q 4-layer baseline (16-chunk GCD fused-1Q)
    constexpr size_t M = 1ULL << 20;
    double *psi = static_cast<double *>(aligned_alloc(128, M * 2 * sizeof(double)));
    std::vector<double> cdf(M);
    cpp_vqe_20q_prep_gcd(psi, 0.85, 0.55); // warmup

    double prep_ms_arr[3];
    double hoisted_cdf_10k_ms_arr[3];
    double e_check = 0.0;
    uint64_t rng = 0xfeedfaceULL;
    for (int r = 0; r < 3; ++r) {
        uint64_t t0 = now_ns();
        cpp_vqe_20q_prep_gcd(psi, 0.85, 0.55);
        uint64_t t1 = now_ns();
        prep_ms_arr[r] = double(t1 - t0) / 1e6;

        double acc = 0.0;
        for (size_t i = 0; i < M; ++i) {
            double re = psi[2 * i], im = psi[2 * i + 1];
            acc += re * re + im * im;
            cdf[i] = acc;
        }
        double e_sum = 0.0;
        for (int s = 0; s < 10000; ++s) {
            double u = double(splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0) * acc;
            auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
            uint64_t shot = (it == cdf.end()) ? (M - 1) : uint64_t(it - cdf.begin());
            e_sum += energy_20q(shot);
        }
        uint64_t t2 = now_ns();
        hoisted_cdf_10k_ms_arr[r] = double(t2 - t0) / 1e6;
        e_check = e_sum / 10000.0;
    }
    std::sort(prep_ms_arr, prep_ms_arr + 3);
    std::sort(hoisted_cdf_10k_ms_arr, hoisted_cdf_10k_ms_arr + 3);
    std::printf("[C++20 -O3 16-Chunk GCD Baseline] 20Q 4-Layer Single Prep = %.3f ms | Unhoisted 10k proj = %.1f ms | Manual Hoist+CDF 10k = %.3f ms (E=%.4f)\n",
                prep_ms_arr[1], prep_ms_arr[1] * 10000.0, hoisted_cdf_10k_ms_arr[1], e_check);
    free(psi);
    return 0;
}
