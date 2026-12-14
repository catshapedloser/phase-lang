#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <iomanip>
#include <iostream>
#include <vector>

struct C64 { double re, im; };

// Balanced 16-chunk GCD across ALL qubits q=0..N-1 (no 524K tasks on q=0, no 1T fallback on q>=16!)
static void apply_1q(
    C64 *__restrict__ st,
    size_t n_amps,
    size_t q,
    C64 u00,
    C64 u01,
    C64 u10,
    C64 u11,
    dispatch_queue_t queue
) {
    const size_t step = size_t(1) << q;
    const size_t lo_mask = step - 1u;
    const size_t n_pairs = n_amps >> 1;
    const size_t chunks = 16;
    dispatch_apply(chunks, queue, ^(size_t c) {
        size_t p = (n_pairs * c) / chunks;
        size_t p_hi = (n_pairs * (c + 1)) / chunks;
        while (p < p_hi) {
            size_t in_blk = p & lo_mask;
            size_t run = step - in_blk;
            if (p + run > p_hi) run = p_hi - p;
            size_t base0 = ((p & ~lo_mask) << 1) | in_blk;
            C64 *p0 = st + base0;
            C64 *p1 = p0 + step;
            for (size_t k = 0; k < run; ++k) {
                C64 a0 = p0[k], a1 = p1[k];
                p0[k] = {u00.re * a0.re - u00.im * a0.im + u01.re * a1.re - u01.im * a1.im,
                         u00.re * a0.im + u00.im * a0.re + u01.re * a1.im + u01.im * a1.re};
                p1[k] = {u10.re * a0.re - u10.im * a0.im + u11.re * a1.re - u11.im * a1.im,
                         u10.re * a0.im + u10.im * a0.re + u11.re * a1.im + u11.im * a1.re};
            }
            p += run;
        }
    });
}

static void apply_cnot(C64 *__restrict__ st, size_t n_amps, size_t ctrl, size_t targ, dispatch_queue_t queue) {
    const size_t cm = size_t(1) << ctrl;
    const size_t tm = size_t(1) << targ;
    const size_t chunks = 16;
    dispatch_apply(chunks, queue, ^(size_t c) {
        size_t lo = (n_amps * c) / chunks;
        size_t hi = (n_amps * (c + 1)) / chunks;
        for (size_t i = lo; i < hi; ++i) {
            if ((i & cm) && !(i & tm)) {
                std::swap(st[i], st[i | tm]);
            }
        }
    });
}

struct U2 { C64 m00, m01, m10, m11; };

static inline C64 cmul(C64 a, C64 b) {
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

static inline C64 cadd(C64 a, C64 b) {
    return {a.re + b.re, a.im + b.im};
}

static inline U2 u2_mul(U2 b, U2 a) {
    return {
        cadd(cmul(b.m00, a.m00), cmul(b.m01, a.m10)),
        cadd(cmul(b.m00, a.m01), cmul(b.m01, a.m11)),
        cadd(cmul(b.m10, a.m00), cmul(b.m11, a.m10)),
        cadd(cmul(b.m10, a.m01), cmul(b.m11, a.m11)),
    };
}

static void run_vqe(C64 *st, size_t n, size_t layers, const double *angles, dispatch_queue_t queue) {
    size_t n_amps = size_t(1) << n;
    std::memset(st, 0, n_amps * sizeof(C64));
    st[0] = {1.0, 0.0};
    const double s2 = 0.70710678118654752440;
    const U2 H = {{s2, 0.0}, {s2, 0.0}, {s2, 0.0}, {-s2, 0.0}};
    size_t aidx = 0;
    for (size_t l = 0; l < layers; ++l) {
        for (size_t q = 0; q < n; ++q) {
            double ty = angles[aidx++], tz = angles[aidx++], tx = angles[aidx++];
            double cy = std::cos(0.5 * ty), sy = std::sin(0.5 * ty);
            double cz = std::cos(0.5 * tz), sz = std::sin(0.5 * tz);
            double cx = std::cos(0.5 * tx), sx = std::sin(0.5 * tx);
            U2 Ry = {{cy, 0.0}, {-sy, 0.0}, {sy, 0.0}, {cy, 0.0}};
            U2 Rz = {{cz, -sz}, {0.0, 0.0}, {0.0, 0.0}, {cz, sz}};
            U2 Rx = {{cx, 0.0}, {0.0, -sx}, {0.0, -sx}, {cx, 0.0}};
            // Fuse H (layer 0) + Ry + Rz + Rx into a single 2x2 sweep per qubit per layer
            U2 U = (l == 0) ? u2_mul(Ry, H) : Ry;
            U = u2_mul(Rz, U);
            U = u2_mul(Rx, U);
            apply_1q(st, n_amps, q, U.m00, U.m01, U.m10, U.m11, queue);
        }
        for (size_t q = 0; q + 1 < n; ++q) {
            apply_cnot(st, n_amps, q, q + 1, queue);
        }
    }
}

int main() {
    const size_t n = 20, layers = 6, n_amps = size_t(1) << n;
    std::vector<double> angles(layers * n * 3);
    for (size_t i = 0; i < angles.size(); ++i) {
        angles[i] = std::sin(double(i + 1) * 0.37) * 1.1;
    }
    C64 *st = static_cast<C64 *>(std::aligned_alloc(128, n_amps * sizeof(C64)));
    dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    run_vqe(st, n, layers, angles.data(), queue);

    int iters = 4;
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        run_vqe(st, n, layers, angles.data(), queue);
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

    double norm2 = 0.0, zz = 0.0;
    size_t m19 = size_t(1) << 19;
    for (size_t i = 0; i < n_amps; ++i) {
        double p = st[i].re * st[i].re + st[i].im * st[i].im;
        norm2 += p;
        bool b0 = (i & 1u) != 0, b19 = (i & m19) != 0;
        zz += (b0 == b19) ? p : -p;
    }
    std::cout << std::setprecision(15)
              << ms << "\n"
              << zz << "\n"
              << norm2 << "\n"
              << st[0].re << "\n"
              << st[0].im << "\n"
              << st[1].re << "\n";
    std::free(st);
    return 0;
}
