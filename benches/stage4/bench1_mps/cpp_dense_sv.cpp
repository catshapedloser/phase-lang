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

// Balanced 16-chunk GCD across ALL qubits q=0..N-1 (eliminates n_blocks=2^25 task-spawn overhead on q=0 & 1T fallback on high qubits)
static void apply_1q(C64 *__restrict__ st, size_t n_amps, size_t q, C64 u00, C64 u01, C64 u10, C64 u11, dispatch_queue_t queue) {
    const size_t step = size_t(1) << q;
    const size_t lo_mask = step - 1u;
    const size_t n_pairs = n_amps >> 1;
    const size_t chunks = 16;
    if (n_amps >= 65536) {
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
    } else {
        for (size_t b = 0; b < n_amps; b += (step << 1)) {
            C64 *p0 = st + b;
            C64 *p1 = p0 + step;
            for (size_t off = 0; off < step; ++off) {
                C64 a0 = p0[off], a1 = p1[off];
                p0[off] = {u00.re * a0.re - u00.im * a0.im + u01.re * a1.re - u01.im * a1.im,
                           u00.re * a0.im + u00.im * a0.re + u01.re * a1.im + u01.im * a1.re};
                p1[off] = {u10.re * a0.re - u10.im * a0.im + u11.re * a1.re - u11.im * a1.im,
                           u10.re * a0.im + u10.im * a0.re + u11.re * a1.im + u11.im * a1.re};
            }
        }
    }
}

static void apply_cnot(C64 *__restrict__ st, size_t n_amps, size_t ctrl, size_t targ, dispatch_queue_t queue) {
    size_t cm = size_t(1) << ctrl;
    size_t tm = size_t(1) << targ;
    size_t chunks = 16;
    if (n_amps >= 65536) {
        dispatch_apply(chunks, queue, ^(size_t c) {
            size_t lo = (n_amps * c) / chunks;
            size_t hi = (n_amps * (c + 1)) / chunks;
            for (size_t i = lo; i < hi; ++i) {
                if ((i & cm) && !(i & tm)) {
                    std::swap(st[i], st[i | tm]);
                }
            }
        });
    } else {
        for (size_t i = 0; i < n_amps; ++i) {
            if ((i & cm) && !(i & tm)) std::swap(st[i], st[i | tm]);
        }
    }
}

static void run_circuit(C64 *st, size_t n_amps, size_t n, double &norm2_out, double &zz_out, dispatch_queue_t queue) {
    std::memset(st, 0, n_amps * sizeof(C64));
    st[0] = {1.0, 0.0};
    const double s2 = 0.70710678118654752440;
    for (size_t q = 0; q < n; ++q) {
        apply_1q(st, n_amps, q, {s2, 0.0}, {s2, 0.0}, {s2, 0.0}, {-s2, 0.0}, queue);
    }
    for (size_t layer = 0; layer < 4; ++layer) {
        for (size_t q = 0; q < n; ++q) {
            double thy = 0.31 * double(q + 1) + 0.17 * double(layer);
            double thz = -0.23 * double(q + 1) + 0.11 * double(layer);
            double cy = std::cos(0.5 * thy), sy = std::sin(0.5 * thy);
            double cz = std::cos(0.5 * thz), sz = std::sin(0.5 * thz);
            // Fuse Rz(thz) * Ry(thy) into a single 1Q unitary sweep
            C64 e_neg = {cz, -sz}, e_pos = {cz, sz};
            apply_1q(
                st, n_amps, q,
                {e_neg.re * cy, e_neg.im * cy},
                {e_neg.re * (-sy), e_neg.im * (-sy)},
                {e_pos.re * sy, e_pos.im * sy},
                {e_pos.re * cy, e_pos.im * cy},
                queue
            );
        }
        for (size_t q = layer % 2; q + 1 < n; q += 2) {
            apply_cnot(st, n_amps, q, q + 1, queue);
        }
    }
    const size_t chunks = 16;
    double part_n2[16] = {0.0};
    double part_zz[16] = {0.0};
    double *pn = part_n2;
    double *pz = part_zz;
    const size_t m_last = size_t(1) << (n - 1);
    dispatch_apply(chunks, queue, ^(size_t c) {
        size_t lo = (n_amps * c) / chunks;
        size_t hi = (n_amps * (c + 1)) / chunks;
        double ln2 = 0.0, lzz = 0.0;
        for (size_t i = lo; i < hi; ++i) {
            double p = st[i].re * st[i].re + st[i].im * st[i].im;
            ln2 += p;
            bool b0 = (i & 1u) != 0;
            bool bl = (i & m_last) != 0;
            lzz += (b0 == bl) ? p : -p;
        }
        pn[c] = ln2;
        pz[c] = lzz;
    });
    double norm2 = 0.0, zz = 0.0;
    for (size_t c = 0; c < chunks; ++c) {
        norm2 += part_n2[c];
        zz += part_zz[c];
    }
    norm2_out = norm2;
    zz_out = zz;
}

int main(int argc, char **argv) {
    size_t n = (argc > 1) ? std::stoull(argv[1]) : 24;
    size_t n_amps = size_t(1) << n;
    C64 *st = static_cast<C64 *>(std::aligned_alloc(128, n_amps * sizeof(C64)));
    dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    double n2 = 0.0, zz = 0.0;
    run_circuit(st, n_amps, n, n2, zz, queue);
    int iters = (n >= 26) ? 1 : 2;
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        run_circuit(st, n_amps, n, n2, zz, queue);
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    std::cout << std::setprecision(15) << ms << "\n" << n2 << "\n0.0\n" << zz << "\n" << (n_amps * 16) << "\n";
    std::free(st);
    return 0;
}
