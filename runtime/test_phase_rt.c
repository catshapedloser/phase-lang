#include "phase_rt.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

static const char *g_exe_path = NULL;

static void assert_aligned(const void *p, size_t align) {
    assert(p != NULL);
    assert((((uintptr_t)p) & (align - 1u)) == 0u);
}

static void trap_qreg_zero(void) {
    (void)phase_qreg_new(0u);
}

static void trap_qreg_over_cap(void) {
    (void)phase_qreg_new(25u);
}

static void trap_qreg_oob_qubit(void) {
    phase_qreg_t *qr = phase_qreg_new(2u);
    phase_qreg_h(qr, 2u);
    phase_qreg_free(qr);
}

static void trap_qreg_cnot_alias(void) {
    phase_qreg_t *qr = phase_qreg_new(2u);
    phase_qreg_cnot(qr, 1u, 1u);
    phase_qreg_free(qr);
}

static void trap_qreg_exp_zz_alias(void) {
    phase_qreg_t *qr = phase_qreg_new(2u);
    (void)phase_qreg_exp_zz(qr, 0u, 0u);
    phase_qreg_free(qr);
}

static void trap_splitmix_null(void) {
    (void)phase_splitmix64(NULL);
}

static void trap_direct(void) {
    phase_trap("intentional trap test", __FILE__, __LINE__);
}

static int run_trap_case(const char *name) {
    struct rlimit rl = {0, 0};
    (void)setrlimit(RLIMIT_CORE, &rl);
    (void)freopen("/dev/null", "w", stderr);

    if (strcmp(name, "direct") == 0) {
        trap_direct();
    } else if (strcmp(name, "splitmix_null") == 0) {
        trap_splitmix_null();
    } else if (strcmp(name, "qreg_zero") == 0) {
        trap_qreg_zero();
    } else if (strcmp(name, "qreg_over_cap") == 0) {
        trap_qreg_over_cap();
    } else if (strcmp(name, "qreg_oob_qubit") == 0) {
        trap_qreg_oob_qubit();
    } else if (strcmp(name, "qreg_cnot_alias") == 0) {
        trap_qreg_cnot_alias();
    } else if (strcmp(name, "qreg_exp_zz_alias") == 0) {
        trap_qreg_exp_zz_alias();
    }
    return 0;
}

static void expect_trap(const char *case_name) {
    fflush(NULL);
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        char *const child_argv[] = {(char *)g_exe_path, "--trap-case", (char *)case_name, NULL};
        char *const child_env[] = {"ASAN_OPTIONS=disable_coredump=1", NULL};
        execve(g_exe_path, child_argv, child_env);
        _exit(0);
    }
    int status = 0;
    pid_t waited = waitpid(pid, &status, 0);
    assert(waited == pid);
    assert(WIFSIGNALED(status) || (WIFEXITED(status) && WEXITSTATUS(status) != 0));
}

static void test_abi_sizes(void) {
    assert(sizeof(phase_slice_t) == 16u);
    assert(sizeof(phase_mut_slice_t) == 16u);
    assert(offsetof(phase_slice_t, ptr) == 0u);
    assert(offsetof(phase_slice_t, len) == 8u);
    assert(offsetof(phase_mut_slice_t, ptr) == 0u);
    assert(offsetof(phase_mut_slice_t, len) == 8u);
}

static void test_region_arena(void) {
    /* NULL guards */
    phase_region_reset(NULL);
    phase_region_exit(NULL);
    assert(phase_region_alloc(NULL, 128u, 128u) == NULL);

    /* Empty enter/exit */
    phase_region_t *empty = phase_region_enter();
    assert(empty != NULL);
    phase_region_reset(empty);
    phase_region_exit(empty);

    /* Alignment, zero-size, invalid align, overflow guards */
    phase_region_t *r = phase_region_enter();
    assert(r != NULL);

    void *z0 = phase_region_alloc(r, 0u, 0u);
    void *z1 = phase_region_alloc(r, 0u, 8u);
    assert_aligned(z0, 128u);
    assert_aligned(z1, 128u);
    assert(z0 != z1);
    memcpy(z0, z1, 0u);

    const size_t small_aligns[] = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u};
    for (size_t i = 0u; i < sizeof(small_aligns) / sizeof(small_aligns[0]); ++i) {
        void *p = phase_region_alloc(r, 17u, small_aligns[i]);
        assert_aligned(p, 128u);
        memset(p, (int)(0xA0u + i), 17u);
    }

    const size_t big_aligns[] = {256u, 1024u, 4096u, 8192u, 16384u};
    for (size_t i = 0u; i < sizeof(big_aligns) / sizeof(big_aligns[0]); ++i) {
        void *p = phase_region_alloc(r, 100u, big_aligns[i]);
        assert_aligned(p, big_aligns[i]);
        memset(p, (int)(0xB0u + i), 100u);
    }

    /* Non-power-of-two alignment */
    assert(phase_region_alloc(r, 16u, 3u) == NULL);
    assert(phase_region_alloc(r, 16u, 65u) == NULL);

    /* Arithmetic overflow guards */
    assert(phase_region_alloc(r, SIZE_MAX, 128u) == NULL);
    assert(phase_region_alloc(r, SIZE_MAX - 10u, 128u) == NULL);
    assert(phase_region_alloc(r, 128u, (size_t)1u << 62) == NULL);
    assert(phase_region_alloc(r, (size_t)1u << 40, 128u) == NULL);

    /* Slab chaining across 64 KiB -> 128 KiB -> 256 KiB (~600 KiB total) */
    enum { CHUNK_COUNT = 60, CHUNK_BYTES = 10000 };
    uint8_t *chunks[CHUNK_COUNT];
    for (int i = 0; i < CHUNK_COUNT; ++i) {
        chunks[i] = (uint8_t *)phase_region_alloc(r, CHUNK_BYTES, 128u);
        assert_aligned(chunks[i], 128u);
        memset(chunks[i], (uint8_t)(i + 1), CHUNK_BYTES);
    }

    /* Oversized allocation > slab_cap */
    enum { OVERSIZE_BYTES = 1024 * 1024 };
    uint8_t *big = (uint8_t *)phase_region_alloc(r, OVERSIZE_BYTES, 16384u);
    assert_aligned(big, 16384u);
    memset(big, 0x5Au, OVERSIZE_BYTES);

    /* Subsequent small allocation after oversized */
    uint8_t *after = (uint8_t *)phase_region_alloc(r, 256u, 128u);
    assert_aligned(after, 128u);
    memset(after, 0x7Eu, 256u);

    /* Verify zero corruption across all allocations */
    for (int i = 0; i < CHUNK_COUNT; ++i) {
        for (int j = 0; j < CHUNK_BYTES; ++j) {
            assert(chunks[i][j] == (uint8_t)(i + 1));
        }
    }
    for (int j = 0; j < OVERSIZE_BYTES; ++j) {
        assert(big[j] == 0x5Au);
    }
    for (int j = 0; j < 256; ++j) {
        assert(after[j] == 0x7Eu);
    }

    /* Reset frees overflow slabs and reuses initial 64 KiB slab at offset 0 */
    phase_region_reset(r);
    void *reused0 = phase_region_alloc(r, 1024u, 128u);
    assert(reused0 == z0);
    memset(reused0, 0xCC, 1024u);

    /* Repeated per-frame reset loop (both within initial slab and overflowing) */
    for (int frame = 0; frame < 10; ++frame) {
        phase_region_reset(r);
        void *f0 = phase_region_alloc(r, 4096u, 128u);
        assert(f0 == z0);
        memset(f0, frame, 4096u);
        if ((frame % 3) == 0) {
            void *ov = phase_region_alloc(r, 200000u, 128u);
            assert_aligned(ov, 128u);
            memset(ov, frame + 1, 200000u);
        }
    }

    /* Nested / multiple active regions */
    phase_region_t *r2 = phase_region_enter();
    assert(r2 != NULL);
    void *p2 = phase_region_alloc(r2, 2048u, 128u);
    assert_aligned(p2, 128u);
    memset(p2, 0x33, 2048u);
    phase_region_exit(r2);

    phase_region_exit(r);
}

static void test_prng_and_io(void) {
    uint64_t s1 = 0x123456789abcdef0ULL;
    uint64_t s2 = 0x123456789abcdef0ULL;
    for (int i = 0; i < 64; ++i) {
        assert(phase_splitmix64(&s1) == phase_splitmix64(&s2));
    }

    double sum = 0.0;
    const uint64_t N = 50000u;
    for (uint64_t i = 0u; i < N; ++i) {
        double u = phase_prng_f64(42ULL, i);
        assert(u >= 0.0 && u < 1.0);
        assert(u == phase_prng_f64(42ULL, i));
        sum += u;
    }
    double mean = sum / (double)N;
    assert(fabs(mean - 0.5) < 0.01);
    assert(phase_prng_f64(42ULL, 0ULL) != phase_prng_f64(43ULL, 0ULL));
    assert(phase_prng_f64(42ULL, 0ULL) != phase_prng_f64(42ULL, 1ULL));

    uint64_t t0 = phase_now_ns();
    volatile uint64_t spin = 0u;
    for (uint64_t i = 0u; i < 10000u; ++i) {
        spin += i;
    }
    (void)spin;
    uint64_t t1 = phase_now_ns();
    assert(t0 > 0u);
    assert(t1 >= t0);

    phase_print_i64(-42);
    phase_print_f64(3.25);
    phase_print_str("phase_rt ok", 11u);
    phase_print_str(NULL, 0u);
}

static void test_qreg(void) {
    phase_qreg_free(NULL);

    /* X gate */
    phase_qreg_t *qx = phase_qreg_new(1u);
    phase_qreg_x(qx, 0u);
    assert(phase_qreg_measure_z(qx, 0u, 0.5) == true);
    phase_qreg_x(qx, 0u);
    assert(phase_qreg_measure_z(qx, 0u, 0.5) == false);
    phase_qreg_free(qx);

    /* RY(theta): P(1) = sin^2(theta/2) */
    const double pi = 3.14159265358979323846;
    phase_qreg_t *qry = phase_qreg_new(1u);
    phase_qreg_ry(qry, 0u, pi);
    assert(phase_qreg_measure_z(qry, 0u, 0.01) == true);
    phase_qreg_free(qry);

    /* RX(pi) flips |0> to -i|1> */
    phase_qreg_t *qrx = phase_qreg_new(1u);
    phase_qreg_rx(qrx, 0u, pi);
    assert(phase_qreg_measure_z(qrx, 0u, 0.01) == true);
    phase_qreg_free(qrx);

    /* Bell state: (|00> + |11>) / sqrt(2) -> exp_zz == 1.0, bits always correlated */
    for (uint64_t shot = 0u; shot < 200u; ++shot) {
        phase_qreg_t *bell = phase_qreg_new(2u);
        phase_qreg_h(bell, 0u);
        phase_qreg_cnot(bell, 0u, 1u);
        assert(fabs(phase_qreg_exp_zz(bell, 0u, 1u) - 1.0) < 1e-12);
        bool b0 = phase_qreg_measure_z(bell, 0u, phase_prng_f64(777ULL, shot * 2u));
        bool b1 = phase_qreg_measure_z(bell, 1u, phase_prng_f64(777ULL, shot * 2u + 1u));
        assert(b0 == b1);
        phase_qreg_free(bell);
    }

    /* VQE ansatz from examples/side_by_side/05_vqe_hybrid/phase.ph: exact <Z0 Z1> == cos(theta)
     * Exercises both q == 0 (stride-1) and q == 1 (general stride) paths on N = 2..3. */
    const double thetas[] = {0.0, 0.7, 1.23, pi * 0.5, pi};
    for (size_t k = 0u; k < sizeof(thetas) / sizeof(thetas[0]); ++k) {
        double theta = thetas[k];
        phase_qreg_t *vqe = phase_qreg_new(3u);
        phase_qreg_h(vqe, 0u);
        phase_qreg_rz(vqe, 0u, theta);
        phase_qreg_cnot(vqe, 0u, 1u);
        phase_qreg_h(vqe, 0u);
        phase_qreg_h(vqe, 1u);
        phase_qreg_rx(vqe, 2u, pi);
        phase_qreg_ry(vqe, 2u, pi);
        double ez = phase_qreg_exp_zz(vqe, 0u, 1u);
        assert(fabs(ez - cos(theta)) < 1e-12);
        phase_qreg_free(vqe);
    }

    /* Verify q == 1 (general stride) X/RX/RY/RZ equivalence on N = 3 */
    {
        phase_qreg_t *q3 = phase_qreg_new(3u);
        phase_qreg_x(q3, 1u);
        assert(phase_qreg_measure_z(q3, 1u, 0.5) == true);
        phase_qreg_rx(q3, 2u, pi);
        assert(phase_qreg_measure_z(q3, 2u, 0.5) == true);
        phase_qreg_ry(q3, 2u, pi);
        assert(phase_qreg_measure_z(q3, 2u, 0.5) == false);
        phase_qreg_h(q3, 1u);
        phase_qreg_rz(q3, 1u, pi);
        phase_qreg_h(q3, 1u);
        /* H * RZ(pi) * H == X up to global phase, flips |1> back to |0> */
        assert(phase_qreg_measure_z(q3, 1u, 0.5) == false);
        phase_qreg_free(q3);
    }

    /* Shot sampling agrees with cos(theta) for theta = 0.7 */
    {
        const double theta = 0.7;
        const uint64_t shots = 4096u;
        double acc = 0.0;
        for (uint64_t s = 0u; s < shots; ++s) {
            phase_qreg_t *vqe = phase_qreg_new(2u);
            phase_qreg_h(vqe, 0u);
            phase_qreg_rz(vqe, 0u, theta);
            phase_qreg_cnot(vqe, 0u, 1u);
            phase_qreg_h(vqe, 0u);
            phase_qreg_h(vqe, 1u);
            bool b0 = phase_qreg_measure_z(vqe, 0u, phase_prng_f64(999ULL, s * 2u));
            bool b1 = phase_qreg_measure_z(vqe, 1u, phase_prng_f64(999ULL, s * 2u + 1u));
            acc += (b0 == b1) ? 1.0 : -1.0;
            phase_qreg_free(vqe);
        }
        double est = acc / (double)shots;
        assert(fabs(est - cos(theta)) < 0.06);
    }

    /* 12-qubit GHZ state */
    phase_qreg_t *ghz = phase_qreg_new(12u);
    phase_qreg_h(ghz, 0u);
    for (uint32_t q = 0u; q + 1u < 12u; ++q) {
        phase_qreg_cnot(ghz, q, q + 1u);
    }
    assert(fabs(phase_qreg_exp_zz(ghz, 0u, 11u) - 1.0) < 1e-12);
    phase_qreg_free(ghz);

    /* Verify N = 20 works cleanly and frees with 0 leaks */
    phase_qreg_t *q20 = phase_qreg_new(20u);
    phase_qreg_h(q20, 0u);
    phase_qreg_cnot(q20, 0u, 19u);
    assert(fabs(phase_qreg_exp_zz(q20, 0u, 19u) - 1.0) < 1e-12);
    phase_qreg_free(q20);
}

static void test_traps(void) {
    expect_trap("direct");
    expect_trap("splitmix_null");
    expect_trap("qreg_zero");
    expect_trap("qreg_over_cap");
    expect_trap("qreg_oob_qubit");
    expect_trap("qreg_cnot_alias");
    expect_trap("qreg_exp_zz_alias");
}

int main(int argc, char **argv) {
    g_exe_path = (argc > 0 && argv[0] != NULL) ? argv[0] : NULL;
    if (argc == 3 && strcmp(argv[1], "--trap-case") == 0) {
        return run_trap_case(argv[2]);
    }

    bool no_fork = (getenv("PHASE_RT_NO_FORK") != NULL);
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--no-fork") == 0) {
            no_fork = true;
        }
    }

    test_abi_sizes();
    test_region_arena();
    test_prng_and_io();
    test_qreg();
    if (!no_fork) {
        test_traps();
    }
    printf("ALL phase_rt TESTS PASSED\n");
    return 0;
}
