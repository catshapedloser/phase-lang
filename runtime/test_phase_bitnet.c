#include "phase_bitnet.h"

#include <assert.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

extern const char *phase_bitnet_gpu_embedded_metal_source(size_t *out_len);

#if defined(__has_embed)
#if __has_embed("phase_bitnet.metal") == __STDC_EMBED_FOUND__
#define PHASE_TEST_HAS_METAL_EMBED 1
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
#endif
static const char kTestBitnetMetalFallback[] = {
#embed "phase_bitnet.metal"
, 0
};
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#endif
#endif

static uint64_t t_splitmix(uint64_t *s) {
    *s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float t_randf(uint64_t *s) {
    double u = (double)(t_splitmix(s) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(u * 2.0 - 1.0);
}

static FILE *try_open_metal_from_ancestors(const char *start_dir) {
    if (!start_dir || start_dir[0] == '\0') return NULL;
    char dir[4096];
    size_t len = strlen(start_dir);
    if (len >= sizeof(dir)) return NULL;
    memcpy(dir, start_dir, len + 1u);

    for (int depth = 0; depth < 32; ++depth) {
        char cand[4096];
        int n = snprintf(cand, sizeof(cand), "%s/phase_bitnet.metal", dir);
        if (n > 0 && (size_t)n < sizeof(cand)) {
            FILE *f = fopen(cand, "rb");
            if (f) return f;
        }
        n = snprintf(cand, sizeof(cand), "%s/runtime/phase_bitnet.metal", dir);
        if (n > 0 && (size_t)n < sizeof(cand)) {
            FILE *f = fopen(cand, "rb");
            if (f) return f;
        }
        char *slash = strrchr(dir, '/');
        if (!slash) break;
        if (slash == dir) {
            if (dir[1] == '\0') break;
            dir[1] = '\0';
        } else {
            *slash = '\0';
        }
    }
    return NULL;
}

static void test_embedded_metal_parity(const char *argv0) {
    size_t emb_len = 0;
    const char *emb = phase_bitnet_gpu_embedded_metal_source(&emb_len);
    assert(emb != NULL && emb_len > 1000u);

    const char *env_path = getenv("PHASE_BITNET_METAL_PATH");
    FILE *f = NULL;
    if (env_path && env_path[0] != '\0') {
        f = fopen(env_path, "rb");
        if (!f) {
            fprintf(stderr, "PHASE_BITNET_METAL_PATH='%s' could not be opened\n", env_path);
            assert(f != NULL);
        }
    }
    if (!f) f = fopen("runtime/phase_bitnet.metal", "rb");
    if (!f) f = fopen("phase_bitnet.metal", "rb");
    if (!f) {
        char cwd_buf[4096];
        if (getcwd(cwd_buf, sizeof(cwd_buf)) != NULL) {
            f = try_open_metal_from_ancestors(cwd_buf);
        }
    }
    if (!f) {
        char exe_buf[4096];
        bool have_exe = false;
#if defined(__APPLE__)
        uint32_t exe_sz = (uint32_t)sizeof(exe_buf);
        if (_NSGetExecutablePath(exe_buf, &exe_sz) == 0) {
            have_exe = true;
        }
#endif
        if (!have_exe && argv0 && argv0[0] != '\0' && realpath(argv0, exe_buf) != NULL) {
            have_exe = true;
        }
        if (have_exe) {
            char resolved[4096];
            const char *use_exe = (realpath(exe_buf, resolved) != NULL) ? resolved : exe_buf;
            char dir_buf[4096];
            size_t ulen = strlen(use_exe);
            if (ulen < sizeof(dir_buf)) {
                memcpy(dir_buf, use_exe, ulen + 1u);
                char *sl = strrchr(dir_buf, '/');
                if (sl) {
                    if (sl == dir_buf) {
                        dir_buf[1] = '\0';
                    } else {
                        *sl = '\0';
                    }
                    f = try_open_metal_from_ancestors(dir_buf);
                }
            }
        }
    }
    if (!f) {
        const char *slash = strrchr(__FILE__, '/');
        if (slash) {
            size_t dir_len = (size_t)(slash - __FILE__);
            char rel_buf[4096];
            if (dir_len == 0u) {
                f = fopen("/phase_bitnet.metal", "rb");
            } else if (dir_len + sizeof("/phase_bitnet.metal") < sizeof(rel_buf)) {
                memcpy(rel_buf, __FILE__, dir_len);
                memcpy(rel_buf + dir_len, "/phase_bitnet.metal", sizeof("/phase_bitnet.metal"));
                f = fopen(rel_buf, "rb");
            }
        }
    }
    if (f) {
        fseek(f, 0, SEEK_END);
        long fsz = ftell(f);
        fseek(f, 0, SEEK_SET);
        assert(fsz == (long)emb_len);
        char *disk = (char *)malloc((size_t)fsz);
        assert(disk != NULL);
        assert(fread(disk, 1, (size_t)fsz, f) == (size_t)fsz);
        fclose(f);
        assert(memcmp(disk, emb, emb_len) == 0);
        free(disk);
        printf("[PASS] embedded_metal_parity (%zu bytes exact 1:1)\n", emb_len);
        return;
    }
#if defined(PHASE_TEST_HAS_METAL_EMBED)
    /* Relocated binary compiled with relative __FILE__ and run outside repo root */
    size_t fb_len = sizeof(kTestBitnetMetalFallback) - 1u;
    assert(fb_len == emb_len);
    assert(memcmp(kTestBitnetMetalFallback, emb, emb_len) == 0);
    printf("[PASS] embedded_metal_parity (%zu bytes exact 1:1 via compile-time #embed fallback)\n",
           emb_len);
#else
    fprintf(stderr, "unable to locate phase_bitnet.metal; set PHASE_BITNET_METAL_PATH\n");
    assert(f != NULL);
#endif
}

static void test_unbiased_trit5_uniformity(void) {
    uint64_t rng = 0x123456789ABCDEF0ULL;
    size_t counts[256];
    memset(counts, 0, sizeof(counts));
    const size_t N = 243000u;
    for (size_t i = 0; i < N; i++) {
        uint8_t b = phase_bitnet_cpu_draw_trit5_unbiased(&rng);
        assert(b < 243u);
        counts[b]++;
    }
    for (size_t b = 243u; b < 256u; b++) assert(counts[b] == 0u);
    double expected = (double)N / 243.0;
    double chi2 = 0.0;
    for (size_t b = 0; b < 243u; b++) {
        double d = (double)counts[b] - expected;
        chi2 += (d * d) / expected;
    }
    /* df = 242 -> 99.9% upper bound ~330 */
    assert(chi2 > 140.0 && chi2 < 350.0);
    printf("[PASS] unbiased_trit5_uniformity (N=%zu, chi2=%.2f, max_code=242)\n", N, chi2);
}

static void test_t2_and_b1_exact_parity(void) {
    const size_t shapes[4][2] = {
        { 37u, 53u },     /* non-multiple of 5, 16, 32 */
        { 256u, 512u },   /* 5r/SG GPU + multi-block SME2 */
        { 6400u, 256u },  /* > 6144 triggers 10r/SG GPU path! */
        { 129u, 127u },   /* prime dimensions */
    };
    uint64_t rng = 0xCAFEBABE2026ULL;

    for (int s = 0; s < 4; s++) {
        size_t M = shapes[s][0], K = shapes[s][1];
        phase_bitnet_t2_t *t2 = phase_bitnet_cpu_t2_new_seeded(M, K, 100u + (uint64_t)s);
        phase_bitnet_b1_t *b1 = phase_bitnet_cpu_b1_new_seeded(M, K, 200u + (uint64_t)s);
        assert(t2 != NULL && b1 != NULL);
        assert(phase_bitnet_cpu_t2_rows(t2) == M && phase_bitnet_cpu_t2_cols(t2) == K);
        assert(phase_bitnet_cpu_b1_rows(b1) == M && phase_bitnet_cpu_b1_cols(b1) == K);

        float *x = (float *)malloc(K * sizeof(float));
        float *y_ref = (float *)malloc(M * sizeof(float));
        float *y_sme = (float *)malloc(M * sizeof(float));
        float *y_gpu = (float *)malloc(M * sizeof(float));
        for (size_t k = 0; k < K; k++) x[k] = t_randf(&rng);

        float wsc = 0.03125f;
        phase_bitnet_cpu_ref_gemv_t2(t2, x, y_ref, wsc);
        phase_bitnet_cpu_gemv_t2(t2, x, y_sme, wsc);
        phase_bitnet_gpu_gemv_t2(t2, x, y_gpu, wsc);

        double max_sme = 0.0, max_gpu = 0.0;
        for (size_t m = 0; m < M; m++) {
            double ds = fabs((double)y_ref[m] - (double)y_sme[m]);
            double dg = fabs((double)y_ref[m] - (double)y_gpu[m]);
            if (ds > max_sme) max_sme = ds;
            if (dg > max_gpu) max_gpu = dg;
        }
        assert(max_sme == 0.0);
        assert(max_gpu <= 1e-5);

        phase_bitnet_cpu_ref_gemv_b1(b1, x, y_ref, wsc);
        phase_bitnet_cpu_gemv_b1(b1, x, y_sme, wsc);
        phase_bitnet_gpu_gemv_b1(b1, x, y_gpu, wsc);

        double max_b1_sme = 0.0, max_b1_gpu = 0.0;
        for (size_t m = 0; m < M; m++) {
            double ds = fabs((double)y_ref[m] - (double)y_sme[m]);
            double dg = fabs((double)y_ref[m] - (double)y_gpu[m]);
            if (ds > max_b1_sme) max_b1_sme = ds;
            if (dg > max_b1_gpu) max_b1_gpu = dg;
        }
        assert(max_b1_sme == 0.0);
        assert(max_b1_gpu <= 1e-5);

        if (s == 0) {
            /* Test N=5 matmul CPU vs GPU for both t2 and b1 */
            size_t N = 5u;
            float *X = (float *)malloc(K * N * sizeof(float));
            float *Yc = (float *)malloc(M * N * sizeof(float));
            float *Yg = (float *)malloc(M * N * sizeof(float));
            for (size_t i = 0; i < K * N; i++) X[i] = t_randf(&rng);
            phase_bitnet_cpu_matmul_t2(t2, X, Yc, N, wsc);
            phase_bitnet_gpu_matmul_t2(t2, X, Yg, N, wsc);
            for (size_t i = 0; i < M * N; i++) {
                assert(fabs((double)Yc[i] - (double)Yg[i]) <= 1e-5);
            }
            phase_bitnet_cpu_matmul_b1(b1, X, Yc, N, wsc);
            phase_bitnet_gpu_matmul_b1(b1, X, Yg, N, wsc);
            for (size_t i = 0; i < M * N; i++) {
                assert(fabs((double)Yc[i] - (double)Yg[i]) <= 1e-5);
            }
            free(X); free(Yc); free(Yg);
        }

        free(x); free(y_ref); free(y_sme); free(y_gpu);
        phase_bitnet_cpu_t2_free(t2);
        phase_bitnet_cpu_b1_free(b1);
        printf("[PASS] t2/b1 parity shape=[%zux%zu] t2(sme=%.2e, gpu=%.2e) b1(sme=%.2e, gpu=%.2e)\n",
               M, K, max_sme, max_gpu, max_b1_sme, max_b1_gpu);
    }

    /* Also test explicit pack_i8 API */
    int8_t trits[10] = { -1, 0, 1, 1, -1, 0, 1, -1, 0, 1 };
    phase_bitnet_t2_t *tp = phase_bitnet_cpu_t2_pack_i8(trits, 2u, 5u);
    float xv[5] = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f };
    float yv[2] = { 0.0f, 0.0f };
    phase_bitnet_cpu_gemv_t2(tp, xv, yv, 1.0f);
    float yv_ref[2] = { 0.0f, 0.0f };
    phase_bitnet_cpu_ref_gemv_t2(tp, xv, yv_ref, 1.0f);
    assert(fabs(yv[0] - yv_ref[0]) == 0.0 && fabs(yv[1] - yv_ref[1]) == 0.0);
    phase_bitnet_cpu_t2_free(tp);

    /* Adversarial edge shapes (M=0, K=0, M=1..9, M=6144/6145 hybrid dispatch boundary, K non-mult of 4/16/32) */
    const size_t edge_ms[] = { 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 6144u, 6145u };
    const size_t edge_ks[] = { 0u, 1u, 3u, 4u, 5u, 15u, 16u, 17u, 31u, 32u, 33u };
    for (size_t im = 0; im < sizeof(edge_ms) / sizeof(edge_ms[0]); im++) {
        for (size_t ik = 0; ik < sizeof(edge_ks) / sizeof(edge_ks[0]); ik++) {
            size_t M = edge_ms[im], K = edge_ks[ik];
            if (M >= 6144u && K != 17u && K != 33u) continue;
            phase_bitnet_t2_t *et2 = phase_bitnet_cpu_t2_new_seeded(M, K, 900u + im * 37u + ik);
            phase_bitnet_b1_t *eb1 = phase_bitnet_cpu_b1_new_seeded(M, K, 1900u + im * 37u + ik);
            float *ex = (float *)calloc(K ? K : 1u, sizeof(float));
            float *er = (float *)calloc(M ? M : 1u, sizeof(float));
            float *ec = (float *)calloc(M ? M : 1u, sizeof(float));
            float *eg = (float *)calloc(M ? M : 1u, sizeof(float));
            for (size_t k = 0; k < K; k++) ex[k] = (float)((int)(k % 9u) - 4) * 0.25f;
            phase_bitnet_cpu_ref_gemv_t2(et2, ex, er, 0.5f);
            phase_bitnet_cpu_gemv_t2(et2, ex, ec, 0.5f);
            phase_bitnet_gpu_gemv_t2(et2, ex, eg, 0.5f);
            for (size_t m = 0; m < M; m++) {
                assert(fabs((double)er[m] - (double)ec[m]) == 0.0);
                assert(fabs((double)er[m] - (double)eg[m]) <= 1e-5);
            }
            phase_bitnet_cpu_ref_gemv_b1(eb1, ex, er, 0.5f);
            phase_bitnet_cpu_gemv_b1(eb1, ex, ec, 0.5f);
            phase_bitnet_gpu_gemv_b1(eb1, ex, eg, 0.5f);
            for (size_t m = 0; m < M; m++) {
                assert(fabs((double)er[m] - (double)ec[m]) == 0.0);
                assert(fabs((double)er[m] - (double)eg[m]) <= 1e-5);
            }
            free(ex); free(er); free(ec); free(eg);
            phase_bitnet_cpu_t2_free(et2);
            phase_bitnet_cpu_b1_free(eb1);
        }
    }

    /* Non-finite (NaN / +Inf / -Inf) activation safety under UBSan */
    {
        phase_bitnet_t2_t *nt2 = phase_bitnet_cpu_t2_new_seeded(16u, 32u, 7777u);
        phase_bitnet_b1_t *nb1 = phase_bitnet_cpu_b1_new_seeded(16u, 32u, 8888u);
        float nx[32];
        memset(nx, 0, sizeof(nx));
        nx[0] = NAN;
        nx[1] = INFINITY;
        nx[2] = -INFINITY;
        nx[3] = 1.0f;
        nx[4] = -0.5f;
        float nr[16] = {0}, nc[16] = {0}, ng[16] = {0};
        phase_bitnet_cpu_ref_gemv_t2(nt2, nx, nr, 0.5f);
        phase_bitnet_cpu_gemv_t2(nt2, nx, nc, 0.5f);
        phase_bitnet_gpu_gemv_t2(nt2, nx, ng, 0.5f);
        for (int m = 0; m < 16; m++) {
            assert(isfinite(nr[m]) && isfinite(nc[m]) && isfinite(ng[m]));
            assert(nr[m] == nc[m] && fabsf(nr[m] - ng[m]) <= 1e-5f);
        }
        phase_bitnet_cpu_ref_gemv_b1(nb1, nx, nr, 0.5f);
        phase_bitnet_cpu_gemv_b1(nb1, nx, nc, 0.5f);
        phase_bitnet_gpu_gemv_b1(nb1, nx, ng, 0.5f);
        for (int m = 0; m < 16; m++) {
            assert(isfinite(nr[m]) && isfinite(nc[m]) && isfinite(ng[m]));
            assert(nr[m] == nc[m] && fabsf(nr[m] - ng[m]) <= 1e-5f);
        }
        phase_bitnet_cpu_t2_free(nt2);
        phase_bitnet_cpu_b1_free(nb1);
        printf("[PASS] edge_shapes + nonfinite_nan_inf_safety (UBSan-clean)\n");
    }

    /* Batched phase_bitnet_cpu_gemm_t2 parity across B=1..11, 4-chunk GCD, heap fallback, extreme scales & NaN/Inf */
    {
        const struct {
            size_t M, K, batch;
            float wsc;
            bool nonfinite_x;
        } cases[] = {
            { 19u,   33u,   1u,  0.125f,   false },
            { 19u,   33u,   2u,  0.125f,   false },
            { 19u,   33u,   3u,  0.125f,   false },
            { 19u,   33u,   5u,  0.125f,   false },
            { 19u,   33u,   7u,  0.125f,   false },
            { 19u,   33u,   8u,  0.125f,   false },
            { 19u,   33u,   11u, 0.125f,   false },
            { 4096u, 1024u, 8u,  0.03125f, false }, /* triggers 4-chunk GCD path (M*K*n_tok >= 25M) */
            { 37u,   8224u, 9u,  0.0625f,  false }, /* triggers heap fallback (pool_u32 > 16384) + chunk 2 n_tok=1 */
            { 64u,   64u,   8u,  1e30f,    false },
            { 64u,   64u,   8u, -1e30f,    false },
            { 64u,   64u,   8u,  NAN,      false },
            { 64u,   64u,   8u,  INFINITY, false },
            { 37u,   65u,   7u,  0.5f,     true  },
            { 37u,   65u,   7u,  1e30f,    true  },
        };
        uint64_t grng = 0x5EEDBEEF27ULL;
        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            size_t M = cases[ci].M, K = cases[ci].K, B = cases[ci].batch;
            phase_bitnet_t2_t *w = phase_bitnet_cpu_t2_new_seeded(M, K, 4200u + ci * 17u);
            assert(w != NULL);
            float *gx = (float *)calloc(B * K, sizeof(float));
            float *gy = (float *)calloc(B * M, sizeof(float));
            float *gr = (float *)calloc(B * M, sizeof(float));
            assert(gx && gy && gr);
            for (size_t i = 0; i < B * K; ++i) gx[i] = t_randf(&grng);
            if (cases[ci].nonfinite_x && B >= 3u && K >= 4u) {
                gx[0] = NAN; gx[1] = INFINITY; gx[2] = -INFINITY; gx[3] = 3.4028234e38f;
                gx[K] = -3.4028234e38f; gx[K + 1u] = NAN;
                for (size_t k = 0; k < K; ++k) gx[2u * K + k] = 0.0f;
            }
            assert(phase_bitnet_cpu_gemm_t2(w, gx, B * K, gy, B * M, B, cases[ci].wsc) == 0);
            for (size_t b = 0; b < B; ++b) {
                phase_bitnet_cpu_ref_gemv_t2(w, gx + b * K, gr + b * M, cases[ci].wsc);
            }
            for (size_t i = 0; i < B * M; ++i) {
                assert(isfinite(gy[i]) && isfinite(gr[i]) && gy[i] == gr[i]);
            }
            free(gx); free(gy); free(gr);
            phase_bitnet_cpu_t2_free(w);
        }
        /* Negative guard checks on gemm_t2 */
        phase_bitnet_t2_t *gw = phase_bitnet_cpu_t2_new_seeded(16u, 32u, 11u);
        float gx0[32] = {0}, gy0[16] = {0};
        assert(phase_bitnet_cpu_gemm_t2(NULL, gx0, 32u, gy0, 16u, 1u, 1.0f) == -1);
        assert(phase_bitnet_cpu_gemm_t2(gw, gx0, 32u, gy0, 16u, 0u, 1.0f) == 0);
        assert(phase_bitnet_cpu_gemm_t2(gw, gx0, 31u, gy0, 16u, 1u, 1.0f) == -2);
        assert(phase_bitnet_cpu_gemm_t2(gw, gx0, 32u, gy0, 15u, 1u, 1.0f) == -2);
        phase_bitnet_cpu_t2_free(gw);
        printf("[PASS] gemm_t2_cpu_exact_parity (B=1..11, 4-chunk GCD, heap fallback, extreme scales, NaN/Inf)\n");
    }
}

static void test_flash_gqa_standalone(void) {
    uint64_t rng = 0xF1A5460AULL;
    const size_t cfgs[2][5] = {
        { 20u, 5u, 128u, 513u, 640u }, /* fast path hd=128, kv_ratio=4, odd seq=513 */
        { 12u, 4u, 64u,  301u, 320u }, /* general path hd=64, kv_ratio=3, odd seq=301 */
    };
    for (int c = 0; c < 2; c++) {
        size_t H = cfgs[c][0], Hkv = cfgs[c][1], HD = cfgs[c][2], seq = cfgs[c][3], st = cfgs[c][4];
        float *q = (float *)malloc(H * HD * sizeof(float));
        float *k = (float *)malloc(Hkv * st * HD * sizeof(float));
        float *v = (float *)malloc(Hkv * st * HD * sizeof(float));
        float *oc = (float *)malloc(H * HD * sizeof(float));
        float *og = (float *)malloc(H * HD * sizeof(float));
        for (size_t i = 0; i < H * HD; i++) q[i] = t_randf(&rng);
        for (size_t i = 0; i < Hkv * st * HD; i++) {
            k[i] = t_randf(&rng) * 0.5f;
            v[i] = t_randf(&rng) * 0.5f;
        }
        assert(phase_bitnet_cpu_flash_gqa_decode(q, k, v, oc, H, Hkv, HD, seq, st, seq - 1u) == 0);
        assert(phase_bitnet_gpu_flash_gqa_decode(q, k, v, og, H, Hkv, HD, seq, st, seq - 1u) == 0);
        double mx = 0.0;
        for (size_t i = 0; i < H * HD; i++) {
            double d = fabs((double)oc[i] - (double)og[i]);
            if (d > mx) mx = d;
        }
        assert(mx < 1e-5);
        /* Negative guard checks */
        assert(phase_bitnet_cpu_flash_gqa_decode(q, k, v, oc, H, Hkv, 512u, seq, st, 0) == -3);
        assert(phase_bitnet_gpu_flash_gqa_decode(q, k, v, og, H, Hkv, 512u, seq, st, 0) == -3);
        assert(phase_bitnet_gpu_flash_gqa_decode(q, k, v, og, H, Hkv, HD, st + 1u, st, 0) == -4);
        assert(phase_bitnet_gpu_flash_gqa_decode(q, k, v, og, 7u, 3u, HD, seq, st, 0) == -2);

        free(q); free(k); free(v); free(oc); free(og);
        printf("[PASS] flash_gqa_standalone H=%zu Hkv=%zu HD=%zu seq=%zu max_diff=%.2e\n",
               H, Hkv, HD, seq, mx);
    }
}

typedef struct {
    int tid;
    const phase_bitnet_t2_t *t2;
    const phase_bitnet_b1_t *b1;
} ThreadArg;

static void *concurrency_worker(void *arg) {
    ThreadArg *a = (ThreadArg *)arg;
    size_t M = phase_bitnet_cpu_t2_rows(a->t2);
    size_t K = phase_bitnet_cpu_t2_cols(a->t2);
    float *x = (float *)malloc(K * sizeof(float));
    float *yc = (float *)malloc(M * sizeof(float));
    float *yg = (float *)malloc(M * sizeof(float));
    uint64_t rng = 0x7777ULL + (uint64_t)a->tid * 97ULL;
    for (size_t k = 0; k < K; k++) x[k] = t_randf(&rng);

    for (int it = 0; it < 3; it++) {
        phase_bitnet_cpu_gemv_t2(a->t2, x, yc, 0.125f);
        phase_bitnet_gpu_gemv_t2(a->t2, x, yg, 0.125f);
        for (size_t m = 0; m < M; m++) assert(fabs((double)yc[m] - (double)yg[m]) <= 1e-5);
        phase_bitnet_cpu_gemv_b1(a->b1, x, yc, 0.125f);
        phase_bitnet_gpu_gemv_b1(a->b1, x, yg, 0.125f);
        for (size_t m = 0; m < M; m++) assert(fabs((double)yc[m] - (double)yg[m]) <= 1e-5);
    }
    /* Also exercise concurrent batched gemm_t2 under TSan */
    {
        const size_t B = 8u;
        float *xb = (float *)malloc(B * K * sizeof(float));
        float *yb = (float *)malloc(B * M * sizeof(float));
        assert(xb && yb);
        for (size_t b = 0; b < B; ++b) memcpy(xb + b * K, x, K * sizeof(float));
        assert(phase_bitnet_cpu_gemm_t2(a->t2, xb, B * K, yb, B * M, B, 0.125f) == 0);
        phase_bitnet_cpu_ref_gemv_t2(a->t2, x, yc, 0.125f);
        for (size_t b = 0; b < B; ++b) {
            for (size_t m = 0; m < M; ++m) assert(yb[b * M + m] == yc[m]);
        }
        free(xb); free(yb);
    }
    free(x); free(yc); free(yg);
    return NULL;
}

static void test_multithreaded_safety(void) {
    phase_bitnet_t2_t *t2 = phase_bitnet_cpu_t2_new_seeded(256u, 256u, 555u);
    phase_bitnet_b1_t *b1 = phase_bitnet_cpu_b1_new_seeded(256u, 256u, 666u);
    pthread_t th[4];
    ThreadArg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i; args[i].t2 = t2; args[i].b1 = b1;
        assert(pthread_create(&th[i], NULL, concurrency_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    phase_bitnet_cpu_t2_free(t2);
    phase_bitnet_cpu_b1_free(b1);
    printf("[PASS] multithreaded_safety (4 threads x CPU SME2 + Metal 4 GPU)\n");
}

static void test_llm_autoregressive_64(bool full_scale) {
    size_t L   = 2u;
    size_t D   = full_scale ? 2560u : 256u;
    size_t H   = full_scale ? 20u   : 4u;
    size_t Hkv = full_scale ? 5u    : 1u;
    size_t HD  = full_scale ? 128u  : 64u;
    size_t Dff = full_scale ? 6912u : 512u;
    size_t V   = full_scale ? 128256u : 2048u;
    size_t seq0 = full_scale ? 512u : 64u;
    size_t steps = full_scale ? 64u : 16u;
    size_t kv_st = seq0 + steps + 16u;

    uint64_t llm = phase_bitnet_gpu_llm_init(L, D, H, Hkv, HD, Dff, V, seq0, kv_st, 20261213ULL);
    assert(llm != 0u);

    double m[8] = {0};
    int64_t verr = phase_bitnet_gpu_llm_verify_numerics(llm, 42u, seq0 + 1u, m, 8u);
    printf("[INFO] verify_numerics err=%lld max_x=%.2e max_x16=%.2e max_attn=%.2e max_160_200=%.2e max_160_cpu=%.2e max_voff=%.2e guards=%.0f tok_eq=%.0f\n",
           (long long)verr, m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7]);
    assert(verr == 0);

    uint32_t *t160 = (uint32_t *)malloc(steps * sizeof(uint32_t));
    uint32_t *t200 = (uint32_t *)malloc(steps * sizeof(uint32_t));
    uint32_t *tcpu = (uint32_t *)malloc(steps * sizeof(uint32_t));

    /* Run mode 0 (1.60 bpw M5-One16) paired with mode 4 (matched-KV exact CPU FP64 ref) on every step! */
    phase_bitnet_gpu_llm_reset_kv(llm);
    uint32_t cur = 42u;
    size_t match_160_cpu_matched_kv = 0u;
    for (size_t s = 0; s < steps; s++) {
        uint32_t cpu_matched = phase_bitnet_gpu_decode_step(llm, cur, seq0 + 1u + s, 4u);
        cur = phase_bitnet_gpu_decode_step(llm, cur, seq0 + 1u + s, 0u);
        t160[s] = cur;
        if (cpu_matched == cur) match_160_cpu_matched_kv++;
    }

    /* Run mode 1: 2.00 bpw */
    phase_bitnet_gpu_llm_reset_kv(llm);
    cur = 42u;
    for (size_t s = 0; s < steps; s++) {
        cur = phase_bitnet_gpu_decode_step(llm, cur, seq0 + 1u + s, 1u);
        t200[s] = cur;
    }

    /* Run mode 3: CPU exact reference (independent KV) */
    phase_bitnet_gpu_llm_reset_kv(llm);
    cur = 42u;
    for (size_t s = 0; s < steps; s++) {
        cur = phase_bitnet_gpu_decode_step(llm, cur, seq0 + 1u + s, 3u);
        tcpu[s] = cur;
    }

    /* Run mode 2: 1.60 bpw body + FP16 lm_head (4 steps) */
    phase_bitnet_gpu_llm_reset_kv(llm);
    cur = 42u;
    for (size_t s = 0; s < 4u; s++) {
        cur = phase_bitnet_gpu_decode_step(llm, cur, seq0 + 1u + s, 2u);
        assert(cur < V);
    }

    size_t match_160_200 = 0, match_160_cpu_free = 0, match_160_cpu_tf = 0;
    int first_free_diff = -1;
    for (size_t s = 0; s < steps; s++) {
        if (t160[s] == t200[s]) match_160_200++;
        if (t160[s] == tcpu[s]) match_160_cpu_free++;
        else if (first_free_diff < 0) first_free_diff = (int)s;
    }

    /* Also run independent-KV teacher-forced CPU vs GPU 1.60b */
    phase_bitnet_gpu_llm_reset_kv(llm);
    uint32_t tf_in = 42u;
    for (size_t s = 0; s < steps; s++) {
        uint32_t cpu_pred = phase_bitnet_gpu_decode_step(llm, tf_in, seq0 + 1u + s, 3u);
        if (cpu_pred == t160[s]) match_160_cpu_tf++;
        tf_in = t160[s];
    }

    printf("[PASS] autoregressive_%zu (V=%zu): 1.60b==2.00b %zu/%zu (free), 1.60b==CPU %zu/%zu (matched-KV) / %zu/%zu (indep-KV TF) / %zu/%zu (indep-KV free, first_diff=%d)\n",
           steps, V, match_160_200, steps, match_160_cpu_matched_kv, steps, match_160_cpu_tf, steps, match_160_cpu_free, steps, first_free_diff);
    assert(match_160_200 == steps);
    assert(match_160_cpu_matched_kv == steps);

    free(t160); free(t200); free(tcpu);
    phase_bitnet_gpu_llm_free(llm);
}

typedef struct {
    uint64_t handle;
    size_t V;
    size_t seq0;
    int tid;
} LlmRaceArg;

static void *llm_handle_race_worker(void *arg) {
    LlmRaceArg *a = (LlmRaceArg *)arg;
    for (int i = 0; i < 6; i++) {
        uint32_t mode = (uint32_t)((a->tid + i) % 3 == 0 ? 5 : ((a->tid + i) % 3 == 1 ? 0 : 3));
        uint32_t tok = phase_bitnet_gpu_decode_step(a->handle, (uint32_t)((i + 3) % a->V), a->seq0 + 1u + (size_t)(i % 4), mode);
        assert(tok < a->V || tok == UINT32_MAX);
        if ((i & 1) == 1) {
            phase_bitnet_gpu_llm_reset_kv(a->handle);
        }
    }
    return NULL;
}

static void test_v24h_hardening_fwht_and_tsan(void) {
    /* 1. NULL / SIZE_MAX pack & alloc guards (zero struct, no abort) */
    phase_bitnet_t2_t *t_null = phase_bitnet_cpu_t2_pack_i8(NULL, 16u, 16u);
    assert(t_null == NULL);
    assert(phase_bitnet_cpu_t2_rows(t_null) == 0u && phase_bitnet_cpu_t2_cols(t_null) == 0u);
    phase_bitnet_b1_t *b_null = phase_bitnet_cpu_b1_pack_i8(NULL, 16u, 16u);
    assert(b_null == NULL);
    assert(phase_bitnet_cpu_b1_rows(b_null) == 0u && phase_bitnet_cpu_b1_cols(b_null) == 0u);
    assert(phase_bitnet_cpu_t2_new_seeded(SIZE_MAX / 2u, 4u, 1u) == NULL);
    assert(phase_bitnet_cpu_b1_new_seeded(SIZE_MAX / 2u, 4u, 1u) == NULL);

    /* 2. Generational handle table: forged handle, double-free, UAF, invalid modes, unified OOB token */
    assert(phase_bitnet_gpu_decode_step(0ULL, 1u, 1u, 0u) == UINT32_MAX);
    assert(phase_bitnet_gpu_decode_step(0xdeadbeefULL, 1u, 1u, 0u) == UINT32_MAX);
    assert(phase_bitnet_gpu_llm_verify_numerics(0xdeadbeefULL, 1u, 1u, NULL, 0u) == -1);
    phase_bitnet_gpu_llm_reset_kv(0xdeadbeefULL);
    phase_bitnet_gpu_llm_free(0xdeadbeefULL);
    assert(phase_bitnet_gpu_bench_m5(0u, 64u, 5u, NULL, 0u) == -1);

    /* Small HD=64 LLM: mode 5 (FWHT requires HD=128) and mode 6 (invalid) must return UINT32_MAX */
    uint64_t h64 = phase_bitnet_gpu_llm_init(1u, 64u, 4u, 1u, 16u, 64u, 32u, 8u, 16u, 4242ULL);
    assert(h64 != 0ULL);
    assert(phase_bitnet_gpu_decode_step(h64, 5u, 9u, 5u) == UINT32_MAX);
    assert(phase_bitnet_gpu_decode_step(h64, 5u, 9u, 6u) == UINT32_MAX);
    /* Unified OOB token_id >= V across GPU (0,1,2) and CPU (3,4) */
    for (uint32_t m = 0u; m <= 4u; m++) {
        assert(phase_bitnet_gpu_decode_step(h64, 32u, 9u, m) == UINT32_MAX);
        assert(phase_bitnet_gpu_decode_step(h64, 999u, 9u, m) == UINT32_MAX);
    }
    phase_bitnet_gpu_llm_free(h64);
    phase_bitnet_gpu_llm_free(h64); /* double-free must be safe no-op */
    assert(phase_bitnet_gpu_decode_step(h64, 5u, 9u, 0u) == UINT32_MAX); /* UAF rejected */

    /* 3. Wave 5 bitnet_v11 Near-Bent FWHT standalone FlashGQA accuracy on 50x channel outliers + NaN guard */
    {
        uint64_t rng = 0xB17E1124ULL;
        const size_t H = 20u, Hkv = 5u, HD = 128u, seq = 513u, st = 544u;
        float *q = (float *)malloc(H * HD * sizeof(float));
        float *k = (float *)malloc(Hkv * st * HD * sizeof(float));
        float *v = (float *)malloc(Hkv * st * HD * sizeof(float));
        float *oc = (float *)malloc(H * HD * sizeof(float));
        float *ofw = (float *)malloc(H * HD * sizeof(float));
        assert(q && k && v && oc && ofw);
        for (size_t i = 0; i < H * HD; i++) q[i] = t_randf(&rng) * 0.75f;
        for (size_t i = 0; i < Hkv * st * HD; i++) {
            k[i] = t_randf(&rng) * 0.4f;
            v[i] = t_randf(&rng) * 0.4f;
        }
        /* Inject massive 50x 4-channel outliers (classic unrotated INT8 killer!) + tiny 1e-6 channel */
        for (size_t kvh = 0; kvh < Hkv; kvh++) {
            for (size_t s = 0; s < seq; s++) {
                size_t base = (kvh * st + s) * HD;
                k[base + 0u]   = (s & 1u) ? 20.0f : -20.0f;
                k[base + 17u]  = 18.5f;
                k[base + 63u]  = -19.25f;
                k[base + 127u] = 21.0f;
                v[base + 0u]   = -17.5f;
                v[base + 17u]  = (s & 1u) ? 19.0f : -19.0f;
                v[base + 63u]  = 16.0f;
                v[base + 127u] = -20.5f;
                v[base + 5u]   = 1e-6f;
            }
        }
        assert(phase_bitnet_cpu_flash_gqa_decode(q, k, v, oc, H, Hkv, HD, seq, st, seq - 1u) == 0);
        assert(phase_bitnet_gpu_flash_gqa_q8_fwht_decode(q, k, v, ofw, H, Hkv, HD, seq, st) == 0);
        double dot_p = 0.0, n1 = 0.0, n2 = 0.0, max_err = 0.0;
        for (size_t i = 0; i < H * HD; i++) {
            assert(isfinite(ofw[i]));
            dot_p += (double)oc[i] * (double)ofw[i];
            n1 += (double)oc[i] * (double)oc[i];
            n2 += (double)ofw[i] * (double)ofw[i];
            double d = fabs((double)oc[i] - (double)ofw[i]);
            if (d > max_err) max_err = d;
        }
        double cos_sim = dot_p / (sqrt(n1) * sqrt(n2));
        assert(cos_sim >= 0.9999);
        /* Guard checks: head_dim != 128, NULL, seq > stride, bad GQA ratio, size_t overflow */
        assert(phase_bitnet_gpu_flash_gqa_q8_fwht_decode(q, k, v, ofw, H, Hkv, 64u, seq, st) == -3);
        assert(phase_bitnet_gpu_flash_gqa_q8_fwht_decode(NULL, k, v, ofw, H, Hkv, HD, seq, st) == -1);
        assert(phase_bitnet_gpu_flash_gqa_q8_fwht_decode(q, k, v, ofw, H, Hkv, HD, st + 1u, st) == -4);
        assert(phase_bitnet_gpu_flash_gqa_q8_fwht_decode(q, k, v, ofw, 7u, 3u, HD, seq, st) == -2);
        assert(phase_bitnet_gpu_flash_gqa_decode(q, k, v, ofw, (size_t)UINT32_MAX, (size_t)UINT32_MAX, 128u, 1u, (size_t)UINT32_MAX, 0u) == -5);
        assert(phase_bitnet_gpu_flash_gqa_q8_fwht_decode(q, k, v, ofw, (size_t)UINT32_MAX, (size_t)UINT32_MAX, 128u, 1u, (size_t)UINT32_MAX) == -5);

        /* Pre-add NaN/Inf sanitization check on FWHT path */
        q[3] = NAN;
        k[7] = INFINITY;
        v[11] = -INFINITY;
        assert(phase_bitnet_gpu_flash_gqa_q8_fwht_decode(q, k, v, ofw, H, Hkv, HD, seq, st) == 0);
        for (size_t i = 0; i < H * HD; i++) assert(isfinite(ofw[i]));

        free(q); free(k); free(v); free(oc); free(ofw);
        printf("[PASS] v24h_fwht_v11_outliers_and_nan_guard (H=%zu Hkv=%zu seq=%zu cos=%.6f max_err=%.4f)\n",
               H, Hkv, seq, cos_sim, max_err);
    }

    /* 4. Mode 5 (Near-Bent FWHT INT8 KV) autoregressive decode on both kv_ratio=4 (BLK4) and kv_ratio=2 */
    for (int cfg = 0; cfg < 2; cfg++) {
        size_t H = (cfg == 0) ? 4u : 2u;
        size_t D = H * 128u;
        uint64_t h128 = phase_bitnet_gpu_llm_init(2u, D, H, 1u, 128u, 512u, 256u, 32u, 64u, 9001ULL + (uint64_t)cfg);
        assert(h128 != 0ULL);
        uint32_t run1[6], run2[6];
        uint32_t cur = 17u;
        for (size_t s = 0; s < 6u; s++) {
            cur = phase_bitnet_gpu_decode_step(h128, cur, 33u + s, 5u);
            assert(cur < 256u);
            run1[s] = cur;
        }
        phase_bitnet_gpu_llm_reset_kv(h128);
        cur = 17u;
        for (size_t s = 0; s < 6u; s++) {
            cur = phase_bitnet_gpu_decode_step(h128, cur, 33u + s, 5u);
            assert(cur == run1[s]);
            run2[s] = cur;
        }
        (void)run2;
        assert(phase_bitnet_gpu_decode_step(h128, 256u, 40u, 5u) == UINT32_MAX);
        phase_bitnet_gpu_llm_free(h128);
    }

    /* 4b. Mode 5 (Near-Bent FWHT INT8 KV) 64-token teacher-forced parity vs FP16 KV + reset determinism */
    {
        const size_t V = 4096u, steps = 64u, seq0 = 32u;
        uint64_t h64 = phase_bitnet_gpu_llm_init(2u, 512u, 4u, 1u, 128u, 1024u, V, seq0, seq0 + steps + 8u, 55555ULL);
        assert(h64 != 0ULL);
        uint32_t fp16_tok[64], fwht_tok[64], fwht_det[64];
        uint32_t cur = 42u;
        for (size_t s = 0; s < steps; s++) {
            cur = phase_bitnet_gpu_decode_step(h64, cur, seq0 + 1u + s, 0u);
            assert(cur < V);
            fp16_tok[s] = cur;
        }
        phase_bitnet_gpu_llm_reset_kv(h64);
        size_t agree = 0u;
        for (size_t s = 0; s < steps; s++) {
            uint32_t tin = (s == 0u) ? 42u : fp16_tok[s - 1u];
            uint32_t tok = phase_bitnet_gpu_decode_step(h64, tin, seq0 + 1u + s, 5u);
            assert(tok < V);
            fwht_tok[s] = tok;
            if (tok == fp16_tok[s]) agree++;
        }
        phase_bitnet_gpu_llm_reset_kv(h64);
        for (size_t s = 0; s < steps; s++) {
            uint32_t tin = (s == 0u) ? 42u : fp16_tok[s - 1u];
            fwht_det[s] = phase_bitnet_gpu_decode_step(h64, tin, seq0 + 1u + s, 5u);
            assert(fwht_det[s] == fwht_tok[s]);
        }
        assert(agree >= 55u);
        printf("[PASS] v24h_mode5_fwht_64tok_parity (V=%zu teacher_forced_vs_fp16=%zu/%zu det=64/64)\n",
               V, agree, steps);
        phase_bitnet_gpu_llm_free(h64);
    }

    /* 5. Concurrent same-handle decode + reset + mid-flight free under TSan */
    {
        uint64_t h = phase_bitnet_gpu_llm_init(1u, 512u, 4u, 1u, 128u, 512u, 128u, 16u, 32u, 77777ULL);
        assert(h != 0ULL);
        pthread_t th[4];
        LlmRaceArg args[4];
        for (int i = 0; i < 4; i++) {
            args[i].handle = h; args[i].V = 128u; args[i].seq0 = 16u; args[i].tid = i;
            assert(pthread_create(&th[i], NULL, llm_handle_race_worker, &args[i]) == 0);
        }
        /* Free handle mid-flight after launching workers to prove generational ref-safe serialization */
        phase_bitnet_gpu_llm_free(h);
        for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
        assert(phase_bitnet_gpu_decode_step(h, 1u, 17u, 0u) == UINT32_MAX);
        printf("[PASS] v24h_hardening_handles_mode5_and_concurrent_free_tsan\n");
    }
}

int main(int argc, char **argv) {
    bool full_scale = true;
    if (argc > 1 && strcmp(argv[1], "--fast") == 0) {
        full_scale = false;
    }

    test_embedded_metal_parity(argc > 0 ? argv[0] : NULL);
    test_unbiased_trit5_uniformity();
    test_t2_and_b1_exact_parity();
    test_flash_gqa_standalone();
    test_multithreaded_safety();
    test_llm_autoregressive_64(full_scale);
    test_v24h_hardening_fwht_and_tsan();

    int64_t live_allocs = phase_bitnet_cpu_live_allocs();
    int64_t live_bytes = phase_bitnet_cpu_live_bytes();
    printf("[PASS] deterministic_alloc_balance: live_allocs=%lld live_bytes=%lld\n",
           (long long)live_allocs, (long long)live_bytes);
    assert(live_allocs == 0 && live_bytes == 0);
    return 0;
}
