#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_gfx_shading_simd.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;

static uint32_t rng_u32(void) {
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
}

static float rng_f32(float lo, float hi) {
    float t = (float)(rng_u32() & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * t;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median5(double v[5]) {
    double tmp[5];
    memcpy(tmp, v, sizeof(tmp));
    qsort(tmp, 5, sizeof(double), cmp_double);
    return tmp[2];
}

static uint64_t fnv1a_quantized(const float *data, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        int32_t q = (int32_t)lrintf(data[i] * 1000.0f);
        uint32_t u = (uint32_t)q;
        h ^= (uint64_t)(u & 0xFFu);        h *= 1099511628211ULL;
        h ^= (uint64_t)((u >> 8) & 0xFFu); h *= 1099511628211ULL;
        h ^= (uint64_t)((u >> 16) & 0xFFu); h *= 1099511628211ULL;
        h ^= (uint64_t)((u >> 24) & 0xFFu); h *= 1099511628211ULL;
    }
    return h;
}

static float *alloc_f32(size_t n) {
    if (n == 0) n = 1;
    void *p = NULL;
    size_t bytes = n * sizeof(float);
    size_t aligned = (bytes + 63u) & ~(size_t)63u;
    if (posix_memalign(&p, 64, aligned) != 0) {
        fprintf(stderr, "alloc_f32 failed\n");
        exit(1);
    }
    return (float *)p;
}

static uint16_t *alloc_u16(size_t n) {
    if (n == 0) n = 1;
    void *p = NULL;
    size_t bytes = n * sizeof(uint16_t);
    size_t aligned = (bytes + 63u) & ~(size_t)63u;
    if (posix_memalign(&p, 64, aligned) != 0) {
        fprintf(stderr, "alloc_u16 failed\n");
        exit(1);
    }
    return (uint16_t *)p;
}

static void init_pbr_data(size_t n, float *nx, float *ny, float *nz,
                          float *vx, float *vy, float *vz,
                          float *ar, float *ag, float *ab,
                          float *met, float *rgh) {
    for (size_t i = 0; i < n; ++i) {
        float x = rng_f32(-1.0f, 1.0f);
        float y = rng_f32(-1.0f, 1.0f);
        float z = rng_f32(0.1f, 1.0f);
        float inv = 1.0f / sqrtf(x * x + y * y + z * z);
        nx[i] = x * inv; ny[i] = y * inv; nz[i] = z * inv;

        float ex = rng_f32(-1.0f, 1.0f);
        float ey = rng_f32(-1.0f, 1.0f);
        float ez = rng_f32(0.1f, 1.0f);
        float einv = 1.0f / sqrtf(ex * ex + ey * ey + ez * ez);
        vx[i] = ex * einv; vy[i] = ey * einv; vz[i] = ez * einv;

        ar[i] = rng_f32(0.05f, 1.0f);
        ag[i] = rng_f32(0.05f, 1.0f);
        ab[i] = rng_f32(0.05f, 1.0f);
        met[i] = rng_f32(0.0f, 1.0f);
        rgh[i] = rng_f32(0.05f, 1.0f);
    }
}

static void init_bones(float *bones, size_t num_bones) {
    for (size_t b = 0; b < num_bones; ++b) {
        float ang = (float)b * 0.17f;
        float ca = cosf(ang), sa = sinf(ang);
        float *m = bones + b * 12u;
        m[0] = ca;   m[1] = -sa;  m[2] = 0.0f; m[3] = rng_f32(-2.0f, 2.0f);
        m[4] = sa;   m[5] = ca;   m[6] = 0.0f; m[7] = rng_f32(-2.0f, 2.0f);
        m[8] = 0.0f; m[9] = 0.0f; m[10] = 1.0f; m[11] = rng_f32(-2.0f, 2.0f);
    }
}

static void init_skin_data(size_t n, size_t num_bones,
                           float *px, float *py, float *pz,
                           float *nx, float *ny, float *nz,
                           uint16_t *b0, uint16_t *b1,
                           uint16_t *b2, uint16_t *b3,
                           float *w0, float *w1, float *w2, float *w3) {
    for (size_t i = 0; i < n; ++i) {
        px[i] = rng_f32(-10.0f, 10.0f);
        py[i] = rng_f32(-10.0f, 10.0f);
        pz[i] = rng_f32(-10.0f, 10.0f);

        float x = rng_f32(-1.0f, 1.0f);
        float y = rng_f32(-1.0f, 1.0f);
        float z = rng_f32(-1.0f, 1.0f);
        float inv = 1.0f / sqrtf(x * x + y * y + z * z + 1e-6f);
        nx[i] = x * inv; ny[i] = y * inv; nz[i] = z * inv;

        b0[i] = (uint16_t)(rng_u32() % num_bones);
        b1[i] = (uint16_t)(rng_u32() % num_bones);
        b2[i] = (uint16_t)(rng_u32() % num_bones);
        b3[i] = (uint16_t)(rng_u32() % num_bones);

        float rw0 = rng_f32(0.1f, 1.0f);
        float rw1 = rng_f32(0.1f, 1.0f);
        float rw2 = rng_f32(0.05f, 0.5f);
        float rw3 = rng_f32(0.05f, 0.5f);
        float s = 1.0f / (rw0 + rw1 + rw2 + rw3);
        w0[i] = rw0 * s;
        w1[i] = rw1 * s;
        w2[i] = rw2 * s;
        w3[i] = rw3 * s;
    }
}

static int test_edge_sizes(void) {
    const size_t sizes[] = {0, 1, 3, 7, 15, 16, 17, 63, 64, 65, 257};
    const size_t num_sizes = sizeof(sizes) / sizeof(sizes[0]);
    const float tol = 1e-4f;
    const size_t num_bones = 16;
    float *bones = alloc_f32(num_bones * 12u);
    init_bones(bones, num_bones);

    float lx = 0.57735027f, ly = 0.57735027f, lz = 0.57735027f;
    float lr = 3.0f, lg = 2.8f, lb = 2.5f;

    float worst_pbr = 0.0f, worst_skin = 0.0f, worst_fbm = 0.0f;

    for (size_t s = 0; s < num_sizes; ++s) {
        size_t n = sizes[s];

        /* 1. PBR */
        float *nx = alloc_f32(n), *ny = alloc_f32(n), *nz = alloc_f32(n);
        float *vx = alloc_f32(n), *vy = alloc_f32(n), *vz = alloc_f32(n);
        float *ar = alloc_f32(n), *ag = alloc_f32(n), *ab = alloc_f32(n);
        float *met = alloc_f32(n), *rgh = alloc_f32(n);
        float *or_ref = alloc_f32(n), *og_ref = alloc_f32(n), *ob_ref = alloc_f32(n);
        float *or_vec = alloc_f32(n), *og_vec = alloc_f32(n), *ob_vec = alloc_f32(n);

        init_pbr_data(n, nx, ny, nz, vx, vy, vz, ar, ag, ab, met, rgh);
        phase_pbr_shade_batch_scalar(nx, ny, nz, vx, vy, vz, ar, ag, ab, met, rgh,
                                     lx, ly, lz, lr, lg, lb,
                                     or_ref, og_ref, ob_ref, n);
        phase_pbr_shade_batch_f32(nx, ny, nz, vx, vy, vz, ar, ag, ab, met, rgh,
                                  lx, ly, lz, lr, lg, lb,
                                  or_vec, og_vec, ob_vec, n);
        for (size_t i = 0; i < n; ++i) {
            float er = fabsf(or_ref[i] - or_vec[i]);
            float eg = fabsf(og_ref[i] - og_vec[i]);
            float eb = fabsf(ob_ref[i] - ob_vec[i]);
            if (er > worst_pbr) worst_pbr = er;
            if (eg > worst_pbr) worst_pbr = eg;
            if (eb > worst_pbr) worst_pbr = eb;
        }
        free(nx); free(ny); free(nz); free(vx); free(vy); free(vz);
        free(ar); free(ag); free(ab); free(met); free(rgh);
        free(or_ref); free(og_ref); free(ob_ref);
        free(or_vec); free(og_vec); free(ob_vec);

        /* 2. LBS4 Skinning */
        float *px = alloc_f32(n), *py = alloc_f32(n), *pz = alloc_f32(n);
        float *snx = alloc_f32(n), *sny = alloc_f32(n), *snz = alloc_f32(n);
        uint16_t *b0 = alloc_u16(n), *b1 = alloc_u16(n);
        uint16_t *b2 = alloc_u16(n), *b3 = alloc_u16(n);
        float *w0 = alloc_f32(n), *w1 = alloc_f32(n);
        float *w2 = alloc_f32(n), *w3 = alloc_f32(n);
        float *opx_r = alloc_f32(n), *opy_r = alloc_f32(n), *opz_r = alloc_f32(n);
        float *onx_r = alloc_f32(n), *ony_r = alloc_f32(n), *onz_r = alloc_f32(n);
        float *opx_v = alloc_f32(n), *opy_v = alloc_f32(n), *opz_v = alloc_f32(n);
        float *onx_v = alloc_f32(n), *ony_v = alloc_f32(n), *onz_v = alloc_f32(n);

        init_skin_data(n, num_bones, px, py, pz, snx, sny, snz,
                       b0, b1, b2, b3, w0, w1, w2, w3);
        phase_skin_lbs4_scalar(px, py, pz, snx, sny, snz, b0, b1, b2, b3,
                               w0, w1, w2, w3, bones, num_bones,
                               opx_r, opy_r, opz_r, onx_r, ony_r, onz_r, n);
        phase_skin_lbs4_f32(px, py, pz, snx, sny, snz, b0, b1, b2, b3,
                            w0, w1, w2, w3, bones, num_bones,
                            opx_v, opy_v, opz_v, onx_v, ony_v, onz_v, n);
        for (size_t i = 0; i < n; ++i) {
            float e0 = fabsf(opx_r[i] - opx_v[i]);
            float e1 = fabsf(opy_r[i] - opy_v[i]);
            float e2 = fabsf(opz_r[i] - opz_v[i]);
            float e3 = fabsf(onx_r[i] - onx_v[i]);
            float e4 = fabsf(ony_r[i] - ony_v[i]);
            float e5 = fabsf(onz_r[i] - onz_v[i]);
            if (e0 > worst_skin) worst_skin = e0;
            if (e1 > worst_skin) worst_skin = e1;
            if (e2 > worst_skin) worst_skin = e2;
            if (e3 > worst_skin) worst_skin = e3;
            if (e4 > worst_skin) worst_skin = e4;
            if (e5 > worst_skin) worst_skin = e5;
        }
        free(px); free(py); free(pz); free(snx); free(sny); free(snz);
        free(b0); free(b1); free(b2); free(b3);
        free(w0); free(w1); free(w2); free(w3);
        free(opx_r); free(opy_r); free(opz_r);
        free(onx_r); free(ony_r); free(onz_r);
        free(opx_v); free(opy_v); free(opz_v);
        free(onx_v); free(ony_v); free(onz_v);

        /* 3. fBm 2D (n x 3 grid) */
        size_t h = 3;
        size_t total = n * h;
        float *fbm_r = alloc_f32(total);
        float *fbm_v = alloc_f32(total);
        phase_fbm2d_grid_scalar(fbm_r, n, h, 0.03125f, 1337u);
        phase_fbm2d_grid_f32(fbm_v, n, h, 0.03125f, 1337u);
        for (size_t i = 0; i < total; ++i) {
            float e = fabsf(fbm_r[i] - fbm_v[i]);
            if (e > worst_fbm) worst_fbm = e;
        }
        free(fbm_r);
        free(fbm_v);
    }

    free(bones);

    printf("EDGE TESTS: PBR max_abs_err=%.3e | SKIN max_abs_err=%.3e | FBM max_abs_err=%.3e\n",
           (double)worst_pbr, (double)worst_skin, (double)worst_fbm);
    if (worst_pbr >= tol || worst_skin >= tol || worst_fbm >= tol) {
        fprintf(stderr, "FAIL: edge test error exceeded %.1e\n", (double)tol);
        return 1;
    }
    return 0;
}

int main(void) {
    printf("Phase GFX Shading SIMD | ISA: %s | Default Threads: %u\n",
           phase_gfx_shading_isa_name(), phase_gfx_shading_default_threads());

    if (test_edge_sizes() != 0) {
        phase_gfx_shading_pool_shutdown();
        return 1;
    }

    int failed = 0;

    /* Benchmark 1: PBR Deferred Shading (N = 524,288, 1024x512) */
    {
        const size_t n = 524288u;
        float *nx = alloc_f32(n), *ny = alloc_f32(n), *nz = alloc_f32(n);
        float *vx = alloc_f32(n), *vy = alloc_f32(n), *vz = alloc_f32(n);
        float *ar = alloc_f32(n), *ag = alloc_f32(n), *ab = alloc_f32(n);
        float *met = alloc_f32(n), *rgh = alloc_f32(n);
        float *or_r = alloc_f32(n), *og_r = alloc_f32(n), *ob_r = alloc_f32(n);
        float *or_v = alloc_f32(n), *og_v = alloc_f32(n), *ob_v = alloc_f32(n);
        init_pbr_data(n, nx, ny, nz, vx, vy, vz, ar, ag, ab, met, rgh);

        float lx = 0.57735027f, ly = 0.57735027f, lz = 0.57735027f;
        float lr = 3.0f, lg = 2.8f, lb = 2.5f;

        /* Warmup */
        phase_pbr_shade_batch_scalar(nx, ny, nz, vx, vy, vz, ar, ag, ab, met, rgh,
                                     lx, ly, lz, lr, lg, lb, or_r, og_r, ob_r, n);
        phase_pbr_shade_batch_f32(nx, ny, nz, vx, vy, vz, ar, ag, ab, met, rgh,
                                  lx, ly, lz, lr, lg, lb, or_v, og_v, ob_v, n);

        double t_scalar[5], t_simd[5];
        for (int r = 0; r < 5; ++r) {
            double t0 = now_ms();
            phase_pbr_shade_batch_scalar(nx, ny, nz, vx, vy, vz, ar, ag, ab, met, rgh,
                                         lx, ly, lz, lr, lg, lb, or_r, og_r, ob_r, n);
            t_scalar[r] = now_ms() - t0;

            double t1 = now_ms();
            phase_pbr_shade_batch_f32(nx, ny, nz, vx, vy, vz, ar, ag, ab, met, rgh,
                                      lx, ly, lz, lr, lg, lb, or_v, og_v, ob_v, n);
            t_simd[r] = now_ms() - t1;
        }

        float max_err = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            float er = fabsf(or_r[i] - or_v[i]);
            float eg = fabsf(og_r[i] - og_v[i]);
            float eb = fabsf(ob_r[i] - ob_v[i]);
            if (er > max_err) max_err = er;
            if (eg > max_err) max_err = eg;
            if (eb > max_err) max_err = eb;
        }
        if (max_err >= 1e-4f) failed = 1;

        double ms_s = median5(t_scalar);
        double ms_v = median5(t_simd);
        double mpx_s = (double)n / (ms_s * 1000.0);
        double mpx_v = (double)n / (ms_v * 1000.0);
        uint64_t ck_s = fnv1a_quantized(or_r, n) ^ fnv1a_quantized(og_r, n) ^ fnv1a_quantized(ob_r, n);
        uint64_t ck_v = fnv1a_quantized(or_v, n) ^ fnv1a_quantized(og_v, n) ^ fnv1a_quantized(ob_v, n);

        printf("BENCH PBR (N=524288): scalar=%.3f ms (%.2f Mpx/s) | simd+par=%.3f ms (%.2f Mpx/s) | speedup=%.2fx | max_err=%.3e | ck_scalar=0x%016llx | ck_simd=0x%016llx\n",
               ms_s, mpx_s, ms_v, mpx_v, ms_s / ms_v, (double)max_err,
               (unsigned long long)ck_s, (unsigned long long)ck_v);

        free(nx); free(ny); free(nz); free(vx); free(vy); free(vz);
        free(ar); free(ag); free(ab); free(met); free(rgh);
        free(or_r); free(og_r); free(ob_r);
        free(or_v); free(og_v); free(ob_v);
    }

    /* Benchmark 2: 4-Bone Skeletal Skinning (N = 262,144 vertices, 64 bones) */
    {
        const size_t n = 262144u;
        const size_t num_bones = 64u;
        float *bones = alloc_f32(num_bones * 12u);
        init_bones(bones, num_bones);

        float *px = alloc_f32(n), *py = alloc_f32(n), *pz = alloc_f32(n);
        float *nx = alloc_f32(n), *ny = alloc_f32(n), *nz = alloc_f32(n);
        uint16_t *b0 = alloc_u16(n), *b1 = alloc_u16(n);
        uint16_t *b2 = alloc_u16(n), *b3 = alloc_u16(n);
        float *w0 = alloc_f32(n), *w1 = alloc_f32(n);
        float *w2 = alloc_f32(n), *w3 = alloc_f32(n);
        float *opx_r = alloc_f32(n), *opy_r = alloc_f32(n), *opz_r = alloc_f32(n);
        float *onx_r = alloc_f32(n), *ony_r = alloc_f32(n), *onz_r = alloc_f32(n);
        float *opx_v = alloc_f32(n), *opy_v = alloc_f32(n), *opz_v = alloc_f32(n);
        float *onx_v = alloc_f32(n), *ony_v = alloc_f32(n), *onz_v = alloc_f32(n);
        init_skin_data(n, num_bones, px, py, pz, nx, ny, nz,
                       b0, b1, b2, b3, w0, w1, w2, w3);

        phase_skin_lbs4_scalar(px, py, pz, nx, ny, nz, b0, b1, b2, b3,
                               w0, w1, w2, w3, bones, num_bones,
                               opx_r, opy_r, opz_r, onx_r, ony_r, onz_r, n);
        phase_skin_lbs4_f32(px, py, pz, nx, ny, nz, b0, b1, b2, b3,
                            w0, w1, w2, w3, bones, num_bones,
                            opx_v, opy_v, opz_v, onx_v, ony_v, onz_v, n);

        double t_scalar[5], t_simd[5];
        for (int r = 0; r < 5; ++r) {
            double t0 = now_ms();
            phase_skin_lbs4_scalar(px, py, pz, nx, ny, nz, b0, b1, b2, b3,
                                   w0, w1, w2, w3, bones, num_bones,
                                   opx_r, opy_r, opz_r, onx_r, ony_r, onz_r, n);
            t_scalar[r] = now_ms() - t0;

            double t1 = now_ms();
            phase_skin_lbs4_f32(px, py, pz, nx, ny, nz, b0, b1, b2, b3,
                                w0, w1, w2, w3, bones, num_bones,
                                opx_v, opy_v, opz_v, onx_v, ony_v, onz_v, n);
            t_simd[r] = now_ms() - t1;
        }

        float max_err = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            float e0 = fabsf(opx_r[i] - opx_v[i]);
            float e1 = fabsf(opy_r[i] - opy_v[i]);
            float e2 = fabsf(opz_r[i] - opz_v[i]);
            float e3 = fabsf(onx_r[i] - onx_v[i]);
            float e4 = fabsf(ony_r[i] - ony_v[i]);
            float e5 = fabsf(onz_r[i] - onz_v[i]);
            if (e0 > max_err) max_err = e0;
            if (e1 > max_err) max_err = e1;
            if (e2 > max_err) max_err = e2;
            if (e3 > max_err) max_err = e3;
            if (e4 > max_err) max_err = e4;
            if (e5 > max_err) max_err = e5;
        }
        if (max_err >= 1e-4f) failed = 1;

        double ms_s = median5(t_scalar);
        double ms_v = median5(t_simd);
        double mv_s = (double)n / (ms_s * 1000.0);
        double mv_v = (double)n / (ms_v * 1000.0);
        uint64_t ck_s = fnv1a_quantized(opx_r, n) ^ fnv1a_quantized(opy_r, n) ^ fnv1a_quantized(opz_r, n);
        uint64_t ck_v = fnv1a_quantized(opx_v, n) ^ fnv1a_quantized(opy_v, n) ^ fnv1a_quantized(opz_v, n);

        printf("BENCH LBS4 (N=262144, bones=64): scalar=%.3f ms (%.2f Mverts/s) | simd+par=%.3f ms (%.2f Mverts/s) | speedup=%.2fx | max_err=%.3e | ck_scalar=0x%016llx | ck_simd=0x%016llx\n",
               ms_s, mv_s, ms_v, mv_v, ms_s / ms_v, (double)max_err,
               (unsigned long long)ck_s, (unsigned long long)ck_v);

        free(bones);
        free(px); free(py); free(pz); free(nx); free(ny); free(nz);
        free(b0); free(b1); free(b2); free(b3);
        free(w0); free(w1); free(w2); free(w3);
        free(opx_r); free(opy_r); free(opz_r);
        free(onx_r); free(ony_r); free(onz_r);
        free(opx_v); free(opy_v); free(opz_v);
        free(onx_v); free(ony_v); free(onz_v);
    }

    /* Benchmark 3: 4-Octave 2D fBm Terrain Noise (1024x512 = 524,288 texels) */
    {
        const size_t w = 1024u, h = 512u, n = w * h;
        float *out_r = alloc_f32(n);
        float *out_v = alloc_f32(n);

        phase_fbm2d_grid_scalar(out_r, w, h, 0.015625f, 4242u);
        phase_fbm2d_grid_f32(out_v, w, h, 0.015625f, 4242u);

        double t_scalar[5], t_simd[5];
        for (int r = 0; r < 5; ++r) {
            double t0 = now_ms();
            phase_fbm2d_grid_scalar(out_r, w, h, 0.015625f, 4242u);
            t_scalar[r] = now_ms() - t0;

            double t1 = now_ms();
            phase_fbm2d_grid_f32(out_v, w, h, 0.015625f, 4242u);
            t_simd[r] = now_ms() - t1;
        }

        float max_err = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            float e = fabsf(out_r[i] - out_v[i]);
            if (e > max_err) max_err = e;
        }
        if (max_err >= 1e-4f) failed = 1;

        double ms_s = median5(t_scalar);
        double ms_v = median5(t_simd);
        double mt_s = (double)n / (ms_s * 1000.0);
        double mt_v = (double)n / (ms_v * 1000.0);
        uint64_t ck_s = fnv1a_quantized(out_r, n);
        uint64_t ck_v = fnv1a_quantized(out_v, n);

        printf("BENCH FBM2D (1024x512=524288): scalar=%.3f ms (%.2f Mtex/s) | simd+par=%.3f ms (%.2f Mtex/s) | speedup=%.2fx | max_err=%.3e | ck_scalar=0x%016llx | ck_simd=0x%016llx\n",
               ms_s, mt_s, ms_v, mt_v, ms_s / ms_v, (double)max_err,
               (unsigned long long)ck_s, (unsigned long long)ck_v);

        free(out_r);
        free(out_v);
    }

    phase_gfx_shading_pool_shutdown();
    if (failed) {
        fprintf(stderr, "OVERALL: FAIL\n");
        return 1;
    }
    printf("OVERALL: PASS\n");
    return 0;
}
