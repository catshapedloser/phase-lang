#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_gfx_meshlet_simd.h"

#include <math.h>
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
    float t = (float)(rng_u32() & 0x00FFFFFFu) / (float)0x01000000u;
    return lo + t * (hi - lo);
}

static uint64_t fnv1a_64_bytes(uint64_t h, const void *data, size_t nbytes) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0u; i < nbytes; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t fnv1a_init(void) {
    return 14695981039346656037ULL;
}

static void *xaligned_alloc(size_t align, size_t bytes) {
    void *ptr = NULL;
    size_t sz = (bytes == 0u) ? align : bytes;
    if (posix_memalign(&ptr, align, sz) != 0 || ptr == NULL) {
        fprintf(stderr, "posix_memalign failed (%zu bytes)\n", sz);
        exit(2);
    }
    return ptr;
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
    qsort(tmp, 5u, sizeof(double), cmp_double);
    return tmp[2];
}

static void init_frustum_planes(float planes[24]) {
    /* Axis-aligned normalized box frustum around [-50, 50]^3 */
    const float raw[24] = {
         1.0f,  0.0f,  0.0f, 50.0f,
        -1.0f,  0.0f,  0.0f, 50.0f,
         0.0f,  1.0f,  0.0f, 50.0f,
         0.0f, -1.0f,  0.0f, 50.0f,
         0.0f,  0.0f,  1.0f, 50.0f,
         0.0f,  0.0f, -1.0f, 50.0f
    };
    memcpy(planes, raw, sizeof(raw));
}

static void init_meshlets(
    size_t n,
    float *cx, float *cy, float *cz, float *rad,
    float *cnx, float *cny, float *cnz, float *cut
) {
    rng_state = 0x123456789ABCDEF0ULL;
    for (size_t i = 0u; i < n; ++i) {
        cx[i] = rng_f32(-80.0f, 80.0f);
        cy[i] = rng_f32(-80.0f, 80.0f);
        cz[i] = rng_f32(-80.0f, 80.0f);
        rad[i] = rng_f32(0.5f, 8.0f);
        float nx = rng_f32(-1.0f, 1.0f);
        float ny = rng_f32(-1.0f, 1.0f);
        float nz = rng_f32(-1.0f, 1.0f);
        float len = sqrtf(nx * nx + ny * ny + nz * nz);
        if (len < 1e-6f) { nx = 0.0f; ny = 0.0f; nz = 1.0f; len = 1.0f; }
        cnx[i] = nx / len;
        cny[i] = ny / len;
        cnz[i] = nz / len;
        /* Include some >= 1.0f disabled-cone cases */
        cut[i] = (i % 13u == 0u) ? 1.0f : rng_f32(-0.5f, 0.9f);
    }
}

static void init_bones(
    size_t B,
    float *qr_x, float *qr_y, float *qr_z, float *qr_w,
    float *qd_x, float *qd_y, float *qd_z, float *qd_w
) {
    rng_state = 0x0FEDCBA987654321ULL;
    for (size_t b = 0u; b < B; ++b) {
        float ax = rng_f32(-1.0f, 1.0f);
        float ay = rng_f32(-1.0f, 1.0f);
        float az = rng_f32(-1.0f, 1.0f);
        float al = sqrtf(ax * ax + ay * ay + az * az);
        if (al < 1e-6f) { ax = 0.0f; ay = 1.0f; az = 0.0f; al = 1.0f; }
        ax /= al; ay /= al; az /= al;
        float ang = rng_f32(-2.0f, 2.0f);
        float s = sinf(0.5f * ang);
        float c = cosf(0.5f * ang);
        /* Deliberately flip sign on odd bones to test antipodal hemisphere alignment */
        float sign = (b & 1u) ? -1.0f : 1.0f;
        float rx = sign * ax * s;
        float ry = sign * ay * s;
        float rz = sign * az * s;
        float rw = sign * c;

        float tx = rng_f32(-3.0f, 3.0f);
        float ty = rng_f32(-3.0f, 3.0f);
        float tz = rng_f32(-3.0f, 3.0f);
        /* qd = 0.5 * (t, 0) * qr */
        float dx = 0.5f * (tx * rw + ty * rz - tz * ry);
        float dy = 0.5f * (ty * rw + tz * rx - tx * rz);
        float dz = 0.5f * (tz * rw + tx * ry - ty * rx);
        float dw = -0.5f * (tx * rx + ty * ry + tz * rz);

        qr_x[b] = rx; qr_y[b] = ry; qr_z[b] = rz; qr_w[b] = rw;
        qd_x[b] = dx; qd_y[b] = dy; qd_z[b] = dz; qd_w[b] = dw;
    }
}

static void init_vertices(
    size_t n, size_t B,
    float *px, float *py, float *pz,
    float *nx, float *ny, float *nz,
    uint16_t *b0, uint16_t *b1, uint16_t *b2, uint16_t *b3,
    float *w0, float *w1, float *w2, float *w3
) {
    rng_state = 0xCAFEBABE11223344ULL;
    for (size_t i = 0u; i < n; ++i) {
        px[i] = rng_f32(-5.0f, 5.0f);
        py[i] = rng_f32(-5.0f, 5.0f);
        pz[i] = rng_f32(-5.0f, 5.0f);
        float vx = rng_f32(-1.0f, 1.0f);
        float vy = rng_f32(-1.0f, 1.0f);
        float vz = rng_f32(-1.0f, 1.0f);
        float vl = sqrtf(vx * vx + vy * vy + vz * vz);
        if (vl < 1e-6f) { vx = 0.0f; vy = 1.0f; vz = 0.0f; vl = 1.0f; }
        nx[i] = vx / vl; ny[i] = vy / vl; nz[i] = vz / vl;

        b0[i] = (uint16_t)(rng_u32() % B);
        b1[i] = (uint16_t)(rng_u32() % B);
        b2[i] = (uint16_t)(rng_u32() % B);
        b3[i] = (uint16_t)(rng_u32() % B);

        float a = rng_f32(0.1f, 1.0f);
        float b = rng_f32(0.1f, 1.0f);
        float c = rng_f32(0.1f, 1.0f);
        float d = rng_f32(0.1f, 1.0f);
        float inv = 1.0f / (a + b + c + d);
        w0[i] = a * inv; w1[i] = b * inv; w2[i] = c * inv; w3[i] = d * inv;
    }
}

static void init_sdf_prims(phase_sdf_rect_t prims[8]) {
    const phase_sdf_rect_t base[8] = {
        { 180.0f, 120.0f, 140.0f,  80.0f, 16.0f, 18.0f, 0.0f, 6.0f, 0.14f, 0.17f, 0.24f, 0.95f, 0.0f, 0.0f, 0.0f, 0.45f },
        { 460.0f, 150.0f, 120.0f,  95.0f, 22.0f, 20.0f, 2.0f, 8.0f, 0.20f, 0.46f, 0.85f, 0.90f, 0.0f, 0.0f, 0.0f, 0.40f },
        { 760.0f, 130.0f, 180.0f,  70.0f, 12.0f, 14.0f, 0.0f, 5.0f, 0.12f, 0.65f, 0.48f, 0.88f, 0.0f, 0.0f, 0.0f, 0.40f },
        { 250.0f, 320.0f, 190.0f, 110.0f, 24.0f, 24.0f, 3.0f, 10.0f, 0.90f, 0.35f, 0.28f, 0.82f, 0.0f, 0.0f, 0.0f, 0.50f },
        { 580.0f, 340.0f, 160.0f,  85.0f, 20.0f, 16.0f, 0.0f, 6.0f, 0.95f, 0.72f, 0.18f, 0.86f, 0.0f, 0.0f, 0.0f, 0.42f },
        { 840.0f, 350.0f, 130.0f,  90.0f, 18.0f, 20.0f, 1.0f, 7.0f, 0.58f, 0.30f, 0.82f, 0.90f, 0.0f, 0.0f, 0.0f, 0.45f },
        { 512.0f, 256.0f, 100.0f,  48.0f, 24.0f, 12.0f, 0.0f, 4.0f, 0.98f, 0.98f, 0.99f, 0.92f, 0.0f, 0.0f, 0.0f, 0.35f },
        { 512.0f, 256.0f,  60.0f,  20.0f, 10.0f,  0.0f, 0.0f, 0.0f, 0.08f, 0.10f, 0.14f, 1.00f, 0.0f, 0.0f, 0.0f, 0.00f }
    };
    memcpy(prims, base, sizeof(base));
}

int main(void) {
    printf("ISA: %s | Default threads: %u\n",
           phase_gfx_meshlet_isa_name(),
           phase_gfx_meshlet_default_threads());

    const size_t edges[] = { 1u, 3u, 7u, 8u, 15u, 16u, 17u, 31u, 32u, 33u, 257u, 4097u };
    const size_t num_edges = sizeof(edges) / sizeof(edges[0]);
    const size_t B = 64u;
    int fail = 0;

    float planes[24];
    init_frustum_planes(planes);
    const float ex = 0.0f, ey = 0.0f, ez = 45.0f;

    /* Shared bone palette */
    float *qr_x = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, B * sizeof(float));
    float *qr_y = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, B * sizeof(float));
    float *qr_z = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, B * sizeof(float));
    float *qr_w = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, B * sizeof(float));
    float *qd_x = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, B * sizeof(float));
    float *qd_y = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, B * sizeof(float));
    float *qd_z = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, B * sizeof(float));
    float *qd_w = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, B * sizeof(float));
    init_bones(B, qr_x, qr_y, qr_z, qr_w, qd_x, qd_y, qd_z, qd_w);

    phase_sdf_rect_t prims[8];
    init_sdf_prims(prims);

    /* ---- Edge-Size Parity Verification ---- */
    float max_err_b_all = 0.0f;
    float max_err_c_all = 0.0f;

    for (size_t e = 0u; e < num_edges; ++e) {
        size_t n = edges[e];

        /* Kernel A */
        float *cx = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *cy = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *cz = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *rad = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *cnx = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *cny = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *cnz = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *cut = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        uint8_t *vis_ref = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n);
        uint8_t *vis_simd = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n);
        init_meshlets(n, cx, cy, cz, rad, cnx, cny, cnz, cut);

        size_t cnt_ref = phase_meshlet_cull_scalar(cx, cy, cz, rad, cnx, cny, cnz, cut,
                                                   planes, ex, ey, ez, vis_ref, n);
        size_t cnt_simd = phase_meshlet_cull_simd(cx, cy, cz, rad, cnx, cny, cnz, cut,
                                                  planes, ex, ey, ez, vis_simd, n);
        if (cnt_ref != cnt_simd || memcmp(vis_ref, vis_simd, n) != 0) {
            size_t diffs = 0u;
            for (size_t i = 0u; i < n; ++i) {
                if (vis_ref[i] != vis_simd[i]) ++diffs;
            }
            fprintf(stderr, "FAIL Kernel A N=%zu ref=%zu simd=%zu diffs=%zu\n",
                    n, cnt_ref, cnt_simd, diffs);
            fail = 1;
        }
        free(cx); free(cy); free(cz); free(rad);
        free(cnx); free(cny); free(cnz); free(cut);
        free(vis_ref); free(vis_simd);

        /* Kernel B */
        float *px = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *py = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *pz = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *nx = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *ny = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *nz = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        uint16_t *b0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(uint16_t));
        uint16_t *b1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(uint16_t));
        uint16_t *b2 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(uint16_t));
        uint16_t *b3 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(uint16_t));
        float *w0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *w1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *w2 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *w3 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *opx0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *opy0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *opz0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *onx0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *ony0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *onz0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *opx1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *opy1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *opz1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *onx1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *ony1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *onz1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        init_vertices(n, B, px, py, pz, nx, ny, nz, b0, b1, b2, b3, w0, w1, w2, w3);

        phase_dqs_skinning_scalar(px, py, pz, nx, ny, nz, b0, b1, b2, b3, w0, w1, w2, w3,
                                  qr_x, qr_y, qr_z, qr_w, qd_x, qd_y, qd_z, qd_w, B,
                                  opx0, opy0, opz0, onx0, ony0, onz0, n);
        phase_dqs_skinning_simd(px, py, pz, nx, ny, nz, b0, b1, b2, b3, w0, w1, w2, w3,
                                qr_x, qr_y, qr_z, qr_w, qd_x, qd_y, qd_z, qd_w, B,
                                opx1, opy1, opz1, onx1, ony1, onz1, n);
        float err_b = 0.0f;
        for (size_t i = 0u; i < n; ++i) {
            float d;
            d = fabsf(opx0[i] - opx1[i]); if (d > err_b) err_b = d;
            d = fabsf(opy0[i] - opy1[i]); if (d > err_b) err_b = d;
            d = fabsf(opz0[i] - opz1[i]); if (d > err_b) err_b = d;
            d = fabsf(onx0[i] - onx1[i]); if (d > err_b) err_b = d;
            d = fabsf(ony0[i] - ony1[i]); if (d > err_b) err_b = d;
            d = fabsf(onz0[i] - onz1[i]); if (d > err_b) err_b = d;
        }
        if (err_b > max_err_b_all) max_err_b_all = err_b;
        if (err_b >= 1e-4f) {
            fprintf(stderr, "FAIL Kernel B N=%zu max_abs_err=%.9g\n", n, (double)err_b);
            fail = 1;
        }
        free(px); free(py); free(pz); free(nx); free(ny); free(nz);
        free(b0); free(b1); free(b2); free(b3);
        free(w0); free(w1); free(w2); free(w3);
        free(opx0); free(opy0); free(opz0); free(onx0); free(ony0); free(onz0);
        free(opx1); free(opy1); free(opz1); free(onx1); free(ony1); free(onz1);

        /* Kernel C (width = n, height = 1) */
        float *dr0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *dg0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *db0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *da0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *dr1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *dg1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *db1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *da1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        for (size_t i = 0u; i < n; ++i) {
            dr0[i] = dr1[i] = 0.05f;
            dg0[i] = dg1[i] = 0.06f;
            db0[i] = db1[i] = 0.08f;
            da0[i] = da1[i] = 1.00f;
        }
        phase_sdf_2d_composite_scalar(dr0, dg0, db0, da0, n, 1u, prims, 8u);
        phase_sdf_2d_composite_simd(dr1, dg1, db1, da1, n, 1u, prims, 8u);
        float err_c = 0.0f;
        for (size_t i = 0u; i < n; ++i) {
            float d;
            d = fabsf(dr0[i] - dr1[i]); if (d > err_c) err_c = d;
            d = fabsf(dg0[i] - dg1[i]); if (d > err_c) err_c = d;
            d = fabsf(db0[i] - db1[i]); if (d > err_c) err_c = d;
            d = fabsf(da0[i] - da1[i]); if (d > err_c) err_c = d;
        }
        if (err_c > max_err_c_all) max_err_c_all = err_c;
        if (err_c >= 1e-4f) {
            fprintf(stderr, "FAIL Kernel C N=%zu max_abs_err=%.9g\n", n, (double)err_c);
            fail = 1;
        }
        free(dr0); free(dg0); free(db0); free(da0);
        free(dr1); free(dg1); free(db1); free(da1);
    }

    printf("Edge tests (12 sizes): Kernel A exact bit parity PASS | "
           "Kernel B max_abs_err=%.3e | Kernel C max_abs_err=%.3e\n",
           (double)max_err_b_all, (double)max_err_c_all);

    /* ---- Full Benchmarks (5-run medians) + Deterministic Checksums ---- */
    /* Kernel A: N = 524,288 x 20 frames */
    {
        const size_t n = 524288u;
        const int frames = 20;
        float *cx = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *cy = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *cz = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *rad = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *cnx = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *cny = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *cnz = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *cut = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        uint8_t *vis_ref = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n);
        uint8_t *vis_simd = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n);
        init_meshlets(n, cx, cy, cz, rad, cnx, cny, cnz, cut);

        size_t cnt_ref = phase_meshlet_cull_scalar(cx, cy, cz, rad, cnx, cny, cnz, cut,
                                                   planes, ex, ey, ez, vis_ref, n);
        size_t cnt_simd = phase_meshlet_cull_simd(cx, cy, cz, rad, cnx, cny, cnz, cut,
                                                  planes, ex, ey, ez, vis_simd, n);
        if (cnt_ref != cnt_simd || memcmp(vis_ref, vis_simd, n) != 0) {
            fprintf(stderr, "FAIL Kernel A bench parity ref=%zu simd=%zu\n", cnt_ref, cnt_simd);
            fail = 1;
        }
        uint64_t cksum_a = fnv1a_64_bytes(fnv1a_init(), vis_simd, n);

        double t_scalar[5], t_simd[5];
        volatile size_t sink = 0u;
        for (int run = 0; run < 5; ++run) {
            double t0 = now_ms();
            for (int f = 0; f < frames; ++f) {
                sink += phase_meshlet_cull_scalar(cx, cy, cz, rad, cnx, cny, cnz, cut,
                                                  planes, ex, ey, ez, vis_ref, n);
            }
            t_scalar[run] = now_ms() - t0;

            t0 = now_ms();
            for (int f = 0; f < frames; ++f) {
                sink += phase_meshlet_cull_simd(cx, cy, cz, rad, cnx, cny, cnz, cut,
                                                planes, ex, ey, ez, vis_simd, n);
            }
            t_simd[run] = now_ms() - t0;
        }
        (void)sink;
        double ms_sc = median5(t_scalar);
        double ms_si = median5(t_simd);
        printf("Kernel A (N=%zu x %d): scalar=%.3f ms | simd=%.3f ms | speedup=%.2fx | "
               "visible=%zu | fnv1a=0x%016llx\n",
               n, frames, ms_sc, ms_si, ms_sc / ms_si,
               cnt_simd, (unsigned long long)cksum_a);

        free(cx); free(cy); free(cz); free(rad);
        free(cnx); free(cny); free(cnz); free(cut);
        free(vis_ref); free(vis_simd);
    }

    /* Kernel B: N = 262,144 x 10 frames */
    {
        const size_t n = 262144u;
        const int frames = 10;
        float *px = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *py = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *pz = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *nx = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *ny = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *nz = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        uint16_t *b0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(uint16_t));
        uint16_t *b1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(uint16_t));
        uint16_t *b2 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(uint16_t));
        uint16_t *b3 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(uint16_t));
        float *w0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *w1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *w2 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *w3 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *opx0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *opy0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *opz0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *onx0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *ony0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *onz0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *opx1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *opy1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *opz1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *onx1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *ony1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *onz1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        init_vertices(n, B, px, py, pz, nx, ny, nz, b0, b1, b2, b3, w0, w1, w2, w3);

        phase_dqs_skinning_scalar(px, py, pz, nx, ny, nz, b0, b1, b2, b3, w0, w1, w2, w3,
                                  qr_x, qr_y, qr_z, qr_w, qd_x, qd_y, qd_z, qd_w, B,
                                  opx0, opy0, opz0, onx0, ony0, onz0, n);
        phase_dqs_skinning_simd(px, py, pz, nx, ny, nz, b0, b1, b2, b3, w0, w1, w2, w3,
                                qr_x, qr_y, qr_z, qr_w, qd_x, qd_y, qd_z, qd_w, B,
                                opx1, opy1, opz1, onx1, ony1, onz1, n);
        float max_err_b = 0.0f;
        for (size_t i = 0u; i < n; ++i) {
            float d;
            d = fabsf(opx0[i] - opx1[i]); if (d > max_err_b) max_err_b = d;
            d = fabsf(opy0[i] - opy1[i]); if (d > max_err_b) max_err_b = d;
            d = fabsf(opz0[i] - opz1[i]); if (d > max_err_b) max_err_b = d;
            d = fabsf(onx0[i] - onx1[i]); if (d > max_err_b) max_err_b = d;
            d = fabsf(ony0[i] - ony1[i]); if (d > max_err_b) max_err_b = d;
            d = fabsf(onz0[i] - onz1[i]); if (d > max_err_b) max_err_b = d;
        }
        if (max_err_b >= 1e-4f) {
            fprintf(stderr, "FAIL Kernel B bench max_abs_err=%.9g\n", (double)max_err_b);
            fail = 1;
        }
        uint64_t cksum_b = fnv1a_init();
        cksum_b = fnv1a_64_bytes(cksum_b, opx1, n * sizeof(float));
        cksum_b = fnv1a_64_bytes(cksum_b, opy1, n * sizeof(float));
        cksum_b = fnv1a_64_bytes(cksum_b, opz1, n * sizeof(float));
        cksum_b = fnv1a_64_bytes(cksum_b, onx1, n * sizeof(float));
        cksum_b = fnv1a_64_bytes(cksum_b, ony1, n * sizeof(float));
        cksum_b = fnv1a_64_bytes(cksum_b, onz1, n * sizeof(float));

        double t_scalar[5], t_simd[5];
        for (int run = 0; run < 5; ++run) {
            double t0 = now_ms();
            for (int f = 0; f < frames; ++f) {
                phase_dqs_skinning_scalar(px, py, pz, nx, ny, nz, b0, b1, b2, b3, w0, w1, w2, w3,
                                          qr_x, qr_y, qr_z, qr_w, qd_x, qd_y, qd_z, qd_w, B,
                                          opx0, opy0, opz0, onx0, ony0, onz0, n);
            }
            t_scalar[run] = now_ms() - t0;

            t0 = now_ms();
            for (int f = 0; f < frames; ++f) {
                phase_dqs_skinning_simd(px, py, pz, nx, ny, nz, b0, b1, b2, b3, w0, w1, w2, w3,
                                        qr_x, qr_y, qr_z, qr_w, qd_x, qd_y, qd_z, qd_w, B,
                                        opx1, opy1, opz1, onx1, ony1, onz1, n);
            }
            t_simd[run] = now_ms() - t0;
        }
        double ms_sc = median5(t_scalar);
        double ms_si = median5(t_simd);
        printf("Kernel B (N=%zu x %d): scalar=%.3f ms | simd=%.3f ms | speedup=%.2fx | "
               "max_abs_err=%.3e | fnv1a=0x%016llx\n",
               n, frames, ms_sc, ms_si, ms_sc / ms_si,
               (double)max_err_b, (unsigned long long)cksum_b);

        free(px); free(py); free(pz); free(nx); free(ny); free(nz);
        free(b0); free(b1); free(b2); free(b3);
        free(w0); free(w1); free(w2); free(w3);
        free(opx0); free(opy0); free(opz0); free(onx0); free(ony0); free(onz0);
        free(opx1); free(opy1); free(opz1); free(onx1); free(ony1); free(onz1);
    }

    /* Kernel C: 1024 x 512 x 10 frames */
    {
        const size_t W = 1024u, H = 512u;
        const size_t n = W * H;
        const int frames = 10;
        float *dr0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *dg0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *db0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *da0 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *dr1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *dg1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *db1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        float *da1 = xaligned_alloc(PHASE_GFX_MESHLET_ALIGN, n * sizeof(float));
        for (size_t i = 0u; i < n; ++i) {
            dr0[i] = dr1[i] = 0.05f;
            dg0[i] = dg1[i] = 0.06f;
            db0[i] = db1[i] = 0.08f;
            da0[i] = da1[i] = 1.00f;
        }
        phase_sdf_2d_composite_scalar(dr0, dg0, db0, da0, W, H, prims, 8u);
        phase_sdf_2d_composite_simd(dr1, dg1, db1, da1, W, H, prims, 8u);
        float max_err_c = 0.0f;
        for (size_t i = 0u; i < n; ++i) {
            float d;
            d = fabsf(dr0[i] - dr1[i]); if (d > max_err_c) max_err_c = d;
            d = fabsf(dg0[i] - dg1[i]); if (d > max_err_c) max_err_c = d;
            d = fabsf(db0[i] - db1[i]); if (d > max_err_c) max_err_c = d;
            d = fabsf(da0[i] - da1[i]); if (d > max_err_c) max_err_c = d;
        }
        if (max_err_c >= 1e-4f) {
            fprintf(stderr, "FAIL Kernel C bench max_abs_err=%.9g\n", (double)max_err_c);
            fail = 1;
        }
        uint64_t cksum_c = fnv1a_init();
        cksum_c = fnv1a_64_bytes(cksum_c, dr1, n * sizeof(float));
        cksum_c = fnv1a_64_bytes(cksum_c, dg1, n * sizeof(float));
        cksum_c = fnv1a_64_bytes(cksum_c, db1, n * sizeof(float));
        cksum_c = fnv1a_64_bytes(cksum_c, da1, n * sizeof(float));

        double t_scalar[5], t_simd[5];
        for (int run = 0; run < 5; ++run) {
            double t0 = now_ms();
            for (int f = 0; f < frames; ++f) {
                phase_sdf_2d_composite_scalar(dr0, dg0, db0, da0, W, H, prims, 8u);
            }
            t_scalar[run] = now_ms() - t0;

            t0 = now_ms();
            for (int f = 0; f < frames; ++f) {
                phase_sdf_2d_composite_simd(dr1, dg1, db1, da1, W, H, prims, 8u);
            }
            t_simd[run] = now_ms() - t0;
        }
        double ms_sc = median5(t_scalar);
        double ms_si = median5(t_simd);
        printf("Kernel C (%zux%zu x %d): scalar=%.3f ms | simd=%.3f ms | speedup=%.2fx | "
               "max_abs_err=%.3e | fnv1a=0x%016llx\n",
               W, H, frames, ms_sc, ms_si, ms_sc / ms_si,
               (double)max_err_c, (unsigned long long)cksum_c);

        free(dr0); free(dg0); free(db0); free(da0);
        free(dr1); free(dg1); free(db1); free(da1);
    }

    free(qr_x); free(qr_y); free(qr_z); free(qr_w);
    free(qd_x); free(qd_y); free(qd_z); free(qd_w);

    phase_gfx_meshlet_pool_shutdown();
    if (fail) {
        fprintf(stderr, "OVERALL: FAIL\n");
        return 1;
    }
    printf("OVERALL: PASS\n");
    return 0;
}
