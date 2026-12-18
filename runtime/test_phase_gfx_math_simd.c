#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_gfx_math_simd.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t g_rng_state = 0x9E3779B97F4A7C15ULL;

static uint32_t rng_u32(void) {
    uint64_t x = g_rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng_state = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
}

static float rng_f32(float lo, float hi) {
    float t = (float)(rng_u32() & 0xFFFFFFu) / (float)0x1000000u;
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
    qsort(v, 5, sizeof(double), cmp_double);
    return v[2];
}

static void init_frustum(phase_gfx_frustum_t *f) {
    /* Perspective-like box frustum centered around +Z. */
    const float inv_sqrt2 = 0.70710678f;
    /* Left: x + z >= 0 */
    f->nx[0] = inv_sqrt2;  f->ny[0] = 0.0f;       f->nz[0] = inv_sqrt2;  f->d[0] = 5.0f;
    /* Right: -x + z >= 0 */
    f->nx[1] = -inv_sqrt2; f->ny[1] = 0.0f;       f->nz[1] = inv_sqrt2;  f->d[1] = 5.0f;
    /* Bottom: y + z >= 0 */
    f->nx[2] = 0.0f;       f->ny[2] = inv_sqrt2;  f->nz[2] = inv_sqrt2;  f->d[2] = 5.0f;
    /* Top: -y + z >= 0 */
    f->nx[3] = 0.0f;       f->ny[3] = -inv_sqrt2; f->nz[3] = inv_sqrt2;  f->d[3] = 5.0f;
    /* Near: z >= 1 */
    f->nx[4] = 0.0f;       f->ny[4] = 0.0f;       f->nz[4] = 1.0f;       f->d[4] = -1.0f;
    /* Far: -z + 120 >= 0 */
    f->nx[5] = 0.0f;       f->ny[5] = 0.0f;       f->nz[5] = -1.0f;      f->d[5] = 120.0f;
}

static void init_mat4(phase_gfx_mat4_t *m) {
    /* Combined rotation/scale/translation + perspective row. */
    m->m[0]  = 1.299038f;  m->m[1]  = -0.250000f; m->m[2]  = 0.433013f;  m->m[3]  = 3.5f;
    m->m[4]  = 0.375000f;  m->m[5]  = 1.443376f;  m->m[6]  = -0.216506f; m->m[7]  = -1.25f;
    m->m[8]  = -0.353553f; m->m[9]  = 0.353553f;  m->m[10] = 0.866025f;  m->m[11] = 10.0f;
    m->m[12] = 0.005000f;  m->m[13] = -0.002000f; m->m[14] = 1.000000f;  m->m[15] = 1.0f;
}

static float max_abs_diff_f32(const float *a, const float *b, uint32_t n) {
    float max_err = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        float err = fabsf(a[i] - b[i]);
        if (err > max_err) {
            max_err = err;
        }
    }
    return max_err;
}

static int test_edge_case(uint32_t n) {
    g_rng_state = 0xCAFEBABE12345678ULL + (uint64_t)n * 2654435761ULL;

    phase_gfx_frustum_t frustum;
    phase_gfx_mat4_t mat;
    init_frustum(&frustum);
    init_mat4(&mat);

    /* Allocate 64-byte aligned buffers for all 3 kernels. */
    float *cx = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *cy = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *cz = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *ex = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *ey = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *ez = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    uint8_t *vis_ref = (uint8_t *)phase_gfx_aligned_alloc(n * sizeof(uint8_t));
    uint8_t *vis_simd = (uint8_t *)phase_gfx_aligned_alloc(n * sizeof(uint8_t));

    float *px = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *py = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *pz = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *ox_r = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *oy_r = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *oz_r = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *ow_r = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *ox_s = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *oy_s = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *oz_s = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *ow_s = (float *)phase_gfx_aligned_alloc(n * sizeof(float));

    float *rox = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *roy = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *roz = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *idx = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *idy = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *idz = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *tmin = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *tmax = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *bmin_x = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *bmin_y = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *bmin_z = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *bmax_x = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *bmax_y = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *bmax_z = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    uint8_t *hit_ref = (uint8_t *)phase_gfx_aligned_alloc(n * sizeof(uint8_t));
    uint8_t *hit_simd = (uint8_t *)phase_gfx_aligned_alloc(n * sizeof(uint8_t));
    float *thit_ref = (float *)phase_gfx_aligned_alloc(n * sizeof(float));
    float *thit_simd = (float *)phase_gfx_aligned_alloc(n * sizeof(float));

    if (!cx || !cy || !cz || !ex || !ey || !ez || !vis_ref || !vis_simd ||
        !px || !py || !pz || !ox_r || !oy_r || !oz_r || !ow_r ||
        !ox_s || !oy_s || !oz_s || !ow_s ||
        !rox || !roy || !roz || !idx || !idy || !idz || !tmin || !tmax ||
        !bmin_x || !bmin_y || !bmin_z || !bmax_x || !bmax_y || !bmax_z ||
        !hit_ref || !hit_simd || !thit_ref || !thit_simd) {
        fprintf(stderr, "Allocation failed for edge case N=%u\n", n);
        return 1;
    }

    for (uint32_t i = 0; i < n; ++i) {
        cx[i] = rng_f32(-100.0f, 100.0f);
        cy[i] = rng_f32(-100.0f, 100.0f);
        cz[i] = rng_f32(-20.0f, 150.0f);
        ex[i] = rng_f32(0.5f, 8.0f);
        ey[i] = rng_f32(0.5f, 8.0f);
        ez[i] = rng_f32(0.5f, 8.0f);

        px[i] = rng_f32(-50.0f, 50.0f);
        py[i] = rng_f32(-50.0f, 50.0f);
        pz[i] = rng_f32(-50.0f, 50.0f);

        rox[i] = rng_f32(-20.0f, 20.0f);
        roy[i] = rng_f32(-20.0f, 20.0f);
        roz[i] = rng_f32(-20.0f, 20.0f);
        float dx = rng_f32(-1.0f, 1.0f);
        float dy = rng_f32(-1.0f, 1.0f);
        float dz = rng_f32(-1.0f, 1.0f);
        if (fabsf(dx) < 1e-3f) dx = (dx >= 0.0f) ? 1e-3f : -1e-3f;
        if (fabsf(dy) < 1e-3f) dy = (dy >= 0.0f) ? 1e-3f : -1e-3f;
        if (fabsf(dz) < 1e-3f) dz = (dz >= 0.0f) ? 1e-3f : -1e-3f;
        idx[i] = 1.0f / dx;
        idy[i] = 1.0f / dy;
        idz[i] = 1.0f / dz;
        tmin[i] = 0.001f;
        tmax[i] = 200.0f;

        float bx = rng_f32(-25.0f, 25.0f);
        float by = rng_f32(-25.0f, 25.0f);
        float bz = rng_f32(-25.0f, 25.0f);
        float hx = rng_f32(1.0f, 10.0f);
        float hy = rng_f32(1.0f, 10.0f);
        float hz = rng_f32(1.0f, 10.0f);
        bmin_x[i] = bx - hx;
        bmin_y[i] = by - hy;
        bmin_z[i] = bz - hz;
        bmax_x[i] = bx + hx;
        bmax_y[i] = by + hy;
        bmax_z[i] = bz + hz;
    }

    /* Include a zero-direction axis edge case when N >= 7 to check inf/NaN parity. */
    if (n >= 7u) {
        idx[0] = 1.0f / 0.0f;
        rox[0] = bmin_x[0];
    }

    phase_gfx_aabb_ce_soa_t aabb_ce = { cx, cy, cz, ex, ey, ez };
    phase_gfx_vec3_soa_t in_pts = { px, py, pz };
    phase_gfx_vec4_soa_t out_r = { ox_r, oy_r, oz_r, ow_r };
    phase_gfx_vec4_soa_t out_s = { ox_s, oy_s, oz_s, ow_s };
    phase_gfx_ray_soa_t rays = { rox, roy, roz, idx, idy, idz, tmin, tmax };
    phase_gfx_aabb_mm_soa_t aabb_mm = { bmin_x, bmin_y, bmin_z, bmax_x, bmax_y, bmax_z };

    int fail = 0;

    /* Kernel A */
    uint32_t vc_ref = phase_gfx_frustum_cull_aabb_ref(&frustum, &aabb_ce, vis_ref, n);
    uint32_t vc_simd = phase_gfx_frustum_cull_aabb(&frustum, &aabb_ce, vis_simd, n, 0u);
    uint64_t ch_a_ref = phase_gfx_fnv1a_update(phase_gfx_fnv1a_init(), vis_ref, n);
    uint64_t ch_a_simd = phase_gfx_fnv1a_update(phase_gfx_fnv1a_init(), vis_simd, n);
    if (vc_ref != vc_simd || ch_a_ref != ch_a_simd) {
        fprintf(stderr, "FAIL Kernel A N=%u: vis %u vs %u, fnv %016llx vs %016llx\n",
                n, vc_ref, vc_simd, (unsigned long long)ch_a_ref, (unsigned long long)ch_a_simd);
        fail = 1;
    }

    /* Kernel B */
    phase_gfx_transform_points_mat4_ref(&mat, &in_pts, &out_r, n);
    phase_gfx_transform_points_mat4(&mat, &in_pts, &out_s, n, 0u);
    float err_b = 0.0f;
    float e;
    if ((e = max_abs_diff_f32(ox_r, ox_s, n)) > err_b) err_b = e;
    if ((e = max_abs_diff_f32(oy_r, oy_s, n)) > err_b) err_b = e;
    if ((e = max_abs_diff_f32(oz_r, oz_s, n)) > err_b) err_b = e;
    if ((e = max_abs_diff_f32(ow_r, ow_s, n)) > err_b) err_b = e;
    uint64_t ch_b_ref = phase_gfx_fnv1a_init();
    ch_b_ref = phase_gfx_fnv1a_update(ch_b_ref, ox_r, n * sizeof(float));
    ch_b_ref = phase_gfx_fnv1a_update(ch_b_ref, oy_r, n * sizeof(float));
    ch_b_ref = phase_gfx_fnv1a_update(ch_b_ref, oz_r, n * sizeof(float));
    ch_b_ref = phase_gfx_fnv1a_update(ch_b_ref, ow_r, n * sizeof(float));
    uint64_t ch_b_simd = phase_gfx_fnv1a_init();
    ch_b_simd = phase_gfx_fnv1a_update(ch_b_simd, ox_s, n * sizeof(float));
    ch_b_simd = phase_gfx_fnv1a_update(ch_b_simd, oy_s, n * sizeof(float));
    ch_b_simd = phase_gfx_fnv1a_update(ch_b_simd, oz_s, n * sizeof(float));
    ch_b_simd = phase_gfx_fnv1a_update(ch_b_simd, ow_s, n * sizeof(float));
    if (err_b > 1e-5f || ch_b_ref != ch_b_simd) {
        fprintf(stderr, "FAIL Kernel B N=%u: err=%.3e, fnv %016llx vs %016llx\n",
                n, (double)err_b, (unsigned long long)ch_b_ref, (unsigned long long)ch_b_simd);
        fail = 1;
    }

    /* Kernel C */
    uint32_t hc_ref = phase_gfx_ray_aabb_batch_ref(&rays, &aabb_mm, hit_ref, thit_ref, n);
    uint32_t hc_simd = phase_gfx_ray_aabb_batch(&rays, &aabb_mm, hit_simd, thit_simd, n, 0u);
    float err_c = max_abs_diff_f32(thit_ref, thit_simd, n);
    uint64_t ch_c_ref = phase_gfx_fnv1a_update(
        phase_gfx_fnv1a_update(phase_gfx_fnv1a_init(), hit_ref, n), thit_ref, n * sizeof(float));
    uint64_t ch_c_simd = phase_gfx_fnv1a_update(
        phase_gfx_fnv1a_update(phase_gfx_fnv1a_init(), hit_simd, n), thit_simd, n * sizeof(float));
    if (hc_ref != hc_simd || err_c > 1e-5f || ch_c_ref != ch_c_simd) {
        fprintf(stderr, "FAIL Kernel C N=%u: hit %u vs %u, err=%.3e, fnv %016llx vs %016llx\n",
                n, hc_ref, hc_simd, (double)err_c,
                (unsigned long long)ch_c_ref, (unsigned long long)ch_c_simd);
        fail = 1;
    }

    if (!fail) {
        printf("[PASS] N=%-5u | A: vis=%-5u fnv=%016llx | B: err=%.2e fnv=%016llx | C: hit=%-5u err=%.2e fnv=%016llx\n",
               n, vc_simd, (unsigned long long)ch_a_simd,
               (double)err_b, (unsigned long long)ch_b_simd,
               hc_simd, (double)err_c, (unsigned long long)ch_c_simd);
    }

    phase_gfx_aligned_free(cx); phase_gfx_aligned_free(cy); phase_gfx_aligned_free(cz);
    phase_gfx_aligned_free(ex); phase_gfx_aligned_free(ey); phase_gfx_aligned_free(ez);
    phase_gfx_aligned_free(vis_ref); phase_gfx_aligned_free(vis_simd);
    phase_gfx_aligned_free(px); phase_gfx_aligned_free(py); phase_gfx_aligned_free(pz);
    phase_gfx_aligned_free(ox_r); phase_gfx_aligned_free(oy_r); phase_gfx_aligned_free(oz_r); phase_gfx_aligned_free(ow_r);
    phase_gfx_aligned_free(ox_s); phase_gfx_aligned_free(oy_s); phase_gfx_aligned_free(oz_s); phase_gfx_aligned_free(ow_s);
    phase_gfx_aligned_free(rox); phase_gfx_aligned_free(roy); phase_gfx_aligned_free(roz);
    phase_gfx_aligned_free(idx); phase_gfx_aligned_free(idy); phase_gfx_aligned_free(idz);
    phase_gfx_aligned_free(tmin); phase_gfx_aligned_free(tmax);
    phase_gfx_aligned_free(bmin_x); phase_gfx_aligned_free(bmin_y); phase_gfx_aligned_free(bmin_z);
    phase_gfx_aligned_free(bmax_x); phase_gfx_aligned_free(bmax_y); phase_gfx_aligned_free(bmax_z);
    phase_gfx_aligned_free(hit_ref); phase_gfx_aligned_free(hit_simd);
    phase_gfx_aligned_free(thit_ref); phase_gfx_aligned_free(thit_simd);

    return fail;
}

static int run_benchmarks(void) {
    const uint32_t N = 262144u;
    const uint32_t FRAMES = 30u;
    const double total_ops = (double)N * (double)FRAMES;

    g_rng_state = 0x123456789ABCDEF0ULL;

    phase_gfx_frustum_t frustum;
    phase_gfx_mat4_t mat;
    init_frustum(&frustum);
    init_mat4(&mat);

    float *cx = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *cy = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *cz = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *ex = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *ey = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *ez = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    uint8_t *vis_ref = (uint8_t *)phase_gfx_aligned_alloc(N * sizeof(uint8_t));
    uint8_t *vis_simd = (uint8_t *)phase_gfx_aligned_alloc(N * sizeof(uint8_t));

    float *px = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *py = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *pz = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *ox_r = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *oy_r = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *oz_r = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *ow_r = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *ox_s = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *oy_s = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *oz_s = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *ow_s = (float *)phase_gfx_aligned_alloc(N * sizeof(float));

    float *rox = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *roy = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *roz = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *idx = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *idy = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *idz = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *tmin = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *tmax = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *bmin_x = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *bmin_y = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *bmin_z = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *bmax_x = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *bmax_y = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *bmax_z = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    uint8_t *hit_ref = (uint8_t *)phase_gfx_aligned_alloc(N * sizeof(uint8_t));
    uint8_t *hit_simd = (uint8_t *)phase_gfx_aligned_alloc(N * sizeof(uint8_t));
    float *thit_ref = (float *)phase_gfx_aligned_alloc(N * sizeof(float));
    float *thit_simd = (float *)phase_gfx_aligned_alloc(N * sizeof(float));

    if (!cx || !cy || !cz || !ex || !ey || !ez || !vis_ref || !vis_simd ||
        !px || !py || !pz || !ox_r || !oy_r || !oz_r || !ow_r ||
        !ox_s || !oy_s || !oz_s || !ow_s ||
        !rox || !roy || !roz || !idx || !idy || !idz || !tmin || !tmax ||
        !bmin_x || !bmin_y || !bmin_z || !bmax_x || !bmax_y || !bmax_z ||
        !hit_ref || !hit_simd || !thit_ref || !thit_simd) {
        fprintf(stderr, "Allocation failed for benchmark N=%u\n", N);
        return 1;
    }

    for (uint32_t i = 0; i < N; ++i) {
        cx[i] = rng_f32(-100.0f, 100.0f);
        cy[i] = rng_f32(-100.0f, 100.0f);
        cz[i] = rng_f32(-20.0f, 150.0f);
        ex[i] = rng_f32(0.5f, 8.0f);
        ey[i] = rng_f32(0.5f, 8.0f);
        ez[i] = rng_f32(0.5f, 8.0f);

        px[i] = rng_f32(-50.0f, 50.0f);
        py[i] = rng_f32(-50.0f, 50.0f);
        pz[i] = rng_f32(-50.0f, 50.0f);

        rox[i] = rng_f32(-20.0f, 20.0f);
        roy[i] = rng_f32(-20.0f, 20.0f);
        roz[i] = rng_f32(-20.0f, 20.0f);
        float dx = rng_f32(-1.0f, 1.0f);
        float dy = rng_f32(-1.0f, 1.0f);
        float dz = rng_f32(-1.0f, 1.0f);
        if (fabsf(dx) < 1e-3f) dx = (dx >= 0.0f) ? 1e-3f : -1e-3f;
        if (fabsf(dy) < 1e-3f) dy = (dy >= 0.0f) ? 1e-3f : -1e-3f;
        if (fabsf(dz) < 1e-3f) dz = (dz >= 0.0f) ? 1e-3f : -1e-3f;
        idx[i] = 1.0f / dx;
        idy[i] = 1.0f / dy;
        idz[i] = 1.0f / dz;
        tmin[i] = 0.001f;
        tmax[i] = 200.0f;

        float bx = rng_f32(-25.0f, 25.0f);
        float by = rng_f32(-25.0f, 25.0f);
        float bz = rng_f32(-25.0f, 25.0f);
        float hx = rng_f32(1.0f, 10.0f);
        float hy = rng_f32(1.0f, 10.0f);
        float hz = rng_f32(1.0f, 10.0f);
        bmin_x[i] = bx - hx;
        bmin_y[i] = by - hy;
        bmin_z[i] = bz - hz;
        bmax_x[i] = bx + hx;
        bmax_y[i] = by + hy;
        bmax_z[i] = bz + hz;
    }

    phase_gfx_aabb_ce_soa_t aabb_ce = { cx, cy, cz, ex, ey, ez };
    phase_gfx_vec3_soa_t in_pts = { px, py, pz };
    phase_gfx_vec4_soa_t out_r = { ox_r, oy_r, oz_r, ow_r };
    phase_gfx_vec4_soa_t out_s = { ox_s, oy_s, oz_s, ow_s };
    phase_gfx_ray_soa_t rays = { rox, roy, roz, idx, idy, idz, tmin, tmax };
    phase_gfx_aabb_mm_soa_t aabb_mm = { bmin_x, bmin_y, bmin_z, bmax_x, bmax_y, bmax_z };

    double t_ref[5], t_simd[5];
    volatile uint32_t sink = 0u;
    int fail = 0;

    printf("\n=== 5-Run Median Benchmarks (N=%u x %u frames = %.2fM ops) ===\n",
           N, FRAMES, total_ops / 1e6);

    /* Warmup thread pool and caches. */
    sink += phase_gfx_frustum_cull_aabb(&frustum, &aabb_ce, vis_simd, N, 0u);
    phase_gfx_transform_points_mat4(&mat, &in_pts, &out_s, N, 0u);
    sink += phase_gfx_ray_aabb_batch(&rays, &aabb_mm, hit_simd, thit_simd, N, 0u);

    /* Kernel A Benchmark */
    for (int r = 0; r < 5; ++r) {
        double t0 = now_ms();
        uint32_t acc = 0u;
        for (uint32_t f = 0; f < FRAMES; ++f) {
            acc += phase_gfx_frustum_cull_aabb_ref(&frustum, &aabb_ce, vis_ref, N);
        }
        t_ref[r] = now_ms() - t0;
        sink ^= acc;
    }
    for (int r = 0; r < 5; ++r) {
        double t0 = now_ms();
        uint32_t acc = 0u;
        for (uint32_t f = 0; f < FRAMES; ++f) {
            acc += phase_gfx_frustum_cull_aabb(&frustum, &aabb_ce, vis_simd, N, 0u);
        }
        t_simd[r] = now_ms() - t0;
        sink ^= acc;
    }
    {
        double m_ref = median5(t_ref);
        double m_simd = median5(t_simd);
        uint32_t vc_r = phase_gfx_frustum_cull_aabb_ref(&frustum, &aabb_ce, vis_ref, N);
        uint32_t vc_s = phase_gfx_frustum_cull_aabb(&frustum, &aabb_ce, vis_simd, N, 0u);
        uint64_t fnv_r = phase_gfx_fnv1a_update(phase_gfx_fnv1a_init(), vis_ref, N);
        uint64_t fnv_s = phase_gfx_fnv1a_update(phase_gfx_fnv1a_init(), vis_simd, N);
        if (vc_r != vc_s || fnv_r != fnv_s) {
            fprintf(stderr, "BENCH FAIL Kernel A parity mismatch\n");
            fail = 1;
        }
        printf("Kernel A (Frustum Cull): ref=%.3f ms (%.2f M/s) | simd=%.3f ms (%.2f M/s) | speedup=%.2fx | vis=%u | max_abs_err=0.00e+00 | fnv=%016llx\n",
               m_ref, (total_ops / 1e6) / (m_ref / 1000.0),
               m_simd, (total_ops / 1e6) / (m_simd / 1000.0),
               m_ref / m_simd, vc_s, (unsigned long long)fnv_s);
    }

    /* Kernel B Benchmark */
    for (int r = 0; r < 5; ++r) {
        double t0 = now_ms();
        for (uint32_t f = 0; f < FRAMES; ++f) {
            phase_gfx_transform_points_mat4_ref(&mat, &in_pts, &out_r, N);
        }
        t_ref[r] = now_ms() - t0;
    }
    for (int r = 0; r < 5; ++r) {
        double t0 = now_ms();
        for (uint32_t f = 0; f < FRAMES; ++f) {
            phase_gfx_transform_points_mat4(&mat, &in_pts, &out_s, N, 0u);
        }
        t_simd[r] = now_ms() - t0;
    }
    {
        double m_ref = median5(t_ref);
        double m_simd = median5(t_simd);
        float err_b = 0.0f;
        float e;
        if ((e = max_abs_diff_f32(ox_r, ox_s, N)) > err_b) err_b = e;
        if ((e = max_abs_diff_f32(oy_r, oy_s, N)) > err_b) err_b = e;
        if ((e = max_abs_diff_f32(oz_r, oz_s, N)) > err_b) err_b = e;
        if ((e = max_abs_diff_f32(ow_r, ow_s, N)) > err_b) err_b = e;
        uint64_t fnv_r = phase_gfx_fnv1a_init();
        fnv_r = phase_gfx_fnv1a_update(fnv_r, ox_r, N * sizeof(float));
        fnv_r = phase_gfx_fnv1a_update(fnv_r, oy_r, N * sizeof(float));
        fnv_r = phase_gfx_fnv1a_update(fnv_r, oz_r, N * sizeof(float));
        fnv_r = phase_gfx_fnv1a_update(fnv_r, ow_r, N * sizeof(float));
        uint64_t fnv_s = phase_gfx_fnv1a_init();
        fnv_s = phase_gfx_fnv1a_update(fnv_s, ox_s, N * sizeof(float));
        fnv_s = phase_gfx_fnv1a_update(fnv_s, oy_s, N * sizeof(float));
        fnv_s = phase_gfx_fnv1a_update(fnv_s, oz_s, N * sizeof(float));
        fnv_s = phase_gfx_fnv1a_update(fnv_s, ow_s, N * sizeof(float));
        if (err_b > 1e-5f || fnv_r != fnv_s) {
            fprintf(stderr, "BENCH FAIL Kernel B parity mismatch\n");
            fail = 1;
        }
        printf("Kernel B (Mat4 Xform):   ref=%.3f ms (%.2f M/s) | simd=%.3f ms (%.2f M/s) | speedup=%.2fx | max_abs_err=%.2e | fnv=%016llx\n",
               m_ref, (total_ops / 1e6) / (m_ref / 1000.0),
               m_simd, (total_ops / 1e6) / (m_simd / 1000.0),
               m_ref / m_simd, (double)err_b, (unsigned long long)fnv_s);
    }

    /* Kernel C Benchmark */
    for (int r = 0; r < 5; ++r) {
        double t0 = now_ms();
        uint32_t acc = 0u;
        for (uint32_t f = 0; f < FRAMES; ++f) {
            acc += phase_gfx_ray_aabb_batch_ref(&rays, &aabb_mm, hit_ref, thit_ref, N);
        }
        t_ref[r] = now_ms() - t0;
        sink ^= acc;
    }
    for (int r = 0; r < 5; ++r) {
        double t0 = now_ms();
        uint32_t acc = 0u;
        for (uint32_t f = 0; f < FRAMES; ++f) {
            acc += phase_gfx_ray_aabb_batch(&rays, &aabb_mm, hit_simd, thit_simd, N, 0u);
        }
        t_simd[r] = now_ms() - t0;
        sink ^= acc;
    }
    {
        double m_ref = median5(t_ref);
        double m_simd = median5(t_simd);
        uint32_t hc_r = phase_gfx_ray_aabb_batch_ref(&rays, &aabb_mm, hit_ref, thit_ref, N);
        uint32_t hc_s = phase_gfx_ray_aabb_batch(&rays, &aabb_mm, hit_simd, thit_simd, N, 0u);
        float err_c = max_abs_diff_f32(thit_ref, thit_simd, N);
        uint64_t fnv_r = phase_gfx_fnv1a_update(
            phase_gfx_fnv1a_update(phase_gfx_fnv1a_init(), hit_ref, N), thit_ref, N * sizeof(float));
        uint64_t fnv_s = phase_gfx_fnv1a_update(
            phase_gfx_fnv1a_update(phase_gfx_fnv1a_init(), hit_simd, N), thit_simd, N * sizeof(float));
        if (hc_r != hc_s || err_c > 1e-5f || fnv_r != fnv_s) {
            fprintf(stderr, "BENCH FAIL Kernel C parity mismatch\n");
            fail = 1;
        }
        printf("Kernel C (Ray-AABB):     ref=%.3f ms (%.2f M/s) | simd=%.3f ms (%.2f M/s) | speedup=%.2fx | hit=%u | max_abs_err=%.2e | fnv=%016llx\n",
               m_ref, (total_ops / 1e6) / (m_ref / 1000.0),
               m_simd, (total_ops / 1e6) / (m_simd / 1000.0),
               m_ref / m_simd, hc_s, (double)err_c, (unsigned long long)fnv_s);
    }

    (void)sink;

    phase_gfx_aligned_free(cx); phase_gfx_aligned_free(cy); phase_gfx_aligned_free(cz);
    phase_gfx_aligned_free(ex); phase_gfx_aligned_free(ey); phase_gfx_aligned_free(ez);
    phase_gfx_aligned_free(vis_ref); phase_gfx_aligned_free(vis_simd);
    phase_gfx_aligned_free(px); phase_gfx_aligned_free(py); phase_gfx_aligned_free(pz);
    phase_gfx_aligned_free(ox_r); phase_gfx_aligned_free(oy_r); phase_gfx_aligned_free(oz_r); phase_gfx_aligned_free(ow_r);
    phase_gfx_aligned_free(ox_s); phase_gfx_aligned_free(oy_s); phase_gfx_aligned_free(oz_s); phase_gfx_aligned_free(ow_s);
    phase_gfx_aligned_free(rox); phase_gfx_aligned_free(roy); phase_gfx_aligned_free(roz);
    phase_gfx_aligned_free(idx); phase_gfx_aligned_free(idy); phase_gfx_aligned_free(idz);
    phase_gfx_aligned_free(tmin); phase_gfx_aligned_free(tmax);
    phase_gfx_aligned_free(bmin_x); phase_gfx_aligned_free(bmin_y); phase_gfx_aligned_free(bmin_z);
    phase_gfx_aligned_free(bmax_x); phase_gfx_aligned_free(bmax_y); phase_gfx_aligned_free(bmax_z);
    phase_gfx_aligned_free(hit_ref); phase_gfx_aligned_free(hit_simd);
    phase_gfx_aligned_free(thit_ref); phase_gfx_aligned_free(thit_simd);

    return fail;
}

int main(void) {
    printf("Phase GFX Math SIMD Test Suite | ISA=%s | default_threads=%u\n",
           phase_gfx_isa_name(), phase_gfx_default_threads());

    const uint32_t edge_sizes[] = { 1u, 7u, 15u, 16u, 17u, 65u, 1024u, 8193u };
    const size_t num_edges = sizeof(edge_sizes) / sizeof(edge_sizes[0]);

    int fail = 0;
    for (size_t i = 0; i < num_edges; ++i) {
        fail |= test_edge_case(edge_sizes[i]);
    }
    if (fail) {
        fprintf(stderr, "Edge case tests FAILED.\n");
        phase_gfx_pool_shutdown();
        return 1;
    }

    fail |= run_benchmarks();
    phase_gfx_pool_shutdown();

    if (fail) {
        fprintf(stderr, "Benchmark parity checks FAILED.\n");
        return 1;
    }
    printf("\nALL TESTS PASSED (100%%).\n");
    return 0;
}
