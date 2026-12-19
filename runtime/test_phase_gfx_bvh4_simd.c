#include "phase_gfx_bvh4_simd.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

int main(void) {
    printf("ISA: %s\n", phase_gfx_bvh4_isa_name());

    /* Build a deterministic 3D architectural + crystal-pillar city (2048 AABB primitives) */
    const size_t n_prims = 2048;
    phase_aabb_prim_t *prims = (phase_aabb_prim_t *)malloc(n_prims * sizeof(phase_aabb_prim_t));
    for (size_t i = 0; i < n_prims; ++i) {
        size_t gx = i & 31u;
        size_t gz = (i >> 5u) & 31u;
        size_t tier = (i >> 10u) & 1u;
        float x = ((float)gx - 15.5f) * 1.45f;
        float z = (float)gz * 1.45f + 4.0f;
        float h = 0.6f + 2.4f * fabsf(sinf((float)gx * 0.37f + (float)gz * 0.23f)) + (float)tier * 1.8f;
        float y0 = tier ? (h * 0.55f + 0.5f) : -1.5f;
        float y1 = tier ? (y0 + 0.55f) : (y0 + h);
        float w = tier ? 0.42f : 0.52f;
        prims[i].min_x = x - w; prims[i].max_x = x + w;
        prims[i].min_y = y0;    prims[i].max_y = y1;
        prims[i].min_z = z - w; prims[i].max_z = z + w;
        prims[i].prim_id = (int32_t)i;
        prims[i].mat_id = (int32_t)((gx + gz + tier * 3) & 3u);
    }

    phase_bvh4_t bvh;
    double tb0 = now_ms();
    if (phase_gfx_bvh4_build(&bvh, prims, n_prims) != 0) {
        fprintf(stderr, "BVH4 build failed\n");
        return 1;
    }
    double tb1 = now_ms();
    printf("BVH4_BUILD prims=%zu nodes=%zu ms=%.3f\n", n_prims, bvh.node_count, tb1 - tb0);

    /* Generate 640x360 = 230,400 coherent camera rays arranged in 2x2 ray packets */
    const int W = 640, H = 360;
    const size_t n_rays = (size_t)W * (size_t)H;
    phase_ray_t *rays = (phase_ray_t *)malloc(n_rays * sizeof(phase_ray_t));
    phase_hit_t *hits_sc = (phase_hit_t *)malloc(n_rays * sizeof(phase_hit_t));
    phase_hit_t *hits_si = (phase_hit_t *)malloc(n_rays * sizeof(phase_hit_t));

    size_t ri = 0;
    for (int py = 0; py < H; py += 2) {
        for (int px = 0; px < W; px += 2) {
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    float u = ((float)(px + dx) + 0.5f) / (float)W * 2.0f - 1.0f;
                    float v = 1.0f - ((float)(py + dy) + 0.5f) / (float)H * 2.0f;
                    float rx = u * 1.15f;
                    float ry = v * 0.65f - 0.14f;
                    float rz = 1.25f;
                    float inv = 1.0f / sqrtf(rx * rx + ry * ry + rz * rz);
                    rays[ri].ox = 0.0f; rays[ri].oy = 3.2f; rays[ri].oz = -2.5f;
                    rays[ri].dx = rx * inv; rays[ri].dy = ry * inv; rays[ri].dz = rz * inv;
                    rays[ri].t_max = 120.0f;
                    ri++;
                }
            }
        }
    }

    /* Warmup + 7-run median benchmark */
    phase_gfx_bvh4_trace_scalar(&bvh, rays, hits_sc, n_rays);
    phase_gfx_bvh4_trace_simd(&bvh, rays, hits_si, n_rays);

    /* Verify exact hit parity between scalar and SIMD */
    size_t id_mismatches = 0;
    float max_err = 0.0f;
    int64_t hit_count = 0;
    int64_t chk_sc = 0, chk_si = 0;
    for (size_t i = 0; i < n_rays; ++i) {
        if (hits_sc[i].prim_id != hits_si[i].prim_id) id_mismatches++;
        float err = fabsf(hits_sc[i].t_hit - hits_si[i].t_hit);
        if (err > max_err) max_err = err;
        if (hits_si[i].prim_id >= 0) hit_count++;
        chk_sc += (int64_t)(hits_sc[i].prim_id + 1) + (int64_t)(hits_sc[i].t_hit * 100.0f);
        chk_si += (int64_t)(hits_si[i].prim_id + 1) + (int64_t)(hits_si[i].t_hit * 100.0f);
    }

    double t_sc[7], t_si[7];
    for (int it = 0; it < 7; ++it) {
        double a = now_ms();
        phase_gfx_bvh4_trace_scalar(&bvh, rays, hits_sc, n_rays);
        double b = now_ms();
        t_sc[it] = b - a;
        a = now_ms();
        phase_gfx_bvh4_trace_simd(&bvh, rays, hits_si, n_rays);
        b = now_ms();
        t_si[it] = b - a;
    }
    qsort(t_sc, 7, sizeof(double), cmp_dbl);
    qsort(t_si, 7, sizeof(double), cmp_dbl);
    double med_sc = t_sc[3], med_si = t_si[3];
    printf("BVH4_TRACE rays=%zu hits=%lld scalar_ms=%.3f simd_ms=%.3f speedup=%.2fx mrays_s=%.2f id_mismatch=%zu max_err=%.3e chk_sc=%lld chk_si=%lld\n",
           n_rays, (long long)hit_count, med_sc, med_si, med_sc / med_si,
           (double)n_rays / (med_si * 1e3), id_mismatches, max_err, (long long)chk_sc, (long long)chk_si);

    /* Export binary hit + step image for real 3D render + traversal heatmap */
    FILE *fp = fopen("bvh4_frame_640x360.bin", "wb");
    if (fp) {
        int32_t hdr[2] = { W, H };
        fwrite(hdr, sizeof(int32_t), 2, fp);
        /* Unpack 2x2 packets back to scanline order */
        phase_hit_t *img = (phase_hit_t *)malloc(n_rays * sizeof(phase_hit_t));
        size_t idx = 0;
        for (int py = 0; py < H; py += 2) {
            for (int px = 0; px < W; px += 2) {
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        img[(size_t)(py + dy) * W + (px + dx)] = hits_si[idx++];
                    }
                }
            }
        }
        fwrite(img, sizeof(phase_hit_t), n_rays, fp);
        free(img);
        fclose(fp);
    }

    /* Kernel 2: Broadphase AABB overlap sweep (2048 queries x 4096 targets = 8.39M tests) */
    const size_t nq = 2048, nt = 4096;
    float *qnx = malloc(nq * sizeof(float)), *qny = malloc(nq * sizeof(float)), *qnz = malloc(nq * sizeof(float));
    float *qxx = malloc(nq * sizeof(float)), *qxy = malloc(nq * sizeof(float)), *qxz = malloc(nq * sizeof(float));
    float *tnx = malloc(nt * sizeof(float)), *tny = malloc(nt * sizeof(float)), *tnz = malloc(nt * sizeof(float));
    float *txx = malloc(nt * sizeof(float)), *txy = malloc(nt * sizeof(float)), *txz = malloc(nt * sizeof(float));

    for (size_t i = 0; i < nq; ++i) {
        float x = (float)((i * 37u) & 255u) * 0.25f;
        float y = (float)((i * 19u) & 127u) * 0.25f;
        float z = (float)((i * 53u) & 255u) * 0.25f;
        qnx[i] = x - 1.2f; qxx[i] = x + 1.2f;
        qny[i] = y - 1.2f; qxy[i] = y + 1.2f;
        qnz[i] = z - 1.2f; qxz[i] = z + 1.2f;
    }
    for (size_t i = 0; i < nt; ++i) {
        float x = (float)((i * 41u + 7u) & 255u) * 0.25f;
        float y = (float)((i * 23u + 3u) & 127u) * 0.25f;
        float z = (float)((i * 61u + 11u) & 255u) * 0.25f;
        tnx[i] = x - 1.0f; txx[i] = x + 1.0f;
        tny[i] = y - 1.0f; txy[i] = y + 1.0f;
        tnz[i] = z - 1.0f; txz[i] = z + 1.0f;
    }

    int64_t ov_sc = phase_gfx_broadphase_overlap_scalar(qnx, qny, qnz, qxx, qxy, qxz, nq, tnx, tny, tnz, txx, txy, txz, nt);
    int64_t ov_si = phase_gfx_broadphase_overlap_simd(qnx, qny, qnz, qxx, qxy, qxz, nq, tnx, tny, tnz, txx, txy, txz, nt);
    for (int it = 0; it < 7; ++it) {
        double a = now_ms();
        ov_sc = phase_gfx_broadphase_overlap_scalar(qnx, qny, qnz, qxx, qxy, qxz, nq, tnx, tny, tnz, txx, txy, txz, nt);
        t_sc[it] = now_ms() - a;
        a = now_ms();
        ov_si = phase_gfx_broadphase_overlap_simd(qnx, qny, qnz, qxx, qxy, qxz, nq, tnx, tny, tnz, txx, txy, txz, nt);
        t_si[it] = now_ms() - a;
    }
    qsort(t_sc, 7, sizeof(double), cmp_dbl);
    qsort(t_si, 7, sizeof(double), cmp_dbl);
    printf("BROADPHASE pairs=%lld/%lld scalar_ms=%.3f simd_ms=%.3f speedup=%.2fx\n",
           (long long)ov_sc, (long long)ov_si, t_sc[3], t_si[3], t_sc[3] / t_si[3]);

    int rc = (id_mismatches == 0 && max_err <= 1e-5f && ov_sc == ov_si && chk_sc == chk_si) ? 0 : 1;
    printf("ALL_TESTS=%s\n", rc == 0 ? "PASS" : "FAIL");

    free(qnx); free(qny); free(qnz); free(qxx); free(qxy); free(qxz);
    free(tnx); free(tny); free(tnz); free(txx); free(txy); free(txz);
    free(rays); free(hits_sc); free(hits_si);
    phase_gfx_bvh4_free(&bvh);
    free(prims);
    return rc;
}
