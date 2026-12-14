#include "phase_qtt.h"

#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

typedef struct {
    int64_t handle;
    int tid;
    int ok;
} WorkerArgs;

static void *ad_writer_worker(void *arg) {
    WorkerArgs *w = (WorkerArgs *)arg;
    int32_t pxyz[3] = { 1, 1, 1 };
    float ptarg[4] = { 2.0f, 1.0f, 0.5f, 0.25f };
    int ok = 1;
    for (int iter = 0; iter < 16; ++iter) {
        double loss = phase_qtt_cpu_ad_step(w->handle, pxyz, ptarg, 1u, 0.01f, 0.0f, 0u);
        if (!isfinite(loss)) { ok = 0; break; }
    }
    w->ok = ok;
    return NULL;
}

static void *gpu_upload_worker(void *arg) {
    WorkerArgs *w = (WorkerArgs *)arg;
    int32_t b0[3] = { 0, 0, 0 };
    float q[4] = { 0.5f, 0.5f, 0.5f, 0.0f };
    float out[4] = { 0 };
    int ok = 1;
    for (int iter = 0; iter < 8; ++iter) {
        int32_t rc = phase_qtt_gpu_upload_sample(w->handle, b0, 1u, q, out, 1u, 1.0f, 0);
        if (rc != 0 || !isfinite(out[0])) { ok = 0; break; }
    }
    w->ok = ok;
    return NULL;
}

static void *brick_worker(void *arg) {
    WorkerArgs *w = (WorkerArgs *)arg;
    float brick[512 * 4];
    int ok = 1;
    for (int iter = 0; iter < 32; ++iter) {
        size_t bx = (size_t)((iter + w->tid) & 7);
        size_t by = (size_t)((iter * 3 + w->tid) & 7);
        size_t bz = (size_t)((iter * 5 + w->tid) & 7);
        int32_t rc = phase_qtt_cpu_decompress_brick(w->handle, bx, by, bz, 1.0f, brick, 512 * 4);
        if (rc != 0) { ok = 0; break; }
        float v0 = phase_qtt_cpu_eval_voxel(w->handle, bx * 8u, by * 8u, bz * 8u, 0u);
        if (fabsf(brick[0] - v0) > 1e-5f) { ok = 0; break; }
    }
    w->ok = ok;
    return NULL;
}

int main(void) {
    assert(phase_qtt_cpu_live_allocs() == 0);
    assert(phase_qtt_cpu_live_bytes() == 0);

    /* 1. 64^3 x 4 L1-SH TT-SVD compression (matching V2-Lab max_chi=48, rel_tol=2e-3) */
    double t0 = now_ms();
    int64_t h_l1sh = phase_qtt_cpu_compress_l1sh(NULL, 0, 64, 48, 2e-3);
    double t_l1sh = now_ms() - t0;
    assert(h_l1sh >= 1);
    assert(phase_qtt_cpu_side(h_l1sh) == 64);
    assert(phase_qtt_cpu_channels(h_l1sh) == 4);
    int64_t cbytes = phase_qtt_cpu_compressed_bytes(h_l1sh);
    int64_t dbytes = phase_qtt_cpu_dense_bytes(h_l1sh);
    double rmse = phase_qtt_cpu_rmse(h_l1sh);
    double ratio = (double)dbytes / (double)cbytes;
    printf("QTT 64^3x4 L1-SH: compress=%.2fms ratio=%.1fx (%lldB / %lldB) rmse=%.3e max_rank=%lld\n",
           t_l1sh, ratio, (long long)cbytes, (long long)dbytes, rmse,
           (long long)phase_qtt_cpu_max_rank(h_l1sh));
    assert(ratio > 20.0);
    assert(rmse < 1e-3);

    /* Exact lossless full-rank check on 8^3 x 4 (proves LAPACK TT-SVD math exactness!) */
    int64_t h_exact = phase_qtt_cpu_compress_l1sh(NULL, 0, 8, 64, 0.0);
    assert(h_exact >= 1);
    printf("QTT 8^3x4 lossless TT-SVD rmse=%.3e\n", phase_qtt_cpu_rmse(h_exact));
    assert(phase_qtt_cpu_rmse(h_exact) < 1e-6);
    assert(phase_qtt_cpu_free(h_exact) == 0);

    /* Benchmark zero-alloc 8^3 L1-SH brick decompression + exact parity with eval_voxel */
    float brick_l1[512 * 4];
    int64_t allocs_before = phase_qtt_cpu_live_allocs();
    double tb0 = now_ms();
    for (int i = 0; i < 200; ++i) {
        int32_t rc = phase_qtt_cpu_decompress_brick(h_l1sh, (size_t)(i & 7), (size_t)((i >> 3) & 7), 3u, 1.0f, brick_l1, 512 * 4);
        assert(rc == 0);
    }
    double l1_brick_ms = (now_ms() - tb0) / 200.0;
    assert(phase_qtt_cpu_live_allocs() == allocs_before); /* strictly 0 allocs! */
    assert(phase_qtt_cpu_decompress_brick(h_l1sh, 2, 3, 4, 1.0f, brick_l1, 512 * 4) == 0);
    for (size_t lx = 0; lx < 8; ++lx) {
        for (size_t ly = 0; ly < 8; ++ly) {
            for (size_t lz = 0; lz < 8; ++lz) {
                for (size_t c = 0; c < 4; ++c) {
                    float bv = brick_l1[(lz * 64u + ly * 8u + lx) * 4u + c];
                    float ev = phase_qtt_cpu_eval_voxel(h_l1sh, 16u + lx, 24u + ly, 32u + lz, c);
                    assert(fabsf(bv - ev) < 1e-5f);
                }
            }
        }
    }
    printf("QTT 64^3x4 8^3 brick decompress: %.4f ms/brick (zero alloc)\n", l1_brick_ms);

    /* 2. 64^3 scalar & 128^3 scalar compression */
    int64_t h_s64 = phase_qtt_cpu_compress(NULL, 0, 64, 1, 24, 1e-3);
    assert(h_s64 >= 1);
    float brick_s[512];
    int64_t allocs_s64 = phase_qtt_cpu_live_allocs();
    double ts0 = now_ms();
    for (int i = 0; i < 500; ++i) {
        assert(phase_qtt_cpu_decompress_brick(h_s64, (size_t)(i & 7), (size_t)((i >> 3) & 7), 2u, 1.0f, brick_s, 512) == 0);
    }
    double s64_brick_ms = (now_ms() - ts0) / 500.0;
    assert(phase_qtt_cpu_live_allocs() == allocs_s64);
    printf("QTT 64^3 scalar: ratio=%.1fx rmse=%.3e brick=%.4f ms/brick\n",
           (double)phase_qtt_cpu_dense_bytes(h_s64) / (double)phase_qtt_cpu_compressed_bytes(h_s64),
           phase_qtt_cpu_rmse(h_s64), s64_brick_ms);
    assert(phase_qtt_cpu_rmse(h_s64) < 1e-3);

    double t128_0 = now_ms();
    int64_t h_s128 = phase_qtt_cpu_compress(NULL, 0, 128, 1, 24, 1e-3);
    double t128 = now_ms() - t128_0;
    assert(h_s128 >= 1);
    double r128 = (double)phase_qtt_cpu_dense_bytes(h_s128) / (double)phase_qtt_cpu_compressed_bytes(h_s128);
    printf("QTT 128^3 scalar: compress=%.2fms ratio=%.1fx rmse=%.3e\n",
           t128, r128, phase_qtt_cpu_rmse(h_s128));
    assert(r128 > 50.0);
    assert(phase_qtt_cpu_rmse(h_s128) < 1e-3);
    assert(phase_qtt_cpu_decompress_brick(h_s128, 15, 15, 15, 1.0f, brick_s, 512) == 0);
    float corner128 = phase_qtt_cpu_eval_voxel(h_s128, 127, 127, 127, 0);
    assert(fabsf(brick_s[7 * 64 + 7 * 8 + 7] - corner128) < 1e-5f);

    /* 3. Metal MTLTextureType3D upload + HW/SW trilinear + clamp_to_edge parity */
    assert(phase_qtt_gpu_available() == 1);
    enum { NQ = 12 };
    float coords[NQ * 4] = {
        /* Exact voxel centers for nearest check */
        0.5f / 64.0f,  0.5f / 64.0f,  0.5f / 64.0f, 0.0f,
        63.5f / 64.0f, 63.5f / 64.0f, 63.5f / 64.0f, 0.0f,
        20.5f / 64.0f, 35.5f / 64.0f, 44.5f / 64.0f, 0.0f,
        /* Interior fractional trilinear coordinates */
        0.25f, 0.37f, 0.61f, 0.0f,
        0.73f, 0.19f, 0.82f, 0.0f,
        0.50f, 0.50f, 0.50f, 0.0f,
        /* Exact clamp_to_edge boundaries at 0.0, 1.0, and OOB */
        0.0f,  0.0f,  0.0f,  0.0f,
        1.0f,  1.0f,  1.0f,  0.0f,
        -0.5f, 0.25f, 1.5f,  0.0f,
        1.5f, -0.25f, 0.0f,  0.0f,
        0.0f,  1.0f,  0.5f,  0.0f,
        NAN,   0.5f,  0.5f,  0.0f,
    };
    float out_near[NQ * 4], out_hw[NQ * 4], out_sw[NQ * 4];
    assert(phase_qtt_gpu_upload_sample(h_l1sh, NULL, 0, coords, out_near, NQ, 1.0f, 0) == 0);
    assert(phase_qtt_gpu_upload_sample(h_l1sh, NULL, 0, coords, out_hw,   NQ, 1.0f, 1) == 0);
    assert(phase_qtt_gpu_upload_sample(h_l1sh, NULL, 0, coords, out_sw,   NQ, 1.0f, 2) == 0);

    /* Nearest exact voxel check */
    for (size_t c = 0; c < 4; ++c) {
        float e0 = phase_qtt_cpu_eval_voxel(h_l1sh, 0, 0, 0, c);
        float e1 = phase_qtt_cpu_eval_voxel(h_l1sh, 63, 63, 63, c);
        float e2 = phase_qtt_cpu_eval_voxel(h_l1sh, 20, 35, 44, c);
        assert(fabsf(out_near[0 * 4 + c] - e0) < 1e-5f);
        assert(fabsf(out_near[1 * 4 + c] - e1) < 1e-5f);
        assert(fabsf(out_near[2 * 4 + c] - e2) < 1e-5f);
        /* clamp_to_edge at 0.0 and 1.0 MUST equal corner texels (0,0,0) and (63,63,63)! */
        assert(fabsf(out_hw[6 * 4 + c] - e0) < 1e-5f);
        assert(fabsf(out_sw[6 * 4 + c] - e0) < 1e-5f);
        assert(fabsf(out_hw[7 * 4 + c] - e1) < 1e-5f);
        assert(fabsf(out_sw[7 * 4 + c] - e1) < 1e-5f);
    }
    /* HW vs SW trilinear parity across all 12 queries including boundaries & NaN clamp */
    float max_hw_sw_diff = 0.0f;
    for (int i = 0; i < NQ * 4; ++i) {
        assert(isfinite(out_hw[i]) && isfinite(out_sw[i]));
        float d = fabsf(out_hw[i] - out_sw[i]);
        if (d > max_hw_sw_diff) max_hw_sw_diff = d;
    }
    printf("Metal 3D HW vs SW trilinear max_diff=%.3e (incl. 0.0/1.0/OOB/NaN clamp_to_edge)\n", max_hw_sw_diff);
    assert(max_hw_sw_diff < 1e-3f);

    /* Partial brick dynamic-gain update test (brick (2,4,5) -> voxels [16..24, 32..40, 40..48]) */
    int32_t single_brick[3] = {2, 4, 5};
    float out_upd[NQ * 4];
    assert(phase_qtt_gpu_upload_sample(h_l1sh, single_brick, 1, coords, out_upd, NQ, 2.0f, 0) == 0);
    for (size_t c = 0; c < 4; ++c) {
        /* Voxel (0,0,0) untouched (gain 1.0), voxel (20,35,44) scaled 2.0x! */
        assert(fabsf(out_upd[0 * 4 + c] - out_near[0 * 4 + c]) < 1e-5f);
        assert(fabsf(out_upd[2 * 4 + c] - 2.0f * out_near[2 * 4 + c]) < 1e-5f);
    }

    /* Scalar 64^3 Metal 3D upload test */
    float out_s_gpu[4];
    assert(phase_qtt_gpu_upload_sample(h_s64, NULL, 0, coords, out_s_gpu, 1, 1.0f, 0) == 0);
    assert(fabsf(out_s_gpu[0] - phase_qtt_cpu_eval_voxel(h_s64, 0, 0, 0, 0)) < 1e-5f);
    assert(fabsf(out_s_gpu[3] - 1.0f) < 1e-6f);

    /* 4. Reverse-mode AD exact central FD check + AdamW optimization on BOTH L1-SH & scalar */
    int32_t probes[4 * 3] = {
        10, 12, 14,
        25, 30, 35,
        40, 20, 50,
        55, 58, 12,
    };
    float targets_l1[4 * 4];
    float targets_sc[4];
    for (int p = 0; p < 4; ++p) {
        for (size_t c = 0; c < 4; ++c) {
            float cur = phase_qtt_cpu_eval_voxel(h_l1sh, (size_t)probes[p * 3], (size_t)probes[p * 3 + 1], (size_t)probes[p * 3 + 2], c);
            targets_l1[p * 4 + c] = cur + 0.15f * ((p & 1) ? -1.0f : 1.0f);
        }
        float curs = phase_qtt_cpu_eval_voxel(h_s64, (size_t)probes[p * 3], (size_t)probes[p * 3 + 1], (size_t)probes[p * 3 + 2], 0);
        targets_sc[p] = curs + 0.12f;
    }

    double fd_err_l1 = phase_qtt_cpu_ad_verify_fd(h_l1sh, probes, targets_l1, 4, 16);
    double fd_err_sc = phase_qtt_cpu_ad_verify_fd(h_s64, probes, targets_sc, 4, 16);
    printf("QTT Reverse-Mode AD central FD max_err: L1-SH=%.3e | scalar=%.3e\n", fd_err_l1, fd_err_sc);
    assert(isfinite(fd_err_l1) && fd_err_l1 < 1e-5);
    assert(isfinite(fd_err_sc) && fd_err_sc < 1e-5);

    double loss0 = phase_qtt_cpu_ad_step(h_l1sh, probes, targets_l1, 4, 0.0f, 0.0f, 0);
    double loss_last = loss0;
    for (int step = 0; step < 50; ++step) {
        loss_last = phase_qtt_cpu_ad_step(h_l1sh, probes, targets_l1, 4, 0.01f, 0.0f, 0);
    }
    double loss_after = phase_qtt_cpu_ad_step(h_l1sh, probes, targets_l1, 4, 0.0f, 0.0f, 0);
    printf("QTT L1-SH AD optimization: loss0=%.3e -> after 50 AdamW steps=%.3e (%.1fx drop)\n",
           loss0, loss_after, loss0 / (loss_after + 1e-18));
    assert(loss_after < loss0 * 0.05);
    (void)loss_last;

    /* 5. Multi-threaded brick decompression + eval_voxel (TSan check) */
    pthread_t th[4];
    WorkerArgs args[4];
    for (int t = 0; t < 4; ++t) {
        args[t].handle = h_l1sh;
        args[t].tid = t;
        args[t].ok = 0;
        assert(pthread_create(&th[t], NULL, brick_worker, &args[t]) == 0);
    }
    for (int t = 0; t < 4; ++t) {
        assert(pthread_join(th[t], NULL) == 0);
        assert(args[t].ok == 1);
    }

    /* 6. Edge-case & adversarial guards */
    assert(phase_qtt_cpu_compress(NULL, 0, 63, 4, 16, 1e-3) < 0);
    assert(phase_qtt_cpu_compress(NULL, 0, 4, 4, 16, 1e-3) < 0);
    assert(phase_qtt_cpu_compress(NULL, 0, 256, 4, 16, 1e-3) < 0);
    assert(phase_qtt_cpu_compress(NULL, 0, 64, 3, 16, 1e-3) < 0);
    assert(phase_qtt_cpu_decompress_brick(h_l1sh, 8, 0, 0, 1.0f, brick_l1, 512 * 4) < 0);
    assert(phase_qtt_cpu_decompress_brick(h_l1sh, 0, 0, 0, 1.0f, brick_l1, 100) < 0);
    assert(phase_qtt_cpu_decompress_brick(h_l1sh, 0, 0, 0, NAN, brick_l1, 512 * 4) < 0);
    assert(isnan(phase_qtt_cpu_eval_voxel(h_l1sh, 64, 0, 0, 0)));
    assert(isnan(phase_qtt_cpu_eval_voxel(h_l1sh, 0, 0, 0, 4)));
    assert(isnan(phase_qtt_cpu_eval_voxel(999, 0, 0, 0, 0)));
    int32_t bad_brick[3] = {8, 0, 0};
    assert(phase_qtt_gpu_upload_sample(h_l1sh, bad_brick, 1, coords, out_near, 1, 1.0f, 0) < 0);
    assert(phase_qtt_gpu_upload_sample(h_l1sh, NULL, 0, coords, out_near, 1, 1.0f, 9) < 0);
    int32_t oob_probe[3] = {64, 0, 0};
    assert(isnan(phase_qtt_cpu_ad_step(h_l1sh, oob_probe, targets_l1, 1, 0.01f, 0.0f, 0)));

    /* 6b. High-rank (max_chi=72 > 64) heap-scratch path in decompress_brick & eval_voxel + Metal +INF/-INF clamp */
    {
        size_t s32 = 32u;
        size_t tot32 = s32 * s32 * s32 * 4u;
        float *noisy = (float *)malloc(tot32 * sizeof(float));
        assert(noisy != NULL);
        uint32_t st = 0x13579BDFu;
        for (size_t i = 0; i < tot32; ++i) {
            st ^= st << 13; st ^= st >> 17; st ^= st << 5;
            noisy[i] = (float)(st & 0xFFFFu) * (1.0f / 65535.0f);
        }
        int64_t h_hi = phase_qtt_cpu_compress(noisy, tot32, s32, 4u, 72u, 0.0);
        assert(h_hi >= 1);
        assert(phase_qtt_cpu_max_rank(h_hi) > 64);
        float hi_brick[512 * 4];
        int64_t hi_allocs_before = phase_qtt_cpu_live_allocs();
        assert(phase_qtt_cpu_decompress_brick(h_hi, 1, 2, 3, 1.0f, hi_brick, 512 * 4) == 0);
        float ev_hi = phase_qtt_cpu_eval_voxel(h_hi, 1 * 8 + 3, 2 * 8 + 5, 3 * 8 + 7, 2);
        assert(phase_qtt_cpu_live_allocs() == hi_allocs_before); /* strictly 0 allocs even for max_chi > 64! */
        float br_hi = hi_brick[(7 * 64 + 5 * 8 + 3) * 4 + 2];
        assert(fabsf(ev_hi - br_hi) < 1e-5f);
        /* Verify Metal 3D +INF clamps to 1.0 (corner 31,31,31) and -INF/NaN clamp to 0.0 (corner 0,0,0) */
        if (phase_qtt_gpu_available()) {
            float inf_coords[12] = {
                INFINITY, INFINITY, INFINITY, 0.0f,
                -INFINITY, -INFINITY, -INFINITY, 0.0f,
                NAN, NAN, NAN, 0.0f
            };
            float inf_out[12] = {0};
            assert(phase_qtt_gpu_upload_sample(h_hi, NULL, 0, inf_coords, inf_out, 3, 1.0f, 1) == 0);
            float cmax = phase_qtt_cpu_eval_voxel(h_hi, 31, 31, 31, 0);
            float cmin = phase_qtt_cpu_eval_voxel(h_hi, 0, 0, 0, 0);
            assert(fabsf(inf_out[0] - cmax) < 1e-5f);
            assert(fabsf(inf_out[4] - cmin) < 1e-5f);
            assert(fabsf(inf_out[8] - cmin) < 1e-5f);
        }
        assert(phase_qtt_cpu_free(h_hi) == 0);
        /* Generational handle ABA guard: re-compressing reuses slot with NEW generation */
        int64_t h_hi2 = phase_qtt_cpu_compress(NULL, 0, 8u, 1u, 8u, 1e-3);
        assert(h_hi2 >= 1 && h_hi2 != h_hi);
        assert(isnan(phase_qtt_cpu_eval_voxel(h_hi, 0, 0, 0, 0)));
        assert(phase_qtt_cpu_free(h_hi) < 0);
        assert(phase_qtt_cpu_free(h_hi2) == 0);
        free(noisy);
    }

    /* 6c. Sprint V2.4H hardening checks: 1e38f overflow, +Inf rel_tol, AD RMSE invalidation,
     *     cross-handle GPU isolation, and concurrent AD + GPU upload TSan test */
    {
        /* +Inf rel_tol rejected */
        assert(phase_qtt_cpu_compress_l1sh(NULL, 0, 16u, 16u, INFINITY) < 0);
        /* 1e38f overflowing volume rejected cleanly with 0 leaks */
        size_t ov_tot = 16u * 16u * 16u * 4u;
        float *ov = (float *)malloc(ov_tot * sizeof(float));
        assert(ov != NULL);
        for (size_t i = 0; i < ov_tot; ++i) ov[i] = 1e38f;
        assert(phase_qtt_cpu_compress_l1sh(ov, ov_tot, 16u, 8u, 1e-4) < 0);
        free(ov);

        /* Cross-handle GPU texture isolation + AD RMSE invalidation + concurrent AD/GPU */
        size_t s16 = 16u * 16u * 16u * 4u;
        float *v10 = (float *)malloc(s16 * sizeof(float));
        float *v0  = (float *)malloc(s16 * sizeof(float));
        assert(v10 != NULL && v0 != NULL);
        for (size_t i = 0; i < s16; ++i) { v10[i] = 10.0f; v0[i] = 0.0f; }
        int64_t ha = phase_qtt_cpu_compress_l1sh(v10, s16, 16u, 8u, 1e-4);
        int64_t hb = phase_qtt_cpu_compress_l1sh(v0,  s16, 16u, 8u, 1e-4);
        assert(ha >= 1 && hb >= 1);
        float qpos[4] = { 0.75f, 0.75f, 0.75f, 0.0f };
        float oa[4] = {0}, ob[4] = {0};
        int32_t b0[3] = { 0, 0, 0 };
        assert(phase_qtt_gpu_upload_sample(ha, NULL, 0, qpos, oa, 1, 1.0f, 0) == 0);
        assert(phase_qtt_gpu_upload_sample(hb, b0, 1, qpos, ob, 1, 1.0f, 0) == 0);
        assert(fabsf(oa[0] - 10.0f) < 1e-3f);
        assert(fabsf(ob[0]) < 1e-5f);
        assert(phase_qtt_cpu_free(ha) == 0);
        assert(phase_qtt_gpu_upload_sample(hb, b0, 1, qpos, ob, 1, 1.0f, 0) == 0);
        assert(fabsf(ob[0]) < 1e-5f);

        /* AD with huge target overflowing loss rejects without corrupting cores */
        int32_t p1[3] = { 1, 1, 1 };
        float bad_t[4] = { 1e38f, 1e38f, 1e38f, 1e38f };
        /* Note: (0 - 1e38)^2 = 1e76 fits f64, so test lr=1e38 triggering non-finite core update! */
        assert(isnan(phase_qtt_cpu_ad_step(hb, p1, bad_t, 1u, 1e38f, 0.0f, 0u)));
        assert(isfinite(phase_qtt_cpu_eval_voxel(hb, 1, 1, 1, 0)));

        /* Concurrent AD writer + GPU snapshot/upload reader under TSan */
        pthread_t th_ad, th_gpu;
        WorkerArgs wad = { hb, 0, 0 }, wgpu = { hb, 1, 0 };
        assert(pthread_create(&th_ad, NULL, ad_writer_worker, &wad) == 0);
        assert(pthread_create(&th_gpu, NULL, gpu_upload_worker, &wgpu) == 0);
        assert(pthread_join(th_ad, NULL) == 0);
        assert(pthread_join(th_gpu, NULL) == 0);
        assert(wad.ok == 1 && wgpu.ok == 1);
        /* Stale RMSE was invalidated after AD mutation */
        assert(isnan(phase_qtt_cpu_rmse(hb)));

        assert(phase_qtt_cpu_free(hb) == 0);
        free(v10);
        free(v0);
    }

    /* 7. Clean free & deterministic zero-leak verification */
    assert(phase_qtt_cpu_free(h_l1sh) == 0);
    assert(phase_qtt_cpu_free(h_l1sh) < 0); /* double free rejected */
    assert(phase_qtt_cpu_free(h_s64) == 0);
    assert(phase_qtt_cpu_free(h_s128) == 0);
    phase_qtt_gpu_shutdown();

    printf("QTT leak check: live_allocs=%lld live_bytes=%lld\n",
           (long long)phase_qtt_cpu_live_allocs(), (long long)phase_qtt_cpu_live_bytes());
    assert(phase_qtt_cpu_live_allocs() == 0);
    assert(phase_qtt_cpu_live_bytes() == 0);
    printf("ALL phase_qtt TESTS PASSED!\n");
    return 0;
}
