#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    const size_t w = 1280, h = 720, n_q = 4, n_sq = 16, n_prims = 256;
    float p_min_x[256], p_min_y[256], p_min_z[256], p_max_x[256], p_max_y[256], p_max_z[256];
    float sq_min_x[16], sq_min_y[16], sq_min_z[16], sq_max_x[16], sq_max_y[16], sq_max_z[16];
    float q_min_x[4], q_min_y[4], q_min_z[4], q_max_x[4], q_max_y[4], q_max_z[4];

    for (size_t q = 0; q < n_q; ++q) {
        float qnx = 10000.0f, qny = 10000.0f, qnz = 10000.0f, qxx = -10000.0f, qxy = -10000.0f, qxz = -10000.0f;
        size_t qx_off = (q & 1u) * 8u, qz_off = ((q >> 1u) & 1u) * 8u;
        for (size_t s = 0; s < 4; ++s) {
            size_t sq_idx = q * 4 + s;
            float snx = 10000.0f, sny = 10000.0f, snz = 10000.0f, sxx = -10000.0f, sxy = -10000.0f, sxz = -10000.0f;
            size_t sx_off = qx_off + (s & 1u) * 4u, sz_off = qz_off + ((s >> 1u) & 1u) * 4u;
            for (size_t k = 0; k < 16; ++k) {
                size_t pi = sq_idx * 16 + k;
                size_t gx = sx_off + (k & 3u), gz = sz_off + ((k >> 2u) & 3u);
                float cx = ((float)gx - 7.5f) * 1.5f;
                float cz = (float)gz * 1.5f + 5.0f;
                float hval = 0.8f + (float)((gx * 7u + gz * 13u) & 15u) * 0.22f;
                float bnx = cx - 0.55f, bxx = cx + 0.55f, bny = -1.5f, bxy = -1.5f + hval, bnz = cz - 0.55f, bxz = cz + 0.55f;
                p_min_x[pi] = bnx; p_min_y[pi] = bny; p_min_z[pi] = bnz;
                p_max_x[pi] = bxx; p_max_y[pi] = bxy; p_max_z[pi] = bxz;
                if (bnx < snx) snx = bnx; if (bny < sny) sny = bny; if (bnz < snz) snz = bnz;
                if (bxx > sxx) sxx = bxx; if (bxy > sxy) sxy = bxy; if (bxz > sxz) sxz = bxz;
            }
            sq_min_x[sq_idx] = snx; sq_min_y[sq_idx] = sny; sq_min_z[sq_idx] = snz;
            sq_max_x[sq_idx] = sxx; sq_max_y[sq_idx] = sxy; sq_max_z[sq_idx] = sxz;
            if (snx < qnx) qnx = snx; if (sny < qny) qny = sny; if (snz < qnz) qnz = snz;
            if (sxx > qxx) qxx = sxx; if (sxy > qxy) qxy = sxy; if (sxz > qxz) qxz = sxz;
        }
        q_min_x[q] = qnx; q_min_y[q] = qny; q_min_z[q] = qnz;
        q_max_x[q] = qxx; q_max_y[q] = qxy; q_max_z[q] = qxz;
    }

    const float ox = 0.0f, oy = 3.2f, oz = -2.5f;
    const float lx = 0.57735f, ly = 0.70710f, lz = -0.40825f;
    const float inv_lx = 1.0f / lx, inv_ly = 1.0f / ly, inv_lz = 1.0f / lz;
    const float rz = 1.25f, inv_z = 1.0f / rz;
    int64_t total = 0;

    for (size_t py = 0; py < h; ++py) {
        float v = 1.0f - (((float)py + 0.5f) / 720.0f) * 2.0f;
        float ry = v * 0.65f - 0.14f;
        float inv_y = (ry > -0.0001f && ry < 0.0001f) ? 10000.0f : (1.0f / ry);
        int64_t row_acc = 0;
        for (size_t px = 0; px < w; ++px) {
            float u = (((float)px + 0.5f) / 1280.0f) * 2.0f - 1.0f;
            float rx = u * 1.15f;
            float inv_x = (rx > -0.0001f && rx < 0.0001f) ? 10000.0f : (1.0f / rx);
            float best_t = 120.0f;
            int64_t best_id = -1;
            for (size_t q = 0; q < n_q; ++q) {
                float tx1 = (q_min_x[q] - ox) * inv_x, tx2 = (q_max_x[q] - ox) * inv_x;
                float ty1 = (q_min_y[q] - oy) * inv_y, ty2 = (q_max_y[q] - oy) * inv_y;
                float tz1 = (q_min_z[q] - oz) * inv_z, tz2 = (q_max_z[q] - oz) * inv_z;
                float tmin = tx1 < tx2 ? tx1 : tx2, tfar = tx1 > tx2 ? tx1 : tx2;
                float tyn = ty1 < ty2 ? ty1 : ty2, tyx = ty1 > ty2 ? ty1 : ty2;
                if (tyn > tmin) tmin = tyn; if (tyx < tfar) tfar = tyx;
                float tzn = tz1 < tz2 ? tz1 : tz2, tzx = tz1 > tz2 ? tz1 : tz2;
                if (tzn > tmin) tmin = tzn; if (tzx < tfar) tfar = tzx;
                if (tfar >= tmin && tfar > 0.0f && tmin < best_t) {
                    for (size_t s = 0; s < 4; ++s) {
                        size_t sq = q * 4 + s;
                        float stx1 = (sq_min_x[sq] - ox) * inv_x, stx2 = (sq_max_x[sq] - ox) * inv_x;
                        float sty1 = (sq_min_y[sq] - oy) * inv_y, sty2 = (sq_max_y[sq] - oy) * inv_y;
                        float stz1 = (sq_min_z[sq] - oz) * inv_z, stz2 = (sq_max_z[sq] - oz) * inv_z;
                        float stmin = stx1 < stx2 ? stx1 : stx2, stfar = stx1 > stx2 ? stx1 : stx2;
                        float styn = sty1 < sty2 ? sty1 : sty2, styx = sty1 > sty2 ? sty1 : sty2;
                        if (styn > stmin) stmin = styn; if (styx < stfar) stfar = styx;
                        float stzn = stz1 < stz2 ? stz1 : stz2, stzx = stz1 > stz2 ? stz1 : stz2;
                        if (stzn > stmin) stmin = stzn; if (stzx < stfar) stfar = stzx;
                        if (stfar >= stmin && stfar > 0.0f && stmin < best_t) {
                            for (size_t k = 0; k < 16; ++k) {
                                size_t pi = sq * 16 + k;
                                float ptx1 = (p_min_x[pi] - ox) * inv_x, ptx2 = (p_max_x[pi] - ox) * inv_x;
                                float pty1 = (p_min_y[pi] - oy) * inv_y, pty2 = (p_max_y[pi] - oy) * inv_y;
                                float ptz1 = (p_min_z[pi] - oz) * inv_z, ptz2 = (p_max_z[pi] - oz) * inv_z;
                                float ptmin = ptx1 < ptx2 ? ptx1 : ptx2, ptfar = ptx1 > ptx2 ? ptx1 : ptx2;
                                float ptyn = pty1 < pty2 ? pty1 : pty2, ptyx = pty1 > pty2 ? pty1 : pty2;
                                if (ptyn > ptmin) ptmin = ptyn; if (ptyx < ptfar) ptfar = ptyx;
                                float ptzn = ptz1 < ptz2 ? ptz1 : ptz2, ptzx = ptz1 > ptz2 ? ptz1 : ptz2;
                                if (ptzn > ptmin) ptmin = ptzn; if (ptzx < ptfar) ptfar = ptzx;
                                if (ptfar >= ptmin && ptfar > 0.0f && ptmin < best_t) {
                                    float th = ptmin > 0.0f ? ptmin : ptfar;
                                    if (th < best_t) { best_t = th; best_id = (int64_t)pi; }
                                }
                            }
                        }
                    }
                }
            }
            int64_t shadow = 0;
            if (best_id >= 0) {
                float hx = ox + rx * best_t + lx * 0.01f;
                float hy = oy + ry * best_t + ly * 0.01f;
                float hz = oz + rz * best_t + lz * 0.01f;
                for (size_t q = 0; q < n_q && !shadow; ++q) {
                    float tx1 = (q_min_x[q] - hx) * inv_lx, tx2 = (q_max_x[q] - hx) * inv_lx;
                    float ty1 = (q_min_y[q] - hy) * inv_ly, ty2 = (q_max_y[q] - hy) * inv_ly;
                    float tz1 = (q_min_z[q] - hz) * inv_lz, tz2 = (q_max_z[q] - hz) * inv_lz;
                    float tmin = tx1 < tx2 ? tx1 : tx2, tfar = tx1 > tx2 ? tx1 : tx2;
                    float tyn = ty1 < ty2 ? ty1 : ty2, tyx = ty1 > ty2 ? ty1 : ty2;
                    if (tyn > tmin) tmin = tyn; if (tyx < tfar) tfar = tyx;
                    float tzn = tz1 < tz2 ? tz1 : tz2, tzx = tz1 > tz2 ? tz1 : tz2;
                    if (tzn > tmin) tmin = tzn; if (tzx < tfar) tfar = tzx;
                    if (tfar >= tmin && tfar > 0.0f && tmin < 40.0f) {
                        for (size_t s = 0; s < 4 && !shadow; ++s) {
                            size_t sq = q * 4 + s;
                            for (size_t k = 0; k < 16 && !shadow; ++k) {
                                size_t pi = sq * 16 + k;
                                float ptx1 = (p_min_x[pi] - hx) * inv_lx, ptx2 = (p_max_x[pi] - hx) * inv_lx;
                                float pty1 = (p_min_y[pi] - hy) * inv_ly, pty2 = (p_max_y[pi] - hy) * inv_ly;
                                float ptz1 = (p_min_z[pi] - hz) * inv_lz, ptz2 = (p_max_z[pi] - hz) * inv_lz;
                                float ptmin = ptx1 < ptx2 ? ptx1 : ptx2, ptfar = ptx1 > ptx2 ? ptx1 : ptx2;
                                float ptyn = pty1 < pty2 ? pty1 : pty2, ptyx = pty1 > pty2 ? pty1 : pty2;
                                if (ptyn > ptmin) ptmin = ptyn; if (ptyx < ptfar) ptfar = ptyx;
                                float ptzn = ptz1 < ptz2 ? ptz1 : ptz2, ptzx = ptz1 > ptz2 ? ptz1 : ptz2;
                                if (ptzn > ptmin) ptmin = ptzn; if (ptzx < ptfar) ptfar = ptzx;
                                if (ptfar >= ptmin && ptfar > 0.0f && ptmin < 40.0f) shadow = 1;
                            }
                        }
                    }
                }
                row_acc += (best_id + 1) * 2 + shadow;
            }
        }
        total += row_acc;
    }
    printf("%lld\n", (long long)total);
    return 0;
}
