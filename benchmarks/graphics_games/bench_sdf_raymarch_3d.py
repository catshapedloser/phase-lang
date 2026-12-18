#!/usr/bin/env python3
import sys
import numpy as np


def clamp01(x):
    return np.clip(x, 0.0, 1.0)


def smin_poly(a, b, k):
    diff = np.abs(a - b)
    h = np.maximum(k - diff, 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def map_obj(px, py, pz):
    dy0 = py - 0.15
    d_core = np.sqrt(px * px + dy0 * dy0 + pz * pz) - 0.78
    ty = dy0 * 0.8660254 - pz * 0.5
    tz = dy0 * 0.5 + pz * 0.8660254
    qx = np.sqrt(px * px + tz * tz) - 1.15
    d_torus = np.sqrt(qx * qx + ty * ty) - 0.24
    return smin_poly(d_core, d_torus, 0.36)


def map_scene(px, py, pz):
    return np.minimum(py + 1.0, map_obj(px, py, pz))


def aces_tonemap(x):
    num = x * (2.51 * x + 0.03)
    den = x * (2.43 * x + 0.59) + 0.14
    return clamp01(num / den)


def main():
    w = 512
    h = 512
    max_steps = 20
    shadow_steps = 5

    ro_x = 0.0
    ro_y = 1.05
    ro_z = -3.45

    f_len = np.sqrt(1.00 * 1.00 + 3.45 * 3.45)
    fw_y = -1.00 / f_len
    fw_z = 3.45 / f_len
    up_y = fw_z
    up_z = -fw_y

    l_len = np.sqrt(0.60 * 0.60 + 0.85 * 0.85 + 0.55 * 0.55)
    lx = 0.60 / l_len
    ly = 0.85 / l_len
    lz = -0.55 / l_len

    px_idx = np.arange(w, dtype=np.float64)
    py_idx = np.arange(h, dtype=np.float64)
    u = ((px_idx + 0.5) / 512.0) * 2.0 - 1.0
    v = 1.0 - ((py_idx + 0.5) / 512.0) * 2.0
    ug, vg = np.meshgrid(u, v)

    rx_raw = ug.ravel()
    ry_raw = (vg * up_y + 1.65 * fw_y).ravel()
    rz_raw = (vg * up_z + 1.65 * fw_z).ravel()
    r_inv = 1.0 / np.sqrt(rx_raw * rx_raw + ry_raw * ry_raw + rz_raw * rz_raw)
    rdx = rx_raw * r_inv
    rdy = ry_raw * r_inv
    rdz = rz_raw * r_inv

    n = w * h
    t = np.full(n, 0.8, dtype=np.float64)
    hit = np.zeros(n, dtype=bool)
    active = np.ones(n, dtype=bool)

    for _ in range(max_steps):
        if not np.any(active):
            break
        idx = np.flatnonzero(active)
        ta = t[idx]
        d = map_scene(ro_x + rdx[idx] * ta, ro_y + rdy[idx] * ta, ro_z + rdz[idx] * ta)
        hit_now = d < 0.003
        if np.any(hit_now):
            hit_idx = idx[hit_now]
            hit[hit_idx] = True
            active[hit_idx] = False
        miss_now = ~hit_now
        if np.any(miss_now):
            m_idx = idx[miss_now]
            t_new = ta[miss_now] + d[miss_now]
            t[m_idx] = t_new
            far = t_new > 11.0
            if np.any(far):
                active[m_idx[far]] = False

    sky_t = clamp01(rdy * 0.5 + 0.5)
    sky_r = 0.58 * (1.0 - sky_t) + 0.06 * sky_t
    sky_g = 0.68 * (1.0 - sky_t) + 0.14 * sky_t
    sky_b = 0.86 * (1.0 - sky_t) + 0.34 * sky_t

    col_r = sky_r.copy()
    col_g = sky_g.copy()
    col_b = sky_b.copy()

    h_idx = np.flatnonzero(hit)
    if h_idx.size > 0:
        th = t[h_idx]
        rdxh = rdx[h_idx]
        rdyh = rdy[h_idx]
        rdzh = rdz[h_idx]
        hx = ro_x + rdxh * th
        hy = ro_y + rdyh * th
        hz = ro_z + rdzh * th

        eps = 0.0015
        d1 = map_scene(hx + eps, hy - eps, hz - eps)
        d2 = map_scene(hx - eps, hy - eps, hz + eps)
        d3 = map_scene(hx - eps, hy + eps, hz - eps)
        d4 = map_scene(hx + eps, hy + eps, hz + eps)
        nx_r = d1 - d2 - d3 + d4
        ny_r = -d1 - d2 + d3 + d4
        nz_r = -d1 + d2 - d3 + d4
        n_inv = 1.0 / np.sqrt(nx_r * nx_r + ny_r * ny_r + nz_r * nz_r + 1e-12)
        nx = nx_r * n_inv
        ny = ny_r * n_inv
        nz = nz_r * n_inv

        m = h_idx.size
        sh = np.ones(m, dtype=np.float64)
        st = np.full(m, 0.06, dtype=np.float64)
        s_act = np.ones(m, dtype=bool)
        for _ in range(shadow_steps):
            if not np.any(s_act):
                break
            si = np.flatnonzero(s_act)
            sts = st[si]
            sh_d = map_scene(hx[si] + lx * sts, hy[si] + ly * sts, hz[si] + lz * sts)
            occ_now = sh_d < 0.002
            if np.any(occ_now):
                oi = si[occ_now]
                sh[oi] = 0.0
                s_act[oi] = False
            cont = ~occ_now
            if np.any(cont):
                ci = si[cont]
                sd_c = sh_d[cont]
                st_c = sts[cont]
                sh[ci] = np.minimum(sh[ci], 10.0 * sd_c / st_c)
                st_new = st_c + np.maximum(sd_c, 0.08)
                st[ci] = st_new
                far_s = st_new > 4.5
                if np.any(far_s):
                    s_act[ci[far_s]] = False
        sh = clamp01(sh)

        ao1 = 0.10
        ao2 = 0.28
        occ1 = ao1 - map_scene(hx + nx * ao1, hy + ny * ao1, hz + nz * ao1)
        occ2 = ao2 - map_scene(hx + nx * ao2, hy + ny * ao2, hz + nz * ao2)
        ao = clamp01(1.0 - 2.4 * (occ1 + 0.65 * occ2))

        d_pl = hy + 1.0
        d_ob = map_obj(hx, hy, hz)
        is_plane = d_pl < (d_ob + 0.002)

        cx = np.where(hx >= 0.0, np.trunc(hx * 1.25).astype(np.int64), np.trunc(hx * 1.25).astype(np.int64) - 1)
        cz = np.where(hz >= 0.0, np.trunc(hz * 1.25).astype(np.int64), np.trunc(hz * 1.25).astype(np.int64) - 1)
        even_tile = ((cx + cz) & 1) == 0

        blend_k = clamp01(hy * 0.55 + 0.45)
        obj_r = 0.08 * (1.0 - blend_k) + 0.96 * blend_k
        obj_g = 0.54 * (1.0 - blend_k) + 0.38 * blend_k
        obj_b = 0.72 * (1.0 - blend_k) + 0.14 * blend_k

        pl_r = np.where(even_tile, 0.34, 0.17)
        pl_g = np.where(even_tile, 0.37, 0.19)
        pl_b = np.where(even_tile, 0.43, 0.24)

        alb_r = np.where(is_plane, pl_r, obj_r)
        alb_g = np.where(is_plane, pl_g, obj_g)
        alb_b = np.where(is_plane, pl_b, obj_b)
        spec_pow = np.where(is_plane, 0.12, 0.65)

        ndotl = clamp01(nx * lx + ny * ly + nz * lz)
        hfx = lx - rdxh
        hfy = ly - rdyh
        hfz = lz - rdzh
        hf_inv = 1.0 / np.sqrt(hfx * hfx + hfy * hfy + hfz * hfz + 1e-12)
        ndoth = clamp01(nx * hfx * hf_inv + ny * hfy * hf_inv + nz * hfz * hf_inv)
        s2 = ndoth * ndoth
        s4 = s2 * s2
        s8 = s4 * s4
        s16 = s8 * s8
        spec = s16 * s16 * spec_pow * sh

        sky_fill = clamp01(0.5 + 0.5 * ny) * ao
        bounce = clamp01(-ny) * ao * 0.25
        ndotv = clamp01(-(nx * rdxh + ny * rdyh + nz * rdzh))
        f1 = 1.0 - ndotv
        fresnel = f1 * f1 * f1 * ao * 0.35

        lit_r = alb_r * (1.65 * ndotl * sh + 0.32 * sky_fill + 0.28 * bounce) + spec * 1.15 + fresnel * 0.35
        lit_g = alb_g * (1.55 * ndotl * sh + 0.42 * sky_fill + 0.22 * bounce) + spec * 1.08 + fresnel * 0.55
        lit_b = alb_b * (1.38 * ndotl * sh + 0.64 * sky_fill + 0.18 * bounce) + spec * 0.95 + fresnel * 0.78

        fog = clamp01((th - 2.2) / 7.5)
        fog2 = fog * fog
        col_r[h_idx] = lit_r * (1.0 - fog2) + sky_r[h_idx] * fog2
        col_g[h_idx] = lit_g * (1.0 - fog2) + sky_g[h_idx] * fog2
        col_b[h_idx] = lit_b * (1.0 - fog2) + sky_b[h_idx] * fog2

    tr = np.sqrt(aces_tonemap(col_r))
    tg = np.sqrt(aces_tonemap(col_g))
    tb = np.sqrt(aces_tonemap(col_b))

    r8 = (tr * 255.0).astype(np.int64)
    g8 = (tg * 255.0).astype(np.int64)
    b8 = (tb * 255.0).astype(np.int64)
    total_chk = int(np.sum(r8 * 3 + g8 * 5 + b8 * 7))
    print(total_chk)

    if len(sys.argv) >= 3 and sys.argv[1] == "--png":
        from PIL import Image
        img_arr = np.stack([r8.astype(np.uint8), g8.astype(np.uint8), b8.astype(np.uint8)], axis=-1).reshape((h, w, 3))
        Image.fromarray(img_arr, mode="RGB").save(sys.argv[2])
    elif len(sys.argv) >= 3 and sys.argv[1] == "--ppm":
        img_arr = np.stack([r8.astype(np.uint8), g8.astype(np.uint8), b8.astype(np.uint8)], axis=-1).reshape((h, w, 3))
        with open(sys.argv[2], "wb") as fp:
            fp.write(f"P6\n{w} {h}\n255\n".encode("ascii"))
            fp.write(img_arr.tobytes())


if __name__ == "__main__":
    main()
