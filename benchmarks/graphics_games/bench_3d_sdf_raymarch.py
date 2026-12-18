import math
import numpy as np

W = 640
H = 360
N_PIX = W * H


def smin_np(a, b, k):
    diff = a - b
    abs_d = np.abs(diff)
    h = np.maximum(k - abs_d, 0.0) / k
    m = np.minimum(a, b)
    return m - h * h * k * 0.25


def sdf_metal_np(px, py, pz):
    qx = px
    qy = py - 1.32
    qz = pz
    ty = 0.8 * qy - 0.6 * qz
    tz = 0.6 * qy + 0.8 * qz
    tx = 0.96 * qx - 0.28 * ty
    ty2 = 0.28 * qx + 0.96 * ty
    q_xz = np.sqrt(tx * tx + tz * tz) - 0.86
    d_torus = np.sqrt(q_xz * q_xz + ty2 * ty2) - 0.25
    d_core = np.sqrt(qx * qx + qy * qy + qz * qz) - 0.50
    return smin_np(d_torus, d_core, 0.45)


def sdf_c1_np(px, py, pz):
    dx = px + 1.38
    dy = py - 0.72
    dz = pz - 0.65
    return np.sqrt(dx * dx + dy * dy + dz * dz) - 0.34


def sdf_c2_np(px, py, pz):
    dx = px - 1.42
    dy = py - 0.68
    dz = pz - 0.55
    return np.sqrt(dx * dx + dy * dy + dz * dz) - 0.32


def sdf_scene_np(px, py, pz):
    d = py.copy()
    by = py - 1.32
    bs = px * px + by * by + pz * pz
    far = bs > 5.76
    out = np.empty_like(d)
    if np.any(far):
        db = np.sqrt(bs[far]) - 2.05
        out[far] = np.minimum(d[far], db)
    near = ~far
    if np.any(near):
        nx, ny, nz = px[near], py[near], pz[near]
        dn = np.minimum(d[near], sdf_metal_np(nx, ny, nz))
        dn = np.minimum(dn, sdf_c1_np(nx, ny, nz))
        dn = np.minimum(dn, sdf_c2_np(nx, ny, nz))
        out[near] = dn
    return out


def scene_mat_np(px, py, pz):
    d = py.copy()
    mat = np.zeros(px.shape, dtype=np.int64)
    dm = sdf_metal_np(px, py, pz)
    m1 = dm < d
    d = np.where(m1, dm, d)
    mat = np.where(m1, 1, mat)
    d1 = sdf_c1_np(px, py, pz)
    m2 = d1 < d
    d = np.where(m2, d1, d)
    mat = np.where(m2, 2, mat)
    d2 = sdf_c2_np(px, py, pz)
    m3 = d2 < d
    mat = np.where(m3, 3, mat)
    return mat


def checker_dark_np(px, pz):
    s = np.floor(px * 1.25) + np.floor(pz * 1.25)
    half_s = np.floor(s * 0.5)
    rem = s - 2.0 * half_s
    return rem < 0.5


def aces_gamma_np(x):
    cx = np.maximum(x, 0.0)
    num = cx * (2.51 * cx + 0.03)
    den = cx * (2.43 * cx + 0.59) + 0.14
    return np.sqrt(np.clip(num / den, 0.0, 1.0))


def run_numpy() -> int:
    rox = 0.0
    roy = 1.85
    roz = 4.6

    fy = 1.12 - roy
    fz = 0.0 - roz
    inv_f = 1.0 / math.sqrt(fy * fy + fz * fz)
    wwy = fy * inv_f
    wwz = fz * inv_f
    vy = -wwz
    vz = wwy
    fl = 1.85

    inv_l = 1.0 / math.sqrt(0.58 * 0.58 + 0.72 * 0.72 + 0.38 * 0.38)
    lx = 0.58 * inv_l
    ly = 0.72 * inv_l
    lz = 0.38 * inv_l

    ys = np.arange(H, dtype=np.float64)[:, None]
    xs = np.arange(W, dtype=np.float64)[None, :]
    v = np.broadcast_to((360.0 - 2.0 * (ys + 0.5)) / 360.0, (H, W)).ravel()
    u = np.broadcast_to((2.0 * (xs + 0.5) - 640.0) / 360.0, (H, W)).ravel()

    rx = u
    ry = v * vy + fl * wwy
    rz = v * vz + fl * wwz
    inv_r = 1.0 / np.sqrt(rx * rx + ry * ry + rz * rz)
    rdx = rx * inv_r
    rdy = ry * inv_r
    rdz = rz * inv_r

    t = np.zeros(N_PIX, dtype=np.float64)
    hit = np.zeros(N_PIX, dtype=bool)
    active = np.ones(N_PIX, dtype=bool)

    for _ in range(20):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        ti = t[idx]
        px = rox + rdx[idx] * ti
        py = roy + rdy[idx] * ti
        pz = roz + rdz[idx] * ti
        d = sdf_scene_np(px, py, pz)
        h_now = d < 0.004
        if np.any(h_now):
            hit[idx[h_now]] = True
            active[idx[h_now]] = False
        cont = ~h_now
        if np.any(cont):
            c_idx = idx[cont]
            t_next = ti[cont] + d[cont]
            t[c_idx] = t_next
            too_far = t_next > 14.0
            if np.any(too_far):
                active[c_idx[too_far]] = False

    miss_fl = (~hit) & (rdy < -0.002)
    if np.any(miss_fl):
        t_fl = -roy / rdy[miss_fl]
        ok_fl = (t_fl > 0.0) & (t_fl < 38.0)
        m_idx = np.flatnonzero(miss_fl)[ok_fl]
        t[m_idx] = t_fl[ok_fl]
        hit[m_idx] = True

    t_sky = np.clip(rdy * 0.85 + 0.15, 0.0, 1.0)
    ay = np.abs(rdy)
    hz = 1.0 - np.clip(ay * 4.5, 0.0, 1.0)
    hz2 = hz * hz
    sd = np.maximum(rdx * lx + rdy * ly + rdz * lz, 0.0)
    s2 = sd * sd
    s4 = s2 * s2
    s8 = s4 * s4
    s16 = s8 * s8
    s32 = s16 * s16
    s64 = s32 * s32
    sun_k = s8 * 0.18 + s64 * 1.8

    skr = 0.11 * (1.0 - t_sky) + 0.015 * t_sky + 0.34 * hz2 + 1.35 * sun_k
    skg = 0.08 * (1.0 - t_sky) + 0.030 * t_sky + 0.15 * hz2 + 0.88 * sun_k
    skb = 0.20 * (1.0 - t_sky) + 0.110 * t_sky + 0.22 * hz2 + 0.52 * sun_k

    cr = skr.copy()
    cg = skg.copy()
    cb = skb.copy()

    t_max = np.where(hit, t, 14.0)
    tc1 = np.clip((-1.38 - rox) * rdx + (0.72 - roy) * rdy + (0.65 - roz) * rdz, 0.0, t_max)
    vc1x = rox + rdx * tc1 + 1.38
    vc1y = roy + rdy * tc1 - 0.72
    vc1z = roz + rdz * tc1 - 0.65
    g1 = 0.085 / (0.07 + (vc1x * vc1x + vc1y * vc1y + vc1z * vc1z) * 5.2)

    tc2 = np.clip((1.42 - rox) * rdx + (0.68 - roy) * rdy + (0.55 - roz) * rdz, 0.0, t_max)
    vc2x = rox + rdx * tc2 - 1.42
    vc2y = roy + rdy * tc2 - 0.68
    vc2z = roz + rdz * tc2 - 0.55
    g2 = 0.085 / (0.07 + (vc2x * vc2x + vc2y * vc2y + vc2z * vc2z) * 5.2)

    glow_r = g2 * 1.65 + g1 * 0.08
    glow_g = g1 * 1.18 + g2 * 0.22
    glow_b = g1 * 1.68 + g2 * 0.62

    h_idx = np.flatnonzero(hit)
    if h_idx.size > 0:
        th = t[h_idx]
        hrdx = rdx[h_idx]
        hrdy = rdy[h_idx]
        hrdz = rdz[h_idx]
        px = rox + hrdx * th
        py = roy + hrdy * th
        pz = roz + hrdz * th

        mat = np.zeros(h_idx.size, dtype=np.int64)
        non_fl_y = py >= 0.006
        if np.any(non_fl_y):
            mat[non_fl_y] = scene_mat_np(px[non_fl_y], py[non_fl_y], pz[non_fl_y])

        nx = np.zeros(h_idx.size, dtype=np.float64)
        ny = np.ones(h_idx.size, dtype=np.float64)
        nz = np.zeros(h_idx.size, dtype=np.float64)
        obj_m = mat != 0
        if np.any(obj_m):
            eps = 0.0012
            opx, opy, opz = px[obj_m], py[obj_m], pz[obj_m]
            e1 = sdf_scene_np(opx + eps, opy - eps, opz - eps)
            e2 = sdf_scene_np(opx - eps, opy - eps, opz + eps)
            e3 = sdf_scene_np(opx - eps, opy + eps, opz - eps)
            e4 = sdf_scene_np(opx + eps, opy + eps, opz + eps)
            nx_raw = e1 - e2 - e3 + e4
            ny_raw = -e1 - e2 + e3 + e4
            nz_raw = -e1 + e2 - e3 + e4
            inv_n = 1.0 / np.sqrt(nx_raw * nx_raw + ny_raw * ny_raw + nz_raw * nz_raw)
            nx[obj_m] = nx_raw * inv_n
            ny[obj_m] = ny_raw * inv_n
            nz[obj_m] = nz_raw * inv_n

        ar = np.full(h_idx.size, 0.44, dtype=np.float64)
        ag = np.full(h_idx.size, 0.43, dtype=np.float64)
        ab = np.full(h_idx.size, 0.47, dtype=np.float64)
        er = np.zeros(h_idx.size, dtype=np.float64)
        eg = np.zeros(h_idx.size, dtype=np.float64)
        eb = np.zeros(h_idx.size, dtype=np.float64)
        refl_k = np.full(h_idx.size, 0.48, dtype=np.float64)
        spec_k = np.full(h_idx.size, 0.55, dtype=np.float64)

        m0 = mat == 0
        if np.any(m0):
            dark = checker_dark_np(px[m0], pz[m0])
            m0_idx = np.flatnonzero(m0)[dark]
            ar[m0_idx] = 0.035
            ag[m0_idx] = 0.042
            ab[m0_idx] = 0.068

        m1 = mat == 1
        ar[m1] = 0.88; ag[m1] = 0.58; ab[m1] = 0.30
        refl_k[m1] = 0.68; spec_k[m1] = 1.65

        m2 = mat == 2
        ar[m2] = 0.12; ag[m2] = 0.88; ab[m2] = 1.00
        er[m2] = 0.18; eg[m2] = 1.25; eb[m2] = 1.65
        refl_k[m2] = 0.38; spec_k[m2] = 1.30

        m3 = mat == 3
        ar[m3] = 1.00; ag[m3] = 0.22; ab[m3] = 0.54
        er[m3] = 1.60; eg[m3] = 0.26; eb[m3] = 0.68
        refl_k[m3] = 0.38; spec_k[m3] = 1.30

        r2_xz = px * px + pz * pz
        sh = np.ones(h_idx.size, dtype=np.float64)
        occ = np.ones(h_idx.size, dtype=np.float64)
        do_sh = obj_m | (r2_xz < 16.0)
        if np.any(do_sh):
            s_idx = np.flatnonzero(do_sh)
            sox = px[s_idx] + nx[s_idx] * 0.01
            soy = py[s_idx] + ny[s_idx] * 0.01
            soz = pz[s_idx] + nz[s_idx] * 0.01
            sh_v = np.ones(s_idx.size, dtype=np.float64)
            st = np.full(s_idx.size, 0.08, dtype=np.float64)
            s_act = np.ones(s_idx.size, dtype=bool)
            for _ in range(6):
                ai = np.flatnonzero(s_act)
                if ai.size == 0:
                    break
                sti = st[ai]
                sd_v = sdf_scene_np(sox[ai] + lx * sti, soy[ai] + ly * sti, soz[ai] + lz * sti)
                hit_s = sd_v < 0.003
                if np.any(hit_s):
                    sh_v[ai[hit_s]] = 0.0
                    s_act[ai[hit_s]] = False
                cont_s = ~hit_s
                if np.any(cont_s):
                    ci = ai[cont_s]
                    cand = 8.0 * sd_v[cont_s] / sti[cont_s]
                    sh_v[ci] = np.minimum(sh_v[ci], cand)
                    st_next = sti[cont_s] + np.clip(sd_v[cont_s], 0.10, 0.85)
                    st[ci] = st_next
                    far_s = st_next > 6.5
                    if np.any(far_s):
                        s_act[ci[far_s]] = False
            sh[s_idx] = np.clip(sh_v, 0.0, 1.0)

            spx, spy, spz = px[s_idx], py[s_idx], pz[s_idx]
            snx, sny, snz = nx[s_idx], ny[s_idx], nz[s_idx]
            dd1 = sdf_scene_np(spx + snx * 0.06, spy + sny * 0.06, spz + snz * 0.06)
            dd2 = sdf_scene_np(spx + snx * 0.22, spy + sny * 0.22, spz + snz * 0.22)
            ao_v = (0.06 - dd1) + (0.22 - dd2) * 0.65
            occ[s_idx] = np.clip(1.0 - 2.4 * ao_v, 0.08, 1.0)

        ndotl = np.maximum(nx * lx + ny * ly + nz * lz, 0.0)
        hx = lx - hrdx
        hy = ly - hrdy
        hz_v = lz - hrdz
        inv_h = 1.0 / np.sqrt(hx * hx + hy * hy + hz_v * hz_v)
        nh = np.maximum((nx * hx + ny * hy + nz * hz_v) * inv_h, 0.0)
        sp2 = nh * nh
        sp4 = sp2 * sp2
        sp8 = sp4 * sp4
        sp16 = sp8 * sp8
        sp32 = sp16 * sp16

        ndotv = np.clip(-(nx * hrdx + ny * hrdy + nz * hrdz), 0.0, 1.0)
        f1 = 1.0 - ndotv
        f2 = f1 * f1
        fresnel = f2 * f2 * f1

        sun_d = ndotl * sh
        sky_amb = (0.5 + 0.5 * ny) * occ

        lr = ar * (sun_d * 1.35 + sky_amb * 0.14) + sp32 * sh * spec_k * 1.4 + er
        lg = ag * (sun_d * 1.22 + sky_amb * 0.16) + sp32 * sh * spec_k * 1.15 + eg
        lb = ab * (sun_d * 1.05 + sky_amb * 0.28) + sp32 * sh * spec_k * 0.90 + eb

        p1x = -1.38 - px
        p1y = 0.72 - py
        p1z = 0.65 - pz
        d1_sq = p1x * p1x + p1y * p1y + p1z * p1z
        inv_p1 = 1.0 / np.sqrt(d1_sq + 0.0001)
        nl1 = np.maximum((nx * p1x + ny * p1y + nz * p1z) * inv_p1, 0.0)
        att1 = nl1 / (0.28 + d1_sq * 0.72)

        p2x = 1.42 - px
        p2y = 0.68 - py
        p2z = 0.55 - pz
        d2_sq = p2x * p2x + p2y * p2y + p2z * p2z
        inv_p2 = 1.0 / np.sqrt(d2_sq + 0.0001)
        nl2 = np.maximum((nx * p2x + ny * p2y + nz * p2z) * inv_p2, 0.0)
        att2 = nl2 / (0.28 + d2_sq * 0.72)

        lr = lr + ar * (att1 * 0.22 + att2 * 1.85) + 0.55 * fresnel * occ
        lg = lg + ag * (att1 * 1.45 + att2 * 0.30) + 0.72 * fresnel * occ
        lb = lb + ab * (att1 * 1.90 + att2 * 0.75) + 1.15 * fresnel * occ

        rdotn = hrdx * nx + hrdy * ny + hrdz * nz
        refx = hrdx - 2.0 * rdotn * nx
        refy = hrdy - 2.0 * rdotn * ny
        refz = hrdz - 2.0 * rdotn * nz

        rt_sky = np.clip(refy * 0.85 + 0.15, 0.0, 1.0)
        rhz = 1.0 - np.clip(np.abs(refy) * 4.5, 0.0, 1.0)
        rhz2 = rhz * rhz
        rsd = np.maximum(refx * lx + refy * ly + refz * lz, 0.0)
        rs2 = rsd * rsd
        rs4 = rs2 * rs2
        rs8 = rs4 * rs4
        rs16 = rs8 * rs8
        rs32 = rs16 * rs16
        rs64 = rs32 * rs32
        rsun = rs8 * 0.18 + rs64 * 1.8

        rr = 0.11 * (1.0 - rt_sky) + 0.015 * rt_sky + 0.34 * rhz2 + 1.35 * rsun
        rg = 0.08 * (1.0 - rt_sky) + 0.030 * rt_sky + 0.15 * rhz2 + 0.88 * rsun
        rb = 0.20 * (1.0 - rt_sky) + 0.110 * rt_sky + 0.22 * rhz2 + 0.52 * rsun

        down = refy < -0.002
        if np.any(down):
            d_idx = np.flatnonzero(down)
            tr_fl = -py[d_idx] / refy[d_idx]
            ok_r = (tr_fl > 0.0) & (tr_fl < 24.0)
            if np.any(ok_r):
                di = d_idx[ok_r]
                rfx = px[di] + refx[di] * tr_fl[ok_r]
                rfz = pz[di] + refz[di] * tr_fl[ok_r]
                rdark = checker_dark_np(rfx, rfz)
                rr[di] = np.where(rdark, 0.04, 0.38)
                rg[di] = np.where(rdark, 0.05, 0.37)
                rb[di] = np.where(rdark, 0.08, 0.40)

        up = ~down
        if np.any(up):
            u_idx = np.flatnonzero(up)
            upx, upy, upz = px[u_idx], py[u_idx], pz[u_idx]
            urefx, urefy, urefz = refx[u_idx], refy[u_idx], refz[u_idx]

            rtc_m = np.clip((0.0 - upx) * urefx + (1.32 - upy) * urefy + (0.0 - upz) * urefz, 0.0, 10.0)
            rmx = upx + urefx * rtc_m
            rmy = upy + urefy * rtc_m - 1.32
            rmz = upz + urefz * rtc_m
            rm_d2 = rmx * rmx + rmy * rmy + rmz * rmz
            in_m = rm_d2 < 1.35
            if np.any(in_m):
                mi = u_idx[in_m]
                w_m = 1.0 - rm_d2[in_m] / 1.35
                rr[mi] = rr[mi] * (1.0 - w_m) + 0.92 * w_m
                rg[mi] = rg[mi] * (1.0 - w_m) + 0.62 * w_m
                rb[mi] = rb[mi] * (1.0 - w_m) + 0.34 * w_m

            rtc1 = np.clip((-1.38 - upx) * urefx + (0.72 - upy) * urefy + (0.65 - upz) * urefz, 0.0, 10.0)
            rc1x = upx + urefx * rtc1 + 1.38
            rc1y = upy + urefy * rtc1 - 0.72
            rc1z = upz + urefz * rtc1 - 0.65
            rg1 = 0.24 / (0.08 + (rc1x * rc1x + rc1y * rc1y + rc1z * rc1z) * 4.2)

            rtc2 = np.clip((1.42 - upx) * urefx + (0.68 - upy) * urefy + (0.55 - upz) * urefz, 0.0, 10.0)
            rc2x = upx + urefx * rtc2 - 1.42
            rc2y = upy + urefy * rtc2 - 0.68
            rc2z = upz + urefz * rtc2 - 0.55
            rg2 = 0.24 / (0.08 + (rc2x * rc2x + rc2y * rc2y + rc2z * rc2z) * 4.2)

            rr[u_idx] = rr[u_idx] + rg2 * 1.55 + rg1 * 0.12
            rg[u_idx] = rg[u_idx] + rg1 * 1.25 + rg2 * 0.22
            rb[u_idx] = rb[u_idx] + rg1 * 1.65 + rg2 * 0.62

        rmix = refl_k * (0.35 + 0.65 * fresnel)
        lr = lr * (1.0 - rmix) + rr * rmix
        lg = lg * (1.0 - rmix) + rg * rmix
        lb = lb * (1.0 - rmix) + rb * rmix

        fog = 1.0 / (1.0 + th * th * 0.0055)
        cr[h_idx] = lr * fog + skr[h_idx] * (1.0 - fog)
        cg[h_idx] = lg * fog + skg[h_idx] * (1.0 - fog)
        cb[h_idx] = lb * fog + skb[h_idx] * (1.0 - fog)

    fb_r = (aces_gamma_np(cr + glow_r) * 255.0).astype(np.uint8)
    fb_g = (aces_gamma_np(cg + glow_g) * 255.0).astype(np.uint8)
    fb_b = (aces_gamma_np(cb + glow_b) * 255.0).astype(np.uint8)

    w = (np.arange(N_PIX, dtype=np.int64) % 7) + 1
    checksum = int(np.sum((fb_r.astype(np.int64) * 3 + fb_g.astype(np.int64) * 5 + fb_b.astype(np.int64) * 7) * w))
    return checksum


if __name__ == "__main__":
    print(run_numpy())
