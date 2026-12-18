import math
import sys
import numpy as np

W_BENCH = 640
H_BENCH = 360
BAND_H_BENCH = 20
N_TRIS = 3728

PI = 3.14159265358979323846
TWO_PI = 6.28318530717958647692


def clamp_f64(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def aces_gamma(x):
    cx = x if x > 0.0 else 0.0
    num = cx * (2.51 * cx + 0.03)
    den = cx * (2.43 * cx + 0.59) + 0.14
    mapped = clamp_f64(num / den, 0.0, 1.0)
    return math.sqrt(mapped)


def torus_pos(u, v):
    cu = math.cos(u)
    su = math.sin(u)
    cv = math.cos(v)
    sv = math.sin(v)
    rm = 0.26 * (1.0 + 0.13 * math.cos(6.0 * u) * math.cos(3.0 * v))
    rad = 0.96 + rm * cv
    px = rad * cu
    py = rm * sv
    pz = rad * su
    # Tilt around X by 0.55 rad
    cx = math.cos(0.55)
    sx = math.sin(0.55)
    y1 = py * cx - pz * sx
    z1 = py * sx + pz * cx
    # Tilt around Y by -0.35 rad
    cy = math.cos(-0.35)
    sy = math.sin(-0.35)
    x2 = px * cy + z1 * sy
    z2 = -px * sy + z1 * cy
    return x2, y1 + 1.42, z2


def sphere_pos(u, v, cx, cy, cz, rx, ry, rz):
    sin_v = math.sin(v)
    cos_v = math.cos(v)
    cos_u = math.cos(u)
    sin_u = math.sin(u)
    return (
        cx + rx * sin_v * cos_u,
        cy + ry * cos_v,
        cz + rz * sin_v * sin_u,
    )


def build_scene():
    v0x = np.zeros(N_TRIS, dtype=np.float64)
    v0y = np.zeros(N_TRIS, dtype=np.float64)
    v0z = np.zeros(N_TRIS, dtype=np.float64)
    v1x = np.zeros(N_TRIS, dtype=np.float64)
    v1y = np.zeros(N_TRIS, dtype=np.float64)
    v1z = np.zeros(N_TRIS, dtype=np.float64)
    v2x = np.zeros(N_TRIS, dtype=np.float64)
    v2y = np.zeros(N_TRIS, dtype=np.float64)
    v2z = np.zeros(N_TRIS, dtype=np.float64)
    mat_id = np.zeros(N_TRIS, dtype=np.int64)

    idx = 0

    def push_tri(p0, p1, p2, m):
        nonlocal idx
        v0x[idx], v0y[idx], v0z[idx] = p0
        v1x[idx], v1y[idx], v1z[idx] = p1
        v2x[idx], v2y[idx], v2z[idx] = p2
        mat_id[idx] = m
        idx += 1

    # 1. Faceted crystalline torus: 48 x 24 x 2 = 2304 triangles
    tu = 48
    tv = 24
    for i in range(tu):
        u0 = TWO_PI * (i / tu)
        u1 = TWO_PI * ((i + 1) / tu)
        for j in range(tv):
            v0 = TWO_PI * (j / tv)
            v1 = TWO_PI * ((j + 1) / tv)
            p00 = torus_pos(u0, v0)
            p10 = torus_pos(u1, v0)
            p11 = torus_pos(u1, v1)
            p01 = torus_pos(u0, v1)
            # Outward CCW winding
            push_tri(p00, p01, p11, 2)
            push_tri(p00, p11, p10, 2)

    # 2. Central gem core: 20 x 10 x 2 = 400 triangles
    su = 20
    sv = 10
    for i in range(su):
        u0 = TWO_PI * (i / su)
        u1 = TWO_PI * ((i + 1) / su)
        for j in range(sv):
            v0 = PI * (j / sv)
            v1 = PI * ((j + 1) / sv)
            p00 = sphere_pos(u0, v0, 0.0, 1.42, 0.0, 0.43, 0.43, 0.43)
            p10 = sphere_pos(u1, v0, 0.0, 1.42, 0.0, 0.43, 0.43, 0.43)
            p11 = sphere_pos(u1, v1, 0.0, 1.42, 0.0, 0.43, 0.43, 0.43)
            p01 = sphere_pos(u0, v1, 0.0, 1.42, 0.0, 0.43, 0.43, 0.43)
            push_tri(p00, p10, p11, 3)
            push_tri(p00, p11, p01, 3)

    # 3. Left cyan crystal moon: 16 x 8 x 2 = 256 triangles
    mu = 16
    mv = 8
    for i in range(mu):
        u0 = TWO_PI * (i / mu)
        u1 = TWO_PI * ((i + 1) / mu)
        for j in range(mv):
            v0 = PI * (j / mv)
            v1 = PI * ((j + 1) / mv)
            p00 = sphere_pos(u0, v0, -1.78, 0.92, 0.72, 0.28, 0.39, 0.28)
            p10 = sphere_pos(u1, v0, -1.78, 0.92, 0.72, 0.28, 0.39, 0.28)
            p11 = sphere_pos(u1, v1, -1.78, 0.92, 0.72, 0.28, 0.39, 0.28)
            p01 = sphere_pos(u0, v1, -1.78, 0.92, 0.72, 0.28, 0.39, 0.28)
            push_tri(p00, p10, p11, 3)
            push_tri(p00, p11, p01, 3)

    # 4. Right magenta crystal moon: 16 x 8 x 2 = 256 triangles
    for i in range(mu):
        u0 = TWO_PI * (i / mu)
        u1 = TWO_PI * ((i + 1) / mu)
        for j in range(mv):
            v0 = PI * (j / mv)
            v1 = PI * ((j + 1) / mv)
            p00 = sphere_pos(u0, v0, 1.82, 0.86, 0.58, 0.26, 0.37, 0.26)
            p10 = sphere_pos(u1, v0, 1.82, 0.86, 0.58, 0.26, 0.37, 0.26)
            p11 = sphere_pos(u1, v1, 1.82, 0.86, 0.58, 0.26, 0.37, 0.26)
            p01 = sphere_pos(u0, v1, 1.82, 0.86, 0.58, 0.26, 0.37, 0.26)
            push_tri(p00, p10, p11, 4)
            push_tri(p00, p11, p01, 4)

    # 5. Perspective ground grid: 16 x 16 x 2 = 512 triangles
    g = 16
    span = 28.8
    half = span * 0.5
    step = span / g
    for i in range(g):
        x0 = -half + i * step
        x1 = x0 + step
        for j in range(g):
            z0 = -half + j * step
            z1 = z0 + step
            p00 = (x0, 0.0, z0)
            p10 = (x1, 0.0, z0)
            p11 = (x1, 0.0, z1)
            p01 = (x0, 0.0, z1)
            m = 0 if ((i + j) % 2 == 0) else 1
            # Upward normal (+Y)
            push_tri(p00, p01, p11, m)
            push_tri(p00, p11, p10, m)

    return v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z, mat_id


def render_rasterizer(width, height, v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z, mat_id):
    n_pix = width * height
    fb_r = np.zeros(n_pix, dtype=np.uint8)
    fb_g = np.zeros(n_pix, dtype=np.uint8)
    fb_b = np.zeros(n_pix, dtype=np.uint8)
    zbuf = np.full(n_pix, 1e9, dtype=np.float64)

    # Camera basis (lookAt)
    cam_x, cam_y, cam_z = 0.0, 2.55, 5.85
    tgt_x, tgt_y, tgt_z = 0.0, 1.15, 0.0

    fx = tgt_x - cam_x
    fy = tgt_y - cam_y
    fz = tgt_z - cam_z
    inv_f = 1.0 / math.sqrt(fx * fx + fy * fy + fz * fz)
    fwx, fwy, fwz = fx * inv_f, fy * inv_f, fz * inv_f

    # right = normalize(forward x (0, 1, 0))
    rx = -fwz
    ry = 0.0
    rz = fwx
    inv_r = 1.0 / math.sqrt(rx * rx + rz * rz)
    rx *= inv_r
    rz *= inv_r

    # up = right x forward
    ux = ry * fwz - rz * fwy
    uy = rz * fwx - rx * fwz
    uz = rx * fwy - ry * fwx

    aspect = width / height
    focal = 1.90
    proj_x = focal / aspect
    proj_y = focal

    # Sun light direction
    inv_l = 1.0 / math.sqrt(0.56 * 0.56 + 0.72 * 0.72 + 0.42 * 0.42)
    lx, ly, lz = 0.56 * inv_l, 0.72 * inv_l, 0.42 * inv_l

    # 1. Fill sky background (twilight gradient + horizon glow + sun disk)
    ys = np.arange(height, dtype=np.float64)
    xs = np.arange(width, dtype=np.float64)
    ndc_y_row = (1.0 - 2.0 * ((ys + 0.5) / height))
    ndc_x_col = (2.0 * ((xs + 0.5) / width) - 1.0)
    gx = ndc_x_col[None, :] / proj_x
    gy = ndc_y_row[:, None] / proj_y
    rdx = gx * rx + gy * ux + fwx
    rdy = gx * ry + gy * uy + fwy
    rdz = gx * rz + gy * uz + fwz
    inv_rd = 1.0 / np.sqrt(rdx * rdx + rdy * rdy + rdz * rdz)
    rdx *= inv_rd
    rdy *= inv_rd
    rdz *= inv_rd

    t_sky = np.clip(rdy * 0.85 + 0.15, 0.0, 1.0)
    hz = 1.0 - np.clip(np.abs(rdy) * 4.5, 0.0, 1.0)
    hz2 = hz * hz
    sd = np.maximum(rdx * lx + rdy * ly + rdz * lz, 0.0)
    s2 = sd * sd
    s4 = s2 * s2
    s8 = s4 * s4
    s16 = s8 * s8
    s32 = s16 * s16
    s64 = s32 * s32
    sun_k = s8 * 0.18 + s64 * 1.6

    skr = 0.045 * (1.0 - t_sky) + 0.008 * t_sky + 0.14 * hz2 + 0.85 * sun_k
    skg = 0.028 * (1.0 - t_sky) + 0.014 * t_sky + 0.055 * hz2 + 0.52 * sun_k
    skb = 0.095 * (1.0 - t_sky) + 0.055 * t_sky + 0.13 * hz2 + 0.30 * sun_k

    # Apply ACES gamma to background
    def aces_np(x):
        cx = np.maximum(x, 0.0)
        num = cx * (2.51 * cx + 0.03)
        den = cx * (2.43 * cx + 0.59) + 0.14
        return np.sqrt(np.clip(num / den, 0.0, 1.0))

    fb_r_2d = (aces_np(skr) * 255.0).astype(np.uint8)
    fb_g_2d = (aces_np(skg) * 255.0).astype(np.uint8)
    fb_b_2d = (aces_np(skb) * 255.0).astype(np.uint8)
    fb_r[:] = fb_r_2d.ravel()
    fb_g[:] = fb_g_2d.ravel()
    fb_b[:] = fb_b_2d.ravel()

    # Keep raw linear sky for fog
    skr_f = skr.ravel()
    skg_f = skg.ravel()
    skb_f = skb.ravel()

    # 2. Vectorized vertex transform (view + perspective projection)
    def project(px, py, pz):
        dx = px - cam_x
        dy = py - cam_y
        dz = pz - cam_z
        vx = dx * rx + dy * ry + dz * rz
        vy = dx * ux + dy * uy + dz * uz
        vz = dx * fwx + dy * fwy + dz * fwz
        return vx, vy, vz

    vx0, vy0, vz0 = project(v0x, v0y, v0z)
    vx1, vy1, vz1 = project(v1x, v1y, v1z)
    vx2, vy2, vz2 = project(v2x, v2y, v2z)

    iw0 = 1.0 / np.maximum(vz0, 1e-9)
    iw1 = 1.0 / np.maximum(vz1, 1e-9)
    iw2 = 1.0 / np.maximum(vz2, 1e-9)

    s0x = (vx0 * proj_x * iw0 * 0.5 + 0.5) * width
    s0y = (0.5 - vy0 * proj_y * iw0 * 0.5) * height
    s1x = (vx1 * proj_x * iw1 * 0.5 + 0.5) * width
    s1y = (0.5 - vy1 * proj_y * iw1 * 0.5) * height
    s2x = (vx2 * proj_x * iw2 * 0.5 + 0.5) * width
    s2y = (0.5 - vy2 * proj_y * iw2 * 0.5) * height

    # Flat world-space normals
    e1x = v1x - v0x
    e1y = v1y - v0y
    e1z = v1z - v0z
    e2x = v2x - v0x
    e2y = v2y - v0y
    e2z = v2z - v0z
    fnx = e1y * e2z - e1z * e2y
    fny = e1z * e2x - e1x * e2z
    fnz = e1x * e2y - e1y * e2x
    fn_len = np.sqrt(fnx * fnx + fny * fny + fnz * fnz)
    inv_fn = 1.0 / np.maximum(fn_len, 1e-12)
    fnx *= inv_fn
    fny *= inv_fn
    fnz *= inv_fn

    # Screen-space signed area (with y down, CCW front-facing has area < 0)
    area = (s1x - s0x) * (s2y - s0y) - (s1y - s0y) * (s2x - s0x)

    # Pre-scale world coords by inv_w for perspective-correct interpolation
    p0xw, p0yw, p0zw = v0x * iw0, v0y * iw0, v0z * iw0
    p1xw, p1yw, p1zw = v1x * iw1, v1y * iw1, v1z * iw1
    p2xw, p2yw, p2zw = v2x * iw2, v2y * iw2, v2z * iw2

    # 3. Rasterize triangles in index order
    for t in range(N_TRIS):
        if vz0[t] <= 0.25 or vz1[t] <= 0.25 or vz2[t] <= 0.25:
            continue
        ar = area[t]
        if ar >= -1e-6:
            continue
        inv_area = 1.0 / ar

        x0, y0 = s0x[t], s0y[t]
        x1, y1 = s1x[t], s1y[t]
        x2, y2 = s2x[t], s2y[t]

        min_x = int(math.floor(min(x0, x1, x2)))
        max_x = int(math.ceil(max(x0, x1, x2)))
        min_y = int(math.floor(min(y0, y1, y2)))
        max_y = int(math.ceil(max(y0, y1, y2)))

        if max_x < 0 or min_x >= width or max_y < 0 or min_y >= height:
            continue
        if min_x < 0:
            min_x = 0
        if max_x >= width:
            max_x = width - 1
        if min_y < 0:
            min_y = 0
        if max_y >= height:
            max_y = height - 1

        nx, ny, nz = fnx[t], fny[t], fnz[t]
        m = mat_id[t]
        if m == 0:
            al_r, al_g, al_b = 0.018, 0.022, 0.042
            er, eg, eb = 0.0, 0.0, 0.0
            spec_k = 0.22
            rim_k = 0.08
        elif m == 1:
            al_r, al_g, al_b = 0.14, 0.15, 0.20
            er, eg, eb = 0.0, 0.0, 0.0
            spec_k = 0.30
            rim_k = 0.10
        elif m == 2:
            al_r, al_g, al_b = 0.78, 0.42, 0.14
            er, eg, eb = 0.0, 0.0, 0.0
            spec_k = 1.90
            rim_k = 0.55
        elif m == 3:
            al_r, al_g, al_b = 0.06, 0.72, 0.92
            er, eg, eb = 0.06, 0.58, 0.85
            spec_k = 1.55
            rim_k = 0.95
        else:
            al_r, al_g, al_b = 0.88, 0.12, 0.42
            er, eg, eb = 0.78, 0.09, 0.36
            spec_k = 1.55
            rim_k = 0.95

        px_arr = xs[min_x:max_x + 1] + 0.5
        py_arr = ys[min_y:max_y + 1] + 0.5
        pxg = px_arr[None, :]
        pyg = py_arr[:, None]

        # Edge functions (negative when inside for ar < 0)
        w0 = (x2 - x1) * (pyg - y1) - (y2 - y1) * (pxg - x1)
        w1 = (x0 - x2) * (pyg - y2) - (y0 - y2) * (pxg - x2)
        w2 = (x1 - x0) * (pyg - y0) - (y1 - y0) * (pxg - x0)

        inside = (w0 <= 0.0) & (w1 <= 0.0) & (w2 <= 0.0)
        if not np.any(inside):
            continue

        iy_loc, ix_loc = np.nonzero(inside)
        py_i = min_y + iy_loc
        px_i = min_x + ix_loc
        pidx = py_i * width + px_i

        b0 = w0[inside] * inv_area
        b1 = w1[inside] * inv_area
        b2 = w2[inside] * inv_area

        inv_w = b0 * iw0[t] + b1 * iw1[t] + b2 * iw2[t]
        z_view = 1.0 / inv_w

        closer = z_view < zbuf[pidx]
        if not np.any(closer):
            continue

        pidx = pidx[closer]
        b0 = b0[closer]
        b1 = b1[closer]
        b2 = b2[closer]
        z_view = z_view[closer]
        zbuf[pidx] = z_view

        # Perspective-correct world position
        wx = (b0 * p0xw[t] + b1 * p1xw[t] + b2 * p2xw[t]) * z_view
        wy = (b0 * p0yw[t] + b1 * p1yw[t] + b2 * p2yw[t]) * z_view
        wz = (b0 * p0zw[t] + b1 * p1zw[t] + b2 * p2zw[t]) * z_view

        # View vector (from point to camera)
        vvx = cam_x - wx
        vvy = cam_y - wy
        vvz = cam_z - wz
        inv_v = 1.0 / np.sqrt(vvx * vvx + vvy * vvy + vvz * vvz)
        vvx *= inv_v
        vvy *= inv_v
        vvz *= inv_v

        ndotl = max(nx * lx + ny * ly + nz * lz, 0.0)
        hx = lx + vvx
        hy = ly + vvy
        hz_v = lz + vvz
        inv_h = 1.0 / np.sqrt(hx * hx + hy * hy + hz_v * hz_v)
        nh = np.maximum((nx * hx + ny * hy + nz * hz_v) * inv_h, 0.0)
        sp2 = nh * nh
        sp4 = sp2 * sp2
        sp8 = sp4 * sp4
        sp16 = sp8 * sp8
        sp32 = sp16 * sp16

        ndotv = np.clip(nx * vvx + ny * vvy + nz * vvz, 0.0, 1.0)
        f1 = 1.0 - ndotv
        f2 = f1 * f1
        fresnel = f2 * f2 * f1

        # Point light 1 (left cyan crystal)
        p1x = -1.78 - wx
        p1y = 0.92 - wy
        p1z = 0.72 - wz
        d1_sq = p1x * p1x + p1y * p1y + p1z * p1z
        inv_p1 = 1.0 / np.sqrt(d1_sq + 0.0001)
        nl1 = np.maximum((nx * p1x + ny * p1y + nz * p1z) * inv_p1, 0.0)
        att1 = nl1 / (0.28 + d1_sq * 0.72)

        # Point light 2 (right magenta crystal)
        p2x = 1.82 - wx
        p2y = 0.86 - wy
        p2z = 0.58 - wz
        d2_sq = p2x * p2x + p2y * p2y + p2z * p2z
        inv_p2 = 1.0 / np.sqrt(d2_sq + 0.0001)
        nl2 = np.maximum((nx * p2x + ny * p2y + nz * p2z) * inv_p2, 0.0)
        att2 = nl2 / (0.28 + d2_sq * 0.72)

        sky_amb = 0.5 + 0.5 * ny
        lr = al_r * (ndotl * 1.15 + sky_amb * 0.12 + att1 * 0.18 + att2 * 2.15) + sp32 * spec_k * 1.45 + er + rim_k * 0.42 * fresnel
        lg = al_g * (ndotl * 1.02 + sky_amb * 0.14 + att1 * 1.65 + att2 * 0.25) + sp32 * spec_k * 1.15 + eg + rim_k * 0.68 * fresnel
        lb = al_b * (ndotl * 0.88 + sky_amb * 0.22 + att1 * 2.15 + att2 * 0.72) + sp32 * spec_k * 0.88 + eb + rim_k * 1.05 * fresnel

        if m == 0 or m == 1:
            # Ground perspective grid highlight lines
            fx_g = np.abs(wx / 1.8 - np.floor(wx / 1.8 + 0.5))
            fz_g = np.abs(wz / 1.8 - np.floor(wz / 1.8 + 0.5))
            line = (fx_g < 0.022) | (fz_g < 0.022)
            lr = np.where(line, lr + 0.025, lr)
            lg = np.where(line, lg + 0.055, lg)
            lb = np.where(line, lb + 0.11, lb)

        fog = 1.0 / (1.0 + z_view * z_view * 0.0085)
        cr = lr * fog + skr_f[pidx] * (1.0 - fog)
        cg = lg * fog + skg_f[pidx] * (1.0 - fog)
        cb = lb * fog + skb_f[pidx] * (1.0 - fog)

        fb_r[pidx] = (aces_np(cr) * 255.0).astype(np.uint8)
        fb_g[pidx] = (aces_np(cg) * 255.0).astype(np.uint8)
        fb_b[pidx] = (aces_np(cb) * 255.0).astype(np.uint8)

    return fb_r, fb_g, fb_b


def main():
    scene = build_scene()
    if len(sys.argv) > 1 and sys.argv[1] == "--save-png":
        from PIL import Image
        out_path = sys.argv[2]
        fb_r, fb_g, fb_b = render_rasterizer(960, 540, *scene)
        rgb = np.stack([fb_r.reshape(540, 960), fb_g.reshape(540, 960), fb_b.reshape(540, 960)], axis=-1)
        Image.fromarray(rgb, mode="RGB").save(out_path)
        print(f"Saved {out_path}")
        return

    fb_r, fb_g, fb_b = render_rasterizer(W_BENCH, H_BENCH, *scene)
    n_pix = W_BENCH * H_BENCH
    idx = np.arange(n_pix, dtype=np.int64)
    w = (idx % 7) + 1
    checksum = int(np.sum((fb_r.astype(np.int64) * 3 + fb_g.astype(np.int64) * 5 + fb_b.astype(np.int64) * 7) * w))
    print(checksum)


if __name__ == "__main__":
    main()
