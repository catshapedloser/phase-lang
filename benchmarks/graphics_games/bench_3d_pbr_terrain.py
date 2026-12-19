import math

WIDTH = 512
HEIGHT = 256
N_PIXELS = WIDTH * HEIGHT
RGB_LEN = N_PIXELS * 3


def clamp_f64(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def lerp_f64(a, b, t):
    return a + (b - a) * t


def smoothstep_f64(edge0, edge1, x):
    t = clamp_f64((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smooth_wave(t):
    f = t - math.floor(t)
    u = f * 2.0 if f < 0.5 else (1.0 - f) * 2.0
    return u * u * (3.0 - 2.0 * u) * 2.0 - 1.0


def hash2d(ix, iz):
    mask32 = 4294967295
    h0 = (ix * 374761393 + iz * 668265263) & mask32
    h1 = ((h0 ^ (h0 >> 13)) * 1274126177) & mask32
    h2 = (h1 ^ (h1 >> 16)) & 16777215
    return h2 * (1.0 / 16777216.0)


def value_noise(x, z):
    fx_floor = math.floor(x)
    fz_floor = math.floor(z)
    ix = int(fx_floor)
    iz = int(fz_floor)
    fx = x - fx_floor
    fz = z - fz_floor
    ux = fx * fx * (3.0 - 2.0 * fx)
    uz = fz * fz * (3.0 - 2.0 * fz)

    a = hash2d(ix, iz)
    b = hash2d(ix + 1, iz)
    c = hash2d(ix, iz + 1)
    d = hash2d(ix + 1, iz + 1)

    ab = a + (b - a) * ux
    cd = c + (d - c) * ux
    return ab + (cd - ab) * uz


def fbm4(x, z):
    s = 0.0
    amp = 0.50
    freq = 1.0
    for _ in range(4):
        s += amp * value_noise(x * freq, z * freq)
        freq *= 2.03
        amp *= 0.48
    return s


def terrain_h(x, z):
    cx = 1.15 * smooth_wave(z * 0.095 + 0.18) + 0.35 * smooth_wave(z * 0.21 - 0.10)
    d_river = abs(x - cx)
    canyon_wall = smoothstep_f64(0.55, 3.65, d_river)
    n = fbm4(x * 0.42 + 11.7, z * 0.42 + 5.3)
    ridge = 1.0 - abs(n * 2.0 - 1.0)
    ridge2 = ridge * ridge

    plateau = smoothstep_f64(0.25, 0.85, canyon_wall)
    dist_rise = smoothstep_f64(4.0, 26.0, z)
    h_base = 0.10 + canyon_wall * 1.45 + plateau * 0.55
    h_detail = (0.38 + canyon_wall * 0.92 + dist_rise * 1.65) * (0.55 * n + 0.45 * ridge2)
    h_peaks = dist_rise * canyon_wall * 1.25 * ridge2
    return h_base + h_detail + h_peaks


def water_ripple(x, z):
    w1 = smooth_wave(x * 1.4 + z * 0.9)
    w2 = smooth_wave(x * 2.3 - z * 2.1 + 0.31)
    return (w1 * 0.65 + w2 * 0.35) * 0.0038


def aces_gamma(x):
    cx = x if x > 0.0 else 0.0
    num = cx * (2.51 * cx + 0.03)
    den = cx * (2.43 * cx + 0.59) + 0.14
    mapped = clamp_f64(num / den, 0.0, 1.0)
    return math.sqrt(mapped)


def render_pbr_terrain(rgb):
    sqrt = math.sqrt
    water_y = 0.46

    rox = 0.10
    roy = 2.18
    roz = -1.60

    fx = 0.02
    fy = -0.09
    fz = 0.995
    inv_f = 1.0 / sqrt(fx * fx + fy * fy + fz * fz)
    fwdx = fx * inv_f
    fwdy = fy * inv_f
    fwdz = fz * inv_f

    inv_rx = 1.0 / sqrt(fwdz * fwdz + fwdx * fwdx)
    rgt_x = fwdz * inv_rx
    rgt_y = 0.0
    rgt_z = -fwdx * inv_rx

    up_x = fwdy * rgt_z - fwdz * rgt_y
    up_y = fwdz * rgt_x - fwdx * rgt_z
    up_z = fwdx * rgt_y - fwdy * rgt_x

    lx_raw = 0.62
    ly_raw = 0.34
    lz_raw = 0.71
    inv_l = 1.0 / sqrt(lx_raw * lx_raw + ly_raw * ly_raw + lz_raw * lz_raw)
    lx = lx_raw * inv_l
    ly = ly_raw * inv_l
    lz = lz_raw * inv_l

    inv_w = 1.0 / WIDTH
    inv_h = 1.0 / HEIGHT
    aspect = WIDTH * inv_h
    pi = 3.14159265358979323846

    for idx in range(N_PIXELS):
        py_i = idx // WIDTH
        px_i = idx - py_i * WIDTH

        u = ((px_i + 0.5) * inv_w * 2.0 - 1.0) * aspect * 0.72
        v = (1.0 - (py_i + 0.5) * inv_h * 2.0) * 0.72

        rdx_r = fwdx + rgt_x * u + up_x * v
        rdy_r = fwdy + rgt_y * u + up_y * v
        rdz_r = fwdz + rgt_z * u + up_z * v
        inv_rd = 1.0 / sqrt(rdx_r * rdx_r + rdy_r * rdy_r + rdz_r * rdz_r)
        rdx = rdx_r * inv_rd
        rdy = rdy_r * inv_rd
        rdz = rdz_r * inv_rd

        sky_t = clamp_f64(rdy * 1.15 + 0.08, 0.0, 1.0)
        hz = 1.0 - clamp_f64(abs(rdy) * 3.8, 0.0, 1.0)
        hz2 = hz * hz
        sdot_raw = rdx * lx + rdy * ly + rdz * lz
        sdot = sdot_raw if sdot_raw > 0.0 else 0.0
        s2 = sdot * sdot
        s4 = s2 * s2
        s8 = s4 * s4
        s16 = s8 * s8
        s64 = s16 * s16 * s16 * s16

        skr = lerp_f64(0.42, 0.06, sky_t) + 0.58 * hz2 + 0.35 * s8 + 2.80 * s64
        skg = lerp_f64(0.32, 0.14, sky_t) + 0.30 * hz2 + 0.22 * s8 + 1.85 * s64
        skb = lerp_f64(0.36, 0.34, sky_t) + 0.12 * hz2 + 0.09 * s8 + 0.72 * s64

        t = 0.65
        t_prev = 0.65
        hit = False
        for _ in range(28):
            px = rox + rdx * t
            py = roy + rdy * t
            pz = roz + rdz * t
            h = terrain_h(px, pz)
            surf = h if h > water_y else water_y
            if py <= surf:
                hit = True
                break
            t_prev = t
            diff = py - surf
            dt = 0.22 + t * 0.055
            if diff > 0.18:
                cand = diff * 0.52
                if cand > dt:
                    dt = cand
            if dt > 1.85:
                dt = 1.85
            t += dt
            if t > 28.0:
                break

        cr = skr
        cg = skg
        cb = skb

        if hit:
            t_lo = t_prev
            t_hi = t
            for _ in range(3):
                tm = 0.5 * (t_lo + t_hi)
                mpx = rox + rdx * tm
                mpy = roy + rdy * tm
                mpz = roz + rdz * tm
                mh = terrain_h(mpx, mpz)
                msurf = mh if mh > water_y else water_y
                if mpy <= msurf:
                    t_hi = tm
                else:
                    t_lo = tm
            t = t_hi
            px = rox + rdx * t
            pz = roz + rdz * t
            h = terrain_h(px, pz)
            is_water = h <= water_y + 0.002
            py = water_y if is_water else h

            if is_water:
                eps_w = 0.04
                wx0 = water_ripple(px - eps_w, pz)
                wx1 = water_ripple(px + eps_w, pz)
                wz0 = water_ripple(px, pz - eps_w)
                wz1 = water_ripple(px, pz + eps_w)
                wnx = wx0 - wx1
                wny = 2.0 * eps_w
                wnz = wz0 - wz1
                inv_wn = 1.0 / sqrt(wnx * wnx + wny * wny + wnz * wnz)
                nx = wnx * inv_wn
                ny = wny * inv_wn
                nz = wnz * inv_wn

                ar = 0.03
                ag = 0.11
                ab = 0.16
                rough = 0.09
                metallic = 0.02
            else:
                eps = 0.018 + t * 0.0025
                hx0 = terrain_h(px - eps, pz)
                hx1 = terrain_h(px + eps, pz)
                hz0 = terrain_h(px, pz - eps)
                hz1 = terrain_h(px, pz + eps)
                gnx = hx0 - hx1
                gny = 2.0 * eps
                gnz = hz0 - hz1
                inv_gn = 1.0 / sqrt(gnx * gnx + gny * gny + gnz * gnz)
                nx = gnx * inv_gn
                ny = gny * inv_gn
                nz = gnz * inv_gn

                strata = smooth_wave(py * 4.5 + value_noise(px * 0.9, pz * 0.9) * 0.7) * 0.5 + 0.5
                sand_k = 1.0 - smoothstep_f64(water_y + 0.02, water_y + 0.24, py)
                cliff_k = smoothstep_f64(0.84, 0.56, ny)
                snow_k = smoothstep_f64(1.95, 2.55, py) * smoothstep_f64(0.50, 0.80, ny)
                moss_k = (
                    smoothstep_f64(0.76, 0.92, ny)
                    * smoothstep_f64(water_y + 0.18, water_y + 0.55, py)
                    * (1.0 - smoothstep_f64(1.35, 1.85, py))
                )

                ar = lerp_f64(0.36, 0.62, strata)
                ag = lerp_f64(0.18, 0.34, strata)
                ab = lerp_f64(0.12, 0.20, strata)
                rough = lerp_f64(0.82, 0.68, strata)

                vein = smoothstep_f64(0.82, 0.96, strata) * (1.0 - cliff_k * 0.5)
                ar = lerp_f64(ar, 0.82, vein * 0.45)
                ag = lerp_f64(ag, 0.58, vein * 0.45)
                ab = lerp_f64(ab, 0.26, vein * 0.45)
                metallic = vein * 0.38
                rough = lerp_f64(rough, 0.32, vein * 0.55)

                ar = lerp_f64(ar, 0.18, cliff_k * 0.72)
                ag = lerp_f64(ag, 0.15, cliff_k * 0.72)
                ab = lerp_f64(ab, 0.14, cliff_k * 0.72)
                rough = lerp_f64(rough, 0.88, cliff_k * 0.5)

                ar = lerp_f64(ar, 0.16, moss_k * 0.65)
                ag = lerp_f64(ag, 0.27, moss_k * 0.65)
                ab = lerp_f64(ab, 0.12, moss_k * 0.65)

                ar = lerp_f64(ar, 0.29, sand_k)
                ag = lerp_f64(ag, 0.23, sand_k)
                ab = lerp_f64(ab, 0.16, sand_k)
                rough = lerp_f64(rough, 0.45, sand_k)

                ar = lerp_f64(ar, 0.88, snow_k)
                ag = lerp_f64(ag, 0.90, snow_k)
                ab = lerp_f64(ab, 0.94, snow_k)
                rough = lerp_f64(rough, 0.42, snow_k)
                metallic = lerp_f64(metallic, 0.0, snow_k)

            shadow = 1.0
            st = 0.22
            for s in range(4):
                sx = px + lx * st
                sy = py + ly * st
                sz = pz + lz * st
                sh = terrain_h(sx, sz)
                gap = sy - sh
                if gap < 0.01:
                    shadow = 0.16
                    break
                cand = 2.6 * gap / st
                if cand < shadow:
                    shadow = cand
                st += 0.48 + s * 0.35
            shadow = clamp_f64(shadow, 0.16, 1.0)

            vx = -rdx
            vy = -rdy
            vz = -rdz
            hx_r = vx + lx
            hy_r = vy + ly
            hz_r = vz + lz
            inv_hvec = 1.0 / sqrt(hx_r * hx_r + hy_r * hy_r + hz_r * hz_r + 1e-12)
            hx = hx_r * inv_hvec
            hy = hy_r * inv_hvec
            hz_v = hz_r * inv_hvec

            ndl_raw = nx * lx + ny * ly + nz * lz
            ndl = ndl_raw if ndl_raw > 0.0 else 0.0
            ndv_raw = nx * vx + ny * vy + nz * vz
            ndv = ndv_raw if ndv_raw > 0.001 else 0.001
            ndh_raw = nx * hx + ny * hy + nz * hz_v
            ndh = ndh_raw if ndh_raw > 0.0 else 0.0
            hdv = clamp_f64(hx * vx + hy * vy + hz_v * vz, 0.0, 1.0)

            a = rough * rough
            a2 = a * a
            denom_d = ndh * ndh * (a2 - 1.0) + 1.0
            ndf = a2 / (pi * denom_d * denom_d + 1e-12)

            k_g = (rough + 1.0) * (rough + 1.0) * 0.125
            g1v = ndv / (ndv * (1.0 - k_g) + k_g)
            g1l = ndl / (ndl * (1.0 - k_g) + k_g)
            geom = g1v * g1l

            f0r = lerp_f64(0.04, ar, metallic)
            f0g = lerp_f64(0.04, ag, metallic)
            f0b = lerp_f64(0.04, ab, metallic)
            omh = 1.0 - hdv
            omh2 = omh * omh
            fres_k = omh2 * omh2 * omh
            fr = f0r + (1.0 - f0r) * fres_k
            fg = f0g + (1.0 - f0g) * fres_k
            fb = f0b + (1.0 - f0b) * fres_k

            spec_scale = (ndf * geom) / (4.0 * ndv * ndl + 0.001)
            kdr = (1.0 - fr) * (1.0 - metallic) / pi
            kdg = (1.0 - fg) * (1.0 - metallic) / pi
            kdb = (1.0 - fb) * (1.0 - metallic) / pi

            sun_r = 4.10
            sun_g = 2.65
            sun_b = 1.45

            lr = (kdr * ar + fr * spec_scale) * sun_r * ndl * shadow
            lg = (kdg * ag + fg * spec_scale) * sun_g * ndl * shadow
            lb = (kdb * ab + fb * spec_scale) * sun_b * ndl * shadow

            hemi = ny * 0.5 + 0.5
            lr += ar * lerp_f64(0.16, 0.22, hemi)
            lg += ag * lerp_f64(0.10, 0.20, hemi)
            lb += ab * lerp_f64(0.08, 0.30, hemi)

            if is_water:
                rdn = rdx * nx + rdy * ny + rdz * nz
                rfx = rdx - 2.0 * rdn * nx
                rfy = rdy - 2.0 * rdn * ny
                rfz = rdz - 2.0 * rdn * nz
                rt = clamp_f64(rfy * 1.1 + 0.08, 0.0, 1.0)
                rhz = 1.0 - clamp_f64(abs(rfy) * 3.8, 0.0, 1.0)
                rsd_r = rfx * lx + rfy * ly + rfz * lz
                rsd = rsd_r if rsd_r > 0.0 else 0.0
                rs2 = rsd * rsd
                rs4 = rs2 * rs2
                rs8 = rs4 * rs4
                rs16 = rs8 * rs8
                rs64 = rs16 * rs16 * rs16 * rs16

                ref_r = lerp_f64(0.42, 0.06, rt) + 0.58 * rhz * rhz + 2.6 * rs64
                ref_g = lerp_f64(0.32, 0.14, rt) + 0.30 * rhz * rhz + 1.7 * rs64
                ref_b = lerp_f64(0.36, 0.34, rt) + 0.12 * rhz * rhz + 0.65 * rs64

                omv = 1.0 - ndv
                omv2 = omv * omv
                w_fres = 0.06 + 0.88 * (omv2 * omv2 * omv)
                lr = lerp_f64(lr, ref_r, w_fres)
                lg = lerp_f64(lg, ref_g, w_fres)
                lb = lerp_f64(lb, ref_b, w_fres)

            fog = 1.0 / (1.0 + t * t * 0.0042)
            fog_r = lerp_f64(0.42, 0.58, sdot)
            fog_g = lerp_f64(0.32, 0.40, sdot)
            fog_b = lerp_f64(0.36, 0.28, sdot)
            cr = lerp_f64(fog_r, lr, fog)
            cg = lerp_f64(fog_g, lg, fog)
            cb = lerp_f64(fog_b, lb, fog)

        gr = aces_gamma(cr)
        gg = aces_gamma(cg)
        gb = aces_gamma(cb)

        ri = int(clamp_f64(gr * 255.0 + 0.5, 0.0, 255.0))
        gi = int(clamp_f64(gg * 255.0 + 0.5, 0.0, 255.0))
        bi = int(clamp_f64(gb * 255.0 + 0.5, 0.0, 255.0))

        base = idx * 3
        rgb[base] = ri
        rgb[base + 1] = gi
        rgb[base + 2] = bi


def main():
    rgb = bytearray(RGB_LEN)
    render_pbr_terrain(rgb)

    checksum = 0
    for idx in range(N_PIXELS):
        base = idx * 3
        r = rgb[base]
        g = rgb[base + 1]
        b = rgb[base + 2]
        w = (idx % 251) + 1
        checksum += (r * 3 + g * 5 + b * 7) * w

    print(checksum)


if __name__ == "__main__":
    main()
