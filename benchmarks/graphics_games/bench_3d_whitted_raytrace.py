import math


def clamp_f64(x: float, lo: float, hi: float) -> float:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def abs_f64(x: float) -> float:
    return -x if x < 0.0 else x


def lerp_f64(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def aces_gamma(x: float) -> float:
    cx = x if x > 0.0 else 0.0
    num = cx * (2.51 * cx + 0.03)
    den = cx * (2.43 * cx + 0.59) + 0.14
    mapped = clamp_f64(num / den, 0.0, 1.0)
    return math.sqrt(mapped)


def hit_sphere(
    ox: float, oy: float, oz: float,
    dx: float, dy: float, dz: float,
    cx: float, cy: float, cz: float,
    r: float, t_max: float,
) -> float:
    ocx = ox - cx
    ocy = oy - cy
    ocz = oz - cz
    b = ocx * dx + ocy * dy + ocz * dz
    c = ocx * ocx + ocy * ocy + ocz * ocz - r * r
    disc = b * b - c
    if disc <= 0.0:
        return -1.0
    sq = math.sqrt(disc)
    t0 = -b - sq
    if 0.001 < t0 < t_max:
        return t0
    t1 = -b + sq
    if 0.001 < t1 < t_max:
        return t1
    return -1.0


def in_shadow(
    ox: float, oy: float, oz: float,
    lx: float, ly: float, lz: float,
    max_dist: float,
) -> float:
    if hit_sphere(ox, oy, oz, lx, ly, lz, 0.05, 0.38, -0.55, 1.38, max_dist) > 0.0:
        return 0.18
    if hit_sphere(ox, oy, oz, lx, ly, lz, -2.05, 0.05, 0.95, 1.05, max_dist) > 0.0:
        return 0.58
    if hit_sphere(ox, oy, oz, lx, ly, lz, 2.10, -0.02, 0.55, 0.98, max_dist) > 0.0:
        return 0.18
    return 1.0


def checker_dark(px: float, pz: float) -> int:
    s = math.floor(px * 0.90) + math.floor(pz * 0.90)
    half_s = math.floor(s * 0.5)
    rem = s - 2.0 * half_s
    return 1 if rem < 0.5 else 0


def eval_sky_r(dx: float, dy: float, dz: float) -> float:
    t = clamp_f64(dy * 0.85 + 0.15, 0.0, 1.0)
    hz = 1.0 - clamp_f64(abs_f64(dy) * 4.0, 0.0, 1.0)
    hz2 = hz * hz
    ld = clamp_f64(dx * 0.52 + dy * 0.68 + dz * 0.51, 0.0, 1.0)
    l2 = ld * ld
    l4 = l2 * l2
    l8 = l4 * l4
    l16 = l8 * l8
    return lerp_f64(0.10, 0.02, t) + 0.18 * hz2 + 0.42 * l16


def eval_sky_g(dx: float, dy: float, dz: float) -> float:
    t = clamp_f64(dy * 0.85 + 0.15, 0.0, 1.0)
    hz = 1.0 - clamp_f64(abs_f64(dy) * 4.0, 0.0, 1.0)
    hz2 = hz * hz
    ld = clamp_f64(dx * 0.52 + dy * 0.68 + dz * 0.51, 0.0, 1.0)
    l2 = ld * ld
    l4 = l2 * l2
    l8 = l4 * l4
    l16 = l8 * l8
    return lerp_f64(0.13, 0.05, t) + 0.21 * hz2 + 0.36 * l16


def eval_sky_b(dx: float, dy: float, dz: float) -> float:
    t = clamp_f64(dy * 0.85 + 0.15, 0.0, 1.0)
    hz = 1.0 - clamp_f64(abs_f64(dy) * 4.0, 0.0, 1.0)
    hz2 = hz * hz
    ld = clamp_f64(dx * 0.52 + dy * 0.68 + dz * 0.51, 0.0, 1.0)
    l2 = ld * ld
    l4 = l2 * l2
    l8 = l4 * l4
    l16 = l8 * l8
    return lerp_f64(0.22, 0.14, t) + 0.28 * hz2 + 0.30 * l16


def main() -> None:
    floor_y = -1.0
    cam_x = 0.0
    cam_y = 1.05
    cam_z = 5.20

    fx_raw = 0.0 - cam_x
    fy_raw = 0.30 - cam_y
    fz_raw = -0.35 - cam_z
    inv_f = 1.0 / math.sqrt(fx_raw * fx_raw + fy_raw * fy_raw + fz_raw * fz_raw)
    fwd_x = fx_raw * inv_f
    fwd_y = fy_raw * inv_f
    fwd_z = fz_raw * inv_f

    inv_rx = 1.0 / math.sqrt(fwd_z * fwd_z + fwd_x * fwd_x)
    rgt_x = -fwd_z * inv_rx
    rgt_y = 0.0
    rgt_z = fwd_x * inv_rx

    up_x = rgt_y * fwd_z - rgt_z * fwd_y
    up_y = rgt_z * fwd_x - rgt_x * fwd_z
    up_z = rgt_x * fwd_y - rgt_y * fwd_x

    l1x, l1y, l1z = 4.8, 6.4, 4.2
    l2x, l2y, l2z = -5.2, 4.2, -1.8

    inv_w = 1.0 / 512.0
    inv_h = 1.0 / 288.0
    aspect = 512.0 * inv_h
    pi = 3.14159265358979323846
    f0_glass = 0.042580332409972295

    sqrt = math.sqrt
    fb_r = bytearray(147456)
    fb_g = bytearray(147456)
    fb_b = bytearray(147456)

    for idx in range(147456):
        py_i = idx // 512
        px_i = idx - py_i * 512

        u = ((px_i + 0.5) * inv_w * 2.0 - 1.0) * aspect * 0.46
        v = (1.0 - (py_i + 0.5) * inv_h * 2.0) * 0.46

        rdx_r = fwd_x + rgt_x * u + up_x * v
        rdy_r = fwd_y + rgt_y * u + up_y * v
        rdz_r = fwd_z + rgt_z * u + up_z * v
        inv_rd = 1.0 / sqrt(rdx_r * rdx_r + rdy_r * rdy_r + rdz_r * rdz_r)

        ox, oy, oz = cam_x, cam_y, cam_z
        dx, dy, dz = rdx_r * inv_rd, rdy_r * inv_rd, rdz_r * inv_rd

        acc_r = acc_g = acc_b = 0.0
        tr_r = tr_g = tr_b = 1.0

        for _bounce in range(5):
            t_best = 100.0
            hit_mat = -1

            ts0 = hit_sphere(ox, oy, oz, dx, dy, dz, 0.05, 0.38, -0.55, 1.38, t_best)
            if ts0 > 0.0:
                t_best = ts0
                hit_mat = 1
            ts1 = hit_sphere(ox, oy, oz, dx, dy, dz, -2.05, 0.05, 0.95, 1.05, t_best)
            if ts1 > 0.0:
                t_best = ts1
                hit_mat = 2
            ts2 = hit_sphere(ox, oy, oz, dx, dy, dz, 2.10, -0.02, 0.55, 0.98, t_best)
            if ts2 > 0.0:
                t_best = ts2
                hit_mat = 3
            ts3 = hit_sphere(ox, oy, oz, dx, dy, dz, -0.85, 2.25, -2.65, 0.58, t_best)
            if ts3 > 0.0:
                t_best = ts3
                hit_mat = 4

            if abs_f64(dy) > 0.0001:
                tf = (floor_y - oy) / dy
                if 0.001 < tf < t_best:
                    t_best = tf
                    hit_mat = 0

            if hit_mat < 0:
                acc_r += tr_r * eval_sky_r(dx, dy, dz)
                acc_g += tr_g * eval_sky_g(dx, dy, dz)
                acc_b += tr_b * eval_sky_b(dx, dy, dz)
                break

            hx = ox + dx * t_best
            hy = oy + dy * t_best
            hz = oz + dz * t_best

            if hit_mat == 1:
                inv_n = 1.0 / 1.38
                nx, ny, nz = (hx - 0.05) * inv_n, (hy - 0.38) * inv_n, (hz + 0.55) * inv_n
            elif hit_mat == 2:
                inv_n = 1.0 / 1.05
                nx, ny, nz = (hx + 2.05) * inv_n, (hy - 0.05) * inv_n, (hz - 0.95) * inv_n
            elif hit_mat == 3:
                inv_n = 1.0 / 0.98
                nx, ny, nz = (hx - 2.10) * inv_n, (hy + 0.02) * inv_n, (hz - 0.55) * inv_n
            elif hit_mat == 4:
                inv_n = 1.0 / 0.58
                nx, ny, nz = (hx + 0.85) * inv_n, (hy - 2.25) * inv_n, (hz + 2.65) * inv_n
            else:
                nx, ny, nz = 0.0, 1.0, 0.0

            vx, vy, vz = -dx, -dy, -dz

            if hit_mat == 4:
                ndv_e = clamp_f64(nx * vx + ny * vy + nz * vz, 0.0, 1.0)
                rim = 1.0 - ndv_e
                acc_r += tr_r * lerp_f64(1.40, 3.80, rim)
                acc_g += tr_g * lerp_f64(3.40, 2.10, rim)
                acc_b += tr_b * lerp_f64(4.20, 0.55, rim)
                break

            if hit_mat == 2:
                rdn_g = dx * nx + dy * ny + dz * nz
                if rdn_g < 0.0:
                    nex, ney, nez = nx, ny, nz
                    eta = 1.0 / 1.52
                else:
                    nex, ney, nez = -nx, -ny, -nz
                    eta = 1.52

                cos_i = clamp_f64(-(dx * nex + dy * ney + dz * nez), 0.0, 1.0)
                omc = 1.0 - cos_i
                omc2 = omc * omc
                fres = f0_glass + (1.0 - f0_glass) * (omc2 * omc2 * omc)

                rdn_eff = dx * nex + dy * ney + dz * nez
                rfx = dx - 2.0 * rdn_eff * nex
                rfy = dy - 2.0 * rdn_eff * ney
                rfz = dz - 2.0 * rdn_eff * nez

                sr = eval_sky_r(rfx, rfy, rfz)
                sg = eval_sky_g(rfx, rfy, rfz)
                sb = eval_sky_b(rfx, rfy, rfz)

                l1dx_g, l1dy_g, l1dz_g = l1x - hx, l1y - hy, l1z - hz
                inv_l1g = 1.0 / sqrt(l1dx_g * l1dx_g + l1dy_g * l1dy_g + l1dz_g * l1dz_g)
                rdl1 = clamp_f64((rfx * l1dx_g + rfy * l1dy_g + rfz * l1dz_g) * inv_l1g, 0.0, 1.0)
                sg2 = rdl1 * rdl1
                sg4 = sg2 * sg2
                sg8 = sg4 * sg4
                sg16 = sg8 * sg8
                sg32 = sg16 * sg16
                spec_g = sg32 * 2.8

                acc_r += tr_r * (fres * sr + spec_g * 1.1)
                acc_g += tr_g * (fres * sg + spec_g * 1.05)
                acc_b += tr_b * (fres * sb + spec_g * 1.0)

                k_tir = 1.0 - eta * eta * (1.0 - cos_i * cos_i)
                if k_tir < 0.0:
                    ox, oy, oz = hx + nex * 0.002, hy + ney * 0.002, hz + nez * 0.002
                    dx, dy, dz = rfx, rfy, rfz
                else:
                    sq_k = sqrt(k_tir)
                    coeff = eta * cos_i - sq_k
                    tx_r = eta * dx + coeff * nex
                    ty_r = eta * dy + coeff * ney
                    tz_r = eta * dz + coeff * nez
                    inv_t = 1.0 / sqrt(tx_r * tx_r + ty_r * ty_r + tz_r * tz_r)
                    ox, oy, oz = hx - nex * 0.002, hy - ney * 0.002, hz - nez * 0.002
                    dx, dy, dz = tx_r * inv_t, ty_r * inv_t, tz_r * inv_t

                att = 1.0 - fres * 0.45
                tr_r *= att * 0.93
                tr_g *= att * 0.97
                tr_b *= att * 1.00
            else:
                if hit_mat == 0:
                    if checker_dark(hx, hz) == 1:
                        ar, ag, ab, rough, metallic, refl_k = 0.06, 0.08, 0.12, 0.22, 0.0, 0.32
                    else:
                        ar, ag, ab, rough, metallic, refl_k = 0.62, 0.61, 0.58, 0.36, 0.0, 0.18
                elif hit_mat == 1:
                    ar, ag, ab, rough, metallic, refl_k = 0.95, 0.76, 0.36, 0.08, 0.95, 0.84
                else:
                    ar, ag, ab, rough, metallic, refl_k = 0.92, 0.24, 0.26, 0.44, 0.05, 0.14

                ndv_r = nx * vx + ny * vy + nz * vz
                ndv = ndv_r if ndv_r > 0.001 else 0.001

                l1dx_r, l1dy_r, l1dz_r = l1x - hx, l1y - hy, l1z - hz
                d1_sq = l1dx_r * l1dx_r + l1dy_r * l1dy_r + l1dz_r * l1dz_r
                d1 = sqrt(d1_sq)
                inv_d1 = 1.0 / d1
                l1dx, l1dy, l1dz = l1dx_r * inv_d1, l1dy_r * inv_d1, l1dz_r * inv_d1

                sh1 = in_shadow(hx + nx * 0.003, hy + ny * 0.003, hz + nz * 0.003, l1dx, l1dy, l1dz, d1)
                ndl1_r = nx * l1dx + ny * l1dy + nz * l1dz
                ndl1 = ndl1_r if ndl1_r > 0.0 else 0.0

                h1x_r, h1y_r, h1z_r = vx + l1dx, vy + l1dy, vz + l1dz
                inv_h1 = 1.0 / sqrt(h1x_r * h1x_r + h1y_r * h1y_r + h1z_r * h1z_r + 0.000000000001)
                ndh1_r = (nx * h1x_r + ny * h1y_r + nz * h1z_r) * inv_h1
                ndh1 = ndh1_r if ndh1_r > 0.0 else 0.0

                a_r = rough * rough
                a2 = a_r * a_r
                den1 = ndh1 * ndh1 * (a2 - 1.0) + 1.0
                ndf1 = a2 / (pi * den1 * den1 + 0.000000000001)
                kg = (rough + 1.0) * (rough + 1.0) * 0.125
                g1 = (ndv / (ndv * (1.0 - kg) + kg)) * (ndl1 / (ndl1 * (1.0 - kg) + kg))
                spec1 = (ndf1 * g1) / (4.0 * ndv * ndl1 + 0.001)
                att1 = 38.0 / (1.0 + d1_sq * 0.18)

                l2dx_r, l2dy_r, l2dz_r = l2x - hx, l2y - hy, l2z - hz
                d2_sq = l2dx_r * l2dx_r + l2dy_r * l2dy_r + l2dz_r * l2dz_r
                d2 = sqrt(d2_sq)
                inv_d2 = 1.0 / d2
                l2dx, l2dy, l2dz = l2dx_r * inv_d2, l2dy_r * inv_d2, l2dz_r * inv_d2

                sh2 = in_shadow(hx + nx * 0.003, hy + ny * 0.003, hz + nz * 0.003, l2dx, l2dy, l2dz, d2)
                ndl2_r = nx * l2dx + ny * l2dy + nz * l2dz
                ndl2 = ndl2_r if ndl2_r > 0.0 else 0.0

                h2x_r, h2y_r, h2z_r = vx + l2dx, vy + l2dy, vz + l2dz
                inv_h2 = 1.0 / sqrt(h2x_r * h2x_r + h2y_r * h2y_r + h2z_r * h2z_r + 0.000000000001)
                ndh2_r = (nx * h2x_r + ny * h2y_r + nz * h2z_r) * inv_h2
                ndh2 = ndh2_r if ndh2_r > 0.0 else 0.0

                den2 = ndh2 * ndh2 * (a2 - 1.0) + 1.0
                ndf2 = a2 / (pi * den2 * den2 + 0.000000000001)
                g2 = (ndv / (ndv * (1.0 - kg) + kg)) * (ndl2 / (ndl2 * (1.0 - kg) + kg))
                spec2 = (ndf2 * g2) / (4.0 * ndv * ndl2 + 0.001)
                att2 = 22.0 / (1.0 + d2_sq * 0.22)

                f0r = lerp_f64(0.04, ar, metallic)
                f0g = lerp_f64(0.04, ag, metallic)
                f0b = lerp_f64(0.04, ab, metallic)
                omv = 1.0 - ndv
                omv2 = omv * omv
                fk = omv2 * omv2 * omv
                fr = f0r + (1.0 - f0r) * fk
                fg = f0g + (1.0 - f0g) * fk
                fb = f0b + (1.0 - f0b) * fk

                kdr = (1.0 - fr) * (1.0 - metallic) / pi
                kdg = (1.0 - fg) * (1.0 - metallic) / pi
                kdb = (1.0 - fb) * (1.0 - metallic) / pi

                lr = (kdr * ar + fr * spec1) * 1.15 * att1 * ndl1 * sh1
                lg = (kdg * ag + fg * spec1) * 0.96 * att1 * ndl1 * sh1
                lb = (kdb * ab + fb * spec1) * 0.74 * att1 * ndl1 * sh1

                lr += (kdr * ar + fr * spec2) * 0.42 * att2 * ndl2 * sh2
                lg += (kdg * ag + fg * spec2) * 0.72 * att2 * ndl2 * sh2
                lb += (kdb * ab + fb * spec2) * 1.12 * att2 * ndl2 * sh2

                ex_d, ey_d, ez_d = -0.85 - hx, 2.25 - hy, -2.65 - hz
                de_sq = ex_d * ex_d + ey_d * ey_d + ez_d * ez_d
                inv_de = 1.0 / sqrt(de_sq + 0.001)
                ndle_r = (nx * ex_d + ny * ey_d + nz * ez_d) * inv_de
                ndle = ndle_r if ndle_r > 0.0 else 0.0
                att_e = ndle / (0.35 + de_sq * 0.55)
                lr += ar * att_e * 0.55
                lg += ag * att_e * 1.10
                lb += ab * att_e * 1.45

                hemi = ny * 0.5 + 0.5
                lr += ar * lerp_f64(0.06, 0.14, hemi)
                lg += ag * lerp_f64(0.07, 0.16, hemi)
                lb += ab * lerp_f64(0.10, 0.22, hemi)

                if hit_mat == 0:
                    fog = 1.0 / (1.0 + t_best * t_best * 0.0045)
                    lr = lerp_f64(eval_sky_r(dx, dy, dz), lr, fog)
                    lg = lerp_f64(eval_sky_g(dx, dy, dz), lg, fog)
                    lb = lerp_f64(eval_sky_b(dx, dy, dz), lb, fog)

                acc_r += tr_r * lr
                acc_g += tr_g * lg
                acc_b += tr_b * lb

                tr_r *= refl_k * lerp_f64(1.0, ar, metallic)
                tr_g *= refl_k * lerp_f64(1.0, ag, metallic)
                tr_b *= refl_k * lerp_f64(1.0, ab, metallic)

                if tr_r < 0.01 and tr_g < 0.01 and tr_b < 0.01:
                    break

                rdn = dx * nx + dy * ny + dz * nz
                ox, oy, oz = hx + nx * 0.002, hy + ny * 0.002, hz + nz * 0.002
                dx = dx - 2.0 * rdn * nx
                dy = dy - 2.0 * rdn * ny
                dz = dz - 2.0 * rdn * nz

        fb_r[idx] = int(clamp_f64(aces_gamma(acc_r) * 255.0 + 0.5, 0.0, 255.0))
        fb_g[idx] = int(clamp_f64(aces_gamma(acc_g) * 255.0 + 0.5, 0.0, 255.0))
        fb_b[idx] = int(clamp_f64(aces_gamma(acc_b) * 255.0 + 0.5, 0.0, 255.0))

    checksum = 0
    for idx in range(147456):
        py_i = idx // 512
        px_i = idx - py_i * 512
        w = ((py_i * 31 + px_i * 17) & 255) + 1
        checksum += (fb_r[idx] * 3 + fb_g[idx] * 5 + fb_b[idx] * 7) * w
    print(f"checksum={checksum}")


if __name__ == "__main__":
    main()
