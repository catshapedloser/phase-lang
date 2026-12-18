import math

GRID_N = 64
N_VERTS = GRID_N * GRID_N
N_SUBSTEPS = 120

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


def run_numpy() -> int:
    spacing = 0.05
    diag_rest = spacing * math.sqrt(2.0)
    bend_rest = spacing * 2.0
    dt = 0.004
    inv_dt_damp = (1.0 / dt) * 0.996
    alpha_struct = 0.000001 / (dt * dt)
    alpha_shear = 0.000004 / (dt * dt)
    alpha_bend = 0.000016 / (dt * dt)
    sx, sy, sz, sr = 0.0, 0.75, 0.45, 0.55
    sr2 = sr * sr

    rows = np.arange(GRID_N, dtype=np.float64)[:, None]
    cols = np.arange(GRID_N, dtype=np.float64)[None, :]
    px = np.broadcast_to((cols - 31.5) * spacing, (GRID_N, GRID_N)).copy()
    py = np.broadcast_to(2.0 - rows * spacing, (GRID_N, GRID_N)).copy()
    pz = np.zeros((GRID_N, GRID_N), dtype=np.float64)
    vx = np.zeros((GRID_N, GRID_N), dtype=np.float64)
    vy = np.zeros((GRID_N, GRID_N), dtype=np.float64)
    vz = np.zeros((GRID_N, GRID_N), dtype=np.float64)
    inv_m = np.ones((GRID_N, GRID_N), dtype=np.float64)
    inv_m[0, 0] = 0.0
    inv_m[0, GRID_N - 1] = 0.0

    r_idx = np.arange(GRID_N)[:, None]
    c_idx = np.arange(GRID_N)[None, :]
    free_mask = inv_m > 0.0
    red_mask = free_mask & (((r_idx + c_idx) % 2) == 0)
    black_mask = free_mask & (((r_idx + c_idx) % 2) == 1)

    neighbors = [
        (0, -1, spacing, alpha_struct),
        (0, 1, spacing, alpha_struct),
        (-1, 0, spacing, alpha_struct),
        (1, 0, spacing, alpha_struct),
        (-1, -1, diag_rest, alpha_shear),
        (-1, 1, diag_rest, alpha_shear),
        (1, -1, diag_rest, alpha_shear),
        (1, 1, diag_rest, alpha_shear),
        (0, -2, bend_rest, alpha_bend),
        (0, 2, bend_rest, alpha_bend),
        (-2, 0, bend_rest, alpha_bend),
        (2, 0, bend_rest, alpha_bend),
    ]

    def solve_color(src_x, src_y, src_z, mask):
        sdx = np.zeros((GRID_N, GRID_N), dtype=np.float64)
        sdy = np.zeros((GRID_N, GRID_N), dtype=np.float64)
        sdz = np.zeros((GRID_N, GRID_N), dtype=np.float64)
        cnt = np.zeros((GRID_N, GRID_N), dtype=np.float64)
        for dr, dc, rest, alpha in neighbors:
            r0 = max(0, -dr)
            r1 = GRID_N - max(0, dr)
            c0 = max(0, -dc)
            c1 = GRID_N - max(0, dc)
            nr0, nr1 = r0 + dr, r1 + dr
            nc0, nc1 = c0 + dc, c1 + dc

            dx = src_x[r0:r1, c0:c1] - src_x[nr0:nr1, nc0:nc1]
            dy = src_y[r0:r1, c0:c1] - src_y[nr0:nr1, nc0:nc1]
            dz = src_z[r0:r1, c0:c1] - src_z[nr0:nr1, nc0:nc1]
            dist = np.sqrt(dx * dx + dy * dy + dz * dz)
            valid = dist > 0.000000001
            wa = inv_m[r0:r1, c0:c1]
            wb = inv_m[nr0:nr1, nc0:nc1]
            safe_dist = np.where(valid, dist, 1.0)
            ca = np.where(valid, wa * (-(dist - rest) / (wa + wb + alpha)) / safe_dist, 0.0)
            sdx[r0:r1, c0:c1] += ca * dx
            sdy[r0:r1, c0:c1] += ca * dy
            sdz[r0:r1, c0:c1] += ca * dz
            cnt[r0:r1, c0:c1] += valid.astype(np.float64)

        upd = mask & (cnt > 0.0)
        safe_cnt = np.where(upd, cnt, 1.0)
        out_x = np.where(upd, src_x + sdx / safe_cnt, src_x)
        out_y = np.where(upd, src_y + sdy / safe_cnt, src_y)
        out_z = np.where(upd, src_z + sdz / safe_cnt, src_z)
        return out_x, out_y, out_z

    for step in range(N_SUBSTEPS):
        phase_t = float(step % 40) * 0.05 - 1.0
        w_t = 1.0 - phase_t * phase_t
        ox = px.copy()
        oy = py.copy()
        oz = pz.copy()
        fx = 0.65 * w_t + 0.15 * py
        fy = -9.81
        fz = 2.4 + 1.1 * w_t + 0.25 * (px - 0.5)
        vx = np.where(free_mask, vx + fx * dt, vx)
        vy = np.where(free_mask, vy + fy * dt, vy)
        vz = np.where(free_mask, vz + fz * dt, vz)
        px = np.where(free_mask, px + vx * dt, px)
        py = np.where(free_mask, py + vy * dt, py)
        pz = np.where(free_mask, pz + vz * dt, pz)

        nx, ny, nz = solve_color(px, py, pz, red_mask)
        px, py, pz = solve_color(nx, ny, nz, black_mask)

        cdx = px - sx
        cdy = py - sy
        cdz = pz - sz
        d2 = cdx * cdx + cdy * cdy + cdz * cdz
        hit = free_mask & (d2 < sr2) & (d2 > 0.000000000001)
        safe_d2 = np.where(hit, d2, 1.0)
        scale = sr / np.sqrt(safe_d2)
        px = np.where(hit, sx + cdx * scale, px)
        py = np.where(hit, sy + cdy * scale, py)
        pz = np.where(hit, sz + cdz * scale, pz)

        vx = np.where(free_mask, (px - ox) * inv_dt_damp, vx)
        vy = np.where(free_mask, (py - oy) * inv_dt_damp, vy)
        vz = np.where(free_mask, (pz - oz) * inv_dt_damp, vz)

    idx = np.arange(N_VERTS, dtype=np.int64)
    w = 1.0 + (idx % 7).astype(np.float64) * 0.125
    total = float(np.sum((px.ravel() * 1.1 + py.ravel() * 1.3 + pz.ravel() * 1.7) * w))
    return int(total * 1000.0)


def run_pure_python() -> int:
    spacing = 0.05
    diag_rest = spacing * math.sqrt(2.0)
    bend_rest = spacing * 2.0
    dt = 0.004
    inv_dt_damp = (1.0 / dt) * 0.996
    alpha_struct = 0.000001 / (dt * dt)
    alpha_shear = 0.000004 / (dt * dt)
    alpha_bend = 0.000016 / (dt * dt)
    sx, sy, sz, sr = 0.0, 0.75, 0.45, 0.55
    sr2 = sr * sr

    px = [0.0] * N_VERTS
    py = [0.0] * N_VERTS
    pz = [0.0] * N_VERTS
    nx = [0.0] * N_VERTS
    ny = [0.0] * N_VERTS
    nz = [0.0] * N_VERTS
    ox = [0.0] * N_VERTS
    oy = [0.0] * N_VERTS
    oz = [0.0] * N_VERTS
    vx = [0.0] * N_VERTS
    vy = [0.0] * N_VERTS
    vz = [0.0] * N_VERTS
    inv_m = [1.0] * N_VERTS

    for row in range(GRID_N):
        for col in range(GRID_N):
            i = row * GRID_N + col
            x0 = (col - 31.5) * spacing
            y0 = 2.0 - row * spacing
            px[i] = nx[i] = ox[i] = x0
            py[i] = ny[i] = oy[i] = y0
            if row == 0 and (col == 0 or col == GRID_N - 1):
                inv_m[i] = 0.0

    def solve_color(src_x, src_y, src_z, dst_x, dst_y, dst_z, parity):
        for i in range(N_VERTS):
            x, y, z = src_x[i], src_y[i], src_z[i]
            wa = inv_m[i]
            r = i // GRID_N
            c = i % GRID_N
            if wa > 0.0 and ((r + c) & 1) == parity:
                sdx = sdy = sdz = cnt = 0.0
                pairs = []
                if c > 0: pairs.append((i - 1, spacing, alpha_struct))
                if c < 63: pairs.append((i + 1, spacing, alpha_struct))
                if r > 0: pairs.append((i - 64, spacing, alpha_struct))
                if r < 63: pairs.append((i + 64, spacing, alpha_struct))
                if r > 0 and c > 0: pairs.append((i - 65, diag_rest, alpha_shear))
                if r > 0 and c < 63: pairs.append((i - 63, diag_rest, alpha_shear))
                if r < 63 and c > 0: pairs.append((i + 63, diag_rest, alpha_shear))
                if r < 63 and c < 63: pairs.append((i + 65, diag_rest, alpha_shear))
                if c > 1: pairs.append((i - 2, bend_rest, alpha_bend))
                if c < 62: pairs.append((i + 2, bend_rest, alpha_bend))
                if r > 1: pairs.append((i - 128, bend_rest, alpha_bend))
                if r < 62: pairs.append((i + 128, bend_rest, alpha_bend))
                for j, rest, alpha in pairs:
                    dx = x - src_x[j]
                    dy = y - src_y[j]
                    dz = z - src_z[j]
                    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                    if dist > 0.000000001:
                        ca = wa * (-(dist - rest) / (wa + inv_m[j] + alpha)) / dist
                        sdx += ca * dx
                        sdy += ca * dy
                        sdz += ca * dz
                        cnt += 1.0
                if cnt > 0.0:
                    inv_cnt = 1.0 / cnt
                    x += sdx * inv_cnt
                    y += sdy * inv_cnt
                    z += sdz * inv_cnt
            dst_x[i], dst_y[i], dst_z[i] = x, y, z

    for step in range(N_SUBSTEPS):
        phase_t = (step % 40) * 0.05 - 1.0
        w_t = 1.0 - phase_t * phase_t
        for i in range(N_VERTS):
            cx, cy, cz = px[i], py[i], pz[i]
            ox[i], oy[i], oz[i] = cx, cy, cz
            if inv_m[i] > 0.0:
                vx[i] += (0.65 * w_t + 0.15 * cy) * dt
                vy[i] += -9.81 * dt
                vz[i] += (2.4 + 1.1 * w_t + 0.25 * (cx - 0.5)) * dt
                px[i] = cx + vx[i] * dt
                py[i] = cy + vy[i] * dt
                pz[i] = cz + vz[i] * dt
        solve_color(px, py, pz, nx, ny, nz, 0)
        solve_color(nx, ny, nz, px, py, pz, 1)
        for i in range(N_VERTS):
            if inv_m[i] > 0.0:
                x, y, z = px[i], py[i], pz[i]
                cdx, cdy, cdz = x - sx, y - sy, z - sz
                d2 = cdx * cdx + cdy * cdy + cdz * cdz
                if d2 < sr2 and d2 > 0.000000000001:
                    scale = sr / math.sqrt(d2)
                    x, y, z = sx + cdx * scale, sy + cdy * scale, sz + cdz * scale
                    px[i], py[i], pz[i] = x, y, z
                vx[i] = (x - ox[i]) * inv_dt_damp
                vy[i] = (y - oy[i]) * inv_dt_damp
                vz[i] = (z - oz[i]) * inv_dt_damp

    total = 0.0
    for i in range(N_VERTS):
        w = 1.0 + (i % 7) * 0.125
        total += (px[i] * 1.1 + py[i] * 1.3 + pz[i] * 1.7) * w
    return int(total * 1000.0)


def main() -> None:
    if HAS_NUMPY:
        print(run_numpy())
    else:
        print(run_pure_python())


if __name__ == "__main__":
    main()
