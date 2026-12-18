import numpy as np

N_ENTITIES = 8192
GRID_DIM = 32
N_CELLS = 1024
N_TICKS = 60


def build_grid(px, py, cell_count, cell_offset, cell_cursor, entity_cell, sorted_ids):
    cx = np.clip((px * 0.03125).astype(np.int64), 0, 31)
    cy = np.clip((py * 0.03125).astype(np.int64), 0, 31)
    cid = cy * 32 + cx
    entity_cell[:] = cid
    counts = np.bincount(cid, minlength=N_CELLS)
    cell_count[:] = counts
    np.cumsum(counts, out=cell_offset[1:])
    cell_offset[0] = 0
    cell_cursor[:] = cell_offset[:-1]
    for i in range(N_ENTITIES):
        c = int(entity_cell[i])
        dst = int(cell_cursor[c])
        cell_cursor[c] = dst + 1
        sorted_ids[dst] = i


def boids_step(px, py, vx, vy, nx, ny, nvx, nvy, cell_offset, sorted_ids):
    dt = 1.0 / 60.0
    r_sep2 = 144.0
    r_perc2 = 1024.0
    max_speed = 140.0
    min_speed = 20.0
    max_speed2 = 19600.0
    min_speed2 = 400.0

    cx = np.clip((px * 0.03125).astype(np.int64), 0, 31)
    cy = np.clip((py * 0.03125).astype(np.int64), 0, 31)

    px_l = px.tolist()
    py_l = py.tolist()
    vx_l = vx.tolist()
    vy_l = vy.tolist()
    cx_l = cx.tolist()
    cy_l = cy.tolist()
    off_l = cell_offset.tolist()
    sid_l = sorted_ids.tolist()

    nx_l = [0.0] * N_ENTITIES
    ny_l = [0.0] * N_ENTITIES
    nvx_l = [0.0] * N_ENTITIES
    nvy_l = [0.0] * N_ENTITIES

    sqrt = np.sqrt
    for i in range(N_ENTITIES):
        x = px_l[i]
        y = py_l[i]
        vx_i = vx_l[i]
        vy_i = vy_l[i]
        cxi = cx_l[i]
        cyi = cy_l[i]

        sep_x = 0.0
        sep_y = 0.0
        sep_cnt = 0.0
        ali_x = 0.0
        ali_y = 0.0
        coh_x = 0.0
        coh_y = 0.0
        cnt = 0.0

        for dy_c in range(3):
            ny_c = (cyi + dy_c + 31) % 32
            row_off = ny_c * GRID_DIM
            for dx_c in range(3):
                nx_c = (cxi + dx_c + 31) % 32
                nc = row_off + nx_c
                start = off_l[nc]
                end = off_l[nc + 1]
                for k in range(start, end):
                    j = sid_l[k]
                    if j != i:
                        dx = px_l[j] - x
                        dy = py_l[j] - y
                        if dx > 512.0:
                            dx -= 1024.0
                        elif dx < -512.0:
                            dx += 1024.0
                        if dy > 512.0:
                            dy -= 1024.0
                        elif dy < -512.0:
                            dy += 1024.0
                        d2 = dx * dx + dy * dy
                        if d2 < r_perc2 and d2 > 0.0001:
                            if d2 < r_sep2:
                                inv_d2 = 1.0 / d2
                                sep_x -= dx * inv_d2
                                sep_y -= dy * inv_d2
                                sep_cnt += 1.0
                            ali_x += vx_l[j]
                            ali_y += vy_l[j]
                            coh_x += dx
                            coh_y += dy
                            cnt += 1.0

        fx = 0.0
        fy = 0.0
        if sep_cnt > 0.0:
            inv_s = 1.0 / sep_cnt
            fx += sep_x * inv_s * 48.0
            fy += sep_y * inv_s * 48.0
        if cnt > 0.0:
            inv_c = 1.0 / cnt
            fx += (ali_x * inv_c - vx_i) * 0.85
            fy += (ali_y * inv_c - vy_i) * 0.85
            fx += coh_x * inv_c * 0.45
            fy += coh_y * inv_c * 0.45

        nvx_i = vx_i + fx * dt
        nvy_i = vy_i + fy * dt
        sp2 = nvx_i * nvx_i + nvy_i * nvy_i
        if sp2 > max_speed2:
            scale = max_speed / float(sqrt(sp2))
            nvx_i *= scale
            nvy_i *= scale
        elif sp2 < min_speed2 and sp2 > 0.000001:
            scale = min_speed / float(sqrt(sp2))
            nvx_i *= scale
            nvy_i *= scale

        nx_i = x + nvx_i * dt
        ny_i = y + nvy_i * dt
        if nx_i >= 1024.0:
            nx_i -= 1024.0
        elif nx_i < 0.0:
            nx_i += 1024.0
        if ny_i >= 1024.0:
            ny_i -= 1024.0
        elif ny_i < 0.0:
            ny_i += 1024.0

        nx_l[i] = nx_i
        ny_l[i] = ny_i
        nvx_l[i] = nvx_i
        nvy_l[i] = nvy_i

    nx[:] = nx_l
    ny[:] = ny_l
    nvx[:] = nvx_l
    nvy[:] = nvy_l


def main():
    px = np.zeros(N_ENTITIES, dtype=np.float64)
    py = np.zeros(N_ENTITIES, dtype=np.float64)
    vx = np.zeros(N_ENTITIES, dtype=np.float64)
    vy = np.zeros(N_ENTITIES, dtype=np.float64)
    nx = np.zeros(N_ENTITIES, dtype=np.float64)
    ny = np.zeros(N_ENTITIES, dtype=np.float64)
    nvx = np.zeros(N_ENTITIES, dtype=np.float64)
    nvy = np.zeros(N_ENTITIES, dtype=np.float64)

    cell_count = np.zeros(N_CELLS, dtype=np.int64)
    cell_offset = np.zeros(N_CELLS + 1, dtype=np.int64)
    cell_cursor = np.zeros(N_CELLS, dtype=np.int64)
    entity_cell = np.zeros(N_ENTITIES, dtype=np.int64)
    sorted_ids = np.zeros(N_ENTITIES, dtype=np.int64)

    s = 305419896
    for i in range(N_ENTITIES):
        s = (s * 1664525 + 1013904223) % 4294967296
        x0 = (s % 1024000) * 0.001
        s = (s * 1664525 + 1013904223) % 4294967296
        y0 = (s % 1024000) * 0.001
        s = (s * 1664525 + 1013904223) % 4294967296
        vx0 = (s % 200000) * 0.001 - 100.0
        s = (s * 1664525 + 1013904223) % 4294967296
        vy0 = (s % 200000) * 0.001 - 100.0
        px[i] = nx[i] = x0
        py[i] = ny[i] = y0
        vx[i] = nvx[i] = vx0
        vy[i] = nvy[i] = vy0

    for step in range(N_TICKS):
        if step % 2 == 0:
            build_grid(px, py, cell_count, cell_offset, cell_cursor, entity_cell, sorted_ids)
            boids_step(px, py, vx, vy, nx, ny, nvx, nvy, cell_offset, sorted_ids)
        else:
            build_grid(nx, ny, cell_count, cell_offset, cell_cursor, entity_cell, sorted_ids)
            boids_step(nx, ny, nvx, nvy, px, py, vx, vy, cell_offset, sorted_ids)

    idx = np.arange(N_ENTITIES, dtype=np.int64)
    w = 1.0 + (idx % 13).astype(np.float64) * 0.0625
    total = float(np.sum((px * 0.13 + py * 0.17 + vx * 0.23 + vy * 0.29) * w))
    print(int(total * 100.0))


if __name__ == "__main__":
    main()
