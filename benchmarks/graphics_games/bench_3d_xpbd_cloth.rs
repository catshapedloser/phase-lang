const GRID_N: usize = 64;
const N_VERTS: usize = GRID_N * GRID_N;
const N_SUBSTEPS: usize = 120;

#[inline(always)]
fn accum_constraint(
    x: f64, y: f64, z: f64, wa: f64,
    px: &[f64], py: &[f64], pz: &[f64], inv_m: &[f64],
    j: usize, rest: f64, alpha: f64,
    sdx: &mut f64, sdy: &mut f64, sdz: &mut f64, cnt: &mut f64,
) {
    let dx = x - px[j];
    let dy = y - py[j];
    let dz = z - pz[j];
    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
    if dist > 0.000000001 {
        let ca = wa * (-(dist - rest) / (wa + inv_m[j] + alpha)) / dist;
        *sdx += ca * dx;
        *sdy += ca * dy;
        *sdz += ca * dz;
        *cnt += 1.0;
    }
}

fn xpbd_predict(
    px: &mut [f64], py: &mut [f64], pz: &mut [f64],
    ox: &mut [f64], oy: &mut [f64], oz: &mut [f64],
    vx: &mut [f64], vy: &mut [f64], vz: &mut [f64],
    inv_m: &[f64],
    dt: f64,
    w_t: f64,
) {
    for i in 0..N_VERTS {
        let cur_x = px[i];
        let cur_y = py[i];
        let cur_z = pz[i];
        ox[i] = cur_x;
        oy[i] = cur_y;
        oz[i] = cur_z;
        if inv_m[i] > 0.0 {
            let fx = 0.65 * w_t + 0.15 * cur_y;
            let fy = -9.81;
            let fz = 2.4 + 1.1 * w_t + 0.25 * (cur_x - 0.5);
            let nvx = vx[i] + fx * dt;
            let nvy = vy[i] + fy * dt;
            let nvz = vz[i] + fz * dt;
            vx[i] = nvx;
            vy[i] = nvy;
            vz[i] = nvz;
            px[i] = cur_x + nvx * dt;
            py[i] = cur_y + nvy * dt;
            pz[i] = cur_z + nvz * dt;
        }
    }
}

fn solve_checkerboard_red(
    px: &[f64], py: &[f64], pz: &[f64],
    nx: &mut [f64], ny: &mut [f64], nz: &mut [f64],
    inv_m: &[f64],
    spacing: f64, diag_rest: f64, bend_rest: f64,
    alpha_struct: f64, alpha_shear: f64, alpha_bend: f64,
) {
    for i in 0..N_VERTS {
        let mut x = px[i];
        let mut y = py[i];
        let mut z = pz[i];
        let wa = inv_m[i];
        let r = i / GRID_N;
        let c = i % GRID_N;
        if wa > 0.0 && ((r + c) % 2) == 0 {
            let (mut sdx, mut sdy, mut sdz, mut cnt) = (0.0, 0.0, 0.0, 0.0);
            if c > 0 { accum_constraint(x, y, z, wa, px, py, pz, inv_m, i - 1, spacing, alpha_struct, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
            if c < 63 { accum_constraint(x, y, z, wa, px, py, pz, inv_m, i + 1, spacing, alpha_struct, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
            if r > 0 { accum_constraint(x, y, z, wa, px, py, pz, inv_m, i - 64, spacing, alpha_struct, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
            if r < 63 { accum_constraint(x, y, z, wa, px, py, pz, inv_m, i + 64, spacing, alpha_struct, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
            if r > 0 && c > 0 { accum_constraint(x, y, z, wa, px, py, pz, inv_m, i - 65, diag_rest, alpha_shear, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
            if r > 0 && c < 63 { accum_constraint(x, y, z, wa, px, py, pz, inv_m, i - 63, diag_rest, alpha_shear, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
            if r < 63 && c > 0 { accum_constraint(x, y, z, wa, px, py, pz, inv_m, i + 63, diag_rest, alpha_shear, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
            if r < 63 && c < 63 { accum_constraint(x, y, z, wa, px, py, pz, inv_m, i + 65, diag_rest, alpha_shear, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
            if c > 1 { accum_constraint(x, y, z, wa, px, py, pz, inv_m, i - 2, bend_rest, alpha_bend, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
            if c < 62 { accum_constraint(x, y, z, wa, px, py, pz, inv_m, i + 2, bend_rest, alpha_bend, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
            if r > 1 { accum_constraint(x, y, z, wa, px, py, pz, inv_m, i - 128, bend_rest, alpha_bend, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
            if r < 62 { accum_constraint(x, y, z, wa, px, py, pz, inv_m, i + 128, bend_rest, alpha_bend, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
            if cnt > 0.0 {
                let inv_cnt = 1.0 / cnt;
                x += sdx * inv_cnt;
                y += sdy * inv_cnt;
                z += sdz * inv_cnt;
            }
        }
        nx[i] = x;
        ny[i] = y;
        nz[i] = z;
    }
}

fn solve_checkerboard_black_and_collide(
    nx: &[f64], ny: &[f64], nz: &[f64],
    px: &mut [f64], py: &mut [f64], pz: &mut [f64],
    ox: &[f64], oy: &[f64], oz: &[f64],
    vx: &mut [f64], vy: &mut [f64], vz: &mut [f64],
    inv_m: &[f64],
    spacing: f64, diag_rest: f64, bend_rest: f64,
    alpha_struct: f64, alpha_shear: f64, alpha_bend: f64,
    sx: f64, sy: f64, sz: f64, sr: f64, sr2: f64,
    inv_dt_damp: f64,
) {
    for i in 0..N_VERTS {
        let mut x = nx[i];
        let mut y = ny[i];
        let mut z = nz[i];
        let wa = inv_m[i];
        let r = i / GRID_N;
        let c = i % GRID_N;
        if wa > 0.0 {
            if ((r + c) % 2) == 1 {
                let (mut sdx, mut sdy, mut sdz, mut cnt) = (0.0, 0.0, 0.0, 0.0);
                if c > 0 { accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i - 1, spacing, alpha_struct, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
                if c < 63 { accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i + 1, spacing, alpha_struct, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
                if r > 0 { accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i - 64, spacing, alpha_struct, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
                if r < 63 { accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i + 64, spacing, alpha_struct, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
                if r > 0 && c > 0 { accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i - 65, diag_rest, alpha_shear, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
                if r > 0 && c < 63 { accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i - 63, diag_rest, alpha_shear, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
                if r < 63 && c > 0 { accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i + 63, diag_rest, alpha_shear, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
                if r < 63 && c < 63 { accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i + 65, diag_rest, alpha_shear, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
                if c > 1 { accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i - 2, bend_rest, alpha_bend, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
                if c < 62 { accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i + 2, bend_rest, alpha_bend, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
                if r > 1 { accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i - 128, bend_rest, alpha_bend, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
                if r < 62 { accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i + 128, bend_rest, alpha_bend, &mut sdx, &mut sdy, &mut sdz, &mut cnt); }
                if cnt > 0.0 {
                    let inv_cnt = 1.0 / cnt;
                    x += sdx * inv_cnt;
                    y += sdy * inv_cnt;
                    z += sdz * inv_cnt;
                }
            }
            let cdx = x - sx;
            let cdy = y - sy;
            let cdz = z - sz;
            let d2 = cdx * cdx + cdy * cdy + cdz * cdz;
            if d2 < sr2 && d2 > 0.000000000001 {
                let scale = sr / d2.sqrt();
                x = sx + cdx * scale;
                y = sy + cdy * scale;
                z = sz + cdz * scale;
            }
            vx[i] = (x - ox[i]) * inv_dt_damp;
            vy[i] = (y - oy[i]) * inv_dt_damp;
            vz[i] = (z - oz[i]) * inv_dt_damp;
        }
        px[i] = x;
        py[i] = y;
        pz[i] = z;
    }
}

fn main() {
    let spacing = 0.05_f64;
    let diag_rest = spacing * 2.0_f64.sqrt();
    let bend_rest = spacing * 2.0;
    let dt = 0.004_f64;
    let inv_dt_damp = (1.0 / dt) * 0.996;
    let alpha_struct = 0.000001 / (dt * dt);
    let alpha_shear = 0.000004 / (dt * dt);
    let alpha_bend = 0.000016 / (dt * dt);
    let (sx, sy, sz, sr) = (0.0_f64, 0.75_f64, 0.45_f64, 0.55_f64);
    let sr2 = sr * sr;

    let mut px = vec![0.0_f64; N_VERTS];
    let mut py = vec![0.0_f64; N_VERTS];
    let mut pz = vec![0.0_f64; N_VERTS];
    let mut nx = vec![0.0_f64; N_VERTS];
    let mut ny = vec![0.0_f64; N_VERTS];
    let mut nz = vec![0.0_f64; N_VERTS];
    let mut ox = vec![0.0_f64; N_VERTS];
    let mut oy = vec![0.0_f64; N_VERTS];
    let mut oz = vec![0.0_f64; N_VERTS];
    let mut vx = vec![0.0_f64; N_VERTS];
    let mut vy = vec![0.0_f64; N_VERTS];
    let mut vz = vec![0.0_f64; N_VERTS];
    let mut inv_m = vec![1.0_f64; N_VERTS];

    for row in 0..GRID_N {
        for col in 0..GRID_N {
            let i = row * GRID_N + col;
            let x0 = (col as f64 - 31.5) * spacing;
            let y0 = 2.0 - (row as f64) * spacing;
            px[i] = x0; nx[i] = x0; ox[i] = x0;
            py[i] = y0; ny[i] = y0; oy[i] = y0;
            if row == 0 && (col == 0 || col == GRID_N - 1) {
                inv_m[i] = 0.0;
            }
        }
    }

    for step in 0..N_SUBSTEPS {
        let phase_t = ((step % 40) as f64) * 0.05 - 1.0;
        let w_t = 1.0 - phase_t * phase_t;
        xpbd_predict(&mut px, &mut py, &mut pz, &mut ox, &mut oy, &mut oz, &mut vx, &mut vy, &mut vz, &inv_m, dt, w_t);
        solve_checkerboard_red(&px, &py, &pz, &mut nx, &mut ny, &mut nz, &inv_m, spacing, diag_rest, bend_rest, alpha_struct, alpha_shear, alpha_bend);
        solve_checkerboard_black_and_collide(&nx, &ny, &nz, &mut px, &mut py, &mut pz, &ox, &oy, &oz, &mut vx, &mut vy, &mut vz, &inv_m, spacing, diag_rest, bend_rest, alpha_struct, alpha_shear, alpha_bend, sx, sy, sz, sr, sr2, inv_dt_damp);
    }

    let mut sum = 0.0_f64;
    for i in 0..N_VERTS {
        let w = 1.0 + ((i % 7) as f64) * 0.125;
        sum += (px[i] * 1.1 + py[i] * 1.3 + pz[i] * 1.7) * w;
    }
    println!("{}", (sum * 1000.0) as i64);
}
