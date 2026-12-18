const N_ENTITIES: usize = 8192;
const GRID_DIM: usize = 32;
const N_CELLS: usize = 1024;
const N_TICKS: usize = 60;

fn build_grid(
    px: &[f64],
    py: &[f64],
    cell_count: &mut [usize],
    cell_offset: &mut [usize],
    cell_cursor: &mut [usize],
    entity_cell: &mut [usize],
    sorted_ids: &mut [usize],
) {
    for c in 0..N_CELLS {
        cell_count[c] = 0;
    }

    for i in 0..N_ENTITIES {
        let mut cx_i = (px[i] * 0.03125) as i64;
        if cx_i < 0 { cx_i = 0; }
        if cx_i > 31 { cx_i = 31; }
        let mut cy_i = (py[i] * 0.03125) as i64;
        if cy_i < 0 { cy_i = 0; }
        if cy_i > 31 { cy_i = 31; }
        let cid = (cy_i * 32 + cx_i) as usize;
        entity_cell[i] = cid;
        cell_count[cid] += 1;
    }

    let mut acc: usize = 0;
    for c in 0..N_CELLS {
        cell_offset[c] = acc;
        cell_cursor[c] = acc;
        acc += cell_count[c];
    }
    cell_offset[N_CELLS] = acc;

    for i in 0..N_ENTITIES {
        let cid = entity_cell[i];
        let dst = cell_cursor[cid];
        cell_cursor[cid] = dst + 1;
        sorted_ids[dst] = i;
    }
}

fn boids_step(
    px: &[f64],
    py: &[f64],
    vx: &[f64],
    vy: &[f64],
    nx: &mut [f64],
    ny: &mut [f64],
    nvx: &mut [f64],
    nvy: &mut [f64],
    cell_offset: &[usize],
    sorted_ids: &[usize],
) {
    let dt = 1.0_f64 / 60.0_f64;
    let r_sep2 = 144.0_f64;
    let r_perc2 = 1024.0_f64;
    let max_speed = 140.0_f64;
    let min_speed = 20.0_f64;
    let max_speed2 = 19600.0_f64;
    let min_speed2 = 400.0_f64;

    for i in 0..N_ENTITIES {
        let x = px[i];
        let y = py[i];
        let vx_i = vx[i];
        let vy_i = vy[i];

        let mut cx_i = (x * 0.03125) as i64;
        if cx_i < 0 { cx_i = 0; }
        if cx_i > 31 { cx_i = 31; }
        let mut cy_i = (y * 0.03125) as i64;
        if cy_i < 0 { cy_i = 0; }
        if cy_i > 31 { cy_i = 31; }

        let mut sep_x = 0.0_f64;
        let mut sep_y = 0.0_f64;
        let mut sep_cnt = 0.0_f64;
        let mut ali_x = 0.0_f64;
        let mut ali_y = 0.0_f64;
        let mut coh_x = 0.0_f64;
        let mut coh_y = 0.0_f64;
        let mut cnt = 0.0_f64;

        for dy_c in 0..3_i64 {
            let ny_c = ((cy_i + dy_c + 31) % 32) as usize;
            let row_off = ny_c * GRID_DIM;
            for dx_c in 0..3_i64 {
                let nx_c = ((cx_i + dx_c + 31) % 32) as usize;
                let nc = row_off + nx_c;
                let start = cell_offset[nc];
                let end = cell_offset[nc + 1];
                for k in start..end {
                    let j = sorted_ids[k];
                    if j != i {
                        let mut dx = px[j] - x;
                        let mut dy = py[j] - y;
                        if dx > 512.0 {
                            dx -= 1024.0;
                        } else if dx < -512.0 {
                            dx += 1024.0;
                        }
                        if dy > 512.0 {
                            dy -= 1024.0;
                        } else if dy < -512.0 {
                            dy += 1024.0;
                        }
                        let d2 = dx * dx + dy * dy;
                        if d2 < r_perc2 && d2 > 0.0001 {
                            if d2 < r_sep2 {
                                let inv_d2 = 1.0 / d2;
                                sep_x -= dx * inv_d2;
                                sep_y -= dy * inv_d2;
                                sep_cnt += 1.0;
                            }
                            ali_x += vx[j];
                            ali_y += vy[j];
                            coh_x += dx;
                            coh_y += dy;
                            cnt += 1.0;
                        }
                    }
                }
            }
        }

        let mut fx = 0.0_f64;
        let mut fy = 0.0_f64;
        if sep_cnt > 0.0 {
            let inv_s = 1.0 / sep_cnt;
            fx += sep_x * inv_s * 48.0;
            fy += sep_y * inv_s * 48.0;
        }
        if cnt > 0.0 {
            let inv_c = 1.0 / cnt;
            fx += (ali_x * inv_c - vx_i) * 0.85;
            fy += (ali_y * inv_c - vy_i) * 0.85;
            fx += coh_x * inv_c * 0.45;
            fy += coh_y * inv_c * 0.45;
        }

        let mut nvx_i = vx_i + fx * dt;
        let mut nvy_i = vy_i + fy * dt;
        let sp2 = nvx_i * nvx_i + nvy_i * nvy_i;
        if sp2 > max_speed2 {
            let scale = max_speed / sp2.sqrt();
            nvx_i *= scale;
            nvy_i *= scale;
        } else if sp2 < min_speed2 && sp2 > 0.000001 {
            let scale = min_speed / sp2.sqrt();
            nvx_i *= scale;
            nvy_i *= scale;
        }

        let mut nx_i = x + nvx_i * dt;
        let mut ny_i = y + nvy_i * dt;
        if nx_i >= 1024.0 {
            nx_i -= 1024.0;
        } else if nx_i < 0.0 {
            nx_i += 1024.0;
        }
        if ny_i >= 1024.0 {
            ny_i -= 1024.0;
        } else if ny_i < 0.0 {
            ny_i += 1024.0;
        }

        nx[i] = nx_i;
        ny[i] = ny_i;
        nvx[i] = nvx_i;
        nvy[i] = nvy_i;
    }
}

fn main() {
    let mut px = vec![0.0_f64; N_ENTITIES];
    let mut py = vec![0.0_f64; N_ENTITIES];
    let mut vx = vec![0.0_f64; N_ENTITIES];
    let mut vy = vec![0.0_f64; N_ENTITIES];
    let mut nx = vec![0.0_f64; N_ENTITIES];
    let mut ny = vec![0.0_f64; N_ENTITIES];
    let mut nvx = vec![0.0_f64; N_ENTITIES];
    let mut nvy = vec![0.0_f64; N_ENTITIES];

    let mut cell_count = vec![0_usize; N_CELLS];
    let mut cell_offset = vec![0_usize; N_CELLS + 1];
    let mut cell_cursor = vec![0_usize; N_CELLS];
    let mut entity_cell = vec![0_usize; N_ENTITIES];
    let mut sorted_ids = vec![0_usize; N_ENTITIES];

    let mut s: i64 = 305419896;
    for i in 0..N_ENTITIES {
        s = (s * 1664525 + 1013904223) % 4294967296;
        let x0 = (s % 1024000) as f64 * 0.001;
        s = (s * 1664525 + 1013904223) % 4294967296;
        let y0 = (s % 1024000) as f64 * 0.001;
        s = (s * 1664525 + 1013904223) % 4294967296;
        let vx0 = (s % 200000) as f64 * 0.001 - 100.0;
        s = (s * 1664525 + 1013904223) % 4294967296;
        let vy0 = (s % 200000) as f64 * 0.001 - 100.0;
        px[i] = x0; py[i] = y0; vx[i] = vx0; vy[i] = vy0;
        nx[i] = x0; ny[i] = y0; nvx[i] = vx0; nvy[i] = vy0;
    }

    for step in 0..N_TICKS {
        if step % 2 == 0 {
            build_grid(&px, &py, &mut cell_count, &mut cell_offset, &mut cell_cursor, &mut entity_cell, &mut sorted_ids);
            boids_step(&px, &py, &vx, &vy, &mut nx, &mut ny, &mut nvx, &mut nvy, &cell_offset, &sorted_ids);
        } else {
            build_grid(&nx, &ny, &mut cell_count, &mut cell_offset, &mut cell_cursor, &mut entity_cell, &mut sorted_ids);
            boids_step(&nx, &ny, &nvx, &nvy, &mut px, &mut py, &mut vx, &mut vy, &cell_offset, &sorted_ids);
        }
    }

    let mut sum = 0.0_f64;
    for i in 0..N_ENTITIES {
        let w = 1.0 + (i % 13) as f64 * 0.0625;
        sum += (px[i] * 0.13 + py[i] * 0.17 + vx[i] * 0.23 + vy[i] * 0.29) * w;
    }
    println!("{}", (sum * 100.0) as i64);
}
