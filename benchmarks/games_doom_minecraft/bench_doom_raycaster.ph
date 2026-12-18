// DOOM-style 1280x720 3D DDA Raycaster (60 frames, rotating camera)
// 2-stage zero-GC renderer using Phase `region` arena allocation:
//   Stage 1: DDA raycast per screen column (0..1280)
//   Stage 2: Row-major 32-bit RGB framebuffer rasterization (1280x720, SIMD auto-vectorizable)

fn fast_sin(x: f64) -> f64 {
    let two_pi: f64 = 6.283185307179586;
    let pi: f64 = 3.141592653589793;
    let k: i64 = (x / two_pi) as i64;
    let mut r: f64 = x - (k as f64) * two_pi;
    if r > pi {
        r = r - two_pi;
    } else if r < -pi {
        r = r + two_pi;
    }
    let r2: f64 = r * r;
    return r * (1.0 - r2 * (0.16666666666666666 - r2 * (0.008333333333333333 - r2 * 0.0001984126984126984)));
}

fn fast_cos(x: f64) -> f64 {
    return fast_sin(x + 1.5707963267948966);
}

fn map_wall(mx: i64, my: i64) -> i64 {
    if mx <= 0 || my <= 0 || mx >= 23 || my >= 23 {
        return 1;
    }
    if (mx == 6 || mx == 17) && (my >= 4 && my <= 19) && (my != 11 && my != 12) {
        return 2;
    }
    if (my == 6 || my == 17) && (mx >= 9 && mx <= 14) && (mx != 11) {
        return 3;
    }
    if (mx % 5 == 0) && (my % 5 == 0) {
        return 4;
    }
    return 0;
}

fn main() -> i32 {
    let width: usize = 1280;
    let height: usize = 720;
    let total_px: usize = width * height;
    let frames: usize = 60;
    region r {
        let mut draw_starts: &mut [i64] = alloc<i64>(width) in r;
        let mut draw_ends: &mut [i64] = alloc<i64>(width) in r;
        let mut wall_colors: &mut [u32] = alloc<u32>(width) in r;
        let mut fb: &mut [u32] = alloc<u32>(total_px) in r;
        let mut total_chk: i64 = 0;

        let mut f: usize = 0;
        while f < frames {
            let angle: f64 = (f as f64) * 0.052;
            let dir_x: f64 = fast_cos(angle);
            let dir_y: f64 = fast_sin(angle);
            let plane_x: f64 = -dir_y * 0.66;
            let plane_y: f64 = dir_x * 0.66;
            let pos_x: f64 = 11.5;
            let pos_y: f64 = 11.5;

            // Stage 1: DDA raycast across all 1280 columns
            let mut col: usize = 0;
            while col < width {
                let cam_x: f64 = 2.0 * (col as f64) / (width as f64) - 1.0;
                let ray_x: f64 = dir_x + plane_x * cam_x;
                let ray_y: f64 = dir_y + plane_y * cam_x;

                let mut map_x: i64 = 11;
                let mut map_y: i64 = 11;

                let abs_rx: f64 = if ray_x < 0.0 { -ray_x } else { ray_x };
                let abs_ry: f64 = if ray_y < 0.0 { -ray_y } else { ray_y };
                let delta_x: f64 = if abs_rx < 1e-9 { 1e9 } else { 1.0 / abs_rx };
                let delta_y: f64 = if abs_ry < 1e-9 { 1e9 } else { 1.0 / abs_ry };

                let mut step_x: i64 = 1;
                let mut side_x: f64 = ((map_x as f64) + 1.0 - pos_x) * delta_x;
                if ray_x < 0.0 {
                    step_x = -1;
                    side_x = (pos_x - (map_x as f64)) * delta_x;
                }

                let mut step_y: i64 = 1;
                let mut side_y: f64 = ((map_y as f64) + 1.0 - pos_y) * delta_y;
                if ray_y < 0.0 {
                    step_y = -1;
                    side_y = (pos_y - (map_y as f64)) * delta_y;
                }

                let mut hit: i64 = 0;
                let mut side: i64 = 0;
                let mut steps: i64 = 0;
                while hit == 0 && steps < 64 {
                    if side_x < side_y {
                        side_x = side_x + delta_x;
                        map_x = map_x + step_x;
                        side = 0;
                    } else {
                        side_y = side_y + delta_y;
                        map_y = map_y + step_y;
                        side = 1;
                    }
                    hit = map_wall(map_x, map_y);
                    steps = steps + 1;
                }

                let mut perp: f64 = if side == 0 { side_x - delta_x } else { side_y - delta_y };
                if perp < 0.05 {
                    perp = 0.05;
                }

                let line_h: i64 = ((height as f64) / perp) as i64;
                let mut ds: i64 = -(line_h / 2) + (height as i64) / 2;
                if ds < 0 {
                    ds = 0;
                }
                let mut de: i64 = (line_h / 2) + (height as i64) / 2;
                if de >= (height as i64) {
                    de = (height as i64) - 1;
                }

                let mut r_c: i64 = 180;
                let mut g_c: i64 = 50;
                let mut b_c: i64 = 45;
                if hit == 2 {
                    r_c = 50;
                    g_c = 160;
                    b_c = 80;
                } else if hit == 3 {
                    r_c = 60;
                    g_c = 100;
                    b_c = 200;
                } else if hit == 4 {
                    r_c = 210;
                    g_c = 175;
                    b_c = 60;
                }
                if side == 1 {
                    r_c = r_c / 2;
                    g_c = g_c / 2;
                    b_c = b_c / 2;
                }

                draw_starts[col] = ds;
                draw_ends[col] = de;
                wall_colors[col] = ((r_c * 65536) + (g_c * 256) + b_c) as u32;
                col = col + 1;
            }

            // Stage 2: Row-major 32-bit framebuffer rasterization (SIMD auto-vectorizable)
            let mut y: usize = 0;
            while y < height {
                let yi: i64 = y as i64;
                let fv: i64 = 30 + ((yi - 360) / 8);
                let floor_col: u32 = ((fv * 65536) + ((fv - 4) * 256) + (fv - 8)) as u32;
                let row_off: usize = y * width;
                let mut c: usize = 0;
                while c < width {
                    let ds: i64 = draw_starts[c];
                    let de: i64 = draw_ends[c];
                    let px_col: u32 = if yi < ds {
                        1580072 as u32
                    } else if yi <= de {
                        wall_colors[c]
                    } else {
                        floor_col
                    };
                    fb[row_off + c] = px_col;
                    c = c + 1;
                }
                y = y + 1;
            }

            // Sample strided pixel checksum for this frame
            let mut p: usize = 0;
            while p < total_px {
                total_chk = total_chk + ((fb[p] as i64) & 255);
                p = p + 997;
            }
            f = f + 1;
        }
        print_i64(total_chk);
    }
    return 0;
}
