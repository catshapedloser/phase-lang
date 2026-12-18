fn fast_sin(x: f64) -> f64 {
    let two_pi: f64 = 6.283185307179586;
    let pi: f64 = 3.141592653589793;
    let k: i64 = (x / two_pi) as i64;
    let mut r: f64 = x - (k as f64) * two_pi;
    if r > pi { r -= two_pi; } else if r < -pi { r += two_pi; }
    let r2 = r * r;
    r * (1.0 - r2 * (0.16666666666666666 - r2 * (0.008333333333333333 - r2 * 0.0001984126984126984)))
}

fn fast_cos(x: f64) -> f64 {
    fast_sin(x + 1.5707963267948966)
}

fn map_wall(mx: i64, my: i64) -> i64 {
    if mx <= 0 || my <= 0 || mx >= 23 || my >= 23 { return 1; }
    if (mx == 6 || mx == 17) && (my >= 4 && my <= 19) && (my != 11 && my != 12) { return 2; }
    if (my == 6 || my == 17) && (mx >= 9 && mx <= 14) && (mx != 11) { return 3; }
    if (mx % 5 == 0) && (my % 5 == 0) { return 4; }
    0
}

fn main() {
    let width: usize = 1280;
    let height: usize = 720;
    let total_px: usize = width * height;
    let frames: usize = 60;
    let mut draw_starts = vec![0i64; width];
    let mut draw_ends = vec![0i64; width];
    let mut wall_colors = vec![0u32; width];
    let mut fb = vec![0u32; total_px];
    let mut total_chk: i64 = 0;

    for f in 0..frames {
        let angle = (f as f64) * 0.052;
        let dir_x = fast_cos(angle);
        let dir_y = fast_sin(angle);
        let plane_x = -dir_y * 0.66;
        let plane_y = dir_x * 0.66;
        let pos_x = 11.5;
        let pos_y = 11.5;

        for col in 0..width {
            let cam_x = 2.0 * (col as f64) / (width as f64) - 1.0;
            let ray_x = dir_x + plane_x * cam_x;
            let ray_y = dir_y + plane_y * cam_x;
            let mut map_x: i64 = 11;
            let mut map_y: i64 = 11;

            let abs_rx = if ray_x < 0.0 { -ray_x } else { ray_x };
            let abs_ry = if ray_y < 0.0 { -ray_y } else { ray_y };
            let delta_x = if abs_rx < 1e-9 { 1e9 } else { 1.0 / abs_rx };
            let delta_y = if abs_ry < 1e-9 { 1e9 } else { 1.0 / abs_ry };

            let mut step_x: i64 = 1;
            let mut side_x = ((map_x as f64) + 1.0 - pos_x) * delta_x;
            if ray_x < 0.0 { step_x = -1; side_x = (pos_x - (map_x as f64)) * delta_x; }

            let mut step_y: i64 = 1;
            let mut side_y = ((map_y as f64) + 1.0 - pos_y) * delta_y;
            if ray_y < 0.0 { step_y = -1; side_y = (pos_y - (map_y as f64)) * delta_y; }

            let mut hit: i64 = 0;
            let mut side: i64 = 0;
            let mut steps: i64 = 0;
            while hit == 0 && steps < 64 {
                if side_x < side_y { side_x += delta_x; map_x += step_x; side = 0; }
                else { side_y += delta_y; map_y += step_y; side = 1; }
                hit = map_wall(map_x, map_y);
                steps += 1;
            }

            let mut perp = if side == 0 { side_x - delta_x } else { side_y - delta_y };
            if perp < 0.05 { perp = 0.05; }
            let line_h = ((height as f64) / perp) as i64;
            let mut ds = -(line_h / 2) + (height as i64) / 2;
            if ds < 0 { ds = 0; }
            let mut de = (line_h / 2) + (height as i64) / 2;
            if de >= height as i64 { de = (height as i64) - 1; }

            let (mut r_c, mut g_c, mut b_c) = (180i64, 50i64, 45i64);
            if hit == 2 { r_c = 50; g_c = 160; b_c = 80; }
            else if hit == 3 { r_c = 60; g_c = 100; b_c = 200; }
            else if hit == 4 { r_c = 210; g_c = 175; b_c = 60; }
            if side == 1 { r_c /= 2; g_c /= 2; b_c /= 2; }

            draw_starts[col] = ds;
            draw_ends[col] = de;
            wall_colors[col] = ((r_c * 65536) + (g_c * 256) + b_c) as u32;
        }

        for y in 0..height {
            let yi = y as i64;
            let fv = 30 + ((yi - 360) / 8);
            let floor_col = ((fv * 65536) + ((fv - 4) * 256) + (fv - 8)) as u32;
            let row = &mut fb[y * width..(y + 1) * width];
            for col in 0..width {
                if yi < draw_starts[col] { row[col] = 1580072; }
                else if yi <= draw_ends[col] { row[col] = wall_colors[col]; }
                else { row[col] = floor_col; }
            }
        }

        let mut p = 0usize;
        while p < total_px {
            total_chk += (fb[p] & 255) as i64;
            p += 997;
        }
    }
    println!("{}", total_chk);
}
