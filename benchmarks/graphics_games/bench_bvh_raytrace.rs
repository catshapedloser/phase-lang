fn main() {
    let w: usize = 512;
    let h: usize = 512;
    let nrays: usize = w * h;
    let nboxes: usize = 128;

    let mut min_x = [0.0f32; 128];
    let mut min_y = [0.0f32; 128];
    let mut min_z = [0.0f32; 128];
    let mut max_x = [0.0f32; 128];
    let mut max_y = [0.0f32; 128];
    let mut max_z = [0.0f32; 128];
    let mut hit_depth = vec![0i64; nrays];

    for b in 0..nboxes {
        let bx = ((b & 7) as f32 - 3.5) * 2.2;
        let by = (((b >> 3) & 3) as f32 - 1.5) * 2.2;
        let bz = (((b >> 5) & 3) as f32) * 3.0 + 6.0;
        min_x[b] = bx - 0.75; min_y[b] = by - 0.75; min_z[b] = bz - 0.75;
        max_x[b] = bx + 0.75; max_y[b] = by + 0.75; max_z[b] = bz + 0.75;
    }

    for py in 0..h {
        let dy_base = (py as f32 / 512.0) * 2.0 - 1.0;
        for px in 0..w {
            let dx = (px as f32 / 512.0) * 2.0 - 1.0;
            let dy = dy_base;
            let dz = 1.5f32;

            let inv_x = if dx > -0.0001 && dx < 0.0001 { 10000.0 } else { 1.0 / dx };
            let inv_y = if dy > -0.0001 && dy < 0.0001 { 10000.0 } else { 1.0 / dy };
            let inv_z = 1.0 / dz;

            let mut best_t = 1000.0f32;
            let mut hits: i64 = 0;

            for b in 0..nboxes {
                let tx1 = min_x[b] * inv_x;
                let tx2 = max_x[b] * inv_x;
                let txmin = if tx1 < tx2 { tx1 } else { tx2 };
                let txmax = if tx1 > tx2 { tx1 } else { tx2 };

                let ty1 = min_y[b] * inv_y;
                let ty2 = max_y[b] * inv_y;
                let tymin = if ty1 < ty2 { ty1 } else { ty2 };
                let tymax = if ty1 > ty2 { ty1 } else { ty2 };

                let tz1 = min_z[b] * inv_z;
                let tz2 = max_z[b] * inv_z;
                let tzmin = if tz1 < tz2 { tz1 } else { tz2 };
                let tzmax = if tz1 > tz2 { tz1 } else { tz2 };

                let t0 = if txmin > tymin { txmin } else { tymin };
                let t_enter = if t0 > tzmin { t0 } else { tzmin };
                let t1 = if txmax < tymax { txmax } else { tymax };
                let t_exit = if t1 < tzmax { t1 } else { tzmax };

                if t_exit >= t_enter && t_exit > 0.0 && t_enter < best_t {
                    best_t = if t_enter > 0.0 { t_enter } else { t_exit };
                    hits += 1;
                }
            }
            hit_depth[py * w + px] = hits * 1000 + (best_t * 10.0) as i64;
        }
    }

    let chk: i64 = hit_depth.iter().sum();
    println!("{}", chk);
}
