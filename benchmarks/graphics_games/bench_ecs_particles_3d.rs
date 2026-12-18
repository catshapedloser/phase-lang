fn main() {
    let n: usize = 1_048_576;
    let frames: usize = 16;
    let dt: f32 = 0.016666668;
    let grav: f32 = -9.81;
    let drag: f32 = 0.995;

    let mut px = vec![0.0f32; n];
    let mut py = vec![0.0f32; n];
    let mut pz = vec![0.0f32; n];
    let mut vx = vec![0.0f32; n];
    let mut vy = vec![0.0f32; n];
    let mut vz = vec![0.0f32; n];
    let mut vis = vec![0i32; n];

    for i in 0..n {
        let fi = (i & 1023) as f32;
        let fj = ((i >> 10) & 1023) as f32;
        px[i] = (fi - 512.0) * 0.25;
        py[i] = (fj * 0.125) + 5.0;
        pz[i] = ((fi + fj) * 0.1) - 50.0;
        vx[i] = ((i & 31) as f32 - 15.5) * 0.4;
        vy[i] = ((i & 63) as f32) * 0.15;
        vz[i] = (((i >> 5) & 31) as f32 - 15.5) * 0.4;
    }

    for _ in 0..frames {
        for i in 0..n {
            let mut x = px[i];
            let mut y = py[i];
            let mut z = pz[i];
            let mut ux = vx[i] * drag;
            let mut uy = (vy[i] + grav * dt) * drag;
            let mut uz = vz[i] * drag;

            x += ux * dt;
            y += uy * dt;
            z += uz * dt;

            if y < 0.0 {
                y = -y;
                uy = -uy * 0.75;
            }
            if x < -150.0 {
                x = -150.0;
                ux = -ux;
            } else if x > 150.0 {
                x = 150.0;
                ux = -ux;
            }
            if z < -150.0 {
                z = -150.0;
                uz = -uz;
            } else if z > 150.0 {
                z = 150.0;
                uz = -uz;
            }

            px[i] = x;
            py[i] = y;
            pz[i] = z;
            vx[i] = ux;
            vy[i] = uy;
            vz[i] = uz;

            let in_z = z > -120.0 && z < 80.0;
            let in_x = (x + 0.75 * z + 90.0) > 0.0 && (-x + 0.75 * z + 90.0) > 0.0;
            let in_y = y > 0.5 && y < 110.0;
            vis[i] = if in_z && in_x && in_y { 1 } else { 0 };
        }
    }

    let mut chk: i64 = 0;
    let mut vis_total: i64 = 0;
    for i in 0..n {
        vis_total += vis[i] as i64;
        if (i & 1023) == 0 {
            chk += ((px[i] + py[i] + pz[i]) * 100.0) as i64;
        }
    }
    println!("{}", chk + vis_total);
}
