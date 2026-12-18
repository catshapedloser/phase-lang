// 3D Game Engine: SoA ECS Physics + 6-Plane Camera Frustum Culling
// 1,048,576 3D entities integrated over 16 frames (gravity, drag, world-box bounce,
// and 6-plane frustum visibility culling) using Phase `region` SoA slices + `par for`.

fn main() -> i32 {
    let n: usize = 1048576;
    let frames: usize = 16;
    let dt: f32 = 0.016666668f32;
    let grav: f32 = -9.81f32;
    let drag: f32 = 0.995f32;

    region r {
        let px: &mut [f32] = alloc<f32>(n) in r;
        let py: &mut [f32] = alloc<f32>(n) in r;
        let pz: &mut [f32] = alloc<f32>(n) in r;
        let vx: &mut [f32] = alloc<f32>(n) in r;
        let vy: &mut [f32] = alloc<f32>(n) in r;
        let vz: &mut [f32] = alloc<f32>(n) in r;
        let vis: &mut [i32] = alloc<i32>(n) in r;

        // Deterministic SoA entity initialization
        par for i in 0..n {
            let fi: f32 = (i & 1023) as f32;
            let fj: f32 = ((i >> 10) & 1023) as f32;
            px[i] = (fi - 512.0f32) * 0.25f32;
            py[i] = (fj * 0.125f32) + 5.0f32;
            pz[i] = ((fi + fj) * 0.1f32) - 50.0f32;
            vx[i] = ((i & 31) as f32 - 15.5f32) * 0.4f32;
            vy[i] = ((i & 63) as f32) * 0.15f32;
            vz[i] = (((i >> 5) & 31) as f32 - 15.5f32) * 0.4f32;
            vis[i] = 0;
        }

        // 16 frames of 3D physics + 6-plane frustum culling
        let mut f: usize = 0;
        while f < frames {
            par for i in 0..n {
                let mut x: f32 = px[i];
                let mut y: f32 = py[i];
                let mut z: f32 = pz[i];
                let mut ux: f32 = vx[i] * drag;
                let mut uy: f32 = (vy[i] + grav * dt) * drag;
                let mut uz: f32 = vz[i] * drag;

                x = x + ux * dt;
                y = y + uy * dt;
                z = z + uz * dt;

                if y < 0.0f32 {
                    y = -y;
                    uy = -uy * 0.75f32;
                }
                if x < -150.0f32 {
                    x = -150.0f32;
                    ux = -ux;
                } else if x > 150.0f32 {
                    x = 150.0f32;
                    ux = -ux;
                }
                if z < -150.0f32 {
                    z = -150.0f32;
                    uz = -uz;
                } else if z > 150.0f32 {
                    z = 150.0f32;
                    uz = -uz;
                }

                px[i] = x;
                py[i] = y;
                pz[i] = z;
                vx[i] = ux;
                vy[i] = uy;
                vz[i] = uz;

                // 6-plane camera frustum cull (near/far/left/right/top/bottom)
                let in_z: bool = z > -120.0f32 && z < 80.0f32;
                let in_x: bool = (x + 0.75f32 * z + 90.0f32) > 0.0f32 && (-x + 0.75f32 * z + 90.0f32) > 0.0f32;
                let in_y: bool = y > 0.5f32 && y < 110.0f32;
                vis[i] = if in_z && in_x && in_y { 1 } else { 0 };
            }
            f = f + 1;
        }

        // Deterministic checksum
        let mut chk: i64 = 0;
        let mut vis_total: i64 = 0;
        for i in 0..n {
            vis_total = vis_total + (vis[i] as i64);
            if (i & 1023) == 0 {
                chk = chk + ((px[i] + py[i] + pz[i]) * 100.0f32) as i64;
            }
        }
        print_i64(chk + vis_total);
    }
    return 0;
}
