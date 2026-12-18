// 3D Raytracing: Parallel Ray-AABB Slab Traversal (512x512 = 262,144 camera rays
// against 128 SoA 3D bounding boxes) using Phase `region` + `par for` + zero-trap BCE.

fn main() -> i32 {
    let w: usize = 512;
    let h: usize = 512;
    let nrays: usize = w * h;
    let nboxes: usize = 128;

    region r {
        let min_x: &mut [f32] = alloc<f32>(nboxes) in r;
        let min_y: &mut [f32] = alloc<f32>(nboxes) in r;
        let min_z: &mut [f32] = alloc<f32>(nboxes) in r;
        let max_x: &mut [f32] = alloc<f32>(nboxes) in r;
        let max_y: &mut [f32] = alloc<f32>(nboxes) in r;
        let max_z: &mut [f32] = alloc<f32>(nboxes) in r;
        let hit_depth: &mut [i64] = alloc<i64>(nrays) in r;

        for b in 0..nboxes {
            let bx: f32 = ((b & 7) as f32 - 3.5f32) * 2.2f32;
            let by: f32 = (((b >> 3) & 3) as f32 - 1.5f32) * 2.2f32;
            let bz: f32 = (((b >> 5) & 3) as f32) * 3.0f32 + 6.0f32;
            min_x[b] = bx - 0.75f32;
            min_y[b] = by - 0.75f32;
            min_z[b] = bz - 0.75f32;
            max_x[b] = bx + 0.75f32;
            max_y[b] = by + 0.75f32;
            max_z[b] = bz + 0.75f32;
        }

        par for py in 0..h {
            let dy_base: f32 = ((py as f32) / 512.0f32) * 2.0f32 - 1.0f32;
            for px in 0..w {
                let dx: f32 = ((px as f32) / 512.0f32) * 2.0f32 - 1.0f32;
                let dy: f32 = dy_base;
                let dz: f32 = 1.5f32;

                // Safe non-zero reciprocal directions for branchless slab test
                let inv_x: f32 = if dx > -0.0001f32 && dx < 0.0001f32 { 10000.0f32 } else { 1.0f32 / dx };
                let inv_y: f32 = if dy > -0.0001f32 && dy < 0.0001f32 { 10000.0f32 } else { 1.0f32 / dy };
                let inv_z: f32 = 1.0f32 / dz;

                let mut best_t: f32 = 1000.0f32;
                let mut hits: i64 = 0;

                for b in 0..nboxes {
                    let tx1: f32 = min_x[b] * inv_x;
                    let tx2: f32 = max_x[b] * inv_x;
                    let txmin: f32 = if tx1 < tx2 { tx1 } else { tx2 };
                    let txmax: f32 = if tx1 > tx2 { tx1 } else { tx2 };

                    let ty1: f32 = min_y[b] * inv_y;
                    let ty2: f32 = max_y[b] * inv_y;
                    let tymin: f32 = if ty1 < ty2 { ty1 } else { ty2 };
                    let tymax: f32 = if ty1 > ty2 { ty1 } else { ty2 };

                    let tz1: f32 = min_z[b] * inv_z;
                    let tz2: f32 = max_z[b] * inv_z;
                    let tzmin: f32 = if tz1 < tz2 { tz1 } else { tz2 };
                    let tzmax: f32 = if tz1 > tz2 { tz1 } else { tz2 };

                    let t0: f32 = if txmin > tymin { txmin } else { tymin };
                    let t_enter: f32 = if t0 > tzmin { t0 } else { tzmin };
                    let t1: f32 = if txmax < tymax { txmax } else { tymax };
                    let t_exit: f32 = if t1 < tzmax { t1 } else { tzmax };

                    if t_exit >= t_enter && t_exit > 0.0f32 && t_enter < best_t {
                        best_t = if t_enter > 0.0f32 { t_enter } else { t_exit };
                        hits = hits + 1;
                    }
                }
                hit_depth[py * w + px] = hits * 1000 + ((best_t * 10.0f32) as i64);
            }
        }

        let mut chk: i64 = 0;
        for i in 0..nrays {
            chk = chk + hit_depth[i];
        }
        print_i64(chk);
    }
    return 0;
}
