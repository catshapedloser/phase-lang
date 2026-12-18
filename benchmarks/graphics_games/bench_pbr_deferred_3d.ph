// 3D Deferred PBR G-Buffer Lighting & Shadow Shader Pass (1280x720, 20 frames = 18.43M pixels)
// Exercises Phase region arenas, SoA G-buffer columns, structured par for,
// bitmask LUT BCE, and Wave 12 speculative proven-inbounds select lowering.

fn clamp01(x: f32) -> f32 {
    let a: f32 = if x < 0.0 as f32 { 0.0 as f32 } else { x };
    return if a > 1.0 as f32 { 1.0 as f32 } else { a };
}

fn main() -> i32 {
    let width: usize = 1280;
    let height: usize = 720;
    let total_px: usize = width * height;
    let lut_len: usize = 64;
    let frames: usize = 20;

    region r {
        let mut nx: &mut [f32] = alloc<f32>(total_px) in r;
        let mut ny: &mut [f32] = alloc<f32>(total_px) in r;
        let mut nz: &mut [f32] = alloc<f32>(total_px) in r;
        let mut rough: &mut [f32] = alloc<f32>(total_px) in r;
        let mut metal: &mut [f32] = alloc<f32>(total_px) in r;
        let mut shadow: &mut [f32] = alloc<f32>(total_px) in r;
        let mut mat_id: &mut [usize] = alloc<usize>(total_px) in r;
        let mut out_rgb: &mut [f32] = alloc<f32>(total_px) in r;

        let mut ambient_lut: &mut [f32] = alloc<f32>(lut_len) in r;
        let mut diffuse_lut: &mut [f32] = alloc<f32>(lut_len) in r;
        let mut spec_lut: &mut [f32] = alloc<f32>(lut_len) in r;

        for m in 0..lut_len {
            let mf: f32 = (m as f32) * (0.015625 as f32);
            ambient_lut[m] = (0.04 as f32) + mf * (0.08 as f32);
            diffuse_lut[m] = (0.25 as f32) + mf * (0.65 as f32);
            spec_lut[m] = (0.50 as f32) + mf * (0.48 as f32);
        }

        // Populate deterministic G-Buffer
        par for i in 0..total_px {
            let x: usize = i % width;
            let y: usize = i / width;
            let fx: f32 = ((x as f32) / (width as f32)) * (2.0 as f32) - (1.0 as f32);
            let fy: f32 = ((y as f32) / (height as f32)) * (2.0 as f32) - (1.0 as f32);
            let z2: f32 = (1.0 as f32) - fx * fx * (0.35 as f32) - fy * fy * (0.35 as f32);
            let fz: f32 = if z2 > (0.05 as f32) { z2 } else { 0.05 as f32 };
            let inv_len: f32 = (1.0 as f32) / (fx * fx + fy * fy + fz * fz + (0.0001 as f32));
            nx[i] = fx * inv_len;
            ny[i] = fy * inv_len;
            nz[i] = fz * inv_len;
            rough[i] = (0.12 as f32) + (((x + y) & 31) as f32) * (0.025 as f32);
            metal[i] = if ((x ^ y) & 3) == 0 { 0.85 as f32 } else { 0.10 as f32 };
            shadow[i] = if ((x * 7 + y * 13) & 15) < 4 { 0.0 as f32 } else { 1.0 as f32 };
            mat_id[i] = (x * 3 + y * 5) & 63;
            out_rgb[i] = 0.0 as f32;
        }

        let mut total_chk: i64 = 0;
        for f in 0..frames {
            let ff: f32 = (f as f32) * (0.04 as f32);
            let lx: f32 = (0.577 as f32) - ff * (0.2 as f32);
            let ly: f32 = (0.577 as f32) + ff * (0.1 as f32);
            let lz: f32 = 0.577 as f32;
            let hx: f32 = lx * (0.5 as f32);
            let hy: f32 = ly * (0.5 as f32);
            let hz: f32 = (lz + (1.0 as f32)) * (0.5 as f32);

            par for i in 0..total_px {
                let nxi: f32 = nx[i];
                let nyi: f32 = ny[i];
                let nzi: f32 = nz[i];
                let ndotl: f32 = clamp01(nxi * lx + nyi * ly + nzi * lz);
                let ndoth: f32 = clamp01(nxi * hx + nyi * hy + nzi * hz);
                let rgh: f32 = rough[i];
                let met: f32 = metal[i];
                let shd: f32 = shadow[i];
                let mid: usize = mat_id[i];

                // Specular GGX-style approximation
                let a2: f32 = rgh * rgh;
                let denom: f32 = ndoth * ndoth * (a2 - (1.0 as f32)) + (1.0 as f32);
                let spec_term: f32 = a2 / (denom * denom * (3.14159265 as f32) + (0.001 as f32));

                // Branchless proven-inbounds material LUT select (Wave 12)
                let mat_gain: f32 = if shd < (0.5 as f32) {
                    ambient_lut[mid & 63]
                } else if met > (0.5 as f32) {
                    spec_lut[mid & 63]
                } else {
                    diffuse_lut[mid & 63]
                };

                let lit: f32 = mat_gain * (ndotl + spec_term * (0.35 as f32)) + (0.02 as f32);
                out_rgb[i] = lit;
            }

            let mut p: usize = 0;
            while p < total_px {
                total_chk = total_chk + ((out_rgb[p] * (1000.0 as f32)) as i64);
                p = p + 997;
            }
        }
        print_i64(total_chk);
    }
    return 0;
}
