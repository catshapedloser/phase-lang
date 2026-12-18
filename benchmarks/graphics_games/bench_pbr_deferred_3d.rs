#[inline(always)]
fn clamp01(x: f32) -> f32 {
    let a = if x < 0.0f32 { 0.0f32 } else { x };
    if a > 1.0f32 { 1.0f32 } else { a }
}

fn main() {
    let width: usize = 1280;
    let height: usize = 720;
    let total_px: usize = width * height;
    let lut_len: usize = 64;
    let frames: usize = 20;

    let mut nx = vec![0.0f32; total_px];
    let mut ny = vec![0.0f32; total_px];
    let mut nz = vec![0.0f32; total_px];
    let mut rough = vec![0.0f32; total_px];
    let mut metal = vec![0.0f32; total_px];
    let mut shadow = vec![0.0f32; total_px];
    let mut mat_id = vec![0usize; total_px];
    let mut out_rgb = vec![0.0f32; total_px];

    let mut ambient_lut = [0.0f32; 64];
    let mut diffuse_lut = [0.0f32; 64];
    let mut spec_lut = [0.0f32; 64];
    for m in 0..lut_len {
        let mf = (m as f32) * 0.015625f32;
        ambient_lut[m] = 0.04f32 + mf * 0.08f32;
        diffuse_lut[m] = 0.25f32 + mf * 0.65f32;
        spec_lut[m] = 0.50f32 + mf * 0.48f32;
    }

    for i in 0..total_px {
        let x = i % width;
        let y = i / width;
        let fx = ((x as f32) / (width as f32)) * 2.0f32 - 1.0f32;
        let fy = ((y as f32) / (height as f32)) * 2.0f32 - 1.0f32;
        let z2 = 1.0f32 - fx * fx * 0.35f32 - fy * fy * 0.35f32;
        let fz = if z2 > 0.05f32 { z2 } else { 0.05f32 };
        let inv_len = 1.0f32 / (fx * fx + fy * fy + fz * fz + 0.0001f32);
        nx[i] = fx * inv_len;
        ny[i] = fy * inv_len;
        nz[i] = fz * inv_len;
        rough[i] = 0.12f32 + (((x + y) & 31) as f32) * 0.025f32;
        metal[i] = if ((x ^ y) & 3) == 0 { 0.85f32 } else { 0.10f32 };
        shadow[i] = if ((x * 7 + y * 13) & 15) < 4 { 0.0f32 } else { 1.0f32 };
        mat_id[i] = (x * 3 + y * 5) & 63;
    }

    let mut total_chk: i64 = 0;
    for f in 0..frames {
        let ff = (f as f32) * 0.04f32;
        let lx = 0.577f32 - ff * 0.2f32;
        let ly = 0.577f32 + ff * 0.1f32;
        let lz = 0.577f32;
        let hx = lx * 0.5f32;
        let hy = ly * 0.5f32;
        let hz = (lz + 1.0f32) * 0.5f32;

        for i in 0..total_px {
            let nxi = nx[i];
            let nyi = ny[i];
            let nzi = nz[i];
            let ndotl = clamp01(nxi * lx + nyi * ly + nzi * lz);
            let ndoth = clamp01(nxi * hx + nyi * hy + nzi * hz);
            let rgh = rough[i];
            let met = metal[i];
            let shd = shadow[i];
            let mid = mat_id[i];

            let a2 = rgh * rgh;
            let denom = ndoth * ndoth * (a2 - 1.0f32) + 1.0f32;
            let spec_term = a2 / (denom * denom * 3.14159265f32 + 0.001f32);

            let mat_gain = if shd < 0.5f32 {
                ambient_lut[mid & 63]
            } else if met > 0.5f32 {
                spec_lut[mid & 63]
            } else {
                diffuse_lut[mid & 63]
            };
            out_rgb[i] = mat_gain * (ndotl + spec_term * 0.35f32) + 0.02f32;
        }
        let mut p = 0;
        while p < total_px {
            total_chk += (out_rgb[p] * 1000.0f32) as i64;
            p += 997;
        }
    }
    println!("{}", total_chk);
}
