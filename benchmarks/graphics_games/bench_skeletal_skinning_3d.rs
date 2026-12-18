fn main() {
    let nverts: usize = 262144;
    let nbones: usize = 64;
    let frames: usize = 24;

    let mut px = vec![0.0f32; nverts];
    let mut py = vec![0.0f32; nverts];
    let mut pz = vec![0.0f32; nverts];
    let mut b0 = vec![0usize; nverts];
    let mut b1 = vec![0usize; nverts];
    let mut w0 = vec![0.0f32; nverts];
    let mut w1 = vec![0.0f32; nverts];
    let mut ox = vec![0.0f32; nverts];
    let mut oy = vec![0.0f32; nverts];
    let mut oz = vec![0.0f32; nverts];

    let mut m00 = [0.0f32; 64]; let mut m01 = [0.0f32; 64]; let mut m02 = [0.0f32; 64]; let mut m03 = [0.0f32; 64];
    let mut m10 = [0.0f32; 64]; let mut m11 = [0.0f32; 64]; let mut m12 = [0.0f32; 64]; let mut m13 = [0.0f32; 64];
    let mut m20 = [0.0f32; 64]; let mut m21 = [0.0f32; 64]; let mut m22 = [0.0f32; 64]; let mut m23 = [0.0f32; 64];

    for i in 0..nverts {
        let fi = (i & 1023) as f32 * 0.01f32 - 5.0f32;
        px[i] = fi;
        py[i] = fi * 0.5f32 + 1.0f32;
        pz[i] = fi * -0.25f32 + 2.0f32;
        b0[i] = i & 63;
        b1[i] = (i + 7) & 63;
        let wt = 0.25f32 + (i & 31) as f32 * 0.02f32;
        w0[i] = wt;
        w1[i] = 1.0f32 - wt;
    }

    for f in 0..frames {
        let ff = f as f32 * 0.05f32;
        for b in 0..nbones {
            let fb = b as f32 * 0.01f32 + ff;
            m00[b] = 1.0f32 - fb * 0.02f32;
            m01[b] = fb * 0.03f32;
            m02[b] = -fb * 0.01f32;
            m03[b] = fb * 0.5f32;
            m10[b] = -fb * 0.03f32;
            m11[b] = 1.0f32 - fb * 0.01f32;
            m12[b] = fb * 0.02f32;
            m13[b] = fb * 0.25f32;
            m20[b] = fb * 0.01f32;
            m21[b] = -fb * 0.02f32;
            m22[b] = 1.0f32 - fb * 0.015f32;
            m23[b] = fb * -0.1f32;
        }
        for i in 0..nverts {
            let x = px[i]; let y = py[i]; let z = pz[i];
            let k0 = b0[i] & 63;
            let k1 = b1[i] & 63;
            let a0 = w0[i]; let a1 = w1[i];

            let x0 = m00[k0] * x + m01[k0] * y + m02[k0] * z + m03[k0];
            let y0 = m10[k0] * x + m11[k0] * y + m12[k0] * z + m13[k0];
            let z0 = m20[k0] * x + m21[k0] * y + m22[k0] * z + m23[k0];

            let x1 = m00[k1] * x + m01[k1] * y + m02[k1] * z + m03[k1];
            let y1 = m10[k1] * x + m11[k1] * y + m12[k1] * z + m13[k1];
            let z1 = m20[k1] * x + m21[k1] * y + m22[k1] * z + m23[k1];

            ox[i] = x0 * a0 + x1 * a1;
            oy[i] = y0 * a0 + y1 * a1;
            oz[i] = z0 * a0 + z1 * a1;
        }
    }

    let mut chk: i64 = 0;
    for i in 0..nverts {
        let s = ox[i] + oy[i] + oz[i];
        chk += (s * 10.0f32) as i64;
    }
    println!("{}", chk);
}
