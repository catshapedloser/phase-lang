// 3D Game Engine: Parallel SoA Skeletal Vertex Skinning (262,144 vertices x 2-bone
// 3x4 affine palette transforms x 24 frames) using Phase `region` + `par for`.

fn main() -> i32 {
    let nverts: usize = 262144;
    let nbones: usize = 64;
    let frames: usize = 24;

    region r {
        // Rest-pose vertex positions (SoA)
        let px: &mut [f32] = alloc<f32>(nverts) in r;
        let py: &mut [f32] = alloc<f32>(nverts) in r;
        let pz: &mut [f32] = alloc<f32>(nverts) in r;

        // Bone indices and weights (2 influences per vertex)
        let b0: &mut [usize] = alloc<usize>(nverts) in r;
        let b1: &mut [usize] = alloc<usize>(nverts) in r;
        let w0: &mut [f32] = alloc<f32>(nverts) in r;
        let w1: &mut [f32] = alloc<f32>(nverts) in r;

        // Skinned output positions (SoA)
        let ox: &mut [f32] = alloc<f32>(nverts) in r;
        let oy: &mut [f32] = alloc<f32>(nverts) in r;
        let oz: &mut [f32] = alloc<f32>(nverts) in r;

        // 64 bone 3x4 affine matrices (SoA: 12 float columns)
        let m00: &mut [f32] = alloc<f32>(nbones) in r;
        let m01: &mut [f32] = alloc<f32>(nbones) in r;
        let m02: &mut [f32] = alloc<f32>(nbones) in r;
        let m03: &mut [f32] = alloc<f32>(nbones) in r;
        let m10: &mut [f32] = alloc<f32>(nbones) in r;
        let m11: &mut [f32] = alloc<f32>(nbones) in r;
        let m12: &mut [f32] = alloc<f32>(nbones) in r;
        let m13: &mut [f32] = alloc<f32>(nbones) in r;
        let m20: &mut [f32] = alloc<f32>(nbones) in r;
        let m21: &mut [f32] = alloc<f32>(nbones) in r;
        let m22: &mut [f32] = alloc<f32>(nbones) in r;
        let m23: &mut [f32] = alloc<f32>(nbones) in r;

        for i in 0..nverts {
            let fi: f32 = ((i & 1023) as f32) * 0.01f32 - 5.0f32;
            px[i] = fi;
            py[i] = fi * 0.5f32 + 1.0f32;
            pz[i] = fi * -0.25f32 + 2.0f32;
            b0[i] = i & 63;
            b1[i] = (i + 7) & 63;
            let wt: f32 = 0.25f32 + ((i & 31) as f32) * 0.02f32;
            w0[i] = wt;
            w1[i] = 1.0f32 - wt;
        }

        for f in 0..frames {
            let ff: f32 = (f as f32) * 0.05f32;
            for b in 0..nbones {
                let fb: f32 = (b as f32) * 0.01f32 + ff;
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

            par for i in 0..nverts {
                let x: f32 = px[i];
                let y: f32 = py[i];
                let z: f32 = pz[i];
                let k0: usize = b0[i] & 63;
                let k1: usize = b1[i] & 63;
                let a0: f32 = w0[i];
                let a1: f32 = w1[i];

                let x0: f32 = m00[k0] * x + m01[k0] * y + m02[k0] * z + m03[k0];
                let y0: f32 = m10[k0] * x + m11[k0] * y + m12[k0] * z + m13[k0];
                let z0: f32 = m20[k0] * x + m21[k0] * y + m22[k0] * z + m23[k0];

                let x1: f32 = m00[k1] * x + m01[k1] * y + m02[k1] * z + m03[k1];
                let y1: f32 = m10[k1] * x + m11[k1] * y + m12[k1] * z + m13[k1];
                let z1: f32 = m20[k1] * x + m21[k1] * y + m22[k1] * z + m23[k1];

                ox[i] = x0 * a0 + x1 * a1;
                oy[i] = y0 * a0 + y1 * a1;
                oz[i] = z0 * a0 + z1 * a1;
            }
        }

        let mut chk: i64 = 0;
        for i in 0..nverts {
            let s: f32 = ox[i] + oy[i] + oz[i];
            chk = chk + ((s * 10.0f32) as i64);
        }
        print_i64(chk);
    }
    return 0;
}
