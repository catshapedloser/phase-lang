// 3D Graphics: 4-ary SoA BVH4 Architectural City Raytracer (1280x720 primary + shadow rays)
// Uses Phase `region` zero-overhead arena + `par for` automatic multi-core dispatch.

fn main() -> i32 {
    let w: usize = 1280;
    let h: usize = 720;
    let nrays: usize = w * h;
    let n_q: usize = 4;
    let n_sq: usize = 16;
    let n_prims: usize = 256;

    region r {
        let p_min_x: &mut [f32] = alloc<f32>(n_prims) in r;
        let p_min_y: &mut [f32] = alloc<f32>(n_prims) in r;
        let p_min_z: &mut [f32] = alloc<f32>(n_prims) in r;
        let p_max_x: &mut [f32] = alloc<f32>(n_prims) in r;
        let p_max_y: &mut [f32] = alloc<f32>(n_prims) in r;
        let p_max_z: &mut [f32] = alloc<f32>(n_prims) in r;

        let sq_min_x: &mut [f32] = alloc<f32>(n_sq) in r;
        let sq_min_y: &mut [f32] = alloc<f32>(n_sq) in r;
        let sq_min_z: &mut [f32] = alloc<f32>(n_sq) in r;
        let sq_max_x: &mut [f32] = alloc<f32>(n_sq) in r;
        let sq_max_y: &mut [f32] = alloc<f32>(n_sq) in r;
        let sq_max_z: &mut [f32] = alloc<f32>(n_sq) in r;

        let q_min_x: &mut [f32] = alloc<f32>(n_q) in r;
        let q_min_y: &mut [f32] = alloc<f32>(n_q) in r;
        let q_min_z: &mut [f32] = alloc<f32>(n_q) in r;
        let q_max_x: &mut [f32] = alloc<f32>(n_q) in r;
        let q_max_y: &mut [f32] = alloc<f32>(n_q) in r;
        let q_max_z: &mut [f32] = alloc<f32>(n_q) in r;

        let out_chk: &mut [i64] = alloc<i64>(nrays) in r;

        // Build 256 deterministic 3D pillars grouped into 4 quadrants x 4 sub-quadrants x 16 pillars
        for q in 0..n_q {
            let mut qnx: f32 = 10000.0f32;
            let mut qny: f32 = 10000.0f32;
            let mut qnz: f32 = 10000.0f32;
            let mut qxx: f32 = -10000.0f32;
            let mut qxy: f32 = -10000.0f32;
            let mut qxz: f32 = -10000.0f32;
            let qx_off: usize = (q & 1) * 8;
            let qz_off: usize = ((q >> 1) & 1) * 8;

            for s in 0..4 {
                let sq_idx: usize = q * 4 + s;
                let mut snx: f32 = 10000.0f32;
                let mut sny: f32 = 10000.0f32;
                let mut snz: f32 = 10000.0f32;
                let mut sxx: f32 = -10000.0f32;
                let mut sxy: f32 = -10000.0f32;
                let mut sxz: f32 = -10000.0f32;
                let sx_off: usize = qx_off + (s & 1) * 4;
                let sz_off: usize = qz_off + ((s >> 1) & 1) * 4;

                for k in 0..16 {
                    let pi: usize = sq_idx * 16 + k;
                    let gx: usize = sx_off + (k & 3);
                    let gz: usize = sz_off + ((k >> 2) & 3);
                    let cx: f32 = ((gx as f32) - 7.5f32) * 1.5f32;
                    let cz: f32 = (gz as f32) * 1.5f32 + 5.0f32;
                    let hval: f32 = 0.8f32 + (((gx * 7 + gz * 13) & 15) as f32) * 0.22f32;
                    let bnx: f32 = cx - 0.55f32;
                    let bxx: f32 = cx + 0.55f32;
                    let bny: f32 = -1.5f32;
                    let bxy: f32 = -1.5f32 + hval;
                    let bnz: f32 = cz - 0.55f32;
                    let bxz: f32 = cz + 0.55f32;

                    p_min_x[pi] = bnx; p_min_y[pi] = bny; p_min_z[pi] = bnz;
                    p_max_x[pi] = bxx; p_max_y[pi] = bxy; p_max_z[pi] = bxz;

                    if bnx < snx { snx = bnx; }
                    if bny < sny { sny = bny; }
                    if bnz < snz { snz = bnz; }
                    if bxx > sxx { sxx = bxx; }
                    if bxy > sxy { sxy = bxy; }
                    if bxz > sxz { sxz = bxz; }
                }
                sq_min_x[sq_idx] = snx; sq_min_y[sq_idx] = sny; sq_min_z[sq_idx] = snz;
                sq_max_x[sq_idx] = sxx; sq_max_y[sq_idx] = sxy; sq_max_z[sq_idx] = sxz;

                if snx < qnx { qnx = snx; }
                if sny < qny { qny = sny; }
                if snz < qnz { qnz = snz; }
                if sxx > qxx { qxx = sxx; }
                if sxy > qxy { qxy = sxy; }
                if sxz > qxz { qxz = sxz; }
            }
            q_min_x[q] = qnx; q_min_y[q] = qny; q_min_z[q] = qnz;
            q_max_x[q] = qxx; q_max_y[q] = qxy; q_max_z[q] = qxz;
        }

        // Parallel 1280x720 BVH4 primary + shadow raytrace (flat 921,600-ray dispatch)
        let ox: f32 = 0.0f32;
        let oy: f32 = 3.2f32;
        let oz: f32 = -2.5f32;
        let lx: f32 = 0.57735f32;
        let ly: f32 = 0.70710f32;
        let lz: f32 = -0.40825f32;
        let inv_lx: f32 = 1.0f32 / lx;
        let inv_ly: f32 = 1.0f32 / ly;
        let inv_lz: f32 = 1.0f32 / lz;
        let rz: f32 = 1.25f32;
        let inv_z: f32 = 1.0f32 / rz;

        par for idx in 0usize..nrays {
            let py: usize = idx / w;
            let px: usize = idx - py * w;
            let v: f32 = 1.0f32 - (((py as f32) + 0.5f32) / 720.0f32) * 2.0f32;
            let ry: f32 = v * 0.65f32 - 0.14f32;
            let inv_y: f32 = if ry > -0.0001f32 && ry < 0.0001f32 { 10000.0f32 } else { 1.0f32 / ry };
            let u: f32 = (((px as f32) + 0.5f32) / 1280.0f32) * 2.0f32 - 1.0f32;
            let rx: f32 = u * 1.15f32;
            let inv_x: f32 = if rx > -0.0001f32 && rx < 0.0001f32 { 10000.0f32 } else { 1.0f32 / rx };

            let mut best_t: f32 = 120.0f32;
            let mut best_id: i64 = -1;

            for q in 0..n_q {
                let tx1: f32 = (q_min_x[q] - ox) * inv_x;
                let tx2: f32 = (q_max_x[q] - ox) * inv_x;
                let ty1: f32 = (q_min_y[q] - oy) * inv_y;
                let ty2: f32 = (q_max_y[q] - oy) * inv_y;
                let tz1: f32 = (q_min_z[q] - oz) * inv_z;
                let tz2: f32 = (q_max_z[q] - oz) * inv_z;
                let mut tmin: f32 = if tx1 < tx2 { tx1 } else { tx2 };
                let mut tfar: f32 = if tx1 > tx2 { tx1 } else { tx2 };
                let tyn: f32 = if ty1 < ty2 { ty1 } else { ty2 };
                let tyx: f32 = if ty1 > ty2 { ty1 } else { ty2 };
                if tyn > tmin { tmin = tyn; }
                if tyx < tfar { tfar = tyx; }
                let tzn: f32 = if tz1 < tz2 { tz1 } else { tz2 };
                let tzx: f32 = if tz1 > tz2 { tz1 } else { tz2 };
                if tzn > tmin { tmin = tzn; }
                if tzx < tfar { tfar = tzx; }

                if tfar >= tmin && tfar > 0.0f32 && tmin < best_t {
                    let sq_base: usize = q * 4;
                    for s in 0..4 {
                        let sq: usize = sq_base + s;
                        let stx1: f32 = (sq_min_x[sq] - ox) * inv_x;
                        let stx2: f32 = (sq_max_x[sq] - ox) * inv_x;
                        let sty1: f32 = (sq_min_y[sq] - oy) * inv_y;
                        let sty2: f32 = (sq_max_y[sq] - oy) * inv_y;
                        let stz1: f32 = (sq_min_z[sq] - oz) * inv_z;
                        let stz2: f32 = (sq_max_z[sq] - oz) * inv_z;
                        let mut stmin: f32 = if stx1 < stx2 { stx1 } else { stx2 };
                        let mut stfar: f32 = if stx1 > stx2 { stx1 } else { stx2 };
                        let styn: f32 = if sty1 < sty2 { sty1 } else { sty2 };
                        let styx: f32 = if sty1 > sty2 { sty1 } else { sty2 };
                        if styn > stmin { stmin = styn; }
                        if styx < stfar { stfar = styx; }
                        let stzn: f32 = if stz1 < stz2 { stz1 } else { stz2 };
                        let stzx: f32 = if stz1 > stz2 { stz1 } else { stz2 };
                        if stzn > stmin { stmin = stzn; }
                        if stzx < stfar { stfar = stzx; }

                        if stfar >= stmin && stfar > 0.0f32 && stmin < best_t {
                            let p_base: usize = sq * 16;
                            for k in 0..16 {
                                let pi: usize = p_base + k;
                                let ptx1: f32 = (p_min_x[pi] - ox) * inv_x;
                                let ptx2: f32 = (p_max_x[pi] - ox) * inv_x;
                                let pty1: f32 = (p_min_y[pi] - oy) * inv_y;
                                let pty2: f32 = (p_max_y[pi] - oy) * inv_y;
                                let ptz1: f32 = (p_min_z[pi] - oz) * inv_z;
                                let ptz2: f32 = (p_max_z[pi] - oz) * inv_z;
                                let mut ptmin: f32 = if ptx1 < ptx2 { ptx1 } else { ptx2 };
                                let mut ptfar: f32 = if ptx1 > ptx2 { ptx1 } else { ptx2 };
                                let ptyn: f32 = if pty1 < pty2 { pty1 } else { pty2 };
                                let ptyx: f32 = if pty1 > pty2 { pty1 } else { pty2 };
                                if ptyn > ptmin { ptmin = ptyn; }
                                if ptyx < ptfar { ptfar = ptyx; }
                                let ptzn: f32 = if ptz1 < ptz2 { ptz1 } else { ptz2 };
                                let ptzx: f32 = if ptz1 > ptz2 { ptz1 } else { ptz2 };
                                if ptzn > ptmin { ptmin = ptzn; }
                                if ptzx < ptfar { ptfar = ptzx; }

                                if ptfar >= ptmin && ptfar > 0.0f32 && ptmin < best_t {
                                    let th: f32 = if ptmin > 0.0f32 { ptmin } else { ptfar };
                                    if th < best_t {
                                        best_t = th;
                                        best_id = pi as i64;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Cast 1 shadow ray through BVH4 if primary ray hit
            let mut shadow: i64 = 0;
            if best_id >= 0 {
                let hx: f32 = ox + rx * best_t + lx * 0.01f32;
                let hy: f32 = oy + ry * best_t + ly * 0.01f32;
                let hz: f32 = oz + rz * best_t + lz * 0.01f32;
                for q in 0..n_q {
                    if shadow == 0 {
                        let tx1: f32 = (q_min_x[q] - hx) * inv_lx;
                        let tx2: f32 = (q_max_x[q] - hx) * inv_lx;
                        let ty1: f32 = (q_min_y[q] - hy) * inv_ly;
                        let ty2: f32 = (q_max_y[q] - hy) * inv_ly;
                        let tz1: f32 = (q_min_z[q] - hz) * inv_lz;
                        let tz2: f32 = (q_max_z[q] - hz) * inv_lz;
                        let mut tmin: f32 = if tx1 < tx2 { tx1 } else { tx2 };
                        let mut tfar: f32 = if tx1 > tx2 { tx1 } else { tx2 };
                        let tyn: f32 = if ty1 < ty2 { ty1 } else { ty2 };
                        let tyx: f32 = if ty1 > ty2 { ty1 } else { ty2 };
                        if tyn > tmin { tmin = tyn; }
                        if tyx < tfar { tfar = tyx; }
                        let tzn: f32 = if tz1 < tz2 { tz1 } else { tz2 };
                        let tzx: f32 = if tz1 > tz2 { tz1 } else { tz2 };
                        if tzn > tmin { tmin = tzn; }
                        if tzx < tfar { tfar = tzx; }
                        if tfar >= tmin && tfar > 0.0f32 && tmin < 40.0f32 {
                            let sq_base: usize = q * 4;
                            for s in 0..4 {
                                if shadow == 0 {
                                    let sq: usize = sq_base + s;
                                    let p_base: usize = sq * 16;
                                    for k in 0..16 {
                                        if shadow == 0 {
                                            let pi: usize = p_base + k;
                                            let ptx1: f32 = (p_min_x[pi] - hx) * inv_lx;
                                            let ptx2: f32 = (p_max_x[pi] - hx) * inv_lx;
                                            let pty1: f32 = (p_min_y[pi] - hy) * inv_ly;
                                            let pty2: f32 = (p_max_y[pi] - hy) * inv_ly;
                                            let ptz1: f32 = (p_min_z[pi] - hz) * inv_lz;
                                            let ptz2: f32 = (p_max_z[pi] - hz) * inv_lz;
                                            let mut ptmin: f32 = if ptx1 < ptx2 { ptx1 } else { ptx2 };
                                            let mut ptfar: f32 = if ptx1 > ptx2 { ptx1 } else { ptx2 };
                                            let ptyn: f32 = if pty1 < pty2 { pty1 } else { pty2 };
                                            let ptyx: f32 = if pty1 > pty2 { pty1 } else { pty2 };
                                            if ptyn > ptmin { ptmin = ptyn; }
                                            if ptyx < ptfar { ptfar = ptyx; }
                                            let ptzn: f32 = if ptz1 < ptz2 { ptz1 } else { ptz2 };
                                            let ptzx: f32 = if ptz1 > ptz2 { ptz1 } else { ptz2 };
                                            if ptzn > ptmin { ptmin = ptzn; }
                                            if ptzx < ptfar { ptfar = ptzx; }
                                            if ptfar >= ptmin && ptfar > 0.0f32 && ptmin < 40.0f32 {
                                                shadow = 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                out_chk[idx] = (best_id + 1) * 2 + shadow;
            } else {
                out_chk[idx] = 0;
            }
        }

        let mut total: i64 = 0;
        for i in 0..nrays {
            total = total + out_chk[i];
        }
        print_i64(total);
    }
    return 0;
}
