fn main() {
    let w: usize = 1280;
    let h: usize = 720;
    let mut p_min_x = [0.0f32; 256]; let mut p_min_y = [0.0f32; 256]; let mut p_min_z = [0.0f32; 256];
    let mut p_max_x = [0.0f32; 256]; let mut p_max_y = [0.0f32; 256]; let mut p_max_z = [0.0f32; 256];
    let mut sq_min_x = [0.0f32; 16]; let mut sq_min_y = [0.0f32; 16]; let mut sq_min_z = [0.0f32; 16];
    let mut sq_max_x = [0.0f32; 16]; let mut sq_max_y = [0.0f32; 16]; let mut sq_max_z = [0.0f32; 16];
    let mut q_min_x = [0.0f32; 4]; let mut q_min_y = [0.0f32; 4]; let mut q_min_z = [0.0f32; 4];
    let mut q_max_x = [0.0f32; 4]; let mut q_max_y = [0.0f32; 4]; let mut q_max_z = [0.0f32; 4];

    for q in 0..4usize {
        let (mut qnx, mut qny, mut qnz) = (10000.0f32, 10000.0f32, 10000.0f32);
        let (mut qxx, mut qxy, mut qxz) = (-10000.0f32, -10000.0f32, -10000.0f32);
        let qx_off = (q & 1) * 8; let qz_off = ((q >> 1) & 1) * 8;
        for s in 0..4usize {
            let sq_idx = q * 4 + s;
            let (mut snx, mut sny, mut snz) = (10000.0f32, 10000.0f32, 10000.0f32);
            let (mut sxx, mut sxy, mut sxz) = (-10000.0f32, -10000.0f32, -10000.0f32);
            let sx_off = qx_off + (s & 1) * 4; let sz_off = qz_off + ((s >> 1) & 1) * 4;
            for k in 0..16usize {
                let pi = sq_idx * 16 + k;
                let gx = sx_off + (k & 3); let gz = sz_off + ((k >> 2) & 3);
                let cx = (gx as f32 - 7.5f32) * 1.5f32;
                let cz = (gz as f32) * 1.5f32 + 5.0f32;
                let hval = 0.8f32 + (((gx * 7 + gz * 13) & 15) as f32) * 0.22f32;
                let (bnx, bxx, bny, bxy, bnz, bxz) = (cx - 0.55f32, cx + 0.55f32, -1.5f32, -1.5f32 + hval, cz - 0.55f32, cz + 0.55f32);
                p_min_x[pi] = bnx; p_min_y[pi] = bny; p_min_z[pi] = bnz;
                p_max_x[pi] = bxx; p_max_y[pi] = bxy; p_max_z[pi] = bxz;
                snx = snx.min(bnx); sny = sny.min(bny); snz = snz.min(bnz);
                sxx = sxx.max(bxx); sxy = sxy.max(bxy); sxz = sxz.max(bxz);
            }
            sq_min_x[sq_idx] = snx; sq_min_y[sq_idx] = sny; sq_min_z[sq_idx] = snz;
            sq_max_x[sq_idx] = sxx; sq_max_y[sq_idx] = sxy; sq_max_z[sq_idx] = sxz;
            qnx = qnx.min(snx); qny = qny.min(sny); qnz = qnz.min(snz);
            qxx = qxx.max(sxx); qxy = qxy.max(sxy); qxz = qxz.max(sxz);
        }
        q_min_x[q] = qnx; q_min_y[q] = qny; q_min_z[q] = qnz;
        q_max_x[q] = qxx; q_max_y[q] = qxy; q_max_z[q] = qxz;
    }

    let (ox, oy, oz) = (0.0f32, 3.2f32, -2.5f32);
    let (lx, ly, lz) = (0.57735f32, 0.70710f32, -0.40825f32);
    let (inv_lx, inv_ly, inv_lz) = (1.0f32 / lx, 1.0f32 / ly, 1.0f32 / lz);
    let rz = 1.25f32; let inv_z = 1.0f32 / rz;
    let mut total: i64 = 0;

    for py in 0..h {
        let v = 1.0f32 - ((py as f32 + 0.5f32) / 720.0f32) * 2.0f32;
        let ry = v * 0.65f32 - 0.14f32;
        let inv_y = if ry > -0.0001f32 && ry < 0.0001f32 { 10000.0f32 } else { 1.0f32 / ry };
        for px in 0..w {
            let u = ((px as f32 + 0.5f32) / 1280.0f32) * 2.0f32 - 1.0f32;
            let rx = u * 1.15f32;
            let inv_x = if rx > -0.0001f32 && rx < 0.0001f32 { 10000.0f32 } else { 1.0f32 / rx };
            let mut best_t = 120.0f32;
            let mut best_id: i64 = -1;
            for q in 0..4usize {
                let (tx1, tx2) = ((q_min_x[q] - ox) * inv_x, (q_max_x[q] - ox) * inv_x);
                let (ty1, ty2) = ((q_min_y[q] - oy) * inv_y, (q_max_y[q] - oy) * inv_y);
                let (tz1, tz2) = ((q_min_z[q] - oz) * inv_z, (q_max_z[q] - oz) * inv_z);
                let tmin = tx1.min(tx2).max(ty1.min(ty2)).max(tz1.min(tz2));
                let tfar = tx1.max(tx2).min(ty1.max(ty2)).min(tz1.max(tz2));
                if tfar >= tmin && tfar > 0.0f32 && tmin < best_t {
                    for s in 0..4usize {
                        let sq = q * 4 + s;
                        let (stx1, stx2) = ((sq_min_x[sq] - ox) * inv_x, (sq_max_x[sq] - ox) * inv_x);
                        let (sty1, sty2) = ((sq_min_y[sq] - oy) * inv_y, (sq_max_y[sq] - oy) * inv_y);
                        let (stz1, stz2) = ((sq_min_z[sq] - oz) * inv_z, (sq_max_z[sq] - oz) * inv_z);
                        let stmin = stx1.min(stx2).max(sty1.min(sty2)).max(stz1.min(stz2));
                        let stfar = stx1.max(stx2).min(sty1.max(sty2)).min(stz1.max(stz2));
                        if stfar >= stmin && stfar > 0.0f32 && stmin < best_t {
                            for k in 0..16usize {
                                let pi = sq * 16 + k;
                                let (ptx1, ptx2) = ((p_min_x[pi] - ox) * inv_x, (p_max_x[pi] - ox) * inv_x);
                                let (pty1, pty2) = ((p_min_y[pi] - oy) * inv_y, (p_max_y[pi] - oy) * inv_y);
                                let (ptz1, ptz2) = ((p_min_z[pi] - oz) * inv_z, (p_max_z[pi] - oz) * inv_z);
                                let ptmin = ptx1.min(ptx2).max(pty1.min(pty2)).max(ptz1.min(ptz2));
                                let ptfar = ptx1.max(ptx2).min(pty1.max(pty2)).min(ptz1.max(ptz2));
                                if ptfar >= ptmin && ptfar > 0.0f32 && ptmin < best_t {
                                    let th = if ptmin > 0.0f32 { ptmin } else { ptfar };
                                    if th < best_t { best_t = th; best_id = pi as i64; }
                                }
                            }
                        }
                    }
                }
            }
            if best_id >= 0 {
                let mut shadow: i64 = 0;
                let hx = ox + rx * best_t + lx * 0.01f32;
                let hy = oy + ry * best_t + ly * 0.01f32;
                let hz = oz + rz * best_t + lz * 0.01f32;
                'sh: for q in 0..4usize {
                    let (tx1, tx2) = ((q_min_x[q] - hx) * inv_lx, (q_max_x[q] - hx) * inv_lx);
                    let (ty1, ty2) = ((q_min_y[q] - hy) * inv_ly, (q_max_y[q] - hy) * inv_ly);
                    let (tz1, tz2) = ((q_min_z[q] - hz) * inv_lz, (q_max_z[q] - hz) * inv_lz);
                    let tmin = tx1.min(tx2).max(ty1.min(ty2)).max(tz1.min(tz2));
                    let tfar = tx1.max(tx2).min(ty1.max(ty2)).min(tz1.max(tz2));
                    if tfar >= tmin && tfar > 0.0f32 && tmin < 40.0f32 {
                        for s in 0..4usize {
                            let sq = q * 4 + s;
                            for k in 0..16usize {
                                let pi = sq * 16 + k;
                                let (ptx1, ptx2) = ((p_min_x[pi] - hx) * inv_lx, (p_max_x[pi] - hx) * inv_lx);
                                let (pty1, pty2) = ((p_min_y[pi] - hy) * inv_ly, (p_max_y[pi] - hy) * inv_ly);
                                let (ptz1, ptz2) = ((p_min_z[pi] - hz) * inv_lz, (p_max_z[pi] - hz) * inv_lz);
                                let ptmin = ptx1.min(ptx2).max(pty1.min(pty2)).max(ptz1.min(ptz2));
                                let ptfar = ptx1.max(ptx2).min(pty1.max(pty2)).min(ptz1.max(ptz2));
                                if ptfar >= ptmin && ptfar > 0.0f32 && ptmin < 40.0f32 { shadow = 1; break 'sh; }
                            }
                        }
                    }
                }
                total += (best_id + 1) * 2 + shadow;
            }
        }
    }
    println!("{}", total);
}
