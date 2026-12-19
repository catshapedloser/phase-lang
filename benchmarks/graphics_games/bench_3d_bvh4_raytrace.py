def main():
    w, h = 1280, 720
    p_min_x, p_min_y, p_min_z = [0.0]*256, [0.0]*256, [0.0]*256
    p_max_x, p_max_y, p_max_z = [0.0]*256, [0.0]*256, [0.0]*256
    sq_min_x, sq_min_y, sq_min_z = [0.0]*16, [0.0]*16, [0.0]*16
    sq_max_x, sq_max_y, sq_max_z = [0.0]*16, [0.0]*16, [0.0]*16
    q_min_x, q_min_y, q_min_z = [0.0]*4, [0.0]*4, [0.0]*4
    q_max_x, q_max_y, q_max_z = [0.0]*4, [0.0]*4, [0.0]*4
    for q in range(4):
        qnx = qny = qnz = 10000.0; qxx = qxy = qxz = -10000.0
        qx_off, qz_off = (q & 1) * 8, ((q >> 1) & 1) * 8
        for s in range(4):
            sq = q * 4 + s
            snx = sny = snz = 10000.0; sxx = sxy = sxz = -10000.0
            sx_off, sz_off = qx_off + (s & 1) * 4, qz_off + ((s >> 1) & 1) * 4
            for k in range(16):
                pi = sq * 16 + k; gx, gz = sx_off + (k & 3), sz_off + ((k >> 2) & 3)
                cx, cz = (gx - 7.5) * 1.5, gz * 1.5 + 5.0
                hval = 0.8 + ((gx * 7 + gz * 13) & 15) * 0.22
                bnx, bxx, bny, bxy, bnz, bxz = cx - 0.55, cx + 0.55, -1.5, -1.5 + hval, cz - 0.55, cz + 0.55
                p_min_x[pi], p_min_y[pi], p_min_z[pi] = bnx, bny, bnz
                p_max_x[pi], p_max_y[pi], p_max_z[pi] = bxx, bxy, bxz
                if bnx < snx: snx = bnx
                if bny < sny: sny = bny
                if bnz < snz: snz = bnz
                if bxx > sxx: sxx = bxx
                if bxy > sxy: sxy = bxy
                if bxz > sxz: sxz = bxz
            sq_min_x[sq], sq_min_y[sq], sq_min_z[sq] = snx, sny, snz
            sq_max_x[sq], sq_max_y[sq], sq_max_z[sq] = sxx, sxy, sxz
            if snx < qnx: qnx = snx
            if sny < qny: qny = sny
            if snz < qnz: qnz = snz
            if sxx > qxx: qxx = sxx
            if sxy > qxy: qxy = sxy
            if sxz > qxz: qxz = sxz
        q_min_x[q], q_min_y[q], q_min_z[q] = qnx, qny, qnz
        q_max_x[q], q_max_y[q], q_max_z[q] = qxx, qxy, qxz
    ox, oy, oz = 0.0, 3.2, -2.5
    lx, ly, lz = 0.57735, 0.70710, -0.40825
    inv_lx, inv_ly, inv_lz = 1.0/lx, 1.0/ly, 1.0/lz
    rz, inv_z = 1.25, 1.0/1.25
    total = 0
    for py in range(h):
        v = 1.0 - ((py + 0.5) / 720.0) * 2.0
        ry = v * 0.65 - 0.14
        inv_y = 10000.0 if (-0.0001 < ry < 0.0001) else (1.0 / ry)
        for px in range(w):
            u = ((px + 0.5) / 1280.0) * 2.0 - 1.0
            rx = u * 1.15
            inv_x = 10000.0 if (-0.0001 < rx < 0.0001) else (1.0 / rx)
            best_t, best_id = 120.0, -1
            for q in range(4):
                tx1, tx2 = (q_min_x[q]-ox)*inv_x, (q_max_x[q]-ox)*inv_x
                ty1, ty2 = (q_min_y[q]-oy)*inv_y, (q_max_y[q]-oy)*inv_y
                tz1, tz2 = (q_min_z[q]-oz)*inv_z, (q_max_z[q]-oz)*inv_z
                tmin = max(min(tx1, tx2), min(ty1, ty2), min(tz1, tz2))
                tfar = min(max(tx1, tx2), max(ty1, ty2), max(tz1, tz2))
                if tfar >= tmin and tfar > 0.0 and tmin < best_t:
                    for s in range(4):
                        sq = q * 4 + s
                        stx1, stx2 = (sq_min_x[sq]-ox)*inv_x, (sq_max_x[sq]-ox)*inv_x
                        sty1, sty2 = (sq_min_y[sq]-oy)*inv_y, (sq_max_y[sq]-oy)*inv_y
                        stz1, stz2 = (sq_min_z[sq]-oz)*inv_z, (sq_max_z[sq]-oz)*inv_z
                        stmin = max(min(stx1, stx2), min(sty1, sty2), min(stz1, stz2))
                        stfar = min(max(stx1, stx2), max(sty1, sty2), max(stz1, stz2))
                        if stfar >= stmin and stfar > 0.0 and stmin < best_t:
                            for k in range(16):
                                pi = sq * 16 + k
                                ptx1, ptx2 = (p_min_x[pi]-ox)*inv_x, (p_max_x[pi]-ox)*inv_x
                                pty1, pty2 = (p_min_y[pi]-oy)*inv_y, (p_max_y[pi]-oy)*inv_y
                                ptz1, ptz2 = (p_min_z[pi]-oz)*inv_z, (p_max_z[pi]-oz)*inv_z
                                ptmin = max(min(ptx1, ptx2), min(pty1, pty2), min(ptz1, ptz2))
                                ptfar = min(max(ptx1, ptx2), max(pty1, pty2), max(ptz1, ptz2))
                                if ptfar >= ptmin and ptfar > 0.0 and ptmin < best_t:
                                    th = ptmin if ptmin > 0.0 else ptfar
                                    if th < best_t: best_t, best_id = th, pi
            if best_id >= 0:
                shadow = 0
                hx, hy, hz = ox + rx*best_t + lx*0.01, oy + ry*best_t + ly*0.01, oz + rz*best_t + lz*0.01
                for q in range(4):
                    if shadow: break
                    tx1, tx2 = (q_min_x[q]-hx)*inv_lx, (q_max_x[q]-hx)*inv_lx
                    ty1, ty2 = (q_min_y[q]-hy)*inv_ly, (q_max_y[q]-hy)*inv_ly
                    tz1, tz2 = (q_min_z[q]-hz)*inv_lz, (q_max_z[q]-hz)*inv_lz
                    tmin = max(min(tx1, tx2), min(ty1, ty2), min(tz1, tz2))
                    tfar = min(max(tx1, tx2), max(ty1, ty2), max(tz1, tz2))
                    if tfar >= tmin and tfar > 0.0 and tmin < 40.0:
                        for s in range(4):
                            if shadow: break
                            sq = q * 4 + s
                            for k in range(16):
                                pi = sq * 16 + k
                                ptx1, ptx2 = (p_min_x[pi]-hx)*inv_lx, (p_max_x[pi]-hx)*inv_lx
                                pty1, pty2 = (p_min_y[pi]-hy)*inv_ly, (p_max_y[pi]-hy)*inv_ly
                                ptz1, ptz2 = (p_min_z[pi]-hz)*inv_lz, (p_max_z[pi]-hz)*inv_lz
                                ptmin = max(min(ptx1, ptx2), min(pty1, pty2), min(ptz1, ptz2))
                                ptfar = min(max(ptx1, ptx2), max(pty1, pty2), max(ptz1, ptz2))
                                if ptfar >= ptmin and ptfar > 0.0 and ptmin < 40.0:
                                    shadow = 1; break
                total += (best_id + 1) * 2 + shadow
    print(total)
if __name__ == "__main__":
    main()
