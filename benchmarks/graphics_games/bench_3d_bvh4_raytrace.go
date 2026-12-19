package main
import "fmt"
func main() {
    const w, h = 1280, 720
    var pMinX, pMinY, pMinZ, pMaxX, pMaxY, pMaxZ [256]float32
    var sqMinX, sqMinY, sqMinZ, sqMaxX, sqMaxY, sqMaxZ [16]float32
    var qMinX, qMinY, qMinZ, qMaxX, qMaxY, qMaxZ [4]float32
    for q := 0; q < 4; q++ {
        qnx, qny, qnz := float32(10000), float32(10000), float32(10000)
        qxx, qxy, qxz := float32(-10000), float32(-10000), float32(-10000)
        qxOff, qzOff := (q&1)*8, ((q>>1)&1)*8
        for s := 0; s < 4; s++ {
            sqIdx := q*4 + s
            snx, sny, snz := float32(10000), float32(10000), float32(10000)
            sxx, sxy, sxz := float32(-10000), float32(-10000), float32(-10000)
            sxOff, szOff := qxOff+(s&1)*4, qzOff+((s>>1)&1)*4
            for k := 0; k < 16; k++ {
                pi := sqIdx*16 + k
                gx, gz := sxOff+(k&3), szOff+((k>>2)&3)
                cx := (float32(gx) - 7.5) * 1.5
                cz := float32(gz)*1.5 + 5.0
                hval := float32(0.8) + float32((gx*7+gz*13)&15)*0.22
                bnx, bxx, bny, bxy, bnz, bxz := cx-0.55, cx+0.55, float32(-1.5), -1.5+hval, cz-0.55, cz+0.55
                pMinX[pi], pMinY[pi], pMinZ[pi] = bnx, bny, bnz
                pMaxX[pi], pMaxY[pi], pMaxZ[pi] = bxx, bxy, bxz
                if bnx < snx { snx = bnx }; if bny < sny { sny = bny }; if bnz < snz { snz = bnz }
                if bxx > sxx { sxx = bxx }; if bxy > sxy { sxy = bxy }; if bxz > sxz { sxz = bxz }
            }
            sqMinX[sqIdx], sqMinY[sqIdx], sqMinZ[sqIdx] = snx, sny, snz
            sqMaxX[sqIdx], sqMaxY[sqIdx], sqMaxZ[sqIdx] = sxx, sxy, sxz
            if snx < qnx { qnx = snx }; if sny < qny { qny = sny }; if snz < qnz { qnz = snz }
            if sxx > qxx { qxx = sxx }; if sxy > qxy { qxy = sxy }; if sxz > qxz { qxz = sxz }
        }
        qMinX[q], qMinY[q], qMinZ[q] = qnx, qny, qnz
        qMaxX[q], qMaxY[q], qMaxZ[q] = qxx, qxy, qxz
    }
    ox, oy, oz := float32(0), float32(3.2), float32(-2.5)
    lx, ly, lz := float32(0.57735), float32(0.70710), float32(-0.40825)
    invLx, invLy, invLz := 1.0/lx, 1.0/ly, 1.0/lz
    rz := float32(1.25); invZ := 1.0 / rz
    var total int64
    for py := 0; py < h; py++ {
        v := 1.0 - ((float32(py)+0.5)/720.0)*2.0
        ry := v*0.65 - 0.14
        invY := float32(10000)
        if !(ry > -0.0001 && ry < 0.0001) { invY = 1.0 / ry }
        for px := 0; px < w; px++ {
            u := ((float32(px)+0.5)/1280.0)*2.0 - 1.0
            rx := u * 1.15
            invX := float32(10000)
            if !(rx > -0.0001 && rx < 0.0001) { invX = 1.0 / rx }
            bestT := float32(120.0)
            bestID := int64(-1)
            for q := 0; q < 4; q++ {
                tx1, tx2 := (qMinX[q]-ox)*invX, (qMaxX[q]-ox)*invX
                ty1, ty2 := (qMinY[q]-oy)*invY, (qMaxY[q]-oy)*invY
                tz1, tz2 := (qMinZ[q]-oz)*invZ, (qMaxZ[q]-oz)*invZ
                tmin, tfar := tx1, tx2; if tx2 < tx1 { tmin, tfar = tx2, tx1 }
                tyn, tyx := ty1, ty2; if ty2 < ty1 { tyn, tyx = ty2, ty1 }
                if tyn > tmin { tmin = tyn }; if tyx < tfar { tfar = tyx }
                tzn, tzx := tz1, tz2; if tz2 < tz1 { tzn, tzx = tz2, tz1 }
                if tzn > tmin { tmin = tzn }; if tzx < tfar { tfar = tzx }
                if tfar >= tmin && tfar > 0 && tmin < bestT {
                    for s := 0; s < 4; s++ {
                        sq := q*4 + s
                        stx1, stx2 := (sqMinX[sq]-ox)*invX, (sqMaxX[sq]-ox)*invX
                        sty1, sty2 := (sqMinY[sq]-oy)*invY, (sqMaxY[sq]-oy)*invY
                        stz1, stz2 := (sqMinZ[sq]-oz)*invZ, (sqMaxZ[sq]-oz)*invZ
                        stmin, stfar := stx1, stx2; if stx2 < stx1 { stmin, stfar = stx2, stx1 }
                        styn, styx := sty1, sty2; if sty2 < sty1 { styn, styx = sty2, sty1 }
                        if styn > stmin { stmin = styn }; if styx < stfar { stfar = styx }
                        stzn, stzx := stz1, stz2; if stz2 < stz1 { stzn, stzx = stz2, stz1 }
                        if stzn > stmin { stmin = stzn }; if stzx < stfar { stfar = stzx }
                        if stfar >= stmin && stfar > 0 && stmin < bestT {
                            for k := 0; k < 16; k++ {
                                pi := sq*16 + k
                                ptx1, ptx2 := (pMinX[pi]-ox)*invX, (pMaxX[pi]-ox)*invX
                                pty1, pty2 := (pMinY[pi]-oy)*invY, (pMaxY[pi]-oy)*invY
                                ptz1, ptz2 := (pMinZ[pi]-oz)*invZ, (pMaxZ[pi]-oz)*invZ
                                ptmin, ptfar := ptx1, ptx2; if ptx2 < ptx1 { ptmin, ptfar = ptx2, ptx1 }
                                ptyn, ptyx := pty1, pty2; if pty2 < pty1 { ptyn, ptyx = pty2, pty1 }
                                if ptyn > ptmin { ptmin = ptyn }; if ptyx < ptfar { ptfar = ptyx }
                                ptzn, ptzx := ptz1, ptz2; if ptz2 < ptz1 { ptzn, ptzx = ptz2, ptz1 }
                                if ptzn > ptmin { ptmin = ptzn }; if ptzx < ptfar { ptfar = ptzx }
                                if ptfar >= ptmin && ptfar > 0 && ptmin < bestT {
                                    th := ptfar; if ptmin > 0 { th = ptmin }
                                    if th < bestT { bestT = th; bestID = int64(pi) }
                                }
                            }
                        }
                    }
                }
            }
            if bestID >= 0 {
                var shadow int64
                hx, hy, hz := ox+rx*bestT+lx*0.01, oy+ry*bestT+ly*0.01, oz+rz*bestT+lz*0.01
                for q := 0; q < 4 && shadow == 0; q++ {
                    tx1, tx2 := (qMinX[q]-hx)*invLx, (qMaxX[q]-hx)*invLx
                    ty1, ty2 := (qMinY[q]-hy)*invLy, (qMaxY[q]-hy)*invLy
                    tz1, tz2 := (qMinZ[q]-hz)*invLz, (qMaxZ[q]-hz)*invLz
                    tmin, tfar := tx1, tx2; if tx2 < tx1 { tmin, tfar = tx2, tx1 }
                    tyn, tyx := ty1, ty2; if ty2 < ty1 { tyn, tyx = ty2, ty1 }
                    if tyn > tmin { tmin = tyn }; if tyx < tfar { tfar = tyx }
                    tzn, tzx := tz1, tz2; if tz2 < tz1 { tzn, tzx = tz2, tz1 }
                    if tzn > tmin { tmin = tzn }; if tzx < tfar { tfar = tzx }
                    if tfar >= tmin && tfar > 0 && tmin < 40.0 {
                        for s := 0; s < 4 && shadow == 0; s++ {
                            sq := q*4 + s
                            for k := 0; k < 16 && shadow == 0; k++ {
                                pi := sq*16 + k
                                ptx1, ptx2 := (pMinX[pi]-hx)*invLx, (pMaxX[pi]-hx)*invLx
                                pty1, pty2 := (pMinY[pi]-hy)*invLy, (pMaxY[pi]-hy)*invLy
                                ptz1, ptz2 := (pMinZ[pi]-hz)*invLz, (pMaxZ[pi]-hz)*invLz
                                ptmin, ptfar := ptx1, ptx2; if ptx2 < ptx1 { ptmin, ptfar = ptx2, ptx1 }
                                ptyn, ptyx := pty1, pty2; if pty2 < pty1 { ptyn, ptyx = pty2, pty1 }
                                if ptyn > ptmin { ptmin = ptyn }; if ptyx < ptfar { ptfar = ptyx }
                                ptzn, ptzx := ptz1, ptz2; if ptz2 < ptz1 { ptzn, ptzx = ptz2, ptz1 }
                                if ptzn > ptmin { ptmin = ptzn }; if ptzx < ptfar { ptfar = ptzx }
                                if ptfar >= ptmin && ptfar > 0 && ptmin < 40.0 { shadow = 1 }
                            }
                        }
                    }
                }
                total += (bestID+1)*2 + shadow
            }
        }
    }
    fmt.Println(total)
}
