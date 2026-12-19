import Foundation
let w = 1280, h = 720
var pMinX = [Float](repeating: 0, count: 256), pMinY = [Float](repeating: 0, count: 256), pMinZ = [Float](repeating: 0, count: 256)
var pMaxX = [Float](repeating: 0, count: 256), pMaxY = [Float](repeating: 0, count: 256), pMaxZ = [Float](repeating: 0, count: 256)
var sqMinX = [Float](repeating: 0, count: 16), sqMinY = [Float](repeating: 0, count: 16), sqMinZ = [Float](repeating: 0, count: 16)
var sqMaxX = [Float](repeating: 0, count: 16), sqMaxY = [Float](repeating: 0, count: 16), sqMaxZ = [Float](repeating: 0, count: 16)
var qMinX = [Float](repeating: 0, count: 4), qMinY = [Float](repeating: 0, count: 4), qMinZ = [Float](repeating: 0, count: 4)
var qMaxX = [Float](repeating: 0, count: 4), qMaxY = [Float](repeating: 0, count: 4), qMaxZ = [Float](repeating: 0, count: 4)
for q in 0..<4 {
    var qnx: Float = 10000, qny: Float = 10000, qnz: Float = 10000, qxx: Float = -10000, qxy: Float = -10000, qxz: Float = -10000
    let qxOff = (q & 1) * 8, qzOff = ((q >> 1) & 1) * 8
    for s in 0..<4 {
        let sqIdx = q * 4 + s
        var snx: Float = 10000, sny: Float = 10000, snz: Float = 10000, sxx: Float = -10000, sxy: Float = -10000, sxz: Float = -10000
        let sxOff = qxOff + (s & 1) * 4, szOff = qzOff + ((s >> 1) & 1) * 4
        for k in 0..<16 {
            let pi = sqIdx * 16 + k
            let gx = sxOff + (k & 3), gz = szOff + ((k >> 2) & 3)
            let cx = (Float(gx) - 7.5) * 1.5, cz = Float(gz) * 1.5 + 5.0
            let hval: Float = 0.8 + Float((gx * 7 + gz * 13) & 15) * 0.22
            let bnx = cx - 0.55, bxx = cx + 0.55, bny: Float = -1.5, bxy = -1.5 + hval, bnz = cz - 0.55, bxz = cz + 0.55
            pMinX[pi] = bnx; pMinY[pi] = bny; pMinZ[pi] = bnz; pMaxX[pi] = bxx; pMaxY[pi] = bxy; pMaxZ[pi] = bxz
            if bnx < snx { snx = bnx }; if bny < sny { sny = bny }; if bnz < snz { snz = bnz }
            if bxx > sxx { sxx = bxx }; if bxy > sxy { sxy = bxy }; if bxz > sxz { sxz = bxz }
        }
        sqMinX[sqIdx] = snx; sqMinY[sqIdx] = sny; sqMinZ[sqIdx] = snz; sqMaxX[sqIdx] = sxx; sqMaxY[sqIdx] = sxy; sqMaxZ[sqIdx] = sxz
        if snx < qnx { qnx = snx }; if sny < qny { qny = sny }; if snz < qnz { qnz = snz }
        if sxx > qxx { qxx = sxx }; if sxy > qxy { qxy = sxy }; if sxz > qxz { qxz = sxz }
    }
    qMinX[q] = qnx; qMinY[q] = qny; qMinZ[q] = qnz; qMaxX[q] = qxx; qMaxY[q] = qxy; qMaxZ[q] = qxz
}
let ox: Float = 0, oy: Float = 3.2, oz: Float = -2.5
let lx: Float = 0.57735, ly: Float = 0.70710, lz: Float = -0.40825
let invLx = 1.0 / lx, invLy = 1.0 / ly, invLz = 1.0 / lz
let rz: Float = 1.25, invZ: Float = 1.0 / 1.25
var total: Int64 = 0
for py in 0..<h {
    let v: Float = 1.0 - ((Float(py) + 0.5) / 720.0) * 2.0
    let ry = v * 0.65 - 0.14
    let invY: Float = (ry > -0.0001 && ry < 0.0001) ? 10000.0 : (1.0 / ry)
    for px in 0..<w {
        let u: Float = ((Float(px) + 0.5) / 1280.0) * 2.0 - 1.0
        let rx = u * 1.15
        let invX: Float = (rx > -0.0001 && rx < 0.0001) ? 10000.0 : (1.0 / rx)
        var bestT: Float = 120.0
        var bestId: Int64 = -1
        for q in 0..<4 {
            let tx1 = (qMinX[q] - ox) * invX, tx2 = (qMaxX[q] - ox) * invX
            let ty1 = (qMinY[q] - oy) * invY, ty2 = (qMaxY[q] - oy) * invY
            let tz1 = (qMinZ[q] - oz) * invZ, tz2 = (qMaxZ[q] - oz) * invZ
            let tmin = max(min(tx1, tx2), max(min(ty1, ty2), min(tz1, tz2)))
            let tfar = min(max(tx1, tx2), min(max(ty1, ty2), max(tz1, tz2)))
            if tfar >= tmin && tfar > 0 && tmin < bestT {
                for s in 0..<4 {
                    let sq = q * 4 + s
                    let stx1 = (sqMinX[sq] - ox) * invX, stx2 = (sqMaxX[sq] - ox) * invX
                    let sty1 = (sqMinY[sq] - oy) * invY, sty2 = (sqMaxY[sq] - oy) * invY
                    let stz1 = (sqMinZ[sq] - oz) * invZ, stz2 = (sqMaxZ[sq] - oz) * invZ
                    let stmin = max(min(stx1, stx2), max(min(sty1, sty2), min(stz1, stz2)))
                    let stfar = min(max(stx1, stx2), min(max(sty1, sty2), max(stz1, stz2)))
                    if stfar >= stmin && stfar > 0 && stmin < bestT {
                        for k in 0..<16 {
                            let pi = sq * 16 + k
                            let ptx1 = (pMinX[pi] - ox) * invX, ptx2 = (pMaxX[pi] - ox) * invX
                            let pty1 = (pMinY[pi] - oy) * invY, pty2 = (pMaxY[pi] - oy) * invY
                            let ptz1 = (pMinZ[pi] - oz) * invZ, ptz2 = (pMaxZ[pi] - oz) * invZ
                            let ptmin = max(min(ptx1, ptx2), max(min(pty1, pty2), min(ptz1, ptz2)))
                            let ptfar = min(max(ptx1, ptx2), min(max(pty1, pty2), max(ptz1, ptz2)))
                            if ptfar >= ptmin && ptfar > 0 && ptmin < bestT {
                                let th = ptmin > 0 ? ptmin : ptfar
                                if th < bestT { bestT = th; bestId = Int64(pi) }
                            }
                        }
                    }
                }
            }
        }
        if bestId >= 0 {
            var shadow: Int64 = 0
            let hx = ox + rx * bestT + lx * 0.01, hy = oy + ry * bestT + ly * 0.01, hz = oz + rz * bestT + lz * 0.01
            outer: for q in 0..<4 {
                let tx1 = (qMinX[q] - hx) * invLx, tx2 = (qMaxX[q] - hx) * invLx
                let ty1 = (qMinY[q] - hy) * invLy, ty2 = (qMaxY[q] - hy) * invLy
                let tz1 = (qMinZ[q] - hz) * invLz, tz2 = (qMaxZ[q] - hz) * invLz
                let tmin = max(min(tx1, tx2), max(min(ty1, ty2), min(tz1, tz2)))
                let tfar = min(max(tx1, tx2), min(max(ty1, ty2), max(tz1, tz2)))
                if tfar >= tmin && tfar > 0 && tmin < 40.0 {
                    for s in 0..<4 {
                        let sq = q * 4 + s
                        for k in 0..<16 {
                            let pi = sq * 16 + k
                            let ptx1 = (pMinX[pi] - hx) * invLx, ptx2 = (pMaxX[pi] - hx) * invLx
                            let pty1 = (pMinY[pi] - hy) * invLy, pty2 = (pMaxY[pi] - hy) * invLy
                            let ptz1 = (pMinZ[pi] - hz) * invLz, ptz2 = (pMaxZ[pi] - hz) * invLz
                            let ptmin = max(min(ptx1, ptx2), max(min(pty1, pty2), min(ptz1, ptz2)))
                            let ptfar = min(max(ptx1, ptx2), min(max(pty1, pty2), max(ptz1, ptz2)))
                            if ptfar >= ptmin && ptfar > 0 && ptmin < 40.0 { shadow = 1; break outer }
                        }
                    }
                }
            }
            total += (bestId + 1) * 2 + shadow
        }
    }
}
print(total)
