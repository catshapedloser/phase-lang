import Foundation

let W = 640
let H = 360
let N_PIX = W * H

@inline(__always)
func clampF64(_ x: Double, _ lo: Double, _ hi: Double) -> Double {
    if x < lo { return lo }
    if x > hi { return hi }
    return x
}

@inline(__always)
func smin(_ a: Double, _ b: Double, _ k: Double) -> Double {
    let diff = a - b
    let absD = diff < 0.0 ? -diff : diff
    let hRaw = k - absD
    let h = hRaw > 0.0 ? hRaw / k : 0.0
    let m = a < b ? a : b
    return m - h * h * k * 0.25
}

@inline(__always)
func sdfMetal(_ px: Double, _ py: Double, _ pz: Double) -> Double {
    let qx = px
    let qy = py - 1.32
    let qz = pz
    let ty = 0.8 * qy - 0.6 * qz
    let tz = 0.6 * qy + 0.8 * qz
    let tx = 0.96 * qx - 0.28 * ty
    let ty2 = 0.28 * qx + 0.96 * ty
    let qXZ = (tx * tx + tz * tz).squareRoot() - 0.86
    let dTorus = (qXZ * qXZ + ty2 * ty2).squareRoot() - 0.25
    let dCore = (qx * qx + qy * qy + qz * qz).squareRoot() - 0.50
    return smin(dTorus, dCore, 0.45)
}

@inline(__always)
func sdfC1(_ px: Double, _ py: Double, _ pz: Double) -> Double {
    let dx = px + 1.38
    let dy = py - 0.72
    let dz = pz - 0.65
    return (dx * dx + dy * dy + dz * dz).squareRoot() - 0.34
}

@inline(__always)
func sdfC2(_ px: Double, _ py: Double, _ pz: Double) -> Double {
    let dx = px - 1.42
    let dy = py - 0.68
    let dz = pz - 0.55
    return (dx * dx + dy * dy + dz * dz).squareRoot() - 0.32
}

@inline(__always)
func sdfScene(_ px: Double, _ py: Double, _ pz: Double) -> Double {
    var d = py
    let by = py - 1.32
    let bs = px * px + by * by + pz * pz
    if bs > 5.76 {
        let db = bs.squareRoot() - 2.05
        return db < d ? db : d
    }
    let dm = sdfMetal(px, py, pz)
    if dm < d { d = dm }
    let d1 = sdfC1(px, py, pz)
    if d1 < d { d = d1 }
    let d2 = sdfC2(px, py, pz)
    if d2 < d { d = d2 }
    return d
}

@inline(__always)
func sceneMat(_ px: Double, _ py: Double, _ pz: Double) -> Int64 {
    var d = py
    var mat: Int64 = 0
    let dm = sdfMetal(px, py, pz)
    if dm < d { d = dm; mat = 1 }
    let d1 = sdfC1(px, py, pz)
    if d1 < d { d = d1; mat = 2 }
    let d2 = sdfC2(px, py, pz)
    if d2 < d { mat = 3 }
    return mat
}

@inline(__always)
func acesGamma(_ x: Double) -> Double {
    let cx = x > 0.0 ? x : 0.0
    let num = cx * (2.51 * cx + 0.03)
    let den = cx * (2.43 * cx + 0.59) + 0.14
    return clampF64(num / den, 0.0, 1.0).squareRoot()
}

@inline(__always)
func checkerDark(_ px: Double, _ pz: Double) -> Int64 {
    let s = floor(px * 1.25) + floor(pz * 1.25)
    let halfS = floor(s * 0.5)
    let rem = s - 2.0 * halfS
    return rem < 0.5 ? 1 : 0
}

@inline(__always)
func softShadow(_ ox: Double, _ oy: Double, _ oz: Double, _ lx: Double, _ ly: Double, _ lz: Double) -> Double {
    var sh = 1.0
    var st = 0.08
    for _ in 0..<6 {
        let sd = sdfScene(ox + lx * st, oy + ly * st, oz + lz * st)
        if sd < 0.003 { return 0.0 }
        let cand = 8.0 * sd / st
        if cand < sh { sh = cand }
        st += clampF64(sd, 0.10, 0.85)
        if st > 6.5 { break }
    }
    return clampF64(sh, 0.0, 1.0)
}

@inline(__always)
func calcAO(_ px: Double, _ py: Double, _ pz: Double, _ nx: Double, _ ny: Double, _ nz: Double) -> Double {
    let dd1 = sdfScene(px + nx * 0.06, py + ny * 0.06, pz + nz * 0.06)
    let dd2 = sdfScene(px + nx * 0.22, py + ny * 0.22, pz + nz * 0.22)
    let ao = (0.06 - dd1) + (0.22 - dd2) * 0.65
    return clampF64(1.0 - 2.4 * ao, 0.08, 1.0)
}

func renderSDF(_ fbR: inout [UInt8], _ fbG: inout [UInt8], _ fbB: inout [UInt8]) {
    let rox = 0.0
    let roy = 1.85
    let roz = 4.6

    let fy = 1.12 - roy
    let fz = 0.0 - roz
    let invF = 1.0 / (fy * fy + fz * fz).squareRoot()
    let wwy = fy * invF
    let wwz = fz * invF
    let vy = -wwz
    let vz = wwy
    let fl = 1.85

    let invL = 1.0 / (0.58 * 0.58 + 0.72 * 0.72 + 0.38 * 0.38).squareRoot()
    let lx = 0.58 * invL
    let ly = 0.72 * invL
    let lz = 0.38 * invL

    fbR.withUnsafeMutableBufferPointer { rBuf in
        fbG.withUnsafeMutableBufferPointer { gBuf in
            fbB.withUnsafeMutableBufferPointer { bBuf in
                for y in 0..<H {
                    let v = (360.0 - 2.0 * (Double(y) + 0.5)) / 360.0
                    for x in 0..<W {
                        let u = (2.0 * (Double(x) + 0.5) - 640.0) / 360.0
                        let rx = u
                        let ry = v * vy + fl * wwy
                        let rz = v * vz + fl * wwz
                        let invR = 1.0 / (rx * rx + ry * ry + rz * rz).squareRoot()
                        let rdx = rx * invR
                        let rdy = ry * invR
                        let rdz = rz * invR

                        var t = 0.0
                        var hit: Int64 = 0

                        for _ in 0..<20 {
                            let px = rox + rdx * t
                            let py = roy + rdy * t
                            let pz = roz + rdz * t
                            let d = sdfScene(px, py, pz)
                            if d < 0.004 {
                                hit = 1
                                break
                            }
                            t += d
                            if t > 14.0 { break }
                        }

                        if hit == 0 && rdy < -0.002 {
                            let tFl = -roy / rdy
                            if tFl > 0.0 && tFl < 38.0 {
                                t = tFl
                                hit = 1
                            }
                        }

                        let tSky = clampF64(rdy * 0.85 + 0.15, 0.0, 1.0)
                        let ay = rdy < 0.0 ? -rdy : rdy
                        let hz = 1.0 - clampF64(ay * 4.5, 0.0, 1.0)
                        let hz2 = hz * hz
                        let sdRaw = rdx * lx + rdy * ly + rdz * lz
                        let sd = sdRaw > 0.0 ? sdRaw : 0.0
                        let s2 = sd * sd
                        let s4 = s2 * s2
                        let s8 = s4 * s4
                        let s16 = s8 * s8
                        let s32 = s16 * s16
                        let s64 = s32 * s32
                        let sunK = s8 * 0.18 + s64 * 1.8

                        let skr = 0.11 * (1.0 - tSky) + 0.015 * tSky + 0.34 * hz2 + 1.35 * sunK
                        let skg = 0.08 * (1.0 - tSky) + 0.030 * tSky + 0.15 * hz2 + 0.88 * sunK
                        let skb = 0.20 * (1.0 - tSky) + 0.110 * tSky + 0.22 * hz2 + 0.52 * sunK

                        var cr = skr
                        var cg = skg
                        var cb = skb

                        let tMax = hit == 1 ? t : 14.0
                        let tc1 = clampF64((-1.38 - rox) * rdx + (0.72 - roy) * rdy + (0.65 - roz) * rdz, 0.0, tMax)
                        let vc1x = rox + rdx * tc1 + 1.38
                        let vc1y = roy + rdy * tc1 - 0.72
                        let vc1z = roz + rdz * tc1 - 0.65
                        let g1 = 0.085 / (0.07 + (vc1x * vc1x + vc1y * vc1y + vc1z * vc1z) * 5.2)

                        let tc2 = clampF64((1.42 - rox) * rdx + (0.68 - roy) * rdy + (0.55 - roz) * rdz, 0.0, tMax)
                        let vc2x = rox + rdx * tc2 - 1.42
                        let vc2y = roy + rdy * tc2 - 0.68
                        let vc2z = roz + rdz * tc2 - 0.55
                        let g2 = 0.085 / (0.07 + (vc2x * vc2x + vc2y * vc2y + vc2z * vc2z) * 5.2)

                        let glowR = g2 * 1.65 + g1 * 0.08
                        let glowG = g1 * 1.18 + g2 * 0.22
                        let glowB = g1 * 1.68 + g2 * 0.62

                        if hit == 1 {
                            let px = rox + rdx * t
                            let py = roy + rdy * t
                            let pz = roz + rdz * t

                            let mat: Int64 = py < 0.006 ? 0 : sceneMat(px, py, pz)
                            var nx = 0.0
                            var ny = 1.0
                            var nz = 0.0
                            if mat != 0 {
                                let eps = 0.0012
                                let e1 = sdfScene(px + eps, py - eps, pz - eps)
                                let e2 = sdfScene(px - eps, py - eps, pz + eps)
                                let e3 = sdfScene(px - eps, py + eps, pz - eps)
                                let e4 = sdfScene(px + eps, py + eps, pz + eps)
                                let nxRaw = e1 - e2 - e3 + e4
                                let nyRaw = -e1 - e2 + e3 + e4
                                let nzRaw = -e1 + e2 - e3 + e4
                                let invN = 1.0 / (nxRaw * nxRaw + nyRaw * nyRaw + nzRaw * nzRaw).squareRoot()
                                nx = nxRaw * invN
                                ny = nyRaw * invN
                                nz = nzRaw * invN
                            }

                            var ar = 0.44
                            var ag = 0.43
                            var ab = 0.47
                            var er = 0.0
                            var eg = 0.0
                            var eb = 0.0
                            var reflK = 0.48
                            var specK = 0.55

                            if mat == 0 {
                                if checkerDark(px, pz) == 1 {
                                    ar = 0.035; ag = 0.042; ab = 0.068
                                }
                            } else if mat == 1 {
                                ar = 0.88; ag = 0.58; ab = 0.30
                                reflK = 0.68; specK = 1.65
                            } else if mat == 2 {
                                ar = 0.12; ag = 0.88; ab = 1.00
                                er = 0.18; eg = 1.25; eb = 1.65
                                reflK = 0.38; specK = 1.30
                            } else {
                                ar = 1.00; ag = 0.22; ab = 0.54
                                er = 1.60; eg = 0.26; eb = 0.68
                                reflK = 0.38; specK = 1.30
                            }

                            let r2XZ = px * px + pz * pz
                            var sh = 1.0
                            var occ = 1.0
                            if mat != 0 || r2XZ < 16.0 {
                                sh = softShadow(px + nx * 0.01, py + ny * 0.01, pz + nz * 0.01, lx, ly, lz)
                                occ = calcAO(px, py, pz, nx, ny, nz)
                            }

                            let ndotlRaw = nx * lx + ny * ly + nz * lz
                            let ndotl = ndotlRaw > 0.0 ? ndotlRaw : 0.0

                            let hx = lx - rdx
                            let hy = ly - rdy
                            let hzV = lz - rdz
                            let invH = 1.0 / (hx * hx + hy * hy + hzV * hzV).squareRoot()
                            let nhRaw = (nx * hx + ny * hy + nz * hzV) * invH
                            let nh = nhRaw > 0.0 ? nhRaw : 0.0
                            let sp2 = nh * nh
                            let sp4 = sp2 * sp2
                            let sp8 = sp4 * sp4
                            let sp16 = sp8 * sp8
                            let sp32 = sp16 * sp16

                            let ndotv = clampF64(-(nx * rdx + ny * rdy + nz * rdz), 0.0, 1.0)
                            let f1 = 1.0 - ndotv
                            let f2 = f1 * f1
                            let fresnel = f2 * f2 * f1

                            let sunD = ndotl * sh
                            let skyAmb = (0.5 + 0.5 * ny) * occ

                            var lr = ar * (sunD * 1.35 + skyAmb * 0.14) + sp32 * sh * specK * 1.4 + er
                            var lg = ag * (sunD * 1.22 + skyAmb * 0.16) + sp32 * sh * specK * 1.15 + eg
                            var lb = ab * (sunD * 1.05 + skyAmb * 0.28) + sp32 * sh * specK * 0.90 + eb

                            let p1x = -1.38 - px
                            let p1y = 0.72 - py
                            let p1z = 0.65 - pz
                            let d1Sq = p1x * p1x + p1y * p1y + p1z * p1z
                            let invP1 = 1.0 / (d1Sq + 0.0001).squareRoot()
                            let nl1Raw = (nx * p1x + ny * p1y + nz * p1z) * invP1
                            let nl1 = nl1Raw > 0.0 ? nl1Raw : 0.0
                            let att1 = nl1 / (0.28 + d1Sq * 0.72)

                            let p2x = 1.42 - px
                            let p2y = 0.68 - py
                            let p2z = 0.55 - pz
                            let d2Sq = p2x * p2x + p2y * p2y + p2z * p2z
                            let invP2 = 1.0 / (d2Sq + 0.0001).squareRoot()
                            let nl2Raw = (nx * p2x + ny * p2y + nz * p2z) * invP2
                            let nl2 = nl2Raw > 0.0 ? nl2Raw : 0.0
                            let att2 = nl2 / (0.28 + d2Sq * 0.72)

                            lr += ar * (att1 * 0.22 + att2 * 1.85) + 0.55 * fresnel * occ
                            lg += ag * (att1 * 1.45 + att2 * 0.30) + 0.72 * fresnel * occ
                            lb += ab * (att1 * 1.90 + att2 * 0.75) + 1.15 * fresnel * occ

                            let rdotn = rdx * nx + rdy * ny + rdz * nz
                            let refx = rdx - 2.0 * rdotn * nx
                            let refy = rdy - 2.0 * rdotn * ny
                            let refz = rdz - 2.0 * rdotn * nz

                            let rtSky = clampF64(refy * 0.85 + 0.15, 0.0, 1.0)
                            let rayAbs = refy < 0.0 ? -refy : refy
                            let rhz = 1.0 - clampF64(rayAbs * 4.5, 0.0, 1.0)
                            let rhz2 = rhz * rhz
                            let rsdRaw = refx * lx + refy * ly + refz * lz
                            let rsd = rsdRaw > 0.0 ? rsdRaw : 0.0
                            let rs2 = rsd * rsd
                            let rs4 = rs2 * rs2
                            let rs8 = rs4 * rs4
                            let rs16 = rs8 * rs8
                            let rs32 = rs16 * rs16
                            let rs64 = rs32 * rs32
                            let rsun = rs8 * 0.18 + rs64 * 1.8

                            var rr = 0.11 * (1.0 - rtSky) + 0.015 * rtSky + 0.34 * rhz2 + 1.35 * rsun
                            var rg = 0.08 * (1.0 - rtSky) + 0.030 * rtSky + 0.15 * rhz2 + 0.88 * rsun
                            var rb = 0.20 * (1.0 - rtSky) + 0.110 * rtSky + 0.22 * rhz2 + 0.52 * rsun

                            if refy < -0.002 {
                                let trFl = -py / refy
                                if trFl > 0.0 && trFl < 24.0 {
                                    let rfx = px + refx * trFl
                                    let rfz = pz + refz * trFl
                                    if checkerDark(rfx, rfz) == 1 {
                                        rr = 0.04; rg = 0.05; rb = 0.08
                                    } else {
                                        rr = 0.38; rg = 0.37; rb = 0.40
                                    }
                                }
                            } else {
                                let rtcM = clampF64((0.0 - px) * refx + (1.32 - py) * refy + (0.0 - pz) * refz, 0.0, 10.0)
                                let rmx = px + refx * rtcM
                                let rmy = py + refy * rtcM - 1.32
                                let rmz = pz + refz * rtcM
                                let rmD2 = rmx * rmx + rmy * rmy + rmz * rmz
                                if rmD2 < 1.35 {
                                    let wM = 1.0 - rmD2 / 1.35
                                    rr = rr * (1.0 - wM) + 0.92 * wM
                                    rg = rg * (1.0 - wM) + 0.62 * wM
                                    rb = rb * (1.0 - wM) + 0.34 * wM
                                }
                                let rtc1 = clampF64((-1.38 - px) * refx + (0.72 - py) * refy + (0.65 - pz) * refz, 0.0, 10.0)
                                let rc1x = px + refx * rtc1 + 1.38
                                let rc1y = py + refy * rtc1 - 0.72
                                let rc1z = pz + refz * rtc1 - 0.65
                                let rg1 = 0.24 / (0.08 + (rc1x * rc1x + rc1y * rc1y + rc1z * rc1z) * 4.2)

                                let rtc2 = clampF64((1.42 - px) * refx + (0.68 - py) * refy + (0.55 - pz) * refz, 0.0, 10.0)
                                let rc2x = px + refx * rtc2 - 1.42
                                let rc2y = py + refy * rtc2 - 0.68
                                let rc2z = pz + refz * rtc2 - 0.55
                                let rg2 = 0.24 / (0.08 + (rc2x * rc2x + rc2y * rc2y + rc2z * rc2z) * 4.2)

                                rr += rg2 * 1.55 + rg1 * 0.12
                                rg += rg1 * 1.25 + rg2 * 0.22
                                rb += rg1 * 1.65 + rg2 * 0.62
                            }

                            let rmix = reflK * (0.35 + 0.65 * fresnel)
                            lr = lr * (1.0 - rmix) + rr * rmix
                            lg = lg * (1.0 - rmix) + rg * rmix
                            lb = lb * (1.0 - rmix) + rb * rmix

                            let fog = 1.0 / (1.0 + t * t * 0.0055)
                            cr = lr * fog + skr * (1.0 - fog)
                            cg = lg * fog + skg * (1.0 - fog)
                            cb = lb * fog + skb * (1.0 - fog)
                        }

                        let idx = y * W + x
                        rBuf[idx] = UInt8(acesGamma(cr + glowR) * 255.0)
                        gBuf[idx] = UInt8(acesGamma(cg + glowG) * 255.0)
                        bBuf[idx] = UInt8(acesGamma(cb + glowB) * 255.0)
                    }
                }
            }
        }
    }
}

var fbR = [UInt8](repeating: 0, count: N_PIX)
var fbG = [UInt8](repeating: 0, count: N_PIX)
var fbB = [UInt8](repeating: 0, count: N_PIX)
renderSDF(&fbR, &fbG, &fbB)
var checksum: Int64 = 0
for i in 0..<N_PIX {
    let w = Int64(i % 7) + 1
    checksum += (Int64(fbR[i]) * 3 + Int64(fbG[i]) * 5 + Int64(fbB[i]) * 7) * w
}
print(checksum)
