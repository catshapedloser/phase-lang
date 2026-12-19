import Foundation

@inline(__always)
func clampF64(_ x: Double, _ lo: Double, _ hi: Double) -> Double {
    if x < lo { return lo }
    if x > hi { return hi }
    return x
}

@inline(__always)
func absF64(_ x: Double) -> Double {
    return x < 0.0 ? -x : x
}

@inline(__always)
func lerpF64(_ a: Double, _ b: Double, _ t: Double) -> Double {
    return a + (b - a) * t
}

@inline(__always)
func acesGamma(_ x: Double) -> Double {
    let cx = x > 0.0 ? x : 0.0
    let num = cx * (2.51 * cx + 0.03)
    let den = cx * (2.43 * cx + 0.59) + 0.14
    let mapped = clampF64(num / den, 0.0, 1.0)
    return mapped.squareRoot()
}

@inline(__always)
func hitSphere(
    _ ox: Double, _ oy: Double, _ oz: Double,
    _ dx: Double, _ dy: Double, _ dz: Double,
    _ cx: Double, _ cy: Double, _ cz: Double,
    _ r: Double, _ tMax: Double
) -> Double {
    let ocx = ox - cx
    let ocy = oy - cy
    let ocz = oz - cz
    let b = ocx * dx + ocy * dy + ocz * dz
    let c = ocx * ocx + ocy * ocy + ocz * ocz - r * r
    let disc = b * b - c
    if disc <= 0.0 { return -1.0 }
    let sq = disc.squareRoot()
    let t0 = -b - sq
    if t0 > 0.001 && t0 < tMax { return t0 }
    let t1 = -b + sq
    if t1 > 0.001 && t1 < tMax { return t1 }
    return -1.0
}

@inline(__always)
func inShadow(
    _ ox: Double, _ oy: Double, _ oz: Double,
    _ lx: Double, _ ly: Double, _ lz: Double,
    _ maxDist: Double
) -> Double {
    if hitSphere(ox, oy, oz, lx, ly, lz, 0.05, 0.38, -0.55, 1.38, maxDist) > 0.0 { return 0.18 }
    if hitSphere(ox, oy, oz, lx, ly, lz, -2.05, 0.05, 0.95, 1.05, maxDist) > 0.0 { return 0.58 }
    if hitSphere(ox, oy, oz, lx, ly, lz, 2.10, -0.02, 0.55, 0.98, maxDist) > 0.0 { return 0.18 }
    return 1.0
}

@inline(__always)
func checkerDark(_ px: Double, _ pz: Double) -> Int64 {
    let s = (px * 0.90).rounded(.down) + (pz * 0.90).rounded(.down)
    let halfS = (s * 0.5).rounded(.down)
    let rem = s - 2.0 * halfS
    return rem < 0.5 ? 1 : 0
}

@inline(__always)
func evalSkyR(_ dx: Double, _ dy: Double, _ dz: Double) -> Double {
    let t = clampF64(dy * 0.85 + 0.15, 0.0, 1.0)
    let hz = 1.0 - clampF64(absF64(dy) * 4.0, 0.0, 1.0)
    let hz2 = hz * hz
    let ld = clampF64(dx * 0.52 + dy * 0.68 + dz * 0.51, 0.0, 1.0)
    let l2 = ld * ld
    let l4 = l2 * l2
    let l8 = l4 * l4
    let l16 = l8 * l8
    return lerpF64(0.10, 0.02, t) + 0.18 * hz2 + 0.42 * l16
}

@inline(__always)
func evalSkyG(_ dx: Double, _ dy: Double, _ dz: Double) -> Double {
    let t = clampF64(dy * 0.85 + 0.15, 0.0, 1.0)
    let hz = 1.0 - clampF64(absF64(dy) * 4.0, 0.0, 1.0)
    let hz2 = hz * hz
    let ld = clampF64(dx * 0.52 + dy * 0.68 + dz * 0.51, 0.0, 1.0)
    let l2 = ld * ld
    let l4 = l2 * l2
    let l8 = l4 * l4
    let l16 = l8 * l8
    return lerpF64(0.13, 0.05, t) + 0.21 * hz2 + 0.36 * l16
}

@inline(__always)
func evalSkyB(_ dx: Double, _ dy: Double, _ dz: Double) -> Double {
    let t = clampF64(dy * 0.85 + 0.15, 0.0, 1.0)
    let hz = 1.0 - clampF64(absF64(dy) * 4.0, 0.0, 1.0)
    let hz2 = hz * hz
    let ld = clampF64(dx * 0.52 + dy * 0.68 + dz * 0.51, 0.0, 1.0)
    let l2 = ld * ld
    let l4 = l2 * l2
    let l8 = l4 * l4
    let l16 = l8 * l8
    return lerpF64(0.22, 0.14, t) + 0.28 * hz2 + 0.30 * l16
}

func renderWhittedRaytrace(_ fbR: inout [UInt8], _ fbG: inout [UInt8], _ fbB: inout [UInt8]) {
    let floorY = -1.0

    let camX = 0.0
    let camY = 1.05
    let camZ = 5.20

    let fxRaw = 0.0 - camX
    let fyRaw = 0.30 - camY
    let fzRaw = -0.35 - camZ
    let invF = 1.0 / (fxRaw * fxRaw + fyRaw * fyRaw + fzRaw * fzRaw).squareRoot()
    let fwdX = fxRaw * invF
    let fwdY = fyRaw * invF
    let fwdZ = fzRaw * invF

    let invRX = 1.0 / (fwdZ * fwdZ + fwdX * fwdX).squareRoot()
    let rgtX = -fwdZ * invRX
    let rgtY = 0.0
    let rgtZ = fwdX * invRX

    let upX = rgtY * fwdZ - rgtZ * fwdY
    let upY = rgtZ * fwdX - rgtX * fwdZ
    let upZ = rgtX * fwdY - rgtY * fwdX

    let l1x = 4.8, l1y = 6.4, l1z = 4.2
    let l2x = -5.2, l2y = 4.2, l2z = -1.8

    let invW = 1.0 / 512.0
    let invH = 1.0 / 288.0
    let aspect = 512.0 * invH
    let pi = 3.14159265358979323846
    let f0Glass = 0.042580332409972295

    for idx in 0..<147456 {
        let pyI = idx / 512
        let pxI = idx - pyI * 512

        let u = ((Double(pxI) + 0.5) * invW * 2.0 - 1.0) * aspect * 0.46
        let v = (1.0 - (Double(pyI) + 0.5) * invH * 2.0) * 0.46

        let rdxR = fwdX + rgtX * u + upX * v
        let rdyR = fwdY + rgtY * u + upY * v
        let rdzR = fwdZ + rgtZ * u + upZ * v
        let invRD = 1.0 / (rdxR * rdxR + rdyR * rdyR + rdzR * rdzR).squareRoot()

        var ox = camX, oy = camY, oz = camZ
        var dx = rdxR * invRD, dy = rdyR * invRD, dz = rdzR * invRD

        var accR = 0.0, accG = 0.0, accB = 0.0
        var trR = 1.0, trG = 1.0, trB = 1.0

        for _ in 0..<5 {
            var tBest = 100.0
            var hitMat: Int64 = -1

            let ts0 = hitSphere(ox, oy, oz, dx, dy, dz, 0.05, 0.38, -0.55, 1.38, tBest)
            if ts0 > 0.0 { tBest = ts0; hitMat = 1 }
            let ts1 = hitSphere(ox, oy, oz, dx, dy, dz, -2.05, 0.05, 0.95, 1.05, tBest)
            if ts1 > 0.0 { tBest = ts1; hitMat = 2 }
            let ts2 = hitSphere(ox, oy, oz, dx, dy, dz, 2.10, -0.02, 0.55, 0.98, tBest)
            if ts2 > 0.0 { tBest = ts2; hitMat = 3 }
            let ts3 = hitSphere(ox, oy, oz, dx, dy, dz, -0.85, 2.25, -2.65, 0.58, tBest)
            if ts3 > 0.0 { tBest = ts3; hitMat = 4 }

            if absF64(dy) > 0.0001 {
                let tf = (floorY - oy) / dy
                if tf > 0.001 && tf < tBest {
                    tBest = tf
                    hitMat = 0
                }
            }

            if hitMat < 0 {
                accR += trR * evalSkyR(dx, dy, dz)
                accG += trG * evalSkyG(dx, dy, dz)
                accB += trB * evalSkyB(dx, dy, dz)
                break
            }

            let hx = ox + dx * tBest
            let hy = oy + dy * tBest
            let hz = oz + dz * tBest

            var nx = 0.0, ny = 1.0, nz = 0.0
            if hitMat == 1 {
                let invN = 1.0 / 1.38
                nx = (hx - 0.05) * invN; ny = (hy - 0.38) * invN; nz = (hz + 0.55) * invN
            } else if hitMat == 2 {
                let invN = 1.0 / 1.05
                nx = (hx + 2.05) * invN; ny = (hy - 0.05) * invN; nz = (hz - 0.95) * invN
            } else if hitMat == 3 {
                let invN = 1.0 / 0.98
                nx = (hx - 2.10) * invN; ny = (hy + 0.02) * invN; nz = (hz - 0.55) * invN
            } else if hitMat == 4 {
                let invN = 1.0 / 0.58
                nx = (hx + 0.85) * invN; ny = (hy - 2.25) * invN; nz = (hz + 2.65) * invN
            }

            let vx = -dx, vy = -dy, vz = -dz

            if hitMat == 4 {
                let ndvE = clampF64(nx * vx + ny * vy + nz * vz, 0.0, 1.0)
                let rim = 1.0 - ndvE
                accR += trR * lerpF64(1.40, 3.80, rim)
                accG += trG * lerpF64(3.40, 2.10, rim)
                accB += trB * lerpF64(4.20, 0.55, rim)
                break
            }

            if hitMat == 2 {
                let rdnG = dx * nx + dy * ny + dz * nz
                let entering = rdnG < 0.0
                let nex = entering ? nx : -nx
                let ney = entering ? ny : -ny
                let nez = entering ? nz : -nz
                let eta = entering ? (1.0 / 1.52) : 1.52

                let cosI = clampF64(-(dx * nex + dy * ney + dz * nez), 0.0, 1.0)
                let omc = 1.0 - cosI
                let omc2 = omc * omc
                let fres = f0Glass + (1.0 - f0Glass) * (omc2 * omc2 * omc)

                let rdnEff = dx * nex + dy * ney + dz * nez
                let rfx = dx - 2.0 * rdnEff * nex
                let rfy = dy - 2.0 * rdnEff * ney
                let rfz = dz - 2.0 * rdnEff * nez

                let sr = evalSkyR(rfx, rfy, rfz)
                let sg = evalSkyG(rfx, rfy, rfz)
                let sb = evalSkyB(rfx, rfy, rfz)

                let l1dxG = l1x - hx, l1dyG = l1y - hy, l1dzG = l1z - hz
                let invL1G = 1.0 / (l1dxG * l1dxG + l1dyG * l1dyG + l1dzG * l1dzG).squareRoot()
                let rdl1 = clampF64((rfx * l1dxG + rfy * l1dyG + rfz * l1dzG) * invL1G, 0.0, 1.0)
                let sg2 = rdl1 * rdl1
                let sg4 = sg2 * sg2
                let sg8 = sg4 * sg4
                let sg16 = sg8 * sg8
                let sg32 = sg16 * sg16
                let specG = sg32 * 2.8

                accR += trR * (fres * sr + specG * 1.1)
                accG += trG * (fres * sg + specG * 1.05)
                accB += trB * (fres * sb + specG * 1.0)

                let kTir = 1.0 - eta * eta * (1.0 - cosI * cosI)
                if kTir < 0.0 {
                    ox = hx + nex * 0.002; oy = hy + ney * 0.002; oz = hz + nez * 0.002
                    dx = rfx; dy = rfy; dz = rfz
                } else {
                    let sqK = kTir.squareRoot()
                    let coeff = eta * cosI - sqK
                    let txR = eta * dx + coeff * nex
                    let tyR = eta * dy + coeff * ney
                    let tzR = eta * dz + coeff * nez
                    let invT = 1.0 / (txR * txR + tyR * tyR + tzR * tzR).squareRoot()
                    ox = hx - nex * 0.002; oy = hy - ney * 0.002; oz = hz - nez * 0.002
                    dx = txR * invT; dy = tyR * invT; dz = tzR * invT
                }
                let att = 1.0 - fres * 0.45
                trR *= att * 0.93
                trG *= att * 0.97
                trB *= att * 1.00
            } else {
                var ar = 0.72, ag = 0.70, ab = 0.66
                var rough = 0.30, metallic = 0.0, reflK = 0.24

                if hitMat == 0 {
                    if checkerDark(hx, hz) == 1 {
                        ar = 0.06; ag = 0.08; ab = 0.12; rough = 0.22; reflK = 0.32
                    } else {
                        ar = 0.62; ag = 0.61; ab = 0.58; rough = 0.36; reflK = 0.18
                    }
                } else if hitMat == 1 {
                    ar = 0.95; ag = 0.76; ab = 0.36; rough = 0.08; metallic = 0.95; reflK = 0.84
                } else {
                    ar = 0.92; ag = 0.24; ab = 0.26; rough = 0.44; metallic = 0.05; reflK = 0.14
                }

                let ndvR = nx * vx + ny * vy + nz * vz
                let ndv = ndvR > 0.001 ? ndvR : 0.001

                let l1dxR = l1x - hx, l1dyR = l1y - hy, l1dzR = l1z - hz
                let d1Sq = l1dxR * l1dxR + l1dyR * l1dyR + l1dzR * l1dzR
                let d1 = d1Sq.squareRoot()
                let invD1 = 1.0 / d1
                let l1dx = l1dxR * invD1, l1dy = l1dyR * invD1, l1dz = l1dzR * invD1

                let sh1 = inShadow(hx + nx * 0.003, hy + ny * 0.003, hz + nz * 0.003, l1dx, l1dy, l1dz, d1)
                let ndl1R = nx * l1dx + ny * l1dy + nz * l1dz
                let ndl1 = ndl1R > 0.0 ? ndl1R : 0.0

                let h1xR = vx + l1dx, h1yR = vy + l1dy, h1zR = vz + l1dz
                let invH1 = 1.0 / (h1xR * h1xR + h1yR * h1yR + h1zR * h1zR + 0.000000000001).squareRoot()
                let ndh1R = (nx * h1xR + ny * h1yR + nz * h1zR) * invH1
                let ndh1 = ndh1R > 0.0 ? ndh1R : 0.0

                let aR = rough * rough
                let a2 = aR * aR
                let den1 = ndh1 * ndh1 * (a2 - 1.0) + 1.0
                let ndf1 = a2 / (pi * den1 * den1 + 0.000000000001)
                let kg = (rough + 1.0) * (rough + 1.0) * 0.125
                let g1 = (ndv / (ndv * (1.0 - kg) + kg)) * (ndl1 / (ndl1 * (1.0 - kg) + kg))
                let spec1 = (ndf1 * g1) / (4.0 * ndv * ndl1 + 0.001)
                let att1 = 38.0 / (1.0 + d1Sq * 0.18)

                let l2dxR = l2x - hx, l2dyR = l2y - hy, l2dzR = l2z - hz
                let d2Sq = l2dxR * l2dxR + l2dyR * l2dyR + l2dzR * l2dzR
                let d2 = d2Sq.squareRoot()
                let invD2 = 1.0 / d2
                let l2dx = l2dxR * invD2, l2dy = l2dyR * invD2, l2dz = l2dzR * invD2

                let sh2 = inShadow(hx + nx * 0.003, hy + ny * 0.003, hz + nz * 0.003, l2dx, l2dy, l2dz, d2)
                let ndl2R = nx * l2dx + ny * l2dy + nz * l2dz
                let ndl2 = ndl2R > 0.0 ? ndl2R : 0.0

                let h2xR = vx + l2dx, h2yR = vy + l2dy, h2zR = vz + l2dz
                let invH2 = 1.0 / (h2xR * h2xR + h2yR * h2yR + h2zR * h2zR + 0.000000000001).squareRoot()
                let ndh2R = (nx * h2xR + ny * h2yR + nz * h2zR) * invH2
                let ndh2 = ndh2R > 0.0 ? ndh2R : 0.0

                let den2 = ndh2 * ndh2 * (a2 - 1.0) + 1.0
                let ndf2 = a2 / (pi * den2 * den2 + 0.000000000001)
                let g2 = (ndv / (ndv * (1.0 - kg) + kg)) * (ndl2 / (ndl2 * (1.0 - kg) + kg))
                let spec2 = (ndf2 * g2) / (4.0 * ndv * ndl2 + 0.001)
                let att2 = 22.0 / (1.0 + d2Sq * 0.22)

                let f0r = lerpF64(0.04, ar, metallic)
                let f0g = lerpF64(0.04, ag, metallic)
                let f0b = lerpF64(0.04, ab, metallic)
                let omv = 1.0 - ndv
                let omv2 = omv * omv
                let fk = omv2 * omv2 * omv
                let fr = f0r + (1.0 - f0r) * fk
                let fg = f0g + (1.0 - f0g) * fk
                let fb = f0b + (1.0 - f0b) * fk

                let kdr = (1.0 - fr) * (1.0 - metallic) / pi
                let kdg = (1.0 - fg) * (1.0 - metallic) / pi
                let kdb = (1.0 - fb) * (1.0 - metallic) / pi

                var lr = (kdr * ar + fr * spec1) * 1.15 * att1 * ndl1 * sh1
                var lg = (kdg * ag + fg * spec1) * 0.96 * att1 * ndl1 * sh1
                var lb = (kdb * ab + fb * spec1) * 0.74 * att1 * ndl1 * sh1

                lr += (kdr * ar + fr * spec2) * 0.42 * att2 * ndl2 * sh2
                lg += (kdg * ag + fg * spec2) * 0.72 * att2 * ndl2 * sh2
                lb += (kdb * ab + fb * spec2) * 1.12 * att2 * ndl2 * sh2

                let exD = -0.85 - hx, eyD = 2.25 - hy, ezD = -2.65 - hz
                let deSq = exD * exD + eyD * eyD + ezD * ezD
                let invDE = 1.0 / (deSq + 0.001).squareRoot()
                let ndleR = (nx * exD + ny * eyD + nz * ezD) * invDE
                let ndle = ndleR > 0.0 ? ndleR : 0.0
                let attE = ndle / (0.35 + deSq * 0.55)
                lr += ar * attE * 0.55
                lg += ag * attE * 1.10
                lb += ab * attE * 1.45

                let hemi = ny * 0.5 + 0.5
                lr += ar * lerpF64(0.06, 0.14, hemi)
                lg += ag * lerpF64(0.07, 0.16, hemi)
                lb += ab * lerpF64(0.10, 0.22, hemi)

                if hitMat == 0 {
                    let fog = 1.0 / (1.0 + tBest * tBest * 0.0045)
                    lr = lerpF64(evalSkyR(dx, dy, dz), lr, fog)
                    lg = lerpF64(evalSkyG(dx, dy, dz), lg, fog)
                    lb = lerpF64(evalSkyB(dx, dy, dz), lb, fog)
                }

                accR += trR * lr
                accG += trG * lg
                accB += trB * lb

                trR *= reflK * lerpF64(1.0, ar, metallic)
                trG *= reflK * lerpF64(1.0, ag, metallic)
                trB *= reflK * lerpF64(1.0, ab, metallic)

                if trR < 0.01 && trG < 0.01 && trB < 0.01 {
                    break
                }

                let rdn = dx * nx + dy * ny + dz * nz
                ox = hx + nx * 0.002; oy = hy + ny * 0.002; oz = hz + nz * 0.002
                dx = dx - 2.0 * rdn * nx
                dy = dy - 2.0 * rdn * ny
                dz = dz - 2.0 * rdn * nz
            }
        }

        fbR[idx] = UInt8(clampF64(acesGamma(accR) * 255.0 + 0.5, 0.0, 255.0))
        fbG[idx] = UInt8(clampF64(acesGamma(accG) * 255.0 + 0.5, 0.0, 255.0))
        fbB[idx] = UInt8(clampF64(acesGamma(accB) * 255.0 + 0.5, 0.0, 255.0))
    }
}

var fbR = [UInt8](repeating: 0, count: 147456)
var fbG = [UInt8](repeating: 0, count: 147456)
var fbB = [UInt8](repeating: 0, count: 147456)
renderWhittedRaytrace(&fbR, &fbG, &fbB)

var checksum: Int64 = 0
for idx in 0..<147456 {
    let pyI = idx / 512
    let pxI = idx - pyI * 512
    let w = Int64((pyI * 31 + pxI * 17) & 255) + 1
    checksum += (Int64(fbR[idx]) * 3 + Int64(fbG[idx]) * 5 + Int64(fbB[idx]) * 7) * w
}
print("checksum=\(checksum)")
