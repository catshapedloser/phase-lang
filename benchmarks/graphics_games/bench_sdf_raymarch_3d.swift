import Foundation

@inline(__always)
func clamp01(_ x: Double) -> Double {
    let a = x < 0.0 ? 0.0 : x
    return a > 1.0 ? 1.0 : a
}

@inline(__always)
func fmax2(_ a: Double, _ b: Double) -> Double { a > b ? a : b }

@inline(__always)
func fmin2(_ a: Double, _ b: Double) -> Double { a < b ? a : b }

@inline(__always)
func fabsF64(_ x: Double) -> Double { x < 0.0 ? -x : x }

@inline(__always)
func sminPoly(_ a: Double, _ b: Double, _ k: Double) -> Double {
    let diff = fabsF64(a - b)
    let h = fmax2(k - diff, 0.0) / k
    return fmin2(a, b) - h * h * k * 0.25
}

@inline(__always)
func sdSphere(_ px: Double, _ py: Double, _ pz: Double, _ cx: Double, _ cy: Double, _ cz: Double, _ r: Double) -> Double {
    let dx = px - cx
    let dy = py - cy
    let dz = pz - cz
    return (dx * dx + dy * dy + dz * dz).squareRoot() - r
}

@inline(__always)
func sdTorus(_ px: Double, _ py: Double, _ pz: Double, _ rMaj: Double, _ rMin: Double) -> Double {
    let qx = (px * px + pz * pz).squareRoot() - rMaj
    return (qx * qx + py * py).squareRoot() - rMin
}

@inline(__always)
func mapObj(_ px: Double, _ py: Double, _ pz: Double) -> Double {
    let dCore = sdSphere(px, py, pz, 0.0, 0.15, 0.0, 0.78)
    let ty = (py - 0.15) * 0.8660254 - pz * 0.5
    let tz = (py - 0.15) * 0.5 + pz * 0.8660254
    let dTorus = sdTorus(px, ty, tz, 1.15, 0.24)
    return sminPoly(dCore, dTorus, 0.36)
}

@inline(__always)
func mapScene(_ px: Double, _ py: Double, _ pz: Double) -> Double {
    let dPlane = py + 1.0
    let dObj = mapObj(px, py, pz)
    return fmin2(dPlane, dObj)
}

@inline(__always)
func acesTonemap(_ x: Double) -> Double {
    let num = x * (2.51 * x + 0.03)
    let den = x * (2.43 * x + 0.59) + 0.14
    return clamp01(num / den)
}

let w = 512
let h = 512
let maxSteps = 20
let shadowSteps = 5

let roX = 0.0
let roY = 1.05
let roZ = -3.45

let fLen = (1.00 * 1.00 + 3.45 * 3.45).squareRoot()
let fwY = -1.00 / fLen
let fwZ = 3.45 / fLen
let upY = fwZ
let upZ = -fwY

let lLen = (0.60 * 0.60 + 0.85 * 0.85 + 0.55 * 0.55).squareRoot()
let lx = 0.60 / lLen
let ly = 0.85 / lLen
let lz = -0.55 / lLen

var rowChk = [Int64](repeating: 0, count: h)

for py in 0..<h {
    let v = 1.0 - ((Double(py) + 0.5) / 512.0) * 2.0
    var lineSum: Int64 = 0

    for px in 0..<w {
        let u = ((Double(px) + 0.5) / 512.0) * 2.0 - 1.0

        let rxRaw = u
        let ryRaw = v * upY + 1.65 * fwY
        let rzRaw = v * upZ + 1.65 * fwZ
        let rInv = 1.0 / (rxRaw * rxRaw + ryRaw * ryRaw + rzRaw * rzRaw).squareRoot()
        let rdx = rxRaw * rInv
        let rdy = ryRaw * rInv
        let rdz = rzRaw * rInv

        var t = 0.8
        var hit = false
        var step = 0
        while step < maxSteps {
            let d = mapScene(roX + rdx * t, roY + rdy * t, roZ + rdz * t)
            if d < 0.003 {
                hit = true
                step = maxSteps
            } else {
                t += d
                if t > 11.0 {
                    step = maxSteps
                } else {
                    step += 1
                }
            }
        }

        let skyT = clamp01(rdy * 0.5 + 0.5)
        let skyR = 0.58 * (1.0 - skyT) + 0.06 * skyT
        let skyG = 0.68 * (1.0 - skyT) + 0.14 * skyT
        let skyB = 0.86 * (1.0 - skyT) + 0.34 * skyT

        var colR = skyR
        var colG = skyG
        var colB = skyB

        if hit {
            let hx = roX + rdx * t
            let hy = roY + rdy * t
            let hz = roZ + rdz * t

            let eps = 0.0015
            let d1 = mapScene(hx + eps, hy - eps, hz - eps)
            let d2 = mapScene(hx - eps, hy - eps, hz + eps)
            let d3 = mapScene(hx - eps, hy + eps, hz - eps)
            let d4 = mapScene(hx + eps, hy + eps, hz + eps)
            let nxR = d1 - d2 - d3 + d4
            let nyR = -d1 - d2 + d3 + d4
            let nzR = -d1 + d2 - d3 + d4
            let nInv = 1.0 / (nxR * nxR + nyR * nyR + nzR * nzR + 1e-12).squareRoot()
            let nx = nxR * nInv
            let ny = nyR * nInv
            let nz = nzR * nInv

            var sh = 1.0
            var st = 0.06
            var sStep = 0
            while sStep < shadowSteps {
                let shD = mapScene(hx + lx * st, hy + ly * st, hz + lz * st)
                if shD < 0.002 {
                    sh = 0.0
                    sStep = shadowSteps
                } else {
                    let pen = 10.0 * shD / st
                    sh = fmin2(sh, pen)
                    st += fmax2(shD, 0.08)
                    if st > 4.5 {
                        sStep = shadowSteps
                    } else {
                        sStep += 1
                    }
                }
            }
            sh = clamp01(sh)

            let ao1 = 0.10
            let ao2 = 0.28
            let occ1 = ao1 - mapScene(hx + nx * ao1, hy + ny * ao1, hz + nz * ao1)
            let occ2 = ao2 - mapScene(hx + nx * ao2, hy + ny * ao2, hz + nz * ao2)
            let ao = clamp01(1.0 - 2.4 * (occ1 + 0.65 * occ2))

            let dPl = hy + 1.0
            let dOb = mapObj(hx, hy, hz)
            let albR: Double
            let albG: Double
            let albB: Double
            let specPow: Double
            if dPl < dOb + 0.002 {
                let cx = hx >= 0.0 ? Int64(hx * 1.25) : (Int64(hx * 1.25) - 1)
                let cz = hz >= 0.0 ? Int64(hz * 1.25) : (Int64(hz * 1.25) - 1)
                if ((cx + cz) & 1) == 0 {
                    albR = 0.34; albG = 0.37; albB = 0.43
                } else {
                    albR = 0.17; albG = 0.19; albB = 0.24
                }
                specPow = 0.12
            } else {
                let blendK = clamp01(hy * 0.55 + 0.45)
                albR = 0.08 * (1.0 - blendK) + 0.96 * blendK
                albG = 0.54 * (1.0 - blendK) + 0.38 * blendK
                albB = 0.72 * (1.0 - blendK) + 0.14 * blendK
                specPow = 0.65
            }

            let ndotl = clamp01(nx * lx + ny * ly + nz * lz)
            let hfx = lx - rdx
            let hfy = ly - rdy
            let hfz = lz - rdz
            let hfInv = 1.0 / (hfx * hfx + hfy * hfy + hfz * hfz + 1e-12).squareRoot()
            let ndoth = clamp01(nx * hfx * hfInv + ny * hfy * hfInv + nz * hfz * hfInv)
            let s2 = ndoth * ndoth
            let s4 = s2 * s2
            let s8 = s4 * s4
            let s16 = s8 * s8
            let spec = s16 * s16 * specPow * sh

            let skyFill = clamp01(0.5 + 0.5 * ny) * ao
            let bounce = clamp01(-ny) * ao * 0.25
            let ndotv = clamp01(-(nx * rdx + ny * rdy + nz * rdz))
            let f1 = 1.0 - ndotv
            let fresnel = f1 * f1 * f1 * ao * 0.35

            let litR = albR * (1.65 * ndotl * sh + 0.32 * skyFill + 0.28 * bounce) + spec * 1.15 + fresnel * 0.35
            let litG = albG * (1.55 * ndotl * sh + 0.42 * skyFill + 0.22 * bounce) + spec * 1.08 + fresnel * 0.55
            let litB = albB * (1.38 * ndotl * sh + 0.64 * skyFill + 0.18 * bounce) + spec * 0.95 + fresnel * 0.78

            let fog = clamp01((t - 2.2) / 7.5)
            let fog2 = fog * fog
            colR = litR * (1.0 - fog2) + skyR * fog2
            colG = litG * (1.0 - fog2) + skyG * fog2
            colB = litB * (1.0 - fog2) + skyB * fog2
        }

        let tr = acesTonemap(colR).squareRoot()
        let tg = acesTonemap(colG).squareRoot()
        let tb = acesTonemap(colB).squareRoot()

        let r8 = Int64(tr * 255.0)
        let g8 = Int64(tg * 255.0)
        let b8 = Int64(tb * 255.0)
        lineSum += r8 * 3 + g8 * 5 + b8 * 7
    }
    rowChk[py] = lineSum
}

var totalChk: Int64 = 0
for s in rowChk {
    totalChk += s
}
print(totalChk)
