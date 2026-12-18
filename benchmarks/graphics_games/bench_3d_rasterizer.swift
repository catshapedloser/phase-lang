import Foundation

let W = 640
let H = 360
let N_PIX = W * H
let N_TRIS = 3728
let PI = 3.14159265358979323846
let TWO_PI = 6.28318530717958647692

@inline(__always)
func clampF64(_ x: Double, _ lo: Double, _ hi: Double) -> Double {
    if x < lo { return lo }
    if x > hi { return hi }
    return x
}

@inline(__always)
func acesGamma(_ x: Double) -> Double {
    let cx = x > 0.0 ? x : 0.0
    let num = cx * (2.51 * cx + 0.03)
    let den = cx * (2.43 * cx + 0.59) + 0.14
    return sqrt(clampF64(num / den, 0.0, 1.0))
}

func torusPos(_ u: Double, _ v: Double) -> (Double, Double, Double) {
    let cu = cos(u), su = sin(u)
    let cv = cos(v), sv = sin(v)
    let rm = 0.26 * (1.0 + 0.13 * cos(6.0 * u) * cos(3.0 * v))
    let rad = 0.96 + rm * cv
    let px = rad * cu, py = rm * sv, pz = rad * su
    let cx = cos(0.55), sx = sin(0.55)
    let y1 = py * cx - pz * sx
    let z1 = py * sx + pz * cx
    let cy = cos(-0.35), sy = sin(-0.35)
    return (px * cy + z1 * sy, y1 + 1.42, -px * sy + z1 * cy)
}

var v0x = [Double](repeating: 0.0, count: N_TRIS)
var v0y = [Double](repeating: 0.0, count: N_TRIS)
var v0z = [Double](repeating: 0.0, count: N_TRIS)
var v1x = [Double](repeating: 0.0, count: N_TRIS)
var v1y = [Double](repeating: 0.0, count: N_TRIS)
var v1z = [Double](repeating: 0.0, count: N_TRIS)
var v2x = [Double](repeating: 0.0, count: N_TRIS)
var v2y = [Double](repeating: 0.0, count: N_TRIS)
var v2z = [Double](repeating: 0.0, count: N_TRIS)
var matId = [Int64](repeating: 0, count: N_TRIS)

var idx = 0
func pushTri(_ a: (Double, Double, Double), _ b: (Double, Double, Double), _ c: (Double, Double, Double), _ m: Int64) {
    v0x[idx] = a.0; v0y[idx] = a.1; v0z[idx] = a.2
    v1x[idx] = b.0; v1y[idx] = b.1; v1z[idx] = b.2
    v2x[idx] = c.0; v2y[idx] = c.1; v2z[idx] = c.2
    matId[idx] = m
    idx += 1
}

for i in 0..<48 {
    let u0 = TWO_PI * (Double(i) / 48.0)
    let u1 = TWO_PI * (Double(i + 1) / 48.0)
    for j in 0..<24 {
        let v0 = TWO_PI * (Double(j) / 24.0)
        let v1 = TWO_PI * (Double(j + 1) / 24.0)
        let p00 = torusPos(u0, v0), p10 = torusPos(u1, v0)
        let p11 = torusPos(u1, v1), p01 = torusPos(u0, v1)
        pushTri(p00, p01, p11, 2)
        pushTri(p00, p11, p10, 2)
    }
}

func addEllipsoid(_ su: Int, _ sv: Int, _ ox: Double, _ oy: Double, _ oz: Double, _ rx: Double, _ ry: Double, _ rz: Double, _ m: Int64) {
    for i in 0..<su {
        let u0 = TWO_PI * (Double(i) / Double(su))
        let u1 = TWO_PI * (Double(i + 1) / Double(su))
        let cu0 = cos(u0), su0 = sin(u0), cu1 = cos(u1), su1 = sin(u1)
        for j in 0..<sv {
            let v0 = PI * (Double(j) / Double(sv))
            let v1 = PI * (Double(j + 1) / Double(sv))
            let sv0 = sin(v0), cv0 = cos(v0), sv1 = sin(v1), cv1 = cos(v1)
            let p00 = (ox + rx * sv0 * cu0, oy + ry * cv0, oz + rz * sv0 * su0)
            let p10 = (ox + rx * sv0 * cu1, oy + ry * cv0, oz + rz * sv0 * su1)
            let p11 = (ox + rx * sv1 * cu1, oy + ry * cv1, oz + rz * sv1 * su1)
            let p01 = (ox + rx * sv1 * cu0, oy + ry * cv1, oz + rz * sv1 * su0)
            pushTri(p00, p10, p11, m)
            pushTri(p00, p11, p01, m)
        }
    }
}

addEllipsoid(20, 10, 0.0, 1.42, 0.0, 0.43, 0.43, 0.43, 3)
addEllipsoid(16, 8, -1.78, 0.92, 0.72, 0.28, 0.39, 0.28, 3)
addEllipsoid(16, 8, 1.82, 0.86, 0.58, 0.26, 0.37, 0.26, 4)

let span = 28.8
let half = 14.4
let step = span / 16.0
for i in 0..<16 {
    let x0 = -half + Double(i) * step
    let x1 = x0 + step
    for j in 0..<16 {
        let z0 = -half + Double(j) * step
        let z1 = z0 + step
        let m: Int64 = ((i + j) % 2 == 0) ? 0 : 1
        pushTri((x0, 0.0, z0), (x0, 0.0, z1), (x1, 0.0, z1), m)
        pushTri((x0, 0.0, z0), (x1, 0.0, z1), (x1, 0.0, z0), m)
    }
}

var s0x = [Double](repeating: 0.0, count: N_TRIS), s0y = [Double](repeating: 0.0, count: N_TRIS), iw0 = [Double](repeating: 0.0, count: N_TRIS)
var s1x = [Double](repeating: 0.0, count: N_TRIS), s1y = [Double](repeating: 0.0, count: N_TRIS), iw1 = [Double](repeating: 0.0, count: N_TRIS)
var s2x = [Double](repeating: 0.0, count: N_TRIS), s2y = [Double](repeating: 0.0, count: N_TRIS), iw2 = [Double](repeating: 0.0, count: N_TRIS)
var fnx = [Double](repeating: 0.0, count: N_TRIS), fny = [Double](repeating: 0.0, count: N_TRIS), fnz = [Double](repeating: 0.0, count: N_TRIS)
var invArea = [Double](repeating: 0.0, count: N_TRIS)
var tMinX = [Int](repeating: 0, count: N_TRIS), tMaxX = [Int](repeating: 0, count: N_TRIS)
var tMinY = [Int](repeating: 0, count: N_TRIS), tMaxY = [Int](repeating: 0, count: N_TRIS)
var tValid = [Bool](repeating: false, count: N_TRIS)
var p0xw = [Double](repeating: 0.0, count: N_TRIS), p0yw = [Double](repeating: 0.0, count: N_TRIS), p0zw = [Double](repeating: 0.0, count: N_TRIS)
var p1xw = [Double](repeating: 0.0, count: N_TRIS), p1yw = [Double](repeating: 0.0, count: N_TRIS), p1zw = [Double](repeating: 0.0, count: N_TRIS)
var p2xw = [Double](repeating: 0.0, count: N_TRIS), p2yw = [Double](repeating: 0.0, count: N_TRIS), p2zw = [Double](repeating: 0.0, count: N_TRIS)

var skrBuf = [Double](repeating: 0.0, count: N_PIX), skgBuf = [Double](repeating: 0.0, count: N_PIX), skbBuf = [Double](repeating: 0.0, count: N_PIX)
var zbuf = [Double](repeating: 1e9, count: N_PIX)
var fbR = [UInt8](repeating: 0, count: N_PIX), fbG = [UInt8](repeating: 0, count: N_PIX), fbB = [UInt8](repeating: 0, count: N_PIX)

let camX = 0.0, camY = 2.55, camZ = 5.85
let fx = -camX, fy = 1.15 - camY, fz = -camZ
let invF = 1.0 / sqrt(fx * fx + fy * fy + fz * fz)
let fwx = fx * invF, fwy = fy * invF, fwz = fz * invF
let invR = 1.0 / sqrt(fwz * fwz + fwx * fwx)
let rx = -fwz * invR, ry = 0.0, rz = fwx * invR
let ux = ry * fwz - rz * fwy, uy = rz * fwx - rx * fwz, uz = rx * fwy - ry * fwx

let width = 640.0, height = 360.0, focal = 1.90
let projX = focal / (width / height), projY = focal
let invL = 1.0 / sqrt(0.56 * 0.56 + 0.72 * 0.72 + 0.42 * 0.42)
let lx = 0.56 * invL, ly = 0.72 * invL, lz = 0.42 * invL

for t in 0..<N_TRIS {
    let x0 = v0x[t], y0 = v0y[t], z0 = v0z[t]
    let x1 = v1x[t], y1 = v1y[t], z1 = v1z[t]
    let x2 = v2x[t], y2 = v2y[t], z2 = v2z[t]

    let dx0 = x0 - camX, dy0 = y0 - camY, dz0 = z0 - camZ
    let vx0 = dx0 * rx + dy0 * ry + dz0 * rz, vy0 = dx0 * ux + dy0 * uy + dz0 * uz, vz0 = dx0 * fwx + dy0 * fwy + dz0 * fwz
    let dx1 = x1 - camX, dy1 = y1 - camY, dz1 = z1 - camZ
    let vx1 = dx1 * rx + dy1 * ry + dz1 * rz, vy1 = dx1 * ux + dy1 * uy + dz1 * uz, vz1 = dx1 * fwx + dy1 * fwy + dz1 * fwz
    let dx2 = x2 - camX, dy2 = y2 - camY, dz2 = z2 - camZ
    let vx2 = dx2 * rx + dy2 * ry + dz2 * rz, vy2 = dx2 * ux + dy2 * uy + dz2 * uz, vz2 = dx2 * fwx + dy2 * fwy + dz2 * fwz

    if vz0 > 0.25 && vz1 > 0.25 && vz2 > 0.25 {
        let w0i = 1.0 / vz0, w1i = 1.0 / vz1, w2i = 1.0 / vz2
        let px0 = (vx0 * projX * w0i * 0.5 + 0.5) * width, py0 = (0.5 - vy0 * projY * w0i * 0.5) * height
        let px1 = (vx1 * projX * w1i * 0.5 + 0.5) * width, py1 = (0.5 - vy1 * projY * w1i * 0.5) * height
        let px2 = (vx2 * projX * w2i * 0.5 + 0.5) * width, py2 = (0.5 - vy2 * projY * w2i * 0.5) * height
        let ar = (px1 - px0) * (py2 - py0) - (py1 - py0) * (px2 - px0)
        if ar < -1e-6 {
            var mnX = Int(floor(min(px0, min(px1, px2))))
            var mxX = Int(ceil(max(px0, max(px1, px2))))
            var mnY = Int(floor(min(py0, min(py1, py2))))
            var mxY = Int(ceil(max(py0, max(py1, py2))))
            if mxX >= 0 && mnX < W && mxY >= 0 && mnY < H {
                if mnX < 0 { mnX = 0 }; if mxX >= W { mxX = W - 1 }
                if mnY < 0 { mnY = 0 }; if mxY >= H { mxY = H - 1 }
                let e1x = x1 - x0, e1y = y1 - y0, e1z = z1 - z0
                let e2x = x2 - x0, e2y = y2 - y0, e2z = z2 - z0
                let nxR = e1y * e2z - e1z * e2y, nyR = e1z * e2x - e1x * e2z, nzR = e1x * e2y - e1y * e2x
                let fnL = sqrt(nxR * nxR + nyR * nyR + nzR * nzR)
                let invFn = fnL > 1e-12 ? 1.0 / fnL : 1.0 / 1e-12
                s0x[t] = px0; s0y[t] = py0; iw0[t] = w0i
                s1x[t] = px1; s1y[t] = py1; iw1[t] = w1i
                s2x[t] = px2; s2y[t] = py2; iw2[t] = w2i
                fnx[t] = nxR * invFn; fny[t] = nyR * invFn; fnz[t] = nzR * invFn
                invArea[t] = 1.0 / ar
                tMinX[t] = mnX; tMaxX[t] = mxX; tMinY[t] = mnY; tMaxY[t] = mxY
                p0xw[t] = x0 * w0i; p0yw[t] = y0 * w0i; p0zw[t] = z0 * w0i
                p1xw[t] = x1 * w1i; p1yw[t] = y1 * w1i; p1zw[t] = z1 * w1i
                p2xw[t] = x2 * w2i; p2yw[t] = y2 * w2i; p2zw[t] = z2 * w2i
                tValid[t] = true
            }
        }
    }
}

for y in 0..<H {
    let gy = (1.0 - 2.0 * ((Double(y) + 0.5) / height)) / projY
    let row = y * W
    for x in 0..<W {
        let gx = (2.0 * ((Double(x) + 0.5) / width) - 1.0) / projX
        let rdxR = gx * rx + gy * ux + fwx, rdyR = gx * ry + gy * uy + fwy, rdzR = gx * rz + gy * uz + fwz
        let invRd = 1.0 / sqrt(rdxR * rdxR + rdyR * rdyR + rdzR * rdzR)
        let rdx = rdxR * invRd, rdy = rdyR * invRd, rdz = rdzR * invRd
        let tSky = clampF64(rdy * 0.85 + 0.15, 0.0, 1.0)
        let hz = 1.0 - clampF64(abs(rdy) * 4.5, 0.0, 1.0)
        let hz2 = hz * hz
        let sd = max(0.0, rdx * lx + rdy * ly + rdz * lz)
        let s2 = sd * sd, s4 = s2 * s2, s8 = s4 * s4, s16 = s8 * s8, s32 = s16 * s16, s64 = s32 * s32
        let sunK = s8 * 0.18 + s64 * 1.6
        let skr = 0.045 * (1.0 - tSky) + 0.008 * tSky + 0.14 * hz2 + 0.85 * sunK
        let skg = 0.028 * (1.0 - tSky) + 0.014 * tSky + 0.055 * hz2 + 0.52 * sunK
        let skb = 0.095 * (1.0 - tSky) + 0.055 * tSky + 0.13 * hz2 + 0.30 * sunK
        let pidx = row + x
        skrBuf[pidx] = skr; skgBuf[pidx] = skg; skbBuf[pidx] = skb
        fbR[pidx] = UInt8(acesGamma(skr) * 255.0)
        fbG[pidx] = UInt8(acesGamma(skg) * 255.0)
        fbB[pidx] = UInt8(acesGamma(skb) * 255.0)
    }
}

for t in 0..<N_TRIS {
    if !tValid[t] { continue }
    let py0 = tMinY[t], py1 = tMaxY[t], px0 = tMinX[t], px1 = tMaxX[t]
    let x0 = s0x[t], y0 = s0y[t], x1 = s1x[t], y1 = s1y[t], x2 = s2x[t], y2 = s2y[t]
    let invA = invArea[t], w0i = iw0[t], w1i = iw1[t], w2i = iw2[t]
    let nx = fnx[t], ny = fny[t], nz = fnz[t]
    let x0w = p0xw[t], y0w = p0yw[t], z0w = p0zw[t]
    let x1w = p1xw[t], y1w = p1yw[t], z1w = p1zw[t]
    let x2w = p2xw[t], y2w = p2yw[t], z2w = p2zw[t]
    let m = matId[t]

    var alR = 0.018, alG = 0.022, alB = 0.042, er = 0.0, eg = 0.0, eb = 0.0, specK = 0.22, rimK = 0.08
    if m == 1 { alR = 0.14; alG = 0.15; alB = 0.20; specK = 0.30; rimK = 0.10 }
    else if m == 2 { alR = 0.78; alG = 0.42; alB = 0.14; specK = 1.90; rimK = 0.55 }
    else if m == 3 { alR = 0.06; alG = 0.72; alB = 0.92; er = 0.06; eg = 0.58; eb = 0.85; specK = 1.55; rimK = 0.95 }
    else if m == 4 { alR = 0.88; alG = 0.12; alB = 0.42; er = 0.78; eg = 0.09; eb = 0.36; specK = 1.55; rimK = 0.95 }

    let ndotl = max(0.0, nx * lx + ny * ly + nz * lz)
    let skyAmb = 0.5 + 0.5 * ny
    let dx21 = x2 - x1, dy21 = y2 - y1, dx02 = x0 - x2, dy02 = y0 - y2, dx10 = x1 - x0, dy10 = y1 - y0

    for y in py0...py1 {
        let pyF = Double(y) + 0.5
        let base0 = dx21 * (pyF - y1), base1 = dx02 * (pyF - y2), base2 = dx10 * (pyF - y0)
        let row = y * W
        for x in px0...px1 {
            let pxF = Double(x) + 0.5
            let w0 = base0 - dy21 * (pxF - x1)
            let w1 = base1 - dy02 * (pxF - x2)
            let w2 = base2 - dy10 * (pxF - x0)
            if w0 <= 0.0 && w1 <= 0.0 && w2 <= 0.0 {
                let b0 = w0 * invA, b1 = w1 * invA, b2 = w2 * invA
                let zView = 1.0 / (b0 * w0i + b1 * w1i + b2 * w2i)
                let pidx = row + x
                if zView < zbuf[pidx] {
                    zbuf[pidx] = zView
                    let wx = (b0 * x0w + b1 * x1w + b2 * x2w) * zView
                    let wy = (b0 * y0w + b1 * y1w + b2 * y2w) * zView
                    let wz = (b0 * z0w + b1 * z1w + b2 * z2w) * zView

                    let vvxR = camX - wx, vvyR = camY - wy, vvzR = camZ - wz
                    let invV = 1.0 / sqrt(vvxR * vvxR + vvyR * vvyR + vvzR * vvzR)
                    let vvx = vvxR * invV, vvy = vvyR * invV, vvz = vvzR * invV

                    let hx = lx + vvx, hy = ly + vvy, hzV = lz + vvz
                    let invH = 1.0 / sqrt(hx * hx + hy * hy + hzV * hzV)
                    let nh = max(0.0, (nx * hx + ny * hy + nz * hzV) * invH)
                    let sp2 = nh * nh, sp4 = sp2 * sp2, sp8 = sp4 * sp4, sp16 = sp8 * sp8, sp32 = sp16 * sp16

                    let f1 = 1.0 - clampF64(nx * vvx + ny * vvy + nz * vvz, 0.0, 1.0)
                    let f2 = f1 * f1
                    let fresnel = f2 * f2 * f1

                    let p1x = -1.78 - wx, p1y = 0.92 - wy, p1z = 0.72 - wz
                    let d1Sq = p1x * p1x + p1y * p1y + p1z * p1z
                    let att1 = max(0.0, (nx * p1x + ny * p1y + nz * p1z) / sqrt(d1Sq + 0.0001)) / (0.28 + d1Sq * 0.72)

                    let p2x = 1.82 - wx, p2y = 0.86 - wy, p2z = 0.58 - wz
                    let d2Sq = p2x * p2x + p2y * p2y + p2z * p2z
                    let att2 = max(0.0, (nx * p2x + ny * p2y + nz * p2z) / sqrt(d2Sq + 0.0001)) / (0.28 + d2Sq * 0.72)

                    var lr = alR * (ndotl * 1.15 + skyAmb * 0.12 + att1 * 0.18 + att2 * 2.15) + sp32 * specK * 1.45 + er + rimK * 0.42 * fresnel
                    var lg = alG * (ndotl * 1.02 + skyAmb * 0.14 + att1 * 1.65 + att2 * 0.25) + sp32 * specK * 1.15 + eg + rimK * 0.68 * fresnel
                    var lb = alB * (ndotl * 0.88 + skyAmb * 0.22 + att1 * 2.15 + att2 * 0.72) + sp32 * specK * 0.88 + eb + rimK * 1.05 * fresnel

                    if m == 0 || m == 1 {
                        let fxG = abs(wx / 1.8 - floor(wx / 1.8 + 0.5))
                        let fzG = abs(wz / 1.8 - floor(wz / 1.8 + 0.5))
                        if fxG < 0.022 || fzG < 0.022 { lr += 0.025; lg += 0.055; lb += 0.11 }
                    }

                    let fog = 1.0 / (1.0 + zView * zView * 0.0085)
                    let cr = lr * fog + skrBuf[pidx] * (1.0 - fog)
                    let cg = lg * fog + skgBuf[pidx] * (1.0 - fog)
                    let cb = lb * fog + skbBuf[pidx] * (1.0 - fog)

                    fbR[pidx] = UInt8(acesGamma(cr) * 255.0)
                    fbG[pidx] = UInt8(acesGamma(cg) * 255.0)
                    fbB[pidx] = UInt8(acesGamma(cb) * 255.0)
                }
            }
        }
    }
}

var checksum: Int64 = 0
for i in 0..<N_PIX {
    let w = Int64(i % 7) + 1
    checksum += (Int64(fbR[i]) * 3 + Int64(fbG[i]) * 5 + Int64(fbB[i]) * 7) * w
}
print(checksum)
