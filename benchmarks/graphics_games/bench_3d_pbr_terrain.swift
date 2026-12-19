import Foundation

let width = 512
let height = 256
let nPixels = width * height
let rgbLen = nPixels * 3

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
func smoothstepF64(_ edge0: Double, _ edge1: Double, _ x: Double) -> Double {
    let t = clampF64((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)
}

@inline(__always)
func smoothWave(_ t: Double) -> Double {
    let f = t - floor(t)
    let u = f < 0.5 ? f * 2.0 : (1.0 - f) * 2.0
    return u * u * (3.0 - 2.0 * u) * 2.0 - 1.0
}

@inline(__always)
func hash2d(_ ix: Int64, _ iz: Int64) -> Double {
    let mask32: Int64 = 4294967295
    let h0 = (ix &* 374761393 &+ iz &* 668265263) & mask32
    let h1 = ((h0 ^ (h0 >> 13)) &* 1274126177) & mask32
    let h2 = (h1 ^ (h1 >> 16)) & 16777215
    return Double(h2) * (1.0 / 16777216.0)
}

@inline(__always)
func valueNoise(_ x: Double, _ z: Double) -> Double {
    let fxFloor = floor(x)
    let fzFloor = floor(z)
    let ix = Int64(fxFloor)
    let iz = Int64(fzFloor)
    let fx = x - fxFloor
    let fz = z - fzFloor
    let ux = fx * fx * (3.0 - 2.0 * fx)
    let uz = fz * fz * (3.0 - 2.0 * fz)

    let a = hash2d(ix, iz)
    let b = hash2d(ix + 1, iz)
    let c = hash2d(ix, iz + 1)
    let d = hash2d(ix + 1, iz + 1)

    let ab = a + (b - a) * ux
    let cd = c + (d - c) * ux
    return ab + (cd - ab) * uz
}

@inline(__always)
func fbm4(_ x: Double, _ z: Double) -> Double {
    var sum = 0.0
    var amp = 0.50
    var freq = 1.0
    for _ in 0..<4 {
        sum += amp * valueNoise(x * freq, z * freq)
        freq *= 2.03
        amp *= 0.48
    }
    return sum
}

@inline(__always)
func terrainH(_ x: Double, _ z: Double) -> Double {
    let cx = 1.15 * smoothWave(z * 0.095 + 0.18) + 0.35 * smoothWave(z * 0.21 - 0.10)
    let dRiver = absF64(x - cx)
    let canyonWall = smoothstepF64(0.55, 3.65, dRiver)
    let n = fbm4(x * 0.42 + 11.7, z * 0.42 + 5.3)
    let ridge = 1.0 - absF64(n * 2.0 - 1.0)
    let ridge2 = ridge * ridge

    let plateau = smoothstepF64(0.25, 0.85, canyonWall)
    let distRise = smoothstepF64(4.0, 26.0, z)
    let hBase = 0.10 + canyonWall * 1.45 + plateau * 0.55
    let hDetail = (0.38 + canyonWall * 0.92 + distRise * 1.65) * (0.55 * n + 0.45 * ridge2)
    let hPeaks = distRise * canyonWall * 1.25 * ridge2
    return hBase + hDetail + hPeaks
}

@inline(__always)
func waterRipple(_ x: Double, _ z: Double) -> Double {
    let w1 = smoothWave(x * 1.4 + z * 0.9)
    let w2 = smoothWave(x * 2.3 - z * 2.1 + 0.31)
    return (w1 * 0.65 + w2 * 0.35) * 0.0038
}

@inline(__always)
func acesGamma(_ x: Double) -> Double {
    let cx = x > 0.0 ? x : 0.0
    let num = cx * (2.51 * cx + 0.03)
    let den = cx * (2.43 * cx + 0.59) + 0.14
    let mapped = clampF64(num / den, 0.0, 1.0)
    return mapped.squareRoot()
}

func renderPbrTerrain(_ rgb: inout [UInt8]) {
    let waterY = 0.46

    let rox = 0.10
    let roy = 2.18
    let roz = -1.60

    let fx = 0.02
    let fy = -0.09
    let fz = 0.995
    let invF = 1.0 / (fx * fx + fy * fy + fz * fz).squareRoot()
    let fwdx = fx * invF
    let fwdy = fy * invF
    let fwdz = fz * invF

    let invRx = 1.0 / (fwdz * fwdz + fwdx * fwdx).squareRoot()
    let rgtX = fwdz * invRx
    let rgtY = 0.0
    let rgtZ = -fwdx * invRx

    let upX = fwdy * rgtZ - fwdz * rgtY
    let upY = fwdz * rgtX - fwdx * rgtZ
    let upZ = fwdx * rgtY - fwdy * rgtX

    let lxRaw = 0.62
    let lyRaw = 0.34
    let lzRaw = 0.71
    let invL = 1.0 / (lxRaw * lxRaw + lyRaw * lyRaw + lzRaw * lzRaw).squareRoot()
    let lx = lxRaw * invL
    let ly = lyRaw * invL
    let lz = lzRaw * invL

    let invW = 1.0 / Double(width)
    let invH = 1.0 / Double(height)
    let aspect = Double(width) * invH
    let pi = 3.14159265358979323846

    for idx in 0..<nPixels {
        let pyI = idx / width
        let pxI = idx - pyI * width

        let u = ((Double(pxI) + 0.5) * invW * 2.0 - 1.0) * aspect * 0.72
        let v = (1.0 - (Double(pyI) + 0.5) * invH * 2.0) * 0.72

        let rdxR = fwdx + rgtX * u + upX * v
        let rdyR = fwdy + rgtY * u + upY * v
        let rdzR = fwdz + rgtZ * u + upZ * v
        let invRd = 1.0 / (rdxR * rdxR + rdyR * rdyR + rdzR * rdzR).squareRoot()
        let rdx = rdxR * invRd
        let rdy = rdyR * invRd
        let rdz = rdzR * invRd

        let skyT = clampF64(rdy * 1.15 + 0.08, 0.0, 1.0)
        let hz = 1.0 - clampF64(absF64(rdy) * 3.8, 0.0, 1.0)
        let hz2 = hz * hz
        let sdotRaw = rdx * lx + rdy * ly + rdz * lz
        let sdot = sdotRaw > 0.0 ? sdotRaw : 0.0
        let s2 = sdot * sdot
        let s4 = s2 * s2
        let s8 = s4 * s4
        let s16 = s8 * s8
        let s64 = s16 * s16 * s16 * s16

        let skr = lerpF64(0.42, 0.06, skyT) + 0.58 * hz2 + 0.35 * s8 + 2.80 * s64
        let skg = lerpF64(0.32, 0.14, skyT) + 0.30 * hz2 + 0.22 * s8 + 1.85 * s64
        let skb = lerpF64(0.36, 0.34, skyT) + 0.12 * hz2 + 0.09 * s8 + 0.72 * s64

        var t = 0.65
        var tPrev = 0.65
        var hit = false
        for _ in 0..<28 {
            let px = rox + rdx * t
            let py = roy + rdy * t
            let pz = roz + rdz * t
            let h = terrainH(px, pz)
            let surf = h > waterY ? h : waterY
            if py <= surf {
                hit = true
                break
            }
            tPrev = t
            let diff = py - surf
            var dt = 0.22 + t * 0.055
            if diff > 0.18 {
                let cand = diff * 0.52
                if cand > dt { dt = cand }
            }
            if dt > 1.85 { dt = 1.85 }
            t += dt
            if t > 28.0 { break }
        }

        var cr = skr
        var cg = skg
        var cb = skb

        if hit {
            var tLo = tPrev
            var tHi = t
            for _ in 0..<3 {
                let tm = 0.5 * (tLo + tHi)
                let mpx = rox + rdx * tm
                let mpy = roy + rdy * tm
                let mpz = roz + rdz * tm
                let mh = terrainH(mpx, mpz)
                let msurf = mh > waterY ? mh : waterY
                if mpy <= msurf {
                    tHi = tm
                } else {
                    tLo = tm
                }
            }
            t = tHi
            let px = rox + rdx * t
            let pz = roz + rdz * t
            let h = terrainH(px, pz)
            let isWater = h <= waterY + 0.002
            let py = isWater ? waterY : h

            var nx = 0.0
            var ny = 1.0
            var nz = 0.0
            var ar = 0.0
            var ag = 0.0
            var ab = 0.0
            var rough = 0.72
            var metallic = 0.0

            if isWater {
                let epsW = 0.04
                let wx0 = waterRipple(px - epsW, pz)
                let wx1 = waterRipple(px + epsW, pz)
                let wz0 = waterRipple(px, pz - epsW)
                let wz1 = waterRipple(px, pz + epsW)
                let wnx = wx0 - wx1
                let wny = 2.0 * epsW
                let wnz = wz0 - wz1
                let invWn = 1.0 / (wnx * wnx + wny * wny + wnz * wnz).squareRoot()
                nx = wnx * invWn
                ny = wny * invWn
                nz = wnz * invWn

                ar = 0.03
                ag = 0.11
                ab = 0.16
                rough = 0.09
                metallic = 0.02
            } else {
                let eps = 0.018 + t * 0.0025
                let hx0 = terrainH(px - eps, pz)
                let hx1 = terrainH(px + eps, pz)
                let hz0 = terrainH(px, pz - eps)
                let hz1 = terrainH(px, pz + eps)
                let gnx = hx0 - hx1
                let gny = 2.0 * eps
                let gnz = hz0 - hz1
                let invGn = 1.0 / (gnx * gnx + gny * gny + gnz * gnz).squareRoot()
                nx = gnx * invGn
                ny = gny * invGn
                nz = gnz * invGn

                let strata = smoothWave(py * 4.5 + valueNoise(px * 0.9, pz * 0.9) * 0.7) * 0.5 + 0.5
                let sandK = 1.0 - smoothstepF64(waterY + 0.02, waterY + 0.24, py)
                let cliffK = smoothstepF64(0.84, 0.56, ny)
                let snowK = smoothstepF64(1.95, 2.55, py) * smoothstepF64(0.50, 0.80, ny)
                let mossK = smoothstepF64(0.76, 0.92, ny)
                    * smoothstepF64(waterY + 0.18, waterY + 0.55, py)
                    * (1.0 - smoothstepF64(1.35, 1.85, py))

                ar = lerpF64(0.36, 0.62, strata)
                ag = lerpF64(0.18, 0.34, strata)
                ab = lerpF64(0.12, 0.20, strata)
                rough = lerpF64(0.82, 0.68, strata)

                let vein = smoothstepF64(0.82, 0.96, strata) * (1.0 - cliffK * 0.5)
                ar = lerpF64(ar, 0.82, vein * 0.45)
                ag = lerpF64(ag, 0.58, vein * 0.45)
                ab = lerpF64(ab, 0.26, vein * 0.45)
                metallic = vein * 0.38
                rough = lerpF64(rough, 0.32, vein * 0.55)

                ar = lerpF64(ar, 0.18, cliffK * 0.72)
                ag = lerpF64(ag, 0.15, cliffK * 0.72)
                ab = lerpF64(ab, 0.14, cliffK * 0.72)
                rough = lerpF64(rough, 0.88, cliffK * 0.5)

                ar = lerpF64(ar, 0.16, mossK * 0.65)
                ag = lerpF64(ag, 0.27, mossK * 0.65)
                ab = lerpF64(ab, 0.12, mossK * 0.65)

                ar = lerpF64(ar, 0.29, sandK)
                ag = lerpF64(ag, 0.23, sandK)
                ab = lerpF64(ab, 0.16, sandK)
                rough = lerpF64(rough, 0.45, sandK)

                ar = lerpF64(ar, 0.88, snowK)
                ag = lerpF64(ag, 0.90, snowK)
                ab = lerpF64(ab, 0.94, snowK)
                rough = lerpF64(rough, 0.42, snowK)
                metallic = lerpF64(metallic, 0.0, snowK)
            }

            var shadow = 1.0
            var st = 0.22
            for s in 0..<4 {
                let sx = px + lx * st
                let sy = py + ly * st
                let sz = pz + lz * st
                let sh = terrainH(sx, sz)
                let gap = sy - sh
                if gap < 0.01 {
                    shadow = 0.16
                    break
                }
                let cand = 2.6 * gap / st
                if cand < shadow { shadow = cand }
                st += 0.48 + Double(s) * 0.35
            }
            shadow = clampF64(shadow, 0.16, 1.0)

            let vx = -rdx
            let vy = -rdy
            let vz = -rdz
            let hxR = vx + lx
            let hyR = vy + ly
            let hzR = vz + lz
            let invHVec = 1.0 / (hxR * hxR + hyR * hyR + hzR * hzR + 1e-12).squareRoot()
            let hx = hxR * invHVec
            let hy = hyR * invHVec
            let hzV = hzR * invHVec

            let ndlRaw = nx * lx + ny * ly + nz * lz
            let ndl = ndlRaw > 0.0 ? ndlRaw : 0.0
            let ndvRaw = nx * vx + ny * vy + nz * vz
            let ndv = ndvRaw > 0.001 ? ndvRaw : 0.001
            let ndhRaw = nx * hx + ny * hy + nz * hzV
            let ndh = ndhRaw > 0.0 ? ndhRaw : 0.0
            let hdv = clampF64(hx * vx + hy * vy + hzV * vz, 0.0, 1.0)

            let a = rough * rough
            let a2 = a * a
            let denomD = ndh * ndh * (a2 - 1.0) + 1.0
            let ndf = a2 / (pi * denomD * denomD + 1e-12)

            let kG = (rough + 1.0) * (rough + 1.0) * 0.125
            let g1v = ndv / (ndv * (1.0 - kG) + kG)
            let g1l = ndl / (ndl * (1.0 - kG) + kG)
            let geom = g1v * g1l

            let f0r = lerpF64(0.04, ar, metallic)
            let f0g = lerpF64(0.04, ag, metallic)
            let f0b = lerpF64(0.04, ab, metallic)
            let omh = 1.0 - hdv
            let omh2 = omh * omh
            let fresK = omh2 * omh2 * omh
            let fr = f0r + (1.0 - f0r) * fresK
            let fg = f0g + (1.0 - f0g) * fresK
            let fb = f0b + (1.0 - f0b) * fresK

            let specScale = (ndf * geom) / (4.0 * ndv * ndl + 0.001)
            let kdr = (1.0 - fr) * (1.0 - metallic) / pi
            let kdg = (1.0 - fg) * (1.0 - metallic) / pi
            let kdb = (1.0 - fb) * (1.0 - metallic) / pi

            let sunR = 4.10
            let sunG = 2.65
            let sunB = 1.45

            var lr = (kdr * ar + fr * specScale) * sunR * ndl * shadow
            var lg = (kdg * ag + fg * specScale) * sunG * ndl * shadow
            var lb = (kdb * ab + fb * specScale) * sunB * ndl * shadow

            let hemi = ny * 0.5 + 0.5
            lr += ar * lerpF64(0.16, 0.22, hemi)
            lg += ag * lerpF64(0.10, 0.20, hemi)
            lb += ab * lerpF64(0.08, 0.30, hemi)

            if isWater {
                let rdn = rdx * nx + rdy * ny + rdz * nz
                let rfx = rdx - 2.0 * rdn * nx
                let rfy = rdy - 2.0 * rdn * ny
                let rfz = rdz - 2.0 * rdn * nz
                let rt = clampF64(rfy * 1.1 + 0.08, 0.0, 1.0)
                let rhz = 1.0 - clampF64(absF64(rfy) * 3.8, 0.0, 1.0)
                let rsdR = rfx * lx + rfy * ly + rfz * lz
                let rsd = rsdR > 0.0 ? rsdR : 0.0
                let rs2 = rsd * rsd
                let rs4 = rs2 * rs2
                let rs8 = rs4 * rs4
                let rs16 = rs8 * rs8
                let rs64 = rs16 * rs16 * rs16 * rs16

                let refR = lerpF64(0.42, 0.06, rt) + 0.58 * rhz * rhz + 2.6 * rs64
                let refG = lerpF64(0.32, 0.14, rt) + 0.30 * rhz * rhz + 1.7 * rs64
                let refB = lerpF64(0.36, 0.34, rt) + 0.12 * rhz * rhz + 0.65 * rs64

                let omv = 1.0 - ndv
                let omv2 = omv * omv
                let wFres = 0.06 + 0.88 * (omv2 * omv2 * omv)
                lr = lerpF64(lr, refR, wFres)
                lg = lerpF64(lg, refG, wFres)
                lb = lerpF64(lb, refB, wFres)
            }

            let fog = 1.0 / (1.0 + t * t * 0.0042)
            let fogR = lerpF64(0.42, 0.58, sdot)
            let fogG = lerpF64(0.32, 0.40, sdot)
            let fogB = lerpF64(0.36, 0.28, sdot)
            cr = lerpF64(fogR, lr, fog)
            cg = lerpF64(fogG, lg, fog)
            cb = lerpF64(fogB, lb, fog)
        }

        let gr = acesGamma(cr)
        let gg = acesGamma(cg)
        let gb = acesGamma(cb)

        let ri = UInt8(clampF64(gr * 255.0 + 0.5, 0.0, 255.0))
        let gi = UInt8(clampF64(gg * 255.0 + 0.5, 0.0, 255.0))
        let bi = UInt8(clampF64(gb * 255.0 + 0.5, 0.0, 255.0))

        let base = idx * 3
        rgb[base] = ri
        rgb[base + 1] = gi
        rgb[base + 2] = bi
    }
}

var rgb = [UInt8](repeating: 0, count: rgbLen)
renderPbrTerrain(&rgb)

var checksum: Int64 = 0
for idx in 0..<nPixels {
    let base = idx * 3
    let r = Int64(rgb[base])
    let g = Int64(rgb[base + 1])
    let b = Int64(rgb[base + 2])
    let w = Int64(idx % 251) + 1
    checksum += (r * 3 + g * 5 + b * 7) * w
}

print(checksum)
