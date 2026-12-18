import Foundation

@inline(__always)
func clamp01(_ x: Float) -> Float {
    let a: Float = x < 0.0 ? 0.0 : x
    return a > 1.0 ? 1.0 : a
}

let width = 1280
let height = 720
let totalPx = width * height
let lutLen = 64
let frames = 20

var nx = [Float](repeating: 0.0, count: totalPx)
var ny = [Float](repeating: 0.0, count: totalPx)
var nz = [Float](repeating: 0.0, count: totalPx)
var rough = [Float](repeating: 0.0, count: totalPx)
var metal = [Float](repeating: 0.0, count: totalPx)
var shadow = [Float](repeating: 0.0, count: totalPx)
var matId = [Int](repeating: 0, count: totalPx)
var outRgb = [Float](repeating: 0.0, count: totalPx)

var ambientLut = [Float](repeating: 0.0, count: lutLen)
var diffuseLut = [Float](repeating: 0.0, count: lutLen)
var specLut = [Float](repeating: 0.0, count: lutLen)

for m in 0..<lutLen {
    let mf = Float(m) * 0.015625
    ambientLut[m] = 0.04 + mf * 0.08
    diffuseLut[m] = 0.25 + mf * 0.65
    specLut[m] = 0.50 + mf * 0.48
}

for i in 0..<totalPx {
    let x = i % width
    let y = i / width
    let fx = (Float(x) / Float(width)) * 2.0 - 1.0
    let fy = (Float(y) / Float(height)) * 2.0 - 1.0
    let z2: Float = 1.0 - fx * fx * 0.35 - fy * fy * 0.35
    let fz: Float = z2 > 0.05 ? z2 : 0.05
    let invLen: Float = 1.0 / (fx * fx + fy * fy + fz * fz + 0.0001)
    nx[i] = fx * invLen
    ny[i] = fy * invLen
    nz[i] = fz * invLen
    rough[i] = 0.12 + Float((x + y) & 31) * 0.025
    metal[i] = ((x ^ y) & 3) == 0 ? 0.85 : 0.10
    shadow[i] = ((x * 7 + y * 13) & 15) < 4 ? 0.0 : 1.0
    matId[i] = (x * 3 + y * 5) & 63
}

var totalChk: Int64 = 0
for f in 0..<frames {
    let ff = Float(f) * 0.04
    let lx: Float = 0.577 - ff * 0.2
    let ly: Float = 0.577 + ff * 0.1
    let lz: Float = 0.577
    let hx: Float = lx * 0.5
    let hy: Float = ly * 0.5
    let hz: Float = (lz + 1.0) * 0.5

    for i in 0..<totalPx {
        let nxi = nx[i], nyi = ny[i], nzi = nz[i]
        let ndotl = clamp01(nxi * lx + nyi * ly + nzi * lz)
        let ndoth = clamp01(nxi * hx + nyi * hy + nzi * hz)
        let rgh = rough[i]
        let met = metal[i]
        let shd = shadow[i]
        let mid = matId[i]

        let a2 = rgh * rgh
        let denom: Float = ndoth * ndoth * (a2 - 1.0) + 1.0
        let specTerm: Float = a2 / (denom * denom * 3.14159265 + 0.001)

        let matGain: Float
        if shd < 0.5 {
            matGain = ambientLut[mid & 63]
        } else if met > 0.5 {
            matGain = specLut[mid & 63]
        } else {
            matGain = diffuseLut[mid & 63]
        }
        outRgb[i] = matGain * (ndotl + specTerm * 0.35) + 0.02
    }
    var p = 0
    while p < totalPx {
        totalChk += Int64(outRgb[p] * 1000.0)
        p += 997
    }
}
print(totalChk)
