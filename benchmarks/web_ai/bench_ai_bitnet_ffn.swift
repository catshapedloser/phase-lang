import Foundation

let T_COUNT = 512
let D_MODEL = 128
let D_FF = 256
let N_LAYERS = 2

func bitnetFFNLayer(
    _ x: UnsafeMutablePointer<Double>,
    _ xNorm: UnsafeMutablePointer<Double>,
    _ hidden: UnsafeMutablePointer<Double>,
    _ gamma: UnsafePointer<Double>,
    _ wGate: UnsafePointer<Int8>,
    _ wUp: UnsafePointer<Int8>,
    _ wDown: UnsafePointer<Int8>,
    _ scaleUp: Double,
    _ scaleDown: Double
) {
    let invDModel = 1.0 / Double(D_MODEL)
    for t in 0..<T_COUNT {
        let tOff = t * D_MODEL
        let hOff = t * D_FF
        var ss = 0.0
        for j in 0..<D_MODEL {
            let v = x[tOff + j]
            ss += v * v
        }
        let invRMS = 1.0 / sqrt(ss * invDModel + 0.00001)
        for j in 0..<D_MODEL {
            xNorm[tOff + j] = x[tOff + j] * invRMS * gamma[j]
        }
        for o in 0..<D_FF {
            let wOff = o * D_MODEL
            var accG = 0.0
            var accU = 0.0
            for k in 0..<D_MODEL {
                let xk = xNorm[tOff + k]
                accG += xk * Double(wGate[wOff + k])
                accU += xk * Double(wUp[wOff + k])
            }
            let g = accG * scaleUp
            let u = accU * scaleUp
            let siluG = g / (1.0 + exp(-g))
            hidden[hOff + o] = siluG * u
        }
        for j in 0..<D_MODEL {
            let wdOff = j * D_FF
            var accD = 0.0
            for o in 0..<D_FF {
                accD += hidden[hOff + o] * Double(wDown[wdOff + o])
            }
            x[tOff + j] += accD * scaleDown
        }
    }
}

var x = [Double](repeating: 0.0, count: T_COUNT * D_MODEL)
var xNorm = [Double](repeating: 0.0, count: T_COUNT * D_MODEL)
var hidden = [Double](repeating: 0.0, count: T_COUNT * D_FF)
var gamma = [Double](repeating: 0.0, count: D_MODEL)
var wGate = [Int8](repeating: 0, count: D_FF * D_MODEL)
var wUp = [Int8](repeating: 0, count: D_FF * D_MODEL)
var wDown = [Int8](repeating: 0, count: D_MODEL * D_FF)

for i in 0..<(T_COUNT * D_MODEL) {
    x[i] = (Double((i * 17 + 13) % 251) - 125.0) * 0.008
}
for j in 0..<D_MODEL {
    gamma[j] = 0.85 + Double(j % 31) * 0.01
}
for o in 0..<D_FF {
    for k in 0..<D_MODEL {
        let vg = (o * 31 + k * 17 + (o % 7) * (k % 5) + 1) % 3
        let vu = (o * 23 + k * 29 + (o % 11) * (k % 7) + 2) % 3
        wGate[o * D_MODEL + k] = Int8(vg) - 1
        wUp[o * D_MODEL + k] = Int8(vu) - 1
    }
}
for j in 0..<D_MODEL {
    for o in 0..<D_FF {
        let vd = (j * 19 + o * 37 + (j % 13) * (o % 5)) % 3
        wDown[j * D_FF + o] = Int8(vd) - 1
    }
}

let scaleUp = 1.0 / sqrt(Double(D_MODEL))
let scaleDown = 1.0 / sqrt(Double(D_FF))

x.withUnsafeMutableBufferPointer { xp in
    xNorm.withUnsafeMutableBufferPointer { xnp in
        hidden.withUnsafeMutableBufferPointer { hp in
            gamma.withUnsafeBufferPointer { gp in
                wGate.withUnsafeBufferPointer { wgp in
                    wUp.withUnsafeBufferPointer { wup in
                        wDown.withUnsafeBufferPointer { wdp in
                            for _ in 0..<N_LAYERS {
                                bitnetFFNLayer(
                                    xp.baseAddress!,
                                    xnp.baseAddress!,
                                    hp.baseAddress!,
                                    gp.baseAddress!,
                                    wgp.baseAddress!,
                                    wup.baseAddress!,
                                    wdp.baseAddress!,
                                    scaleUp,
                                    scaleDown
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

var sum = 0.0
for i in 0..<(T_COUNT * D_MODEL) {
    sum += x[i] * (1.0 + Double(i % 7) * 0.125)
}
print(Int64(sum * 1000.0))
