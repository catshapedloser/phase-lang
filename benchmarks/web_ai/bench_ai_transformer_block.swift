import Foundation

let SEQ = 128
let D_MODEL = 256
let N_HEADS = 8
let HEAD_DIM = 32
let HALF_DIM = 16
let D_FF = 512
let N_LAYERS = 2
let LN_10000 = 9.210340371976184

func qkvProjPhase(
    x: [Double],
    xNorm: inout [Double],
    q: inout [Double],
    k: inout [Double],
    v: inout [Double],
    wNormAttn: [Double],
    wq: [Double],
    wk: [Double],
    wv: [Double]
) {
    let invDModel = 1.0 / 256.0
    for t in 0..<SEQ {
        let tOff = t * D_MODEL
        var ss = 0.0
        for j in 0..<D_MODEL {
            let xv = x[tOff + j]
            ss += xv * xv
        }
        let invRMS = 1.0 / sqrt(ss * invDModel + 0.00001)
        for j in 0..<D_MODEL {
            xNorm[tOff + j] = x[tOff + j] * invRMS * wNormAttn[j]
        }
        for o in 0..<D_MODEL {
            let wOff = o * D_MODEL
            var accQ = 0.0
            var accK = 0.0
            var accV = 0.0
            for j in 0..<D_MODEL {
                let xj = xNorm[tOff + j]
                accQ += xj * wq[wOff + j]
                accK += xj * wk[wOff + j]
                accV += xj * wv[wOff + j]
            }
            q[tOff + o] = accQ
            k[tOff + o] = accK
            v[tOff + o] = accV
        }
    }
}

func ropePhase(
    q: inout [Double],
    k: inout [Double],
    ropeCos: [Double],
    ropeSin: [Double]
) {
    for t in 0..<SEQ {
        let tOff = t * D_MODEL
        let rOff = t * HALF_DIM
        for h in 0..<N_HEADS {
            let base = tOff + h * HEAD_DIM
            for p in 0..<HALF_DIM {
                let c = ropeCos[rOff + p]
                let s = ropeSin[rOff + p]
                let idx0 = base + p * 2
                let idx1 = idx0 + 1
                let q0 = q[idx0]
                let q1 = q[idx1]
                q[idx0] = q0 * c - q1 * s
                q[idx1] = q0 * s + q1 * c
                let k0 = k[idx0]
                let k1 = k[idx1]
                k[idx0] = k0 * c - k1 * s
                k[idx1] = k0 * s + k1 * c
            }
        }
    }
}

func attentionPhase(
    q: [Double],
    k: [Double],
    v: [Double],
    attnOut: inout [Double],
    scaleAttn: Double
) {
    for th in 0..<(SEQ * N_HEADS) {
        let t = th / N_HEADS
        let h = th % N_HEADS
        let hOff = h * HEAD_DIM
        let outBase = th * HEAD_DIM
        let qBase = t * D_MODEL + hOff
        for d in 0..<HEAD_DIM {
            attnOut[outBase + d] = 0.0
        }
        var m = -1.0e30
        var l = 0.0
        let sEnd = t + 1
        for s in 0..<sEnd {
            let kBase = s * D_MODEL + hOff
            var dot = 0.0
            for d in 0..<HEAD_DIM {
                dot += q[qBase + d] * k[kBase + d]
            }
            let score = dot * scaleAttn
            if score > m {
                let alpha = exp(m - score)
                l = l * alpha + 1.0
                for d in 0..<HEAD_DIM {
                    attnOut[outBase + d] = attnOut[outBase + d] * alpha + v[kBase + d]
                }
                m = score
            } else {
                let w = exp(score - m)
                l += w
                for d in 0..<HEAD_DIM {
                    attnOut[outBase + d] += w * v[kBase + d]
                }
            }
        }
        let invL = 1.0 / l
        for d in 0..<HEAD_DIM {
            attnOut[outBase + d] *= invL
        }
    }
}

func outProjFFNPhase(
    x: inout [Double],
    xNorm: inout [Double],
    attnOut: [Double],
    hidden: inout [Double],
    wo: [Double],
    wNormFFN: [Double],
    wGate: [Double],
    wUp: [Double],
    wDown: [Double]
) {
    let invDModel = 1.0 / 256.0
    for t in 0..<SEQ {
        let tOff = t * D_MODEL
        let hOff = t * D_FF
        for o in 0..<D_MODEL {
            let wOff = o * D_MODEL
            var accO = 0.0
            for j in 0..<D_MODEL {
                accO += attnOut[tOff + j] * wo[wOff + j]
            }
            x[tOff + o] += accO
        }
        var ss = 0.0
        for j in 0..<D_MODEL {
            let xv = x[tOff + j]
            ss += xv * xv
        }
        let invRMS = 1.0 / sqrt(ss * invDModel + 0.00001)
        for j in 0..<D_MODEL {
            xNorm[tOff + j] = x[tOff + j] * invRMS * wNormFFN[j]
        }
        for o in 0..<D_FF {
            let wOff = o * D_MODEL
            var accG = 0.0
            var accU = 0.0
            for j in 0..<D_MODEL {
                let xj = xNorm[tOff + j]
                accG += xj * wGate[wOff + j]
                accU += xj * wUp[wOff + j]
            }
            let siluG = accG / (1.0 + exp(-accG))
            hidden[hOff + o] = siluG * accU
        }
        for o in 0..<D_MODEL {
            let wOff = o * D_FF
            var accD = 0.0
            for j in 0..<D_FF {
                accD += hidden[hOff + j] * wDown[wOff + j]
            }
            x[tOff + o] += accD
        }
    }
}

var x = [Double](repeating: 0.0, count: SEQ * D_MODEL)
var xNorm = [Double](repeating: 0.0, count: SEQ * D_MODEL)
var q = [Double](repeating: 0.0, count: SEQ * D_MODEL)
var k = [Double](repeating: 0.0, count: SEQ * D_MODEL)
var v = [Double](repeating: 0.0, count: SEQ * D_MODEL)
var attnOut = [Double](repeating: 0.0, count: SEQ * D_MODEL)
var hidden = [Double](repeating: 0.0, count: SEQ * D_FF)

var wNormAttn = [Double](repeating: 0.0, count: D_MODEL)
var wNormFFN = [Double](repeating: 0.0, count: D_MODEL)
var wq = [Double](repeating: 0.0, count: D_MODEL * D_MODEL)
var wk = [Double](repeating: 0.0, count: D_MODEL * D_MODEL)
var wv = [Double](repeating: 0.0, count: D_MODEL * D_MODEL)
var wo = [Double](repeating: 0.0, count: D_MODEL * D_MODEL)
var wGate = [Double](repeating: 0.0, count: D_FF * D_MODEL)
var wUp = [Double](repeating: 0.0, count: D_FF * D_MODEL)
var wDown = [Double](repeating: 0.0, count: D_MODEL * D_FF)
var ropeCos = [Double](repeating: 0.0, count: SEQ * HALF_DIM)
var ropeSin = [Double](repeating: 0.0, count: SEQ * HALF_DIM)

for i in 0..<(SEQ * D_MODEL) {
    x[i] = (Double((i * 17 + 13) % 251) - 125.0) * 0.008
}
for d in 0..<D_MODEL {
    wNormAttn[d] = 0.9 + Double(d % 23) * 0.01
    wNormFFN[d] = 0.85 + Double(d % 29) * 0.01
}
for o in 0..<D_MODEL {
    for j in 0..<D_MODEL {
        let idx = o * D_MODEL + j
        wq[idx] = (Double((o * 13 + j * 7 + 3) % 31) - 15.0) * 0.004
        wk[idx] = (Double((o * 11 + j * 19 + 5) % 31) - 15.0) * 0.004
        wv[idx] = (Double((o * 23 + j * 5 + 7) % 31) - 15.0) * 0.004
        wo[idx] = (Double((o * 29 + j * 17 + 11) % 31) - 15.0) * 0.004
    }
}
for o in 0..<D_FF {
    for j in 0..<D_MODEL {
        let idx = o * D_MODEL + j
        wGate[idx] = (Double((o * 31 + j * 13 + 1) % 31) - 15.0) * 0.004
        wUp[idx] = (Double((o * 17 + j * 29 + 2) % 31) - 15.0) * 0.004
    }
}
for o in 0..<D_MODEL {
    for j in 0..<D_FF {
        let idx = o * D_FF + j
        wDown[idx] = (Double((o * 19 + j * 37 + 4) % 31) - 15.0) * 0.0028
    }
}
for t in 0..<SEQ {
    for p in 0..<HALF_DIM {
        let freq = exp(-((2.0 * Double(p)) / 32.0) * LN_10000)
        let angle = Double(t) * freq
        ropeCos[t * HALF_DIM + p] = cos(angle)
        ropeSin[t * HALF_DIM + p] = sin(angle)
    }
}

let scaleAttn = 1.0 / sqrt(32.0)
for _ in 0..<N_LAYERS {
    qkvProjPhase(x: x, xNorm: &xNorm, q: &q, k: &k, v: &v, wNormAttn: wNormAttn, wq: wq, wk: wk, wv: wv)
    ropePhase(q: &q, k: &k, ropeCos: ropeCos, ropeSin: ropeSin)
    attentionPhase(q: q, k: k, v: v, attnOut: &attnOut, scaleAttn: scaleAttn)
    outProjFFNPhase(x: &x, xNorm: &xNorm, attnOut: attnOut, hidden: &hidden, wo: wo, wNormFFN: wNormFFN, wGate: wGate, wUp: wUp, wDown: wDown)
}

var sum = 0.0
for i in 0..<(SEQ * D_MODEL) {
    sum += x[i] * (1.0 + Double(i % 7) * 0.125)
}
print(Int64(sum * 1000.0))
