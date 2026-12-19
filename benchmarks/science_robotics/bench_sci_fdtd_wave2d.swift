import Foundation

let W = 256
let H = 256
let N = W * H
let STEPS = 80

func initMedium(_ c2: inout [Double]) {
    for y in 0..<H {
        let row = y * W
        let dy = Int64(y) - 128
        let dy2 = dy * dy
        let base: Double
        if y < 88 {
            base = 0.15
        } else if y < 176 {
            base = 0.19
        } else {
            base = 0.13
        }
        for x in 0..<W {
            let dx = Int64(x) - 128
            let r2 = dx * dx + dy2
            c2[row + x] = (r2 <= 676) ? 0.22 : base
        }
    }
}

func fdtdStep(_ uPrev: [Double], _ uCurr: [Double], _ uNext: inout [Double], _ c2: [Double]) {
    for idx in 0..<N {
        let y = idx >> 8
        let x = idx & 255
        if y >= 1 && y < 255 && x >= 1 && x < 255 {
            let center = uCurr[idx]
            let lap = uCurr[idx - 1] + uCurr[idx + 1] + uCurr[idx - 256] + uCurr[idx + 256] - 4.0 * center
            let damp: Double = (y < 8 || y >= 248 || x < 8 || x >= 248) ? 0.996 : 1.0
            uNext[idx] = damp * (2.0 * center - uPrev[idx] + c2[idx] * lap)
        } else {
            uNext[idx] = 0.0
        }
    }
}

func checksumField(_ u: [Double]) -> Int64 {
    var sum: Int64 = 0
    for idx in 0..<N {
        let q = Int64(u[idx] * 1_000_000.0)
        let w = Int64((idx % 131) + 1)
        sum &+= q &* w
    }
    return sum
}

var u0 = [Double](repeating: 0.0, count: N)
var u1 = [Double](repeating: 0.0, count: N)
var u2 = [Double](repeating: 0.0, count: N)
var c2 = [Double](repeating: 0.0, count: N)

initMedium(&c2)

let src1 = 100 * W + 100
let src2 = 100 * W + 156

for t in 0..<STEPS {
    let d = (Double(t) - 12.0) * 0.22
    let a = d * d
    let amp = (1.0 - 2.0 * a) / (1.0 + a * a * 2.5)
    switch t % 3 {
    case 0:
        u1[src1] += amp
        u1[src2] += amp
        fdtdStep(u0, u1, &u2, c2)
    case 1:
        u2[src1] += amp
        u2[src2] += amp
        fdtdStep(u1, u2, &u0, c2)
    default:
        u0[src1] += amp
        u0[src2] += amp
        fdtdStep(u2, u0, &u1, c2)
    }
}

let ck: Int64
switch (STEPS - 1) % 3 {
case 0:
    ck = checksumField(u2)
case 1:
    ck = checksumField(u0)
default:
    ck = checksumField(u1)
}
print(ck)
