import Foundation

let w = 512
let h = 512
let nrays = w * h
let nboxes = 128

var minX = [Float](repeating: 0.0, count: nboxes)
var minY = [Float](repeating: 0.0, count: nboxes)
var minZ = [Float](repeating: 0.0, count: nboxes)
var maxX = [Float](repeating: 0.0, count: nboxes)
var maxY = [Float](repeating: 0.0, count: nboxes)
var maxZ = [Float](repeating: 0.0, count: nboxes)
var hitDepth = [Int64](repeating: 0, count: nrays)

for b in 0..<nboxes {
    let bx = (Float(b & 7) - 3.5) * 2.2
    let by = (Float((b >> 3) & 3) - 1.5) * 2.2
    let bz = Float((b >> 5) & 3) * 3.0 + 6.0
    minX[b] = bx - 0.75; minY[b] = by - 0.75; minZ[b] = bz - 0.75
    maxX[b] = bx + 0.75; maxY[b] = by + 0.75; maxZ[b] = bz + 0.75
}

let invZ: Float = 1.0 / 1.5

for py in 0..<h {
    let dyBase = (Float(py) / 512.0) * 2.0 - 1.0
    let invY: Float = (dyBase > -0.0001 && dyBase < 0.0001) ? 10000.0 : (1.0 / dyBase)
    let rowOff = py * w

    for px in 0..<w {
        let dx = (Float(px) / 512.0) * 2.0 - 1.0
        let invX: Float = (dx > -0.0001 && dx < 0.0001) ? 10000.0 : (1.0 / dx)

        var bestT: Float = 1000.0
        var hits: Int64 = 0

        for b in 0..<nboxes {
            let tx1 = minX[b] * invX
            let tx2 = maxX[b] * invX
            let txmin = tx1 < tx2 ? tx1 : tx2
            let txmax = tx1 > tx2 ? tx1 : tx2

            let ty1 = minY[b] * invY
            let ty2 = maxY[b] * invY
            let tymin = ty1 < ty2 ? ty1 : ty2
            let tymax = ty1 > ty2 ? ty1 : ty2

            let tz1 = minZ[b] * invZ
            let tz2 = maxZ[b] * invZ
            let tzmin = tz1 < tz2 ? tz1 : tz2
            let tzmax = tz1 > tz2 ? tz1 : tz2

            let t0 = txmin > tymin ? txmin : tymin
            let tEnter = t0 > tzmin ? t0 : tzmin
            let t1 = txmax < tymax ? txmax : tymax
            let tExit = t1 < tzmax ? t1 : tzmax

            if tExit >= tEnter && tExit > 0.0 && tEnter < bestT {
                bestT = tEnter > 0.0 ? tEnter : tExit
                hits += 1
            }
        }
        hitDepth[rowOff + px] = hits * 1000 + Int64(bestT * 10.0)
    }
}

var chk: Int64 = 0
for v in hitDepth {
    chk += v
}
print(chk)
