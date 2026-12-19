import Foundation

let V = 65536
let D = 12
let E = V * D
let ITERS = 30

func buildCSR(_ rowPtr: inout [Int], _ colIdx: inout [Int]) {
    for v in 0..<V {
        let base = v * D
        rowPtr[v] = base
        for k in 0..<D {
            let src = Int((UInt64(v) &* 2654435761 &+ UInt64(k) &* 40503) & 65535)
            colIdx[base + k] = src
        }
    }
    rowPtr[V] = E
}

func pagerankStep(
    _ rank: [Double],
    _ nextRank: inout [Double],
    _ rowPtr: [Int],
    _ colIdx: [Int]
) {
    let damp = 0.85
    let base = 0.15 / 65536.0
    let invDeg = 1.0 / 12.0

    for v in 0..<V {
        let start = rowPtr[v]
        let end = rowPtr[v + 1]
        var sum = 0.0
        for e in start..<end {
            let u = colIdx[e]
            sum = sum + rank[u] * invDeg
        }
        nextRank[v] = base + damp * sum
    }
}

var rowPtr = [Int](repeating: 0, count: V + 1)
var colIdx = [Int](repeating: 0, count: E)
var rank = [Double](repeating: 0.0, count: V)
var nextRank = [Double](repeating: 0.0, count: V)

buildCSR(&rowPtr, &colIdx)

for v in 0..<V {
    let r0 = (1.0 + Double(v % 31) * 0.125) / 65536.0
    rank[v] = r0
    nextRank[v] = r0
}

for iter in 0..<ITERS {
    if iter % 2 == 0 {
        pagerankStep(rank, &nextRank, rowPtr, colIdx)
    } else {
        pagerankStep(nextRank, &rank, rowPtr, colIdx)
    }
}

var checksum = 0.0
for v in 0..<V {
    let w = Double((v % 97) + 1)
    checksum = checksum + rank[v] * w * 1000000.0
}
print(Int64(checksum))
