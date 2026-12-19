let nPairs = 2048
let seqLen = 128
let rowLen = 129
let dpStride = 258

func alignPair(_ q: UnsafeBufferPointer<UInt8>, _ r: UnsafeBufferPointer<UInt8>, _ dp: UnsafeMutableBufferPointer<Int64>, seqBase: Int, dpBase: Int) -> Int64 {
    for j in 0..<rowLen {
        dp[dpBase + j] = 0
        dp[dpBase + rowLen + j] = 0
    }

    var best: Int64 = 0
    for i in 0..<seqLen {
        let qb = q[seqBase + i]
        let prevBase = dpBase + ((i & 1) == 0 ? 0 : rowLen)
        let currBase = dpBase + ((i & 1) == 0 ? rowLen : 0)
        dp[currBase] = 0
        var left: Int64 = 0

        for j in 0..<seqLen {
            let sub: Int64 = (qb == r[seqBase + j]) ? 2 : -1
            let diag = dp[prevBase + j] + sub
            let up = dp[prevBase + j + 1] - 2
            let lf = left - 2

            var val: Int64 = 0
            if diag > val { val = diag }
            if up > val { val = up }
            if lf > val { val = lf }

            dp[currBase + j + 1] = val
            left = val
            if val > best { best = val }
        }
    }
    return best
}

let totalBases = nPairs * seqLen
let dpTotal = nPairs * dpStride

var queries = [UInt8](repeating: 0, count: totalBases)
var refs = [UInt8](repeating: 0, count: totalBases)
var dpBuf = [Int64](repeating: 0, count: dpTotal)
var bestScores = [Int64](repeating: 0, count: nPairs)

var s: Int64 = 305419896
for i in 0..<totalBases {
    s = (s * 1664525 + 1013904223) % 4294967296
    queries[i] = UInt8((s >> 24) & 3)
}
for i in 0..<totalBases {
    s = (s * 1664525 + 1013904223) % 4294967296
    refs[i] = UInt8((s >> 24) & 3)
}

queries.withUnsafeBufferPointer { qPtr in
    refs.withUnsafeBufferPointer { rPtr in
        dpBuf.withUnsafeMutableBufferPointer { dpPtr in
            for p in 0..<nPairs {
                bestScores[p] = alignPair(qPtr, rPtr, dpPtr, seqBase: p * seqLen, dpBase: p * dpStride)
            }
        }
    }
}

var checksum: Int64 = 0
for p in 0..<nPairs {
    checksum += bestScores[p] * Int64(p + 1)
}
print(checksum)
