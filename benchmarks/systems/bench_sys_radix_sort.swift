import Foundation

let N = 2_000_000
let BUCKETS = 256

func fillXorshift32(_ arr: inout [UInt32], seed: UInt32) {
    var x = seed
    for i in 0..<N {
        x ^= x &<< 13
        x ^= x &>> 17
        x ^= x &<< 5
        arr[i] = x
    }
}

func radixPass(_ src: [UInt32], _ dst: inout [UInt32], _ counts: inout [UInt32], shift: UInt32) {
    for b in 0..<BUCKETS {
        counts[b] = 0
    }
    for i in 0..<N {
        let bucket = Int((src[i] &>> shift) & 0xff)
        counts[bucket] &+= 1
    }
    var total: UInt32 = 0
    for b in 0..<BUCKETS {
        let c = counts[b]
        counts[b] = total
        total &+= c
    }
    for i in 0..<N {
        let v = src[i]
        let bucket = Int((v &>> shift) & 0xff)
        let pos = Int(counts[bucket])
        counts[bucket] &+= 1
        dst[pos] = v
    }
}

func verifySorted(_ arr: [UInt32]) -> Int {
    var ok = 1
    var prev = arr[0]
    for i in 1..<N {
        let cur = arr[i]
        if cur < prev {
            ok = 0
        }
        prev = cur
    }
    return ok
}

func computeChecksum(_ arr: [UInt32]) -> Int64 {
    var chk: Int64 = 0
    var i = 0
    while i < N {
        chk = (chk &* 31 &+ Int64(arr[i])) & 0x7fffffff
        i += 1000
    }
    chk = (chk &* 31 &+ Int64(arr[0])) & 0x7fffffff
    chk = (chk &* 31 &+ Int64(arr[N - 1])) & 0x7fffffff
    return chk
}

var src = [UInt32](repeating: 0, count: N)
var dst = [UInt32](repeating: 0, count: N)
var counts = [UInt32](repeating: 0, count: BUCKETS)

fillXorshift32(&src, seed: 0x12345678)

let t0 = DispatchTime.now().uptimeNanoseconds
radixPass(src, &dst, &counts, shift: 0)
radixPass(dst, &src, &counts, shift: 8)
radixPass(src, &dst, &counts, shift: 16)
radixPass(dst, &src, &counts, shift: 24)
let t1 = DispatchTime.now().uptimeNanoseconds
let ms = Double(t1 - t0) / 1e6

let sorted = verifySorted(src)
let chk = computeChecksum(src)
print(String(format: "checksum=%lld sorted=%d ms=%.3f", chk, sorted, ms))
