import Foundation

let N_KEYS = 2_000_000
let SEED_U32: UInt32 = 2_654_435_769

func fillXorshift32(_ arr: UnsafeMutablePointer<UInt32>, _ n: Int, _ seed: UInt32) {
    var state = seed
    for i in 0..<n {
        state ^= state &<< 13
        state ^= state &>> 17
        state ^= state &<< 5
        arr[i] = state
    }
}

func radixPass(
    _ src: UnsafePointer<UInt32>,
    _ dst: UnsafeMutablePointer<UInt32>,
    _ counts: UnsafeMutablePointer<UInt32>,
    _ n: Int,
    _ shift: UInt32
) {
    for b in 0..<256 {
        counts[b] = 0
    }
    for i in 0..<n {
        let bucket = Int((src[i] &>> shift) & 255)
        counts[bucket] &+= 1
    }
    var total: UInt32 = 0
    for b in 0..<256 {
        let c = counts[b]
        counts[b] = total
        total &+= c
    }
    for i in 0..<n {
        let v = src[i]
        let bucket = Int((v &>> shift) & 255)
        let pos = Int(counts[bucket])
        counts[bucket] = UInt32(pos &+ 1)
        dst[pos] = v
    }
}

func verifySorted(_ arr: UnsafePointer<UInt32>, _ n: Int) -> Int64 {
    var ok: Int64 = 1
    var prev: UInt32 = 0
    for i in 0..<n {
        let cur = arr[i]
        if i > 0 && cur < prev {
            ok = 0
        }
        prev = cur
    }
    return ok
}

func weightedChecksum(_ arr: UnsafePointer<UInt32>, _ n: Int) -> Int64 {
    var acc: UInt64 = 0
    for i in 0..<n {
        acc = acc &+ (UInt64(i + 1) &* UInt64(arr[i]))
    }
    return Int64(bitPattern: acc)
}

var src = [UInt32](repeating: 0, count: N_KEYS)
var dst = [UInt32](repeating: 0, count: N_KEYS)
var counts = [UInt32](repeating: 0, count: 256)

var sorted: Int64 = 0
var checksum: Int64 = 0

src.withUnsafeMutableBufferPointer { sp in
    dst.withUnsafeMutableBufferPointer { dp in
        counts.withUnsafeMutableBufferPointer { cp in
            let sPtr = sp.baseAddress!
            let dPtr = dp.baseAddress!
            let cPtr = cp.baseAddress!

            fillXorshift32(sPtr, N_KEYS, SEED_U32)

            radixPass(sPtr, dPtr, cPtr, N_KEYS, 0)
            radixPass(dPtr, sPtr, cPtr, N_KEYS, 8)
            radixPass(sPtr, dPtr, cPtr, N_KEYS, 16)
            radixPass(dPtr, sPtr, cPtr, N_KEYS, 24)

            sorted = verifySorted(sPtr, N_KEYS)
            checksum = weightedChecksum(sPtr, N_KEYS)
        }
    }
}

print("sorted=\(sorted)")
print(checksum)
