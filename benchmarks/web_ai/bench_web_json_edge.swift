// 8-Language Web Edge JSON Payload Parser + Policy Filter + Authenticated Digest Gateway
// Wave 30 (:45 Web/WASM/AI/ML) - Swift

import Foundation

@inline(__always)
func parseAndAuthReq(_ buf: UnsafeBufferPointer<UInt8>, _ start: Int, _ len: Int, _ passId: Int64) -> Int64 {
    let m1: Int64 = 668265261
    let m2: Int64 = 374761393
    let m3: Int64 = 73244475
    let mask32: Int64 = 0xFFFFFFFF

    var h0: Int64 = (1315423911 ^ (passId &* 131)) & mask32
    var h1: Int64 = (2654435761 ^ (passId &* 977)) & mask32

    var inStr: Int64 = 0
    var esc: Int64 = 0
    var depth: Int64 = 0
    var structCnt: Int64 = 0
    var braceOk: Int64 = 1

    var keyId: Int64 = 0
    var valState: Int64 = 0

    var id: Int64 = 0
    var uid: Int64 = 0
    var tier: Int64 = 0
    var latUs: Int64 = 0
    var bytesVal: Int64 = 0
    var okFlag: Int64 = 0

    let end = start + len
    var pos = start
    while pos < end {
        let ch = Int64(buf[pos])

        h0 = ((h0 ^ ch) &* m1) & mask32
        let mixTerm = ((ch &<< 5) ^ (h0 >> 7)) & mask32
        h1 = (((h1 &+ mixTerm) & mask32) &* m2) & mask32

        if inStr == 1 {
            if esc == 1 {
                esc = 0
            } else if ch == 92 {
                esc = 1
            } else if ch == 34 {
                inStr = 0
            } else if valState == 1 {
                switch ch {
                case 105: keyId = 1
                case 117: keyId = 2
                case 116: keyId = 3
                case 108: keyId = 4
                case 98: keyId = 5
                case 111: keyId = 6
                default: keyId = 0
                }
                valState = 2
            }
        } else {
            if ch == 34 {
                inStr = 1
                if valState == 0 {
                    valState = 1
                }
            } else if ch == 123 {
                depth &+= 1
                structCnt &+= 1
            } else if ch == 125 {
                depth &-= 1
                structCnt &+= 1
                if depth < 0 {
                    braceOk = 0
                }
                valState = 0
            } else if ch == 58 {
                structCnt &+= 1
                valState = 3
            } else if ch == 44 {
                structCnt &+= 1
                valState = 0
            } else if valState == 3 {
                if ch >= 48 && ch <= 57 {
                    let d = ch - 48
                    switch keyId {
                    case 1: id = (id &* 10 &+ d) & 1073741823
                    case 2: uid = (uid &* 10 &+ d) & 1073741823
                    case 3: tier = (tier &* 10 &+ d) & 1023
                    case 4: latUs = (latUs &* 10 &+ d) & 1048575
                    case 5: bytesVal = (bytesVal &* 10 &+ d) & 1048575
                    default: break
                    }
                } else if keyId == 6 && ch == 116 {
                    okFlag = 1
                }
            }
        }
        pos += 1
    }

    if depth != 0 {
        braceOk = 0
    }

    let bucket = (uid ^ (tier &* 131)) & 1023
    let slaLimit: Int64
    if tier == 0 {
        slaLimit = 250
    } else if tier == 1 {
        slaLimit = 800
    } else if tier == 2 {
        slaLimit = 2000
    } else {
        slaLimit = 4000
    }
    let slaOk: Int64 = latUs <= slaLimit ? 1 : 0
    let bracePen: Int64 = braceOk == 0 ? 1000 : 0
    let anomaly = (bytesVal >> 6) &+ (latUs >> 4) &+ (structCnt &* 7) &+ bracePen
    let policy = ((bucket &<< 4) ^ (slaOk &<< 2) ^ (okFlag &<< 1) ^ braceOk ^ anomaly) & mask32

    h0 = ((h0 ^ (id & mask32) ^ (uid & mask32) ^ policy) &* m1) & mask32
    h1 = ((h1 ^ (latUs & mask32) ^ (bytesVal & mask32) ^ (structCnt & mask32)) &* m2) & mask32
    h0 = (h0 ^ (h1 >> 13)) & mask32
    h1 = (((h1 &+ h0) & mask32) &* m3) & mask32
    h0 = (h0 ^ (h0 >> 15) ^ h1) & mask32
    return h0
}

func decLen(_ v: Int64) -> Int {
    if v >= 100000 { return 6 }
    if v >= 10000 { return 5 }
    if v >= 1000 { return 4 }
    if v >= 100 { return 3 }
    if v >= 10 { return 2 }
    return 1
}

func putDec(_ buf: inout [UInt8], _ pos: Int, _ val: Int64) -> Int {
    let n = decLen(val)
    var v = val
    var k = n
    while k > 0 {
        k -= 1
        buf[pos + k] = UInt8(48 + (v % 10))
        v /= 10
    }
    return pos + n
}

func writeBytes(_ buf: inout [UInt8], _ pos: Int, _ s: String) -> Int {
    var p = pos
    for b in s.utf8 {
        buf[p] = b
        p += 1
    }
    return p
}

func fillCorpus(_ buf: inout [UInt8], _ nReqs: Int, _ stride: Int) {
    for r in 0..<nReqs {
        let i = Int64(r)
        var p = r * stride
        let reqId = 1000 + i
        let uid = 10000 + ((i * 4999) & 131071)
        let tier = (i >> 2) & 3
        let latUs = 20 + ((i * 3571) & 4095)
        let pbytes = 64 + ((i * 1237) & 8191)
        let okVal = (i & 15) != 15
        let pathSel = (i >> 1) & 3
        let hasEsc = (i & 3) == 0

        p = writeBytes(&buf, p, "{\"id\":")
        p = putDec(&buf, p, reqId)
        p = writeBytes(&buf, p, ",\"uid\":")
        p = putDec(&buf, p, uid)
        p = writeBytes(&buf, p, ",\"tier\":")
        p = putDec(&buf, p, tier)
        p = writeBytes(&buf, p, ",\"lat_us\":")
        p = putDec(&buf, p, latUs)
        p = writeBytes(&buf, p, ",\"bytes\":")
        p = putDec(&buf, p, pbytes)
        p = writeBytes(&buf, p, okVal ? ",\"ok\":true" : ",\"ok\":false")
        if pathSel == 0 {
            p = writeBytes(&buf, p, ",\"path\":\"/v1/infer/")
        } else if pathSel == 1 {
            p = writeBytes(&buf, p, ",\"path\":\"/v1/score/")
        } else if pathSel == 2 {
            p = writeBytes(&buf, p, ",\"path\":\"/v1/embed/")
        } else {
            p = writeBytes(&buf, p, ",\"path\":\"/v1/chat/")
        }
        p = putDec(&buf, p, reqId)
        _ = writeBytes(&buf, p, hasEsc ? "\\\"ok\"}" : "\"}")
    }
}

let nReqs = 16384
let stride = 256
let passes: Int64 = 20
var buf = [UInt8](repeating: 32, count: nReqs * stride)
var outMac = [Int64](repeating: 0, count: nReqs)
fillCorpus(&buf, nReqs, stride)

let t0 = DispatchTime.now().uptimeNanoseconds
var total: Int64 = 0
buf.withUnsafeBufferPointer { bptr in
    for p in 0..<passes {
        for i in 0..<nReqs {
            outMac[i] = parseAndAuthReq(bptr, i * stride, stride, p)
        }
        for i in 0..<nReqs {
            total += outMac[i]
        }
    }
}
let t1 = DispatchTime.now().uptimeNanoseconds
let ms = Double(t1 - t0) / 1e6
let rps = Double(nReqs * Int(passes)) / (ms / 1000.0)
print(String(format: "checksum=%lld ms=%.3f reqs_per_sec=%.0f", total, ms, rps))
