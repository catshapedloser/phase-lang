@inline(__always)
func parseHTTPJSONBatch(_ buf: UnsafeBufferPointer<UInt8>, _ start: Int, _ len: Int, _ batchID: Int64) -> Int64 {
    var batchAcc: Int64 = 0
    var st: Int64 = 0
    var methodID: Int64 = 0
    var routeID: Int64 = 0
    var pathSeg: Int64 = 0
    var pathID: Int64 = 0
    var hdrKind: Int64 = 0
    var contentLen: Int64 = 0
    var authTok: Int64 = 0
    var jsonKey: Int64 = 0
    var userID: Int64 = 0
    var latencyUS: Int64 = 0
    var statusCode: Int64 = 0
    var payloadBytes: Int64 = 0
    var reqSeq: Int64 = 0

    let end = start &+ len
    var pos = start
    while pos < end {
        let ch = Int64(buf[pos])
        if st == 0 {
            if ch != 32 {
                if ch == 71 {
                    methodID = 1
                    st = 1
                } else if ch == 80 {
                    st = 2
                } else if ch == 68 {
                    methodID = 4
                    st = 1
                }
            }
        } else if st == 2 {
            methodID = (ch == 79) ? 2 : 3
            st = 1
        } else if st == 1 {
            if ch == 32 {
                pathSeg = 0
                st = 3
            }
        } else if st == 3 {
            if ch == 32 {
                st = 5
            } else if ch == 47 {
                pathSeg &+= 1
                st = 4
            } else if pathSeg == 4 && ch >= 48 && ch <= 57 {
                pathID = pathID &* 10 &+ (ch &- 48)
            }
        } else if st == 4 {
            if ch == 32 {
                st = 5
            } else {
                if pathSeg == 1 {
                    if ch == 104 {
                        routeID = 3
                    } else if ch == 109 {
                        routeID = 4
                    } else if ch == 118 {
                        routeID = 5
                    }
                } else if pathSeg == 3 {
                    if ch == 117 {
                        routeID = 1
                    } else if ch == 111 {
                        routeID = 2
                    }
                } else if pathSeg == 4 && ch >= 48 && ch <= 57 {
                    pathID = ch &- 48
                }
                st = 3
            }
        } else if st == 5 {
            if ch == 10 {
                st = 6
            }
        } else if st == 6 {
            if ch == 10 {
                st = 9
            } else if ch != 13 {
                if ch == 67 {
                    hdrKind = 1
                } else if ch == 88 {
                    hdrKind = 2
                } else {
                    hdrKind = 0
                }
                st = 7
            }
        } else if st == 7 {
            if ch == 58 {
                st = 8
            } else if ch == 10 {
                st = 6
            }
        } else if st == 8 {
            if ch >= 48 && ch <= 57 {
                if hdrKind == 1 {
                    contentLen = contentLen &* 10 &+ (ch &- 48)
                } else if hdrKind == 2 {
                    authTok = authTok &* 10 &+ (ch &- 48)
                }
            } else if ch == 10 {
                st = 6
            }
        } else if st == 9 {
            if ch == 123 {
                st = 10
            }
        } else if st == 10 {
            if ch == 34 {
                st = 11
            } else if ch == 125 {
                let routeSig = (methodID &* 131 &+ routeID &* 977 &+ pathID &* 37 &+ contentLen &* 13 &+ authTok &* 7) & 0x7FFFFFFF
                let bodySig = (userID &* 53 &+ latencyUS &* 193 &+ statusCode &* 29 &+ payloadBytes &* 11 &+ batchID &* 17 &+ reqSeq &* 23) & 0x7FFFFFFF
                batchAcc &+= (routeSig ^ bodySig) & 0x7FFFFFFF
                reqSeq &+= 1
                methodID = 0; routeID = 0; pathSeg = 0; pathID = 0; hdrKind = 0; contentLen = 0; authTok = 0
                jsonKey = 0; userID = 0; latencyUS = 0; statusCode = 0; payloadBytes = 0
                st = 0
            }
        } else if st == 11 {
            if ch == 117 {
                jsonKey = 1
            } else if ch == 108 {
                jsonKey = 2
            } else if ch == 115 {
                jsonKey = 3
            } else if ch == 112 {
                jsonKey = 4
            } else {
                jsonKey = 0
            }
            st = 12
        } else if st == 12 {
            if ch == 58 {
                st = 13
            }
        } else if st == 13 {
            if ch >= 48 && ch <= 57 {
                let d = ch &- 48
                if jsonKey == 1 {
                    userID = userID &* 10 &+ d
                } else if jsonKey == 2 {
                    latencyUS = latencyUS &* 10 &+ d
                } else if jsonKey == 3 {
                    statusCode = statusCode &* 10 &+ d
                } else if jsonKey == 4 {
                    payloadBytes = payloadBytes &* 10 &+ d
                }
            } else if ch == 44 {
                st = 10
            } else if ch == 125 {
                let routeSig = (methodID &* 131 &+ routeID &* 977 &+ pathID &* 37 &+ contentLen &* 13 &+ authTok &* 7) & 0x7FFFFFFF
                let bodySig = (userID &* 53 &+ latencyUS &* 193 &+ statusCode &* 29 &+ payloadBytes &* 11 &+ batchID &* 17 &+ reqSeq &* 23) & 0x7FFFFFFF
                batchAcc &+= (routeSig ^ bodySig) & 0x7FFFFFFF
                reqSeq &+= 1
                methodID = 0; routeID = 0; pathSeg = 0; pathID = 0; hdrKind = 0; contentLen = 0; authTok = 0
                jsonKey = 0; userID = 0; latencyUS = 0; statusCode = 0; payloadBytes = 0
                st = 0
            }
        }
        pos &+= 1
    }
    return batchAcc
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

func putStr(_ buf: inout [UInt8], _ pos: Int, _ s: String) -> Int {
    var p = pos
    for b in s.utf8 {
        buf[p] = b
        p += 1
    }
    return p
}

func fillCorpus(_ buf: inout [UInt8], _ nFrames: Int, _ stride: Int) {
    for f in 0..<nFrames {
        let i = Int64(f)
        var p = f * stride
        let methodID = i & 3
        if methodID == 0 { p = putStr(&buf, p, "GET ") }
        else if methodID == 1 { p = putStr(&buf, p, "POST ") }
        else if methodID == 2 { p = putStr(&buf, p, "PUT ") }
        else { p = putStr(&buf, p, "DELETE ") }

        let routeSel = ((i >> 2) + (i >> 5)) & 7
        let pathID = 1000 + ((i * 7919) & 65535)
        if routeSel == 0 || routeSel == 1 {
            p = putStr(&buf, p, "/api/v1/users/")
            p = putDec(&buf, p, pathID)
        } else if routeSel == 2 || routeSel == 3 {
            p = putStr(&buf, p, "/api/v1/orders/")
            p = putDec(&buf, p, pathID)
            p = putStr(&buf, p, "/items")
        } else if routeSel == 4 {
            p = putStr(&buf, p, "/health")
        } else if routeSel == 5 {
            p = putStr(&buf, p, "/metrics")
        } else {
            p = putStr(&buf, p, "/v2/infer")
        }

        p = putStr(&buf, p, " HTTP/1.1\r\nContent-Length: ")
        let uid = 10000 + ((i * 4999) & 65535)
        let lat = 50 + ((i * 3571) & 4095)
        let stCode = 200 + ((i >> 3) & 3) * 100 + ((i >> 5) & 7)
        let pbytes = 64 + ((i * 1237) & 8191)
        let authTok = 100000 + ((i * 9973) & 524287)
        let bodyLen = Int64(53 + decLen(uid) + decLen(lat) + decLen(stCode) + decLen(pbytes))

        p = putDec(&buf, p, bodyLen)
        p = putStr(&buf, p, "\r\nX-Auth: ")
        p = putDec(&buf, p, authTok)
        p = putStr(&buf, p, "\r\n\r\n{\"user_id\":")
        p = putDec(&buf, p, uid)
        p = putStr(&buf, p, ",\"latency_us\":")
        p = putDec(&buf, p, lat)
        p = putStr(&buf, p, ",\"status\":")
        p = putDec(&buf, p, stCode)
        p = putStr(&buf, p, ",\"payload_bytes\":")
        p = putDec(&buf, p, pbytes)
        buf[p] = 125
    }
}

let nBatches = 4096
let stride = 192
let nFrames = nBatches + 64
let batchBytes = 64 * stride
var buf = [UInt8](repeating: 32, count: nFrames * stride)
var out = [Int64](repeating: 0, count: nBatches)

fillCorpus(&buf, nFrames, stride)
buf.withUnsafeBufferPointer { ptr in
    for b in 0..<nBatches {
        out[b] = parseHTTPJSONBatch(ptr, b * stride, batchBytes, Int64(b))
    }
}
var total: Int64 = 0
for v in out {
    total &+= v
}
print(total)
