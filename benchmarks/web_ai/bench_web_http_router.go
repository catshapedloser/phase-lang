package main

import "fmt"

func parseHTTPJSONBatch(slice []byte, batchID int64) int64 {
	var batchAcc int64 = 0
	var st int64 = 0
	var methodID int64 = 0
	var routeID int64 = 0
	var pathSeg int64 = 0
	var pathID int64 = 0
	var hdrKind int64 = 0
	var contentLen int64 = 0
	var authTok int64 = 0
	var jsonKey int64 = 0
	var userID int64 = 0
	var latencyUS int64 = 0
	var statusCode int64 = 0
	var payloadBytes int64 = 0
	var reqSeq int64 = 0

	for _, raw := range slice {
		ch := int64(raw)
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
			if ch == 79 {
				methodID = 2
			} else {
				methodID = 3
			}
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
				pathSeg++
				st = 4
			} else if pathSeg == 4 && ch >= 48 && ch <= 57 {
				pathID = pathID*10 + (ch - 48)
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
					pathID = ch - 48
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
					contentLen = contentLen*10 + (ch - 48)
				} else if hdrKind == 2 {
					authTok = authTok*10 + (ch - 48)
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
				routeSig := (methodID*131 + routeID*977 + pathID*37 + contentLen*13 + authTok*7) & 0x7FFFFFFF
				bodySig := (userID*53 + latencyUS*193 + statusCode*29 + payloadBytes*11 + batchID*17 + reqSeq*23) & 0x7FFFFFFF
				batchAcc += (routeSig ^ bodySig) & 0x7FFFFFFF
				reqSeq++
				methodID, routeID, pathSeg, pathID, hdrKind, contentLen, authTok = 0, 0, 0, 0, 0, 0, 0
				jsonKey, userID, latencyUS, statusCode, payloadBytes = 0, 0, 0, 0, 0
				st = 0
			}
		} else if st == 11 {
			switch ch {
			case 117:
				jsonKey = 1
			case 108:
				jsonKey = 2
			case 115:
				jsonKey = 3
			case 112:
				jsonKey = 4
			default:
				jsonKey = 0
			}
			st = 12
		} else if st == 12 {
			if ch == 58 {
				st = 13
			}
		} else if st == 13 {
			if ch >= 48 && ch <= 57 {
				d := ch - 48
				switch jsonKey {
				case 1:
					userID = userID*10 + d
				case 2:
					latencyUS = latencyUS*10 + d
				case 3:
					statusCode = statusCode*10 + d
				case 4:
					payloadBytes = payloadBytes*10 + d
				}
			} else if ch == 44 {
				st = 10
			} else if ch == 125 {
				routeSig := (methodID*131 + routeID*977 + pathID*37 + contentLen*13 + authTok*7) & 0x7FFFFFFF
				bodySig := (userID*53 + latencyUS*193 + statusCode*29 + payloadBytes*11 + batchID*17 + reqSeq*23) & 0x7FFFFFFF
				batchAcc += (routeSig ^ bodySig) & 0x7FFFFFFF
				reqSeq++
				methodID, routeID, pathSeg, pathID, hdrKind, contentLen, authTok = 0, 0, 0, 0, 0, 0, 0
				jsonKey, userID, latencyUS, statusCode, payloadBytes = 0, 0, 0, 0, 0
				st = 0
			}
		}
	}
	return batchAcc
}

func decLen(v int64) int {
	if v >= 100000 {
		return 6
	} else if v >= 10000 {
		return 5
	} else if v >= 1000 {
		return 4
	} else if v >= 100 {
		return 3
	} else if v >= 10 {
		return 2
	}
	return 1
}

func putDec(buf []byte, pos int, val int64) int {
	n := decLen(val)
	v := val
	for k := n - 1; k >= 0; k-- {
		buf[pos+k] = byte(48 + (v % 10))
		v /= 10
	}
	return pos + n
}

func putStr(buf []byte, pos int, s string) int {
	copy(buf[pos:], s)
	return pos + len(s)
}

func fillCorpus(buf []byte, nFrames int, stride int) {
	for i := range buf {
		buf[i] = 32
	}
	for f := 0; f < nFrames; f++ {
		i := int64(f)
		p := f * stride
		switch i & 3 {
		case 0:
			p = putStr(buf, p, "GET ")
		case 1:
			p = putStr(buf, p, "POST ")
		case 2:
			p = putStr(buf, p, "PUT ")
		default:
			p = putStr(buf, p, "DELETE ")
		}

		routeSel := ((i >> 2) + (i >> 5)) & 7
		pathID := 1000 + ((i * 7919) & 65535)
		if routeSel == 0 || routeSel == 1 {
			p = putStr(buf, p, "/api/v1/users/")
			p = putDec(buf, p, pathID)
		} else if routeSel == 2 || routeSel == 3 {
			p = putStr(buf, p, "/api/v1/orders/")
			p = putDec(buf, p, pathID)
			p = putStr(buf, p, "/items")
		} else if routeSel == 4 {
			p = putStr(buf, p, "/health")
		} else if routeSel == 5 {
			p = putStr(buf, p, "/metrics")
		} else {
			p = putStr(buf, p, "/v2/infer")
		}

		p = putStr(buf, p, " HTTP/1.1\r\nContent-Length: ")
		uid := 10000 + ((i * 4999) & 65535)
		lat := 50 + ((i * 3571) & 4095)
		stCode := 200 + ((i>>3)&3)*100 + ((i >> 5) & 7)
		pbytes := 64 + ((i * 1237) & 8191)
		authTok := 100000 + ((i * 9973) & 524287)
		bodyLen := int64(53 + decLen(uid) + decLen(lat) + decLen(stCode) + decLen(pbytes))

		p = putDec(buf, p, bodyLen)
		p = putStr(buf, p, "\r\nX-Auth: ")
		p = putDec(buf, p, authTok)
		p = putStr(buf, p, "\r\n\r\n{\"user_id\":")
		p = putDec(buf, p, uid)
		p = putStr(buf, p, ",\"latency_us\":")
		p = putDec(buf, p, lat)
		p = putStr(buf, p, ",\"status\":")
		p = putDec(buf, p, stCode)
		p = putStr(buf, p, ",\"payload_bytes\":")
		p = putDec(buf, p, pbytes)
		buf[p] = '}'
	}
}

func main() {
	const nBatches = 4096
	const stride = 192
	const nFrames = nBatches + 64
	const batchBytes = 64 * stride
	buf := make([]byte, nFrames*stride)
	out := make([]int64, nBatches)

	fillCorpus(buf, nFrames, stride)
	for b := 0; b < nBatches; b++ {
		start := b * stride
		out[b] = parseHTTPJSONBatch(buf[start:start+batchBytes], int64(b))
	}
	var total int64 = 0
	for _, v := range out {
		total += v
	}
	fmt.Println(total)
}
