// 8-Language Web Edge JSON Payload Parser + Policy Filter + Authenticated Digest Gateway
// Wave 30 (:45 Web/WASM/AI/ML) - Go

package main

import (
	"fmt"
	"time"
)

func parseAndAuthReq(slice []byte, passID int64) int64 {
	const (
		m1     int64 = 668265261
		m2     int64 = 374761393
		m3     int64 = 73244475
		mask32 int64 = 0xFFFFFFFF
	)

	h0 := (1315423911 ^ (passID * 131)) & mask32
	h1 := (2654435761 ^ (passID * 977)) & mask32

	var inStr int64
	var esc int64
	var depth int64
	var structCnt int64
	braceOK := int64(1)

	var keyID int64
	var valState int64

	var id int64
	var uid int64
	var tier int64
	var latUS int64
	var bytesVal int64
	var okFlag int64

	for pos := 0; pos < len(slice); pos++ {
		ch := int64(slice[pos])

		h0 = ((h0 ^ ch) * m1) & mask32
		mixTerm := ((ch << 5) ^ (h0 >> 7)) & mask32
		h1 = (((h1 + mixTerm) & mask32) * m2) & mask32

		if inStr == 1 {
			if esc == 1 {
				esc = 0
			} else if ch == 92 {
				esc = 1
			} else if ch == 34 {
				inStr = 0
			} else if valState == 1 {
				switch ch {
				case 105:
					keyID = 1
				case 117:
					keyID = 2
				case 116:
					keyID = 3
				case 108:
					keyID = 4
				case 98:
					keyID = 5
				case 111:
					keyID = 6
				default:
					keyID = 0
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
				depth++
				structCnt++
			} else if ch == 125 {
				depth--
				structCnt++
				if depth < 0 {
					braceOK = 0
				}
				valState = 0
			} else if ch == 58 {
				structCnt++
				valState = 3
			} else if ch == 44 {
				structCnt++
				valState = 0
			} else if valState == 3 {
				if ch >= 48 && ch <= 57 {
					d := ch - 48
					switch keyID {
					case 1:
						id = (id*10 + d) & 1073741823
					case 2:
						uid = (uid*10 + d) & 1073741823
					case 3:
						tier = (tier*10 + d) & 1023
					case 4:
						latUS = (latUS*10 + d) & 1048575
					case 5:
						bytesVal = (bytesVal*10 + d) & 1048575
					}
				} else if keyID == 6 && ch == 116 {
					okFlag = 1
				}
			}
		}
	}

	if depth != 0 {
		braceOK = 0
	}

	bucket := (uid ^ (tier * 131)) & 1023
	slaLimit := int64(4000)
	if tier == 0 {
		slaLimit = 250
	} else if tier == 1 {
		slaLimit = 800
	} else if tier == 2 {
		slaLimit = 2000
	}
	slaOK := int64(0)
	if latUS <= slaLimit {
		slaOK = 1
	}
	bracePen := int64(0)
	if braceOK == 0 {
		bracePen = 1000
	}
	anomaly := (bytesVal >> 6) + (latUS >> 4) + (structCnt * 7) + bracePen
	policy := ((bucket << 4) ^ (slaOK << 2) ^ (okFlag << 1) ^ braceOK ^ anomaly) & mask32

	h0 = ((h0 ^ (id & mask32) ^ (uid & mask32) ^ policy) * m1) & mask32
	h1 = ((h1 ^ (latUS & mask32) ^ (bytesVal & mask32) ^ (structCnt & mask32)) * m2) & mask32
	h0 = (h0 ^ (h1 >> 13)) & mask32
	h1 = (((h1 + h0) & mask32) * m3) & mask32
	h0 = (h0 ^ (h0 >> 15) ^ h1) & mask32
	return h0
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
	for k := n; k > 0; k-- {
		buf[pos+k-1] = byte(48 + (v % 10))
		v /= 10
	}
	return pos + n
}

func fillCorpus(buf []byte, nReqs int, stride int) {
	for i := range buf {
		buf[i] = 32
	}
	for r := 0; r < nReqs; r++ {
		i := int64(r)
		p := r * stride
		reqID := 1000 + i
		uid := 10000 + ((i * 4999) & 131071)
		tier := (i >> 2) & 3
		latUS := 20 + ((i * 3571) & 4095)
		pbytes := 64 + ((i * 1237) & 8191)
		okVal := (i & 15) != 15
		pathSel := (i >> 1) & 3
		hasEsc := (i & 3) == 0

		p += copy(buf[p:], "{\"id\":")
		p = putDec(buf, p, reqID)
		p += copy(buf[p:], ",\"uid\":")
		p = putDec(buf, p, uid)
		p += copy(buf[p:], ",\"tier\":")
		p = putDec(buf, p, tier)
		p += copy(buf[p:], ",\"lat_us\":")
		p = putDec(buf, p, latUS)
		p += copy(buf[p:], ",\"bytes\":")
		p = putDec(buf, p, pbytes)
		if okVal {
			p += copy(buf[p:], ",\"ok\":true")
		} else {
			p += copy(buf[p:], ",\"ok\":false")
		}
		switch pathSel {
		case 0:
			p += copy(buf[p:], ",\"path\":\"/v1/infer/")
		case 1:
			p += copy(buf[p:], ",\"path\":\"/v1/score/")
		case 2:
			p += copy(buf[p:], ",\"path\":\"/v1/embed/")
		default:
			p += copy(buf[p:], ",\"path\":\"/v1/chat/")
		}
		p = putDec(buf, p, reqID)
		if hasEsc {
			copy(buf[p:], "\\\"ok\"}")
		} else {
			copy(buf[p:], "\"}")
		}
	}
}

func main() {
	const nReqs = 16384
	const stride = 256
	const passes int64 = 20
	buf := make([]byte, nReqs*stride)
	outMAC := make([]int64, nReqs)

	fillCorpus(buf, nReqs, stride)

	t0 := time.Now()
	var total int64
	for p := int64(0); p < passes; p++ {
		for i := 0; i < nReqs; i++ {
			start := i * stride
			outMAC[i] = parseAndAuthReq(buf[start:start+stride], p)
		}
		for i := 0; i < nReqs; i++ {
			total += outMAC[i]
		}
	}
	ms := float64(time.Since(t0).Nanoseconds()) / 1e6
	rps := float64(int64(nReqs)*passes) / (ms / 1000.0)
	fmt.Printf("checksum=%d ms=%.3f reqs_per_sec=%.0f\n", total, ms, rps)
}
