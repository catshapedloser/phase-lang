package main

import "fmt"

const (
	nPairs   = 2048
	seqLen   = 128
	rowLen   = 129
	dpStride = 258
)

func alignPair(q, r []uint8, dp []int64) int64 {
	for j := 0; j < rowLen; j++ {
		dp[j] = 0
		dp[rowLen+j] = 0
	}

	var best int64
	for i := 0; i < seqLen; i++ {
		qb := q[i]
		prevBase := 0
		currBase := rowLen
		if (i & 1) != 0 {
			prevBase = rowLen
			currBase = 0
		}
		dp[currBase] = 0
		var left int64

		for j := 0; j < seqLen; j++ {
			var sub int64 = -1
			if qb == r[j] {
				sub = 2
			}
			diag := dp[prevBase+j] + sub
			up := dp[prevBase+j+1] - 2
			lf := left - 2

			var val int64
			if diag > val {
				val = diag
			}
			if up > val {
				val = up
			}
			if lf > val {
				val = lf
			}

			dp[currBase+j+1] = val
			left = val
			if val > best {
				best = val
			}
		}
	}
	return best
}

func main() {
	totalBases := nPairs * seqLen
	dpTotal := nPairs * dpStride

	queries := make([]uint8, totalBases)
	refs := make([]uint8, totalBases)
	dpBuf := make([]int64, dpTotal)
	bestScores := make([]int64, nPairs)

	var s int64 = 305419896
	for i := 0; i < totalBases; i++ {
		s = (s*1664525 + 1013904223) % 4294967296
		queries[i] = uint8((s >> 24) & 3)
	}
	for i := 0; i < totalBases; i++ {
		s = (s*1664525 + 1013904223) % 4294967296
		refs[i] = uint8((s >> 24) & 3)
	}

	for p := 0; p < nPairs; p++ {
		seqBase := p * seqLen
		dpBase := p * dpStride
		bestScores[p] = alignPair(
			queries[seqBase:seqBase+seqLen],
			refs[seqBase:seqBase+seqLen],
			dpBuf[dpBase:dpBase+dpStride],
		)
	}

	var checksum int64
	for p := 0; p < nPairs; p++ {
		checksum += bestScores[p] * int64(p+1)
	}

	fmt.Println(checksum)
}
