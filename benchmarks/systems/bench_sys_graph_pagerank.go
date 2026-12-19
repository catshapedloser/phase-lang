package main

import "fmt"

const (
	numV     = 65536
	degree   = 12
	numE     = numV * degree
	numIters = 30
)

func buildCSR(rowPtr []int, colIdx []int) {
	for v := 0; v < numV; v++ {
		base := v * degree
		rowPtr[v] = base
		for k := 0; k < degree; k++ {
			colIdx[base+k] = int((uint64(v)*2654435761 + uint64(k)*40503) & 65535)
		}
	}
	rowPtr[numV] = numE
}

func pagerankStep(rank []float64, nextRank []float64, rowPtr []int, colIdx []int) {
	const damp = 0.85
	const base = 0.15 / 65536.0
	const invDeg = 1.0 / 12.0

	for v := 0; v < numV; v++ {
		start := rowPtr[v]
		end := rowPtr[v+1]
		sum := 0.0
		for e := start; e < end; e++ {
			u := colIdx[e]
			sum = sum + rank[u]*invDeg
		}
		nextRank[v] = base + damp*sum
	}
}

func main() {
	rowPtr := make([]int, numV+1)
	colIdx := make([]int, numE)
	rank := make([]float64, numV)
	nextRank := make([]float64, numV)

	buildCSR(rowPtr, colIdx)

	for v := 0; v < numV; v++ {
		r0 := (1.0 + float64(v%31)*0.125) / 65536.0
		rank[v] = r0
		nextRank[v] = r0
	}

	for iter := 0; iter < numIters; iter++ {
		if iter%2 == 0 {
			pagerankStep(rank, nextRank, rowPtr, colIdx)
		} else {
			pagerankStep(nextRank, rank, rowPtr, colIdx)
		}
	}

	checksum := 0.0
	for v := 0; v < numV; v++ {
		w := float64((v % 97) + 1)
		checksum = checksum + rank[v]*w*1000000.0
	}
	fmt.Println(int64(checksum))
}
