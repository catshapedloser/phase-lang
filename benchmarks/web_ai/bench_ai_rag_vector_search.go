package main

import (
	"fmt"
	"math"
)

const (
	nDocs    = 32768
	dim      = 64
	nQueries = 16
)

func buildCorpus(docs, docNorms, queries []float64) {
	for i := 0; i < nDocs; i++ {
		base := i * dim
		ss := 0.0
		im97 := i % 97
		for d := 0; d < dim; d++ {
			dm13 := d % 13
			h := (i*131 + d*17 + im97*dm13 + 7) % 251
			val := (float64(h) - 125.0) * 0.008
			docs[base+d] = val
			ss += val * val
		}
		docNorms[i] = math.Sqrt(ss)
	}

	for q := 0; q < nQueries; q++ {
		qBase := q * dim
		qm7 := q % 7
		for d := 0; d < dim; d++ {
			dm19 := d % 19
			hq := (q*193 + d*29 + qm7*dm19 + 11) % 251
			queries[qBase+d] = (float64(hq) - 125.0) * 0.008
		}
	}
}

func ragCosineScore(docs, docNorms, queries, scores []float64, q int, qNorm float64) {
	qBase := q * dim
	for i := 0; i < nDocs; i++ {
		docBase := i * dim
		dot := 0.0
		for d := 0; d < dim; d++ {
			dot += docs[docBase+d] * queries[qBase+d]
		}
		scores[i] = dot / (docNorms[i] * qNorm)
	}
}

func main() {
	docs := make([]float64, nDocs*dim)
	docNorms := make([]float64, nDocs)
	queries := make([]float64, nQueries*dim)
	scores := make([]float64, nDocs)

	buildCorpus(docs, docNorms, queries)

	var checksum int64
	for q := 0; q < nQueries; q++ {
		qBase := q * dim
		qSS := 0.0
		for d := 0; d < dim; d++ {
			qv := queries[qBase+d]
			qSS += qv * qv
		}
		qNorm := math.Sqrt(qSS)

		ragCosineScore(docs, docNorms, queries, scores, q, qNorm)

		bestIdx := 0
		bestScore := scores[0]
		sumScores := 0.0
		for i := 0; i < nDocs; i++ {
			sc := scores[i]
			sumScores += sc
			if sc > bestScore {
				bestScore = sc
				bestIdx = i
			}
		}
		qBest := int64(bestScore * 1000000.0)
		meanScore := sumScores / 32768.0
		qMean := int64(meanScore * 1000000.0)
		checksum += int64(bestIdx)*1000003 + qBest + qMean
	}

	fmt.Println(checksum)
}
